"""
hazard_kernel.py — Abstraction layer between MCP tools and hazard engines.

Architecture:
    MCP API
      └─ HazardKernel ← this module
           ├─ L0  SessionStore  (set_session_store) ← in-process dict ~1 µs
           ├─ L1  HazardCache   (set_cache)         ← pickle disk ~10 ms
           └─ HazardEngines
                ├ ClassicalPSHAEngine  (run_fast)
                ├ EventBasedEngine     (stub)
                ├ ScenarioEngine       (stub)
                └ MLGroundMotionEngine (stub)

Public API:
  HazardRequest     — input dataclass for compute_hcurves
  HazardResult      — output dataclass: hcurves dict + metadata
  HazardKernel
    .set_cache(cache)              — inject L1 HazardCache (server startup)
    .set_session_store(store)      — inject L0 SessionStore (server startup)
    .compute_hazard_curve(...)     — L0 → L1 → L2 with write-through
    .compute_spectrum(...)         — SA/SD/PGV spectrum at a return period
    .compute_scenario(...)         — deterministic M, R, Vs30 scenario
    .disaggregate(...)             — M-R-ε disaggregation
    .session_store_stats()         — L0 statistics dict
    .session_store_clear()         — evict all L0 entries
  kernel  — module-level singleton
"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from config import get_trt_distances, get_region_config

logger = logging.getLogger(__name__)


# Data transfer objects

@dataclass
class HazardRequest:
    """Input specification for a hazard curve computation."""
    lat:            float
    lon:            float
    vs30:           float
    imts:           list  = field(default_factory=lambda: ["PGA"])
    n_asm:          Optional[int] = None
    n_fsm:          Optional[int] = None
    gmpe_mode:      Optional[str] = None
    gmpe_override:  Optional[object] = None   # dict | str | Path
    progress_fn:    Optional[Callable] = None
    engine_name:    Optional[str]      = None


@dataclass
class HazardResult:
    """Output of a hazard curve computation."""
    hcurves:     dict    # {imt_str: np.ndarray of annual exceedance rates}
    n_used:      int
    n_total:     int
    engine_name: str
    from_cache:  bool = False


# Engine abstract interface

class HazardEngine(ABC):
    name: str = "base"

    @abstractmethod
    def compute_hcurves(self, request: HazardRequest) -> HazardResult: ...

    def supports_scenario(self) -> bool:
        return False

    def compute_scenario_spectrum(self, mag: float, R: float, vs30: float,
                                  trt: str = "Active Shallow Crust",
                                  region_cfg: Optional[dict] = None) -> dict:
        raise NotImplementedError(
            f"Engine '{self.name}' does not support scenario spectrum computation.")

    def supports_event_catalog(self) -> bool:
        return False

    def sample_event_catalog(self, lat: float, lon: float, years: float) -> dict:
        raise NotImplementedError(
            f"Engine '{self.name}' does not support event catalog sampling.")


# Classical PSHA engine

class ClassicalPSHAEngine(HazardEngine):
    """
    Classical (Poissonian) PSHA engine.
    Wraps psha_engine.run_fast backed by OpenQuake hazardlib + ESHM20.
    """

    name = "classical_psha"

    def compute_hcurves(self, request: HazardRequest) -> HazardResult:
        from psha_engine import run_fast
        hcurves, n_used, n_total = run_fast(
            request.lat, request.lon,
            vs30          = request.vs30,
            imts          = request.imts,
            progress_fn   = request.progress_fn,
            n_asm         = request.n_asm,
            n_fsm         = request.n_fsm,
            gmpe_mode     = request.gmpe_mode,
            gmpe_override = request.gmpe_override,
        )
        return HazardResult(
            hcurves    = hcurves,
            n_used     = n_used,
            n_total    = n_total,
            engine_name= self.name,
        )

    def supports_scenario(self) -> bool:
        return True

    def compute_scenario_spectrum(self, mag: float, R: float, vs30: float,
                                  trt: str = "Active Shallow Crust",
                                  region_cfg: Optional[dict] = None) -> dict:
        """Evaluate central GMPE for a (M, R, Vs30) scenario."""
        from psha_engine import _gmpe_mean_sigma_all_periods
        from config import SA_PERIODS

        mu_ln, sig_ln = _gmpe_mean_sigma_all_periods(mag, R, vs30, trt=trt,
                                                     region_cfg=region_cfg)
        periods = [0.0] + list(SA_PERIODS)
        median, plus1, minus1 = {}, {}, {}
        for T in periods:
            mu  = mu_ln.get(T, 0.0)
            sig = sig_ln.get(T, 0.0)
            key = "PGA" if T == 0.0 else f"SA({T}s)"
            median[key] = round(math.exp(mu), 5)
            plus1[key]  = round(math.exp(mu + sig), 5)
            minus1[key] = round(math.exp(mu - sig), 5)

        return {
            "engine"          : self.name,
            "magnitude"       : mag,
            "distance_km"     : R,
            "vs30_m_s"        : vs30,
            "trt"             : trt,
            "median_Sa_g"     : median,
            "plus1sigma_Sa_g" : plus1,
            "minus1sigma_Sa_g": minus1,
        }


# Engine stubs

class EventBasedEngine(HazardEngine):
    """Stub for event-based (Monte Carlo) PSHA engine."""
    name = "event_based"

    def compute_hcurves(self, request: HazardRequest) -> HazardResult:
        raise NotImplementedError(
            "EventBasedEngine is a stub. Implement compute_hcurves.")

    def supports_event_catalog(self) -> bool:
        return True

    def sample_event_catalog(self, lat: float, lon: float, years: float) -> dict:
        raise NotImplementedError(
            "Implement sample_event_catalog to sample a stochastic rupture catalog.")


class MLGroundMotionEngine(HazardEngine):
    """Stub for ML-based ground motion prediction engine."""
    name = "ml_gm"

    def compute_hcurves(self, request: HazardRequest) -> HazardResult:
        raise NotImplementedError(
            "MLGroundMotionEngine is a stub. Implement compute_hcurves.")


# HazardKernel

class HazardKernel:
    """
    Central routing layer between MCP tools and computation engines.

    Cache hierarchy (checked in order):
      L0 SessionStore — in-process TTL+LRU dict injected via set_session_store()
      L1 HazardCache  — in-process LRU + pickle disk injected via set_cache()
      L2 PSHA Engine  — OpenQuake-backed PSHA computation

    L2 results are stored in both L0 and L1 so that subsequent tool calls
    within the same session hit L0 (~1 µs), and future sessions hit L1
    (disk, ~10 ms) instead of recomputing.
    """

    def __init__(self):
        self._engines: dict[str, HazardEngine] = {}
        self._default_engine = "classical_psha"
        self._cache           = None    # L1 HazardCache
        self._session_store   = None    # L0 SessionStore
        self.register(ClassicalPSHAEngine())
        logger.info("HazardKernel initialised — default engine: classical_psha")

    # Engine management

    def register(self, engine: HazardEngine) -> None:
        self._engines[engine.name] = engine
        logger.info(f"HazardKernel: registered engine '{engine.name}'")

    def set_default_engine(self, name: str) -> None:
        if name not in self._engines:
            raise ValueError(
                f"Engine '{name}' not registered. Available: {list(self._engines)}")
        self._default_engine = name
        logger.info(f"HazardKernel: default engine → '{name}'")

    def set_cache(self, cache) -> None:
        """Inject a L1 HazardCache (called once at server startup)."""
        self._cache = cache
        logger.info("HazardKernel: L1 HazardCache connected")

    def set_session_store(self, store) -> None:
        """Inject a L0 SessionStore (called once at server startup)."""
        self._session_store = store
        logger.info("HazardKernel: L0 SessionStore connected")

    def session_store_stats(self) -> dict:
        """Return L0 SessionStore statistics dict (or empty dict if not wired)."""
        if self._session_store is None:
            return {"available": False,
                    "note": "SessionStore not wired — call set_session_store() at startup"}
        return self._session_store.stats()

    def session_store_clear(self) -> int:
        """Evict all L0 SessionStore entries. Returns number cleared."""
        if self._session_store is None:
            return 0
        return self._session_store.clear()

    def list_engines(self) -> list[str]:
        return list(self._engines)

    def _get_engine(self, name: Optional[str] = None) -> HazardEngine:
        target = name or self._default_engine
        if target not in self._engines:
            raise ValueError(
                f"Engine '{target}' not registered. Available: {list(self._engines)}")
        return self._engines[target]

    # Internal helpers

    @staticmethod
    def _expected_imt_keys(imt_list: list) -> set:
        """Expand requested IMTs to expected hcurve dict keys."""
        from config import SA_PERIODS
        from openquake.hazardlib.imt import PGA as _PGA, PGV as _PGV, SA as _SA

        expected: set = set()
        for imt in imt_list:
            token = str(imt).upper().strip()
            if token == "PGA":
                expected.add(str(_PGA()))
            elif token == "PGV":
                expected.add(str(_PGV()))
            elif token == "SA":
                for T in SA_PERIODS:
                    expected.add(str(_SA(T)))
            elif token.startswith("SA(") and token.endswith(")"):
                expected.add(str(imt))
        return expected

    # compute_hazard_curve — L0 → L1 → L2

    def compute_hazard_curve(
        self,
        lat:            float,
        lon:            float,
        vs30:           float,
        imts:           list | tuple = ("PGA",),
        n_asm:          Optional[int] = None,
        n_fsm:          Optional[int] = None,
        gmpe_mode:      Optional[str] = None,
        gmpe_override:  Optional[object] = None,
        progress_fn:    Optional[Callable] = None,
        engine_name:    Optional[str]      = None,
        use_cache:      bool               = True,
    ) -> HazardResult:
        """
        Compute annual exceedance rate hazard curves at a site.

        Cache lookup order: L0 SessionStore → L1 HazardCache → L2 PSHA Engine.
        L2 results are stored in both L0 and L1 for subsequent calls.

        Parameters
        ----------
        n_asm, n_fsm : int | None
            Override FAST_N_ASM / FAST_N_FSM for this call only.
        gmpe_mode : str | None
            "1" (default, central GMPE) or "3" (3-branch Gauss-Hermite).
        use_cache : bool
            False → bypass L0 and L1, always compute fresh (for testing).

        Returns HazardResult with from_cache=True if served from L0 or L1.
        """
        imts   = sorted(set(imts))
        engine = self._get_engine(engine_name)

        # The cache key must include every scientific knob that can change the
        # result (n_asm, n_fsm, gmpe_mode). The L0/L1 stores hash these into
        # their lookup keys via the explicit fields below. A user-supplied
        # GMPE override is reduced to a content digest so distinct overrides
        # don't collide.
        gmpe_override_digest = None
        if gmpe_override is not None:
            import hashlib
            gmpe_override_digest = hashlib.sha1(
                repr(gmpe_override).encode("utf-8", errors="replace")
            ).hexdigest()[:12]
        cache_knobs = {
            "n_asm"        : n_asm,
            "n_fsm"        : n_fsm,
            # Effective mode, so curves cached under an earlier default
            # ("1" before 2026-12-20) are not served for the new default ("3").
            "gmpe_mode"    : str(gmpe_mode if gmpe_mode is not None
                                 else __import__("psha_engine").FAST_GMPE_MODE),
            "gmpe_override": gmpe_override_digest,
            # Site-parameter revision: "xvf" = sites carry the ESHM20 xvf
            # (2026-12-20 fix). Keeps curves cached before the fix, computed
            # with xvf missing (= 0), from being served again.
            "site_rev"     : "xvf",
        }

        if use_cache:
            # L0: SessionStore — in-process dict (< 1 µs)
            if self._session_store is not None:
                l0_hit = self._session_store.get(
                    lat, lon, vs30, imts, knobs=cache_knobs)
                if l0_hit is not None:
                    missing_l0 = sorted(
                        self._expected_imt_keys(imts) - set(l0_hit.hcurves))
                    if not missing_l0:
                        logger.debug(
                            "L0 hit: (%.3f, %.3f) vs30=%.1f", lat, lon, vs30)
                        l0_hit.from_cache = True
                        return l0_hit
                    else:
                        logger.debug(
                            "L0 partial hit — missing %d IMTs, recomputing",
                            len(missing_l0))

            # L1: HazardCache — pickle disk (~10 ms)
            if self._cache is not None:
                l1_hit = self._cache.get(lat, lon, vs30, imts, knobs=cache_knobs)
                if l1_hit is not None:
                    missing_l1 = sorted(
                        self._expected_imt_keys(imts) - set(l1_hit.hcurves))
                    if not missing_l1:
                        logger.debug(
                            "L1 hit: (%.3f, %.3f) vs30=%.1f", lat, lon, vs30)
                        l1_hit.from_cache = True
                        # Promote L1 hit → L0 for subsequent tool calls
                        if self._session_store is not None:
                            self._session_store.put(
                                lat, lon, vs30, imts, l1_hit, knobs=cache_knobs)
                        return l1_hit
                    else:
                        logger.warning(
                            "L1 cache entry incomplete for (%.3f,%.3f) vs30=%.1f; "
                            "missing %d IMTs. Recomputing.",
                            lat, lon, vs30, len(missing_l1))

        # L2: PSHA Engine
        request = HazardRequest(
            lat=lat, lon=lon, vs30=vs30, imts=imts,
            n_asm=n_asm, n_fsm=n_fsm, gmpe_mode=gmpe_mode,
            gmpe_override=gmpe_override,
            progress_fn=progress_fn, engine_name=engine_name,
        )
        result = engine.compute_hcurves(request)

        missing_engine = sorted(self._expected_imt_keys(imts) - set(result.hcurves))
        if missing_engine:
            logger.warning(
                "Engine '%s' returned incomplete hcurves for (%.3f,%.3f) "
                "vs30=%.1f; missing %d IMTs. Skipping cache write.",
                engine.name, lat, lon, vs30, len(missing_engine))
            return result

        if use_cache:
            # Store in L1 first (persistent across server restarts)
            if self._cache is not None:
                self._cache.put(lat, lon, vs30, imts, result, knobs=cache_knobs)

            # Store in L0 (fastest hits for this session)
            if self._session_store is not None:
                self._session_store.put(
                    lat, lon, vs30, imts, result, knobs=cache_knobs)

        return result

    # compute_spectrum

    def compute_spectrum(
        self,
        lat:            float,
        lon:            float,
        vs30:           float,
        return_period:  float  = 475.0,
        include_pgv:    bool   = False,
        n_asm:          Optional[int] = None,
        n_fsm:          Optional[int] = None,
        gmpe_mode:      Optional[str] = None,
        progress_fn:    Optional[Callable] = None,
        engine_name:    Optional[str]      = None,
    ) -> dict:
        """Response spectrum (SA, SD, PGV) at a return period."""
        from psha_engine import hazard_to_level, derive_sd_curves
        from config import SA_PERIODS, PGV_LEVELS
        from openquake.hazardlib.imt import PGA, PGV, SA

        imts   = ["PGA", "SA"] + (["PGV"] if include_pgv else [])
        result = self.compute_hazard_curve(
            lat, lon, vs30, imts,
            n_asm=n_asm, n_fsm=n_fsm, gmpe_mode=gmpe_mode,
            progress_fn=progress_fn, engine_name=engine_name,
        )
        hc = result.hcurves

        pga_rates = hc.get(str(PGA()))
        pga_val   = hazard_to_level(pga_rates, return_period) if pga_rates is not None else 0.0
        pga_val   = round(pga_val, 5)
        sa_g      = {"PGA": pga_val}
        sd_cm     = {}

        sd_dict = derive_sd_curves(hc)
        for T in SA_PERIODS:
            sa_rates = hc.get(str(SA(T)))
            sa_val   = hazard_to_level(sa_rates, return_period) if sa_rates is not None else 0.0
            sa_g[f"SA({T}s)"] = round(sa_val, 5)
            sd_key = f"SD({T}s)"
            if sd_key in sd_dict:
                sd_levels, sd_rates = sd_dict[sd_key]
                sd_cm[sd_key] = round(
                    hazard_to_level(sd_rates, return_period, levels=sd_levels), 4)

        spectrum = {
            "PGA_g"     : pga_val,
            "SA_g"      : sa_g,
            "SD_cm"     : sd_cm,
            "n_used"    : result.n_used,
            "n_total"   : result.n_total,
            "engine"    : result.engine_name,
            "from_cache": result.from_cache,
        }
        if include_pgv and str(PGV()) in hc:
            spectrum["PGV_cm_s"] = round(
                hazard_to_level(hc[str(PGV())], return_period, levels=PGV_LEVELS), 3)
        return spectrum

    # compute_scenario

    def compute_scenario(
        self,
        mag:         float,
        R:           float,
        vs30:        float,
        trt:         str = "Active Shallow Crust",
        engine_name: Optional[str]  = None,
        region_cfg:  Optional[dict] = None,
    ) -> dict:
        """Deterministic scenario ground motion for a (M, R, Vs30) rupture."""
        # Default to main-region config; caller should pass region_cfg for non-European sites
        _region_cfg = region_cfg if region_cfg is not None else get_region_config(48.0, 16.0)
        _trt_map = {k.lower(): k for k in get_trt_distances(_region_cfg)}
        trt_norm  = _trt_map.get(trt.strip().lower(), trt)

        engine = self._get_engine(engine_name)
        if not engine.supports_scenario():
            raise ValueError(
                f"Engine '{engine.name}' does not support scenario computation.")
        return engine.compute_scenario_spectrum(mag, R, vs30, trt_norm,
                                                region_cfg=region_cfg)

    # disaggregate

    def disaggregate(
        self,
        lat:          float,
        lon:          float,
        vs30:         float,
        imt:          str,
        return_period: float,
        progress_fn:  Optional[Callable] = None,
    ) -> dict:
        """M-R-ε disaggregation at the hazard level for return_period."""
        import re
        from psha_engine import _disaggregate, hazard_to_level
        from openquake.hazardlib.imt import PGA, SA as OQ_SA

        imts      = ["PGA"] if imt.upper() == "PGA" else ["PGA", "SA"]
        hc_result = self.compute_hazard_curve(
            lat, lon, vs30, imts, progress_fn=progress_fn)
        hc = hc_result.hcurves

        if imt.upper() == "PGA":
            imt_key = str(PGA())
        else:
            imt_norm = re.sub(r"SA\(([\d.]+)s?\)", r"SA(\1)", imt,
                              flags=re.IGNORECASE)
            m = re.search(r"SA\(([\d.]+)\)", imt_norm)
            if m:
                imt_key = str(OQ_SA(float(m.group(1))))
            else:
                raise ValueError(f"Unrecognised IMT '{imt}'. Expected 'PGA' or 'SA(T)'.")

        rates = hc.get(imt_key)
        if rates is None:
            raise ValueError(
                f"No hazard curve for IMT '{imt}'. Available: {list(hc)}")

        target_level = hazard_to_level(rates, return_period)
        return _disaggregate(lat, lon, vs30, imt_key, target_level,
                             progress_fn=progress_fn)

    # sample_event_catalog

    def sample_event_catalog(
        self,
        lat:         float,
        lon:         float,
        years:       float  = 10_000.0,
        engine_name: Optional[str] = None,
    ) -> dict:
        """Sample a stochastic event catalog. Requires EventBasedEngine."""
        engine = self._get_engine(engine_name)
        if engine.supports_event_catalog():
            return engine.sample_event_catalog(lat, lon, years)
        return {
            "note": (
                f"Engine '{engine.name}' does not support event catalog sampling. "
                "Register an EventBasedEngine to enable this capability."
            ),
            "lat": lat, "lon": lon, "years": years,
        }


# Module-level singleton — import this everywhere
kernel = HazardKernel()
