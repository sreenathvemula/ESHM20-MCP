"""
hazard_cache.py — Two-level hazard curve cache with spatial interpolation.

Architecture:
    User request
         ↓
    HazardCache          ← this module
         ↓ (miss)
    HazardKernel → PSHA engine

Cache key: (lat_rounded, lon_rounded, vs30_rounded, sorted_imts, knobs)
  - lat/lon rounded to grid_deg (default 0.1° ≈ 10 km at mid-latitudes)
  - vs30 snapped to nearest vs30_step (default 50 m/s)
  - imts sorted to ensure canonical key regardless of request order
  - knobs is a dict of every scientific knob that can change the result
    (e.g. n_asm, n_fsm, gmpe_mode); two calls with different knob values
    never share a cache entry

Two cache levels:
  L1 — in-memory dict (fast, ephemeral, LRU-evicted at max_mem_entries)
  L2 — pickle files on disk under CACHE_DIR/hazard_cache/
  L3 — bilinear spatial interpolation across cached grid nodes

Spatial interpolation:
  If all 4 surrounding grid-aligned nodes are cached, hazard curves at the
  exact requested site are interpolated in log-space.  Annual exceedance rates
  vary smoothly on a log scale over ~10 km; log-linear interpolation is
  standard practice in hazard map generation.

Wiring:
    from hazard_cache import cache
    from hazard_kernel import kernel
    kernel.set_cache(cache)       # called once at server startup

Public API:
  cache                              — module-level singleton
  HazardCache(cache_dir, ...)
    .get(lat, lon, vs30, imts, knobs=None)         -> HazardResult | None
    .put(lat, lon, vs30, imts, result, knobs=None)
    .clear()
    .stats()                         -> dict
    .precompute_grid(...)            -> dict
"""

from __future__ import annotations

import hashlib
import logging
import math
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from config import CACHE_DIR

logger = logging.getLogger(__name__)

_DEFAULT_GRID_DEG  = 0.1    # spatial grid resolution (~10 km)
_DEFAULT_VS30_STEP = 50.0   # Vs30 quantisation (m/s)
_DEFAULT_MAX_MEM   = 512    # max in-memory entries before LRU eviction


def _round(v: float, step: float) -> float:
    """Round v to the nearest multiple of step."""
    return round(round(v / step) * step, 8)


def _knobs_token(knobs: Optional[dict]) -> str:
    if not knobs:
        return ""
    items = sorted((k, v) for k, v in knobs.items() if v is not None)
    return ";".join(f"{k}={v}" for k, v in items)


def _build_key(lat: float, lon: float, vs30: float,
               imts: list, knobs: Optional[dict],
               grid_deg: float, vs30_step: float) -> str:
    """
    Build a deterministic, human-readable cache key.
    Structure: <md5_prefix>_<lat>_<lon>_<vs30>_<imts>_<knobs>
    """
    lat_r  = _round(lat,  grid_deg)
    lon_r  = _round(lon,  grid_deg)
    vs30_r = _round(vs30, vs30_step)
    imts_s = ",".join(sorted(str(i) for i in imts))
    knob_s = _knobs_token(knobs)
    # raw uses | for md5 hashing (preserves key uniqueness)
    raw    = f"{lat_r}|{lon_r}|{vs30_r}|{imts_s}|{knob_s}"
    prefix = hashlib.md5(raw.encode()).hexdigest()[:12]
    # safe uses _ separators — legal on Windows, macOS, Linux
    safe = (raw
            .replace("|",  "_")
            .replace("/",  "-")
            .replace("\\", "-")
            .replace(":",  "-")
            .replace("*",  "-")
            .replace("?",  "-")
            .replace('"',  "-")
            .replace("<",  "-")
            .replace(">",  "-")
            .replace(" ",  ""))
    return f"{prefix}_{safe}"


class HazardCache:
    """
    Two-level cache (memory + disk) for HazardResult objects.

    Parameters
    ----------
    cache_dir : Path, optional
        Root directory for disk cache.  Defaults to CACHE_DIR/hazard_cache.
    grid_deg : float
        Spatial resolution for coordinate rounding (degrees).
    vs30_step : float
        Vs30 quantisation step (m/s).
    max_mem_entries : int
        Maximum in-memory entries; oldest is evicted when limit is reached.
    """

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        grid_deg:  float          = _DEFAULT_GRID_DEG,
        vs30_step: float          = _DEFAULT_VS30_STEP,
        max_mem_entries: int      = _DEFAULT_MAX_MEM,
    ):
        self._dir = Path(cache_dir or CACHE_DIR) / "hazard_cache"
        self._dir.mkdir(parents=True, exist_ok=True)
        self.grid_deg        = grid_deg
        self.vs30_step       = vs30_step
        self.max_mem_entries = max_mem_entries

        self._mem: dict   = {}   # key → HazardResult  (insertion-ordered)
        self._hits        = 0
        self._misses      = 0

        logger.info(
            f"HazardCache ready — dir={self._dir} "
            f"grid={grid_deg}° vs30_step={vs30_step} m/s"
        )

    # Internal helpers
    def _key(self, lat, lon, vs30, imts, knobs) -> str:
        return _build_key(lat, lon, vs30, imts, knobs,
                          self.grid_deg, self.vs30_step)

    def _disk_path(self, key: str) -> Path:
        return self._dir / f"{key}.pkl"

    def _disk_load(self, key: str):
        p = self._disk_path(key)
        if not p.exists():
            return None
        try:
            with p.open("rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.warning(f"Disk cache load failed ({key}): {e}")
            p.unlink(missing_ok=True)
            return None

    def _disk_save(self, key: str, result) -> None:
        try:
            with self._disk_path(key).open("wb") as f:
                pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            logger.warning(f"Disk cache save failed ({key}): {e}")

    def _evict(self) -> None:
        """FIFO eviction when memory limit is reached."""
        if len(self._mem) >= self.max_mem_entries:
            oldest = next(iter(self._mem))
            del self._mem[oldest]

    def _make_safe_copy(self, result):
        """Return a shallow copy of result with a new hcurves dict (prevents caller mutations from corrupting cache)."""
        from hazard_kernel import HazardResult
        return HazardResult(
            hcurves     = dict(result.hcurves),
            n_used      = result.n_used,
            n_total     = result.n_total,
            engine_name = result.engine_name,
            from_cache  = result.from_cache,
        )

    # Public interface

    def get(self, lat: float, lon: float, vs30: float,
            imts: list, knobs: Optional[dict] = None):
        """
        Look up a HazardResult.  Search order: memory → disk → interpolation.
        Returns HazardResult with from_cache=True, or None on total miss.
        """
        key = self._key(lat, lon, vs30, imts, knobs)

        # L1: memory
        if key in self._mem:
            self._hits += 1
            result = self._mem.pop(key)      # remove then re-insert → LRU promotion
            self._mem[key] = result
            result = self._make_safe_copy(result)
            result.from_cache = True
            return result

        # L2: disk
        result = self._disk_load(key)
        if result is not None:
            self._hits += 1
            self._evict()
            self._mem[key] = result
            result = self._make_safe_copy(result)
            result.from_cache = True
            return result

        # L3: spatial interpolation from surrounding grid nodes
        interp = self._interpolate(lat, lon, vs30, imts, knobs)
        if interp is not None:
            self._hits += 1
            self._evict()
            self._mem[key] = interp
            return interp

        self._misses += 1
        return None

    def put(self, lat: float, lon: float, vs30: float,
            imts: list, result, knobs: Optional[dict] = None) -> None:
        """
        Store a HazardResult in memory and on disk.

        Skips eviction when the key already exists in memory to avoid
        shrinking the cache on updates.
        """
        key = self._key(lat, lon, vs30, imts, knobs)
        if key not in self._mem:
            self._evict()
        self._mem[key] = result
        if not self._disk_path(key).exists():
            self._disk_save(key, result)

    def clear(self) -> None:
        """Wipe the in-memory cache and delete all disk pickle files."""
        self._mem.clear()
        for p in self._dir.glob("*.pkl"):
            p.unlink(missing_ok=True)
        self._hits = self._misses = 0
        logger.info("HazardCache cleared (memory + disk)")

    def stats(self) -> dict:
        """Return cache statistics."""
        disk_n = len(list(self._dir.glob("*.pkl")))
        total  = self._hits + self._misses
        return {
            "memory_entries"  : len(self._mem),
            "disk_entries"    : disk_n,
            "cache_hits"      : self._hits,
            "cache_misses"    : self._misses,
            "hit_rate_pct"    : round(100 * self._hits / total, 1) if total else 0.0,
            "grid_spacing_deg": self.grid_deg,
            "vs30_step_m_s"   : self.vs30_step,
            "cache_dir"       : str(self._dir),
        }

    # Spatial interpolation

    def _interpolate(self, lat: float, lon: float, vs30: float,
                     imts: list, knobs: Optional[dict]):
        """
        Bilinear interpolation of hazard curves from 4 surrounding grid nodes.

        Interpolation is done in log-space on annual exceedance rates:
            log(lambda_site) = sum_i w_i * log(lambda_i)
        which is equivalent to geometric weighted averaging, appropriate
        because hazard rates vary smoothly on a log scale over ~10 km.

        Returns None if any of the 4 surrounding corners is not cached.
        """
        from hazard_kernel import HazardResult

        dg    = self.grid_deg
        lat0  = _round(math.floor(lat / dg) * dg, dg)
        lon0  = _round(math.floor(lon / dg) * dg, dg)
        lat1  = _round(lat0 + dg, dg)
        lon1  = _round(lon0 + dg, dg)

        tol = 0.05 * dg
        corners_grid = [(lat0, lon0), (lat0, lon1), (lat1, lon0), (lat1, lon1)]
        for clat, clon in corners_grid:
            if abs(lat - clat) < tol and abs(lon - clon) < tol:
                return None

        corners = [
            (lat0, lon0),   # bottom-left
            (lat1, lon0),   # top-left
            (lat0, lon1),   # bottom-right
            (lat1, lon1),   # top-right
        ]
        results = []
        for clat, clon in corners:
            r = self._load_corner(clat, clon, vs30, imts, knobs)
            if r is None:
                return None
            results.append(r)

        wx = (lon - lon0) / dg
        wy = (lat - lat0) / dg
        weights = [
            (1 - wx) * (1 - wy),
            (1 - wx) * wy,
            wx       * (1 - wy),
            wx       * wy,
        ]

        all_imt_keys: set = set()
        for r in results:
            all_imt_keys.update(r.hcurves)

        interp_hc: dict = {}
        for imt_str in all_imt_keys:
            log_sum = None
            valid   = True
            for wi, r in zip(weights, results):
                curve = r.hcurves.get(imt_str)
                if curve is None:
                    valid = False
                    break
                log_curve = np.log(np.clip(curve, 1e-30, None))
                log_sum   = wi * log_curve if log_sum is None else log_sum + wi * log_curve
            if valid and log_sum is not None:
                interp_hc[imt_str] = np.exp(log_sum)

        if not interp_hc:
            return None

        avg_n_used  = int(round(sum(r.n_used  for r in results) / 4))
        avg_n_total = int(round(sum(r.n_total for r in results) / 4))

        logger.debug(
            f"Interpolated hazard at ({lat:.4f},{lon:.4f}) "
            f"from {len(corners)} grid nodes"
        )

        return HazardResult(
            hcurves    = interp_hc,
            n_used     = avg_n_used,
            n_total    = avg_n_total,
            engine_name= results[0].engine_name,
            from_cache = True,
        )

    def _load_corner(self, lat: float, lon: float, vs30: float,
                     imts: list, knobs: Optional[dict]):
        """Load a single grid-corner result from memory or disk."""
        key = self._key(lat, lon, vs30, imts, knobs)
        if key in self._mem:
            return self._mem[key]
        return self._disk_load(key)

    # Precompute a hazard grid

    def precompute_grid(
        self,
        lat_min: float, lat_max: float,
        lon_min: float, lon_max: float,
        vs30: float,
        imts: list,
        knobs: Optional[dict] = None,
        progress_cb=None,
    ) -> dict:
        """
        Pre-populate the cache for a rectangular grid of sites.

        This enables spatial interpolation for all interior points.
        """
        from hazard_kernel import kernel

        if lat_min >= lat_max or lon_min >= lon_max:
            raise ValueError(
                f"Invalid bounding box: lat [{lat_min}, {lat_max}], "
                f"lon [{lon_min}, {lon_max}]. min must be strictly less than max."
            )

        dg   = self.grid_deg
        lats = np.arange(
            _round(lat_min, dg),
            _round(lat_max, dg) + dg / 2,
            dg,
        )
        lons = np.arange(
            _round(lon_min, dg),
            _round(lon_max, dg) + dg / 2,
            dg,
        )

        total     = len(lats) * len(lons)
        computed  = 0
        cached    = 0
        done      = 0

        knobs = knobs or {}

        for lat in lats:
            for lon in lons:
                done += 1
                key  = self._key(float(lat), float(lon), vs30, imts, knobs)
                if key in self._mem or self._disk_path(key).exists():
                    cached += 1
                    if progress_cb:
                        progress_cb(done, total, float(lat), float(lon))
                    continue

                result = kernel.compute_hazard_curve(
                    float(lat), float(lon), vs30, imts,
                    use_cache=False,
                    **{k: v for k, v in knobs.items()
                       if k in ("n_asm", "n_fsm", "gmpe_mode")},
                )
                self.put(float(lat), float(lon), vs30, imts, result, knobs=knobs)
                computed += 1

                if progress_cb:
                    progress_cb(done, total, float(lat), float(lon))

        logger.info(
            f"Grid pre-computation complete: "
            f"{computed} computed, {cached} already cached, "
            f"{total} total nodes"
        )
        return {
            "grid_nodes_total"    : total,
            "computed"            : computed,
            "already_cached"      : cached,
            "grid_spacing_deg"    : dg,
            "bounding_box"        : {
                "lat_min": float(lats[0]),  "lat_max": float(lats[-1]),
                "lon_min": float(lons[0]),  "lon_max": float(lons[-1]),
            },
        }


# Module-level singleton (import this everywhere)
cache = HazardCache()
