"""
psha_engine.py — Low-latency classical PSHA engine backed by openquake.hazardlib.

Hazard mode
-----------
run_fast(lat, lon, vs30, imts, progress_fn=None, n_asm=None, n_fsm=None,
         gmpe_mode=None)
    Approximate-mean PSHA. Top-N_ASM ASM + top-N_FSM FSM LT branches
    (defaults FAST_N_ASM=3, FAST_N_FSM=2) with primary area/fault files
    rescaled so each family sums to 0.5. Shared files (deep, volcanic,
    interface, twingr, ssm) are loaded once at their aggregated LT-weight.

    GMPE variants (FAST_GMPE_MODE; argument ``gmpe_mode`` overrides the global):
      "1" — highest-weight (central) GMPE branch per active TRT (1 call)
      "3" — 3-branch Gauss-Hermite weighted mean per TRT (3 calls; default)
      "5" — full 5-point Gauss-Hermite mean on the sigma_mu axis (5 calls);
            restores the two outer +/-2.857 sigma_mu nodes that "3" drops,
            cutting the low bias at wide-spread TRTs (Vrancea, Craton)

    area_disc=20 km. Returned curve is ``fast_approx_mean``.

Site amplification
------------------
``vs30`` is propagated directly to the GMPE site context. KothaEtAl2020ESHM20
includes a built-in site amplification term (Kotha et al. 2022), so running at
the actual site Vs30 produces amplified surface-level hazard automatically.

    Bedrock hazard : run at vs30 = VS30_BEDROCK (800 m/s)
    Surface hazard : run at vs30 = actual site Vs30

Supported IMs
-------------
    "PGA" → PGA in g
    "PGV" → Peak Ground Velocity in cm/s (KothaEtAl2020ESHM20 supports PGV)
    "SA"  → SA(T) in g at periods in SA_PERIODS
              T ≤ 0.5 s : 80 levels [0.001, 4.0] g
              T > 0.5 s : 100 levels [0.0001, 4.0] g (extended floor)
    "SD"  → Spectral Displacement in cm, derived from SA:
              SD(T) [cm] = SA(T)[g] × 980.665 [cm/s²] × (T / 2π)²

Public API
----------
run_fast(lat, lon, vs30, imts, progress_fn=None, n_asm=None, n_fsm=None,
         gmpe_mode=None)
compute_cms(lat, lon, vs30, T_star, return_period, progress_fn, hcurves)
hazard_to_level(annual_exc, return_period, levels)
derive_sd_curves(hcurves)
baker_jayaram_2008(T1, T2)
instantiate_gsim(gsim_str)
merge_source_branches(source_branches)

Returns (hcurves, n_used, n_total)
    hcurves : dict {imt_str: np.ndarray shape (n_levels,)} annual exceedance rates
    n_used  : int unique sources after distance screening
    n_total : int raw source entries across all branches
"""

import logging
import math
import importlib
import re
import time

import numpy as np
# Force serial OQ execution before any OQ workers spin up. Multiprocessing
# overhead (forking + pickling site/source contexts) dominates runtime for
# the small jobs we issue (one site, ~30 sources).
import os as _os
_os.environ.setdefault("OQ_DISTRIBUTE", "no")
from openquake.hazardlib.calc.hazard_curve import calc_hazard_curves
from openquake.hazardlib.calc.filters import (
    SourceFilter,
    IntegrationDistance,
    MINMAG as _OQ_MINMAG,
    MAXMAG as _OQ_MAXMAG,
)
from openquake.hazardlib.geo import Point
from openquake.hazardlib.gsim.base import GMPE
from openquake.hazardlib.imt import PGA, PGV, SA
from openquake.hazardlib.site import Site, SiteCollection
from openquake.hazardlib.source import AreaSource
from config import (
    PGA_LEVELS, PGV_LEVELS, POINT_SOURCE_DISTANCE, SA_LEVELS_LONG, get_sa_levels,
    SA_PERIODS, get_trt_distances, MAXDIST_KM, TRUNCATION_LV,
    VS30_BEDROCK, get_region_config, FAST_GMPE_MODE,
    INVESTIGATION_TIME, get_official_setting,
)
from source_loader import (
    get_gmpe_lt, get_source_branches,
    resolve_gmpe_branches,
)
from site_model import get_site_params

logger = logging.getLogger(__name__)

# ── GSIM registry ─────────────────────────────────────────────────────────────
_GSIM_REG = None
_GSIM_NAME_ALIASES = {
    "AbrahamsonEtAl2016SInter": "AbrahamsonEtAl2015SInter",
    "AbrahamsonEtAl2016SSlab":  "AbrahamsonEtAl2015SSlab",
}

# Cache of instantiated GMPE objects keyed by exact gsim_str.
# Reuses parsed parameter blocks across repeated per-TRT calls.
_GSIM_INSTANCE_CACHE: dict = {}


def _gsim_registry():
    global _GSIM_REG
    if _GSIM_REG is not None:
        return _GSIM_REG
    try:
        from openquake.hazardlib.gsim import get_available_gsims
        _GSIM_REG = get_available_gsims()
        logger.info(f"GSIM registry: {len(_GSIM_REG)} models")
    except Exception:
        _GSIM_REG = {}
        for mod_name in ("kotha_2020", "abrahamson_2016", "atkinson_boore_2006",
                         "zhao_2006", "youngs_1997", "eshm20_craton",
                         "bchydro_2016_epistemic", "lanzano_luzi_2019"):
            try:
                mod = importlib.import_module(f"openquake.hazardlib.gsim.{mod_name}")
                for name in dir(mod):
                    obj = getattr(mod, name)
                    try:
                        if isinstance(obj, type) and issubclass(obj, GMPE) and obj is not GMPE:
                            _GSIM_REG[name] = obj
                    except TypeError:
                        pass
            except ImportError:
                pass
    return _GSIM_REG


def instantiate_gsim(gsim_str):
    """
    Parse 'ClassName[key=val,dl2l.PGA=-0.3,dl2l.SA(0.1)=-0.5]'
    and return a GMPE instance.

    Dotted-prefix keys are grouped into dict kwargs:
        dl2l.PGA=-0.305  →  dl2l={"PGA": -0.305, ...}
        c3.SA(0.1)=0.01  →  c3={"SA(0.1)": 0.01, ...}

    Cached by exact gsim_str so repeated per-TRT calls share one
    GMPE object (and the GMPE's coefficient tables stay warm).

    Raises ValueError if class not found.
    """
    cached = _GSIM_INSTANCE_CACHE.get(gsim_str)
    if cached is not None:
        return cached

    if "[" in gsim_str:
        cls_name, param_str = gsim_str.rstrip("]").split("[", 1)
        params = {}
        dict_params = {}
        for part in param_str.split(","):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            k = k.strip()
            v = v.strip()
            if "." in k:
                dot_pos = k.index(".")
                section  = k[:dot_pos]
                imt_key  = k[dot_pos + 1:]
                if section not in dict_params:
                    dict_params[section] = {}
                try:
                    dict_params[section][imt_key] = float(v)
                except ValueError:
                    dict_params[section][imt_key] = v
            else:
                try:
                    params[k] = float(v)
                except ValueError:
                    if v.startswith('"') and v.endswith('"'):
                        v = v[1:-1]
                    params[k] = v
        for section, kv in dict_params.items():
            params[section] = kv
    else:
        cls_name, params = gsim_str.strip(), {}

    registry = _gsim_registry()
    cls = registry.get(cls_name)
    if cls is None:
        cls = registry.get(_GSIM_NAME_ALIASES.get(cls_name, ""))
    if cls is None:
        raise ValueError(f"GSIM not in registry: {cls_name}")
    try:
        inst = cls(**params)
    except Exception as e:
        raise ValueError(f"GSIM {gsim_str!r} instantiation failed: {e}") from e
    _GSIM_INSTANCE_CACHE[gsim_str] = inst
    return inst


# ── IMT list builder ──────────────────────────────────────────────────────────
def _build_imtls(imts):
    """
    Build OQ imtls dict from a list of IM type strings.
    imts may contain: "PGA", "PGV", "SA", "SD" (SD is derived post-hoc from SA)

    ALL SA periods use SA_LEVELS_LONG (100 levels, 0.0001–4.0 g) — a single
    uniform level array shared by every SA(T).

    WHY uniform SA_LEVELS_LONG for all periods:
    OQ's calc_hazard_curves requires every IMT in a single imtls dict to
    share the same number of levels. SA_LEVELS_LONG (0.0001–4.0 g, 100
    pts) is used because:
      - Low floor (0.0001 g) captures long-period hazard at low-seismicity
        sites where SA(1s)@475yr can be < 0.001 g.
      - 100 levels gives adequate resolution for log-log interpolation at
        both extremes of the hazard curve.
    """
    d = {}
    needs_sa = False
    for im in imts:
        im = im.upper()
        if im == "PGA":
            d[str(PGA())] = list(PGA_LEVELS)
        elif im == "PGV":
            d[str(PGV())] = list(PGV_LEVELS)
        elif im in ("SA", "SD"):
            needs_sa = True
    if needs_sa:
        for T in SA_PERIODS:
            d[str(SA(T))] = list(SA_LEVELS_LONG)
    return d


# ── SD derivation ─────────────────────────────────────────────────────────────
def derive_sd_curves(hcurves):
    """
    Derive Spectral Displacement hazard curves from SA curves.
    SD(T) = SA(T) [g] × 980.665 [cm/s²] × (T / 2π)² [cm]

    Uses SA_LEVELS_LONG (uniform for all SA periods) so that the SD level
    array matches the IM levels actually used in the hazard calculation.
    Returns {sd_key: (sd_levels, annual_rates)} for each period.
    """
    import re
    sd_curves = {}
    sa_pattern = re.compile(r"SA\((\d+\.?\d*)\)")
    for key, rates in hcurves.items():
        m = sa_pattern.match(key)
        if m:
            T = float(m.group(1))
            factor    = 980.665 * (T / (2 * math.pi)) ** 2
            sa_lvls   = SA_LEVELS_LONG
            sd_levels = sa_lvls * factor
            sd_key    = f"SD({T}s)"
            sd_curves[sd_key] = (sd_levels, rates)
    return sd_curves


# ── Area-disc helpers ────────────────────────────────────────────────────────
def _fix_area_disc_for_small_polygons(by_trt: dict) -> dict:
    """
    Reduce area_discretization on any AreaSource whose polygon is smaller
    than the current discretization, preventing OQ's ValueError:
    "The area_source_discretization is too large (N km)".

    Root cause
    ----------
    OQ's polygon.discretize(disc) raises ValueError when the discretization
    step is larger than the polygon's minimum spatial extent. Some ESHM20
    area zones — particularly small Mediterranean and Craton zones — are
    narrower than the configured area_discretization.

    Fix
    ---
    For each AreaSource, estimate the minimum extent of its bounding box in
    km. If that extent is less than the current area_discretization, set
    area_discretization = max(min_extent × 0.45, 1.0) km, which guarantees
    at least one interior discretization point while staying safely below
    the polygon width.

    This function modifies sources IN PLACE.
    """
    for trt, sources in by_trt.items():
        for s in sources:
            if not isinstance(s, AreaSource):
                continue
            disc = getattr(s, "area_discretization", None)
            if disc is None or disc <= 0:
                continue
            lats = s.polygon.lats
            lons = s.polygon.lons
            if len(lats) < 2:
                continue
            mid_lat = float(sum(float(la) for la in lats) / len(lats))
            cos_lat = math.cos(math.radians(mid_lat))
            lat_ext = (float(max(float(la) for la in lats))
                       - float(min(float(la) for la in lats))) * 111.0
            lon_ext = (float(max(float(lo) for lo in lons))
                       - float(min(float(lo) for lo in lons))) * 111.0 * cos_lat
            min_ext = min(lat_ext, lon_ext)
            if min_ext > 0 and min_ext < disc:
                new_disc = max(round(min_ext * 0.45, 1), 1.0)
                logger.debug(
                    f"_fix_area_disc: '{s.source_id}' area_disc "
                    f"{disc:.1f} → {new_disc:.1f} km "
                    f"(polygon min_extent={min_ext:.1f} km)"
                )
                s.area_discretization = new_disc
    return by_trt


# Fallback sequence (km) tried on "area_source_discretization is too large".
# 20→15→10: each step roughly halves rupture count.
AREA_DISC_FALLBACK: list = [20.0, 15.0, 10.0]

_AREA_DISC_ERROR_MARKERS: tuple = ("area_source_discretization", "too large")


def _is_area_disc_error(exc: Exception) -> bool:
    """Return True if *exc* is OQ's polygon-too-small discretisation error."""
    msg = str(exc).lower()
    return all(m in msg for m in _AREA_DISC_ERROR_MARKERS)


def _reduce_area_disc_all(by_trt: dict, new_disc: float) -> None:
    """
    Set area_discretization = *new_disc* on every AreaSource in *by_trt*.
    Modifies sources in-place.
    """
    for sources in by_trt.values():
        for s in sources:
            if isinstance(s, AreaSource):
                s.area_discretization = new_disc


def _get_max_area_disc(by_trt: dict) -> float:
    """
    Return the maximum area_discretization currently set on any AreaSource
    in *by_trt*. Falls back to 35.0 if no AreaSource is found.
    """
    max_disc = 0.0
    for sources in by_trt.values():
        for s in sources:
            if isinstance(s, AreaSource):
                d = getattr(s, "area_discretization", 0.0)
                if d and d > max_disc:
                    max_disc = d
    return max_disc if max_disc > 0.0 else 35.0


# ── Core rate extractor ───────────────────────────────────────────────────────
def _extract_rates(curves, imt_str):
    """
    Extract PoE array from OQ calc_hazard_curves result.
    OQ ≥ 3.16 returns a structured numpy array; older versions returned a dict.
    """
    try:
        if hasattr(curves, "dtype") and imt_str in curves.dtype.names:
            poe = curves[imt_str][0]
        elif isinstance(curves, dict) and imt_str in curves:
            poe = curves[imt_str][0]
        else:
            return None
    except Exception:
        return None
    poe = np.clip(poe, 0.0, 1.0 - 1e-10)
    return -np.log(1.0 - poe)   # PoE-in-1-yr → annual rate


# ── Source-weight scaler ──────────────────────────────────────────────────────
def _scale_source_weight(src, weight):
    """
    Return a shallow-weight-scaled copy of a source by multiplying all MFD
    occurrence rates by weight. Used to merge branches before a single
    calc_hazard_curves call.

    We do NOT modify the original source — each branch may be reused across
    multiple site computations within the same server session.
    """
    import copy
    from openquake.hazardlib.mfd import TruncatedGRMFD, ArbitraryMFD

    s   = copy.copy(src)
    mfd = src.mfd
    if isinstance(mfd, TruncatedGRMFD):
        s.mfd = TruncatedGRMFD(
            min_mag   = mfd.min_mag,
            max_mag   = mfd.max_mag,
            bin_width = mfd.bin_width,
            a_val     = mfd.a_val + math.log10(weight),
            b_val     = mfd.b_val,
        )
    elif isinstance(mfd, ArbitraryMFD):
        s.mfd = ArbitraryMFD(
            magnitudes        = list(mfd.magnitudes),
            occurrence_rates  = [r * weight for r in mfd.occurrence_rates],
        )
    else:
        rates = mfd.get_annual_occurrence_rates()
        if rates:
            mags, occs = zip(*rates)
            s.mfd = ArbitraryMFD(list(mags), [r * weight for r in occs])
    return s


# ── per-TRT maximum_distance builder ───────────────────────────────
def _build_trt_max_dist(by_trt: dict, region_cfg: dict) -> dict:
    """Build a trt→distance(km) dict for calc_hazard_curves maximum_distance.

    Uses the region-specific TRT distance map from config.get_trt_distances()
    so that Iceland (all 200 km), main Europe (Deep=500, Volcanic=50, …) and
    SW Islands (Deep=600, Interface=300, …) all get their correct cutoffs.
    """
    trt_dist = get_trt_distances(region_cfg)
    return {trt: trt_dist.get(trt, MAXDIST_KM) for trt in by_trt}


def _build_src_filter(site_col, max_dist: dict) -> SourceFilter:
    """Wrap the site collection in a SourceFilter carrying per-TRT integration
    distances.

    calc_hazard_curves only applies maximum_distance via
    ``srcfilter.integration_distance(trt)`` and ONLY when its second argument
    is a SourceFilter (i.e. when ``sitecol is not srcfilter``). Passing a bare
    SiteCollection — as this engine did previously — makes OQ ignore the
    maximum_distance kwarg entirely and fall back to its internal ~1000 km
    default for EVERY TRT, silently discarding the ESHM20-official per-TRT
    cutoffs (Volcanic 50, Shallow 200, Craton 400, Interface 250, Inslab 300,
    Deep 500 km). Wrapping the sitecol here makes the cutoffs bite.
    """
    return SourceFilter(site_col, _make_integration_distance(max_dist))


def _make_integration_distance(max_dist: dict) -> IntegrationDistance:
    """Build an OQ IntegrationDistance (trt -> [(mag, dist), ...]) from a flat
    {trt: distance_km} dict. Suitable both as a SourceFilter argument and as a
    ContextMaker ``param['maximum_distance']`` (used by the disagg/CMS path).
    """
    idist = IntegrationDistance()
    for trt, dist in max_dist.items():
        d = float(dist)
        idist[trt] = [(_OQ_MINMAG, d), (_OQ_MAXMAG, d)]
    # IntegrationDistance.__missing__ requires a 'default' entry for any TRT
    # queried that is not explicitly listed; use the largest configured cutoff.
    if "default" not in idist:
        d = float(max(max_dist.values())) if max_dist else MAXDIST_KM
        idist["default"] = [(_OQ_MINMAG, d), (_OQ_MAXMAG, d)]
    return idist


def _gsim_supported_imts(gsim, imtls) -> list:
    """Return the subset of imtls keys whose IMT class the GSIM defines.

    A TRT's GMM may not define every requested IMT (e.g. BCHydroESHM20SSlab,
    the deep/Vrancea GMM, has no PGV). Passing an unsupported IMT to
    calc_hazard_curves makes the whole TRT call raise, which previously dropped
    the ENTIRE deep TRT — deleting its PGA/SA hazard and under-predicting
    Vrancea/subduction sites by ~4x whenever PGV was also requested. This lets
    callers compute only the IMTs each TRT supports.
    """
    try:
        sup = {c.__name__ for c in gsim.DEFINED_FOR_INTENSITY_MEASURE_TYPES}
    except Exception:
        return list(imtls)
    return [k for k in imtls if str(k).split("(")[0] in sup]


# ── _run_gmpe_branch ──────────────────────────────────────────────────────────
def _run_gmpe_branch(by_trt_sources, site_col, imtls, trt_gmpe_map,
                     region_cfg: dict):
    """
    Run calc_hazard_curves for all TRTs in trt_gmpe_map.
    Returns {imt_str: annual_rate_array} accumulated across all TRTs.

    Strategy
    --------
    Attempt a single combined call (all TRTs together) — fastest path.
    If that fails (e.g. a ComplexFaultSource geometry error from one TRT
    poisons the whole call), fall back to per-TRT calls so that a single
    bad source type does not zero-out every other TRT's contribution.

    Both paths wrap the site collection in a SourceFilter (via
    _build_src_filter) so OQ's ContextMaker actually applies the
    ESHM20-official per-TRT distance cutoffs. Passing a bare SiteCollection
    (the previous behaviour) caused OQ to silently ignore the cutoffs and use
    its internal ~1000 km default for every TRT.
    """
    acc = {imt: np.zeros(len(imtls[imt])) for imt in imtls}

    # Build gsim_by_trt, logging each TRT→GMPE mapping
    gsim_by_trt = {}
    for trt_str in by_trt_sources:
        gsim_str = trt_gmpe_map.get(trt_str)
        if gsim_str is None:
            logger.warning(
                f"_run_gmpe_branch: no GMPE mapped for TRT '{trt_str}' "
                f"({len(by_trt_sources[trt_str])} sources) — TRT skipped"
            )
            continue
        try:
            gsim_by_trt[trt_str] = instantiate_gsim(gsim_str)
            logger.debug(
                f"  TRT '{trt_str}' → GMPE '{gsim_str}' "
                f"({len(by_trt_sources[trt_str])} sources)"
            )
        except ValueError as e:
            logger.warning(
                f"_run_gmpe_branch: GSIM '{gsim_str}' instantiation failed "
                f"for TRT '{trt_str}': {e} — TRT skipped"
            )

    if not gsim_by_trt:
        raise RuntimeError(
            f"No valid GSIM could be instantiated for any active TRT. "
            f"Active TRTs: {list(by_trt_sources.keys())} "
            f"GMPE map: {trt_gmpe_map}"
        )

    trt_gmpe_log = "  ".join(
        f"{trt}→{type(gsim).__name__}"
        for trt, gsim in sorted(gsim_by_trt.items())
    )
    logger.info(f"_run_gmpe_branch TRT→GMPE: {trt_gmpe_log}")

    all_sources = []
    for trt_str in gsim_by_trt:
        all_sources.extend(by_trt_sources[trt_str])
    if not all_sources:
        return acc

    max_dist = _build_trt_max_dist(by_trt_sources, region_cfg)
    _region_key  = (region_cfg or {}).get("REGION", "main")
    _trunc       = float(get_official_setting(_region_key, "truncation_level",   TRUNCATION_LV)   or TRUNCATION_LV)
    _inv_time    = float(get_official_setting(_region_key, "investigation_time", INVESTIGATION_TIME) or INVESTIGATION_TIME)
    _ps_dist     = float(get_official_setting(_region_key, "pointsource_distance",
                                          POINT_SOURCE_DISTANCE)                               or POINT_SOURCE_DISTANCE)

    # Per-TRT supported IMTs. A TRT's GMM may not define every requested IMT
    # (the deep BCHydroESHM20SSlab GMM has no PGV). The combined fast path
    # requires every active GSIM to support every IMT; otherwise we go per-TRT
    # and compute only each TRT's supported IMTs, so an unsupported IMT skips
    # that IMT for that TRT instead of dropping the whole TRT.
    trt_imts = {trt: _gsim_supported_imts(g, imtls) for trt, g in gsim_by_trt.items()}
    _all_support_all = all(len(v) == len(imtls) for v in trt_imts.values())

    # Attempt 1: single combined call (fast path) — only when every TRT's GMM
    # supports every requested IMT.
    combined_err = None
    if _all_support_all:
        try:
            # NB: maximum_distance MUST be supplied via a SourceFilter (not the
            # maximum_distance= kwarg, which calc_hazard_curves silently ignores).
            # pointsource_distance is not consumed by calc_hazard_curves either,
            # so point sources are evaluated in full (accurate, not collapsed).
            srcfilter = _build_src_filter(site_col, max_dist)
            curves = calc_hazard_curves(
                all_sources, srcfilter, imtls,
                gsim_by_trt,
                truncation_level    = _trunc,
                investigation_time  = _inv_time,
            )
            for imt_str in imtls:
                rates = _extract_rates(curves, imt_str)
                if rates is not None:
                    acc[imt_str] += rates
            return acc
        except Exception as err:
            combined_err = err
            logger.warning(
                f"calc_hazard_curves combined call failed: {combined_err} "
                f"— retrying per-TRT to isolate the bad source type"
            )
        if _is_area_disc_error(combined_err):
            raise combined_err
    else:
        _unsup = {t: sorted(set(imtls) - set(v)) for t, v in trt_imts.items() if len(v) != len(imtls)}
        logger.info(
            f"Per-TRT IMT support differs (unsupported per TRT: {_unsup}); "
            f"using per-TRT calls so unsupported IMTs skip only their own TRT."
        )

    # Attempt 2: per-TRT calls (fault-isolation fallback)
    any_succeeded = False
    failed_trts   = []
    for trt_str, gsim_inst in gsim_by_trt.items():
        trt_sources = by_trt_sources[trt_str]
        if not trt_sources:
            continue
        # Only the IMTs this TRT's GMM defines (e.g. deep GMM has no PGV).
        sub_keys = trt_imts.get(trt_str) or list(imtls)
        if not sub_keys:
            continue
        sub_imtls = {k: imtls[k] for k in sub_keys}
        _td = get_trt_distances(region_cfg)
        trt_max_dist = {trt_str: _td.get(trt_str, MAXDIST_KM)}
        try:
            trt_srcfilter = _build_src_filter(site_col, trt_max_dist)
            curves = calc_hazard_curves(
                trt_sources, trt_srcfilter, sub_imtls,
                {trt_str: gsim_inst},
                truncation_level   = _trunc,
                investigation_time = _inv_time,
            )
            for imt_str in sub_imtls:
                rates = _extract_rates(curves, imt_str)
                if rates is not None:
                    acc[imt_str] += rates
            any_succeeded = True
            logger.info(
                f"  Per-TRT call succeeded: '{trt_str}' "
                f"({len(trt_sources)} sources, {len(sub_imtls)}/{len(imtls)} IMTs)"
            )
        except Exception as trt_err:
            # Preserve the area-disc retry path (handled by the caller).
            if _is_area_disc_error(trt_err):
                raise
            failed_trts.append(trt_str)
            logger.error(
                f"  Per-TRT call FAILED: '{trt_str}' "
                f"({len(trt_sources)} sources): {trt_err}",
                exc_info=True,
            )

    if not any_succeeded:
        raise RuntimeError(
            f"calc_hazard_curves failed for every TRT. "
            f"Original error: {combined_err} "
            f"Failed TRTs: {failed_trts}"
        )
    if failed_trts:
        logger.warning(
            f"Per-TRT fallback: {len(gsim_by_trt) - len(failed_trts)} TRTs "
            f"succeeded, {len(failed_trts)} failed and were excluded: {failed_trts}. "
            f"Hazard from failed TRTs is missing — results may be underestimated."
        )
    return acc


# ── _run_gmpe_branch_with_retry ───────────────────────────────────────────────
def _run_gmpe_branch_with_retry(
    by_trt: dict,
    site_col,
    imtls: dict,
    trt_gmpe_map: dict,
    region_cfg: dict,
) -> dict:
    """
    Drop-in wrapper for ``_run_gmpe_branch(...)`` that adds an automatic retry
    loop for the OQ error:

        ValueError: The area_source_discretization is too large (N km)

    *initial_disc* is derived dynamically from the actual area_discretization
    set on the sources in *by_trt* (via _get_max_area_disc). This guarantees
    the retry sequence starts from the REAL disc value rather than a hardcoded
    default that would cause the first retry step to repeat the same failing
    value.

    Retry sequence: AREA_DISC_FALLBACK values strictly smaller than initial_disc.
    Any non-disc exception is re-raised immediately (unchanged behaviour).
    If every fallback value is exhausted, a RuntimeError wraps the last error.
    """
    initial_disc: float = _get_max_area_disc(by_trt)

    _saved_err = None
    try:
        return _run_gmpe_branch(by_trt, site_col, imtls, trt_gmpe_map, region_cfg)
    except Exception as _e:
        if not _is_area_disc_error(_e):
            raise
        _saved_err = _e

    logger.warning(
        f"area_source_discretization too large at {initial_disc:.0f} km — "
        f"starting auto-retry sequence {AREA_DISC_FALLBACK}"
    )

    last_err = _saved_err
    for disc in AREA_DISC_FALLBACK:
        if disc >= initial_disc:
            continue
        _reduce_area_disc_all(by_trt, disc)
        logger.warning(f"area_disc retry: all AreaSources → {disc:.0f} km")

        _retry_err = None
        try:
            result = _run_gmpe_branch(by_trt, site_col, imtls, trt_gmpe_map, region_cfg)
            logger.info(
                f"area_disc retry succeeded at {disc:.0f} km "
                f"(original {initial_disc:.0f} km was too large)"
            )
            return result
        except Exception as _re:
            if not _is_area_disc_error(_re):
                raise
            _retry_err = _re
            last_err   = _retry_err
            logger.warning(f"area_disc retry at {disc:.0f} km still failed: {last_err}")

    raise RuntimeError(
        f"area_source_discretization auto-retry exhausted all fallbacks "
        f"{AREA_DISC_FALLBACK}. Last error: {last_err}"
    ) from last_err


# ── merge_source_branches ─────────────────────────────────────────────────────
def merge_source_branches(source_branches: list) -> tuple:
    """
    Merge (label, sources, weight) branches into {trt: [src, ...]} with
    source deduplication and MFD weight-scaling.

    Vectorised rate accumulation
    ----------------------------
    Occurrence rates are accumulated using numpy:
        accumulated[mag_index] += rate * weight
    for all (new_mag, rate) pairs in the incoming scaled source.
    This is 5–20× faster than a per-magnitude Python dict loop for long
    ArbitraryMFD vectors (e.g. ESHM20 smoothed-seismicity, 30–50 bins).

    For TruncatedGRMFD the a-value shift (log10(weight)) is used — no
    numpy needed there.

    Returns
    -------
    bytrt   : dict {trt: [OQ source, ...]}
    nused   : int unique sources after dedup
    ntotal  : int raw source count across all branches
    """
    from openquake.hazardlib.mfd import ArbitraryMFD, TruncatedGRMFD
    from openquake.hazardlib.mfd.multi_mfd import MultiMFD
    import copy

    merged: dict = {}
    ntotal = 0

    for _label, near_srcs, src_wt in source_branches:
        ntotal += len(near_srcs)
        for s in near_srcs:
            trt = s.tectonic_region_type
            sid = s.source_id
            mfd = s.mfd

            trt_dict = merged.setdefault(trt, {})

            # Scale incoming source
            scaled = copy.copy(s)
            if isinstance(mfd, TruncatedGRMFD):
                scaled.mfd = TruncatedGRMFD(
                    min_mag   = mfd.min_mag,
                    max_mag   = mfd.max_mag,
                    bin_width = mfd.bin_width,
                    a_val     = mfd.a_val + math.log10(src_wt),
                    b_val     = mfd.b_val,
                )
            elif isinstance(mfd, ArbitraryMFD):
                occs = np.asarray(mfd.occurrence_rates, dtype=np.float64) * src_wt
                scaled.mfd = ArbitraryMFD(list(mfd.magnitudes), occs.tolist())
            elif isinstance(mfd, MultiMFD):
                new_rates = [[r * src_wt for r in sub]
                             for sub in mfd.kwargs.get("occurRates", [])]
                scaled_kwargs = dict(mfd.kwargs)
                scaled_kwargs["occurRates"] = new_rates
                scaled.mfd = MultiMFD(
                    kind=mfd.kind, size=mfd.size,
                    width_of_mfd_bin=mfd.width_of_mfd_bin,
                    **scaled_kwargs,
                )
            else:
                raw_rates = mfd.get_annual_occurrence_rates()
                if raw_rates:
                    mags, occs = zip(*raw_rates)
                    scaled.mfd = ArbitraryMFD(
                        list(mags),
                        (np.asarray(occs, dtype=np.float64) * src_wt).tolist(),
                    )

            if sid not in trt_dict:
                trt_dict[sid] = scaled
                continue

            # Accumulate into existing source
            existing = trt_dict[sid]
            e_mfd    = existing.mfd
            s_mfd    = scaled.mfd

            if isinstance(e_mfd, MultiMFD) and isinstance(s_mfd, MultiMFD):
                # Two MultiPointSources with the same source_id share the same
                # mesh of grid points. Sum their per-point occurRates element
                # by element. We MUST keep the result a MultiMFD or OQ's
                # MultiPointSource.__iter__ crashes (TypeError: ArbitraryMFD
                # is not iterable from get_bounding_box → zip(self.mfd, ...)).
                e_rates_list = list(e_mfd.kwargs.get("occurRates", []))
                s_rates_list = list(s_mfd.kwargs.get("occurRates", []))
                e_mags_list = list(e_mfd.kwargs.get("magnitudes", []))
                s_mags_list = list(s_mfd.kwargs.get("magnitudes", []))
                if len(e_rates_list) != len(s_rates_list):
                    continue
                merged_rates = []
                merged_mags  = []
                merged_lens  = []
                for e_mags, e_rates, s_mags, s_rates in zip(
                        e_mags_list, e_rates_list, s_mags_list, s_rates_list):
                    rdict = {m: r for m, r in zip(e_mags, e_rates)}
                    for m, r in zip(s_mags, s_rates):
                        rdict[m] = rdict.get(m, 0.0) + r
                    mags_sorted = sorted(rdict)
                    merged_mags.append(mags_sorted)
                    merged_rates.append([rdict[m] for m in mags_sorted])
                    merged_lens.append(len(mags_sorted))
                new_kwargs = dict(e_mfd.kwargs)
                new_kwargs["magnitudes"] = merged_mags
                new_kwargs["occurRates"] = merged_rates
                new_kwargs["lengths"] = merged_lens
                existing.mfd = MultiMFD(
                    kind=e_mfd.kind, size=e_mfd.size,
                    width_of_mfd_bin=e_mfd.width_of_mfd_bin,
                    **new_kwargs,
                )
            elif isinstance(e_mfd, TruncatedGRMFD) and isinstance(s_mfd, TruncatedGRMFD):
                e_rates  = dict(e_mfd.get_annual_occurrence_rates())
                s_rates  = dict(s_mfd.get_annual_occurrence_rates())
                all_mags = sorted(set(e_rates) | set(s_rates))
                existing.mfd = ArbitraryMFD(
                    all_mags,
                    [e_rates.get(m, 0.0) + s_rates.get(m, 0.0) for m in all_mags],
                )
            else:
                if isinstance(e_mfd, MultiMFD) or isinstance(s_mfd, MultiMFD):
                    logger.warning(
                        f"merge: heterogeneous MFD on {sid} "
                        f"({type(e_mfd).__name__} vs {type(s_mfd).__name__}) — "
                        f"keeping existing"
                    )
                    continue
                e_rates_dict = dict(e_mfd.get_annual_occurrence_rates())
                s_rates_dict = dict(s_mfd.get_annual_occurrence_rates())
                all_mags = sorted(set(e_rates_dict) | set(s_rates_dict))
                n     = len(all_mags)
                e_arr = np.zeros(n, dtype=np.float64)
                s_arr = np.zeros(n, dtype=np.float64)
                mag_index = {m: i for i, m in enumerate(all_mags)}
                for m, r in e_rates_dict.items():
                    e_arr[mag_index[m]] = r
                for m, r in s_rates_dict.items():
                    s_arr[mag_index[m]] = r
                existing.mfd = ArbitraryMFD(all_mags, (e_arr + s_arr).tolist())

    bytrt = {trt: list(d.values()) for trt, d in merged.items()}
    nused = sum(len(v) for v in bytrt.values())
    return bytrt, nused, ntotal


# ── GMPE helpers ──────────────────────────────────────────────────────────────
def _central_gmpe_per_trt(by_trt: dict, gmpe_lt: dict) -> dict:
    """
    Return {trt: gsim_str} selecting the highest-weight (central) GMPE branch
    for each active TRT.
    """
    result = {}
    for trt in by_trt:
        branches = resolve_gmpe_branches(trt, gmpe_lt)
        if branches:
            result[trt] = max(branches, key=lambda b: b[1])[0]
    return result


def _log_sources(by_trt: dict, n_used: int, n_total: int,
                 source_branches: list, mode: str) -> None:
    """Log a concise per-TRT source count summary."""
    trt_summary = "  ".join(
        f"{trt}={len(srcs)}" for trt, srcs in sorted(by_trt.items())
    )
    logger.info(
        f"[{mode}] Sources — {trt_summary}  "
        f"(unique={n_used}  raw={n_total}  branches={len(source_branches)})"
    )


def _log_sources_diag(by_trt: dict, n_used: int, n_total: int,
                       source_branches: list, mode: str,
                       gmpe_lt: dict) -> None:
    """Per-TRT source count + type breakdown + central GMPE mapping."""
    logger.info(
        f"[PSHA {mode}] {n_used} unique srcs   {len(by_trt)} TRTs   "
        f"(raw={n_total} branches={len(source_branches)})"
    )
    central = _central_gmpe_per_trt(by_trt, gmpe_lt)
    for trt, srcs in sorted(by_trt.items()):
        type_counts: dict = {}
        for s in srcs:
            tname = type(s).__name__.replace("Source", "")
            type_counts[tname] = type_counts.get(tname, 0) + 1
        type_str = " ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
        gmpe_name = central.get(trt, "<no GMPE>")
        if isinstance(gmpe_name, str) and "[" in gmpe_name:
            gmpe_short = gmpe_name.split("[", 1)[0]
        else:
            gmpe_short = gmpe_name
        logger.info(
            f"  TRT={trt!r:<32} n={len(srcs):4d}  [{type_str}]  GMPE={gmpe_short}"
        )


def _log_gmpe_lt(gmpe_lt: dict, region: str, user_lt: dict | None = None) -> None:
    """Print the full GMPE logic tree for a region.

    Shows every TRT and every branch (model + weight) so the user can see
    exactly which ground-motion model is applied to each source type at
    their site, and which TRTs they can override with a custom GMM.

    A flag '*' is appended to TRTs that have been replaced by a user-
    supplied GMM in this call.
    """
    overridden = set(user_lt or {})
    logger.info(f"[GMPE LT] Region={region!r}  TRTs={len(gmpe_lt)}")
    for trt in sorted(gmpe_lt):
        branches = gmpe_lt[trt]
        tag = " *" if trt in overridden else ""
        logger.info(f"  TRT={trt!r:<32}{tag}  n_branches={len(branches)}")
        for gsim_str, w in branches:
            short = gsim_str.split("[", 1)[0] if "[" in gsim_str else gsim_str
            logger.info(f"      w={w:.4f}  {short}")
    if overridden:
        logger.info(
            f"[GMPE LT] User override active for TRTs: {sorted(overridden)} "
            "(starred above). Other TRTs use ESHM20 defaults."
        )
    else:
        logger.info(
            "[GMPE LT] No user override. Pass gmpe_override={'TRT': "
            "[{'model': 'OQClass', 'weight': w}, ...]} or a UserGMM object to "
            "replace one or more TRTs. See `get_gmpes` and `help` tools."
        )


# Gauss-Hermite top-3 weights (middle three of [0.01126, 0.22208, 0.53332,
# 0.22208, 0.01126]) renormalised to sum to 1.0.
# ORDER MATTERS: branches are selected by marginal weight DESCENDING, so rank 0
# is always the MEDIAN (sigma_mu=0) branch and ranks 1/2 are the two symmetric
# wings. The central GH weight (0.53332) must therefore come FIRST so it lands
# on the median; each wing gets 0.22208. (Previously this was ordered
# (0.22208, 0.53332, 0.22208), which—applied by descending-weight rank—put the
# peak GH weight on an off-median (-sigma) branch and the smallest on the
# median, biasing the mode-3 mean ~14% low toward -sigma.)
_GH3_WEIGHTS_RAW = (0.53332, 0.22208, 0.22208)
_GH3_WEIGHTS = tuple(w / sum(_GH3_WEIGHTS_RAW) for w in _GH3_WEIGHTS_RAW)


def _run_three_gmpe_variant(by_trt: dict, site_col, imtls: dict,
                             gmpe_lt: dict, region_cfg: dict) -> dict:
    """3-GMPE variant: weighted average of the 3 central Gauss-Hermite GMPE
    branches per TRT, with weights (0.53332, 0.22208, 0.22208) normalised to 1.0
    — central weight first so it lands on the rank-0 median branch.

    For each TRT, sort GMPE branches by weight descending, take top-3.
    Call k=0,1,2: all TRTs use their k-th ranked branch (k=0 is the median).
    H_mean(x) ≈ Σ_k _GH3_WEIGHTS[k] * H_k(x).

    This approximation assumes perfect correlation of the sigma_mu epsilon
    direction across TRTs — a coherent "+σ" / "mid" / "-σ" sampling. The
    Gauss-Hermite weights are identical across TRTs in ESHM20 so the
    weighting is consistent.
    """
    per_trt_gmpes: dict = {}
    for trt in by_trt:
        branches = sorted(resolve_gmpe_branches(trt, gmpe_lt),
                          key=lambda b: b[1], reverse=True)
        per_trt_gmpes[trt] = branches[:3]

    acc = {imt: np.zeros(len(imtls[imt])) for imt in imtls}

    for k, w_k in enumerate(_GH3_WEIGHTS):
        gmpe_map = {}
        for trt, lst in per_trt_gmpes.items():
            gmpe_map[trt] = lst[k][0] if k < len(lst) else lst[-1][0]
        result = _run_gmpe_branch_with_retry(by_trt, site_col, imtls,
                                              gmpe_map, region_cfg)
        for imt in imtls:
            acc[imt] += w_k * result[imt]
        logger.info(f"  3-GMPE call {k+1}/3 weight={w_k:.4f}")
    return acc


# ── 5-point Gauss-Hermite (full sigma_mu quadrature) ──────────────────────────
# Full 5-point Gauss-Hermite weights on the sigma_mu (between-model epistemic
# mean) direction: nodes sigma_mu in {0, +/-1.355626, +/-2.856970}, marginal
# weights {0.53332, 0.22208, 0.22208, 0.01126, 0.01126} (sum = 1.0). Mode "3"
# keeps only the inner three nodes and drops the +/-2.856970 OUTER pair. For a
# lognormal the branch mean equals median * exp(sigma_mu**2 / 2); the dropped
# upper outer node carries the part of that tail the 3-point rule misses, so
# mode "3" is biased low by an amount that grows with the GMM epistemic spread.
# That bias is largest for the wide-spread Non-Subduction-Deep (Vrancea) and
# Craton families, which is exactly where the validation residual concentrates.
# Restoring both outer nodes removes it. Secondary epistemic dimensions
# (c3, theta6, site, model-choice) stay at their central node, so mode "5" is a
# strict sigma_mu-axis refinement of mode "3", not the full logic tree.
_GH5_WEIGHTS_RAW = (0.53332, 0.22208, 0.22208, 0.01126, 0.01126)
_GH5_WEIGHTS = tuple(w / sum(_GH5_WEIGHTS_RAW) for w in _GH5_WEIGHTS_RAW)

_GH_INNER = 1.355626   # sigma_mu inner Gauss-Hermite abscissa
_GH_OUTER = 2.856970   # sigma_mu outer Gauss-Hermite abscissa
# A branch is "on the sigma_mu axis" only if it carries no non-zero SECONDARY
# perturbation (c3 / theta6 / site). The dominant epsilon label is
# "sigma_mu_epsilon" for the Kotha/BC-Hydro families and a bare "epsilon" for
# the ESHM20Craton model.
_SEC_EPS_RE = re.compile(
    r'(?:c3_epsilon|theta6_adjustment|site_epsilon)\s*=\s*(-?\d+(?:\.\d+)?)')
_SMU_RE = re.compile(r'sigma_mu_epsilon\s*=\s*(-?\d+(?:\.\d+)?)')
_EPS_RE = re.compile(r'(?<![_A-Za-z])epsilon\s*=\s*(-?\d+(?:\.\d+)?)')


def _smu_value(gsim_str):
    """sigma_mu perturbation of a branch (craton: bare epsilon), or None if the
    branch carries a non-zero secondary perturbation and is therefore off the
    sigma_mu axis. A pure-central branch (no epsilon label) returns 0.0."""
    for v in _SEC_EPS_RE.findall(gsim_str):
        if abs(float(v)) > 1e-9:
            return None
    m = _SMU_RE.search(gsim_str) or _EPS_RE.search(gsim_str)
    return 0.0 if m is None else float(m.group(1))


def _sigma_mu_gh5_order(branches):
    """Order GMM branches to the 5 sigma_mu Gauss-Hermite nodes
    [0, +inner, -inner, +outer, -outer] for use with _GH5_WEIGHTS.

    ``branches`` is a list of (gsim_str, weight). Nodes the tree does not expose
    (a single-branch Volcanic GMM, a user-supplied GMM, or a TRT whose outer
    wings are absent) degrade safely: a missing inner wing falls back to the
    central branch and a missing outer wing falls back to the matching inner
    wing. Mode "5" is therefore never worse than mode "3" for any TRT and is
    exact for GMMs with no sigma_mu uncertainty.
    """
    central = max(branches, key=lambda b: b[1])[0]
    pick = {0.0: central}
    for gsim, _w in branches:
        v = _smu_value(gsim)
        if v is None:
            continue
        for node in (_GH_INNER, -_GH_INNER, _GH_OUTER, -_GH_OUTER):
            if node not in pick and abs(v - node) < 0.05:
                pick[node] = gsim
    plus_in  = pick.get(_GH_INNER,  central)
    minus_in = pick.get(-_GH_INNER, central)
    return [
        pick.get(0.0, central),
        plus_in,
        minus_in,
        pick.get(_GH_OUTER,  plus_in),
        pick.get(-_GH_OUTER, minus_in),
    ]


def _run_five_gmpe_variant(by_trt: dict, site_col, imtls: dict,
                            gmpe_lt: dict, region_cfg: dict) -> dict:
    """5-GMPE variant: full 5-point Gauss-Hermite mean on the sigma_mu axis.

    Same machinery as ``_run_three_gmpe_variant`` but with five coherent
    sigma_mu samples per TRT (0, +/-inner, +/-outer) and ``_GH5_WEIGHTS``.
    Restores the two +/-2.856970 sigma_mu outer nodes that mode "3" drops,
    removing the low bias that scales with the GMM epistemic spread (largest at
    the Vrancea and Craton families). Costs five engine calls instead of three.
    The secondary epistemic dimensions (c3 / theta6 / site / model-choice) are
    still held at their central node, so this is a strict sigma_mu-axis
    refinement of mode "3", not a full logic-tree enumeration.
    """
    per_trt_nodes = {
        trt: _sigma_mu_gh5_order(resolve_gmpe_branches(trt, gmpe_lt))
        for trt in by_trt
    }
    n_full = sum(1 for nodes in per_trt_nodes.values()
                 if len(set(nodes)) == 5)
    logger.info(
        f"  5-GMPE: full sigma_mu 5-node quadrature on {n_full}/"
        f"{len(per_trt_nodes)} TRTs (others degrade to <=3 distinct nodes)"
    )

    acc = {imt: np.zeros(len(imtls[imt])) for imt in imtls}
    for k, w_k in enumerate(_GH5_WEIGHTS):
        gmpe_map = {trt: nodes[k] for trt, nodes in per_trt_nodes.items()}
        result = _run_gmpe_branch_with_retry(by_trt, site_col, imtls,
                                             gmpe_map, region_cfg)
        for imt in imtls:
            acc[imt] += w_k * result[imt]
        logger.info(f"  5-GMPE call {k+1}/5 weight={w_k:.4f}")
    return acc


# ── Hazard level interpolator ─────────────────────────────────────────────────
def hazard_to_level(annual_exc, return_period, levels=None):
    """
    Log-linear interpolation of hazard curve.
    Returns the IML (g) corresponding to the given return period.
    levels defaults to PGA_LEVELS if not provided.

    Note: annual_exc elements are cast to float explicitly to avoid
    numpy 0-d array ambiguity in boolean comparisons.
    """
    if levels is None:
        levels = PGA_LEVELS
    target = 1.0 / return_period
    for j in range(len(levels) - 1):
        hi = float(annual_exc[j])
        lo = float(annual_exc[j + 1])
        if hi >= target >= lo and hi > 0:
            if lo > 0:
                f = math.log(hi / target) / math.log(hi / lo)
                return float(levels[j] * (levels[j + 1] / levels[j]) ** f)
            else:
                return float(levels[j + 1])
    if float(annual_exc[0]) < target:
        return float(levels[0])
    if float(annual_exc[-1]) > target:
        hi = float(annual_exc[-2])
        lo = float(annual_exc[-1])
        x0 = float(levels[-2])
        x1 = float(levels[-1])
        if hi > 0 and lo > 0 and hi != lo and x0 > 0 and x1 > 0:
            f = math.log(lo / target) / math.log(lo / hi)
            return float(x1 * (x1 / x0) ** f)
        return float(levels[-1])
    return float(levels[-1])


# ── Baker & Jayaram (2008) inter-period correlation ───────────────────────────
def baker_jayaram_2008(T1, T2):
    """
    Inter-period correlation coefficient ρ(ε(T1), ε(T2)).
    Baker & Jayaram (2008), Earthquake Spectra 24(1), 299–317. Eqs. 5–6.
    Valid for T1, T2 ∈ [0.01, 10] seconds.
    """
    T_min = min(T1, T2)
    T_max = max(T1, T2)

    C1 = 1.0 - math.cos(
        math.pi / 2.0
        - 0.366 * math.log(T_max / max(T_min, 0.109))
    )
    if T_max < 0.2:
        C2 = 1.0 - 0.105 * (
            1.0 - 1.0 / (1.0 + math.exp(100.0 * T_max - 5.0))
        ) * ((T_max - T_min) / (T_max - 0.0099))
    else:
        C2 = 0.0

    C3 = C2 if T_max < 0.109 else C1
    C4 = C1 + 0.5 * (math.sqrt(C3) - C3) * (1.0 + math.cos(math.pi * T_min / 0.109))

    if T_max < 0.109:
        rho = C2
    elif T_min > 0.109:
        rho = C1
    elif T_max < 0.2:
        rho = min(C2, C4)
    else:
        rho = C4

    return max(-1.0, min(1.0, rho))


# ── M–R–ε disaggregation ─────────────────────────────────────────────────────
def _disaggregate(site_lat, site_lon, vs30, target_imt_str, target_level,
                  progress_fn=None,
                  mag_bins=None, dist_bins=None, eps_bins=None):
    """
    M-R-ε disaggregation for a single site / single IM level.

    Iterates over every (source, rupture) pair, computes GMPE mean & sigma
    for the central GMPE branch, and accumulates the annual-rate contribution
    to exceedance of target_level into (M, R, ε) cells.

    Exceedance probability uses the two-sided truncated-normal formula
    (Bazzurro & Cornell 1999, Eq. A-2):

        P(X ≥ x* | rup) = [Φ(T_n) - Φ(ε*)] / [2Φ(T_n) - 1]

    where T_n = TRUNCATION_LV and ε* = (ln x* - μ) / σ.
    Ruptures with ε* ≥ T_n contribute zero; ε* ≤ -T_n contribute 100%.
    ε bins are clamped to [-T_n, +T_n] so every bin is reachable.

    Returns dict: pmf (3-D), mode/mean (M*, R*, ε*), bin edges, metadata.
    """
    from openquake.hazardlib.contexts import ContextMaker
    from scipy.stats import norm as _norm

    trunc      = TRUNCATION_LV
    phi_trunc  = _norm.cdf(trunc)
    norm_denom = 2.0 * phi_trunc - 1.0

    if mag_bins  is None: mag_bins  = np.arange(4.0, 9.1, 0.5)
    if dist_bins is None: dist_bins = np.array([0, 10, 20, 40, 60, 80, 100, 150, 200, 300, 500], dtype=float)
    if eps_bins  is None: eps_bins  = np.arange(-trunc, trunc + 1e-9, 0.5)

    nM, nD, nE = len(mag_bins) - 1, len(dist_bins) - 1, len(eps_bins) - 1
    pmf        = np.zeros((nM, nD, nE))
    trt_contrib: dict = {}

    _sp     = get_site_params(site_lat, site_lon)
    site_col = SiteCollection([Site(
        location     = Point(site_lon, site_lat),
        vs30         = float(vs30),
        vs30measured = _sp.vs30measured,
        z1pt0        = _sp.z1pt0,
        z2pt5        = _sp.z2pt5,
        region       = _sp.region,
        xvf          = _sp.xvf,   # required by the ESHM20 BC Hydro GMMs (see run_fast)
    )])

    imtls_dis   = {target_imt_str: np.array([target_level])}
    region_cfg  = get_region_config(site_lat, site_lon)
    gmpe_lt     = get_gmpe_lt(region_cfg)
    source_branches = get_source_branches(
        region_cfg=region_cfg,
        site_lat=site_lat, site_lon=site_lon,
    )
    target_ln = math.log(target_level)

    # Merge source branches (same dedup logic as run_fast)
    from openquake.hazardlib.mfd import ArbitraryMFD as _ArbitraryMFD
    _merged_dis: dict = {}
    for _bi, (label, branch_srcs, src_wt) in enumerate(source_branches):
        for s in branch_srcs:
            trt = s.tectonic_region_type
            sid = s.source_id
            scaled   = _scale_source_weight(s, src_wt)
            trt_dict = _merged_dis.setdefault(trt, {})
            if sid not in trt_dict:
                trt_dict[sid] = scaled
            else:
                existing  = trt_dict[sid]
                e_rates   = dict(existing.mfd.get_annual_occurrence_rates())
                n_rates   = dict(scaled.mfd.get_annual_occurrence_rates())
                all_mags  = sorted(set(e_rates) | set(n_rates))
                merged_occ = [e_rates.get(m, 0.0) + n_rates.get(m, 0.0) for m in all_mags]
                existing.mfd = _ArbitraryMFD(all_mags, merged_occ)

    # Per-TRT integration distances so disaggregation respects the same
    # ESHM20-official cutoffs as the hazard curve it disaggregates. Unlike
    # calc_hazard_curves, ContextMaker reads param['maximum_distance'] directly.
    _dis_idist = _make_integration_distance(_build_trt_max_dist(_merged_dis, region_cfg))

    # Build one ContextMaker per TRT
    _trt_cmakers: dict = {}
    for trt_str in _merged_dis:
        trt_branches     = resolve_gmpe_branches(trt_str, gmpe_lt)
        central_gsim_str = max(trt_branches, key=lambda b: b[1])[0]
        try:
            gsim = instantiate_gsim(central_gsim_str)
        except ValueError:
            continue
        try:
            cmaker = ContextMaker(trt_str, [gsim], {
                'imtls': imtls_dis,
                'truncation_level': trunc,
                'investigation_time': 1.0,
                'maximum_distance': _dis_idist,
            })
            _trt_cmakers[trt_str] = cmaker
        except Exception:
            continue

    # Main disaggregation loop
    t_dis_start = time.monotonic()
    n_trts = len(_trt_cmakers)
    if progress_fn:
        try: progress_fn(0, n_trts, "starting M-R-ε disaggregation", 0.0, 0.0)
        except Exception: pass

    for i, (trt_str, src_dict) in enumerate(_merged_dis.items()):
        cmaker = _trt_cmakers.get(trt_str)
        if cmaker is None:
            continue
        for src in src_dict.values():
            try:
                ctx_iter = list(cmaker.get_ctx_iter(src, site_col))
            except Exception:
                continue
            for ctx in ctx_iter:
                try:
                    mean_stds = cmaker.get_mean_stds([ctx])
                except Exception:
                    continue
                n_rups = len(ctx["mag"])
                for ri in range(n_rups):
                    try:
                        mu    = float(mean_stds[0][0, 0, ri])
                        sigma = float(mean_stds[1][0, 0, ri])
                    except (IndexError, TypeError):
                        continue
                    if sigma <= 0:
                        continue
                    eps_val = (target_ln - mu) / sigma
                    if eps_val >= trunc:
                        continue
                    elif eps_val <= -trunc:
                        poe_rup = 1.0
                    else:
                        poe_rup = (phi_trunc - _norm.cdf(eps_val)) / norm_denom
                    try:
                        rate = float(ctx["occurrence_rate"][ri])
                    except Exception:
                        rate = 0.0
                    if rate <= 0:
                        continue
                    if "rjb" in ctx.dtype.names:
                        rjb = float(ctx["rjb"][ri])
                    elif "rrup" in ctx.dtype.names:
                        rjb = float(ctx["rrup"][ri])
                    else:
                        rjb = 0.0
                    mag = float(ctx["mag"][ri])
                    mi = np.clip(np.searchsorted(mag_bins, mag,  side='right') - 1, 0, nM - 1)
                    di = np.clip(np.searchsorted(dist_bins, rjb, side='right') - 1, 0, nD - 1)
                    ei = np.clip(np.searchsorted(eps_bins, eps_val, side='right') - 1, 0, nE - 1)
                    pmf[mi, di, ei] += rate * poe_rup
                    trt_contrib[trt_str] = trt_contrib.get(trt_str, 0.0) + float(rate * poe_rup)
        if progress_fn:
            _el = time.monotonic() - t_dis_start
            _eta = (_el / (i + 1)) * (n_trts - i - 1) if i + 1 < n_trts else 0.0
            try: progress_fn(i + 1, n_trts, f"disaggregated TRT '{trt_str}'", _el, _eta)
            except Exception: pass

    total = pmf.sum()
    if total > 0:
        pmf /= total

    mi_m, di_m, ei_m = np.unravel_index(np.argmax(pmf), pmf.shape)
    mag_c  = 0.5 * (mag_bins[:-1]  + mag_bins[1:])
    dist_c = 0.5 * (dist_bins[:-1] + dist_bins[1:])
    eps_c  = 0.5 * (eps_bins[:-1]  + eps_bins[1:])
    pmf_M  = pmf.sum(axis=(1, 2))
    pmf_D  = pmf.sum(axis=(0, 2))
    pmf_E  = pmf.sum(axis=(0, 1))

    dominant_trt = (max(trt_contrib, key=lambda k: trt_contrib.get(k, 0.0))
                    if trt_contrib else "Active Shallow Crust")

    return {
        "mag_bins"    : mag_bins.tolist(),
        "dist_bins"   : dist_bins.tolist(),
        "eps_bins"    : eps_bins.tolist(),
        "pmf"         : pmf,
        "mode_M"      : float(mag_c[mi_m]),
        "mode_R"      : float(dist_c[di_m]),
        "mode_eps"    : float(eps_c[ei_m]),
        "mean_M"      : float(np.dot(pmf_M, mag_c)),
        "mean_R"      : float(np.dot(pmf_D, dist_c)),
        "mean_eps"    : float(np.dot(pmf_E, eps_c)),
        "dominant_trt": dominant_trt,
        "target_imt"  : target_imt_str,
        "target_level": target_level,
    }


# ── GMPE mean & sigma at all SA periods ──────────────────────────────────────
def _gmpe_mean_sigma_all_periods(M, R, vs30, periods=None,
                                 trt="Active Shallow Crust",
                                 region_cfg=None, xvf=150.0, region=0):
    """
    Evaluate the central GMPE branch for the given TRT at a single (M, R, vs30)
    scenario and return ln-mean and total ln-sigma for every spectral period + PGA.

    The GMPE is selected dynamically from the ESHM20 logic tree (highest-weight
    branch per TRT), so subduction scenarios automatically use AbrahamsonEtAl2016
    instead of the crustal KothaEtAl2020ESHM20.

    Strategy: create a synthetic PointSource at (0, 0) and a site at
    (lon = R/111.2, lat = 0) so the engine computes real geometry, then
    override all distance fields to exactly R km.
    """
    from openquake.hazardlib.contexts import ContextMaker
    from openquake.hazardlib.source import PointSource as _PS
    from openquake.hazardlib.mfd import EvenlyDiscretizedMFD
    from openquake.hazardlib.scalerel import WC1994
    from openquake.hazardlib.geo import NodalPlane
    from openquake.hazardlib.pmf import PMF
    from openquake.hazardlib.tom import PoissonTOM

    if periods is None:
        periods = SA_PERIODS

    all_imts = [PGA()] + [SA(T) for T in periods]
    imtls_sc = {str(im): np.array([0.01]) for im in all_imts}

    site_lon_sc = min(R / 111.2, 170.0)
    # xvf: the site's distance to the volcanic front (ESHM20 site model);
    # 150 km, the site-model default, means no back-arc term.
    # region: the site's KothaEtAl2020ESHM20 attenuation region (ESHM20 site
    # model), as in the hazard calculation; 0 = generic default.
    site_col_sc = SiteCollection([Site(
        location     = Point(site_lon_sc, 0.0),
        vs30         = float(vs30),
        vs30measured = True,
        z1pt0        = 50.0,
        z2pt5        = 1.0,
        region       = int(region),
        xvf          = float(xvf),
    )])

    _gmpe_lt  = get_gmpe_lt(region_cfg or get_region_config(0.0, 0.0))
    _branches = resolve_gmpe_branches(trt, _gmpe_lt)
    _central  = max(_branches, key=lambda b: b[1])[0]
    gsim      = instantiate_gsim(_central)

    src = _PS(
        source_id                    = "synth",
        name                         = "synthetic",
        tectonic_region_type         = trt,
        mfd                          = EvenlyDiscretizedMFD(M, 0.1, [1.0]),
        rupture_mesh_spacing         = 5.0,
        magnitude_scaling_relationship = WC1994(),
        rupture_aspect_ratio         = 1.5,
        temporal_occurrence_model    = PoissonTOM(1.0),
        upper_seismogenic_depth      = 0.0,
        lower_seismogenic_depth      = 25.0,
        location                     = Point(0.0, 0.0),
        nodal_plane_distribution     = PMF([(1.0, NodalPlane(0.0, 90.0, 0.0))]),
        hypocenter_distribution      = PMF([(1.0, 12.0)]),
    )
    cmaker = ContextMaker(trt, [gsim], {
        'imtls'             : imtls_sc,
        'truncation_level'  : TRUNCATION_LV,
        'investigation_time': 1.0,
    })
    ctx_list = list(cmaker.get_ctx_iter(src, site_col_sc))
    if not ctx_list:
        raise RuntimeError("No rupture contexts generated for synthetic scenario")

    ctx = ctx_list[0]
    _dist_fields = {
        "rjb": R, "rrup": R, "rx": R,
        "rhypo": R, "repi": R,
        "ry0": max(R, 1.0),
        "rcdpp": 0.0, "azimuth": 0.0,
    }
    for field, val in _dist_fields.items():
        if field in ctx.dtype.names:
            ctx[field] = val

    mean_stds = cmaker.get_mean_stds([ctx])
    mu_ln, sig_ln = {}, {}
    for m_idx, im in enumerate(all_imts):
        key        = 0.0 if str(im) == "PGA" else im.period
        mu_ln[key]  = float(mean_stds[0][0, m_idx, 0])
        sig_ln[key] = float(mean_stds[1][0, m_idx, 0])
    return mu_ln, sig_ln


# ── Conditional Mean Spectrum ─────────────────────────────────────────────────
def compute_cms(site_lat, site_lon, vs30, T_star, return_period,
                progress_fn=None, hcurves=None,
                n_asm=None, n_fsm=None, gmpe_mode=None):
    """
    Compute the Conditional Mean Spectrum conditioned on Sa(T*).

    Algorithm (Baker 2011, J. Struct. Eng. 137(3)):
    1. Run PSHA → hazard curves for all periods.
    2. Identify target Sa(T*) at the requested return period.
    3. Disaggregate hazard at T* → mean (M*, R*) scenario.
    4. Evaluate central GMPE at (M*, R*, vs30) → μ_ln(Ti), σ_ln(Ti).
    5. Back-calculate ε*(T*) = [ln Sa_target(T*) - μ_ln(T*)] / σ_ln(T*).
       This guarantees the CMS passes exactly through the target Sa.
    6. For every period Ti:
         μ_CMS(Ti) = μ_ln(Ti) + ρ(Ti, T*) · ε*(T*) · σ_ln(Ti)
         CMS(Ti)   = exp(μ_CMS(Ti))
         σ_CMS(Ti) = σ_ln(Ti) · √(1 − ρ²(Ti, T*))
       where ρ(Ti, T*) is the Baker & Jayaram (2008) model.
    7. Conditional covariance matrix (Schur complement, closed form):
         Cov(Ti, Tj | T*) = σ(Ti)·σ(Tj)·[ρ(Ti,Tj) − ρ(Ti,T*)·ρ(Tj,T*)]
    """
    # PGA conditioning guard — clamp T_star=0 to 0.05 s
    if T_star == 0:
        logger.warning(
            "compute_cms: T_star=0 (PGA) is not a valid conditioning period. "
            "Baker (2011) requires T* ≥ 0.05 s. Clamping to 0.05 s."
        )
        T_star = 0.05

    def _fmt_key(T):
        return "PGA" if T == 0 else f"SA({T}s)"

    imt_star_str = str(SA(T_star))

    if hcurves is None:
        hazard_reused = False
        hcurves, n_used, n_total = run_fast(
            site_lat, site_lon, vs30=vs30, imts=["PGA", "SA"],
            progress_fn=progress_fn,
            n_asm=n_asm, n_fsm=n_fsm, gmpe_mode=gmpe_mode,
        )
    else:
        hazard_reused = True
        n_used = 0
        n_total = 0
    rates = hcurves.get(imt_star_str)
    if rates is None:
        raise ValueError(f"No hazard curve for {imt_star_str}")
    _tstar_lvls  = get_sa_levels(T_star)
    target_level = hazard_to_level(rates, return_period, levels=_tstar_lvls)

    # Step 3: disaggregation at T*
    disagg = _disaggregate(
        site_lat, site_lon, vs30,
        target_imt_str=imt_star_str,
        target_level=target_level,
        progress_fn=progress_fn,
    )
    M_star  = disagg["mean_M"]
    R_star  = disagg["mean_R"]

    # Step 4: GMPE μ / σ at the mean scenario
    dominant_trt = disagg.get("dominant_trt", "Active Shallow Crust")
    _region_cfg  = get_region_config(site_lat, site_lon)
    _sp_cms      = get_site_params(site_lat, site_lon)
    mu_ln, sig_ln = _gmpe_mean_sigma_all_periods(
        M_star, R_star, vs30, periods=SA_PERIODS,
        trt=dominant_trt, region_cfg=_region_cfg,
        xvf=_sp_cms.xvf, region=_sp_cms.region,
    )

    # Step 5: back-calculate ε*(T*)
    sig_star = sig_ln.get(T_star, 0.0)
    mu_star  = mu_ln.get(T_star, 0.0)
    if sig_star > 0:
        eps_star = (math.log(target_level) - mu_star) / sig_star
    else:
        eps_star = disagg["mean_eps"]
        logger.warning("σ(T*)=0; falling back to PMF mean_ε for CMS")

    # Step 6: CMS mean, sigma, epsilon + conditional covariance
    all_periods = [0.0] + list(SA_PERIODS)
    cms_sa, cms_sigma, cms_eps = {}, {}, {}

    rho_vec = {}
    for T in all_periods:
        T1          = 0.01 if T == 0.0 else T
        rho_vec[T]  = baker_jayaram_2008(T1, T_star)

    for T in all_periods:
        rho   = rho_vec[T]
        T_key = 0.0 if T == 0.0 else T
        mu_T  = mu_ln.get(T_key, 0.0)
        sig_T = sig_ln.get(T_key, 0.0)
        eps_cond     = rho * eps_star
        ln_cms       = mu_T + eps_cond * sig_T
        cms_sa[T]    = math.exp(ln_cms)
        cms_sigma[T] = sig_T * math.sqrt(max(0.0, 1.0 - rho ** 2))
        cms_eps[T]   = eps_cond

    # Conditional covariance matrix (upper triangle)
    # Cov(Ti, Tj | T*) = σ(Ti)·σ(Tj)·[ρ(Ti,Tj) − ρ(Ti,T*)·ρ(Tj,T*)]
    cms_cov = {}
    for i, Ti in enumerate(all_periods):
        for j, Tj in enumerate(all_periods):
            if j < i:
                continue
            Ti_bj   = 0.01 if Ti == 0.0 else Ti
            Tj_bj   = 0.01 if Tj == 0.0 else Tj
            rho_ij  = baker_jayaram_2008(Ti_bj, Tj_bj)
            sig_i   = sig_ln.get(0.0 if Ti == 0.0 else Ti, 0.0)
            sig_j   = sig_ln.get(0.0 if Tj == 0.0 else Tj, 0.0)
            cov_cond = sig_i * sig_j * (rho_ij - rho_vec[Ti] * rho_vec[Tj])
            cms_cov[(_fmt_key(Ti), _fmt_key(Tj))] = round(cov_cond, 6)

    # UHS at the same return period (for comparison)
    sa_uhs = {}
    for T in all_periods:
        key  = str(PGA()) if T == 0 else str(SA(T))
        r_T  = hcurves.get(key)
        lvls = PGA_LEVELS if T == 0 else get_sa_levels(T)
        sa_uhs[T] = (hazard_to_level(r_T, return_period, levels=lvls)
                     if r_T is not None else 0.0)

    return {
        "T_star"        : T_star,
        "return_period" : return_period,
        "target_Sa_g"   : target_level,
        "hazard_reused" : hazard_reused,
        "disaggregation": {
            "mean_M"      : round(M_star,               2),
            "mean_R_km"   : round(R_star,               1),
            "mean_epsilon": round(disagg["mean_eps"],   3),
            "eps_star"    : round(eps_star,             3),
            "mode_M"      : round(disagg["mode_M"],     2),
            "mode_R_km"   : round(disagg["mode_R"],     1),
            "mode_epsilon": round(disagg["mode_eps"],   3),
        },
        "periods"                 : all_periods,
        "CMS_Sa_g"               : {_fmt_key(T): round(cms_sa[T],    5) for T in all_periods},
        "CMS_conditional_sigma"  : {_fmt_key(T): round(cms_sigma[T], 4) for T in all_periods},
        "CMS_conditional_epsilon": {_fmt_key(T): round(cms_eps[T],   3) for T in all_periods},
        "CMS_covariance"         : cms_cov,
        "UHS_Sa_g"               : {_fmt_key(T): round(sa_uhs[T],    5) for T in all_periods},
        "n_sources_used"         : n_used,
        "n_sources_total"        : n_total,
    }


# ── Public entry point ────────────────────────────────────────────────────────
def run_fast(site_lat, site_lon, vs30=VS30_BEDROCK, imts=("PGA",),
             progress_fn=None, n_asm=None, n_fsm=None, gmpe_mode=None,
             gmpe_override=None):
    """Low-latency PSHA — top LT branches + GMPE branches per TRT (gmpe_mode).

    Loads the top-n_asm (default FAST_N_ASM=3) ASM and top-n_fsm (default
    FAST_N_FSM=2) logic-tree branches by weight. Each family is rescaled so
    its weights sum to 0.5. Shared source types (deep, volcanic, interface,
    twingr, SSM point) are loaded once at their aggregated LT-weight.

    area_disc=20 km (vs the 10 km configured for the official ESHM20 run).
    GMPE selection (gmpe_mode argument or FAST_GMPE_MODE constant):
      "1" — central (highest-weight) branch per TRT
      "3" — 3-branch Gauss-Hermite weighted mean per TRT (default)
      "5" — full 5-point Gauss-Hermite mean on the sigma_mu axis

    Parameters
    ----------
    n_asm, n_fsm : int | None
        Override FAST_N_ASM / FAST_N_FSM for this call only.
    gmpe_mode : str | None
        Override FAST_GMPE_MODE for this call only ("1", "3" or "5").
    gmpe_override : dict | str | Path | None
        User-supplied GMPE logic tree that replaces the ESHM20 default.
        Accepts a dict {trt: [(gsim_str, weight), ...]}, a path to an
        OpenQuake GMPE-logic-tree XML, or the XML content as a string.
        Validated and renormalised via :mod:`user_gmpe` before use.
    progress_fn : callable | None
        progress_fn(done, total, label, elapsed_s, eta_s) called after each step.

    Returns
    -------
    (hcurves, n_used, n_total)
    """
    imtls = _build_imtls(imts)
    if not imtls:
        raise ValueError(f"No valid IMs in: {imts}")

    _sp      = get_site_params(site_lat, site_lon)
    # Defaults for non-ESHM20-native site fields required by alternative
    # GMMs.
    #
    # ManeaEtAl2021 (Vrancea intermediate-depth) requires:
    #   * f0  — fundamental frequency of site resonance. The paper sets
    #     fref = 15 Hz as the rock reference where no H/V peak is
    #     observed (Manea, Cioflan & Danciu 2021, Earthquake Spectra,
    #     line 291). Setting f0 = 15 Hz makes the site-amplification term
    #     log(f0/15) = 0, i.e. no resonance amplification — the correct
    #     default when no site-specific H/V measurement is available.
    #   * backarc — three-valued integer in OQ's implementation:
    #     0 = fore-arc (outside the Carpathian arc, e.g. Bucharest,
    #         Chisinau — south and east of the mountains),
    #     1 = back-arc (Transylvania, inside the arc),
    #     2 = along-arc (the arc itself).
    #     The cities for which the Vrancea source is the dominant
    #     hazard contributor (Bucharest, Chisinau) sit in the fore-arc,
    #     so 0 is the right default at the European reference panel.
    #
    # xvf (km, distance to the volcanic front; ESHM20 site model) is required
    # by the ESHM20 BC Hydro GMMs (BCHydroESHM20SInter/SSlab, used for
    # Subduction Interface, Subduction Inslab and Non-Subduction Deep). Their
    # faba_taper_model="SFunc" (a=-100, b=100) scales the back-arc term by
    # SFunc(-xvf). If xvf is missing from the site collection, OpenQuake uses
    # 0, which applies half the back-arc attenuation everywhere (Vrancea hazard
    # ~0.5-0.6x the full-tree value). The `backarc` flag above is ignored by
    # these GMMs once a taper model is set.
    site_col = SiteCollection([Site(
        location     = Point(site_lon, site_lat),
        vs30         = float(vs30),
        vs30measured = _sp.vs30measured,
        z1pt0        = _sp.z1pt0,
        z2pt5        = _sp.z2pt5,
        region       = _sp.region,
        xvf          = _sp.xvf,
        f0           = 15.0,
        backarc      = 0,
    )])

    region_cfg = get_region_config(site_lat, site_lon)
    logger.info(
        f"Region: {region_cfg['REGION']}  lat={site_lat}  lon={site_lon}  "
        f"n_asm={n_asm}  n_fsm={n_fsm}  gmpe_mode={gmpe_mode or FAST_GMPE_MODE}"
    )
    if gmpe_override is not None:
        from user_gmpe import load_user_gmpe_lt, validate_user_gmpe_lt
        user_lt = validate_user_gmpe_lt(load_user_gmpe_lt(gmpe_override))
        # Merge: TRTs in the user override REPLACE the ESHM20 default for
        # those TRTs only; TRTs absent from the override keep their
        # ESHM20 default branches. This lets a user supply (e.g.) just a
        # shallow-crustal GMM without unintentionally overriding
        # Craton / Subduction / Non-Subduction Deep / Volcanic.
        default_lt = get_gmpe_lt(region_cfg)
        gmpe_lt = {**default_lt, **user_lt}
        logger.info(
            f"Merged USER-supplied GMPE LT (overrides {list(user_lt)}) onto "
            f"ESHM20 default (kept {[k for k in default_lt if k not in user_lt]})"
        )
        _log_gmpe_lt(gmpe_lt, region_cfg["REGION"], user_lt=user_lt)
    else:
        gmpe_lt = get_gmpe_lt(region_cfg)
        _log_gmpe_lt(gmpe_lt, region_cfg["REGION"])
    t_start = time.monotonic()
    acc     = {imt: np.zeros(len(imtls[imt])) for imt in imtls}

    source_branches = get_source_branches(
        region_cfg=region_cfg,
        site_lat=site_lat, site_lon=site_lon,
        n_asm=n_asm, n_fsm=n_fsm,
    )
    if progress_fn:
        try: progress_fn(0, 1, "merging sources", 0.0, 0.0)
        except Exception: pass

    by_trt, n_used, n_total = merge_source_branches(source_branches)
    if not by_trt:
        logger.warning(f"No sources within threshold for ({site_lat},{site_lon})")
        return acc, 0, 0

    n_used = sum(len(v) for v in by_trt.values())
    by_trt = _fix_area_disc_for_small_polygons(by_trt)
    _log_sources_diag(by_trt, n_used, n_total, source_branches, "fast", gmpe_lt)

    effective_gmpe_mode = str(gmpe_mode if gmpe_mode is not None else FAST_GMPE_MODE)
    if effective_gmpe_mode == "5":
        acc = _run_five_gmpe_variant(by_trt, site_col, imtls, gmpe_lt, region_cfg)
    elif effective_gmpe_mode == "3":
        acc = _run_three_gmpe_variant(by_trt, site_col, imtls, gmpe_lt, region_cfg)
    else:
        combined_gmpe_map = _central_gmpe_per_trt(by_trt, gmpe_lt)
        result = _run_gmpe_branch_with_retry(
            by_trt, site_col, imtls, combined_gmpe_map, region_cfg)
        for imt_str in imtls:
            acc[imt_str] = result[imt_str]

    _el = time.monotonic() - t_start
    if progress_fn:
        try: progress_fn(1, 1, "done", _el, 0.0)
        except Exception: pass
    logger.info(
        f"PSHA done: {n_used} sources in {_el:.1f}s (GMPE={effective_gmpe_mode})"
    )
    return acc, n_used, n_total


