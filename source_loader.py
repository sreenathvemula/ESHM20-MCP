"""
source_loader.py — Load ESHM20 source model branches from GitLab/cache.

Public API
----------
  get_source_branches(region_cfg, site_lat, site_lon, ...) -> list[(label, sources, weight)]
  get_gmpe_lt(region_cfg)              -> {trt: [(gsim_str, wt), ...]}
  resolve_gmpe_branches(trt, lt)       -> [(gsim_str, wt)]
  clear_cache()

ESHM20 source logic tree structure (main region):
  21 alternative branches at a single branching level:
    12 ASM branches (area + twingr + shared files, Σ weight = 0.5)
     9 FSM branches (fault + SSM point + shared files, Σ weight = 0.5)

Hazard mode behaviour
---------------------
Top-FAST_N_ASM ASM + top-FAST_N_FSM FSM branches are selected by weight.
Each family is rescaled to Σ = 0.5 to preserve the 50/50 split. Shared files
(interface, deep, volcanic, twingr, ssm point) are loaded once at their
aggregated LT-weight (independent of top-N selection).
area_disc = 20 km.

Distance filtering for ASM/FSM files:
  ASM area-source files contain both Shallow Default AND Craton TRT zones.
  The filter distance is max(ShallowDefault, Craton) = 400 km so Craton
  zones are not silently excluded for intraplate cities (Warsaw, Berlin,
  Helsinki).

  SSM point source files: capped at the Shallow Default distance (200 km).
"""

import logging
import math
from pathlib import Path, PurePosixPath
from typing import Optional

from openquake.hazardlib.source import (
    AreaSource, ComplexFaultSource, MultiPointSource,
    PointSource, SimpleFaultSource,
)

from config import (
    get_trt_distances, get_fallback_gmpe_lt,
    MAXDIST_KM, MAXDIST_SUB, get_region_config,
    FAST_TOP_N, FAST_N_ASM, FAST_N_FSM,
    get_official_setting,
    RUPTURE_MESH_SPACING_MAIN, RUPTURE_MESH_SPACING_ICELAND,
    COMPLEX_FAULT_MESH_SPACING, WIDTH_OF_MFD_BIN,
    AREA_SOURCE_DISCRETIZATION_FAST,
)
from gitlab_cache import fetch_file, list_dir
from nrml_parser import (parse_gmpe_lt, parse_sources,
                         parse_source_lt, parse_source_lt_branches)

logger = logging.getLogger(__name__)

# Module-level caches
_CACHE: dict = {}                    # GMPE LT per region
_LT_BRANCHES_CACHE: dict = {}        # {region: [(bid, [rel_paths], wt), ...]}
_LT_WEIGHTS_CACHE: dict = {}         # {region: {stem: cumulative_weight}}
_XML_DIR_CACHE: dict = {}            # {dir_path: [xml_path_str, ...]}
_PARSED_SRC_CACHE: dict = {}         # {(fp, disc, lat_r, lon_r, dist, approx, region): [srcs]}
_TOPN_SELECTION_CACHE: dict = {}     # {(region, n_asm, n_fsm): [(bid, [paths], wt), ...]}
_BRANCH_AGG_CACHE: dict = {}         # {(region, lat_r, lon_r, area_disc, n_asm, n_fsm): branches}

_SRC_CACHE_GRID = 0.1                # degrees (~10 km) for site-cache key rounding


# Distance helpers

def _sl_haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(phi1) * math.cos(phi2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def _src_min_dist(site_lat, site_lon, src):
    """Minimum haversine distance (km) from site to the nearest point of src."""
    if isinstance(src, MultiPointSource):
        return min(_sl_haversine(site_lat, site_lon, float(la), float(lo))
                   for la, lo in zip(src.mesh.lats, src.mesh.lons))
    if isinstance(src, PointSource):
        return _sl_haversine(site_lat, site_lon,
                             src.location.latitude, src.location.longitude)
    if isinstance(src, AreaSource):
        return min(_sl_haversine(site_lat, site_lon, float(la), float(lo))
                   for la, lo in zip(src.polygon.lats, src.polygon.lons))
    if isinstance(src, SimpleFaultSource):
        pts = src.fault_trace.points
        return min(_sl_haversine(site_lat, site_lon, p.latitude, p.longitude)
                   for p in pts)
    if isinstance(src, ComplexFaultSource):
        pts = src.edges[0].points
        return min(_sl_haversine(site_lat, site_lon, p.latitude, p.longitude)
                   for p in pts)
    try:
        clat = float(src.polygon.lats.mean())
        clon = float(src.polygon.lons.mean())
    except Exception:
        return 0.0
    return _sl_haversine(site_lat, site_lon, clat, clon)


# Region-level LT cache helpers

def _get_lt_branches(region_cfg: dict) -> list:
    """Return parse_source_lt_branches() result for this region, cached once.
    Returns [] if the LT XML cannot be fetched."""
    region = region_cfg["REGION"]
    if region in _LT_BRANCHES_CACHE:
        return _LT_BRANCHES_CACHE[region]

    xml = fetch_file(region_cfg["SRC_LT_PATH"])
    if not xml:
        logger.warning(
            f"[{region}] _get_lt_branches: could not fetch "
            f"{region_cfg['SRC_LT_PATH']} — LT branches unavailable"
        )
        _LT_BRANCHES_CACHE[region] = []
        return []

    branches = parse_source_lt_branches(xml)
    _LT_BRANCHES_CACHE[region] = branches
    logger.info(
        f"[{region}] LT branches parsed and cached: {len(branches)} branches"
    )
    return branches


def _get_lt_weights_cached(region_cfg: dict) -> dict:
    """Return {file_stem: accumulated_weight} for the source model LT, cached."""
    region = region_cfg["REGION"]
    if region in _LT_WEIGHTS_CACHE:
        return _LT_WEIGHTS_CACHE[region]

    branches = _get_lt_branches(region_cfg)
    if not branches:
        _LT_WEIGHTS_CACHE[region] = {}
        return {}

    weight_map: dict = {}
    for _bid, paths, wt in branches:
        for fpath in paths:
            stem = Path(fpath).stem
            weight_map[stem] = weight_map.get(stem, 0.0) + wt

    _LT_WEIGHTS_CACHE[region] = weight_map
    return weight_map


def _xml_files_in(dir_path: str | None) -> list:
    """Return sorted XML blob paths in dir_path, cached."""
    if not dir_path:
        return []
    if dir_path in _XML_DIR_CACHE:
        return _XML_DIR_CACHE[dir_path]

    entries = list_dir(dir_path)
    if entries is None:
        logger.warning(f"list_dir returned None for {dir_path}")
        _XML_DIR_CACHE[dir_path] = []
        return []

    result = sorted(
        e["path"] for e in entries
        if e.get("type") == "blob" and e["name"].endswith(".xml")
    )
    _XML_DIR_CACHE[dir_path] = result
    return result


# GMPE logic tree

def get_gmpe_lt(region_cfg: dict) -> dict:
    """Return {trt: [(gsim_str, wt)]} for the given region with fallback."""
    region = region_cfg["REGION"]
    cache_key = f"gmpe_lt_{region}"
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    xml = fetch_file(region_cfg["GMPE_LT_PATH"])
    if xml:
        lt = parse_gmpe_lt(xml)
        if lt:
            _CACHE[cache_key] = lt
            return lt

    fallback = get_fallback_gmpe_lt(region)
    logger.warning(
        f"[{region}] Using hardcoded fallback GMPE logic tree "
        f"(could not fetch {region_cfg['GMPE_LT_PATH']}). "
        f"Fallback TRTs: {list(fallback.keys())}"
    )
    _CACHE[cache_key] = fallback
    return fallback


_TRT_ALIAS = {
    "active shallow crust"          : "Shallow Default",
    "shallow default"               : "Shallow Default",
    "craton"                        : "Craton",
    "stable crust"                  : "Craton",
    "stable shallow crust"          : "Craton",
    "subduction interface"          : "Subduction Interface",
    "subduction intraslab"          : "Subduction Inslab",
    "subduction inslab"             : "Subduction Inslab",
    "deep seismicity"               : "Non-Subduction Deep",
    "non-subduction deep"           : "Non-Subduction Deep",
    "volcanic"                      : "Volcanic",
    "iceland atlantic active region": "Iceland Atlantic Active Region",
}


def resolve_gmpe_branches(trt_str: str, gmpe_lt: dict) -> list:
    """Resolve a TRT string to GMPE branches, with deterministic fallback."""
    if not gmpe_lt:
        raise RuntimeError(
            f"resolve_gmpe_branches: gmpe_lt is empty — GMPE LT not loaded. "
            f"Cannot route TRT '{trt_str}'."
        )
    if trt_str in gmpe_lt:
        return gmpe_lt[trt_str]

    trt_lo = trt_str.replace(" ", "").lower()
    for k, v in gmpe_lt.items():
        if k.replace(" ", "").lower() == trt_lo:
            return v

    alias_key = _TRT_ALIAS.get(trt_str.lower())
    if alias_key:
        if alias_key in gmpe_lt:
            return gmpe_lt[alias_key]
        alias_lo = alias_key.replace(" ", "").lower()
        for k, v in gmpe_lt.items():
            if k.replace(" ", "").lower() == alias_lo:
                return v

    for k, v in gmpe_lt.items():
        if k.lower() in trt_str.lower() or trt_str.lower() in k.lower():
            logger.warning(
                f"resolve_gmpe_branches: substring fallback '{trt_str}' → '{k}'"
            )
            return v

    for fallback_key in ("Shallow Default", "Craton", "Active Shallow Crust"):
        if fallback_key in gmpe_lt:
            logger.warning(
                f"resolve_gmpe_branches: HARD FALLBACK '{trt_str}' → '{fallback_key}'"
            )
            return gmpe_lt[fallback_key]

    first_key = next(iter(gmpe_lt))
    logger.warning(
        f"resolve_gmpe_branches: ABSOLUTE FALLBACK '{trt_str}' → '{first_key}'"
    )
    return gmpe_lt[first_key]


# Distance helper for ASM/FSM files

def _asm_fsm_max_dist(region_cfg: dict) -> float:
    """Return max(ShallowDefault, Craton) distance for ASM/FSM file loading.

    ASM area files contain both Shallow Default AND Craton TRT zones.
    Using only the Shallow Default distance (200 km) silently excludes
    Craton zones for intraplate cities (Warsaw, Berlin, Helsinki).
    """
    trt_dist = get_trt_distances(region_cfg)
    return max(trt_dist.get("Shallow Default", 200.0),
               trt_dist.get("Craton", 400.0))


def _dist_for_path(fp: str, region_cfg: dict) -> float:
    """Return the per-FILE load budget (km) for source loading.

    This is the LARGEST TRT cutoff among the source types a file can contain, so
    parse_sources loads every potentially-relevant source. _load_xml_files then
    applies a finer PER-TRT distance to each source, so far Shallow points are
    still trimmed even when loaded under a larger budget.

    SSM (smoothed-seismicity point) files also carry Craton TRT zones (the
    Fennoscandian/Baltic shield points in the main SSM file), so — like ASM/FSM
    — they must use max(ShallowDefault, Craton). Capping the whole SSM file at
    Shallow Default (200 km) previously dropped those Craton points entirely.
    """
    trt_dist = get_trt_distances(region_cfg)
    lp = fp.lower()
    if "interface" in lp or "iface" in lp:
        return trt_dist.get("Subduction Interface", 250.0)
    if "deep" in lp:
        # deep file mixes 'Non-Subduction Deep' and 'Subduction Inslab'; budget
        # is the larger so both parse (per-TRT trim happens in _load_xml_files).
        return max(trt_dist.get("Non-Subduction Deep", 500.0),
                   trt_dist.get("Subduction Inslab", 300.0))
    if "volcanic" in lp or "volc" in lp:
        return trt_dist.get("Volcanic", 50.0)
    # ASM area / FSM fault / SSM point files — all may carry Craton zones.
    return _asm_fsm_max_dist(region_cfg)


# Backwards-compat alias preserved for any external import.
_fast_dist_for_path = _dist_for_path


def _substitute_maxmag_mid(fp: str) -> str:
    """Pass-through. Kept as a no-op so external callers that reference the
    name still work without breakage."""
    return fp


# Site-specific source loading (per-file cache)

def _resolve_region_mesh(region_cfg: Optional[dict]) -> tuple:
    """Return (rupture_mesh_spacing, complex_fault_mesh_spacing, width_of_mfd_bin)
    from the official ESHM20 INI for the region in *region_cfg*.

    Used to feed parse_sources() so Iceland gets rupture_mesh_spacing=2 km
    instead of the main-region default 5 km.
    """
    if not region_cfg:
        return (RUPTURE_MESH_SPACING_MAIN, COMPLEX_FAULT_MESH_SPACING, WIDTH_OF_MFD_BIN)
    region = region_cfg.get("REGION", "main")
    rms  = get_official_setting(region, "rupture_mesh_spacing",      RUPTURE_MESH_SPACING_MAIN)
    cfms = get_official_setting(region, "complex_fault_mesh_spacing", COMPLEX_FAULT_MESH_SPACING)
    wmb  = get_official_setting(region, "width_of_mfd_bin",           WIDTH_OF_MFD_BIN)
    return (
        float(rms  or RUPTURE_MESH_SPACING_MAIN),
        float(cfms or COMPLEX_FAULT_MESH_SPACING),
        float(wmb  or WIDTH_OF_MFD_BIN),
    )


def _load_xml_files(paths: list,
                    site_lat: Optional[float] = None,
                    site_lon: Optional[float] = None,
                    max_dist_km: float = MAXDIST_SUB,
                    area_disc: float = 20.0,
                    approx_complex_as_simple: bool = False,
                    log_loads: bool = True,
                    region_cfg: Optional[dict] = None) -> list:
    """Download + parse XML files; return [(stem, [srcs]), ...] within distance.

    region_cfg (optional)
        When supplied, the region's official rupture_mesh_spacing,
        complex_fault_mesh_spacing, and width_of_mfd_bin are forwarded to
        parse_sources(). For Iceland this lowers rupture_mesh_spacing from
        5 → 2 km, matching the official Iceland INI.
    """
    def _round_coord(v):
        return round(round(v / _SRC_CACHE_GRID) * _SRC_CACHE_GRID, 6)

    lat_r = _round_coord(site_lat) if site_lat is not None else None
    lon_r = _round_coord(site_lon) if site_lon is not None else None

    rms, cfms, wmb = _resolve_region_mesh(region_cfg)
    region_key = (region_cfg.get("REGION") if region_cfg else "main")

    result = []
    for fp in paths:
        # Cache key includes region_key so Iceland (rms=2) and main (rms=5)
        # never share parsed-source caches.
        cache_key = (fp, area_disc, lat_r, lon_r, max_dist_km,
                     approx_complex_as_simple, region_key)

        if cache_key in _PARSED_SRC_CACHE:
            srcs = _PARSED_SRC_CACHE[cache_key]
            if srcs:
                result.append((Path(fp).stem, srcs))
            continue

        xml = fetch_file(fp)
        if not xml:
            logger.warning(f"Could not fetch {fp}")
            _PARSED_SRC_CACHE[cache_key] = []
            continue

        srcs = parse_sources(
            xml,
            site_lat=site_lat,
            site_lon=site_lon,
            max_dist_km=max_dist_km,
            area_disc=area_disc,
            approx_complex_as_simple=approx_complex_as_simple,
            rupture_mesh_spacing=rms,
            complex_fault_mesh_spacing=cfms,
            width_of_mfd_bin=wmb,
        )

        if not srcs:
            _PARSED_SRC_CACHE[cache_key] = []
            continue

        n_parsed = len(srcs)

        if site_lat is not None and site_lon is not None:
            # Per-TRT distance screening: keep each source only if its minimum
            # distance is within its OWN TRT's ESHM20 cutoff (Shallow 200,
            # Craton 400, Deep 500, Inslab 300, Volcanic 50 km, …), capped at
            # the file's load budget. This retains far Craton points while
            # trimming far Shallow points that share the same file, and handles
            # the mixed-TRT (Deep+Inslab) deep file correctly.
            _trt_dist = get_trt_distances(region_cfg or {})
            srcs = [
                s for s in srcs
                if _src_min_dist(site_lat, site_lon, s) <= min(
                    max_dist_km,
                    _trt_dist.get(getattr(s, "tectonic_region_type", ""), max_dist_km),
                )
            ]

        if log_loads and srcs:
            type_counts: dict = {}
            trt_counts: dict = {}
            for s in srcs:
                tname = type(s).__name__.replace("Source", "")
                type_counts[tname] = type_counts.get(tname, 0) + 1
                trt = getattr(s, "tectonic_region_type", "?")
                short = ("ShaDef" if trt == "Shallow Default"
                         else "Craton" if trt == "Craton"
                         else "Iface" if "Interface" in trt
                         else "Inslab" if "Inslab" in trt
                         else "Deep" if "Deep" in trt
                         else "Volc" if "Volcanic" in trt
                         else trt)
                trt_counts[short] = trt_counts.get(short, 0) + 1
            type_str = " ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
            trt_str  = " ".join(f"{k}={v}" for k, v in sorted(trt_counts.items()))
            logger.info(
                f"[LOAD] {Path(fp).stem}: {len(srcs)}/{n_parsed} srcs "
                f"≤{max_dist_km:.0f}km  types=[{type_str}]  TRTs=[{trt_str}]"
            )

        _PARSED_SRC_CACHE[cache_key] = srcs
        if srcs:
            result.append((Path(fp).stem, srcs))
    return result


# LT helpers

def _expand_paths_for_branch(region_cfg: dict, relpaths: list) -> list:
    """Convert relative LT paths to absolute GitLab paths."""
    lt_base = str(PurePosixPath(region_cfg["SRC_LT_PATH"]).parent)
    return [f"{lt_base}/{rp.lstrip('/')}" for rp in relpaths]


def _is_fsm_branch_id(bid: str) -> bool:
    """ESHM20 branch IDs starting with 'fs_' are FSM-family."""
    return bid.lower().startswith("fs_")


def _select_top_asm_fsm(region_cfg: dict,
                        n_asm: int, n_fsm: int) -> list:
    """Select top-N_ASM ASM + top-N_FSM FSM branches separately by weight.

    Separate family selection preserves the 50/50 ASM/FSM partition of the
    original LT.  If combined, FSM branches (max weight ~0.125) would dominate
    over ASM branches (max weight ~0.090), producing biased hazard.

    Each selected set is rescaled so its weights sum to 0.5.

    Cached by (region, n_asm, n_fsm) — branch parsing is expensive and the
    selection is purely a function of the LT structure.
    """
    region = region_cfg["REGION"]
    cache_key = (region, int(n_asm), int(n_fsm))
    if cache_key in _TOPN_SELECTION_CACHE:
        return _TOPN_SELECTION_CACHE[cache_key]

    branches = _get_lt_branches(region_cfg)
    if not branches:
        _TOPN_SELECTION_CACHE[cache_key] = []
        return []

    asm = [(bid, paths, wt) for bid, paths, wt in branches if not _is_fsm_branch_id(bid)]
    fsm = [(bid, paths, wt) for bid, paths, wt in branches if _is_fsm_branch_id(bid)]

    asm.sort(key=lambda b: b[2], reverse=True)
    fsm.sort(key=lambda b: b[2], reverse=True)

    asm_sel = asm[: max(0, n_asm)]
    fsm_sel = fsm[: max(0, n_fsm)]

    asm_sum = sum(b[2] for b in asm_sel)
    fsm_sum = sum(b[2] for b in fsm_sel)
    asm_scale = (0.5 / asm_sum) if asm_sum > 0 else 0.0
    fsm_scale = (0.5 / fsm_sum) if fsm_sum > 0 else 0.0

    out = []
    for bid, relpaths, wt in asm_sel:
        out.append((bid, _expand_paths_for_branch(region_cfg, relpaths),
                    wt * asm_scale))
    for bid, relpaths, wt in fsm_sel:
        out.append((bid, _expand_paths_for_branch(region_cfg, relpaths),
                    wt * fsm_scale))

    logger.info(
        f"[{region}] Top-N LT selection: "
        f"ASM top-{len(asm_sel)} (raw={asm_sum:.4f} → 0.5)  "
        f"FSM top-{len(fsm_sel)} (raw={fsm_sum:.4f} → 0.5)"
    )
    _TOPN_SELECTION_CACHE[cache_key] = out
    return out


def _all_lt_branches(region_cfg: dict) -> list:
    """Return every LT branch as (bid, [absolute_paths], weight). Order preserved."""
    branches = _get_lt_branches(region_cfg)
    return [(bid, _expand_paths_for_branch(region_cfg, relpaths), wt)
            for bid, relpaths, wt in branches]


# Per-branch loader

def _load_branch_sources(bid: str, file_paths: list,
                         region_cfg: dict,
                         site_lat: Optional[float],
                         site_lon: Optional[float],
                         area_disc: float,
                         log_loads: bool = True) -> list:
    """Load + filter every file in a branch; return aggregated list of sources."""
    aggregated: list = []
    for fp in file_paths:
        fp = _substitute_maxmag_mid(fp)
        dist = _dist_for_path(fp, region_cfg)
        is_interface = "/interface" in fp.lower() or "/iface" in fp.lower()
        loaded = _load_xml_files(
            [fp], site_lat, site_lon,
            max_dist_km=dist, area_disc=area_disc,
            approx_complex_as_simple=is_interface,
            log_loads=log_loads,
            region_cfg=region_cfg,
        )
        for _stem, srcs in loaded:
            aggregated.extend(srcs)
    return aggregated


# Main public loader

def get_source_branches(region_cfg=None, site_lat=None,
                        site_lon=None, area_disc=None,
                        asm_max_dist=None, ssm_max_dist=None,
                        fsm_max_dist=None,
                        n_asm: int | None = None,
                        n_fsm: int | None = None) -> list:
    """Return list of (label, sources, weight).

    Loads top-n_asm ASM + top-n_fsm FSM branches (defaults: FAST_N_ASM=3,
    FAST_N_FSM=2), each family rescaled to sum 0.5, plus shared files at
    aggregated LT weight.  area_disc=20 km.

    Raises RuntimeError if no sources can be loaded.
    """
    if region_cfg is None:
        raise ValueError("get_source_branches() requires region_cfg")

    region = region_cfg["REGION"]

    if area_disc is None:
        area_disc = AREA_SOURCE_DISCRETIZATION_FAST

    if n_asm is None:
        n_asm = FAST_N_ASM
    if n_fsm is None:
        n_fsm = FAST_N_FSM

    # Memoise the assembled branch list per (region, rounded site coord, knobs).
    # Aggregated branches reuse the per-file _PARSED_SRC_CACHE under the hood,
    # but assembling and concatenating them across calls also takes measurable
    # time on dense sites; this cache eliminates that overhead for repeat calls
    # at the same site (e.g. bedrock vs. surface Vs30 where source set is
    # identical and Vs30 only affects GMPE evaluation).
    def _round(v):
        return None if v is None else round(round(v / _SRC_CACHE_GRID) * _SRC_CACHE_GRID, 6)
    branch_cache_key = (region, _round(site_lat), _round(site_lon),
                         float(area_disc), int(n_asm), int(n_fsm))
    if branch_cache_key in _BRANCH_AGG_CACHE:
        return _BRANCH_AGG_CACHE[branch_cache_key]

    selected = _select_top_asm_fsm(region_cfg, n_asm, n_fsm)
    if selected:
        branches = _build_branches(
            selected, region_cfg, site_lat, site_lon, area_disc,
        )
        if branches:
            logger.info(
                f"[{region}] Loaded {len(branches)} branches "
                f"(area_disc={area_disc}km)  "
                + " ".join(f"{lbl}={len(s)}@{w:.4f}"
                           for lbl, s, w in branches)
            )
            _BRANCH_AGG_CACHE[branch_cache_key] = branches
            return branches
        logger.warning(
            f"[{region}] Top-N branches yielded 0 nearby sources "
            f"— falling back to per-type loading"
        )
    else:
        logger.warning(
            f"[{region}] LT branches unavailable — "
            f"falling back to per-type loading"
        )

    # Last-resort fallback: best-effort single-file-per-type loading
    branches = _fallback_per_type(region_cfg, site_lat, site_lon, area_disc)
    _BRANCH_AGG_CACHE[branch_cache_key] = branches
    return branches


# Path tags identifying files shared across all LT branches.
# These files are loaded once at their aggregated LT-weight.
# Restricting them to the top-N branches would under-sample their few
# maxmag/cornermag variants and bias hazard for subduction, deep, and SSM sites.
_SHARED_FILE_TAGS = ("/interface_v", "/iface_v", "/deep_v",
                     "/volcanic_v", "/volc_v", "/ssm_v",
                     "_point.xml", "_twingr.xml")


def _is_shared_file(fp: str) -> bool:
    lp = fp.lower()
    return any(tag in lp for tag in _SHARED_FILE_TAGS)


def _build_branches(selected_top: list,
                    region_cfg: dict,
                    site_lat: Optional[float],
                    site_lon: Optional[float],
                    area_disc: float) -> list:
    """Build branch tuples.

    Stage 1: For each top-N branch, load only its primary (non-shared)
    files — the ASM area-source XML or FSM fault XML.  Each tuple carries
    its rescaled top-N weight (ASM set Σ=0.5, FSM set Σ=0.5).

    Stage 2: Load each shared file (interface, deep, volcanic, twingr, ssm
    point) once at its aggregated LT-weight.  merge_source_branches()
    deduplicates by source_id and accumulates rates, so shared files reach
    their exact official LT marginal weight regardless of top-N selection.
    """
    branches: list = []

    # Stage 1: primary files per selected branch
    for bid, file_paths, wt in selected_top:
        primary_paths = [fp for fp in file_paths if not _is_shared_file(fp)]
        aggregated = _load_branch_sources(
            bid, primary_paths, region_cfg,
            site_lat, site_lon, area_disc=area_disc,
        )
        if aggregated:
            branches.append((f"primary_{bid}", aggregated, wt))

    # Stage 2: shared files at aggregated LT-weight
    all_lt = _all_lt_branches(region_cfg)
    shared_weight: dict = {}      # stem → cumulative LT weight
    shared_path: dict = {}        # stem → example absolute path
    for _bid, file_paths, lt_wt in all_lt:
        for fp in file_paths:
            if _is_shared_file(fp):
                stem = Path(fp).stem
                shared_weight[stem] = shared_weight.get(stem, 0.0) + lt_wt
                shared_path.setdefault(stem, fp)

    for stem, fp in shared_path.items():
        wt = shared_weight[stem]
        fp_subst = _substitute_maxmag_mid(fp)
        dist = _dist_for_path(fp_subst, region_cfg)
        is_iface = "/interface" in fp_subst.lower() or "/iface" in fp_subst.lower()
        loaded = _load_xml_files(
            [fp_subst], site_lat, site_lon,
            max_dist_km=dist, area_disc=area_disc,
            approx_complex_as_simple=is_iface,
            region_cfg=region_cfg,
        )
        for label, srcs in loaded:
            branches.append((f"shared_{label}", srcs, wt))

    return branches


def _fallback_per_type(region_cfg, site_lat, site_lon, area_disc) -> list:
    """Load one representative file per source type (last-resort fallback).

    Branch weights mirror the official ESHM20 LT family marginals (NOT 1.0
    each): the ASM area family sums to 0.5 and the FSM fault family to 0.5, so a
    single representative file in each stands in for its family at 0.5; the
    SSM smoothed-seismicity point family marginal is 0.5; the shared interface,
    deep and volcanic types each have marginal 1.0. merge_source_branches scales
    occurrence rates by these weights, so assigning 1.0 to ASM/FSM/SSM (the
    previous behaviour) doubled background/fault seismicity and broke the
    50/50 ASM/FSM partition.
    """
    region = region_cfg["REGION"]
    branches: list = []
    W_ASM_FAMILY = 0.5
    W_FSM_FAMILY = 0.5
    W_SSM_FAMILY = 0.5
    W_SHARED     = 1.0   # interface / deep / volcanic marginals
    asm_max = _asm_fsm_max_dist(region_cfg)
    trt_dist = get_trt_distances(region_cfg)

    all_asm_paths = _xml_files_in(region_cfg["ASM_DIR"])
    if all_asm_paths:
        central = next(
            (p for p in all_asm_paths
             if "mid_abgrs_maxmag_low" in Path(p).stem
             or "mid_abgrs_maxmag_mid" in Path(p).stem),
            all_asm_paths[len(all_asm_paths) // 2],
        )
        for label, srcs in _load_xml_files(
            [central], site_lat, site_lon,
            max_dist_km=asm_max, area_disc=area_disc,
            region_cfg=region_cfg,
        ):
            branches.append((f"asm_{label}", srcs, W_ASM_FAMILY))

    fsm_paths = _xml_files_in(region_cfg["FSM_DIR"])
    if fsm_paths:
        primary = next(
            (p for p in fsm_paths if "SRA_ML" in Path(p).stem.upper()
             or "SRA" in Path(p).stem.upper()), fsm_paths[0]
        )
        for label, srcs in _load_xml_files(
            [primary], site_lat, site_lon,
            max_dist_km=asm_max, area_disc=area_disc,
            region_cfg=region_cfg,
        ):
            branches.append((f"fsm_{label}", srcs, W_FSM_FAMILY))

    ssm_paths = _xml_files_in(region_cfg["SSM_DIR"])
    if ssm_paths:
        # Load SSM points out to the full ASM/FSM budget (Craton zones may be
        # present); per-TRT screening in _load_xml_files trims far Shallow pts.
        for label, srcs in _load_xml_files(
            [ssm_paths[0]], site_lat, site_lon,
            max_dist_km=asm_max, area_disc=area_disc,
            region_cfg=region_cfg,
        ):
            branches.append((f"ssm_{label}", srcs, W_SSM_FAMILY))

    for src_dir, prefix, dist in [
        (region_cfg.get("DEEP_DIR"),  "deep",  trt_dist.get("Non-Subduction Deep", 500.0)),
        (region_cfg.get("IFACE_DIR"), "iface", trt_dist.get("Subduction Interface", 250.0)),
        (region_cfg.get("VOLC_DIR"),  "volc",  trt_dist.get("Volcanic", 50.0)),
    ]:
        for fp in _xml_files_in(src_dir)[:1]:
            for label, srcs in _load_xml_files(
                [fp], site_lat, site_lon,
                max_dist_km=dist, area_disc=area_disc,
                region_cfg=region_cfg,
            ):
                branches.append((f"{prefix}_{label}", srcs, W_SHARED))

    if not branches:
        raise RuntimeError(
            f"[{region}] No ESHM20 sources loaded (fallback exhausted)."
        )
    logger.info(f"[{region}] Fallback per-type: {len(branches)} branches")
    return branches


def clear_cache():
    """Clear all source_loader caches."""
    _CACHE.clear()
    _LT_BRANCHES_CACHE.clear()
    _LT_WEIGHTS_CACHE.clear()
    _XML_DIR_CACHE.clear()
    _PARSED_SRC_CACHE.clear()
    _TOPN_SELECTION_CACHE.clear()
    _BRANCH_AGG_CACHE.clear()
    logger.info("source_loader: all caches cleared")


# ── Diagnostic compatibility helpers ──────────────────────────────────────────
# These helpers are used by diagnostic / validation scripts (check_sources.py,
# val_source.py).  They are thin wrappers over the internal _get_lt_branches /
# _expand_paths_for_branch primitives and do not affect the production hazard
# pipeline.

_SHALLOW_DEFAULT_TRTS = {
    "active shallow crust",
    "stable shallow crust",
    "shallow default",
    "subduction interface",
    "subduction intraslab",
    "non-subduction deep",
    "volcanic",
}


def _get_highest_weight_branch(region_cfg: dict) -> tuple:
    """Return (branch_id, [absolute_paths], weight) for the highest-weight LT branch.

    Returns ('', [], 0.0) if the LT XML cannot be fetched."""
    branches = _get_lt_branches(region_cfg)
    if not branches:
        return "", [], 0.0
    bid, relpaths, wt = max(branches, key=lambda b: b[2])
    return bid, _expand_paths_for_branch(region_cfg, relpaths), wt


def _get_highest_weight_asm_branch(region_cfg: dict) -> tuple:
    """Return (branch_id, [absolute_paths], weight) for the highest-weight ASM branch.

    ASM branches are those whose branch ID does NOT start with 'fs_'.
    Returns ('', [], 0.0) if no ASM branches found."""
    branches = _get_lt_branches(region_cfg)
    if not branches:
        return "", [], 0.0
    asm_only = [b for b in branches if not _is_fsm_branch_id(b[0])]
    if not asm_only:
        return "", [], 0.0
    bid, relpaths, wt = max(asm_only, key=lambda b: b[2])
    return bid, _expand_paths_for_branch(region_cfg, relpaths), wt


def _get_sorted_asm_paths(region_cfg: dict, asm_paths: list) -> list:
    """Return [(absolute_path, file_stem, accumulated_weight), ...] for asm_paths
    sorted by descending LT weight.  Files with no LT weight get 0.0."""
    weight_map = _get_lt_weights_cached(region_cfg)
    items = []
    for fp in asm_paths:
        stem = Path(fp).stem
        items.append((fp, stem, weight_map.get(stem, 0.0)))
    items.sort(key=lambda t: t[2], reverse=True)
    return items
