"""
tools.py — MCP tool implementations for ESHM20 seismic hazard.

Stateful architecture
---------------------
All hazard computations route through HazardKernel.compute_hazard_curve(),
which checks the L0 SessionStore (in-process dict, ~1 µs) before the L1
HazardCache (msgpack disk, ~10 ms) before the L2 PSHA engine (~5–30 s).

_hcurves_result() returns the HazardResult so downstream tools can forward
hcurves directly to compute_cms(), skipping the PSHA step when the site was
already computed in the same session.

Hazard reuse within a session:
    compute_hazard   → L0 stored
    compute_damage   → L0 hit (free)
    compute_risk     → L0 hit (free)
    compute_cms      → L0 hit (free, PSHA skipped inside CMS)
    evaluate_retrofit → baseline + retrofit each get one L0 entry

Public API (one entry per MCP tool)
------------------------------------
tool_download_data, tool_get_city_location, tool_compute_hazard
tool_compute_uhs, tool_compute_spectrum, tool_compute_cms
tool_compute_fragility, tool_compute_damage, tool_compute_risk
tool_list_building_types, tool_get_city_exposure
tool_design_spectrum, tool_estimate_loss, tool_evaluate_retrofit
tool_compute_scenario, tool_cache_stats, tool_session_store_clear
tool_help
"""

import logging
import math
import re

import numpy as np
from openquake.hazardlib.imt import PGA, PGV, SA

from config import (PGA_LEVELS, PGV_LEVELS, SA_PERIODS,
                    get_sa_levels,
                    SUPPORTED_IMS, UNSUPPORTED_IMS_MSG, VS30_BEDROCK)
from geocoder import get_city_latlon, get_country_from_latlon
from gitlab_cache import download_all
from hazard_kernel import kernel
from domain_layer import domain, _resolve_site_and_vs30
from psha_engine import (compute_cms, derive_sd_curves, hazard_to_level)
from source_loader import clear_cache
from vulnerability import (
    compute_damage_probs, compute_fragility_curve, compute_risk_from_hazard,
    compute_scenario_loss, get_fragility, get_vulnerability,
    list_taxonomies, resolve_taxonomy,
    FALLBACK_FRAGILITY, COMMON_TAXONOMIES,
)

logger = logging.getLogger(__name__)


# Shared helpers

# Single supported hazard mode label (the only mode exposed by this package).
_HAZARD_MODE_LABEL = "fast"
# Generic message for any caller still passing a legacy mode value.
_UNSUPPORTED_MODE_MSG = "unsupported hazard mode"


def _validate_mode(args) -> str | None:
    """Return an error string if the caller specified an unsupported mode.

    Accepts: missing/empty mode (defaults to fast), or mode == 'fast'.
    Anything else returns the generic ``unsupported hazard mode`` error.
    """
    raw = args.get("mode")
    if raw is None or str(raw).strip() == "":
        return None
    if str(raw).strip().lower() == _HAZARD_MODE_LABEL:
        return None
    return _UNSUPPORTED_MODE_MSG


def _resolve_site(args):
    """Resolve site coordinates from city name or explicit lat/lon."""
    city    = args.get("city", "").strip()
    country = args.get("country", "").strip()
    lat_ov  = args.get("latitude")
    lon_ov  = args.get("longitude")

    if lat_ov is not None and lon_ov is not None:
        lat, lon = float(lat_ov), float(lon_ov)
        loc_src  = "user-provided coordinates"
        site_name = city or f"({lat:.3f}N, {lon:.3f}E)"
        return lat, lon, site_name, loc_src, None

    if city:
        lat, lon, loc_src = get_city_latlon(city, country=country)
        if lat is None:
            return None, None, city, None, (
                f"Could not locate '{city}'. "
                "Try providing latitude/longitude directly, or add a country hint.")
        return lat, lon, city, loc_src, None

    return None, None, "", None, "Provide 'city' or 'latitude' + 'longitude'."


def _resolve_site_with_usgs_vs30(args):
    """Resolve coordinates and enforce USGS-derived Vs30."""
    lat, lon, site_name, loc_src, vs30, _site_class, err = _resolve_site_and_vs30(args)
    if err:
        return None, None, "", None, None, err
    if lat is None or lon is None or loc_src is None or vs30 is None:
        return None, None, "", None, None, "Failed to resolve site or USGS Vs30."
    return lat, lon, site_name, loc_src, vs30, None


# Stateful helpers — return HazardResult so hcurves can be forwarded

def _hcurves_result(lat, lon, vs30, imts, args):
    """
    Compute hazard curves through the kernel (L0 → L1 → L2).

    Returns the HazardResult so callers can access:
      .hcurves   — {imt_str: rates_array}
      .n_used    — unique sources
      .n_total   — total branch entries
      .from_cache — True on L0/L1 hit

    The result is automatically stored in L0 SessionStore after an L2 miss,
    so subsequent calls for the same (lat, lon, vs30, imts) are free.
    """
    return kernel.compute_hazard_curve(
        lat, lon, vs30=vs30, imts=imts,
        progress_fn = args.get("_progress"),
        n_asm       = args.get("n_asm"),
        n_fsm       = args.get("n_fsm"),
        gmpe_mode   = args.get("gmpe_mode"),
    )


def _hcurves(lat, lon, vs30, imts, args):
    """
    Thin wrapper that returns (hcurves_dict, n_used, n_total).
    Used by tools that only need the curves dict.
    Internally calls _hcurves_result → L0 aware.
    """
    result = _hcurves_result(lat, lon, vs30, imts, args)
    return result.hcurves, result.n_used, result.n_total


def _prob_in_50yr(rp):
    return round((1.0 - math.exp(-50.0 / rp)) * 100.0, 1)


def _tstar_from_taxonomy(taxonomy: str):
    """Return CMS conditioning period T* matching a building's fragility IMT."""
    try:
        imt_str, _ = get_fragility(taxonomy)
        imt_str = str(imt_str)
        if imt_str == "PGA":
            return 0.0
        m = re.search(r"SA\(([\d.]+)\)", imt_str)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def _ductility_note(taxonomy: str):
    if "LFINF" in taxonomy or ("LWAL" in taxonomy and "DNO" in taxonomy):
        return (
            "This building class (LFINF = low-ductility infill frame, or URM DNO = "
            "unreinforced masonry with no seismic design) represents pre-code or "
            "non-engineered construction. High damage probabilities at the 475yr "
            "hazard level are physically correct and expected."
        )
    return None


def _source_model_summary(n_used: int, n_total: int) -> dict:
    ratio = f"{n_total}/{n_used}" if n_used > 0 else "0/0"
    lt_desc = (
        "fast_approx_mean — top-3 ASM + top-2 FSM LT branches (rescaled to "
        "sum 0.5 each), shared files at aggregated LT weight, area_disc=20km, "
        "central GMPE per TRT."
    )
    return {
        "unique_sources_used"               : n_used,
        "screened_from_total_branch_entries": n_total,
        "branch_to_unique_ratio"            : ratio,
        "distance_screening"                : (
            "ASM/FSM ≤ 150 km | SSM ≤ 100 km | "
            "Deep/Interface ≤ 500 km | Volcanic ≤ 100 km"),
        "logic_tree_mode": lt_desc,
    }


# Tools

def tool_download_data(args):
    """Pre-download ESHM20 XML files. Set source_dirs=false to skip branch files."""
    clear_cache()
    result = download_all(source_dirs=bool(args.get("source_dirs", True)))
    result["success"] = True
    result["note"]    = (
        "Cache populated. All subsequent hazard computations read from disk; "
        "no network access needed.")
    return result


def tool_get_city_location(args):
    city = args.get("city", "").strip()
    if not city:
        return {"success": False, "error": "Provide 'city'"}
    lat, lon, src = get_city_latlon(city, country=args.get("country", ""))
    if lat is None:
        return {"success": False, "error": f"Could not locate '{city}'"}
    return {"success": True, "city": city,
            "latitude": lat, "longitude": lon, "geocode_source": src}


def tool_compute_hazard(args):
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    rp       = float(args.get("return_period", 475))
    incl_pgv = bool(args.get("include_pgv", False))
    skip_surface = bool(args.get("bedrock_only", False))

    imts     = ["PGA", "PGV"] if incl_pgv else ["PGA"]

    logger.info(f"compute_hazard {site_name} Tr={rp} vs30={site_vs30}")

    try:
        hc_rock, n_used, n_total = _hcurves(lat, lon, VS30_BEDROCK, imts, args)
    except Exception as e:
        return {"success": False, "error": f"Bedrock PSHA failed: {e}"}

    pga_rock = hazard_to_level(hc_rock[str(PGA())], rp)
    result = {
        "success"            : True,
        "city"               : site_name,
        "latitude"           : round(lat, 4),
        "longitude"          : round(lon, 4),
        "geocode_source"     : loc_src,
        "return_period_yr"   : rp,
        "prob_exceed_50yr_pct": _prob_in_50yr(rp),
        "mode"               : _HAZARD_MODE_LABEL,
        "source_model"       : _source_model_summary(n_used, n_total),
        "data_model"         : "ESHM20 (Danciu et al. 2021)",
        "backend"            : "openquake.hazardlib",
        "bedrock": {
            "Vs30_m_s" : VS30_BEDROCK,
            "PGA_g"    : round(pga_rock, 4),
            "PGA_cm_s2": round(pga_rock * 980.665, 2),
        },
    }
    if incl_pgv and str(PGV()) in hc_rock:
        pgv_rock = hazard_to_level(hc_rock[str(PGV())], rp, levels=PGV_LEVELS)
        result["bedrock"]["PGV_cm_s"] = round(pgv_rock, 3)

    if not skip_surface and abs(site_vs30 - VS30_BEDROCK) > 10:
        try:
            hc_surf, _, _ = _hcurves(lat, lon, site_vs30, imts, args)
        except Exception as e:
            result["surface_error"] = str(e)
            return result
        pga_surf   = hazard_to_level(hc_surf[str(PGA())], rp)
        amp_factor = pga_surf / pga_rock if pga_rock > 0 else float("nan")
        result["surface"] = {
            "Vs30_m_s"     : site_vs30,
            "PGA_g"        : round(pga_surf, 4),
            "PGA_cm_s2"    : round(pga_surf * 980.665, 2),
            "amplification": round(amp_factor, 3),
        }
        if incl_pgv and str(PGV()) in hc_surf:
            pgv_surf = hazard_to_level(hc_surf[str(PGV())], rp, levels=PGV_LEVELS)
            result["surface"]["PGV_cm_s"] = round(pgv_surf, 3)
    else:
        result["surface"] = {"note": f"site_vs30={site_vs30} ≈ bedrock — bedrock result applies"}

    return result


def tool_compute_uhs(args):
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    rp   = float(args.get("return_period", 475))

    def _uhs_from_curves(hcurves, rp):
        pga_val = hazard_to_level(hcurves.get(str(PGA()), np.zeros(len(PGA_LEVELS))), rp)
        sa_uhs  = {"PGA": round(pga_val, 5)}
        sd_uhs  = {}
        sd_dict = derive_sd_curves(hcurves)
        for T in SA_PERIODS:
            sa_key  = str(SA(T))
            sd_key  = f"SD({T}s)"
            sa_lvls = get_sa_levels(T)
            sa_val  = hazard_to_level(
                hcurves.get(sa_key, np.zeros(len(sa_lvls))), rp, levels=sa_lvls)
            sa_uhs[f"SA({T}s)"] = round(sa_val, 5)
            if sd_key in sd_dict:
                sd_levels, sd_rates = sd_dict[sd_key]
                sd_uhs[sd_key] = round(hazard_to_level(sd_rates, rp, levels=sd_levels), 4)
        return sa_uhs, sd_uhs

    try:
        hc_rock, n_used, n_total = _hcurves(lat, lon, VS30_BEDROCK, ["PGA", "SA"], args)
    except Exception as e:
        return {"success": False, "error": f"Bedrock PSHA failed: {e}"}

    sa_rock, sd_rock = _uhs_from_curves(hc_rock, rp)
    result = {
        "success"            : True,
        "city"               : site_name,
        "latitude"           : round(lat, 4),
        "longitude"          : round(lon, 4),
        "geocode_source"     : loc_src,
        "return_period_yr"   : rp,
        "prob_exceed_50yr_pct": _prob_in_50yr(rp),
        "mode"               : _HAZARD_MODE_LABEL,
        "source_model"       : _source_model_summary(n_used, n_total),
        "data_model"         : "ESHM20 (Danciu et al. 2021)",
        "SA_periods_s"       : SA_PERIODS,
        "bedrock": {
            "Vs30_m_s" : VS30_BEDROCK,
            "SA_UHS_g" : sa_rock,
            "SD_UHS_cm": sd_rock,
        },
    }

    if abs(site_vs30 - VS30_BEDROCK) > 10:
        try:
            hc_surf, _, _ = _hcurves(lat, lon, site_vs30, ["PGA", "SA"], args)
        except Exception as e:
            result["surface_error"] = str(e)
            return result
        sa_surf, sd_surf = _uhs_from_curves(hc_surf, rp)
        amp = {
            k: round(sa_surf[k] / sa_rock[k], 3) if sa_rock.get(k, 0) > 0 else None
            for k in sa_rock
        }
        result["surface"] = {
            "Vs30_m_s"        : site_vs30,
            "SA_UHS_g"        : sa_surf,
            "SD_UHS_cm"       : sd_surf,
            "SA_amplification": amp,
        }
    else:
        result["surface"] = {"note": f"site_vs30={site_vs30} ≈ bedrock — bedrock result applies"}

    return result


def tool_compute_spectrum(args):
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    rp       = float(args.get("return_period", 475))
    incl_pgv = bool(args.get("include_pgv", False))
    imts     = ["PGA", "SA"] + (["PGV"] if incl_pgv else [])

    def _spectrum(hcurves, vs30_label):
        pga  = hazard_to_level(hcurves.get(str(PGA()), np.zeros(len(PGA_LEVELS))), rp)
        spec = {
            "Vs30_m_s": vs30_label,
            "PGA_g"   : round(pga, 5),
            "SA_g"    : {"PGA": round(pga, 5)},
            "SD_cm"   : {},
        }
        sd_dict = derive_sd_curves(hcurves)
        for T in SA_PERIODS:
            sa_lvls = get_sa_levels(T)
            sa_val  = hazard_to_level(
                hcurves.get(str(SA(T)), np.zeros(len(sa_lvls))), rp, levels=sa_lvls)
            spec["SA_g"][f"T={T}s"] = round(sa_val, 5)
            sd_key = f"SD({T}s)"
            if sd_key in sd_dict:
                sd_levels, sd_rates = sd_dict[sd_key]
                spec["SD_cm"][f"T={T}s"] = round(
                    hazard_to_level(sd_rates, rp, levels=sd_levels), 4)
        if incl_pgv and str(PGV()) in hcurves:
            spec["PGV_cm_s"] = round(
                hazard_to_level(hcurves[str(PGV())], rp, levels=PGV_LEVELS), 3)
        return spec

    try:
        hc_rock, n_used, n_total = _hcurves(lat, lon, VS30_BEDROCK, imts, args)
    except Exception as e:
        return {"success": False, "error": f"Bedrock PSHA failed: {e}"}

    result = {
        "success"            : True,
        "city"               : site_name,
        "latitude"           : round(lat, 4),
        "longitude"          : round(lon, 4),
        "geocode_source"     : loc_src,
        "return_period_yr"   : rp,
        "prob_exceed_50yr_pct": _prob_in_50yr(rp),
        "mode"               : _HAZARD_MODE_LABEL,
        "source_model"       : _source_model_summary(n_used, n_total),
        "data_model"         : "ESHM20 (Danciu et al. 2021)",
        "SA_periods_s"       : SA_PERIODS,
        "bedrock"            : _spectrum(hc_rock, VS30_BEDROCK),
        "unsupported_IMs_note": UNSUPPORTED_IMS_MSG,
    }

    if abs(site_vs30 - VS30_BEDROCK) > 10:
        try:
            hc_surf, _, _ = _hcurves(lat, lon, site_vs30, imts, args)
            result["surface"] = _spectrum(hc_surf, site_vs30)
        except Exception as e:
            result["surface_error"] = str(e)
    else:
        result["surface"] = {"note": "site_vs30 ≈ bedrock — bedrock applies"}

    return result


def tool_compute_cms(args):
    """
    Compute Conditional Mean Spectrum (CMS).

    STATEFUL OPTIMISATION
    ---------------------
    1. Call _hcurves_result() to get the HazardResult.
       If this site was already computed in the current session (L0 hit),
       the result is returned in ~1 µs with from_cache=True.
    2. Pass hcurves=hc_result.hcurves into compute_cms().
       compute_cms accepts hcurves= directly and SKIPS Steps 1+2 (PSHA) —
       only disaggregation + GMPE evaluation run.
    Result: ~5 s instead of ~15 s for CMS on a cached site.
    """
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    rp   = float(args.get("return_period", 475))
    if rp <= 0:
        return {"success": False, "error": "return_period must be > 0"}

    building      = args.get("building_type", "").strip()
    T_star_given  = "T_star" in args
    T_star        = float(args.get("T_star", 1.0))

    if not T_star_given and building:
        taxonomy     = resolve_taxonomy(building)
        t_from_bldg  = _tstar_from_taxonomy(taxonomy)
        if t_from_bldg is not None:
            T_star = t_from_bldg
            logger.info(f"T* auto-set to {T_star}s from building '{building}'")

    valid_periods = [0.0] + list(SA_PERIODS)
    if T_star not in valid_periods:
        return {"success": False,
                "error": f"T_star={T_star}s not supported. Choose from: {valid_periods}"}

    logger.info(
        f"compute_cms {site_name} T*={T_star}s Tr={rp} vs30={site_vs30}")

    # ------------------------------------------------------------------
    # STATEFUL: fetch hcurves via kernel (L0 hit if already computed)
    # ------------------------------------------------------------------
    try:
        hc_result = _hcurves_result(lat, lon, site_vs30, ["PGA", "SA"], args)
        hcurves   = hc_result.hcurves   # passed to compute_cms to skip PSHA
        from_cache = hc_result.from_cache
    except Exception as e:
        return {"success": False, "error": f"Hazard computation failed: {e}"}

    # ------------------------------------------------------------------
    # CMS — passes hcurves from L0; compute_cms skips PSHA when hcurves provided
    # ------------------------------------------------------------------
    try:
        cms_result = compute_cms(
            lat, lon, vs30=site_vs30,
            T_star=T_star, return_period=rp,
            progress_fn=args.get("_progress"),
            hcurves=hcurves,   # STATEFUL: L0 hcurves forwarded
            n_asm=args.get("n_asm"),
            n_fsm=args.get("n_fsm"),
            gmpe_mode=args.get("gmpe_mode"),
        )
    except Exception as e:
        logger.error(f"CMS computation failed: {e}", exc_info=True)
        return {"success": False, "error": f"CMS computation failed: {e}"}

    return {
        "success"                 : True,
        "city"                    : site_name,
        "latitude"                : round(lat, 4),
        "longitude"               : round(lon, 4),
        "geocode_source"          : loc_src,
        "return_period_yr"        : rp,
        "prob_exceed_50yr_pct"    : _prob_in_50yr(rp),
        "mode"                    : _HAZARD_MODE_LABEL,
        "conditioning_period"     : T_star,
        "T_star_source"           : (
            f"auto-derived from building '{building}' (fragility IMT = SA({T_star}s))"
            if (not T_star_given and building) else "user-specified"),
        "data_model"              : "ESHM20 (Danciu et al. 2021)",
        "correlation_model"       : "Baker & Jayaram (2008)",
        "reference"               : (
            "Baker JW (2011) Conditional Mean Spectrum: Tool for ground "
            "motion selection. J. Struct. Eng. 137(3), 322–331."),
        "Vs30_m_s"                : site_vs30,
        "target_Sa_g"             : cms_result["target_Sa_g"],
        "SA_periods_s"            : SA_PERIODS,
        "disaggregation"          : cms_result["disaggregation"],
        "CMS_Sa_g"                : cms_result["CMS_Sa_g"],
        "CMS_conditional_sigma"   : cms_result["CMS_conditional_sigma"],
        "CMS_conditional_epsilon" : cms_result["CMS_conditional_epsilon"],
        "UHS_Sa_g"                : cms_result["UHS_Sa_g"],
        "source_model"            : _source_model_summary(
            hc_result.n_used, hc_result.n_total),
        # Stateful diagnostics
        "hazard_from_cache"       : from_cache,
        "hazard_reused_from_session": cms_result.get("hazard_reused", False),
        "interpretation": (
            "CMS_Sa_g is the expected response spectrum conditioned on "
            f"SA({T_star}s)={cms_result['target_Sa_g']:.4f}g at Tr={rp}yr. "
            "UHS_Sa_g is the Uniform Hazard Spectrum (typically conservative). "
            "Use CMS as the target spectrum for nonlinear dynamic analysis."
        ),
    }


def tool_compute_fragility(args):
    building  = args.get("building_type", "RC_mid_rise")
    taxonomy  = resolve_taxonomy(building)
    n_points  = int(args.get("n_points", 50))
    try:
        result = compute_fragility_curve(taxonomy, n_points=n_points)
    except Exception as e:
        return {"success": False, "error": f"Fragility computation failed: {e}"}
    return {
        "success"            : True,
        "building_type"      : building,
        "taxonomy_GEM"       : taxonomy,
        "imt"                : result["imt"],
        "fragility_model"    : "ESRM20 (Romão et al. 2021, Crowley et al. 2021)",
        "convention"         : "P(DS≥ds|IML=x) = Φ(ln(x/median)/beta)",
        "params"             : result["params"],
        "n_points"           : len(result["imls"]),
        "imls_g"             : [round(v, 5) for v in result["imls"]],
        "P_exceed_slight"    : [round(v, 4) for v in result["P_exceed"]["slight"]],
        "P_exceed_moderate"  : [round(v, 4) for v in result["P_exceed"]["moderate"]],
        "P_exceed_extensive" : [round(v, 4) for v in result["P_exceed"]["extensive"]],
        "P_exceed_complete"  : [round(v, 4) for v in result["P_exceed"]["complete"]],
    }


def tool_compute_damage(args):
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    rp        = float(args.get("return_period", 475))
    building  = args.get("building_type", "RC_mid_rise")
    taxonomy  = resolve_taxonomy(building)
    repl_cost = args.get("replacement_cost")
    if repl_cost is not None:
        repl_cost = float(repl_cost)

    logger.info(f"compute_damage {site_name} Tr={rp} tax={taxonomy}")

    try:
        hcurves, n_used, n_total = _hcurves(lat, lon, site_vs30, ["PGA", "SA"], args)
    except Exception as e:
        return {"success": False, "error": f"PSHA failed: {e}"}

    imt_used, frag = get_fragility(taxonomy)
    imt_key = str(imt_used)
    m = re.search(r"SA\(([\d.]+)\)", imt_key)
    if m:
        imt_key = str(SA(float(m.group(1))))

    rates = hcurves.get(imt_key)
    if rates is None:
        rates = hcurves.get(str(PGA()))
    if rates is None:
        return {"success": False, "error": f"No hazard curve for {imt_used}"}

    _sa_T   = float(m.group(1)) if m else None
    _sa_lvls = get_sa_levels(_sa_T) if _sa_T is not None else PGA_LEVELS
    sa_at_rp = hazard_to_level(rates, rp, levels=_sa_lvls)
    damage   = compute_scenario_loss(sa_at_rp, taxonomy, replacement_cost=repl_cost)
    duct_note = _ductility_note(taxonomy)

    out = {
        "success"             : True,
        "city"                : site_name,
        "latitude"            : round(lat, 4),
        "longitude"           : round(lon, 4),
        "geocode_source"      : loc_src,
        "return_period_yr"    : rp,
        "prob_exceed_50yr_pct": _prob_in_50yr(rp),
        "mode"                : _HAZARD_MODE_LABEL,
        "Vs30_m_s"            : site_vs30,
        "building_type"       : building,
        "taxonomy_GEM"        : taxonomy,
        "data_model"          : "ESHM20 hazard + ESRM20 vulnerability (Crowley et al. 2021)",
        "source_model"        : _source_model_summary(n_used, n_total),
        **damage,
    }
    if duct_note:
        out["vulnerability_note"] = duct_note
    return out


def tool_compute_risk(args):
    err = _validate_mode(args)
    if err:
        return {"success": False, "error": err}

    lat, lon, site_name, loc_src, site_vs30, err = _resolve_site_with_usgs_vs30(args)
    if err:
        return {"success": False, "error": err}

    building          = args.get("building_type", "RC_mid_rise")
    taxonomy          = resolve_taxonomy(building)
    repl_cost         = args.get("replacement_cost")
    user_supplied_cost = repl_cost is not None
    exposure_cost_info = None
    n_occupants        = None
    loss_type          = args.get("loss_type", "structural")

    if loss_type not in ("structural", "occupants"):
        return {"success": False,
                "error": f"loss_type must be 'structural' or 'occupants', got {loss_type!r}"}
    if repl_cost is not None:
        repl_cost = float(repl_cost)

    if (not user_supplied_cost) or loss_type == "occupants":
        try:
            from exposure import get_replacement_cost_for_taxonomy
            country_hint = args.get("country", "")
            country = country_hint.strip().replace(" ", "_") if country_hint else ""
            if not country:
                country, _src = get_country_from_latlon(lat, lon)
            if country:
                exposure_cost_info = get_replacement_cost_for_taxonomy(
                    lat, lon, country, taxonomy, radius_km=30.0)
            if (not user_supplied_cost and loss_type == "structural"
                    and exposure_cost_info
                    and exposure_cost_info.get("per_building_eur", 0) > 0):
                repl_cost = exposure_cost_info["per_building_eur"]
            if loss_type == "occupants" and exposure_cost_info:
                n_occupants = exposure_cost_info.get("avg_occupants_per_building")
        except Exception as e:
            logger.warning(f"Exposure cost auto-fetch failed: {e}")

    logger.info(f"compute_risk {site_name} tax={taxonomy} loss_type={loss_type}")

    try:
        hcurves, n_used, n_total = _hcurves(lat, lon, site_vs30, ["PGA", "SA"], args)
    except Exception as e:
        return {"success": False, "error": f"PSHA failed: {e}"}

    rps = [50, 100, 200, 475, 975, 2475]
    try:
        risk = compute_risk_from_hazard(
            hcurves, taxonomy,
            replacement_cost=repl_cost,
            return_periods=rps,
            loss_type=loss_type,
            n_occupants=n_occupants,
        )
    except Exception as e:
        return {"success": False, "error": f"Risk computation failed: {e}"}

    duct_note = _ductility_note(taxonomy)
    out = {
        "success"                 : True,
        "city"                    : site_name,
        "latitude"                : round(lat, 4),
        "longitude"               : round(lon, 4),
        "geocode_source"          : loc_src,
        "mode"                    : _HAZARD_MODE_LABEL,
        "Vs30_m_s"                : site_vs30,
        "building_type"           : building,
        "taxonomy_GEM"            : taxonomy,
        "data_model"              : "ESHM20 hazard + ESRM20 vulnerability (Crowley et al. 2021)",
        "source_model"            : _source_model_summary(n_used, n_total),
        "AAL_loss_ratio"          : risk["AAL_ratio"],
        **({"AAL_currency": risk.get("AAL_currency")} if loss_type == "structural" else {}),
        **({"AAL_persons":  risk.get("AAL_persons")}
           if loss_type == "occupants" and "AAL_persons" in risk else {}),
        "replacement_cost"        : repl_cost,
        "replacement_cost_source" : (
            "user-provided" if user_supplied_cost else
            "ESRM20 exposure model (auto)" if repl_cost is not None else
            "not available"),
        "return_period_losses"    : {
            f"{rp}yr": data for rp, data in risk["return_period_losses"].items()},
        "imt_used"                : risk["imt_used"],
        "loss_type"               : risk["loss_type"],
        "vulnerability_source"    : risk["vulnerability_source"],
        "weighted_functions"      : risk["weighted_functions"],
        "fragility_source"        : "ESRM20 (Romão et al. 2021)",
        "vulnerability_ref"       : (
            "Crowley H et al. (2021) European Seismic Risk Model (ESRM20). "
            "EFEHR Technical Report 002. DOI: 10.7414/EUC-EFEHR-TR002-ESRM20"),
    }
    if exposure_cost_info and not user_supplied_cost:
        out["exposure_cost_detail"] = {
            k: v for k, v in exposure_cost_info.items() if k != "source"}
    if duct_note:
        out["vulnerability_note"] = duct_note
    return out


def tool_list_building_types(args):
    taxonomies = list_taxonomies()
    return {
        "success": True,
        "building_types": {
            alias: {
                "taxonomy_GEM" : code,
                "has_fragility": code in FALLBACK_FRAGILITY,
            }
            for alias, code in taxonomies.items()
        },
    }


def tool_get_city_exposure(args):
    from geocoder import get_city_latlon as _gcl

    city    = args.get("city", "").strip()
    country = args.get("country", "").strip()
    lat_ov  = args.get("latitude")
    lon_ov  = args.get("longitude")
    radius  = float(args.get("radius_km", 30.0))
    occ_arg = args.get("occ_types")
    building = args.get("building_type", "")

    if lat_ov is not None and lon_ov is not None:
        lat, lon  = float(lat_ov), float(lon_ov)
        site_name = city or f"({lat:.3f}N, {lon:.3f}E)"
        loc_src   = "user-provided coordinates"
    elif city:
        lat, lon, loc_src = _gcl(city, country=country)
        if lat is None:
            return {"success": False, "error": f"Could not geocode '{city}'."}
        site_name = city
    else:
        return {"success": False, "error": "Provide city or latitude+longitude."}

    if isinstance(occ_arg, str):
        occ_types = [s.strip() for s in occ_arg.split(",")]
    elif isinstance(occ_arg, list):
        occ_types = occ_arg
    else:
        occ_types = ["Res", "Com", "Ind"]
    valid     = {"Res", "Com", "Ind"}
    occ_types = [o for o in occ_types if o in valid] or ["Res", "Com", "Ind"]

    try:
        from exposure import (
            get_exposure_at_point, get_replacement_cost_for_taxonomy,
            exposure_summary_to_dict,
        )
        from vulnerability import resolve_taxonomy as _rt
    except ImportError as e:
        return {"success": False, "error": f"exposure module not available: {e}"}

    country_fn = country.strip().replace(" ", "_") if country else ""
    if not country_fn:
        country_fn, country_src = get_country_from_latlon(lat, lon)
        if not country_fn:
            return {"success": False, "error": "Could not resolve country — provide 'country' explicitly."}
    else:
        country_src = "user hint"

    summary = get_exposure_at_point(lat, lon, country_fn,
                                    radius_km=radius, occ_types=occ_types)
    if summary is None:
        return {"success": False,
                "error": f"No ESRM20 exposure files found for country='{country_fn}'."}

    result = {
        "success"        : True,
        "site_name"      : site_name,
        "latitude"       : round(lat, 4),
        "longitude"      : round(lon, 4),
        "geocode_source" : loc_src,
        "country"        : country_fn,
        "country_source" : country_src,
        **exposure_summary_to_dict(summary),
    }

    if building:
        taxonomy  = _rt(building)
        cost_info = get_replacement_cost_for_taxonomy(lat, lon, country_fn, taxonomy,
                                                       radius_km=radius)
        if cost_info:
            result["replacement_cost_for_taxonomy"] = {
                "building_type": building,
                "taxonomy_GEM" : taxonomy,
                **cost_info,
            }
    return result


def tool_design_spectrum(args):
    """Engineering design spectrum workflow (city + EC8 class → spectrum + CMS)."""
    return domain.design_spectrum(args)


def tool_estimate_loss(args):
    """Risk assessment workflow (city + building + value → AAL + damage)."""
    return domain.estimate_loss(args)


def tool_evaluate_retrofit(args):
    """Retrofit evaluation (before/after building → risk reduction + annual benefit)."""
    return domain.evaluate_retrofit(args)


def tool_compute_scenario(args):
    """Scenario earthquake assessment (M + R + Vs30 → spectrum + damage)."""
    return domain.scenario_assessment(args)


def tool_cache_stats(args):
    """
    Return cache statistics for L0 SessionStore + L1 HazardCache + source loader.

    L0 (SessionStore): in-process hits/misses/hit_rate since server start.
    L1 (HazardCache):  disk-backed hits/misses/storage.
    Source cache:      parsed OQ XML objects in memory.
    """
    from hazard_cache import cache
    from source_loader import _PARSED_SRC_CACHE

    l1_stats = cache.stats()
    l0_stats = kernel.session_store_stats()

    n_parsed_files   = len(_PARSED_SRC_CACHE)
    n_parsed_sources = sum(len(v) for v in _PARSED_SRC_CACHE.values())

    return {
        "success"           : True,
        "session_store_L0"  : {
            **l0_stats,
            "description"   : (
                "In-process Python dict. Entries live for TTL_seconds after insertion. "
                "A hit means PSHA was completely skipped for this tool call (~1 µs). "
                "Populated automatically on every kernel.compute_hazard_curve() call."
            ),
        },
        "hazard_cache_L1"   : {
            **l1_stats,
            "description"   : (
                "In-process LRU + msgpack on-disk cache. "
                "Checked only on L0 miss. A hit deserialises numpy arrays from disk "
                "in ~10 ms instead of rerunning PSHA (~5–30 s)."
            ),
        },
        "parsed_source_cache": {
            "cached_files"      : n_parsed_files,
            "total_source_objects": n_parsed_sources,
            "description"       : (
                "In-process cache of parsed OQ source objects. Eliminates repeated "
                "XML parse passes — large SSM files (136 K PointSources) parse once "
                "and are reused across all branches and Vs30 calls."
            ),
        },
        "registered_engines": kernel.list_engines(),
        "note"              : (
            "L0 entries expire after {ttl}s and are evicted LRU at {max} entries. "
            "Call session_store_clear to evict L0 entries on demand."
        ).format(
            ttl=l0_stats.get("ttl_seconds", 300),
            max=l0_stats.get("max_entries",  64),
        ),
    }


def tool_session_store_clear(args):
    """
    Evict all entries from the L0 SessionStore.

    Use when you want to force fresh PSHA computation on the next tool call
    (e.g. after updating source model files or changing vs30 assumptions).
    Does NOT affect L1 HazardCache (disk) or parsed source cache.

    Returns the number of entries evicted.
    """
    n_cleared = kernel.session_store_clear()
    return {
        "success"        : True,
        "entries_cleared": n_cleared,
        "note"           : (
            f"Evicted {n_cleared} entries from L0 SessionStore. "
            "Next hazard call will recompute or fall through to L1/L2 cache."
        ),
    }


# Help / discovery tool

_TOOL_CATALOGUE = {
    "download_eshm20_data": {
        "group"      : "setup",
        "one_line"   : "Pre-fetch ESHM20 source XML to local cache.",
        "when_to_use": "Run once before first hazard computation.",
        "key_inputs" : ["source_dirs (bool, default true)"],
        "outputs"    : ["files_downloaded", "cache_path"],
        "example"    : {},
    },
    "get_city_location": {
        "group"      : "setup",
        "one_line"   : "Geocode a European city name → lat/lon.",
        "when_to_use": "Use when you have a city name but need coordinates.",
        "key_inputs" : ["city (required)", "country (optional hint)"],
        "outputs"    : ["latitude", "longitude", "geocode_source"],
        "example"    : {"city": "Istanbul", "country": "Turkey"},
    },
    "cache_stats": {
        "group"      : "setup",
        "one_line"   : "Show L0 SessionStore + L1 HazardCache statistics.",
        "when_to_use": "Diagnose cache performance; check if L0 is working.",
        "key_inputs" : [],
        "outputs"    : ["session_store_L0", "hazard_cache_L1", "parsed_source_cache"],
        "example"    : {},
    },
    "session_store_clear": {
        "group"      : "setup",
        "one_line"   : "Evict all L0 SessionStore entries.",
        "when_to_use": "Force fresh PSHA after changing source model files.",
        "key_inputs" : [],
        "outputs"    : ["entries_cleared"],
        "example"    : {},
    },
    "compute_hazard": {
        "group"      : "hazard",
        "one_line"   : "PGA (and optionally PGV) at bedrock + surface.",
        "when_to_use": "Quick single-number hazard check.",
        "key_inputs" : ["city OR latitude+longitude", "return_period (yr)"],
        "outputs"    : ["PGA_g (bedrock + surface)", "amplification"],
        "example"    : {"city": "Lisbon", "return_period": 475},
    },
    "compute_uhs": {
        "group"      : "hazard",
        "one_line"   : "Uniform Hazard Spectrum — SA(T) and SD(T) at all periods.",
        "when_to_use": "Spectrum at a return period across all 17 SA periods.",
        "key_inputs" : ["city OR lat/lon", "return_period"],
        "outputs"    : ["SA_UHS_g", "SD_UHS_cm at 17 periods + PGA"],
        "example"    : {"city": "Athens", "return_period": 475},
    },
    "compute_cms": {
        "group"      : "hazard",
        "one_line"   : "Conditional Mean Spectrum conditioned on SA(T*).",
        "when_to_use": "NLTHA ground motion selection. STATEFUL — reuses L0 if already computed.",
        "key_inputs" : ["city OR lat/lon", "T_star (s)", "building_type (auto-sets T*)", "return_period"],
        "outputs"    : ["CMS_Sa_g", "CMS_conditional_sigma", "UHS_Sa_g", "disaggregation",
                        "hazard_from_cache", "hazard_reused_from_session"],
        "example"    : {"city": "Lisbon", "building_type": "RC_mid_rise", "return_period": 475},
    },
    "compute_damage": {
        "group"      : "vulnerability",
        "one_line"   : "Damage state probabilities at the site hazard level.",
        "when_to_use": "PSHA → fragility → P(DS). STATEFUL — L0 reused across tools.",
        "key_inputs" : ["city OR lat/lon", "building_type", "return_period"],
        "outputs"    : ["P_exceed per DS", "P_in_state", "expected_loss_ratio"],
        "example"    : {"city": "Naples", "building_type": "masonry_unreinf"},
    },
    "compute_risk": {
        "group"      : "vulnerability",
        "one_line"   : "Average Annual Loss (AAL) by convolving hazard × vulnerability.",
        "when_to_use": "Long-term risk metric. STATEFUL — L0 reused if compute_damage ran first.",
        "key_inputs" : ["city OR lat/lon", "building_type", "replacement_cost", "loss_type"],
        "outputs"    : ["AAL_loss_ratio", "AAL_currency", "return_period_losses"],
        "example"    : {"city": "Lisbon", "building_type": "RC_mid_rise", "replacement_cost": 1e6},
    },
    "design_spectrum": {
        "group"      : "workflow",
        "one_line"   : "City + EC8 site class → SA/SD design spectrum + CMS.",
        "when_to_use": "Structural design. STATEFUL — CMS reuses site hcurves from same call.",
        "key_inputs" : ["city OR lat/lon", "site_class: A|B|C|D|E", "return_period", "T_star"],
        "outputs"    : ["SA_g", "SD_cm", "CMS_Sa_g", "EC8 site class info"],
        "example"    : {"city": "Madrid", "site_class": "C", "T_star": 0.5},
    },
    "estimate_loss": {
        "group"      : "workflow",
        "one_line"   : "Building + asset value → AAL + damage probabilities.",
        "when_to_use": "One-call risk summary. STATEFUL — ONE PSHA for all downstream steps.",
        "key_inputs" : ["city OR lat/lon", "building_type", "replacement_cost", "loss_type"],
        "outputs"    : ["AAL_loss_ratio", "AAL_currency", "damage probs at design Tr"],
        "example"    : {"city": "Rome", "building_type": "masonry_unreinf", "replacement_cost": 8e5},
    },
    "evaluate_retrofit": {
        "group"      : "workflow",
        "one_line"   : "Before/after building → risk reduction + annual benefit.",
        "when_to_use": "Retrofit value quantification. STATEFUL — ONE PSHA for both buildings.",
        "key_inputs" : ["city OR lat/lon", "baseline_building", "retrofitted_building", "replacement_cost"],
        "outputs"    : ["AAL_baseline", "AAL_retrofitted", "AAL_reduction_pct", "annual_benefit"],
        "example"    : {"city": "Athens", "baseline_building": "masonry_unreinf",
                        "retrofitted_building": "RC_mid_rise"},
    },
}

_VS30_TABLE = {"A": 800, "B": 560, "C": 270, "D": 150, "E": 100}


def tool_help(args):
    topic = args.get("topic", "").strip().lower()

    if topic in _TOOL_CATALOGUE:
        t = _TOOL_CATALOGUE[topic]
        return {
            "success"    : True,
            "tool"       : topic,
            "group"      : t["group"],
            "summary"    : t["one_line"],
            "when_to_use": t["when_to_use"],
            "key_inputs" : t["key_inputs"],
            "outputs"    : t["outputs"],
            "example_call": {topic: t["example"]},
        }

    if topic in ("site", "vs30", "site_class"):
        return {
            "success"        : True,
            "topic"          : "site characterisation",
            "site_class_table": _VS30_TABLE,
            "guidance"       : (
                "EC8 site class → typical Vs30:\n"
                "  A (rock): Vs30 ≥ 800 m/s\n"
                "  B (stiff soil): 360–800 m/s (~560)\n"
                "  C (medium soil): 180–360 m/s (~270)\n"
                "  D (soft soil): < 180 m/s (~150)\n"
                "  E (shallow soft): thin soft over rock (~100)"
            ),
        }

    if topic in ("building", "taxonomy"):
        taxonomies = list_taxonomies()
        return {
            "success"  : True,
            "topic"    : "building types",
            "available": {
                alias: {"GEM_code": code, "has_fragility": code in FALLBACK_FRAGILITY}
                for alias, code in taxonomies.items()
            },
        }

    if topic in ("workflow", "workflows"):
        return {
            "success" : True,
            "topic"   : "recommended workflows",
            "stateful_note": (
                "The server is stateful — hazard curves computed in one tool call "
                "are stored in the L0 SessionStore (~1 µs per subsequent hit). "
                "Recommended: call compute_hazard or compute_spectrum FIRST, "
                "then compute_cms / compute_damage / compute_risk — all will be free."
            ),
            "workflows": {
                "structural_design": {
                    "sequence": [
                        "1. design_spectrum(city, site_class, building_type)",
                        "   → UHS + CMS in one call; CMS reuses bedrock/site hcurves from L0",
                    ],
                },
                "risk_assessment": {
                    "sequence": [
                        "1. estimate_loss(city, building_type, replacement_cost)",
                        "   → ONE PSHA call; damage + AAL + return-period losses",
                        "2. Or: compute_hazard → compute_damage → compute_risk",
                        "   → calls 2 and 3 are L0 hits (free)",
                    ],
                },
                "cms_after_hazard": {
                    "sequence": [
                        "1. compute_hazard(city, ...)     ← PSHA runs, stored in L0",
                        "2. compute_cms(city, T_star=1.0) ← L0 hit, PSHA skipped inside CMS",
                        "   → ~5 s instead of ~15 s",
                    ],
                },
            },
        }

    if topic in ("mode",):
        return {
            "success": True,
            "topic"  : "computation mode",
            "fast"   : {
                "description": (
                    "Top-N_ASM ASM + top-N_FSM FSM LT branches (rescaled to 0.5 each), "
                    "central GMPE per TRT (or 3-branch Gauss-Hermite via gmpe_mode='3'). "
                    "Runtime: 5–60 s warm cache."),
                "knobs"      : "n_asm (default 3), n_fsm (default 2), gmpe_mode ('1' or '3')",
                "use_when"   : "All hazard requests in this package use this mode.",
            },
        }

    # Default: grouped overview
    groups = {}
    for name, t in _TOOL_CATALOGUE.items():
        groups.setdefault(t["group"], []).append({
            "tool"   : name,
            "summary": t["one_line"],
        })

    return {
        "success"      : True,
        "topic"        : "all tools overview",
        "tools_by_group": groups,
        "stateful_note": (
            "The server is STATEFUL. Hazard curves computed by any tool are stored in "
            "the L0 SessionStore for 300 s. Subsequent tool calls for the same site "
            "hit L0 (~1 µs) and skip PSHA entirely. Call cache_stats to inspect hits."
        ),
        "quick_start"  : (
            "1) download_eshm20_data  "
            "2) design_spectrum(city, site_class)  "
            "3) estimate_loss(city, building_type)"
        ),
    }
