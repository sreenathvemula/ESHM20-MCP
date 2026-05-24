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
        progress_fn   = args.get("_progress"),
        n_asm         = args.get("n_asm"),
        n_fsm         = args.get("n_fsm"),
        gmpe_mode     = args.get("gmpe_mode"),
        gmpe_override = args.get("gmpe_override"),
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
    if ("LFINF" in taxonomy and any(c in taxonomy for c in ("CDN", "CDL"))) \
       or ("LWAL" in taxonomy and "DNO" in taxonomy):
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


# ---------------------------------------------------------------------------
# Plot-emit helper: wires a generated PNG into (a) on-disk save (per prefs),
# (b) the session report (per auto_report), and (c) the MCP response inline
# images (per inline_image). Compute tools call this once per artefact.
# ---------------------------------------------------------------------------
import base64 as _b64


def _site_label(result: dict) -> str:
    """Human-readable site label for the report grouping key."""
    city = result.get("city") or result.get("site_name") or ""
    lat = result.get("latitude")
    lon = result.get("longitude")
    if lat is not None and lon is not None:
        return f"{city} ({float(lat):.3f}N, {float(lon):.3f}E)".strip()
    return city or "(unknown site)"


def _sa_dict_to_list(sa_g: dict, periods=None):
    """Extract SA values in canonical [PGA, *SA_PERIODS] order from any of
    the dict key conventions used in this codebase:
        compute_spectrum:   {"PGA": v, "T=0.05s": v, "T=0.1s": v, ...}
        compute_uhs/cms:    {"PGA": v, "SA(0.05s)": v, "SA(0.1s)": v, ...}
    Missing keys default to 0.0.
    """
    Ts = list(periods) if periods is not None else list(SA_PERIODS)
    out = [float(sa_g.get("PGA", 0.0))]
    for T in Ts:
        v = sa_g.get(f"SA({T}s)")
        if v is None:
            v = sa_g.get(f"T={T}s")
        out.append(float(v) if v is not None else 0.0)
    return out


def _emit_plot(result: dict,
               *,
               kind: str,
               title: str,
               plot_fn,
               plot_kwargs: dict | None = None,
               summary_for_report: dict | None = None,
               interpretation: str = "") -> None:
    """Generate a plot via ``plot_fn(**plot_kwargs)`` and attach it to ``result``.

    The plot function must return ``(png_bytes, meta_dict)``. The PNG is
    base64-encoded into ``result['_mcp_images']`` if inline_image is True,
    and appended to the SessionReport if auto_report is True. The saved
    file path (if any) is mirrored into ``result['plot_saved_path']``.

    All compute tools should call this AFTER they've built the JSON
    summary so the report's interpretation can reference the numbers.
    """
    try:
        from session_prefs import get_prefs
        import report as _report
        prefs = get_prefs()
        png, meta = plot_fn(**(plot_kwargs or {}))
        if meta.get("saved_path"):
            result["plot_saved_path"] = meta["saved_path"]
        if prefs.inline_image:
            result.setdefault("_mcp_images", []).append({
                "data": _b64.b64encode(png).decode("ascii"),
                "mime": "image/png",
            })
        _report.add_entry(
            site=_site_label(result),
            kind=kind,
            title=title,
            summary=summary_for_report or {k: v for k, v in result.items()
                                            if not k.startswith("_") and k != "plot_saved_path"},
            plot_png=png,
            table=meta.get("table"),
            interpretation=interpretation,
        )
    except Exception as e:
        # Never let a plotting failure break the underlying computation.
        logger.warning("plot emit (%s) skipped: %s", kind, e)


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

    # Cache-friendly: always compute SA alongside PGA. The extra SA curves
    # cost ~25% more on the first PSHA but let subsequent compute_uhs,
    # compute_cms, design_spectrum, and select_records hit the L0/L1
    # cache instead of re-running PSHA.
    imts     = ["PGA", "SA"] + (["PGV"] if incl_pgv else [])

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

    # --- Plot: PGA hazard curve at bedrock ---
    try:
        from plotting import plot_hazard_curve
        pga_rates_b = hc_rock.get(str(PGA()))
        if pga_rates_b is not None:
            _emit_plot(
                result,
                kind="hazard_curve",
                title=f"Hazard curve PGA — Tr={int(rp)} yr",
                plot_fn=plot_hazard_curve,
                plot_kwargs=dict(
                    iml=list(PGA_LEVELS),
                    rates=list(pga_rates_b),
                    im_label="PGA  [g]",
                    city=site_name,
                    return_period=rp,
                    iml_at_rp=float(pga_rock),
                    filename=f"hazcurve_PGA_{site_name.split(',')[0].strip().replace(' ', '_')}_Tr{int(rp)}.png",
                ),
                interpretation=(
                    f"Bedrock PGA at Tr={int(rp)} yr ≈ {pga_rock:.3f} g  "
                    f"({pga_rock*980.665:.1f} cm/s²)."
                ),
            )
    except Exception as e:
        logger.warning("compute_hazard: plot emit skipped: %s", e)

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

    # --- Plot: UHS (uses bedrock SA values) ---
    try:
        from plotting import plot_uhs
        T_list = [0.0] + list(SA_PERIODS)
        sa_list = [sa_rock["PGA"]] + [sa_rock[f"SA({T}s)"] for T in SA_PERIODS]
        _emit_plot(
            result,
            kind="uhs",
            title=f"UHS bedrock — Tr={int(rp)} yr",
            plot_fn=plot_uhs,
            plot_kwargs=dict(
                periods=T_list, sa_uhs_g=sa_list,
                city=site_name, return_period=rp, vs30=VS30_BEDROCK,
                filename=f"uhs_{site_name.split(',')[0].strip().replace(' ', '_')}_Tr{int(rp)}.png",
            ),
            interpretation=(
                f"Uniform hazard spectrum at bedrock (Vs30 = {VS30_BEDROCK:.0f} m/s) "
                f"for {int(rp)}-yr return period."
            ),
        )
    except Exception as e:
        logger.warning("compute_uhs: plot emit skipped: %s", e)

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

    # --- Plot ---
    try:
        from plotting import plot_spectrum
        T_list = [0.0] + list(SA_PERIODS)
        sa_rock_list = [result["bedrock"]["SA_g"]["PGA"]] + [
            result["bedrock"]["SA_g"][f"T={T}s"] for T in SA_PERIODS
        ]
        sa_surf_list = None
        if "SA_g" in result.get("surface", {}):
            sa_surf_list = [result["surface"]["SA_g"]["PGA"]] + [
                result["surface"]["SA_g"][f"T={T}s"] for T in SA_PERIODS
            ]
        _emit_plot(
            result,
            kind="spectrum",
            title=f"Response spectrum — Tr={int(rp)} yr",
            plot_fn=plot_spectrum,
            plot_kwargs=dict(
                periods=T_list,
                sa_bedrock_g=sa_rock_list,
                sa_surface_g=sa_surf_list,
                city=site_name, return_period=rp,
                vs30_bedrock=VS30_BEDROCK, vs30_surface=site_vs30,
                filename=f"spectrum_{site_name.split(',')[0].strip().replace(' ', '_')}_Tr{int(rp)}.png",
            ),
            interpretation=(
                f"Bedrock PGA = {sa_rock_list[0]:.3f} g; "
                f"peak SA at T=0.1 s ≈ {sa_rock_list[2]:.3f} g."
            ),
        )
    except Exception as e:
        logger.warning("compute_spectrum: plot emit skipped: %s", e)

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

    result = {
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

    # --- Plot: CMS + UHS overlay ---
    try:
        from plotting import plot_cms
        # CMS / UHS dicts use keys like 'PGA', 'SA(0.05s)', ... — flatten to lists
        all_periods = [0.0] + list(SA_PERIODS)
        def _key(T): return "PGA" if T == 0.0 else f"SA({T}s)"
        cms_vals = [cms_result["CMS_Sa_g"][_key(T)] for T in all_periods]
        sig_vals = [cms_result["CMS_conditional_sigma"][_key(T)] for T in all_periods]
        uhs_vals = [cms_result["UHS_Sa_g"][_key(T)] for T in all_periods]
        _emit_plot(
            result,
            kind="cms",
            title=f"CMS at T*={T_star}s — Tr={int(rp)} yr",
            plot_fn=plot_cms,
            plot_kwargs=dict(
                periods=all_periods, cms_sa_g=cms_vals, cms_sigma=sig_vals,
                uhs_sa_g=uhs_vals, T_star=T_star, city=site_name,
                return_period=rp,
                filename=f"cms_{site_name.split(',')[0].strip().replace(' ', '_')}_T{T_star}_Tr{int(rp)}.png",
            ),
            interpretation=(
                f"CMS conditioned on SA({T_star}s) = {cms_result['target_Sa_g']:.3f} g. "
                f"Use CMS as the target spectrum for NLTHA; UHS overlay is shown for "
                f"reference (UHS is typically conservative at periods away from T*)."
            ),
        )
    except Exception as e:
        logger.warning("compute_cms: plot emit skipped: %s", e)

    return result


def tool_compute_fragility(args):
    building  = args.get("building_type", "RC_mid_rise")
    taxonomy  = resolve_taxonomy(building)
    n_points  = int(args.get("n_points", 50))
    try:
        fr_result = compute_fragility_curve(taxonomy, n_points=n_points)
    except Exception as e:
        return {"success": False, "error": f"Fragility computation failed: {e}"}
    out = {
        "success"            : True,
        "building_type"      : building,
        "taxonomy_GEM"       : taxonomy,
        "imt"                : fr_result["imt"],
        "fragility_model"    : "ESRM20 (Romão et al. 2021, Crowley et al. 2021)",
        "convention"         : "P(DS≥ds|IML=x) = Φ(ln(x/median)/beta)",
        "params"             : fr_result["params"],
        "n_points"           : len(fr_result["imls"]),
        "imls_g"             : [round(v, 5) for v in fr_result["imls"]],
        "P_exceed_slight"    : [round(v, 4) for v in fr_result["P_exceed"]["slight"]],
        "P_exceed_moderate"  : [round(v, 4) for v in fr_result["P_exceed"]["moderate"]],
        "P_exceed_extensive" : [round(v, 4) for v in fr_result["P_exceed"]["extensive"]],
        "P_exceed_complete"  : [round(v, 4) for v in fr_result["P_exceed"]["complete"]],
    }

    # --- Plot: 4-line fragility curves ---
    try:
        from plotting import plot_fragility
        # Fragility is site-independent — group under a fixed pseudo-site
        # so multiple buildings cluster together in the HTML report.
        out["site_name"] = "Fragility models (site-independent)"
        _emit_plot(
            out,
            kind="fragility",
            title=f"Fragility — {building}",
            plot_fn=plot_fragility,
            plot_kwargs=dict(
                imls=fr_result["imls"],
                p_exceed=fr_result["P_exceed"],
                im_label=f"{fr_result['imt']}  [g]",
                building=building,
                filename=f"frag_{building.replace(' ','_')}.png",
            ),
            interpretation=(
                "Fragility curves give the conditional probability of exceeding "
                "each damage state at a given IM level. Medians (g): "
                + ", ".join(f"{ds}={fr_result['params'][ds]['median_g']:.3f}"
                            for ds in ('slight','moderate','extensive','complete')
                            if ds in fr_result['params'])
                + "."
            ),
        )
        out.pop("site_name", None)
    except Exception as e:
        logger.warning("compute_fragility: plot emit skipped: %s", e)

    return out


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

    # --- Plot: damage-state probabilities ---
    try:
        from plotting import plot_damage
        # 'damage' typically carries P_in_state per DS — extract the dict
        probs = None
        for key in ("P_in_state", "damage_state_probs", "P_DS"):
            if key in damage and isinstance(damage[key], dict):
                probs = damage[key]
                break
        if probs is None:
            # fallback: build from P_exceed by differencing
            pex = damage.get("P_exceed") or {}
            if isinstance(pex, dict):
                slight    = float(pex.get("slight", 0))
                moderate  = float(pex.get("moderate", 0))
                extensive = float(pex.get("extensive", 0))
                complete  = float(pex.get("complete", 0))
                probs = {
                    "no_damage": max(0.0, 1 - slight),
                    "slight"   : max(0.0, slight - moderate),
                    "moderate" : max(0.0, moderate - extensive),
                    "extensive": max(0.0, extensive - complete),
                    "complete" : complete,
                }
        if probs:
            _emit_plot(
                out,
                kind="damage",
                title=f"Damage probs — {building} @ Tr={int(rp)} yr",
                plot_fn=plot_damage,
                plot_kwargs=dict(
                    probs=probs, building=building, city=site_name,
                    filename=f"damage_{building.replace(' ','_')}_{site_name.split(',')[0].strip().replace(' ', '_')}_Tr{int(rp)}.png",
                ),
                interpretation=(
                    f"Damage-state probabilities for {building} at {site_name}, "
                    f"Tr={int(rp)} yr. "
                    f"P(complete) = {probs.get('complete', 0):.3f}."
                ),
            )
    except Exception as e:
        logger.warning("compute_damage: plot emit skipped: %s", e)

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

    # --- Plot: AAL contribution by return period (loss ratio per Tr) ---
    try:
        from plotting import plot_bar
        rp_losses = risk.get("return_period_losses", {})
        if rp_losses:
            rps_sorted = sorted(rp_losses, key=lambda r: int(r))
            labels = [f"{r}yr" for r in rps_sorted]
            # try a few likely keys for the loss ratio at each RP
            vals = []
            for r in rps_sorted:
                d = rp_losses[r] or {}
                v = (d.get("loss_ratio") or d.get("loss")
                     or d.get("expected_loss_ratio") or 0.0)
                vals.append(float(v) if v is not None else 0.0)
            _emit_plot(
                out,
                kind="risk_rp",
                title=f"Loss ratio by return period — {building}",
                plot_fn=plot_bar,
                plot_kwargs=dict(
                    labels=labels, values=vals,
                    y_label="Loss ratio",
                    value_fmt="{:.3%}",
                    title=f"Loss by Tr — {building} @ {site_name}",
                    filename=f"risk_rp_{building.replace(' ','_')}_{site_name.split(',')[0].strip().replace(' ', '_')}.png",
                ),
                interpretation=(
                    f"AAL = {risk.get('AAL_ratio', 0):.4%} of replacement value per year. "
                    f"Bars show expected loss ratio at each return period."
                ),
            )
    except Exception as e:
        logger.warning("compute_risk: plot emit skipped: %s", e)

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

    # --- Plot: building inventory by occupancy / macro-taxonomy ---
    try:
        from plotting import plot_bar
        by_occ = result.get("by_occupancy") or {}
        if by_occ:
            occs = sorted(by_occ.keys())
            bldg_counts = []
            for occ in occs:
                info = by_occ[occ] or {}
                bldg_counts.append(float(info.get("buildings", 0) or 0))
            _emit_plot(
                result, kind="exposure_by_occupancy",
                title=f"Buildings by occupancy — {site_name}",
                plot_fn=plot_bar,
                plot_kwargs=dict(
                    labels=occs, values=bldg_counts,
                    y_label="Number of buildings",
                    value_fmt="{:.0f}",
                    title=f"Inventory @ {site_name} (R≤{radius:.0f} km)",
                    filename=f"exposure_occ_{site_name.replace(' ', '_')}.png",
                ),
                interpretation=(
                    f"Building inventory within {radius:.0f} km of {site_name} "
                    f"by occupancy class (ESRM20)."
                ),
            )
        # Macro-taxonomy bar (top 8) as a second view
        by_mac = result.get("by_macro_taxonomy") or {}
        if by_mac:
            items = []
            for mac, info in by_mac.items():
                if isinstance(info, dict):
                    items.append((mac, float(info.get("buildings", 0) or 0)))
            items.sort(key=lambda t: t[1], reverse=True)
            items = items[:8]
            if items:
                _emit_plot(
                    result, kind="exposure_by_macro",
                    title=f"Buildings by macro-taxonomy — {site_name}",
                    plot_fn=plot_bar,
                    plot_kwargs=dict(
                        labels=[t[0] for t in items],
                        values=[t[1] for t in items],
                        y_label="Number of buildings",
                        value_fmt="{:.0f}",
                        title=f"Top 8 macro-taxonomies @ {site_name}",
                        filename=f"exposure_macro_{site_name.replace(' ', '_')}.png",
                    ),
                    interpretation=(
                        f"Top 8 ESRM20 macro-taxonomies by building count "
                        f"within {radius:.0f} km of {site_name}."
                    ),
                )
    except Exception as e:
        logger.warning("get_city_exposure: plot emit skipped: %s", e)

    return result


def tool_design_spectrum(args):
    """Engineering design spectrum workflow (city + EC8 class → spectrum + CMS).
    Emits a 3-curve plot: bedrock spectrum + site-amplified design spectrum
    + (optional) CMS overlay with ±σ envelope."""
    out = domain.design_spectrum(args)
    if not out.get("success"):
        return out

    try:
        from plotting import plot_cms, plot_spectrum
        rp = float(args.get("return_period", 475))
        T_list = [0.0] + list(SA_PERIODS)
        sa_rock = _sa_dict_to_list(out["bedrock_spectrum"]["SA_g"])
        sa_site = _sa_dict_to_list(out["design_spectrum"]["SA_g"])
        site_name = out.get("city", "site")
        vs30_site = out["design_spectrum"]["Vs30_m_s"]
        cms = out.get("conditional_mean_spectrum") or {}

        if cms:
            cms_vals = _sa_dict_to_list(cms.get("CMS_Sa_g", {}))
            sig_vals = _sa_dict_to_list(cms.get("CMS_conditional_sigma", {}))
            _emit_plot(
                out, kind="design_spectrum",
                title=f"Design spectrum + CMS — Tr={int(rp)} yr",
                plot_fn=plot_cms,
                plot_kwargs=dict(
                    periods=T_list, cms_sa_g=cms_vals, cms_sigma=sig_vals,
                    uhs_sa_g=sa_site, T_star=float(cms.get("conditioning_period_s", 1.0)),
                    city=site_name, return_period=rp,
                    filename=f"design_cms_{site_name.replace(' ', '_')}_Tr{int(rp)}.png",
                ),
                interpretation=(
                    f"EC8 site class {out['site_characterisation']['EC8_site_class']} "
                    f"(Vs30={vs30_site:.0f} m/s). Design spectrum (UHS at Tr={int(rp)} yr) "
                    f"vs CMS conditioned at T*={cms.get('conditioning_period_s')}s."
                ),
            )
        else:
            _emit_plot(
                out, kind="design_spectrum",
                title=f"Design spectrum — Tr={int(rp)} yr",
                plot_fn=plot_spectrum,
                plot_kwargs=dict(
                    periods=T_list, sa_bedrock_g=sa_rock,
                    sa_surface_g=sa_site, city=site_name,
                    return_period=rp, vs30_bedrock=VS30_BEDROCK,
                    vs30_surface=vs30_site,
                    filename=f"design_{site_name.replace(' ', '_')}_Tr{int(rp)}.png",
                ),
                interpretation=(
                    f"Bedrock reference (Vs30={VS30_BEDROCK:.0f}) vs site-amplified "
                    f"design spectrum (Vs30={vs30_site:.0f}) at Tr={int(rp)} yr."
                ),
            )
    except Exception as e:
        logger.warning("design_spectrum: plot emit skipped: %s", e)
    return out


def tool_estimate_loss(args):
    """Risk assessment workflow (city + building + value → AAL + damage).
    Emits two plots: damage state probs at design Tr + AAL contribution by Tr."""
    out = domain.estimate_loss(args)
    if not out.get("success"):
        return out

    try:
        from plotting import plot_damage, plot_bar
        site_name = out.get("city", "site")
        building  = out.get("building_type", "building")

        # 1) Damage probabilities at design return period
        dmg = out.get("damage_at_design_return_period") or {}
        probs = dmg.get("P_in_state") or dmg.get("damage_state_probs")
        if probs:
            rp_design = dmg.get("return_period_yr", args.get("return_period", 475))
            _emit_plot(
                out, kind="damage",
                title=f"Damage probs — {building} @ Tr={int(rp_design)} yr",
                plot_fn=plot_damage,
                plot_kwargs=dict(
                    probs=probs, building=building, city=site_name,
                    filename=f"loss_damage_{building.replace(' ','_')}_{site_name.replace(' ', '_')}.png",
                ),
                interpretation=(
                    f"Damage-state probabilities for {building} at {site_name}, "
                    f"design Tr={int(rp_design)} yr."
                ),
            )

        # 2) Loss ratio at multiple return periods (if available)
        rp_losses = out.get("return_period_losses") or {}
        if rp_losses:
            rp_keys = sorted(rp_losses, key=lambda r: int(str(r).rstrip("yr")))
            labels  = [str(r) for r in rp_keys]
            vals    = []
            for r in rp_keys:
                d = rp_losses[r] or {}
                v = (d.get("loss_ratio") or d.get("loss")
                     or d.get("expected_loss_ratio") or 0.0)
                vals.append(float(v) if v is not None else 0.0)
            aal_pct = float(out.get("annual_average_loss", {}).get("AAL_loss_ratio", 0))
            _emit_plot(
                out, kind="risk_rp",
                title=f"Loss ratio by return period — {building}",
                plot_fn=plot_bar,
                plot_kwargs=dict(
                    labels=labels, values=vals,
                    y_label="Loss ratio",
                    value_fmt="{:.3%}",
                    title=f"Loss by Tr — {building} @ {site_name}",
                    filename=f"loss_rp_{building.replace(' ','_')}_{site_name.replace(' ', '_')}.png",
                ),
                interpretation=(
                    f"AAL = {aal_pct:.4%} of replacement value per year. "
                    f"Bars show expected loss ratio at each return period."
                ),
            )
    except Exception as e:
        logger.warning("estimate_loss: plot emit skipped: %s", e)
    return out


def tool_evaluate_retrofit(args):
    """Retrofit evaluation (before/after building → risk reduction + annual benefit).
    Emits a side-by-side bar comparing baseline vs retrofitted AAL."""
    out = domain.evaluate_retrofit(args)
    if not out.get("success"):
        return out
    try:
        from plotting import plot_bar
        site_name = out.get("city", "site")
        base_t    = out.get("baseline_building", "baseline")
        retro_t   = out.get("retrofitted_building", "retrofitted")
        aal_base  = float(out.get("AAL_baseline_ratio", 0))
        aal_retro = float(out.get("AAL_retrofitted_ratio", 0))
        red_pct   = out.get("AAL_reduction_pct")
        _emit_plot(
            out, kind="retrofit",
            title=f"Retrofit AAL comparison — {site_name}",
            plot_fn=plot_bar,
            plot_kwargs=dict(
                labels=[f"baseline\n{base_t}", f"retrofitted\n{retro_t}"],
                values=[aal_base, aal_retro],
                y_label="AAL (loss ratio per year)",
                value_fmt="{:.4%}",
                group_colors=[0, 3],   # contrast baseline vs retrofitted
                title=f"AAL before/after retrofit — {site_name}",
                filename=f"retrofit_{site_name.replace(' ', '_')}.png",
            ),
            interpretation=(
                f"Retrofit from '{base_t}' to '{retro_t}' "
                f"reduces AAL by {red_pct}%."
                + (f" Annual benefit: {out.get('annual_benefit_currency'):.2f}."
                   if out.get('annual_benefit_currency') is not None else "")
            ),
        )
    except Exception as e:
        logger.warning("evaluate_retrofit: plot emit skipped: %s", e)
    return out


def tool_compute_scenario(args):
    """Scenario earthquake assessment (M + R + Vs30 → spectrum + damage).
    Emits a scenario spectrum (median ± σ) plot and a damage bar."""
    out = domain.scenario_assessment(args)
    if not out.get("success"):
        return out
    try:
        from plotting import plot_scenario_spectrum, plot_damage
        gm = out.get("ground_motion") or {}
        scen = out.get("scenario") or {}
        building = out.get("building_type", "building")

        # Provide a synthetic site label for the report
        out["site_name"] = (
            f"Scenario M{scen.get('magnitude','?')} "
            f"R={scen.get('distance_km','?')} km"
        )

        med = gm.get("median_Sa_g") or {}
        p1  = gm.get("plus1sigma_Sa_g") or {}
        m1  = gm.get("minus1sigma_Sa_g") or {}
        if med:
            T_list  = [0.0] + list(SA_PERIODS)
            sa_med  = _sa_dict_to_list(med)
            sa_p1   = _sa_dict_to_list(p1) if p1 else None
            sa_m1   = _sa_dict_to_list(m1) if m1 else None
            _emit_plot(
                out, kind="scenario_spectrum",
                title=f"Scenario M{scen.get('magnitude')} @ R={scen.get('distance_km')}km",
                plot_fn=plot_scenario_spectrum,
                plot_kwargs=dict(
                    periods=T_list, sa_median=sa_med,
                    sa_p1sigma=sa_p1, sa_m1sigma=sa_m1,
                    magnitude=float(scen.get("magnitude", 0)),
                    distance_km=float(scen.get("distance_km", 0)),
                    vs30=float(scen.get("vs30_m_s", 0)),
                    filename=f"scenario_M{scen.get('magnitude')}_R{scen.get('distance_km')}.png",
                ),
                interpretation=(
                    f"Scenario GMPE spectrum for M{scen.get('magnitude')}, "
                    f"R={scen.get('distance_km')} km, "
                    f"Vs30={scen.get('vs30_m_s')} m/s (EC8 site "
                    f"{scen.get('EC8_site_class')})."
                ),
            )

        # Damage at the median ground motion
        dmg_med = out.get("damage_median_GM") or {}
        probs = dmg_med.get("P_in_state") or dmg_med.get("damage_state_probs")
        if probs:
            _emit_plot(
                out, kind="damage",
                title=f"Damage at median GM — {building}",
                plot_fn=plot_damage,
                plot_kwargs=dict(
                    probs=probs, building=building, city=out["site_name"],
                    filename=f"scenario_damage_{building.replace(' ','_')}_M{scen.get('magnitude')}.png",
                ),
                interpretation=(
                    f"Damage probabilities for {building} under the median "
                    f"scenario ground motion (IML = {dmg_med.get('iml_g', 0):.3f} g)."
                ),
            )
    except Exception as e:
        logger.warning("compute_scenario: plot emit skipped: %s", e)
    return out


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


# ---------------------------------------------------------------------------
# Ground-motion record selection (ESM + Baker 2018 + Jayaram 2011)
# ---------------------------------------------------------------------------

def tool_select_records(args):
    """
    Select N ground-motion records from ESM that match the Conditional Mean
    Spectrum at a target site and conditioning period, using the algorithm
    of Baker & Lee (2018) / Jayaram, Lin & Baker (2011).

    Pipeline
    --------
        1. Resolve site → (lat, lon, Vs30) and the CMS at T*.
        2. Build the candidate record database from ESM
           (fdsnws/event → esmws/flatfile, cached on disk).
        3. Extract RotD50 log-Sa matrix at the CMS target periods.
        4. Stage 1 — simulate target spectra; Stage 2 — find best matches;
           Stage 3 — greedy optimisation.
        5. Write a text file with one ESM waveform-download URL per record.

    Required input arguments:
        n_records           : int, default 11
        building_type       : str (resolves T*)  — OR  T_star (s)

    Optional:
        city, country, latitude, longitude, return_period
        is_scaled (default true), max_scale (default 4.0)
        min_mag, max_mag (defaults: 0.5 around CMS modal M)
        min_distance_km, max_distance_km (defaults: 0, 200 km)
        min_vs30, max_vs30 (defaults: 0, 2500 m/s)
        component  : "rotd50" (default) | "rotd100" | "u" | "v" | "w"
        max_events : safety cap on candidate events (default 200)
        max_records: safety cap on candidate records (default 5000)
        n_trials   : Monte-Carlo trials in Stage 1 (default 20)
        n_loop     : refinement passes in Stage 3 (default 2)
        seed       : RNG seed for repeatability (default 0)
        output_file: filename for the URL list (default selected_records.txt
                     in the cache directory)
    """
    from pathlib import Path
    import time as _t
    import re as _re

    import numpy as np
    import pandas as pd

    from config import CACHE_DIR, SA_PERIODS, VS30_BEDROCK
    from domain_layer import _resolve_site_and_vs30
    from psha_engine  import compute_cms
    from vulnerability import resolve_taxonomy
    from esm_client    import (
        build_record_set, extract_log_sa_matrix, ESM_PERIODS,
    )
    from record_selection import (
        RecordSelector, TargetSpectrum,
        selection_summary_table, write_selection_to_textfile,
    )

    progress_fn = args.get("_progress")

    # ---- Site & Vs30 -------------------------------------------------
    lat, lon, site_name, loc_src, vs30, site_class, err = _resolve_site_and_vs30(args)
    if err:
        return {"success": False, "error": err}
    assert lat is not None and lon is not None and vs30 is not None

    rp        = float(args.get("return_period", 475))
    n_records = int(args.get("n_records", 11))
    if n_records < 1:
        return {"success": False, "error": "n_records must be ≥ 1"}

    # Conditioning period: explicit T_star wins; else derived from building
    building_type = args.get("building_type", "")
    T_star_arg    = args.get("T_star")
    if T_star_arg is not None:
        T_star = float(T_star_arg)
    elif building_type:
        try:
            taxonomy = resolve_taxonomy(building_type)
            T_star   = _tstar_from_taxonomy(taxonomy)
            if T_star is None or T_star == 0:
                T_star = 1.0
        except Exception:
            T_star = 1.0
    else:
        T_star = 1.0

    if T_star <= 0:
        T_star = 0.05    # clamp for CMS validity (Baker 2011)

    # ---- CMS at the conditioning period ----------------------------
    logger.info(
        f"select_records: site={site_name} (lat={lat:.3f}, lon={lon:.3f}, "
        f"Vs30={vs30:.0f}) T*={T_star:.2f}s Tr={rp}yr n_records={n_records}"
    )
    # STATEFUL: fetch hcurves via kernel (L0/L1 hit if site already computed
    # via compute_hazard / compute_uhs / compute_cms / etc.). Passing hcurves
    # into compute_cms skips the PSHA step inside compute_cms.
    try:
        hc_result = _hcurves_result(lat, lon, vs30, ["PGA", "SA"], args)
        hcurves   = hc_result.hcurves
        if hc_result.from_cache:
            logger.info("select_records: L0/L1 cache hit — PSHA skipped")
    except Exception as e:
        return {"success": False, "error": f"Hazard computation failed: {e}"}

    try:
        cms = compute_cms(
            lat, lon, vs30=vs30,
            T_star=T_star, return_period=rp,
            progress_fn=progress_fn,
            hcurves=hcurves,        # STATEFUL: skip internal PSHA
            n_asm=args.get("n_asm"),
            n_fsm=args.get("n_fsm"),
            gmpe_mode=args.get("gmpe_mode"),
        )
    except Exception as e:
        return {"success": False, "error": f"CMS computation failed: {e}"}

    # CMS periods are 0.0 (PGA) + SA_PERIODS (17 ESHM20 periods)
    cms_periods_all = [0.0] + list(SA_PERIODS)
    def _fmt_key(T):
        return "PGA" if T == 0 else f"SA({T}s)"
    cms_sa = np.array([cms["CMS_Sa_g"][_fmt_key(T)] for T in cms_periods_all])
    cms_sd = np.array([cms["CMS_conditional_sigma"][_fmt_key(T)] for T in cms_periods_all])

    # Only target periods strictly > 0 are usable (ESM does not return PGA
    # alongside Sa columns with the same naming convention).
    target_periods = np.array([T for T in cms_periods_all if T > 0])
    target_idx     = [i for i, T in enumerate(cms_periods_all) if T > 0]
    target_mean    = np.log(cms_sa[target_idx])
    target_std     = cms_sd[target_idx]

    # Build conditional covariance matrix from CMS_covariance dict
    n_T = len(target_periods)
    cov = np.zeros((n_T, n_T))
    cms_cov = cms.get("CMS_covariance", {})
    for i, Ti in enumerate(target_periods):
        for j, Tj in enumerate(target_periods):
            keys = [
                (_fmt_key(Ti), _fmt_key(Tj)),
                (_fmt_key(Tj), _fmt_key(Ti)),
            ]
            for k in keys:
                if k in cms_cov:
                    cov[i, j] = float(cms_cov[k])
                    break
            else:
                # Fall back to ρ × σ_i × σ_j (rho ≈ 1 on diagonal)
                cov[i, j] = (target_std[i] * target_std[j]
                             * (1.0 if i == j else 0.0))

    # Locate T_cond column in the target-period array (closest period)
    cond_idx = int(np.argmin(np.abs(target_periods - T_star)))
    sa_cond_target = float(np.exp(target_mean[cond_idx]))

    target = TargetSpectrum(
        periods   = target_periods,
        mean_lnSa = target_mean,
        cov_lnSa  = cov,
        std_lnSa  = target_std,
        T_cond    = float(T_star),
        sa_cond_g = sa_cond_target,
        cond      = True,
    )

    # ---- Disaggregation-anchored filters ---------------------------
    # The hazard at (site, T*, Tr) is dominated by a specific (M, R) range
    # (the "deaggregation"). To respect that physics, default filters are
    # tightly anchored to the disagg mean values and to the target site's
    # Vs30. The user can still override any bound explicitly.
    disagg  = cms.get("disaggregation", {})
    M_mean  = float(disagg.get("mean_M",   6.0))
    R_mean  = float(disagg.get("mean_R_km", 30.0))
    M_mode  = float(disagg.get("mode_M",   M_mean))
    R_mode  = float(disagg.get("mode_R_km", R_mean))

    # Anchor on the average of mean and mode (robust to either being shifted)
    M_anchor = 0.5 * (M_mean + M_mode)
    R_anchor = 0.5 * (R_mean + R_mode)

    # Tight defaults (engineering standard practice):
    #   - magnitude band:    M_anchor ± 0.5
    #   - distance band:     0 .. max(40 km, 1.5 × R_anchor)
    #   - Vs30 band:         site_vs30 × [0.6, 1.7]   (≈ ½ EC8 class width)
    #   - max_scale:         3.0  (CFR 35-style; conservative)
    M_TOL_TIGHT      = 0.50
    R_FACTOR_TIGHT   = 1.5
    R_FLOOR_TIGHT    = 40.0
    VS30_LO_TIGHT    = 0.60
    VS30_HI_TIGHT    = 1.70
    MAX_SCALE_TIGHT  = 3.0
    PER_EVENT_TIGHT  = max(1, n_records // 3)   # ⌈n/3⌉ → 2 for n=7

    def _tight_bounds():
        return dict(
            min_mag  = max(3.5, M_anchor - M_TOL_TIGHT),
            max_mag  = min(9.0, M_anchor + M_TOL_TIGHT),
            min_dist = 0.0,
            max_dist = max(R_FLOOR_TIGHT, R_FACTOR_TIGHT * R_anchor),
            min_vs30 = max(100.0, VS30_LO_TIGHT * vs30),
            max_vs30 =                VS30_HI_TIGHT * vs30,
            max_scale= MAX_SCALE_TIGHT,
            per_event= PER_EVENT_TIGHT,
        )

    tight = _tight_bounds()

    # User overrides win over disagg-anchored defaults.
    min_mag      = float(args.get("min_mag",         tight["min_mag"]))
    max_mag      = float(args.get("max_mag",         tight["max_mag"]))
    min_dist     = float(args.get("min_distance_km", tight["min_dist"]))
    max_dist     = float(args.get("max_distance_km", tight["max_dist"]))
    min_vs30     = float(args.get("min_vs30",        tight["min_vs30"]))
    max_vs30     = float(args.get("max_vs30",        tight["max_vs30"]))
    max_scale    = float(args.get("max_scale",       tight["max_scale"]))
    per_event_cap = int(args.get("max_records_per_event", tight["per_event"]))

    component   = args.get("component", "rotd50")
    max_events  = int(args.get("max_events", 200))
    max_recs    = int(args.get("max_records_pool", 5000))
    is_scaled   = bool(args.get("is_scaled", True))
    n_trials    = int(args.get("n_trials", 20))
    n_loop      = int(args.get("n_loop", 2))
    seed        = int(args.get("seed", 0))
    start_time  = args.get("start_time", "1968-01-01T00:00:00")
    end_time    = args.get("end_time",   "2025-12-31T23:59:59")

    if progress_fn:
        try: progress_fn(0, 1, "querying ESM events", 0.0, 0.0)
        except Exception: pass

    # -------- Iterative loosening (engineering-safe expansion) -------
    # Stage 0: tight (disagg-anchored).
    # Stage 1: ± stage values widened by ~33% in M, ~50% in R, Vs30 ±~80%, scale up to 4.
    # Stage 2: another ~33%/~50%/~+30% widen, scale up to user max_scale.
    # We stop expanding as soon as the selector successfully returns N records.
    LOOSEN_STAGES = [
        # (M_pad_extra, R_pad_factor, vs30_factor_extra, max_scale)
        (0.00, 1.00, 0.00, max_scale),                       # tight
        (0.25, 1.50, 0.20, max(max_scale, 3.5)),             # loosen 1
        (0.50, 2.50, 0.40, max(max_scale, 4.0)),             # loosen 2
    ]

    last_err = None
    df_valid = ln_sa = None
    result = None
    used_filters = None
    pool_per_event_cap_used = per_event_cap

    for stage_idx, (M_pad, R_factor, vs_pad, scale_cap) in enumerate(LOOSEN_STAGES):
        cur_min_mag  = max(3.0, min_mag - M_pad)
        cur_max_mag  = min(9.0, max_mag + M_pad)
        cur_max_dist = max_dist * R_factor
        cur_min_vs30 = max(50.0, min_vs30 * (1.0 - vs_pad))
        cur_max_vs30 =           max_vs30 * (1.0 + vs_pad)
        cur_max_scale = scale_cap
        # Loosen per-event cap one step after first failure
        cur_per_event = per_event_cap if stage_idx == 0 else max(per_event_cap, 3)

        logger.info(
            f"select_records stage {stage_idx}: M∈[{cur_min_mag:.2f},{cur_max_mag:.2f}] "
            f"Rjb≤{cur_max_dist:.0f}km Vs30∈[{cur_min_vs30:.0f},{cur_max_vs30:.0f}] "
            f"max_scale={cur_max_scale:.1f} per_event_cap={cur_per_event}"
        )

        t0 = _t.monotonic()
        df, info = build_record_set(
            min_mag=cur_min_mag, max_mag=cur_max_mag,
            min_dist_km=min_dist, max_dist_km=cur_max_dist,
            min_vs30=cur_min_vs30, max_vs30=cur_max_vs30,
            component=component,
            max_events=max_events, max_records=max_recs,
            start_time=start_time, end_time=end_time,
            progress_fn=progress_fn,
        )
        info["fetch_seconds"] = round(_t.monotonic() - t0, 1)

        if len(df) == 0:
            last_err = (
                f"No ESM records at stage {stage_idx} filters "
                f"M∈[{cur_min_mag},{cur_max_mag}] Rjb≤{cur_max_dist:.0f}km "
                f"Vs30∈[{cur_min_vs30:.0f},{cur_max_vs30:.0f}]"
            )
            continue

        # Per-event diversity cap on the candidate pool (closest-to-anchor).
        # Score each record by composite distance to (M_anchor, R_anchor, vs30):
        #   score = ((M-M_anchor)/0.5)^2 + ((R-R_anchor)/30)^2 + ((Vs30-vs30)/200)^2
        if "esm_event_id" in df.columns and cur_per_event > 0:
            mag_col   = next((c for c in ("Mw","_mag_best","mag_value") if c in df.columns), None)
            rjb_col   = next((c for c in ("Rjb_km","JB_distance","jb_dist","_rjb_best") if c in df.columns), None)
            vs30_col  = next((c for c in ("Vs30","_vs30_best","vs30") if c in df.columns), None)
            score = np.zeros(len(df), dtype=float)
            if mag_col is not None:
                m_arr = pd.to_numeric(df[mag_col], errors="coerce").fillna(M_anchor).to_numpy()
                score += ((m_arr - M_anchor) / 0.5) ** 2
            if rjb_col is not None:
                r_arr = pd.to_numeric(df[rjb_col], errors="coerce").fillna(R_anchor).to_numpy()
                score += ((r_arr - R_anchor) / 30.0) ** 2
            if vs30_col is not None:
                v_arr = pd.to_numeric(df[vs30_col], errors="coerce").fillna(vs30).to_numpy()
                score += ((v_arr - float(vs30)) / 200.0) ** 2
            df = df.assign(_anchor_score=score)
            df = (df.sort_values("_anchor_score", kind="mergesort")
                    .groupby("esm_event_id", sort=False, group_keys=False)
                    .head(cur_per_event)
                    .reset_index(drop=True))
            df = df.drop(columns=["_anchor_score"], errors="ignore")
            info["pool_after_per_event_cap"] = len(df)

        # Extract log-Sa
        ln_sa_full, valid = extract_log_sa_matrix(df, target_periods, component=component)
        df_valid = df.iloc[valid].reset_index(drop=True)
        ln_sa    = ln_sa_full[valid]

        if df_valid.empty or ln_sa.shape[0] < n_records:
            last_err = (
                f"Stage {stage_idx}: need ≥{n_records} valid records, "
                f"only {ln_sa.shape[0]} have finite spectra at all target periods."
            )
            continue

        # Run the selector
        selector = RecordSelector(n_trials=n_trials)
        try:
            result = selector.select(
                target=target,
                sampleBig_ln=ln_sa,
                T_cond_idx=cond_idx,
                n_GM=n_records,
                is_scaled=is_scaled,
                max_scale=cur_max_scale,
                n_loop=n_loop,
                seed=seed,
                sa_cond_target_g=sa_cond_target,
            )
            used_filters = dict(
                stage=stage_idx,
                min_mag=cur_min_mag, max_mag=cur_max_mag,
                min_distance_km=min_dist, max_distance_km=cur_max_dist,
                min_vs30=cur_min_vs30, max_vs30=cur_max_vs30,
                component=component,
                max_events=max_events,
                is_scaled=is_scaled, max_scale=cur_max_scale,
                per_event_cap=cur_per_event,
                n_trials=n_trials, n_loop=n_loop,
                start_time=start_time, end_time=end_time,
            )
            pool_per_event_cap_used = cur_per_event
            break
        except Exception as e:
            last_err = f"Stage {stage_idx} selector: {e}"
            continue

    if result is None:
        return {
            "success": False,
            "error": (
                f"All {len(LOOSEN_STAGES)} expansion stages failed. "
                f"Last error: {last_err}. Consider supplying explicit "
                "min_mag/max_mag/max_distance_km/min_vs30/max_vs30 to widen further."
            ),
            "esm_query_info": info if 'info' in locals() else {},
            "disaggregation_anchor": {"M_anchor": M_anchor, "R_anchor": R_anchor,
                                      "site_vs30": float(vs30)},
        }

    # ---- Output ----------------------------------------------------
    summary = selection_summary_table(result, df_valid)

    out_dir = CACHE_DIR / "record_selection"
    out_dir.mkdir(parents=True, exist_ok=True)
    user_path = args.get("output_file")
    fname = user_path or f"esm_records_{_re.sub(r'[^A-Za-z0-9]', '_', site_name or 'site')}_T{T_star:.2f}s_Tr{int(rp)}.txt"
    out_path = (Path(user_path) if user_path else (out_dir / fname)).as_posix()

    write_selection_to_textfile(
        result, df_valid, out_path,
        target_label=f"{site_name}  T*={T_star:.2f}s  Tr={rp:.0f} yr  CMS-conditioned",
    )

    # ---- Optionally download the actual waveforms ------------------
    # By default we fetch each ESM zip and extract its 3-component ASCII
    # files (NS / EW / Vertical) into a per-record subfolder, sibling to
    # the URL list. Set download_waveforms=False to skip; set
    # waveform_format='hdf5' (or 'mseed', 'sac') to keep the bare archive
    # without unzip.
    download_waveforms = bool(args.get("download_waveforms", True))
    waveform_format    = str(args.get("waveform_format", "ascii")).lower()
    extract_zip        = bool(args.get("extract_zip", True))
    waveform_data_type = str(args.get("waveform_data_type", "ACC")).upper()
    proc_type          = str(args.get("waveform_processing_type", "CV")).upper()
    overwrite_dl       = bool(args.get("overwrite_existing", False))

    download_report = []
    waveform_dir = None
    if download_waveforms:
        from esm_client import download_waveform   # lazy import — keep cold start fast
        out_path_obj  = Path(out_path)
        waveform_dir  = (out_path_obj.parent /
                         (args.get("waveform_dir") or out_path_obj.stem))
        waveform_dir.mkdir(parents=True, exist_ok=True)

        n_total = len(summary)
        for i, rec in enumerate(summary):
            rank = rec.get("rank", i + 1)
            eid  = rec.get("esm_event_id") or rec.get("event_id") or ""
            net  = rec.get("network") or rec.get("network_code") or ""
            sta  = rec.get("station") or rec.get("station_code") or ""
            if not (eid and net and sta):
                download_report.append({"rank": rank, "success": False,
                                        "error": "missing event/network/station"})
                continue
            if progress_fn:
                try: progress_fn(i, n_total,
                                 f"downloading waveform {rank}/{n_total} ({eid}/{net}/{sta})",
                                 0.0, 0.0)
                except Exception: pass
            dl = download_waveform(
                event_id=eid, network=net, station=sta,
                out_dir=waveform_dir,
                rank=int(rank),
                data_type=waveform_data_type,
                processing_type=proc_type,
                fmt=waveform_format,
                extract_zip=extract_zip and (waveform_format == "ascii"),
                overwrite=overwrite_dl,
            )
            dl["rank"] = int(rank)
            dl["esm_event_id"] = eid
            dl["network"] = net
            dl["station"] = sta
            download_report.append(dl)
        logger.info(
            f"select_records: downloaded {sum(1 for d in download_report if d.get('success'))}"
            f"/{n_total} waveforms to {waveform_dir}"
        )

    return {
        "success"           : True,
        "site"              : {
            "name"     : site_name,
            "latitude" : round(lat, 4),
            "longitude": round(lon, 4),
            "Vs30_m_s" : round(float(vs30), 1),
            "EC8_site_class": site_class,
            "geocode_source": loc_src,
        },
        "return_period_yr"  : rp,
        "conditioning_period_s": T_star,
        "target_Sa_Tcond_g" : round(float(sa_cond_target), 6),
        "disaggregation"    : disagg,
        "disaggregation_anchor": {
            "M_anchor"  : round(M_anchor, 3),
            "R_anchor"  : round(R_anchor, 2),
            "site_vs30" : round(float(vs30), 1),
            "note"      : ("Defaults are tightly anchored to disaggregation: "
                           "M ± 0.5, R ≤ max(40km, 1.5×R̄), Vs30 ∈ [0.6,1.7]×site, "
                           "max_scale=3.0, ⌈n/3⌉ records per event. The selector "
                           "iteratively loosens these bounds until ≥n records "
                           "are matchable; 'filters_used' shows the actual bounds."),
        },
        "filters_used"      : used_filters or {
            "min_mag"         : min_mag, "max_mag"        : max_mag,
            "min_distance_km" : min_dist, "max_distance_km": max_dist,
            "min_vs30"        : min_vs30, "max_vs30"      : max_vs30,
            "component"       : component,
            "max_events"      : max_events,
            "is_scaled"       : is_scaled,
            "max_scale"       : max_scale,
            "per_event_cap"   : pool_per_event_cap_used,
            "n_trials"        : n_trials,
            "n_loop"          : n_loop,
            "start_time"      : start_time,
            "end_time"        : end_time,
        },
        "esm_query_info"    : info,
        "selection"         : result.to_dict(),
        "selected_records"  : summary,
        "output_file"       : out_path,
        "waveform_download" : ({
            "enabled"        : True,
            "directory"      : str(waveform_dir),
            "format"         : waveform_format,
            "data_type"      : waveform_data_type,
            "processing_type": proc_type,
            "extract_zip"    : extract_zip and (waveform_format == "ascii"),
            "n_succeeded"    : sum(1 for d in download_report if d.get("success")),
            "n_failed"       : sum(1 for d in download_report if not d.get("success")),
            "records"        : download_report,
        } if download_waveforms else {"enabled": False}),
        "data_sources"      : {
            "ESM" : "Mascandola et al. (2026), DOI 10.13127/esm.3",
            "ESHM20": "Danciu et al. (2024), NHESS 24:3049–3073",
            "algorithm": "Baker & Lee (2018) / Jayaram, Lin & Baker (2011)",
        },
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
    "select_records": {
        "group"      : "workflow",
        "one_line"   : "Select N ESM ground-motion records matching the CMS at T*.",
        "when_to_use": "Bridge from CMS to nonlinear time-history analysis. Returns a "
                        ".txt file with one ESM waveform-download URL per record.",
        "key_inputs" : ["city OR lat/lon", "building_type (sets T*) OR T_star",
                        "n_records", "return_period", "max_scale", "min/max_mag/distance/vs30"],
        "outputs"    : ["selected_records (rank, event, station, scale, Mw, Rjb, Vs30, URL)",
                        "output_file path", "matching_errors (mean & std)"],
        "example"    : {"city": "Istanbul", "building_type": "RC_mid_rise", "n_records": 11},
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


# ---------------------------------------------------------------------------
# Preferences / report / GMPE help tools
# ---------------------------------------------------------------------------

def tool_set_preferences(args):
    """Set one or more session-wide output preferences. Returns the new snapshot."""
    from session_prefs import get_prefs, VALID_COLOR_MODES, VALID_PALETTES, VALID_PLOT_SCALES
    accepted = {"save_to_disk", "output_dir", "inline_image", "color_mode",
                "palette", "plot_scale", "report_format", "auto_report"}
    updates = {k: v for k, v in args.items() if k in accepted}
    if not updates:
        return {"success": False,
                "error": f"No recognised keys. Accepted: {sorted(accepted)}",
                "valid_color_modes": list(VALID_COLOR_MODES),
                "valid_palettes":    list(VALID_PALETTES),
                "valid_plot_scales": list(VALID_PLOT_SCALES)}
    try:
        get_prefs().update(updates)
    except (ValueError, KeyError) as e:
        return {"success": False, "error": str(e)}
    snapshot = get_prefs().as_dict()
    return {"success": True,
            "updated": list(updates),
            "preferences": snapshot,
            "note": (
                "These preferences are inherited by every subsequent compute "
                "tool call until you change them. Plots are "
                + ("saved to disk + " if snapshot["save_to_disk"] else "")
                + ("embedded in chat" if snapshot["inline_image"] else "omitted from chat")
                + ".")}


def tool_get_preferences(args):
    """Return the current session preferences snapshot."""
    from session_prefs import get_prefs
    return {"success": True, "preferences": get_prefs().as_dict()}


def tool_list_gmpes(args):
    """Return the active GMPE logic tree at a site (or region) + the custom-
    GMM contract. The chat agent uses this to answer 'which GMMs apply
    here?' and 'how do I plug in my own?' without running PSHA."""
    from user_gmpe import gmm_contract, region_gmpe_summary
    lat = args.get("latitude")
    lon = args.get("longitude")
    region = args.get("region")
    try:
        summary = region_gmpe_summary(
            lat=float(lat) if lat is not None else None,
            lon=float(lon) if lon is not None else None,
            region=str(region) if region else None,
        )
    except Exception as e:
        return {"success": False, "error": f"region_gmpe_summary failed: {e}"}
    return {
        "success": True,
        "active_gmpe_logic_tree": summary,
        "custom_gmm_contract":    gmm_contract(),
        "note": (
            "To override one or more TRTs, pass `gmpe_override=...` on any "
            "compute call. TRTs you don't list keep their ESHM20 defaults — "
            "there is NO single-GMM-for-all path; overrides are always "
            "scoped per TRT."
        ),
    }


def tool_generate_report(args):
    """Render the accumulated session report to a self-contained HTML file."""
    from report import render_html
    out_path = args.get("output_path") or None
    try:
        result = render_html(out_path)
    except Exception as e:
        return {"success": False, "error": f"render_html failed: {e}"}
    result["success"] = True
    return result


def tool_clear_report(args):
    """Empty the in-memory session report buffer."""
    from report import clear
    n = clear()
    return {"success": True, "entries_cleared": n}


def tool_show_report_status(args):
    """Show what's currently queued in the session report buffer."""
    from report import status
    return {"success": True, **status()}
