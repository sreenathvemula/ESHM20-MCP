"""
domain_layer.py — Engineering Domain Layer for ESHM20 seismic hazard MCP.

Bridges the gap between engineering workflows and PSHA internals.

Architecture:
    MCP client / user
           ↓
    DomainLayer (this module) ← engineering language
           ↓
    HazardKernel              ← seismological language
           ↓
    ClassicalPSHAEngine → OpenQuake hazardlib → ESHM20

Available workflows
-------------------
DesignSpectrumWorkflow
    Input : city + EC8 site class (A-E) + return period [+ T* for CMS]
    Output: design spectrum (SA, SD, PGV), CMS, site characterisation

RiskWorkflow
    Input : city + building type + exposure value
    Output: damage probabilities, AAL, return-period losses

RetrofitWorkflow
    Input : city + baseline building + retrofitted building
    Output: risk reduction, annual benefit

ScenarioWorkflow
    Input : magnitude + distance + Vs30 + building type
    Output: scenario ground motion spectrum + damage assessment

Usage:
    from domain_layer import domain
    result = domain.surface_spectrum({"city": "Athens", "site_class": "C"})
    result = domain.estimate_loss({"city": "Istanbul", "building_type": "masonry_unreinf"})
    result = domain.evaluate_retrofit({"city": "Lisbon",
                                       "baseline_building": "masonry_unreinf",
                                       "retrofitted_building": "masonry_confined"})
    result = domain.scenario_assessment({"magnitude": 7.0, "distance_km": 20, "vs30": 311})
"""

from __future__ import annotations

import logging
import math
import re
import requests
import time
from typing import Any

logger = logging.getLogger(__name__)


# Eurocode 8 site classification (EC8:2004 Table 3.1)
#
# Each entry: (Vs30_lower, Vs30_upper, description)
# Class E is NOT defined by a Vs30 range — it is a profile-shape condition:
#   a surface alluvium layer (Vs < 360 m/s, thickness 5–20 m) overlying
#   stiffer material with Vs > 800 m/s. It cannot be inferred from Vs30 alone.
# Classes S1 / S2 require special studies; they are not supported here.
#
_EC8_CLASSES = {
    "A": (800.0, float("inf"), "Rock or rock-like formation, including at most 5 m of weaker material at the surface (Vs30 > 800 m/s)"),
    "B": (360.0, 800.0,        "Very dense sand/gravel or very stiff clay, gradual increase of properties with depth (360 ≤ Vs30 ≤ 800 m/s)"),
    "C": (180.0, 360.0,        "Deep deposits of dense or medium-dense sand/gravel or stiff clay (180 ≤ Vs30 < 360 m/s)"),
    "D": (0.0,   180.0,        "Loose-to-medium cohesionless soil or predominantly soft-to-firm cohesive soil (Vs30 < 180 m/s)"),
    "E": (None,  None,         "Surface alluvium (5-20 m thick, Vs < 360 m/s) overlying stiffer material (Vs > 800 m/s) — profile-dependent, NOT defined by Vs30 alone"),
}

# Representative Vs30 per EC8 class.
#   A : anchored at 800 m/s — the ESHM20 / KothaEtAl2020 reference rock value.
#   B : geometric midpoint of [360, 800] → 580 m/s.
#   C : midpoint of [180, 360] → 270 m/s.
#   D : practical midpoint of [100, 180] → 140 m/s  (Vs30 < 100 m/s is rarely
#       classified here; the physical lower bound is ~80–100 m/s for soft clays).
#   E : approximate proxy ~200 m/s — Class E is profile-shape defined, so this
#       is the soft alluvium Vs30 only; use with caution.
_EC8_VS30 = {
    "A": 800.0,
    "B": 580.0,
    "C": 270.0,
    "D": 140.0,
    "E": 200.0,
}

# EC8:2004 Tables 3.2 and 3.3 — shape parameters (S, TB, TC, TD) for the
# elastic response spectrum.  Type 1: Ms > 5.5 (typical for high-seismicity
# European sites).  Type 2: Ms ≤ 5.5 (moderate-seismicity / intraplate).
_EC8_SPECTRUM_PARAMS = {
    "Type1": {
        "A": {"S": 1.00, "TB": 0.15, "TC": 0.40, "TD": 2.0},
        "B": {"S": 1.20, "TB": 0.15, "TC": 0.50, "TD": 2.0},
        "C": {"S": 1.15, "TB": 0.20, "TC": 0.60, "TD": 2.0},
        "D": {"S": 1.35, "TB": 0.20, "TC": 0.80, "TD": 2.0},
        "E": {"S": 1.40, "TB": 0.15, "TC": 0.50, "TD": 2.0},
    },
    "Type2": {
        "A": {"S": 1.00, "TB": 0.05, "TC": 0.25, "TD": 1.2},
        "B": {"S": 1.35, "TB": 0.05, "TC": 0.25, "TD": 1.2},
        "C": {"S": 1.50, "TB": 0.10, "TC": 0.25, "TD": 1.2},
        "D": {"S": 1.80, "TB": 0.10, "TC": 0.30, "TD": 1.2},
        "E": {"S": 1.60, "TB": 0.05, "TC": 0.25, "TD": 1.2},
    },
}


def _vs30_from_site_class(sc: str) -> float:
    """Return representative Vs30 (m/s) for a given EC8 site class (A–E)."""
    sc = sc.strip().upper()
    if sc not in _EC8_VS30:
        raise ValueError(
            f"Unknown EC8 site class '{sc}'. Choose from: {list(_EC8_VS30)}"
        )
    return _EC8_VS30[sc]


def _site_class_from_vs30(vs30: float) -> str:
    """
    Infer EC8 site class from Vs30 (m/s).

    Note: Class E cannot be inferred from Vs30 alone — it requires knowledge
    of layer thickness and underlying bedrock velocity. This function returns
    the Vs30-based class (A-D) only.
    """
    if vs30 <= 0:
        raise ValueError(f"Vs30 must be positive, got {vs30:.1f} m/s")
    if vs30 >= 800: return "A"
    if vs30 >= 360: return "B"
    if vs30 >= 180: return "C"
    return "D"


# USGS Vs30 lookup
#
# USGS Global Vs30 Mosaic (Heath et al. 2020 / Wald & Allen 2007).
# Endpoint : ArcGIS MapServer /identify  (confirmed working — returns raster
#            pixel values via the classify layer).
# Coverage : lat −56 … 84°, lon −180 … 180°, 30 arc-second grid (~1 km).
# Note     : topographic-slope proxy, not direct measurement. For Europe,
#            ESRM20 regional grids are more accurate where available.
#
_USGS_IDENTIFY_URL = (
    "https://earthquake.usgs.gov"
    "/arcgis/rest/services/eq/vs30_mosaic/MapServer/identify"
)

# Attribute keys returned by the identify endpoint, tried in priority order.
# Confirmed primary key from live response: "Classify.Pixel Value"
_VS30_PIXEL_KEYS = ("Classify.Pixel Value", "Pixel Value", "value", "vs30")
_VS30_MIN, _VS30_MAX = 98.0, 2200.0   # valid physical range per Heath et al. (2020)


def _parse_vs30_from_identify_results(results: list[dict[str, Any]]) -> float:
    """
    Extract a valid Vs30 value from ArcGIS identify response results.

    Tries all result entries and supports both common payload shapes:
    - result["attributes"]["Classify.Pixel Value"] (current USGS response)
    - result["value"] (legacy/simple raster responses)
    """
    if not results:
        raise RuntimeError("identify returned no results")

    parse_errors: list[str] = []

    for i, item in enumerate(results):
        attrs = item.get("attributes") if isinstance(item, dict) else None
        attrs = attrs if isinstance(attrs, dict) else {}

        # 1) Preferred: attribute keys
        for key in _VS30_PIXEL_KEYS:
            raw = attrs.get(key)
            if raw is None or str(raw).strip().lower() in ("", "nodata", "null", "none"):
                continue
            try:
                vs30 = float(raw)
            except Exception:
                parse_errors.append(f"result[{i}] key '{key}' not float-convertible: {raw!r}")
                continue
            if _VS30_MIN <= vs30 <= _VS30_MAX:
                return vs30
            parse_errors.append(
                f"result[{i}] key '{key}' out of range [{_VS30_MIN}, {_VS30_MAX}]: {vs30}"
            )

        # 2) Fallback: direct value field
        raw_val = item.get("value") if isinstance(item, dict) else None
        if raw_val is not None and str(raw_val).strip().lower() not in ("", "nodata", "null", "none"):
            try:
                vs30 = float(raw_val)
            except Exception:
                parse_errors.append(f"result[{i}] field 'value' not float-convertible: {raw_val!r}")
                continue
            if _VS30_MIN <= vs30 <= _VS30_MAX:
                return vs30
            parse_errors.append(
                f"result[{i}] field 'value' out of range [{_VS30_MIN}, {_VS30_MAX}]: {vs30}"
            )

    raise RuntimeError(
        "No valid Vs30 found in identify results. "
        f"Tried keys={_VS30_PIXEL_KEYS}. Issues: {parse_errors[:4]}"
    )


def _lookup_vs30(lat: float, lon: float) -> tuple[float | None, str]:
    """
    Query USGS Global Vs30 Mosaic at (lat, lon) via ArcGIS identify.
    Returns (vs30_m_s, source_description).
    Returns (None, reason) when lookup is unavailable.
    """
    if not (-56.0 <= lat <= 84.0):
        msg = (
            f"Lat {lat:.3f} is outside USGS Vs30 coverage (-56…84°). "
            "Cannot auto-resolve site Vs30 from USGS mosaic."
        )
        logger.warning(msg)
        return None, "USGS Vs30 mosaic unavailable at this latitude"

    # delta=0.5 and tolerance=2 are required to hit the classify raster layer
    d = 0.5
    params = {
        "f"             : "json",
        "geometry"      : f"{lon},{lat}",    # ArcGIS convention: x=lon, y=lat
        "geometryType"  : "esriGeometryPoint",
        "sr"            : "4326",
        "layers"        : "all",
        "tolerance"     : "2",
        "mapExtent"     : f"{lon-d},{lat-d},{lon+d},{lat+d}",
        "imageDisplay"  : "100,100,96",
        "returnGeometry": "false",
    }

    # Two attempts: initial + one retry for transient network issues/timeouts.
    # This avoids inconsistent first-call failures when USGS is temporarily slow.
    last_error: Exception | None = None
    for attempt in (1, 2):
        try:
            resp = requests.get(
                _USGS_IDENTIFY_URL,
                params=params,
                timeout=15,
                headers={"User-Agent": "eshm20_mcp/1.0"},
            )
            resp.raise_for_status()
            data = resp.json()

            if "error" in data:
                raise RuntimeError(data["error"].get("message", str(data["error"])))

            results = data.get("results", [])
            vs30 = _parse_vs30_from_identify_results(results)
            logger.info(f"USGS Vs30 ({lat:.4f},{lon:.4f}) → {vs30:.1f} m/s")
            return vs30, "USGS Global Vs30 Mosaic (Heath et al. 2020)"

        except Exception as e:
            last_error = e
            logger.warning(
                f"USGS Vs30 lookup attempt {attempt}/2 failed for ({lat:.4f},{lon:.4f}): {e}"
            )
            if attempt == 1:
                time.sleep(0.6)

    assert last_error is not None
    return None, f"USGS Vs30 lookup unavailable ({last_error})"


# Site / coordinate resolver
def _resolve_site_and_vs30(
    args: dict[str, Any],
) -> tuple[
    float | None,
    float | None,
    str,
    str | None,
    float | None,
    str | None,
    str | None,
]:
    """
    Shared helper: resolve site coordinates and Vs30 for any workflow.

    Vs30 policy (precedence):
        1. If args["site_vs30"] is provided (numeric, > 0), USE IT.
           This is the user's explicit override.
        2. Else if args["site_class"] (EC8 A-E) is provided, use that class's
           representative Vs30 (_vs30_from_site_class) and report the REQUESTED
           class (not one re-derived from Vs30 — matters for class E, whose
           proxy Vs30 would otherwise re-classify as C).
        3. Otherwise, resolve Vs30 from USGS Vs30 mosaic at (lat, lon).
        4. If USGS is unavailable, fall back to city DB; else error.

    Returns:
        (lat, lon, site_name, loc_src, vs30, site_class, error_or_None)
    """
    from geocoder import get_city_latlon, get_country_from_latlon
    from site_model import get_vs30_fallback

    city    = args.get("city", "").strip()
    country = args.get("country", "").strip()
    lat_ov  = args.get("latitude")
    lon_ov  = args.get("longitude")

    # Resolve coordinates
    if lat_ov is not None and lon_ov is not None:
        lat, lon = float(lat_ov), float(lon_ov)
        site_name = city or f"({lat:.3f}°N, {lon:.3f}°E)"
        loc_src   = "user-provided coordinates"
    elif city:
        lat, lon, loc_src = get_city_latlon(city, country=country)
        if lat is None or lon is None:
            return None, None, city, None, None, None, (
                f"Could not locate '{city}'. "
                "Provide latitude/longitude or add a country hint."
            )
        site_name = city
    else:
        return None, None, "", None, None, None, (
            "Provide 'city' or 'latitude' + 'longitude'."
        )

    # Geographic-envelope guard: refuse sites outside the ESHM20 domain
    # rather than silently routing them to the 'main' European model.
    from config import in_eshm20_envelope, eshm20_envelope_error
    if not in_eshm20_envelope(lat, lon):
        return lat, lon, site_name, loc_src, None, None, \
            eshm20_envelope_error(lat, lon, site_name)

    # Vs30 precedence: explicit site_vs30 > EC8 site_class > USGS lookup.
    user_vs30  = args.get("site_vs30")
    user_class_raw = args.get("site_class")
    user_class = (str(user_class_raw).strip().upper() if user_class_raw else "")
    forced_class = None
    if user_vs30 is not None and str(user_vs30).strip() != "":
        try:
            vs30_user = float(user_vs30)
        except (TypeError, ValueError):
            return lat, lon, site_name, loc_src, None, None, (
                f"site_vs30 must be a positive number; got {user_vs30!r}."
            )
        if vs30_user <= 0:
            return lat, lon, site_name, loc_src, None, None, (
                f"site_vs30 must be > 0; got {vs30_user}."
            )
        vs30, vs30_src = vs30_user, f"user-specified site_vs30={vs30_user:.0f} m/s"
    elif user_class:
        try:
            vs30 = _vs30_from_site_class(user_class)
        except ValueError as e:
            return lat, lon, site_name, loc_src, None, None, str(e)
        vs30_src     = f"EC8 site class {user_class} representative Vs30"
        forced_class = user_class
    else:
        vs30, vs30_src = _lookup_vs30(lat, lon)
        if vs30 is None:
            fb_vs30, fb_src = get_vs30_fallback(lat, lon)
            if fb_vs30 is not None:
                vs30 = fb_vs30
                vs30_src = fb_src
                logger.warning(
                    f"USGS Vs30 unavailable for {site_name} ({lat:.4f},{lon:.4f}); "
                    f"using city-DB fallback: {vs30:.0f} m/s ({vs30_src}). "
                    f"Surface hazard may be slightly approximate."
                )
            else:
                return lat, lon, site_name, loc_src, None, None, (
                    f"Could not resolve Vs30 for {site_name} ({lat:.4f},{lon:.4f}): "
                    f"USGS unavailable ({vs30_src}) and no city-DB entry within 0.5°."
                )
    
    # Preserve the user's REQUESTED EC8 class when site_class was supplied
    # (class E's proxy Vs30 would otherwise re-derive as C).
    site_class = forced_class if forced_class else _site_class_from_vs30(vs30)
    loc_src    = f"{loc_src}; Vs30={vs30:.0f} m/s from {vs30_src}"
    logger.info(
        f"Auto Vs30={vs30:.1f} m/s for {site_name} ({lat:.4f},{lon:.4f}) "
        f"— {vs30_src}"
    )

    return lat, lon, site_name, loc_src, vs30, site_class, None


def _prob50(rp: float) -> float:
    """Probability of exceedance in 50 years for a given return period (years)."""
    return round((1.0 - math.exp(-50.0 / rp)) * 100.0, 1)


# Single supported hazard mode label.
_HAZARD_MODE_LABEL = "fast"


def _validate_hazard_mode(args: dict) -> str | None:
    """Return an error string if the caller specified an unsupported mode."""
    raw = args.get("mode")
    if raw is None or str(raw).strip() == "":
        return None
    if str(raw).strip().lower() == _HAZARD_MODE_LABEL:
        return None
    return "unsupported hazard mode"


# Design Spectrum Workflow
class DesignSpectrumWorkflow:
    """
    Structural design spectrum workflow.

    What an engineer asks:
        "My site is in Athens, soil class C.
         Give me the design spectrum for a 475-year return period."

    Steps:
        1. Geocode city → (lat, lon)
        2. EC8 site class → Vs30 (or auto-lookup)
        3. Kernel: compute bedrock spectrum (Vs30=800)
        4. Kernel: compute site spectrum (amplified)
        5. Optional: CMS conditioned on SA(T*)
        6. Return structured result with amplification factors + EC8 shape params
    """

    def run(self, args: dict) -> dict:
        from hazard_kernel import kernel
        from psha_engine import compute_cms, derive_sd_curves, hazard_to_level
        from config import SA_PERIODS, VS30_BEDROCK, get_sa_levels, PGA_LEVELS

        lat, lon, site_name, loc_src, vs30, site_class, err = (
            _resolve_site_and_vs30(args)
        )
        if err:
            return {"success": False, "error": err}
        assert lat is not None and lon is not None
        assert loc_src is not None and vs30 is not None and site_class is not None

        rp          = float(args.get("return_period", 475))
        _mode_err   = _validate_hazard_mode(args)
        if _mode_err:
            return {"success": False, "error": _mode_err}
        T_star      = float(args.get("T_star", 1.0))
        include_cms = bool(args.get("include_cms", True))

        logger.info(
            f"DesignSpectrumWorkflow: {site_name}  "
            f"site={site_class} (Vs30={vs30:.1f} m/s)  Tr={rp:.0f} yr"
        )

        # Bedrock spectrum (Vs30 = 800 m/s reference rock)
        try:
            rock = kernel.compute_spectrum(
                lat, lon, vs30=VS30_BEDROCK, return_period=rp, include_pgv=False,
            )
        except Exception as e:
            return {"success": False, "error": f"Bedrock PSHA failed: {e}"}

        # Site-amplified design spectrum — get HazardResult to pass hcurves into CMS
        try:
            hc_site = kernel.compute_hazard_curve(
                lat, lon, vs30=vs30, imts=["PGA", "SA"],
                progress_fn=args.get("_progress"),
            )
        except Exception as e:
            return {"success": False, "error": f"Site PSHA failed: {e}"}
        # Build spectrum dict from hcurves (matches kernel.compute_spectrum output format)
        import numpy as _np
        from openquake.hazardlib.imt import PGA as _PGA, SA as _SA
        _hc = hc_site.hcurves
        _sd_dict = derive_sd_curves(_hc)
        _pga_val = round(hazard_to_level(
            _hc.get(str(_PGA()), _np.zeros(len(PGA_LEVELS))), rp), 5)
        _sa_g = {"PGA": _pga_val}
        _sd_cm = {}
        for _T in SA_PERIODS:
            _sa_lvls = get_sa_levels(_T)
            _sa_val = hazard_to_level(
                _hc.get(str(_SA(_T)), _np.zeros(len(_sa_lvls))), rp, levels=_sa_lvls
            )
            _sa_g[f"SA({_T}s)"] = round(_sa_val, 5)
            _sd_k = f"SD({_T}s)"
            if _sd_k in _sd_dict:
                _sd_lvls, _sd_rates = _sd_dict[_sd_k]
                _sd_cm[_sd_k] = round(hazard_to_level(_sd_rates, rp, levels=_sd_lvls), 4)
        site_spec = {
            "SA_g"      : _sa_g,
            "SD_cm"     : _sd_cm,
            "n_used"    : hc_site.n_used,
            "n_total"   : hc_site.n_total,
            "from_cache": hc_site.from_cache,
        }

        # Per-period amplification ratios (site / bedrock)
        amp = {
            k: (round(site_spec["SA_g"][k] / rock["SA_g"][k], 3)
                if rock["SA_g"].get(k, 0) > 0 else None)
            for k in rock["SA_g"]
        }

        # EC8 spectrum shape parameters for both Type 1 and Type 2
        ec8_params = {
            stype: _EC8_SPECTRUM_PARAMS[stype].get(site_class)
            for stype in ("Type1", "Type2")
        }

        result = {
            "success"              : True,
            "workflow"             : "surface_spectrum",
            "city"                 : site_name,
            "latitude"             : round(lat, 4),
            "longitude"            : round(lon, 4),
            "geocode_source"       : loc_src,
            "return_period_yr"     : rp,
            "prob_exceed_50yr_pct" : _prob50(rp),
            "mode"                 : "fast",
            "data_model"           : "ESHM20 (Danciu et al. 2021)",
            "source_model"         : {
                "unique_sources_used"               : site_spec.get("n_used", 0),
                "screened_from_total_branch_entries": site_spec.get("n_total", 0),
                "branch_to_unique_ratio"            : (
                    f"{site_spec.get('n_total', 0)}/{site_spec.get('n_used', 0)}"
                    if site_spec.get("n_used", 0) > 0 else "0/0"
                ),
                "distance_screening": (
                    "per-TRT ESHM20 maximum distances (main region: Shallow 200 | "
                    "Craton 400 | Interface 250 | Inslab 300 | Deep 500 | Volcanic 50 km)"
                ),
                "logic_tree_mode": (
                    "fast — top-N_ASM ASM + top-N_FSM FSM LT branches "
                    "(rescaled to 0.5 each) + GMPE per TRT by gmpe_mode "
                    "('3' default: 3-branch Gauss-Hermite mean)"
                ),
            },
            "from_cache"           : site_spec["from_cache"],

            "site_characterisation": {
                "EC8_site_class"   : site_class,
                "Vs30_m_s"         : vs30,
                "description"      : _EC8_CLASSES[site_class][2],
                "EC8_spectrum_Type1": ec8_params["Type1"],
                "EC8_spectrum_Type2": ec8_params["Type2"],
                "note": (
                    "Class E is profile-shape dependent (shallow alluvium over rock). "
                    "Vs30 representative value used as proxy for GMPE site term."
                    if site_class == "E" else None
                ),
            },

            "bedrock_spectrum": {
                "Vs30_m_s": VS30_BEDROCK,
                "SA_g"    : rock["SA_g"],
                "SD_cm"   : rock["SD_cm"],
            },

            "surface_spectrum": {
                "Vs30_m_s": vs30,
                "SA_g"    : site_spec["SA_g"],
                "SD_cm"   : site_spec["SD_cm"],
                "PGV_cm_s": site_spec.get("PGV_cm_s"),
            },

            "site_amplification_SA": amp,

            "code_reference": (
                "Site classification per Eurocode 8:2004 Table 3.1. "
                "Spectrum shape parameters from EC8:2004 Tables 3.2-3.3. "
                "ESHM20 KothaEtAl2020 GMPE includes continuous Vs30 site amplification. "
                "Bedrock reference rock: Vs30 = 800 m/s (ESHM20 standard)."
            ),
        }

        # Remove None note for non-E classes
        if result["site_characterisation"]["note"] is None:
            del result["site_characterisation"]["note"]

        # Conditional Mean Spectrum (optional)
        if include_cms:
            valid_T = [0.0] + list(SA_PERIODS)
            T_use   = T_star if T_star in valid_T else 1.0
            try:
                cms_raw = compute_cms(
                    lat, lon, vs30=vs30,
                    T_star=T_use, return_period=rp,
                    hcurves=_hc,   # reuse site hcurves — PSHA skipped
                )
                result["conditional_mean_spectrum"] = {
                    "conditioning_period_s"    : T_use,
                    "target_Sa_g"              : cms_raw["target_Sa_g"],
                    "CMS_Sa_g"                 : cms_raw["CMS_Sa_g"],
                    "CMS_conditional_sigma"    : cms_raw["CMS_conditional_sigma"],
                    "CMS_conditional_epsilon"  : cms_raw["CMS_conditional_epsilon"],
                    "disaggregation"           : cms_raw["disaggregation"],
                    "hazard_reused_from_session": cms_raw.get("hazard_reused", False),
                    "reference"                : (
                        "Baker JW (2011) Conditional Mean Spectrum. "
                        "J. Struct. Eng. 137(3). "
                        "Correlation: Baker & Jayaram (2008)."
                    ),
                }
            except Exception as e:
                result["cms_error"] = str(e)
                logger.warning(f"CMS failed in DesignSpectrumWorkflow: {e}")

        return result


# Risk Workflow
class RiskWorkflow:
    """
    Seismic risk workflow.

    What a risk analyst asks:
        "For a reinforced-concrete mid-rise building in Istanbul
         worth €2 million, what is my expected annual loss?"

    Steps:
        1. Geocode city → (lat, lon); resolve Vs30 from USGS
        2. Kernel: compute hazard curves (routed through cache)
        3. Convolve hazard * ESRM20 vulnerability → AAL + return period losses
        4. Apply fragility at design return period → damage state probs
    """

    def run(self, args: dict) -> dict:
        from hazard_kernel import kernel
        from vulnerability import (
            resolve_taxonomy, compute_risk_from_hazard,
            compute_scenario_loss, get_fragility,
        )
        from psha_engine import hazard_to_level
        from openquake.hazardlib.imt import PGA as OQ_PGA, SA as OQ_SA

        lat, lon, site_name, loc_src, vs30, site_class, err = (
            _resolve_site_and_vs30(args)
        )
        if err:
            return {"success": False, "error": err}
        assert lat is not None and lon is not None
        assert loc_src is not None and vs30 is not None and site_class is not None

        building  = args.get("building_type", "RC_mid_rise")
        taxonomy  = resolve_taxonomy(building)
        repl_cost = args.get("replacement_cost")
        _mode_err = _validate_hazard_mode(args)
        if _mode_err:
            return {"success": False, "error": _mode_err}
        rps       = [50, 100, 200, 475, 975, 2475]
        rp_design = float(args.get("return_period", 475))
        loss_type = args.get("loss_type", "structural")
        if loss_type not in ("structural", "occupants"):
            return {
                "success": False,
                "error": (
                    f"loss_type must be 'structural' or 'occupants', "
                    f"got {loss_type!r}"
                ),
            }

        # Track whether the user supplied a cost explicitly
        user_supplied_cost = repl_cost is not None
        if user_supplied_cost:
            repl_cost = float(repl_cost)

        # Auto-fetch replacement cost from ESRM20 exposure model
        # When the user does NOT supply replacement_cost, look it up from the
        # pre-computed exposure CSVs (project 186, _exposure_models/).  This
        # replaces the old implicit fallback of returning AAL_currency = None.
        #
        # Priority:
        #   1. User-supplied value  (always wins)
        #   2. ESRM20 exposure model per-building cost within 30 km radius
        #   3. None (AAL_currency is still omitted from the output)
        exposure_cost_info = None
        if not user_supplied_cost:
            country_hint = args.get("country", "")
            try:
                from exposure import get_replacement_cost_for_taxonomy
                from geocoder import get_country_from_latlon

                country = country_hint.strip().replace(" ", "_") if country_hint else ""
                if not country:
                    country, _src = get_country_from_latlon(lat, lon)
                if country:
                    exposure_cost_info = get_replacement_cost_for_taxonomy(
                        lat, lon, country, taxonomy, radius_km=30.0,
                    )
                    if (exposure_cost_info
                            and exposure_cost_info.get("per_building_eur", 0) > 0):
                        repl_cost = exposure_cost_info["per_building_eur"]
                        logger.info(
                            f"Auto replacement cost (ESRM20 exposure): "
                            f"€{repl_cost:,.0f}/building  "
                            f"match_score={exposure_cost_info['best_match_score']:.2f}  "
                            f"country={country}  taxonomy={exposure_cost_info['best_match_taxonomy']}"
                        )
                    else:
                        logger.info(f"Exposure model returned no cost for country={country!r}")
            except Exception as _exp_e:
                logger.warning(f"Exposure cost auto-fetch failed: {_exp_e}")

        logger.info(
            f"RiskWorkflow: {site_name}  tax={taxonomy}  "
            f"Vs30={vs30:.1f} m/s  EC8={site_class}  "
            f"repl_cost={repl_cost!r}  user_supplied={user_supplied_cost}"
        )

        # Hazard (kernel routes through cache)
        try:
            hc_result = kernel.compute_hazard_curve(
                lat, lon, vs30=vs30, imts=["PGA", "SA"],
                progress_fn=args.get("_progress"),
            )
        except Exception as e:
            return {"success": False, "error": f"Hazard computation failed: {e}"}

        # Post-hazard completeness guard
        # Risk integration (AAL = ∫|dλ/dSa|·L(Sa) dSa) requires the entire
        # hazard curve at the building's natural period, not just one Sa value.
        #
        # WHY NOT UHS:
        #   compute_uhs() returns Sa(T) at a single exceedance probability
        #   (one point per period).  AAL requires integrating over the entire
        #   intensity range, so the whole λ(Sa) curve is needed at every SA(T).
        #   UHS discards all the intensity-level information required for the
        #   risk integral and MUST NOT be used here.
        #
        # WHY imts=["PGA","SA"] above (not a hand-picked subset):
        #   _build_imtls("SA") expands to all 17 SA_PERIODS in config.py.
        #   If even one SA(T) period is absent from hcurves, any vulnerability
        #   function calibrated at that T falls back to PGA — a physically
        #   wrong substitution that corrupts AAL by up to (PGA/SA(T))^k (k≈3).
        #
        # This guard makes the silent failure impossible: if the engine somehow
        # returns an incomplete hcurves dict, we surface the error immediately
        # rather than returning a quietly wrong AAL.
        from config import SA_PERIODS as _SA_PERIODS
        from openquake.hazardlib.imt import SA as _SA_IMT
        _missing_sa = [
            str(_SA_IMT(T)) for T in _SA_PERIODS
            if str(_SA_IMT(T)) not in hc_result.hcurves
        ]
        if _missing_sa:
            logger.warning(
                "RiskWorkflow: incomplete cached hazard curves (%d SA periods missing). "
                "Retrying with use_cache=False.",
                len(_missing_sa),
            )
            try:
                hc_result = kernel.compute_hazard_curve(
                    lat, lon, vs30=vs30, imts=["PGA", "SA"],
                    progress_fn=args.get("_progress"),
                    use_cache=False,
                )
            except Exception as e:
                return {"success": False, "error": f"Hazard recomputation failed: {e}"}

            _missing_sa = [
                str(_SA_IMT(T)) for T in _SA_PERIODS
                if str(_SA_IMT(T)) not in hc_result.hcurves
            ]

        if _missing_sa:
            return {
                "success": False,
                "error": (
                    f"PSHA engine returned incomplete hazard curves: "
                    f"{len(_missing_sa)} SA periods missing from hcurves.\n"
                    f"  Missing: {_missing_sa[:5]}{'...' if len(_missing_sa) > 5 else ''}\n"
                    f"  All 17 SA_PERIODS are required for risk integration.\n"
                    f"  This should not happen when kernel.compute_hazard_curve "
                    f"is called with imts=['PGA','SA'].  Check engine output."
                ),
            }

        # Risk integral: AAL + return period losses
        # For loss_type="occupants", also pass n_occupants so the function
        # can convert the dimensionless fatality fraction into person counts.
        # n_occupants = average occupants per building (from ESRM20 exposure).
        n_occupants = None
        if loss_type == "occupants" and exposure_cost_info:
            n_occupants = exposure_cost_info.get("avg_occupants_per_building")
            if n_occupants is not None:
                logger.info(
                    f"RiskWorkflow: using n_occupants={n_occupants:.2f} "
                    f"per building for LoL scaling (ESRM20 exposure model)"
                )
            else:
                logger.warning(
                    "RiskWorkflow: avg_occupants_per_building not found in "
                    "exposure_cost_info — AAL_persons will not be computed. "
                    "Only the dimensionless LoL ratio will be returned."
                )
        try:
            risk = compute_risk_from_hazard(
                hc_result.hcurves, taxonomy,
                replacement_cost=repl_cost,
                return_periods=rps,
                loss_type=loss_type,
                n_occupants=n_occupants,
            )
        except Exception as e:
            return {"success": False, "error": f"Risk computation failed: {e}"}

        # Damage at design return period
        imt_used, _ = get_fragility(taxonomy)
        imt_used = str(imt_used)
        imt_key     = str(OQ_PGA())
        m_sa        = re.search(r"SA\(([\d.]+)\)", imt_used)
        if m_sa:
            imt_key = str(OQ_SA(float(m_sa.group(1))))
        rates    = hc_result.hcurves.get(imt_key)
        if rates is None:
            rates = hc_result.hcurves.get(str(OQ_PGA()))
        sa_at_rp = hazard_to_level(rates, rp_design) if rates is not None else 0.0
        damage = compute_scenario_loss(
            sa_at_rp,
            taxonomy,
            replacement_cost=repl_cost,
            loss_type=loss_type,
            n_occupants=n_occupants,
        )

        # Build replacement-cost provenance note
        if user_supplied_cost:
            repl_cost_source = "user-provided"
            repl_cost_note   = None
        elif exposure_cost_info and exposure_cost_info.get("per_building_eur", 0) > 0:
            repl_cost_source = "ESRM20 exposure model (auto)"
            repl_cost_note   = (
                f"Auto-estimated from nearest assets within "
                f"{exposure_cost_info['radius_km_used']:.0f} km in "
                f"{exposure_cost_info['country']} exposure model. "
                f"Best ESRM20 taxonomy match: "
                f"'{exposure_cost_info['best_match_taxonomy']}' "
                f"(score={exposure_cost_info['best_match_score']:.2f}, "
                f"1=perfect material+height match). "
                f"€{exposure_cost_info['cost_per_area_eur_m2']:.0f}/m² replacement unit cost."
            )
        else:
            repl_cost_source = "not available"
            repl_cost_note   = (
                "No replacement cost supplied and ESRM20 exposure data not found "
                "for this location — AAL_currency and monetary losses not computed. "
                "Provide replacement_cost (EUR) to get monetary results."
            )

        return {
            "success"               : True,
            "workflow"              : "risk_assessment",
            "city"                  : site_name,
            "latitude"              : round(lat, 4),
            "longitude"             : round(lon, 4),
            "geocode_source"        : loc_src,
            "mode"                  : "fast",
            "Vs30_m_s"              : vs30,
            "EC8_site_class"        : site_class,
            "building_type"         : building,
            "taxonomy_GEM"          : taxonomy,
            "replacement_cost_eur"  : repl_cost,
            "replacement_cost_source": repl_cost_source,
            **( {"replacement_cost_note": repl_cost_note} if repl_cost_note else {} ),
            **( {"exposure_cost_detail": {
                    k: v for k, v in exposure_cost_info.items()
                    if k not in ("source",)  # avoid duplication
                 }} if exposure_cost_info and not user_supplied_cost else {} ),
            "data_model"            : (
                "ESHM20 hazard (Danciu et al. 2021) + "
                "ESRM20 vulnerability (Crowley et al. 2021)"
            ),
            "source_model"          : {
                "unique_sources_used"               : hc_result.n_used,
                "screened_from_total_branch_entries": hc_result.n_total,
                "branch_to_unique_ratio"            : (
                    f"{hc_result.n_total}/{hc_result.n_used}"
                    if hc_result.n_used > 0 else "0/0"
                ),
                "distance_screening": (
                    "per-TRT ESHM20 maximum distances (main region: Shallow 200 | "
                    "Craton 400 | Interface 250 | Inslab 300 | Deep 500 | Volcanic 50 km)"
                ),
                "logic_tree_mode": (
                    "fast — top-N_ASM ASM + top-N_FSM FSM LT branches "
                    "(rescaled to 0.5 each) + GMPE per TRT by gmpe_mode "
                    "('3' default: 3-branch Gauss-Hermite mean)"
                ),
            },
            "from_cache"            : hc_result.from_cache,

            "annual_average_loss": {
                "AAL_loss_ratio"      : risk["AAL_ratio"],
                # Occupants: AAL_persons (people/yr) — only present when
                # n_occupants was resolved from the exposure model.
                # Structural: AAL_currency (EUR/yr) — present when replacement
                # cost is known.
                **(
                    {"AAL_persons": risk["AAL_persons"]}
                    if risk["loss_type"] == "occupants" and "AAL_persons" in risk
                    else {}
                ),
                **(
                    {"AAL_currency": risk.get("AAL_currency")}
                    if risk["loss_type"] == "structural"
                    else {}
                ),
                "loss_type"           : risk["loss_type"],
                "vulnerability_source": risk["vulnerability_source"],
                "weighted_functions"  : risk["weighted_functions"],
                "interpretation" : (
                    (
                        f"Expected loss-of-life = {risk['AAL_ratio']:.4%} of "
                        f"occupants per year"
                        + (
                            f" ≈ {risk['AAL_persons']:.4f} people/yr "
                            f"(= {risk['AAL_ratio']:.6f} × "
                            f"{risk.get('n_occupants', '?'):.2f} occupants/building)"
                            if "AAL_persons" in risk else ""
                        )
                        + " [integral of hazard × LoL vulnerability]."
                    ) if risk["loss_type"] == "occupants" else (
                        f"Expected structural loss = {risk['AAL_ratio']:.4%} of "
                        "replacement value per year (integral of hazard × vulnerability)."
                    )
                ),
            },

            "return_period_losses": {
                f"{rp}yr": data
                for rp, data in risk["return_period_losses"].items()
            },

            "damage_at_design_return_period": {
                "return_period_yr": rp_design,
                "Sa_g"            : round(sa_at_rp, 5),
                **damage,
            },
        }


# Retrofit Workflow
class RetrofitWorkflow:
    """
    Retrofit evaluation workflow.

    What a retrofit engineer asks:
        "If I retrofit this unreinforced masonry building to confined masonry,
         how much do I reduce the expected annual loss?"

    Steps:
        1. Run RiskWorkflow for baseline building type
        2. Run RiskWorkflow for retrofitted building type
        3. Compute AAL reduction, annual benefit
    """

    def run(self, args: dict) -> dict:
        baseline_type = args.get("baseline_building",    "masonry_unreinf")
        retrofit_type = args.get("retrofitted_building", "masonry_confined")
        repl_cost     = args.get("replacement_cost")

        logger.info(
            f"RetrofitWorkflow: '{baseline_type}' → '{retrofit_type}'"
        )

        rw = RiskWorkflow()

        baseline = rw.run({**args, "building_type": baseline_type})
        if not baseline.get("success"):
            return {
                "success": False,
                "error"  : f"Baseline risk computation failed: {baseline.get('error')}",
            }

        retrofitted = rw.run({**args, "building_type": retrofit_type})
        if not retrofitted.get("success"):
            return {
                "success": False,
                "error"  : f"Retrofit risk computation failed: {retrofitted.get('error')}",
            }

        aal_base      = baseline["annual_average_loss"]["AAL_loss_ratio"]
        aal_retro     = retrofitted["annual_average_loss"]["AAL_loss_ratio"]
        reduction     = aal_base - aal_retro
        reduction_pct = round(100 * reduction / aal_base, 1) if aal_base > 0 else 0.0

        # Retrofit "benefit" is loss-type specific. For structural loss the
        # AAL reduction is an economic loss-RATIO, so multiplying by the EUR
        # replacement cost is meaningful. For occupants the AAL is a FATALITY
        # FRACTION — multiplying it by a EUR cost is nonsense — so report the
        # reduction in expected annual fatalities instead.
        loss_type = baseline["annual_average_loss"].get("loss_type", "structural")
        annual_benefit     = None   # EUR/yr, structural only
        annual_lives_saved = None   # persons/yr, occupants only
        if loss_type == "occupants":
            base_p  = baseline["annual_average_loss"].get("AAL_persons")
            retro_p = retrofitted["annual_average_loss"].get("AAL_persons")
            if base_p is not None and retro_p is not None:
                annual_lives_saved = round(base_p - retro_p, 6)
        elif repl_cost is not None:
            annual_benefit = round(reduction * float(repl_cost), 2)

        return {
            "success"                 : True,
            "workflow"                : "retrofit_evaluation",
            "city"                    : baseline.get("city"),
            "latitude"                : baseline.get("latitude"),
            "longitude"               : baseline.get("longitude"),
            "mode"                    : baseline.get("mode"),
            "Vs30_m_s"                : baseline.get("Vs30_m_s"),
            "EC8_site_class"          : baseline.get("EC8_site_class"),
            "replacement_cost"        : repl_cost,

            "baseline_building"       : baseline_type,
            "retrofitted_building"    : retrofit_type,

            "AAL_baseline_ratio"      : aal_base,
            "AAL_retrofitted_ratio"   : aal_retro,
            "AAL_reduction_ratio"     : round(reduction, 6),
            "AAL_reduction_pct"       : reduction_pct,
            "loss_type"               : loss_type,
            "annual_benefit_currency" : annual_benefit,
            "annual_lives_saved"      : annual_lives_saved,

            "interpretation": (
                f"Retrofit from '{baseline_type}' to '{retrofit_type}' "
                f"reduces expected annual {'fatalities' if loss_type == 'occupants' else 'loss'} "
                f"by {reduction_pct}%."
                + (
                    f" Annual monetary benefit: {annual_benefit:.2f} "
                    f"(= {reduction:.4%} × replacement cost)."
                    if annual_benefit is not None else ""
                )
                + (
                    f" Expected annual fatalities avoided: {annual_lives_saved:.4f} persons/yr."
                    if annual_lives_saved is not None else ""
                )
            ),

            "baseline_risk"   : baseline,
            "retrofitted_risk": retrofitted,
        }


# Scenario Workflow
class ScenarioWorkflow:
    """
    Scenario earthquake assessment workflow.

    What a structural engineer asks:
        "A M7.0 earthquake occurs on the North Anatolian Fault
         30 km from my RC mid-rise building.  What damage do I expect?"

    Steps:
        1. Kernel: compute scenario ground motion (GMPE median ± 1σ)
        2. Extract IML for the building's IMT (PGA or SA(T))
        3. Apply ESRM20 fragility → damage state probabilities
    """

    def run(self, args: dict) -> dict:
        from hazard_kernel import kernel
        from vulnerability import resolve_taxonomy, compute_scenario_loss, get_fragility
        from openquake.hazardlib.imt import PGA as OQ_PGA

        mag      = float(args.get("magnitude",    6.5))
        R        = float(args.get("distance_km",  20.0))
        vs30     = float(args.get("vs30", 311.0))
        trt      = args.get("tectonic_region",    "Active Shallow Crust")
        building = args.get("building_type",      "RC_mid_rise")
        taxonomy = resolve_taxonomy(building)
        repl_cost = args.get("replacement_cost")
        if repl_cost is not None:
            repl_cost = float(repl_cost)

        if vs30 <= 0:
            return {"success": False, "error": f"vs30 must be positive, got {vs30}"}

        logger.info(
            f"ScenarioWorkflow: M={mag}  R={R} km  Vs30={vs30:.1f} m/s  "
            f"trt={trt}  tax={taxonomy}"
        )

        # Ground motion spectrum
        try:
            gm = kernel.compute_scenario(mag=mag, R=R, vs30=vs30, trt=trt)
        except Exception as e:
            return {"success": False, "error": f"Scenario GM computation failed: {e}"}

        # Determine IML for the building's IMT
        imt_used, _ = get_fragility(taxonomy)
        imt_used = str(imt_used)
        m_sa        = re.search(r"SA\(([\d.]+)\)", imt_used)
        if m_sa:
            sa_key = f"SA({m_sa.group(1)}s)"
            iml    = gm["median_Sa_g"].get(sa_key, gm["median_Sa_g"].get("PGA", 0.0))
            iml_p1 = gm["plus1sigma_Sa_g"].get(sa_key, iml)
            iml_m1 = gm["minus1sigma_Sa_g"].get(sa_key, iml)
        else:
            iml    = gm["median_Sa_g"].get("PGA", 0.0)
            iml_p1 = gm["plus1sigma_Sa_g"].get("PGA", iml)
            iml_m1 = gm["minus1sigma_Sa_g"].get("PGA", iml)

        # Damage at median, +1σ, −1σ ground motion
        damage    = compute_scenario_loss(iml,    taxonomy, replacement_cost=repl_cost)
        damage_p1 = compute_scenario_loss(iml_p1, taxonomy)
        damage_m1 = compute_scenario_loss(iml_m1, taxonomy)

        return {
            "success"         : True,
            "workflow"        : "scenario_assessment",

            "scenario": {
                "magnitude"       : mag,
                "distance_km"     : R,
                "vs30_m_s"        : vs30,
                "EC8_site_class"  : _site_class_from_vs30(vs30),
                "tectonic_region" : trt,
            },

            "ground_motion"   : gm,

            "building_type"   : building,
            "taxonomy_GEM"    : taxonomy,
            "imt_used"        : imt_used,

            "damage_median_GM": {
                "iml_g"        : round(iml, 5),
                "ground_motion": "median (50th percentile)",
                **damage,
            },
            "damage_plus1sigma_GM": {
                "iml_g"        : round(iml_p1, 5),
                "ground_motion": "+1σ (84th percentile)",
                **damage_p1,
            },
            "damage_minus1sigma_GM": {
                "iml_g"        : round(iml_m1, 5),
                "ground_motion": "-1σ (16th percentile)",
                **damage_m1,
            },

            "data_model": "ESHM20 GMPE (KothaEtAl2020) + ESRM20 fragility (Crowley et al. 2021)",
        }


# Domain Layer Facade

class DomainLayer:
    """
    Facade exposing all engineering workflows through one interface.

        domain.surface_spectrum({"city": "Athens", "site_class": "C"})
        domain.estimate_loss({"city": "Istanbul", "building_type": "masonry_unreinf",
                               "replacement_cost": 2_000_000})
        domain.evaluate_retrofit({"city": "Lisbon",
                                   "baseline_building":   "masonry_unreinf",
                                   "retrofitted_building": "masonry_confined"})
        domain.scenario_assessment({"magnitude": 7.0, "distance_km": 25,
                         "vs30": 311, "building_type": "RC_mid_rise"})
    """

    def __init__(self):
        self._design   = DesignSpectrumWorkflow()
        self._risk     = RiskWorkflow()
        self._retrofit = RetrofitWorkflow()
        self._scenario = ScenarioWorkflow()

    def surface_spectrum(self, args: dict) -> dict:
        """City + EC8 site class → design spectrum + CMS + site amplification."""
        return self._design.run(args)

    def estimate_loss(self, args: dict) -> dict:
        """City + building type + value → AAL + damage + return period losses."""
        return self._risk.run(args)

    def evaluate_retrofit(self, args: dict) -> dict:
        """Before/after building types → AAL reduction + annual benefit."""
        return self._retrofit.run(args)

    def scenario_assessment(self, args: dict) -> dict:
        """M + R + Vs30 + building type → scenario GM spectrum + damage."""
        return self._scenario.run(args)


# Module-level singleton
domain = DomainLayer()