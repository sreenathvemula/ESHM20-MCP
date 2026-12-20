"""
val_eshm20.py
----------------------
Batch ESHM20/ESRM20 seismic assessment for 10 European cities.

Usage:
    python val_eshm20.py
    python val_eshm20.py --tag mypaper
    python val_10cities_eshm20.py --cities "Vienna,Istanbul,Lisbon"
"""

import argparse
import datetime
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from psha_engine import run_fast, hazard_to_level, compute_cms, derive_sd_curves
from hazard_kernel import kernel
from hazard_cache import cache
from session_store import SessionStore
from site_model import get_vs30_fallback, get_site_params
from domain_layer import _resolve_site_and_vs30
from vulnerability import (
    get_fragility,
    compute_fragility_curve,
    compute_damage_probs,
    compute_risk_from_hazard,
    compute_scenario_loss,
    resolve_taxonomy,
)
from exposure import get_exposure_at_point, get_replacement_cost_for_taxonomy
from geocoder import get_city_latlon, get_country_from_latlon
from config import SA_PERIODS, get_sa_levels, PGV_LEVELS, VS30_BEDROCK
import os
os.environ["MPLBACKEND"] = "Agg" 

# ---------------------------------------------------------------------------
# Bootstrap kernel (same as server.py does at startup)
# ---------------------------------------------------------------------------
def _boot_kernel():
    from hazard_cache import cache as _cache
    from session_store import SessionStore as _SS
    store = _SS(ttl_seconds=3600, max_entries=64)
    kernel.set_cache(_cache)
    kernel.set_session_store(store)

_boot_kernel()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(levelname)s %(name)s: %(message)s",
)

def _log(msg: str):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)

# ---------------------------------------------------------------------------
# 10 cities: (city, country, lat, lon, building_type, T_star)
#
# T_star matches the fragility IMT for each building class:
#   masonry_unreinf / masonry_confined  -> SA(0.3s)
#   RC_mid_rise / RC_high_rise          -> SA(1.0s)
#   steel_moment                        -> SA(0.6s)
# ---------------------------------------------------------------------------
CITIES = [
    # (city,        country,    lat,    lon,    building_type,       T_star)
    ("Vienna",      "Austria",  48.21,  16.37,  "RC_mid_rise",       1.0),
    ("Istanbul",    "Turkey",   41.01,  28.97,  "masonry_unreinf",   0.3),
    ("Athens",      "Greece",   37.98,  23.73,  "masonry_unreinf",   0.3),
    ("Bucharest",   "Romania",  44.43,  26.10,  "RC_high_rise",      1.0),
    ("Tirana",      "Albania",  41.33,  19.83,  "masonry_unreinf",   0.3),
    ("Naples",      "Italy",    40.85,  14.27,  "masonry_unreinf",   0.3),
    ("Berlin",      "Germany",  52.52,  13.40,  "RC_mid_rise",       1.0),
    ("Oslo",        "Norway",   59.91,  10.75,  "wood_light",        0.3),
    ("Madrid",      "Spain",    40.42,  -3.70,  "RC_mid_rise",       1.0),
    ("Reykjavik",   "Iceland",  64.13, -21.89,  "RC_mid_rise",       1.0),
]

RETURN_PERIODS = [475, 2475]

# ---------------------------------------------------------------------------
# USGS Vs30 lookup (mirrors domain_layer.resolve_site_and_vs30)
# ---------------------------------------------------------------------------
def _resolve_vs30(lat: float, lon: float) -> tuple:
    """Return (vs30, site_class). Falls back to city-DB if USGS unavailable."""
    from domain_layer import _lookup_vs30, _site_class_from_vs30
    vs30, _src = _lookup_vs30(lat, lon)
    if vs30 is None:
        vs30, _src = get_vs30_fallback(lat, lon)
    if vs30 is None:
        vs30 = 270.0   # EC8 Class C default
    site_class = _site_class_from_vs30(vs30)
    return vs30, site_class

# ---------------------------------------------------------------------------
# Spectrum helper  (mirrors the spectrum-at-Tr extraction now exposed via compute_uhs)
# ---------------------------------------------------------------------------
def _spectrum_from_hcurves(hcurves: dict, rp: float, include_pgv: bool = False) -> dict:
    """Extract SA(T)/SD(T) dict at return period rp from hcurves."""
    pga_rates = hcurves.get(str(__import__("openquake.hazardlib.imt", fromlist=["PGA"]).PGA()))
    pga_val = round(hazard_to_level(pga_rates, rp), 5) if pga_rates is not None else 0.0
    sa_g = {"PGA": pga_val}
    sd_cm = {}
    sd_dict = derive_sd_curves(hcurves)
    for T in SA_PERIODS:
        from openquake.hazardlib.imt import SA as _SA
        rates = hcurves.get(str(_SA(T)))
        lvls = get_sa_levels(T)
        val = round(hazard_to_level(rates, rp, levels=lvls), 5) if rates is not None else 0.0
        sa_g[f"SA{T}s"] = val
        sd_key = f"SD{T}s"
        if sd_key in sd_dict:
            sd_levels, sd_rates = sd_dict[sd_key]
            sd_cm[sd_key] = round(hazard_to_level(sd_rates, rp, levels=sd_levels), 4)
    out = {"SA_g": sa_g, "SD_cm": sd_cm}
    if include_pgv:
        from openquake.hazardlib.imt import PGV as _PGV
        pgv_rates = hcurves.get(str(_PGV()))
        if pgv_rates is not None:
            out["PGV_cm_s"] = round(hazard_to_level(pgv_rates, rp, levels=PGV_LEVELS), 3)
    return out

# ---------------------------------------------------------------------------
# Per-city assessment
# ---------------------------------------------------------------------------
def assess_city(city: str, country: str, lat: float, lon: float,
                building_type: str, t_star: float) -> dict:

    _log(f"=== START  {city} ({country})  building={building_type}  T*={t_star}s ===")
    t_city = time.perf_counter()
    result = {
        "city": city, "country": country,
        "lat": lat, "lon": lon,
        "building_type": building_type,
        "t_star_s": t_star,
        "errors": [],
    }

    # ----------------------------------------------------------------
    # Step 1 – Vs30 + EC8 class
    # ----------------------------------------------------------------
    try:
        vs30, site_class = _resolve_vs30(lat, lon)
        result["Vs30_m_s"] = round(vs30, 1)
        result["EC8_class"] = site_class
        _log(f"  Vs30={vs30:.0f} m/s  EC8={site_class}")
    except Exception as e:
        result["errors"].append(f"vs30: {e}")
        vs30 = 270.0
        site_class = "C"
        result["Vs30_m_s"] = vs30
        result["EC8_class"] = site_class

    # ----------------------------------------------------------------
    # Step 2 – PSHA: compute hcurves for bedrock + surface (ONCE each)
    # All downstream steps reuse these — no re-running PSHA.
    # ----------------------------------------------------------------
    try:
        t0 = time.perf_counter()
        hc_rock, n_used, n_total = run_fast(
            lat, lon, vs30=VS30_BEDROCK, imts=("PGA", "SA", "PGV")
        )
        _log(f"  Bedrock PSHA done in {time.perf_counter()-t0:.1f}s  srcs={n_used}")
        result["source_model"] = {"n_used": n_used, "n_total": n_total}
    except Exception as e:
        result["errors"].append(f"bedrock_psha: {e}")
        _log(f"  BEDROCK PSHA FAILED: {e}")
        return result

    try:
        hc_surf, _, _ = run_fast(lat, lon, vs30=vs30, imts=("PGA", "SA", "PGV"))
        _log(f"  Surface PSHA (Vs30={vs30:.0f}) done")
    except Exception as e:
        result["errors"].append(f"surface_psha: {e}")
        hc_surf = hc_rock   # fallback: use bedrock

    # ----------------------------------------------------------------
    # Step 3 – Full SA/SD spectra at Tr=475 and Tr=2475
    # ----------------------------------------------------------------
    for rp in RETURN_PERIODS:
        key = f"spectrum_{rp}yr"
        try:
            spec_rock = _spectrum_from_hcurves(hc_rock, rp, include_pgv=True)
            spec_surf = _spectrum_from_hcurves(hc_surf, rp, include_pgv=True)
            result[key] = {"bedrock": spec_rock, "surface": spec_surf}
        except Exception as e:
            result["errors"].append(f"{key}: {e}")
            result[key] = {"error": str(e)}

    # ----------------------------------------------------------------
    # Step 4 – Hazard summary values (PGA, PGV at bedrock + surface)
    # ----------------------------------------------------------------
    for rp in RETURN_PERIODS:
        key = f"hazard_{rp}yr"
        try:
            from openquake.hazardlib.imt import PGA as _PGA, PGV as _PGV
            pga_rock = round(hazard_to_level(hc_rock.get(str(_PGA())), rp), 5)
            pga_surf = round(hazard_to_level(hc_surf.get(str(_PGA())), rp), 5)
            pgv_rock = round(hazard_to_level(hc_rock.get(str(_PGV())), rp, levels=PGV_LEVELS), 3) \
                       if str(_PGV()) in hc_rock else None
            pgv_surf = round(hazard_to_level(hc_surf.get(str(_PGV())), rp, levels=PGV_LEVELS), 3) \
                       if str(_PGV()) in hc_surf else None
            amp = round(pga_surf / pga_rock, 3) if pga_rock > 0 else None
            result[key] = {
                "PGA_rock_g": pga_rock, "PGA_surf_g": pga_surf,
                "PGV_rock_cm_s": pgv_rock, "PGV_surf_cm_s": pgv_surf,
                "amplification": amp,
            }
        except Exception as e:
            result["errors"].append(f"{key}: {e}")

    # ----------------------------------------------------------------
    # Step 5 – CMS at T_star (475yr) — reuses hc_surf, no re-PSHA
    # ----------------------------------------------------------------
    try:
        cms_result = compute_cms(
            lat, lon, vs30=vs30, T_star=t_star,
            return_period=475, hcurves=hc_surf
        )
        # NB: keys must match compute_cms()'s return dict exactly. The previous
        # names (targetSag/CMSSag/…) had their underscores stripped, so every
        # .get() returned None and the f-string below raised
        # "unsupported format string passed to NoneType.__format__",
        # which was caught as "cms: …" and blanked the CMS columns of Table S3.
        result["cms_475yr"] = {
            "conditioning_period_s": t_star,
            "target_Sa_g": cms_result.get("target_Sa_g"),
            "CMS_Sa_g": cms_result.get("CMS_Sa_g"),
            "CMS_sigma": cms_result.get("CMS_conditional_sigma"),
            "CMS_epsilon": cms_result.get("CMS_conditional_epsilon"),
            "disaggregation": cms_result.get("disaggregation"),
            "UHS_Sa_g": cms_result.get("UHS_Sa_g"),
        }
        disagg = cms_result.get("disaggregation", {})
        _tsa = cms_result.get("target_Sa_g")
        _tsa_s = f"{_tsa:.4f}" if _tsa is not None else "n/a"
        _log(f"  CMS T*={t_star}s -> Sa={_tsa_s}g  "
             f"M={disagg.get('mode_M')}  R={disagg.get('mode_R_km')}km  "
             f"eps={disagg.get('mode_epsilon')}")
    except Exception as e:
        result["errors"].append(f"cms: {e}")
        result["cms_475yr"] = {"error": str(e)}

    # ----------------------------------------------------------------
    # Step 6 – Exposure
    # ----------------------------------------------------------------
    try:
        country_code = country.strip().replace(" ", "")
        summary = get_exposure_at_point(lat, lon, country_code, radius_km=30.0,
                                        occ_types=["Res", "Com", "Ind"])
        from exposure import exposure_summary_to_dict
        result["exposure"] = exposure_summary_to_dict(summary) if summary else None

        taxonomy = resolve_taxonomy(building_type)
        cost_info = get_replacement_cost_for_taxonomy(lat, lon, country_code, taxonomy, radius_km=30.0)
        result["replacement_cost"] = cost_info
        repl_cost = cost_info.get("per_building_eur") if cost_info else None
        _log(f"  Exposure: {result['exposure']}  repl_cost={repl_cost}")
    except Exception as e:
        result["errors"].append(f"exposure: {e}")
        result["exposure"] = None
        repl_cost = None
        taxonomy = resolve_taxonomy(building_type)

    imt_used = "SA(1.0)"  # default fallback if fragility lookup fails
    
    # ----------------------------------------------------------------
    # Step 7 – Fragility parameters (lognormal medians + beta)
    # ----------------------------------------------------------------
    try:
        imt_used, frag_params = get_fragility(taxonomy)
        frag_curves = compute_fragility_curve(taxonomy, n_points=60)
        result["fragility"] = {
            "imt": str(imt_used),
            "params": {ds: {"median_g": round(v[0], 5), "beta": round(v[1], 5)}
                       for ds, v in frag_params.items()},
            "IMLs_g": [round(v, 5) for v in frag_curves.get("imls", [])],
            "P_exceed_slight":    [round(v, 5) for v in frag_curves.get("P_exceed_slight", [])],
            "P_exceed_moderate":  [round(v, 5) for v in frag_curves.get("P_exceed_moderate", [])],
            "P_exceed_extensive": [round(v, 5) for v in frag_curves.get("P_exceed_extensive", [])],
            "P_exceed_complete":  [round(v, 5) for v in frag_curves.get("P_exceed_complete", [])],
        }
        _log(f"  Fragility: IMT={imt_used}  "
             f"DS1_med={frag_params.get('slight', (0,))[0]:.3f}g  "
             f"DS4_med={frag_params.get('complete', (0,))[0]:.3f}g")
    except Exception as e:
        result["errors"].append(f"fragility: {e}")
        result["fragility"] = {"error": str(e)}

    # ----------------------------------------------------------------
    # Step 8 – Damage state probabilities at 475yr and 2475yr
    # ----------------------------------------------------------------
    for rp in RETURN_PERIODS:
        key = f"damage_{rp}yr"
        try:
            from openquake.hazardlib.imt import SA as _SA, PGA as _PGA
            import re as _re
            imt_str = str(imt_used)
            m_sa = _re.search(r"SA\((.+)\)", imt_str)
            if m_sa:
                imt_key = str(_SA(float(m_sa.group(1))))
                sa_levels = get_sa_levels(float(m_sa.group(1)))
            else:
                imt_key = str(_PGA())
                sa_levels = config.PGA_LEVELS
            rates = hc_surf.get(imt_key)
            sa_at_rp = round(hazard_to_level(rates, rp, levels=sa_levels), 5) \
                       if rates is not None else 0.0
            dmg = compute_damage_probs(sa_at_rp, taxonomy, loss_type="structural")
            result[key] = {
                "Sa_demand_g": sa_at_rp,
                "P_exceed": dmg.get("P_exceed", {}),
                "P_instate": dmg.get("P_instate", {}),
                "expected_loss_ratio": dmg.get("expected_loss_ratio"),
            }
            _log(f"  Damage {rp}yr: Sa={sa_at_rp:.4f}g  "
                 f"P(DS4)={dmg.get('P_exceed', {}).get('complete', 0):.4f}")
        except Exception as e:
            result["errors"].append(f"{key}: {e}")
            result[key] = {"error": str(e)}

    # ----------------------------------------------------------------
    # Step 9 – AAL structural  (convolves hcurves with vulnerability)
    # ----------------------------------------------------------------
    try:
        risk_str = compute_risk_from_hazard(
            hc_surf, taxonomy,
            replacement_cost=repl_cost,
            return_periods=RETURN_PERIODS,
            loss_type="structural",
        )
        result["risk_structural"] = {
            "AAL_ratio": risk_str.get("AAL_ratio"),
            "AAL_currency_EUR": risk_str.get("AAL_currency"),
            "imt_used": risk_str.get("imt_used"),
            "vulnerability_source": risk_str.get("vulnerability_source"),
            "return_period_losses": risk_str.get("return_period_losses", {}),
        }
        _log(f"  AAL_structural: ratio={risk_str.get('AAL_ratio'):.6f}  "
             f"EUR/yr={risk_str.get('AAL_currency')}")
    except Exception as e:
        result["errors"].append(f"risk_structural: {e}")
        result["risk_structural"] = {"error": str(e)}

    # ----------------------------------------------------------------
    # Step 10 – AAL occupants (loss-of-life)
    # ----------------------------------------------------------------
    try:
        n_occ = None
        if result.get("exposure") and isinstance(result["exposure"], dict):
            agg = result["exposure"].get("aggregated_totals", {})
            nb = agg.get("buildings") or 0
            n_occ = (agg.get("occupants_total") / nb) if nb else None
        risk_occ = compute_risk_from_hazard(
            hc_surf, taxonomy,
            replacement_cost=repl_cost,
            return_periods=RETURN_PERIODS,
            loss_type="occupants",
            n_occupants=n_occ,
        )
        result["risk_occupants"] = {
            "AAL_ratio": risk_occ.get("AAL_ratio"),
            "AAL_persons_yr": risk_occ.get("AAL_persons"),
            "n_occupants_used": n_occ,
            "return_period_losses": risk_occ.get("return_period_losses", {}),
        }
        _log(f"  AAL_occupants: ratio={risk_occ.get('AAL_ratio'):.6f}  "
             f"persons/yr={risk_occ.get('AAL_persons')}")
    except Exception as e:
        result["errors"].append(f"risk_occupants: {e}")
        result["risk_occupants"] = {"error": str(e)}

    elapsed = time.perf_counter() - t_city
    result["elapsed_s"] = round(elapsed, 1)
    _log(f"=== DONE  {city}  elapsed={elapsed:.1f}s  errors={len(result['errors'])} ===")
    return result


# ---------------------------------------------------------------------------
# Paper summary table  (one row per city, all scalar values)
# ---------------------------------------------------------------------------
def build_table_row(res: dict) -> dict:
    def _g(key, *sub, default=None):
        d = res.get(key, {})
        for s in sub:
            if not isinstance(d, dict):
                return default
            d = d.get(s, default)
            if d is None:
                return default
        return d

    t_star = res.get("t_star_s", 1.0)
    t_star_key = "PGA" if t_star == 0.0 else f"SA{t_star}s"

    sa_surf_475  = _g("spectrum_475yr",  "surface", "SA_g") or {}
    sa_surf_2475 = _g("spectrum_2475yr", "surface", "SA_g") or {}

    return {
        "city":                      res.get("city"),
        "country":                   res.get("country"),
        "building_type":             res.get("building_type"),
        "t_star_s":                  t_star,
        "lat":                       res.get("lat"),
        "lon":                       res.get("lon"),
        "Vs30_m_s":                  res.get("Vs30_m_s"),
        "EC8_class":                 res.get("EC8_class"),
        # Hazard 475yr
        "PGA_rock_475_g":            _g("hazard_475yr", "PGA_rock_g"),
        "PGA_surf_475_g":            _g("hazard_475yr", "PGA_surf_g"),
        "PGV_surf_475_cms":          _g("hazard_475yr", "PGV_surf_cm_s"),
        "SA_Tstar_surf_475_g":       sa_surf_475.get(t_star_key),
        "SA_1p0s_surf_475_g":        sa_surf_475.get("SA1.0s"),
        "SA_5p0s_surf_475_g":        sa_surf_475.get("SA5.0s"),
        # Hazard 2475yr
        "PGA_rock_2475_g":           _g("hazard_2475yr", "PGA_rock_g"),
        "PGA_surf_2475_g":           _g("hazard_2475yr", "PGA_surf_g"),
        "SA_Tstar_surf_2475_g":      sa_surf_2475.get(t_star_key),
        "SA_1p0s_surf_2475_g":       sa_surf_2475.get("SA1.0s"),
        # CMS at 475yr
        "CMS_Sa_Tstar_g":            _g("cms_475yr", "target_Sa_g"),
        "CMS_modal_M":               _g("cms_475yr", "disaggregation", "mode_M"),
        "CMS_modal_R_km":            _g("cms_475yr", "disaggregation", "mode_R_km"),
        "CMS_modal_eps":             _g("cms_475yr", "disaggregation", "mode_epsilon"),
        # Exposure
        "exposure_bldg_count":       _g("exposure", "aggregated_totals", "buildings"),
        "exposure_total_cost_EUR":   _g("replacement_cost", "per_building_eur"),
        # Fragility
        "fragility_imt":             _g("fragility", "imt"),
        "fragility_median_DS1_g":    _g("fragility", "params", "slight", "median_g"),
        "fragility_median_DS2_g":    _g("fragility", "params", "moderate", "median_g"),
        "fragility_median_DS3_g":    _g("fragility", "params", "extensive", "median_g"),
        "fragility_median_DS4_g":    _g("fragility", "params", "complete", "median_g"),
        "fragility_beta":            _g("fragility", "params", "slight", "beta"),
        # Damage at 475yr
        "P_DS1_475":                 _g("damage_475yr", "P_exceed", "slight"),
        "P_DS2_475":                 _g("damage_475yr", "P_exceed", "moderate"),
        "P_DS3_475":                 _g("damage_475yr", "P_exceed", "extensive"),
        "P_DS4_475":                 _g("damage_475yr", "P_exceed", "complete"),
        "LR_475":                    _g("damage_475yr", "expected_loss_ratio"),
        # Damage at 2475yr
        "P_DS1_2475":                _g("damage_2475yr", "P_exceed", "slight"),
        "P_DS4_2475":                _g("damage_2475yr", "P_exceed", "complete"),
        "LR_2475":                   _g("damage_2475yr", "expected_loss_ratio"),
        # AAL structural
        "AAL_structural_ratio":      _g("risk_structural", "AAL_ratio"),
        "AAL_structural_EUR_yr":     _g("risk_structural", "AAL_currency_EUR"),
        # AAL occupants
        "AAL_occupants_persons_yr":  _g("risk_occupants", "AAL_persons_yr"),
        # Errors
        "errors":                    res.get("errors", []),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Batch ESHM20/ESRM20 in-process assessment – 10 European cities"
    )
    parser.add_argument("--cities", default="",
                        help="Comma-separated city names to run (default: all 10)")
    parser.add_argument("--tag", default="",
                        help="Tag appended to the output filename")
    parser.add_argument("--output", default="",
                        help="Override output JSON filename")
    args = parser.parse_args()

    cities_to_run = CITIES
    if args.cities:
        subset = {c.strip().lower() for c in args.cities.split(",")}
        cities_to_run = [c for c in CITIES if c[0].lower() in subset]
        if not cities_to_run:
            print(f"ERROR: no matching cities for: {args.cities}")
            sys.exit(1)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.tag or "10cities"
    out_path = args.output or f"eshm20_{tag}_{ts}.json"

    _log(f"ESHM20/ESRM20 batch  |  cities={len(cities_to_run)}")

    all_results = []
    t_total = time.perf_counter()

    for city_args in cities_to_run:
        r = assess_city(*city_args)
        all_results.append(r)
        # Write incrementally — so partial results survive a crash
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({
                "meta": {
                    "tag": tag,
                    "n_cities": len(all_results),
                    "elapsed_s": round(time.perf_counter() - t_total, 1),
                },
                "summary_table": [build_table_row(r) for r in all_results],
                "full_spectra": [
                    {
                        "city": r["city"],
                        "spectrum_475yr":  r.get("spectrum_475yr"),
                        "spectrum_2475yr": r.get("spectrum_2475yr"),
                        "cms_475yr":       r.get("cms_475yr"),
                    }
                    for r in all_results
                ],
                "raw_results": all_results,
            }, fh, indent=2, ensure_ascii=False, default=str)

    elapsed = time.perf_counter() - t_total
    _log(f"All done in {elapsed:.0f}s  →  {out_path}")

    # Terminal summary table
    print()
    print("=" * 96)
    print(f"  {'City':<14} {'Bldg':<16} {'PGA_surf_475':>12} {'SA(T*)_475':>11} "
          f"{'P(DS4)_475':>11} {'AAL_str':>10} {'t(s)':>6}")
    print("-" * 96)
    for r in all_results:
        row = build_table_row(r)
        print(
            f"  {r['city']:<14} {r['building_type']:<16} "
            f"{row.get('PGA_surf_475_g') or 'N/A'!s:>12} "
            f"{row.get('SA_Tstar_surf_475_g') or 'N/A'!s:>11} "
            f"{row.get('P_DS4_475') or 'N/A'!s:>11} "
            f"{row.get('AAL_structural_ratio') or 'N/A'!s:>10} "
            f"{r.get('elapsed_s', 0):>6.1f}"
        )
    print("=" * 96)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()
