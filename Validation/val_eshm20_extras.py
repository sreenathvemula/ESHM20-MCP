"""
val_eshm20_extras.py
--------------------
Three new validation blocks for the manuscript:

  Phase 1 — Full 4-axis sensitivity for 3 diverse demo cities
            (Vienna, Oslo, Tirana). Slow: ~30-40 min per city.

  Phase 2 — vs30+building sensitivity for all 10 cities.
            Cache-friendly: ~10-15 min per city (only vs30 axis
            needs fresh PSHA at non-baseline Vs30).

  Phase 3 — Record selection (NO waveform download) for all 10
            cities. Network-bound: ~30-60 s per city.

Reuses the L1 hazard cache produced by val_eshm20.py and
psa_validation.py. If the cache is warm (you have not deleted
~/.eshm20_cache/hazard_cache/), the baseline PSHA in every phase
is a free L1 hit.

Usage:
    python val_eshm20_extras.py                     # all phases, all 10 cities
    python val_eshm20_extras.py --phase 1           # only 4-axis demos
    python val_eshm20_extras.py --phase 2           # only vs30+building
    python val_eshm20_extras.py --phase 3           # only record selection
    python val_eshm20_extras.py --cities "Vienna,Naples"   # subset
    python val_eshm20_extras.py --tag mypaper_v1    # custom output tag

Output:
    eshm20_10cities_extras_<tag>.json — all results
    eshm20_10cities_extras_<tag>.csv  — flat summary table
"""
import argparse
import datetime
import json
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Boot kernel exactly like val_eshm20.py
from hazard_cache import cache as _hcache
from session_store import SessionStore as _SS
from hazard_kernel import kernel as _kernel
_kernel.set_cache(_hcache)
_kernel.set_session_store(_SS(ttl_seconds=3600, max_entries=128))

from sensitivity import SensitivityAnalyzer
from tools import tool_select_records

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


def _log(msg: str):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ------------------------------------------------------------------
# 10-city list — same as val_eshm20.py for cross-table consistency
# ------------------------------------------------------------------
CITIES = [
    # (city, country, lat, lon, building_type, t_star)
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
CITY_BY_NAME = {c[0]: c for c in CITIES}

# 4-axis demo cities — chosen for tectonic + building diversity
FOUR_AXIS_DEMOS = ["Vienna", "Oslo", "Tirana"]

RETURN_PERIOD = 475


# ==================================================================
# Phase 1 — Full 4-axis sensitivity for 3 demo cities
# ==================================================================
def run_full_4axis(city, country, lat, lon, building_type, t_star) -> dict:
    args = {
        "city"          : city,
        "country"       : country,
        "latitude"      : lat,
        "longitude"     : lon,
        "building_type" : building_type,
        "return_period" : RETURN_PERIOD,
        "axes"          : "source_model,gmpe,vs30,building",
        "include_aal"   : True,
    }
    t0 = time.perf_counter()
    res = SensitivityAnalyzer().run(args)
    res["_wall_seconds"] = round(time.perf_counter() - t0, 1)
    return res


# ==================================================================
# Phase 2 — vs30 + building only for all 10 cities
# ==================================================================
def run_block_a(city, country, lat, lon, building_type, t_star) -> dict:
    args = {
        "city"          : city,
        "country"       : country,
        "latitude"      : lat,
        "longitude"     : lon,
        "building_type" : building_type,
        "return_period" : RETURN_PERIOD,
        "axes"          : "vs30,building",
        "include_aal"   : True,
    }
    t0 = time.perf_counter()
    res = SensitivityAnalyzer().run(args)
    res["_wall_seconds"] = round(time.perf_counter() - t0, 1)
    return res


# ==================================================================
# Phase 3 — Record selection (no download) for all 10 cities
# ==================================================================
def run_block_b(city, country, lat, lon, building_type, t_star) -> dict:
    args = {
        "city"             : city,
        "country"          : country,
        "latitude"         : lat,
        "longitude"        : lon,
        "building_type"    : building_type,
        "return_period"    : RETURN_PERIOD,
        "n_records"        : 7,
        "seed"             : 0,
        "download_waveforms": False,    # validation only — no zip downloads
    }
    t0 = time.perf_counter()
    res = tool_select_records(args)
    res["_wall_seconds"] = round(time.perf_counter() - t0, 1)
    return res


# ==================================================================
# Per-city summary row for CSV / table
# ==================================================================
def summary_row(city, country, building_type, sens_a, sens_4=None, rs_b=None) -> dict:
    """Flatten the three blocks into one row for the manuscript table."""
    row = {
        "city"          : city,
        "country"       : country,
        "building_type" : building_type,
    }

    # ---- Block A (vs30 + building) — always present ----
    if sens_a and sens_a.get("success"):
        bl = sens_a.get("baseline", {}) or {}
        row.update({
            "Vs30_USGS_m_s"          : sens_a.get("site", {}).get("Vs30_USGS_m_s"),
            "EC8_class"              : sens_a.get("site", {}).get("EC8_site_class"),
            "baseline_PGA_surf_g"    : bl.get("PGA_surf_g"),
            "baseline_AAL_ratio"     : bl.get("AAL_ratio"),
        })
        ax = sens_a.get("axes", {})
        for key, ax_name in [("vs30", "vs30"), ("building", "building")]:
            d = ax.get(ax_name, {}) or {}
            row[f"sens_{key}_PGA_rel_range"] = d.get("PGA_surf_rel_range")
            row[f"sens_{key}_SaT_rel_range"] = d.get("SaT_surf_rel_range")
            row[f"sens_{key}_AAL_rel_range"] = d.get("AAL_rel_range")
            row[f"sens_{key}_n_alternatives"] = len(d.get("values", []) or [])
        rank = sens_a.get("dominant_axis_ranking", []) or []
        if rank:
            row["sens_dominant_axis"]          = rank[0].get("axis")
            row["sens_dominant_AAL_rel_range"] = rank[0].get("AAL_rel_range")
    else:
        row["sens_a_error"] = (sens_a or {}).get("error", "missing")

    # ---- Block 1 (full 4-axis) — only for demo cities ----
    if sens_4 and sens_4.get("success"):
        ax4 = sens_4.get("axes", {})
        for ax_name in ("source_model", "gmpe", "vs30", "building"):
            d = ax4.get(ax_name, {}) or {}
            row[f"sens4_{ax_name}_AAL_rel_range"] = d.get("AAL_rel_range")
            row[f"sens4_{ax_name}_PGA_rel_range"] = d.get("PGA_surf_rel_range")
        rank4 = sens_4.get("dominant_axis_ranking", []) or []
        if rank4:
            row["sens4_dominant_axis"]          = rank4[0].get("axis")
            row["sens4_dominant_AAL_rel_range"] = rank4[0].get("AAL_rel_range")

    # ---- Block B (record selection) ----
    if rs_b and rs_b.get("success"):
        sel = rs_b.get("selection", {}) or {}
        records = rs_b.get("selected_records", []) or []
        disagg = rs_b.get("disaggregation", {}) or {}
        flt    = rs_b.get("filters_used", {}) or {}
        info   = rs_b.get("esm_query_info", {}) or {}

        # Selected-record statistics
        Mw   = [r.get("Mw") for r in records if r.get("Mw") is not None]
        Rjb  = [r.get("Rjb_km") for r in records if r.get("Rjb_km") is not None]
        Vs   = [r.get("Vs30_m_s") for r in records if r.get("Vs30_m_s") is not None]
        SF   = sel.get("scale_factors", []) or []
        eids = [r.get("esm_event_id") for r in records if r.get("esm_event_id")]

        def _mean(xs):  return round(sum(xs)/len(xs), 3) if xs else None
        def _std(xs):
            if not xs or len(xs) < 2: return None
            m = sum(xs)/len(xs)
            return round((sum((x-m)**2 for x in xs)/len(xs))**0.5, 3)
        def _max(xs):   return round(max(xs), 3) if xs else None

        row.update({
            "rs_T_star_s"           : rs_b.get("conditioning_period_s"),
            "rs_target_Sa_Tcond_g"  : rs_b.get("target_Sa_Tcond_g"),
            "rs_disagg_M_mean"      : disagg.get("mean_M"),
            "rs_disagg_R_km_mean"   : disagg.get("mean_R_km"),
            "rs_disagg_M_mode"      : disagg.get("mode_M"),
            "rs_disagg_R_km_mode"   : disagg.get("mode_R_km"),
            "rs_filters_stage"      : flt.get("stage"),
            "rs_n_records"          : len(records),
            "rs_n_unique_events"    : len(set(eids)),
            "rs_selected_M_mean"    : _mean(Mw),
            "rs_selected_M_std"     : _std(Mw),
            "rs_selected_R_km_mean" : _mean(Rjb),
            "rs_selected_R_km_std"  : _std(Rjb),
            "rs_selected_Vs30_mean" : _mean(Vs),
            "rs_max_scale_factor"   : _max(SF),
            "rs_mean_scale_factor"  : _mean(SF),
            "rs_mean_error_norm"    : sel.get("mean_error_norm"),
            "rs_std_error_norm"     : sel.get("std_error_norm"),
            "rs_pool_pre_filter"    : info.get("n_records_pre_filter"),
            "rs_pool_post_filter"   : info.get("n_records_post_filter"),
            "rs_per_event_cap"      : flt.get("per_event_cap"),
        })
    else:
        row["rs_b_error"] = (rs_b or {}).get("error", "missing")

    return row


# ==================================================================
# Main runner
# ==================================================================
def main():
    ap = argparse.ArgumentParser(description="ESHM20 sensitivity + record-selection validation for 10 cities.")
    ap.add_argument("--phase",  type=int, choices=[1, 2, 3, 0], default=0,
                    help="0=all, 1=4-axis demos, 2=vs30+building (10 cities), 3=record selection (10 cities).")
    ap.add_argument("--cities", default="",
                    help="Comma-separated subset; default = all 10.")
    ap.add_argument("--tag",    default="paper",
                    help="Output tag (default 'paper').")
    args = ap.parse_args()

    # Filter cities
    if args.cities:
        wanted = {c.strip() for c in args.cities.split(",") if c.strip()}
        city_list = [c for c in CITIES if c[0] in wanted]
        demo_list = [c for c in FOUR_AXIS_DEMOS if c in wanted]
    else:
        city_list = list(CITIES)
        demo_list = list(FOUR_AXIS_DEMOS)

    out: dict = {
        "meta": {
            "tag"           : args.tag,
            "n_cities"      : len(city_list),
            "demo_cities"   : demo_list,
            "return_period" : RETURN_PERIOD,
            "started_at"    : datetime.datetime.now().isoformat(),
        },
        "full_4axis"        : {},
        "block_a_sensitivity": {},
        "block_b_record_selection": {},
        "summary_table"     : [],
    }
    out_dir   = Path(__file__).resolve().parent
    json_path = out_dir / f"eshm20_10cities_extras_{args.tag}.json"
    csv_path  = out_dir / f"eshm20_10cities_extras_{args.tag}.csv"

    def _save():
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, default=str)

    # ---- Phase 1: full 4-axis sensitivity for demo cities ----
    if args.phase in (0, 1):
        _log("=" * 60)
        _log(f"PHASE 1 — full 4-axis sensitivity for {len(demo_list)} demo cities")
        _log("=" * 60)
        for city, country, lat, lon, building_type, t_star in city_list:
            if city not in demo_list:
                continue
            _log(f"  4-AXIS  {city} ({country}) building={building_type}")
            try:
                res = run_full_4axis(city, country, lat, lon, building_type, t_star)
                out["full_4axis"][city] = res
                _log(f"    done in {res.get('_wall_seconds')}s "
                     f"dominant={res.get('dominant_axis_ranking',[{}])[0].get('axis','?')}")
            except Exception as e:
                _log(f"    ERROR: {e}")
                traceback.print_exc()
                out["full_4axis"][city] = {"success": False, "error": str(e)}
            _save()

    # ---- Phase 2: vs30+building for all cities ----
    if args.phase in (0, 2):
        _log("=" * 60)
        _log(f"PHASE 2 — vs30+building sensitivity for {len(city_list)} cities")
        _log("=" * 60)
        for city, country, lat, lon, building_type, t_star in city_list:
            _log(f"  BLOCK-A  {city} ({country}) building={building_type}")
            try:
                res = run_block_a(city, country, lat, lon, building_type, t_star)
                out["block_a_sensitivity"][city] = res
                rank = res.get("dominant_axis_ranking", [])
                dom = rank[0].get("axis") if rank else "?"
                _log(f"    done in {res.get('_wall_seconds')}s  dominant={dom}")
            except Exception as e:
                _log(f"    ERROR: {e}")
                traceback.print_exc()
                out["block_a_sensitivity"][city] = {"success": False, "error": str(e)}
            _save()

    # ---- Phase 3: record selection (no download) for all cities ----
    if args.phase in (0, 3):
        _log("=" * 60)
        _log(f"PHASE 3 — record selection (no waveforms) for {len(city_list)} cities")
        _log("=" * 60)
        for city, country, lat, lon, building_type, t_star in city_list:
            _log(f"  BLOCK-B  {city} ({country}) building={building_type}")
            try:
                res = run_block_b(city, country, lat, lon, building_type, t_star)
                out["block_b_record_selection"][city] = res
                if res.get("success"):
                    sel = res.get("selection", {})
                    _log(f"    done in {res.get('_wall_seconds')}s  "
                         f"stage={res.get('filters_used',{}).get('stage','?')}  "
                         f"err_mean={sel.get('mean_error_norm','?'):.3f}")
                else:
                    _log(f"    SELECTION FAILED: {res.get('error')}")
            except Exception as e:
                _log(f"    ERROR: {e}")
                traceback.print_exc()
                out["block_b_record_selection"][city] = {"success": False, "error": str(e)}
            _save()

    # ---- Build summary table (one row per city) ----
    out["meta"]["finished_at"] = datetime.datetime.now().isoformat()
    rows = []
    for city, country, lat, lon, building_type, t_star in city_list:
        rows.append(summary_row(
            city, country, building_type,
            sens_a=out["block_a_sensitivity"].get(city),
            sens_4=out["full_4axis"].get(city),
            rs_b  =out["block_b_record_selection"].get(city),
        ))
    out["summary_table"] = rows
    _save()

    # Write CSV (manuscript-friendly)
    if rows:
        all_keys: list = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k); all_keys.append(k)
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(all_keys) + "\n")
            for r in rows:
                f.write(",".join(
                    "" if r.get(k) is None
                    else (f'"{r[k]}"' if isinstance(r[k], str) and "," in r[k] else str(r[k]))
                    for k in all_keys) + "\n")
        _log(f"CSV written: {csv_path}")
    _log(f"JSON written: {json_path}")


if __name__ == "__main__":
    main()
