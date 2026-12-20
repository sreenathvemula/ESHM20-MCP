"""make_aal_region_gmpe3.py — Fig 8 regional AAL at the 3-branch GMPE tree.
Identical to make_aal_region.py but passes gmpe_mode="3" EXPLICITLY to
compute_hazard_curve (distinct cache key -> real gmpe3, not the cached gmpe1),
and writes *_gmpe3.json so the gmpe1 originals are preserved.
"""
import json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import config
config.SA_PERIODS = (0.3, 1.0)   # the only periods the two vulnerabilities read
from domain_layer import _lookup_vs30
from hazard_kernel import kernel
from vulnerability import resolve_taxonomy, compute_risk_from_hazard

CITIES = {
    "Istanbul":     (41.01, 28.97), "Rome":          (41.90, 12.50),
    "Naples":       (40.85, 14.27), "LAquila":       (42.35, 13.40),
    "Dubrovnik":    (42.65, 18.09), "Zagreb":        (45.81, 15.97),
    "Sarajevo":     (43.84, 18.36), "Belgrade":      (44.79, 20.46),
    "Podgorica":    (42.44, 19.26), "Tirana":        (41.33, 19.83),
    "Skopje":       (41.99, 21.43), "Sofia":         (42.70, 23.32),
    "Athens":       (37.98, 23.73), "Patras":        (38.25, 21.73),
    "Thessaloniki": (40.64, 22.94), "Izmir":         (38.42, 27.14),
    "Bucharest":    (44.43, 26.10), "Chisinau":      (47.00, 28.86),
}
CLASSES = [("RC_mid_rise",     "aal_region_0_gmpe3.json"),
           ("masonry_unreinf", "aal_region_masonry_unreinf_gmpe3.json")]
GM = "3"


def main():
    items = list(CITIES.items())
    out = {b: {} for b, _ in CLASSES}
    for name, (lat, lon) in items:
        t0 = time.time()
        vs30, vs30_src = _lookup_vs30(lat, lon)
        if vs30 is None:
            for b, _ in CLASSES:
                out[b][name] = {"success": False, "error": f"vs30: {vs30_src}", "lat": lat, "lon": lon}
            continue
        try:
            hc = kernel.compute_hazard_curve(lat, lon, vs30=vs30, imts=["PGA", "SA"], gmpe_mode=GM)
        except Exception as e:
            print(f"  {name:<13s} HAZARD ERROR: {e}", flush=True)
            for b, _ in CLASSES:
                out[b][name] = {"success": False, "error": f"hazard: {e}", "lat": lat, "lon": lon, "vs30_m_s": vs30}
            continue
        for building, _ in CLASSES:
            try:
                tax = resolve_taxonomy(building)
                risk = compute_risk_from_hazard(hc.hcurves, tax, replacement_cost=1.0,
                                                return_periods=[475], loss_type="structural")
                aal = float(risk["AAL_ratio"])
                out[building][name] = {"success": True, "AAL_loss_ratio": aal, "lat": lat, "lon": lon,
                                       "vs30_m_s": round(float(vs30), 1), "taxonomy": tax,
                                       "imt_used": risk.get("imt_used"),
                                       "vulnerability_source": risk.get("vulnerability_source")}
                print(f"  {name:<13s} {building:<16s} AAL={aal*100:6.3f}%  gmpe={GM}", flush=True)
            except Exception as e:
                out[building][name] = {"success": False, "error": str(e), "lat": lat, "lon": lon, "vs30_m_s": vs30}
        print(f"    ({time.time() - t0:.1f}s)", flush=True)
        # incremental save after each city
        for building, fname in CLASSES:
            json.dump(out[building], open(HERE / fname, "w", encoding="utf-8"), indent=2)
    for building, fname in CLASSES:
        rows = out[building]
        n_ok = sum(1 for k, v in rows.items() if isinstance(v, dict) and v.get("success"))
        rows["meta"] = {"building_type": building, "mode": "fast", "gmpe_mode": GM,
                        "sa_periods": list(config.SA_PERIODS),
                        "vulnerability": "tabulated ESRM20 (proj188, cached)",
                        "n_cities": len(items), "n_success": n_ok, "source": "make_aal_region_gmpe3.py"}
        json.dump(rows, open(HERE / fname, "w", encoding="utf-8"), indent=2)
        print(f"wrote {fname}  ({n_ok}/{len(items)} ok)", flush=True)


if __name__ == "__main__":
    main()
