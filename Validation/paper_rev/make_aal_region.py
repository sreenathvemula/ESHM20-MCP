"""make_aal_region.py — recompute the Fig 8 regional AAL data (faithful + fast).

Reconstructs the (deleted) aal_region_*.json inputs with the paper's own
pipeline, reproducing the published values:

  * Vs30 is auto-resolved per site from the USGS global proxy (_lookup_vs30,
    ArcGIS identify) — the same source as the published run.
  * ESHM20 surface hazard (fast mode) is convolved with the calibrated,
    *tabulated* ESRM20 vulnerability functions (GitLab proj 188), which
    gitlab_cache reads from the local cache offline — no reimplementation,
    no fragility fallback.
  * Only the two periods the two vulnerability functions actually use are
    computed: URM low-rise -> SA(0.3 s), RC mid-rise -> SA(1.0 s). A tabulated
    vulnerability reads only its own IMT, so the AAL is byte-for-byte the same
    as the full 17-period run, but ~6x faster.
  * replacement_cost is fixed at 1.0 (we map the loss *ratio*, not currency),
    which also skips the network-only ESRM20 exposure lookup (proj 186).

Validated against the published figure: Istanbul URM 0.469 %, RC 0.584 %.

Outputs (read by Figures/sources/make_paper_figs_v3.py::fig8_aal_map):
  aal_region_0.json                 -- RC mid-rise  (CR-LFINF-CDM-0H4)
  aal_region_masonry_unreinf.json   -- URM low-rise (MUR-CL99-LWAL-DNO-H2)

Run:
  conda run -p C:/anaconda3/envs/opensees python Validation/paper_rev/make_aal_region.py
  (set AAL_LIMIT=N in the environment to compute only the first N cities.)
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

# Compute only the periods the two ESRM20 vulnerabilities use (+ PGA, always).
# Each tabulated vulnerability reads only its own IMT, so trimming the SA set
# leaves the AAL unchanged while making the per-city PSHA far cheaper.
import config
config.SA_PERIODS = (0.3, 1.0)

from domain_layer import _lookup_vs30           # USGS Vs30 (ArcGIS identify)
from hazard_kernel import kernel
from vulnerability import resolve_taxonomy, compute_risk_from_hazard

# name -> (lat, lon); Istanbul first so AAL_LIMIT=1 validates a known city.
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
CLASSES = [("RC_mid_rise",     "aal_region_0.json"),
           ("masonry_unreinf", "aal_region_masonry_unreinf.json")]
LIMIT = int(os.environ.get("AAL_LIMIT", "0"))   # >0 -> only first N cities


def main():
    items = list(CITIES.items())
    if LIMIT > 0:
        items = items[:LIMIT]
    out = {b: {} for b, _ in CLASSES}

    for name, (lat, lon) in items:
        t0 = time.time()
        vs30, vs30_src = _lookup_vs30(lat, lon)
        if vs30 is None:
            print(f"  {name:<13s} VS30 UNAVAILABLE: {vs30_src}", flush=True)
            for b, _ in CLASSES:
                out[b][name] = {"success": False, "error": f"vs30: {vs30_src}",
                                "lat": lat, "lon": lon}
            continue
        try:
            hc = kernel.compute_hazard_curve(lat, lon, vs30=vs30,
                                             imts=["PGA", "SA"])
        except Exception as e:
            print(f"  {name:<13s} HAZARD ERROR: {e}", flush=True)
            for b, _ in CLASSES:
                out[b][name] = {"success": False, "error": f"hazard: {e}",
                                "lat": lat, "lon": lon, "vs30_m_s": vs30}
            continue

        for building, _ in CLASSES:
            try:
                tax = resolve_taxonomy(building)
                risk = compute_risk_from_hazard(
                    hc.hcurves, tax, replacement_cost=1.0,
                    return_periods=[475], loss_type="structural")
                aal = float(risk["AAL_ratio"])
                out[building][name] = {
                    "success": True, "AAL_loss_ratio": aal,
                    "lat": lat, "lon": lon, "vs30_m_s": round(float(vs30), 1),
                    "taxonomy": tax, "imt_used": risk.get("imt_used"),
                    "vulnerability_source": risk.get("vulnerability_source"),
                }
                print(f"  {name:<13s} {building:<16s} AAL={aal*100:6.3f}%  "
                      f"vs30={vs30:.0f}  imt={risk.get('imt_used')}  "
                      f"src={risk.get('vulnerability_source')}", flush=True)
            except Exception as e:
                out[building][name] = {"success": False, "error": str(e),
                                       "lat": lat, "lon": lon, "vs30_m_s": vs30}
                print(f"  {name:<13s} {building:<16s} RISK ERROR: {e}",
                      flush=True)
        print(f"    ({time.time() - t0:.1f}s)", flush=True)

    for building, fname in CLASSES:
        rows = out[building]
        n_ok = sum(1 for k, v in rows.items()
                   if isinstance(v, dict) and v.get("success"))
        rows["meta"] = {
            "building_type": building, "mode": "fast",
            "sa_periods": list(config.SA_PERIODS),
            "vs30_source": "USGS Global Vs30 Mosaic (Heath et al. 2020)",
            "vulnerability": "tabulated ESRM20 (proj188, cached)",
            "n_cities": len(items), "n_success": n_ok,
            "source": "make_aal_region.py",
        }
        p = HERE / fname
        with open(p, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(f"wrote {p}  ({n_ok}/{len(items)} ok)", flush=True)


if __name__ == "__main__":
    main()
