"""Average annual loss (structural, ESRM20 vulnerability) for a fixed
building class at a south-eastern-European city panel, driven through the
same tool path the agent uses (tool_compute_risk: USGS Vs30 -> PSHA at site
Vs30 -> Eq. 5 convolution).

Usage:
  python aal_region.py --subset 0|1|2          (3-way split, RC_midrise)
  python aal_region.py --building-type masonry_unreinf   (URM, all cities)

The hazard curves are shared across building classes, so a second class at
the same panel reuses the cached PSHA from the first run and convolves only
the new vulnerability function.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _boot import OUT_DIR  # noqa: E402  (boots kernel/caches)

import tools  # noqa: E402

CITIES = [
    ("Rome",         41.90, 12.50, "Italy"),
    ("Naples",       40.85, 14.27, "Italy"),
    ("LAquila",      42.35, 13.40, "Italy"),
    ("Tirana",       41.33, 19.83, "Albania"),
    ("Podgorica",    42.44, 19.26, "Montenegro"),
    ("Dubrovnik",    42.65, 18.09, "Croatia"),
    ("Sarajevo",     43.85, 18.38, "Bosnia_and_Herzegovina"),
    ("Zagreb",       45.81, 15.97, "Croatia"),
    ("Belgrade",     44.80, 20.47, "Serbia"),
    ("Skopje",       41.99, 21.43, "North_Macedonia"),
    ("Sofia",        42.70, 23.32, "Bulgaria"),
    ("Athens",       37.98, 23.73, "Greece"),
    ("Thessaloniki", 40.64, 22.94, "Greece"),
    ("Patras",       38.25, 21.73, "Greece"),
    ("Istanbul",     41.01, 28.97, "Turkey"),
    ("Izmir",        38.42, 27.14, "Turkey"),
    ("Bucharest",    44.43, 26.10, "Romania"),
    ("Chisinau",     47.00, 28.86, "Moldova"),
]

# Building classes available for the regional AAL panel. RC_midrise is the
# paper default; masonry_unreinf is the low-rise unreinforced-masonry (URM)
# counterpart used for the side-by-side comparison in Figure 8.
TAXONOMY = {
    "RC_midrise":      "CR-LFINF-CDM-0H4",
    "masonry_unreinf": "MUR-CL99-LWAL-DNO-H2",
    "masonry_confined": "MCF-LWAL-DUL-H2",
}

ap = argparse.ArgumentParser()
ap.add_argument("--subset", type=int, default=-1,
                help="0/1/2 -> every 3rd city; -1 -> all")
ap.add_argument("--building-type", default="RC_midrise",
                help="ESRM20 building class alias (e.g. RC_midrise, "
                     "masonry_unreinf)")
args = ap.parse_args()

bt = args.building_type
cities = CITIES if args.subset < 0 else CITIES[args.subset::3]
# Backward-compatible naming: the RC_midrise files keep their original names
# (aal_region_{subset}.json); other classes get a class suffix.
_bt_tag = "" if bt == "RC_midrise" else f"_{bt}"
out_path = OUT_DIR / (f"aal_region{_bt_tag}_{args.subset}.json"
                      if args.subset >= 0
                      else f"aal_region{_bt_tag}.json")

out = {"meta": {"building_type": bt,
                "taxonomy": TAXONOMY.get(bt, bt),
                "loss_type": "structural"}}
for name, lat, lon, country in cities:
    t0 = time.perf_counter()
    print(f"[aal:{args.subset}] {name} ...", flush=True)
    try:
        r = tools.tool_compute_risk({
            "city": name, "country": country,
            "latitude": lat, "longitude": lon,
            "building_type": bt,
            "loss_type": "structural",
        })
        r.pop("_mcp_images", None)
        out[name] = {
            "lat": lat, "lon": lon, "country": country,
            "success": bool(r.get("success")),
            "Vs30_m_s": r.get("Vs30_m_s"),
            "AAL_loss_ratio": r.get("AAL_loss_ratio"),
            "AAL_currency": r.get("AAL_currency"),
            "replacement_cost": r.get("replacement_cost"),
            "imt_used": r.get("imt_used"),
            "error": r.get("error"),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
    except Exception as e:  # keep the batch going
        out[name] = {"lat": lat, "lon": lon, "country": country,
                     "success": False, "error": str(e),
                     "elapsed_s": round(time.perf_counter() - t0, 1)}
    print(f"  {name}: AAL={out[name].get('AAL_loss_ratio')} "
          f"({out[name]['elapsed_s']}s)", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

print(f"[aal:{args.subset}] DONE -> {out_path}", flush=True)
