"""PGA + SA hazard curves at Vs30 = 800 m/s under the default ESHM20 tree
for the manuscript hazard-curve / UHS figures. Cached sites return
instantly; only Chisinau triggers a fresh PSHA."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _boot import kernel, OUT_DIR  # noqa: E402

from psha_engine import hazard_to_level  # noqa: E402
from config import PGA_LEVELS, SA_PERIODS, get_sa_levels  # noqa: E402
from openquake.hazardlib.imt import PGA, SA  # noqa: E402

CITIES = [
    ("Istanbul",  41.01, 28.97),
    ("Athens",    37.98, 23.73),
    ("Vienna",    48.21, 16.37),
    ("Bucharest", 44.43, 26.10),
    ("Oslo",      59.91, 10.75),
    ("Chisinau",  47.00, 28.86),
    ("Reykjavik", 64.13, -21.89),
]

out = {}
for name, lat, lon in CITIES:
    t0 = time.perf_counter()
    print(f"[curves_default] {name} ...", flush=True)
    res = kernel.compute_hazard_curve(lat, lon, vs30=800.0, imts=("PGA", "SA"))
    hc = res.hcurves
    pga_rates = hc[str(PGA())]
    uhs = {"475": {"0": hazard_to_level(pga_rates, 475)},
           "2475": {"0": hazard_to_level(pga_rates, 2475)}}
    for T in SA_PERIODS:
        key = str(SA(T))
        if key in hc:
            lv = get_sa_levels(T)
            uhs["475"][f"{T:g}"] = hazard_to_level(hc[key], 475, levels=lv)
            uhs["2475"][f"{T:g}"] = hazard_to_level(hc[key], 2475, levels=lv)
    out[name] = {
        "lat": lat, "lon": lon, "vs30": 800.0,
        "from_cache": bool(res.from_cache),
        "n_used": int(res.n_used), "n_total": int(res.n_total),
        "pga_levels_g": [float(v) for v in PGA_LEVELS],
        "pga_annual_rates": [float(v) for v in pga_rates],
        "uhs_sa_g": uhs,
        "pga475_g": uhs["475"]["0"], "pga2475_g": uhs["2475"]["0"],
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  done in {out[name]['elapsed_s']}s  cache={res.from_cache} "
          f"PGA475={out[name]['pga475_g']:.4f}", flush=True)
    with open(OUT_DIR / "curves_default.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

print("[curves_default] DONE", flush=True)
