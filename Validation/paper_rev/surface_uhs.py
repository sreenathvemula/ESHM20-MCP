"""475-yr UHS at the surface (site Vs30) for the five hazard-curve panel
cities, computed through the cached kernel. Bedrock UHS comes from
curves_default.json; this script supplies the surface counterpart."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _boot import kernel, OUT_DIR  # noqa: E402

from psha_engine import hazard_to_level  # noqa: E402
from config import SA_PERIODS, get_sa_levels  # noqa: E402
from openquake.hazardlib.imt import PGA, SA  # noqa: E402

CITIES = [
    ("Istanbul",  41.01, 28.97, 342.0),
    ("Athens",    37.98, 23.73, 458.0),
    ("Vienna",    48.21, 16.37, 353.0),
    ("Bucharest", 44.43, 26.10, 290.0),
    ("Oslo",      59.91, 10.75, 610.0),
]

out = {}
for name, lat, lon, vs30 in CITIES:
    t0 = time.perf_counter()
    print(f"[surface_uhs] {name} vs30={vs30} ...", flush=True)
    res = kernel.compute_hazard_curve(lat, lon, vs30=vs30, imts=("PGA", "SA"))
    hc = res.hcurves
    uhs = {"0": hazard_to_level(hc[str(PGA())], 475)}
    for T in SA_PERIODS:
        k = str(SA(T))
        if k in hc:
            uhs[f"{T:g}"] = hazard_to_level(hc[k], 475, levels=get_sa_levels(T))
    out[name] = {"vs30": vs30, "from_cache": bool(res.from_cache),
                 "uhs_475_sa_g": uhs,
                 "elapsed_s": round(time.perf_counter() - t0, 1)}
    print(f"  PGA475_surf={uhs['0']:.4f} cache={res.from_cache} "
          f"({out[name]['elapsed_s']}s)", flush=True)
    with open(OUT_DIR / "surface_uhs.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
print("[surface_uhs] DONE", flush=True)
