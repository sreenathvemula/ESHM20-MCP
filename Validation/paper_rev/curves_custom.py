"""PGA hazard curves under the custom-GMM substitutions, default source
knobs (n_asm=3, n_fsm=2), Vs30 = 800 m/s:

  --set sbr    Shallow Default -> Sreenath et al. (2023) SBR ensemble,
               at Istanbul and Athens
  --set manea  Non-Subduction Deep -> Manea et al. (2021/2022),
               at Bucharest and Chisinau
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _boot import kernel, OUT_DIR, ROOT  # noqa: E402

from psha_engine import hazard_to_level  # noqa: E402
from config import PGA_LEVELS  # noqa: E402
from openquake.hazardlib.imt import PGA  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--set", dest="which", choices=("sbr", "manea"), required=True)
args = ap.parse_args()

if args.which == "sbr":
    from sbr_gmm import SBR_GMM
    sbr = SBR_GMM(onnx_dir=str(ROOT / "SBR" / "onnx"))
    override = {"Shallow Default": sbr.as_user_gmm(branch="Ensemble",
                                                   trt="Shallow Default")}
    cities = [("Istanbul", 41.01, 28.97), ("Athens", 37.98, 23.73)]
    label = "Sreenath et al. (2023) SBR ensemble on Shallow Default"
else:
    override = {"Non-Subduction Deep": [("ManeaEtAl2021", 1.0)]}
    cities = [("Bucharest", 44.43, 26.10), ("Chisinau", 47.00, 28.86)]
    label = "Manea et al. (2021) on Non-Subduction Deep"

out_path = OUT_DIR / f"curves_custom_{args.which}.json"
out = {"meta": {"override": label, "vs30": 800.0,
                "knobs": "default (n_asm=3, n_fsm=2, gmpe central)"}}

for name, lat, lon in cities:
    t0 = time.perf_counter()
    print(f"[curves_custom:{args.which}] {name} ...", flush=True)
    res = kernel.compute_hazard_curve(lat, lon, vs30=800.0, imts=("PGA",),
                                      gmpe_override=override)
    rates = res.hcurves[str(PGA())]
    out[name] = {
        "lat": lat, "lon": lon,
        "from_cache": bool(res.from_cache),
        "n_used": int(res.n_used), "n_total": int(res.n_total),
        "pga_levels_g": [float(v) for v in PGA_LEVELS],
        "pga_annual_rates": [float(v) for v in rates],
        "pga475_g": hazard_to_level(rates, 475),
        "pga2475_g": hazard_to_level(rates, 2475),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  done in {out[name]['elapsed_s']}s  "
          f"PGA475={out[name]['pga475_g']:.4f}", flush=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)

print(f"[curves_custom:{args.which}] DONE -> {out_path}", flush=True)
