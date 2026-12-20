"""gmpe_mode=3 hazard curves for fig 4 / fig 5 / GA (F4 cities + Istanbul).
Set ESHM20_GMPE_MODE=3 in the environment before running.
Outputs (gmpe3 siblings of the gmpe1 files):
  curves_default_gmpe3.json   {city: {pga_levels_g, pga_annual_rates, uhs_sa_g:{"475":{T:val},"2475":...}}}
  surface_uhs_gmpe3.json      {city: {vs30, uhs_475_sa_g:{T:val}}}
Incremental save after each city.
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
sys.path.insert(0, ROOT)
import logging; logging.disable(logging.CRITICAL)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import config
assert config.FAST_GMPE_MODE == "3", f"ESHM20_GMPE_MODE must be 3 (got {config.FAST_GMPE_MODE})"
import psha_engine as PE
from config import PGA_LEVELS, SA_LEVELS_LONG, SA_PERIODS

REV = os.path.join(ROOT, "Validation", "paper_rev")
VS30_ROCK = 800.0
share = json.load(open(os.path.join(ROOT, "Validation", "psa_share_475_2475.json"), encoding="utf-8"))
COORD = {c: (share[c]["lat"], share[c]["lon"]) for c in share}
F4 = ["Istanbul", "Athens", "Vienna", "Bucharest", "Oslo"]


def uhs_dict(hc, rp):
    out = {"0": float(PE.hazard_to_level(hc["PGA"], rp, levels=PGA_LEVELS))}
    for T in SA_PERIODS:
        r = hc.get(f"SA({T})")
        if r is not None:
            out[str(T)] = float(PE.hazard_to_level(r, rp, levels=SA_LEVELS_LONG))
    return out


def lookup_vs30(lat, lon):
    try:
        from domain_layer import _lookup_vs30
        v, _ = _lookup_vs30(lat, lon)
        if v:
            return float(v)
    except Exception:
        pass
    from site_model import get_vs30_fallback
    v, _ = get_vs30_fallback(lat, lon)
    return float(v) if v else 600.0


def main():
    default, surface = {}, {}
    dp = os.path.join(REV, "curves_default_gmpe3.json")
    sp = os.path.join(REV, "surface_uhs_gmpe3.json")
    for c in F4:
        lat, lon = COORD[c]
        print(f"[gmpe3 default] {c} ({lat:.2f},{lon:.2f}) rock...", flush=True)
        hc = PE.run_fast(lat, lon, vs30=VS30_ROCK, imts=("PGA", "SA"))[0]
        default[c] = {
            "pga_levels_g": [float(x) for x in PGA_LEVELS],
            "pga_annual_rates": [float(x) for x in hc["PGA"]],
            "uhs_sa_g": {"475": uhs_dict(hc, 475), "2475": uhs_dict(hc, 2475)},
        }
        vs30 = lookup_vs30(lat, lon)
        print(f"[gmpe3 surface] {c} vs30={vs30:.0f}...", flush=True)
        hcs = PE.run_fast(lat, lon, vs30=vs30, imts=("PGA", "SA"))[0]
        surface[c] = {"vs30": vs30, "uhs_475_sa_g": uhs_dict(hcs, 475)}
        json.dump(default, open(dp, "w"), indent=1)
        json.dump(surface, open(sp, "w"), indent=1)
        print(f"  saved {c}", flush=True)
    print(f"DONE gmpe3 curves: {len(default)} cities", flush=True)


if __name__ == "__main__":
    main()
