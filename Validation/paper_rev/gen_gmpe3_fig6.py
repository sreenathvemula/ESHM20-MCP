"""gmpe3 data for fig 6 (custom-GMM curves). Set ESHM20_GMPE_MODE=3.
- adds Chisinau to curves_default_gmpe3.json (baseline dotted line)
- curves_custom_sbr_gmpe3.json   (Istanbul, Athens; SBR override + gmpe3 default elsewhere)
- curves_custom_manea_gmpe3.json (Bucharest, Chisinau; Manea override + gmpe3 default elsewhere)
PGA-only (fig 6 plots PGA hazard curves).
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "SBR"))  # custom ML GMM (not part of this repository)
import logging; logging.disable(logging.CRITICAL)
import warnings; warnings.filterwarnings("ignore")
import config
assert config.FAST_GMPE_MODE == "3", f"need gmpe3 (got {config.FAST_GMPE_MODE})"
import psha_engine as PE
from config import PGA_LEVELS

REV = os.path.join(ROOT, "Validation", "paper_rev")
share = json.load(open(os.path.join(ROOT, "Validation", "psa_share_475_2475.json"), encoding="utf-8"))
COORD = {c: (share[c]["lat"], share[c]["lon"]) for c in share}
VS30 = 800.0


def pga_curve(lat, lon, override=None):
    hc = PE.run_fast(lat, lon, vs30=VS30, imts=("PGA",), gmpe_override=override)[0]
    return {"pga_levels_g": [float(x) for x in PGA_LEVELS],
            "pga_annual_rates": [float(x) for x in hc["PGA"]]}


# 1) Chisinau baseline -> add to curves_default_gmpe3.json
dp = os.path.join(REV, "curves_default_gmpe3.json")
default = json.load(open(dp)) if os.path.exists(dp) else {}
if "Chisinau" not in default:
    lat, lon = COORD["Chisinau"]
    print("[default gmpe3] Chisinau...", flush=True)
    default["Chisinau"] = pga_curve(lat, lon)
    json.dump(default, open(dp, "w"), indent=1)
    print("  saved Chisinau baseline", flush=True)

# 2) SBR substitution (Istanbul, Athens), gmpe3 default elsewhere
from sbr_gmm import SBR_GMM
sbr = SBR_GMM(onnx_dir=os.path.join(ROOT, "SBR", "onnx"))
sbr_user = sbr.as_user_gmm(branch="Ensemble", trt="Shallow Default")
sbr_out = {}
for c in ["Istanbul", "Athens"]:
    lat, lon = COORD[c]
    print(f"[sbr gmpe3] {c}...", flush=True)
    sbr_out[c] = pga_curve(lat, lon, override={"Shallow Default": sbr_user})
    json.dump(sbr_out, open(os.path.join(REV, "curves_custom_sbr_gmpe3.json"), "w"), indent=1)

# 3) Manea substitution (Bucharest, Chisinau), gmpe3 default elsewhere
manea_out = {}
for c in ["Bucharest", "Chisinau"]:
    lat, lon = COORD[c]
    print(f"[manea gmpe3] {c}...", flush=True)
    manea_out[c] = pga_curve(lat, lon, override={"Non-Subduction Deep": [("ManeaEtAl2021", 1.0)]})
    json.dump(manea_out, open(os.path.join(REV, "curves_custom_manea_gmpe3.json"), "w"), indent=1)

print("DONE fig6 gmpe3 data", flush=True)
