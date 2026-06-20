"""PGA-only custom-GMM curves for fig6 (much faster than full 17-period).
curves_custom_sbr.json   Istanbul/Athens  (Shallow Default -> SBR ensemble)
curves_custom_manea.json Bucharest/Chisinau (Non-Subduction Deep -> ManeaEtAl2021)
"""
import sys, os, json
sys.path.insert(0, r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP")
sys.path.insert(0, r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP\SBR")
import logging; logging.disable(logging.CRITICAL)
import warnings; warnings.filterwarnings("ignore")
import psha_engine as PE
from config import PGA_LEVELS

ROOT = r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP"
REV = os.path.join(ROOT, "Validation", "paper_rev")
share = json.load(open(os.path.join(ROOT, "Validation", "psha_share_475_2475.json".replace("psha", "psa")), encoding="utf-8"))
COORD = {c: (share[c]["lat"], share[c]["lon"]) for c in share}


def pga_curve(lat, lon, override):
    hc = PE.run_fast(lat, lon, vs30=800.0, imts=("PGA",), gmpe_override=override)[0]
    return {"pga_levels_g": [float(x) for x in PGA_LEVELS],
            "pga_annual_rates": [float(x) for x in hc["PGA"]]}


# Manea first (fast, OQ-registered)
manea = {}
for c in ["Bucharest", "Chisinau"]:
    lat, lon = COORD[c]
    print(f"[manea] {c}...", flush=True)
    manea[c] = pga_curve(lat, lon, {"Non-Subduction Deep": [("ManeaEtAl2021", 1.0)]})
    json.dump(manea, open(os.path.join(REV, "curves_custom_manea.json"), "w"), indent=1)
print("manea done", flush=True)

# SBR (slower)
from sbr_gmm import SBR_GMM
sbr = SBR_GMM(onnx_dir=os.path.join(ROOT, "SBR", "onnx"))
sbr_user = sbr.as_user_gmm(branch="Ensemble", trt="Shallow Default")
sbr_out = {}
for c in ["Istanbul", "Athens"]:
    lat, lon = COORD[c]
    print(f"[sbr] {c}...", flush=True)
    sbr_out[c] = pga_curve(lat, lon, {"Shallow Default": sbr_user})
    json.dump(sbr_out, open(os.path.join(REV, "curves_custom_sbr.json"), "w"), indent=1)
print("DONE", flush=True)
