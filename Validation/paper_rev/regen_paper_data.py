"""Regenerate the paper_rev figure-data JSONs with the FIXED code.
Produces (matching make_paper_figs_v3.py schemas):
  curves_default.json      {city: {pga_levels_g, pga_annual_rates, uhs_sa_g:{"475":{T:val}}}}
  surface_uhs.json         {city: {vs30, uhs_475_sa_g:{T:val}}}
  efehr_curves.json        {city: {levels_g, annual_rates}}   (EFEHR /share/curve, id=81, mean)
  curves_custom_sbr.json   {city: {pga_levels_g, pga_annual_rates}}  Istanbul/Athens, SBR override
  curves_custom_manea.json {city: {pga_levels_g, pga_annual_rates}}  Bucharest/Chisinau, Manea override
"""
import sys, os, json, math, ssl, urllib.request
sys.path.insert(0, r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP")
sys.path.insert(0, r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP\SBR")
import logging; logging.disable(logging.CRITICAL)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import psha_engine as PE
from config import PGA_LEVELS, SA_LEVELS_LONG, SA_PERIODS

ROOT = r"C:\Users\Sreenath Vemula\Desktop\ESHM20 MCP"
REV = os.path.join(ROOT, "Validation", "paper_rev")
VS30_ROCK = 800.0

# City coords from psa_share (consistent with the 73-city validation)
share = json.load(open(os.path.join(ROOT, "Validation", "psa_share_475_2475.json"), encoding="utf-8"))
COORD = {c: (share[c]["lat"], share[c]["lon"]) for c in share}
F4 = ["Istanbul", "Athens", "Vienna", "Bucharest", "Oslo"]
SBR_CITIES = ["Istanbul", "Athens"]
MANEA_CITIES = ["Bucharest", "Chisinau"]
EFEHR_CITIES = sorted(set(F4 + MANEA_CITIES))


def uhs_dict(hc, rp=475):
    """Build {period_str: Sa_g} incl PGA at '0'."""
    out = {"0": float(PE.hazard_to_level(hc["PGA"], rp, levels=PGA_LEVELS))}
    for T in SA_PERIODS:
        key = f"SA({T})"
        r = hc.get(key)
        if r is not None:
            out[str(T)] = float(PE.hazard_to_level(r, rp, levels=SA_LEVELS_LONG))
    return out


def run_curve(lat, lon, vs30, override=None):
    hc = PE.run_fast(lat, lon, vs30=vs30, imts=("PGA", "SA"), gmpe_override=override)[0]
    return hc


def lookup_vs30(lat, lon):
    try:
        from domain_layer import _lookup_vs30
        v, _ = _lookup_vs30(lat, lon)
        if v:
            return float(v)
    except Exception as e:
        print("  vs30 lookup failed:", e)
    from site_model import get_vs30_fallback
    v, _ = get_vs30_fallback(lat, lon)
    return float(v) if v else 600.0


def fetch_efehr_curve(lat, lon, imt="PGA"):
    """EFEHR /share/curve, ESHM20 (id=81), mean (arithmetic), rock 800. Returns (levels_g, annual_rates)."""
    url = ("https://appsrvr.share-eu.org/share/curve?"
           f"&lat={lat}&lon={lon}&id=81&imt={imt}"
           "&soiltype=rock_vs30_800ms-1&aggregationtype=arithmetic&aggregationlevel=0.5")
    ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(url, timeout=40, context=ctx) as r:
        xml = r.read().decode("utf-8")
    import re
    iml = [float(x) for x in re.search(r"<ns2:IML[^>]*>([^<]+)</ns2:IML>", xml).group(1).split()]
    poe = [float(x) for x in re.search(r"<ns2:poE>([^<]+)</ns2:poE>", xml).group(1).split()]
    # poE is over investigationTimeSpan = 50 yr -> annual rate
    rates = [(-math.log(1.0 - min(p, 0.999999)) / 50.0) for p in poe]
    return iml, rates


def main():
    # 1. curves_default + surface_uhs
    default, surface = {}, {}
    for c in F4:
        lat, lon = COORD[c]
        print(f"[default] {c} ({lat:.2f},{lon:.2f}) rock...")
        hc = run_curve(lat, lon, VS30_ROCK)
        default[c] = {
            "pga_levels_g": [float(x) for x in PGA_LEVELS],
            "pga_annual_rates": [float(x) for x in hc["PGA"]],
            "uhs_sa_g": {"475": uhs_dict(hc, 475), "2475": uhs_dict(hc, 2475)},
        }
        vs30 = lookup_vs30(lat, lon)
        print(f"[surface] {c} vs30={vs30:.0f}...")
        hcs = run_curve(lat, lon, vs30)
        surface[c] = {"vs30": vs30, "uhs_475_sa_g": uhs_dict(hcs, 475)}
        json.dump(default, open(os.path.join(REV, "curves_default.json"), "w"), indent=1)
        json.dump(surface, open(os.path.join(REV, "surface_uhs.json"), "w"), indent=1)

    # 2. EFEHR curves
    efehr = {}
    for c in EFEHR_CITIES:
        lat, lon = COORD[c]
        try:
            lv, rt = fetch_efehr_curve(lat, lon, "PGA")
            efehr[c] = {"levels_g": lv, "annual_rates": rt}
            print(f"[efehr] {c}: {len(lv)} levels")
        except Exception as e:
            print(f"[efehr] {c} FAILED: {e}")
        json.dump(efehr, open(os.path.join(REV, "efehr_curves.json"), "w"), indent=1)

    # 3. custom SBR (Istanbul, Athens) — Shallow Default override
    from sbr_gmm import SBR_GMM
    sbr = SBR_GMM(onnx_dir=os.path.join(ROOT, "SBR", "onnx"))
    sbr_user = sbr.as_user_gmm(branch="Ensemble", trt="Shallow Default")
    sbr_out = {}
    for c in SBR_CITIES:
        lat, lon = COORD[c]
        print(f"[sbr] {c}...")
        hc = run_curve(lat, lon, VS30_ROCK, override={"Shallow Default": sbr_user})
        sbr_out[c] = {"pga_levels_g": [float(x) for x in PGA_LEVELS],
                      "pga_annual_rates": [float(x) for x in hc["PGA"]]}
        json.dump(sbr_out, open(os.path.join(REV, "curves_custom_sbr.json"), "w"), indent=1)

    # 4. custom Manea (Bucharest, Chisinau) — Non-Subduction Deep override
    manea_out = {}
    for c in MANEA_CITIES:
        lat, lon = COORD[c]
        print(f"[manea] {c}...")
        hc = run_curve(lat, lon, VS30_ROCK, override={"Non-Subduction Deep": [("ManeaEtAl2021", 1.0)]})
        manea_out[c] = {"pga_levels_g": [float(x) for x in PGA_LEVELS],
                        "pga_annual_rates": [float(x) for x in hc["PGA"]]}
        json.dump(manea_out, open(os.path.join(REV, "curves_custom_manea.json"), "w"), indent=1)

    print("\nDONE  default=%d surface=%d efehr=%d sbr=%d manea=%d" %
          (len(default), len(surface), len(efehr), len(sbr_out), len(manea_out)))


if __name__ == "__main__":
    main()
