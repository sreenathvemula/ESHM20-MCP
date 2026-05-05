"""
val_risk.py
Comprehensive validation of the seismic risk pipeline against ESRM20 reference data.
"""

import csv
import math
import os
import sys
import time
import argparse
import types
import unittest.mock as mock
import numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Lightweight stub injection ────────────────────────────────────────────────

def _make_module(name, **attrs):
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m

def _stub_oq_if_missing():
    try:
        import openquake.hazardlib  # noqa
        return
    except ImportError:
        pass

    class _IMT:
        def __init__(self, *a, **kw): pass
        def __str__(self): return type(self).__name__

    class PGA(_IMT):
        def __str__(self): return "PGA"

    class PGV(_IMT):
        def __str__(self): return "PGV"

    class SA(_IMT):
        def __init__(self, period=1.0): self.period = period
        def __str__(self): return f"SA({self.period})"

    imt_mod = _make_module("openquake.hazardlib.imt", PGA=PGA, PGV=PGV, SA=SA)

    class _Stub:
        def __init__(self, *a, **kw): pass

    geo_mod   = _make_module("openquake.hazardlib.geo",
                              Line=_Stub, NodalPlane=_Stub, Point=_Stub, Polygon=_Stub)
    mfd_mod   = _make_module("openquake.hazardlib.mfd",
                              ArbitraryMFD=_Stub, TruncatedGRMFD=_Stub)
    pmf_mod   = _make_module("openquake.hazardlib.pmf", PMF=_Stub)

    class WC1994(_Stub): pass
    scalerel_mod = _make_module("openquake.hazardlib.scalerel", WC1994=WC1994)
    leonard_mod  = _make_module("openquake.hazardlib.scalerel.leonard2014",
                                 Leonard2014_SCR=_Stub, Leonard2014_Interplate=_Stub)
    src_mod = _make_module("openquake.hazardlib.source",
                            AreaSource=_Stub, SimpleFaultSource=_Stub,
                            ComplexFaultSource=_Stub, PointSource=_Stub,
                            MultiPointSource=_Stub, CharacteristicFaultSource=_Stub)
    tom_mod  = _make_module("openquake.hazardlib.tom", PoissonTOM=_Stub)
    calc_hc_mod = _make_module("openquake.hazardlib.calc.hazard_curve",
                                calc_hazard_curves=lambda *a, **kw: {})
    calc_mod = _make_module("openquake.hazardlib.calc")
    calc_mod.hazard_curve = calc_hc_mod

    hazardlib_mod = _make_module("openquake.hazardlib")
    hazardlib_mod.imt    = imt_mod
    hazardlib_mod.geo    = geo_mod
    hazardlib_mod.mfd    = mfd_mod
    hazardlib_mod.pmf    = pmf_mod
    hazardlib_mod.scalerel = scalerel_mod
    hazardlib_mod.source = src_mod
    hazardlib_mod.tom    = tom_mod
    hazardlib_mod.calc   = calc_mod

    oq_mod = _make_module("openquake")
    oq_mod.hazardlib = hazardlib_mod

    for name_, mod in [
        ("openquake",                              oq_mod),
        ("openquake.hazardlib",                    hazardlib_mod),
        ("openquake.hazardlib.imt",                imt_mod),
        ("openquake.hazardlib.geo",                geo_mod),
        ("openquake.hazardlib.mfd",                mfd_mod),
        ("openquake.hazardlib.pmf",                pmf_mod),
        ("openquake.hazardlib.scalerel",           scalerel_mod),
        ("openquake.hazardlib.scalerel.leonard2014", leonard_mod),
        ("openquake.hazardlib.source",             src_mod),
        ("openquake.hazardlib.tom",                tom_mod),
        ("openquake.hazardlib.calc",               calc_mod),
        ("openquake.hazardlib.calc.hazard_curve",  calc_hc_mod),
    ]:
        if name_ not in sys.modules:
            sys.modules[name_] = mod

def _stub_psha_engine_if_missing():
    if "psha_engine" in sys.modules:
        return
    try:
        import psha_engine  # noqa
        return
    except Exception:
        pass

    def hazard_to_level(annual_exc, return_period, levels=None):
        from config import PGA_LEVELS
        if levels is None:
            levels = PGA_LEVELS
        target = 1.0 / return_period
        for j in range(len(levels) - 1):
            hi = float(annual_exc[j])
            lo = float(annual_exc[j + 1])
            if hi >= target >= lo and hi > 0:
                if lo > 0:
                    f = math.log(hi / target) / math.log(hi / lo)
                    return float(levels[j] * (levels[j+1] / levels[j]) ** f)
                return float(levels[j+1])
        if float(annual_exc[0]) < target:
            return float(levels[0])
        return float(levels[-1])

    psha_stub = _make_module("psha_engine", hazard_to_level=hazard_to_level)
    sys.modules["psha_engine"] = psha_stub

_stub_oq_if_missing()
_stub_psha_engine_if_missing()

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser(description="ESRM20 risk pipeline validator")
parser.add_argument("--live",    action="store_true")
parser.add_argument("--timeout", type=float, default=180.0)
parser.add_argument("--csv",     default=None)
_ARGS = parser.parse_args()

# ── Reporter ──────────────────────────────────────────────────────────────────

_G = "\033[32m"; _R = "\033[31m"; _Y = "\033[33m"; _B = "\033[34m"; _X = "\033[0m"
_results: list[bool] = []
_failures: list[str] = []
_skipped: int = 0

def chk(label, got, expected, *, tol=1e-6, tag="?"):
    ok = abs(float(got) - float(expected)) <= tol
    _results.append(ok)
    if not ok:
        _failures.append(f"[{tag}] {label} got={float(got):.6g} exp={float(expected):.6g}")
    print(f"  {_G+'✓'+_X if ok else _R+'✗'+_X}  {label}")
    return ok

def chk_true(label, cond, tag="?"):
    ok = bool(cond)
    _results.append(ok)
    if not ok:
        _failures.append(f"[{tag}] {label}")
    print(f"  {_G+'✓'+_X if ok else _R+'✗'+_X}  {label}")
    return ok

def chk_range(label, val, lo, hi, tag="?"):
    ok = lo <= float(val) <= hi
    _results.append(ok)
    msg = f"{float(val):.4g} in [{lo:.4g}, {hi:.4g}]"
    if not ok:
        _failures.append(f"[{tag}] {label} {msg}")
    print(f"  {_G+'✓'+_X if ok else _R+'✗'+_X}  {label}  ({msg})")
    return ok

def skip(label, reason):
    global _skipped
    _skipped += 1
    print(f"  {_Y}○{_X}  SKIP  {label}  [{reason}]")

def section(t, part=None):
    tag = f" [{part}]" if part else ""
    print(f"\n{'─'*68}\n  {t}{tag}\n{'─'*68}")

def banner(t):
    print(f"\n\n  {'─'*2}  {t}\n")

# ── CSV reference loader ──────────────────────────────────────────────────────

# Search: CLI arg → script dir → parent dir → Space repo location → cwd
_CSV_PATHS = [
    _ARGS.csv,
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "European_Risk_Admin1.csv"),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "European_Risk_Admin1.csv"),
    "European_Risk_Admin1.csv",
    "Sample Data/European_Risk_Admin1.csv",
    os.path.expanduser("~/European_Risk_Admin1.csv"),
]

def _load_csv():
    for path in _CSV_PATHS:
        if path and os.path.isfile(path):
            data = {}
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    country = row.get("Name (Country)", "").strip()
                    admin1  = row.get("Region (Admin 1)", "").strip()
                    try:
                        data[(country, admin1)] = {
                            "aal_total_M_eur"  : float(row.get("AAL Total (economic, M EUR)", 0) or 0),
                            "aalr_commercial"  : float(row.get("AALR Commerical (economic, per mille)")
                                                       or row.get("AALR Commercial (economic, per mille)", 0) or 0),
                            "aalr_industrial"  : float(row.get("AALR Industrial (economic, per mille)", 0) or 0),
                            "aalr_residential" : float(row.get("AALR Residential (economic, per mille)", 0) or 0),
                            "aalr_total"       : float(row.get("AALR Total (economic, per mille)", 0) or 0),
                        }
                    except (ValueError, TypeError):
                        continue
            return data, path
    return None, None

_REF, _REF_PATH = _load_csv()

# ── Reference cities ──────────────────────────────────────────────────────────

_CITIES = [
    ("Romania",     "Bucharest",  "Bucharest",      44.43, 26.10, 4.243159, "very_high"),
    ("Romania",     "Vrancea",    "Focsani",         45.70, 27.18, 3.237248, "very_high"),
    ("Turkey",      "Istanbul",   "Istanbul",        41.01, 28.95, 2.925723, "very_high"),
    ("Albania",     "Tirane",     "Tirana",          41.33, 19.83, 1.661772, "high"),
    ("Italy",       "Calabria",   "ReggioCalabria",  38.11, 15.65, 1.739600, "high"),
    ("Greece",
     "Peloponnese, Western Greece and the Ionian Islands",
     "Patras",      38.25, 21.74, 1.883593, "high"),
    ("Greece",      "Attica",     "Athens",          37.98, 23.73, 0.881424, "moderate"),
    ("Portugal",    "Faro",       "Faro",            37.02, -7.93, 0.307162, "moderate"),
    ("Switzerland", "Basel-Stadt","Basel",           47.56,  7.59, 0.288442, "low"),
    ("Portugal",    "Lisboa",     "Lisbon",          38.72, -9.14, 0.185936, "low"),
    ("Germany",     "Berlin",     "Berlin",          52.52, 13.41, 1.10e-05, "very_low"),
]

# ── Tirana reference ──────────────────────────────────────────────────────────

_TIRANA_REF = {
    "AAL_loss_ratio"   : 0.003164397458,
    "aalr_permille"    : 3.164397458,
    "vulnerability_src": "fragility-based (fallback)",
    "imt_used"         : "SA(0.5)",
    "rp_475_sa"        : 0.4986,
    "rp_475_elr"       : 0.381726,
    "rp_975_sa"        : 0.70593,
    "rp_975_elr"       : 0.561717,
    "rp_2475_sa"       : 1.02368,
    "rp_2475_elr"      : 0.742369,
    "P_exc_slight_475" : 0.997805,
    "P_exc_mod_475"    : 0.895293,
    "P_exc_ext_475"    : 0.498138,
    "P_exc_comp_475"   : 0.181782,
    "P_no_dmg_475"     : 0.002195,
    "esrm20_aalr_res"  : 1.661772,
    "esrm20_aalr_total": 1.616401,
}

# ── Import under test ─────────────────────────────────────────────────────────

import vulnerability as _vm
from vulnerability import (compute_risk_from_hazard, compute_damage_probs,
                            compute_fragility_curve, resolve_exposure_taxonomy,
                            get_fragility, FALLBACK_FRAGILITY)
from domain_layer import domain

# ── Synthetic hazard fixtures ─────────────────────────────────────────────────

_k   = 3.0
_k0  = {
    "very_low" : (0.02 ** _k) / 475.0,
    "low"      : (0.05 ** _k) / 475.0,
    "moderate" : (0.20 ** _k) / 475.0,
    "high"     : (0.60 ** _k) / 475.0,
}

def _make_hcurves(seismicity="moderate", periods=None):
    levels = np.logspace(np.log10(1e-4), np.log10(4.0), 100)
    k0 = _k0[seismicity]
    hc = {"PGA": [float(k0 * sa ** (-1 *_k)) for sa in levels]}
    if periods is None:
        try:
            from config import SA_PERIODS as _SA_PERIODS_ALL
            periods = _SA_PERIODS_ALL
        except ImportError:
            periods = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
                       0.50, 0.60, 0.75, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00)
    for T in periods:
        T = float(T)
        scale = min(1.0, 0.5 / T)
        hc[f"SA({T})"] = [float(k0 * (scale ** (-1 * _k)) * sa ** (-1 * _k)) for sa in levels]
    return hc

_hc = {s: _make_hcurves(s) for s in ("very_low", "low", "moderate", "high")}

# ── Vulnerability fixtures ────────────────────────────────────────────────────

_N    = 50
_IMLS = list(np.logspace(np.log10(0.05), np.log10(5.0), _N))
_LRS_S = [min(1.0, max(0.0, (i / (_N-1)) ** 2.5 * 0.94)) for i in range(_N)]
_LRS_L = [0.0 if i < _N//2 else (i - _N//2) / _N * 0.002  for i in range(_N)]

_TAB_STRUCT = {"imt": "SA(0.5)", "imls": _IMLS, "meanLRs": _LRS_S, "covLRs": [0.0]*_N}
_TAB_LOL    = {"imt": "SA(0.5)", "imls": _IMLS, "meanLRs": _LRS_L, "covLRs": [0.0]*_N}

_FRAG_RC4 = {
    "slight"   : (0.12, 0.50),
    "moderate" : (0.25, 0.55),
    "extensive": (0.50, 0.60),
    "complete" : (0.90, 0.65),
}

# Helper: patch _try_fetch_vulnerability_tabulated with a dict keyed by loss_type
def _patch_tab(lt_map):
    def _m(taxonomy, loss_type="structural"):
        return lt_map.get(loss_type)
    return _m

# Helper: patch get_fragility to return a fixed (imt, params) pair
def _patch_frag(imt, params):
    return lambda tax, imt_hint=None: (imt, params)

# ── Dense oracle for AAL accuracy ─────────────────────────────────────────────

def _oracle_aal(imls_v, lrs_v, k0, k=3.0, n=20_000):
    sa   = np.logspace(np.log10(max(imls_v[0], 1e-5)),
                       np.log10(min(imls_v[-1], 4.0)), n)
    lrs  = np.interp(np.log(sa), np.log(np.array(imls_v)), np.array(lrs_v),
                     left=0.0, right=float(lrs_v[-1]))
    rates = k0 * sa ** (-k)
    aal = 0.0
    for j in range(n - 1):
        aal += abs(rates[j] - rates[j+1]) * 0.5 * (lrs[j] + lrs[j+1])
    return aal

# ═══════════════════════════════════════════════════════════════════════════════
#  V1 — CSV reference data loading & structure
# ═══════════════════════════════════════════════════════════════════════════════

banner("V1 — CSV Reference Data Loading & Structure")
print(f"  CSV path : {_REF_PATH or 'NOT FOUND'}")

if _REF is not None:
    print(f"  Records  : {len(_REF)}")
    chk_true("V1-a  CSV loaded successfully",       _REF is not None,    tag="V1-a")
    chk_true("V1-b  > 700 Admin-1 records present", len(_REF) > 700,     tag="V1-b")

    for country, admin1, city, *_ in _CITIES:
        found = (country, admin1) in _REF
        chk_true(f"V1-c  CSV has ({country}, {admin1!r})", found, tag="V1-c")

    tir = _REF.get(("Albania", "Tirane"), {})
    chk("V1-d  Tirane residential AALR matches embedded ref",
        tir.get("aalr_residential", -1), _TIRANA_REF["esrm20_aalr_res"],  tol=1e-5, tag="V1-d")
    chk("V1-e  Tirane total AALR matches embedded ref",
        tir.get("aalr_total", -1),       _TIRANA_REF["esrm20_aalr_total"], tol=1e-5, tag="V1-e")

    pairs_must_exceed = [
        ("Romania",  "Bucharest",  "Portugal", "Lisboa"),
        ("Turkey",   "Istanbul",   "Germany",  "Berlin"),
        ("Albania",  "Tirane",     "Greece",   "Attica"),
        ("Greece",   "Attica",     "Germany",  "Berlin"),
        ("Italy",    "Calabria",   "Switzerland", "Basel-Stadt"),
    ]
    for c1, a1, c2, a2 in pairs_must_exceed:
        r1 = _REF.get((c1, a1), {}).get("aalr_residential", 0.0)
        r2 = _REF.get((c2, a2), {}).get("aalr_residential", 0.0)
        chk_true(f"V1-f  ESRM20 rank: {a1}({r1:.3f}‰) > {a2}({r2:.3f}‰)", r1 > r2, tag="V1-f")
else:
    skip("V1  CSV not found — skipping all CSV-dependent tests",
         f"searched: {[p for p in _CSV_PATHS if p]}")

# ═══════════════════════════════════════════════════════════════════════════════
#  V2 — Tirana pin test
#  Uses fragility-based fallback (tabulated mocked to None).
#  No GitLab calls → no "All refs failed" warning.
# ═══════════════════════════════════════════════════════════════════════════════

banner("V2 — Tirana Pin Test (offline; fragility-based fallback path)")
print("  Validates: fragility params, RP losses, damage probabilities")
print("  Source:    precomputed reference from ESRM20 fast-mode run")

_TIRANA_TAX = "CR-LFINF-DUM_H4"

with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated", return_value=None), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping",             return_value={}), \
     mock.patch.object(_vm, "get_fragility", side_effect=_patch_frag("SA(0.5)", _FRAG_RC4)):

    _r2 = compute_risk_from_hazard(
        _hc["moderate"], _TIRANA_TAX,
        replacement_cost=61217.32,
        return_periods=[50, 100, 200, 475, 975, 2475],
        loss_type="structural",
    )

chk_true("V2-a  vulnerability_source == 'fragility-based (fallback)'",
         _r2["vulnerability_source"] == "fragility-based (fallback)", tag="V2-a")
chk_true("V2-b  imt_used == 'SA(0.5)'",
         _r2["imt_used"] == "SA(0.5)", tag="V2-b")
chk_true("V2-c  AAL_ratio in (0, 0.05)",
         0.0 < _r2["AAL_ratio"] < 0.05, tag="V2-c")
chk_true("V2-d  AAL_currency is positive",
         (_r2.get("AAL_currency") or 0) > 0, tag="V2-d")

pin_aalr = _r2["AAL_ratio"] * 1000
chk_range("V2-e  Synthetic-moderate AALR (‰) in [1, 8]", pin_aalr, 1.0, 8.0, tag="V2-e")
print(f"       Synthetic AALR = {pin_aalr:.4f} ‰   "
      f"(ESRM20 Tirane residential ref = {_TIRANA_REF['esrm20_aalr_res']:.4f} ‰)")

rpl = _r2["return_period_losses"]
chk_true("V2-f  All 6 standard return periods present",
         all(rp in rpl for rp in [50, 100, 200, 475, 975, 2475]), tag="V2-f")

_elrs = [rpl[rp]["expected_loss_ratio"] for rp in [50, 100, 200, 475, 975, 2475]]
chk_true("V2-g  RP loss ratios non-decreasing (50→2475yr)",
         all(_elrs[i] <= _elrs[i+1] for i in range(len(_elrs)-1)), tag="V2-g")
print("       ELR: " + "  ".join(f"{rp}yr={lr:.4f}" for rp, lr in zip([50,100,200,475,975,2475], _elrs)))

_sas = [rpl[rp]["sa_level_g"] for rp in [50, 100, 200, 475, 975, 2475]]
chk_true("V2-h  Sa(g) non-decreasing with return period",
         all(_sas[i] <= _sas[i+1] for i in range(len(_sas)-1)), tag="V2-h")
chk_true("V2-i  Sa @ 475yr > Sa @ 50yr",
         rpl[475]["sa_level_g"] > rpl[50]["sa_level_g"], tag="V2-i")

_sa_475 = rpl[475]["sa_level_g"]
with mock.patch.object(_vm, "get_fragility", side_effect=_patch_frag("SA(0.5)", _FRAG_RC4)):
    _dmg475 = compute_damage_probs(_sa_475, _TIRANA_TAX)

for _ds_lo, _ds_hi in [("complete","extensive"), ("extensive","moderate"), ("moderate","slight")]:
    chk_true(f"V2-j  P(>={_ds_hi}) > P(>={_ds_lo})",
             _dmg475["P_exceed"][_ds_hi] > _dmg475["P_exceed"][_ds_lo], tag="V2-j")

_sum_pis = sum(_dmg475["P_in_state"].values())
chk("V2-k  Sum(P_in_state) == 1.0 at 475yr", _sum_pis, 1.0, tol=1e-5, tag="V2-k")

with mock.patch.object(_vm, "get_fragility", side_effect=_patch_frag("SA(0.5)", _FRAG_RC4)):
    _dmg_tirana_sa = compute_damage_probs(_TIRANA_REF["rp_475_sa"], _TIRANA_TAX)

chk_true(
    f"V2-l  P(≥moderate) > 0.5 at Tirana Sa@475yr "
    f"({_TIRANA_REF['rp_475_sa']:.4f}g)  [got {_dmg_tirana_sa['P_exceed']['moderate']:.4f}]",
    _dmg_tirana_sa["P_exceed"]["moderate"] > 0.5, tag="V2-l")

chk("V2-m  P(≥slight) at Tirana Sa@475yr matches reference (±0.02)",
    _dmg_tirana_sa["P_exceed"]["slight"],   _TIRANA_REF["P_exc_slight_475"], tol=0.02, tag="V2-m")
chk("V2-n  P(≥complete) at Tirana Sa@475yr matches reference (±0.02)",
    _dmg_tirana_sa["P_exceed"]["complete"], _TIRANA_REF["P_exc_comp_475"],   tol=0.02, tag="V2-n")

# ═══════════════════════════════════════════════════════════════════════════════
#  V3 — Synthetic hazard × vulnerability mechanics
#
#  KEY FIX:
#  V3-d and V3-e previously caused "All refs failed proj 188 / capCurves_TEST_PGA.csv"
#  because _try_fetch_vulnerability_tabulated was NOT patched → it fell through to
#  get_fragility → _try_fetch_capacity_curve("TEST_PGA") → GitLab 404.
#
#  Now V3-d/e use mock.patch.object just like V3-a/b, returning the desired
#  tabulated dict directly. "TEST_PGA" / "TEST_SA03" are arbitrary dummy names
#  used only to test the IMT-routing logic; they don't exist in GitLab and
#  must never reach the network.
# ═══════════════════════════════════════════════════════════════════════════════

banner("V3 — Synthetic Hazard × Vulnerability Mechanics")

# V3-a/b: tabulated path for structural + occupants
with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       side_effect=_patch_tab({"structural": _TAB_STRUCT, "occupants": _TAB_LOL})), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r3s = compute_risk_from_hazard(_hc["moderate"], "CR-LDUAL-DUH_H1",
                                    return_periods=[475], loss_type="structural")
    _r3l = compute_risk_from_hazard(_hc["moderate"], "CR-LDUAL-DUH_H1",
                                    return_periods=[475], loss_type="occupants")

chk_true("V3-a  structural → source uses tabulated ESRM20 data",
         _r3s["vulnerability_source"].startswith("tabulated ESRM20"), tag="V3-a")
chk_true("V3-b  occupants  → source uses tabulated ESRM20 data",
         _r3l["vulnerability_source"].startswith("tabulated ESRM20"), tag="V3-b")

_ratio_s_l = _r3s["AAL_ratio"] / max(_r3l["AAL_ratio"], 1e-20)
chk_true(f"V3-c  structural/LoL AAL ratio ≥ 10×  (got {_ratio_s_l:.1f}×)",
         _ratio_s_l >= 10.0, tag="V3-c")
print(f"       struct AAL={_r3s['AAL_ratio']:.4e}  LoL AAL={_r3l['AAL_ratio']:.4e}  ratio={_ratio_s_l:.1f}×")

# V3-d: PGA IMT routing  ← FIX: tabulated mock returns dict directly; no GitLab call
_tab_pga = {"imt": "PGA", "imls": _IMLS, "meanLRs": _LRS_S, "covLRs": [0.0]*_N}
with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       return_value=_tab_pga), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r3pga = compute_risk_from_hazard(_hc["moderate"], "TEST_PGA", return_periods=[475])
chk_true("V3-d  PGA-IMT vulnerability → imt_used == 'PGA'",
         _r3pga["imt_used"] == "PGA", tag="V3-d")

# V3-e: SA(0.3) IMT routing  ← same fix
_tab_sa3 = {"imt": "SA(0.3)", "imls": _IMLS, "meanLRs": _LRS_S, "covLRs": [0.0]*_N}
with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       return_value=_tab_sa3), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r3sa3 = compute_risk_from_hazard(_hc["moderate"], "TEST_SA03", return_periods=[475])
chk_true("V3-e  SA(0.3)-IMT vulnerability → imt_used == 'SA(0.3)'",
         _r3sa3["imt_used"] == "SA(0.3)", tag="V3-e")

# V3-f: fallback path (tabulated returns None → fragility path)
with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated", return_value=None), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping",             return_value={}), \
     mock.patch.object(_vm, "get_fragility",
                       side_effect=_patch_frag("SA(0.3)", _FRAG_RC4)):
    _r3fb = compute_risk_from_hazard(_hc["moderate"], "CR-LFINF-DUL_H2",
                                     return_periods=[475])
chk_true("V3-f  fallback path → source == 'fragility-based (fallback)'",
         _r3fb["vulnerability_source"] == "fragility-based (fallback)", tag="V3-f")
chk_true("V3-g  fallback AAL in (0, 1)", 0.0 < _r3fb["AAL_ratio"] < 1.0, tag="V3-g")

# ═══════════════════════════════════════════════════════════════════════════════
#  V4 — AAL integration accuracy vs dense oracle
# ═══════════════════════════════════════════════════════════════════════════════

banner("V4 — AAL Integration Accuracy vs Dense Oracle")
print("  Tests numerical integration quality: Δλ × L convolution")

for _seism in ("low", "moderate", "high"):
    with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                           side_effect=_patch_tab({"structural": _TAB_STRUCT})), \
         mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
        _aal_comp = compute_risk_from_hazard(
            _hc[_seism], "CR-LDUAL-DUH_H1", loss_type="structural"
        )["AAL_ratio"]

    _oracle  = _oracle_aal(_IMLS, _LRS_S, _k0[_seism])
    _err_pct = abs(_aal_comp - _oracle) / max(_oracle, 1e-20) * 100
    chk_true(
        f"V4-{_seism}  within 2% of oracle "
        f"(computed={_aal_comp:.4e}  oracle={_oracle:.4e}  err={_err_pct:.2f}%)",
        _err_pct < 2.0, tag=f"V4-{_seism}")

with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       side_effect=_patch_tab({"structural": _TAB_STRUCT})), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r4z = compute_risk_from_hazard({"SA(0.5)": [0.0] * 100}, "CR-LDUAL-DUH_H1")

chk("V4-zero  Zero-hazard → AAL == 0.0", _r4z["AAL_ratio"], 0.0, tol=1e-12, tag="V4-zero")

# ═══════════════════════════════════════════════════════════════════════════════
#  V5 — Return-period loss physics
# ═══════════════════════════════════════════════════════════════════════════════

banner("V5 — Return-Period Loss Physics")

with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       side_effect=_patch_tab({"structural": _TAB_STRUCT})), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r5 = compute_risk_from_hazard(
        _hc["moderate"], "CR-LDUAL-DUH_H1",
        replacement_cost=1_000_000.0,
        return_periods=[50, 100, 200, 475, 975, 2475],
    )

_rp5  = _r5["return_period_losses"]
_rps5 = [50, 100, 200, 475, 975, 2475]
_lrs5 = [_rp5[rp]["expected_loss_ratio"] for rp in _rps5]
_sas5 = [_rp5[rp]["sa_level_g"]          for rp in _rps5]

chk_true("V5-a  loss ratios non-decreasing over all 6 RPs",
         all(_lrs5[i] <= _lrs5[i+1] for i in range(len(_lrs5)-1)), tag="V5-a")
chk_true("V5-b  all loss ratios in [0, 1]",
         all(0.0 <= lr <= 1.0 for lr in _lrs5), tag="V5-b")
chk_true("V5-c  Sa(g) non-decreasing over all 6 RPs",
         all(_sas5[i] <= _sas5[i+1] for i in range(len(_sas5)-1)), tag="V5-c")
chk_true("V5-d  2475yr ELR > 475yr ELR",
         _rp5[2475]["expected_loss_ratio"] > _rp5[475]["expected_loss_ratio"], tag="V5-d")
chk_true("V5-e  50yr ELR < 0.50",
         _rp5[50]["expected_loss_ratio"] < 0.50, tag="V5-e")
chk("V5-f  expected_loss @ 475yr == round(ELR × cost, 2)",
    _rp5[475]["expected_loss"],
    round(_rp5[475]["expected_loss_ratio"] * 1_000_000.0, 2), tol=0.01, tag="V5-f")
chk("V5-g  AAL_currency == round(AAL_ratio × cost, 2)",
    _r5["AAL_currency"],
    round(_r5["AAL_ratio"] * 1_000_000.0, 2), tol=0.01, tag="V5-g")

# ═══════════════════════════════════════════════════════════════════════════════
#  V6 — AAL hazard sensitivity
# ═══════════════════════════════════════════════════════════════════════════════

banner("V6 — AAL Hazard Sensitivity")
print("  AAL must increase monotonically with site seismicity")

_aals_v6 = {}
for _s in ("very_low", "low", "moderate", "high"):
    with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                           side_effect=_patch_tab({"structural": _TAB_STRUCT})), \
         mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
        _aals_v6[_s] = compute_risk_from_hazard(
            _hc[_s], "CR-LDUAL-DUH_H1", loss_type="structural"
        )["AAL_ratio"]

print("  AAL by seismicity: " + "  ".join(f"{s}={v:.4e}" for s, v in _aals_v6.items()))

chk_true("V6-a  AAL(very_low) < AAL(low)",      _aals_v6["very_low"] < _aals_v6["low"],      tag="V6-a")
chk_true("V6-b  AAL(low)      < AAL(moderate)", _aals_v6["low"]      < _aals_v6["moderate"], tag="V6-b")
chk_true("V6-c  AAL(moderate) < AAL(high)",     _aals_v6["moderate"] < _aals_v6["high"],     tag="V6-c")

_ratio_vh = _aals_v6["high"] / max(_aals_v6["very_low"], 1e-20)
chk_true(f"V6-d  high/very_low AAL ratio ≥ 100×  (got {_ratio_vh:.0f}×)",
         _ratio_vh >= 100.0, tag="V6-d")

# ═══════════════════════════════════════════════════════════════════════════════
#  V7 — Building-type vulnerability ordering
#
#  KEY FIX:
#  All four test taxonomies (MUR-CL99-LWAL-DNO_H2, MCF-LWAL-DUL_H2,
#  CR-LFINF-CDL-0_H2, CR-LDUAL-DUH_H8) previously caused "tabulated not found"
#  because _try_fetch_vulnerability_tabulated was NOT mocked → real GitLab call
#  failed.  Now we mock to None so the fragility-based fallback path is used
#  intentionally (that path is valid and exercised by V7's physical law test).
#  The FALLBACK_FRAGILITY table in vulnerability.py contains entries for all
#  four types, so get_fragility succeeds without any network access.
# ═══════════════════════════════════════════════════════════════════════════════

banner("V7 — Building-Type Vulnerability Ordering (same hazard, moderate seismicity)")
print("  Physical law: masonry_unreinf > masonry_confined ≈ RC_low_rise > RC_high_rise")
print("  (higher vulnerability → higher AAL at same site)")
print()
print("  NOTE: fixtures include ALL SA_PERIODS so no period-lookup fallback fires.")
print("  In production the kernel always computes imts=['PGA','SA'] = all 15 periods.")

_EXPECTED_ORDER = [
    "MUR-CL99-LWAL-DNO_H2",  # unreinforced masonry — most fragile
    "MCF-LWAL-DUL_H2",       # confined masonry
    "CR-LFINF-CDL-0_H2",     # RC low-rise, low code
    "CR-LDUAL-DUH_H8",       # RC dual high-rise — least fragile
]

_all_levels = np.logspace(np.log10(1e-4), np.log10(4.0), 100)
_k0_mod     = _k0["moderate"]
_hc_full    = {"PGA": [float(_k0_mod * sa ** (-_k)) for sa in _all_levels]}
try:
    from config import SA_PERIODS as _SA_PERIODS_ALL
    for _T in _SA_PERIODS_ALL:
        _scale = min(1.0, 0.5 / _T)
        _hc_full[f"SA({_T})"] = [float(_k0_mod * (_scale ** _k) * sa ** (-_k)) for sa in _all_levels]
except ImportError:
    _hc_full = _hc["moderate"]

_aals_v7 = {}
for _tax in _EXPECTED_ORDER:
    # Mock tabulated to None → fragility fallback path (uses FALLBACK_FRAGILITY table)
    with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated", return_value=None), \
         mock.patch.object(_vm, "_fetch_taxonomy_mapping",             return_value={}):
        _aals_v7[_tax] = compute_risk_from_hazard(
            _hc_full, _tax, loss_type="structural"
        )["AAL_ratio"]

print("  AAL by building type:")
for _tax in _EXPECTED_ORDER:
    print(f"    {_tax:<34s}  {_aals_v7[_tax]:.4e}")

chk_true("V7-a  AAL(masonry_unreinf) > AAL(RC_high_rise_ductile)",
         _aals_v7["MUR-CL99-LWAL-DNO_H2"] > _aals_v7["CR-LDUAL-DUH_H8"],   tag="V7-a")
chk_true("V7-b  AAL(masonry_unreinf) > AAL(RC_low_rise)",
         _aals_v7["MUR-CL99-LWAL-DNO_H2"] > _aals_v7["CR-LFINF-CDL-0_H2"], tag="V7-b")
chk_true("V7-c  AAL(masonry_confined) > AAL(RC_high_rise_ductile)",
         _aals_v7["MCF-LWAL-DUL_H2"]      > _aals_v7["CR-LDUAL-DUH_H8"],   tag="V7-c")

# ═══════════════════════════════════════════════════════════════════════════════
#  V8 — Damage probability physics
# ═══════════════════════════════════════════════════════════════════════════════

banner("V8 — Damage Probability Physics")
print("  Checks normalisation, complement, monotonicity at key IML levels")

_sa_levels_test = [0.05, 0.10, 0.20, 0.50, 1.00, 2.00]

with mock.patch.object(_vm, "get_fragility", side_effect=_patch_frag("SA(0.5)", _FRAG_RC4)):
    for _sa in _sa_levels_test:
        _d = compute_damage_probs(_sa, _TIRANA_TAX)
        _sum = sum(_d["P_in_state"].values())
        chk(f"V8-a  sum(P_in_state) == 1.0 @ Sa={_sa:.2f}g",
            _sum, 1.0, tol=1e-5, tag=f"V8-a-{_sa}")
        _pe = _d["P_exceed"]
        chk_true(f"V8-b  P(≥slight) ≥ P(≥moderate) @ {_sa:.2f}g",
                 _pe["slight"]    >= _pe["moderate"],   tag=f"V8-b-{_sa}")
        chk_true(f"V8-c  P(≥moderate) ≥ P(≥extensive) @ {_sa:.2f}g",
                 _pe["moderate"]  >= _pe["extensive"],  tag=f"V8-c-{_sa}")
        chk_true(f"V8-d  P(≥extensive) ≥ P(≥complete) @ {_sa:.2f}g",
                 _pe["extensive"] >= _pe["complete"],   tag=f"V8-d-{_sa}")
        chk_true(f"V8-e  ELR in [0, 1] @ Sa={_sa:.2f}g",
                 0.0 <= _d["expected_loss_ratio"] <= 1.0, tag=f"V8-e-{_sa}")

_elrs_v8 = []
with mock.patch.object(_vm, "get_fragility", side_effect=_patch_frag("SA(0.5)", _FRAG_RC4)):
    for _sa in _sa_levels_test:
        _elrs_v8.append(compute_damage_probs(_sa, _TIRANA_TAX)["expected_loss_ratio"])

chk_true("V8-f  ELR monotonically non-decreasing with Sa",
         all(_elrs_v8[i] <= _elrs_v8[i+1] for i in range(len(_elrs_v8)-1)), tag="V8-f")

# ═══════════════════════════════════════════════════════════════════════════════
#  V9 — Output schema completeness & type checking
#
#  KEY FIX:
#  Original V9 didn't mock occupants → "tabulated 'occupants' not found for
#  CR-LDUAL-DUH_H1" warning. Fix: side_effect handles both loss types.
# ═══════════════════════════════════════════════════════════════════════════════

banner("V9 — Output Schema Completeness & Type Checking")

_REQUIRED_RISK_KEYS = {
    "taxonomy", "imt_used", "loss_type", "vulnerability_source",
    "weighted_functions", "AAL_ratio", "return_period_losses",
}

# side_effect that serves struct OR occupants from the fixture
def _v9_tab_side_effect(taxonomy, loss_type="structural"):
    return _TAB_LOL if loss_type == "occupants" else _TAB_STRUCT

with mock.patch.object(_vm, "_try_fetch_vulnerability_tabulated",
                       side_effect=_v9_tab_side_effect), \
     mock.patch.object(_vm, "_fetch_taxonomy_mapping", return_value={}):
    _r9s = compute_risk_from_hazard(
        _hc["moderate"], "CR-LDUAL-DUH_H1",
        replacement_cost=500_000.0,
        return_periods=[50, 100, 200, 475, 975, 2475],
        loss_type="structural",
    )
    _r9l = compute_risk_from_hazard(
        _hc["moderate"], "CR-LDUAL-DUH_H1",
        return_periods=[475],
        loss_type="occupants",
    )

for _k in sorted(_REQUIRED_RISK_KEYS):
    chk_true(f"V9-a  key '{_k}' present in risk output", _k in _r9s, tag="V9-a")

chk_true("V9-b  loss_type preserved == 'structural'",
         _r9s["loss_type"] == "structural", tag="V9-b")
chk_true("V9-c  loss_type preserved == 'occupants'",
         _r9l["loss_type"] == "occupants", tag="V9-c")
chk_true("V9-d  weighted_functions is non-empty list",
         isinstance(_r9s["weighted_functions"], list) and len(_r9s["weighted_functions"]) >= 1,
         tag="V9-d")
chk_true("V9-e  weighted_functions entries are (str, float) 2-tuples",
         all(isinstance(v, str) and isinstance(w, float) for v, w in _r9s["weighted_functions"]),
         tag="V9-e")
chk_true("V9-f  AAL_ratio is a float",
         isinstance(_r9s["AAL_ratio"], float), tag="V9-f")
chk_true("V9-g  AAL_currency is a float when replacement_cost supplied",
         isinstance(_r9s.get("AAL_currency"), float), tag="V9-g")

_rpl9 = _r9s["return_period_losses"]
for _rp in [50, 100, 200, 475, 975, 2475]:
    chk_true(f"V9-h  RP {_rp}yr entry present",               _rp in _rpl9,                    tag="V9-h")
    if _rp in _rpl9:
        chk_true(f"V9-i  RP {_rp}yr has 'sa_level_g'",        "sa_level_g"          in _rpl9[_rp], tag="V9-i")
        chk_true(f"V9-j  RP {_rp}yr has 'expected_loss_ratio'","expected_loss_ratio" in _rpl9[_rp], tag="V9-j")
        chk_true(f"V9-k  RP {_rp}yr has 'expected_loss'",      "expected_loss"       in _rpl9[_rp], tag="V9-k")

chk_true("V9-l  imt_used is a non-empty string",
         isinstance(_r9s.get("imt_used"), str) and len(_r9s["imt_used"]) > 0, tag="V9-l")

# ═══════════════════════════════════════════════════════════════════════════════
#  LIVE TESTS  (--live flag required)
# ═══════════════════════════════════════════════════════════════════════════════

if not _ARGS.live:
    banner("LIVE TESTS — Skipped (re-run with --live to execute)")
    for _li in ["L1 Multi-city AALR rank ordering vs ESRM20 reference",
                "L2 AALR magnitude bounds (within 5× of residential reference)",
                "L3 Damage state physics at each city",
                "L4 Cross-building-type AAL ordering (high-seismicity city)",
                "L5 Exposure auto-cost sanity per country",
                "L6 Retrofit: retrofitted building gives lower AAL",
                "L7 LoL AAL << structural AAL for RC mid-rise"]:
        print(f"  {_Y}○{_X}  {_li}")
    _skipped += 7
else:
    _live_results: dict = {}

    def _run_city(city_entry, building_type="RC_mid_rise"):
        country, admin1, name, lat, lon, ref_aalr, seism = city_entry
        key = f"{name}|{building_type}"
        if key in _live_results:
            return _live_results[key]
        print(f"  {_B}→{_X} Running {name} ({building_type}) …", flush=True)
        t0 = time.time()
        try:
            r = domain.estimate_loss({
                "city": name, "latitude": lat, "longitude": lon,
                "building_type": building_type, "mode": "fast",
            })
            print(f"    done in {time.time()-t0:.1f}s")
            _live_results[key] = r
            return r
        except Exception as exc:
            print(f"    {_R}ERROR: {exc}{_X}")
            _live_results[key] = {"success": False, "error": str(exc)}
            return _live_results[key]

    banner("L1 — Multi-City AALR Rank Ordering vs ESRM20 Reference")
    _city_aals: dict[str, float] = {}
    for _entry in _CITIES:
        _res = _run_city(_entry)
        _city_aals[_entry[2]] = _res["AAL_loss_ratio"] * 1000 if _res.get("success") else None

    print(f"\n  {'City':<18s} {'Computed (‰)':>14s} {'ESRM20 ref (‰)':>16s} {'Ratio':>8s} {'Seismicity':<12s}")
    print("  " + "─" * 74)
    for _entry in _CITIES:
        _name = _entry[2]; _ref = _entry[5]; _comp = _city_aals.get(_name)
        if _comp is not None:
            _rs = f"{_comp/_ref:.2f}×" if _ref > 0 else "N/A"
            print(f"  {_name:<18s} {_comp:>14.4f} {_ref:>16.4f} {_rs:>8s} {_entry[6]:<12s}")
        else:
            print(f"  {_name:<18s} {'FAILED':>14s} {_ref:>16.4f} {'---':>8s} {_entry[6]:<12s}")

    _rank_pairs = [
        ("Bucharest","Athens"), ("Bucharest","Berlin"), ("Focsani","Basel"),
        ("Istanbul","Lisbon"),  ("Tirana","Berlin"),    ("Patras","Lisbon"),
        ("Athens","Berlin"),    ("Faro","Berlin"),      ("ReggioCalabria","Berlin"),
    ]
    for _hi, _lo in _rank_pairs:
        _v_hi = _city_aals.get(_hi); _v_lo = _city_aals.get(_lo)
        if _v_hi is None or _v_lo is None:
            skip(f"L1 rank {_hi} > {_lo}", "city computation failed")
        else:
            chk_true(f"L1  rank ordering: {_hi}({_v_hi:.3f}‰) > {_lo}({_v_lo:.3f}‰)",
                        _v_hi > _v_lo, tag="L1")

    banner("L2 — AALR Magnitude Bounds vs ESRM20 Residential Reference")
    _BAND_LO = 0.15; _BAND_HI = 6.0
    for _entry in _CITIES:
        _name = _entry[2]; _ref = _entry[5]; _comp = _city_aals.get(_name)
        if _comp is None:
            skip(f"L2 {_name}", "computation failed"); continue
        if _entry[6] == "very_low":
            chk_range(f"L2 {_name} AALR(‰) < 0.10", _comp, 0.0, 0.10, tag="L2")
        else:
            chk_range(f"L2 {_name} AALR(‰)={_comp:.4f} ref={_ref:.4f}",
                        _comp, _BAND_LO*_ref, _BAND_HI*_ref, tag="L2")

    banner("L3 — Damage State Physics at Each City")
    for _entry in _CITIES:
        _name = _entry[2]
        _res  = _live_results.get(f"{_name}|RC_mid_rise")
        if not (_res and _res.get("success")):
            skip(f"L3 {_name}", "computation failed"); continue
        _dmg = _res.get("damage_at_design_return_period", {})
        _pe  = _dmg.get("P_exceed", {})
        _pis = _dmg.get("P_in_state", {})
        _elr = _dmg.get("expected_loss_ratio", -1)
        if not _pe:
            skip(f"L3 {_name} P_exceed", "missing from output"); continue
        chk_true(f"L3 {_name} P(≥slight) ≥ P(≥moderate)",
                    _pe.get("slight",0) >= _pe.get("moderate",0), tag="L3")
        chk_true(f"L3 {_name} P(≥moderate) ≥ P(≥extensive)",
                    _pe.get("moderate",0) >= _pe.get("extensive",0), tag="L3")
        chk_true(f"L3 {_name} P(≥extensive) ≥ P(≥complete)",
                    _pe.get("extensive",0) >= _pe.get("complete",0), tag="L3")
        chk(f"L3 {_name} sum(P_in_state) == 1.0", sum(_pis.values()), 1.0, tol=1e-4, tag="L3")
        chk_range(f"L3 {_name} ELR @ 475yr in [0, 1]", _elr, 0.0, 1.0, tag="L3")
        if _entry[6] in ("high","very_high"):
            chk_true(f"L3 {_name} P(≥moderate) > 0.3 at 475yr",
                        _pe.get("moderate",0) > 0.3, tag="L3")

    banner("L4 — Cross-Building-Type AAL Ordering (Bucharest)")
    _TYPES_L4 = ["masonry_unreinf", "RC_mid_rise", "RC_high_rise"]
    _aals_l4  = {}
    for _bt in _TYPES_L4:
        _r = _run_city(_CITIES[0], building_type=_bt)
        _aals_l4[_bt] = _r["AAL_loss_ratio"] if _r.get("success") else None
    for _bt in _TYPES_L4:
        v = _aals_l4[_bt]
        print(f"  {_bt:<20s}  {(v*1000):.4f} ‰" if v is not None else f"  {_bt:<20s}  FAILED")
    if all(_aals_l4[t] is not None for t in _TYPES_L4):
        chk_true("L4-a  masonry_unreinf AAL > RC_mid_rise AAL",
                    _aals_l4["masonry_unreinf"] > _aals_l4["RC_mid_rise"], tag="L4-a")
        chk_true("L4-b  RC_mid_rise AAL > RC_high_rise AAL",
                    _aals_l4["RC_mid_rise"] > _aals_l4["RC_high_rise"], tag="L4-b")
        _urm_rc = _aals_l4["masonry_unreinf"] / max(_aals_l4["RC_high_rise"], 1e-20)
        chk_true(f"L4-c  masonry/RC_high ratio ≥ 2× (got {_urm_rc:.2f}×)",
                    _urm_rc >= 2.0, tag="L4-c")
    else:
        skip("L4 AAL ordering", "one or more types failed")

    banner("L5 — Exposure Auto-Cost Sanity per Country")
    _COST_RANGES = {
        "Albania":("10_000",500_000), "Romania":(20_000,1_000_000),
        "Turkey":(15_000,2_000_000), "Italy":(50_000,5_000_000),
        "Greece":(30_000,3_000_000), "Portugal":(40_000,4_000_000),
        "Switzerland":(100_000,10_000_000), "Germany":(100_000,10_000_000),
    }
    _reported = set()
    for _entry in _CITIES:
        _country = _entry[0]
        if _country in _reported: continue
        _res = _live_results.get(f"{_entry[2]}|RC_mid_rise")
        if not (_res and _res.get("success")):
            skip(f"L5 {_country}", "computation failed"); continue
        _cost = _res.get("replacement_cost_eur")
        if _cost is None:
            skip(f"L5 {_country}", "cost is None"); continue
        _reported.add(_country)
        _lo, _hi = _COST_RANGES.get(_country, (1_000, 100_000_000))
        chk_range(f"L5 {_country} cost in [{_lo},{_hi}] EUR", _cost, _lo, _hi, tag="L5")

    banner("L6 — Retrofit Evaluation (Tirana: URM → Confined masonry)")
    try:
        _ret = domain.evaluate_retrofit({
            "city":"Tirana","latitude":41.33,"longitude":19.83,
            "baseline_building":"masonry_unreinf",
            "retrofitted_building":"masonry_confined", "mode":"fast",
        })
        if _ret.get("success"):
            chk_true("L6-a  Retrofit gives strictly lower AAL",
                        _ret["AAL_retrofitted_ratio"] < _ret["AAL_baseline_ratio"], tag="L6-a")
            chk_range("L6-b  Reduction in [10%, 80%]",
                        _ret["AAL_reduction_pct"], 10.0, 80.0, tag="L6-b")
            chk_true("L6-c  success == True", _ret.get("success"), tag="L6-c")
        else:
            skip("L6 retrofit", f"failed: {_ret.get('error')}")
    except Exception as _e:
        skip("L6 retrofit", str(_e))

    banner("L7 — Loss-of-Life AAL vs Structural AAL (Tirana, RC_mid_rise)")
    _tir_struct = _live_results.get("Tirana|RC_mid_rise")
    if _tir_struct and _tir_struct.get("success"):
        try:
            _tir_lol = domain.estimate_loss({
                "city":"Tirana","latitude":41.33,"longitude":19.83,
                "building_type":"RC_mid_rise","mode":"fast","loss_type":"occupants",
            })
            if _tir_lol.get("success"):
                _aal_s = _tir_struct["AAL_loss_ratio"]
                _aal_l = _tir_lol["AAL_loss_ratio"]
                _sep   = _aal_s / max(_aal_l, 1e-20)
                print(f"  Structural AAL : {_aal_s:.4e}")
                print(f"  LoL AAL        : {_aal_l:.4e}")
                print(f"  Ratio          : {_sep:.0f}×")
                chk_true("L7-a  LoL AAL > 0",        _aal_l > 0.0,    tag="L7-a")
                chk_true(f"L7-b  ratio ≥ 10× (got {_sep:.0f}×)", _sep >= 10.0, tag="L7-b")
                chk_true("L7-c  LoL AAL < 0.01",     _aal_l < 0.01,   tag="L7-c")
            else:
                skip("L7 LoL", f"failed: {_tir_lol.get('error')}")
        except Exception as _e:
            skip("L7 LoL", str(_e))
    else:
        skip("L7 LoL", "Tirana structural result not available")

# ═══════════════════════════════════════════════════════════════════════════════
#  SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════

banner("SUMMARY")

n_total  = len(_results)
n_passed = sum(_results)
n_failed = n_total - n_passed

print(f"\n  Total checks : {n_total}")
print(f"  {_G}Passed{_X}       : {_G}{n_passed}{_X}")
print(f"  {(_R if n_failed else _G)}Failed{_X}       : {(_R if n_failed else _G)}{n_failed}{_X}")
if _skipped:
    print(f"  {_Y}Skipped{_X}      : {_Y}{_skipped}{_X}  (re-run with --live to execute live tests)")

bar = ("█" * n_passed + "░" * n_failed) if n_total <= 80 else f"{n_passed}/{n_total}"
print(f"\n  {bar}\n")

if _failures:
    section("FAILED CHECKS")
    for _msg in _failures:
        print(f"  {_R}✗{_X}  {_msg}")
    print()

print("  INTERPRETATION GUIDE")
print("  ")
print("  V1  CSV structure → data pipeline feeding ESRM20 benchmarks is intact")
print("  V2  Tirana pin    → fragility parsing + hazard convolution + RP solver correct")
print("  V3  Mechanics     → tabulated/fragility routing, IMT matching, LoL separation")
print("  V4  Integration   → trapezoidal AAL numerical accuracy within 2% of oracle")
print("  V5  RP physics    → loss curves monotone; monetary scaling exact")
print("  V6  Sensitivity   → AAL order of magnitude varies correctly with seismicity")
print("  V7  Vuln ordering → building-type hierarchy preserved (masonry > ductile RC)")
print("  V8  Damage probs  → P_in_state sums to 1; exceedance curves monotone")
print("  V9  Schema        → all required output keys present with correct types")
if _ARGS.live:
    print("  L1  Rank order    → city AALR ranking matches ESRM20 residential reference")
    print("  L2  Magnitude     → our AALR within 0.15×–6.0× of ESRM20 residential AALR")
    print("  L3  Damage @ city → damage probabilities satisfy physical laws per city")
    print("  L4  Building type → masonry >> RC ordering confirmed at Bucharest")
    print("  L5  Exposure cost → auto-estimated replacement cost in plausible EUR range")
    print("  L6  Retrofit      → confined masonry gives lower AAL than URM")
    print("  L7  LoL vs struct → structural and life-safety losses properly separated")
print()

sys.exit(0 if n_failed == 0 else 1)