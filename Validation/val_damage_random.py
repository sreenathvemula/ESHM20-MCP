import io
import math
import random
import re
import xml.etree.ElementTree as ET

import openpyxl

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import vulnerability as v
from config import ESRM20_VULN_PROJ, ESRM20_RISK_PROJ, VULN_REF, RISK_REF
from gitlab_cache import fetch_binary_from_project, fetch_file_from_project


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def canon_imt(imt: str) -> str:
    s = str(imt or "PGA").strip()
    if s == "PGA":
        return "PGA"
    if s.startswith("SA("):
        raw = s.replace("SA(", "").replace(")", "").replace("s", "")
        try:
            return f"SA({float(raw)})"
        except ValueError:
            return s
    return s


def taxonomy_base(tax: str) -> str:
    # Strip trailing height suffix "_Hn" if present
    return re.sub(r"_H\d+$", "", tax)


def as_float(x) -> float:
    return float(x)


def load_fragility_final():
    """
    Manual fragility oracle:
      - Reads 'Final' sheet from esrm20_fragility_various_IM_lognormal.xlsx
      - Returns {xlsx_typology_key: {'imt': str, 'params': {ds: (median, beta)}}}
    """
    data = fetch_binary_from_project(
        ESRM20_VULN_PROJ,
        v._FRAGILITY_XLSX,
        ref=VULN_REF,
        allow_local_fallback=False,
    )
    if not data:
        raise RuntimeError("Could not fetch fragility xlsx from GitLab")

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    ws = wb["Final"]
    out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        typ = row[0]
        if not typ:
            continue
        typ = str(typ).strip()
        imt = str(row[1]).strip() if row[1] else "PGA"
        try:
            med = [as_float(row[i]) for i in (2, 3, 4, 5)]
            beta = as_float(row[6])
        except Exception:
            continue
        out[typ] = {
            "imt": canon_imt(imt),
            "params": {
                "slight": (med[0], beta),
                "moderate": (med[1], beta),
                "extensive": (med[2], beta),
                "complete": (med[3], beta),
            },
        }

    wb.close()
    return out


def load_vuln_xlsx(loss_type: str):
    """
    Manual vulnerability oracle (xlsx part):
      - Reads esrm20_vulnerability_*.xlsx
      - Returns {xlsx_typology_key: {sheet_name: (imls, lrs)}}
    """
    xname = v._VULN_XLSX[loss_type]
    data = fetch_binary_from_project(
        ESRM20_VULN_PROJ,
        xname,
        ref=VULN_REF,
        allow_local_fallback=False,
    )
    if not data:
        raise RuntimeError(f"Could not fetch {xname} from GitLab")

    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    out = {}

    for sheet in ("PGA", "SA(0.3s)", "SA(0.6s)", "SA(1.0s)"):
        if sheet not in wb.sheetnames:
            continue
        ws = wb[sheet]
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        hdr = rows[0]
        imls = [as_float(r[0]) for r in rows[1:] if r[0] is not None]

        for cidx, cname in enumerate(hdr[1:], start=1):
            if not cname:
                continue
            lrs = []
            for r in rows[1:]:
                val = r[cidx] if cidx < len(r) else None
                lrs.append(as_float(val) if val is not None else 0.0)
            out.setdefault(str(cname).strip(), {})[sheet] = (imls, lrs)

    wb.close()
    return out


def load_vuln_nrml(loss_type: str):
    """
    Manual vulnerability oracle (NRML part):
      - Reads vulnerability_total-repl-cost_ESRM20_VariousIM.xml or LoL equivalent
      - Returns {function_id: {'imt', 'imls', 'mean', 'cov'}}
    """
    xname = v._VULN_NRML_XML.get(loss_type)
    if not xname:
        return {}
    txt = fetch_file_from_project(
        ESRM20_RISK_PROJ, f"Vulnerability/{xname}", ref=RISK_REF
    )
    if not txt:
        return {}

    root = ET.fromstring(txt)
    out = {}
    for vf in root.findall(".//{*}vulnerabilityFunction"):
        fid = vf.get("id", "")
        imls_el = vf.find("{*}imls")
        mean_el = vf.find("{*}meanLRs")
        cov_el = vf.find("{*}covLRs")
        if (
            not fid
            or imls_el is None
            or mean_el is None
            or not imls_el.text
            or not mean_el.text
        ):
            continue
        out[fid] = {
            "imt": canon_imt(imls_el.get("imt", "PGA")),
            "imls": [float(x) for x in imls_el.text.split()],
            "mean": [float(x) for x in mean_el.text.split()],
            "cov": (
                [float(x) for x in cov_el.text.split()]
                if cov_el is not None and cov_el.text
                else None
            ),
        }

    return out


SHEET_FOR_IMT = {
    "PGA": "PGA",
    "SA(0.3)": "SA(0.3s)",
    "SA(0.6)": "SA(0.6s)",
    "SA(1.0)": "SA(1.0s)",
}


def get_manual_tabulated(
    taxonomy: str,
    loss_type: str,
    frag_map,
    xlsx_map,
    nrml_map,
):
    """
    Return manual tabulated vulnerability for a typology:

    - First try NRML function id == taxonomy (or base match).
    - Otherwise, use fragility IMT to select XLSX sheet and read (imls, lrs)
      from the vulnerability XLSX for that same taxonomy (or base match).
    """
    frag = frag_map.get(taxonomy)
    if frag is None:
        return None

    imt = frag["imt"]
    sheet = SHEET_FOR_IMT.get(imt)
    if sheet is None:
        return None

    # 1) NRML: direct id, then base match
    base = taxonomy_base(taxonomy)
    if taxonomy in nrml_map:
        rec = nrml_map[taxonomy]
        return rec["imt"], rec["imls"], rec["mean"], rec["cov"], "nrml"

    for fid, rec in nrml_map.items():
        if taxonomy_base(fid) == base:
            return rec["imt"], rec["imls"], rec["mean"], rec["cov"], "nrml(base)"

    # 2) XLSX: direct key, then base match
    if taxonomy in xlsx_map and sheet in xlsx_map[taxonomy]:
        imls, lrs = xlsx_map[taxonomy][sheet]
        return imt, imls, lrs, None, "xlsx"

    for key, sheets in xlsx_map.items():
        if taxonomy_base(key) == base and sheet in sheets:
            imls, lrs = sheets[sheet]
            return imt, imls, lrs, None, "xlsx(base)"

    return None


def interp_logx(x: float, xp, fp, left: float, right: float) -> float:
    """
    Log-linear interpolation in intensity space (IML), matching _interpolate_tabulated_loss.
    """
    lx = math.log(max(x, 1e-30))
    lxp = [math.log(max(v, 1e-30)) for v in xp]
    if lx <= lxp[0]:
        return left
    if lx >= lxp[-1]:
        return right
    for i in range(len(lxp) - 1):
        if lxp[i] <= lx <= lxp[i + 1]:
            t = (lx - lxp[i]) / (lxp[i + 1] - lxp[i])
            return fp[i] + t * (fp[i + 1] - fp[i])
    return right


def has_manual_vuln(taxonomy: str, loss_type: str, frag_map, xlsx_map, nrml_map) -> bool:
    """
    Predicate: does this taxonomy have both fragility and tabulated vulnerability
    for the given loss_type?
    """
    if taxonomy not in frag_map:
        return False
    tab = get_manual_tabulated(taxonomy, loss_type, frag_map, xlsx_map, nrml_map)
    return tab is not None


# ---------------------------------------------------------------------------
# Build manual oracles from GitLab data
# ---------------------------------------------------------------------------

frag_map = load_fragility_final()
xlsx_struct = load_vuln_xlsx("structural")
xlsx_occ = load_vuln_xlsx("occupants")
nrml_struct = load_vuln_nrml("structural")
nrml_occ = load_vuln_nrml("occupants")

valid_struct = [
    t
    for t in frag_map.keys()
    if has_manual_vuln(t, "structural", frag_map, xlsx_struct, nrml_struct)
]
valid_occ = [
    t
    for t in frag_map.keys()
    if has_manual_vuln(t, "occupants", frag_map, xlsx_occ, nrml_occ)
]

if not valid_struct or not valid_occ:
    raise RuntimeError(
        f"No valid typologies found with both fragility and vulnerability: "
        f"struct={len(valid_struct)} occ={len(valid_occ)}"
    )

# ---------------------------------------------------------------------------
# Random scenarios using ONLY actual ESRM20 typologies
# ---------------------------------------------------------------------------

random.seed(20260324)
scenarios = []
for _ in range(12):
    loss_type = random.choice(["structural", "occupants"])
    pool = valid_struct if loss_type == "structural" else valid_occ
    tax = random.choice(pool)
    sa = 10 ** random.uniform(math.log10(0.05), math.log10(2.0))
    scenarios.append((tax, sa, loss_type))

print("Random scenarios (taxonomy, Sa[g], loss_type):")
for tax, sa, lt in scenarios:
    print(f"  ({tax!r}, {sa:.5f}, {lt!r})")

# ---------------------------------------------------------------------------
# Compare API vs manual oracle
# ---------------------------------------------------------------------------

ok = 0
checked = 0

for taxonomy, sa, loss_type in scenarios:
    got = v.compute_damage_probs(sa, taxonomy, loss_type=loss_type)

    # Manual fragility P(DS >= ds | Sa)
    frag = frag_map[taxonomy]
    pexp = {}
    for ds in ("slight", "moderate", "extensive", "complete"):
        med, beta = frag["params"][ds]
        if sa > 0 and med > 0 and beta > 0:
            pexp[ds] = round(normal_cdf(math.log(sa / med) / beta), 6)
        else:
            pexp[ds] = 0.0

    # Manual tabulated vulnerability LR(Sa)
    tab = get_manual_tabulated(
        taxonomy,
        loss_type,
        frag_map,
        xlsx_struct if loss_type == "structural" else xlsx_occ,
        nrml_struct if loss_type == "structural" else nrml_occ,
    )
    if tab is None:
        print(
            f"[SKIP] {taxonomy} no manual tabulated vulnerability for {loss_type}"
        )
        continue

    _imt_tab, imls, mean_lrs, _cov, src = tab
    lr_manual = interp_logx(sa, imls, mean_lrs, left=0.0, right=float(mean_lrs[-1]))
    lr_manual = round(max(0.0, min(1.0, lr_manual)), 10)

    p_ok = all(
        abs(got["P_exceed"][ds] - pexp[ds]) <= 1e-6
        for ds in ("slight", "moderate", "extensive", "complete")
    )
    lr_ok = abs(got["expected_loss_ratio"] - lr_manual) <= 1e-10

    checked += 1
    status = "PASS" if (p_ok and lr_ok) else "FAIL"
    print(
        f"[{status}] {taxonomy:30s} {loss_type:10s} sa={sa:.5f} "
        f"LR api={got['expected_loss_ratio']:.10f} "
        f"manual={lr_manual:.10f} src={src}"
    )

    if p_ok and lr_ok:
        ok += 1

print(f"\nSummary: {ok}/{checked} checked random scenarios matched independent GitLab-data oracle.")