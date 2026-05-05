import csv
import io
import math
import random
from dataclasses import dataclass
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import ESRM20_EXPO_PROJ, EXPO_REF
from gitlab_cache import fetch_file_from_project
from exposure import get_replacement_cost_for_taxonomy

EARTH_R = 6371.0

def hav(lat1, lon1, lat2, lon2):
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))

MAT_MAP = {
    "CR": "concrete", "MUR": "masonry", "MCF": "masonry", "MR": "masonry",
    "MIX": "masonry", "S": "steel", "W": "wood",
}

def mat_of(tax):
    tax = (tax or "").strip()
    i = 0
    while i < len(tax) and tax[i].isalpha():
        i += 1
    if i == 0:
        return None
    return MAT_MAP.get(tax[:i].upper())

def h_rng(tax):
    tax = tax or ""
    import re
    m = re.search(r"HBET:(\d+)-(\d+)", tax)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"HBET:(\d+)-", tax)
    if m:
        return int(m.group(1)), 999
    m = re.search(r"H:(\d+)", tax)
    if m:
        n = int(m.group(1)); return n, n
    m = re.search(r"_H(\d+)", tax)
    if m:
        n = int(m.group(1)); return n, n
    return None

def score(asset_tax, q_tax):
    s = 0.0
    ma = mat_of(asset_tax)
    mq = mat_of(q_tax)
    if ma and mq and ma == mq:
        s += 0.6
    ha = h_rng(asset_tax)
    hq = h_rng(q_tax)
    if ha and hq:
        if ha[1] >= hq[0] and ha[0] <= hq[1]:
            s += 0.4
    return min(1.0, s)

def parse_rows(country, occ):
    p = f"_exposure_models/Exposure_Model_{country}_{occ}.csv"
    txt = fetch_file_from_project(ESRM20_EXPO_PROJ, p, ref=EXPO_REF)
    if not txt:
        return []
    rows = []
    for r in csv.DictReader(io.StringIO(txt)):
        try:
            rows.append({
                "lat": float((r.get("LATITUDE") or "0").strip() or 0),
                "lon": float((r.get("LONGITUDE") or "0").strip() or 0),
                "taxonomy": (r.get("TAXONOMY") or "").strip(),
                "buildings": float((r.get("BUILDINGS") or "0").strip() or 0),
                "total_repl": float((r.get("TOTAL_REPL_COST_EUR") or "0").strip() or 0),
                "cost_per_area": float((r.get("COST_PER_AREA_EUR") or "0").strip() or 0),
            })
        except Exception:
            pass
    return rows

SCENARIOS = [
    ("Andorra", 42.5063, 1.5218, "CR-LFINF-DUM_H4"),
    ("Albania", 41.3275, 19.8187, "CR-LFINF-CDM-0_H4"),
    ("Turkey", 41.0082, 28.9784, "MUR-CL99-LWAL-DNO_H2"),
    ("Greece", 37.9838, 23.7275, "MCF-LWAL-DUL_H2"),
    ("Portugal", 38.7223, -9.1393, "CR-LDUAL-DUH_H8"),
    ("Italy", 41.9028, 12.4964, "S-LFM-DUM_H4"),
    ("Germany", 52.52, 13.405, "W-LFM-DUL_H1"),
    ("Romania", 44.4268, 26.1025, "CR-LFINF-CDM-0_H4"),
    ("Spain", 40.4168, -3.7038, "MUR-CL99-LWAL-DNO_H1"),
    ("France", 48.8566, 2.3522, "CR-LFINF-CDL-0_H2"),
]

random.seed(20260324)
sel = random.sample(SCENARIOS, 6)

print("Random scenarios:")
for s in sel:
    print(" ", s)

ok = 0
for country, lat, lon, q_tax in sel:
    rows = []
    for occ in ("Res", "Com", "Ind"):
        rows.extend(parse_rows(country, occ))

    near = [r for r in rows if hav(lat, lon, r["lat"], r["lon"]) <= 30.0]
    if not near:
        print(f"[SKIP] {country}: no nearby assets")
        continue

    matched = [r for r in near if score(r["taxonomy"], q_tax) >= 0.6]
    if not matched:
        matched = near

    total_cost = sum(r["total_repl"] for r in matched)
    total_bldg = sum(r["buildings"] for r in matched)
    manual_per = round(total_cost / total_bldg, 2) if total_bldg > 0 else 0.0

    best = max(near, key=lambda r: score(r["taxonomy"], q_tax))
    best_sc = round(score(best["taxonomy"], q_tax), 2)

    api = get_replacement_cost_for_taxonomy(lat, lon, country, q_tax, radius_km=30)
    if not api:
        print(f"[FAIL] {country}: API returned None")
        continue

    per_ok = abs(api["per_building_eur"] - manual_per) < 0.01
    score_ok = abs(api["best_match_score"] - best_sc) < 0.01

    status = "PASS" if (per_ok and score_ok) else "FAIL"
    print(
        f"[{status}] {country:10s} tax={q_tax:24s} "
        f"per_building api={api['per_building_eur']:.2f} manual={manual_per:.2f} "
        f"score api={api['best_match_score']:.2f} manual={best_sc:.2f} "
        f"assets={api['n_assets']}"
    )

    if per_ok and score_ok:
        ok += 1

print(f"\nSummary: {ok}/{len(sel)} scenarios matched independent recomputation.")
