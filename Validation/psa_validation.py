"""
psa_validation.py — PSHA output validation against ESHM20 reference spectra.

Runs psha_engine.run_fast for a configurable set of European cities and
compares the resulting PSA spectra against psa_share_475_2475.json using
mean absolute error in log space (MAE_ln).

NOTE ON THE REFERENCE: despite the "share" in its filename, the bundled
reference psa_share_475_2475.json holds the EFEHR API output for model
id=81 = ESHM20 (the 2020 model), verified byte-for-byte — NOT the 2013
SHARE/ESHM13 model (which is id=68).  See PSA_From_API.py for the endpoint.

Usage:
  python psa_validation.py --cities "Warsaw,Istanbul,Lisbon"
  python psa_validation.py --n-asm 5 --n-fsm 3 --gmpe 3 --cities "..."

Public helpers:
  CITIES           — reference city list (name, lat, lon, country, note)
  CITY_BY_NAME     — dict keyed by lowercase city name
  _compute_hazard_curves(lat, lon, fast, n_asm, n_fsm, gmpe_mode, vs30)
  _spectrum_from_hcurves(hcurves, rp)   -> {period: sa_g}
  _mae_ln(tool_spec, ref_spec)          -> float | None
  main()
"""
import argparse
import datetime
import json
import logging
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openquake.hazardlib.imt import PGA, SA

# City list (name, lat, lon, country, note)
CITIES = [
    ("Oslo",        59.91, 10.75, "Norway",     "capital; craton"),
    ("Istanbul",    41.01, 28.97, "Turkey",     "near NAFZ; very high hazard"),
    ("Paris",       48.86,  2.35, "France",     "capital"),
    ("London",      51.51, -0.13, "UK",         "capital"),
    ("Gothenburg",  57.71, 11.97, "Sweden",     "west coast"),
    ("Chisinau",    47.0,  28.86, "Moldova",    "capital; Vrancea influence"),
    ("Warsaw",      52.23, 21.01, "Poland",     "capital"),
    ("Berlin",      52.52, 13.4,  "Germany",    "capital; craton"),
    ("Naples",      40.85, 14.27, "Italy",      "Vesuvius; volcanic + faults"),
    ("Ljubljana",   46.05, 14.51, "Slovenia",   "capital; near 1895 M7 epicentre"),
    ("Catania",     37.5,  15.09, "Italy",      "Etna; high seismicity"),
    ("Nicosia",     35.17, 33.37, "Cyprus",     "capital; near Cyprus Arc"),
    ("Limassol",    34.68, 33.04, "Cyprus",     "near Cyprus Arc"),
    ("Nice",        43.7,   7.27, "France",     "near Ligurian sea"),
    ("Luxembourg",  49.61,  6.13, "Luxembourg", "capital"),
    ("Stockholm",   59.33, 18.07, "Sweden",     "capital; craton"),
    ("Sarajevo",    43.85, 18.38, "Bosnia",     "capital; Dinaric seismicity"),
    ("Heraklion",   35.34, 25.13, "Greece",     "Crete; Hellenic subduction front"),
    ("Bucharest",   44.43, 26.1,  "Romania",    "capital; Vrancea intermediate"),
    ("Lisbon",      38.72, -9.14, "Portugal",   "capital; Atlantic seismicity"),
    ("Madrid",      40.42, -3.7,  "Spain",      "capital"),
    ("Barcelona",   41.38,  2.18, "Spain",      "major city"),
    ("Gibraltar",   36.14, -5.35, "UK/Spain",   "near Azores-Gibraltar fault"),
    ("Marseille",   43.3,   5.37, "France",     "near Ligurian source"),
    ("Lyon",        45.75,  4.83, "France",     "major city"),
    ("Brussels",    50.85,  4.35, "Belgium",    "capital"),
    ("Amsterdam",   52.37,  4.9,  "Netherlands","capital"),
    ("Dublin",      53.33, -6.25, "Ireland",    "capital"),
    ("Reykjavik",   64.13,-21.89, "Iceland",    "capital; highly active"),
    ("Akureyri",    65.68,-18.1,  "Iceland",    "north Iceland seismicity"),
    ("Porto",       41.15, -8.62, "Portugal",   "Atlantic margin"),
    ("Faro",        37.02, -7.93, "Portugal",   "close to offshore faults"),
    ("Bern",        46.95,  7.45, "Switzerland","capital; Alpine seismicity"),
    ("Basel",       47.56,  7.59, "Switzerland","Rhine Graben; high hazard"),
    ("Zurich",      47.38,  8.54, "Switzerland","major city"),
    ("Vienna",      48.21, 16.37, "Austria",    "capital"),
    ("Innsbruck",   47.26, 11.39, "Austria",    "Alpine zone"),
    ("Munich",      48.14, 11.58, "Germany",    "near Alpine front"),
    ("Frankfurt",   50.11,  8.68, "Germany",    "Rhine Graben"),
    ("Prague",      50.08, 14.44, "Czechia",    "capital"),
    ("Krakow",      50.06, 19.94, "Poland",     "Carpathian margin"),
    ("Bratislava",  48.15, 17.11, "Slovakia",   "capital"),
    ("Budapest",    47.5,  19.04, "Hungary",    "capital; Pannonian basin"),
    ("Copenhagen",  55.68, 12.57, "Denmark",    "capital"),
    ("Helsinki",    60.17, 24.94, "Finland",    "capital; Fennoscandian craton"),
    ("Riga",        56.95, 24.11, "Latvia",     "capital; craton"),
    ("Vilnius",     54.69, 25.28, "Lithuania",  "capital"),
    ("Tallinn",     59.44, 24.75, "Estonia",    "capital"),
    ("Rome",        41.9,  12.5,  "Italy",      "capital; Apennines"),
    ("Milan",       45.46,  9.19, "Italy",      "Po plain; near Alpine-Apennine"),
    ("Palermo",     38.12, 13.36, "Italy",      "Sicily; thrust belt"),
    ("Venice",      45.44, 12.33, "Italy",      "Dinaric front"),
    ("LAquila",     42.35, 13.4,  "Italy",      "2009 Mw6.3 earthquake site"),
    ("Tirana",      41.33, 19.83, "Albania",    "capital; very high seismicity"),
    ("Zagreb",      45.81, 15.97, "Croatia",    "capital; 2020 M5.5 earthquake"),
    ("Podgorica",   42.44, 19.26, "Montenegro", "capital"),
    ("Belgrade",    44.8,  20.47, "Serbia",     "capital; Pannonian margin"),
    ("Skopje",      41.99, 21.43, "N.Macedonia","1963 M6.1 earthquake site"),
    ("Pristina",    42.67, 21.17, "Kosovo",     "capital"),
    ("Sofia",       42.7,  23.32, "Bulgaria",   "capital"),
    ("Athens",      37.98, 23.73, "Greece",     "capital; Hellenic Arc"),
    ("Thessaloniki",40.64, 22.94, "Greece",     "high seismicity; 1978 M6.5"),
    ("Ankara",      39.93, 32.86, "Turkey",     "capital"),
    ("Izmir",       38.42, 27.14, "Turkey",     "2020 Mw7.0 earthquake site"),
    ("Yerevan",     40.18, 44.51, "Armenia",    "capital; high seismicity"),
    ("Dubrovnik",   42.65, 18.09, "Croatia",    "Dinaric zone"),
    ("Mostar",      43.35, 17.8,  "Bosnia",     "Dinaric seismicity"),
    ("Vlore",       40.47, 19.49, "Albania",    "Adriatic thrust"),
    ("Durres",      41.32, 19.45, "Albania",    "2019 Mw6.4 earthquake epicentre"),
    ("Patras",      38.25, 21.73, "Greece",     "Gulf of Corinth; very active"),
    ("Corinth",     37.94, 22.93, "Greece",     "Gulf of Corinth"),
    ("Banja_Luka",  44.77, 17.19, "Bosnia",     "near 1969 M6.4"),
    ("Split",       43.51, 16.44, "Croatia",    "Dinaric zone"),
]
CITY_BY_NAME = {c[0].lower(): c for c in CITIES}

ALL_RPS = (475, 2475)


def _log(msg: str):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def _load_ref(json_path: str) -> dict:
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    ref = {}
    for name, data in raw.items():
        psa = data.get("psa", {})
        ref[name.lower()] = {
            rp_str: {round(float(p), 4): float(v)
                     for p, v in zip(rp_data.get("periods_s", []),
                                     rp_data.get("sa_g", []))}
            for rp_str, rp_data in psa.items()
        }
    return ref


def _compute_hazard_curves(lat: float, lon: float, fast: bool,
                            n_asm: int, n_fsm: int, gmpe_mode: str,
                            vs30: float):
    """Run PSHA once; return (hcurves, n_used, n_total, elapsed).

    Only fast-mode PSHA is supported.  The `fast` argument is retained for
    API stability and must be True; passing False raises ValueError."""
    if not fast:
        raise ValueError(
            "Only fast-mode PSHA is supported; the long-running full path "
            "has been removed.  Pass fast=True."
        )
    import config
    config.FAST_N_ASM = n_asm
    config.FAST_N_FSM = n_fsm
    config.FAST_GMPE_MODE = gmpe_mode

    from psha_engine import run_fast

    t0 = time.perf_counter()
    hcurves, n_used, n_total = run_fast(lat, lon, vs30=vs30, imts=("PGA", "SA"))
    return hcurves, n_used, n_total, time.perf_counter() - t0


def _spectrum_from_hcurves(hcurves: dict, rp: float) -> Dict[float, float]:
    from psha_engine import hazard_to_level
    from config import SA_PERIODS, get_sa_levels
    out: Dict[float, float] = {}
    rates_pga = hcurves.get(str(PGA()))
    if rates_pga is not None:
        out[0.0] = round(hazard_to_level(rates_pga, rp), 6)
    for T in SA_PERIODS:
        rates = hcurves.get(str(SA(T)))
        lvls = get_sa_levels(T)
        if rates is not None:
            out[round(float(T), 4)] = round(
                hazard_to_level(rates, rp, levels=lvls), 6)
    return out


def _mae_ln(tool_spec: Dict[float, float],
            ref_spec: Dict[float, float]) -> Optional[float]:
    """MAE = mean(|ln(tool) - ln(ref)|) over matched periods with positive values."""
    errs = []
    for period, t_val in tool_spec.items():
        r_val = ref_spec.get(period)
        if r_val is None:
            continue
        if t_val <= 0.0 or r_val <= 0.0:
            continue
        errs.append(abs(math.log(t_val) - math.log(r_val)))
    return (sum(errs) / len(errs)) if errs else None


def main():
    parser = argparse.ArgumentParser(description="PSA validation (lean)")
    parser.add_argument("--full", action="store_true",
                        help="(removed) Full LT collapse — no longer supported; "
                             "fast-mode is the only path.")
    parser.add_argument("--ref", default="psa_share_475_2475.json")
    parser.add_argument("--cities", default="",
                        help="Comma-separated city names; 'random:N' for N random")
    parser.add_argument("--n-asm", type=int, default=3)
    parser.add_argument("--n-fsm", type=int, default=2)
    parser.add_argument("--gmpe", default="1", choices=("1", "3"),
                        help="fast GMPE variant: '1' central or '3' Gauss-Hermite top-3")
    parser.add_argument("--vs30", type=float, default=800.0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    if args.full:
        _log("ERROR: --full is no longer supported; the long-running full LT "
             "path has been removed.  Re-run without --full.")
        sys.exit(2)
    fast = True
    mode = "fast"

    if not Path(args.ref).exists():
        _log(f"ERROR: reference not found: {args.ref}")
        sys.exit(1)
    ref_db = _load_ref(args.ref)

    # City selection
    if args.cities.startswith("random:"):
        n = int(args.cities.split(":", 1)[1])
        picks = random.sample(list(CITY_BY_NAME.keys()), n)
        cities_to_run = [CITY_BY_NAME[p] for p in picks]
    elif args.cities:
        names = [c.strip().lower() for c in args.cities.split(",") if c.strip()]
        cities_to_run = [CITY_BY_NAME[n] for n in names if n in CITY_BY_NAME]
    else:
        cities_to_run = list(CITIES)

    tag = args.tag or f"nasm{args.n_asm}_nfsm{args.n_fsm}_gmpe{args.gmpe}"
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = f"psa_val_{mode}_{tag}_{ts}.json"

    _log(f"PSA Validation (lean) | mode={mode.upper()} | cities={len(cities_to_run)} "
         f"| N_ASM={args.n_asm} N_FSM={args.n_fsm} GMPE={args.gmpe}")

    results = []
    for i, row in enumerate(cities_to_run):
        name, lat, lon, country, note = row[:5]
        ref_city = ref_db.get(name.lower())
        _log(f"  [{i+1}/{len(cities_to_run)}] {name:<18} ({lat:.2f},{lon:.2f}) {country}")

        per_rp = {}
        try:
            hcurves, n_used, n_total, el = _compute_hazard_curves(
                lat, lon, fast=fast,
                n_asm=args.n_asm, n_fsm=args.n_fsm,
                gmpe_mode=args.gmpe, vs30=args.vs30,
            )
        except Exception as e:
            _log(f"    FAIL: {e}")
            results.append({"city": name, "lat": lat, "lon": lon,
                            "country": country, "note": note,
                            "error": str(e)})
            continue
        total_elapsed = el
        for rp in ALL_RPS:
            spec = _spectrum_from_hcurves(hcurves, rp)
            mae = None
            if ref_city and str(rp) in ref_city:
                mae = _mae_ln(spec, ref_city[str(rp)])
            per_rp[str(rp)] = {
                "spectrum": {f"{p:g}": v for p, v in spec.items()},
                "n_used": n_used,
                "n_total": n_total,
                "mae_ln": mae,
            }
            pga_s = f"{spec.get(0.0, 0.0):.4f}"
            mae_s = f"{mae:.4f}" if mae is not None else "N/A"
            _log(f"    [{rp}yr] PGA={pga_s}g  srcs={n_used}  MAE(ln)={mae_s}")
        _log(f"    PSHA once: {el:.1f}s")

        results.append({
            "city": name, "lat": lat, "lon": lon, "country": country,
            "note": note, "rp": per_rp,
            "elapsed_s": round(total_elapsed, 1),
        })
        with open(summary_path, "w") as f:
            json.dump({"mode": mode, "tag": tag, "results": results}, f, indent=2)

    # Summary table
    print()
    print(f"{'='*80}")
    print(f"SUMMARY  mode={mode.upper()}  N_ASM={args.n_asm}  N_FSM={args.n_fsm}  GMPE={args.gmpe}")
    print(f"{'='*80}")
    print(f"  {'City':<18} {'MAE_ln 475':>12} {'MAE_ln 2475':>13} {'t(s)':>8}")
    print("-"*80)
    mae_475s, mae_2475s = [], []
    for r in results:
        m475 = r["rp"].get("475", {}).get("mae_ln")
        m2475 = r["rp"].get("2475", {}).get("mae_ln")
        if m475 is not None: mae_475s.append(m475)
        if m2475 is not None: mae_2475s.append(m2475)
        s475 = f"{m475:.4f}" if m475 is not None else "N/A"
        s2475 = f"{m2475:.4f}" if m2475 is not None else "N/A"
        print(f"  {r['city']:<18} {s475:>12} {s2475:>13} {r.get('elapsed_s', 0):>8.1f}")
    print("-"*80)
    if mae_475s:
        print(f"  mean MAE(ln) 475 = {sum(mae_475s)/len(mae_475s):.4f}  "
              f"2475 = {sum(mae_2475s)/len(mae_2475s):.4f}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    main()
