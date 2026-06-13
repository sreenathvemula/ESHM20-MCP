"""Recompute the PSA-agreement statistic with a meaningful-hazard filter.

The paper reports the mean absolute ln-residual of replicated 475-yr spectra
vs the ESHM20/EFEHR reference across the 73-city validation panel
(psa_val_fast_nasm3_nfsm2_gmpe1.json). exp(mean_ln_resid) - 1 ~= the
percentage agreement quoted in the text ("within about 13 %").

This script reproduces the all-city number and then recomputes it on the
engineering-relevant subset: cities with 475-yr PGA > 0.01 g, excluding the
two Vrancea branch-truncation outliers (Chisinau, Bucharest).
"""
import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
VAL = HERE.parent

PGA_FLOOR = 0.01          # g; below this the hazard (and ln-residual) is noise
EXCLUDE = {"chisinau", "bucharest"}   # Vrancea branch-truncation deficit


def load(fname):
    with open(VAL / fname, encoding="utf-8") as f:
        return json.load(f)


def rows_from(doc):
    """Yield (city, pga475, mae_ln_475) for cities that have both."""
    for r in doc.get("results", []):
        rp = r.get("rp", {}).get("475", {})
        mae = rp.get("mae_ln")
        spec = rp.get("spectrum", {})
        pga = spec.get("0") or spec.get("0.0") or spec.get("0.")
        if mae is None or pga is None:
            continue
        yield r["city"], float(pga), float(mae)


def summarise(label, triples):
    maes = [m for _, _, m in triples]
    n = len(maes)
    mean = sum(maes) / n
    median = st.median(maes)
    pct_mean = (math.exp(mean) - 1.0) * 100.0
    pct_median = (math.exp(median) - 1.0) * 100.0
    within_15 = sum(1 for m in maes if (math.exp(m) - 1.0) <= 0.15) / n * 100.0
    print(f"\n=== {label}  (n={n}) ===")
    print(f"  mean   MAE_ln(475) = {mean:.4f}   -> exp-1 = {pct_mean:5.1f} %")
    print(f"  median MAE_ln(475) = {median:.4f}   -> exp-1 = {pct_median:5.1f} %")
    print(f"  share of cities within 15 % (ln<=0.1398) = {within_15:.0f} %")
    return mean, median, n, pct_mean


for fname in ("psa_val_fast_nasm3_nfsm2_gmpe1.json",
              "psa_val_fast_nasm5_nfsm3_gmpe3.json"):
    p = VAL / fname
    if not p.exists():
        print(f"[skip] {fname} not found")
        continue
    doc = load(fname)
    allrows = list(rows_from(doc))
    print(f"\n############ {fname}  ({len(allrows)} cities) ############")
    summarise("ALL cities", allrows)

    kept = [(c, pga, m) for (c, pga, m) in allrows
            if pga > PGA_FLOOR and c.lower() not in EXCLUDE]
    dropped_pga = sorted((c, pga) for (c, pga, m) in allrows
                         if pga <= PGA_FLOOR)
    dropped_excl = [(c, pga) for (c, pga, m) in allrows
                    if pga > PGA_FLOOR and c.lower() in EXCLUDE]
    summarise(f"PGA475 > {PGA_FLOOR} g, excl. Chisinau & Bucharest", kept)
    print(f"\n  dropped for PGA <= {PGA_FLOOR} g ({len(dropped_pga)}): "
          + ", ".join(f"{c} {pga:.4f}" for c, pga in dropped_pga))
    print(f"  dropped as Vrancea outliers ({len(dropped_excl)}): "
          + ", ".join(f"{c} (PGA {pga:.3f}g, "
                      f"MAE_ln {dict((cc, mm) for cc, _, mm in allrows)[c]:.3f})"
                      for c, pga in dropped_excl))
