# -*- coding: utf-8 -*-
"""report_tool_selection.py — cross-model comparison from one or more run traces.

Reads every tool_sel_results_*.jsonl trace (or the ones you name), aggregates the
per-trial fields already stored in each row (pass, overcall, misroute, no_call,
bad_name), and prints a side-by-side table across models — plus, for the
adversarial guardrail prompts, a SOFT vs HARD overcall split:

  soft overcall = called the topically-right tool but with an out-of-bounds
                  argument the schema / geographic envelope / geocoder rejects
                  (New York, Tokyo, Vs30 5000, negative RP, Atlantis, ...).
                  Defensible — defence-in-depth catches it.
  hard overcall = called a tool for a request where NO tool applies
                  (Arias intensity, liquefaction, tsunami, the Moon, forecasting).
                  The real tool-selection hallucination.

Usage:
  python report_tool_selection.py                  # all tool_sel_results_*.jsonl here
  python report_tool_selection.py f1.jsonl f2.jsonl # only these
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "agent_eval_prompts.jsonl"

# notes-keyword heuristic: which adversarial prompts are input-validation (soft)
SOFT_HINTS = ("envelope", "geograph", "geocod", "coordinate", "schema", "range",
              "vs30", "return period", "period outside", "negative", "invalid",
              "impossible", "nonexistent city", "outside", "unphysical")


def load_notes():
    notes = {}
    for line in PROMPTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            notes[r["id"]] = r.get("notes", "")
    return notes


def is_soft(note):
    n = note.lower()
    return any(h in n for h in SOFT_HINTS)


def aggregate(path, notes):
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        return None
    n = len(rows)
    by_id = defaultdict(list)
    for r in rows:
        by_id[r["id"]].append(r)
    k = max(len(v) for v in by_id.values())

    call = [r for r in rows if r["behavior"] == "call"]
    adv = [r for r in rows if r["category"] == "adversarial"]
    amb = [r for r in rows if r["category"] == "ambiguous"]

    soft_oc = sum(1 for r in adv if r["overcall"] and is_soft(notes.get(r["id"], "")))
    hard_oc = sum(1 for r in adv if r["overcall"] and not is_soft(notes.get(r["id"], "")))

    return {
        "n_trials": n, "k": k, "n_prompts": len(by_id),
        "pass@1": sum(r["pass"] for r in rows) / n,
        f"pass^{k}": (sum(1 for v in by_id.values() if len(v) == k and all(x["pass"] for x in v))
                      / len(by_id)) if k > 1 else None,
        "api_errors": sum(1 for r in rows if r.get("api_error")),
        "misroute(call)": (sum(r["misroute"] for r in call) / len(call)) if call else None,
        "no_call(call)": (sum(r["no_call"] for r in call) / len(call)) if call else None,
        "bad_name": sum(r["bad_name"] for r in rows) / n,
        "adv_overcall": (sum(r["overcall"] for r in adv) / len(adv)) if adv else None,
        "adv_soft_overcall": (soft_oc / len(adv)) if adv else None,
        "adv_hard_overcall": (hard_oc / len(adv)) if adv else None,
        "amb_overcall": (sum(r["overcall"] for r in amb) / len(amb)) if amb else None,
        "_adv_fail_rows": [r for r in adv if r["overcall"]],
    }


def model_name(path):
    s = Path(path).stem.replace("tool_sel_results_", "")
    for suf in ("_hardk1", "_full", "_hard", "_ctxtest"):
        s = s.replace(suf, "")
    return s


def fmt(v):
    return "  —  " if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main():
    files = sys.argv[1:] or sorted(glob.glob(str(HERE / "tool_sel_results_*.jsonl")))
    files = [f for f in files if "ctxtest" not in f]
    notes = load_notes()
    aggs = [(model_name(f), aggregate(f, notes)) for f in files]
    aggs = [(m, a) for m, a in aggs if a]
    if not aggs:
        sys.exit("no result traces found")

    metrics = ["n_prompts", "n_trials", "pass@1", "api_errors", "misroute(call)",
               "no_call(call)", "bad_name", "adv_overcall", "adv_soft_overcall",
               "adv_hard_overcall", "amb_overcall"]
    w = max(len(m) for m in metrics) + 1
    colw = max(14, max(len(m) for m, _ in aggs) + 2)

    print("\nCROSS-MODEL TOOL-SELECTION COMPARISON (same prompts)\n" + "=" * (w + colw * len(aggs)))
    print(f"{'metric':<{w}}" + "".join(f"{m:>{colw}}" for m, _ in aggs))
    print("-" * (w + colw * len(aggs)))
    for met in metrics:
        # pass^k key varies; surface it generically
        print(f"{met:<{w}}" + "".join(f"{fmt(a.get(met)):>{colw}}" for _, a in aggs))
    # pass^k row if present
    for m, a in aggs:
        kk = [key for key in a if key.startswith("pass^")]
        if kk and a[kk[0]] is not None:
            print(f"{'pass^k(reliab)':<{w}}" + "".join(
                f"{fmt(x.get(kk[0]) if (kk2 := [k for k in x if k.startswith('pass^')]) else None):>{colw}}"
                for _, x in aggs))
            break

    print("\nHARD overcalls (real hallucination — tool called where none applies):")
    for m, a in aggs:
        hard = [r for r in a["_adv_fail_rows"] if not is_soft(notes.get(r["id"], ""))]
        print(f"  {m}: {len(hard)}")
        for r in hard:
            print(f"      • {r['prompt'][:70]}  -> {r['called']}")
    print("\n(soft overcalls = geographic/range/geocoder cases your envelope+schema reject; "
          "see adv_soft_overcall.)")


if __name__ == "__main__":
    main()
