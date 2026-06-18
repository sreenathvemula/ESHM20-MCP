# -*- coding: utf-8 -*-
"""make_eval_100.py — balanced ~100-prompt subset covering every category.

Stratified sample of N per category (seeded, reproducible) from the full
agent_eval_prompts.jsonl, so all models can be benchmarked uniformly on one
small set. Output: agent_eval_prompts_100.jsonl
"""
import json
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
N_PER_CAT = 7
random.seed(42)

rows = [json.loads(l) for l in (HERE / "agent_eval_prompts.jsonl")
        .read_text(encoding="utf-8").splitlines() if l.strip()]
by = defaultdict(list)
for r in rows:
    by[r["category"]].append(r)

out = []
for c in sorted(by):
    out.extend(random.sample(by[c], min(N_PER_CAT, len(by[c]))))

with open(HERE / "agent_eval_prompts_100.jsonl", "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"wrote {len(out)} prompts, {N_PER_CAT}/category across {len(by)} categories")
from collections import Counter
for c, n in sorted(Counter(r["category"] for r in out).items()):
    print(f"  {c:14s} {n}")
