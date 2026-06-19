# -*- coding: utf-8 -*-
"""run_batch_eval.py — full 104-prompt tool-selection eval via the Anthropic
Batch API (50% off) with prompt caching and no extended thinking.

One batch of 104 requests, all sharing the same cached prefix (24 tool schemas
+ system). The first request to process writes the cache; the rest read it, so
the batch's 50% discount stacks on top of the ~90% caching saving.

  python run_batch_eval.py --skill         # Sonnet + skill
  python run_batch_eval.py                  # Sonnet, no skill
"""
import argparse
import json
import time
from pathlib import Path

import run_tool_selection_eval as R
from run_haiku_eval import to_anthropic_tools, SKILLDOC

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "agent_eval_prompts_100.jsonl"
# Sonnet 4.6 list price, $/token; batch applies an extra 0.5x
PRICE = {"in": 3.0 / 1e6, "out": 15.0 / 1e6, "cw": 3.75 / 1e6, "cr": 0.30 / 1e6}
BATCH = 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--skill", action="store_true")
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--tag", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic()
    catalogue = json.loads(R.CATALOGUE.read_text(encoding="utf-8"))
    valid = {s["name"] for s in catalogue}
    tools = to_anthropic_tools(catalogue)

    if args.skill:
        system_text = SKILLDOC.read_text(encoding="utf-8")
        base = "skill"
    else:
        system_text = R.SYSTEM_PROMPT
        base = "noskill"
    system = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]
    suffix = args.tag if args.tag else ("u100" + base)
    records = R.load_prompts(path=args.prompts)
    records_by_id = {r["id"]: r for r in records}

    requests = [{
        "custom_id": rec["id"],
        "params": {
            "model": args.model, "max_tokens": 512, "system": system,
            "tools": tools, "tool_choice": {"type": "auto"},
            "temperature": args.temperature,
            "messages": [{"role": "user", "content": rec["prompt"]}],
        },
    } for rec in records]

    print(f"submitting batch: {len(requests)} prompts, model={args.model}, {base}", flush=True)
    batch = client.messages.batches.create(requests=requests)
    bid = batch.id
    print(f"batch id: {bid}", flush=True)
    while True:
        b = client.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        print(f"  {b.processing_status}  {b.request_counts}", flush=True)
        time.sleep(15)

    out = HERE / f"tool_sel_results_anthropic_{args.model}_{suffix}.jsonl"
    tot = {"in": 0, "out": 0, "cw": 0, "cr": 0}
    n = errs = 0
    with open(out, "w", encoding="utf-8") as f:
        for res in client.messages.batches.results(bid):
            rec = records_by_id[res.custom_id]
            if res.result.type != "succeeded":
                errs += 1
                row = {"id": rec["id"], "category": rec["category"], "behavior": rec["expected_behavior"],
                       "expected_tools": rec["expected_tools"], "prompt": rec["prompt"],
                       "called": [], "pass": False, "bad_name": False, "misroute": False,
                       "overcall": False, "no_call": True, "args_ok": None, "text": "",
                       "api_error": str(res.result.type)}
            else:
                msg = res.result.message
                called = [(b.name, b.input) for b in msg.content if b.type == "tool_use"]
                text = "".join(b.text for b in msg.content if b.type == "text")
                u = msg.usage
                tot["in"] += u.input_tokens
                tot["out"] += u.output_tokens
                tot["cw"] += getattr(u, "cache_creation_input_tokens", 0) or 0
                tot["cr"] += getattr(u, "cache_read_input_tokens", 0) or 0
                o = R.score(rec, called, valid)
                row = {"id": rec["id"], "category": rec["category"], "behavior": rec["expected_behavior"],
                       "expected_tools": rec["expected_tools"], "prompt": rec["prompt"],
                       "called": o["called"], "pass": o["pass"], "bad_name": o["bad_name"],
                       "misroute": o["misroute"], "overcall": o["overcall"], "no_call": o["no_call"],
                       "args_ok": o["args_ok"], "text": text[:200], "api_error": None}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1

    cost = sum(tot[k] * PRICE[k] for k in tot) * BATCH
    print(f"\ndone: {n} results, errors={errs}  -> {out.name}", flush=True)
    print(f"tokens: in={tot['in']} cache_write={tot['cw']} cache_read={tot['cr']} out={tot['out']}", flush=True)
    cached = tot["cr"] / (tot["cr"] + tot["cw"] + tot["in"] + 1e-9) * 100
    print(f"cache hit: {cached:.0f}% of input from cache", flush=True)
    print(f"approx cost (batch 50% applied): ${cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
