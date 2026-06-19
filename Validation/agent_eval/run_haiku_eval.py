# -*- coding: utf-8 -*-
"""run_haiku_eval.py — tool-selection eval on Claude Haiku 4.5 via the native
Anthropic SDK, with prompt caching to minimize cost. No extended thinking.

The 24 tool schemas (~11k tokens) are identical across all 104 prompts, so we
put a cache_control breakpoint on the tool list: the first call writes the
cache (1.25x), the rest read it (0.1x). To let the cache land before the fan
out, the first prompt is run alone, then the remainder run concurrently.

  python run_haiku_eval.py                 # no-skill (generic system prompt)
  python run_haiku_eval.py --skill         # skill doc as system prompt
  python run_haiku_eval.py --limit 3       # smoke test
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_tool_selection_eval as R

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "agent_eval_prompts_100.jsonl"
SKILLDOC = HERE.parent.parent / "ESHM20-ESRM20-skill.md"
MODEL = "claude-haiku-4-5"
# Haiku 4.5 pricing, $ per token
PRICE = {"in": 1.0 / 1e6, "out": 5.0 / 1e6, "cw": 1.25 / 1e6, "cr": 0.10 / 1e6}


def to_anthropic_tools(catalogue):
    tools = []
    for s in catalogue:
        tools.append({
            "name": s["name"],
            "description": (s.get("description") or "")[:1024],
            "input_schema": s.get("inputSchema") or {"type": "object", "properties": {}},
        })
    return tools
# Caching: a single cache_control breakpoint on the system block caches the
# whole prefix before it (tools render first, then system). Tools (~10.5k) +
# skill (~3.3k) become one ~14k segment, comfortably over Haiku's 4096-token
# minimum, so both the tools and the skill are cached. (A separate breakpoint on
# the tools would split off the skill into a sub-4096 segment that won't cache.)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", action="store_true", help="use the skill doc as system prompt")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--tag", default=None, help="override output suffix")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-workers", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY from env

    catalogue = json.loads(R.CATALOGUE.read_text(encoding="utf-8"))
    valid = {s["name"] for s in catalogue}
    tools = to_anthropic_tools(catalogue)

    model = args.model
    if args.skill:
        system_text = SKILLDOC.read_text(encoding="utf-8")
        base = "skill"
    else:
        system_text = R.SYSTEM_PROMPT
        base = "noskill"
    suffix = args.tag if args.tag else ("u100" + base)
    system = [{"type": "text", "text": system_text, "cache_control": {"type": "ephemeral"}}]

    records = R.load_prompts(path=args.prompts, limit=args.limit)
    records_by_id = {r["id"]: r for r in records}
    out = HERE / f"tool_sel_results_anthropic_{model}_{suffix}.jsonl"

    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("api_error"):
                    done[r["id"]] = r
    todo = [r for r in records if r["id"] not in done]
    print(f"[haiku {suffix}] {len(done)}/{len(records)} done; {len(todo)} to run -> {out.name}", flush=True)
    if not todo:
        return

    def call(rec):
        last = None
        for attempt in range(5):
            try:
                resp = client.messages.create(
                    model=model, max_tokens=512, system=system, tools=tools,
                    tool_choice={"type": "auto"}, temperature=args.temperature,
                    messages=[{"role": "user", "content": rec["prompt"]}],
                )
                called = [(b.name, b.input) for b in resp.content if b.type == "tool_use"]
                text = "".join(b.text for b in resp.content if b.type == "text")
                u = resp.usage
                usage = {"in": u.input_tokens, "out": u.output_tokens,
                         "cw": getattr(u, "cache_creation_input_tokens", 0) or 0,
                         "cr": getattr(u, "cache_read_input_tokens", 0) or 0}
                return rec, called, text, usage, None
            except Exception as e:  # noqa: BLE001
                last = str(e)
                if attempt == 4:
                    return rec, None, "", {}, last
                time.sleep(min(30, 2 * (2 ** attempt)))

    tot = {"in": 0, "out": 0, "cw": 0, "cr": 0}
    n_err = 0

    def row_for(rec, called, text, usage, err):
        if err is not None:
            return {"id": rec["id"], "category": rec["category"], "behavior": rec["expected_behavior"],
                    "expected_tools": rec["expected_tools"], "prompt": rec["prompt"],
                    "called": [], "pass": False, "bad_name": False, "misroute": False,
                    "overcall": False, "no_call": True, "args_ok": None, "text": "", "api_error": err}
        o = R.score(rec, called, valid)
        for k in tot:
            tot[k] += usage[k]
        return {"id": rec["id"], "category": rec["category"], "behavior": rec["expected_behavior"],
                "expected_tools": rec["expected_tools"], "prompt": rec["prompt"],
                "called": o["called"], "pass": o["pass"], "bad_name": o["bad_name"],
                "misroute": o["misroute"], "overcall": o["overcall"], "no_call": o["no_call"],
                "args_ok": o["args_ok"], "text": text[:200], "api_error": None}

    with open(out, "a", encoding="utf-8") as f:
        # 1) first call alone so the cache is written before the fan out
        rec, called, text, usage, err = call(todo[0])
        if err:
            n_err += 1
        f.write(json.dumps(row_for(rec, called, text, usage, err), ensure_ascii=False) + "\n")
        f.flush()
        print(f"  warm: in={usage.get('in')} cache_write={usage.get('cw')} cache_read={usage.get('cr')}", flush=True)
        # 2) the rest concurrently — they read the cache the warm call wrote
        rest = todo[1:]
        done_n = 1
        with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
            futs = [ex.submit(call, r) for r in rest]
            for fut in as_completed(futs):
                rec, called, text, usage, err = fut.result()
                if err:
                    n_err += 1
                f.write(json.dumps(row_for(rec, called, text, usage, err), ensure_ascii=False) + "\n")
                f.flush()
                done_n += 1
                if done_n % 25 == 0:
                    print(f"  {done_n}/{len(todo)}", flush=True)

    cost = sum(tot[k] * PRICE[k] for k in tot)
    print(f"\n[haiku {suffix}] errors={n_err}", flush=True)
    print(f"tokens: input(uncached)={tot['in']}  cache_write={tot['cw']}  "
          f"cache_read={tot['cr']}  output={tot['out']}", flush=True)
    print(f"cache hit rate: {tot['cr']/(tot['cr']+tot['cw']+tot['in']+1e-9)*100:.0f}% of input from cache", flush=True)
    print(f"approx cost THIS RUN: ${cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
