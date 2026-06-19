# -*- coding: utf-8 -*-
"""run_skill_eval.py — same 104-prompt tool-selection eval, but with the
ESHM20/ESRM20 skill document as the system prompt (instead of the short
generic instruction). Measures whether the shipped skill improves tool
choice / reduces hallucination.

Built for an unreliable local backend: serial, foreground, append-and-resume
from a single file, keep-awake, per-request timeout, and a warm-up ping. If
the model unloads or Python is killed, just run it again — every completed
prompt is already flushed to disk and is skipped on the next start.

  python run_skill_eval.py                      # default: 7B then 3B (ctx16k)
  python run_skill_eval.py qwen2.5-7b-ctx16k    # one model

ctx16k is required: skill (~5.8k tok) + 24 tool schemas (~9k tok) overflow
the 8k window, so this uses the ctx16k model variants.
"""
import json
import sys
from pathlib import Path

import run_tool_selection_eval as R

HERE = Path(__file__).resolve().parent
SKILL = HERE.parent.parent / "ESHM20-ESRM20-skill.md"     # project root
PROMPTS = HERE / "agent_eval_prompts_100.jsonl"
DEFAULT_MODELS = ["qwen2.5-7b-ctx16k", "qwen2.5-3b-ctx16k"]
PROVIDER = "ollama"


def _load_good(path):
    """Existing rows keyed by id, keeping the last non-error row per id."""
    good = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue                       # tolerate a half-written tail line
            if not r.get("api_error"):
                good[r["id"]] = r
    return good


def _warm(client, model):
    """One tiny call so the (slow, ctx16k) model load doesn't land on the
    first scored prompt. Errors are ignored — the scored loop retries anyway."""
    try:
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "reply OK"}],
            temperature=0, max_tokens=5,
        )
        print(f"[{model}] warm", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{model}] warm failed (continuing): {str(e)[:80]}", flush=True)


def run_model(client, model, system, tools, valid, records, records_by_id, suffix):
    out = HERE / f"tool_sel_results_{PROVIDER}_{model.replace('/', '_').replace(':', '_')}_{suffix}.jsonl"
    good = _load_good(out)
    todo = [r for r in records if r["id"] not in good]
    print(f"[{model}] {len(good)}/{len(records)} already done; {len(todo)} to run -> {out.name}", flush=True)
    if not todo:
        return out, good

    _warm(client, model)
    with open(out, "a", encoding="utf-8") as f:
        for n, r in enumerate(todo, 1):
            called, text, err = R.call_model(client, model, system, r["prompt"], tools, 0.7)
            if err is not None:
                row = {"id": r["id"], "category": r["category"], "behavior": r["expected_behavior"],
                       "expected_tools": r["expected_tools"], "prompt": r["prompt"],
                       "called": [], "pass": False, "bad_name": False, "misroute": False,
                       "overcall": False, "no_call": True, "args_ok": None, "text": "", "api_error": err}
                print(f"  [{model}] {r['id']} ERROR: {str(err)[:80]}", flush=True)
            else:
                o = R.score(r, called, valid)
                row = {"id": r["id"], "category": r["category"], "behavior": r["expected_behavior"],
                       "expected_tools": r["expected_tools"], "prompt": r["prompt"],
                       "called": o["called"], "pass": o["pass"], "bad_name": o["bad_name"],
                       "misroute": o["misroute"], "overcall": o["overcall"], "no_call": o["no_call"],
                       "args_ok": o["args_ok"], "text": text[:200], "api_error": None}
                good[r["id"]] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                print(f"  [{model}] {n}/{len(todo)} this run ({len(good)}/{len(records)} total)", flush=True)

    # clean rewrite in prompt order (drops any api_error / duplicate lines)
    with open(out, "w", encoding="utf-8") as f:
        for r in records:
            if r["id"] in good:
                f.write(json.dumps(good[r["id"]], ensure_ascii=False) + "\n")
    return out, good


def main():
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            print("[keep-awake] system sleep suppressed for this run", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[keep-awake] could not set (continuing): {e}", flush=True)

    from openai import OpenAI
    base_url, key_env = R.PROVIDERS[PROVIDER]
    import os
    client = OpenAI(base_url=base_url, api_key=os.environ.get(key_env, "ollama"), timeout=180.0)

    # --noskill runs the matched control: the generic system prompt at the same
    # ctx16k window, so the with/without-skill comparison holds context constant.
    noskill = "--noskill" in sys.argv
    if noskill:
        system = R.SYSTEM_PROMPT
        suffix = "u100noskill16k"
        note = "generic system prompt (no-skill control); single trial T=0.7; ctx16k"
        print(f"[system] NO-SKILL control: generic prompt ({len(system)} chars)", flush=True)
    else:
        system = SKILL.read_text(encoding="utf-8")
        suffix = "u100skill"
        note = "skill doc as system prompt; single trial T=0.7; ctx16k"
        print(f"[system] using skill doc {SKILL.name} ({len(system)} chars)", flush=True)
    catalogue = json.loads(R.CATALOGUE.read_text(encoding="utf-8"))
    valid = {s["name"] for s in catalogue}
    tools = R.to_openai_tools(catalogue)
    records = R.load_prompts(path=str(PROMPTS))
    records_by_id = {r["id"]: r for r in records}

    models = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT_MODELS
    for model in models:
        out, good = run_model(client, model, system, tools, valid, records, records_by_id, suffix)
        if len(good) >= len(records):
            trials_by_prompt = {r["id"]: [{
                "_id": r["id"], "pass": good[r["id"]]["pass"], "bad_name": good[r["id"]]["bad_name"],
                "misroute": good[r["id"]]["misroute"], "overcall": good[r["id"]]["overcall"],
                "no_call": good[r["id"]]["no_call"], "args_ok": good[r["id"]].get("args_ok"),
            }] for r in records}
            summary = R.aggregate(trials_by_prompt, records_by_id, 1)
            summary.update({"model": model, "provider": PROVIDER, "api_errors": 0,
                            "note": note})
            (HERE / (out.stem + "_summary.json")).write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[{model}] COMPLETE 104/104  pass@1={summary['pass@1']}  -> wrote summary", flush=True)
        else:
            print(f"[{model}] INCOMPLETE {len(good)}/{len(records)} — run again to resume", flush=True)


if __name__ == "__main__":
    main()
