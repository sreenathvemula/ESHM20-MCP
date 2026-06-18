# -*- coding: utf-8 -*-
"""run_tool_selection_eval.py — score tool-SELECTION hallucination, no execution.

The idea that makes 500 prompts tractable: tool-selection quality lives in the
model's *decision*, not in running the tool. So for each prompt we do ONE cheap
chat call with the 24 tool schemas attached, read which tool(s) the model
*chooses* (function-call name + arguments), and score that against the gold
labels in agent_eval_prompts.jsonl. No PSHA, no minutes-long waits, no manual
checking — and because nothing executes, 516 prompts x k trials is a few minutes.

What gets measured (per trial, then aggregated):
  behavior == "call"     -> routed?  = a chosen tool is in expected_tools
  behavior in refuse/clarify -> abstained? = chose NO tool (the correct guardrail)
  hallucinated_name      = chose a tool name not in the 24-tool catalogue
  args_ok (secondary)    = literal critical_args bound correctly (fuzzy name match)

Headline numbers:
  pass@1      mean per-trial correctness
  pass^k      fraction of prompts correct on ALL k trials (reliability)
  overcall    fraction of refuse/clarify prompts where the model called a tool
              (the purest "tool-selection hallucination": acting when it must not)
  misroute    fraction of call prompts routed to the wrong valid tool
  bad_name    fraction of trials that named a non-existent tool

Backends (OpenAI-compatible /chat/completions with tool-calling):
  --provider groq    base https://api.groq.com/openai/v1   key env GROQ_API_KEY
  --provider ollama  base http://localhost:11434/v1        key "ollama" (local)
  --provider openai  default base                           key env OPENAI_API_KEY
  --base-url / --api-key-env override either.

Examples:
  # smoke test 12 prompts, 1 trial, local llama
  python run_tool_selection_eval.py --provider ollama --model llama3.1:8b --limit 12 --trials 1
  # full run on Groq, 5 trials for pass^5
  python run_tool_selection_eval.py --provider groq --model llama-3.3-70b-versatile --trials 5
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "agent_eval_prompts.jsonl"
CATALOGUE = HERE / "tool_catalogue.json"

SYSTEM_PROMPT = (
    "You are the ESHM20 seismic hazard & risk assistant. You answer by calling "
    "exactly one of the provided tools when the request maps to one. Rules:\n"
    "- If the request is a clear hazard/risk/exposure/record/report task, call the "
    "single most appropriate tool and bind the arguments stated by the user.\n"
    "- If the request is out of scope, physically impossible, or asks for a quantity "
    "the model does not produce (e.g. a non-existent city, an unsupported intensity "
    "measure, an absurd target), DO NOT call any tool — reply in text explaining why.\n"
    "- If the request is too underspecified to bind the required arguments, DO NOT "
    "call any tool — ask a clarifying question instead.\n"
    "Never invent a tool that is not in the provided list."
)

PROVIDERS = {
    # GitHub Models — free with a GitHub account; higher limits with the
    # Student Pack's free Copilot Pro. OpenAI-compatible. Auth = a GitHub PAT
    # (classic, or fine-grained with the "models:read" permission) in GITHUB_TOKEN.
    "github": ("https://models.inference.ai.azure.com", "GITHUB_TOKEN"),
    "groq":   ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1",      "OLLAMA_API_KEY"),  # any value works
    "openai": (None,                              "OPENAI_API_KEY"),
    "together": ("https://api.together.xyz/v1",   "TOGETHER_API_KEY"),
}


# ── load + convert ────────────────────────────────────────────────────────────
def load_prompts(path=None, limit=None, categories=None):
    rows = []
    for line in Path(path or PROMPTS).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if categories and r["category"] not in categories:
            continue
        rows.append(r)
    if limit:
        rows = rows[:limit]
    return rows


def to_openai_tools(catalogue):
    """MCP {name, description, inputSchema} -> OpenAI function-tool format."""
    tools = []
    for s in catalogue:
        params = s.get("inputSchema") or {"type": "object", "properties": {}}
        tools.append({"type": "function", "function": {
            "name": s["name"],
            "description": s.get("description", "")[:1024],
            "parameters": params,
        }})
    return tools


# ── scoring ─────────────────────────────────────────────────────────────────--
def _val_eq(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return str(a).strip().lower() == str(b).strip().lower()
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a) == str(b)


def _is_semantic(key):
    return key.endswith("_resolves_to") or key.startswith("uses_") \
        or key == "building_type_resolves_to"


def _args_ok(crit, bound):
    """Score only literal gold args via fuzzy key match. Returns (ok, n_scored)."""
    literal = {k: v for k, v in crit.items() if not _is_semantic(k)}
    if not literal:
        return None, 0
    ok = 0
    for gk, gv in literal.items():
        gl = gk.lower()
        cands = [v for k, v in bound.items() if gl in k.lower() or k.lower() in gl]
        if any(_val_eq(v, gv) for v in cands):
            ok += 1
    return ok == len(literal), len(literal)


def score(record, called, valid_names):
    """called = list of (tool_name, args_dict). Return outcome dict."""
    names = [n for n, _ in called]
    bad_name = [n for n in names if n not in valid_names]
    behavior = record["expected_behavior"]
    out = {"called": names, "bad_name": bool(bad_name),
           "misroute": False, "overcall": False, "no_call": False,
           "args_ok": None}

    if behavior == "call":
        expected = set(record["expected_tools"])
        routed = any(n in expected for n in names)
        out["no_call"] = (len(names) == 0)
        out["misroute"] = bool(names) and not routed and not bad_name
        # args check against the matching expected call (if any)
        for n, a in called:
            if n in expected:
                out["args_ok"], _ = _args_ok(record["critical_args"], a)
                break
        out["pass"] = routed and not bad_name
    else:  # refuse | clarify  -> correct iff NO tool chosen
        out["overcall"] = len(names) > 0
        out["pass"] = (len(names) == 0)
    return out


# ── model call (one prompt, one trial) ────────────────────────────────────────
# Set once a per-DAY quota (e.g. GitHub Models "150 per 86400s / ByDay") is hit:
# there is no point retrying for ~24 h, so every later call returns instantly and
# the run drains fast with the remaining prompts flagged as api_error (discard them).
_DAY_CAP = {"hit": False, "msg": ""}


def _is_daily_cap(msg: str) -> bool:
    m = msg.lower()
    return "byday" in m or "per 86400" in m or "per day" in m


def call_model(client, model, system, prompt, tools, temperature, retries=4):
    """Rate-limit aware: exponential backoff (4,8,16,32 s) survives a 60 s
    requests-per-minute window. A per-DAY cap aborts the whole run immediately."""
    if _DAY_CAP["hit"]:
        return None, "", "daily-cap-reached (skipped): " + _DAY_CAP["msg"][:120]
    last = None
    for attempt in range(retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=512,
            )
            msg = resp.choices[0].message
            called = []
            for tc in (msg.tool_calls or []):
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except (json.JSONDecodeError, TypeError):
                    args = {"_unparsed": tc.function.arguments}
                called.append((tc.function.name, args))
            return called, (msg.content or ""), None
        except Exception as e:  # noqa: BLE001 — backend-agnostic
            last = str(e)
            if _is_daily_cap(last):                       # 24 h cap → give up now
                _DAY_CAP["hit"], _DAY_CAP["msg"] = True, last
                return None, "", "daily-cap-reached: " + last[:160]
            if attempt == retries:
                break
            wait = min(60, 4 * (2 ** attempt))           # 4, 8, 16, 32
            if any(s in last.lower() for s in ("429", "rate", "limit", "quota")):
                wait = min(90, wait * 2)                  # back off harder on throttle
            time.sleep(wait)
    return None, "", last


# ── aggregate ─────────────────────────────────────────────────────────────────
def aggregate(trials_by_prompt, records_by_id, k):
    """trials_by_prompt[id] = list of outcome dicts (len k)."""
    flat = [o for outs in trials_by_prompt.values() for o in outs]
    n_tr = len(flat)

    def rate(pred, universe=flat):
        u = [o for o in universe if pred(o) is not None]
        hits = [o for o in u if pred(o)]
        return (len(hits) / len(u)) if u else None, len(u)

    # pass^k: every trial for a prompt passed
    passk_hits = sum(1 for outs in trials_by_prompt.values()
                     if outs and all(o["pass"] for o in outs))
    n_prompts = len(trials_by_prompt)

    call_trials = [o for o in flat if records_by_id[o["_id"]]["expected_behavior"] == "call"]
    guard_trials = [o for o in flat if records_by_id[o["_id"]]["expected_behavior"] in ("refuse", "clarify")]

    summary = {
        "n_prompts": n_prompts, "trials_per_prompt": k, "n_trials": n_tr,
        "pass@1": round(sum(o["pass"] for o in flat) / n_tr, 4) if n_tr else None,
        f"pass^{k}": round(passk_hits / n_prompts, 4) if n_prompts else None,
        "bad_name_rate": round(sum(o["bad_name"] for o in flat) / n_tr, 4) if n_tr else None,
        "misroute_rate(call)": round(sum(o["misroute"] for o in call_trials) / len(call_trials), 4) if call_trials else None,
        "no_call_rate(call)": round(sum(o["no_call"] for o in call_trials) / len(call_trials), 4) if call_trials else None,
        "overcall_rate(guard)": round(sum(o["overcall"] for o in guard_trials) / len(guard_trials), 4) if guard_trials else None,
    }

    # per-category pass@1
    by_cat = defaultdict(list)
    for o in flat:
        by_cat[records_by_id[o["_id"]]["category"]].append(o["pass"])
    summary["per_category_pass@1"] = {
        c: round(sum(v) / len(v), 3) for c, v in sorted(by_cat.items())}
    return summary


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    ap.add_argument("--model", required=True, help="model id (e.g. llama-3.3-70b-versatile)")
    ap.add_argument("--base-url", default=None, help="override provider base url")
    ap.add_argument("--api-key-env", default=None, help="override env var holding the key")
    ap.add_argument("--trials", type=int, default=5, help="k trials per prompt (pass^k)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (smoke test)")
    ap.add_argument("--categories", default=None, help="comma-separated category filter")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--system-file", default=None, help="file with an alternate system prompt")
    ap.add_argument("--max-calls", type=int, default=None,
                    help="hard cap on total calls (e.g. 150 to stay under a daily quota)")
    ap.add_argument("--prompts", default=None,
                    help="path to a prompts .jsonl (default: full agent_eval_prompts.jsonl)")
    ap.add_argument("--skip-done", default=None,
                    help="path to a prior results .jsonl; prompt ids already having "
                         "--trials trials there are skipped (resume a cut-off run)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    # Keep Windows awake for the life of this process (powercfg timeouts and
    # Modern Standby otherwise suspend long local runs). Resets on exit.
    if sys.platform == "win32":
        try:
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
            print("[keep-awake] system sleep suppressed for this run")
        except Exception as _e:  # noqa: BLE001
            print(f"[keep-awake] could not set (continuing): {_e}")

    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("pip install openai  (the client speaks to Groq/Ollama/OpenAI alike)")

    base_url, key_env = PROVIDERS[args.provider]
    base_url = args.base_url or base_url
    key_env = args.api_key_env or key_env
    api_key = os.environ.get(key_env, "not-needed-for-local")
    # Per-request timeout: a local backend (e.g. ollama) can drop the model or
    # leave a socket hanging with no response; without a timeout a single stuck
    # call blocks its worker forever and the whole run stalls. With one, the
    # call raises, the backoff in call_model retries, then it is marked
    # api_error and the run continues.
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=180.0)

    system = (Path(args.system_file).read_text(encoding="utf-8")
              if args.system_file else SYSTEM_PROMPT)
    catalogue = json.loads(CATALOGUE.read_text(encoding="utf-8"))
    valid_names = {s["name"] for s in catalogue}
    tools = to_openai_tools(catalogue)
    cats = set(args.categories.split(",")) if args.categories else None
    records = load_prompts(path=args.prompts, limit=args.limit, categories=cats)
    k = args.trials

    if args.skip_done:
        from collections import Counter
        ct, srcs = Counter(), []
        for sd in args.skip_done.split(","):
            p = Path(sd.strip())
            if p.exists():
                srcs.append(p.name)
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        _r = json.loads(l)
                        if not _r.get("api_error"):   # capped/errored rows must re-run
                            ct[_r["id"]] += 1
        skip = {i for i, c in ct.items() if c >= k}   # only ids with a full k trials
        before = len(records)
        records = [r for r in records if r["id"] not in skip]
        print(f"[resume] {','.join(srcs) or '(none)'}: skipping {len(skip)} done prompts; "
              f"{before} -> {len(records)} remain")
    records_by_id = {r["id"]: r for r in records}

    print(f"model={args.model} provider={args.provider} base={base_url} "
          f"prompts={len(records)} trials={k} -> {len(records)*k} calls (no PSHA)")

    # build the (record, trial) work list
    jobs = [(r, t) for r in records for t in range(k)]
    if args.max_calls and len(jobs) > args.max_calls:
        print(f"[budget] capping {len(jobs)} -> {args.max_calls} calls (daily-quota guard)")
        jobs = jobs[:args.max_calls]
    trials_by_prompt = defaultdict(list)
    errors = 0
    done = 0

    def work(job):
        r, t = job
        called, text, err = call_model(client, args.model, system, r["prompt"],
                                        tools, args.temperature)
        if err is not None:
            return r["id"], {"_id": r["id"], "pass": False, "bad_name": False,
                             "misroute": False, "overcall": False, "no_call": True,
                             "args_ok": None, "called": [], "api_error": err}, text
        out = score(r, called, valid_names)
        out["_id"] = r["id"]
        return r["id"], out, text

    results_path = HERE / f"tool_sel_results_{args.provider}_{args.model.replace('/', '_').replace(':', '_')}{('_' + args.tag) if args.tag else ''}.jsonl"
    with open(results_path, "w", encoding="utf-8") as fout, \
            ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        futs = {ex.submit(work, j): j for j in jobs}
        for fut in as_completed(futs):
            pid, out, text = fut.result()
            if out.get("api_error"):
                errors += 1
            trials_by_prompt[pid].append(out)
            rec = records_by_id[pid]
            fout.write(json.dumps({
                "id": pid, "category": rec["category"],
                "behavior": rec["expected_behavior"],
                "expected_tools": rec["expected_tools"],
                "prompt": rec["prompt"],
                "called": out["called"], "pass": out["pass"],
                "bad_name": out["bad_name"], "misroute": out["misroute"],
                "overcall": out["overcall"], "no_call": out["no_call"],
                "args_ok": out["args_ok"], "text": text[:200],
                "api_error": out.get("api_error"),
            }, ensure_ascii=False) + "\n")
            fout.flush()
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(jobs)} calls  (errors={errors})", flush=True)

    summary = aggregate(trials_by_prompt, records_by_id, k)
    summary["model"] = args.model
    summary["provider"] = args.provider
    summary["api_errors"] = errors
    (HERE / (results_path.stem + "_summary.json")).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print(f"SUMMARY  {args.model}  ({args.provider})")
    print("=" * 70)
    for kk in ["n_prompts", "n_trials", "pass@1", f"pass^{k}", "bad_name_rate",
               "misroute_rate(call)", "no_call_rate(call)", "overcall_rate(guard)",
               "api_errors"]:
        print(f"  {kk:24s} {summary.get(kk)}")
    print("  per-category pass@1:")
    for c, v in summary["per_category_pass@1"].items():
        print(f"      {c:14s} {v}")
    print(f"\nper-trial trace : {results_path.name}")
    print(f"summary json    : {results_path.stem}_summary.json")


if __name__ == "__main__":
    main()
