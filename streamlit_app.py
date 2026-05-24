"""streamlit_app.py — ESHM20 / ESRM20 Seismic Hazard & Risk Explorer.

Four full-width pages selectable from the top — Workspace, Chat, Results,
Report — no left sidebar. Workspace exposes every parameter of every tool
through tick-boxes; Chat routes through an LLM (Anthropic or OpenRouter)
with native tool-use; Results replays every output so far; Report
generates a single self-contained HTML.

Launch:
  conda run -p C:\\anaconda3\\envs\\opensees --no-capture-output \\
      streamlit run streamlit_app.py
  (or double-click run_streamlit.bat on Windows)
"""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import streamlit as st

# ----------------------------------------------------------------------
# Path setup + LLM SDK probing
# ----------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

_HAVE_ANTHROPIC = False
_HAVE_OPENAI    = False
try:
    import anthropic
    _HAVE_ANTHROPIC = True
except ImportError:
    pass
try:
    import openai
    _HAVE_OPENAI = True
except ImportError:
    pass


# ----------------------------------------------------------------------
# Page-level config + CSS
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="ESHM20 / ESRM20 Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      /* Hide the default sidebar entirely */
      section[data-testid="stSidebar"] { display: none !important; }
      .block-container { padding-top: 1.2rem !important; padding-bottom: 3rem !important; max-width: 100% !important; }

      /* Top bar / hero */
      .hero {
        background: linear-gradient(135deg, #0a2540 0%, #0072B2 100%);
        color: white;
        padding: 14px 22px;
        border-radius: 10px;
        margin-bottom: 12px;
        animation: fadeUp 0.5s ease-out both;
        display: flex; justify-content: space-between; align-items: center;
      }
      .hero h1 { font-size: 19px !important; font-weight: 600; margin: 0; color: white !important; }
      .hero .meta { font-size: 12px; opacity: 0.9; font-family: monospace; }

      /* Card / panel */
      .fade-card {
        animation: fadeUp 0.4s cubic-bezier(0.2, 0.7, 0.2, 1) both;
        padding: 14px 18px;
        border: 1px solid #d8dde6;
        border-radius: 10px;
        background: linear-gradient(180deg, #ffffff 0%, #fafbfd 100%);
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(20, 30, 50, 0.04);
      }
      @keyframes fadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
      }

      /* Tool tile (workspace) */
      .tool-tile-on {
        border-left: 3px solid #0072B2; padding-left: 10px; margin-bottom: 4px;
        background: #f1f7fb; border-radius: 4px;
      }
      .tool-tile-off {
        border-left: 3px solid #cfd8dc; padding-left: 10px; margin-bottom: 4px;
        opacity: 0.7;
      }

      /* Page-tab radio (top, horizontal) */
      div[role="radiogroup"] > label {
        font-weight: 600; padding: 8px 16px; border-radius: 6px;
        background: #f0f3f8; margin-right: 6px;
      }
      div[role="radiogroup"] > label:hover { background: #d9e3f0; }
      div[role="radiogroup"] > label[data-baseweb="radio"]:has(input:checked) {
        background: #0072B2; color: white;
      }

      /* Tool-call chip */
      .tool-chip {
        display: inline-flex; align-items: center; gap: 6px;
        background: #fff5cf; border: 1px solid #ecd25e; border-radius: 999px;
        padding: 3px 12px; font-family: monospace; font-size: 12px;
        color: #5a4500; margin: 4px 4px 4px 0;
      }
      .tool-chip::before { content: '🔧'; }
      .tool-result-chip {
        display: inline-flex; align-items: center; gap: 6px;
        background: #e3f6e1; border: 1px solid #97c79a; border-radius: 999px;
        padding: 3px 12px; font-family: monospace; font-size: 12px;
        color: #1b5e20; margin: 4px 4px 4px 0;
      }
      .tool-result-chip::before { content: '✓'; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------
# Server bootstrap (cached)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ESHM20 server (one-time, ~10 s)…")
def get_server():
    import server as _server
    from hazard_cache  import cache         as _hazard_cache
    from hazard_kernel import kernel        as _kernel
    from session_store import session_store as _session_store
    _kernel.set_cache(_hazard_cache)
    _kernel.set_session_store(_session_store)
    return _server


@st.cache_data(show_spinner=False)
def get_taxonomies(_v: int = 0) -> dict[str, str]:
    """Fetch building-type aliases. _v is a manual cache buster."""
    s = get_server()
    r = s.TOOLS["list_building_types"]({})
    return {alias: info["taxonomy_GEM"]
            for alias, info in (r.get("building_types") or {}).items()}


@st.cache_data(show_spinner=False)
def get_sa_periods() -> list[float]:
    from config import SA_PERIODS
    return [0.0] + list(SA_PERIODS)


# ----------------------------------------------------------------------
# Cheap memoisers used to keep every rerun snappy
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=4)
def _read_file_bytes(path: str, mtime: float) -> bytes:
    """Read a file's bytes, cached on (path, mtime)."""
    return Path(path).read_bytes()


@st.cache_data(show_spinner=False, max_entries=4)
def _read_file_text(path: str, mtime: float) -> str:
    """Read a file's text, cached on (path, mtime)."""
    return Path(path).read_text(encoding="utf-8")


def _decode_image_once(exec_out: dict) -> bytes | None:
    """Decode `image_b64` once and stash the bytes on the exec_out dict so
    subsequent reruns skip the (potentially MB-sized) base64 round-trip."""
    if "_image_bytes" in exec_out:
        return exec_out["_image_bytes"]
    b64 = exec_out.get("image_b64")
    if not b64:
        return None
    decoded = base64.b64decode(b64)
    exec_out["_image_bytes"] = decoded
    return decoded


# ----------------------------------------------------------------------
# State init + tool dispatch
# ----------------------------------------------------------------------
_DEFAULT_PREFS = {
    "save_to_disk": True,
    "color_mode": "default",
    "palette": "wong",
    "plot_scale": "log-log",
    "auto_report": True,
    "inline_image": True,
    "output_dir": "reports",
}

def _init_state():
    ss = st.session_state
    ss.setdefault("provider", "OpenRouter" if _HAVE_OPENAI else "Anthropic")
    ss.setdefault("api_key", "")
    ss.setdefault("model_anthropic", "claude-sonnet-4-6")
    ss.setdefault("model_openrouter", "meta-llama/llama-3.3-70b-instruct:free")
    ss.setdefault("chat", [])
    ss.setdefault("results", [])
    ss.setdefault("prefs", dict(_DEFAULT_PREFS))
    ss.setdefault("prefs_synced", False)
    ss.setdefault("last_report_path", None)
    ss.setdefault("page", "🏗️ Workspace")
    # Custom GMM state
    ss.setdefault("gmm_mode", "None")
    ss.setdefault("gmm_dict_json", "")
    ss.setdefault("gmm_xml_text", "")
    ss.setdefault("gmm_py_module", "my_gmm")
    ss.setdefault("gmm_py_attr",   "GMM")


def _sync_prefs(server_mod):
    if not st.session_state.prefs_synced:
        server_mod.TOOLS["set_preferences"](st.session_state.prefs)
        st.session_state.prefs_synced = True


def _run_tool(server_mod, name: str, args: dict) -> dict:
    _sync_prefs(server_mod)
    if name not in server_mod.TOOLS:
        out = {"success": False, "error": f"Unknown tool: {name}"}
        out["_dump"] = json.dumps(out, indent=2)
        return out
    try:
        result = server_mod.TOOLS[name](args or {})
    except Exception as e:
        out = {"success": False, "error": f"{type(e).__name__}: {e}",
               "traceback": traceback.format_exc(limit=8)}
        out["_dump"] = json.dumps(out, indent=2)
        return out
    image_b64 = None
    if isinstance(result, dict):
        images = result.pop("_mcp_images", None) or []
        if images and isinstance(images[0], dict) and "data" in images[0]:
            image_b64 = images[0]["data"]
    # Dump once now (inside the existing st.spinner) so every later
    # rerender of this result is cheap.
    return {"json": result, "image_b64": image_b64,
            "_dump": json.dumps(result, indent=2, default=str)}


# ----------------------------------------------------------------------
# LLM tool-use loops (Anthropic + OpenAI-compat)
# ----------------------------------------------------------------------
SYSTEM_PROMPT = """You are an expert assistant for European Seismic Hazard (ESHM20) and Risk (ESRM20) analysis, embedded in a Streamlit interface.

You have access to 25 typed tools wrapping a validated OpenQuake-based engine. Use them to answer the user's question — never invent numerical answers yourself. When the Workspace tab dispatches tools directly, you are not invoked. When the user types in the Chat tab, you choose tool(s) and call them.

Conventions:
- Pass `city` + optional `country` to compute_* tools (built-in geocoder).
- Round numerical answers to a sensible number of digits in prose.
- State data sources (ESHM20 / ESRM20 / OpenQuake / Kotha 2020 / etc).
- If a tool returns `success: false`, surface the error and suggest a fix.
- The first call at a fresh site can take 30-600 s (PSHA); subsequent calls hit cache.
- Plots are rendered automatically — don't repeat them textually.
"""


_TOOLS_ANTHROPIC_CACHE: list[dict] | None = None
_TOOLS_OPENAI_CACHE:    list[dict] | None = None


def tools_for_anthropic(server_mod) -> list[dict]:
    global _TOOLS_ANTHROPIC_CACHE
    if _TOOLS_ANTHROPIC_CACHE is None:
        _TOOLS_ANTHROPIC_CACHE = [
            {"name": s["name"], "description": s.get("description", ""),
             "input_schema": s.get("inputSchema", {"type": "object", "properties": {}})}
            for s in server_mod.TOOL_SCHEMAS
        ]
    return _TOOLS_ANTHROPIC_CACHE


def tools_for_openai(server_mod) -> list[dict]:
    global _TOOLS_OPENAI_CACHE
    if _TOOLS_OPENAI_CACHE is None:
        _TOOLS_OPENAI_CACHE = [
            {"type": "function",
             "function": {"name": s["name"],
                          "description": s.get("description", ""),
                          "parameters": s.get("inputSchema", {"type": "object", "properties": {}})}}
            for s in server_mod.TOOL_SCHEMAS
        ]
    return _TOOLS_OPENAI_CACHE


def _openai_loop(server_mod, client, user_prompt: str, *,
                 model: str, max_iters: int = 8,
                 status_placeholder=None) -> tuple[str, list]:
    tools = tools_for_openai(server_mod)
    messages = list(st.session_state.chat)
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    messages.append({"role": "user", "content": user_prompt})

    side_effects, final_text = [], ""
    for it in range(max_iters):
        if status_placeholder:
            status_placeholder.markdown(
                f"<span style='color:#5a626c;font-size:13px;'>💭 Thinking… (turn {it+1}/{max_iters})</span>",
                unsafe_allow_html=True)
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=tools,
                tool_choice="auto", temperature=0.3, max_tokens=4096)
        except Exception as e:
            msg = str(e)
            # Friendlier message when the upstream free pool is empty
            if "insufficient_quota" in msg or "402" in msg or "Out of credits" in msg:
                msg = (
                    f"The upstream provider for `{model}` is out of free-tier "
                    f"credits right now. This is NOT your account quota — it's "
                    f"the model host's pool. Switch model from the top bar "
                    f"(try `meta-llama/llama-3.3-70b-instruct:free` or any "
                    f"other quick-pick), or top up at https://openrouter.ai/credits.\n\n"
                    f"Original error: {msg[:300]}"
                )
            return f"❌ {msg}", side_effects

        choice = resp.choices[0]
        msg, finish = choice.message, choice.finish_reason
        tool_calls = msg.tool_calls or []
        if (msg.content or "").strip():
            final_text = msg.content.strip()

        if not tool_calls or finish == "stop":
            messages.append({"role": "assistant", "content": msg.content or ""})
            break

        messages.append({
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        })
        for tc in tool_calls:
            name = tc.function.name
            try: args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError: args = {}
            if status_placeholder:
                status_placeholder.markdown(
                    f"<span style='color:#0277bd;font-size:13px;'>🔧 Calling <code>{name}</code>…</span>",
                    unsafe_allow_html=True)
            with st.spinner(f"Running {name}…"):
                exec_out = _run_tool(server_mod, name, args)
            side_effects.append((name, args, exec_out))
            dump = exec_out.get("_dump") or json.dumps(
                exec_out.get("json", exec_out), default=str, indent=2)
            messages.append({
                "role": "tool", "tool_call_id": tc.id,
                "content": dump[:60000],
            })

    st.session_state.chat = messages
    if status_placeholder: status_placeholder.empty()
    return final_text or "(no text response)", side_effects


def _anthropic_loop(server_mod, client, user_prompt: str, *,
                    model: str, max_iters: int = 8,
                    status_placeholder=None) -> tuple[str, list]:
    tools = tools_for_anthropic(server_mod)
    messages = list(st.session_state.chat)
    messages.append({"role": "user", "content": user_prompt})

    side_effects, final_text = [], ""
    for it in range(max_iters):
        if status_placeholder:
            status_placeholder.markdown(
                f"<span style='color:#5a626c;font-size:13px;'>💭 Thinking… (turn {it+1}/{max_iters})</span>",
                unsafe_allow_html=True)
        try:
            response = client.messages.create(
                model=model, max_tokens=4096,
                system=SYSTEM_PROMPT, tools=tools, messages=messages)
        except Exception as e:
            return f"❌ {type(e).__name__}: {e}", side_effects

        tool_uses, text_parts = [], []
        for blk in response.content:
            t = getattr(blk, "type", None)
            if t == "tool_use": tool_uses.append(blk)
            elif t == "text":   text_parts.append(blk.text)
        if "\n".join(text_parts).strip(): final_text = "\n".join(text_parts).strip()

        if not tool_uses or response.stop_reason == "end_turn":
            break

        messages.append({"role": "assistant", "content": response.content})
        results_blocks = []
        for tu in tool_uses:
            if status_placeholder:
                status_placeholder.markdown(
                    f"<span style='color:#0277bd;font-size:13px;'>🔧 Calling <code>{tu.name}</code>…</span>",
                    unsafe_allow_html=True)
            with st.spinner(f"Running {tu.name}…"):
                exec_out = _run_tool(server_mod, tu.name, dict(tu.input or {}))
            side_effects.append((tu.name, dict(tu.input or {}), exec_out))
            dump = exec_out.get("_dump") or json.dumps(
                exec_out.get("json", exec_out), default=str, indent=2)
            results_blocks.append({
                "type": "tool_result", "tool_use_id": tu.id,
                "content": dump[:60000],
            })
        messages.append({"role": "user", "content": results_blocks})

    st.session_state.chat = messages
    if status_placeholder: status_placeholder.empty()
    return final_text or "(no text response)", side_effects


def _dispatch_llm(server_mod, user_prompt: str, status_placeholder):
    if st.session_state.provider == "OpenRouter":
        client = openai.OpenAI(
            api_key=st.session_state.api_key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={"HTTP-Referer": "https://github.com/your-org/eshm20-mcp",
                             "X-Title": "ESHM20 MCP Explorer"})
        return _openai_loop(server_mod, client, user_prompt,
                            model=st.session_state.model_openrouter,
                            status_placeholder=status_placeholder)
    else:
        client = anthropic.Anthropic(api_key=st.session_state.api_key)
        return _anthropic_loop(server_mod, client, user_prompt,
                               model=st.session_state.model_anthropic,
                               status_placeholder=status_placeholder)


# ----------------------------------------------------------------------
# Result rendering
# ----------------------------------------------------------------------
def _headline(res: Any) -> str:
    if not isinstance(res, dict): return ""
    parts = []
    if "bedrock" in res and isinstance(res["bedrock"], dict):
        pga = res["bedrock"].get("PGA_g")
        if pga is not None: parts.append(f"**Bedrock PGA = {pga:.4f} g**")
    if "surface" in res and isinstance(res["surface"], dict):
        pga = res["surface"].get("PGA_g")
        if pga is not None: parts.append(f"Surface PGA = {pga:.4f} g")
    if res.get("AAL_loss_ratio") is not None:
        parts.append(f"AAL = {float(res['AAL_loss_ratio']):.4%}")
    if res.get("AAL_persons") is not None:
        parts.append(f"AAL = {float(res['AAL_persons']):.4f} persons/yr")
    if res.get("AAL_reduction_pct") is not None:
        parts.append(f"Retrofit reduction = {res['AAL_reduction_pct']}%")
    if isinstance(res.get("P_in_state"), dict):
        comp = res["P_in_state"].get("complete")
        if comp is not None: parts.append(f"P(complete) = {comp:.4f}")
    return "  ·  ".join(parts)


def _render_result_card(tool_name: str, args: dict, exec_out: dict):
    res = exec_out.get("json", exec_out)
    short_args = ", ".join(f"{k}={v!r}" for k, v in list(args.items())[:4])
    if len(args) > 4: short_args += ", …"
    st.markdown(
        f"<div class='fade-card'>"
        f"<div style='font-family:monospace;font-size:12.5px;color:#0072B2;margin-bottom:6px;'>"
        f"🔧 {tool_name}({short_args})"
        f"</div></div>", unsafe_allow_html=True)
    img_bytes = _decode_image_once(exec_out)
    if img_bytes is not None:
        st.image(img_bytes, use_container_width=True)
    if isinstance(res, dict) and res.get("success") is False:
        st.error(res.get("error", "tool returned success=false"))
        if res.get("traceback"):
            with st.expander("traceback"): st.code(res["traceback"], language="text")
        return
    hd = _headline(res)
    if hd: st.markdown(hd)
    with st.expander("Raw JSON output"):
        dump = exec_out.get("_dump") or json.dumps(res, indent=2, default=str)
        st.code(dump[:25000], language="json")


# ----------------------------------------------------------------------
# Custom-GMM parser
# ----------------------------------------------------------------------
def _build_gmpe_override() -> Any | None:
    """Translate the workspace's Custom GMM selection into a value
    accepted by `gmpe_override`. Returns None if mode == 'None'.

    Cached per-session: the (re-)parse / re-import only fires when the
    relevant inputs change, so unrelated reruns (ticking a checkbox,
    moving a slider) no longer reload the user's Python module on disk."""
    ss   = st.session_state
    mode = ss.gmm_mode
    if mode == "None":
        return None

    if mode == "OQ dict":
        key = ("OQ dict", ss.gmm_dict_json or "")
    elif mode == "XML":
        key = ("XML", ss.gmm_xml_text or "")
    elif mode == "Python module":
        modname = _normalise_module_name(ss.gmm_py_module or "")
        attr    = (ss.gmm_py_attr or "GMM").strip()
        # Track the file mtime so on-disk edits invalidate the cache —
        # the user can still "edit my_gmm.py and rerun" without clicking
        # the explicit test-import button.
        mtime = 0.0
        if modname:
            cand = _HERE / (modname.replace(".", "/") + ".py")
            if cand.exists():
                try:
                    mtime = cand.stat().st_mtime
                except OSError:
                    mtime = 0.0
        key = ("Python module", modname, attr, mtime)
    else:
        return None

    if ss.get("_gmm_cache_key") != key:
        value, error = _resolve_gmm_override(mode)
        ss._gmm_cache_key     = key
        ss._gmm_cached_value  = value
        ss._gmm_cached_error  = error

    err = ss.get("_gmm_cached_error")
    if err:
        st.error(err)
    return ss.get("_gmm_cached_value")


def _resolve_gmm_override(mode: str) -> tuple[Any | None, str | None]:
    """Actually parse / import the GMM override. Returns (value, error)."""
    ss = st.session_state
    if mode == "OQ dict":
        text = (ss.gmm_dict_json or "").strip()
        if not text:
            return None, None
        try:
            return json.loads(text), None
        except json.JSONDecodeError as e:
            return None, f"Custom-GMM dict is not valid JSON: {e}"
    if mode == "XML":
        text = (ss.gmm_xml_text or "").strip()
        if not text:
            return None, None
        return text, None  # the loader will parse <logicTree> string directly
    if mode == "Python module":
        modname = _normalise_module_name(ss.gmm_py_module or "")
        attr    = (ss.gmm_py_attr or "GMM").strip()
        if not modname:
            return None, None
        try:
            import importlib, sys as _sys
            # Make sure the project folder is on sys.path (it is, via _HERE)
            if str(_HERE) not in _sys.path:
                _sys.path.insert(0, str(_HERE))
            # Force a fresh import so the user can edit my_gmm.py and re-run
            if modname in _sys.modules:
                importlib.reload(_sys.modules[modname])
            mod = importlib.import_module(modname)
            if not hasattr(mod, attr):
                return None, (f"Module `{modname}` has no attribute `{attr}`. "
                              f"Check the module exposes `{attr} = UserGMM(...)`.")
            return getattr(mod, attr), None
        except ModuleNotFoundError as e:
            return None, (
                f"Could not import `{modname}`: {e}.  "
                f"Tip: type just the file name **without `.py`** "
                f"(e.g. `my_gmm`, not `my_gmm.py`).  The file must sit in "
                f"the project folder next to `server.py`."
            )
        except Exception as e:
            return None, (f"Could not import `{modname}.{attr}`: "
                          f"{type(e).__name__}: {e}")
    return None, None


def _normalise_module_name(raw: str) -> str:
    """Tolerate common user typos: trailing `.py`, slashes, whitespace."""
    s = (raw or "").strip().strip("/").strip("\\")
    # Strip trailing extensions
    for ext in (".py", ".PY"):
        if s.endswith(ext):
            s = s[: -len(ext)]
    # Convert path separators in a relative path to dotted module
    s = s.replace("/", ".").replace("\\", ".")
    return s


# ----------------------------------------------------------------------
# Top bar
# ----------------------------------------------------------------------
def _topbar(server_mod):
    n_results = len(st.session_state.results)
    chat_turns = len([m for m in st.session_state.chat
                       if m.get("role") in ("user", "assistant")])
    st.markdown(
        f"<div class='hero'>"
        f"  <h1>🌍 ESHM20 / ESRM20 — Seismic Hazard &amp; Risk Explorer</h1>"
        f"  <div class='meta'>{len(server_mod.TOOLS)} tools  ·  "
        f"{n_results} results  ·  {chat_turns} chat turns</div>"
        f"</div>", unsafe_allow_html=True)

    # API + provider row
    c1, c2, c3 = st.columns([1.2, 2.5, 2.5])
    with c1:
        provider_options = []
        if _HAVE_OPENAI:    provider_options.append("OpenRouter")
        if _HAVE_ANTHROPIC: provider_options.append("Anthropic")
        if not provider_options:
            st.error("Install `openai` or `anthropic`: conda install -n opensees -c conda-forge openai anthropic")
            st.stop()
        st.session_state.provider = st.selectbox(
            "Provider", provider_options,
            index=provider_options.index(st.session_state.provider)
                  if st.session_state.provider in provider_options else 0)
    with c2:
        sub_key, sub_clear = st.columns([6, 1])
        with sub_key:
            env_key = (os.environ.get("OPENROUTER_API_KEY", "")
                        if st.session_state.provider == "OpenRouter"
                        else os.environ.get("ANTHROPIC_API_KEY", ""))
            key = st.text_input(
                f"{st.session_state.provider} API key",
                value=st.session_state.api_key or env_key, type="password",
                help=("Key lives only in this server's RAM. Closing the launcher "
                      "window wipes it; the 🗑️ button clears it immediately. "
                      + ("OpenRouter: https://openrouter.ai/keys (starts with sk-or-)."
                         if st.session_state.provider == "OpenRouter"
                         else "Anthropic: https://console.anthropic.com/")))
            if key and key != st.session_state.api_key:
                st.session_state.api_key = key
        with sub_clear:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🗑️", help="Clear the stored API key from this session",
                          key="clear_api"):
                st.session_state.api_key = ""
                # Also forget any env-derived fallback for this session
                if "OPENROUTER_API_KEY" in os.environ:
                    del os.environ["OPENROUTER_API_KEY"]
                if "ANTHROPIC_API_KEY" in os.environ:
                    del os.environ["ANTHROPIC_API_KEY"]
                st.rerun()
    with c3:
        if st.session_state.provider == "OpenRouter":
            # Widget bound directly to the canonical state key so quick-pick
            # buttons can update it via on_click callbacks (fired BEFORE the
            # widget is re-instantiated on the next rerun).
            st.text_input(
                "Model id", key="model_openrouter",
                help="Tool-capable free models — see the quick-pick row below. "
                     "If a model returns 402 'Out of credits', the upstream provider "
                     "ran dry — switch to a different one with one click.")
        else:
            st.session_state.model_anthropic = st.selectbox(
                "Model", ["claude-sonnet-4-6", "claude-opus-4-7", "claude-haiku-4-5-20251001"],
                index=0)

    # Quick-pick row of reliable free tool-capable models (OpenRouter only)
    if st.session_state.provider == "OpenRouter":
        qp = st.columns(6)
        QUICK_PICKS = [
            ("Llama 3.3 70B", "meta-llama/llama-3.3-70b-instruct:free"),
            ("Qwen 3 Coder",  "qwen/qwen3-coder:free"),
            ("Qwen 3 80B",    "qwen/qwen3-next-80b-a3b-instruct:free"),
            ("GPT-OSS 120B",  "openai/gpt-oss-120b:free"),
            ("GLM 4.5 Air",   "z-ai/glm-4.5-air:free"),
            ("DeepSeek V4F",  "deepseek/deepseek-v4-flash:free"),
        ]
        def _set_openrouter_model(mid: str):
            # Runs BEFORE the next script execution → widget reads new value.
            st.session_state["model_openrouter"] = mid

        for col, (label, mid) in zip(qp, QUICK_PICKS):
            with col:
                is_active = st.session_state.model_openrouter == mid
                st.button(
                    ("✓ " if is_active else "") + label,
                    key=f"qp_{mid}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    help=mid,
                    on_click=_set_openrouter_model,
                    args=(mid,),
                )


# ----------------------------------------------------------------------
# Workspace page — tool tickboxes with per-tool parameter expanders
# ----------------------------------------------------------------------
def _site_section(default_city="Paris", default_country="France"):
    """Shared site widgets. Returns the shared args dict."""
    with st.expander("🏙️ Site & shared parameters", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            city    = st.text_input("City", value=default_city, key="site_city")
            country = st.text_input("Country (optional)", value=default_country, key="site_country")
            lat     = st.number_input("Latitude (override; 0 = use geocoder)",
                                       value=0.0, format="%.4f", key="site_lat")
            lon     = st.number_input("Longitude (override; 0 = use geocoder)",
                                       value=0.0, format="%.4f", key="site_lon")
        with c2:
            return_period = st.select_slider(
                "Return period (yr)",
                options=[50, 100, 200, 475, 975, 2475, 4975],
                value=475, key="site_rp")
            site_vs30 = st.number_input(
                "Site Vs30 (m/s; 0 = USGS auto)",
                value=0.0, step=10.0, key="site_vs30",
                help="Leave 0 to auto-fetch the USGS Heath et al. 2020 mosaic value.")
            site_class_options = ["", "A", "B", "C", "D", "E"]
            site_class = st.selectbox(
                "EC8 site class (used by design_spectrum, estimate_loss)",
                site_class_options, index=0, key="site_class",
                help="A=rock/800, B=560, C=270, D=150, E=100 m/s.")

        with st.expander("Advanced PSHA settings", expanded=False):
            c3, c4 = st.columns(2)
            with c3:
                n_asm = st.slider("n_asm (top ASM branches)", 1, 6, 3, key="adv_n_asm")
                n_fsm = st.slider("n_fsm (top FSM branches)", 1, 6, 2, key="adv_n_fsm")
            with c4:
                gmpe_mode = st.radio(
                    "GMPE mode",
                    ["1 (central)", "3 (Gauss-Hermite mean)"],
                    index=0, horizontal=True, key="adv_gmpe_mode")
                gmpe_mode_val = "1" if gmpe_mode.startswith("1") else "3"
                st.caption("Mode 1 picks the highest-weight branch per TRT. "
                            "Mode 3 weighted-averages the central 3 (Gauss-Hermite).")
    shared = {
        "city": city.strip(),
        "country": country.strip(),
        "return_period": int(return_period),
        "n_asm": int(n_asm),
        "n_fsm": int(n_fsm),
        "gmpe_mode": gmpe_mode_val,
    }
    if lat != 0.0: shared["latitude"]  = float(lat)
    if lon != 0.0: shared["longitude"] = float(lon)
    if site_vs30 > 0: shared["site_vs30"] = float(site_vs30)
    if site_class:   shared["site_class"] = site_class
    return shared


_DEFAULT_GMM_DICT_EXAMPLE = """{
  "Shallow Default": [
    {"model": "AkkarEtAlRjb2014", "weight": 0.5},
    {"model": "BindiEtAl2014Rjb", "weight": 0.5}
  ],
  "Non-Subduction Deep": [
    {"model": "ManeaEtAl2021",    "weight": 1.0}
  ]
}"""

_DEFAULT_GMM_XML_EXAMPLE = """<?xml version="1.0" encoding="utf-8"?>
<nrml xmlns="http://openquake.org/xmlns/nrml/0.5">
  <logicTree logicTreeID="UserSupplied">

    <logicTreeBranchSet
        applyToTectonicRegionType="Shallow Default"
        branchSetID="user_shallow"
        uncertaintyType="gmpeModel">
      <logicTreeBranch branchID="akkar2014">
        <uncertaintyModel>AkkarEtAlRjb2014</uncertaintyModel>
        <uncertaintyWeight>1.0</uncertaintyWeight>
      </logicTreeBranch>
    </logicTreeBranchSet>

    <logicTreeBranchSet
        applyToTectonicRegionType="Non-Subduction Deep"
        branchSetID="user_vrancea"
        uncertaintyType="gmpeModel">
      <logicTreeBranch branchID="manea2021">
        <uncertaintyModel>ManeaEtAl2021</uncertaintyModel>
        <uncertaintyWeight>1.0</uncertaintyWeight>
      </logicTreeBranch>
    </logicTreeBranchSet>

  </logicTree>
</nrml>"""


def _gmm_section():
    """Custom GMM section. Updates st.session_state.gmm_*."""
    with st.expander("🧪 Custom ground-motion model per TRT", expanded=False):
        st.markdown(
            "**Replace the ESHM20 ground-motion logic tree on any subset of "
            "the six tectonic region types (TRTs).** Branches you don't list "
            "keep their ESHM20 defaults — there is no single-model-for-everything path."
        )
        # Inline download link to the full PDF guide
        guide_path = Path(__file__).resolve().parent / "CUSTOM_GMM_GUIDE.pdf"
        if guide_path.exists():
            c_dl, c_help = st.columns([1, 4])
            with c_dl:
                st.download_button(
                    "📘 Download guide (PDF)",
                    data=guide_path.read_bytes(),
                    file_name=guide_path.name,
                    mime="application/pdf",
                    use_container_width=True,
                    help="Full step-by-step PDF guide on writing a custom GMM "
                         "(analytic, tabular, or machine-learning).",
                )
            with c_help:
                st.caption(
                    "📘 **CUSTOM_GMM_GUIDE.pdf** covers the predict() contract, "
                    "units, file layout, sample MLP example with sklearn, "
                    "per-TRT mixing, validation checklist, and common mistakes."
                )
        with st.expander("Reference: TRT names + which OpenQuake GMMs work for each",
                          expanded=False):
            st.markdown("""
| TRT name (exact string) | Where it applies in Europe | Typical OpenQuake GMM class names |
|---|---|---|
| `Shallow Default` | Most of continental Europe (active shallow crust) | `AkkarEtAlRjb2014`, `BindiEtAl2014Rjb`, `CauzziEtAl2014`, `BooreEtAl2014`, `KothaEtAl2020ESHM20` |
| `Craton` | N. Germany, Scandinavia, Baltic states, Russian Plain | `ESHM20Craton`, `AtkinsonBoore2006Modified2011` |
| `Subduction Interface` | Hellenic and Calabrian arc megathrusts | `BCHydroESHM20SInter`, `AbrahamsonEtAl2015SInter`, `ParkerEtAl2020SInter` |
| `Subduction Inslab` | Intermediate-depth Hellenic seismicity | `BCHydroESHM20SSlab`, `AbrahamsonEtAl2015SSlab` |
| `Non-Subduction Deep` | Vrancea zone (Romania / Moldova) — controls Bucharest, Chișinău | `BCHydroESHM20SSlab` (ESHM20 default), `ManeaEtAl2021` (region-specific, recommended) |
| `Volcanic` | Southern Italy (Etna, Aeolian), Iceland rifts | `LanzanoLuzi2019shallow`, `FaccioliEtAl2010` |

Any class registered in `openquake.hazardlib.gsim` is accepted; check `list_gmpes` for the full active list at your site. Weights per TRT auto-normalise to 1.0.
            """)

        st.markdown(
            "**Which mode should I pick?**  Use the matrix below:"
        )
        st.markdown("""
| Where does your model live? | Pick this mode |
|---|---|
| Already part of OpenQuake (one of ~947 classes like `AkkarEtAlRjb2014`, `ManeaEtAl2021`, `KothaEtAl2020ESHM20`) | **OQ dict** (or XML if you have a `<logicTree>` file) |
| Your own Python file in the project folder (e.g., trained sklearn / XGBoost / Keras / PyTorch model wrapped in `UserGMM`) | **Python module** |
| You don't have a custom model — just want ESHM20 defaults | **None** |
""")
        _MODES = ["None", "OQ dict", "XML", "Python module"]
        st.session_state.gmm_mode = st.radio(
            "Source",
            _MODES,
            index=_MODES.index(st.session_state.gmm_mode)
                  if st.session_state.gmm_mode in _MODES else 0,
            horizontal=True, key="gmm_mode_radio",
            help=("None = use ESHM20 default LT. "
                  "OQ dict = JSON {TRT: [{model, weight}, …]} keyed by TRT, "
                  "where `model` is an OpenQuake CLASS NAME (not a file path). "
                  "XML = upload an OpenQuake <logicTree> file. "
                  "Python module = import a UserGMM object from a .py file "
                  "you placed in the project folder."))

        if st.session_state.gmm_mode == "OQ dict":
            st.markdown(
                "**Dict format:** one entry per TRT you want to replace. "
                "Each entry is a list of `{\"model\": class_name, \"weight\": w}` "
                "items; weights normalise to 1.0 per TRT. Omitting a TRT leaves "
                "ESHM20's default branches in place."
            )
            c1, c2 = st.columns([1, 1])
            with c1:
                if st.button("Load example: Akkar (shallow) + Manea (Vrancea)",
                              key="gmm_load_example", use_container_width=True):
                    st.session_state["gmm_dict_box"] = _DEFAULT_GMM_DICT_EXAMPLE
                    st.session_state["gmm_dict_json"] = _DEFAULT_GMM_DICT_EXAMPLE
                    st.rerun()
            with c2:
                if st.button("Clear dict",
                              key="gmm_clear_dict", use_container_width=True):
                    st.session_state["gmm_dict_box"] = ""
                    st.session_state["gmm_dict_json"] = ""
                    st.rerun()
            current = st.session_state.gmm_dict_json or _DEFAULT_GMM_DICT_EXAMPLE
            st.session_state.gmm_dict_json = st.text_area(
                "GMM logic-tree dict (JSON)  —  edit freely",
                value=current,
                height=240, key="gmm_dict_box",
                help="Keys must be exact TRT strings from the table above. "
                     "Values are lists of {model, weight} pairs.")

        elif st.session_state.gmm_mode == "XML":
            st.markdown(
                "**XML format:** an OpenQuake `<logicTree>` document. Each "
                "`<logicTreeBranchSet>` declares which TRT it replaces via "
                "`applyToTectonicRegionType=\"...\"` — so a single XML can "
                "override one TRT, several, or all six. TRTs not mentioned "
                "keep their ESHM20 defaults."
            )
            c1, c2 = st.columns([1, 1])
            with c1:
                if st.button("Load example: shallow + Vrancea XML",
                              key="gmm_load_xml_example", use_container_width=True):
                    st.session_state["gmm_xml_box"] = _DEFAULT_GMM_XML_EXAMPLE
                    st.session_state["gmm_xml_text"] = _DEFAULT_GMM_XML_EXAMPLE
                    st.rerun()
            with c2:
                if st.button("Clear XML", key="gmm_clear_xml", use_container_width=True):
                    st.session_state["gmm_xml_box"] = ""
                    st.session_state["gmm_xml_text"] = ""
                    st.rerun()

            up = st.file_uploader("Upload OQ <logicTree> XML", type=["xml"],
                                   key="gmm_xml_upload")
            if up is not None:
                txt = up.read().decode("utf-8", errors="replace")
                st.session_state["gmm_xml_box"] = txt
                st.session_state["gmm_xml_text"] = txt
                st.rerun()
            current = st.session_state.gmm_xml_text or ""
            st.session_state.gmm_xml_text = st.text_area(
                "Or paste/edit XML here", value=current,
                height=260, key="gmm_xml_box",
                help="Each <logicTreeBranchSet applyToTectonicRegionType=\"...\"> "
                     "block targets one TRT.")
            # Preview which TRTs the XML will override
            if st.session_state.gmm_xml_text:
                import re as _re
                trts = _re.findall(
                    r'applyToTectonicRegionType\s*=\s*"([^"]+)"',
                    st.session_state.gmm_xml_text)
                if trts:
                    st.caption(f"📌 This XML will override the following TRT(s): "
                                + "  ·  ".join(f"`{t}`" for t in trts)
                                + ".  TRTs not listed keep ESHM20 defaults.")
                else:
                    st.caption("⚠️ No `applyToTectonicRegionType` attributes "
                                "detected — the XML may not target any TRT.")

        elif st.session_state.gmm_mode == "Python module":
            st.markdown(
                "**Python module mode** lets you plug in your own model — an "
                "sklearn / XGBoost / Keras / PyTorch regressor, an analytic "
                "function, or anything else wrapped in a `UserGMM`. The "
                "MCP server imports the module and reads the named attribute "
                "as the override. See the **CUSTOM_GMM_GUIDE.pdf** above for "
                "the full recipe."
            )
            st.markdown(
                "**Quick prerequisites (one time, no UI):**"
            )
            st.markdown("""
1. Save your model file as `my_gmm.py` next to `server.py` (project root).
2. Inside, expose a `UserGMM` object at module level, e.g.:
   ```python
   from user_gmpe import UserGMM, from_ml_predictor
   import joblib, math
   _MODEL = joblib.load("my_mlp_gmm.joblib")
   GMM = from_ml_predictor(_MODEL,
       feature_fn = lambda M, Rj, Rr, Vs, T: [M, math.log(Rj+5), math.log(max(Vs,100)), T],
       sigma_lnSa = 0.60, name = "MyMLP_v1", trt = "Shallow Default")
   ```
3. Type the module name + attribute name below.
""")
            c1, c2 = st.columns(2)
            with c1:
                st.session_state.gmm_py_module = st.text_input(
                    "Python module (file name without .py)",
                    value=st.session_state.gmm_py_module or "my_gmm",
                    key="gmm_py_module_box",
                    help="e.g. `my_gmm` if your file is `my_gmm.py` in the "
                         "project root. Dotted paths like `subpkg.my_gmm` "
                         "also work.")
            with c2:
                st.session_state.gmm_py_attr = st.text_input(
                    "Attribute name (the UserGMM object inside the module)",
                    value=st.session_state.gmm_py_attr or "GMM",
                    key="gmm_py_attr_box",
                    help="The variable name your module assigns the UserGMM to, "
                         "e.g. `GMM = UserGMM(...)` ⇒ enter `GMM` here.")

            # Live validation — try the import and report
            if st.session_state.gmm_py_module:
                test_btn = st.button("🔎 Test import now", key="gmm_test_import",
                                      use_container_width=False)
                if test_btn:
                    try:
                        import importlib, sys as _sys
                        if str(_HERE) not in _sys.path:
                            _sys.path.insert(0, str(_HERE))
                        modname = st.session_state.gmm_py_module.strip()
                        attr    = (st.session_state.gmm_py_attr or "GMM").strip()
                        if modname in _sys.modules:
                            importlib.reload(_sys.modules[modname])
                        mod = importlib.import_module(modname)
                        if not hasattr(mod, attr):
                            st.error(f"Imported `{modname}` OK, but it has "
                                      f"no attribute `{attr}`. Available "
                                      f"top-level names: "
                                      f"{[n for n in dir(mod) if not n.startswith('_')][:12]}")
                        else:
                            obj = getattr(mod, attr)
                            cls_name = type(obj).__name__
                            trt = getattr(obj, "trt", "(unknown)")
                            st.success(
                                f"✓ Imported `{modname}.{attr}` — type "
                                f"`{cls_name}`, declared TRT: `{trt}`. "
                                "Ready to use as `gmpe_override`.")
                    except Exception as e:
                        st.error(f"Import failed: {type(e).__name__}: {e}")


def _output_prefs_section():
    with st.expander("⚙️ Output preferences (plots + reports)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.session_state.prefs["color_mode"] = st.selectbox(
                "Colour mode",
                ["default", "cvd_safe", "deuteranopia", "protanopia", "tritanopia", "monochrome"],
                index=["default", "cvd_safe", "deuteranopia", "protanopia", "tritanopia", "monochrome"]
                .index(st.session_state.prefs["color_mode"]), key="op_color_mode")
        with c2:
            st.session_state.prefs["palette"] = st.selectbox(
                "Palette", ["wong", "ibm", "viridis", "cividis", "tab10"],
                index=["wong", "ibm", "viridis", "cividis", "tab10"]
                .index(st.session_state.prefs["palette"]), key="op_palette")
        with c3:
            st.session_state.prefs["plot_scale"] = st.selectbox(
                "Plot scale", ["log-log", "lin-log", "lin-lin"],
                index=["log-log", "lin-log", "lin-lin"]
                .index(st.session_state.prefs["plot_scale"]), key="op_scale")
        c4, c5, c6 = st.columns(3)
        with c4:
            st.session_state.prefs["save_to_disk"] = st.checkbox(
                "Save plots to disk", value=st.session_state.prefs["save_to_disk"], key="op_save")
        with c5:
            st.session_state.prefs["inline_image"] = st.checkbox(
                "Embed inline in chat",
                value=st.session_state.prefs["inline_image"], key="op_inline")
        with c6:
            st.session_state.prefs["auto_report"] = st.checkbox(
                "Auto-accumulate HTML report",
                value=st.session_state.prefs["auto_report"], key="op_report")
        st.session_state.prefs["output_dir"] = st.text_input(
            "Output dir (relative or absolute path)",
            value=st.session_state.prefs["output_dir"], key="op_outdir")
        # On change, mark prefs to re-sync
        st.session_state.prefs_synced = False


# ---- Per-tool parameter blocks ---------------------------------------
def _tool_block(label: str, key: str, description: str = "") -> bool:
    """Tick-box for one tool. Returns True if enabled."""
    on = st.checkbox(label, key=f"chk_{key}")
    if description:
        st.caption(description)
    return on


def _tax_picker(label: str, key: str, default: str = "RC_midrise") -> str:
    """Building-type picker: alias dropdown + free-text fallback."""
    aliases = list(get_taxonomies().keys())
    c1, c2 = st.columns([2, 3])
    with c1:
        pick = st.selectbox(label, ["(use custom)"] + aliases,
                             index=(aliases.index(default) + 1) if default in aliases else 0,
                             key=f"{key}_alias")
    with c2:
        custom = st.text_input(
            "or custom GEM taxonomy",
            value="" if pick != "(use custom)" else "CR-LFINF-CDM-0H4",
            key=f"{key}_custom",
            help="Any ESRM20 GEM taxonomy string, e.g. CR-LFINF-CDM-0H4 or MUR-CL99-LWAL-DNO-H2.")
    return custom.strip() if pick == "(use custom)" else pick


def _workspace_tools(shared: dict, gmm_override) -> list[tuple[str, dict]]:
    """Render every tool block. Return a list of (tool_name, args) to run."""
    queued: list[tuple[str, dict]] = []

    # ---- Hazard tools ----
    st.markdown("### 🌐 Hazard")
    with st.container():
        on = _tool_block("compute_hazard — PGA at site (single value)",
                          "hazard",
                          "Quick PGA at bedrock + surface. Add PGV if needed.")
        if on:
            c1, c2 = st.columns(2)
            with c1: pgv = st.checkbox("Include PGV", key="haz_pgv")
            with c2: br  = st.checkbox("Bedrock only (skip surface)", key="haz_br")
            args = {**shared, "include_pgv": pgv, "bedrock_only": br}
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("compute_hazard", args))

        on = _tool_block("compute_uhs — Uniform Hazard Spectrum (all 17 periods)",
                          "uhs")
        if on:
            args = dict(shared)
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("compute_uhs", args))

        on = _tool_block("compute_spectrum — Full response spectrum (SA + SD + optional PGV)",
                          "spec")
        if on:
            pgv = st.checkbox("Include PGV", value=True, key="spec_pgv")
            args = {**shared, "include_pgv": pgv}
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("compute_spectrum", args))

        on = _tool_block("compute_cms — Conditional Mean Spectrum (with disaggregation)",
                          "cms")
        if on:
            tstar = st.select_slider(
                "T* (conditioning period, s)",
                options=get_sa_periods(),
                value=1.0, key="cms_tstar")
            args = {**shared, "T_star": float(tstar)}
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("compute_cms", args))

        on = _tool_block("compute_scenario — Deterministic M-R scenario (no source model)",
                          "scen",
                          "Single GMPE evaluation; no city / Vs30 inheritance.")
        if on:
            c1, c2, c3, c4 = st.columns(4)
            with c1: mag = st.number_input("Magnitude Mw", value=6.5, step=0.1, key="scen_M")
            with c2: dist = st.number_input("Distance R (km)", value=20.0, step=5.0, key="scen_R")
            with c3: vs30s = st.number_input("Vs30 (m/s)", value=270.0, step=10.0, key="scen_vs30")
            with c4: trt = st.selectbox("Tectonic region",
                ["Active Shallow Crust", "Stable Crust", "Subduction Interface",
                 "Subduction Inslab", "Non-Subduction Deep", "Volcanic"],
                index=0, key="scen_trt")
            building = _tax_picker("Building type", "scen_bt")
            args = {"magnitude": float(mag), "distance_km": float(dist),
                    "vs30": float(vs30s), "tectonic_region": trt,
                    "building_type": building}
            queued.append(("compute_scenario", args))

    # ---- Vulnerability / Risk ----
    st.markdown("### 🏚️ Vulnerability & Risk")
    with st.container():
        on = _tool_block("compute_fragility — Lognormal fragility for a building class",
                          "frag")
        if on:
            building = _tax_picker("Building type", "frag_bt")
            n_pts = st.slider("Sample points on the curve", 20, 200, 50, step=10, key="frag_n")
            queued.append(("compute_fragility",
                            {"building_type": building, "n_points": n_pts}))

        on = _tool_block("compute_damage — Damage-state probabilities at site hazard",
                          "dmg")
        if on:
            building = _tax_picker("Building type", "dmg_bt")
            cost = st.number_input("Replacement cost (€, 0 = auto from ESRM20)",
                                    value=0.0, step=50_000.0, key="dmg_cost")
            args = {**shared, "building_type": building}
            if cost > 0: args["replacement_cost"] = float(cost)
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("compute_damage", args))

        on = _tool_block("compute_risk — Average Annual Loss (AAL) + return-period losses",
                          "risk")
        if on:
            building = _tax_picker("Building type", "risk_bt")
            cost = st.number_input("Replacement cost (€, 0 = auto)",
                                    value=0.0, step=50_000.0, key="risk_cost")
            st.markdown("Loss type (tick one or both — each ticked metric runs as a separate call):")
            c_s, c_o = st.columns(2)
            with c_s:
                want_struct = st.checkbox(
                    "structural (AAL as € / yr)",
                    value=True, key="risk_loss_structural")
            with c_o:
                want_occ = st.checkbox(
                    "occupants (AAL as persons / yr, ESRM20 loss-of-life)",
                    value=False, key="risk_loss_occupants")
            if not (want_struct or want_occ):
                st.caption("⚠️ At least one loss type must be selected.")
            base_args = {**shared, "building_type": building}
            if cost > 0: base_args["replacement_cost"] = float(cost)
            if gmm_override is not None: base_args["gmpe_override"] = gmm_override
            if want_struct:
                queued.append(("compute_risk", {**base_args, "loss_type": "structural"}))
            if want_occ:
                queued.append(("compute_risk", {**base_args, "loss_type": "occupants"}))

        on = _tool_block("get_city_exposure — ESRM20 building stock at the site",
                          "expo")
        if on:
            c1, c2 = st.columns(2)
            with c1:
                radius = st.number_input("Radius (km)", value=30.0, step=5.0, key="expo_rad")
            with c2:
                occ = st.multiselect("Occupancy types",
                    ["Res", "Com", "Ind"], default=["Res", "Com", "Ind"], key="expo_occ")
            building = _tax_picker("Optional building type (for replacement-cost lookup)",
                                    "expo_bt")
            args = {**shared, "radius_km": float(radius),
                    "occ_types": ",".join(occ)}
            if building: args["building_type"] = building
            queued.append(("get_city_exposure", args))

    # ---- Workflows ----
    st.markdown("### 🛠️ Engineering workflows")
    with st.container():
        on = _tool_block("design_spectrum — EC8 design spectrum + CMS",
                          "design")
        if on:
            include_cms = st.checkbox("Include CMS overlay", value=True, key="design_cms")
            tstar = st.select_slider(
                "T* (CMS conditioning period, s)",
                options=get_sa_periods(), value=1.0, key="design_tstar")
            args = {**shared, "T_star": float(tstar), "include_cms": include_cms}
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("design_spectrum", args))

        on = _tool_block("estimate_loss — full workflow: PSHA → fragility → AAL",
                          "loss")
        if on:
            building = _tax_picker("Building type", "loss_bt")
            cost = st.number_input("Replacement cost (€, 0 = auto)",
                                    value=0.0, step=50_000.0, key="loss_cost")
            st.markdown("Loss type (tick one or both — each ticked metric runs as a separate call):")
            c_s, c_o = st.columns(2)
            with c_s:
                want_struct = st.checkbox(
                    "structural (AAL as € / yr)",
                    value=True, key="loss_lt_structural")
            with c_o:
                want_occ = st.checkbox(
                    "occupants (AAL as persons / yr, ESRM20 loss-of-life)",
                    value=False, key="loss_lt_occupants")
            if not (want_struct or want_occ):
                st.caption("⚠️ At least one loss type must be selected.")
            base_args = {**shared, "building_type": building}
            if cost > 0: base_args["replacement_cost"] = float(cost)
            if gmm_override is not None: base_args["gmpe_override"] = gmm_override
            if want_struct:
                queued.append(("estimate_loss", {**base_args, "loss_type": "structural"}))
            if want_occ:
                queued.append(("estimate_loss", {**base_args, "loss_type": "occupants"}))

        on = _tool_block("evaluate_retrofit — AAL before vs after retrofit",
                          "retro")
        if on:
            c1, c2 = st.columns(2)
            with c1:
                baseline = _tax_picker("Baseline building", "retro_base", default="masonry_unreinf")
            with c2:
                retrofitted = _tax_picker("Retrofitted building", "retro_new", default="RC_midrise")
            cost = st.number_input("Replacement cost (€)",
                                    value=500_000.0, step=50_000.0, key="retro_cost")
            args = {**shared, "baseline_building": baseline,
                    "retrofitted_building": retrofitted, "replacement_cost": float(cost)}
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("evaluate_retrofit", args))

        on = _tool_block("select_records — ESM waveforms matching the CMS",
                          "recsel",
                          "Bridges hazard → NLTHA. Optional waveform download.")
        if on:
            c1, c2 = st.columns(2)
            with c1:
                n_rec = st.slider("Number of records", 3, 30, 11, key="rec_n")
                tstar = st.select_slider("T* (s)", options=get_sa_periods(),
                                          value=1.0, key="rec_tstar")
                use_bt = st.checkbox("Auto-set T* from building type", value=False, key="rec_usebt")
                building = _tax_picker("Building (sets T*)", "rec_bt") if use_bt else ""
            with c2:
                max_scale = st.number_input("Max scale factor", value=4.0, step=0.5, key="rec_maxscale")
                min_mag = st.number_input("min Mw", value=4.5, step=0.1, key="rec_minM")
                max_mag = st.number_input("max Mw", value=8.0, step=0.1, key="rec_maxM")
            c3, c4 = st.columns(2)
            with c3:
                min_d = st.number_input("min distance (km)", value=0.0, step=5.0, key="rec_minD")
                max_d = st.number_input("max distance (km)", value=200.0, step=10.0, key="rec_maxD")
                min_vs = st.number_input("min Vs30 (m/s)", value=0.0, step=20.0, key="rec_minVs")
                max_vs = st.number_input("max Vs30 (m/s)", value=2500.0, step=50.0, key="rec_maxVs")
            with c4:
                component = st.selectbox("Component",
                    ["rotd50", "rotd100", "u", "v", "w"], index=0, key="rec_comp")
                n_trials = st.slider("MC trials (Stage 1)", 5, 100, 20, step=5, key="rec_trials")
                n_loop = st.slider("Greedy passes (Stage 3)", 1, 5, 2, key="rec_loop")
                seed = st.number_input("Seed (0 = random)", value=0, step=1, key="rec_seed")
            st.markdown("**Waveform download**")
            c5, c6 = st.columns(2)
            with c5:
                dl = st.checkbox("Download waveforms (.zip per record)",
                                  value=True, key="rec_dl")
                wfmt = st.selectbox("Waveform format",
                    ["ascii", "hdf5", "mseed", "sac"], index=0, key="rec_fmt")
                wdata = st.selectbox("Waveform data type",
                    ["ACC", "VEL", "DIS", "SA", "SD"], index=0, key="rec_dtype")
            with c6:
                wproc = st.selectbox("Processing type",
                    ["CV", "MP", "AP"], index=0, key="rec_proc",
                    help="CV=causal V1 (default), MP=manual V2, AP=automatic")
                extract = st.checkbox("Unzip ASCII archives", value=True, key="rec_extract")
                overwrite = st.checkbox("Overwrite existing", value=False, key="rec_over")
            output_file = st.text_input("Output URL-list filename (.txt)",
                value="selected_records.txt", key="rec_output")
            args = {**shared, "n_records": int(n_rec), "max_scale": float(max_scale),
                    "min_mag": float(min_mag), "max_mag": float(max_mag),
                    "min_distance_km": float(min_d), "max_distance_km": float(max_d),
                    "min_vs30": float(min_vs), "max_vs30": float(max_vs),
                    "component": component, "n_trials": int(n_trials),
                    "n_loop": int(n_loop), "seed": int(seed),
                    "download_waveforms": dl, "waveform_format": wfmt,
                    "extract_zip": extract, "waveform_data_type": wdata,
                    "waveform_processing_type": wproc, "overwrite_existing": overwrite,
                    "output_file": output_file}
            if use_bt and building:
                args["building_type"] = building
            else:
                args["T_star"] = float(tstar)
            if gmm_override is not None: args["gmpe_override"] = gmm_override
            queued.append(("select_records", args))

    # ---- Discovery ----
    st.markdown("### 🔎 Discovery & utility")
    with st.container():
        on = _tool_block("get_city_location — geocode without computing hazard", "geo")
        if on:
            queued.append(("get_city_location",
                            {"city": shared["city"], "country": shared.get("country", "")}))

        on = _tool_block("list_gmpes — active GMM logic tree at this site + custom-GMM contract",
                          "gmpes")
        if on:
            args = {}
            if "latitude" in shared:  args["latitude"]  = shared["latitude"]
            if "longitude" in shared: args["longitude"] = shared["longitude"]
            queued.append(("list_gmpes", args))

        on = _tool_block("list_building_types — show every alias the server knows",
                          "lbt")
        if on:
            queued.append(("list_building_types", {}))

        on = _tool_block("cache_stats — show L0/L1 cache statistics", "cs")
        if on:
            queued.append(("cache_stats", {}))

        on = _tool_block("session_store_clear — force fresh PSHA on next call",
                          "ssc")
        if on:
            queued.append(("session_store_clear", {}))

        on = _tool_block("download_eshm20_data — one-time NRML file download to ~/.eshm20_cache",
                          "dl")
        if on:
            queued.append(("download_eshm20_data", {}))

    return queued


def page_workspace(server_mod):
    st.markdown("#### Configure each tool, then click **▶ Run selected**.")
    shared = _site_section()
    _gmm_section()
    gmm_override = _build_gmpe_override()
    _output_prefs_section()
    st.markdown("---")
    queued = _workspace_tools(shared, gmm_override)

    st.markdown("---")
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1:
        run = st.button(
            f"▶ Run selected tools  ({len(queued)} queued)",
            type="primary", use_container_width=True,
            disabled=len(queued) == 0)
    with c2:
        summarise = st.checkbox(
            "Have LLM summarise results", value=False,
            help="After running, send the JSON of every result to the LLM and ask for a one-paragraph interpretation.")
    with c3:
        clear = st.button("🗑️ Clear results", use_container_width=True)
        if clear:
            st.session_state.results = []
            st.rerun()

    if run and queued:
        st.session_state.prefs_synced = False  # force pref re-sync
        total = len(queued)
        prog = st.progress(0, text=f"0 / {total}")
        for i, (name, args) in enumerate(queued, 1):
            prog.progress((i - 1) / total, text=f"{i-1} / {total}  ·  running {name}")
            with st.spinner(f"Running {name}…"):
                t0 = time.time()
                exec_out = _run_tool(server_mod, name, args)
                dt = time.time() - t0
            exec_out["_runtime_s"] = round(dt, 2)
            st.session_state.results.append({"tool": name, "args": args, "exec_out": exec_out})
            prog.progress(i / total, text=f"{i} / {total}  ·  done ({dt:.1f} s)")
        prog.empty()
        st.success(f"Ran {total} tool{'s' if total != 1 else ''} — see Results tab.")
        if summarise and st.session_state.api_key:
            with st.spinner("Asking the model for a one-paragraph summary…"):
                summary = _summarise_with_llm(server_mod)
            if summary:
                st.markdown(f"<div class='fade-card'><b>Summary</b><br>{summary}</div>",
                            unsafe_allow_html=True)


def _summarise_with_llm(server_mod) -> str:
    """Ask the LLM to summarise the last batch of results in plain English."""
    recents = st.session_state.results[-12:]
    if not recents:
        return ""
    digest = []
    for e in recents:
        j = e["exec_out"].get("json", {})
        # Trim large arrays
        compact = {k: v for k, v in j.items()
                   if not isinstance(v, list) or len(v) < 8}
        digest.append({"tool": e["tool"], "args": e["args"], "result": compact})
    prompt = ("Summarise the following tool outputs in one or two short paragraphs "
              "of plain English suitable for a non-technical practitioner. Quote key "
              "numbers (PGA, AAL, damage probabilities). Cite ESHM20 / ESRM20 / "
              "OpenQuake as appropriate. Don't restate the tool names verbatim.\n\n"
              + json.dumps(digest, default=str, indent=2)[:30000])
    try:
        if st.session_state.provider == "OpenRouter":
            client = openai.OpenAI(api_key=st.session_state.api_key,
                                    base_url="https://openrouter.ai/api/v1")
            r = client.chat.completions.create(
                model=st.session_state.model_openrouter,
                messages=[{"role": "system", "content": "You explain seismic-hazard results."},
                          {"role": "user", "content": prompt}],
                temperature=0.3, max_tokens=600)
            return r.choices[0].message.content.strip()
        else:
            client = anthropic.Anthropic(api_key=st.session_state.api_key)
            r = client.messages.create(
                model=st.session_state.model_anthropic, max_tokens=600,
                system="You explain seismic-hazard results.",
                messages=[{"role": "user", "content": prompt}])
            return r.content[0].text.strip()
    except Exception as e:
        msg = str(e)
        if "insufficient_quota" in msg or "402" in msg or "Out of credits" in msg:
            return ("(summary skipped — the upstream provider for the selected "
                    "model is out of free-tier credits. Switch model from the "
                    "top bar quick-pick row and try again — or just read the "
                    "results yourself, they're already on the Results tab.)")
        return f"(summary failed: {type(e).__name__}: {e})"


# ----------------------------------------------------------------------
# Chat page
# ----------------------------------------------------------------------
def page_chat(server_mod):
    st.markdown(
        "Type any question — the LLM picks tools automatically. Examples: "
        "*PGA in Rome at 975 years* · *compare risk for RC vs masonry in Naples* · "
        "*which GMMs apply at this site?* · *use Manea et al. (2022) for the Vrancea / Non-Subduction Deep TRT at Bucharest*"
    )
    # Replay
    for msg in st.session_state.chat:
        role = msg.get("role")
        if role in ("system", "tool"): continue
        content = msg.get("content")
        tool_calls = msg.get("tool_calls")
        if role == "user":
            if isinstance(content, list): continue  # Anthropic tool_result user-turn
            with st.chat_message("user"):
                st.markdown(content or "")
            continue
        with st.chat_message("assistant"):
            if isinstance(content, str) and content.strip():
                st.markdown(content)
            elif isinstance(content, list):
                for blk in content:
                    t = getattr(blk, "type", None) or (blk.get("type") if isinstance(blk, dict) else None)
                    if t == "text":
                        txt = getattr(blk, "text", None) or blk.get("text", "")
                        if txt: st.markdown(txt)
                    elif t == "tool_use":
                        nm = getattr(blk, "name", None) or blk.get("name", "?")
                        st.markdown(f"<span class='tool-chip'>{nm}</span>", unsafe_allow_html=True)
            if tool_calls:
                chips = " ".join(f"<span class='tool-chip'>{tc['function']['name']}</span>"
                                  for tc in tool_calls)
                st.markdown(chips, unsafe_allow_html=True)

    user_msg = st.chat_input("Ask anything…")
    if user_msg:
        if not st.session_state.api_key:
            st.warning(f"Enter your {st.session_state.provider} API key in the top bar first.")
            return
        with st.chat_message("user"):
            st.markdown(user_msg)
        status = st.empty()
        final, sx = _dispatch_llm(server_mod, user_msg, status)
        for n, a, e in sx:
            st.session_state.results.append({"tool": n, "args": a, "exec_out": e})
        with st.chat_message("assistant"):
            if sx:
                chips = " ".join(f"<span class='tool-result-chip'>{n}</span>" for n, _, _ in sx)
                st.markdown(chips, unsafe_allow_html=True)
            for _, _, e in sx:
                img_bytes = _decode_image_once(e)
                if img_bytes is not None:
                    st.image(img_bytes, use_container_width=True)
            st.markdown(final)
        st.rerun()


# ----------------------------------------------------------------------
# Results page
# ----------------------------------------------------------------------
def page_results(server_mod):
    if not st.session_state.results:
        st.info("Run some tools from the **Workspace** or **Chat** page first.")
        return
    c1, c2 = st.columns([3, 1])
    with c1:
        st.markdown(f"#### {len(st.session_state.results)} result(s)")
    with c2:
        if st.button("🗑️ Clear all", use_container_width=True):
            st.session_state.results = []
            st.rerun()
    for entry in reversed(st.session_state.results):
        _render_result_card(entry["tool"], entry["args"], entry["exec_out"])


# ----------------------------------------------------------------------
# Report page
# ----------------------------------------------------------------------
def page_report(server_mod):
    status = server_mod.TOOLS["show_report_status"]({})
    n = status.get("n_entries", 0)
    sites = status.get("sites", {}) or {}
    kinds = status.get("kinds", {}) or {}
    c1, c2 = st.columns([3, 2])
    with c1:
        st.metric("Queued entries", n)
        if sites:
            st.markdown("**Sites:** " + " · ".join(f"`{s}` ({k})" for s, k in sites.items()))
        if kinds:
            st.markdown("**Kinds:** " + " · ".join(f"`{k}` ({v})" for k, v in kinds.items()))
    with c2:
        if st.button("📥 Generate HTML report", use_container_width=True, disabled=n == 0):
            with st.spinner("Rendering…"):
                out = server_mod.TOOLS["generate_report"]({})
            if out.get("success") and out.get("output_path"):
                st.session_state.last_report_path = out["output_path"]
                st.success(f"Saved → {out['output_path']}")
            else:
                st.error(out.get("error") or out.get("note", "Nothing to render."))
        if st.button("🗑️ Clear report buffer", use_container_width=True):
            r = server_mod.TOOLS["clear_report"]({})
            st.info(f"Cleared {r.get('entries_cleared', 0)} entries.")
            st.rerun()
    if st.session_state.last_report_path:
        p = Path(st.session_state.last_report_path)
        if p.exists():
            # Read once per (path, mtime). Every other rerun is a cache hit,
            # so clicking around the page doesn't re-load a multi-MB HTML.
            try:
                mtime = p.stat().st_mtime
            except OSError:
                mtime = 0.0
            path_str = str(p)
            st.download_button("⬇️ Download report",
                                data=_read_file_bytes(path_str, mtime),
                                file_name=p.name,
                                mime="text/html", use_container_width=True)
            with st.expander("Preview", expanded=True):
                st.components.v1.html(_read_file_text(path_str, mtime),
                                       height=900, scrolling=True)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    _init_state()
    server_mod = get_server()
    _topbar(server_mod)
    st.markdown("---")

    pages = ["🏗️ Workspace", "💬 Chat", "📊 Results", "📑 Report"]
    st.session_state.page = st.radio(
        "Page", pages,
        index=pages.index(st.session_state.page) if st.session_state.page in pages else 0,
        horizontal=True, label_visibility="collapsed")

    st.markdown("")
    if st.session_state.page == "🏗️ Workspace":
        page_workspace(server_mod)
    elif st.session_state.page == "💬 Chat":
        page_chat(server_mod)
    elif st.session_state.page == "📊 Results":
        page_results(server_mod)
    elif st.session_state.page == "📑 Report":
        page_report(server_mod)


if __name__ == "__main__":
    main()
