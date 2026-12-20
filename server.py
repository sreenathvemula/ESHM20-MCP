"""
server.py — ESHM20 Seismic Hazard MCP server (JSON-RPC 2.0 over stdin/stdout).

Three cache layers are wired at startup and shared by all tool calls:

  L0  SessionStore  (session_store.py)   TTL=3600s, LRU-64, in-process dict
  L1  HazardCache   (hazard_cache.py)    in-process LRU + pickle disk
  L2  PSHA Engine   (psha_engine.py)     OpenQuake-backed PSHA

L2 results are stored in L0 AND L1 on first compute:
  - Same-session repeated calls: L0 hit (<1 µs, PSHA completely skipped)
  - Cross-session calls: L1 hit (~10 ms disk read, PSHA skipped)
"""

import os as _os, sys as _sys
import json as json


def _fix_windows_dll_path():
    if _sys.platform != "win32":
        return
    _python_dir = _os.path.dirname(_os.path.abspath(_sys.executable))
    _candidates = [
        _python_dir,
        _os.path.join(_python_dir, "Library", "bin"),
        _os.path.join(_python_dir, "Library", "mingw-w64", "bin"),
        _os.path.join(_python_dir, "Library", "usr", "bin"),
        _os.path.join(_python_dir, "Library", "mingw-w64", "lib"),
    ]
    _cur = _os.environ.get("PATH", "")
    _adds = [d for d in _candidates
             if _os.path.isdir(d) and d.lower() not in _cur.lower()]
    if _adds:
        _os.environ["PATH"] = _os.pathsep.join(_adds) + _os.pathsep + _cur
        if hasattr(_os, "add_dll_directory"):
            for _d in _adds:
                try: _os.add_dll_directory(_d)
                except (OSError, ValueError): pass


_fix_windows_dll_path()

import logging, os, io, sys
from pathlib import Path

try:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if isinstance(sys.stderr, io.TextIOWrapper):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except AttributeError:
    pass

_log_dir = Path.home() / ".eshm20_mcp"
_log_dir.mkdir(exist_ok=True)

logging.basicConfig(
    level    = logging.WARNING,
    format   = "%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers = [
        logging.FileHandler(_log_dir / "server.log", mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
for _mod in ("config", "gitlab_cache", "nrml_parser", "source_loader",
             "psha_engine", "geocoder", "tools", "hazard_kernel",
             "hazard_cache", "domain_layer", "session_store",
             "__main__"):
    logging.getLogger(_mod).setLevel(logging.INFO)
for _noisy in ("numba", "openquake", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
logger.info("=" * 60)
logger.info("ESHM20 Seismic Hazard & Risk MCP  (stateful, OpenQuake-based, JSON-RPC 2.0 over stdin/stdout)")
logger.info("=" * 60)

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)
try:
    os.chdir(_here)
except OSError:
    pass

# Tool imports
try:
    from tools import (
        tool_compute_hazard,
        tool_compute_uhs, tool_get_eshm20_data,
        tool_get_city_location, tool_compute_cms,
        tool_get_fragility, tool_compute_damage,
        tool_compute_risk, tool_get_building_types,
        tool_compute_surface_spectrum, tool_estimate_loss,
        tool_evaluate_retrofit, tool_compute_scenario,
        tool_cache_stats, tool_session_store_clear,
        tool_help, tool_get_city_exposure,
        tool_select_records,
        tool_set_preferences, tool_get_preferences,
        tool_get_gmpes,
        tool_generate_report, tool_clear_report, tool_show_report_status,
    )
    logger.info("All tools loaded")
except ImportError as _e:
    logger.error(f"Import failed: {_e}\nFix: pip install openquake.engine")
    sys.exit(1)

# Stateful startup
try:
    from hazard_cache   import cache         as _hazard_cache
    from hazard_kernel  import kernel        as _kernel
    from session_store  import session_store as _session_store

    _kernel.set_cache(_hazard_cache)           # wire L1
    _kernel.set_session_store(_session_store)  # wire L0

    logger.info(
        "Stateful stack ready: "
        "L0 SessionStore (TTL=3600s, max=64) + "
        "L1 HazardCache + "
        "compute_cms hcurves= built-in (no external patches)."
    )
except Exception as _ce:
    logger.warning(f"Could not finish initialising stateful stack: {_ce}")

# Tool registry
TOOLS = {
    "get_eshm20_data"          : tool_get_eshm20_data,
    "get_city_location"        : tool_get_city_location,
    "compute_hazard"           : tool_compute_hazard,
    "compute_uhs"              : tool_compute_uhs,
    "compute_cms"              : tool_compute_cms,
    "get_fragility"            : tool_get_fragility,
    "compute_damage"           : tool_compute_damage,
    "compute_risk"             : tool_compute_risk,
    "get_building_types"       : tool_get_building_types,
    "compute_surface_spectrum" : tool_compute_surface_spectrum,
    "estimate_loss"            : tool_estimate_loss,
    "evaluate_retrofit"        : tool_evaluate_retrofit,
    "compute_scenario"         : tool_compute_scenario,
    "cache_stats"              : tool_cache_stats,
    "session_store_clear"      : tool_session_store_clear,
    "get_city_exposure"        : tool_get_city_exposure,
    "select_records"           : tool_select_records,
    "set_preferences"          : tool_set_preferences,
    "get_preferences"          : tool_get_preferences,
    "get_gmpes"                : tool_get_gmpes,
    "generate_report"          : tool_generate_report,
    "clear_report"             : tool_clear_report,
    "show_report_status"       : tool_show_report_status,
    "help"                     : tool_help,
}

# Shared schema fragments
_SITE_PROPS = {
    "city"         : {"type": "string",  "description": "European city name"},
    "country"      : {"type": "string",  "description": "Country hint for geocoding"},
    "latitude"     : {"type": "number",  "description": "Override latitude (decimal degrees)"},
    "longitude"    : {"type": "number",  "description": "Override longitude (decimal degrees)"},
    "return_period": {"type": "number", "minimum": 10, "maximum": 100000,
                      "description": "Return period in years (default 475; 10–100000)"},
    "site_vs30"    : {"type": "number", "minimum": 100, "maximum": 2000,
                      "description": ("Surface site Vs30 in m/s (100–2000). If provided, "
                                      "overrides the USGS Vs30 lookup — use this when an "
                                      "engineering study requires a specific site class "
                                      "(e.g. 760 for EC8 B).")},
    "mode"         : {"type": "string",  "enum": ["fast"],
                      "default": "fast",
                      "description": (
                          "Hazard mode. Only 'fast' is supported. Any other value returns "
                          "an 'unsupported hazard mode' error.")},
    "n_asm"        : {"type": "integer", "description": "Top ASM branches to retain (default FAST_N_ASM)."},
    "n_fsm"        : {"type": "integer", "description": "Top FSM branches to retain (default FAST_N_FSM)."},
    "gmpe_mode"    : {"type": "string",  "enum": ["1", "3", "5"],
                      "description": (
                          "GMPE selection per TRT: '3' = 3-branch Gauss-Hermite weighted mean (default), "
                          "'1' = central branch only (fastest), "
                          "'5' = full 5-point Gauss-Hermite mean on the sigma_mu axis "
                          "(restores the outer ±2.857 nodes; slowest).")},
    "gmpe_override": {
        "description": (
            "User-supplied GMPE logic tree that replaces the ESHM20 default for "
            "this call. Accepts: (a) a Python dict "
            "{trt: [{model: 'OpenQuakeGSIMClass', weight: w}, ...]} keyed by TRT "
            "name ('Shallow Default', 'Craton', 'Subduction Interface', "
            "'Subduction Inslab', 'Non-Subduction Deep', 'Volcanic', or an alias "
            "such as 'active shallow crust'); (b) a path to an OpenQuake "
            "<logicTree> XML file; or (c) the XML content as a string. Weights "
            "are renormalised to 1.0 if needed. GSIM strings may carry "
            "OpenQuake-style parameters in square brackets, e.g. "
            "'KothaEtAl2020ESHM20[sigma_mu_epsilon=1.0]'. The override is "
            "validated (TRT-name resolution + OpenQuake GSIM-class instantiation) "
            "before any PSHA is run; bad inputs return an explicit error."),
    },
}
_BUILDING_PROP = {
    "building_type": {
        "type": "string",
        "description": "Building alias or GEM taxonomy (default 'RC_mid_rise').",
    },
}
_REPL_COST_PROP = {
    "replacement_cost": {"type": "number", "description": "Replacement cost (any currency)."},
}

TOOL_SCHEMAS = [
    {"name": "get_eshm20_data",
     "description": "Pre-download ESHM20 XML files to cache. Run once before first computation.",
     "inputSchema": {"type": "object", "properties": {
         "source_dirs": {"type": "boolean", "description": "Download branch XMLs (default true)."}}}},
    {"name": "get_city_location",
     "description": "Geocode a European city to lat/lon.",
     "inputSchema": {"type": "object", "properties": {
         "city": {"type": "string"}, "country": {"type": "string"}},
         "required": ["city"]}},
    {"name": "compute_hazard",
     "description": (
         "PGA (and optionally PGV) at bedrock + surface. Use for quick single-number hazard "
         "checks. STATEFUL: L0 cached."),
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "include_pgv": {"type": "boolean", "description": "Also compute PGV (default false)"}}}},
    {"name": "compute_uhs",
     "description": (
         "Uniform Hazard Spectrum SA(T) at all 17 periods, at bedrock and at the "
         "surface. Use for spectrum requests ('give me the spectrum', 'UHS', "
         "'response spectrum at Tr'). STATEFUL: L0 cached."),
     "inputSchema": {"type": "object", "properties": _SITE_PROPS}},
    {"name": "compute_cms",
     "description": (
         "Conditional Mean Spectrum. STATEFUL: if compute_hazard/spectrum already ran for "
         "this site, hcurves are reused from L0 and PSHA is skipped (~5 s vs ~15 s)."),
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "T_star": {"type": "number", "description": "Conditioning period in seconds (default 1.0)."}}}},
    {"name": "get_fragility",
     "description": "ESRM20 fragility curves P(DS≥ds|IML). Pure lookup — no PSHA needed.",
     "inputSchema": {"type": "object", "properties": {
         **_BUILDING_PROP,
         "n_points": {"type": "integer", "description": "IML curve points (default 50)"}}}},
    {"name": "compute_damage",
     "description": "Damage state probabilities. STATEFUL: L0 hit if hazard already computed.",
     "inputSchema": {"type": "object", "properties": {**_SITE_PROPS, **_BUILDING_PROP, **_REPL_COST_PROP}}},
    {"name": "compute_risk",
     "description": "Average Annual Loss. STATEFUL: L0 hit if hazard already computed.",
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS, **_BUILDING_PROP, **_REPL_COST_PROP,
         "loss_type": {"type": "string", "enum": ["structural", "occupants"]}}}},
    {"name": "get_building_types",
     "description": "List available building types and GEM taxonomy codes.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "compute_surface_spectrum",
     "description": (
         "City + EC8 site class → site-amplified surface response spectrum "
         "(UHS at the surface) + CMS. "
         "STATEFUL: CMS reuses site hcurves computed in Step 2 (PSHA skipped)."),
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "site_class"  : {"type": "string", "enum": ["A","B","C","D","E"]},
         "T_star"      : {"type": "number", "description": "CMS conditioning period (default 1.0)."},
         "include_cms" : {"type": "boolean", "description": "Include CMS (default true)."}}}},
    {"name": "estimate_loss",
     "description": "Building + value → AAL + damage. STATEFUL: ONE PSHA call for all steps.",
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "site_class": {"type": "string", "enum": ["A","B","C","D","E"]},
         **_BUILDING_PROP, **_REPL_COST_PROP,
         "loss_type": {"type": "string", "enum": ["structural", "occupants"]}}}},
    {"name": "evaluate_retrofit",
     "description": "Before/after building → risk reduction. STATEFUL: ONE PSHA for both buildings.",
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "site_class"          : {"type": "string", "enum": ["A","B","C","D","E"]},
         "baseline_building"   : {"type": "string"},
         "retrofitted_building": {"type": "string"},
         **_REPL_COST_PROP}}},
    {"name": "compute_scenario",
     "description": "Deterministic M+R+Vs30 scenario → spectrum + damage. No source model needed.",
     "inputSchema": {"type": "object", "properties": {
         "magnitude"      : {"type": "number", "minimum": 4.0, "maximum": 9.5},
         "distance_km"    : {"type": "number", "minimum": 0, "maximum": 1000},
         "vs30"           : {"type": "number", "minimum": 100, "maximum": 2000},
         "tectonic_region": {"type": "string"},
         **_BUILDING_PROP, **_REPL_COST_PROP}}},
    {"name": "cache_stats",
     "description": "L0 SessionStore + L1 HazardCache + source cache statistics.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "session_store_clear",
     "description": "Evict all L0 SessionStore entries to force fresh PSHA on next call.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_city_exposure",
     "description": "ESRM20 building stock for a city (count, taxonomy, replacement cost, occupants).",
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS,
         "radius_km" : {"type": "number"},
         "occ_types" : {"type": "string"},
         **_BUILDING_PROP}}},
    {"name": "select_records",
     "description": (
         "Ground-motion record selection from the Engineering Strong-Motion (ESM) "
         "database matching the Conditional Mean Spectrum at the site's "
         "conditioning period T*. Implements Baker & Lee (2018) / Jayaram, Lin & "
         "Baker (2011). Writes a .txt file with ESM waveform-download URLs."),
     "inputSchema": {"type": "object", "properties": {
         **_SITE_PROPS, **_BUILDING_PROP,
         "n_records"      : {"type": "integer",
                             "description": "Number of records to select (default 11)"},
         "T_star"         : {"type": "number",
                             "description": "Conditioning period (s). Overrides building's T*"},
         "is_scaled"      : {"type": "boolean",
                             "description": "Allow record scaling (default true)"},
         "max_scale"      : {"type": "number",
                             "description": "Maximum scale factor (default 4.0)"},
         "min_mag"        : {"type": "number"},
         "max_mag"        : {"type": "number"},
         "min_distance_km": {"type": "number"},
         "max_distance_km": {"type": "number"},
         "min_vs30"       : {"type": "number"},
         "max_vs30"       : {"type": "number"},
         "component"      : {"type": "string",
                             "enum": ["rotd50", "rotd100", "u", "v", "w"],
                             "description": "Horizontal component definition (default rotd50)"},
         "max_events"     : {"type": "integer",
                             "description": "ESM event-search cap (default 200)"},
         "max_records_pool": {"type": "integer",
                              "description": "Candidate-record cap (default 5000)"},
         "max_records_per_event": {"type": "integer",
                              "description": ("Diversity cap: maximum records per ESM event "
                                              "kept in the candidate pool, ranked by closeness "
                                              "to disaggregation (M, R, Vs30). Default ⌈n/3⌉.")},
         "n_trials"       : {"type": "integer",
                             "description": "Monte-Carlo simulation trials (default 20)"},
         "n_loop"         : {"type": "integer",
                             "description": "Greedy optimisation passes (default 2)"},
         "seed"           : {"type": "integer",
                             "description": "RNG seed; 0 = random (default 0)"},
         "output_file"    : {"type": "string",
                             "description": "Path to URL list output (.txt)"},
         "download_waveforms": {"type": "boolean",
                             "description": ("Also download the actual ESM waveforms "
                                             "(default true). Files are saved as a zip "
                                             "per record alongside the URL list.")},
         "waveform_format": {"type": "string",
                             "enum": ["ascii", "hdf5", "mseed", "sac"],
                             "description": ("ESM eventdata format (default 'ascii'). "
                                             "'ascii' returns a zip with one text file "
                                             "per component (NS/EW/V) plus XML metadata.")},
         "extract_zip"    : {"type": "boolean",
                             "description": ("If true (default) and waveform_format='ascii', "
                                             "unzip each archive into a per-record folder so "
                                             "the 3-component text files are directly usable.")},
         "waveform_data_type": {"type": "string",
                             "enum": ["ACC", "VEL", "DIS", "SA", "SD"],
                             "description": "ESM data-type (default 'ACC' = acceleration)."},
         "waveform_processing_type": {"type": "string",
                             "enum": ["CV", "MP", "AP"],
                             "description": ("ESM processing-type. 'CV' = causal V1 (default), "
                                             "'MP' = manual V2, 'AP' = automatic.")},
         "waveform_dir"   : {"type": "string",
                             "description": ("Subfolder name under output_file's directory "
                                             "where waveforms are saved. Defaults to the "
                                             "URL-list filename stem.")},
         "overwrite_existing": {"type": "boolean",
                             "description": ("If true, re-download even if a file already "
                                             "exists. Default false (resume-friendly).")},
         "start_time"     : {"type": "string"},
         "end_time"       : {"type": "string"}}}},
    {"name": "set_preferences",
     "description": (
         "Set session-wide output preferences (inherited by every subsequent "
         "compute tool). Defaults: save_to_disk=true, inline_image=true, "
         "color_mode='default', palette='wong', plot_scale='log-log', "
         "auto_report=true. Use color_mode='cvd_safe' for colourblind-safe "
         "palettes (deuteranopia, protanopia, tritanopia, monochrome are also "
         "accepted)."),
     "inputSchema": {"type": "object", "properties": {
         "save_to_disk":  {"type": "boolean"},
         "output_dir":    {"type": "string"},
         "inline_image":  {"type": "boolean"},
         "color_mode":    {"type": "string",
                           "enum": ["default", "cvd_safe", "deuteranopia",
                                    "protanopia", "tritanopia", "monochrome"]},
         "palette":       {"type": "string",
                           "enum": ["wong", "ibm", "viridis", "cividis", "tab10"]},
         "plot_scale":    {"type": "string",
                           "enum": ["log-log", "lin-log", "lin-lin"]},
         "report_format": {"type": "string", "enum": ["html"]},
         "auto_report":   {"type": "boolean"}}}},
    {"name": "get_preferences",
     "description": "Return the current session preferences snapshot.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "get_gmpes",
     "description": (
         "Return the active ESHM20 GMPE logic tree (which GMM applies to each "
         "TRT at the user's region) PLUS the contract a custom GMM must "
         "satisfy: function signature, inputs (mag, rjb, rrup, vs30, period), "
         "output (ln_sa_mean, ln_sa_sigma), supported TRT names, and copy-"
         "paste templates for callable / OQ-dict / XML overrides. Pass "
         "lat+lon to scope to a site, or region='main'/'iceland'/'swIslands'."),
     "inputSchema": {"type": "object", "properties": {
         "latitude":  {"type": "number"},
         "longitude": {"type": "number"},
         "region":    {"type": "string", "enum": ["main", "iceland", "swIslands"]}}}},
    {"name": "generate_report",
     "description": (
         "Render the accumulated session results (all sites, all tool calls) "
         "to a self-contained HTML file with embedded plots, value tables, "
         "and per-figure interpretation. Returns the path to the HTML."),
     "inputSchema": {"type": "object", "properties": {
         "output_path": {"type": "string",
                         "description": "Explicit output path (.html). If omitted, "
                                        "uses output_dir/report_<session_id>.html."}}}},
    {"name": "clear_report",
     "description": "Empty the session report buffer (does not delete saved files).",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "show_report_status",
     "description": "List the entries currently queued in the session report buffer.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "help",
     "description": "Discovery tool. topic='' for overview; topic='<toolname>' for detail.",
     "inputSchema": {"type": "object", "properties": {
         "topic": {"type": "string"}}}},
]


# Progress helper

def _fmt_dur(s):
    s = int(s); m, sec = divmod(s, 60)
    return f"{m}m {sec}s" if m else f"{sec}s"


def _make_progress_fn(token):
    if not token:
        return None
    def _fn(done, total, label="", elapsed_s=0.0, eta_s=0.0):
        msg = ("Loading ESHM20 source model" if done == 0 else
               f"Branch {done}/{total}: {label} | Elapsed: {_fmt_dur(elapsed_s)} | ETA: ~{_fmt_dur(eta_s)}")
        print(json.dumps({"jsonrpc":"2.0","method":"notifications/progress",
                          "params":{"progressToken":token,"progress":done,
                                    "total":total,"message":msg}}), flush=True)
    return _fn


# JSON-RPC 2.0 handler

def handle(req):
    method = req.get("method")
    msg_id = req.get("id")
    params = req.get("params", {})

    if msg_id is None:
        return None

    if method == "initialize":
        proto = params.get("protocolVersion", "2025-11-25")
        return {"jsonrpc":"2.0","id":msg_id,"result":{
            "protocolVersion": proto,
            "capabilities"   : {"tools": {}},
            "serverInfo"     : {"name": "eshm20-hazard-mcp", "version": "1.0"},
        }}

    if method == "tools/list":
        return {"jsonrpc":"2.0","id":msg_id,"result":{"tools": TOOL_SCHEMAS}}

    if method == "tools/call":
        name      = params.get("name", "")
        arguments = params.get("arguments", {})
        meta      = params.get("_meta", {})

        token       = meta.get("progressToken") if isinstance(meta, dict) else None
        progress_fn = _make_progress_fn(token)
        if progress_fn:
            arguments["_progress"] = progress_fn

        logger.info(f"tool: {name}")
        if name not in TOOLS:
            return {"jsonrpc":"2.0","id":msg_id,
                    "error":{"code":-32601,"message":f"Unknown tool: {name}"}}
        try:
            result = TOOLS[name](arguments)
        except Exception as e:
            logger.error(f"Tool error [{name}]: {e}", exc_info=True)
            return {"jsonrpc":"2.0","id":msg_id,
                    "error":{"code":-32000,"message":str(e)}}

        # Multi-content support: a tool may attach plots via _mcp_images,
        # a list of {"data": base64_str, "mime": "image/png"} dicts. They
        # are stripped from the JSON body and emitted as image content
        # blocks so Claude Desktop renders them in chat.
        images = []
        if isinstance(result, dict):
            images = result.pop("_mcp_images", []) or []
        content = [{"type": "text", "text": json.dumps(result, indent=2)}]
        for im in images:
            if not isinstance(im, dict) or "data" not in im:
                continue
            content.append({
                "type": "image",
                "data": im["data"],
                "mimeType": im.get("mime", "image/png"),
            })
        return {"jsonrpc":"2.0","id":msg_id,
                "result":{"content": content}}

    return {"jsonrpc":"2.0","id":msg_id,
            "error":{"code":-32601,"message":f"Unknown method: {method}"}}


# Main loop

_MAX_LINE = 10_000

def run():
    logger.info("Server ready — listening on stdin")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if len(line) > _MAX_LINE:
            print(json.dumps({"jsonrpc":"2.0","id":None,
                              "error":{"code":-32600,
                                       "message":f"Request exceeds {_MAX_LINE}-char limit"}}),
                  flush=True)
            continue
        try:
            resp = handle(json.loads(line))
            if resp is not None:
                print(json.dumps(resp), flush=True)
        except json.JSONDecodeError as e:
            print(json.dumps({"jsonrpc":"2.0","id":None,
                              "error":{"code":-32700,"message":str(e)}}), flush=True)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        logger.info("Server stopped")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal: {e}", exc_info=True)
        sys.exit(1)
