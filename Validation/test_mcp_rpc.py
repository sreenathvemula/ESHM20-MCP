"""End-to-end test via the production JSON-RPC pathway.

Spawns server.py as a subprocess and sends real MCP tools/call requests.
This is the only test path that *exactly* reproduces what Claude Desktop
(or VS Code's MCP client) will do at runtime.

Usage:
  python Validation/test_mcp_rpc.py select_records
"""
import json
import os
import sys
import subprocess
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))


def banner(s):
    print("\n" + "=" * 80)
    print(s)
    print("=" * 80, flush=True)


def hms(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{int(seconds)}s"


def open_server():
    """Spawn server.py via the conda 'opensees' env, return the subprocess."""
    import threading
    conda = "C:/anaconda3/Scripts/conda.exe"
    env = os.path.join("C:", "/anaconda3", "envs", "opensees")
    cmd = [conda, "run", "-p", env.replace("\\", "/"),
           "--no-capture-output", "python", "-u",
           os.path.join(_ROOT, "server.py")]
    proc = subprocess.Popen(
        cmd, cwd=_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
        env={**os.environ,
             "PYTHONIOENCODING": "utf-8",
             "PYTHONUNBUFFERED" : "1",
             "OQ_DISTRIBUTE"    : "no"},
    )
    # Drain stderr in a thread so the server doesn't block on full pipe buffer
    def _drain_stderr():
        try:
            for line in proc.stderr:
                # Mirror to our stderr so we can see server-side logs
                sys.stderr.write(line)
                sys.stderr.flush()
        except Exception:
            pass
    t = threading.Thread(target=_drain_stderr, daemon=True)
    t.start()
    return proc


def rpc(proc, method, params=None, msg_id=1, timeout=1800):
    """Send a JSON-RPC request and read the response."""
    req = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        req["params"] = params
    payload = json.dumps(req) + "\n"
    proc.stdin.write(payload)
    proc.stdin.flush()

    t0 = time.monotonic()
    while True:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                rc = proc.poll()
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"server.py exited rc={rc}\n{err[-2000:]}")
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"RPC {method} timed out after {timeout}s")
            time.sleep(0.05)
            continue
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            print(f"[server stdout, non-JSON]: {line!r}")
            continue
        if obj.get("method") == "notifications/progress":
            params = obj.get("params", {})
            print(f"  [progress {params.get('progress')}/{params.get('total')}] "
                  f"{params.get('message','')}")
            continue
        if obj.get("id") == msg_id:
            return obj


def call_tool(proc, name, args, msg_id=10):
    # No progressToken — avoids pipe-buffer deadlock on Windows when the
    # server emits many notification lines faster than this single-threaded
    # client can drain them.
    obj = rpc(proc, "tools/call",
              params={"name": name, "arguments": args},
              msg_id=msg_id, timeout=2700)
    err = obj.get("error")
    if err:
        return {"success": False, "error": err}
    content = obj["result"]["content"][0]["text"]
    return json.loads(content)


def test_select_records(proc, msg_id=10):
    banner("TEST: select_records (Naples, n=6)")
    t0 = time.monotonic()
    res = call_tool(proc, "select_records", msg_id=msg_id, args={
        "city"             : "Naples",
        "country"          : "Italy",
        "building_type"    : "RC_midrise",
        "return_period"    : 475,
        "n_records"        : 6,
        "max_scale"        : 4.0,
        "max_events"       : 40,
        "max_records_pool" : 400,
        "n_trials"         : 12,
        "n_loop"           : 2,
        "seed"             : 7,
    })
    dt = time.monotonic() - t0
    print(f"\nselect_records runtime: {hms(dt)}")
    print("success:", res.get("success"))
    if not res.get("success"):
        print("ERROR :", res.get("error"))
        return False

    print(f"site         : {res['site']['name']}")
    print(f"Vs30, EC8    : {res['site']['Vs30_m_s']} m/s, {res['site']['EC8_site_class']}")
    print(f"T*           : {res['conditioning_period_s']} s")
    print(f"Sa(T*) target: {res['target_Sa_Tcond_g']} g")
    print(f"disagg M, R  : {res['disaggregation'].get('mean_M')}, "
          f"{res['disaggregation'].get('mean_R_km')} km")
    print(f"ESM events queried : {res['esm_query_info'].get('n_events_queried')}")
    print(f"ESM records (pre/post filter): "
          f"{res['esm_query_info'].get('n_records_pre_filter')} / "
          f"{res['esm_query_info'].get('n_records_post_filter')}")
    print(f"selection ‖mean_err‖ : {res['selection']['mean_error_norm']}")
    print(f"selection ‖std_err‖  : {res['selection']['std_error_norm']}")
    print(f"iterations           : {res['selection']['iterations']}")
    print(f"\nFirst 5 selected records:")
    for rec in res["selected_records"][:5]:
        print(f"  [{rec['rank']}] {rec['esm_event_id']:>22s} | "
              f"{rec['network']}.{rec['station']:<6s} | "
              f"Mw={rec['Mw']}  Rjb={rec['Rjb_km']} km  Vs30={rec['Vs30_m_s']} | "
              f"scale={rec['scale_factor']}")
    print(f"\noutput_file: {res['output_file']}")
    if os.path.exists(res["output_file"]):
        sz = os.path.getsize(res["output_file"])
        print(f"  -> {sz} bytes on disk")
        with open(res["output_file"], "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i > 10: break
                print(f"     {line.rstrip()}")
    return True


def main():
    mode = (sys.argv[1] if len(sys.argv) > 1 else "select_records").lower()
    print(f"Starting server.py ...")
    proc = open_server()
    try:
        # Initialise the MCP protocol
        init = rpc(proc, "initialize",
                   params={"protocolVersion": "2025-11-25",
                           "capabilities": {}, "clientInfo": {"name": "test"}},
                   msg_id=1)
        print(f"server initialized: {init['result'].get('serverInfo')}")

        # Discover tools (cheap sanity check)
        tools_resp = rpc(proc, "tools/list", msg_id=2)
        names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert "select_records" in names, f"select_records not registered: {names}"
        print(f"server advertises {len(names)} tools (incl. select_records)")

        ok = True
        if mode in ("select_records", "both"):
            ok &= test_select_records(proc)
        if ok:
            banner("MCP RPC TESTS PASSED")
        else:
            banner("ONE OR MORE TESTS FAILED")
            sys.exit(1)
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()
