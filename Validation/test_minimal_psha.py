"""Minimal test: send only compute_hazard (no CMS, no ESM) to the server.

If THIS crashes too, the issue is OQ + Windows + zmq in this conda env,
not my new code.

If this works, then my select_records code is implicated.
"""
import json, os, subprocess, sys, time, threading

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))


def open_server():
    conda = "C:/anaconda3/Scripts/conda.exe"
    cmd = [conda, "run", "-p", "C:/anaconda3/envs/opensees",
           "--no-capture-output", "python", "-u",
           os.path.join(_ROOT, "server.py")]
    proc = subprocess.Popen(
        cmd, cwd=_ROOT,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    def _drain_stderr():
        try:
            for line in proc.stderr:
                sys.stderr.write(line); sys.stderr.flush()
        except Exception:
            pass
    threading.Thread(target=_drain_stderr, daemon=True).start()
    return proc


def rpc(proc, method, params=None, msg_id=1, timeout=600):
    req = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params: req["params"] = params
    proc.stdin.write(json.dumps(req) + "\n"); proc.stdin.flush()
    t0 = time.monotonic()
    while True:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"server died rc={proc.poll()}")
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("RPC timed out")
            time.sleep(0.05); continue
        line = line.strip()
        if not line: continue
        try:
            obj = json.loads(line)
        except Exception:
            print("[non-JSON]", line[:200]); continue
        if obj.get("method") == "notifications/progress":
            print(f"[progress] {obj.get('params',{}).get('message','')}")
            continue
        if obj.get("id") == msg_id:
            return obj


proc = open_server()
try:
    print("Initializing ...")
    init = rpc(proc, "initialize",
               params={"protocolVersion": "2025-11-25", "capabilities": {},
                       "clientInfo": {"name": "minitest"}}, msg_id=1)
    print("server:", init["result"].get("serverInfo"))

    print("\nCalling compute_hazard (Naples, no CMS, no ESM) ...")
    t0 = time.monotonic()
    resp = rpc(proc, "tools/call",
               params={"name": "compute_hazard",
                       "arguments": {"city": "Naples", "country": "Italy",
                                     "return_period": 475}},
               msg_id=2, timeout=900)
    dt = time.monotonic() - t0
    print(f"compute_hazard returned in {dt:.1f}s")
    if "error" in resp:
        print("ERROR:", resp["error"])
        sys.exit(1)
    body = json.loads(resp["result"]["content"][0]["text"])
    print("success:", body.get("success"))
    print("PGA_g rock :", body.get("bedrock", {}).get("PGA_g"))
    print("PGA_g surf :", body.get("surface", {}).get("PGA_g"))
    print("Vs30       :", body.get("surface", {}).get("Vs30_m_s"))
    print("source_model:", body.get("source_model", {}).get("unique_sources_used"))
    print("\nMINIMAL PSHA CALL VIA SERVER SUCCEEDED ✓")
finally:
    try: proc.terminate()
    except Exception: pass
