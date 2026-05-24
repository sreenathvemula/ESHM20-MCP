"""End-to-end test for select_records.

tool_select_records on a small but realistic case (Naples, Mw target
pulled from the disaggregation of the local CMS).

Expected runtime: 5-20 minutes (cold cache). With a warm L1 cache,
under 2 minutes total.
"""
import json
import os
import sys
import time

# Set environment BEFORE any OQ / heavy imports
os.environ.setdefault("OQ_DISTRIBUTE", "no")
os.environ["PYTHONUNBUFFERED"] = "1"

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.chdir(_ROOT)


import builtins as _builtins
_real_print = _builtins.print
def _flush_print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    _real_print(*args, **kwargs)
_builtins.print = _flush_print   # type: ignore

# Wire up the stateful stack the same way server.py does
from hazard_cache  import cache         as _hc
from hazard_kernel import kernel        as _k
from session_store import session_store as _ss
_k.set_cache(_hc)
_k.set_session_store(_ss)

from tools import (
    tool_select_records, tool_session_store_clear,
)


def banner(s):
    print()
    print("=" * 80)
    print(s)
    print("=" * 80, flush=True)


def hms(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}m{s:02d}s" if m else f"{int(seconds)}s"


# ---------------------------------------------------------------------------
# Test 1: select_records on Naples, Mw target pulled from local CMS
# ---------------------------------------------------------------------------
banner("TEST 1: select_records (Naples, RC_mid_rise, n=8)")
t0 = time.monotonic()
res_sel = tool_select_records({
    "city"           : "Naples",
    "country"        : "Italy",
    "building_type"  : "RC_mid_rise",
    "return_period"  : 475,
    "n_records"      : 8,
    "max_scale"      : 4.0,
    "min_mag"        : 4.5,
    "max_mag"        : 8.0,
    "min_distance_km": 0.0,
    "max_distance_km": 200.0,
    "min_vs30"       : 0.0,
    "max_vs30"       : 2500.0,
    "max_events"     : 60,
    "max_records_pool": 600,
    "n_trials"       : 12,
    "n_loop"         : 2,
    "seed"           : 7,
})
dt = time.monotonic() - t0
print(f"\nselect_records runtime: {hms(dt)}")
print(f"success: {res_sel.get('success')}")
if not res_sel.get("success"):
    print(f"ERROR: {res_sel.get('error')}")
    sys.exit(1)

print(f"site             : {res_sel['site']['name']}  "
      f"({res_sel['site']['latitude']}, {res_sel['site']['longitude']})  "
      f"Vs30={res_sel['site']['Vs30_m_s']} EC8={res_sel['site']['EC8_site_class']}")
print(f"T*               : {res_sel['conditioning_period_s']} s")
print(f"Sa(T*) target    : {res_sel['target_Sa_Tcond_g']:.5f} g")
print(f"disagg M, R      : {res_sel['disaggregation'].get('mean_M')}, "
      f"{res_sel['disaggregation'].get('mean_R_km')} km")
print(f"ESM events queried, records pre/post filter: "
      f"{res_sel['esm_query_info']['n_events_queried']}, "
      f"{res_sel['esm_query_info']['n_records_pre_filter']} / "
      f"{res_sel['esm_query_info']['n_records_post_filter']}")
print(f"selection mean error norm: {res_sel['selection']['mean_error_norm']}")
print(f"selection std  error norm: {res_sel['selection']['std_error_norm']}")
print(f"iterations              : {res_sel['selection']['iterations']}")
print(f"\nFirst 5 selected records:")
for rec in res_sel["selected_records"][:5]:
    print(f"  [{rec['rank']}] {rec['esm_event_id']} | {rec['network']}.{rec['station']} | "
          f"Mw={rec['Mw']} Rjb={rec['Rjb_km']} km Vs30={rec['Vs30_m_s']} | "
          f"scale={rec['scale_factor']}")
print(f"\nOutput file: {res_sel['output_file']}")
if os.path.exists(res_sel["output_file"]):
    sz = os.path.getsize(res_sel["output_file"])
    print(f"  -> {sz} bytes on disk")
    print(f"  -> first 8 lines:")
    with open(res_sel["output_file"], "r", encoding="utf-8") as f:
        for _, line in zip(range(8), f):
            print(f"     {line.rstrip()}")


banner("END-TO-END TESTS PASSED")
