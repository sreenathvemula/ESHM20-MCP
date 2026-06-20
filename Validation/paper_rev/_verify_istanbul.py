"""Quick check: correct AAL extraction + USGS Vs30 + tabulated-ESRM20 source.
Istanbul hazard is already cached from the prototype, so this is fast.
replacement_cost=1.0 skips the (offline-failing) exposure lookup."""
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from domain_layer import domain

for bt in ("masonry_unreinf", "RC_mid_rise"):
    t0 = time.time()
    r = domain.estimate_loss({
        "city": "Istanbul", "latitude": 41.01, "longitude": 28.97,
        "building_type": bt, "mode": "fast", "replacement_cost": 1.0,
    })
    aal = r.get("annual_average_loss", {})
    print(f"\n--- {bt}  ({time.time()-t0:.1f}s, from_cache={r.get('from_cache')}) ---")
    print("  success        :", r.get("success"))
    print("  Vs30 / EC8     :", r.get("Vs30_m_s"), "/", r.get("EC8_site_class"))
    print("  taxonomy_GEM   :", r.get("taxonomy_GEM"))
    print("  AAL_loss_ratio :", aal.get("AAL_loss_ratio"))
    print("  AAL %          :", None if aal.get("AAL_loss_ratio") is None
          else round(aal["AAL_loss_ratio"] * 100, 3))
    print("  annual_average_loss keys:", sorted(aal.keys()))
    print("  imt_used       :", aal.get("imt_used"))
    print("  vulnerability  :", aal.get("vulnerability_source"))
