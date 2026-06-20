"""Read the IMT each tabulated ESRM20 vulnerability function uses, so the
PSHA can compute only those periods (+PGA) -> identical AAL, far faster."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from vulnerability import _try_fetch_vulnerability_tabulated, resolve_taxonomy

for bt in ("RC_mid_rise", "masonry_unreinf"):
    tax = resolve_taxonomy(bt)
    v = _try_fetch_vulnerability_tabulated(tax, "structural")
    if v:
        print(f"{bt:<16s} {tax:<24s} imt={v.get('imt')!r}  "
              f"n_imls={len(v.get('imls', []))}")
    else:
        print(f"{bt:<16s} {tax:<24s} -> None (no tabulated function)")
