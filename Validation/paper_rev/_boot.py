"""Shared boot for paper-revision compute scripts: wires the L0/L1 caches
into the hazard kernel exactly as server.py does, with single-process
OpenQuake so user-GMM overrides remain visible to the worker."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("OQ_DISTRIBUTE", "no")
os.environ.setdefault("OQ_NUM_CORES", "1")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SBR"))
os.chdir(ROOT)

from hazard_cache import cache as hcache            # noqa: E402
from session_store import SessionStore              # noqa: E402
from hazard_kernel import kernel                    # noqa: E402

kernel.set_cache(hcache)
kernel.set_session_store(SessionStore(ttl_seconds=3600, max_entries=256))

OUT_DIR = ROOT / "Validation" / "paper_rev"
OUT_DIR.mkdir(exist_ok=True)
