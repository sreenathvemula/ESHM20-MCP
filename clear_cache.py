"""
clear_cache.py — One-shot script to wipe all ESHM20 caches.

Clears the in-process source parse caches (PARSEDSRCCACHE, XMLDIRCACHE) via
source_loader.clear_cache(), then removes the disk-based HazardCache directory
at ~/.eshm20cache.  Run directly from the command line; not imported.
"""

from source_loader import clear_cache
from hazard_cache import HazardCache
from pathlib import Path
clear_cache()   # clears PARSEDSRCCACHE + XMLDIRCACHE
# Also wipe disk cache:
import shutil; shutil.rmtree(Path.home() / ".eshm20cache", ignore_errors=True)
