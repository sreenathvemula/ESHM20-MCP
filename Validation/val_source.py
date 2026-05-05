"""
val_source.py
"""
import logging
import math
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.WARNING,
                    format='%(levelname)s %(name)s %(message)s')

from config import get_region_config, get_trt_distances
from source_loader import (get_source_branches, get_gmpe_lt, _xml_files_in,
                           _substitute_maxmag_mid, _get_highest_weight_branch)
from gitlab_cache import fetch_file
from nrml_parser import parse_sources
from openquake.hazardlib.source import (AreaSource, SimpleFaultSource,
                                        ComplexFaultSource, PointSource)
from openquake.hazardlib.mfd import TruncatedGRMFD, ArbitraryMFD


def hav(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2
         + math.cos(p1) * math.cos(p2)
         * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return R * 2 * math.asin(math.sqrt(a))


def central_gmpe(trt, gmpe_lt):
    branches = gmpe_lt.get(trt, [])
    return max(branches, key=lambda b: b[1])[0] if branches else 'NO GMPE'


def summarise(label, srcs, gmpe_lt):
    """use type(s).__name__ not types.name."""
    groups = defaultdict(int)
    for s in srcs:
        groups[(type(s).__name__, s.tectonic_region_type)] += 1
    if not groups:
        print(f'  {label}: no sources within distance threshold')
        return
    for (stype, trt), cnt in sorted(groups.items()):
        gmpe = central_gmpe(trt, gmpe_lt)
        print(f'  {label}: {cnt:4d} x {stype}  TRT={trt!r}  GMPE={gmpe}')


# ── SECTION 1: Iceland region config ──────────────────────────────────────────
print('=' * 70)
print('SECTION 1: Iceland region config (lat=64.5, lon=-19.0)')
print('=' * 70)

ICE_LAT, ICE_LON = 64.5, -19.0
region_cfg_ice = get_region_config(ICE_LAT, ICE_LON)
print(f'Region: {region_cfg_ice.get("REGION", "?")}')
for key in ('ASM_DIR', 'FSM_DIR', 'SSM_DIR', 'DEEP_DIR',
            'IFACE_DIR', 'VOLC_DIR', 'SRC_LT_PATH'):
    print(f'  {key:14s}: {region_cfg_ice.get(key, "not set")}')

gmpe_lt_ice = get_gmpe_lt(region_cfg_ice)

LT_BASE = ('oq_computational/'
           'oq_configuration_eshm20_v12e_region_main/source_models')

# Discover the SSM _point.xml file dynamically instead of hardcoding
# the filename.  The production pipeline uses _xml_files_in() for the same
# directory; hardcoding introduces fragility against minor naming differences.
_ssm_dir_main = f'{LT_BASE}/ssm_v09'
_ssm_all = _xml_files_in(_ssm_dir_main)
_ssm_point_files = [p for p in _ssm_all if p.lower().endswith('_point.xml')]
_ssm_point_path = _ssm_point_files[0] if _ssm_point_files else None

# Folder separator was 'fsm/v09/' — correct GitLab name is 'fsm_v09/'
FILEPATHS_ICE = {
    'SSM (multiPoint)' : (_ssm_point_path,
                          'multiPointSource'),
    'FSM (simpleFault)': (f'{LT_BASE}/fsm_v09/'
                          'fs_ver09e_model_aGR_SRA_MA_fMthr.xml',
                          'simpleFaultSource'),
}

for label, (fp, _) in FILEPATHS_ICE.items():
    if not fp:
        print(f'  SKIP {label}: no _point.xml found in {_ssm_dir_main}')
        continue
    fp2 = _substitute_maxmag_mid(fp)
    xml = fetch_file(fp2)
    if not xml:
        print(f'  FETCH FAILED: {Path(fp2).name}')
        continue
    # no investigation_time kwarg — parse_sources() does not accept it
    srcs = parse_sources(xml,
                         site_lat=ICE_LAT,
                         site_lon=ICE_LON,
                         max_dist_km=None,
                         area_disc=10.0,
                         approx_complex_as_simple=False)
    print(f'\n  FILE: {label}  path={Path(fp2).name}')
    print(f'    len={len(xml)} bytes  parsed={len(srcs)} sources')
    summarise(label, srcs, gmpe_lt_ice)


# ── SECTION 2: Chisinau deep-source diagnostic ────────────────────────────────
print('\n' + '=' * 70)
print('SECTION 2: Chisinau deep-source diagnostic (lat=47.00, lon=28.86)')
print('=' * 70)

# Always use explicit Chisinau coords — never re-use ICE_LAT/ICE_LON
CHI_LAT, CHI_LON = 47.00, 28.86
region_cfg = get_region_config(CHI_LAT, CHI_LON)
region     = region_cfg.get('REGION', '?')
td         = get_trt_distances(region_cfg)
gmpe_lt    = get_gmpe_lt(region_cfg)
print(f'Chisinau region={region}')

branches = get_source_branches(region_cfg=region_cfg,
                                site_lat=CHI_LAT,
                                site_lon=CHI_LON,
                                area_disc=20.0)
trts = {s.tectonic_region_type for _, srcs, _ in branches for s in srcs}
print(f'TRTs loaded: {sorted(trts)}')
deep_ok = 'Non-Subduction Deep' in trts
print(f'Non-Subduction Deep present: {"YES" if deep_ok else "NO -- BUG"}')

all_srcs = [s for _, srcs, _ in branches for s in srcs]
summarise('Chisinau fast', all_srcs, gmpe_lt)

# Direct DEEP_DIR scan
deep_dir = region_cfg.get('DEEP_DIR')
if deep_dir:
    deep_files = _xml_files_in(deep_dir) or []
    dist_cap   = td.get('Non-Subduction Deep', 500.0)
    print(f'\nDEEP_DIR={deep_dir}  files={len(deep_files)}  dist_cap={dist_cap} km')
    for fp in deep_files:
        fp2 = _substitute_maxmag_mid(fp)
        xml = fetch_file(fp2)
        if not xml:
            print(f'  FETCH FAILED: {Path(fp2).name}')
            continue
        # no investigation_time kwarg
        srcs = parse_sources(xml,
                             site_lat=CHI_LAT,
                             site_lon=CHI_LON,
                             max_dist_km=dist_cap,
                             area_disc=20.0,
                             approx_complex_as_simple=False)
        summarise(Path(fp2).name, srcs, gmpe_lt)

_, hw_paths, hw_wt = _get_highest_weight_branch(region_cfg)
deep_in_hw = [p for p in hw_paths if 'deep' in p.lower()]
print(f'\nfsSRAML wt={hw_wt:.4f}  deep paths in branch: {len(deep_in_hw)}')
for p in deep_in_hw:
    print(f'    {p}')
if not deep_in_hw:
    print('  -- NO deep paths in fsSRAML branch => deep sources skipped in fast mode')

print('\nDone.')