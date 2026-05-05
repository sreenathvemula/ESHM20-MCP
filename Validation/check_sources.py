from datetime import datetime
import sys
import logging
from pathlib import Path

logging.basicConfig(level=logging.WARNING)  # suppress info noise during probing
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ── Tee: mirror ALL print() output to both stdout and a timestamped log file ─
class _Tee:
    def __init__(self, stream, log_path: Path):
        self._stream   = stream
        self._log_file = log_path.open("w", encoding="utf-8")

    def write(self, data):
        self._stream.write(data)    # → terminal
        self._log_file.write(data)  # → file

    def flush(self):
        self._stream.flush()
        self._log_file.flush()

    def __getattr__(self, name):    # proxy .encoding, .isatty(), etc.
        return getattr(self._stream, name)


_LOG_PATH  = Path(__file__).parent / "check_sources_{}.log".format(
    datetime.now().strftime("%Y%m%d_%H%M%S")
)
_tee       = _Tee(sys.stdout, _LOG_PATH)
sys.stdout = _tee

print(f"# Log file : {_LOG_PATH}")
print(f"# Started  : {datetime.now().isoformat(timespec='seconds')}")
print()


# ── Import your modules ──────────────────────────────────────────────────────
from config import get_region_config, get_trt_distances, TRT_DISTANCES_MAIN

from source_loader import (
    _get_highest_weight_branch,
    _xml_files_in,
    _substitute_maxmag_mid,
    _fast_dist_for_path,
    _load_xml_files,
    _SHALLOW_DEFAULT_TRTS,
    _get_sorted_asm_paths,
)


# ── 1. Region routing ────────────────────────────────────────────────────────
print("=" * 70)
print("SECTION 1: Region routing for test cities")
print("=" * 70)

TEST_CITIES = [
    ("Naples",       40.85, 14.27),
    ("Ljubljana",    46.05, 14.51),
    ("Chisinau",     47.00, 28.86),
    ("Nice",         43.70,  7.27),
    ("London",       51.51, -0.13),
    ("Warsaw",       52.23, 21.01),
    ("Bucharest",    44.43, 26.10),

    # ── WESTERN EUROPE ─────────
    ("Lisbon",       38.72, -9.14),
    ("Paris",        48.86,  2.35),
    ("Dublin",       53.33, -6.25),
    ("Reykjavik",    64.13,-21.89),

    # ── IBERIAN HIGH-HAZARD ────
    ("Porto",        41.15, -8.62),

    # ── CENTRAL EUROPE ─────────
    ("Basel",        47.56,  7.59),
    ("Vienna",       48.21, 16.37),
    ("Berlin",       52.52, 13.40),
    ("Krakow",       50.06, 19.94),
    ("Bratislava",   48.15, 17.11),
    ("Budapest",     47.50, 19.04),

    # ── NORTHERN EUROPE ────────
    ("Oslo",         59.91, 10.75),
    ("Copenhagen",   55.68, 12.57),

    # ── SOUTHERN EUROPE ────────
    ("Rome",         41.90, 12.50),
    ("LAquila",      42.35, 13.40),

    # ── BALKANS / SOUTH-EAST EUR
    ("Tirana",       41.33, 19.83),
    ("Zagreb",       45.81, 15.97),
    ("Sofia",        42.70, 23.32),
    ("Athens",       37.98, 23.73),

    # ── TURKEY & CAUCASUS ──────
    ("Istanbul",     41.01, 28.97),
    ("Ankara",       39.93, 32.86),

    # ── ADDITIONAL SEISMICALLY I
    ("Dubrovnik",    42.65, 18.09),
    ("Vlore",        40.47, 19.49),
    ("Banja_Luka",   44.77, 17.19),
    ("Split",        43.51, 16.44),
]

for city, lat, lon in TEST_CITIES:
    cfg = get_region_config(lat, lon)
    print(f"  {city:15s}  lat={lat:6.2f} lon={lon:7.2f}  → REGION={cfg['REGION']}")


# ── 2. Distance thresholds actually applied in get_source_branches ───────────
print()
print("=" * 70)
print("SECTION 2: Distances computed in get_source_branches (fast=True, area_disc defaults)")
print("  Formula: asm_max_dist = Shallow_Default * 1.00  <-- no reduction for ASM")
print("           ssm_max_dist = Shallow_Default * 0.75   <-- fast-mode reduction")
print("           fsm_max_dist = Shallow_Default * 1.00")
print("=" * 70)

for region_name, sample_lat, sample_lon in [
    ("main",      48.86,  2.35),
    ("iceland",   64.15, -21.94),
    ("swIslands", 28.10, -15.42),
]:
    cfg    = get_region_config(sample_lat, sample_lon)
    td     = get_trt_distances(cfg)
    sd     = td.get("Shallow Default", 200.0)
    asm    = sd * 1
    ssm    = sd * 1.00
    fsm    = sd * 1.00
    deep   = td.get("Non-Subduction Deep", 500.0)
    iface  = td.get("Subduction Interface", 250.0)
    craton = td.get("Craton", 400.0)
    print(f"  Region: {cfg['REGION']:10s}")
    print(f"    Shallow Default (official): {sd:.0f} km")
    print(f"    asm_max_dist (fast, *1.00): {asm:.0f} km")
    print(f"    ssm_max_dist (fast, *1.00): {ssm:.0f} km")
    print(f"    fsm_max_dist (fast, *1.00): {fsm:.0f} km")
    print(f"    deep  (official):           {deep:.0f} km")
    print(f"    iface (official):           {iface:.0f} km")
    print(f"    craton (official):          {craton:.0f} km")
    print()


# ── 3. _fast_dist_for_path routing ───────────────────────────────────────────
print("=" * 70)
print("SECTION 3: _fast_dist_for_path — path → distance routing")
print("=" * 70)

main_cfg = get_region_config(48.0, 10.0)

test_paths = [
    "oq_computational/.../source_models/asm_v12e/asm_ver12e_winGT_fs017_hi_abgrs_maxmag_mid.xml",
    "oq_computational/.../source_models/deep_v12e/asm_deep_ver12e_winGT_fs017_hi_abgrs_maxmag_mid.xml",
    "oq_computational/.../source_models/interface_v12b/CaA_IF2222222_M40.xml",
    "oq_computational/.../source_models/volcanic_v12e/asm_volcanic_ver12e_winGT_fs017_hi_abgrs_maxmag_low.xml",
    "oq_computational/.../source_models/fsm_v09/fs_ver09e_model_aGR_SRA_MA_fMthr.xml",
    "oq_computational/.../source_models/ssm_v09/seis_ver12b_fMthr_asm_ver12e_winGT_fs017_agbrs_point.xml",
]

for fp in test_paths:
    dist  = _fast_dist_for_path(fp, main_cfg)
    fname = fp.split("/")[-1]
    print(f"  {fname[:60]:60s}  → {dist:.0f} km")


# ── 4. is_craton_site BUG demo ───────────────────────────────────────────────
print()
print("=" * 70)
print("SECTION 4: is_craton_site — shows the asm_paths[0] bug")
print("=" * 70)

main_cfg  = get_region_config(48.0, 10.0)
asm_paths = _xml_files_in(main_cfg.get("ASM_DIR"))
print(f"  Total ASM XML files in ASM_DIR: {len(asm_paths)}")
if asm_paths:
    print(f"  asm_paths[0]  (what is_craton_site and fast-mode craton probe sees):")
    print(f"    {asm_paths[0]}")
    print(f"  asm_paths[-1] (last file — may contain Craton zone BYAS061):")
    print(f"    {asm_paths[-1]}")
    for i, p in enumerate(asm_paths):
        print(f"    [{i:2d}] {Path(p).name}")
    print()
    print("  DIAGNOSIS: is_craton_site only loads asm_paths[0].")
    print("  The inline craton probe in get_source_branches only loads [_asm_area_paths[0]].")
    print("  If the Craton-TRT source (BYAS061) is NOT in asm_paths[0], craton is missed.")


# ── 5. Craton-probe fix vs current code ──────────────────────────────────────
print()
print("=" * 70)
print("SECTION 5: What the craton probe currently checks vs what it should check")
print("=" * 70)
print("  _load_xml_files(_asm_area_paths[:3], ...)  # top-3 by weight")
print()
print("  The craton zone BYAS061 (Poland/Baltic) has tectonicRegion='Craton'.")
print("  It is in asm_ver12e_winGT_fs017_hi_abgrs_maxmag_mid.xml (the 'hi_mid' file).")
print("  ASM files are sorted alphabetically. 'hi_abgrs_maxmag_mid' sorts ~mid-list.")
print("  If asm_paths[0] is e.g. 'hi_abgrs_maxmag_low', BYAS061 may not be in it —")
print("  but since all 9 branches contain the same Craton polygon with different a/b,")
print("  asm_paths[0] DOES contain Craton sources. The probe should work for Oslo/Stockholm.")
print("  Run the script to confirm which file is asm_paths[0].")


# ── 6. SSM distance fix summary ──────────────────────────────────────────────
print()
print("=" * 70)
print("SECTION 6: SSM distance — what to change for NW Europe")
print("=" * 70)
print("  Official ESHM20 SSM distance: 200 km (same as ASM, from INI).")
print("  Your code currently applies: 200 * 1 = 200 km in fast mode.")
print("  This is YOUR fast-mode reduction, not from ESHM20.")
print("  For NW Europe (Paris, Amsterdam, Luxembourg, Bern), SSM drives the hazard")
print("  at distances 100-200 km. Cutting it to 100 km drops those contributions.")
print()
print("  PROPOSED FIX in get_source_branches:")
print("    if ssm_max_dist is None:")
print("        td = get_trt_distances(region_cfg)")
print("        ssm_max_dist = td.get('Shallow Default', 200.0) * 0.75  # current")
print("        # Change the 0.75 to 1.0 for the wider SSM coverage:")
print("        # ssm_max_dist = td.get('Shallow Default', 200.0)")
print("    # This does NOT violate official ESHM20 distances.")
print("    # 200 km IS the official value. You were applying a self-imposed half-distance.")


SEP = "=" * 72

for city_name, site_lat, site_lon in TEST_CITIES:
    print(f"\n{SEP}")
    print(f"CITY: {city_name}  ({site_lat}, {site_lon})")
    print(SEP)

    region_cfg   = get_region_config(site_lat, site_lon)
    _td_all      = get_trt_distances(region_cfg)
    region       = region_cfg["REGION"]

    # ── defaults as computed in get_source_branches ──────────────────────────
    area_disc    = 20.0
    asm_max_dist = _td_all.get("Shallow Default", 200.0) * 1
    ssm_max_dist = _td_all.get("Shallow Default", 200.0) * 0.75
    fsm_max_dist = _td_all.get("Shallow Default", 200.0)

    print(f"  region       = {region}")
    print(f"  area_disc    = {area_disc} km")
    print(f"  asm_max_dist = {asm_max_dist:.0f} km")
    print(f"  ssm_max_dist = {ssm_max_dist:.0f} km")
    print(f"  fsm_max_dist = {fsm_max_dist:.0f} km")

    # ── Step 1: _get_highest_weight_branch ───────────────────────────────────
    best_bid, hw_branch_paths, hw_wt = _get_highest_weight_branch(region_cfg)
    print(f"\n  _get_highest_weight_branch:")
    print(f"    best_bid      = '{best_bid}'")
    print(f"    hw_wt         = {hw_wt:.6f}")
    print(f"    hw_branch_paths ({len(hw_branch_paths)} files):")
    for fp in hw_branch_paths:
        print(f"      {Path(fp).name}")

    if not hw_branch_paths:
        print("  ERROR: hw_branch_paths is empty — LT XML unavailable or cache miss")
        continue

    # ── Step 2: loop over hw_branch_paths ────────────────────────────────────
    print(f"\n  Fast-mode file loop:")
    branches_fast = []
    loaded_any    = False

    for fp_orig in hw_branch_paths:
        fp       = _substitute_maxmag_mid(fp_orig)
        lp       = fp.lower()
        dist     = _fast_dist_for_path(fp, region_cfg)
        is_iface = "/interface" in lp or "/iface" in lp
        sub_done = (fp != fp_orig)

        print(f"\n    file         : {Path(fp).name}")
        if sub_done:
            print(f"    (substituted): {Path(fp_orig).name} → {Path(fp).name}")
        print(f"    dist         : {dist:.0f} km")
        print(f"    is_interface : {is_iface}")

        loaded = _load_xml_files(
            [fp], site_lat, site_lon,
            max_dist_km=dist,
            area_disc=area_disc,
            approx_complex_as_simple=is_iface,
        )

        if not loaded:
            print(f"    loaded srcs  : 0  ← ALL SOURCES BEYOND {dist:.0f} km or fetch failed")
        else:
            for label, srcs in loaded:
                trt_counts = {}
                for s in srcs:
                    trt_counts[s.tectonic_region_type] = trt_counts.get(
                        s.tectonic_region_type, 0
                    ) + 1
                print(f"    loaded srcs  : {len(srcs)} sources  (label='{label}')")
                for trt, n in sorted(trt_counts.items()):
                    print(f"      TRT '{trt}': {n} sources")
                branches_fast.append((f"fast_{label}", srcs, 1.0))
                loaded_any = True

    # ── Step 3: craton probe ──────────────────────────────────────────────────
    _run_craton_supplement = (region == "main")
    print(f"\n  craton supplement enabled: {_run_craton_supplement}")

    if _run_craton_supplement:
        _all_asm_paths  = _xml_files_in(region_cfg.get("ASM_DIR"))
        _asm_area_paths = [
            fp2 for fp2 in _all_asm_paths
            if "twingr" not in Path(fp2).stem.lower()
        ]
        print(f"  ASM files (excl twingr): {len(_asm_area_paths)}")

        # craton probe — exactly as in your code
        _use_all_branches = False
        for _lbl, _srcs in _load_xml_files(
            [_asm_area_paths[0]] if _asm_area_paths else [],
            site_lat, site_lon,
            max_dist_km=asm_max_dist + 50,
            area_disc=50.0,
        ):
            craton_srcs = [
                s for s in _srcs
                if s.tectonic_region_type.lower() not in _SHALLOW_DEFAULT_TRTS
            ]
            print(f"  craton probe file    : {Path(_asm_area_paths[0]).name}")
            print(f"  craton probe srcs    : {len(_srcs)} total, "
                  f"{len(craton_srcs)} non-shallow-default (Craton TRT)")
            if craton_srcs:
                _use_all_branches = True
                print(f"  → CRATON SITE detected")
                for s in craton_srcs:
                    print(f"      source_id='{s.source_id}'  TRT='{s.tectonic_region_type}'")
            else:
                print(f"  → ACTIVE/SUBDUCTION SITE (no Craton TRT sources within "
                      f"{asm_max_dist + 50:.0f} km)")
            break

        if not _asm_area_paths:
            print("  craton probe: no ASM files found")

        # ── Step 4: ASM supplement branches ──────────────────────────────────
        print(f"\n  ASM supplement (_use_all_branches={_use_all_branches}):")
        _sorted_asm = _get_sorted_asm_paths(region_cfg, _asm_area_paths)
        print(f"  Top-5 ASM by LT weight:")
        for _fp2, _stem2, _raw_wt2 in _sorted_asm[:5]:
            print(f"    wt={_raw_wt2:.5f}  {_stem2}")

        max_asm_branches = 5
        _top_asm         = _sorted_asm[:max_asm_branches]

        craton_dist  = _td_all.get("Craton", 400.0)
        shallow_dist = _td_all.get("Shallow Default", 200.0)
        use_dist     = craton_dist if _use_all_branches else shallow_dist

        _n_asm_loaded = 0
        _n_asm_srcs   = 0
        for _fp2, _stem2, _raw_wt2 in _top_asm:
            for _lbl2, _srcs2 in _load_xml_files(
                [_fp2], site_lat, site_lon,
                max_dist_km=use_dist,
                area_disc=area_disc,
            ):
                if _srcs2:
                    _n_asm_loaded += 1
                    _n_asm_srcs   += len(_srcs2)
                    trt_c = {}
                    for s in _srcs2:
                        trt_c[s.tectonic_region_type] = trt_c.get(
                            s.tectonic_region_type, 0
                        ) + 1
                    print(f"    ASM loaded: {_stem2}  wt={_raw_wt2:.5f}  "
                          f"{len(_srcs2)} srcs  TRTs={dict(trt_c)}")
                else:
                    print(f"    ASM skip  : {_stem2}  wt={_raw_wt2:.5f}  "
                          f"0 srcs within {use_dist:.0f} km")

        print(f"\n  ASM summary: {_n_asm_loaded}/{len(_top_asm)} branches loaded, "
              f"{_n_asm_srcs} total sources")

    # ── Step 5: Final branch summary ─────────────────────────────────────────
    print(f"\n  fast_branches from hw_branch_paths loop: {len(branches_fast)}")
    for lbl, srcs, wt in branches_fast:
        print(f"    label='{lbl}'  n_srcs={len(srcs)}  wt={wt:.4f}")


print(f"\n{SEP}")
print("Done.")
print(f"\n# Finished : {datetime.now().isoformat(timespec='seconds')}")
print(f"# Log written to: {_LOG_PATH}")


# ── Restore stdout and close log file ────────────────────────────────────────
sys.stdout = _tee._stream
_tee.close()