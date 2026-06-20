"""
exposure.py — ESRM20 exposure model queries.

Fetches the pre-computed exposure CSVs from GitLab project 186
(_exposure_models/) and provides spatial queries by lat/lon.

File naming convention (in _exposure_models/ folder):
    Exposure_Model_{Country}_{Type}.csv
    Types: Res (residential) | Com (commercial) | Ind (industrial)

Each CSV row is an 'asset' — one or more co-located buildings of the same
GEM taxonomy, anchored at the population-weighted admin centroid.

Columns that vary by type
--------------------------
Res : BUILDINGS, DWELLINGS, SETTLEMENT_TYPE, AREA_PER_DWELLING_SQM
Com : BUILDINGS, OCCUPANCY_TYPE, AREA_PER_BUILDING_SQM
Ind : BUILDINGS, AREA_PER_BUILDING_SQM  (no OCCUPANCY_TYPE)

All three share:
    LONGITUDE, LATITUDE, TAXONOMY, MACRO_TAXONOMY,
    TOTAL_REPL_COST_EUR, COST_STRUCTURAL_EUR, COST_NONSTRUCTURAL_EUR,
    COST_CONTENTS_EUR, COST_PER_AREA_EUR, OCCUPANCY,
    OCCUPANTS_PER_ASSET (census-based total),
    OCCUPANTS_PER_ASSET_DAY, OCCUPANTS_PER_ASSET_NIGHT,
    OCCUPANTS_PER_ASSET_TRANSIT, OCCUPANTS_PER_ASSET_AVERAGE,
    NAME_X / ID_X (one or more admin levels, 1 = coarsest)

Public API
----------
get_exposure_at_point(lat, lon, country, radius_km, occ_types)
    → ExposureSummary  — all assets within radius + aggregated stats

get_replacement_cost_for_taxonomy(lat, lon, country, taxonomy, radius_km,
                                  occ_types)
    → dict with per_building_eur, total_repl_cost_eur, n_buildings, n_assets
      Returns None when no exposure data is available.
      NOTE: ESRM20 taxonomy strings (e.g. "CR+PC/LWAL+CDM/H:1") do not encode
      occupancy class, so pass occ_types explicitly when known to avoid loading
      all three CSV files unnecessarily.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from config import ESRM20_EXPO_PROJ, EXPO_REF
from gitlab_cache import fetch_file_from_project
from geocoder import normalize_country_name

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# In-process LRU cache: parsed CSV rows keyed by (country, occ_type).
# OrderedDict gives O(1) move-to-end so recently-used entries survive eviction.
# ---------------------------------------------------------------------------
_CSV_CACHE: OrderedDict[Tuple[str, str], List[dict]] = OrderedDict()
_MAX_CSV_CACHE = 60   # ~20 countries × 3 types


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------
_EARTH_R_KM = 6371.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (math.sin(d_lat / 2) ** 2
         + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2))
         * math.sin(d_lon / 2) ** 2)
    return 2.0 * _EARTH_R_KM * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val) if val.strip() else default
    except (ValueError, AttributeError):
        return default


def _finest_admin(row: dict, prefix: str) -> str:
    """
    Return the value of the finest (highest-numbered) non-empty NAME_X or
    ID_X column present in *row*. Iterates NAME_4 → NAME_1 (or ID_4 → ID_1)
    so the most spatially precise admin label is always chosen (e.g. municipality
    rather than region).
    """
    for lvl in (4, 3, 2, 1):
        val = (row.get(f"{prefix}_{lvl}") or "").strip()
        if val:
            return val
    return ""


def _parse_exposure_csv(text: str, occ_type: str) -> List[dict]:
    """
    Parse an exposure CSV into a list of asset dicts.

    Handles the three formats (Res / Com / Ind) by reading whichever
    columns are present in the header.
    """
    reader = csv.DictReader(io.StringIO(text))
    assets = []
    for row in reader:
        try:
            asset = {
                "lon"               : _safe_float(row.get("LONGITUDE", "0")),
                "lat"               : _safe_float(row.get("LATITUDE",  "0")),
                "taxonomy"          : (row.get("TAXONOMY") or "").strip(),
                "macro_taxonomy"    : (row.get("MACRO_TAXONOMY") or "").strip(),
                "buildings"         : _safe_float(row.get("BUILDINGS", "0")),
                "occupancy"         : (row.get("OCCUPANCY") or "").strip(),
                # Ind files have no OCCUPANCY_TYPE column → default "ALL"
                "occupancy_type"    : (row.get("OCCUPANCY_TYPE") or "ALL").strip(),
                "total_repl_cost"   : _safe_float(row.get("TOTAL_REPL_COST_EUR", "0")),
                "cost_structural"   : _safe_float(row.get("COST_STRUCTURAL_EUR", "0")),
                "cost_nonstructural": _safe_float(row.get("COST_NONSTRUCTURAL_EUR", "0")),
                "cost_contents"     : _safe_float(row.get("COST_CONTENTS_EUR", "0")),
                "cost_per_area"     : _safe_float(row.get("COST_PER_AREA_EUR", "0")),
                "occ_type_file"     : occ_type,
                # OCCUPANTS_PER_ASSET is the census-based residential total;
                # it differs from the time-of-day breakdown columns below.
                "occupants_total"   : _safe_float(row.get("OCCUPANTS_PER_ASSET", "0")),
                "occupants_day"     : _safe_float(row.get("OCCUPANTS_PER_ASSET_DAY", "0")),
                "occupants_night"   : _safe_float(row.get("OCCUPANTS_PER_ASSET_NIGHT", "0")),
                "occupants_transit" : _safe_float(row.get("OCCUPANTS_PER_ASSET_TRANSIT", "0")),
                "occupants_average" : _safe_float(row.get("OCCUPANTS_PER_ASSET_AVERAGE", "0")),
                # Finest available admin level (e.g. municipality, not region)
                "admin_name"        : _finest_admin(row, "NAME"),
                "admin_id"          : _finest_admin(row, "ID"),
            }

            # Res-specific columns
            if "DWELLINGS" in row:
                asset["dwellings"]          = _safe_float(row["DWELLINGS"])
                asset["settlement_type"]    = (row.get("SETTLEMENT_TYPE") or "").strip()
                asset["area_per_dwelling"]  = _safe_float(row.get("AREA_PER_DWELLING_SQM", "0"))
            else:
                asset["dwellings"]          = 0.0
                asset["settlement_type"]    = ""
                asset["area_per_dwelling"]  = 0.0

            # Com / Ind-specific column
            if "AREA_PER_BUILDING_SQM" in row:
                asset["area_per_building"] = _safe_float(row["AREA_PER_BUILDING_SQM"])
            else:
                asset["area_per_building"] = 0.0

            # Skip rows with no location
            if asset["lon"] == 0.0 and asset["lat"] == 0.0:
                continue

            assets.append(asset)
        except Exception as e:
            logger.debug(f"Row parse error in {occ_type} CSV: {e}")
            continue

    logger.info(f"Parsed {len(assets)} assets from {occ_type} CSV")
    return assets


# ---------------------------------------------------------------------------
# File fetching
# ---------------------------------------------------------------------------

_EXPOSURE_DIR = "_exposure_models"


def _fetch_country_exposure(country: str, occ_type: str) -> Optional[List[dict]]:
    """
    Fetch and parse Exposure_Model_{country}_{occ_type}.csv from GitLab
    project 186. Results are kept in an LRU cache across calls within the
    same server session.

    Parameters
    ----------
    country  : canonical filename component, e.g. "Albania"
    occ_type : "Res" | "Com" | "Ind"

    Returns
    -------
    list of asset dicts, or None if the file could not be fetched.
    """
    # Normalise endonyms / accented / spaced inputs to the EFEHR canonical
    # filename component (e.g. "Türkiye" -> "Turkey", "Czech Republic" ->
    # "Czechia") so the GitLab path resolves instead of silently 404-ing.
    country = normalize_country_name(country)

    cache_key = (country, occ_type)
    if cache_key in _CSV_CACHE:
        _CSV_CACHE.move_to_end(cache_key)
        return _CSV_CACHE[cache_key]

    file_path = f"{_EXPOSURE_DIR}/Exposure_Model_{country}_{occ_type}.csv"
    logger.info(f"Fetching exposure: {file_path}")

    text = fetch_file_from_project(ESRM20_EXPO_PROJ, file_path, ref=EXPO_REF)
    if not text:
        logger.warning(f"Exposure file not found: {file_path}")
        return None

    assets = _parse_exposure_csv(text, occ_type)
    if len(_CSV_CACHE) >= _MAX_CSV_CACHE:
        _CSV_CACHE.popitem(last=False)   # evict least-recently-used
    _CSV_CACHE[cache_key] = assets
    return assets


# ---------------------------------------------------------------------------
# Spatial filtering
# ---------------------------------------------------------------------------

def _filter_by_radius(assets: List[dict], lat: float, lon: float,
                      radius_km: float) -> List[dict]:
    """Return assets within radius_km of (lat, lon), sorted by distance."""
    result = []
    for a in assets:
        d = _haversine_km(lat, lon, a["lat"], a["lon"])
        if d <= radius_km:
            result.append({**a, "_dist_km": round(d, 3)})
    result.sort(key=lambda x: x["_dist_km"])
    return result


# ---------------------------------------------------------------------------
# Taxonomy matching
#
# Both the ESRM20 exposure assets and the GEM vulnerability query use the
# GEM building taxonomy format, but with different separator conventions:
#
#   ESRM20 asset  :  CR+PC/LWAL+CDM+LFC:9.0/H:1   (slash/colon separators)
#   GEM query     :  CR-LFINF-CDM-0_H4              (hyphen/underscore separators)
#
# Strategy: extract the material prefix (always first alpha token) and height
# range from both strings, then check for material equality and height overlap.
#
# Material prefixes used in ESRM20/GEM:
#   CR  = concrete reinforced (RC)
#   MUR = masonry unreinforced
#   MCF = masonry confined frame
#   MR  = masonry reinforced
#   MIX = mixed masonry
#   S   = steel
#   W   = wood / timber
# ---------------------------------------------------------------------------

_GEM_MATERIAL_MAP: Dict[str, str] = {
    "CR" : "concrete",
    "MUR": "masonry",
    "MCF": "masonry",
    "MR" : "masonry",
    "MIX": "masonry",
    "S"  : "steel",
    "W"  : "wood",
}


def _extract_material(taxonomy: str) -> Optional[str]:
    """
    Extract the material category from a GEM taxonomy string.

    Takes the first purely alphabetic token (before any /, -, +, : character).
    CR+PC → CR → 'concrete'.  S/LFM → S → 'steel'.
    """
    m = re.match(r"([A-Za-z]+)", taxonomy.strip())
    if not m:
        return None
    return _GEM_MATERIAL_MAP.get(m.group(1).upper())


def _extract_height_range(taxonomy: str) -> Optional[Tuple[int, int]]:
    """
    Extract (min_floors, max_floors) from any GEM taxonomy format.

    Handles:
      ESRM20 H:1        → (1, 1)
      ESRM20 HBET:3-5   → (3, 5)
      ESRM20 HBET:6-    → (6, 999)   open-ended
      GEM    -H4 / _H4  → (4, 4)
      GEM    0H2 / 0H4  → (2, 2) / (4, 4)   (canonical alias form, e.g.
                          CR-LFINF-CDL-0H2 / CR-LFINF-CDM-0H4)
    Returns None if no height information is present.
    """
    # HBET range checked BEFORE open-ended to avoid partial match on HBET:3-5
    m = re.search(r"HBET:(\d+)-(\d+)", taxonomy)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"HBET:(\d+)-", taxonomy)
    if m:
        return int(m.group(1)), 999
    m = re.search(r"H:(\d+)", taxonomy)
    if m:
        n = int(m.group(1))
        return n, n
    # Trailing GEM height token. HBET/H: are already ruled out above, so any
    # trailing "H<digits>" is the height — match it regardless of the preceding
    # character. The previous pattern r"[-_]H(\d+)$" required a '-'/'_' before
    # 'H' and so silently FAILED on the canonical alias forms '...0H2'/'...0H4'
    # (a digit precedes H), disabling height filtering for the most common RC
    # building types.
    m = re.search(r"H(\d+)$", taxonomy)
    if m:
        n = int(m.group(1))
        return n, n
    return None


def _taxonomy_score(asset_taxonomy: str, asset_macro: str,
                    gem_taxonomy: str) -> float:
    """
    Compute a 0-1 similarity score between an ESRM20 exposure asset
    and a GEM vulnerability taxonomy query.

    Scoring
    -------
    0.6  material categories match  (e.g. both concrete, both masonry)
    0.4  height floor ranges overlap (e.g. H:2 overlaps with _H2 or HBET:1-3)
    1.0  both match

    Note: a height-only match (material mismatch) returns 0.4, not 0.0.
    Height-only matches are excluded at the caller via the >= 0.6 threshold
    to prevent cross-material false positives.
    """
    score = 0.0

    asset_mat = _extract_material(asset_taxonomy)
    query_mat = _extract_material(gem_taxonomy)
    if asset_mat and query_mat and asset_mat == query_mat:
        score += 0.6

    asset_h = _extract_height_range(asset_taxonomy)
    query_h = _extract_height_range(gem_taxonomy)
    if asset_h and query_h:
        a_min, a_max = asset_h
        q_min, q_max = query_h
        if a_max >= q_min and a_min <= q_max:
            score += 0.4

    return min(score, 1.0)


# ---------------------------------------------------------------------------
# ExposureAsset and ExposureSummary dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ExposureAsset:
    """Single row from an exposure CSV, enriched with distance."""
    lat:                    float
    lon:                    float
    dist_km:                float
    taxonomy:               str
    macro_taxonomy:         str
    buildings:              float
    dwellings:              float
    occupancy:              str       # "Res" | "Com" | "Ind"
    occupancy_type:         str       # "ALL", "Offices", "Trade", "Hotels", etc.
    settlement_type:        str       # "URBAN" | "RURAL" | ""
    area_per_unit_sqm:      float     # per dwelling (Res) or per building (Com/Ind)
    cost_per_area_eur:      float
    total_repl_cost_eur:    float
    cost_structural_eur:    float
    cost_nonstructural_eur: float
    cost_contents_eur:      float
    # occupants_total = OCCUPANTS_PER_ASSET (census-based); distinct from time-of-day fields
    occupants_total:        float
    occupants_day:          float
    occupants_night:        float
    occupants_transit:      float
    occupants_average:      float
    admin_name:             str       # finest available administrative unit name
    admin_id:               str       # finest available administrative unit ID (string)


def _asset_from_dict(d: dict) -> ExposureAsset:
    # Res assets (dwellings > 0): area is per dwelling unit.
    # Com/Ind assets (dwellings == 0): area is per building.
    area_raw = (
        d.get("area_per_dwelling")
        if d.get("dwellings", 0) > 0
        else d.get("area_per_building", 0.0)
    )
    area = float(area_raw) if area_raw is not None else 0.0
    return ExposureAsset(
        lat                   = d["lat"],
        lon                   = d["lon"],
        dist_km               = d.get("_dist_km", 0.0),
        taxonomy              = d["taxonomy"],
        macro_taxonomy        = d["macro_taxonomy"],
        buildings             = d["buildings"],
        dwellings             = d.get("dwellings", 0.0),
        occupancy             = d["occupancy"],
        occupancy_type        = d["occupancy_type"],
        settlement_type       = d.get("settlement_type", ""),
        area_per_unit_sqm     = area,
        cost_per_area_eur     = d["cost_per_area"],
        total_repl_cost_eur   = d["total_repl_cost"],
        cost_structural_eur   = d["cost_structural"],
        cost_nonstructural_eur= d["cost_nonstructural"],
        cost_contents_eur     = d["cost_contents"],
        occupants_total       = d.get("occupants_total", 0.0),
        occupants_day         = d["occupants_day"],
        occupants_night       = d["occupants_night"],
        occupants_transit     = d.get("occupants_transit", 0.0),
        occupants_average     = d["occupants_average"],
        admin_name            = d["admin_name"],
        admin_id              = d["admin_id"],
    )


@dataclass
class ExposureSummary:
    """Aggregated exposure for a city/point query."""
    query_lat:   float
    query_lon:   float
    country:     str
    radius_km:   float
    n_assets:    int
    assets:      List[ExposureAsset] = field(default_factory=list)

    # Aggregated totals across all matched assets
    total_buildings:          float = 0.0
    total_dwellings:          float = 0.0
    total_repl_cost_eur:      float = 0.0
    total_structural_eur:     float = 0.0
    total_nonstructural_eur:  float = 0.0
    total_contents_eur:       float = 0.0
    total_occupants_total:    float = 0.0   # census-based sum
    total_occupants_day:      float = 0.0
    total_occupants_night:    float = 0.0
    total_occupants_transit:  float = 0.0
    total_occupants_avg:      float = 0.0

    # Per-taxonomy breakdown
    by_taxonomy:  Dict[str, dict] = field(default_factory=dict)
    by_occupancy: Dict[str, dict] = field(default_factory=dict)
    by_macro:     Dict[str, dict] = field(default_factory=dict)

    # Average cost per physical building structure (all occupancy types combined)
    avg_cost_per_building_eur: float = 0.0
    # Average cost per dwelling unit (Res assets only)
    avg_cost_per_dwelling_eur: float = 0.0


def _aggregate(assets: List[ExposureAsset], query_lat: float, query_lon: float,
               country: str, radius_km: float) -> ExposureSummary:
    """Aggregate a list of ExposureAsset objects into an ExposureSummary."""
    s = ExposureSummary(query_lat=query_lat, query_lon=query_lon,
                        country=country, radius_km=radius_km,
                        n_assets=len(assets), assets=assets)

    by_tax: Dict[str, dict] = {}
    by_occ: Dict[str, dict] = {}
    by_mac: Dict[str, dict] = {}

    total_bldgs_with_cost: float = 0.0
    total_cost_sum:        float = 0.0
    total_dwl_res:         float = 0.0
    total_cost_res:        float = 0.0

    for a in assets:
        s.total_buildings         += a.buildings
        s.total_dwellings         += a.dwellings
        s.total_repl_cost_eur     += a.total_repl_cost_eur
        s.total_structural_eur    += a.cost_structural_eur
        s.total_nonstructural_eur += a.cost_nonstructural_eur
        s.total_contents_eur      += a.cost_contents_eur
        s.total_occupants_total   += a.occupants_total
        s.total_occupants_day     += a.occupants_day
        s.total_occupants_night   += a.occupants_night
        s.total_occupants_transit += a.occupants_transit
        s.total_occupants_avg     += a.occupants_average

        if a.buildings > 0 and a.total_repl_cost_eur > 0:
            total_bldgs_with_cost += a.buildings
            total_cost_sum        += a.total_repl_cost_eur

        if a.occupancy == "Res" and a.dwellings > 0:
            total_dwl_res  += a.dwellings
            total_cost_res += a.total_repl_cost_eur

        # Per taxonomy
        t = a.taxonomy
        if t not in by_tax:
            by_tax[t] = {
                "macro_taxonomy"     : a.macro_taxonomy,
                "buildings"          : 0.0,
                "dwellings"          : 0.0,
                "total_repl_cost_eur": 0.0,
                "occupants_avg"      : 0.0,
                "n_assets"           : 0,
            }
        by_tax[t]["buildings"]          += a.buildings
        by_tax[t]["dwellings"]          += a.dwellings
        by_tax[t]["total_repl_cost_eur"] += a.total_repl_cost_eur
        by_tax[t]["occupants_avg"]       += a.occupants_average
        by_tax[t]["n_assets"]            += 1

        # Per occupancy (Res / Com / Ind + sub-type)
        occ_key = (f"{a.occupancy}/{a.occupancy_type}"
                   if a.occupancy_type != "ALL" else a.occupancy)
        if occ_key not in by_occ:
            by_occ[occ_key] = {
                "buildings"          : 0.0,
                "dwellings"          : 0.0,
                "total_repl_cost_eur": 0.0,
                "occupants_avg"      : 0.0,
                "n_assets"           : 0,
            }
        by_occ[occ_key]["buildings"]           += a.buildings
        by_occ[occ_key]["dwellings"]           += a.dwellings
        by_occ[occ_key]["total_repl_cost_eur"] += a.total_repl_cost_eur
        by_occ[occ_key]["occupants_avg"]       += a.occupants_average
        by_occ[occ_key]["n_assets"]            += 1

        # Per macro-taxonomy (first comma-delimited token)
        mac = a.macro_taxonomy.split(",")[0].strip()
        if mac not in by_mac:
            by_mac[mac] = {"buildings": 0.0, "total_repl_cost_eur": 0.0, "n_assets": 0}
        by_mac[mac]["buildings"]           += a.buildings
        by_mac[mac]["total_repl_cost_eur"] += a.total_repl_cost_eur
        by_mac[mac]["n_assets"]            += 1

    if total_bldgs_with_cost > 0:
        s.avg_cost_per_building_eur = total_cost_sum / total_bldgs_with_cost
    if total_dwl_res > 0:
        s.avg_cost_per_dwelling_eur = total_cost_res / total_dwl_res

    # Round aggregates
    s.total_buildings          = round(s.total_buildings, 1)
    s.total_dwellings          = round(s.total_dwellings, 1)
    s.total_repl_cost_eur      = round(s.total_repl_cost_eur, 2)
    s.total_structural_eur     = round(s.total_structural_eur, 2)
    s.total_nonstructural_eur  = round(s.total_nonstructural_eur, 2)
    s.total_contents_eur       = round(s.total_contents_eur, 2)
    s.total_occupants_total    = round(s.total_occupants_total, 1)
    s.total_occupants_day      = round(s.total_occupants_day, 1)
    s.total_occupants_night    = round(s.total_occupants_night, 1)
    s.total_occupants_transit  = round(s.total_occupants_transit, 1)
    s.total_occupants_avg      = round(s.total_occupants_avg, 1)
    s.avg_cost_per_building_eur = round(s.avg_cost_per_building_eur, 2)
    s.avg_cost_per_dwelling_eur = round(s.avg_cost_per_dwelling_eur, 2)

    # Enrich taxonomy breakdown with per-unit cost figures
    for t, info in by_tax.items():
        info["cost_per_building_eur"] = (
            round(info["total_repl_cost_eur"] / info["buildings"], 2)
            if info["buildings"] > 0 and info["total_repl_cost_eur"] > 0 else 0.0
        )
        info["cost_per_dwelling_eur"] = (
            round(info["total_repl_cost_eur"] / info["dwellings"], 2)
            if info["dwellings"] > 0 and info["total_repl_cost_eur"] > 0 else 0.0
        )
        info["buildings"]           = round(info["buildings"], 1)
        info["dwellings"]           = round(info["dwellings"], 1)
        info["total_repl_cost_eur"] = round(info["total_repl_cost_eur"], 2)
        info["occupants_avg"]       = round(info["occupants_avg"], 1)

    s.by_taxonomy  = by_tax
    s.by_occupancy = by_occ
    s.by_macro     = by_mac

    return s


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_exposure_at_point(
    lat:       float,
    lon:       float,
    country:   str,
    radius_km: float = 30.0,
    occ_types: Optional[List[str]] = None,
) -> Optional[ExposureSummary]:
    """
    Return all exposure assets within radius_km of (lat, lon) for the given
    country.

    Parameters
    ----------
    lat, lon   : query coordinates
    country    : canonical country name matching the exposure filename component,
                 e.g. "Albania", "Bosnia_and_Herzegovina", "United_Kingdom".
                 Nominatim's address.country field maps directly once spaces are
                 replaced with underscores.
    radius_km  : search radius in km (default 30 — covers a typical NUTS-3 unit)
    occ_types  : subset of ["Res", "Com", "Ind"] to query (default: all three)

    Returns
    -------
    ExposureSummary or None if no exposure data is available for the country.
    """
    if occ_types is None:
        occ_types = ["Res", "Com", "Ind"]

    all_assets: List[ExposureAsset] = []
    found_any_file = False

    for occ in occ_types:
        rows = _fetch_country_exposure(country, occ)
        if rows is None:
            continue
        found_any_file = True
        nearby = _filter_by_radius(rows, lat, lon, radius_km)
        for d in nearby:
            all_assets.append(_asset_from_dict(d))

    if not found_any_file:
        logger.warning(f"No exposure files found for country={country!r}")
        return None

    logger.info(
        f"get_exposure_at_point ({lat:.3f},{lon:.3f}) r={radius_km}km "
        f"country={country}: {len(all_assets)} assets"
    )
    return _aggregate(all_assets, lat, lon, country, radius_km)


def get_replacement_cost_for_taxonomy(
    lat:       float,
    lon:       float,
    country:   str,
    taxonomy:  str,
    radius_km: float = 30.0,
    occ_types: Optional[List[str]] = None,
) -> Optional[dict]:
    """
    Find the best-matching replacement cost for a given GEM taxonomy string
    at a given location, drawn from the ESRM20 exposure model.

    Matching uses material type and height class similarity.
    Falls back to the average over all assets if no material match is found.

    NOTE: ESRM20 taxonomy strings (e.g. "CR+PC/LWAL+CDM/H:1") do not contain
    occupancy keywords, so pass occ_types explicitly when the occupancy class
    is known to avoid loading all three CSV files unnecessarily.

    Returns
    -------
    dict with keys:
        per_building_eur            : float  — replacement cost per physical building
        avg_occupants_per_building  : float  — average occupants per building
        total_repl_cost_eur         : float  — total replacement cost of matched assets
        n_buildings                 : float  — number of buildings in matched assets
        n_assets                    : int    — number of CSV rows matched
        best_match_taxonomy         : str    — ESRM20 taxonomy with highest score
        best_match_macro            : str    — simplified material label
        best_match_score            : float  — 0-1 similarity score
        cost_per_area_eur_m2        : float  — EUR/m² for the best-matched taxonomy
        source                      : str

    Returns None if no exposure data is available.
    """
    if occ_types is None:
        occ_types = ["Res", "Com", "Ind"]

    summary = get_exposure_at_point(lat, lon, country, radius_km, occ_types)
    if summary is None or summary.n_assets == 0:
        return None

    # Score every asset; pick best overall
    best_asset = None
    best_score = -1.0
    for a in summary.assets:
        score = _taxonomy_score(a.taxonomy, a.macro_taxonomy, taxonomy)
        if score > best_score:
            best_score = score
            best_asset = a

    # Keep only material-matching assets (score >= 0.6)
    matched = [a for a in summary.assets
               if _taxonomy_score(a.taxonomy, a.macro_taxonomy, taxonomy) >= 0.6]

    if not matched:
        # No material match — fall back to all assets
        matched = summary.assets
        best_score = 0.0
        best_asset = matched[0] if matched else None

    total_cost_matched = sum(a.total_repl_cost_eur for a in matched)
    total_bldg_matched = sum(a.buildings for a in matched)
    total_occ_matched  = sum(a.occupants_average for a in matched)
    per_bldg       = (total_cost_matched / total_bldg_matched
                      if total_bldg_matched > 0 else 0.0)
    avg_occ_per_bldg = (total_occ_matched / total_bldg_matched
                        if total_bldg_matched > 0 else 0.0)

    return {
        "per_building_eur"          : round(per_bldg, 2),
        "avg_occupants_per_building": round(avg_occ_per_bldg, 2),
        "total_repl_cost_eur"       : round(total_cost_matched, 2),
        "n_buildings"               : round(total_bldg_matched, 1),
        "n_assets"                  : len(matched),
        "best_match_taxonomy"       : best_asset.taxonomy if best_asset else "",
        "best_match_macro"          : best_asset.macro_taxonomy if best_asset else "",
        "best_match_score"          : round(best_score, 2),
        "cost_per_area_eur_m2"      : round(best_asset.cost_per_area_eur, 2) if best_asset else 0.0,
        "source"                    : "ESRM20 exposure model (Crowley et al. 2021)",
        "radius_km_used"            : radius_km,
        "country"                   : country,
    }


def exposure_summary_to_dict(s: ExposureSummary) -> dict:
    """
    Serialise an ExposureSummary to a JSON-serialisable dict for MCP responses.
    Assets list is condensed to top-10 nearest for brevity.
    """
    top_assets = [
        {
            "dist_km"             : a.dist_km,
            "lat"                 : a.lat,
            "lon"                 : a.lon,
            "taxonomy"            : a.taxonomy,
            "macro_taxonomy"      : a.macro_taxonomy,
            "occupancy"           : a.occupancy,
            "occupancy_type"      : a.occupancy_type,
            "buildings"           : round(a.buildings, 2),
            "dwellings"           : round(a.dwellings, 2) if a.dwellings else None,
            "settlement_type"     : a.settlement_type or None,
            "area_per_unit_sqm"   : a.area_per_unit_sqm,
            "cost_per_area_eur"   : a.cost_per_area_eur,
            "total_repl_cost_eur" : round(a.total_repl_cost_eur, 2),
            "cost_per_building_eur": (
                round(a.total_repl_cost_eur / a.buildings, 2)
                if a.buildings > 0 else None
            ),
            "cost_per_dwelling_eur": (
                round(a.total_repl_cost_eur / a.dwellings, 2)
                if a.dwellings > 0 else None
            ),
            "occupants_total"     : round(a.occupants_total, 1),
            "occupants_day"       : round(a.occupants_day, 1),
            "occupants_night"     : round(a.occupants_night, 1),
            "occupants_transit"   : round(a.occupants_transit, 1),
            "occupants_avg"       : round(a.occupants_average, 1),
            "admin_name"          : a.admin_name,
            "admin_id"            : a.admin_id,
        }
        for a in s.assets[:10]
    ]

    return {
        "query_lat"       : s.query_lat,
        "query_lon"       : s.query_lon,
        "country"         : s.country,
        "radius_km"       : s.radius_km,
        "n_assets_found"  : s.n_assets,
        "aggregated_totals": {
            "buildings"              : s.total_buildings,
            "dwellings"              : s.total_dwellings,
            "total_repl_cost_eur"    : s.total_repl_cost_eur,
            "cost_structural_eur"    : s.total_structural_eur,
            "cost_nonstructural_eur" : s.total_nonstructural_eur,
            "cost_contents_eur"      : s.total_contents_eur,
            "occupants_total"        : s.total_occupants_total,
            "occupants_day"          : s.total_occupants_day,
            "occupants_night"        : s.total_occupants_night,
            "occupants_transit"      : s.total_occupants_transit,
            "occupants_average"      : s.total_occupants_avg,
            "avg_cost_per_building_eur": s.avg_cost_per_building_eur,
            "avg_cost_per_dwelling_eur": s.avg_cost_per_dwelling_eur,
            "avg_cost_by_occupancy"  : {
                occ: (round(info["total_repl_cost_eur"] / info["buildings"], 2)
                      if info.get("buildings", 0) > 0 else 0.0)
                for occ, info in s.by_occupancy.items()
                if info.get("buildings", 0) > 0
            },
        },
        "by_occupancy"         : s.by_occupancy,
        "by_macro_taxonomy"    : s.by_macro,
        "top_10_nearest_assets": top_assets,
        "data_source"          : (
            "ESRM20 exposure model v1.0 — Crowley H et al. (2021). "
            "European Seismic Risk Model. EFEHR Technical Report 002. "
            "DOI: 10.7414/EUC-EFEHR-TR002-ESRM20"
        ),
    }