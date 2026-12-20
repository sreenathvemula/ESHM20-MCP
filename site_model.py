"""
site_model.py — ESHM20 site model parameter lookup.

Handles three ESHM20 region formats:
  main      — eshm20_site_model_v06d.csv  (comma-separated, ~3 M points)
  iceland   — eshm20_iceland_site_model.xml   (NRML <siteModel>)
  swIslands — oceanic_site_model_5km.xml       (NRML <siteModel>)

Site parameters returned:
  vs30         : float   800 m/s ESHM20 reference rock (caller may override)
  vs30measured : bool    True
  z1pt0        : float   depth to Vs=1.0 km/s (m)
  z2pt5        : float   depth to Vs=2.5 km/s (km)
  region       : int     KothaEtAl2020ESHM20 regional c3 index (0–5)
                           0  generic / default
                           1  Attica (Greece)
                           2  Anatolia (Turkey)
                           3  Italy  [Iceland uses 3 for active volcanic zone]
                           4  Carpathians / Vrancea
                           5  other
  xvf          : float   distance to the volcanic front (km), used by the ESHM20
                           BC Hydro GMMs (subduction, Vrancea) to taper the
                           back-arc term; 150 = fore-arc / far, no back-arc term.
                           Must be passed into the OpenQuake Site (else OQ uses 0).

Public API:
  get_site_params(lat, lon)  ->  SiteParams
  get_vs30_fallback(lat, lon) -> (vs30_float | None, source_str)
"""

import io
import logging
import xml.etree.ElementTree as ET
import re
from dataclasses import dataclass, field
from typing import Optional, Any
import numpy as np
import math
from config import get_region_config, SITE_MODEL_PATHS
from gitlab_cache import fetch_file

logger = logging.getLogger(__name__)

# Default site params (ESHM20 reference rock, generic Europe)
_DEFAULTS: dict[str, Any] = dict(
    vs30=800.0, vs30measured=True, z1pt0=31.07, z2pt5=0.57,
    region=0, xvf=150.0
)


@dataclass
class SiteParams:
    vs30        : float = 800.0
    vs30measured: bool  = True
    z1pt0       : float = 31.07   # m  — ESHM20 reference rock
    z2pt5       : float = 0.57    # km — ESHM20 reference rock
    region      : int   = 0
    xvf         : float = 150.0   # km to volcanic front (BC Hydro back-arc taper); 150 = no back-arc term


# Per-region in-process caches.
# Each entry: (lats, lons, regions, z1pt0, z2pt5, xvf) — all np.arrays.
_cache: dict = {}   # key: region name ("main" | "iceland" | "swIslands")


# CSV loader (main region)
def _load_csv(region_name: str, path: str) -> bool:
    """Parse comma-delimited site model CSV into module-level numpy arrays."""
    if region_name in _cache:
        return True

    raw = fetch_file(path)
    if not raw:
        logger.warning(f"Could not fetch site model CSV from {path}. "
                       "Falling back to default site parameters.")
        return False

    try:
        # the CSV is comma-delimited, NOT tab-delimited.
        df = np.genfromtxt(
            io.StringIO(raw),
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
            autostrip=True,
        )
        # vs30measured is a string "TRUE"/"FALSE" in the CSV — not needed beyond
        # the hardcoded True in SiteParams, so we skip it here.
        _cache[region_name] = (
            df["lat"].astype(np.float32),
            df["lon"].astype(np.float32),
            df["region"].astype(np.int8),
            df["z1pt0"].astype(np.float32),
            df["z2pt5"].astype(np.float32),
            df["xvf"].astype(np.float32),
        )
        logger.info(f"Site model [{region_name}] CSV loaded: "
                    f"{len(df['lat']):,} grid points from {path}")
        return True
    except Exception as e:
        logger.warning(f"Site model CSV parse error [{region_name}]: {e}. Using defaults.")
        return False


# XML loader (Iceland and swIslands)
def _strip_ns(xml_text: str) -> str:
    xml_text = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", xml_text)
    return re.sub(r"(</?)\w+:", r"\1", xml_text)


def _load_xml(region_name: str, path: str) -> bool:
    """
    Parse an ESHM20 NRML <siteModel> XML file.

    Each <site> element carries: lat, lon, region, vs30, vs30Type,
    xvf, z1pt0, z2pt5.  We build numpy arrays identical to the CSV cache.
    """
    if region_name in _cache:
        return True

    raw = fetch_file(path)
    if not raw:
        logger.warning(f"Could not fetch site model XML from {path}. "
                       "Falling back to default site parameters.")
        return False

    try:
        root = ET.fromstring(_strip_ns(raw))
        lats, lons, regions, z1_arr, z2_arr, xvf_arr = [], [], [], [], [], []

        for site_el in root.iter("site"):
            lats.append(float(site_el.get("lat", 0.0)))
            lons.append(float(site_el.get("lon", 0.0)))
            regions.append(int(site_el.get("region", 0)))
            z1_arr.append(float(site_el.get("z1pt0", 31.07)))
            z2_arr.append(float(site_el.get("z2pt5", 0.57)))
            xvf_arr.append(float(site_el.get("xvf", 150.0)))

        if not lats:
            logger.warning(f"No <site> elements found in {path}.")
            return False

        _cache[region_name] = (
            np.array(lats,    dtype=np.float32),
            np.array(lons,    dtype=np.float32),
            np.array(regions, dtype=np.int8),
            np.array(z1_arr,  dtype=np.float32),
            np.array(z2_arr,  dtype=np.float32),
            np.array(xvf_arr, dtype=np.float32),
        )
        logger.info(f"Site model [{region_name}] XML loaded: "
                    f"{len(lats):,} grid points from {path}")
        return True
    except Exception as e:
        logger.warning(f"Site model XML parse error [{region_name}]: {e}. Using defaults.")
        return False


def _load_region(region_name: str) -> bool:
    """Load the site model for the given ESHM20 region name."""
    paths = SITE_MODEL_PATHS.get(region_name, {})
    csv_path = paths.get("csv")
    xml_path = paths.get("xml")

    if csv_path:
        return _load_csv(region_name, csv_path)
    if xml_path:
        return _load_xml(region_name, xml_path)

    logger.warning(f"No site model XML registered for region '{region_name}'.")
    return False


# Nearest-neighbour lookup
# Max angular distance (deg) to accept a nearest grid node. The ESHM20 site
# grids are ~0.1° spacing; ~2 cells tolerates legitimate near-edge points while
# rejecting coordinates that fall outside the grid (which would snap to an edge).
_GRID_TOL_DEG = 0.2


def _nn_lookup(region_name: str, lat: float, lon: float) -> Optional[SiteParams]:
    """
    Return SiteParams at the nearest cached grid point, or None.

    Longitude offsets are scaled by cos(lat) to approximate equal-area
    distances — important at high latitudes (e.g. Iceland, lat≈65°, where
    1° lon ≈ 47 km vs 1° lat ≈ 111 km).
    """
    if region_name not in _cache:
        return None
    lats, lons, regions, z1, z2, xvf = _cache[region_name]
    cos_lat = np.float32(np.cos(np.radians(lat)))
    dlat = lats - np.float32(lat)
    dlon = (lons - np.float32(lon)) * cos_lat
    d2  = dlat * dlat + dlon * dlon
    idx = int(np.argmin(d2))
    # Grid-bounds guard: get_region_config's routing boxes are larger than the
    # actual site grids, so a coordinate inside the box but outside the grid
    # would otherwise silently snap to a far edge node. Reject when the nearest
    # node is more than ~2 grid cells (~0.2°) away; the caller then falls back
    # to reference site defaults instead of using a bogus edge node.
    nearest_deg = float(np.sqrt(d2[idx]))
    if nearest_deg > _GRID_TOL_DEG:
        logger.warning(
            f"Site-model lookup for ({lat:.4f}, {lon:.4f}) in region "
            f"'{region_name}': nearest grid node is {nearest_deg:.3f}deg away "
            f"(> {_GRID_TOL_DEG}deg) — coordinate is outside the site grid; "
            f"falling back to reference site defaults."
        )
        return None
    return SiteParams(
        vs30         = 800.0,
        vs30measured = True,
        z1pt0        = float(z1[idx]),
        z2pt5        = float(z2[idx]),
        region       = int(regions[idx]),
        xvf          = float(xvf[idx]),
    )


# Hardcoded USGS Vs30 city fallback (Heath et al. 2020).
# Keyed by (round(lat, 2), round(lon, 2)).  Values retrieved via the USGS
# Global Vs30 Mosaic ArcGIS identify API for 81 European/MENA cities.
# Used when the live USGS API is unavailable.
_VS30_CITY_DB: dict[tuple[float, float], float] = {
    (41.90, 12.50): 600.0,  # Rome
    (45.46, 9.19): 600.0,  # Milan
    (40.85, 14.27): 157.0,  # Naples
    (38.12, 13.36): 597.0,  # Palermo
    (37.50, 15.09): 965.0,  # Catania
    (44.50, 11.34): 230.0,  # Bologna
    (43.77, 11.25): 233.0,  # Florence
    (45.44, 12.33): 526.0,  # Venice
    (45.07, 7.69): 232.0,  # Turin
    (44.41, 8.93): 803.0,  # Genoa
    (41.12, 16.87): 763.0,  # Bari
    (42.35, 13.40): 599.0,  # L'Aquila
    (42.63, 13.29): 1000.0,  # Amatrice
    (38.91, 16.59): 1000.0,  # Catanzaro
    (37.97, 23.73): 476.0,  # Athens
    (40.64, 22.94): 554.0,  # Thessaloniki
    (38.25, 21.73): 361.0,  # Patras
    (35.34, 25.13): 501.0,  # Heraklion
    (37.94, 22.93): 452.0,  # Corinth
    (37.04, 22.11): 323.0,  # Kalamata
    (41.02, 28.97): 600.0,  # Istanbul
    (38.42, 27.14): 528.0,  # Izmir
    (39.93, 32.86): 415.0,  # Ankara
    (40.20, 29.06): 467.0,  # Bursa
    (40.78, 30.40): 212.0,  # Adapazari
    (40.84, 31.16): 256.0,  # Duzce
    (44.43, 26.10): 290.0,  # Bucharest
    (45.67, 26.72): 827.0,  # Vrancea
    (44.95, 26.01): 288.0,  # Ploiesti
    (44.79, 20.46): 410.0,  # Belgrade
    (41.99, 21.43): 237.0,  # Skopje
    (43.84, 18.36): 459.0,  # Sarajevo
    (45.81, 15.97): 358.0,  # Zagreb
    (42.70, 23.32): 292.0,  # Sofia
    (41.33, 19.83): 311.0,  # Tirana
    (42.44, 19.26): 358.0,  # Podgorica
    (42.67, 21.17): 425.0,  # Pristina
    (40.42, -3.70): 669.0,  # Madrid
    (41.39, 2.16): 600.0,  # Barcelona
    (37.39, -5.99): 237.0,  # Seville
    (37.18, -3.60): 574.0,  # Granada
    (38.72, -9.14): 690.0,  # Lisbon
    (41.15, -8.61): 900.0,  # Porto
    (37.67, -1.70): 420.0,  # Lorca
    (37.98, -1.13): 254.0,  # Murcia
    (43.26, -2.93): 639.0,  # Bilbao
    (42.82, -1.64): 536.0,  # Pamplona
    (48.86, 2.35): 237.0,  # Paris
    (43.30, 5.37): 439.0,  # Marseille
    (43.70, 7.27): 340.0,  # Nice
    (45.19, 5.72): 526.0,  # Grenoble
    (48.58, 7.75): 202.0,  # Strasbourg
    (52.52, 13.40): 224.0,  # Berlin
    (48.14, 11.58): 297.0,  # Munich
    (48.21, 16.37): 353.0,  # Vienna
    (47.27, 11.40): 268.0,  # Innsbruck
    (47.38, 8.54): 783.0,  # Zurich
    (47.56, 7.59): 472.0,  # Basel
    (46.95, 7.45): 520.0,  # Bern
    (46.20, 6.14): 369.0,  # Geneva
    (46.23, 7.36): 700.0,  # Sion
    (51.51, -0.13): 477.0,  # London
    (55.95, -3.19): 733.0,  # Edinburgh
    (53.33, -6.25): 369.0,  # Dublin
    (59.91, 10.75): 610.0,  # Oslo
    (59.33, 18.07): 291.0,  # Stockholm
    (55.68, 12.57): 272.0,  # Copenhagen
    (60.17, 24.94): 323.0,  # Helsinki
    (52.37, 4.90): 283.0,  # Amsterdam
    (50.85, 4.35): 624.0,  # Brussels
    (52.23, 21.01): 243.0,  # Warsaw
    (50.08, 14.44): 900.0,  # Prague
    (64.14, -21.94): 293.0,  # Reykjavik
    (65.68, -18.09): 296.0,  # Akureyri
    (41.69, 44.83): 538.0,  # Tbilisi
    (40.18, 44.51): 457.0,  # Yerevan
    (40.41, 49.87): 279.0,  # Baku
    (36.74, 3.06): 412.0,  # Algiers
    (36.82, 10.17): 390.0,  # Tunis
    (35.17, 33.36): 310.0,  # Nicosia
    (34.68, 33.04): 370.0,  # Limassol
}


def get_vs30_fallback(lat: float, lon: float) -> tuple[float | None, str]:
    """Return a hardcoded USGS Vs30 value for (lat, lon), or None.

    Lookup strategy:
      1. Exact key match on (round(lat, 2), round(lon, 2)).
      2. Nearest-neighbour search restricted to entries within 0.5° (~55 km).

    Returns (vs30_m_s, source_string) or (None, reason_string).
    """
    key = (round(lat, 2), round(lon, 2))
    if key in _VS30_CITY_DB:
        vs30 = _VS30_CITY_DB[key]
        return vs30, "USGS Vs30 city DB – exact match (Heath et al. 2020, hardcoded)"

    # Nearest-neighbour fallback
    cos_lat = math.cos(math.radians(lat))
    best_d2  = float("inf")
    best_vs30 = None
    for (clat, clon), cvs30 in _VS30_CITY_DB.items():
        dlat = clat - lat
        dlon = (clon - lon) * cos_lat
        d2   = dlat * dlat + dlon * dlon
        if d2 < best_d2:
            best_d2   = d2
            best_vs30 = cvs30

    RADIUS_DEG = 0.5  # ~55 km
    if best_vs30 is not None and best_d2 <= RADIUS_DEG ** 2:
        dist_km = math.sqrt(best_d2) * 111.0
        return (
            best_vs30,
            f"USGS Vs30 city DB – nearest-neighbour ~{dist_km:.0f} km "
            "(Heath et al. 2020, hardcoded)",
        )

    return None, (
        f"No hardcoded Vs30 entry within {RADIUS_DEG}° of "
        f"({lat:.3f}, {lon:.3f})"
    )


# Public API
def get_site_params(lat: float, lon: float) -> SiteParams:
    """
    Return ESHM20 site parameters at the nearest grid point to (lat, lon).

    Routes to the correct region's site model file automatically.
    Falls back to SiteParams defaults if the file is unavailable.
    """
    region_name = get_region_config(lat, lon)["REGION"]

    if not _load_region(region_name):
        logger.debug(f"Site model unavailable for region='{region_name}', "
                     "using defaults.")
        return SiteParams(**_DEFAULTS)

    sp = _nn_lookup(region_name, lat, lon)
    if sp is None:
        return SiteParams(**_DEFAULTS)
    return sp
