"""
USGS_Vs30.py — Batch Vs30 lookup for all CITY_DB entries via USGS Global Vs30 Mosaic.

Mirrors domain_layer._lookup_vs30() and _site_class_from_vs30() for offline
validation.  Runs as a standalone script; results written to city_vs30_results.csv.

Public helpers (module-level):
  get_eshm20_region(lat, lon)        -> region string ("main", "iceland", "swIslands")
  site_class_from_vs30(vs30)         -> EC8 site class string ("A"–"D")
  lookup_vs30_usgs(lat, lon)         -> (vs30_float | None, source_str)
"""

import time
import requests
import numpy as np
import pandas as pd

CITY_DB = {
    "rome": (41.90, 12.50), "milan": (45.46, 9.19), "naples": (40.85, 14.27),
    "palermo": (38.12, 13.36), "catania": (37.50, 15.09), "bologna": (44.50, 11.34),
    "florence": (43.77, 11.25), "venice": (45.44, 12.33), "turin": (45.07, 7.69),
    "genoa": (44.41, 8.93), "bari": (41.12, 16.87), "l'aquila": (42.35, 13.40),
    "amatrice": (42.63, 13.29), "catanzaro": (38.91, 16.59),
    "athens": (37.97, 23.73), "thessaloniki": (40.64, 22.94),
    "patras": (38.25, 21.73), "heraklion": (35.34, 25.13),
    "corinth": (37.94, 22.93), "kalamata": (37.04, 22.11),
    "istanbul": (41.02, 28.97), "izmir": (38.42, 27.14),
    "ankara": (39.93, 32.86), "bursa": (40.20, 29.06),
    "adapazari": (40.78, 30.40), "duzce": (40.84, 31.16),
    "bucharest": (44.43, 26.10), "vrancea": (45.67, 26.72),
    "ploiesti": (44.95, 26.01),
    "belgrade": (44.79, 20.46), "skopje": (41.99, 21.43),
    "sarajevo": (43.84, 18.36), "zagreb": (45.81, 15.97),
    "sofia": (42.70, 23.32), "tirana": (41.33, 19.83),
    "podgorica": (42.44, 19.26), "pristina": (42.67, 21.17),
    "madrid": (40.42, -3.70), "barcelona": (41.39, 2.16),
    "seville": (37.39, -5.99), "granada": (37.18, -3.60),
    "lisbon": (38.72, -9.14), "porto": (41.15, -8.61),
    "lorca": (37.67, -1.70), "murcia": (37.98, -1.13),
    "bilbao": (43.26, -2.93), "pamplona": (42.82, -1.64),
    "paris": (48.86, 2.35), "marseille": (43.30, 5.37),
    "nice": (43.70, 7.27), "grenoble": (45.19, 5.72),
    "strasbourg": (48.58, 7.75),
    "berlin": (52.52, 13.40), "munich": (48.14, 11.58),
    "vienna": (48.21, 16.37), "innsbruck": (47.27, 11.40),
    "zurich": (47.38, 8.54), "basel": (47.56, 7.59),
    "bern": (46.95, 7.45), "geneva": (46.20, 6.14), "sion": (46.23, 7.36),
    "london": (51.51, -0.13), "edinburgh": (55.95, -3.19), "dublin": (53.33, -6.25),
    "oslo": (59.91, 10.75), "stockholm": (59.33, 18.07),
    "copenhagen": (55.68, 12.57), "helsinki": (60.17, 24.94),
    "amsterdam": (52.37, 4.90), "brussels": (50.85, 4.35),
    "warsaw": (52.23, 21.01), "prague": (50.08, 14.44),
    "reykjavik": (64.14, -21.94), "akureyri": (65.68, -18.09),
    "tbilisi": (41.69, 44.83), "yerevan": (40.18, 44.51), "baku": (40.41, 49.87),
    "algiers": (36.74, 3.06), "tunis": (36.82, 10.17),
    "nicosia": (35.17, 33.36), "limassol": (34.68, 33.04),
}

# Region routing (mirrors config.get_region_config)
def get_eshm20_region(lat, lon):
    if 62.0 <= lat <= 67.5 and -25.0 <= lon <= -12.5:
        return "iceland"
    if ((26.0 <= lat <= 30.5 and -18.5 <= lon <= -12.5) or
        (36.0 <= lat <= 40.5 and -32.0 <= lon <= -24.0) or
        (31.5 <= lat <= 33.5 and -17.5 <= lon <= -15.5)):
        return "swIslands"
    return "main"

# EC8 site class from Vs30 (mirrors domain_layer._site_class_from_vs30)
def site_class_from_vs30(vs30):
    if vs30 >= 800: return "A"
    if vs30 >= 360: return "B"
    if vs30 >= 180: return "C"
    return "D"

# USGS Global Vs30 Mosaic (Heath et al. 2020) ArcGIS identify endpoint
USGS_URL = (
    "https://earthquake.usgs.gov"
    "/arcgis/rest/services/eq/vs30_mosaic/MapServer/identify"
)
VS30_PIXEL_KEYS = ("Classify.Pixel Value", "Pixel Value", "value", "vs30")
VS30_MIN, VS30_MAX = 98.0, 2200.0

def _parse_vs30(results):
    for item in results:
        attrs = item.get("attributes", {}) if isinstance(item, dict) else {}
        for key in VS30_PIXEL_KEYS:
            raw = attrs.get(key)
            if raw is None or str(raw).strip().lower() in ("", "nodata", "null", "none"):
                continue
            try:
                v = float(raw)
                if VS30_MIN <= v <= VS30_MAX:
                    return v
            except Exception:
                pass
        raw_val = item.get("value") if isinstance(item, dict) else None
        if raw_val is not None:
            try:
                v = float(raw_val)
                if VS30_MIN <= v <= VS30_MAX:
                    return v
            except Exception:
                pass
    return None

def lookup_vs30_usgs(lat, lon, retries=2):
    if not (-56.0 <= lat <= 84.0):
        return None, "outside USGS coverage"
    d = 0.5
    params = {
        "f": "json",
        "geometry": f"{lon},{lat}",
        "geometryType": "esriGeometryPoint",
        "sr": "4326",
        "layers": "all",
        "tolerance": "2",
        "mapExtent": f"{lon-d},{lat-d},{lon+d},{lat+d}",
        "imageDisplay": "100,100,96",
        "returnGeometry": "false",
    }
    for attempt in range(retries):
        try:
            resp = requests.get(USGS_URL, params=params, timeout=15,
                                headers={"User-Agent": "eshm20_mcp/1.0"})
            resp.raise_for_status()
            data = resp.json()
            if "error" in data:
                raise RuntimeError(data["error"].get("message", str(data["error"])))
            vs30 = _parse_vs30(data.get("results", []))
            if vs30 is not None:
                return vs30, "USGS Global Vs30 Mosaic (Heath et al. 2020)"
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(0.8)
    return None, "USGS lookup failed"

if __name__ == "__main__":
    # Batch lookup: run as a standalone script.  Importing the module
    # exposes lookup_vs30_usgs and site_class_from_vs30 without side
    # effects.
    rows = []
    print(f"{'City':<15} {'Lat':>7} {'Lon':>8} {'Region':<10} {'Vs30':>7} {'EC8':>4} {'Source'}")
    print("-" * 80)

    for city, (lat, lon) in CITY_DB.items():
        region = get_eshm20_region(lat, lon)
        vs30, source = lookup_vs30_usgs(lat, lon)
        ec8 = site_class_from_vs30(vs30) if vs30 is not None else "?"
        vs30_disp = f"{vs30:.1f}" if vs30 else "N/A"
        print(f"{city.title():<15} {lat:>7.2f} {lon:>8.2f} {region:<10} {vs30_disp:>7} {ec8:>4}  {source}")
        rows.append({
            "city": city.title(),
            "lat": lat,
            "lon": lon,
            "eshm20_region": region,
            "vs30_m_s": vs30,
            "ec8_site_class": ec8,
            "vs30_source": source,
        })
        time.sleep(0.25)

    df = pd.DataFrame(rows)
    df.to_csv("city_vs30_results.csv", index=False)
    print(f"\nSaved {len(df)} rows → city_vs30_results.csv")
    print(f"Vs30 retrieved: {df['vs30_m_s'].notna().sum()}/{len(df)}")
    print(f"\nEC8 distribution:\n{df['ec8_site_class'].value_counts().to_string()}")
