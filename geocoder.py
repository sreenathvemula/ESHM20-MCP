"""
geocoder.py — European city geocoder for ESHM20 MCP.

Public API:
  get_city_latlon(city, country="")  ->  (lat, lon, source_str) | (None, None, "not found")
  get_country_from_latlon(lat, lon)  ->  (country_name, source) | (None, reason)

Strategy: built-in DB first (avoids geographic ambiguity), then Nominatim OSM.
"""

import json
import logging
import unicodedata
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

# ── Country-name normalisation ────────────────────────────────────────────────
# The ESRM20 exposure filenames and the European_Risk_*.csv "Name" column use a
# fixed set of ASCII English names with spaces written as underscores
# (e.g. Turkey, Czechia, North_Macedonia, Bosnia_and_Herzegovina, United_Kingdom).
# Nominatim's reverse geocoder (even with accept-language=en) returns endonyms or
# modern official names that diverge from these (Türkiye, Czech Republic, …),
# which previously produced 404s and silent None exposure/risk lookups. Map the
# common variants (accent-folded, lower-cased, spaces normalised) to the EFEHR
# canonical spelling.
_COUNTRY_ALIASES = {
    "turkiye": "Turkey", "turkey": "Turkey",
    "czech republic": "Czechia", "czechia": "Czechia", "cesko": "Czechia",
    "republic of north macedonia": "North_Macedonia",
    "north macedonia": "North_Macedonia", "macedonia": "North_Macedonia",
    "republic of moldova": "Moldova", "moldova": "Moldova",
    "bosnia and herzegovina": "Bosnia_and_Herzegovina", "bosnia": "Bosnia_and_Herzegovina",
    "great britain": "United_Kingdom", "united kingdom": "United_Kingdom", "uk": "United_Kingdom",
    "england": "United_Kingdom", "scotland": "United_Kingdom", "wales": "United_Kingdom",
    "northern ireland": "United_Kingdom",
    "republic of kosovo": "Kosovo", "kosova": "Kosovo", "kosovo": "Kosovo",
    "hellenic republic": "Greece", "hellas": "Greece", "ellada": "Greece",
    "crna gora": "Montenegro",
    "republika srbija": "Serbia", "srbija": "Serbia",
    "republic of ireland": "Ireland", "eire": "Ireland",
    "isle of man": "Isle_of_Man",
}


def normalize_country_name(raw):
    """Map a raw country string (Nominatim endonym, user input, accented form) to
    the EFEHR canonical exposure/risk spelling (ASCII, spaces -> underscores).

    Unknown countries fall through accent-folded with spaces underscored, which
    already matches the EFEHR convention for the simple single-word cases
    (Italy, France, Spain, …).
    """
    if not raw:
        return raw
    folded = "".join(
        c for c in unicodedata.normalize("NFKD", str(raw))
        if not unicodedata.combining(c)
    )
    key = folded.lower().replace("_", " ").strip()
    if key in _COUNTRY_ALIASES:
        return _COUNTRY_ALIASES[key]
    return folded.strip().replace(" ", "_")

# Built-in city database covering frequently queried European cities.
# Keyed by lowercase city name; values are (lat, lon) WGS-84.

CITY_DB = {
    # Italy
    "rome": (41.90, 12.50), "milan": (45.46, 9.19), "naples": (40.85, 14.27),
    "palermo": (38.12, 13.36), "catania": (37.50, 15.09), "bologna": (44.50, 11.34),
    "florence": (43.77, 11.25), "venice": (45.44, 12.33), "turin": (45.07, 7.69),
    "genoa": (44.41, 8.93), "bari": (41.12, 16.87), "l'aquila": (42.35, 13.40),
    "amatrice": (42.63, 13.29), "catanzaro": (38.91, 16.59),
    # Greece
    "athens": (37.97, 23.73), "thessaloniki": (40.64, 22.94),
    "patras": (38.25, 21.73), "heraklion": (35.34, 25.13),
    "corinth": (37.94, 22.93), "kalamata": (37.04, 22.11),
    # Turkey (western, ESHM20-relevant)
    "istanbul": (41.02, 28.97), "izmir": (38.42, 27.14),
    "ankara": (39.93, 32.86), "bursa": (40.20, 29.06),
    "adapazari": (40.78, 30.40), "duzce": (40.84, 31.16),
    # Romania
    "bucharest": (44.43, 26.10), "vrancea": (45.67, 26.72),
    "ploiesti": (44.95, 26.01),
    # Balkans
    "belgrade": (44.79, 20.46), "skopje": (41.99, 21.43),
    "sarajevo": (43.84, 18.36), "zagreb": (45.81, 15.97),
    "sofia": (42.70, 23.32), "tirana": (41.33, 19.83),
    "podgorica": (42.44, 19.26), "pristina": (42.67, 21.17),
    # Iberian Peninsula
    "madrid": (40.42, -3.70), "barcelona": (41.39, 2.16),
    "seville": (37.39, -5.99), "granada": (37.18, -3.60),
    "lisbon": (38.72, -9.14), "porto": (41.15, -8.61),
    "lorca": (37.67, -1.70), "murcia": (37.98, -1.13),
    "bilbao": (43.26, -2.93), "pamplona": (42.82, -1.64),
    # France
    "paris": (48.86, 2.35), "marseille": (43.30, 5.37),
    "nice": (43.70, 7.27), "grenoble": (45.19, 5.72),
    "strasbourg": (48.58, 7.75),
    # Germany / Austria
    "berlin": (52.52, 13.40), "munich": (48.14, 11.58),
    "vienna": (48.21, 16.37), "innsbruck": (47.27, 11.40),
    # Switzerland
    "zurich": (47.38, 8.54), "basel": (47.56, 7.59),
    "bern": (46.95, 7.45), "geneva": (46.20, 6.14), "sion": (46.23, 7.36),
    # UK / Ireland
    "london": (51.51, -0.13), "edinburgh": (55.95, -3.19), "dublin": (53.33, -6.25),
    # Scandinavia
    "oslo": (59.91, 10.75), "stockholm": (59.33, 18.07),
    "copenhagen": (55.68, 12.57), "helsinki": (60.17, 24.94),
    # Netherlands / Belgium
    "amsterdam": (52.37, 4.90), "brussels": (50.85, 4.35),
    # Poland / Czech Republic
    "warsaw": (52.23, 21.01), "prague": (50.08, 14.44),
    # Iceland
    "reykjavik": (64.14, -21.94), "akureyri": (65.68, -18.09),
    # Caucasus
    "tbilisi": (41.69, 44.83), "yerevan": (40.18, 44.51), "baku": (40.41, 49.87),
    # North Africa (ESHM20 southern fringe)
    "algiers": (36.74, 3.06), "tunis": (36.82, 10.17),
    # Cyprus
    "nicosia": (35.17, 33.36), "limassol": (34.68, 33.04),
}


def get_city_latlon(city, country=""):
    """
    Returns (lat, lon, source_str).
    source_str is one of: "OpenStreetMap", "built-in database", "not found".
    """
    key = city.strip().lower()

    # 1. Check built-in DB first (EXACT match only) — avoids geographic ambiguity
    #    (e.g. "Athens" matching Athens, Georgia instead of Athens, Greece) and
    #    avoids the previous bidirectional-substring matcher silently resolving
    #    partial names to the wrong city (e.g. "Bar" -> "bari"). Non-exact names
    #    fall through to the more reliable Nominatim path.
    if key in CITY_DB:
        lat, lon = CITY_DB[key]
        return lat, lon, "built-in database"

    # 2. Try Nominatim OSM for cities not in the built-in DB
    try:
        q_str = f"{city}, {country}" if country else city
        q = urllib.parse.urlencode({"q": q_str, "format": "json",
                                    "limit": "1", "addressdetails": "1"})
        url = f"https://nominatim.openstreetmap.org/search?{q}"
        req = urllib.request.Request(url, headers={"User-Agent": "eshm20_mcp/1.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())
        if data:
            rc = data[0].get("class", "")
            rt = data[0].get("type",  "")
            if rc in ("place", "boundary") or rt in (
                    "city", "town", "village", "municipality", "administrative"):
                return float(data[0]["lat"]), float(data[0]["lon"]), "OpenStreetMap"
    except Exception as e:
        logger.debug(f"OSM geocode failed: {e}")

    return None, None, "not found"


def get_country_from_latlon(lat: float, lon: float) -> tuple[str | None, str]:
    """
    Reverse-geocode (lat, lon) via Nominatim OSM → canonical country name.
    Returns (country_name, source) or (None, reason).
    """
    try:
        url = (
            "https://nominatim.openstreetmap.org/reverse"
            f"?lat={lat}&lon={lon}&format=json&addressdetails=1&accept-language=en"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "eshm20_mcp/1.0"})
        with urllib.request.urlopen(req, timeout=5) as r:
            data = json.loads(r.read())
        raw_country = data.get("address", {}).get("country", "").strip()
        # Map Nominatim's name (e.g. "Türkiye", "Czech Republic") to the EFEHR
        # canonical exposure/risk spelling so downstream file/CSV lookups match.
        country = normalize_country_name(raw_country)
        if country:
            return country, "OpenStreetMap Nominatim (reverse)"
    except Exception as e:
        logger.debug(f"Reverse geocode failed: {e}")
    return None, "Nominatim reverse geocode unavailable"
