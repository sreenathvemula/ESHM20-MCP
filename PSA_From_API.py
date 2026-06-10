"""
PSA_From_API.py — Batch PSA retrieval from the EFEHR Hazard API (ESHM20, 2020).

Queries the EFEHR spectra endpoint for a list of European cities at the
475-year return period (rock, Vs30=800 m/s) and writes results to
api_psa_475yr.csv.  Runs as a standalone script.

MODEL SELECTION — the model is chosen by the `id` parameter, NOT by the host
(both hosts below return byte-identical data for a given id):
  id=68  ->  ESHM13  (2013 European Seismic Hazard Model)
  id=81  ->  ESHM20  (2020 European Seismic Hazard Model)   <-- used here
The legacy "share" in the URL/path is the EFEHR app-server branding, not the
2013 SHARE model.  Authoritative model list:
  https://efehrappsrvr.ethz.ch/share/spectra?lon=28.97&lat=41.02

Public API:
  fetch(city, lat, lon)  -> dict with City, Lat, Lon, PSA_API_time_s, API_PGA,
                             API_PSA0.1s, API_PSA0.5s, API_PSA1.0s, API_PSA5.0s
  main()                 -> fetches all CITIES, saves CSV, prints table
"""

import csv
import math
import time
import xml.etree.ElementTree as ET
import urllib3

import requests

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

CITIES = [
    ("Paris", 48.86, 2.35),
    ("Milan", 45.46, 9.19),
    ("Berlin", 52.52, 13.4),
    ("Lisbon", 38.72, -9.14),
    ("Amsterdam", 52.37, 4.9),
    ("Prague", 50.08, 14.44),
    ("Zagreb", 45.81, 15.97),
    ("Budapest", 47.4813896, 19.1457723),
    ("Bucharest", 44.43, 26.1),
    ("Warsaw", 52.23, 21.01),
    ("Hamburg", 53.5501721, 10.0013165),
    ("Copenhagen", 55.68, 12.57),
    ("Oslo", 59.91, 10.75),
    ("Riga", 56.9493977, 24.1051846),
]
#https://appsrvr.share-eu.org/share/spectra?&lat=41.02&lon=28.97&id=81&
#imt=SA&poe=0.002103&timespanpoe=1&soiltype=rock_vs30_800ms-1&
#aggregationtype=arithmetic&aggregationlevel=0.5
NS = {
    "ns2": "http://openquake.org/xmlns/nrml/0.3",
    "ns1": "http://www.opengis.net/gml",
}

# Canonical EFEHR host: https://efehrappsrvr.ethz.ch/share/spectra
# (its SSL cert is currently expired; this script passes verify=False below).
# The share-eu.org mirror has a valid cert and returns identical data.
BASE_URL = "https://appsrvr.share-eu.org/share/spectra"
MODEL_ID = 81          # 81 = ESHM20 (2020); 68 = ESHM13 (2013)
POE_475_1YR = 0.002103


def fetch(city, lat, lon):
    params = {
        "lat": lat,
        "lon": lon,
        "id": MODEL_ID,
        "imt": "SA",
        "poe": POE_475_1YR,
        "timespanpoe": 1,
        "soiltype": "rock_vs30_800ms-1",
        "aggregationtype": "arithmetic",
        "aggregationlevel": 0.5,
    }
    t0 = time.perf_counter()
    response = requests.get(BASE_URL, params=params, timeout=45, verify=False)
    elapsed = time.perf_counter() - t0
    response.raise_for_status()

    root = ET.fromstring(response.text)
    period_node = root.find(".//ns2:spectraPeriodList", NS)
    iml_node = root.find(".//ns2:IML", NS)

    period_text = (period_node.text or "").strip() if period_node is not None else ""
    iml_text = (iml_node.text or "").strip() if iml_node is not None else ""

    if not period_text or not iml_text:
        return {
            "City": city,
            "Lat": round(lat, 4),
            "Lon": round(lon, 4),
            "PSA_API_time_s": round(elapsed, 3),
            "API_PGA": None,
            "API_PSA0.1s": None,
            "API_PSA0.5s": None,
            "API_PSA1.0s": None,
            "API_PSA5.0s": None,
        }

    periods = list(map(float, period_text.split()))
    values = list(map(float, iml_text.split()))
    by_t = {round(p, 6): v for p, v in zip(periods, values)}

    def at(t):
        return by_t.get(round(t, 6))

    return {
        "City": city,
        "Lat": round(lat, 4),
        "Lon": round(lon, 4),
        "PSA_API_time_s": round(elapsed, 3),
        "API_PGA": at(0.0),
        "API_PSA0.1s": at(0.1),
        "API_PSA0.5s": at(0.5),
        "API_PSA1.0s": at(1.0),
        "API_PSA5.0s": at(5.0),
    }


def main():
    rows = []
    for city, lat, lon in CITIES:
        print(f"Fetching API PSA for {city}...")
        rows.append(fetch(city, lat, lon))

    out = "api_psa_475yr.csv"
    headers = [
        "City", "Lat", "Lon", "PSA_API_time_s",
        "API_PGA", "API_PSA0.1s", "API_PSA0.5s", "API_PSA1.0s", "API_PSA5.0s",
    ]
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {out}")
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        print("| " + " | ".join(str(row[h]) for h in headers) + " |")


if __name__ == "__main__":
    main()
