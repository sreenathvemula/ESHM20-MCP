"""Fetch the full-logic-tree ESHM20 (id=81) mean PGA hazard curves from the
EFEHR web service at the manuscript city panel, rock Vs30=800 m/s.

PoE values are over the 50-yr investigation time span; converted here to
annual exceedance rates lambda = -ln(1-PoE)/50.
"""
import json
import math
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OUT = Path(__file__).resolve().parent / "efehr_curves.json"

URL = ("https://appsrvr.share-eu.org/share/curve?&lat={lat}&lon={lon}&id=81"
       "&imt=PGA&soiltype=rock_vs30_800ms-1&aggregationtype=arithmetic"
       "&aggregationlevel=0.5")

CITIES = [
    ("Istanbul",  41.01, 28.97),
    ("Athens",    37.98, 23.73),
    ("Vienna",    48.21, 16.37),
    ("Bucharest", 44.43, 26.10),
    ("Oslo",      59.91, 10.75),
    ("Chisinau",  47.00, 28.86),
    ("Reykjavik", 64.13, -21.89),
]

NS = {"nrml": "http://openquake.org/xmlns/nrml/0.3",
      "gml": "http://www.opengis.net/gml"}

out = {}
for name, lat, lon in CITIES:
    url = URL.format(lat=lat, lon=lon)
    print(f"[efehr] {name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=120) as resp:
        xml_data = resp.read()
    root = ET.fromstring(xml_data)
    iml = root.find(".//nrml:IML", NS)
    poe = root.find(".//nrml:hazardCurve/nrml:poE", NS)
    pos = root.find(".//gml:pos", NS)
    span = float(root.find(".//nrml:hazardProcessing", NS)
                 .get("investigationTimeSpan", "50.0"))
    levels = [float(v) for v in iml.text.split()]
    poes = [float(v) for v in poe.text.split()]
    rates = [-math.log(max(1.0 - p, 1e-15)) / span for p in poes]
    out[name] = {
        "lat_req": lat, "lon_req": lon,
        "grid_pos": pos.text if pos is not None else None,
        "investigation_time_span": span,
        "imt": "PGA",
        "levels_g": levels,
        "poe_invtime": poes,
        "annual_rates": rates,
    }
    time.sleep(1.0)

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(f"saved {OUT}")
