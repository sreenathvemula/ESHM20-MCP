"""
nrml_parser.py — Parse ESHM20 NRML XML files into OpenQuake objects.

Handles NRML 0.4 and 0.5 by stripping namespaces before parsing.

Public API
----------
parse_sources(xml_text) -> list[OQ source]
parse_gmpe_lt(xml_text) -> dict {trt: [(gsim_str, wt), ...]}
parse_source_lt(xml_text) -> list[(file_path, wt)]
parse_source_lt_branches(xml_text) -> list[(branch_id, [paths], wt)]

Source types supported
----------------------
areaSource          -> AreaSource
simpleFaultSource   -> SimpleFaultSource
complexFaultSource  -> ComplexFaultSource (interface_v12b files)
pointSource         -> PointSource
multiPointSource    -> single MultiPointSource backed by MultiMFD (vectorised)

Performance notes
-----------------
- Single-pass DOM traversal with O(1) dict dispatch per element.
- Vectorised haversine (_haversine_vec) for polygon/line distance filtering.
  Scalar wrapper (_haversine_km) kept for point-source use.
- _parse_multi_point: mags_cache keyed by length — shared across all grid
  points with the same bin count; avoids rebuilding magnitude lists per point.
- ComplexFaultSource: tries as-parsed orientation first; falls back to an
  8-combo edge-reversal loop only if OQ rejects the geometry.
"""

import logging
import math
import re
import xml.etree.ElementTree as ET

import numpy as np

from openquake.hazardlib.geo import Line, NodalPlane, Point, Polygon
from openquake.hazardlib.mfd import ArbitraryMFD, TruncatedGRMFD
from openquake.hazardlib.mfd.multi_mfd import MultiMFD
from openquake.hazardlib.source import MultiPointSource
from openquake.hazardlib.geo import Mesh
import numpy as _np
from openquake.hazardlib.pmf import PMF
from openquake.hazardlib.scalerel import WC1994
from openquake.hazardlib.scalerel.leonard2014 import (
    Leonard2014_Interplate, Leonard2014_SCR,
)
from openquake.hazardlib.source import (
    AreaSource, ComplexFaultSource, PointSource, SimpleFaultSource,
)
from openquake.hazardlib.tom import PoissonTOM

logger = logging.getLogger(__name__)

# Module-level mesh-spacing overrides used by source builders below.
# Defaults mirror the official ESHM20 main-region INI values
# (rupture_mesh_spacing=5, complex_fault_mesh_spacing=50). parse_sources()
# can override these per-call to support Iceland (rupture_mesh_spacing=2)
# without modifying every builder function signature.
RUPTURE_MESH_SPACING       = 5.0
COMPLEX_FAULT_MESH_SPACING = 50.0
WIDTH_OF_MFD_BIN           = 0.1

_WC1994 = WC1994()

_MSR_MAP = {
    "WC1994"                 : WC1994(),
    "Leonard2014_Interplate" : Leonard2014_Interplate(),
    "Leonard2014_SCR"        : Leonard2014_SCR(),
    "Leonard2014_Stable"     : Leonard2014_SCR(),  # alias
}

# AllenHayesInterfaceLinear
try:
    from openquake.hazardlib.scalerel.allenhayes2017 import (
        AllenHayesInterfaceLinear as _AHILinear,
    )
    _MSR_MAP["AllenHayesInterfaceLinear"] = _AHILinear()
    logger.debug("AllenHayesInterfaceLinear loaded from allen_hayes_2017")
except ImportError:
    _ah_found = False
    for _modpath in ("allen_hayes", "peer", "subduction"):
        try:
            import importlib as _il
            _mod = _il.import_module(f"openquake.hazardlib.scalerel.{_modpath}")
            for _name in ("AllenHayesInterfaceLinear", "AllenHayes2017Interface"):
                if hasattr(_mod, _name):
                    _MSR_MAP["AllenHayesInterfaceLinear"] = getattr(_mod, _name)()
                    _ah_found = True
                    break
        except ImportError:
            pass
        if _ah_found:
            break
    if not _ah_found:
        _MSR_MAP["AllenHayesInterfaceLinear"] = Leonard2014_Interplate()
        logger.warning(
            "AllenHayesInterfaceLinear not found in OQ hazardlib -- "
            "falling back to Leonard2014_Interplate. "
            "Upgrade openquake-hazardlib to get the exact Allen & Hayes (2017) MSR."
        )

# PointMSR
try:
    from openquake.hazardlib.scalerel.point import PointMSR as _PointMSR
    _MSR_MAP["PointMSR"] = _PointMSR()
except ImportError:
    _shim_ok = False
    for _base_path in (
        "openquake.hazardlib.scalerel.base",
        "openquake.hazardlib.scalerel",
    ):
        try:
            import importlib as _il
            _base_mod = _il.import_module(_base_path)
            _BaseMSR = getattr(_base_mod, "BaseMSR", None)
            if _BaseMSR is None:
                continue

            class _PointMSRShim(_BaseMSR):
                """Drop-in replacement for PointMSR (fixed 1 km² area)."""
                def get_median_area(self, mag, rake): return 1.0
                def get_std_dev_area(self, mag, rake): return 0.0

            _MSR_MAP["PointMSR"] = _PointMSRShim()
            logger.info(
                "PointMSR not found -- inline 1 km² shim created from %s.BaseMSR.",
                _base_path,
            )
            _shim_ok = True
            break
        except (ImportError, AttributeError):
            continue

    if not _shim_ok:
        _MSR_MAP["PointMSR"] = _WC1994
        logger.warning(
            "PointMSR and BaseMSR both unavailable -- using WC1994 as last resort. "
            "Point source rupture dimensions WILL BE INCORRECT for Iceland / SW Islands. "
            "Upgrade openquake-hazardlib to resolve this."
        )

# Helpers

def _strip_ns(xml_text):
    xml_text = re.sub(r'\s+xmlns(?::\w+)?="[^"]*"', "", xml_text)
    xml_text = re.sub(r"<(/?)\w+:", r"<\1", xml_text)
    return xml_text

def _text(elem, tag):
    """Recursive subtree search -- use for geometry-nested values only."""
    child = elem.find(f".//{tag}")
    return child.text.strip() if child is not None and child.text else None

def _text_direct(elem, tag):
    """Direct child search -- use for source-level scalar fields."""
    child = elem.find(tag)
    return child.text.strip() if child is not None and child.text else None

def _float(elem, tag, default):
    v = _text(elem, tag)
    return float(v) if v else default

def _read_coords(geom):
    el = geom.find(".//posList")
    if el is not None and el.text:
        return list(map(float, el.text.split()))
    pos_els = geom.findall(".//pos")
    if pos_els:
        vals = []
        for p in pos_els:
            if p.text:
                vals.extend(map(float, p.text.split()))
        return vals if vals else None
    return None

def _linestring(geom):
    """For simpleFaultGeometry — always lon,lat pairs."""
    vals = _read_coords(geom)
    if not vals or len(vals) < 4 or len(vals) % 2 != 0:
        return None
    pts = [Point(vals[i], vals[i+1]) for i in range(0, len(vals), 2)]
    return Line(pts) if len(pts) >= 2 else None

def _polygon(geom):
    """For areaGeometry — always lon,lat pairs."""
    vals = _read_coords(geom)
    if not vals or len(vals) < 6 or len(vals) % 2 != 0:
        return None
    pts = [Point(vals[i], vals[i+1]) for i in range(0, len(vals), 2)]
    return Polygon(pts) if len(pts) >= 3 else None

def _linestring_3d(geom):
    """For faultTopEdge / faultBottomEdge / intermediateEdge — always lon,lat,depth triples."""
    vals = _read_coords(geom)
    if not vals or len(vals) < 6 or len(vals) % 3 != 0:
        return None
    pts = [Point(vals[i], vals[i+1], vals[i+2]) for i in range(0, len(vals), 3)]
    return Line(pts) if len(pts) >= 2 else None

def _reversed_line(line):
    return Line(list(reversed(line.points)))

def _normalise_pmf(pairs):
    """
    Normalise (probability, value) pairs to sum to 1.0.

    Contract: pairs must be non-empty. Callers are responsible for the
    empty-list guard before calling this function.
    """
    if not pairs:
        raise ValueError(
            "_normalise_pmf received an empty pairs list. "
            "Callers must check 'if not planes/depths' before calling."
        )
    total = sum(p for p, _ in pairs)
    if total <= 0:
        n = len(pairs)
        return [(1.0 / n, v) for _, v in pairs]
    return [(p / total, v) for p, v in pairs]

def _mfd(src):
    """
    Parse the MFD element child of *src*.

    Returns TruncatedGRMFD | ArbitraryMFD | None
    (None means the source must be skipped — caller logs a warning.)
    """
    el = src.find(".//truncGutenbergRichterMFD")
    if el is not None:
        return TruncatedGRMFD(
            min_mag   = float(el.get("minMag",    4.5)),
            max_mag   = float(el.get("maxMag",    7.5)),
            bin_width = float(el.get("binWidth",  0.1)),
            a_val     = float(el.get("aValue",    3.0)),
            b_val     = float(el.get("bValue",    1.0)),
        )

    el = src.find(".//incrementalMFD")
    if el is not None:
        mmin = float(el.get("minMag",   4.5))
        bw   = float(el.get("binWidth", 0.1))

        # <occurRates> is always a direct child of <incrementalMFD>
        occ_text = (el.findtext("occurRates") or "").strip()

        if not occ_text:
            src_id = src.get("id", "?")
            logger.warning(
                f"source {src_id!r}: incrementalMFD has empty <occurRates> -- "
                "source will be skipped (returned None from _mfd)."
            )
            return None

        occ = list(map(float, occ_text.split()))

        if not occ:
            src_id = src.get("id", "?")
            logger.warning(
                f"source {src_id!r}: incrementalMFD parsed to empty "
                "list -- source will be skipped."
            )
            return None

        mags = [round(mmin + i * bw, 2) for i in range(len(occ))]
        return ArbitraryMFD(mags, occ)

    src_id = src.get("id", "?")
    logger.warning(
        f"source {src_id!r}: no <truncGutenbergRichterMFD> or <incrementalMFD> "
        "element found -- source will be skipped (returned None from _mfd)."
    )
    return None

def _nps(src):
    dist_el     = src.find("nodalPlaneDist")
    search_root = dist_el if dist_el is not None else src
    planes = [
        (float(el.get("probability", 1.0)),
         NodalPlane(float(el.get("strike", 0)),
                    float(el.get("dip", 90)),
                    float(el.get("rake", 0))))
        for el in search_root.findall("nodalPlane")  # direct children only
    ]
    if not planes:
        return PMF([(1.0, NodalPlane(0, 90, 0))])
    return PMF(_normalise_pmf(planes))

def _hds(src):
    dist_el     = src.find("hypoDepthDist")
    search_root = dist_el if dist_el is not None else src
    depths = [
        (float(el.get("probability", 1.0)), float(el.get("depth", 10.0)))
        for el in search_root.findall("hypoDepth")  # direct children only
    ]
    if not depths:
        return PMF([(1.0, 10.0)])
    return PMF(_normalise_pmf(depths))

def _upper(elem):
    return float(
        _text(elem, "upperSeismoDepth")
        or _text(elem, "upperSeismogenicDepth") or "0.0"
    )

def _lower(elem, default="20.0"):
    return float(
        _text(elem, "lowerSeismoDepth")
        or _text(elem, "lowerSeismogenicDepth") or default
    )

def _mag_scale_rel(elem):
    """Return the OQ MSR object named in the <magScaleRel> tag, or WC1994."""
    name = _text_direct(elem, "magScaleRel") or "WC1994"
    return _MSR_MAP.get(name, _WC1994)

# Distance helpers

_R_EARTH = 6371.0  # km

def _haversine_vec(site_lat: float, site_lon: float,
                   lats, lons) -> np.ndarray:
    """
    Vectorised haversine distance (km) from a single site to N points.

    Parameters
    ----------
    site_lat, site_lon : float   site coordinates in decimal degrees
    lats, lons         : array-like of float   point coordinates

    Returns
    -------
    np.ndarray of shape (N,), distances in km
    """
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    p1   = math.radians(site_lat)
    p2   = np.radians(lats)
    dlat = np.radians(lats - site_lat)
    dlon = np.radians(lons - site_lon)
    a    = (np.sin(dlat * 0.5) ** 2
            + math.cos(p1) * np.cos(p2) * np.sin(dlon * 0.5) ** 2)
    return _R_EARTH * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _haversine_km(lat1: float, lon1: float,
                  lat2: float, lon2: float) -> float:
    """Scalar haversine distance (km). Kept for single-point use."""
    p1   = math.radians(lat1)
    p2   = math.radians(lat2)
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a    = (math.sin(dlat * 0.5) ** 2
            + math.cos(p1) * math.cos(p2) * math.sin(dlon * 0.5) ** 2)
    return _R_EARTH * 2.0 * math.asin(math.sqrt(a))


def _line_min_dist_km(line, site_lat: float, site_lon: float) -> float:
    """Minimum haversine distance (km) from site to any point on *line*."""
    pts  = line.points
    lats = [p.latitude  for p in pts]
    lons = [p.longitude for p in pts]
    return float(_haversine_vec(site_lat, site_lon, lats, lons).min())


def _polygon_min_dist_km(poly, site_lat: float, site_lon: float) -> float:
    """Minimum haversine distance (km) from site to any polygon vertex."""
    return float(
        _haversine_vec(site_lat, site_lon,
                       np.asarray(poly.lats, dtype=np.float64),
                       np.asarray(poly.lons, dtype=np.float64)).min()
    )

# Source parsers

def _parse_area(elem, tom, site_lat=None, site_lon=None,
                max_dist_km=None, area_disc=10.0):
    geom = elem.find(".//areaGeometry")
    if geom is None:
        return None
    polygon = _polygon(geom)
    if polygon is None:
        return None
    if (
        site_lat is not None and site_lon is not None and max_dist_km is not None
        and _polygon_min_dist_km(polygon, site_lat, site_lon) > max_dist_km
    ):
        return None
    mfd = _mfd(elem)
    if mfd is None:
        logger.warning(
            f"areaSource {elem.get('id', '?')!r}: _mfd returned None -- source skipped."
        )
        return None
    return AreaSource(
        source_id                    = elem.get("id", "a?"),
        name                         = elem.get("name", ""),
        tectonic_region_type         = elem.get("tectonicRegion", "Active Shallow Crust"),
        mfd                          = mfd,
        rupture_mesh_spacing         = RUPTURE_MESH_SPACING,
        magnitude_scaling_relationship = _mag_scale_rel(elem),
        rupture_aspect_ratio         = float(_text_direct(elem, "ruptAspectRatio") or "1.5"),
        temporal_occurrence_model    = tom,
        upper_seismogenic_depth      = _upper(geom),
        lower_seismogenic_depth      = _lower(geom),
        polygon                      = polygon,
        area_discretization          = area_disc,
        nodal_plane_distribution     = _nps(elem),
        hypocenter_distribution      = _hds(elem),
    )


def _parse_fault(elem, tom, site_lat=None, site_lon=None, max_dist_km=None):
    geom = elem.find(".//simpleFaultGeometry")
    if geom is None:
        return None
    trace = _linestring(geom)
    if trace is None:
        return None
    if (
        site_lat is not None and site_lon is not None and max_dist_km is not None
        and _line_min_dist_km(trace, site_lat, site_lon) > max_dist_km
    ):
        return None
    mfd = _mfd(elem)
    if mfd is None:
        logger.warning(
            f"simpleFaultSource {elem.get('id', '?')!r}: _mfd returned None -- source skipped."
        )
        return None
    return SimpleFaultSource(
        source_id                    = elem.get("id", "f?"),
        name                         = elem.get("name", ""),
        tectonic_region_type         = elem.get("tectonicRegion", "Active Shallow Crust"),
        mfd                          = mfd,
        rupture_mesh_spacing         = RUPTURE_MESH_SPACING,
        magnitude_scaling_relationship = _mag_scale_rel(elem),
        rupture_aspect_ratio         = float(_text_direct(elem, "ruptAspectRatio") or "1.5"),
        temporal_occurrence_model    = tom,
        upper_seismogenic_depth      = _upper(geom),
        lower_seismogenic_depth      = _lower(geom, "15.0"),
        fault_trace                  = trace,
        dip                          = float(_text(geom, "dip") or "60.0"),
        rake                         = float(_text_direct(elem, "rake") or "0.0"),
    )


# ComplexFaultSource — ESHM20 interface_v12b orientation
#
# All four ESHM20 main-region interface files (GiA, CaA, CyA, HeA) share the
# same edge layout: faultTopEdge → intermediateEdges ... → faultBottomEdge,
# all lines going in the same direction (W→E along the African / Atlantic
# subduction interfaces).
#
# We attempt ComplexFaultSource with as-parsed orientation first.
# Only if OQ rejects the geometry do we try the 8-combo edge-reversal fallback.

def _try_complex_fault(src_id, name, trt, mfd, tom, edges, rake, msr, aspect_ratio):
    """
    Build ComplexFaultSource.

    Strategy:
      1. Try as-parsed orientation first (correct for all ESHM20 interface files).
      2. Try top-reversed (common fallback).
      3. Try bottom-reversed.
      4. Try both reversed.
      5–8. Try with middle edges reversed.

    For ESHM20 interface_v12b the first attempt always succeeds; steps 2–8
    exist only as a safety net for any future non-standard files.
    """
    _COMPLEX_MESH_SPACING = COMPLEX_FAULT_MESH_SPACING
    top    = edges[0]
    middle = edges[1:-1]
    bottom = edges[-1]

    # Ordered from most-likely to least-likely for ESHM20 files
    top_opts = [top,                  _reversed_line(top)]
    bot_opts = [bottom,               _reversed_line(bottom)]
    mid_opts = [middle,               [_reversed_line(e) for e in middle]]

    last_err = None
    for top_try in top_opts:
        for bot_try in bot_opts:
            for mid_try in mid_opts:
                try:
                    return ComplexFaultSource(
                        source_id                    = src_id,
                        name                         = name,
                        tectonic_region_type         = trt,
                        mfd                          = mfd,
                        rupture_mesh_spacing         = _COMPLEX_MESH_SPACING,
                        magnitude_scaling_relationship = msr,
                        rupture_aspect_ratio         = aspect_ratio,
                        temporal_occurrence_model    = tom,
                        edges                        = [top_try] + mid_try + [bot_try],
                        rake                         = rake,
                    )
                except Exception as e:
                    last_err = e

    logger.warning(
        f"ComplexFaultSource {src_id}: all 8 edge-reversal combos failed. "
        f"Last error: {last_err}"
    )
    return None


def _parse_complex_fault(elem, tom, site_lat=None, site_lon=None, max_dist_km=None):
    geom = elem.find(".//complexFaultGeometry")
    if geom is None:
        return None

    def _edge(tag):
        el = geom.find(f".//{tag}")
        if el is None:
            return None
        ls = el.find(".//LineString")
        return _linestring_3d(ls if ls is not None else el)

    top_edge    = _edge("faultTopEdge")
    bottom_edge = _edge("faultBottomEdge")
    if top_edge is None or bottom_edge is None:
        return None

    intermediate = []
    for ie in geom.findall(".//intermediateEdge"):
        ls   = ie.find(".//LineString")
        line = _linestring_3d(ls if ls is not None else ie)
        if line is not None:
            intermediate.append(line)

    edges = [top_edge] + intermediate + [bottom_edge]
    if any(len(e.points) < 2 for e in edges):
        return None

    if site_lat is not None and site_lon is not None and max_dist_km is not None:
        min_edge_dist = min(
            _line_min_dist_km(edge, site_lat, site_lon) for edge in edges
        )
        if min_edge_dist > max_dist_km:
            return None

    mfd = _mfd(elem)
    if mfd is None:
        logger.warning(
            f"complexFaultSource {elem.get('id', '?')!r}: _mfd returned None -- source skipped."
        )
        return None

    return _try_complex_fault(
        src_id       = elem.get("id", "cf?"),
        name         = elem.get("name", ""),
        trt          = elem.get("tectonicRegion", "Subduction Interface"),
        mfd          = mfd,
        tom          = tom,
        edges        = edges,
        rake         = float(_text_direct(elem, "rake") or "90.0"),
        msr          = _mag_scale_rel(elem),
        aspect_ratio = float(_text_direct(elem, "ruptAspectRatio") or "1.5"),
    )


def _parse_point(elem, tom, site_lat=None, site_lon=None, max_dist_km=None):
    geom     = elem.find(".//pointGeometry")
    pos_text = _text(geom, "pos") if geom is not None else _text(elem, "pos")
    if not pos_text:
        return None
    try:
        lon, lat = map(float, pos_text.split()[:2])
    except ValueError:
        return None
    if (
        site_lat is not None and site_lon is not None and max_dist_km is not None
        and _haversine_km(site_lat, site_lon, lat, lon) > max_dist_km
    ):
        return None
    mfd = _mfd(elem)
    if mfd is None:
        logger.warning(
            f"pointSource {elem.get('id', '?')!r}: _mfd returned None -- source skipped."
        )
        return None
    return PointSource(
        source_id                    = elem.get("id", "p?"),
        name                         = elem.get("name", ""),
        tectonic_region_type         = elem.get("tectonicRegion", "Active Shallow Crust"),
        mfd                          = mfd,
        rupture_mesh_spacing         = RUPTURE_MESH_SPACING,
        magnitude_scaling_relationship = _mag_scale_rel(elem),
        rupture_aspect_ratio         = float(_text_direct(elem, "ruptAspectRatio") or "1.5"),
        temporal_occurrence_model    = tom,
        upper_seismogenic_depth      = _upper(elem),
        lower_seismogenic_depth      = _lower(elem),
        location                     = Point(lon, lat),
        nodal_plane_distribution     = _nps(elem),
        hypocenter_distribution      = _hds(elem),
    )


def _parse_multi_point(elem, tom, site_lat=None, site_lon=None, max_dist_km=None):
    """
    Parse a <multiPointSource> into a single MultiPointSource backed by MultiMFD.

    Returns a one-element list [MultiPointSource] so parse_sources can use
    extend() consistently, or None if the element is invalid/empty/filtered.

    Validation
    ----------
    - len(lengths) == len(pts)        checked: source skipped on mismatch.
    - sum(lengths) == len(all_rates)  checked: source skipped on mismatch.

    Performance
    -----------
    - mags_cache: magnitude lists built once per unique length value, reused
      for every grid point with that many bins.
    - Distance filter applied per grid point using the scalar haversine.
    """
    geom = elem.find(".//multiPointGeometry")
    if geom is None:
        return None

    pos_el = geom.find(".//posList")
    if pos_el is None or not pos_el.text:
        return None

    vals = list(map(float, pos_el.text.split()))
    if len(vals) < 2 or len(vals) % 2 != 0:
        return None
    # GML posList: lon lat lon lat ...
    pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]

    upper = float(_text(geom, "upperSeismoDepth") or "0.0")
    lower = float(_text(geom, "lowerSeismoDepth") or "30.0")

    mmfd_el = elem.find(".//multiMFD")
    if mmfd_el is None:
        return None
    
    _bw_el   = mmfd_el.find("bin_width")
    bin_width = float(_bw_el.text) if _bw_el is not None else float(mmfd_el.get("binWidth") or 0.1)
    _mm_el   = mmfd_el.find("min_mag")
    min_mag   = float(_mm_el.text) if _mm_el is not None else float(mmfd_el.get("minMag") or 4.5)

    rates_el   = mmfd_el.find(".//occurRates")
    lengths_el = mmfd_el.find(".//lengths")

    if rates_el is None or lengths_el is None:
        return None

    all_rates = list(map(float, rates_el.text.split()))
    lengths   = list(map(int,   lengths_el.text.split()))

    src_id = elem.get("id", "mp?")

    if len(lengths) != len(pts):
        logger.error(
            f"multiPointSource {src_id!r}: lengths count {len(lengths)} "
            f"!= points count {len(pts)} -- entire source skipped."
        )
        return None

    expected_rate_count = sum(lengths)
    if expected_rate_count != len(all_rates):
        logger.error(
            f"multiPointSource {src_id!r}: sum(lengths)={expected_rate_count} "
            f"!= len(occurRates)={len(all_rates)} -- "
            "this would corrupt occurrence rates for all grid points from "
            "the mismatch onward. Entire source skipped."
        )
        return None

    name         = elem.get("name", "")
    trt          = elem.get("tectonicRegion", "Active Shallow Crust")
    nps          = _nps(elem)
    hds          = _hds(elem)
    msr          = _mag_scale_rel(elem)
    aspect_ratio = float(_text_direct(elem, "ruptAspectRatio") or "1.5")

    # Build mags list once per unique length, reuse across grid points.
    unique_lengths = set(lengths)
    mags_cache = {
        n: [round(min_mag + j * bin_width, 2) for j in range(n)]
        for n in unique_lengths
    }

    # Collect indices of grid points that pass distance filter.
    kept_idx = []
    kept_rates = []
    kept_mags = []
    kept_lengths = []
    kept_pts = []
    offset = 0
    for i, (length, (lon, lat)) in enumerate(zip(lengths, pts)):
        rates = all_rates[offset : offset + length]
        offset += length
        if not rates:
            continue
        if (site_lat is not None and site_lon is not None and max_dist_km is not None
                and _haversine_km(site_lat, site_lon, lat, lon) > max_dist_km):
            continue
        kept_idx.append(i)
        kept_lengths.append(length)
        kept_rates.append(list(rates))
        kept_mags.append(list(mags_cache[length]))
        kept_pts.append((lon, lat))

    if not kept_pts:
        return None

    # Build a single MultiPointSource — OQ vectorises rupture context creation
    # over all grid points, giving ~10–20× speedup vs N individual PointSources.
    mesh = Mesh(_np.array([lo for lo, _la in kept_pts], dtype=float),
                _np.array([la for _lo, la in kept_pts], dtype=float))
    mmfd = MultiMFD(
        kind="arbitraryMFD",
        size=len(kept_pts),
        width_of_mfd_bin=bin_width,
        magnitudes=kept_mags,
        occurRates=kept_rates,
        lengths=kept_lengths,
        min_mag=[min_mag] * len(kept_pts),
        bin_width=[bin_width] * len(kept_pts),
    )
    mps = MultiPointSource(
        source_id                     = src_id,
        name                          = name,
        tectonic_region_type          = trt,
        mfd                           = mmfd,
        magnitude_scaling_relationship= msr,
        rupture_aspect_ratio          = aspect_ratio,
        upper_seismogenic_depth       = upper,
        lower_seismogenic_depth       = lower,
        nodal_plane_distribution      = nps,
        hypocenter_distribution       = hds,
        mesh                          = mesh,
        temporal_occurrence_model     = tom,
    )
    return [mps]


def _parse_complex_fault_as_simple(elem, tom,
                                   site_lat=None, site_lon=None,
                                   max_dist_km=None):
    """Approximate a <complexFaultSource> as a SimpleFaultSource (fast-mode only)."""
    geom = elem.find(".//complexFaultGeometry")
    if geom is None:
        return None

    def _edge_3d_el(tag):
        el = geom.find(f".//{tag}")
        if el is None:
            return None
        ls = el.find(".//LineString")
        return _linestring_3d(ls if ls is not None else el)

    top_line = _edge_3d_el("faultTopEdge")
    bot_line = _edge_3d_el("faultBottomEdge")
    if top_line is None or bot_line is None or len(top_line.points) < 2:
        return None

    if site_lat is not None and site_lon is not None and max_dist_km is not None:
        if _line_min_dist_km(top_line, site_lat, site_lon) > max_dist_km:
            return None

    top_pts = top_line.points
    bot_pts = bot_line.points

    upper_depth = min(p.depth for p in top_pts)
    lower_depth = max(p.depth for p in bot_pts)
    if lower_depth <= upper_depth:
        lower_depth = upper_depth + 20.0

    t_lat    = sum(p.latitude  for p in top_pts) / len(top_pts)
    t_lon    = sum(p.longitude for p in top_pts) / len(top_pts)
    b_lat    = sum(p.latitude  for p in bot_pts) / len(bot_pts)
    b_lon    = sum(p.longitude for p in bot_pts) / len(bot_pts)
    horiz_km = _haversine_km(t_lat, t_lon, b_lat, b_lon)
    vert_km  = lower_depth - upper_depth

    if horiz_km > 0.5:
        dip = math.degrees(math.atan(vert_km / horiz_km))
    else:
        dip = 20.0
    dip = max(10.0, min(50.0, dip))

    if len(top_pts) > 20:
        step    = max(1, len(top_pts) // 19)
        sampled = list(top_pts[::step])
        if sampled[-1] is not top_pts[-1]:
            sampled.append(top_pts[-1])
    else:
        sampled = list(top_pts)

    trace  = Line([Point(p.longitude, p.latitude) for p in sampled])
    src_id = elem.get("id", "cf?")
    logger.debug(
        f"Interface {src_id} approximated as SimpleFaultSource "
        f"(dip={dip:.0f}deg depth={upper_depth:.0f}-{lower_depth:.0f} km "
        f"trace={len(sampled)} pts)"
    )

    mfd = _mfd(elem)
    if mfd is None:
        logger.warning(
            f"complexFaultSource (approx) {src_id!r}: _mfd returned None -- source skipped."
        )
        return None

    return SimpleFaultSource(
        source_id                    = src_id + "_approx",
        name                         = elem.get("name", "") + " (approx)",
        tectonic_region_type         = elem.get("tectonicRegion", "Subduction Interface"),
        mfd                          = mfd,
        rupture_mesh_spacing         = RUPTURE_MESH_SPACING,
        magnitude_scaling_relationship = _mag_scale_rel(elem),
        rupture_aspect_ratio         = float(_text_direct(elem, "ruptAspectRatio") or "1.5"),
        temporal_occurrence_model    = tom,
        upper_seismogenic_depth      = upper_depth,
        lower_seismogenic_depth      = lower_depth,
        fault_trace                  = trace,
        dip                          = dip,
        rake                         = float(_text_direct(elem, "rake") or "90.0"),
    )

# Public API

def parse_sources(xml_text, investigation_time=1.0,
                  site_lat=None, site_lon=None, max_dist_km=None, area_disc=10.0,
                  approx_complex_as_simple=False,
                  rupture_mesh_spacing=None,
                  complex_fault_mesh_spacing=None,
                  width_of_mfd_bin=None):
    """
    Parse all source types from an ESHM20 NRML file.

    Single-pass DOM traversal with O(1) dict dispatch per element.
    Returns list of OQ source objects; sources outside max_dist_km are dropped.

    Optional ESHM20-INI knobs
    -------------------------
    rupture_mesh_spacing       : float — overrides the module-level default
                                 RUPTURE_MESH_SPACING for the duration of
                                 this call (5.0 main, 2.0 Iceland).
    complex_fault_mesh_spacing : float — overrides COMPLEX_FAULT_MESH_SPACING
                                 for ComplexFaultSource construction.
    width_of_mfd_bin           : float — bin width for MFD construction
                                 (currently informational; nrml_parser uses
                                 source-file bin_width directly).
    """
    global RUPTURE_MESH_SPACING, COMPLEX_FAULT_MESH_SPACING, WIDTH_OF_MFD_BIN
    _saved = (RUPTURE_MESH_SPACING, COMPLEX_FAULT_MESH_SPACING, WIDTH_OF_MFD_BIN)
    if rupture_mesh_spacing is not None:
        RUPTURE_MESH_SPACING = float(rupture_mesh_spacing)
    if complex_fault_mesh_spacing is not None:
        COMPLEX_FAULT_MESH_SPACING = float(complex_fault_mesh_spacing)
    if width_of_mfd_bin is not None:
        WIDTH_OF_MFD_BIN = float(width_of_mfd_bin)
    try:
        return _parse_sources_inner(
            xml_text, investigation_time, site_lat, site_lon,
            max_dist_km, area_disc, approx_complex_as_simple,
        )
    finally:
        RUPTURE_MESH_SPACING, COMPLEX_FAULT_MESH_SPACING, WIDTH_OF_MFD_BIN = _saved


def _parse_sources_inner(xml_text, investigation_time,
                         site_lat, site_lon, max_dist_km, area_disc,
                         approx_complex_as_simple):
    try:
        root = ET.fromstring(_strip_ns(xml_text))
    except ET.ParseError as e:
        logger.error(f"NRML parse error: {e}")
        return []

    tom     = PoissonTOM(investigation_time)
    sources = []

    _complex_fn = (
        (lambda e, t: _parse_complex_fault_as_simple(
            e, t, site_lat=site_lat, site_lon=site_lon, max_dist_km=max_dist_km))
        if approx_complex_as_simple else
        (lambda e, t: _parse_complex_fault(
            e, t, site_lat=site_lat, site_lon=site_lon, max_dist_km=max_dist_km))
    )

    parsers = {
        "areaSource"         : lambda e, t: _parse_area(
            e, t, site_lat=site_lat, site_lon=site_lon,
            max_dist_km=max_dist_km, area_disc=area_disc),
        "simpleFaultSource"  : lambda e, t: _parse_fault(
            e, t, site_lat=site_lat, site_lon=site_lon, max_dist_km=max_dist_km),
        "complexFaultSource" : _complex_fn,
        "pointSource"        : lambda e, t: _parse_point(
            e, t, site_lat=site_lat, site_lon=site_lon, max_dist_km=max_dist_km),
        "multiPointSource"   : lambda e, t: _parse_multi_point(
            e, t, site_lat=site_lat, site_lon=site_lon, max_dist_km=max_dist_km),
    }

    counts = {tag: 0 for tag in parsers}

    for elem in root.iter():
        fn = parsers.get(elem.tag)
        if fn is None:
            continue
        try:
            result = fn(elem, tom)
            if result is None:
                continue
            if isinstance(result, list):
                sources.extend(result)
                counts[elem.tag] += len(result)
            else:
                sources.append(result)
                counts[elem.tag] += 1
        except Exception as e:
            logger.warning(f"{elem.tag} {elem.get('id', '?')!r} skipped: {e}")

    summary = " ".join(f"{t}={n}" for t, n in counts.items() if n > 0)
    logger.info(f"Parsed {len(sources)} sources [{summary or 'none'}]")
    return sources


# GMPE logic tree

def _normalise_gsim_str(model_text):
    lines = [l.strip() for l in model_text.strip().splitlines() if l.strip()]
    if not lines:
        return model_text
    first = lines[0]
    cls   = first[1:-1].strip() if (first.startswith("[") and first.endswith("]")) else first

    params          = []
    current_section = ""

    for l in lines[1:]:
        if l.startswith("[") and l.endswith("]"):
            section_name    = l[1:-1].strip()
            current_section = section_name.split(".", 1)[1] if "." in section_name else ""
            continue
        if "=" not in l:
            continue
        k, v = l.split("=", 1)
        k = k.strip(); v = v.strip()
        if "#" in v:
            v = v[:v.index("#")].strip()
        if len(k) >= 2 and ((k[0] == "'" and k[-1] == "'") or (k[0] == '"' and k[-1] == '"')):
            k = k[1:-1]
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        if v:
            params.append(f"{current_section}.{k}={v}" if current_section else f"{k}={v}")

    return f"{cls}[{','.join(params)}]" if params else cls


def parse_gmpe_lt(xml_text):
    """Return {trt: [(gsim_str, wt), ...]} from a GMPE logic tree XML."""
    try:
        root = ET.fromstring(_strip_ns(xml_text))
    except ET.ParseError as e:
        logger.warning(f"GMPE LT parse error: {e}")
        return {}
    result = {}
    for bset in root.iter("logicTreeBranchSet"):
        if bset.get("uncertaintyType") != "gmpeModel":
            continue
        trt = bset.get("applyToTectonicRegionType") or bset.get("tectonicRegionType", "")
        if not trt:
            continue
        branches = []
        for branch in bset.findall("logicTreeBranch"):
            model = (branch.findtext("uncertaintyModel") or "").strip()
            wt    = float((branch.findtext("uncertaintyWeight") or "0").strip())
            if model:
                branches.append((_normalise_gsim_str(model), wt))
        if branches:
            result[trt] = branches
    logger.info(f"GMPE LT parsed: {list(result.keys())}")
    return result


def parse_source_lt(xml_text):
    """Return list of (file_path, weight) for every file in every branch."""
    branches = []
    try:
        root = ET.fromstring(_strip_ns(xml_text))
        for bset in root.iter("logicTreeBranchSet"):
            if bset.get("uncertaintyType") != "sourceModel":
                continue
            for branch in bset.findall("logicTreeBranch"):
                model = (branch.findtext("uncertaintyModel") or "").strip()
                wt    = float((branch.findtext("uncertaintyWeight") or "0").strip())
                if not model:
                    continue
                for token in model.split():
                    if token.endswith(".xml"):
                        branches.append((token, wt))
    except Exception as e:
        logger.warning(f"Source LT parse failed: {e}")
    logger.info(f"Source LT: {len(branches)} (path, weight) entries")
    return branches


def parse_source_lt_branches(xml_text):
    """
    Return list of (branch_id, [rel_file_paths], weight) preserving branch
    structure (needed for fast-mode highest-weight branch selection).
    """
    result = []
    try:
        root = ET.fromstring(_strip_ns(xml_text))
        for bset in root.iter("logicTreeBranchSet"):
            if bset.get("uncertaintyType") != "sourceModel":
                continue
            for branch in bset.findall("logicTreeBranch"):
                bid   = branch.get("branchID", "")
                model = (branch.findtext("uncertaintyModel") or "").strip()
                wt    = float((branch.findtext("uncertaintyWeight") or "0").strip())
                if not model:
                    continue
                paths = [t for t in model.split() if t.endswith(".xml")]
                if paths:
                    result.append((bid, paths, wt))
    except Exception as e:
        logger.warning(f"Source LT branches parse failed: {e}")
    logger.info(f"Source LT branches: {len(result)} branches parsed")
    return result
