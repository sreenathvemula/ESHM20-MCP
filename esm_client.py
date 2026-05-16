"""
esm_client.py — Python client for the Engineering Strong-Motion database (ESM, ORFEUS).

Endpoints used (probed and verified May 2026 against esm-db.eu):
    fdsnws/event/1/query       — list earthquakes by M, time, location
    esmws/flatfile/1/query     — per-event CSV with metadata + spectral ordinates
    esmws/eventdata/1/query    — waveform download (returned as URL templates)

Reference: Mascandola C., Felicetta C., Russo E., Luzi L., Lanzano G., Sgobba S.,
Brunelli G., Ramadan F., Pacor F., ORFEUS Strong-Motion SMC (2026) Engineering
Strong Motion Database (ESM), version 3.0. https://doi.org/10.13127/esm.3

Public API
----------
ESM_PERIODS        : tuple of 36 spectral periods (s) returned by ESM per-event CSV
fetch_events(...)  : Find events matching magnitude / time / location filters
fetch_event_records(event_id) : Per-event flatfile CSV → pandas DataFrame
build_record_set(...)         : Loop fetch_events + fetch_event_records → big DF
waveform_url(...)             : ESM eventdata URL for one (event, network, station)
clear_esm_cache()             : Wipe the on-disk ESM cache (.eshm20_cache/esm/)

The per-event CSV is cached on disk under ``CACHE_DIR / esm / <event_id>.csv``
so that subsequent record-selection calls do not re-fetch.

Units inside the CSV (confirmed against L'Aquila Mw 6.1 station AQK):
    u_pga, v_pga, w_pga       : cm/s^2
    rotd50_pga, rotd100_pga   : cm/s^2
    u_t<period>               : Sa at that period in cm/s^2
    rotd50_t<period>          : RotD50 Sa in cm/s^2
To convert to g divide by 980.665.
"""

from __future__ import annotations

import io
import logging
import re
import time
import zipfile
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import requests

from config import CACHE_DIR

logger = logging.getLogger(__name__)


# 36 spectral periods (s) provided by the ESM per-event flatfile.
# Order matches the column suffix order (`u_t0_010` ... `u_t10_000`).
ESM_PERIODS: tuple[float, ...] = (
    0.010, 0.025, 0.040, 0.050, 0.070, 0.100,
    0.150, 0.200, 0.250, 0.300, 0.350, 0.400, 0.450, 0.500,
    0.600, 0.700, 0.750, 0.800, 0.900, 1.000,
    1.200, 1.400, 1.600, 1.800, 2.000, 2.500,
    3.000, 3.500, 4.000, 4.500, 5.000,
    6.000, 7.000, 8.000, 9.000, 10.000,
)

ESM_GRAVITY_CM_S2 = 980.665   # converts ESM cm/s^2 → g

ESM_BASE         = "https://esm-db.eu"
EVENT_URL        = f"{ESM_BASE}/fdsnws/event/1/query"
FLATFILE_URL     = f"{ESM_BASE}/esmws/flatfile/1/query"
EVENTDATA_URL    = f"{ESM_BASE}/esmws/eventdata/1/query"
SHAKEMAP_URL     = f"{ESM_BASE}/esmws/shakemap/1/query"

_ESM_CACHE_DIR = CACHE_DIR / "esm"
_ESM_CACHE_DIR.mkdir(parents=True, exist_ok=True)


_HTTP_HEADERS = {"User-Agent": "eshm20_mcp/1.0 (record-selection)"}
_HTTP_TIMEOUT = 60


def _period_column(period_s: float, component: str = "rotd50") -> str:
    """Return the CSV column name for spectral acceleration at *period_s*.

    component:
        'rotd50'  — RotD50 (median-axis horizontal, recommended)
        'rotd100' — RotD100 (maximum-axis horizontal)
        'u', 'v', 'w' — three sensor channels
    """
    # Format: prefix + '_t' + integer_part + '_' + 3-digit_fraction
    # 0.010 -> 't0_010', 1.000 -> 't1_000', 10.000 -> 't10_000'
    int_part, frac_part = f"{period_s:.3f}".split(".")
    return f"{component}_t{int_part}_{frac_part}"


def _esm_columns_for_periods(periods: Iterable[float], component: str = "rotd50") -> list[str]:
    """Map a period vector to ESM CSV column names."""
    out = []
    for T in periods:
        if T <= 0:
            # PGA case → use pga column
            out.append(f"{component}_pga")
        else:
            out.append(_period_column(T, component=component))
    return out


def _safe_event_id_filename(event_id: str) -> str:
    """Sanitise an event id for use as a cache filename."""
    return re.sub(r"[^A-Za-z0-9_\-]", "_", event_id)


# ----------------------------------------------------------------------
# fdsnws/event — find candidate events
# ----------------------------------------------------------------------

def _fetch_events_one_window(
    min_mag, max_mag, start_time, end_time,
    min_lat, max_lat, min_lon, max_lon,
    catalog, server_limit,
):
    """One non-recursive HTTP call to ESM. Returns DataFrame or raises."""
    params: dict = {
        "starttime"   : start_time,
        "endtime"     : end_time,
        "minmagnitude": min_mag,
        "maxmagnitude": max_mag,
        "catalog"     : catalog,
        "format"      : "text",
        "orderby"     : "magnitude",
        "limit"       : server_limit,
    }
    if min_lat is not None: params["minlatitude"]  = min_lat
    if max_lat is not None: params["maxlatitude"]  = max_lat
    if min_lon is not None: params["minlongitude"] = min_lon
    if max_lon is not None: params["maxlongitude"] = max_lon

    r = requests.get(EVENT_URL, params=params, timeout=_HTTP_TIMEOUT, headers=_HTTP_HEADERS)
    if r.status_code == 204:
        return pd.DataFrame()
    r.raise_for_status()

    df = pd.read_csv(io.StringIO(r.text), sep="|")
    df.columns = [c.strip().lstrip("#") for c in df.columns]
    if "mag_value" in df.columns:
        df["mag_value"] = pd.to_numeric(df["mag_value"], errors="coerce")
    return df


def fetch_events(
    min_mag:       float,
    max_mag:       float,
    start_time:    str = "1968-01-01T00:00:00",
    end_time:      str = "2025-12-31T23:59:59",
    min_lat:       Optional[float] = None,
    max_lat:       Optional[float] = None,
    min_lon:       Optional[float] = None,
    max_lon:       Optional[float] = None,
    catalog:       str  = "ESM",
    max_results:   int  = 1000,
) -> pd.DataFrame:
    """
    Query ESM FDSN event service for earthquakes matching the filters.

    Robust to ESM's 413 (response-too-large) error: if the server rejects
    the query, we split the time window in half and recurse, then merge.

    Returns a DataFrame with the columns:
        ev_id, origin_time, latitude, longitude, depth_km,
        origin_ref_abbr, mag_value, mag_type_code, mag_ref_abbr, event_name
    """
    logger.info(
        f"ESM fdsnws/event: M={min_mag}-{max_mag} "
        f"bbox=({min_lat},{max_lat},{min_lon},{max_lon}) "
        f"window={start_time}/{end_time} limit={max_results}"
    )

    # Server-side limit (cap response size). Most FDSN servers honour this.
    server_limit = max(max_results, 100)

    try:
        df = _fetch_events_one_window(
            min_mag, max_mag, start_time, end_time,
            min_lat, max_lat, min_lon, max_lon,
            catalog, server_limit,
        )
    except requests.HTTPError as e:
        status = getattr(e.response, "status_code", None)
        if status != 413:
            raise
        # Response too large — split the time window and recurse.
        from datetime import datetime
        try:
            t0 = datetime.fromisoformat(start_time)
            t1 = datetime.fromisoformat(end_time)
        except ValueError:
            logger.error("ESM 413 received but cannot parse time window — giving up.")
            raise
        span = t1 - t0
        if span.total_seconds() < 86400 * 30:   # 30-day floor; stop recursing
            logger.warning(
                "ESM 413 still at <30-day window — narrowing magnitude band instead."
            )
            mid_mag = 0.5 * (min_mag + max_mag)
            df_lo = fetch_events(
                min_mag, mid_mag, start_time, end_time,
                min_lat, max_lat, min_lon, max_lon, catalog, max_results,
            )
            df_hi = fetch_events(
                mid_mag, max_mag, start_time, end_time,
                min_lat, max_lat, min_lon, max_lon, catalog, max_results,
            )
            df = pd.concat([df_lo, df_hi], ignore_index=True)
        else:
            mid = t0 + span / 2
            mid_iso = mid.strftime("%Y-%m-%dT%H:%M:%S")
            logger.warning(
                f"ESM returned 413 — splitting window at {mid_iso} and retrying."
            )
            df_lo = fetch_events(
                min_mag, max_mag, start_time, mid_iso,
                min_lat, max_lat, min_lon, max_lon, catalog, max_results,
            )
            df_hi = fetch_events(
                min_mag, max_mag, mid_iso, end_time,
                min_lat, max_lat, min_lon, max_lon, catalog, max_results,
            )
            df = pd.concat([df_lo, df_hi], ignore_index=True)

    # De-duplicate by event id (recursion can produce overlapping rows
    # at the split boundary).
    if "ev_id" in df.columns:
        df = df.drop_duplicates(subset=["ev_id"], keep="first")

    if len(df) > max_results:
        df = df.iloc[:max_results].copy()
    logger.info(f"ESM fdsnws/event returned {len(df)} events")
    return df


# ----------------------------------------------------------------------
# esmws/flatfile — per-event CSV with full spectral content
# ----------------------------------------------------------------------

def fetch_event_records(
    event_id: str,
    use_cache: bool = True,
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Fetch the per-event flatfile CSV from ESM and return as DataFrame.

    The CSV is cached on disk after first download.
    """
    cache_dir = cache_dir or _ESM_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{_safe_event_id_filename(event_id)}.csv"

    def _safe_read(path: Path) -> pd.DataFrame:
        """Read a possibly empty / malformed cached CSV without raising."""
        if path.stat().st_size == 0:
            return pd.DataFrame()
        try:
            return pd.read_csv(path, sep=";", low_memory=False)
        except pd.errors.EmptyDataError:
            return pd.DataFrame()

    if use_cache and cache_path.exists():
        logger.debug(f"ESM flatfile cache HIT for {event_id}")
        return _safe_read(cache_path)

    logger.info(f"ESM flatfile fetch: eventid={event_id}")
    r = requests.get(
        FLATFILE_URL,
        params={"eventid": event_id, "output-format": "csv"},
        timeout=_HTTP_TIMEOUT,
        headers=_HTTP_HEADERS,
    )
    if r.status_code == 204:
        # No content — cache as empty so we do not refetch
        if use_cache:
            cache_path.write_text("", encoding="utf-8")
        return pd.DataFrame()
    r.raise_for_status()

    text = r.text or ""
    # Quick sanity check: the genuine CSV always begins with "esm_event_id;"
    looks_like_csv = text.lstrip().lower().startswith("esm_event_id")
    if not text.strip() or not looks_like_csv:
        if use_cache:
            cache_path.write_text("", encoding="utf-8")
        return pd.DataFrame()
    if use_cache:
        cache_path.write_text(text, encoding="utf-8")
    try:
        return pd.read_csv(io.StringIO(text), sep=";", low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# ----------------------------------------------------------------------
# Build a database of candidate records
# ----------------------------------------------------------------------

def build_record_set(
    min_mag:        float,
    max_mag:        float,
    min_dist_km:    float = 0.0,
    max_dist_km:    float = 200.0,
    min_vs30:       float = 0.0,
    max_vs30:       float = 2500.0,
    fault_types:    Optional[Iterable[str]] = None,
    start_time:     str = "1968-01-01T00:00:00",
    end_time:       str = "2025-12-31T23:59:59",
    component:      str = "rotd50",
    max_events:     int = 200,
    max_records:    int = 5000,
    distance_metric: str = "jb_dist",
    drop_late_triggered: bool = True,
    progress_fn:    Optional[callable] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Fetch events, then per-event records, and return a single DataFrame of
    candidate records together with the spectral-acceleration columns
    needed for record selection.

    Returns
    -------
    df : pd.DataFrame
        One row per (event, station) candidate, screened by Mag / Rjb / Vs30
        and de-duplicated by (esm_event_id, network_code, station_code).
        SA columns are in cm/s^2 (original ESM units).
    info : dict
        Counters: n_events_queried, n_records_pre_filter, n_records_post_filter
    """
    info = {
        "n_events_queried"     : 0,
        "n_records_pre_filter" : 0,
        "n_records_post_filter": 0,
        "events_skipped"       : 0,
        "fetch_errors"         : 0,
    }

    events = fetch_events(
        min_mag=min_mag, max_mag=max_mag,
        start_time=start_time, end_time=end_time,
        max_results=max_events,
    )
    info["n_events_queried"] = len(events)
    if len(events) == 0:
        return pd.DataFrame(), info

    pieces: list[pd.DataFrame] = []
    seen_eids = set()
    n_ev = len(events)
    for i, row in enumerate(events.itertuples()):
        eid = str(row.ev_id)
        if eid in seen_eids:
            continue
        seen_eids.add(eid)
        if progress_fn:
            try: progress_fn(i, n_ev, f"fetching ESM event {eid}", 0.0, 0.0)
            except Exception: pass
        try:
            df_ev = fetch_event_records(eid, use_cache=True)
        except Exception as e:
            info["fetch_errors"] += 1
            logger.warning(f"ESM flatfile fetch failed for {eid}: {e}")
            continue
        if df_ev.empty:
            info["events_skipped"] += 1
            continue
        pieces.append(df_ev)
        # Server is rate-limited; tiny pause helps avoid 429s on bulk runs.
        time.sleep(0.05)
        if sum(len(p) for p in pieces) >= max_records * 4:
            # Heuristic: fetched enough to filter down to max_records.
            break

    if not pieces:
        return pd.DataFrame(), info

    df = pd.concat(pieces, ignore_index=True)
    info["n_records_pre_filter"] = len(df)

    # Coerce numeric columns
    for c in ["mw", "ml", "ms", "mb",
              "jb_dist", "rup_dist", "epi_dist", "hyp_dist",
              "preferred_vs30_m_s", "vs30_m_s", "vs30_m_s_wa",
              "u_pga", "v_pga", "w_pga", "rotd50_pga", "rotd100_pga"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Build "best Mw available"
    mag = df["mw"].copy() if "mw" in df.columns else pd.Series([np.nan] * len(df))
    if "ml" in df.columns: mag = mag.fillna(df["ml"])
    if "ms" in df.columns: mag = mag.fillna(df["ms"])
    if "mb" in df.columns: mag = mag.fillna(df["mb"])

    # Build "best Vs30 available"
    vs30 = (df["preferred_vs30_m_s"].copy()
            if "preferred_vs30_m_s" in df.columns
            else pd.Series([np.nan] * len(df)))
    if "vs30_m_s"    in df.columns: vs30 = vs30.fillna(df["vs30_m_s"])
    if "vs30_m_s_wa" in df.columns: vs30 = vs30.fillna(df["vs30_m_s_wa"])

    if distance_metric not in df.columns:
        distance_metric = "jb_dist" if "jb_dist" in df.columns else "epi_dist"
    dist = pd.to_numeric(df[distance_metric], errors="coerce")

    # Assign derived columns in one batch to avoid DataFrame-fragmentation warnings
    derived = pd.DataFrame({
        "_mag_best":  mag.values,
        "_vs30_best": vs30.values,
        "_dist_best": dist.values,
    }, index=df.index)
    df = pd.concat([df, derived], axis=1).copy()

    # Compute spectral-period column names (RotD50 by default)
    sa_cols = _esm_columns_for_periods(ESM_PERIODS, component=component)
    avail = [c for c in sa_cols if c in df.columns]
    if not avail:
        logger.warning(f"No {component}_t* columns in event records; falling back to u_t*")
        sa_cols = _esm_columns_for_periods(ESM_PERIODS, component="u")
        avail = [c for c in sa_cols if c in df.columns]
    for c in avail:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Apply filters
    keep = (
        df["_mag_best"].between(min_mag, max_mag, inclusive="both")
        & df["_dist_best"].between(min_dist_km, max_dist_km, inclusive="both")
        & df["_vs30_best"].between(min_vs30, max_vs30, inclusive="both")
    )
    if drop_late_triggered and "late_triggered_event_01" in df.columns:
        keep &= df["late_triggered_event_01"].fillna(0).astype(int).eq(0)

    # Require at least one valid PGA-column reading
    pga_col = "rotd50_pga" if "rotd50_pga" in df.columns else "u_pga"
    keep &= df[pga_col].fillna(0).astype(float) > 0
    df = df[keep].copy()

    if fault_types is not None and "fm_type_code" in df.columns:
        df = df[df["fm_type_code"].isin(list(fault_types))].copy()

    # De-duplicate by (event, station) keeping the highest-quality entry
    rank_quality = {"manual (Paolucci et al 2011)": 0, "manual": 1, "automatic": 2}
    if "processing_type" in df.columns:
        df["_prio"] = df["processing_type"].map(rank_quality).fillna(3)
    else:
        df["_prio"] = 1
    df = df.sort_values(["esm_event_id", "network_code", "station_code", "_prio"])
    df = df.drop_duplicates(["esm_event_id", "network_code", "station_code"], keep="first")
    df = df.drop(columns="_prio")

    if len(df) > max_records:
        df = df.iloc[:max_records].copy()

    info["n_records_post_filter"] = len(df)
    return df.reset_index(drop=True), info


# ----------------------------------------------------------------------
# Spectral matrix extraction
# ----------------------------------------------------------------------

def extract_log_sa_matrix(
    df:        pd.DataFrame,
    periods:   Iterable[float],
    component: str = "rotd50",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract a log-Sa matrix from a record-set DataFrame.

    Returns
    -------
    ln_sa_g : np.ndarray of shape (n_records, n_periods)
        natural log of spectral acceleration in g
    valid_mask : np.ndarray of bool of shape (n_records,)
        True where every requested period has a finite positive Sa
    """
    cols = _esm_columns_for_periods(periods, component=component)
    avail_cols = [c if c in df.columns else None for c in cols]

    # Need every requested period; if any is missing, fall back to interpolation
    if all(c is not None for c in avail_cols):
        block = df[avail_cols].to_numpy(dtype=float)
    else:
        # Per-period log-log interpolation across whatever ESM_PERIODS are present
        esm_cols = _esm_columns_for_periods(ESM_PERIODS, component=component)
        avail_full = [(T, c) for T, c in zip(ESM_PERIODS, esm_cols) if c in df.columns]
        T_avail  = np.array([t for t, _ in avail_full], dtype=float)
        c_avail  = [c for _, c in avail_full]
        Y_avail  = df[c_avail].to_numpy(dtype=float)
        log_T_avail = np.log(T_avail)
        # Replace zero / negative with NaN before log
        Y_avail  = np.where(Y_avail > 0, Y_avail, np.nan)
        block = np.empty((len(df), len(list(periods))))
        for j, T in enumerate(periods):
            if T <= 0 and "rotd50_pga" in df.columns:
                block[:, j] = pd.to_numeric(df["rotd50_pga"], errors="coerce").to_numpy()
                continue
            log_T = np.log(max(T, 1e-6))
            for i in range(len(df)):
                yvec = Y_avail[i, :]
                ok = np.isfinite(yvec)
                if ok.sum() < 2:
                    block[i, j] = np.nan
                    continue
                block[i, j] = np.exp(np.interp(log_T, log_T_avail[ok], np.log(yvec[ok])))

    # Convert from cm/s^2 → g and take log
    block_g = block / ESM_GRAVITY_CM_S2
    valid_mask = np.all(np.isfinite(block_g) & (block_g > 0), axis=1)
    block_g_safe = np.where(block_g > 0, block_g, 1e-12)
    ln_sa = np.log(block_g_safe)
    return ln_sa, valid_mask


# ----------------------------------------------------------------------
# Waveform download URLs (for the user's text file)
# ----------------------------------------------------------------------

def waveform_url(
    event_id:        str,
    network:         str,
    station:         str,
    data_type:       str  = "ACC",
    processing_type: str  = "CV",
    fmt:             str  = "ascii",
    add_xml:         bool = True,
) -> str:
    """
    Build an ESM eventdata download URL for one (event, network, station).

    data_type:        ACC | VEL | DIS | SA | SD
    processing_type:  CV (causal, V1)  |  MP (manual, V2)  |  AP (automatic)
    fmt:              ascii | hdf5 | mseed | sac
    add_xml:          include accompanying station-XML
    """
    from urllib.parse import urlencode
    qs = urlencode({
        "eventid"        : event_id,
        "network"        : network,
        "station"        : station,
        "format"         : fmt,
        "processing-type": processing_type,
        "data-type"      : data_type,
        "add-xml"        : "true" if add_xml else "false",
    })
    return f"{EVENTDATA_URL}?{qs}"


# ----------------------------------------------------------------------
# Waveform download — fetch the ESM zip and (optionally) extract its
# 3-component ASCII text files (NS / EW / Vertical) for direct use in
# nonlinear time-history analysis.
# ----------------------------------------------------------------------

def download_waveform(
    event_id:        str,
    network:         str,
    station:         str,
    out_dir:         Path,
    rank:            Optional[int]  = None,
    data_type:       str  = "ACC",
    processing_type: str  = "CV",
    fmt:             str  = "ascii",
    extract_zip:     bool = True,
    timeout:         float = 60.0,
    overwrite:       bool = False,
) -> dict:
    """
    Download one waveform record from ESM into out_dir.

    Behaviour
    ---------
    * fmt="ascii":  ESM returns a ZIP archive containing one ACC text file
                    per component (typically *_HNN/HNE/HNZ.ASC) plus an
                    XML metadata sidecar. We always save the ZIP. If
                    extract_zip is True, we also unpack the components
                    into a per-record subfolder.
    * fmt="hdf5":   ESM returns a single .hdf5 file with all channels
                    embedded. We save it as-is.
    * Any other fmt is saved as the bare bytes returned (mseed, sac, ...).

    Returns
    -------
    dict with keys:
        success         : bool
        zip_path        : path to saved archive (if any)
        extracted_dir   : path to per-record extraction folder (ascii only)
        component_files : list of extracted component text files (ascii)
        bytes           : size of the downloaded payload
        error           : optional error string
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    safe_eid = re.sub(r"[^A-Za-z0-9_\-]", "_", event_id)
    safe_net = re.sub(r"[^A-Za-z0-9_\-]", "_", network)
    safe_sta = re.sub(r"[^A-Za-z0-9_\-]", "_", station)
    rank_pfx = f"{int(rank):02d}_" if rank is not None else ""
    base = f"{rank_pfx}{safe_eid}_{safe_net}_{safe_sta}"

    ext = {"ascii": "zip", "hdf5": "hdf5"}.get(fmt, fmt or "bin")
    archive_path = out_dir / f"{base}.{ext}"

    info = {
        "success": False, "zip_path": None, "extracted_dir": None,
        "component_files": [], "bytes": 0,
    }

    if archive_path.exists() and not overwrite:
        # Treat existing file as success — useful for resuming bulk runs
        info.update(success=True, zip_path=str(archive_path),
                    bytes=archive_path.stat().st_size)
    else:
        url = waveform_url(event_id, network, station,
                           data_type=data_type,
                           processing_type=processing_type,
                           fmt=fmt, add_xml=True)
        try:
            r = requests.get(url, timeout=timeout, headers=_HTTP_HEADERS, stream=True)
            r.raise_for_status()
            with open(archive_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        f.write(chunk)
            info.update(success=True, zip_path=str(archive_path),
                        bytes=archive_path.stat().st_size)
        except Exception as e:
            info["error"] = f"download failed: {e}"
            return info

    if fmt == "ascii" and extract_zip:
        try:
            extract_dir = out_dir / base
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(extract_dir)
            comp_files = sorted(
                str(p) for p in extract_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".asc", ".txt", ".dat", ".xml"}
            )
            info["extracted_dir"]   = str(extract_dir)
            info["component_files"] = comp_files
        except zipfile.BadZipFile as e:
            info["error"] = f"zip extract failed (file kept): {e}"
        except Exception as e:
            info["error"] = f"zip extract failed (file kept): {e}"

    return info


# ----------------------------------------------------------------------
# Maintenance
# ----------------------------------------------------------------------

def clear_esm_cache() -> int:
    """Delete every cached ESM CSV. Returns count of files removed."""
    n = 0
    for p in _ESM_CACHE_DIR.glob("*.csv"):
        try:
            p.unlink()
            n += 1
        except OSError:
            pass
    return n
