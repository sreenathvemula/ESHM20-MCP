# -*- coding: utf-8 -*-
"""
gitlab_cache.py — GitLab download + local file cache for ESHM20 data.

Public API:
  fetch_file(file_path)                          -> str | None
  fetch_file_from_project(proj, path, ref)       -> str | None
  fetch_binary_from_project(proj, path, ref)     -> bytes | None
  list_dir(dir_path)                             -> list[dict] (all-pages paginated)
  list_dir_from_project(proj, dir_path, ref)     -> list[dict]
  download_all(source_dirs=True)                 -> dict

Per-repo branch routing:
  efehr/eshm20  (ESHM20_PROJ  = 197)  → master
    oq_computational/, source models, GMPE/SRC logic trees

  efehr/esrm20_vulnerability (proj 188) → master
    fragility/vulnerability xlsx, capacity curves

  efehr/esrm20_exposure      (proj 186) → master
    exposure models per country

  efehr/esrm20               (proj 269) → main
    Vulnerability/Risk/Hazard/Exposure result files

PROJECT_DEFAULT_REFS enforces these branch mappings so callers never need
to supply the correct ref explicitly.
"""

import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from config import (
    CACHE_DIR, ESHM20_PROJ, GITLAB_BASE,
    ESRM20_VULN_PROJ, ESRM20_EXPO_PROJ, ESRM20_RISK_PROJ,
    VULN_REF, EXPO_REF, RISK_REF,
)

logger = logging.getLogger(__name__)
_PER_PAGE = 100  # GitLab API maximum per request

# Per-project branch table.
# Maps numeric project ID (int or str) → its correct default branch.
# Used by _project_ref() so every call goes straight to the right ref.
PROJECT_DEFAULT_REFS: dict = {
    str(ESHM20_PROJ):       "master",   # efehr/eshm20  — source model repo
    str(ESRM20_VULN_PROJ):  VULN_REF,   # efehr/esrm20_vulnerability ("master")
    str(ESRM20_EXPO_PROJ):  EXPO_REF,   # efehr/esrm20_exposure      ("master")
    str(ESRM20_RISK_PROJ):  RISK_REF,   # efehr/esrm20               ("main")
}

_ESHM20_DEFAULT_REF: str = PROJECT_DEFAULT_REFS[str(ESHM20_PROJ)]  # "master"

# Legacy alias kept for external code that imports _DEFAULT_REF directly
_DEFAULT_REF: str = _ESHM20_DEFAULT_REF


def _project_ref(project_id, caller_ref: str) -> list[str]:
    """
    Return ordered list of refs to try for a given project_id.

    Priority:
      1. PROJECT_DEFAULT_REFS entry for this project (no 404 probe)
      2. caller_ref if it differs from default
      3. Opposite branch (main/master) as last-resort fallback
    """
    key = str(project_id)
    canonical = PROJECT_DEFAULT_REFS.get(key, caller_ref)

    opposite = "main" if canonical == "master" else "master"
    ordered = []
    for r in (canonical, caller_ref, opposite):
        if r and r not in ordered:
            ordered.append(r)
    return ordered


# URL builders

def _raw_url(file_path, ref=_ESHM20_DEFAULT_REF):
    """Build raw-file URL for the primary ESHM20 project (ESHM20_PROJ)."""
    encoded = urllib.parse.quote(file_path, safe="")
    return (f"{GITLAB_BASE}/api/v4/projects/{ESHM20_PROJ}"
            f"/repository/files/{encoded}/raw?ref={ref}")


def _raw_url_project(project_id, file_path, ref=_ESHM20_DEFAULT_REF):
    """Build raw-file URL for an arbitrary GitLab project."""
    if "%" in str(project_id):
        project_id = urllib.parse.unquote(str(project_id))
    try:
        int(project_id)
        proj_encoded = str(project_id)
    except (ValueError, TypeError):
        proj_encoded = urllib.parse.quote(str(project_id), safe="")
    file_encoded = urllib.parse.quote(file_path, safe="")
    return (f"{GITLAB_BASE}/api/v4/projects/{proj_encoded}"
            f"/repository/files/{file_encoded}/raw?ref={ref}")


# Numeric project id -> namespace/path, for building the LFS-resolving /-/raw/ URL
PROJECT_PATHS: dict = {
    str(ESHM20_PROJ):       "efehr/eshm20",
    str(ESRM20_VULN_PROJ):  "efehr/esrm20_vulnerability",
    str(ESRM20_EXPO_PROJ):  "efehr/esrm20_exposure",
    str(ESRM20_RISK_PROJ):  "efehr/esrm20",
}


def _resolve_lfs_if_pointer(data, project_id, file_path, ref):
    """The API /repository/files/raw endpoint returns the Git-LFS *pointer*
    (~134 bytes) for LFS-tracked files, not the content. Detect that and
    re-fetch the real bytes from the LFS-resolving /-/raw/ web endpoint."""
    if not (data or b"")[:40].startswith(b"version https://git-lfs"):
        return data
    path = PROJECT_PATHS.get(str(project_id))
    if not path:
        logger.warning(f"LFS pointer for {file_path} (proj {project_id}); no path mapping to resolve")
        return data
    web = f"{GITLAB_BASE}/{path}/-/raw/{ref}/{urllib.parse.quote(file_path)}"
    try:
        real, _ = _http_get(web, timeout=300)
        logger.info(f"Resolved Git-LFS: {file_path} ({len(real) // 1024} KB) via /-/raw/")
        return real
    except Exception as e:
        logger.warning(f"LFS resolve failed for {file_path}: {e}")
        return data


def _tree_url(dir_path, ref=_ESHM20_DEFAULT_REF, page=1, project_id=None):
    """Build paginated GitLab tree URL for ESHM20_PROJ or an arbitrary project."""
    proj = project_id if project_id is not None else ESHM20_PROJ
    return (f"{GITLAB_BASE}/api/v4/projects/{proj}"
            f"/repository/tree"
            f"?path={urllib.parse.quote(dir_path)}"
            f"&ref={ref}"
            f"&per_page={_PER_PAGE}"
            f"&page={page}"
            f"&recursive=false")


def _cache_path(file_path):
    return CACHE_DIR / file_path.replace("/", "__")


def _local_fallback_dirs() -> list[Path]:
    """Candidate local folders for offline data fallback."""
    script_dir = Path(__file__).resolve().parent
    return [
        script_dir,
        script_dir / "Sample Data",
        script_dir / "sample data",
        script_dir / "sample_data",
        script_dir / "Vulnerability",
        script_dir / "vulnerability",
    ]


def _iter_local_fallback_candidates(file_path: str):
    rel = Path(file_path.replace("\\", "/"))
    name = rel.name
    alt_names = [name]
    name_no_hyphen = name.replace("-", "")
    if name_no_hyphen != name:
        alt_names.append(name_no_hyphen)

    seen = set()
    for base in _local_fallback_dirs():
        for cand in [base / rel, *[base / n for n in alt_names]]:
            key = str(cand).lower()
            if key in seen:
                continue
            seen.add(key)
            yield cand


def _best_local_fallback(file_path: str) -> Path | None:
    existing = [p for p in _iter_local_fallback_candidates(file_path) if p.exists()]
    if not existing:
        return None
    try:
        return max(existing, key=lambda p: p.stat().st_mtime)
    except OSError:
        return existing[0]


# Core helpers

def _http_get(url, timeout=30):
    """Return (body_bytes, headers_dict). Raises on HTTP / network error."""
    req = urllib.request.Request(url, headers={"User-Agent": "eshm20_mcp/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)


def _paginate(base_url_fn, label, timeout=20):
    """
    All-pages-paginated GitLab tree fetch using X-Next-Page header.
    Returns list of dicts (GitLab tree entries).
    """
    all_entries = []
    page = 1

    while True:
        url = base_url_fn(page)
        try:
            body, headers = _http_get(url, timeout=timeout)
            data = json.loads(body)
        except Exception as e:
            logger.warning(f"Paginate failed: {label} page={page} — {e}")
            break

        if not data:
            break

        all_entries.extend(data)
        logger.debug(f"{label} page={page}: +{len(data)} entries "
                     f"(total so far: {len(all_entries)})")

        next_page = headers.get("X-Next-Page") or headers.get("x-next-page") or ""
        if not next_page:
            break

        page += 1

    logger.info(f"{label}: {len(all_entries)} entries ({page} page(s))")
    return all_entries


def _safe_decode(data: bytes, label: str) -> str | None:
    """Decode bytes to UTF-8. Returns None on failure.

    Uses 'utf-8-sig' so a leading BOM is stripped (two ESRM20 exposure CSVs —
    Italy_Ind, Iceland_Com — carry a UTF-8 BOM; leaving it intact corrupts the
    first CSV header 'LONGITUDE' -> '﻿LONGITUDE', sending every asset to
    lon=0.0). 'utf-8-sig' decodes plain UTF-8 unchanged when no BOM is present.
    """
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        logger.warning(f"UTF-8 decode failed for {label}: {e}")
        return None


def _build_refs_to_try(ref: str) -> list[str]:
    """For ESHM20_PROJ, return [master, main] — master first, no 404 probe."""
    return _project_ref(ESHM20_PROJ, ref)


# Public API: ESHM20 primary project

def fetch_file(file_path, ref=_ESHM20_DEFAULT_REF):
    """
    Return file text from local cache or GitLab (ESHM20_PROJ).
    Starts with 'master' (correct branch for efehr/eshm20).
    Returns None on failure.
    """
    cp = _cache_path(file_path)
    if cp.exists():
        return cp.read_text(encoding="utf-8-sig")  # utf-8-sig strips any BOM

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    refs_to_try = _build_refs_to_try(ref)

    last_error = None
    for candidate_ref in refs_to_try:
        try:
            data, _ = _http_get(_raw_url(file_path, candidate_ref))
            data = _resolve_lfs_if_pointer(data, ESHM20_PROJ, file_path, candidate_ref)
            text = _safe_decode(data, file_path)
            if text is None:
                return None
            cp.write_bytes(data)
            logger.info(f"Downloaded: {file_path} ({len(data) // 1024} KB) [ref={candidate_ref}]")
            return text
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 404:
                continue
            logger.warning(f"HTTP {e.code}: {file_path} [ref={candidate_ref}]")
        except Exception as e:
            last_error = e
            logger.warning(f"Fetch failed: {file_path} [ref={candidate_ref}] — {e}")

    if isinstance(last_error, urllib.error.HTTPError):
        logger.warning(f"HTTP {last_error.code}: {file_path} (refs tried: {refs_to_try})")
    elif last_error is not None:
        logger.warning(f"Fetch failed: {file_path} (refs tried: {refs_to_try}) — {last_error}")
    return None


def list_dir(dir_path, ref=_ESHM20_DEFAULT_REF):
    """
    List ALL entries in an ESHM20 GitLab directory (all-pages paginated).
    Starts with 'master' — no 404 probe round-trip for oq_computational/.
    """
    refs_to_try = _build_refs_to_try(ref)
    for candidate_ref in refs_to_try:
        entries = _paginate(
            base_url_fn=lambda page, _r=candidate_ref: _tree_url(dir_path, _r, page=page),
            label=f"list_dir {dir_path} [ref={candidate_ref}]",
        )
        if entries:
            return entries
    return []


# Public API: arbitrary GitLab project (text files)

def fetch_file_from_project(project_id, file_path, ref=_ESHM20_DEFAULT_REF,
                             allow_local_fallback=True):
    """
    Fetch a text file from any GitLab project (not just ESHM20_PROJ).
    Used for vulnerability (proj 188), exposure (proj 186), risk (proj 269).

    Branch routing via PROJECT_DEFAULT_REFS — no explicit ref required for known repos.
    Returns text content or None.
    """
    cache_key = f"proj{project_id}__{file_path.replace('/', '__')}"
    cp = CACHE_DIR / cache_key
    local_fallback = _best_local_fallback(file_path) if allow_local_fallback else None

    if cp.exists():
        # Cache hit: return the cached upstream bytes as-is. We deliberately do
        # NOT let a same-named local 'Sample Data' file overwrite a populated
        # cache based on mtime — mtime is not a freshness signal for bundled
        # sample files, and a newer-mtime sample (after a git checkout / unzip /
        # touch) was silently and permanently replacing fresh upstream data.
        # Local fallbacks apply only when the cache is ABSENT and the network
        # fails (handled below). utf-8-sig strips any BOM on the cached file.
        return cp.read_text(encoding="utf-8-sig")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    refs_to_try = _project_ref(project_id, ref)

    last_error = None
    for candidate_ref in refs_to_try:
        url = _raw_url_project(project_id, file_path, candidate_ref)
        try:
            data, _ = _http_get(url)
            data = _resolve_lfs_if_pointer(data, project_id, file_path, candidate_ref)
            text = _safe_decode(data, f"proj {project_id} / {file_path}")
            if text is None:
                continue
            cp.write_bytes(data)
            logger.info(
                f"Downloaded proj {project_id}: {file_path} "
                f"({len(data) // 1024} KB) [ref={candidate_ref}]"
            )
            return text
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 404:
                continue
            logger.warning(
                f"HTTP {e.code}: proj {project_id} / {file_path} [ref={candidate_ref}]"
            )
        except Exception as e:
            last_error = e
            logger.warning(
                f"Fetch failed: proj {project_id} / {file_path} "
                f"[ref={candidate_ref}] — {e}"
            )

    if last_error is not None:
        logger.warning(
            f"All refs failed for proj {project_id} / {file_path} "
            f"(refs tried: {refs_to_try})"
        )

    if allow_local_fallback and local_fallback is not None:
        try:
            data = local_fallback.read_bytes()
            text = _safe_decode(data, str(local_fallback))
            if text is not None:
                cp.write_bytes(data)
                logger.info(f"fetch_file_from_project: using local copy {local_fallback}")
                return text
        except OSError as e:
            logger.warning(f"Local text fallback failed for {local_fallback}: {e}")

    return None


# Public API: arbitrary GitLab project (binary files — xlsx, etc.)

def fetch_binary_from_project(project_id, file_path, ref=_ESHM20_DEFAULT_REF,
                               allow_local_fallback=True):
    """
    Fetch a binary file (e.g. xlsx) from any GitLab project.
    Returns raw bytes, or None on failure.
    Cached as a .bin file alongside text cache files.

    Branch routing via PROJECT_DEFAULT_REFS (same as fetch_file_from_project).
    """
    cache_key = f"proj{project_id}__{file_path.replace('/', '__')}.bin"
    cp = CACHE_DIR / cache_key
    local_fallback = _best_local_fallback(file_path) if allow_local_fallback else None

    if cp.exists():
        # Cache hit: return cached bytes. See fetch_file_from_project — no
        # mtime-based local overwrite (it silently replaced fresh upstream
        # xlsx with bundled samples). Local fallback applies only when the
        # cache is absent and the network fails (handled below).
        return cp.read_bytes()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    refs_to_try = _project_ref(project_id, ref)

    last_error = None
    for candidate_ref in refs_to_try:
        url = _raw_url_project(project_id, file_path, candidate_ref)
        try:
            data, _ = _http_get(url, timeout=60)
            cp.write_bytes(data)
            logger.info(
                f"Downloaded binary proj {project_id}: {file_path} "
                f"({len(data) // 1024} KB) [ref={candidate_ref}]"
            )
            return data
        except urllib.error.HTTPError as e:
            last_error = e
            if e.code == 404:
                continue
            logger.warning(
                f"HTTP {e.code} (binary): proj {project_id} / {file_path} "
                f"[ref={candidate_ref}]"
            )
        except Exception as e:
            last_error = e
            logger.warning(
                f"Binary fetch failed: proj {project_id} / {file_path} "
                f"[ref={candidate_ref}] — {e}"
            )

    if not allow_local_fallback:
        if last_error is not None:
            logger.warning(
                f"fetch_binary_from_project: all refs failed for proj {project_id} "
                f"/ {file_path} (refs tried: {refs_to_try}) — local fallback disabled"
            )
        return None

    if local_fallback is not None:
        try:
            data = local_fallback.read_bytes()
            cp.write_bytes(data)
            logger.info(f"fetch_binary_from_project: using local copy {local_fallback}")
            return data
        except OSError as e:
            logger.warning(f"Local binary fallback failed for {local_fallback}: {e}")

    if last_error is not None:
        logger.warning(
            f"fetch_binary_from_project: all refs failed for proj {project_id} "
            f"/ {file_path} (refs tried: {refs_to_try})"
        )
    return None


# Public API: arbitrary GitLab project (directory listing)

def list_dir_from_project(project_id, dir_path, ref=_ESHM20_DEFAULT_REF):
    """
    List ALL entries in a directory of any GitLab project (all-pages paginated).
    Branch routing via PROJECT_DEFAULT_REFS — no 404 probe for known repos.
    Returns the first non-empty result across tried refs, or [].
    """
    refs_to_try = _project_ref(project_id, ref)

    for candidate_ref in refs_to_try:
        entries = _paginate(
            base_url_fn=lambda page, _r=candidate_ref: _tree_url(
                dir_path, _r, page=page, project_id=project_id
            ),
            label=f"list_dir proj={project_id} {dir_path} [ref={candidate_ref}]",
        )
        if entries:
            return entries

    logger.warning(
        f"list_dir_from_project: no entries for proj {project_id} / {dir_path} "
        f"(refs tried: {refs_to_try})"
    )
    return []


# Bulk pre-download

def download_all(source_dirs=True):
    """
    Pre-download key ESHM20 files to local cache for all three regions
    (main, iceland, swIslands). source_dirs=True downloads all XML source
    branches (all-pages paginated). Returns a summary dict.
    """
    from config import get_region_config, _REGION_SAMPLE_COORDS

    ok, fail = [], []

    def _try(fp):
        if fetch_file(fp):
            ok.append(fp)
        else:
            fail.append(fp)

    seen_dirs = set()
    for lat, lon in _REGION_SAMPLE_COORDS:
        cfg = get_region_config(lat, lon)
        _try(cfg["GMPE_LT_PATH"])
        _try(cfg["SRC_LT_PATH"])
        if source_dirs:
            dirs = [d for d in (cfg["ASM_DIR"], cfg["FSM_DIR"], cfg["SSM_DIR"],
                                cfg["DEEP_DIR"], cfg["IFACE_DIR"], cfg["VOLC_DIR"])
                    if d and d not in seen_dirs]
            seen_dirs.update(dirs)
            for d in dirs:
                for entry in list_dir(d):
                    if entry.get("type") == "blob" and entry["name"].endswith(".xml"):
                        _try(entry["path"])

    return {
        "cache_dir":          str(CACHE_DIR),
        "files_downloaded":   len(ok),
        "files_failed":       len(fail),
        "downloaded_preview": ok[:30],
        "downloaded_total":   ok,
        "failed":             fail,
    }
