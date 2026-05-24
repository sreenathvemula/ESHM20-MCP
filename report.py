"""
report.py — accumulate per-tool outputs into a session report.

When ``session_prefs.auto_report`` is True, every compute tool calls
:func:`add_entry` to push a `(site, kind, summary, plot_png, table)` row
into the singleton :class:`SessionReport`. The user later calls the
``generate_report`` MCP tool, which dispatches to :func:`render_html`,
producing a single self-contained .html with:

  - top-of-page session metadata (timestamp, preferences snapshot)
  - per-site sections (groups everything for a given city)
  - per-entry: title, JSON summary, embedded base64 PNG, value table,
    one-line interpretation
  - a sticky table-of-contents sidebar

Public API
----------
report                 — singleton SessionReport
add_entry(...)         — push one result
clear()                — empty the buffer
status()               — small dict for the show_report_status tool
render_html(path)      — write HTML to disk; returns metadata
"""
from __future__ import annotations

import base64
import io
import json
import logging
import textwrap
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from session_prefs import get_prefs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Entry / buffer
# ---------------------------------------------------------------------
@dataclass
class ReportEntry:
    site:        str                      # "Paris (48.86N, 2.35E)"
    kind:        str                      # "spectrum", "fragility", …
    title:       str
    summary:     dict[str, Any]           # JSON-safe summary
    plot_png:    Optional[bytes] = None   # raw PNG bytes; embedded as base64
    table:       Optional[dict] = None    # {"columns": [...], "rows": [...]}
    interpretation: str = ""
    timestamp:   float = field(default_factory=time.time)


class SessionReport:
    def __init__(self):
        self._entries: list[ReportEntry] = []
        self._lock = threading.Lock()

    def add(self, entry: ReportEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            logger.info("report.add: site=%r kind=%r title=%r (entries=%d)",
                        entry.site, entry.kind, entry.title, len(self._entries))

    def clear(self) -> int:
        with self._lock:
            n = len(self._entries)
            self._entries.clear()
            logger.info("report.clear: removed %d entries", n)
            return n

    def status(self) -> dict:
        with self._lock:
            sites: dict[str, int] = {}
            kinds: dict[str, int] = {}
            for e in self._entries:
                sites[e.site] = sites.get(e.site, 0) + 1
                kinds[e.kind] = kinds.get(e.kind, 0) + 1
            return {
                "n_entries": len(self._entries),
                "sites"    : sites,
                "kinds"    : kinds,
            }

    def snapshot(self) -> list[ReportEntry]:
        with self._lock:
            return list(self._entries)


report = SessionReport()


# ---------------------------------------------------------------------
# Convenience pusher used by tools
# ---------------------------------------------------------------------
def add_entry(
    site: str, kind: str, title: str,
    summary: dict | None = None,
    plot_png: bytes | None = None,
    table: dict | None = None,
    interpretation: str = "",
) -> None:
    """Push a new entry (no-op if auto_report is disabled)."""
    if not get_prefs().auto_report:
        return
    report.add(ReportEntry(
        site=site, kind=kind, title=title,
        summary=dict(summary or {}),
        plot_png=plot_png, table=table,
        interpretation=interpretation,
    ))


def clear() -> int:
    return report.clear()


def status() -> dict:
    return report.status()


# ---------------------------------------------------------------------
# HTML renderer
# ---------------------------------------------------------------------
_CSS = """
:root {
  --bg: #ffffff;
  --fg: #1c2024;
  --muted: #5a626c;
  --accent: #0072B2;
  --soft: #f3f5f8;
  --border: #d6dbe1;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI",
        Roboto, "Helvetica Neue", sans-serif;
  color: var(--fg);
  background: var(--bg);
}
header.hero {
  padding: 28px 32px;
  background: linear-gradient(135deg, #0a2540 0%, #0072B2 100%);
  color: white;
}
header.hero h1 { margin: 0 0 6px; font-size: 22px; font-weight: 600; }
header.hero p  { margin: 0; opacity: 0.85; font-size: 13px; }

.layout {
  display: grid;
  grid-template-columns: 220px 1fr;
  max-width: 1200px;
  margin: 0 auto;
  padding: 24px;
  gap: 28px;
}
nav.toc {
  position: sticky;
  top: 16px;
  align-self: start;
  padding: 14px;
  background: var(--soft);
  border: 1px solid var(--border);
  border-radius: 10px;
  max-height: calc(100vh - 32px);
  overflow-y: auto;
}
nav.toc h3 { margin: 0 0 8px; font-size: 12px; text-transform: uppercase;
             letter-spacing: 0.05em; color: var(--muted); }
nav.toc ul { list-style: none; padding: 0; margin: 0; }
nav.toc li { margin: 6px 0; }
nav.toc a {
  display: block;
  text-decoration: none;
  color: var(--fg);
  font-size: 13px;
  padding: 4px 8px;
  border-radius: 6px;
  transition: background 0.12s;
}
nav.toc a:hover { background: white; color: var(--accent); }
nav.toc a.sub { padding-left: 22px; font-size: 12px; color: var(--muted); }

main { min-width: 0; }
section.site {
  margin-bottom: 36px;
  padding: 0;
}
section.site h2 {
  margin: 0 0 14px;
  font-size: 18px;
  padding-bottom: 8px;
  border-bottom: 2px solid var(--accent);
  font-weight: 600;
}
article.entry {
  margin: 0 0 24px;
  padding: 18px 20px;
  background: white;
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: 0 1px 2px rgba(20, 30, 50, 0.04);
  animation: fadeUp 0.45s ease-out both;
}
@keyframes fadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0); }
}
article.entry h3 {
  margin: 0 0 4px;
  font-size: 15px;
  font-weight: 600;
}
article.entry .when {
  color: var(--muted);
  font-size: 11px;
  margin-bottom: 12px;
}
article.entry img.plot {
  display: block;
  max-width: 100%;
  margin: 12px auto;
  border-radius: 6px;
}
article.entry .interp {
  background: var(--soft);
  padding: 10px 12px;
  border-left: 3px solid var(--accent);
  border-radius: 4px;
  margin: 10px 0;
  font-size: 13px;
}
article.entry details > summary {
  cursor: pointer;
  color: var(--muted);
  font-size: 12px;
  margin: 6px 0;
}
article.entry pre.json {
  margin: 8px 0 0;
  padding: 10px 12px;
  background: #0f1320;
  color: #d4d8e1;
  border-radius: 6px;
  font-size: 11.5px;
  overflow-x: auto;
  max-height: 280px;
}
table.dt {
  width: 100%;
  border-collapse: collapse;
  margin: 8px 0;
  font-size: 12.5px;
}
table.dt caption { caption-side: top; text-align: left;
                    font-style: italic; color: var(--muted); margin-bottom: 6px; }
table.dt th, table.dt td {
  border: 1px solid var(--border);
  padding: 4px 8px;
  text-align: right;
}
table.dt th { background: var(--soft); font-weight: 600; }
table.dt td:first-child, table.dt th:first-child { text-align: left; }
footer.foot {
  text-align: center;
  color: var(--muted);
  font-size: 11px;
  padding: 24px 0 40px;
}
"""


def _slug(s: str) -> str:
    out = []
    for ch in s.lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in (" ", "-", "_", "."):
            out.append("-")
    return "".join(out).strip("-") or "site"


def _embed_png(b: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(b).decode("ascii")


def _table_html(table: dict | None) -> str:
    if not table:
        return ""
    # import locally to avoid a hard plotting dependency at report-import time
    from plotting import render_table_html
    return render_table_html(table.get("columns", []),
                              table.get("rows", []),
                              caption=table.get("caption", ""))


def render_html(output_path: str | Path | None = None) -> dict:
    """Render the current buffer to a standalone HTML file.

    Returns ``{"output_path": ..., "n_entries": ..., "sites": [...]}``.
    """
    p = get_prefs()
    entries = report.snapshot()
    if not entries:
        return {"output_path": None, "n_entries": 0, "sites": [],
                "note": "No entries in the session report. Call any compute tool first."}

    out_dir = Path(output_path).parent if output_path else p.ensure_output_dir()
    out_path = (Path(output_path) if output_path
                else out_dir / f"report_{p.session_id}.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Group by site
    by_site: dict[str, list[ReportEntry]] = {}
    site_order: list[str] = []
    for e in entries:
        if e.site not in by_site:
            by_site[e.site] = []
            site_order.append(e.site)
        by_site[e.site].append(e)

    # TOC + body
    toc_parts: list[str] = []
    body_parts: list[str] = []
    for site in site_order:
        site_id = _slug(site)
        toc_parts.append(f'<li><a href="#{site_id}"><b>{site}</b></a></li>')
        body = [f'<section class="site" id="{site_id}"><h2>{site}</h2>']
        for i, e in enumerate(by_site[site]):
            entry_id = f"{site_id}-{i+1}-{_slug(e.kind)}"
            toc_parts.append(
                f'<li><a class="sub" href="#{entry_id}">'
                f'{e.kind}: {e.title}</a></li>'
            )
            when = time.strftime("%H:%M:%S", time.localtime(e.timestamp))
            img_html = (f'<img class="plot" src="{_embed_png(e.plot_png)}" '
                        f'alt="{e.title}" />' if e.plot_png else "")
            interp_html = (f'<div class="interp">{e.interpretation}</div>'
                            if e.interpretation else "")
            tbl_html = _table_html(e.table)
            summary_json = json.dumps(e.summary, indent=2, default=str)
            body.append(
                f'<article class="entry" id="{entry_id}">'
                f'  <h3>{e.title}</h3>'
                f'  <div class="when">{e.kind}  ·  {when}</div>'
                f'  {img_html}'
                f'  {interp_html}'
                f'  {tbl_html}'
                f'  <details><summary>Raw JSON output</summary>'
                f'  <pre class="json">{summary_json}</pre></details>'
                f'</article>'
            )
        body.append('</section>')
        body_parts.append("\n".join(body))

    prefs_snapshot = json.dumps(p.as_dict(), indent=2, default=str)
    meta = (
        f"<p>Session: <code>{p.session_id}</code>  ·  "
        f"Sites: {len(site_order)}  ·  Entries: {len(entries)}  ·  "
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>"
    )

    html = textwrap.dedent(f"""\
        <!DOCTYPE html>
        <html lang="en"><head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>ESHM20 MCP — Session {p.session_id}</title>
        <style>{_CSS}</style>
        </head><body>
        <header class="hero">
          <h1>ESHM20 Seismic Hazard &amp; Risk — Session Report</h1>
          {meta}
        </header>
        <div class="layout">
          <nav class="toc"><h3>Contents</h3><ul>{''.join(toc_parts)}</ul></nav>
          <main>
            {''.join(body_parts)}
            <details style="margin:24px 0;">
              <summary style="cursor:pointer;color:var(--muted);">
                Session preferences snapshot
              </summary>
              <pre class="json">{prefs_snapshot}</pre>
            </details>
          </main>
        </div>
        <footer class="foot">
          ESHM20 (Danciu et al. 2021) · ESRM20 (Crowley et al. 2021) ·
          OpenQuake hazardlib · MCP Server
        </footer>
        </body></html>
    """)

    out_path.write_text(html, encoding="utf-8")
    logger.info("HTML report written: %s (%d entries, %d sites)",
                out_path, len(entries), len(site_order))
    return {
        "output_path": str(out_path),
        "n_entries"  : len(entries),
        "sites"      : site_order,
    }


__all__ = [
    "report", "SessionReport", "ReportEntry",
    "add_entry", "clear", "status", "render_html",
]
