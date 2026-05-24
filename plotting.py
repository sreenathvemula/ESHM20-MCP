"""
plotting.py — matplotlib renderers for ESHM20 MCP tool outputs.

Every function returns ``bytes`` (PNG, base64-ready) plus an optional
``meta`` dict (e.g. table rows for the HTML report). Each reads the
current :mod:`session_prefs` for colour mode, palette, axis scale, and
output directory.

Plot functions
--------------
plot_spectrum   — log-log SA(T) (and SD if present) at bedrock + surface
plot_uhs        — uniform hazard spectrum (single line / bedrock vs surface)
plot_hazard_curve — annual rate of exceedance vs IML
plot_fragility  — P(DS≥ds | IML) for 4 damage states
plot_damage     — bar chart of damage-state probabilities
plot_cms        — CMS + UHS overlay with ±σ band
render_table_html — table-of-values block for the HTML report

Palette / colour-mode handling
------------------------------
``palette_for(prefs)`` returns a list of HEX colours suitable for line
plots. The mapping is:

    color_mode='default'       → palette as set (default 'wong')
    color_mode='cvd_safe'      → forced 'wong' (Nature Methods 2011)
    color_mode='deuteranopia'  → 'wong'
    color_mode='protanopia'    → 'ibm'
    color_mode='tritanopia'    → 'cividis' (also CVD-safer than viridis)
    color_mode='monochrome'    → all-black + dashed/dotted line styles

The monochrome path also injects a line-style cycle so multiple lines
are distinguishable without colour.
"""
from __future__ import annotations

import io
import logging
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from session_prefs import get_prefs

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Colour-blind safe palettes
# ---------------------------------------------------------------------
WONG = [
    "#000000",  # black
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
]
IBM = [
    "#648FFF",  # blue
    "#785EF0",  # indigo
    "#DC267F",  # magenta
    "#FE6100",  # orange
    "#FFB000",  # yellow
]
TAB10 = list(plt.get_cmap("tab10").colors)
TAB10 = [matplotlib.colors.to_hex(c) for c in TAB10]


def _sample_cmap(name: str, n: int) -> list[str]:
    cmap = plt.get_cmap(name)
    return [matplotlib.colors.to_hex(cmap(i / max(n - 1, 1))) for i in range(n)]


def palette_for(prefs=None, n: int = 8) -> list[str]:
    """Return a list of HEX colours obeying the current colour mode."""
    p = prefs or get_prefs()
    mode = p.color_mode
    pal  = p.palette
    if mode == "monochrome":
        return ["#000000"] * n
    if mode == "tritanopia":
        return _sample_cmap("cividis", n)
    if mode in ("cvd_safe", "deuteranopia"):
        pal = "wong"
    if mode == "protanopia":
        pal = "ibm"
    if pal == "wong":
        return WONG[:n] if n <= len(WONG) else WONG + _sample_cmap("viridis", n - len(WONG))
    if pal == "ibm":
        return IBM[:n] if n <= len(IBM) else IBM + _sample_cmap("viridis", n - len(IBM))
    if pal == "viridis":
        return _sample_cmap("viridis", n)
    if pal == "cividis":
        return _sample_cmap("cividis", n)
    return TAB10[:n] if n <= len(TAB10) else TAB10 + _sample_cmap("viridis", n - len(TAB10))


def linestyles_for(prefs=None, n: int = 8) -> list[str]:
    """Return line-style cycle. Monochrome mode rotates dashes; otherwise solid."""
    p = prefs or get_prefs()
    if p.color_mode == "monochrome":
        base = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1)), (0, (1, 1))]
        out = []
        while len(out) < n:
            out.extend(base)
        return out[:n]
    return ["-"] * n


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _setup_axes(ax, prefs, *, xlog=True, ylog=True,
                 xlabel="", ylabel="", title=""):
    """Apply axis scales per prefs, with light grid + clean labels."""
    scale = prefs.plot_scale
    if scale == "log-log":
        if xlog: ax.set_xscale("log")
        if ylog: ax.set_yscale("log")
    elif scale == "lin-log":
        if ylog: ax.set_yscale("log")
    # 'lin-lin' → leave both linear
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.4)
    ax.tick_params(axis="both", which="major", labelsize=9)


def _save_or_buffer(fig, *, filename: str | None,
                     prefs=None) -> tuple[bytes, str | None]:
    """Always return PNG bytes; optionally also save to disk per prefs."""
    p = prefs or get_prefs()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight",
                facecolor="white")
    png_bytes = buf.getvalue()
    saved_path = None
    if p.save_to_disk and filename:
        out_dir = p.ensure_output_dir()
        saved_path = str(Path(out_dir) / filename)
        with open(saved_path, "wb") as fh:
            fh.write(png_bytes)
        logger.info("plot saved: %s", saved_path)
    plt.close(fig)
    return png_bytes, saved_path


# ---------------------------------------------------------------------
# Spectra (UHS / response spectrum)
# ---------------------------------------------------------------------
def plot_spectrum(periods: Sequence[float],
                  sa_bedrock_g: Sequence[float],
                  sa_surface_g: Sequence[float] | None = None,
                  *,
                  city: str = "site",
                  return_period: int | float = 475,
                  vs30_bedrock: float = 800.0,
                  vs30_surface: float | None = None,
                  title_suffix: str = "",
                  filename: str | None = None,
                  prefs=None) -> tuple[bytes, dict]:
    """Plot SA(T) — bedrock + (optional) surface — in log-log by default.

    The CSV-friendly numerical table is returned in ``meta['table']`` for
    the HTML report to render alongside the figure.
    """
    p = prefs or get_prefs()
    cols = palette_for(p, n=4)
    lss  = linestyles_for(p, n=4)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    Ts = np.asarray(list(periods), dtype=float)
    sa_b = np.asarray(list(sa_bedrock_g), dtype=float)
    # avoid log(0) at T = 0 (PGA) — shift to a small period for the log axis
    Ts_plot = np.where(Ts < 1e-3, 0.01, Ts)
    ax.plot(Ts_plot, sa_b, color=cols[0], linestyle=lss[0],
            marker="o", markersize=4, linewidth=1.6,
            label=f"bedrock Vs30={vs30_bedrock:.0f} m/s")
    if sa_surface_g is not None:
        sa_s = np.asarray(list(sa_surface_g), dtype=float)
        ax.plot(Ts_plot, sa_s, color=cols[1], linestyle=lss[1],
                marker="s", markersize=4, linewidth=1.6,
                label=f"surface Vs30={vs30_surface:.0f} m/s"
                if vs30_surface else "surface")

    title = f"Response Spectrum — {city}, Tr={int(return_period)} yr"
    if title_suffix:
        title += f" ({title_suffix})"
    _setup_axes(ax, p, xlog=True, ylog=True,
                xlabel="Period T  [s]",
                ylabel="Spectral acceleration SA  [g]",
                title=title)
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()

    table = {
        "columns": ["T [s]", "SA bedrock [g]"]
                   + (["SA surface [g]"] if sa_surface_g is not None else []),
        "rows": [],
    }
    for i, T in enumerate(Ts):
        row = [round(float(T), 4), round(float(sa_b[i]), 5)]
        if sa_surface_g is not None:
            row.append(round(float(sa_surface_g[i]), 5))
        table["rows"].append(row)

    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "table": table, "kind": "spectrum"}


def plot_uhs(periods: Sequence[float],
             sa_uhs_g: Sequence[float],
             *,
             city: str = "site",
             return_period: int | float = 475,
             vs30: float = 800.0,
             filename: str | None = None,
             prefs=None) -> tuple[bytes, dict]:
    """Single-curve UHS — same x-axis convention as plot_spectrum."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=2)
    lss  = linestyles_for(p, n=2)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    Ts = np.asarray(list(periods), dtype=float)
    Ts_plot = np.where(Ts < 1e-3, 0.01, Ts)
    sa = np.asarray(list(sa_uhs_g), dtype=float)
    ax.plot(Ts_plot, sa, color=cols[0], linestyle=lss[0],
            marker="o", markersize=4, linewidth=1.6,
            label=f"UHS Vs30={vs30:.0f} m/s")
    _setup_axes(ax, p, xlabel="Period T [s]", ylabel="SA [g]",
                title=f"Uniform Hazard Spectrum — {city}, Tr={int(return_period)} yr")
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "uhs"}


def plot_cms(periods: Sequence[float],
             cms_sa_g: Sequence[float],
             cms_sigma: Sequence[float],
             uhs_sa_g: Sequence[float] | None = None,
             *,
             T_star: float = 1.0,
             city: str = "site",
             return_period: int | float = 475,
             filename: str | None = None,
             prefs=None) -> tuple[bytes, dict]:
    """CMS with ±σ envelope, optional UHS overlay for comparison."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=3)
    lss  = linestyles_for(p, n=3)

    Ts = np.asarray(list(periods), dtype=float)
    Ts_plot = np.where(Ts < 1e-3, 0.01, Ts)
    cms = np.asarray(list(cms_sa_g), dtype=float)
    sig = np.asarray(list(cms_sigma), dtype=float)
    band_lo = cms * np.exp(-sig)
    band_hi = cms * np.exp(+sig)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.fill_between(Ts_plot, band_lo, band_hi, color=cols[0], alpha=0.15,
                    label="CMS ± 1σ (ln)")
    ax.plot(Ts_plot, cms, color=cols[0], linestyle=lss[0],
            marker="o", markersize=4, linewidth=1.7, label=f"CMS (T*={T_star}s)")
    if uhs_sa_g is not None:
        uhs = np.asarray(list(uhs_sa_g), dtype=float)
        ax.plot(Ts_plot, uhs, color=cols[1], linestyle=lss[1],
                marker="s", markersize=4, linewidth=1.4, label="UHS")
    ax.axvline(max(T_star, 0.01), color="0.4", linestyle=":", linewidth=1.0)
    _setup_axes(ax, p, xlabel="Period T [s]", ylabel="SA [g]",
                title=f"Conditional Mean Spectrum — {city}, Tr={int(return_period)} yr")
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "cms"}


# ---------------------------------------------------------------------
# Hazard curve
# ---------------------------------------------------------------------
def plot_hazard_curve(iml: Sequence[float],
                      rates: Sequence[float],
                      *,
                      im_label: str = "PGA [g]",
                      city: str = "site",
                      return_period: int | float = 475,
                      iml_at_rp: float | None = None,
                      filename: str | None = None,
                      prefs=None) -> tuple[bytes, dict]:
    """Annual rate of exceedance vs IML, with optional marker at the
    target return period."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=2)
    lss  = linestyles_for(p, n=2)

    iml_arr = np.asarray(list(iml), dtype=float)
    rate_arr = np.asarray(list(rates), dtype=float)
    pos = (iml_arr > 0) & (rate_arr > 0)

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    ax.plot(iml_arr[pos], rate_arr[pos], color=cols[0], linestyle=lss[0],
            linewidth=1.7, label=f"{city}")
    if iml_at_rp is not None and iml_at_rp > 0:
        rate_target = 1.0 / float(return_period)
        ax.axhline(rate_target, color="0.5", linestyle=":", linewidth=1.0)
        ax.plot([iml_at_rp], [rate_target],
                marker="o", color=cols[1], markersize=7,
                label=f"Tr={int(return_period)} yr  →  {iml_at_rp:.3g}")
    _setup_axes(ax, p, xlabel=im_label,
                ylabel="Annual rate of exceedance  λ",
                title=f"Hazard Curve — {city}")
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "hazard_curve"}


# ---------------------------------------------------------------------
# Fragility
# ---------------------------------------------------------------------
def plot_fragility(imls: Sequence[float],
                   p_exceed: Mapping[str, Sequence[float]],
                   *,
                   im_label: str = "IML [g]",
                   building: str = "building",
                   filename: str | None = None,
                   prefs=None) -> tuple[bytes, dict]:
    """4-line fragility plot (slight / moderate / extensive / complete)."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=4)
    lss  = linestyles_for(p, n=4)

    iml_arr = np.asarray(list(imls), dtype=float)
    pos = iml_arr > 0

    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    order = ("slight", "moderate", "extensive", "complete")
    for i, key in enumerate(order):
        if key not in p_exceed:
            continue
        y = np.asarray(list(p_exceed[key]), dtype=float)
        ax.plot(iml_arr[pos], y[pos], color=cols[i], linestyle=lss[i],
                linewidth=1.7, label=f"DS≥{key}")
    # Force log-x for fragility readability regardless of pref (capacity at
    # the low end matters)
    saved_scale = p.plot_scale
    p_scale_eff = "lin-log" if saved_scale == "lin-lin" else saved_scale
    if "log" in p_scale_eff:
        ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(im_label)
    ax.set_ylabel("P(DS ≥ ds | IML)")
    ax.set_title(f"Fragility — {building}", fontsize=11)
    ax.grid(True, which="both", linewidth=0.4, alpha=0.4)
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "fragility"}


# ---------------------------------------------------------------------
# Damage states (bar)
# ---------------------------------------------------------------------
def plot_damage(probs: Mapping[str, float],
                *,
                building: str = "building",
                city: str = "",
                filename: str | None = None,
                prefs=None) -> tuple[bytes, dict]:
    """Vertical bar chart of damage-state probabilities."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=5)

    order = ("no_damage", "slight", "moderate", "extensive", "complete")
    labels, vals = [], []
    for k in order:
        if k in probs:
            labels.append(k.replace("_", " "))
            vals.append(float(probs[k]))
    if not vals:
        labels = list(probs)
        vals = [float(v) for v in probs.values()]

    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.bar(labels, vals, color=cols[:len(vals)])
    ax.set_ylim(0, max(vals) * 1.15 if vals else 1)
    ax.set_ylabel("Probability")
    ttl = f"Damage-State Probabilities — {building}"
    if city:
        ttl += f" @ {city}"
    ax.set_title(ttl, fontsize=11)
    for i, v in enumerate(vals):
        ax.text(i, v + (max(vals) * 0.02 if vals else 0.01),
                f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "damage"}


# ---------------------------------------------------------------------
# Generic labelled bar chart (used by AAL-by-Tr, retrofit, exposure)
# ---------------------------------------------------------------------
def plot_bar(labels: Sequence[str],
             values: Sequence[float],
             *,
             title: str = "",
             y_label: str = "",
             value_fmt: str = "{:.4g}",
             y_log: bool = False,
             group_colors: Sequence[int] | None = None,
             filename: str | None = None,
             prefs=None) -> tuple[bytes, dict]:
    """Generic value-labelled vertical bar chart.

    ``group_colors`` is an optional same-length list of integer indices
    into the palette — useful for highlighting (e.g. baseline=0,
    retrofitted=2 in a comparison bar).
    """
    p = prefs or get_prefs()
    cols = palette_for(p, n=max(len(values), 4))
    if group_colors is not None:
        bar_colors = [cols[g % len(cols)] for g in group_colors]
    else:
        bar_colors = cols[:len(values)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    xs = list(range(len(values)))
    vals = [float(v) for v in values]
    ax.bar(xs, vals, color=bar_colors)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=15, ha="right" if max(len(s) for s in labels) > 6 else "center")
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title, fontsize=11)
    if y_log:
        # avoid log(0) — clip the lower bound at half the smallest positive value
        pos = [v for v in vals if v > 0]
        if pos:
            ax.set_yscale("log")
            ax.set_ylim(min(pos) * 0.5, max(vals) * 1.4)
    else:
        ax.set_ylim(0, (max(vals) * 1.15) if vals and max(vals) > 0 else 1.0)
    ax.grid(True, axis="y", linewidth=0.4, alpha=0.4)
    for x, v in zip(xs, vals):
        ax.text(x, v + (max(vals) * 0.02 if max(vals) > 0 else 0.01),
                value_fmt.format(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "bar"}


# ---------------------------------------------------------------------
# Scenario spectrum (median + ±σ envelope, no UHS)
# ---------------------------------------------------------------------
def plot_scenario_spectrum(periods: Sequence[float],
                           sa_median: Sequence[float],
                           sa_p1sigma: Sequence[float] | None = None,
                           sa_m1sigma: Sequence[float] | None = None,
                           *,
                           magnitude: float,
                           distance_km: float,
                           vs30: float,
                           city: str = "scenario",
                           filename: str | None = None,
                           prefs=None) -> tuple[bytes, dict]:
    """Scenario GMPE spectrum: median, +1σ, -1σ on a log-log axis."""
    p = prefs or get_prefs()
    cols = palette_for(p, n=3)
    lss = linestyles_for(p, n=3)
    Ts = np.asarray(list(periods), dtype=float)
    Ts_plot = np.where(Ts < 1e-3, 0.01, Ts)
    med = np.asarray(list(sa_median), dtype=float)

    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    if sa_p1sigma is not None and sa_m1sigma is not None:
        lo = np.asarray(list(sa_m1sigma), dtype=float)
        hi = np.asarray(list(sa_p1sigma), dtype=float)
        ax.fill_between(Ts_plot, lo, hi, color=cols[0], alpha=0.15,
                        label="±1σ")
    ax.plot(Ts_plot, med, color=cols[0], linestyle=lss[0],
            marker="o", markersize=4, linewidth=1.7,
            label="median")
    if sa_p1sigma is not None:
        ax.plot(Ts_plot, sa_p1sigma, color=cols[1], linestyle=lss[1],
                linewidth=1.0, label="+1σ")
    if sa_m1sigma is not None:
        ax.plot(Ts_plot, sa_m1sigma, color=cols[2], linestyle=lss[2],
                linewidth=1.0, label="−1σ")
    _setup_axes(ax, p, xlabel="Period T [s]", ylabel="SA [g]",
                title=f"Scenario spectrum — M{magnitude}, R={distance_km:.0f} km, Vs30={vs30:.0f} m/s")
    ax.legend(loc="best", fontsize=9, frameon=False)
    fig.tight_layout()
    png, path = _save_or_buffer(fig, filename=filename, prefs=p)
    return png, {"saved_path": path, "kind": "scenario_spectrum"}


# ---------------------------------------------------------------------
# HTML table
# ---------------------------------------------------------------------
def render_table_html(columns: Sequence[str],
                       rows: Sequence[Sequence],
                       *,
                       caption: str = "") -> str:
    """Compact HTML table string. Used by report.py."""
    def _fmt(v):
        if isinstance(v, float):
            if abs(v) < 1e-3 and v != 0:
                return f"{v:.3e}"
            return f"{v:.4g}"
        return str(v)
    th = "".join(f"<th>{c}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{_fmt(c)}</td>" for c in r) + "</tr>"
        for r in rows
    )
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (
        f'<table class="dt">{cap}<thead><tr>{th}</tr></thead>'
        f'<tbody>{body}</tbody></table>'
    )


__all__ = [
    "WONG", "IBM", "TAB10",
    "palette_for", "linestyles_for",
    "plot_spectrum", "plot_uhs", "plot_cms",
    "plot_hazard_curve",
    "plot_fragility", "plot_damage",
    "plot_bar", "plot_scenario_spectrum",
    "render_table_html",
]
