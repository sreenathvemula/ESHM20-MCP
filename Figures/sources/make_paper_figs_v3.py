"""make_paper_figs_v3.py — publication figures for the restructured manuscript.

Main-text figures
  fig1_architecture.png        layered server architecture, plain language
  fig2_user_journeys.png       two end-to-end user journeys with actual values
  fig3_tool_catalogue.png      24-tool catalogue; bold = new vs ESHM20/ESRM20
  fig4_hazard_curves.png       PGA hazard curves vs EFEHR full-tree reference
  fig5_uhs.png                 UHS at bedrock (vs EFEHR) and at the surface
  fig6_customgmm_curves.png    custom-GMM hazard curves (SBR + Manea)
  fig7_disagg_cms.png          2x2 disaggregation panels + CMS overlay
  fig8_aal_map.png             regional structural AAL maps (SE Europe),
                               1x2: (a) mid-rise RC, (b) low-rise URM masonry

Data inputs (all relative to the project root):
  Validation/paper_rev/curves_default.json
  Validation/paper_rev/efehr_curves.json
  Validation/paper_rev/curves_custom_sbr.json
  Validation/paper_rev/curves_custom_manea.json
  Validation/paper_rev/aal_region_{0,1,2}.json
  Validation/paper_rev/aal_region_masonry_unreinf.json
  Validation/psa_share_475_2475.json
  Validation/eshm20_10cities.json
  Validation/eshm20_10cities_extras_paper.json

Run:
  conda run -p C:/anaconda3/envs/opensees python Figures/sources/make_paper_figs_v3.py
"""
import io
import json
import math
import os
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from matplotlib.patches import (Arc, Circle, Ellipse, FancyArrowPatch,
                                 FancyBboxPatch, Polygon, Rectangle)

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE.parent
ROOT = FIG_DIR.parent
VAL = ROOT / "Validation"
REV = VAL / "paper_rev"
DPI = 600

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.45,
    "savefig.dpi": DPI,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Wong (2011) colour-blind-safe palette — same palette the server ships.
WONG = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
        "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
        "vermillion": "#D55E00", "purple": "#CC79A7"}

CITY_COLOR = {
    "Istanbul": WONG["vermillion"], "Athens": WONG["blue"],
    "Izmir": WONG["blue"],
    "Vienna": WONG["green"], "Bucharest": WONG["purple"],
    "Oslo": WONG["sky"], "Chisinau": WONG["orange"],
    "Reykjavik": WONG["black"],
}

# Diagram colours (architecture / catalogue figures)
C = {
    "bg": "#FFFFFF", "border": "#C9C5BD", "text": "#28251D", "muted": "#6E6C66",
    "agent": "#DDEBF7", "agent_e": "#1F5C8B",
    "l1": "#E7F3F4", "l1e": "#20808D",
    "l2": "#F4EEDC", "l2e": "#8B6914",
    "l3": "#E8F0EA", "l3e": "#437A22",
    "l4": "#F7E9E4", "l4e": "#A84B2F",
    "l5": "#EDE8F4", "l5e": "#6A3DA8",
}


def _save(fig, name):
    out = FIG_DIR / name
    fig.savefig(out, dpi=DPI)
    fig.savefig(out.with_suffix(".pdf"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {out}")
    return out


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rbox(ax, x, y, w, h, fc, ec, lw=1.4, zorder=3, rounding=0.018):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder))


def arrow(ax, p1, p2, color, lw=1.6, ms=13, style="arc3,rad=0.0", ls="-"):
    ax.add_patch(FancyArrowPatch(
        p1, p2, arrowstyle="-|>", mutation_scale=ms, connectionstyle=style,
        color=color, linewidth=lw, linestyle=ls, shrinkA=2, shrinkB=2,
        zorder=6))


# =====================================================================
# Vector icon library
# ---------------------------------------------------------------------
# Clean line-art glyphs in rounded "squircle" badges, one per layer /
# tool group, so each function is identifiable at a glance. Each icon is
# drawn into its own equal-aspect inset axes; the glyph therefore stays
# perfectly square regardless of the parent axes' aspect ratio, and the
# badge size is specified in inches for consistent scaling across figures.
# All shapes are matplotlib primitives → crisp vector PDF at any DPI.
# =====================================================================
def _badge(iax, fc, ec, lw=2.0):
    iax.add_patch(FancyBboxPatch(
        (-0.86, -0.99), 1.84, 1.84,
        boxstyle="round,pad=0,rounding_size=0.46",
        linewidth=0, facecolor="#0000001A", zorder=0))          # soft shadow
    iax.add_patch(FancyBboxPatch(
        (-0.92, -0.92), 1.84, 1.84,
        boxstyle="round,pad=0,rounding_size=0.46",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=1))


def _stroke(iax, xs, ys, ec, lw=2.0, z=5, **kw):
    iax.plot(xs, ys, color=ec, lw=lw, solid_capstyle="round",
             solid_joinstyle="round", zorder=z, **kw)


def _gear(iax, cx, cy, r, ec, fc="white", n=8, lw=1.6):
    ang = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    pts = [(cx + (r * 1.30 if i % 2 == 0 else r) * np.cos(a),
            cy + (r * 1.30 if i % 2 == 0 else r) * np.sin(a))
           for i, a in enumerate(ang)]
    iax.add_patch(Polygon(pts, closed=True, edgecolor=ec, facecolor=fc,
                          linewidth=lw, joinstyle="round", zorder=5))
    iax.add_patch(Circle((cx, cy), r * 0.46, edgecolor=ec, facecolor="white",
                         linewidth=lw, zorder=6))
    iax.add_patch(Circle((cx, cy), r * 0.17, facecolor=ec, edgecolor="none",
                         zorder=7))


# ---- Figure 1 layer glyphs ------------------------------------------
def _icon_agent(iax, fc, ec):          # L0 — the AI assistant / agent
    iax.add_patch(FancyBboxPatch((-0.46, -0.40), 0.92, 0.78,
                  boxstyle="round,pad=0,rounding_size=0.16",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    _stroke(iax, [0, 0], [0.38, 0.60], ec, 2.0)                 # antenna
    iax.add_patch(Circle((0, 0.66), 0.085, color=ec, zorder=6))
    iax.add_patch(Circle((-0.18, 0.06), 0.105, color=ec, zorder=6))  # eyes
    iax.add_patch(Circle((0.18, 0.06), 0.105, color=ec, zorder=6))
    _stroke(iax, [-0.16, 0.16], [-0.21, -0.21], ec, 2.2)        # mouth
    _stroke(iax, [-0.46, -0.57], [0.02, 0.02], ec, 2.0)         # ears
    _stroke(iax, [0.46, 0.57], [0.02, 0.02], ec, 2.0)


def _icon_shield(iax, fc, ec):         # L1 — request checking / validation
    v = [(-0.42, 0.52), (0.42, 0.52), (0.42, -0.04),
         (0, -0.58), (-0.42, -0.04)]
    iax.add_patch(Polygon(v, closed=True, edgecolor=ec, facecolor="white",
                          linewidth=2.2, joinstyle="round", zorder=4))
    _stroke(iax, [-0.20, -0.02, 0.27], [0.05, -0.18, 0.27], ec, 2.8, z=6)


def _icon_translate(iax, fc, ec):      # L2 — words → model inputs
    iax.add_patch(FancyBboxPatch((-0.62, 0.04), 0.44, 0.48,
                  boxstyle="round,pad=0,rounding_size=0.10",
                  linewidth=2.0, edgecolor=ec, facecolor="white", zorder=4))
    _stroke(iax, [-0.52, -0.28], [0.38, 0.38], ec, 1.8)
    _stroke(iax, [-0.52, -0.34], [0.22, 0.22], ec, 1.8)
    _gear(iax, 0.34, 0.28, 0.22, ec, fc, n=7, lw=1.5)
    iax.add_patch(FancyArrowPatch((-0.44, -0.40), (0.42, -0.40),
                  arrowstyle="<|-|>", mutation_scale=9, color=ec, lw=1.9,
                  shrinkA=0, shrinkB=0, zorder=6))


def _icon_kernel(iax, fc, ec):         # L3 — hazard kernel (chip + wave)
    iax.add_patch(FancyBboxPatch((-0.42, -0.42), 0.84, 0.84,
                  boxstyle="round,pad=0,rounding_size=0.10",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    for t in (-0.22, 0.0, 0.22):
        _stroke(iax, [t, t], [0.42, 0.56], ec, 1.7)
        _stroke(iax, [t, t], [-0.42, -0.56], ec, 1.7)
        _stroke(iax, [0.42, 0.56], [t, t], ec, 1.7)
        _stroke(iax, [-0.42, -0.56], [t, t], ec, 1.7)
    _stroke(iax, [-0.30, -0.16, -0.06, 0.02, 0.10, 0.20, 0.30],
            [0.0, 0.05, 0.27, -0.30, 0.17, 0.0, 0.0], ec, 2.3, z=6)


def _icon_memory(iax, fc, ec):         # L4 — three-level cache (DB stack)
    rx, ry, top, bot = 0.42, 0.15, 0.44, -0.46
    _stroke(iax, [-rx, -rx], [bot, top], ec, 2.0)
    _stroke(iax, [rx, rx], [bot, top], ec, 2.0)
    for yy in (bot, top - 0.60, top - 0.30):
        iax.add_patch(Arc((0, yy), 2 * rx, 2 * ry, theta1=180, theta2=360,
                          edgecolor=ec, linewidth=2.0, zorder=6))
    iax.add_patch(Ellipse((0, top), 2 * rx, 2 * ry, facecolor=fc,
                          edgecolor=ec, linewidth=2.0, zorder=6))


def _icon_compute(iax, fc, ec):        # L5 — validated computation
    _gear(iax, -0.10, -0.04, 0.40, ec, fc, n=9, lw=1.8)
    _gear(iax, 0.34, -0.42, 0.20, ec, "white", n=7, lw=1.5)
    iax.add_patch(Circle((0.42, 0.42), 0.27, facecolor=ec,
                         edgecolor="white", linewidth=1.6, zorder=8))
    _stroke(iax, [0.29, 0.39, 0.56], [0.42, 0.31, 0.56], "white", 2.6, z=9)


# ---- Figure 3 tool-group glyphs -------------------------------------
def _icon_compass(iax, fc, ec):        # Setup & discovery
    iax.add_patch(Circle((0, 0), 0.56, facecolor="white", edgecolor=ec,
                         linewidth=2.2, zorder=4))
    iax.add_patch(Polygon([(0, 0), (0.16, -0.04), (0.40, 0.40), (-0.04, 0.16)],
                          closed=True, facecolor=ec, edgecolor=ec,
                          joinstyle="round", zorder=6))
    iax.add_patch(Polygon([(0, 0), (-0.16, 0.04), (-0.40, -0.40),
                           (0.04, -0.16)], closed=True, facecolor=fc,
                          edgecolor=ec, linewidth=1.4, joinstyle="round",
                          zorder=6))
    iax.add_patch(Circle((0, 0), 0.07, color=ec, zorder=7))
    _stroke(iax, [0, 0], [0.56, 0.70], ec, 2.0)


def _icon_wave(iax, fc, ec):           # Hazard
    _stroke(iax, [-0.62, 0.62], [0.0, 0.0], ec, 1.1, z=3, alpha=0.35)
    _stroke(iax, [-0.60, -0.40, -0.24, -0.12, -0.02, 0.10, 0.24, 0.40, 0.60],
            [0.0, 0.07, -0.10, 0.18, 0.54, -0.46, 0.22, -0.08, 0.0], ec, 2.6)


def _icon_building(iax, fc, ec):       # Risk & exposure
    iax.add_patch(FancyBboxPatch((-0.46, -0.58), 0.92, 1.10,
                  boxstyle="round,pad=0,rounding_size=0.05",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    for wx in (-0.34, -0.10):
        for wy in (0.22, -0.04, -0.30):
            iax.add_patch(Rectangle((wx, wy), 0.15, 0.15, facecolor=fc,
                          edgecolor=ec, linewidth=1.0, zorder=5))
    _stroke(iax, [0.30, 0.14, 0.34, 0.16, 0.30],
            [0.52, 0.22, -0.04, -0.30, -0.58], ec, 2.6, z=6)


def _icon_flow(iax, fc, ec):           # Engineering workflows
    nodes = [(-0.42, 0.34), (0.0, -0.18), (0.42, 0.34)]
    for a, b in ((0, 1), (1, 2)):
        iax.add_patch(FancyArrowPatch(nodes[a], nodes[b], arrowstyle="-|>",
                      mutation_scale=10, color=ec, lw=1.9, shrinkA=9,
                      shrinkB=9, zorder=5))
    for (nx, ny), nf in zip(nodes, ("white", ec, "white")):
        iax.add_patch(Circle((nx, ny), 0.16, facecolor=nf, edgecolor=ec,
                             linewidth=2.0, zorder=6))


def _icon_report(iax, fc, ec):         # Output & reports
    iax.add_patch(FancyBboxPatch((-0.40, -0.56), 0.80, 1.10,
                  boxstyle="round,pad=0,rounding_size=0.05",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    for yy in (0.34, 0.18, 0.02):
        _stroke(iax, [-0.26, 0.26], [yy, yy], ec, 1.8)
    for bx, bh in zip((-0.24, -0.04, 0.16), (0.16, 0.30, 0.22)):
        iax.add_patch(Rectangle((bx, -0.42), 0.12, bh, facecolor=fc,
                      edgecolor=ec, linewidth=1.2, zorder=5))


def _icon_building_mid(iax, fc, ec):   # tall mid-rise block (Fig 8a)
    iax.add_patch(FancyBboxPatch((-0.30, -0.66), 0.60, 1.30,
                  boxstyle="round,pad=0,rounding_size=0.05",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    for wy in (0.40, 0.16, -0.08, -0.32):
        for wx in (-0.18, 0.04):
            iax.add_patch(Rectangle((wx, wy), 0.14, 0.15, facecolor=fc,
                          edgecolor=ec, linewidth=0.9, zorder=5))
    iax.add_patch(Rectangle((-0.09, -0.66), 0.18, 0.20, facecolor=fc,
                  edgecolor=ec, linewidth=0.9, zorder=5))


def _icon_building_low(iax, fc, ec):   # short, wide low-rise block (Fig 8b)
    iax.add_patch(FancyBboxPatch((-0.60, -0.40), 1.20, 0.80,
                  boxstyle="round,pad=0,rounding_size=0.06",
                  linewidth=2.2, edgecolor=ec, facecolor="white", zorder=4))
    for wx in (-0.46, -0.22, 0.10, 0.34):
        iax.add_patch(Rectangle((wx, 0.06), 0.14, 0.16, facecolor=fc,
                      edgecolor=ec, linewidth=0.9, zorder=5))
    iax.add_patch(Rectangle((-0.08, -0.40), 0.18, 0.30, facecolor=fc,
                  edgecolor=ec, linewidth=0.9, zorder=5))


_ICONS = {
    "agent": _icon_agent, "shield": _icon_shield, "translate": _icon_translate,
    "kernel": _icon_kernel, "memory": _icon_memory, "compute": _icon_compute,
    "compass": _icon_compass, "wave": _icon_wave, "building": _icon_building,
    "building_mid": _icon_building_mid, "building_low": _icon_building_low,
    "flow": _icon_flow, "report": _icon_report,
}


def draw_icon(name, ax, x_data, y_data, diam_in, accent, ec, badge_fc="white"):
    """Place icon `name` centred at data-coords (x_data, y_data) on `ax`.

    The badge diameter is fixed in inches so every icon renders at the
    same physical size; the glyph is drawn in an equal-aspect inset so it
    never distorts with the parent axes' aspect ratio.
    """
    fig = ax.figure
    xa, ya = ax.transAxes.inverted().transform(
        ax.transData.transform((x_data, y_data)))
    w_in, h_in = fig.get_size_inches()
    pos = ax.get_position()
    w = diam_in / (w_in * pos.width)
    h = diam_in / (h_in * pos.height)
    iax = ax.inset_axes([xa - w / 2, ya - h / 2, w, h])
    iax.set_xlim(-1, 1); iax.set_ylim(-1, 1)
    iax.set_aspect("equal"); iax.axis("off"); iax.patch.set_alpha(0)
    _badge(iax, badge_fc, ec)
    _ICONS[name](iax, accent, ec)
    return iax


# =====================================================================
# Figure 1 — layered architecture in plain language
# =====================================================================
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(9.4, 7.6))
    ax.set_xlim(0, 1); ax.set_ylim(-0.005, 0.985); ax.axis("off"); ax.grid(False)

    LAYERS = [
        ("User + the AI assistant (the agent)",
         "The user asks in plain language; the agent plans which\n"
         "tools to call and explains the results — it never\n"
         "invents a number itself.",
         C["agent"], C["agent_e"], True, "agent"),
        ("1 · Request checking",
         "Publishes the 24 tools and rejects malformed or\n"
         "out-of-range requests (wrong city name, impossible\n"
         "soil velocity) before anything is computed.",
         C["l1"], C["l1e"], False, "shield"),
        ("2 · Engineering translation",
         "Turns practitioner words into model inputs: “Istanbul”\n"
         "→ coordinates, “site class C” → soil velocity, “masonry\n"
         "house” → building class. Adds plots + report.",
         C["l2"], C["l2e"], False, "translate"),
        ("3 · Hazard kernel",
         "One entry point for every hazard quantity (curve,\n"
         "spectrum, scenario), independent of which engine\n"
         "computes it underneath.",
         C["l3"], C["l3e"], False, "kernel"),
        ("4 · Memory (three-level cache)",
         "Same site asked again? Answer returns in under a\n"
         "second — within the session, from disk across\n"
         "sessions, or interpolated from nearby computed sites.",
         C["l4"], C["l4e"], False, "memory"),
        ("5 · Validated computation",
         "OpenQuake and the published ESHM20 / ESRM20 model\n"
         "files compute every hazard value, damage probability,\n"
         "and loss. The only layer that touches raw data.",
         C["l5"], C["l5e"], False, "compute"),
    ]

    x0, w = 0.10, 0.80
    y, h, gap = 0.768, 0.132, 0.014
    icon_cx = x0 + w - 0.052
    centers = []
    for title, desc, fc, ec, bold, icon in LAYERS:
        rbox(ax, x0, y, w, h, fc, ec, lw=1.8)
        ax.text(x0 + 0.024, y + h - 0.028, title, fontsize=11, weight="bold",
                color=ec, va="center")
        ax.text(x0 + 0.024, y + h - 0.052, desc, fontsize=8.4, color=C["text"],
                va="top", linespacing=1.34)
        # faint divider fencing the text column off from the icon
        ax.plot([icon_cx - 0.066, icon_cx - 0.066], [y + 0.020, y + h - 0.020],
                color=ec, lw=0.8, alpha=0.28, zorder=4)
        draw_icon(icon, ax, icon_cx, y + h * 0.5, 0.62, fc, ec)
        centers.append(y)
        y -= h + gap

    # inter-layer arrows
    for i in range(len(LAYERS) - 1):
        ytop = centers[i]
        ybot = centers[i + 1] + h
        arrow(ax, (0.48, ytop), (0.48, ybot + 0.004), "#9A968E", lw=1.3, ms=10)
        arrow(ax, (0.52, ybot + 0.004), (0.52, ytop), "#9A968E", lw=1.3, ms=10)

    # side annotations
    ax.text(0.065, 0.52, "questions travel down",
            rotation=90, fontsize=9, color=C["muted"], ha="center", va="center",
            style="italic")
    arrow(ax, (0.045, 0.80), (0.045, 0.18), C["muted"], lw=1.2, ms=11)
    ax.text(0.955, 0.52, "validated numbers + provenance travel up",
            rotation=270, fontsize=9, color=C["muted"], ha="center", va="center",
            style="italic")
    arrow(ax, (0.975, 0.18), (0.975, 0.80), C["muted"], lw=1.2, ms=11)

    ax.text(0.50, 0.012,
            "Every layer can be swapped independently: a different protocol, regional model, "
            "or hazard engine changes one layer only.",
            fontsize=9, color=C["muted"], ha="center", style="italic")
    return _save(fig, "fig1_architecture.png")


# =====================================================================
# Figure 2 — two user journeys with actual values (Istanbul)
# =====================================================================
def fig2_user_journeys():
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 8.0))
    for ax in axes:
        ax.set_xlim(0, 1); ax.set_ylim(0.045, 1.0); ax.axis("off"); ax.grid(False)

    def journey(ax, query, steps, result_lines, panel):
        x0, w = 0.045, 0.91
        ax.text(x0, 0.985, panel, fontsize=13, weight="bold", color=C["text"],
                va="top")
        # query box
        qh = 0.105
        y = 0.955 - qh
        rbox(ax, x0, y, w, qh, C["agent"], C["agent_e"], lw=1.8)
        ax.text(x0 + w / 2, y + qh / 2, query, fontsize=11.5, style="italic",
                ha="center", va="center", color=C["text"], linespacing=1.4)
        y_prev = y
        hh = 0.092
        for title, txt, fc, ec in steps:
            gap = 0.030
            y = y_prev - gap - hh
            arrow(ax, (0.5, y_prev), (0.5, y + hh + 0.005), "#9A968E",
                  lw=1.2, ms=9)
            rbox(ax, x0, y, w, hh, fc, ec, lw=1.5)
            ax.text(x0 + 0.018, y + hh - 0.022, title, fontsize=11.5,
                    weight="bold", color=ec, va="center")
            ax.text(x0 + 0.018, y + hh * 0.36, txt, fontsize=10.5,
                    color=C["text"], va="center", linespacing=1.4)
            y_prev = y
        # result box
        rh = 0.135
        y = y_prev - 0.032 - rh
        arrow(ax, (0.5, y_prev), (0.5, y + rh + 0.005), C["agent_e"],
              lw=1.6, ms=11)
        rbox(ax, x0, y, w, rh, "#FFFFFF", C["agent_e"], lw=2.2)
        ax.text(x0 + 0.018, y + rh - 0.025, "Answer returned to the user",
                fontsize=11.5, weight="bold", color=C["agent_e"], va="center")
        ax.text(x0 + 0.018, y + rh * 0.40, result_lines, fontsize=10.5,
                color=C["text"], va="center", linespacing=1.55)

    journey(
        axes[0],
        "“What is the 475-year PGA in Istanbul — on rock\n"
        "and at the actual soil of the city?”",
        [
            ("1 · Request checking",
             "city = Istanbul, return period = 475 yr — both valid ✓",
             C["l1"], C["l1e"]),
            ("2 · Engineering translation",
             "Istanbul → 41.01°N, 28.97°E;  soil from global V$_{S30}$ "
             "map: 342 m s$^{-1}$ (stiff soil)",
             C["l2"], C["l2e"]),
            ("3 · Hazard kernel",
             "hazard curves requested at rock (800 m s$^{-1}$) and at 342 m s$^{-1}$",
             C["l3"], C["l3e"]),
            ("4 · Memory",
             "first visit to this site → compute; any follow-up question: < 1 s",
             C["l4"], C["l4e"]),
            ("5 · Validated computation",
             "OpenQuake + ESHM20 sources: 347 logic-tree branches evaluated",
             C["l5"], C["l5e"]),
        ],
        "PGA(475 yr) = 0.40 g on rock,  0.57 g at the surface (amplification ×1.45)\n"
        "+ hazard-curve plot (inline and on disk) + entry in the session report\n"
        "+ provenance: source branches, GMM labels, V$_{S30}$ source",
        "(a)",
    )
    journey(
        axes[1],
        "“And what is the average annual loss for an unreinforced\n"
        "masonry house in Naples?”",
        [
            ("1 · Request checking",
             "building type and loss type recognised ✓",
             C["l1"], C["l1e"]),
            ("2 · Engineering translation",
             "“unreinforced masonry” → GEM class MUR-CL99-LWAL-DNO-H2;\n"
             "fragility uses SA(0.3 s); replacement cost from ESRM20 exposure",
             C["l2"], C["l2e"]),
            ("3 · Hazard kernel",
             "needs the hazard curve at the soil of the site (157 m s$^{-1}$)",
             C["l3"], C["l3e"]),
            ("4 · Memory",
             "Naples hazard already cached from the panel run → cache hit, < 1 s",
             C["l4"], C["l4e"]),
            ("5 · Validated computation",
             "ESRM20 vulnerability convolved with the hazard curve (Eq. 5)",
             C["l5"], C["l5e"]),
        ],
        "Average annual loss ≈ 0.17 % of the replacement value per year\n"
        "(SA(0.3 s) at the surface = 0.81 g at 475 yr; 3-branch GMM mean)\n"
        "+ damage-state probabilities + loss-by-return-period plot + report entry",
        "(b)",
    )
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01,
                        wspace=0.04)
    return _save(fig, "fig2_user_journeys.png")


# =====================================================================
# Figure 3 — tool catalogue, plain language, bold = new feature
# =====================================================================
def fig3_tool_catalogue():
    # (name, plain-language description, is_new)
    GROUPS = [
        ("Setup & discovery", "compass", C["l1"], C["l1e"], [
            ("get_eshm20_data", "download the ESHM20 model files once", False),
            ("get_city_location", "city name → coordinates", False),
            ("get_building_types", "list the ESRM20 building classes", False),
            ("get_gmpes", "show the active GMM logic tree at a site", False),
            ("help", "what can I ask, and how?", False),
            ("cache_stats / session_store_clear", "inspect or reset the memory", False),
        ]),
        ("Hazard", "wave", C["l5"], C["l5e"], [
            ("compute_hazard", "PGA at bedrock and at the surface", False),
            ("compute_uhs", "uniform hazard spectrum (bedrock + surface)", False),
            ("compute_cms", "conditional mean spectrum at a chosen period", True),
            ("compute_scenario", "deterministic what-if earthquake (M, R)", True),
        ]),
        ("Risk & exposure", "building", C["l2"], C["l2e"], [
            ("get_fragility", "ESRM20 damage-probability curves for a building", False),
            ("get_city_exposure", "ESRM20 building stock around a city", False),
            ("compute_damage", "damage-state probabilities at the site hazard", True),
            ("compute_risk", "average annual loss for one building class", True),
        ]),
        ("Engineering workflows", "flow", C["l3"], C["l3e"], [
            ("compute_surface_spectrum", "site-amplified spectrum + CMS in one call", True),
            ("estimate_loss", "hazard → fragility → loss, one call", True),
            ("evaluate_retrofit", "loss before vs after strengthening", True),
            ("select_records", "matching ESM waveforms for time-history analysis", True),
        ]),
        ("Output & reports", "report", C["l4"], C["l4e"], [
            ("set_preferences / get_preferences", "colour-blind-safe palettes, output folder", False),
            ("generate_report", "one self-contained HTML report of the session", False),
            ("clear_report / show_report_status", "manage the report content", False),
        ]),
    ]

    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    ax.set_xlim(0, 1); ax.set_ylim(0.145, 1.0); ax.axis("off"); ax.grid(False)

    N_COLS = 3
    col_w = 0.318
    col_gap = 0.014
    row_top = [0.985, 0.500]
    positions = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    TILE_H = 0.0580
    TILE_GAP = 0.0105
    HEAD_H = 0.055

    for (grp, icon, fc, ec, tools), (r, c) in zip(GROUPS, positions):
        x0 = 0.012 + c * (col_w + col_gap)
        ytop = row_top[r]
        n = len(tools)
        block_h = HEAD_H + 0.016 + n * (TILE_H + TILE_GAP)
        rbox(ax, x0, ytop - block_h, col_w, block_h, "#FCFBF9", ec, lw=1.6,
             rounding=0.012)
        rbox(ax, x0 + 0.006, ytop - HEAD_H - 0.006, col_w - 0.012, HEAD_H,
             fc, ec, lw=0.0, rounding=0.010)
        y_head = ytop - HEAD_H / 2 - 0.006
        draw_icon(icon, ax, x0 + 0.040, y_head, 0.30, fc, ec)
        ax.text(x0 + col_w / 2 + 0.026, y_head, grp, fontsize=11,
                weight="bold", ha="center", va="center", color=ec)
        y = ytop - HEAD_H - 0.020
        for name, desc, is_new in tools:
            y -= TILE_H
            rbox(ax, x0 + 0.010, y, col_w - 0.020, TILE_H,
                 "#FFFFFF", ec if is_new else "#B5B1A8",
                 lw=2.0 if is_new else 0.8, rounding=0.008)
            ax.text(x0 + 0.022, y + TILE_H * 0.66, name,
                    fontsize=9, family="monospace",
                    weight="bold" if is_new else "normal",
                    color=C["text"], va="center")
            ax.text(x0 + 0.022, y + TILE_H * 0.27, desc, fontsize=8.5,
                    color=C["muted"], va="center")
            y -= TILE_GAP

    return _save(fig, "fig3_tool_catalogue.png")


# =====================================================================
# Figure 4 — PGA hazard curves vs EFEHR full-tree reference
# =====================================================================
F4_CITIES = ["Istanbul", "Athens", "Vienna", "Bucharest", "Oslo"]


def fig4_hazard_curves():
    srv = _load(REV / "curves_default.json")
    srv3 = _load(REV / "curves_default_gmpe3.json")   # 3-branch GMM mean
    ref = _load(REV / "efehr_curves.json")

    def poe(rates):
        # annual rate -> annual probability of exceedance (bounded by 1)
        return 1.0 - np.exp(-np.asarray(rates, dtype=float))

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for city in F4_CITIES:
        col = CITY_COLOR[city]
        r = ref[city]
        ax.loglog(r["levels_g"], poe(r["annual_rates"]), color=col, lw=3.2,
                  alpha=0.55, solid_capstyle="round")        # EFEHR: thick
        s3 = srv3[city]
        ax.loglog(s3["pga_levels_g"], poe(s3["pga_annual_rates"]), color=col,
                  lw=1.7, ls=(0, (5, 2)))                     # 3-branch: dashed
        s = srv[city]
        ax.loglog(s["pga_levels_g"], poe(s["pga_annual_rates"]), color=col,
                  lw=1.2, ls=(0, (4, 2)), marker="o", ms=3.4, markevery=11,
                  markerfacecolor="white", markeredgewidth=0.8)  # central: dashed+marker
    for rp, lbl in ((475.0, "475-yr return period"), (2475.0, "2,475-yr")):
        y = 1.0 - math.exp(-1.0 / rp)
        ax.axhline(y, color="#777777", lw=0.9, ls="--")
        ax.text(2.3, y * 1.18, lbl, fontsize=8.5, color="#555555", ha="right")
    ax.set_xlim(3e-3, 2.5)
    ax.set_ylim(1e-5, 1.0)
    ax.set_xlabel("Peak ground acceleration (g)")
    ax.set_ylabel("Annual probability of exceedance")
    ax.grid(which="both", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    cities_h = [Line2D([], [], color=CITY_COLOR[c], lw=1.8, label=c)
                for c in F4_CITIES]
    styles_h = [Line2D([], [], color="#666666", lw=3.2, alpha=0.55,
                       label="EFEHR full logic tree"),
                Line2D([], [], color="#444444", lw=1.7, ls=(0, (5, 2)),
                       label="This framework (3-branch GMM mean)"),
                Line2D([], [], color="#444444", lw=1.2, ls=(0, (4, 2)),
                       marker="o", ms=4, markerfacecolor="white",
                       markeredgewidth=0.8,
                       label="This framework (central branch)")]
    leg1 = ax.legend(handles=cities_h, loc="lower left",
                     bbox_to_anchor=(0.0, 0.34), frameon=False, fontsize=9,
                     title="City", title_fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=styles_h, loc="lower left", bbox_to_anchor=(0.0, 0.0),
              frameon=False, fontsize=9)
    return _save(fig, "fig4_hazard_curves.png")


# =====================================================================
# Figure 5 — UHS at bedrock (vs EFEHR) and at the surface
# =====================================================================
def fig5_uhs():
    srv = _load(REV / "curves_default.json")
    srv3 = _load(REV / "curves_default_gmpe3.json")    # 3-branch rock UHS
    surf = _load(REV / "surface_uhs.json")
    surf3 = _load(REV / "surface_uhs_gmpe3.json")      # 3-branch surface UHS
    ref = _load(VAL / "psa_share_475_2475.json")

    def uhs_arrays(d):
        # keys '0', '0.05', ... -> (periods, values) sorted by period
        items = sorted(((float(k), v) for k, v in d.items()))
        return (np.array([t for t, _ in items]),
                np.array([v for _, v in items]))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), sharey=True)
    for city in F4_CITIES:
        col = CITY_COLOR[city]
        rT = np.array(ref[city]["psa"]["475"]["periods_s"])
        rV = np.array(ref[city]["psa"]["475"]["sa_g"])
        axes[0].loglog(np.maximum(rT, 0.03), rV, color=col, lw=3.2, alpha=0.55,
                       solid_capstyle="round")                  # EFEHR: thick
        Tb3, Vb3 = uhs_arrays(srv3[city]["uhs_sa_g"]["475"])
        axes[0].loglog(np.maximum(Tb3, 0.03), Vb3, color=col, lw=1.7,
                       ls=(0, (5, 2)))                           # 3-branch: dashed
        Tb, Vb = uhs_arrays(srv[city]["uhs_sa_g"]["475"])
        axes[0].loglog(np.maximum(Tb, 0.03), Vb, color=col, lw=1.2, ls=(0, (4, 2)),
                       marker="o", ms=3.4, markevery=2, markerfacecolor="white",
                       markeredgewidth=0.8)                      # central: dashed+marker
        # surface: single 3-branch-mean line per city (bedrock is on panel a)
        Ts3, Vs3 = uhs_arrays(surf3[city]["uhs_475_sa_g"])
        axes[1].loglog(np.maximum(Ts3, 0.03), Vs3, color=col, lw=1.8, ls=(0, (5, 2)),
                       label=f"{city} ({surf[city]['vs30']:.0f} m/s)")

    axes[0].set_title("(a) Bedrock, V$_{S30}$ = 800 m s$^{-1}$", fontsize=11)
    axes[1].set_title("(b) Surface (3-branch mean) at each city's proxy "
                      "V$_{S30}$", fontsize=11)
    for ax in axes:
        ax.set_xlabel("Period (s)")
        ax.set_xlim(0.03, 5.2)
        ax.grid(which="both", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)
        ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5])
        ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5"])
    axes[0].set_ylabel("Spectral acceleration (g)")
    axes[0].set_ylim(1e-3, 2.0)

    from matplotlib.lines import Line2D
    cities_h = [Line2D([], [], color=CITY_COLOR[c], lw=1.8, label=c)
                for c in F4_CITIES]
    styles_h = [Line2D([], [], color="#666666", lw=3.2, alpha=0.55,
                       label="EFEHR reference"),
                Line2D([], [], color="#444444", lw=1.7, ls=(0, (5, 2)),
                       label="This framework (3-branch GMM mean)"),
                Line2D([], [], color="#444444", lw=1.2, ls=(0, (4, 2)),
                       marker="o", ms=4, markerfacecolor="white",
                       markeredgewidth=0.8,
                       label="This framework (central branch)")]
    leg1 = axes[0].legend(handles=cities_h, loc="lower left",
                          bbox_to_anchor=(0.0, 0.36), frameon=False,
                          fontsize=9)
    axes[0].add_artist(leg1)
    axes[0].legend(handles=styles_h, loc="lower left",
                   bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=9)
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    return _save(fig, "fig5_uhs.png")


# =====================================================================
# Figure 6 — custom-GMM hazard curves
# =====================================================================
def fig6_customgmm():
    srv = _load(REV / "curves_default_gmpe3.json")   # gmpe3 default baseline
    ref = _load(REV / "efehr_curves.json")
    interp_p = REV / "curves_custom_interp_fig6.json"
    man_p = REV / "curves_custom_manea_gmpe3.json"
    if not (interp_p.exists() and man_p.exists()):
        print("[skip] fig6 — custom-GMM curve JSONs not ready yet")
        return None
    interp = _load(interp_p)
    man = _load(man_p)

    # One axes, two demonstration sites. The framework lets a user swap the
    # ESHM20 backbone for an arbitrary external GMM and re-run the full PSHA:
    #   Istanbul  -> a custom CRUSTAL GMM (interpretable ML model)
    #   Bucharest -> a custom DEEP intermediate-depth Vrancea GMM (Manea et al.)
    # Each city shows the EFEHR full-tree band, the ESHM20-default curve
    # (dotted) and the custom-GMM curve (solid) in the same colour.
    custom = {"Istanbul": interp["Istanbul"], "Bucharest": man["Bucharest"]}
    cities = ["Istanbul", "Bucharest"]

    fig, ax = plt.subplots(figsize=(6.6, 5.1))

    def poe(rates):
        return 1.0 - np.exp(-np.asarray(rates, dtype=float))

    for city in cities:
        col = CITY_COLOR[city]
        r = ref[city]
        ax.loglog(r["levels_g"], poe(r["annual_rates"]), color=col,
                  lw=4.5, alpha=0.30, solid_capstyle="round")
        s = srv[city]
        ax.loglog(s["pga_levels_g"], poe(s["pga_annual_rates"]),
                  color=col, lw=1.6, ls=":")
        c = custom[city]
        ax.loglog(c["pga_levels_g"], poe(c["pga_annual_rates"]),
                  color=col, lw=2.0)

    ax.axhline(1.0 - math.exp(-1 / 475.0), color="#777777", lw=0.9, ls="--")
    ax.text(1 / 150, 1 / 475 * 1.3, "475-yr", fontsize=8.5, color="#555555")
    ax.set_xlim(5e-3, 2.0)
    ax.set_ylim(1e-5, 0.3)
    ax.set_xlabel("Peak ground acceleration (g)")
    ax.set_ylabel("Annual probability of exceedance")
    ax.grid(which="both", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)

    from matplotlib.lines import Line2D
    cities_h = [
        Line2D([], [], color=CITY_COLOR["Istanbul"], lw=2.4,
               label="Istanbul — custom crustal GMM"),
        Line2D([], [], color=CITY_COLOR["Bucharest"], lw=2.4,
               label="Bucharest — custom deep-Vrancea GMM")]
    styles_h = [
        Line2D([], [], color="#444444", lw=4.5, alpha=0.30,
               label="EFEHR full tree"),
        Line2D([], [], color="#444444", lw=1.6, ls=":",
               label="This framework, ESHM20 default GMMs"),
        Line2D([], [], color="#444444", lw=2.0,
               label="This framework, custom GMM substituted")]
    leg1 = ax.legend(handles=cities_h, loc="lower left",
                     bbox_to_anchor=(0.0, 0.155), frameon=False, fontsize=8.5)
    ax.add_artist(leg1)
    ax.legend(handles=styles_h, loc="lower left",
              bbox_to_anchor=(0.0, 0.0), frameon=False, fontsize=8.5)
    fig.tight_layout()
    return _save(fig, "fig6_customgmm_curves.png")


# =====================================================================
# Figure 7 — 2x2: disaggregation panels + CMS overlay
# =====================================================================
def fig7_disagg_cms():
    ex = _load(VAL / "eshm20_10cities_extras_gmpe3.json")
    block = ex["block_b_record_selection"]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.0))
    panels = [("Vienna", axes[0, 0], "(a)"), ("Istanbul", axes[0, 1], "(b)"),
              ("Reykjavik", axes[1, 0], "(c)")]

    for city, ax, tag in panels:
        rs = block[city]
        recs = rs["selected_records"]
        Mw = [r["Mw"] for r in recs]
        Rjb = [max(r["Rjb_km"], 0.5) for r in recs]
        d = rs["disaggregation"]
        col = CITY_COLOR.get(city, WONG["blue"])
        ax.scatter(Rjb, Mw, s=55, color=col, alpha=0.85,
                   edgecolor="black", linewidth=0.6,
                   label="selected records", zorder=5)
        ax.plot(d["mean_R_km"], d["mean_M"], marker="*", ms=17,
                color=WONG["yellow"], markeredgecolor="black",
                markeredgewidth=0.8, lw=0, label="disaggregation mean",
                zorder=6)
        ax.plot(d["mode_R_km"], d["mode_M"], marker="+", ms=15,
                color=WONG["vermillion"], markeredgewidth=2.6, lw=0,
                label="disaggregation mode", zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(1, 400)
        ax.set_ylim(4.4, 8.1)
        ax.set_xlabel("Joyner–Boore distance (km)")
        ax.set_ylabel("Moment magnitude M$_w$")
        ax.set_title(f"{tag} {city}", fontsize=11)
        ax.grid(which="both", linestyle=":", alpha=0.45)
        ax.set_axisbelow(True)
        if city == "Vienna":
            ax.legend(frameon=False, fontsize=9, loc="upper left")

    # (d) Vienna CMS overlay
    ax = axes[1, 1]
    rs = block["Vienna"]
    sel = rs["selection"]
    T = np.array(sel["target_periods_s"])
    mu = np.array(sel["target_mean_Sa_g"])
    sd = np.array(sel["target_std_lnSa"])
    sel_mu = np.array(sel["selected_mean_Sa_g"])
    ax.fill_between(T, mu * np.exp(-sd), mu * np.exp(sd), color="#cfd8dc",
                    alpha=0.8, label="CMS target ± σ$_{ln}$")
    ax.plot(T, mu, color="black", lw=1.8, label="CMS target mean")
    ax.plot(T, sel_mu, color=WONG["vermillion"], lw=1.5, marker="o", ms=4,
            label="selected-suite geometric mean")
    Tc, sa_c = sel.get("T_cond_s"), sel.get("target_Sa_Tcond_g")
    if Tc and sa_c:
        ax.plot(Tc, sa_c, marker="*", ms=17, color=WONG["yellow"],
                markeredgecolor="black", lw=0,
                label=f"anchor Sa(T*={Tc:g} s)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Spectral acceleration (g)")
    ax.set_title("(d) Vienna — conditional mean spectrum and selected suite",
                 fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(which="both", linestyle=":", alpha=0.45)
    ax.set_axisbelow(True)

    fig.tight_layout()
    return _save(fig, "fig7_disagg_cms.png")


# =====================================================================
# Figure 8 — regional structural AAL map
# =====================================================================
NE_BASE = "https://naciscdn.org/naturalearth/110m"


def _ensure_ne_countries():
    cache_dir = FIG_DIR / "ne_data" / "countries"
    shp = cache_dir / "ne_110m_admin_0_countries.shp"
    if shp.exists():
        return shp
    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"{NE_BASE}/cultural/ne_110m_admin_0_countries.zip"
    with urllib.request.urlopen(url, timeout=60) as resp:
        zdata = resp.read()
    with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
        zf.extractall(cache_dir)
    return shp


def _load_aal_rows(paths):
    """Collect {city: record} from one or more aal_region*.json files."""
    rows = {}
    for p in paths:
        if not p.exists():
            continue
        d = _load(p)
        for city, r in d.items():
            if city == "meta" or not isinstance(r, dict):
                continue
            if r.get("success") and r.get("AAL_loss_ratio"):
                rows[city] = r
    return rows


def fig8_aal_map():
    # Panel (a): the mid-rise reinforced-concrete class (paper default).
    # Panel (b): the low-rise unreinforced-masonry counterpart at the same
    # cities — same cached hazard, different vulnerability function.
    rc_rows = _load_aal_rows([REV / f"aal_region_{s}_gmpe3.json" for s in (0, 1, 2)])
    mur_rows = _load_aal_rows([REV / "aal_region_masonry_unreinf_gmpe3.json"])
    if not rc_rows:
        print("[skip] fig8 — RC AAL results not ready yet")
        return None
    if not mur_rows:
        print("[skip] fig8 — URM-masonry AAL results not ready yet")
        return None
    print(f"  fig8: RC {len(rc_rows)} cities, URM {len(mur_rows)} cities")

    import geopandas as gpd
    shp = _ensure_ne_countries()
    BBOX = (10.5, 34.0, 31.5, 48.5)  # minx, miny, maxx, maxy
    world = gpd.read_file(shp).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]

    # One shared log colour scale across both classes, so the side-by-side
    # panels are directly comparable. Each class is evaluated at its own
    # ESRM20 fragility IMT (SA(1.0 s) for RC mid-rise, SA(0.3 s) for URM),
    # so the loss ordering need not match city-for-city.
    all_vals = np.array([r["AAL_loss_ratio"] for r in rc_rows.values()]
                        + [r["AAL_loss_ratio"] for r in mur_rows.values()])
    all_vals *= 100.0  # percent
    norm = LogNorm(vmin=max(all_vals.min(), 1e-4), vmax=all_vals.max())
    cmap = plt.get_cmap("viridis")

    # Per-city label placement (dx, dy in degrees) to de-conflict the dense
    # Italian and Adriatic clusters; default is centred just above the marker.
    LABEL_POS = {
        "Rome":         (-0.7, -0.20), "LAquila":      (0.7,  0.30),
        "Naples":       (0.0,  -0.62), "Tirana":       (-0.6, -0.45),
        "Podgorica":    (0.9,  -0.10), "Dubrovnik":    (-0.8, -0.10),
        "Sarajevo":     (0.0,   0.45), "Zagreb":       (0.0,  0.45),
        "Belgrade":     (0.0,   0.45), "Skopje":       (-0.7, -0.30),
        "Sofia":        (0.7,   0.30), "Athens":       (0.6,  -0.45),
        "Patras":       (-0.7, -0.40), "Thessaloniki": (0.6,   0.32),
        "Izmir":        (0.0,  -0.62), "Istanbul":     (0.0,   0.45),
        "Bucharest":    (0.0,  -0.58), "Chisinau":     (0.0,   0.45),
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
    panels = [
        (axes[0], rc_rows, "(a) Mid-rise reinforced concrete",
         "CR-LFINF-CDM-0H4", True, "building_mid"),
        (axes[1], mur_rows, "(b) Low-rise unreinforced masonry",
         "MUR-CL99-LWAL-DNO-H2", False, "building_low"),
    ]
    for ax, rows, title, code, show_names, icon in panels:
        ax.set_facecolor("#D9E7F0")
        ax.grid(False)
        world.plot(ax=ax, color="#F2EFE6", edgecolor="#A8A493",
                   linewidth=0.5, zorder=1, aspect=None)
        ax.set_xlim(BBOX[0], BBOX[2]); ax.set_ylim(BBOX[1], BBOX[3])
        ax.set_aspect(1.30)
        for city, r in rows.items():
            v = r["AAL_loss_ratio"] * 100.0
            ax.scatter(r["lon"], r["lat"], s=85, c=[cmap(norm(v))],
                       edgecolor="#333333", linewidth=0.6, zorder=6)
            dx, dy = LABEL_POS.get(city, (0.0, 0.42))
            ha = "center" if abs(dx) < 0.05 else ("left" if dx > 0 else "right")
            va = "bottom" if dy > 0 else "top"
            lbl = (f"{city.replace('_', ' ')}\n{v:.2f}%" if show_names
                   else f"{v:.2f}%")
            t = ax.text(r["lon"] + dx, r["lat"] + dy, lbl, fontsize=6.0,
                        ha=ha, va=va, color="#1A1A1A", weight="bold",
                        zorder=7, linespacing=1.1)
            t.set_path_effects([pe.withStroke(linewidth=1.7,
                                              foreground="white")])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#A8A493")
        ax.set_title(f"{title}\n{code}", fontsize=9.0, linespacing=1.3)
        # building-type glyph (tall = mid-rise, short/wide = low-rise)
        draw_icon(icon, ax, BBOX[0] + 1.9, BBOX[3] - 1.7, 0.50,
                  C["l2"], C["l2e"])

    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=list(axes), orientation="vertical",
                        shrink=0.88, pad=0.012, fraction=0.046)
    cbar.set_label("Average annual structural loss\n"
                   "(% of replacement value per year)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.0)
    fig.subplots_adjust(left=0.005, right=0.90, top=0.90, bottom=0.01,
                        wspace=0.03)
    return _save(fig, "fig8_aal_map.png")


def main():
    fig1_architecture()
    fig2_user_journeys()
    fig3_tool_catalogue()
    fig4_hazard_curves()
    fig5_uhs()
    fig6_customgmm()
    fig7_disagg_cms()
    fig8_aal_map()


if __name__ == "__main__":
    main()
