"""make_graphical_abstract.py — graphical / visual abstract for the paper

    Vemula, Jehel, Cotton & Gatti (2026)
    "An LLM-agent interface for end-to-end probabilistic seismic hazard and
    risk analysis", npj Nat. Hazards 3, 107

npj Natural Hazards does not require a graphical abstract, but it accepts an
optional *featured image* with the accepted manuscript, and a strong visual
summary is useful for the preprint, the repository and social media. This
renders a single landscape panel that tells the whole story left -> right:

    plain-language question  ->  the ESHM20-MCP layered server  ->  validated,
    traceable hazard + risk answers (with real Istanbul numbers from the paper).

Everything is drawn from matplotlib primitives plus the shared vector-icon
library in make_paper_figs_v3, so the PDF is fully vector. The two inset
plots use the real validation data shipped in ../Validation.

Run:
  conda run -p C:/anaconda3/envs/opensees python Figures/sources/make_graphical_abstract.py
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

# Reuse the palette and the vector-icon library from the manuscript script.
from make_paper_figs_v3 import C, WONG, draw_icon

FIG_DIR = HERE.parent
ROOT = FIG_DIR.parent
VAL = ROOT / "Validation"
DPI = 600

# ---------------------------------------------------------------------
# Real Istanbul numbers (paper running example). Hard-coded fallbacks are
# the exact validation values; we still try to (re)load them from disk.
# ---------------------------------------------------------------------
IST = dict(pga_rock=0.356, pga_surf=0.515, sa_tstar=1.22, aal=0.00469,
           dstates=[0.983, 0.747, 0.489, 0.321], n_branches=347,
           uhs_T=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6,
                  0.75, 1.0, 2.0, 3.0, 4.0, 5.0],
           uhs_Sa=[0.408, 0.667, 1.048, 1.124, 1.072, 1.013, 0.896, 0.809,
                   0.727, 0.624, 0.576, 0.465, 0.368, 0.167, 0.109, 0.080,
                   0.066])


def _load_real():
    """Refresh the UHS curve and damage states from the validation JSONs."""
    try:
        d = json.load(open(VAL / "psa_share_475_2475.json", encoding="utf-8"))
        p = d["Istanbul"]["psa"]["475"]
        IST["uhs_T"] = list(p["periods_s"])
        IST["uhs_Sa"] = list(p["sa_g"])
    except Exception as e:
        print(f"[ga] UHS fallback ({e})")
    try:
        st = json.load(open(VAL / "eshm20_10cities_gmpe3.json",
                             encoding="utf-8"))["summary_table"]
        row = next(r for r in st if r.get("city") == "Istanbul")
        IST["pga_rock"] = row["PGA_rock_475_g"]
        IST["pga_surf"] = row["PGA_surf_475_g"]
        IST["sa_tstar"] = row["SA_Tstar_surf_475_g"]
        IST["aal"] = row["AAL_structural_ratio"]
        IST["dstates"] = [row["P_DS1_475"], row["P_DS2_475"],
                          row["P_DS3_475"], row["P_DS4_475"]]
    except Exception as e:
        print(f"[ga] risk fallback ({e})")


# ---------------------------------------------------------------------
# Drawing helpers (all in figure-fraction data coordinates 0..1).
# ---------------------------------------------------------------------
def soft_card(ax, x, y, w, h, fc, ec, lw=1.6, rounding=0.020, z=2,
              shadow=True):
    if shadow:
        ax.add_patch(FancyBboxPatch(
            (x + 0.004, y - 0.007), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            linewidth=0, facecolor="#0000001C", zorder=z - 1))
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z))


def chevron(ax, x1, x2, yc, color, top=None, bot=None):
    ax.annotate("", xy=(x2, yc), xytext=(x1, yc),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.6,head_length=1.0",
                    lw=3.4, color=color, shrinkA=0, shrinkB=0), zorder=6)
    if top:
        ax.text((x1 + x2) / 2, yc + 0.040, top, ha="center", va="bottom",
                fontsize=8.8, style="italic", color=color)
    if bot:
        ax.text((x1 + x2) / 2, yc - 0.040, bot, ha="center", va="top",
                fontsize=8.8, style="italic", color=color)


def pill(ax, xc, yc, text, ec):
    ax.text(xc, yc, text, ha="center", va="center", fontsize=8.6,
            color=ec, weight="bold", zorder=4,
            bbox=dict(boxstyle="round,pad=0.46", facecolor="white",
                      edgecolor=ec, linewidth=1.3))


# ---------------------------------------------------------------------
def build():
    _load_real()
    fig = plt.figure(figsize=(12.8, 6.9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    fig.patch.set_facecolor("white")

    # ---- title bar ----------------------------------------------------
    ax.add_patch(FancyBboxPatch(
        (0.012, 0.875), 0.976, 0.110,
        boxstyle="round,pad=0,rounding_size=0.03", linewidth=1.4,
        edgecolor=C["agent_e"], facecolor=C["agent"], zorder=2))
    ax.text(0.030, 0.945, "Agentic Probabilistic Seismic Hazard & Risk Analysis",
            fontsize=20, weight="bold", color=C["agent_e"], va="center")
    ax.text(0.030, 0.902,
            "ESHM20-MCP  —  natural-language access to validated European "
            "seismic hazard (ESHM20) and risk (ESRM20)",
            fontsize=10.5, color=C["text"], va="center")
    ax.text(0.970, 0.902, "Vemula · Jehel · Cotton · Gatti  (2026)",
            fontsize=9.5, color=C["muted"], va="center", ha="right",
            style="italic")

    yc = 0.475                       # vertical centre of the flow band

    # =================================================================
    # ACT 1 — the practitioner question
    # =================================================================
    soft_card(ax, 0.018, 0.150, 0.250, 0.660, "#FFFFFF", C["agent_e"], lw=1.8)
    ax.text(0.143, 0.770, "1 · Ask in plain language", fontsize=11.5,
            weight="bold", color=C["agent_e"], ha="center")
    draw_icon("agent", ax, 0.073, 0.660, 0.62, C["agent"], C["agent_e"])
    ax.text(0.123, 0.660, "the user +\nAI assistant", fontsize=9.5,
            color=C["muted"], va="center", ha="left", linespacing=1.3)
    # speech bubble
    soft_card(ax, 0.038, 0.235, 0.212, 0.300, C["agent"], C["agent_e"],
              lw=1.4, rounding=0.022, shadow=False)
    ax.add_patch(plt.Polygon([[0.072, 0.235], [0.092, 0.235], [0.066, 0.198]],
                             closed=True, facecolor=C["agent"],
                             edgecolor=C["agent_e"], linewidth=1.4, zorder=2))
    ax.text(0.144, 0.388,
            "“What’s the 475-year PGA in\n"
            "Istanbul — on rock and at the\n"
            "city’s soil?  And the average\n"
            "annual loss for an unreinforced-\n"
            "masonry house there?”",
            fontsize=10.2, color=C["text"], va="center", ha="center",
            style="italic", linespacing=1.5)
    ax.text(0.143, 0.178, "no config files · no code", fontsize=9,
            color=C["muted"], ha="center", style="italic")

    chevron(ax, 0.276, 0.336, yc, C["l3e"], top="asks", bot="routes tools")

    # =================================================================
    # ACT 2 — the layered ESHM20-MCP server
    # =================================================================
    soft_card(ax, 0.345, 0.150, 0.258, 0.660, "#FCFBF9", C["l3e"], lw=1.8)
    ax.text(0.474, 0.772, "2 · ESHM20-MCP server", fontsize=11.5,
            weight="bold", color=C["l3e"], ha="center")
    ax.text(0.474, 0.736, "24 typed tools · five swappable layers",
            fontsize=8.8, color=C["muted"], ha="center", style="italic")

    ROWS = [
        ("Request checking", "shield", C["l1"], C["l1e"]),
        ("Engineering translation", "translate", C["l2"], C["l2e"]),
        ("Hazard kernel", "kernel", C["l3"], C["l3e"]),
        ("Three-level memory cache", "memory", C["l4"], C["l4e"]),
        ("Validated computation", "compute", C["l5"], C["l5e"]),
    ]
    rx, rw = 0.360, 0.228
    rh, rgap = 0.092, 0.0143
    ry = 0.690 - rh
    for label, icon, fc, ec in ROWS:
        soft_card(ax, rx, ry, rw, rh, fc, ec, lw=1.3, rounding=0.016,
                  shadow=False)
        draw_icon(icon, ax, rx + 0.030, ry + rh / 2, 0.40, fc, ec)
        ax.text(rx + 0.064, ry + rh / 2, label, fontsize=9.6, weight="bold",
                color=ec, va="center")
        ry -= rh + rgap
    # down / up flow arrows on the container flanks
    ax.annotate("", xy=(0.353, 0.205), xytext=(0.353, 0.690),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=C["muted"]))
    ax.annotate("", xy=(0.595, 0.690), xytext=(0.595, 0.205),
                arrowprops=dict(arrowstyle="-|>", lw=1.6, color=C["muted"]))

    chevron(ax, 0.611, 0.671, yc, C["l5e"], top="computes",
            bot="returns + cites")

    # =================================================================
    # ACT 3 — validated, traceable answers (real Istanbul numbers)
    # =================================================================
    soft_card(ax, 0.680, 0.150, 0.302, 0.660, "#FFFFFF", C["l5e"], lw=1.8)
    ax.text(0.831, 0.772, "3 · Validated, traceable answer", fontsize=11.5,
            weight="bold", color=C["l5e"], ha="center")
    draw_icon("compute", ax, 0.715, 0.770, 0.42, C["l5"], C["l5e"])

    # headline hazard metric
    ax.text(0.831, 0.712, "Istanbul · 475-year hazard", fontsize=9,
            color=C["muted"], ha="center", style="italic")
    ax.text(0.831, 0.668,
            f"PGA  {IST['pga_rock']:.2f} g  →  {IST['pga_surf']:.2f} g",
            fontsize=15, weight="bold", color=C["text"], ha="center")
    ax.text(0.831, 0.628,
            f"rock  →  surface   (× {IST['pga_surf']/IST['pga_rock']:.2f} "
            f"site amplification)", fontsize=8.8, color=C["muted"],
            ha="center")

    # --- inset 1: uniform hazard spectrum (real), log-log as is standard ---
    ax1 = ax.inset_axes([0.706, 0.300, 0.118, 0.235])
    T = np.array(IST["uhs_T"]); Sa = np.array(IST["uhs_Sa"])
    pos = T > 0                 # spectral periods only (PGA omitted on log axis)
    T, Sa = T[pos], Sa[pos]
    ax1.plot(T, Sa, color=C["l5e"], lw=2.0)
    ax1.fill_between(T, Sa, 0.03, color=C["l5e"], alpha=0.16)
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xlim(0.05, 5.0); ax1.set_ylim(0.03, 1.6)
    ax1.set_xticks([0.05, 0.1, 0.5, 1, 5])
    ax1.set_xticklabels(["0.05", "0.1", "0.5", "1", "5"])
    ax1.set_yticks([0.05, 0.1, 0.5, 1])
    ax1.set_yticklabels(["0.05", "0.1", "0.5", "1"])
    ax1.set_xlabel("Period (s)", fontsize=7.5, labelpad=1.5)
    ax1.set_ylabel("Sa (g)", fontsize=7.5, labelpad=1.5)
    ax1.tick_params(labelsize=6.3, length=2.5, which="both")
    ax1.set_title("Uniform hazard spectrum", fontsize=8.0, pad=2.5)
    for s in ax1.spines.values():
        s.set_color("#B9B5AC")
    ax1.grid(True, which="both", ls=":", lw=0.5, alpha=0.5)

    # --- inset 2: damage-state probabilities (real) ---
    ax2 = ax.inset_axes([0.862, 0.300, 0.104, 0.235])
    ds = IST["dstates"]
    bcol = [WONG["yellow"], WONG["orange"], WONG["vermillion"], "#7A1E0E"]
    ax2.bar(range(4), ds, color=bcol, edgecolor="#5a5a5a", linewidth=0.5,
            width=0.74)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["DS1", "DS2", "DS3", "DS4"], fontsize=6.3)
    ax2.set_ylim(0, 1.05)
    ax2.tick_params(labelsize=6.3, length=2.5)
    ax2.set_ylabel("P(exceed)", fontsize=7.5, labelpad=1.5)
    ax2.set_title("Damage states, 475 yr", fontsize=8.2, pad=2.5)
    for s in ax2.spines.values():
        s.set_color("#B9B5AC")
    ax2.grid(True, axis="y", ls=":", lw=0.5, alpha=0.5)

    # AAL callout
    ax.add_patch(FancyBboxPatch(
        (0.706, 0.205), 0.260, 0.066,
        boxstyle="round,pad=0,rounding_size=0.02", linewidth=1.4,
        edgecolor=C["l4e"], facecolor=C["l4"], zorder=3))
    ax.text(0.726, 0.238, f"AAL ≈ {IST['aal']*100:.2f} %/yr", fontsize=12.5,
            weight="bold", color=C["l4e"], va="center")
    ax.text(0.726, 0.216, "unreinforced-masonry house, structural",
            fontsize=7.8, color=C["muted"], va="center")
    draw_icon("building", ax, 0.940, 0.238, 0.40, C["l2"], C["l2e"])

    # provenance / validation line (two lines so nothing overflows the card)
    ax.text(0.831, 0.187,
            f"+ {IST['n_branches']} logic-tree branches · GMM labels · "
            "V$_{S30}$ source",
            fontsize=8.0, color=C["l3e"], ha="center", weight="bold")
    ax.text(0.831, 0.166, "✓ reproduces the EFEHR full logic tree",
            fontsize=8.0, color=C["l3e"], ha="center", weight="bold")

    # =================================================================
    # credibility strip
    # =================================================================
    ax.text(0.012, 0.088, "Built on", fontsize=9, color=C["muted"],
            style="italic", va="center")
    labels = [
        ("OpenQuake PSHA core", C["l5e"]),
        ("ESHM20 sources + GMM tree", C["l3e"]),
        ("ESRM20 fragility + exposure", C["l2e"]),
        ("ESM record selection", C["l4e"]),
        ("custom GMMs per TRT", C["l1e"]),
        ("multi-city validation", C["agent_e"]),
    ]
    xs = np.linspace(0.105, 0.965, len(labels))
    for (txt, ec), xc in zip(labels, xs):
        pill(ax, xc, 0.060, txt, ec)

    out = FIG_DIR / "graphical_abstract.png"
    fig.savefig(out, dpi=DPI, facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")
    print(f"wrote {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    build()
