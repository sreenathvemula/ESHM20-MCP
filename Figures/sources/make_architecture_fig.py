"""make_architecture_fig.py — diagrams for the Methods section.

Produces:
  fig_architecture_layers.pdf — five-layer architecture + an example call
                                flow on the right.
  fig_tool_catalogue.pdf      — grouped chart of the 20 tools.

All at 600 DPI.
"""
import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

DPI = 600
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)


# ---------- Figure A: 5-layer architecture ----------
def fig_layers():
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.0, 6.5),
                                      gridspec_kw={"width_ratios": [1.05, 1.00]})

    # ---- LEFT PANEL: layered stack ----
    layers = [
        ("L1 — Protocol adapter",
         "server.py  (478 LOC)",
         "JSON-RPC 2.0 over stdin/stdout.\nAdvertises typed tools; validates schemas\nbefore dispatch; emits progress events.",
         "#90caf9"),
        ("L2 — Engineering domain",
         "domain_layer.py + tools.py  (2.8 kLOC)",
         "Vocabulary translation: city → (lat,lon);\nEC8 site class → Vs30; building alias → GEM;\n20 tool handlers; 4 end-to-end workflows.",
         "#a5d6a7"),
        ("L3 — Hazard kernel",
         "hazard_kernel.py  (535 LOC)",
         "Engine-agnostic interface: hazard curve,\nUHS, response spectrum, CMS; engine\nregistry; routing logic.",
         "#ffcc80"),
        ("L4 — Multi-tier cache",
         "session_store.py + hazard_cache.py  (586 LOC)",
         "L0 in-process LRU (TTL=3600 s);\nL1 disk msgpack; L2 spatial-grid\nreuse on a 0.1° × 50 m/s lattice.",
         "#ce93d8"),
        ("L5 — Numerical core",
         "psha_engine + nrml_parser + vulnerability + esm_client  (5.7 kLOC)",
         "OpenQuake hazardlib (PSHA);\nESRM20 fragility & vulnerability tables;\nBaker–Lee record selection from ESM.",
         "#ef9a9a"),
    ]
    n = len(layers)
    top, bottom = 9.5, 0.5
    h = (top - bottom) / n - 0.3
    y = top - h
    for name, mod, desc, col in layers:
        box = FancyBboxPatch((0.06, y), 0.88, h,
                             boxstyle="round,pad=0.02,rounding_size=0.03",
                             linewidth=0.9, edgecolor="black",
                             facecolor=col)
        ax_l.add_patch(box)
        ax_l.text(0.09, y + h - 0.18, name, fontsize=10.5, weight="bold")
        ax_l.text(0.09, y + h - 0.40, mod, fontsize=8.5,
                  style="italic", color="#222")
        ax_l.text(0.09, y + h - 0.60, desc, fontsize=8, va="top")
        y -= h + 0.3
    # outer flow arrows
    ax_l.annotate("", xy=(0.04, bottom + 0.2), xytext=(0.04, top + 0.15),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.7",
                                  color="black", lw=1.2))
    ax_l.text(0.012, (top + bottom) / 2, "request flow",
              rotation=90, va="center", fontsize=8)
    ax_l.annotate("", xy=(0.97, top + 0.15), xytext=(0.97, bottom + 0.2),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.7",
                                  color="black", lw=1.2))
    ax_l.text(0.998, (top + bottom) / 2,
              "JSON response with provenance",
              rotation=270, va="center", fontsize=8)
    ax_l.set_xlim(-0.02, 1.04)
    ax_l.set_ylim(bottom - 0.1, top + 0.4)
    ax_l.axis("off")
    ax_l.set_title("(a) Five-layer server architecture", fontsize=11.5,
                   pad=8)

    # ---- RIGHT PANEL: representative call flow ----
    steps = [
        ('User prompt:\n"What is the AAL of a four-storey RC frame in Athens?"',
         "#fff9c4"),
        ("L1 — agent parses, picks tool estimate_loss\n via tools/list; schema validated",
         "#90caf9"),
        ("L2 — workflow resolves:\n"
         "city → (37.98°N, 23.73°E)\n"
         "EC8 class C → Vs30 = 458 m/s\n"
         "RC_mid_rise → CR-LFINF-CDM-0H4, T* = 1.0 s",
         "#a5d6a7"),
        ("L3 — hazard kernel requests hcurves at\n"
         "(37.98, 23.73), Vs30 = 458, IMTs = {PGA, SA}",
         "#ffcc80"),
        ("L4 — L0/L1 cache miss → forward to L5",
         "#ce93d8"),
        ("L5 — OpenQuake PSHA on top-3 ASM ⊕ top-2 FSM\n"
         "branches, central GMPE per TRT → hcurves dict",
         "#ef9a9a"),
        ("L4 — caches result; L3 returns HazardResult\nwith provenance metadata",
         "#ce93d8"),
        ("L2 — convolves hcurves × ESRM20\nvulnerability(SA(T*)) → AAL ratio",
         "#a5d6a7"),
        ("L1 — JSON response: AAL, fragility params,\n"
         "source branches, GMPE labels, citations\n"
         "(prompted as plain English to the user)",
         "#90caf9"),
    ]
    n = len(steps)
    top, bottom = 9.7, 0.3
    h = (top - bottom) / n - 0.15
    y = top - h
    for txt, col in steps:
        box = FancyBboxPatch((0.05, y), 0.90, h,
                             boxstyle="round,pad=0.02,rounding_size=0.02",
                             linewidth=0.7, edgecolor="black", facecolor=col)
        ax_r.add_patch(box)
        ax_r.text(0.50, y + h / 2, txt, fontsize=7.6,
                  ha="center", va="center")
        # arrow to next box
        if y - 0.15 > bottom:
            ax_r.annotate("", xy=(0.50, y - 0.13), xytext=(0.50, y - 0.02),
                          arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.40",
                                          color="black", lw=0.8))
        y -= h + 0.15
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(bottom - 0.2, top + 0.2)
    ax_r.axis("off")
    ax_r.set_title("(b) Representative end-to-end call flow", fontsize=11.5,
                   pad=8)

    plt.tight_layout()
    p = OUT / "fig_architecture_layers.pdf"
    plt.savefig(p, dpi=DPI)
    plt.savefig(p.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {p}")


# ---------- Figure B: tool catalogue (20 tools, grouped) ----------
def fig_tools():
    GROUPS = [
        ("Discovery & utility", "#cfd8dc",
         ["download_eshm20_data", "get_city_location", "list_building_types",
          "help", "cache_stats", "session_store_clear"]),
        ("Hazard", "#90caf9",
         ["compute_hazard", "compute_uhs", "compute_spectrum",
          "compute_cms", "compute_scenario"]),
        ("Risk & exposure", "#a5d6a7",
         ["compute_fragility", "compute_damage", "compute_risk",
          "get_city_exposure"]),
        ("Engineering workflows", "#ffcc80",
         ["design_spectrum", "estimate_loss", "evaluate_retrofit"]),
        ("Advanced (new)", "#ef9a9a",
         ["select_records", "compute_sensitivity"]),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 3.0))
    x = 0.4
    for label, col, tools in GROUPS:
        w = max(2.0, 1.8 * len(tools))
        box = FancyBboxPatch((x, 0.3), w, 2.5,
                             boxstyle="round,pad=0.04,rounding_size=0.05",
                             linewidth=0.8, edgecolor="black", facecolor=col)
        ax.add_patch(box)
        ax.text(x + w / 2, 2.7 - 0.15, label, fontsize=10, ha="center",
                weight="bold")
        for k, t in enumerate(tools):
            ax.text(x + 0.18, 2.25 - 0.32 * k, t, fontsize=8,
                    family="monospace")
        x += w + 0.3

    ax.set_xlim(0, x + 0.2)
    ax.set_ylim(0, 3.0)
    ax.axis("off")
    ax.set_title("Tool catalogue advertised over MCP (20 tools, grouped by intent)",
                 fontsize=11)
    plt.tight_layout()
    p = OUT / "fig_tool_catalogue.pdf"
    plt.savefig(p, dpi=DPI)
    plt.savefig(p.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {p}")


if __name__ == "__main__":
    fig_layers()
    fig_tools()
    print(f"\nArchitecture figures saved in {OUT}")
