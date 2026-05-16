"""make_tool_catalogue.py — clean tool-catalogue figure matching the
visual quality of the original manuscript Figure 2, updated to include
the 20 endpoints (12 base tools + 3 helpers + 5 engineering workflows).
"""
import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

# Five groups, each with a colour and a list of tools.
GROUPS = [
    ("Setup & discovery",   "#B3E5FC", "#0277BD",
     ["download_eshm20_data", "get_city_location", "list_building_types",
      "help", "cache_stats", "session_store_clear"]),
    ("Base hazard",         "#E1BEE7", "#6A1B9A",
     ["compute_hazard", "compute_uhs", "compute_spectrum",
      "compute_cms", "compute_scenario"]),
    ("Risk & exposure",     "#FFE0B2", "#E65100",
     ["compute_fragility", "compute_damage", "compute_risk",
      "get_city_exposure"]),
    ("Engineering workflows", "#C8E6C9", "#1B5E20",
     ["design_spectrum", "estimate_loss", "evaluate_retrofit",
      "select_records", "compute_sensitivity"]),
]

# Figure sizing
N_GROUPS = len(GROUPS)
FIG_W = 11.0
FIG_H = 4.6
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

# Layout (no on-figure title/subtitle/footer — those belong in the manuscript caption)
left_pad   = 0.03
right_pad  = 0.03
top_y      = 0.96
bottom_y   = 0.04
gap        = 0.018

usable_w = 1.0 - left_pad - right_pad - gap * (N_GROUPS - 1)
col_w = usable_w / N_GROUPS

# Largest group determines tile sizing (tile = 0.11 height regardless of column count)
TILE_H = 0.11
HEADER_H = 0.09
INNER_PAD = 0.014

for i, (label, fill_col, edge_col, tools) in enumerate(GROUPS):
    x0 = left_pad + i * (col_w + gap)
    x1 = x0 + col_w
    # Frame
    frame = FancyBboxPatch((x0, bottom_y), col_w, top_y - bottom_y,
                           boxstyle="round,pad=0.005,rounding_size=0.012",
                           linewidth=1.4, edgecolor=edge_col,
                           facecolor="white", zorder=2,
                           transform=ax.transAxes)
    ax.add_patch(frame)
    # Header strip
    header = FancyBboxPatch((x0, top_y - HEADER_H), col_w, HEADER_H,
                            boxstyle="round,pad=0.005,rounding_size=0.012",
                            linewidth=0, facecolor=fill_col, zorder=3,
                            transform=ax.transAxes)
    ax.add_patch(header)
    ax.text(x0 + col_w / 2, top_y - HEADER_H / 2, label,
            transform=ax.transAxes, fontsize=10.5, weight="bold",
            ha="center", va="center", color=edge_col, zorder=4)
    # Tile rows
    n = len(tools)
    y_cursor = top_y - HEADER_H - 0.02
    for t in tools:
        tile = FancyBboxPatch((x0 + INNER_PAD, y_cursor - TILE_H),
                              col_w - 2 * INNER_PAD, TILE_H,
                              boxstyle="round,pad=0.003,rounding_size=0.008",
                              linewidth=0.6, edgecolor="#888888",
                              facecolor=fill_col, zorder=3, alpha=0.45,
                              transform=ax.transAxes)
        ax.add_patch(tile)
        ax.text(x0 + col_w / 2, y_cursor - TILE_H / 2, t,
                transform=ax.transAxes, fontsize=9.5,
                family="monospace", ha="center", va="center",
                color="#222222", zorder=4)
        y_cursor -= TILE_H + 0.012

ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
path = OUT / "fig_tool_catalogue_v2.pdf"
plt.savefig(path, dpi=600)
plt.savefig(path.with_suffix(".png"), dpi=600)
plt.close(fig)
print(f"wrote {path}")
