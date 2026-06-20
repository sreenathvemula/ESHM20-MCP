"""make_tool_catalogue.py — tool catalogue figure for the manuscript.

Updated for the 25-tool inventory after the compute_sensitivity removal
and the addition of the I/O preferences + report tools and the
list_gmpes custom-GMM helper.
"""
import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Six groups laid out as two rows of three for legibility at journal size.
GROUPS = [
    # Row 1
    ("Setup & discovery",      "#B3E5FC", "#0277BD",
     ["download_eshm20_data", "get_city_location",
      "list_building_types", "list_gmpes",
      "help", "cache_stats", "session_store_clear"]),
    ("Base hazard",            "#E1BEE7", "#6A1B9A",
     ["compute_hazard", "compute_uhs", "compute_spectrum",
      "compute_cms", "compute_scenario"]),
    ("Risk & exposure",        "#FFE0B2", "#E65100",
     ["compute_fragility", "compute_damage", "compute_risk",
      "get_city_exposure"]),
    # Row 2
    ("Engineering workflows",  "#C8E6C9", "#1B5E20",
     ["design_spectrum", "estimate_loss",
      "evaluate_retrofit", "select_records"]),
    ("Output & reports",       "#F8BBD0", "#AD1457",
     ["set_preferences", "get_preferences",
      "generate_report", "clear_report", "show_report_status"]),
]

# Determine the row layout: three columns per row, two rows total.
N_COLS = 3
N_ROWS = 2
assert len(GROUPS) <= N_COLS * N_ROWS, "increase rows or columns"

FIG_W = 13.0
FIG_H = 7.6
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))

left_pad   = 0.03
right_pad  = 0.03
top_pad    = 0.04
bottom_pad = 0.04
col_gap    = 0.022
row_gap    = 0.05

usable_w = 1.0 - left_pad - right_pad - col_gap * (N_COLS - 1)
col_w    = usable_w / N_COLS
usable_h = 1.0 - top_pad - bottom_pad - row_gap * (N_ROWS - 1)
row_h    = usable_h / N_ROWS

HEADER_H_FRAC = 0.18   # of row_h, used for the coloured header strip
INNER_PAD     = 0.012

for idx, (label, fill_col, edge_col, tools) in enumerate(GROUPS):
    r = idx // N_COLS
    c = idx % N_COLS
    x0 = left_pad + c * (col_w + col_gap)
    y_top = 1.0 - top_pad - r * (row_h + row_gap)
    y_bot = y_top - row_h

    # Frame
    frame = FancyBboxPatch((x0, y_bot), col_w, row_h,
                           boxstyle="round,pad=0.004,rounding_size=0.010",
                           linewidth=1.5, edgecolor=edge_col,
                           facecolor="white", zorder=2,
                           transform=ax.transAxes)
    ax.add_patch(frame)
    # Header
    header_h = HEADER_H_FRAC * row_h
    header = FancyBboxPatch((x0, y_top - header_h), col_w, header_h,
                            boxstyle="round,pad=0.004,rounding_size=0.010",
                            linewidth=0, facecolor=fill_col, zorder=3,
                            transform=ax.transAxes)
    ax.add_patch(header)
    ax.text(x0 + col_w / 2, y_top - header_h / 2, label,
            transform=ax.transAxes, fontsize=11.5, weight="bold",
            ha="center", va="center", color=edge_col, zorder=4)

    # Tiles — fit count adaptive
    n = max(1, len(tools))
    free_h = row_h - header_h - 0.025
    tile_h = min(0.075, free_h / n - 0.008)
    y_cursor = y_top - header_h - 0.014
    for t in tools:
        tile = FancyBboxPatch((x0 + INNER_PAD, y_cursor - tile_h),
                              col_w - 2 * INNER_PAD, tile_h,
                              boxstyle="round,pad=0.002,rounding_size=0.006",
                              linewidth=0.6, edgecolor="#888888",
                              facecolor=fill_col, zorder=3, alpha=0.45,
                              transform=ax.transAxes)
        ax.add_patch(tile)
        ax.text(x0 + col_w / 2, y_cursor - tile_h / 2, t,
                transform=ax.transAxes, fontsize=10.5,
                family="monospace", ha="center", va="center",
                color="#202020", zorder=4)
        y_cursor -= tile_h + 0.009

ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

# Write directly into Figures/ so the manuscript-embedded version refreshes.
out_dir = Path(__file__).resolve().parent.parent
out_dir.mkdir(parents=True, exist_ok=True)
path = out_dir / "fig_tool_catalogue_v2.pdf"
plt.savefig(path, dpi=600)
plt.savefig(path.with_suffix(".png"), dpi=600)
plt.close(fig)
print(f"wrote {path}")
print(f"wrote {path.with_suffix('.png')}")
