"""make_combined_sensitivity_fig.py — combines the 10-city Vs30/building
bar chart and the dominant-axis chart into one publication figure with
(a) and (b) panels."""
import json, os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.2,
    "axes.grid": True,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "grid.alpha": 0.4,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

PAL = {
    "vs30": "#e65100",
    "bldg": "#b71c1c",
    "source": "#1f4e79",
    "gmpe": "#2e7d32",
    "grey": "#666666",
}

HERE = Path(__file__).resolve().parent
DATA = HERE / "eshm20_10cities_extras_paper.json"
OUT  = HERE / "figs"
OUT.mkdir(parents=True, exist_ok=True)

with open(DATA, encoding="utf-8") as f:
    data = json.load(f)
rows = data["summary_table"]
cities = [r["city"] for r in rows]
vs30   = [(r.get("sens_vs30_AAL_rel_range") or 0.0) * 100 for r in rows]
bldg   = [(r.get("sens_building_AAL_rel_range") or 0.0) * 100 for r in rows]
dom    = [r.get("sens_dominant_axis", "?") for r in rows]
domv   = [(r.get("sens_dominant_AAL_rel_range") or 0.0) * 100 for r in rows]

CAP = 350  # display cap, annotate exceedances
vs30_p = [min(v, CAP) for v in vs30]
bldg_p = [min(v, CAP) for v in bldg]
domv_p = [min(v, CAP) for v in domv]

dom_colours = {"vs30": PAL["vs30"], "building": PAL["bldg"],
               "source_model": PAL["source"], "gmpe": PAL["gmpe"]}
bar_colours = [dom_colours.get(d, PAL["grey"]) for d in dom]

# Layout: two panels stacked vertically OR side by side
# Side by side gives better visual comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 3.3), sharey=False)

# Panel (a): two-bar comparison (Vs30 vs building)
x = np.arange(len(cities))
w = 0.38
ax1.bar(x - w/2, vs30_p, w, label="Site $V_{S30}$",
        color=PAL["vs30"], edgecolor="black", linewidth=0.4)
ax1.bar(x + w/2, bldg_p, w, label="Building taxonomy",
        color=PAL["bldg"], edgecolor="black", linewidth=0.4)
for xi, raw, plotted in zip(x - w/2, vs30, vs30_p):
    if raw > CAP:
        ax1.text(xi, plotted + 5, f"{raw:.0f}%↑",
                 ha="center", fontsize=7)
for xi, raw, plotted in zip(x + w/2, bldg, bldg_p):
    if raw > CAP:
        ax1.text(xi, plotted + 5, f"{raw:.0f}%↑",
                 ha="center", fontsize=7)
ax1.set_xticks(x)
ax1.set_xticklabels(cities, rotation=35, ha="right", fontsize=8)
ax1.set_ylabel("AAL relative range (%)")
ax1.set_ylim(0, CAP + 30)
ax1.set_title("(a) Two-axis sensitivity per city", loc="left",
              fontweight="bold")
ax1.legend(loc="upper left", frameon=False, fontsize=8)
ax1.grid(axis="y", linestyle=":", alpha=0.5)
ax1.set_axisbelow(True)

# Panel (b): dominant-axis bar coloured by dominant axis
ax2.bar(x, domv_p, color=bar_colours, edgecolor="black", linewidth=0.4)
for xi, raw, plotted in zip(x, domv, domv_p):
    if raw > CAP:
        ax2.text(xi, plotted + 5, f"{raw:.0f}%↑",
                 ha="center", fontsize=7)
ax2.set_xticks(x)
ax2.set_xticklabels(cities, rotation=35, ha="right", fontsize=8)
ax2.set_ylabel("AAL relative range of dominant axis (%)")
ax2.set_ylim(0, CAP + 30)
ax2.set_title("(b) Dominant axis per city", loc="left", fontweight="bold")
from matplotlib.patches import Patch
handles = [Patch(color=PAL["vs30"], label="Site $V_{S30}$"),
           Patch(color=PAL["bldg"], label="Building taxonomy")]
ax2.legend(handles=handles, loc="upper left", frameon=False, fontsize=8)
ax2.grid(axis="y", linestyle=":", alpha=0.5)
ax2.set_axisbelow(True)

plt.tight_layout()
path = OUT / "fig_sensitivity_combined.pdf"
plt.savefig(path, dpi=600)
plt.savefig(path.with_suffix(".png"), dpi=600)
plt.close(fig)
print(f"wrote {path}")
