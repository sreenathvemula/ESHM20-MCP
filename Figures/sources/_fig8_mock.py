"""Style preview for the revised Fig 8 — verifies the new (viridis) colour
scale and the mid-/low-rise building glyphs on the real basemap.

Panel (a) uses the real mid-rise-RC AAL values (read off the published
figure) with standard city coordinates; panel (b) URM values are
illustrative. Saves to _fig8_mock.png so it never overwrites fig8_aal_map.png.
The real figure must still be regenerated from Validation/paper_rev/*.json.
"""
import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import geopandas as gpd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm
from make_paper_figs_v3 import C, draw_icon, _ensure_ne_countries

FIG_DIR = HERE.parent
BBOX = (10.5, 34.0, 31.5, 48.5)

# lon, lat, AAL% (RC mid-rise = real published values; URM = illustrative)
CITY = {
    "Rome": (12.50, 41.90, 0.01, 0.01), "Naples": (14.27, 40.85, 0.26, 0.34),
    "LAquila": (13.40, 42.35, 0.11, 0.16), "Dubrovnik": (18.09, 42.65, 0.09, 0.10),
    "Zagreb": (15.98, 45.81, 0.06, 0.13), "Sarajevo": (18.41, 43.86, 0.03, 0.06),
    "Belgrade": (20.46, 44.79, 0.01, 0.03), "Podgorica": (19.26, 42.44, 0.06, 0.14),
    "Tirana": (19.82, 41.33, 0.21, 0.17), "Skopje": (21.43, 41.99, 0.10, 0.16),
    "Sofia": (23.32, 42.70, 0.13, 0.09), "Athens": (23.73, 37.98, 0.08, 0.13),
    "Patras": (21.73, 38.25, 0.41, 0.56), "Thessaloniki": (22.94, 40.64, 0.07, 0.12),
    "Istanbul": (28.97, 41.01, 0.58, 0.47), "Izmir": (27.14, 38.42, 0.32, 0.55),
    "Bucharest": (26.10, 44.43, 0.51, 0.18), "Chisinau": (28.86, 47.00, 0.01, 0.004),
}
LABEL_POS = {
    "Rome": (-0.7, -0.20), "LAquila": (0.7, 0.30), "Naples": (0.0, -0.62),
    "Tirana": (-0.6, -0.45), "Podgorica": (0.9, -0.10), "Dubrovnik": (-0.8, -0.10),
    "Sarajevo": (0.0, 0.45), "Zagreb": (0.0, 0.45), "Belgrade": (0.0, 0.45),
    "Skopje": (-0.7, -0.30), "Sofia": (0.7, 0.30), "Athens": (0.6, -0.45),
    "Patras": (-0.7, -0.40), "Thessaloniki": (0.6, 0.32), "Izmir": (0.0, -0.62),
    "Istanbul": (0.0, 0.45), "Bucharest": (0.0, -0.58), "Chisinau": (0.0, 0.45),
}

shp = _ensure_ne_countries()
world = gpd.read_file(shp).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]

vals = np.array([v[2] for v in CITY.values()] + [v[3] for v in CITY.values()])
norm = LogNorm(vmin=max(vals.min(), 1e-3), vmax=vals.max())
cmap = plt.get_cmap("viridis")

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))
panels = [(axes[0], 2, "(a) Mid-rise reinforced concrete", "CR-LFINF-CDM-0H4",
           True, "building_mid"),
          (axes[1], 3, "(b) Low-rise unreinforced masonry", "MUR-CL99-LWAL-DNO-H2",
           False, "building_low")]
for ax, idx, title, code, names, icon in panels:
    ax.set_facecolor("#D9E7F0"); ax.grid(False)
    world.plot(ax=ax, color="#F2EFE6", edgecolor="#A8A493", linewidth=0.5,
               zorder=1, aspect=None)
    ax.set_xlim(BBOX[0], BBOX[2]); ax.set_ylim(BBOX[1], BBOX[3])
    ax.set_aspect(1.30)
    for city, rec in CITY.items():
        lon, lat = rec[0], rec[1]; v = rec[idx]
        ax.scatter(lon, lat, s=85, c=[cmap(norm(v))], edgecolor="#333333",
                   linewidth=0.6, zorder=6)
        dx, dy = LABEL_POS.get(city, (0.0, 0.42))
        ha = "center" if abs(dx) < 0.05 else ("left" if dx > 0 else "right")
        va = "bottom" if dy > 0 else "top"
        lbl = (f"{city}\n{v:.2f}%" if names else f"{v:.2f}%")
        t = ax.text(lon + dx, lat + dy, lbl, fontsize=6.0, ha=ha, va=va,
                    color="#1A1A1A", weight="bold", zorder=7, linespacing=1.1)
        t.set_path_effects([pe.withStroke(linewidth=1.7, foreground="white")])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#A8A493")
    ax.set_title(f"{title}\n{code}", fontsize=9.0, linespacing=1.3)
    draw_icon(icon, ax, BBOX[0] + 1.9, BBOX[3] - 1.7, 0.50, C["l2"], C["l2e"])

sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
cbar = fig.colorbar(sm, ax=list(axes), orientation="vertical", shrink=0.88,
                    pad=0.012, fraction=0.046)
cbar.set_label("Average annual structural loss\n(% of replacement value per year)",
               fontsize=8.0)
cbar.ax.tick_params(labelsize=7.0)
fig.subplots_adjust(left=0.005, right=0.90, top=0.90, bottom=0.01, wspace=0.03)
out = FIG_DIR / "_fig8_mock.png"
fig.savefig(out, dpi=300)
print(f"wrote {out}")
