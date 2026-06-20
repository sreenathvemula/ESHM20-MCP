"""Render only the icon-updated diagram figures (Fig 1 + Fig 3).

Kept separate from make_paper_figs_v3.main() so we can regenerate the two
schematic figures quickly without touching the data-driven plots (Fig 4-8),
which need the Validation JSONs, geopandas and network access.

Run:
  conda run -p C:/anaconda3/envs/opensees python Figures/sources/render_updates.py
"""
from make_paper_figs_v3 import fig1_architecture, fig3_tool_catalogue

if __name__ == "__main__":
    fig1_architecture()
    fig3_tool_catalogue()
    print("done")
