"""Regenerate only Fig 8 (regional AAL maps) from the restored
Validation/paper_rev/aal_region_*.json — viridis colour scale + building icons.
"""
from make_paper_figs_v3 import fig8_aal_map

if __name__ == "__main__":
    fig8_aal_map()
    print("done fig8")
