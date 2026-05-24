"""
make_manuscript_figs_v2.py — publication-quality figures (600 DPI) for the
record-selection section of the manuscript.

Reads `eshm20_10cities_extras_paper.json` and produces:

    fig_recsel_MR_scatter.{pdf,png}            — M vs Rjb scatter of selected records
    fig_recsel_CMS_overlay_<City1>_<City2>.{pdf,png}  — CMS target vs selected geomean

Sensitivity figures (tornado, 10-city sensitivity, dominant-axis) were
removed together with the compute_sensitivity tool (incommensurate-unit
critique, see manuscript discussion).

Usage:
    conda run -p C:/anaconda3/envs/opensees --no-capture-output \
        python -u Figures/sources/make_manuscript_figs_v2.py --tag paper \
                                                              --cms-cities "Vienna,Tirana"
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

# ---- Publication style ---------------------------------------------
matplotlib.rcParams.update({
    "font.family"      : "DejaVu Sans",
    "font.size"        : 10,
    "axes.titlesize"   : 11,
    "axes.labelsize"   : 10,
    "xtick.labelsize"  : 9,
    "ytick.labelsize"  : 9,
    "legend.fontsize"  : 9,
    "axes.linewidth"   : 0.8,
    "lines.linewidth"  : 1.3,
    "axes.grid"        : True,
    "grid.linestyle"   : ":",
    "grid.linewidth"   : 0.5,
    "grid.alpha"       : 0.45,
    "savefig.dpi"      : 600,
    "savefig.bbox"     : "tight",
    "pdf.fonttype"     : 42,
    "ps.fonttype"      : 42,
})

PALETTE = {
    "target": "#000000",
    "selected": "#b71c1c",
    "band": "#cfd8dc",
    "star": "#ffc107",
}

DPI = 600


def _load(tag: str) -> dict:
    fname = f"eshm20_10cities_extras_{tag}.json"
    here = Path(__file__).resolve().parent
    for d in (here, here.parent.parent / "Validation"):
        p = d / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(
        f"Could not find {fname}. Run val_eshm20_extras.py first."
    )


# ----------------------------------------------------------------------
# Figure: M–R scatter of selected records across cities
# ----------------------------------------------------------------------
def fig_recsel_MR_scatter(data, out_dir: Path):
    block = data.get("block_b_record_selection", {})
    cities = list(block.keys())
    if not cities:
        print("[skip] fig_recsel_MR_scatter: no record-selection results")
        return

    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    cmap = plt.get_cmap("tab10")

    for i, city in enumerate(cities):
        rs = block[city]
        if not rs or not rs.get("success"):
            continue
        records = rs.get("selected_records", []) or []
        Mw  = [r.get("Mw")     for r in records if r.get("Mw") is not None]
        Rjb = [r.get("Rjb_km") for r in records if r.get("Rjb_km") is not None]
        if not Mw:
            continue
        ax.scatter(Rjb, Mw, color=cmap(i % 10), s=42, alpha=0.85,
                   edgecolor="black", linewidth=0.5, label=city)
        # disagg target as cross
        d = (rs.get("disaggregation") or {})
        if d.get("mean_R_km") is not None and d.get("mean_M") is not None:
            ax.plot(d["mean_R_km"], d["mean_M"], marker="+",
                    markersize=14, color=cmap(i % 10),
                    markeredgewidth=2.0, linewidth=0)

    ax.set_xscale("log")
    ax.set_xlabel("Rjb (km)")
    ax.set_ylabel("Mw")
    ax.set_title("Selected records vs disaggregation target (10 cities)")
    ax.grid(which="both", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(ncol=2, fontsize=8, frameon=False, loc="lower right")
    plt.tight_layout()
    path = out_dir / "fig_recsel_MR_scatter.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Figure: CMS target vs selected geomean for the chosen city pair
# ----------------------------------------------------------------------
def fig_recsel_CMS_overlay(data, out_dir: Path, cities):
    block = data.get("block_b_record_selection", {})
    n = len(cities)
    fig, axes = plt.subplots(1, n, figsize=(4.4 * n, 3.6), sharey=True)
    if n == 1:
        axes = [axes]
    for k, city in enumerate(cities):
        ax = axes[k]
        rs = block.get(city)
        if not rs or not rs.get("success"):
            ax.text(0.5, 0.5, f"{city}: no data", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        sel = rs.get("selection", {})
        T   = np.array(sel.get("target_periods_s", []))
        mu  = np.array(sel.get("target_mean_Sa_g", []))
        sd  = np.array(sel.get("target_std_lnSa", []))
        sel_mu = np.array(sel.get("selected_mean_Sa_g", []))
        if T.size == 0:
            ax.text(0.5, 0.5, f"{city}: empty", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        ax.fill_between(T, mu * np.exp(-sd), mu * np.exp(sd),
                        color=PALETTE["band"], alpha=0.75,
                        label="Target CMS μ ± σ$_{ln}$")
        ax.plot(T, mu, color=PALETTE["target"], lw=1.7, label="Target CMS mean")
        ax.plot(T, sel_mu, color=PALETTE["selected"], lw=1.4,
                marker="o", ms=4.0, label="Selected geomean")
        Tcond = sel.get("T_cond_s")
        sa_t  = sel.get("target_Sa_Tcond_g")
        if Tcond and sa_t:
            ax.plot(Tcond, sa_t, marker="*", ms=16, color=PALETTE["star"],
                    markeredgecolor="black", linewidth=0, zorder=5,
                    label=f"Sa(T*={Tcond}s)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Period T (s)")
        if k == 0:
            ax.set_ylabel("Sa (g)")
        vs30 = (rs.get("site", {}) or {}).get("Vs30_m_s", "?")
        err  = sel.get("mean_error_norm", float("nan"))
        ax.set_title(f"{city} (Vs30={vs30} m/s, ε={err:.2f})")
        if k == 0:
            ax.legend(fontsize=8, loc="lower left", frameon=False)
        ax.grid(which="both", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
    plt.tight_layout()
    path = out_dir / f"fig_recsel_CMS_overlay_{'_'.join(cities)}.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="paper")
    ap.add_argument("--cms-cities", default="Vienna,Tirana")
    args = ap.parse_args()

    try:
        data = _load(args.tag)
    except FileNotFoundError as e:
        print(f"WARNING: {e}")
        print("Skipping figure regeneration — JSON not available.")
        return

    out_dir = Path(__file__).resolve().parent.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_recsel_MR_scatter(data, out_dir)
    fig_recsel_CMS_overlay(data, out_dir,
                           [c.strip() for c in args.cms_cities.split(",") if c.strip()])
    print(f"\nAll figures (PDF+PNG, {DPI} dpi) saved in {out_dir}")


if __name__ == "__main__":
    main()
