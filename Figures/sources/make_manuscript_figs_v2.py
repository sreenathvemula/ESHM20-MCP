"""
make_manuscript_figs_v2.py — publication-quality figures (600 DPI) for the
sensitivity + record-selection section of the manuscript.

Reads `eshm20_10cities_extras_paper.json` and produces seven figures plus
two LaTeX tables. Naming, dimensions, fonts, and DPI are publication ready.

Usage:
    conda run -p C:/anaconda3/envs/opensees --no-capture-output \
        python -u Validation/make_manuscript_figs_v2.py --tag paper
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
    "font.size"        : 9,
    "axes.titlesize"   : 10,
    "axes.labelsize"   : 9,
    "xtick.labelsize"  : 8,
    "ytick.labelsize"  : 8,
    "legend.fontsize"  : 8,
    "axes.linewidth"   : 0.8,
    "lines.linewidth"  : 1.2,
    "axes.grid"        : True,
    "grid.linestyle"   : ":",
    "grid.linewidth"   : 0.5,
    "grid.alpha"       : 0.4,
    "savefig.dpi"      : 600,
    "savefig.bbox"     : "tight",
    "pdf.fonttype"     : 42,
    "ps.fonttype"      : 42,
})

PALETTE = {
    "source": "#1f4e79",
    "gmpe"  : "#2e7d32",
    "vs30"  : "#e65100",
    "bldg"  : "#b71c1c",
    "grey"  : "#666666",
    "band"  : "#cfd8dc",
}

DPI = 600


def _load(tag: str) -> dict:
    p = Path(__file__).resolve().parent / f"eshm20_10cities_extras_{tag}.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------
# Figure 1: 4-axis tornado per demo city (3 panels in one figure)
# ----------------------------------------------------------------------
def fig_tornado_4axis(data, out_dir: Path):
    AXIS_ORDER = ["source_model", "gmpe", "vs30", "building"]
    LABELS = {
        "source_model": "Source-model LT",
        "gmpe"        : "GMPE epistemic",
        "vs30"        : "Site Vs30",
        "building"    : "Building taxonomy",
    }
    COLOURS = {
        "source_model": PALETTE["source"],
        "gmpe"        : PALETTE["gmpe"],
        "vs30"        : PALETTE["vs30"],
        "building"    : PALETTE["bldg"],
    }

    demos = [c for c in ("Vienna", "Tirana", "Oslo")
             if data.get("full_4axis", {}).get(c, {}).get("success")]
    if not demos:
        return

    n = len(demos)
    # Aspect chosen so that embedding at width=6.6" gives matching height
    # without stretching (6.6 / 2.83 ≈ 2.33"). figsize(8.5, 3.0) ⇒ aspect 2.83.
    fig, axes = plt.subplots(1, n, figsize=(8.5, 3.0), sharey=False)
    if n == 1:
        axes = [axes]

    for ax_idx, city in enumerate(demos):
        ax = axes[ax_idx]
        sens = data["full_4axis"][city]
        ax_data = sens.get("axes", {})
        rels = [(a, (ax_data.get(a, {}).get("AAL_rel_range") or 0.0) * 100)
                for a in AXIS_ORDER]
        # Sort descending
        rels.sort(key=lambda x: x[1], reverse=True)
        labels_s = [LABELS[r[0]] for r in rels]
        vals_s   = [r[1] for r in rels]
        cols_s   = [COLOURS[r[0]] for r in rels]

        y = np.arange(len(vals_s))
        ax.barh(y, vals_s, color=cols_s, edgecolor="black", linewidth=0.4)
        ax.set_yticks(y)
        # Each panel now has its own labels so axes that ordered differently
        # across cities are still readable.
        ax.set_yticklabels(labels_s, fontsize=8)
        ax.invert_yaxis()
        for i, v in enumerate(vals_s):
            ax.text(v + max(vals_s) * 0.02, i, f"{v:.0f}%",
                    va="center", fontsize=8)
        ax.set_xlim(0, max(vals_s) * 1.25 + 5)
        ax.set_xlabel("AAL relative range (%)")
        bl = sens.get("baseline", {}) or {}
        ax.set_title(f"{city}\nbaseline AAL = {bl.get('AAL_ratio',0):.2e}")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Four-axis epistemic sensitivity at Tr = 475 yr",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    path = out_dir / "fig_tornado_4axis_demo.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Figure 2: vs30 vs building across 10 cities
# ----------------------------------------------------------------------
def fig_sensitivity_10cities(data, out_dir: Path):
    rows = data.get("summary_table", [])
    cities = [r["city"] for r in rows]
    vs30   = [(r.get("sens_vs30_AAL_rel_range") or 0.0) * 100 for r in rows]
    bldg   = [(r.get("sens_building_AAL_rel_range") or 0.0) * 100 for r in rows]

    # cap visualised height at 350% (large outliers) and annotate exceedances
    cap = 350
    vs30_plot = [min(v, cap) for v in vs30]
    bldg_plot = [min(v, cap) for v in bldg]

    x = np.arange(len(cities))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    b1 = ax.bar(x - w/2, vs30_plot, w, label="Site Vs30",
                color=PALETTE["vs30"], edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + w/2, bldg_plot, w, label="Building taxonomy",
                color=PALETTE["bldg"], edgecolor="black", linewidth=0.4)
    # annotate cap exceedances
    for xi, raw, plotted in zip(x - w/2, vs30, vs30_plot):
        if raw > cap:
            ax.text(xi, plotted + 5, f"{raw:.0f}%↑",
                    ha="center", fontsize=7, color="black")
    for xi, raw, plotted in zip(x + w/2, bldg, bldg_plot):
        if raw > cap:
            ax.text(xi, plotted + 5, f"{raw:.0f}%↑",
                    ha="center", fontsize=7, color="black")

    ax.set_xticks(x)
    ax.set_xticklabels(cities, rotation=35, ha="right")
    ax.set_ylabel("AAL relative range (%)")
    ax.set_ylim(0, cap + 30)
    ax.set_title("Epistemic sensitivity of AAL across ten European cities (Tr = 475 yr)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    path = out_dir / "fig_sensitivity_10cities.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Figure 3: M-R scatter for selected records (10 cities, 2x5 grid)
# ----------------------------------------------------------------------
def fig_recsel_MR_scatter(data, out_dir: Path):
    block = data.get("block_b_record_selection", {})
    cities = list(block.keys())
    n = len(cities)
    if n == 0:
        return
    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11.5, 2.4 * rows),
                             sharex=True, sharey=True)
    axes = np.atleast_2d(axes)
    for i, city in enumerate(cities):
        ax = axes[i // cols, i % cols]
        rs = block[city]
        if not rs.get("success"):
            ax.text(0.5, 0.5, f"{city}\n(failed)", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color="grey")
            ax.set_xticks([]); ax.set_yticks([])
            continue
        recs   = rs.get("selected_records", []) or []
        disagg = rs.get("disaggregation", {}) or {}
        Mw  = [r.get("Mw") for r in recs if r.get("Mw") is not None]
        Rjb = [r.get("Rjb_km") for r in recs if r.get("Rjb_km") is not None]
        ax.scatter(Rjb, Mw, c=PALETTE["source"], s=18,
                   edgecolors="black", linewidths=0.3, zorder=3,
                   label="Selected")
        if disagg.get("mean_M") and disagg.get("mean_R_km"):
            ax.plot(disagg["mean_R_km"], disagg["mean_M"], marker="*",
                    markersize=9, color="#ffc107", markeredgecolor="black",
                    markeredgewidth=0.4, linewidth=0, zorder=4,
                    label="Disagg mean")
        if disagg.get("mode_M") and disagg.get("mode_R_km"):
            ax.plot(disagg["mode_R_km"], disagg["mode_M"], marker="P",
                    markersize=6, color="#d81b60", markeredgecolor="black",
                    markeredgewidth=0.4, linewidth=0, zorder=4,
                    label="Disagg mode")
        stage = (rs.get("filters_used", {}) or {}).get("stage", "?")
        err   = (rs.get("selection",    {}) or {}).get("mean_error_norm", float("nan"))
        ax.set_title(f"{city} (stg {stage}, ε={err:.2f})", fontsize=9)
        ax.set_xscale("log")
        ax.set_xlim(0.5, 500)
        ax.set_ylim(3.5, 8.5)
        ax.grid(linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
        if i == 0:
            ax.legend(fontsize=6, loc="lower left", frameon=True,
                      framealpha=0.9)
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].set_visible(False)
    fig.supxlabel("Joyner–Boore distance R$_{jb}$ (km)", fontsize=10)
    fig.supylabel("Moment magnitude M$_w$", fontsize=10)
    fig.suptitle("Selected ground-motion suite vs disaggregation target (Tr = 475 yr)",
                 fontsize=11, y=1.0)
    plt.tight_layout(rect=(0.015, 0.015, 1, 0.98))
    path = out_dir / "fig_recsel_MR_scatter.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Figure 4: CMS overlay (selected city or cities)
# ----------------------------------------------------------------------
def fig_recsel_CMS_overlay(data, out_dir: Path, cities):
    block = data.get("block_b_record_selection", {})
    n = len(cities)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n, 3.4), sharey=True)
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
                        color=PALETTE["band"], alpha=0.7,
                        label="Target CMS μ ± σ$_{ln}$")
        ax.plot(T, mu, color="black", lw=1.6, label="Target CMS mean")
        ax.plot(T, sel_mu, color=PALETTE["bldg"], lw=1.4, marker="o", ms=3.5,
                label="Selected geomean")
        Tcond = sel.get("T_cond_s")
        sa_t  = sel.get("target_Sa_Tcond_g")
        if Tcond and sa_t:
            ax.plot(Tcond, sa_t, marker="*", ms=14, color="#ffc107",
                    markeredgecolor="black", linewidth=0, zorder=5,
                    label=f"Sa(T*={Tcond}s)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Period T (s)")
        if k == 0:
            ax.set_ylabel("Sa (g)")
        vs30 = (rs.get("site", {}) or {}).get("Vs30_m_s", "?")
        err  = sel.get("mean_error_norm", float("nan"))
        ax.set_title(f"{city} (Vs30={vs30} m/s, ε={err:.2f})", fontsize=10)
        if k == 0:
            ax.legend(fontsize=7, loc="lower left", frameon=False)
        ax.grid(which="both", linestyle=":", alpha=0.5)
        ax.set_axisbelow(True)
    plt.tight_layout()
    path = out_dir / f"fig_recsel_CMS_overlay_{'_'.join(cities)}.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Figure 5: dominant-axis summary (one bar per city, colour = dominant)
# ----------------------------------------------------------------------
def fig_dominant_axis(data, out_dir: Path):
    rows = data.get("summary_table", [])
    cities = [r["city"] for r in rows]
    dom    = [r.get("sens_dominant_axis", "?") for r in rows]
    val    = [(r.get("sens_dominant_AAL_rel_range") or 0.0) * 100 for r in rows]
    colours = {"vs30": PALETTE["vs30"], "building": PALETTE["bldg"],
               "source_model": PALETTE["source"], "gmpe": PALETTE["gmpe"]}
    bar_colours = [colours.get(d, PALETTE["grey"]) for d in dom]

    # cap at 350% with annotation for outliers
    cap = 350
    val_plot = [min(v, cap) for v in val]

    x = np.arange(len(cities))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(x, val_plot, color=bar_colours,
           edgecolor="black", linewidth=0.4)
    for xi, raw, plotted in zip(x, val, val_plot):
        if raw > cap:
            ax.text(xi, plotted + 5, f"{raw:.0f}%↑",
                    ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(cities, rotation=35, ha="right")
    ax.set_ylabel("AAL relative range of dominant axis (%)")
    ax.set_title("Dominant epistemic axis at each city (Tr = 475 yr)")
    ax.set_ylim(0, cap + 30)
    # legend
    from matplotlib.patches import Patch
    handles = [Patch(color=PALETTE["vs30"], label="Site Vs30"),
               Patch(color=PALETTE["bldg"], label="Building taxonomy")]
    ax.legend(handles=handles, loc="upper left", frameon=False)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_axisbelow(True)
    plt.tight_layout()
    path = out_dir / "fig_dominant_axis_10cities.pdf"
    plt.savefig(path, dpi=DPI)
    plt.savefig(path.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="paper")
    ap.add_argument("--cms-cities", default="Vienna,Bucharest")
    args = ap.parse_args()

    data = _load(args.tag)
    out_dir = Path(__file__).resolve().parent / "figs"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig_tornado_4axis(data, out_dir)
    fig_sensitivity_10cities(data, out_dir)
    fig_recsel_MR_scatter(data, out_dir)
    fig_recsel_CMS_overlay(data, out_dir,
                           [c.strip() for c in args.cms_cities.split(",") if c.strip()])
    fig_dominant_axis(data, out_dir)
    print(f"\nAll figures (PDF+PNG, {DPI} dpi) saved in {out_dir}")


if __name__ == "__main__":
    main()
