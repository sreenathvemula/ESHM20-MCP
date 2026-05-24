"""make_architecture_fig.py — Figure 1 of the manuscript.

Renders a two-panel diagram at 600 DPI:
  (a) five-layer server architecture
  (b) representative end-to-end call flow for one user request,
      including plot emission, on-disk persistence, and session-report queueing.

Output: figure_1_architecture_call_flow.{pdf,png} in Figures/.
"""
import os
from pathlib import Path
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

matplotlib.rcParams.update({
    "font.family"   : "DejaVu Sans",
    "font.size"     : 10,
    "savefig.dpi"   : 600,
    "savefig.bbox"  : "tight",
    "pdf.fonttype"  : 42,
    "ps.fonttype"   : 42,
})

DPI = 600


def fig_layers(out_dir: Path):
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.5, 7.2),
                                      gridspec_kw={"width_ratios": [1.05, 1.00]})

    # ---- LEFT PANEL: layered stack ----
    layers = [
        ("L1 — Protocol adapter",
         "server.py",
         "JSON-RPC 2.0; 25 typed tools;\n"
         "schema validation; inline PNG plots.",
         "#90caf9"),
        ("L2 — Engineering domain & I/O layer",
         "domain_layer + tools + session_prefs + plotting + report",
         "Vocabulary translation; 4 workflows;\n"
         "CVD-safe plots; HTML session report.",
         "#a5d6a7"),
        ("L3 — Hazard kernel",
         "hazard_kernel + user_gmpe",
         "Hazard curves, UHS, spectra, CMS;\n"
         "per-TRT GMM override.",
         "#ffcc80"),
        ("L4 — Multi-tier cache",
         "session_store + hazard_cache",
         "L0 in-process LRU; L1 disk msgpack;\n"
         "L2 spatial-grid (0.1° × 50 m/s).",
         "#ce93d8"),
        ("L5 — Numerical core",
         "psha_engine + nrml_parser + vulnerability + esm_client",
         "OpenQuake PSHA; ESRM20 tables;\n"
         "Baker–Lee record selection (ESM).",
         "#ef9a9a"),
    ]
    n = len(layers)
    top, bottom = 9.5, 0.5
    h = (top - bottom) / n - 0.30
    y = top - h
    for name, mod, desc, col in layers:
        box = FancyBboxPatch((0.06, y), 0.88, h,
                             boxstyle="round,pad=0.02,rounding_size=0.03",
                             linewidth=1.0, edgecolor="black",
                             facecolor=col)
        ax_l.add_patch(box)
        ax_l.text(0.09, y + h - 0.20, name, fontsize=11.5, weight="bold")
        ax_l.text(0.09, y + h - 0.46, mod, fontsize=9.5,
                  style="italic", color="#222")
        ax_l.text(0.09, y + h - 0.68, desc, fontsize=9, va="top")
        y -= h + 0.30
    # outer flow arrows
    ax_l.annotate("", xy=(0.04, bottom + 0.2), xytext=(0.04, top + 0.15),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.7",
                                  color="black", lw=1.3))
    ax_l.text(0.012, (top + bottom) / 2, "request flow",
              rotation=90, va="center", fontsize=9)
    ax_l.annotate("", xy=(0.97, top + 0.15), xytext=(0.97, bottom + 0.2),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.7",
                                  color="black", lw=1.3))
    ax_l.text(0.998, (top + bottom) / 2,
              "JSON + inline plot + on-disk PNG + report entry",
              rotation=270, va="center", fontsize=9)
    ax_l.set_xlim(-0.02, 1.04)
    ax_l.set_ylim(bottom - 0.1, top + 0.4)
    ax_l.axis("off")
    ax_l.set_title("(a) Five-layer server architecture", fontsize=12.5, pad=8)

    # ---- RIGHT PANEL: representative call flow ----
    steps = [
        ('User prompt: "AAL of a four-storey RC frame in Athens, EC8 site C?"',
         "#fff9c4"),
        ("L1 — agent picks `estimate_loss`; schema validated.",
         "#90caf9"),
        ("L2 — resolve city → (37.98°N, 23.73°E);  EC8 C → Vs30 = 270;\n"
         "RC_mid_rise → CR-LFINF-CDM-0H4, T* = 1.0 s.",
         "#a5d6a7"),
        ("L3 — kernel requests hcurves at site, IMTs = {PGA, SA}.",
         "#ffcc80"),
        ("L4 — L0 / L1 cache miss → forward to L5.",
         "#ce93d8"),
        ("L5 — OpenQuake PSHA on top-3 ASM ⊕ top-2 FSM,\n"
         "central GMPE per TRT → hcurves dict.",
         "#ef9a9a"),
        ("L4 — cache result; L3 returns HazardResult.",
         "#ce93d8"),
        ("L2 — convolves hcurves × ESRM20 vulnerability →\n"
         "AAL + return-period losses; renders 2 plots;\n"
         "saves PNG; appends entry to report buffer.",
         "#a5d6a7"),
        ("L1 — JSON + inline PNG content block;\n"
         "report buffer holds entry until generate_report.",
         "#90caf9"),
    ]
    n = len(steps)
    top, bottom = 9.7, 0.3
    h = (top - bottom) / n - 0.15
    y = top - h
    for txt, col in steps:
        box = FancyBboxPatch((0.05, y), 0.90, h,
                             boxstyle="round,pad=0.02,rounding_size=0.02",
                             linewidth=0.8, edgecolor="black", facecolor=col)
        ax_r.add_patch(box)
        ax_r.text(0.50, y + h / 2, txt, fontsize=8.6,
                  ha="center", va="center")
        if y - 0.15 > bottom:
            ax_r.annotate("", xy=(0.50, y - 0.13), xytext=(0.50, y - 0.02),
                          arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.40",
                                          color="black", lw=0.9))
        y -= h + 0.15
    ax_r.set_xlim(0, 1)
    ax_r.set_ylim(bottom - 0.2, top + 0.2)
    ax_r.axis("off")
    ax_r.set_title("(b) Representative end-to-end call flow", fontsize=12.5, pad=8)

    plt.tight_layout()
    p = out_dir / "figure_1_architecture_call_flow.pdf"
    plt.savefig(p, dpi=DPI)
    plt.savefig(p.with_suffix(".png"), dpi=DPI)
    plt.close(fig)
    print(f"wrote {p}")
    print(f"wrote {p.with_suffix('.png')}")


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_layers(out_dir)
