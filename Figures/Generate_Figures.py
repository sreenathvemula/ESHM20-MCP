from __future__ import annotations
import io, json, os, sys, urllib.request, warnings, zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import numpy as np
import geopandas as gpd

warnings.filterwarnings("ignore")

#  Portable paths 
def _resolve_output_dir() -> Path:
    env = os.environ.get("OUTPUT_DIR", "").strip()
    if env:
        d = Path(env)
    else:
        try:
            d = Path(__file__).resolve().parent
        except NameError:
            d = Path.cwd()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_val_json() -> Path | None:
    """
    Search for psa_val_fast_nasm3_nfsm2_gmpe1*.json in a prioritised list of candidate directories.

    Directory search order
    
    1. ESHM20/Validation/  (sibling of the Figures/ folder that contains this script)
    2. The script's own directory  (ESHM20/Figures/)
    3. Current working directory
    4. ../Data/ relative to cwd
    5. Any path given by the DATA_DIR environment variable
    6. Any path given by the MCP_DIR environment variable

    Within each directory, files are matched with the glob ``psa_val_fast_nasm3_nfsm2_gmpe1*.json``
    and the first match (alphabetically) is returned.
    """
    candidate_dirs: list[Path] = []

    try:
        script_dir = Path(__file__).resolve().parent
        # PRIMARY: ESHM20/Validation/ — sibling of Figures/
        candidate_dirs.append(script_dir.parent / "Validation")
        # SECONDARY: ESHM20/Data/
        candidate_dirs.append(script_dir.parent / "Data")
        # TERTIARY: alongside the script itself
        candidate_dirs.append(script_dir)
    except NameError:
        pass

    # cwd variants
    candidate_dirs.append(Path.cwd().parent / "Validation")
    candidate_dirs.append(Path.cwd())
    candidate_dirs.append(Path.cwd().parent / "Data")

    # Optional environment overrides
    for env_var in ("DATA_DIR", "MCP_DIR"):
        val = os.environ.get(env_var, "").strip()
        if val:
            candidate_dirs.append(Path(val))

    for directory in candidate_dirs:
        matches = sorted(directory.glob("psa_val_fast_nasm3_nfsm2_gmpe1*.json"))
        if matches:
            return matches[0]

    return None


OUTPUT_DIR = _resolve_output_dir()
DPI = 600

#  Natural Earth download helper 
NE_BASE = "https://naciscdn.org/naturalearth/110m"
NE_LAYERS = {
    "countries": (f"{NE_BASE}/cultural/ne_110m_admin_0_countries.zip",
                  "ne_110m_admin_0_countries.shp"),
    "ocean":     (f"{NE_BASE}/physical/ne_110m_ocean.zip",
                  "ne_110m_ocean.shp"),
    "lakes":     (f"{NE_BASE}/physical/ne_110m_lakes.zip",
                  "ne_110m_lakes.shp"),
}


def _ensure_ne_layer(name: str) -> Path:
    """Download and cache a Natural Earth layer; return path to .shp file."""
    cache_dir = OUTPUT_DIR / "ne_data" / name
    url, shp_name = NE_LAYERS[name]
    shp_path = cache_dir / shp_name
    if shp_path.exists():
        return shp_path
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading Natural Earth layer: {name} …", flush=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        zdata = resp.read()
    with zipfile.ZipFile(io.BytesIO(zdata)) as zf:
        zf.extractall(cache_dir)
    return shp_path


#  Colours 
COLORS = {
    "background": "#F7F6F2", "surface": "#FBFBF9", "border": "#D4D1CA",
    "text":       "#28251D", "muted":   "#7A7974", "teal":   "#20808D",
    "dark_teal":  "#1B474D", "rust":    "#A84B2F", "gold":   "#D19900",
    "purple":     "#7A39BB", "blue":    "#006494", "red":    "#A13544",
    "green":      "#437A22",
}

TECTONIC_MAP = {
    "Oslo":       "Craton / stable", "Stockholm":   "Craton / stable",
    "Copenhagen": "Craton / stable", "Berlin":      "Craton / stable",
    "Hamburg":    "Craton / stable", "Warsaw":      "Craton / stable",
    "Helsinki":   "Craton / stable", "Tallinn":     "Craton / stable",
    "Riga":       "Craton / stable", "Vilnius":     "Craton / stable",
    "Dublin":     "Atlantic / offshore", "London":  "Atlantic / offshore",
    "Lisbon":     "Atlantic / offshore",
    "Paris":      "Active shallow crust", "Madrid":    "Active shallow crust",
    "Vienna":     "Active shallow crust", "Zurich":    "Active shallow crust",
    "Basel":      "Active shallow crust", "Geneva":    "Active shallow crust",
    "Munich":     "Active shallow crust", "Prague":    "Active shallow crust",
    "Bratislava": "Active shallow crust", "Budapest":  "Active shallow crust",
    "Ljubljana":  "Active shallow crust", "Zagreb":    "Active shallow crust",
    "Sarajevo":   "Active shallow crust", "Belgrade":  "Active shallow crust",
    "Skopje":     "Active shallow crust", "Tirana":    "Active shallow crust",
    "Dubrovnik":  "Active shallow crust", "Naples":    "Active shallow crust",
    "Rome":       "Active shallow crust", "Milan":     "Active shallow crust",
    "Istanbul":   "Active shallow crust", "Ankara":    "Active shallow crust",
    "Athens":     "Subduction / deep",   "Thessaloniki": "Subduction / deep",
    "Izmir":      "Subduction / deep",
    "Bucharest":  "Vrancea intermediate", "Focsani":   "Vrancea intermediate",
    "Chisinau":   "Vrancea intermediate",
    "Reykjavik":  "Iceland volcanic",     "Akureyri":  "Iceland volcanic",
    "Nice":       "Active shallow crust",
}

OUTLIERS = {"Chisinau", "Bucharest", "Berlin", "Dublin"}

MAE_CMAP = LinearSegmentedColormap.from_list("mae_cmap", [
    (0.00, "#2b7d4b"), (0.18, "#6ab84e"), (0.40, "#d4e852"),
    (0.60, "#f5c518"), (0.78, "#e86e2a"), (1.00, "#b01c2e"),
], N=256)
VMIN, VMAX = 0.0, 0.60


#  Drawing primitives 
def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family":      "DejaVu Sans",
        "font.size":        9,
        "axes.titlesize":   12,
        "axes.labelsize":   9,
        "xtick.labelsize":  7,
        "ytick.labelsize":  8,
        "figure.facecolor": COLORS["background"],
        "axes.facecolor":   COLORS["background"],
        "savefig.facecolor":COLORS["background"],
    })


def rbox(ax, B, text, fc=None, ec=None, lw=1.4, fs=8.5,
         bold=False, alpha=1.0) -> None:
    """Rounded rectangle with centred label. B = (x, y, w, h)."""
    x, y, w, h = B
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        linewidth=lw, edgecolor=ec or COLORS["border"],
        facecolor=fc or COLORS["surface"], alpha=alpha, zorder=3,
    ))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs,
            color=COLORS["text"], weight="bold" if bold else "normal",
            zorder=4, linespacing=1.35)


def farrow(ax, A, B, color=None, lw=1.5, ms=14,
           style="arc3,rad=0.0") -> None:
    ax.add_patch(FancyArrowPatch(
        A, B, arrowstyle="-|>", mutation_scale=ms,
        connectionstyle=style,
        color=color or COLORS["muted"],
        linewidth=lw, shrinkA=3, shrinkB=3, zorder=5,
    ))


def top(B, f=0.5): return (B[0]+B[2]*f, B[1]+B[3])
def bot(B, f=0.5): return (B[0]+B[2]*f, B[1])
def lft(B, f=0.5): return (B[0],        B[1]+B[3]*f)
def rgt(B, f=0.5): return (B[0]+B[2],   B[1]+B[3]*f)


# Figure 1 – Five-layer architecture + estimate_loss call flow
def make_architecture_call_flow() -> Path:
    setup_mpl()
    fig = plt.figure(figsize=(13.8, 7.8), dpi=DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.30], wspace=0.06,
                          left=0.02, right=0.98, top=0.94, bottom=0.04)
    ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1])
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    fig.text(0.020, 0.965, "(a) Layered server architecture",
             fontsize=12, weight="bold", color=COLORS["text"])
    fig.text(0.530, 0.965, "(b) End-to-end call flow for a loss query",
             fontsize=12, weight="bold", color=COLORS["text"])

    # Left: layer stack — functional descriptions only (no .py file names)
    layers = [
        ("LLM client\n(MCP-compatible host: e.g. desktop chat or coding assistant)",
         COLORS["surface"], "#28251D", 1.8),
        ("Layer 1  ·  Protocol adapter\nJSON-RPC tool registry, schema validation, progress events",
         "#E7F3F4", COLORS["teal"], 1.4),
        ("Layer 2  ·  Engineering domain layer\nSite-class translation, taxonomy resolution, workflow orchestration",
         "#F1EEE7", "#8B6914", 1.4),
        ("Layer 3  ·  Engine-agnostic hazard kernel\nAbstract operations: hazard curve, UHS, spectrum, CMS, scenario",
         "#E8F0EA", COLORS["green"], 1.4),
        ("Layer 4  ·  Multi-tier cache\nIn-session, on-disk, and remote-data caches; spatial reuse across queries",
         "#F7E9E4", COLORS["rust"], 1.4),
        ("Layer 5  ·  Numerical engine and source-model parser\nOpenQuake hazardlib core; ESHM20 NRML/XML loader; logic-tree handler",
         "#EDE8F4", COLORS["purple"], 1.4),
    ]
    y, h, gap = 0.85, 0.106, 0.020
    for i, (lbl, fc, ec, lw) in enumerate(layers):
        rbox(ax1, (0.04, y, 0.92, h), lbl, fc=fc, ec=ec, lw=lw,
             fs=8.0, bold=(i == 0))
        if i < len(layers) - 1:
            farrow(ax1, (0.50, y), (0.50, y - gap + 0.003),
                   color=COLORS["border"], lw=1.0, ms=9)
        y -= h + gap
    ax1.text(0.04, 0.030,
             "Requests propagate downward; structured JSON results return upward.",
             fontsize=7.6, color=COLORS["muted"], style="italic")
    ax1.plot([1.0, 1.0], [0.0, 1.0], color=COLORS["border"], lw=0.8,
             transform=ax1.transAxes, clip_on=False)

    # Right: call flow DAG (functional, no filenames)
    Q  = (0.18, 0.83, 0.64, 0.11)
    CL = (0.03, 0.64, 0.28, 0.09)
    VS = (0.69, 0.64, 0.28, 0.09)
    CA = (0.03, 0.46, 0.28, 0.09)
    PS = (0.37, 0.46, 0.28, 0.09)
    EX = (0.03, 0.28, 0.28, 0.09)
    FR = (0.37, 0.28, 0.28, 0.09)
    AL = (0.69, 0.28, 0.28, 0.09)
    JS = (0.22, 0.07, 0.56, 0.10)

    rbox(ax2, Q,  'Plain-language query\n"What is the average annual loss for\nunreinforced masonry housing in Tirana?"',
         fc="#E7F3F4", ec=COLORS["teal"], lw=1.8, fs=8.0, bold=True)
    rbox(ax2, CL, "Geocoding\ncity name → coordinates",
         fc="#FBFBF9", ec=COLORS["border"], lw=1.2, fs=7.8)
    rbox(ax2, VS, "Site characterisation\ntopographic V$_{S30}$ proxy or override",
         fc="#FBFBF9", ec=COLORS["border"], lw=1.2, fs=7.8)
    rbox(ax2, CA, "Spatial cache lookup\nreuse adjacent hazard curves",
         fc="#F7E9E4", ec=COLORS["rust"], lw=1.2, fs=7.8)
    rbox(ax2, PS, "Probabilistic seismic\nhazard analysis",
         fc="#EDE8F4", ec=COLORS["purple"], lw=1.6, fs=8.0, bold=True)
    rbox(ax2, EX, "Exposure resolution\nbuilding stock, replacement cost",
         fc="#E8F0EA", ec=COLORS["green"], lw=1.2, fs=7.8)
    rbox(ax2, FR, "Vulnerability mapping\nloss ratio vs spectral acceleration",
         fc="#F1EEE7", ec="#8B6914", lw=1.6, fs=8.0, bold=True)
    rbox(ax2, AL, "Risk integration\nAAL and return-period losses",
         fc="#F1EEE7", ec="#8B6914", lw=1.2, fs=7.8)
    rbox(ax2, JS, "Structured response\nAAL, damage probabilities, provenance, caveats",
         fc="#E7F3F4", ec=COLORS["teal"], lw=1.8, fs=8.0, bold=True)

    tc, mc = COLORS["teal"], COLORS["muted"]
    farrow(ax2, bot(Q, 0.25), top(CL, 0.50), tc, style="arc3,rad=0.25")
    farrow(ax2, bot(Q, 0.75), top(VS, 0.50), tc, style="arc3,rad=-0.25")
    farrow(ax2, bot(CL),      top(CA),        mc)
    farrow(ax2, bot(VS),      top(PS, 0.80),  mc, style="arc3,rad=0.20")
    farrow(ax2, rgt(CA),      lft(PS),        mc)
    farrow(ax2, bot(PS),      top(FR),        mc)
    farrow(ax2, rgt(EX),      lft(FR),        mc)
    farrow(ax2, rgt(FR),      lft(AL),        tc)
    farrow(ax2, bot(AL, 0.50), top(JS, 0.78), tc, style="arc3,rad=-0.22")

    nums = "①②③④⑤⑥⑦⑧⑨"
    for i, B in enumerate([Q, CL, VS, CA, PS, EX, FR, AL, JS]):
        ax2.text(B[0]+0.016, B[1]+B[3]-0.018, nums[i],
                 fontsize=7, color=COLORS["muted"], va="top", zorder=6)
    ax2.text(0.03, 0.020,
             "Geocoding, site characterisation, hazard, exposure and vulnerability "
             "steps execute autonomously and are returned with full provenance.",
             fontsize=7.5, color=COLORS["muted"], style="italic")

    OUT = OUTPUT_DIR / "figure_1_architecture_call_flow.png"
    fig.savefig(OUT, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT}")
    return OUT


# Figure S1 – MCP Tool Inventory
def make_tool_inventory_flow() -> Path:
    setup_mpl()
    fig, ax = plt.subplots(figsize=(13.0, 7.2), dpi=DPI)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.02, 0.975, "MCP tool inventory: all 18 registered tools",
            fontsize=13, weight="bold", color=COLORS["text"], va="top")
    ax.text(0.02, 0.938,
            "Tools grouped by user intent. Workflow tools compose setup, "
            "hazard, exposure and vulnerability calls into end-to-end "
            "engineering outputs.",
            fontsize=8.5, color=COLORS["muted"], va="top")

    COL_W = 0.210
    GAPS  = [0.022, 0.263, 0.504, 0.745]
    groups = [
        ("Setup & discovery",
         ["download_eshm20_data", "get_city_location", "cache_stats",
          "session_store_clear", "help"],
         "#E7F3F4", COLORS["teal"]),
        ("Base hazard",
         ["compute_hazard", "compute_uhs", "compute_spectrum", "compute_cms"],
         "#EDE8F4", COLORS["purple"]),
        ("Vulnerability & risk",
         ["compute_fragility", "compute_damage", "compute_risk",
          "list_building_types", "get_city_exposure"],
         "#F1EEE7", "#8B6914"),
        ("Engineering workflows",
         ["design_spectrum", "estimate_loss", "evaluate_retrofit", "compute_scenario"],
         "#E8F0EA", COLORS["green"]),
    ]
    HEADER_Y   = 0.775; HEADER_H  = 0.090
    TOOL_START = 0.665; TOOL_H    = 0.073; TOOL_STEP = 0.085

    for (title, tools, fc, ec), x in zip(groups, GAPS):
        rbox(ax, (x, HEADER_Y, COL_W, HEADER_H), title,
             fc=fc, ec=ec, lw=1.8, fs=9.2, bold=True)
        y = TOOL_START
        for tool in tools:
            rbox(ax, (x, y, COL_W, TOOL_H), tool,
                 fc=COLORS["surface"], ec=COLORS["border"], lw=0.9, fs=8.0)
            y -= TOOL_STEP

    arrow_y = 0.278; cap_y = 0.232
    caps = ["site & cache context", "hazard curves & spectra",
            "loss functions & exposure"]
    for i, cap in enumerate(caps):
        farrow(ax,
               (GAPS[i]+COL_W+0.006, arrow_y),
               (GAPS[i+1]-0.006,     arrow_y),
               color=COLORS["teal"], lw=1.7, ms=13)
        ax.text((GAPS[i]+COL_W+GAPS[i+1])/2, cap_y, cap,
                ha="center", fontsize=7.8, color=COLORS["muted"])

    rbox(ax, (0.022, 0.038, 0.956, 0.155),
         "LLM agent receives JSON-schema tool definitions · "
         "selects the appropriate tools\n"
         "chains calls across groups · "
         "returns a cited plain-language interpretation to the user",
         fc="#FBFBF9", ec=COLORS["border"], lw=1.6, fs=9.2, bold=True)

    out = OUTPUT_DIR / "figure_s1_tool_inventory_flow.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# Figure S2 – Dual European MAE maps
# MAE values are read live from the validation JSON produced by
# psa_validation.py, located at  ESHM20/Validation/psa_val_fast_nasm3_nfsm2_gmpe1*.json
# (one directory level above this script's ESHM20/Figures/ folder).
def make_mae_validation(out_name: str = "figure_s2_mae_validation_maps.png") -> Path:
    out = OUTPUT_DIR / out_name

    #  Load JSON 
    p = _find_val_json()
    if p is None:
        print(
            "  WARNING: No psa_val_fast_nasm3_nfsm2_gmpe1*.json found – skipping figure S2.\n"
            "  Expected location: ESHM20/Validation/psa_val_fast_nasm3_nfsm2_gmpe1*.json\n"
            "  Alternatively set the DATA_DIR environment variable.",
            file=sys.stderr,
        )
        return out

    print(f"  Using validation file: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))

    rows: list[tuple[str, float, float, float, float]] = []
    for item in raw["results"]:
        city  = item["city"]
        lon   = float(item.get("lon", 0))
        lat   = float(item.get("lat", 0))
        m475  = float(item["rp"]["475"]["mae_ln"])
        m2475 = float(item["rp"]["2475"]["mae_ln"])
        rows.append((city, lon, lat, m475, m2475))
    n = len(rows)
    print(f"  Loaded MAE values for {n} cities from JSON.")

    #  Natural Earth layers 
    countries_shp = _ensure_ne_layer("countries")
    ocean_shp     = _ensure_ne_layer("ocean")
    lakes_shp     = _ensure_ne_layer("lakes")

    BBOX = (-25, 34, 45, 72)   # minx, miny, maxx, maxy — slightly tightened
    world = gpd.read_file(countries_shp).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    ocean = gpd.read_file(ocean_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    lakes = gpd.read_file(lakes_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]

    norm = Normalize(vmin=VMIN, vmax=VMAX)
    # Cities are highlighted per panel when MAE(ln) > 0.20 (data-driven);
    # offsets keep the value labels from colliding (esp. the Balkan cluster).
    MAE_HIGHLIGHT = 0.25
    OUTLIER_OFFSETS = {
        "Chisinau":  (+0.7, +0.9),
        "Bucharest": (+0.7, -1.1),
        "Berlin":    (-0.7, +0.9),
        "Tirana":    (-1.0, +0.6),
        "Nice":      (+0.4, -1.2),
        "Ljubljana": (+0.7, +0.8),
        "Porto":     (-0.5, -1.2),
        "Bern":      (-1.1, +0.5),
        "Athens":    (+0.7, -1.0),
        "Vlore":     (-1.0, -0.9),
        "Reykjavik": (+0.8, -0.6),
    }

    # Two side-by-side Europe panels with the same modest gap that
    # plt.subplots produces by default for the recsel CMS-overlay figure.
    # Panel aspect = data BBOX aspect so each map fills its axes; the
    # gap between panels is figure background (no ocean-band trick).
    OCEAN = "#C8DCE8"
    PANEL_W_IN   = 7.2
    PANEL_H_IN   = PANEL_W_IN / 1.84
    BOTTOM_STRIP = 1.90
    TOP_STRIP    = 0.70
    FIG_W = 2 * PANEL_W_IN
    FIG_H = PANEL_H_IN + BOTTOM_STRIP + TOP_STRIP
    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_W, FIG_H), dpi=DPI,
        facecolor=COLORS["background"],
        gridspec_kw={"wspace": 0.05},
    )
    fig.subplots_adjust(left=0.02, right=0.98,
                        top=1 - TOP_STRIP / FIG_H,
                        bottom=BOTTOM_STRIP / FIG_H)

    PANELS = [
        ("475-year return period",  "m475"),
        ("2475-year return period", "m2475"),
    ]

    for ax, (panel_title, attr) in zip(axes, PANELS):
        ax.set_facecolor(OCEAN)
        ax.set_xlim(BBOX[0], BBOX[2])
        ax.set_ylim(BBOX[1], BBOX[3])
        ax.set_aspect("auto")           # fill the panel completely

        # aspect=None prevents geopandas from resetting ax.set_aspect
        # back to 'equal'. Without this, maps occupy only part of the
        # panel and a huge band of figure background appears between
        # the two return-period panels.
        ocean.plot(ax=ax, color=OCEAN, alpha=0.60, zorder=0, aspect=None)
        world.plot(ax=ax, color="#EFEBE0", edgecolor="#B8B4A4",
                   linewidth=0.45, linestyle="--", zorder=1, aspect=None)
        lakes.plot(ax=ax, color="#C8DCE8", alpha=0.65, zorder=2, aspect=None)

        # Lightweight grid
        for xg in range(-20, 46, 10):
            ax.axvline(xg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(xg, BBOX[1]+0.4, f"{xg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="center", va="bottom", zorder=3)
        for yg in range(35, 73, 5):
            ax.axhline(yg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(BBOX[0]+0.5, yg, f"{yg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="left", va="center", zorder=3)

        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)

        #  City circles 
        for city, lon, lat, m475_, m2475_ in rows:
            val     = m475_ if attr == "m475" else m2475_
            color   = MAE_CMAP(norm(val))
            is_out  = val > MAE_HIGHLIGHT          # data-driven: MAE(ln) > 0.20
            sz      = 72 if is_out else 40

            if is_out:
                ax.scatter(lon, lat, s=sz*2.8, facecolor="none",
                           edgecolor="#1A1A1A", linewidth=1.6, zorder=7)
            ax.scatter(lon, lat, s=sz, color=color,
                       edgecolor="#333333" if is_out else "#44444444",
                       linewidth=0.5, zorder=8, alpha=0.93)

            if is_out:
                dx, dy = OUTLIER_OFFSETS.get(city, (0.5, 0.7))
                t = ax.text(lon+dx, lat+dy, f"{city}: {val:.2f}",
                            fontsize=6.8, weight="bold", color="#1A1A1A",
                            ha="left" if dx > 0 else "right", va="bottom",
                            zorder=9)
                t.set_path_effects(
                    [pe.withStroke(linewidth=2.5, foreground="white")])

        ax.set_title(panel_title, fontsize=10.5, weight="bold",
                     color=COLORS["text"], pad=6)

    # Shared colorbar — top portion of the bottom strip
    cbar_y    = 0.62 * BOTTOM_STRIP / FIG_H
    cbar_h    = 0.10 * BOTTOM_STRIP / FIG_H
    cbar_ax = fig.add_axes([0.16, cbar_y, 0.68, cbar_h])
    sm = ScalarMappable(cmap=MAE_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("MAE(ln) of spectral acceleration",
                   fontsize=10, color=COLORS["text"], labelpad=5)
    cbar.ax.tick_params(labelsize=8.5, length=4)
    cbar.set_ticks([0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60])

    # Legend
    hl = [
        mpatches.Patch(fc=MAE_CMAP(norm(0.05)),  ec="#44444466", lw=0.5,
                       label="< 0.10  excellent"),
        mpatches.Patch(fc=MAE_CMAP(norm(0.175)), ec="#44444466", lw=0.5,
                       label="0.10–0.25  good"),
        mpatches.Patch(fc=MAE_CMAP(norm(0.325)), ec="#44444466", lw=0.5,
                       label="0.25–0.40  elevated"),
        mpatches.Patch(fc=MAE_CMAP(norm(0.52)),  ec="#44444466", lw=0.5,
                       label="> 0.40  high error"),
        plt.Line2D([0], [0], marker="o", ls="", ms=9, mfc="none",
                   mec="#1A1A1A", mew=1.5, label="Notable Outliers"),
    ]
    legend_y = 0.07 * BOTTOM_STRIP / FIG_H
    fig.legend(handles=hl, loc="lower center", ncol=5,
               bbox_to_anchor=(0.50, legend_y),
               fontsize=9.0, framealpha=0.0,
               handlelength=1.5, handleheight=1.0, handletextpad=0.5,
               columnspacing=2.0)

    fig.suptitle(
        "PSHA validation against SHARE reference spectra",
        fontsize=13, weight="bold", color=COLORS["text"],
        y=1 - 0.35 * TOP_STRIP / FIG_H,
    )

    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


# --------------------------------------------------------------------
# PGA-value map across the 73-city validation panel.
# Same layout as the MAE map (Fig 3) but markers are coloured by the
# absolute peak ground acceleration extracted from the validation JSON.
# Useful to demonstrate that "high MAE at cratonic sites" coincides with
# essentially zero absolute hazard, and to contrast with the genuinely
# high-hazard Mediterranean/Vrancea cities.
# --------------------------------------------------------------------
PGA_CMAP = LinearSegmentedColormap.from_list("pga_cmap", [
    (0.00, "#F1F4F7"),   # near-zero hazard (cratonic)
    (0.05, "#C8E2D6"),
    (0.15, "#6FB494"),
    (0.30, "#D9C24A"),
    (0.55, "#D87633"),
    (1.00, "#9E2F2E"),   # very high hazard
], N=256)


def make_pga_map(out_name: str = "fig_pga_map.png",
                 vmin: float = 0.0, vmax: float = 0.6) -> Path:
    """Two-panel European map showing the actual PGA (g) at 475-yr and
    2475-yr return periods at the validation cities, colour-coded by
    absolute hazard level. Markers above vmax sit at the top of the
    colour scale (extend='max')."""
    out = OUTPUT_DIR / out_name

    p = _find_val_json()
    if p is None:
        print(f"  WARNING: No validation JSON found – skipping {out_name}.", file=sys.stderr)
        return out
    raw = json.loads(p.read_text(encoding="utf-8"))

    rows: list[tuple[str, float, float, float, float]] = []
    for item in raw["results"]:
        city = item["city"]
        lon  = float(item.get("lon", 0))
        lat  = float(item.get("lat", 0))
        pga475  = float(item["rp"]["475"]["spectrum"]["0"])
        pga2475 = float(item["rp"]["2475"]["spectrum"]["0"])
        rows.append((city, lon, lat, pga475, pga2475))
    n = len(rows)
    print(f"  Loaded PGA values for {n} cities.")

    countries_shp = _ensure_ne_layer("countries")
    ocean_shp     = _ensure_ne_layer("ocean")
    lakes_shp     = _ensure_ne_layer("lakes")

    BBOX = (-25, 34, 45, 72)
    world = gpd.read_file(countries_shp).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    ocean = gpd.read_file(ocean_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    lakes = gpd.read_file(lakes_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]

    PANEL_W_IN   = 7.2
    PANEL_H_IN   = PANEL_W_IN / 1.84
    BOTTOM_STRIP = 1.40
    TOP_STRIP    = 0.22   # title removed (caption in manuscript), tighten margin
    FIG_W = 2 * PANEL_W_IN
    FIG_H = PANEL_H_IN + BOTTOM_STRIP + TOP_STRIP

    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_W, FIG_H), dpi=DPI,
        facecolor=COLORS["background"],
        gridspec_kw={"wspace": 0.05},
    )
    fig.subplots_adjust(left=0.02, right=0.98,
                        top=1 - TOP_STRIP / FIG_H,
                        bottom=BOTTOM_STRIP / FIG_H)

    norm = Normalize(vmin=vmin, vmax=vmax)
    LABEL_OFFSETS = {
        "Bucharest": (+0.7, -1.1), "Chisinau":  (+0.7, +0.9),
        "Istanbul":  (+0.8, +0.5), "Athens":    (+0.7, -0.9),
        "Naples":    (+0.7, -0.9), "Reykjavik": (+0.8, +0.6),
    }
    LABEL_CITIES = set(LABEL_OFFSETS)

    OCEAN = "#C8DCE8"
    PANELS = [
        ("475-year return period",  3),
        ("2475-year return period", 4),
    ]
    for ax, (title, idx) in zip(axes, PANELS):
        ax.set_facecolor(OCEAN)
        ax.set_xlim(BBOX[0], BBOX[2])
        ax.set_ylim(BBOX[1], BBOX[3])
        ax.set_aspect("auto")

        # Pass aspect=None so geopandas does NOT reset ax.set_aspect to
        # 'equal' (its default). Without this, the maps render at
        # geographic aspect inside a wider panel, producing big empty
        # bands of figure background between the two return-period
        # panels.
        ocean.plot(ax=ax, color=OCEAN, alpha=0.60, zorder=0, aspect=None)
        world.plot(ax=ax, color="#EFEBE0", edgecolor="#B8B4A4",
                   linewidth=0.45, linestyle="--", zorder=1, aspect=None)
        lakes.plot(ax=ax, color=OCEAN, alpha=0.65, zorder=2, aspect=None)

        for xg in range(-20, 46, 10):
            ax.axvline(xg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(xg, BBOX[1]+0.4, f"{xg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="center", va="bottom", zorder=3)
        for yg in range(35, 73, 5):
            ax.axhline(yg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(BBOX[0]+0.5, yg, f"{yg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="left", va="center", zorder=3)

        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False,
                       labelleft=False, labelbottom=False)

        for city, lon, lat, p475, p2475 in rows:
            val = p475 if idx == 3 else p2475
            color = PGA_CMAP(norm(val))
            ax.scatter(lon, lat, s=42, color=color,
                       edgecolor="#333333", linewidth=0.4,
                       zorder=8, alpha=0.95)
            if city in LABEL_CITIES:
                dx, dy = LABEL_OFFSETS[city]
                t = ax.text(lon+dx, lat+dy, f"{city}: {val:.2f}g",
                            fontsize=6.6, weight="bold", color="#1A1A1A",
                            ha="left" if dx > 0 else "right", va="bottom",
                            zorder=9)
                t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])

        ax.set_title(title, fontsize=10.5, weight="bold",
                     color=COLORS["text"], pad=6)

    # Shared horizontal colorbar at the bottom
    cbar_ax = fig.add_axes([0.16, 0.60 * BOTTOM_STRIP / FIG_H, 0.68,
                            0.10 * BOTTOM_STRIP / FIG_H])
    sm = ScalarMappable(cmap=PGA_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("Peak ground acceleration on rock-equivalent reference (g)",
                   fontsize=10, color=COLORS["text"], labelpad=5)
    cbar.ax.tick_params(labelsize=8.5, length=4)
    cbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60])

    # Categorical legend below colorbar
    legend_handles = [
        mpatches.Patch(fc=PGA_CMAP(norm(0.01)), ec="#44444466", lw=0.5,
                       label="< 0.05  negligible hazard"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.10)), ec="#44444466", lw=0.5,
                       label="0.05–0.15  low"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.22)), ec="#44444466", lw=0.5,
                       label="0.15–0.30  moderate"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.42)), ec="#44444466", lw=0.5,
                       label="0.30–0.55  high"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.75)), ec="#44444466", lw=0.5,
                       label="> 0.55  very high"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.50, 0.08 * BOTTOM_STRIP / FIG_H),
               fontsize=9.0, framealpha=0.0,
               handlelength=1.5, handleheight=1.0, handletextpad=0.5,
               columnspacing=1.8)

    # Header removed — figure caption in the manuscript carries the description.
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


def make_sbr_pga_map(json_path: str | Path,
                     out_name: str = "fig_sbr_pga_map.png",
                     vmin: float = 0.0, vmax: float = 0.6,
                     title: str = ("Peak ground acceleration under "
                                   "Sreenath et al. (2023) [shallow] + "
                                   "Manea et al. (2022) [Vrancea] substitution")) -> Path:
    """Two-panel European map of SBR-PSHA PGA at 475 and 2475 yr.

    Reads the JSON produced by SBR/sbr_psha_73cities.py. Each entry has
    rp.475.PGA and rp.2475.PGA already in g, on the VS30_BEDROCK rock-
    equivalent reference. Layout matches make_pga_map() exactly.
    """
    out = OUTPUT_DIR / out_name
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    rows: list[tuple[str, float, float, float, float]] = []
    for item in raw["results"]:
        if "error" in item or "rp" not in item:
            continue
        pga475  = item["rp"]["475"].get("PGA")
        pga2475 = item["rp"]["2475"].get("PGA")
        if pga475 is None or pga2475 is None:
            continue
        rows.append((item["city"], float(item["lon"]), float(item["lat"]),
                     float(pga475), float(pga2475)))
    n = len(rows)
    print(f"  Loaded SBR PGA for {n} cities from {json_path}")

    countries_shp = _ensure_ne_layer("countries")
    ocean_shp     = _ensure_ne_layer("ocean")
    lakes_shp     = _ensure_ne_layer("lakes")
    BBOX = (-25, 34, 45, 72)
    world = gpd.read_file(countries_shp).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    ocean = gpd.read_file(ocean_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]
    lakes = gpd.read_file(lakes_shp    ).cx[BBOX[0]:BBOX[2], BBOX[1]:BBOX[3]]

    PANEL_W_IN   = 7.2
    PANEL_H_IN   = PANEL_W_IN / 1.84
    BOTTOM_STRIP = 1.40
    TOP_STRIP    = 0.22   # title removed (caption in manuscript), tighten margin
    FIG_W = 2 * PANEL_W_IN
    FIG_H = PANEL_H_IN + BOTTOM_STRIP + TOP_STRIP

    fig, axes = plt.subplots(
        1, 2, figsize=(FIG_W, FIG_H), dpi=DPI,
        facecolor=COLORS["background"],
        gridspec_kw={"wspace": 0.05},
    )
    fig.subplots_adjust(left=0.02, right=0.98,
                        top=1 - TOP_STRIP / FIG_H,
                        bottom=BOTTOM_STRIP / FIG_H)

    norm = Normalize(vmin=vmin, vmax=vmax)
    OCEAN = "#C8DCE8"
    LABEL_OFFSETS = {
        "Bucharest": (+0.7, -1.1), "Chisinau":  (+0.7, +0.9),
        "Istanbul":  (+0.8, +0.5), "Athens":    (+0.7, -0.9),
        "Naples":    (+0.7, -0.9), "Reykjavik": (+0.8, +0.6),
    }
    LABEL_CITIES = set(LABEL_OFFSETS)

    for ax, (panel_title, idx) in zip(axes, [("475-year return period", 3),
                                              ("2475-year return period", 4)]):
        ax.set_facecolor(OCEAN)
        ax.set_xlim(BBOX[0], BBOX[2])
        ax.set_ylim(BBOX[1], BBOX[3])
        ax.set_aspect("auto")
        # Pass aspect=None so geopandas does NOT reset ax.set_aspect to
        # 'equal' (its default). Without this, the maps render at
        # geographic aspect inside a wider panel, producing big empty
        # bands of figure background between the two return-period
        # panels.
        ocean.plot(ax=ax, color=OCEAN, alpha=0.60, zorder=0, aspect=None)
        world.plot(ax=ax, color="#EFEBE0", edgecolor="#B8B4A4",
                   linewidth=0.45, linestyle="--", zorder=1, aspect=None)
        lakes.plot(ax=ax, color=OCEAN, alpha=0.65, zorder=2, aspect=None)
        for xg in range(-20, 46, 10):
            ax.axvline(xg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(xg, BBOX[1]+0.4, f"{xg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="center", va="bottom", zorder=3)
        for yg in range(35, 73, 5):
            ax.axhline(yg, color="#CCCCCC", lw=0.3, ls="--", alpha=0.5, zorder=3)
            ax.text(BBOX[0]+0.5, yg, f"{yg}°", fontsize=5.5,
                    color=COLORS["muted"], ha="left", va="center", zorder=3)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for city, lon, lat, p475, p2475 in rows:
            val = p475 if idx == 3 else p2475
            color = PGA_CMAP(norm(val))
            ax.scatter(lon, lat, s=42, color=color,
                       edgecolor="#333333", linewidth=0.4, zorder=8, alpha=0.95)
            if city in LABEL_CITIES:
                dx, dy = LABEL_OFFSETS[city]
                t = ax.text(lon+dx, lat+dy, f"{city}: {val:.2f}g",
                            fontsize=6.6, weight="bold", color="#1A1A1A",
                            ha="left" if dx > 0 else "right", va="bottom",
                            zorder=9)
                t.set_path_effects([pe.withStroke(linewidth=2.0, foreground="white")])
        ax.set_title(panel_title, fontsize=10.5, weight="bold",
                     color=COLORS["text"], pad=6)

    cbar_ax = fig.add_axes([0.16, 0.60 * BOTTOM_STRIP / FIG_H, 0.68,
                            0.10 * BOTTOM_STRIP / FIG_H])
    sm = ScalarMappable(cmap=PGA_CMAP, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("Peak ground acceleration on rock-equivalent reference (g)",
                   fontsize=10, color=COLORS["text"], labelpad=5)
    cbar.ax.tick_params(labelsize=8.5, length=4)
    cbar.set_ticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60])

    legend_handles = [
        mpatches.Patch(fc=PGA_CMAP(norm(0.01)), ec="#44444466", lw=0.5, label="< 0.05  negligible"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.10)), ec="#44444466", lw=0.5, label="0.05–0.15  low"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.22)), ec="#44444466", lw=0.5, label="0.15–0.30  moderate"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.42)), ec="#44444466", lw=0.5, label="0.30–0.55  high"),
        mpatches.Patch(fc=PGA_CMAP(norm(0.75)), ec="#44444466", lw=0.5, label="> 0.55  very high"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.50, 0.08 * BOTTOM_STRIP / FIG_H),
               fontsize=9.0, framealpha=0.0,
               handlelength=1.5, handleheight=1.0, handletextpad=0.5,
               columnspacing=1.8)
    # Header removed — figure caption in the manuscript carries the description.
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")
    return out


def main() -> None:
    setup_mpl()
    print(f"Output directory: {OUTPUT_DIR}")
    outputs = [
        make_architecture_call_flow(),
        make_tool_inventory_flow(),
        # Manuscript Figure 3 (main paper)
        make_mae_validation(out_name="fig_share_validation_map.png"),
        # Supplementary Figure S2 (identical content, supplementary file name)
        make_mae_validation(out_name="figure_s2_mae_validation_maps.png"),
    ]
    print("\nAll figures generated:")
    for out in outputs:
        status = "OK" if out.exists() else "SKIPPED"
        print(f"  [{status}] {out.name}")


if __name__ == "__main__":
    main()