# -*- coding: utf-8 -*-
"""Apply the restructuring edits to the unpacked manuscript document.xml:
new figure set (8 main figures), rewritten captions and section text,
endpoint renames/count, and dynamic numbers read from the computed JSONs.

Run AFTER all compute jobs have finished:
  python edit_manuscript.py <unpacked_dir>
"""
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path

UNPACKED = Path(sys.argv[1])
DOC = UNPACKED / "word" / "document.xml"
MEDIA = UNPACKED / "word" / "media"
RELS = UNPACKED / "word" / "_rels" / "document.xml.rels"

ROOT = Path(__file__).resolve().parents[2]
FIGD = ROOT / "Figures"
REV = ROOT / "Validation" / "paper_rev"

# ---------------------------------------------------------------- data
def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)

srv = _load(REV / "curves_default.json")
ref = _load(REV / "efehr_curves.json")
sbr = _load(REV / "curves_custom_sbr.json")
man = _load(REV / "curves_custom_manea.json")

import numpy as np

def level_at(levels, rates, rp):
    lv = np.asarray(levels); rt = np.asarray(rates)
    m = rt > 0
    lv, rt = lv[m], rt[m]
    return float(np.exp(np.interp(np.log(1.0 / rp), np.log(rt[::-1]),
                                  np.log(lv[::-1]))))

ref475 = {c: level_at(ref[c]["levels_g"], ref[c]["annual_rates"], 475)
          for c in ref}
srv475 = {c: srv[c]["pga475_g"] for c in srv}

pct = {c: abs(srv475[c] / ref475[c] - 1) * 100 for c in srv475}
ln_b_def = math.log(srv475["Bucharest"] / ref475["Bucharest"])
ln_c_def = math.log(srv475["Chisinau"] / ref475["Chisinau"])
ln_b_man = math.log(man["Bucharest"]["pga475_g"] / ref475["Bucharest"])
ln_c_man = math.log(man["Chisinau"]["pga475_g"] / ref475["Chisinau"])

sbr_ist, sbr_ath = sbr["Istanbul"]["pga475_g"], sbr["Athens"]["pga475_g"]

# AAL results
aal = {}
for s in (0, 1, 2):
    p = REV / f"aal_region_{s}.json"
    d = _load(p)
    for city, r in d.items():
        if city != "meta" and isinstance(r, dict) and r.get("success") \
                and r.get("AAL_loss_ratio"):
            aal[city] = r["AAL_loss_ratio"] * 100.0
aal_min, aal_max = min(aal.values()), max(aal.values())
aal_top = max(aal, key=aal.get)
n_aal = len(aal)
print(f"AAL cities: {n_aal}, range {aal_min:.3f}-{aal_max:.2f} %, "
      f"top {aal_top}")

# ---------------------------------------------------------------- helpers
s = DOC.read_text(encoding="utf-8")
edits_done = []

def sub(old, new, count=1, tag=""):
    global s
    n = s.count(old)
    assert n >= count, f"ANCHOR NOT FOUND ({tag}): {old[:90]!r} (found {n})"
    s = s.replace(old, new, count)
    edits_done.append(tag or old[:50])

def remove_para(para_id, tag=""):
    global s
    start = s.find(f'<w:p w14:paraId="{para_id}"')
    assert start >= 0, f"paraId {para_id} not found ({tag})"
    end = s.index("</w:p>", start) + len("</w:p>")
    s = s[:start] + s[end:]
    edits_done.append(f"removed {para_id} {tag}")
    return start

def para_block(para_id, tag=""):
    start = s.find(f'<w:p w14:paraId="{para_id}"')
    assert start >= 0, f"paraId {para_id} not found ({tag})"
    end = s.index("</w:p>", start) + len("</w:p>")
    return start, end

def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    assert head[12:16] == b"IHDR"
    w, h = struct.unpack(">II", head[16:24])
    return w, h

CX = 5938520  # 6.494 in

def extent_for(png):
    w, h = png_size(png)
    return CX, int(round(CX * h / w))

def set_extents(rid, png):
    """Set both wp:extent and ns5:ext inside the drawing that embeds rid."""
    global s
    marker = f'<a:blip r:embed="{rid}"/>'
    i = s.index(marker)
    a = s.rindex("<wp:inline", 0, i)
    b = s.index("</wp:inline>", i)
    blk = s[a:b]
    cx, cy = extent_for(png)
    blk2 = re.sub(r'(<wp:extent cx=")\d+(" cy=")\d+("/>)',
                  rf"\g<1>{cx}\g<2>{cy}\g<3>", blk)
    blk2 = re.sub(r'(<a:ext cx=")\d+(" cy=")\d+("/>)',
                  rf"\g<1>{cx}\g<2>{cy}\g<3>", blk2)
    s = s[:a] + blk2 + s[b:]
    edits_done.append(f"extent {rid} <- {png.name}")

def drawing_para(rid, png, doc_id):
    cx, cy = extent_for(png)
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    P = "http://schemas.openxmlformats.org/drawingml/2006/picture"
    return (
        '<w:p w:rsidR="008C0A82" w:rsidRDefault="00317F43">'
        '<w:pPr><w:spacing w:before="200" w:after="80"/>'
        '<w:jc w:val="center"/></w:pPr>'
        '<w:r><w:rPr><w:noProof/></w:rPr>'
        '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{doc_id}" name="Picture {doc_id}"/>'
        '<wp:cNvGraphicFramePr>'
        f'<a:graphicFrameLocks xmlns:a="{A}" noChangeAspect="1"/>'
        '</wp:cNvGraphicFramePr>'
        f'<a:graphic xmlns:a="{A}"><a:graphicData uri="{P}">'
        f'<pic:pic xmlns:pic="{P}">'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_id}" name="Picture {doc_id}"/>'
        '<pic:cNvPicPr><a:picLocks noChangeAspect="1" '
        'noChangeArrowheads="1"/></pic:cNvPicPr></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/>'
        '<a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        '<pic:spPr bwMode="auto"><a:xfrm><a:off x="0" y="0"/>'
        f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        '<a:noFill/></pic:spPr></pic:pic>'
        '</a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'
    )


def caption_para(label, text):
    return (
        '<w:p w:rsidR="008C0A82" w:rsidRDefault="00317F43">'
        '<w:pPr><w:spacing w:before="80" w:after="200" w:line="281" '
        'w:lineRule="auto" /><w:jc w:val="both" />'
        '<w:rPr><w:sz w:val="20" /><w:szCs w:val="20" /></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:b /><w:bCs /><w:sz w:val="20" />'
        f'<w:szCs w:val="20" /></w:rPr><w:t xml:space="preserve">{label} '
        '</w:t></w:r>'
        '<w:r><w:rPr><w:sz w:val="20" /><w:szCs w:val="20" /></w:rPr>'
        f'<w:t>{text}</w:t></w:r></w:p>'
    )

def body_para(text):
    return (
        '<w:p w:rsidR="008C0A82" w:rsidRDefault="00317F43">'
        '<w:pPr><w:spacing w:after="140" w:line="300" w:lineRule="auto" />'
        '<w:jc w:val="both" /></w:pPr>'
        f'<w:r><w:t>{text}</w:t></w:r></w:p>'
    )

# ============================================================ media + rels
PNG_MAP = {
    "image1.png": FIGD / "fig1_architecture.png",
    "image2.png": FIGD / "fig3_tool_catalogue.png",
    "image3.png": FIGD / "fig4_hazard_curves.png",
    "image5.png": FIGD / "fig6_customgmm_curves.png",
    "image6.png": FIGD / "fig7_disagg_cms.png",
    "image8.png": FIGD / "fig2_user_journeys.png",   # new rel rId101
    "image9.png": FIGD / "fig5_uhs.png",             # new rel rId102
    "image10.png": FIGD / "fig8_aal_map.png",        # new rel rId103
}
for name, src in PNG_MAP.items():
    assert src.exists(), f"missing figure {src}"
    shutil.copyfile(src, MEDIA / name)
    print(f"media {name} <- {src.name}")

rels = RELS.read_text(encoding="utf-8")
IMG_T = ("http://schemas.openxmlformats.org/officeDocument/2006/"
         "relationships/image")
add = "".join(
    f'<Relationship Id="rId10{i}" Type="{IMG_T}" Target="media/{t}"/>'
    for i, t in ((1, "image8.png"), (2, "image9.png"), (3, "image10.png")))
rels = rels.replace("</Relationships>", add + "</Relationships>")
RELS.write_text(rels, encoding="utf-8", newline="")

# in-place extent updates for replaced images
set_extents("rId7", PNG_MAP["image1.png"])
set_extents("rId8", PNG_MAP["image2.png"])
set_extents("rId9", PNG_MAP["image3.png"])
set_extents("rId11", PNG_MAP["image5.png"])
set_extents("rId12", PNG_MAP["image6.png"])

# ============================================================ text edits

# --- Abstract -----------------------------------------------------------
sub("Models using twenty-five typed endpoints.",
    "Models using twenty-four typed endpoints.", tag="abstract-24")
sub("chains hazard, fragility, and vulnerability into a complete loss "
    "estimate within minutes.",
    "chains hazard, fragility, and vulnerability into a complete loss "
    "estimate within minutes. Beyond replicating published products, the "
    "interface exposes capabilities the existing web services do not "
    "provide — conditional mean spectra, deterministic scenarios, "
    "surface (site-amplified) hazard, per-building damage and average "
    "annual loss, retrofit comparison, and record selection with waveform "
    "retrieval.", tag="abstract-newfeat")

# --- Intro contributions ------------------------------------------------
OLD_CONTRIB = (
    "The following are the key contributions of this work. First, the "
    "server exposes the full hazard-to-loss chain through twenty-five "
    "typed endpoints in a single conversational session, with every "
    "response carrying source-model and ground-motion provenance. Second, "
    "the user can supply traditional or machine learning GMM per tectonic "
    "region by overriding the published regional tree and to evaluate its "
    "impact at hazard-map level. Third, a verification campaign benchmarks "
    "the output against the ESHM20 pan-European reference (Danciu et al., "
    "2024), tests the custom-GMM channel through region-specific "
    "substitutions at the Vrancea and shallow-crustal regimes, and runs "
    "conditional-spectrum record selection from the Engineering "
    "Strong-Motion (ESM) database (Mascandola et al., 2026) at a "
    "seventy-three city European panel.")
NEW_CONTRIB = (
    "The key contributions of this work map onto three ways of using a "
    "published hazard and risk model. First, replication: the server "
    "exposes the full hazard-to-loss chain through twenty-four typed "
    "endpoints in a single conversational session, so that any user can "
    "reproduce the published hazard maps, hazard curves, and spectra at "
    "any location, scale, or color scale, with every response carrying "
    "source-model and ground-motion provenance; benchmarking against the "
    "ESHM20 pan-European reference (Danciu et al., 2024) at seventy-three "
    "cities shows where the replica matches the official values and where "
    "it departs from them, most prominently at the Vrancea-influenced "
    "sites. Second, substitution: the user can replace individual links of "
    "the model chain — including a traditional or machine-learning "
    "GMM on any of seven tectonic region types — and propagate the "
    "substitution to hazard curves, spectra, and maps against the "
    "published regional tree, a task that previously required engine-level "
    "expertise. Third, extension: the same validated data substrate serves "
    "applications beyond those packaged by the model developers — "
    "conditional mean spectra, deterministic scenarios, surface "
    "(site-amplified) hazard, per-building damage and average annual loss, "
    "retrofit comparison, and conditional-spectrum record selection with "
    "waveform retrieval from the Engineering Strong-Motion (ESM) database "
    "(Mascandola et al., 2026).")
sub(OLD_CONTRIB, NEW_CONTRIB, tag="intro-contributions")

# --- Figure 1 caption ---------------------------------------------------
sub("Server architecture and end-to-end call flow for a loss query. (a) "
    "Layered organization from the LLM client down to the "
    "OpenQuake-anchored numerical core, with practitioner vocabulary "
    "translated at the engineering-domain and I/O layer, hazard operations "
    "dispatched through the engine-agnostic kernel, and spatial reuse "
    "handled by the cache. (b) Call graph for a single loss query, showing "
    "how the agent composes site characterization, hazard, exposure, "
    "vulnerability, and risk integration into one conversational turn, "
    "with the resulting plot saved to disk, embedded inline in the "
    "response, and queued into the session report.",
    "Layered organization of the server, from the conversation down to "
    "the validated numerical core. Each layer is described by what it "
    "contributes to a query rather than by its implementation: requests "
    "travel downward, validated numbers and their provenance travel back "
    "upward, and any layer can be substituted without affecting the "
    "others.", tag="fig1-caption")

# --- Insert Figure 2 (user journeys) where the placeholders were --------
pos = remove_para("4EA233EA", "UPDATE SUBPLOT placeholder")
remove_para("567706D5", "TWO examples placeholder")
fig2_block = (
    body_para(
        "Figure 2 makes the division of labor concrete by tracing two "
        "queries through the layers at Istanbul — a hazard question "
        "and a loss question. Each box reports what the layer actually "
        "contributed in the demonstrated session, and the final boxes "
        "carry the values returned to the user; the loss query reuses the "
        "hazard curve computed by the first query, so it completes in "
        "under a second.")
    + drawing_para("rId101", PNG_MAP["image8.png"], 21)
    + caption_para("Figure 2.",
        "Two user journeys through the same layered stack at Istanbul. "
        "(a) Peak ground acceleration at the 475-year return period, at "
        "the rock reference and at the soil of the city. (b) Average "
        "annual loss for an unreinforced-masonry dwelling, which reuses "
        "the cached hazard of (a). All values are those returned by the "
        "server in the verification session of Section 3.5 (Supplementary "
        "Table S3).")
)
s = s[:pos] + fig2_block + s[pos:]
edits_done.append("insert fig2 block")

# --- Catalogue paragraph + Figure 3 caption -----------------------------
sub("The agent sees a catalogue of twenty-five typed endpoints organized "
    "by user intent (Figure 2). Setup and discovery endpoints",
    "The agent sees a catalogue of twenty-four typed endpoints organized "
    "by user intent (Figure 3). The names follow a fixed convention: "
    "endpoints prefixed get_ return content published with ESHM20 or "
    "ESRM20 (model files, taxonomies, fragility tables, exposure, the "
    "active GMM logic tree), while endpoints prefixed compute_ run a new "
    "calculation. Setup and discovery endpoints", tag="catalogue-1")
sub("(peak ground acceleration at bedrock and at the surface, the uniform "
    "hazard spectrum, the full response spectrum at a chosen return "
    "period, the conditional mean spectrum",
    "(peak ground acceleration at bedrock and at the surface, the uniform "
    "hazard spectrum at both levels, the conditional mean spectrum",
    tag="catalogue-spectrum")
sub("a design-spectrum workflow, a loss-estimation workflow,",
    "a surface-spectrum workflow that returns the site-amplified spectrum "
    "with an optional conditional mean spectrum, a loss-estimation "
    "workflow,", tag="catalogue-workflow")
sub("(conditional mean spectra, deterministic scenarios, design spectra, "
    "damage and loss estimation, retrofit evaluation, record selection, "
    "and per-region GMM substitution) expose capabilities not available "
    "through those services.",
    "(conditional mean spectra, deterministic scenarios, surface spectra, "
    "damage and loss estimation, retrofit evaluation, record selection, "
    "and per-region GMM substitution) expose capabilities not available "
    "through those services; these are the endpoints highlighted in bold "
    "in Figure 3.", tag="catalogue-newfeat")
sub("MCP tool inventory grouped by user intent. Five categories — "
    "setup and discovery, base hazard, risk and exposure, engineering "
    "workflows, and output and reports — collect twenty-five typed "
    "endpoints. Workflow tools compose lower-level building blocks into "
    "end-to-end outputs the agent returns in a single turn; the output "
    "and reports group exposes the session-wide preferences and the "
    "auto-accumulating HTML report.",
    "The twenty-four endpoints grouped by user intent. Endpoints prefixed "
    "get_ return published ESHM20/ESRM20 content; endpoints prefixed "
    "compute_ run new calculations. Bold boxes mark capabilities not "
    "available from the existing EFEHR web services — conditional "
    "spectra, deterministic scenarios, surface spectra, per-building "
    "damage and loss, retrofit comparison, and record selection. Every "
    "hazard endpoint additionally accepts a per-tectonic-region GMM "
    "override (Section 2.4).", tag="fig3-caption")
# Fix the bold label "Figure 2." of the old catalogue caption -> Figure 3.
i_cap = s.index("The twenty-four endpoints grouped by user intent.")
i_lab = s.rindex('<w:t xml:space="preserve">Figure 2. </w:t>', 0, i_cap)
s = s[:i_lab] + '<w:t xml:space="preserve">Figure 3. </w:t>' \
    + s[i_lab + len('<w:t xml:space="preserve">Figure 2. </w:t>'):]
edits_done.append("fig3 label")
remove_para("31197F41", "empty para before catalogue")  # optional cleanup
sub("<w:t>UPDATE WITH SIMPLE TERMS</w:t>", "<w:t></w:t>",
    tag="placeholder-simple-terms")

# --- Section 3.1 --------------------------------------------------------
sub("We drove the framework across a continental grid to produce the "
    "peak ground acceleration map at the 475-year return period "
    "(Figure 3).",
    "We first replicate the published continental products. Driving the "
    "framework across a continental grid reproduces the peak ground "
    "acceleration map at the 475-year return period (Supplementary "
    "Figure S1), and the same endpoints return the underlying hazard "
    "curves and spectra at any chosen site (Figures 4 and 5).",
    tag="3.1-intro")

QUANT_PARA = (
    "Hazard curves are a sharper replication test than map colors, "
    "because they expose the full rate–intensity relationship at a "
    "site. Figure 4 compares the PGA hazard curves computed by the server "
    "at five panel cities — Istanbul, Athens, Vienna, Bucharest, and "
    "Oslo, at the rock reference Vs30 = 800 m s⁻¹ — with the "
    "curves served by the EFEHR hazard service, which evaluates the "
    "complete ESHM20 logic tree. "
    "Across the shallow-crustal and cratonic sites the "
    "two sets of curves nearly coincide over the engineering range: at "
    "the 475-year return period the server PGA lies within "
    f"{pct['Oslo']:.0f} % of the full-tree value at Oslo "
    f"({srv475['Oslo']:.3f} versus {ref475['Oslo']:.3f} g), "
    f"{pct['Vienna']:.0f} % at Vienna ({srv475['Vienna']:.3f} versus "
    f"{ref475['Vienna']:.3f} g), {pct['Istanbul']:.0f} % at Istanbul "
    f"({srv475['Istanbul']:.2f} versus {ref475['Istanbul']:.2f} g), and "
    f"{pct['Athens']:.0f} % at Athens ({srv475['Athens']:.2f} versus "
    f"{ref475['Athens']:.2f} g). At Bucharest, by contrast, the default "
    f"truncated branch subset under-predicts the full tree by "
    f"{pct['Bucharest']:.0f} % ({srv475['Bucharest']:.2f} versus "
    f"{ref475['Bucharest']:.2f} g at 475 years) — an "
    "official-versus-replica discrepancy at Vrancea-influenced sites that "
    "Sections 3.2 and 3.3 take up in detail.")
anchor = '<w:p w14:paraId="19F2DDCD"'
i = s.index(anchor)
s = s[:i] + body_para(QUANT_PARA) + s[i:]
edits_done.append("3.1 quant para")

# old Figure 3 caption -> Figure 4 caption (single-run caption)
sub("<w:t>Figure 3. Peak ground acceleration at the 475-year return "
    "period across the ESHM20 coverage region. The map is computed by "
    "driving the framework over a 0.2° latitude–longitude grid "
    "at bedrock reference Vs30 = 800 m s⁻¹. The active "
    "tectonic-region mapping (shallow default, craton, subduction "
    "interface, subduction inslab, non-subduction deep, volcanic, and "
    "Iceland Atlantic active region) follows the published ESHM20 "
    "zonation; the GMM assigned at each region is itemized in Section "
    "3.1. The map is intended as a qualitative reproduction of the "
    "published ESHM20 hazard map (Danciu et al., 2024); quantitative, "
    "site-by-site agreement with the EFEHR reference is assessed in "
    "Section 3.2 and Figure 4.</w:t>",
    "<w:t>Figure 4. Replicated PGA hazard curves at five panel cities "
    "(solid: this framework with its default branch subset, Vs30 = 800 m "
    "s⁻¹) against the EFEHR hazard service, which evaluates the "
    "complete ESHM20 logic tree (dotted). Horizontal dashed lines mark "
    "the 475- and 2,475-year return periods. The curves agree within "
    "1–15 % at the 475-year level except at the Vrancea-dominated "
    "Bucharest site, where the truncated default subset omits "
    "deep-seismicity branches that carry significant weight (Sections "
    "3.2–3.3).</w:t>", tag="fig4-caption")

# placeholder "ADD HAZARD CURVES..." -> UHS para + Figure 5 + caption
pos = remove_para("6DACF9BB", "ADD HAZARD CURVES placeholder")
uhs_block = (
    body_para(
        "The same replication extends to spectra. Figure 5a shows the "
        "475-year uniform hazard spectra at the five cities on the rock "
        "reference, again with the EFEHR full-tree spectra overlaid: the "
        "agreement mirrors the hazard curves, with the Bucharest spectrum "
        "carrying the Vrancea deficit across periods. Figure 5b shows the "
        "corresponding spectra at the surface, computed with each "
        "city’s proxy-derived shear-wave velocity — a product "
        "the existing web services do not provide. Site amplification "
        "raises the peak-ground-acceleration ordinate by factors of about "
        "1.1 (Oslo, 610 m s⁻¹) to 1.45 (Istanbul, 342 m "
        "s⁻¹), and the surface spectrum is the quantity the "
        "risk endpoints of Section 3.5 consume.")
    + drawing_para("rId102", PNG_MAP["image9.png"], 22)
    + caption_para("Figure 5.",
        "Uniform hazard spectra at the 475-year return period for the "
        "five panel cities. (a) Rock reference (Vs30 = 800 m "
        "s⁻¹): this framework (solid) against the EFEHR "
        "full-logic-tree reference (dotted). (b) Surface spectra at each "
        "city’s proxy-derived Vs30 (solid; values in the legend) "
        "— a site-amplified product not available from the existing "
        "EFEHR services (bold in Figure 3).")
)
s = s[:pos] + uhs_block + s[pos:]
edits_done.append("insert fig5 block")

# --- Section 3.2 --------------------------------------------------------
sub("with 93 % of cities below 0.25 and 77 % below 0.15 (Figure 4).",
    "with 93 % of cities below 0.25 and 77 % below 0.15 (Supplementary "
    "Figure S2). In linear terms, 0.12 ln-units corresponds to a factor "
    "of 1.13 — the replicated spectra agree with the official "
    "values within about 13 % on average at the 475-year return period "
    "and within about 15 % at the 2,475-year return period.",
    tag="3.2-percent")
remove_para("50B71D7F", "MAE map drawing")
remove_para("1BF37EAF", "MAE map caption")

# --- Section 3.3 --------------------------------------------------------
sub("Figure 5 shows the resulting peak ground acceleration map at the "
    "475-year and 2,475-year return periods.",
    "Figure 6 shows the effect directly on the PGA hazard curves at the "
    "four sites where the substitutions matter most, with the EFEHR "
    "full-tree curves as the external yardstick; the corresponding "
    "panel-wide PGA maps are reproduced in Supplementary Figure S3.",
    tag="3.3-fig6ref")
sub("The ln-residual against the ESHM20 reference (Danciu et al., 2024) "
    "drops from −0.56 to −0.20 at Bucharest and from −0.81 "
    "to +0.02 at Chișinău,",
    "The 475-year PGA ln-residual against the full-tree EFEHR reference "
    f"(Danciu et al., 2024) drops from {ln_b_def:.2f} to {ln_b_man:.2f} "
    f"at Bucharest and from {ln_c_def:.2f} to "
    f"{ln_c_man:+.2f} at Chișinău,".replace("-0.", "−0."),
    tag="3.3-lnres")
sub("(Istanbul 0.36 → 0.39 g; Athens 0.21 → 0.23 g; Tirana "
    "0.30 → 0.31 g).",
    f"(Istanbul {srv475['Istanbul']:.2f} → {sbr_ist:.2f} g; Athens "
    f"{srv475['Athens']:.2f} → {sbr_ath:.2f} g; the full "
    "seventy-three-city map under the substitution is reproduced in "
    "Supplementary Figure S3).", tag="3.3-sbr-numbers")
# old Figure 5 caption -> Figure 6 caption (3 runs incl. bookmark)
old_cap5_start, _ = para_block("6A57D0A2", "old fig5 caption")
_, old_cap5_end = para_block("6A57D0A2", "old fig5 caption")
new_cap6 = caption_para("Figure 6.",
    "Hazard-curve view of the custom-GMM substitution at Vs30 = 800 m "
    "s⁻¹. (a) Shallow-crustal sites (Istanbul, Athens): the "
    "machine-learning ensemble of Sreenath et al. (2023) replaces the "
    "Kotha et al. (2020, 2022) backbone on the shallow-default region. "
    "(b) Vrancea-dominated sites (Bucharest, Chișinău): the "
    "regional model of Manea et al. (2022) replaces the BC Hydro slab "
    "variant on the non-subduction-deep region. Solid: substituted tree; "
    "dotted: this framework with the default ESHM20 GMMs; dash-dotted: "
    "EFEHR full-logic-tree reference. The substitution closes most of the "
    "Vrancea gap of Figure 4 while leaving the shallow-crustal sites "
    "nearly unchanged; craton, subduction, and volcanic regions retain "
    "their ESHM20 defaults throughout.")
s = s[:old_cap5_start] + new_cap6 + s[old_cap5_end:]
edits_done.append("fig6 caption")
remove_para("040C8818", "ADD UHS plots placeholder")
remove_para("40B5F19A", "custom gmm placeholder")

# --- Section 3.4 --------------------------------------------------------
sub("<w:t>Adding new features: record selection</w:t>",
    "<w:t>Adding new features: conditional spectra and record "
    "selection</w:t>", tag="3.4-title")
sub("The spectral-shape error norms reported in Figure 6 reflect this "
    "behavior:",
    "The spectral-shape error norms reported in Figure 7 reflect this "
    "behavior:", tag="3.4-fig7ref")
sub("Per-city selection metadata, including the loosening stage reached "
    "at each city, are collected in Table S4. Figure 7 overlays the "
    "target conditional mean spectrum (Eqs. 2–3) and the "
    "selected-suite geometric mean at Vienna (error norm 0.24) and Tirana "
    "(error norm 0.85). Both sites lie on the shallow-crustal regime well "
    "represented in the ESM database, so the geometric mean lies within "
    "the conditional ± σ",
    "Per-city selection metadata, including the loosening stage reached "
    "at each city, are collected in Table S4. Figure 7 condenses the "
    "workflow into a single view: panels (a–c) compare the selected "
    "records with the disaggregation target at Vienna, Istanbul, and "
    "Reykjavík, and panel (d) overlays the target conditional mean "
    "spectrum (Eqs. 2–3) — a product the existing services do "
    "not provide — with the geometric mean of the suite selected at "
    "Vienna (error norm 0.24). Vienna lies on the shallow-crustal regime "
    "well represented in the ESM database, so the geometric mean lies "
    "within the conditional ± σ", tag="3.4-cms-para")
# old Figure 6 caption -> Figure 7 caption
sub("Magnitude–distance distribution of selected GMM suites against "
    "the disaggregation target. Each panel shows the seven selected "
    "records (blue dots), the mean disaggregation (yellow star) and mode "
    "(red cross). Panel titles report the loosening stage reached (0 = "
    "disaggregation-anchored defaults sufficed) and the mean "
    "spectral-shape error norm ε.",
    "Disaggregation, conditional spectrum, and record selection in one "
    "view. (a–c) Magnitude–distance distribution of the seven "
    "selected records (dots) against the mean (star) and mode (cross) of "
    "the hazard disaggregation at Vienna, Istanbul, and Reykjavík; "
    "panel titles report the spectral-shape error norm ε. (d) "
    "Conditional mean spectrum at Vienna (target ± σ band) with "
    "the selected-suite geometric mean and the conditioning anchor "
    "Sa(T* = 1 s). Conditional spectra and disaggregation-anchored record "
    "selection are not provided by the existing EFEHR services (bold in "
    "Figure 3).", tag="fig7-caption")
i_cap = s.index("Disaggregation, conditional spectrum, and record "
                "selection in one view.")
i_lab = s.rindex('<w:t xml:space="preserve">Figure 6. </w:t>', 0, i_cap)
s = s[:i_lab] + '<w:t xml:space="preserve">Figure 7. </w:t>' \
    + s[i_lab + len('<w:t xml:space="preserve">Figure 6. </w:t>'):]
edits_done.append("fig7 label")
remove_para("70371719", "old CMS overlay drawing")
remove_para("0C7E004A", "old fig7 caption")
remove_para("1A9AE0ED", "2x2 placeholder")

# --- Section 3.5 --------------------------------------------------------
sub("Per-city numerical output is collected in Table S3.",
    "Per-city numerical output is collected in Table S3, and the "
    "layer-by-layer passage of the Istanbul hazard and loss queries from "
    "this batch is the pair of user journeys traced in Figure 2.",
    tag="3.5-tableS3")
pos = remove_para("55A65D8B", "ADD AAL placeholder")
N_WORD = {15: "fifteen", 16: "sixteen", 17: "seventeen",
          18: "eighteen"}.get(n_aal, str(n_aal))
aal_para = (
    "Risk replication also scales regionally. Driving the loss endpoint "
    "with a fixed mid-rise reinforced-concrete class (CR-LFINF-CDM-0H4) "
    f"across a {N_WORD}-city panel "
    "spanning Italy, the Balkans, Greece, western Turkey, Romania, and "
    "Moldova yields the average-annual-loss map of Figure 8. Holding the "
    "building class fixed isolates the hazard and site contribution to "
    f"risk: the structural AAL ratio spans from {aal_min:.3f} % of the "
    f"replacement value per year at the quietest sites to "
    f"{aal_max:.2f} % at {aal_top.replace('_', ' ')}, a span of three "
    "orders of magnitude that mirrors the span in absolute hazard. Each "
    "value is the convolution of Eq. 5 evaluated from the same cached "
    "hazard curves as the preceding sections, with replacement costs "
    "resolved from the ESRM20 exposure model — a per-building "
    "structural-loss product that the published ESRM20 services expose "
    "only at administrative aggregation levels (bold in Figure 3). The "
    "Vrancea branch-truncation deficit documented in Sections "
    "3.1–3.3 carries into the Chișinău value, which the "
    "Manea et al. (2022) substitution of Section 3.3 would raise "
    "accordingly.")
aal_block = (
    body_para(aal_para)
    + drawing_para("rId103", PNG_MAP["image10.png"], 23)
    + caption_para("Figure 8.",
        "Average annual structural loss ratio for a fixed mid-rise "
        "reinforced-concrete class (CR-LFINF-CDM-0H4) at a "
        "south-eastern-European city panel, computed by convolving each "
        "city’s surface hazard curve with the ESRM20 vulnerability "
        "function (Eq. 5). Holding the building class fixed isolates the "
        "hazard and site contribution to risk; replacement costs are "
        "taken from the ESRM20 exposure model.")
)
s = s[:pos] + aal_block + s[pos:]
edits_done.append("insert fig8 block")

# --- report buffer wording ----------------------------------------------
sub("(set/get preferences, generate, clear, and inspect the report "
    "buffer).",
    "(set/get preferences and report generation).", tag="report-buffer")

# --- Query-space paragraph ----------------------------------------------
sub("(return period, design spectrum, average annual loss, retrofit "
    "benefit, record set)",
    "(return period, surface spectrum, average annual loss, retrofit "
    "benefit, record set)", tag="query-space")

# --- Conclusions ---------------------------------------------------------
sub("that wraps the OpenQuake engine and the published European reference "
    "models behind twenty-five typed endpoints.",
    "that wraps the OpenQuake engine and the published European reference "
    "models behind twenty-four typed endpoints, supporting three usage "
    "modes — replication of the published products at any site, "
    "scale, or color scale; substitution of individual links of the model "
    "chain; and extension of the underlying data to products the original "
    "services do not provide.", tag="conclusions")

# --- color-visualization citation (Schneider et al., 2023) ---------------
sub("All palettes are perceptually uniform under the corresponding "
    "color-vision deficiency. Spectra are rendered",
    "All palettes are perceptually uniform under the corresponding "
    "color-vision deficiency. Color is not a cosmetic choice in this "
    "setting: empirical visualization research on seismic hazard maps "
    "shows that the color palette and classification scheme measurably "
    "change how hazard is read, and recommends perceptually ordered, "
    "color-vision-safe schemes for hazard communication (Schneider et "
    "al., 2023); the color-mode argument lets a user re-render any "
    "replicated hazard or risk product under such a scheme in a single "
    "conversational turn. Spectra are rendered", tag="schneider-cite")

REF_STYLE = ('<w:p w:rsidR="008C0A82" w:rsidRDefault="00317F43">'
             '<w:pPr><w:spacing w:after="120" w:line="281" '
             'w:lineRule="auto"/><w:ind w:left="288" w:hanging="288"/>'
             '<w:jc w:val="both"/></w:pPr><w:r><w:t>'
             'Schneider, M., Cotton, F., &amp; Schweizer, P.-J. (2023). '
             'Criteria-based visualization design for hazard maps. Natural '
             'Hazards and Earth System Sciences, 23, 2505–2521. '
             'https://doi.org/10.5194/nhess-23-2505-2023'
             '</w:t></w:r></w:p>')
i_ref = s.index('<w:p w14:paraId="27E29162"')  # Sreenath et al. reference
s = s[:i_ref] + REF_STYLE + s[i_ref:]
edits_done.append("schneider reference entry")

# --- final checks --------------------------------------------------------
assert "twenty-five" not in s, "stray 'twenty-five' remains"
for bad in ("UPDATE SUBPLOT", "TWO examples", "ADD HAZARD", "ADD UHS",
            "ADD AAL", "2x2 subplot", "Custom GMM with hazard curves"):
    assert bad not in s, f"placeholder remains: {bad}"

DOC.write_text(s, encoding="utf-8", newline="")
print(f"\n{len(edits_done)} edits applied:")
for e in edits_done:
    print(" -", e)
