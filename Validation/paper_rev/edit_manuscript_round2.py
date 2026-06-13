# -*- coding: utf-8 -*-
"""Round-2 fixes: generic city counts, AAL percentage explanation +
ESRM20 comparison, per-building contribution framing, refreshed images."""
import re
import shutil
import struct
import sys
from pathlib import Path

UNPACKED = Path(sys.argv[1])
DOC = UNPACKED / "word" / "document.xml"
MEDIA = UNPACKED / "word" / "media"
ROOT = Path(__file__).resolve().parents[2]
FIGD = ROOT / "Figures"

s = DOC.read_text(encoding="utf-8")
done = []


def sub(old, new, tag=""):
    global s
    assert old in s, f"ANCHOR NOT FOUND ({tag}): {old[:90]!r}"
    s = s.replace(old, new, 1)
    done.append(tag)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


CX = 5938520


def set_extents(rid, png):
    global s
    marker = f'<a:blip r:embed="{rid}"/>'
    i = s.index(marker)
    a = s.rindex("<wp:inline", 0, i)
    b = s.index("</wp:inline>", i)
    blk = s[a:b]
    w, h = png_size(png)
    cy = int(round(CX * h / w))
    blk = re.sub(r'(<wp:extent cx=")\d+(" cy=")\d+("\s*/>)',
                 rf"\g<1>{CX}\g<2>{cy}\g<3>", blk)
    blk = re.sub(r'(<a:ext cx=")\d+(" cy=")\d+("\s*/>)',
                 rf"\g<1>{CX}\g<2>{cy}\g<3>", blk)
    s = s[:a] + blk + s[b:]
    done.append(f"extent {rid}")


# refreshed images
REFRESH = {
    "image1.png": ("rId7", FIGD / "fig1_architecture.png"),
    "image2.png": ("rId8", FIGD / "fig3_tool_catalogue.png"),
    "image3.png": ("rId9", FIGD / "fig4_hazard_curves.png"),
    "image5.png": ("rId11", FIGD / "fig6_customgmm_curves.png"),
    "image6.png": ("rId12", FIGD / "fig7_disagg_cms.png"),
    "image8.png": ("rId101", FIGD / "fig2_user_journeys.png"),
    "image9.png": ("rId102", FIGD / "fig5_uhs.png"),
    "image10.png": ("rId103", FIGD / "fig8_aal_map.png"),
}
for name, (rid, src) in REFRESH.items():
    shutil.copyfile(src, MEDIA / name)
    set_extents(rid, src)

# ---- generic city counts -------------------------------------------------
sub("Figure 4 compares the PGA hazard curves computed by the server at "
    "five panel cities",
    "Figure 4 compares the PGA hazard curves computed by the server at "
    "representative panel cities", tag="3.1-five")
sub("Replicated PGA hazard curves at five panel cities (solid:",
    "Replicated PGA hazard curves at representative panel cities (solid:",
    tag="fig4-cap-five")
sub("Figure 5a shows the 475-year uniform hazard spectra at the five "
    "cities on the rock reference",
    "Figure 5a shows the 475-year uniform hazard spectra at the same "
    "cities on the rock reference", tag="3.1-uhs-five")
sub("Uniform hazard spectra at the 475-year return period for the five "
    "panel cities.",
    "Uniform hazard spectra at the 475-year return period for the panel "
    "cities.", tag="fig5-cap-five")
sub("We apply the record-selection workflow at the ten-capital panel "
    "with seven records per site",
    "We apply the record-selection workflow at the capital-city panel "
    "with seven records per site", tag="3.4-ten")
sub("across an eighteen-city panel spanning Italy",
    "across a multi-city panel spanning Italy", tag="3.5-eighteen")

# ---- AAL meaning + ESRM20 comparison + contribution framing --------------
sub("a span of three orders of magnitude that mirrors the span in "
    "absolute hazard. Each value is the convolution of Eq. 5 evaluated "
    "from the same cached hazard curves as the preceding sections, with "
    "replacement costs resolved from the ESRM20 exposure model — "
    "a per-building structural-loss product that the published ESRM20 "
    "services expose only at administrative aggregation levels (bold in "
    "Figure 3).",
    "a span of three orders of magnitude that mirrors the span in "
    "absolute hazard. The AAL ratio is the expected long-run annual "
    "structural repair cost expressed as a fraction of the "
    "building’s replacement value, accumulated over all return "
    "periods through Eq. 5: a value of 0.5 % per year corresponds to an "
    "expected repair cost of about 5,000 euros per year for every "
    "million euros of replacement value, so values below 1 % per year "
    "are the expected order of magnitude even at the most exposed "
    "European sites. For comparison, the country-level average annual "
    "loss ratios published with ESRM20 lie between roughly 0.06 % "
    "(Italy) and 0.13 % (Albania) per year (Crowley et al., 2021), which "
    "the per-building values of Figure 8 bracket, as a single "
    "low-ductility class evaluated at high-hazard city centers should. "
    "Each value is the convolution of Eq. 5 evaluated from the same "
    "cached hazard curves as the preceding sections, with replacement "
    "costs resolved from the ESRM20 exposure model. The published ESRM20 "
    "risk products stop at country and subnational administrative "
    "aggregates; resolving the same quantity for an individual building "
    "class at an exact site is a capability the published services do "
    "not offer (bold in Figure 3).", tag="3.5-aal-meaning")
sub("vulnerability function (Eq. 5). Holding the building class fixed "
    "isolates the hazard and site contribution to risk; replacement "
    "costs are taken from the ESRM20 exposure model.",
    "vulnerability function (Eq. 5). The percentage is the expected "
    "average annual structural repair cost as a fraction of the "
    "building’s replacement value (0.5 % per year ≈ 5,000 "
    "euros per year per million euros of value). Holding the building "
    "class fixed isolates the hazard and site contribution to risk; "
    "replacement costs are taken from the ESRM20 exposure model, and the "
    "per-building, per-site resolution is finer than the administrative "
    "aggregates published with ESRM20.", tag="fig8-cap-meaning")

assert "eighteen-city" not in s
assert "five panel cities" not in s
assert "ten-capital" not in s
DOC.write_text(s, encoding="utf-8", newline="")
print(f"{len(done)} round-2 edits applied:")
for d in done:
    print(" -", d)
