# -*- coding: utf-8 -*-
"""Append S5 (custom-GMM input contract), S6 (prompt table) and S7
(supplementary figures moved from the main text) to the unpacked
supplementary document."""
import shutil
import struct
import sys
from pathlib import Path

UNPACKED = Path(sys.argv[1])
DOC = UNPACKED / "word" / "document.xml"
MEDIA = UNPACKED / "word" / "media"
RELS = UNPACKED / "word" / "_rels" / "document.xml.rels"
CT = UNPACKED / "[Content_Types].xml"

ROOT = Path(__file__).resolve().parents[2]
FIGD = ROOT / "Figures"

MEDIA.mkdir(exist_ok=True)
FIGS = [
    ("image1.png", FIGD / "fig_pga_map.png", "rId21"),
    ("image2.png", FIGD / "fig_share_validation_map.png", "rId22"),
    ("image3.png", FIGD / "fig_sbr_pga_map.png", "rId23"),
]
for name, src, _ in FIGS:
    assert src.exists(), src
    shutil.copyfile(src, MEDIA / name)

# rels + content types
rels = RELS.read_text(encoding="utf-8")
IMG_T = ("http://schemas.openxmlformats.org/officeDocument/2006/"
         "relationships/image")
add = "".join(f'<Relationship Id="{rid}" Type="{IMG_T}" '
              f'Target="media/{name}"/>' for name, _, rid in FIGS)
rels = rels.replace("</Relationships>", add + "</Relationships>")
RELS.write_text(rels, encoding="utf-8", newline="")

ct = CT.read_text(encoding="utf-8")
if 'Extension="png"' not in ct:
    ct = ct.replace("</Types>",
                    '<Default Extension="png" ContentType="image/png"/></Types>')
    CT.write_text(ct, encoding="utf-8", newline="")

CX = 5938520


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def heading(text):
    return ('<w:p w:rsidR="00074042" w:rsidRDefault="006C18A3">'
            '<w:pPr><w:pStyle w:val="Heading1"/>'
            '<w:spacing w:line="280" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:t>{text}</w:t></w:r></w:p>')


def para(text, sz=None):
    rpr = f'<w:rPr><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>' \
        if sz else ""
    return ('<w:p w:rsidR="00074042" w:rsidRDefault="006C18A3">'
            '<w:pPr><w:spacing w:after="140" w:line="280" '
            'w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
            f'<w:r>{rpr}<w:t>{text}</w:t></w:r></w:p>')


def caption(label, text):
    return ('<w:p w:rsidR="00074042" w:rsidRDefault="006C18A3">'
            '<w:pPr><w:spacing w:before="80" w:after="200" w:line="280" '
            'w:lineRule="auto"/><w:jc w:val="both"/>'
            '<w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr></w:pPr>'
            '<w:r><w:rPr><w:b/><w:bCs/><w:sz w:val="20"/>'
            f'<w:szCs w:val="20"/></w:rPr><w:t xml:space="preserve">{label} '
            '</w:t></w:r>'
            '<w:r><w:rPr><w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr>'
            f'<w:t>{text}</w:t></w:r></w:p>')


def drawing(rid, png, doc_id):
    w, h = png_size(png)
    cy = int(round(CX * h / w))
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    P = "http://schemas.openxmlformats.org/drawingml/2006/picture"
    return (
        '<w:p w:rsidR="00074042" w:rsidRDefault="006C18A3">'
        '<w:pPr><w:spacing w:before="200" w:after="80"/>'
        '<w:jc w:val="center"/></w:pPr>'
        '<w:r><w:rPr><w:noProof/></w:rPr>'
        '<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{CX}" cy="{cy}"/>'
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
        f'<a:ext cx="{CX}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
        '</pic:spPr></pic:pic></a:graphicData></a:graphic>'
        '</wp:inline></w:drawing></w:r></w:p>'
    )


# ---------------- Table S6 ----------------
PROMPTS = [
    ("What is the 475-year PGA in Istanbul, at rock and at the actual "
     "soil of the city?", "compute_hazard"),
    ("Give me the uniform hazard spectrum for Athens at the 2,475-year "
     "return period.", "compute_uhs"),
    ("Conditional mean spectrum for Vienna conditioned at 1 s.",
     "compute_cms"),
    ("What would a magnitude-6.5 earthquake at 20 km do to a mid-rise "
     "concrete frame on soft soil?", "compute_scenario"),
    ("Surface response spectrum for Madrid, EC8 site class C, with the "
     "conditional mean spectrum overlaid.", "compute_surface_spectrum"),
    ("Average annual loss for an unreinforced masonry house in Naples "
     "worth 800,000 euros.", "estimate_loss"),
    ("Is it worth retrofitting unreinforced masonry housing in Athens to "
     "confined masonry?", "evaluate_retrofit"),
    ("Select seven records for Bucharest matching the conditional "
     "spectrum and download the waveforms.", "select_records"),
    ("Which ground-motion models apply at this site, and how do I plug "
     "in my own?", "get_gmpes"),
    ("Re-run the Bucharest hazard with the Manea et al. (2022) model on "
     "the Vrancea region and compare with the default.",
     "compute_hazard (gmpe_override)"),
    ("Switch to a colour-blind-safe palette and compile everything into "
     "one report.", "set_preferences, generate_report"),
]


def cell(text, w, bold=False):
    b = "<w:b/><w:bCs/>" if bold else ""
    return ('<w:tc><w:tcPr>'
            f'<w:tcW w:w="{w}" w:type="dxa"/>'
            '<w:tcBorders>'
            '<w:top w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
            '<w:left w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
            '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
            '<w:right w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
            '</w:tcBorders>'
            '<w:shd w:val="clear" w:color="auto" w:fill="FFFFFF"/>'
            '<w:tcMar><w:top w:w="60" w:type="dxa"/>'
            '<w:left w:w="100" w:type="dxa"/>'
            '<w:bottom w:w="60" w:type="dxa"/>'
            '<w:right w:w="100" w:type="dxa"/></w:tcMar>'
            '<w:vAlign w:val="center"/></w:tcPr>'
            '<w:p w:rsidR="00074042" w:rsidRDefault="006C18A3">'
            f'<w:r><w:rPr>{b}<w:color w:val="000000"/>'
            '<w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>'
            f'<w:t>{text}</w:t></w:r></w:p></w:tc>')


rows = ('<w:tr>' + cell("Representative prompt", 6260, bold=True)
        + cell("Endpoint(s) invoked", 3100, bold=True) + "</w:tr>")
for prompt, eps in PROMPTS:
    rows += "<w:tr>" + cell(prompt, 6260) + cell(eps, 3100) + "</w:tr>"

table = ('<w:tbl><w:tblPr>'
         '<w:tblW w:w="9360" w:type="dxa"/>'
         '<w:tblLayout w:type="fixed"/>'
         '<w:tblCellMar><w:left w:w="100" w:type="dxa"/>'
         '<w:right w:w="100" w:type="dxa"/></w:tblCellMar>'
         '</w:tblPr>'
         '<w:tblGrid><w:gridCol w:w="6260"/><w:gridCol w:w="3100"/>'
         '</w:tblGrid>' + rows + "</w:tbl>")

# ---------------- assemble ----------------
S5 = (
    heading("S5. Custom GMM input contract")
    + para(
        "Every hazard endpoint accepts an optional gmpe_override argument "
        "that substitutes the ground-motion model on any subset of the "
        "seven tectonic region types (Shallow Default, Craton, Subduction "
        "Interface, Subduction Inslab, Non-Subduction Deep, Volcanic, and "
        "Iceland Atlantic Active Region). Three forms are accepted: (a) a "
        "dictionary keyed by tectonic-region name whose values are lists "
        "of (model, weight) pairs, where each model is an "
        "OpenQuake-registered class name, optionally with bracketed "
        "parameters (e.g. KothaEtAl2020ESHM20[sigma_mu_epsilon=1.0]); (b) "
        "a user-supplied callable — analytic or machine-learning, "
        "such as the ONNX ensemble of Sreenath et al. (2023) used in "
        "Section 3.3 — that receives magnitude, Joyner–Boore "
        "and rupture distance, site shear-wave velocity, and spectral "
        "period, and returns the mean and standard deviation of the "
        "natural-log spectral acceleration; or (c) an OpenQuake logic-tree "
        "XML file or string. Weights are renormalized to unity, the "
        "override is validated (tectonic-region resolution and model "
        "instantiation) before any computation runs, and tectonic regions "
        "absent from the override retain their published ESHM20 branches. "
        "The active logic tree, with branch weights, is logged on every "
        "call and is retrievable through the get_gmpes endpoint.")
)
S6 = (
    heading("S6. Representative natural-language prompts")
    + para(
        "Table S6 collects representative prompts spanning the five "
        "endpoint groups of Figure 3 in the main text, with the "
        "endpoint(s) each prompt invokes. The agent resolves the prompt, "
        "plans the call sequence, and fills the typed arguments; the user "
        "never writes a configuration file.")
    + caption("Table S6.",
              "Representative natural-language prompts and the endpoints "
              "they invoke.")
    + table
    + para("")
)
S7 = (
    heading("S7. Supplementary figures")
    + drawing("rId21", FIGD / "fig_pga_map.png", 31)
    + caption("Figure S1.",
        "Peak ground acceleration at the 475-year (left) and 2,475-year "
        "(right) return periods across the seventy-three-city European "
        "panel, computed by the framework at the bedrock reference "
        "Vs30 = 800 m s⁻¹ under the default ESHM20 logic-tree "
        "subset. The map qualitatively reproduces the published ESHM20 "
        "hazard map (Danciu et al., 2024); site-by-site agreement is "
        "quantified in Section 3.2 of the main text.")
    + drawing("rId22", FIGD / "fig_share_validation_map.png", 32)
    + caption("Figure S2.",
        "Mean absolute error in natural-log spectral acceleration between "
        "the framework and the EFEHR hazard-service reference at "
        "seventy-three European cities, at the (a) 475-year and (b) "
        "2,475-year return periods. Outliers exceeding 0.25 ln-units at "
        "475 years are circled; they are the Vrancea-influenced sites "
        "(Chișinău, Bucharest) and very-low-hazard sites where "
        "small absolute differences inflate the logarithmic metric "
        "(Section 3.2 of the main text).")
    + drawing("rId23", FIGD / "fig_sbr_pga_map.png", 33)
    + caption("Figure S3.",
        "Peak ground acceleration at the 475-year (left) and 2,475-year "
        "(right) return periods at the seventy-three-city panel with the "
        "custom-GMM substitution of Section 3.3 of the main text: the "
        "machine-learning ensemble of Sreenath et al. (2023) on the "
        "shallow-default region and the regional model of Manea et al. "
        "(2022) on the Vrancea non-subduction-deep region. To be read "
        "against Figure S1 for site-by-site comparison.")
)

s = DOC.read_text(encoding="utf-8")
anchor = '<w:p w14:paraId="146F28D7"'
i = s.index(anchor)
s = s[:i] + S5 + S6 + S7 + s[i:]
DOC.write_text(s, encoding="utf-8", newline="")
print("supplementary updated: S5, S6 (+table), S7 (+3 figures)")
