# -*- coding: utf-8 -*-
"""Round 3: npj-length trims (~1100 words), abstract <= 250 words,
percentages instead of ln-units, drop 2,475-yr detail, shorter captions,
Oslo long-period explanation, refreshed uniform-font figures."""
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
done, miss = [], []


def sub(old, new, tag=""):
    global s
    if old not in s:
        miss.append((tag, old[:100]))
        return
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
    i = s.index(f'<a:blip r:embed="{rid}"/>')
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


FIGS = ["fig1_architecture.png", "fig2_user_journeys.png",
        "fig3_tool_catalogue.png", "fig4_hazard_curves.png",
        "fig5_uhs.png", "fig6_customgmm_curves.png",
        "fig7_disagg_cms.png", "fig8_aal_map.png"]
for k, fname in enumerate(FIGS, start=1):
    src = FIGD / fname
    shutil.copyfile(src, MEDIA / f"image{k}.png")
    set_extents(f"rId{6 + k}", src)

# ===================== Abstract (<=250 words, % not ln, no 2,475) ======
sub("Probabilistic seismic hazard and risk analyses are backbone for "
    "building codes, insurance pricing, and disaster management, yet "
    "their open-engine pipelines remain accessible only to specialists. "
    "These models consist of a chain of numerous submodels that contain "
    "a large amount of information. Modifying each link of the chain "
    "remains difficult for non-experts, and this vast amount of "
    "available information is hard to leverage for applications other "
    "than those intended by the developers. This work presents the "
    "first agentic interface for the end-to-end probabilistic seismic "
    "hazard and risk chain. An open-source server is addressable "
    "through the Model Context Protocol (MCP) wrapping the OpenQuake "
    "engine and the published 2020 European Seismic Hazard and Risk "
    "Models using twenty-four typed endpoints. A large language model "
    "plans, translates, and explains; validated code (e.g., OpenQuake) "
    "computes every hazard value, damage probability, and loss number; "
    "and every response carries the source-model branches, ground "
    "motion model (GMM) labels, and data provenance. The results are "
    "benchmarked against the ESHM20 pan-European reference at "
    "seventy-three European cities, with mean absolute error of 5 "
    "%-damped spectral acceleration (peak ground acceleration and "
    "sixteen periods between 0.05 s and 5 s) within 0.12 ln-units at "
    "the 475-year return period and 0.14 at the 2,475-year return "
    "period (93 % of cities below 0.25), and chains hazard, fragility, "
    "and vulnerability into a complete loss estimate within minutes. "
    "Beyond replicating published products, the interface exposes "
    "capabilities the existing web services do not provide — "
    "conditional mean spectra, deterministic scenarios, surface "
    "(site-amplified) hazard, per-building damage and average annual "
    "loss, retrofit comparison, and record selection with waveform "
    "retrieval. The server also accepts a user-supplied GMM on any of "
    "seven tectonic region types, supporting hazard-map-level "
    "integration of newly developed models and their comparison against "
    "the published regional tree. The same layered design can be "
    "transferred to other regional models, alternative engines, and "
    "multi-hazard services, providing a template for agentic interfaces "
    "to validated scientific computing.",
    "Probabilistic seismic hazard and risk analyses underpin building "
    "codes, insurance pricing, and disaster management, yet their "
    "open-engine pipelines remain accessible only to specialists: each "
    "model is a chain of submodels that is difficult to modify and "
    "whose information content is hard to reuse beyond its packaged "
    "products. This work presents the first agentic interface to the "
    "end-to-end probabilistic seismic hazard and risk chain — an "
    "open-source server, addressable through the Model Context Protocol "
    "(MCP), that wraps the OpenQuake engine and the published 2020 "
    "European Seismic Hazard and Risk Models behind twenty-four typed "
    "endpoints. A large language model plans, translates, and explains; "
    "validated code computes every hazard value, damage probability, "
    "and loss; and every response carries source-model, ground-motion "
    "model (GMM), and data provenance. Benchmarked against the ESHM20 "
    "pan-European reference at seventy-three cities, the replicated "
    "475-year spectral accelerations agree with the official values "
    "within about 13 % on average, and a complete hazard-to-loss "
    "estimate runs within minutes. The interface also accepts a "
    "user-supplied GMM, analytic or machine-learning, on any tectonic "
    "region type of the published tree, and adds products the existing "
    "web services do not provide: conditional spectra, deterministic "
    "scenarios, surface hazard, per-building loss, retrofit comparison, "
    "and record selection with waveform retrieval. The same layered "
    "design transfers to other regional models, engines, and "
    "multi-hazard services.", tag="abstract")

# ===================== Intro ============================================
sub("Large language models now draft research code, interpret "
    "experimental protocols, and answer technical questions across the "
    "natural and engineering sciences (Kim et al., 2025; Pantiukhin et "
    "al., 2025). When the question requires a validated numerical "
    "pipeline such as the average annual seismic loss of a four-story "
    "reinforced-concrete frame in Athens, the language model has no "
    "direct access to the regional model files, the logic-tree weights, "
    "or the integration routines the answer depends on. The reply "
    "generated by it might be plausible but unsupported (Lin et al., "
    "2025; Y. Li et al., 2025). Agentic AI resolves this by separating "
    "two responsibilities: the language model plans, translates, and "
    "explains, while every numerical step is delegated to a validated "
    "tool whose inputs are checked against a typed schema and whose "
    "outputs are returned as structured data (Gridach et al., 2025; "
    "Hartung, 2025). The model never originates a number; it "
    "orchestrates the code that does.",
    "Large language models now draft research code, interpret "
    "experimental protocols, and answer technical questions across the "
    "natural and engineering sciences (Kim et al., 2025; Pantiukhin et "
    "al., 2025), but they have no access to the model files, logic-tree "
    "weights, or integration routines that a question such as the "
    "average annual loss of a concrete frame in Athens depends on; "
    "their unaided answers can be plausible yet unsupported (Lin et "
    "al., 2025; Y. Li et al., 2025). Agentic AI separates the "
    "responsibilities. The language model plans, translates, and "
    "explains, while every numerical step is delegated to a validated "
    "tool with schema-checked inputs and structured outputs (Gridach et "
    "al., 2025; Hartung, 2025); the model never originates a number.",
    tag="intro-llm")

# ===================== Methods ==========================================
sub("Following Hartung (2025), an agent is a large language model "
    "wrapped in a control loop that issues structured tool calls, reads "
    "back the results, and revises its plan. Each tool is a validated "
    "software unit, here the OpenQuake engine and its dependencies, "
    "that advertises a JSON Schema for its inputs. The host validates "
    "every call against this schema before the handler runs, so a wrong "
    "type or an out-of-range value is rejected before any computation. "
    "The Model Context Protocol carries these messages between a server "
    "that hosts the tools and a client that hosts the language model in "
    "a fixed JSON-RPC 2.0 format, so any MCP-compliant client can drive "
    "any MCP server without bespoke glue. The server presented here is "
    "static (the tool catalogue is fixed at start-up, which favors "
    "reproducibility) and stateful (a session-wide cache of expensive "
    "computations survives between calls within a single conversation).",
    "Following Hartung (2025), an agent is a language model wrapped in "
    "a control loop that issues structured tool calls, reads the "
    "results, and revises its plan. Each tool here is validated "
    "software, OpenQuake and its dependencies, that advertises a JSON "
    "Schema, so malformed or out-of-range inputs are rejected before "
    "any computation runs. The Model Context Protocol carries these "
    "messages in a fixed JSON-RPC 2.0 format, allowing any "
    "MCP-compliant client to drive the server without bespoke glue. The "
    "server is static (the catalogue is fixed at start-up, which favors "
    "reproducibility) and stateful (expensive results are cached across "
    "calls within a session).", tag="methods-mcp")

sub("Setup and discovery endpoints prepare the session and expose "
    "introspection (data download, geocoding, taxonomy listing, "
    "retrieval of the active GMM logic tree at a site, cache "
    "statistics, in-session cache clearing, and a free-form help "
    "endpoint); hazard endpoints traverse the probabilistic chain (peak "
    "ground acceleration at bedrock and at the surface, the uniform "
    "hazard spectrum at both levels, the conditional mean spectrum at a "
    "user-specified conditioning period (Baker, 2011), and a "
    "deterministic-scenario endpoint); risk and exposure endpoints turn "
    "intensity into consequence through fragility lookup, damage-state "
    "probabilities, the loss-ratio integral, and city-footprint "
    "exposure. Four engineering workflows compose these building blocks "
    "into the queries a practitioner asks — a surface-spectrum "
    "workflow that returns the site-amplified spectrum with an optional "
    "conditional mean spectrum, a loss-estimation workflow, a "
    "retrofit-evaluation workflow, and a record-selection workflow that "
    "queries the ESM database and runs the selection of Baker and Lee "
    "(2018) and Jayaram et al. (2011). A fifth group exposes "
    "session-wide output controls and the HTML report (set/get "
    "preferences and report generation). Each workflow absorbs the "
    "intermediate decisions — site class to shear-wave velocity, "
    "building name to GEM taxonomy, taxonomy to a structurally "
    "appropriate conditioning period — so the user does not have "
    "to. Part of the catalogue mirrors quantities already retrievable "
    "from the existing EFEHR web services — hazard curves, uniform "
    "hazard spectra, and hazard maps — while the remaining "
    "endpoints (conditional mean spectra, deterministic scenarios, "
    "surface spectra, damage and loss estimation, retrofit evaluation, "
    "record selection, and per-region GMM substitution) expose "
    "capabilities not available through those services; these are the "
    "endpoints highlighted in bold in Figure 3.",
    "Setup and discovery endpoints prepare the session and expose "
    "introspection; hazard endpoints traverse the probabilistic chain "
    "from peak ground acceleration and uniform hazard spectra (bedrock "
    "and surface) to the conditional mean spectrum (Baker, 2011) and a "
    "deterministic scenario; risk and exposure endpoints turn intensity "
    "into consequence through fragility, damage-state probabilities, "
    "the loss-ratio integral, and exposure. Four engineering workflows "
    "compose these blocks into the questions a practitioner actually "
    "asks (surface spectrum with optional conditional mean spectrum, "
    "loss estimation, retrofit evaluation, and ESM record selection "
    "after Baker and Lee (2018) and Jayaram et al. (2011)), and a fifth "
    "group manages preferences and the HTML report. Each workflow "
    "absorbs the intermediate decisions, from site class to shear-wave "
    "velocity and from building name to conditioning period, so the "
    "user does not have to. Hazard curves, spectra, and maps mirror "
    "what the EFEHR web services already serve; the remaining "
    "endpoints, bold in Figure 3, are not available through those "
    "services.", tag="catalogue-trim")

sub("It also provides the regionally adaptable logic tree, which is "
    "built on the shallow-crustal model of Kotha et al. (2020, 2022) "
    "and on scaled-backbone variants for cratonic regions (Weatherill "
    "and Cotton, 2020; Weatherill et al., 2020). ", "",
    tag="data-dup")

sub("This packaged mechanism enables the hazard maps and spectra "
    "computed with a candidate GMM to be compared directly with those "
    "of the published regional tree, rather than evaluating the "
    "candidate only through residual analyses against recorded ground "
    "motions (Kotha et al., 2022; Sreenath et al., 2023), and is "
    "therefore proposed as a first-step comparison channel "
    "complementary to traditional residual-based metrics.",
    "Hazard maps and spectra computed with a candidate GMM can thus be "
    "compared directly with the published tree, a first-step channel "
    "complementary to residual analyses against recorded ground motions "
    "(Kotha et al., 2022; Sreenath et al., 2023).", tag="customgmm-trim")

sub("The plotting layer offers five palettes selectable through a "
    "color-mode argument: a default qualitative palette; the Wong "
    "(2011) eight-color palette as color-blind-safe default and as the "
    "deuteranopia mode; the IBM Design five-color palette as protanopia "
    "mode; the cividis sequential ramp as tritanopia mode; and a "
    "monochrome mode that pairs greyscale with a line-style cycle for "
    "binary printing. All palettes are perceptually uniform under the "
    "corresponding color-vision deficiency. Color is not a cosmetic "
    "choice in this setting: empirical visualization research on "
    "seismic hazard maps shows that the color palette and "
    "classification scheme measurably change how hazard is read, and "
    "recommends perceptually ordered, color-vision-safe schemes for "
    "hazard communication (Schneider et al., 2023); the color-mode "
    "argument lets a user re-render any replicated hazard or risk "
    "product under such a scheme in a single conversational turn. "
    "Spectra are rendered on log–log axes by default, fragility "
    "on a log-x linear-y pair, and bar charts carry numerical labels.",
    "The plotting layer offers five palettes through a color-mode "
    "argument, including the Wong (2011) color-blind-safe default and "
    "modes for deuteranopia, protanopia, tritanopia, and monochrome "
    "printing, each perceptually uniform under the corresponding "
    "color-vision deficiency. Color is not cosmetic here: visualization "
    "research on seismic hazard maps shows that palette and "
    "classification scheme measurably change how hazard is read, and "
    "recommends perceptually ordered, color-vision-safe schemes "
    "(Schneider et al., 2023). The color-mode argument re-renders any "
    "replicated hazard or risk product under such a scheme in a single "
    "conversational turn.", tag="palette-trim")

sub("A session-wide report endpoint aggregates every figure, value "
    "table, and one-line interpretation per result into a "
    "self-contained HTML document. The document groups entries by site, "
    "opening an additional section automatically each time the user "
    "switches the analysis target. The HTML uses no external assets and "
    "can be archived or shared as a single file alongside the "
    "underlying JSON.",
    "A session-wide report endpoint aggregates every figure, value "
    "table, and one-line interpretation into a single self-contained "
    "HTML document, grouped by site, that can be archived alongside the "
    "underlying JSON.", tag="report-trim")

sub("The endpoint catalogue is addressed in natural language: the "
    "practitioner names the site (city or coordinates), the structure "
    "(taxonomy or colloquial name), and the engineering quantity of "
    "interest (return period, surface spectrum, average annual loss, "
    "retrofit benefit, record set), and the agent composes the matching "
    "tool sequence. Representative prompts spanning the five endpoint "
    "groups — base hazard, risk and exposure, engineering "
    "workflows, custom GMM substitution, and output controls — are "
    "collected in Supplementary Table S6 with the endpoint(s) each "
    "prompt invokes.",
    "The catalogue is addressed in natural language: the practitioner "
    "names the site, the structure, and the quantity of interest, and "
    "the agent composes the matching tool sequence. Representative "
    "prompts, with the endpoints each one invokes, are collected in "
    "Supplementary Table S6.", tag="queryspace-trim")

sub("The numerical content of the pipeline reduces to five governing "
    "equations that carry the chain from the fault to the building. "
    "These equations are standard in the probabilistic seismic hazard "
    "and risk literature; they are restated here so that the "
    "verification campaign of Section 3 below can be read against a "
    "concise reference, and so every endpoint trace to its mathematical "
    "content. The agent does not derive any of these equations: each is "
    "implemented in the numerical core and acts as an inductive bias "
    "that confines the agent to validated scientific boundaries "
    "(Toscano et al., 2025).",
    "The numerical content of the pipeline reduces to five standard "
    "equations that carry the chain from the fault to the building; "
    "they are restated here so the verification of Section 3 can be "
    "read against a concise reference. The agent does not derive them: "
    "each is implemented in the numerical core and acts as an inductive "
    "bias that confines the agent to validated boundaries (Toscano et "
    "al., 2025).", tag="goveq-trim")

sub("The tool catalogue is reachable through two interfaces sharing the "
    "same session state. A JSON-RPC entry point serves desktop chat "
    "clients and any MCP-compatible host. A browser-based Streamlit "
    "interface, run locally, exposes the same endpoints through a "
    "tick-box workspace, a chat panel routed to the same language "
    "model, an inline results gallery, and a one-click HTML report. "
    "Both interfaces consult the same preferences store, so a study "
    "started in one continues in the other without state loss.",
    "Two interfaces share the same session state: a JSON-RPC entry "
    "point for any MCP-compatible host, and a locally run browser "
    "interface with a form-based workspace, a chat panel, and a "
    "one-click HTML report. A study started in one continues in the "
    "other without state loss.", tag="interfaces-trim")

# ===================== Results ==========================================
sub("The spatial pattern reproduces the regional structure of the "
    "ESHM20 source model: the highest hazard (PGA > 0.30 g) "
    "concentrates along the Hellenic and Calabrian arcs, the Aegean "
    "back-arc, the Italian Apennines, eastern Anatolia, the Vrancea "
    "zone of Romania and Moldova, and the Icelandic rift system. "
    "Moderate hazard (0.10–0.30 g) spans the Dinaric Alps, the "
    "southern Iberian Peninsula, the Pyrenees, the southern "
    "Carpathians, and the Aegean islands, while the lowest values "
    "(< 0.05 g) occupy the Fennoscandian shield, the Baltic "
    "states, the Russian Plain, the German lowlands, the British Isles, "
    "and the western half of France.",
    "The spatial pattern reproduces the regional structure of the "
    "ESHM20 source model, from the highest hazard along the Hellenic "
    "and Calabrian arcs, the Apennines, eastern Anatolia, the Vrancea "
    "zone, and the Icelandic rift (PGA > 0.30 g) down to the "
    "stable north and west of the continent (< 0.05 g).",
    tag="3.1-map-trim")

sub("The GMM assignment per tectonic region follows the active logic "
    "tree exposed to the user (Section 2.4). Shallow-crustal sources, "
    "which dominate hazard across most of the continent, route through "
    "the regionally adaptable backbone of Kotha et al. (2020, 2022); "
    "Cratonic regions — northern Germany, Scandinavia, the Baltic "
    "states, and the Russian Plain — through the scaled-backbone "
    "tree of Weatherill and Cotton (2020); subduction interface and "
    "inslab through the BC Hydro-ESHM20 variants (Abrahamson et al., "
    "2016); the Vrancea non-subduction-deep zone through the BC Hydro "
    "slab variant in the published tree, with the region-specific Manea "
    "et al. (2022) model examined in Section 3.3; and volcanic source "
    "zones through Lanzano and Luzi (2019). Which model dominates at "
    "any given site is retrievable through the introspection endpoint "
    "and the diagnostic log emitted on every call.",
    "The GMM assignment per tectonic region follows the active logic "
    "tree exposed to the user (Section 2.4): the Kotha et al. (2020, "
    "2022) backbone for shallow crust, the Weatherill and Cotton (2020) "
    "scaled-backbone tree for cratonic regions, the BC Hydro-ESHM20 "
    "variants for subduction and for the Vrancea deep zone (Abrahamson "
    "et al., 2016; the regional Manea et al. (2022) alternative is "
    "examined in Section 3.3), and Lanzano and Luzi (2019) for volcanic "
    "zones. Which model dominates at a given site is retrievable "
    "through the introspection endpoint.", tag="3.1-gmm-trim")

sub("a product the existing web services do not provide. Site "
    "amplification raises the peak-ground-acceleration ordinate by "
    "factors of about 1.1 (Oslo, 610 m s⁻¹) to 1.45 (Istanbul, "
    "342 m s⁻¹), and the surface spectrum is the quantity the "
    "risk endpoints of Section 3.5 consume.",
    "a product the existing web services do not provide. Site "
    "amplification raises the peak-ground-acceleration ordinate by "
    "factors of about 1.1 (Oslo, 610 m s⁻¹) to 1.45 (Istanbul, "
    "342 m s⁻¹), and the surface spectrum is the quantity the "
    "risk endpoints of Section 3.5 consume. The visible long-period "
    "divergence at Oslo sits below 0.01 g, where the reduced cratonic "
    "branch subset and the tail of the reference grid dominate a "
    "log-scale comparison without engineering consequence.",
    tag="3.1-oslo")

sub("Discrepancy is quantified by the mean absolute error in "
    "natural-log spectral acceleration, computed over peak ground "
    "acceleration and the sixteen spectral periods between 0.05 s and 5 "
    "s common to both spectra. The reference spectra are those served "
    "by the EFEHR hazard service, which evaluates the complete ESHM20 "
    "logic tree, whereas the server evaluates its default truncated "
    "branch subset locally; the residual therefore aggregates the "
    "effect of branch truncation with any implementation difference. "
    "Such map-level comparisons follow the strategies formalized for "
    "modern probabilistic seismic hazard models by Weatherill et al. "
    "(2024), and the New Zealand National Seismic Hazard Model "
    "benchmarking of Abbott et al. (2020) — where hazard-curve "
    "discrepancies fell below 3 % nationally once implementation "
    "differences between a legacy code and OpenQuake were reconciled "
    "— indicates the level of agreement achievable when two codes "
    "implement the same model. The mean across the cities is 0.12 at "
    "the 475-year return period (median 0.10, range 0.02 at Tallinn to "
    "0.53 at Chișinău) and 0.14 at the 2,475-year return period, "
    "with 93 % of cities below 0.25 and 77 % below 0.15 (Supplementary "
    "Figure S2). In linear terms, 0.12 ln-units corresponds to a factor "
    "of 1.13 — the replicated spectra agree with the official "
    "values within about 13 % on average at the 475-year return period "
    "and within about 15 % at the 2,475-year return period.",
    "Discrepancy is quantified by the mean absolute error in "
    "natural-log spectral acceleration over peak ground acceleration "
    "and the sixteen periods between 0.05 s and 5 s common to both "
    "spectra; the EFEHR reference evaluates the complete ESHM20 logic "
    "tree while the server evaluates its default truncated subset, so "
    "the residual aggregates branch truncation with any implementation "
    "difference (comparison strategy after Weatherill et al., 2024; "
    "Abbott et al., 2020). Across the cities the replicated 475-year "
    "spectra agree with the official values within about 13 % on "
    "average (mean absolute ln-residual 0.12, median 0.10; 93 % of "
    "cities within about 28 %, i.e. below 0.25 ln-units; Supplementary "
    "Figure S2), and the agreement at the 2,475-year return period is "
    "comparable.", tag="3.2-trim")

sub("We ran a second pass over the same capital-city panel with the "
    "published ESHM20 GMM logic tree substituted through the custom-GMM "
    "interface (Section 2.4). The shallow-default tectonic region "
    "routes through the hybrid non-parametric model of Sreenath et al. "
    "(2023) — a five-branch ensemble (artificial neural network, "
    "deep neural network, gated recurrent unit, support vector machine, "
    "and random forest) trained on the ESM database — at unit "
    "weight, replacing the Kotha et al. (2020, 2022) backbone for "
    "active shallow crustal sources. The non-subduction-deep region, "
    "which carries the Vrancea intermediate-depth seismicity "
    "controlling Romanian and Moldovan hazard, routes through the "
    "regional model of Manea et al. (2022) at unit weight, replacing "
    "the BC Hydro-ESHM20 slab variant used for that region in the "
    "default tree. All other tectonic regions (craton, subduction "
    "interface, subduction inslab, volcanic) retain their ESHM20 "
    "defaults; the per-tectonic-region merge logic of the override "
    "guarantees that unsubstituted branches are left untouched.",
    "We ran a second pass over the same panel with the published GMM "
    "tree substituted through the custom-GMM interface (Section 2.4). "
    "The shallow-default region routes through the hybrid "
    "non-parametric model of Sreenath et al. (2023), a five-branch "
    "machine-learning ensemble trained on the ESM database, replacing "
    "the Kotha et al. (2020, 2022) backbone; the non-subduction-deep "
    "region, which carries the Vrancea seismicity controlling Romanian "
    "and Moldovan hazard, routes through the regional model of Manea et "
    "al. (2022), replacing the BC Hydro slab variant. All other "
    "tectonic regions retain their ESHM20 defaults.", tag="3.3-trim")

sub("At the Vrancea-dominated sites the Manea substitution lifts the "
    "hazard substantially: Bucharest moves from 0.17 g to 0.25 g at 475 "
    "years (from 0.31 g to 0.40 g at 2,475 years), and Chișinău "
    "from 0.07 g to 0.15 g (from 0.12 g to 0.24 g at 2,475 years), "
    "consistent with the calibration scope of Manea et al. (2022).",
    "At the Vrancea-dominated sites the Manea substitution lifts the "
    "475-year hazard substantially, from 0.17 g to 0.25 g at Bucharest "
    "and from 0.07 g to 0.15 g at Chișinău, consistent with the "
    "calibration scope of Manea et al. (2022).", tag="3.3-2475")

sub("Together, the two substitutions position the custom-GMM channel as "
    "a first-step hazard-map-level comparison pathway, complementary to "
    "traditional residual-based metrics. A developer substitutes a "
    "candidate model into the published regional tree and reads the "
    "hazard map or the response spectrum at any site directly from the "
    "same conversational session that produces the default-tree results "
    "in Sections 3.1 and 3.2.",
    "A developer can therefore substitute a candidate model into the "
    "published tree and read the resulting hazard curve, spectrum, or "
    "map from the same conversational session that produced the "
    "default-tree results.", tag="3.3-close")

sub("We apply the record-selection workflow at the capital-city panel "
    "with seven records per site under the disaggregation-anchored "
    "default filters. The default filters yield seven records on the "
    "first attempt at six low-to-moderate-hazard capitals (Vienna, "
    "Tirana, Berlin, Oslo, Madrid, and Reykjavík; stage 0 in "
    "Supplementary Table S4). The Vrancea-dominated Bucharest target "
    "also assembles seven records with default filters (stage 0) but at "
    "a high spectral-shape error norm, prompting a manual filter "
    "broadening (stage 0★ in Table S4) to improve the "
    "spectral-shape match while retaining the conditioning-period "
    "anchor. Three shallow-crustal sites with sparser database coverage "
    "at the relevant magnitude–distance–velocity ranges "
    "(Istanbul and Athens at stage 1; Naples at stage 2) require "
    "automatic loosening of the default bounds. At the high-seismicity "
    "Dinaric site at Tirana (modal scenario Mw ≈ 6.3, "
    "Joyner–Boore distance ≈ 12 km), the algorithm assembles "
    "seven matching records well within the ±0.5 magnitude, 1.5 "
    "× distance, and ±70 % shear-wave-velocity bounds and "
    "converges in two greedy passes. The spectral-shape error norms "
    "reported in Figure 7 reflect this behavior: shallow-crustal sites "
    "at moderate distance, well represented in the ESM database, "
    "achieve the lowest error norms. The Vrancea-dominated Bucharest "
    "target, by contrast, reaches the highest error norm because the "
    "database is dominated by shallow-crustal records at moderate "
    "distance and is structurally sparse for the deep-focus, far-field "
    "scenarios (magnitude ≈ 7.5, Joyner–Boore distance "
    "≈ 188 km) that control the Vrancea hazard; at this site the "
    "algorithm reports the loosening stage reached and the "
    "candidate-pool count transparently to the user, so the "
    "practitioner can decide whether to broaden the filters by hand or "
    "to escalate to a region-specific simulation suite.",
    "We apply the record-selection workflow at the capital-city panel "
    "with seven records per site under disaggregation-anchored default "
    "filters. The defaults succeed on the first attempt at the six "
    "low-to-moderate-hazard capitals; three shallow-crustal sites with "
    "sparser database coverage trigger automatic loosening of the "
    "bounds, and the per-city stages are tabulated in Supplementary "
    "Table S4. The spectral-shape error norms in Figure 7 follow the "
    "database: shallow-crustal sites at moderate distance, well "
    "represented in the ESM holdings, achieve the lowest norms, whereas "
    "the Vrancea-dominated Bucharest target reaches the highest because "
    "deep-focus, far-field scenarios (magnitude ≈ 7.5, "
    "Joyner–Boore distance ≈ 188 km) are structurally "
    "sparse in the database. At such sites the workflow reports the "
    "loosening stage and candidate-pool count transparently, so the "
    "practitioner can decide whether to broaden the filters or escalate "
    "to a region-specific simulation suite.", tag="3.4-trim")

sub("Per-city selection metadata, including the loosening stage reached "
    "at each city, are collected in Table S4. Figure 7 condenses the "
    "workflow into a single view: panels (a–c) compare the "
    "selected records with the disaggregation target at Vienna, "
    "Istanbul, and Reykjavík, and panel (d) overlays the target "
    "conditional mean spectrum (Eqs. 2–3) — a product the "
    "existing services do not provide — with the geometric mean "
    "of the suite selected at Vienna (error norm 0.24). Vienna lies on "
    "the shallow-crustal regime well represented in the ESM database, "
    "so the geometric mean lies within the conditional ± "
    "σ",
    "Figure 7 condenses the workflow into one view: panels (a–c) "
    "compare the selected records with the disaggregation target at "
    "Vienna, Istanbul, and Reykjavík, and panel (d) overlays the "
    "target conditional mean spectrum (Eqs. 2–3), a product the "
    "existing services do not provide, with the geometric mean of the "
    "suite selected at Vienna. There the geometric mean lies within the "
    "conditional ± σ", tag="3.4-cms-trim")

sub("An end-to-end loss-estimation run at the capital-city panel "
    "confirms that the modules behave consistently when chained through "
    "the workflows. We assign each city a representative residential "
    "taxonomy and a conditioning period consistent with its structural "
    "class: each city receives a taxonomy representative of its "
    "residential building stock (for example, mid-rise reinforced "
    "concrete in Vienna and Berlin, and unreinforced masonry in Athens, "
    "Istanbul, and Naples), and the conditioning period is set to the "
    "period of the intensity measure of the corresponding ESRM20 "
    "fragility function — SA(0.3 s) for unreinforced masonry and "
    "light timber, and SA(1.0 s) for mid- and high-rise reinforced "
    "concrete. The complete batch (cold cache, single CPU core) "
    "executes in 4,562 s, an average of 7.6 min per city. Across the "
    "panel, the peak ground acceleration at the surface scales with the "
    "EC8 amplification factors implied by the site class (CEN, 2004); "
    "the spectral acceleration at the building period reproduces the "
    "corresponding entry of the response spectrum; and the damage-state "
    "probabilities and loss ratios reproduce Eqs. 4 and 5 at the "
    "corresponding intensity. The average annual loss ratio spans four "
    "orders of magnitude across the panel, consistent with the "
    "corresponding span in absolute hazard. The qualitative ordering "
    "reproduces the ESRM20 administrative-level reference, with the "
    "intermediate-depth Vrancea contribution at Bucharest pulling the "
    "city below the trend a high-rise reinforced-concrete portfolio at "
    "high seismicity would otherwise produce. Per-city numerical output "
    "is collected in Table S3, and the layer-by-layer passage of the "
    "Istanbul hazard and loss queries from this batch is the pair of "
    "user journeys traced in Figure 2.",
    "An end-to-end loss-estimation run at the capital-city panel "
    "confirms that the modules behave consistently when chained. Each "
    "city receives a taxonomy representative of its residential stock "
    "(mid-rise reinforced concrete in Vienna and Berlin, unreinforced "
    "masonry in Athens, Istanbul, and Naples) with the conditioning "
    "period set by the intensity measure of the matching ESRM20 "
    "fragility function. The complete batch (cold cache, single CPU "
    "core) executes in 4,562 s, an average of 7.6 min per city; surface "
    "amplification, spectral ordinates, and damage and loss values "
    "reproduce Eqs. 4 and 5 at the corresponding intensities, and the "
    "loss ordering reproduces the ESRM20 administrative-level "
    "reference. Per-city output is collected in Table S3; the "
    "layer-by-layer passage of the Istanbul hazard and loss queries "
    "from this batch is the pair of journeys traced in Figure 2.",
    tag="3.5-trim")

sub("The AAL ratio is the expected long-run annual structural repair "
    "cost expressed as a fraction of the building’s replacement "
    "value, accumulated over all return periods through Eq. 5: a value "
    "of 0.5 % per year corresponds to an expected repair cost of about "
    "5,000 euros per year for every million euros of replacement value, "
    "so values below 1 % per year are the expected order of magnitude "
    "even at the most exposed European sites. For comparison, the "
    "country-level average annual loss ratios published with ESRM20 lie "
    "between roughly 0.06 % (Italy) and 0.13 % (Albania) per year "
    "(Crowley et al., 2021), which the per-building values of Figure 8 "
    "bracket, as a single low-ductility class evaluated at high-hazard "
    "city centers should. Each value is the convolution of Eq. 5 "
    "evaluated from the same cached hazard curves as the preceding "
    "sections, with replacement costs resolved from the ESRM20 exposure "
    "model. The published ESRM20 risk products stop at country and "
    "subnational administrative aggregates; resolving the same quantity "
    "for an individual building class at an exact site is a capability "
    "the published services do not offer (bold in Figure 3). The "
    "Vrancea branch-truncation deficit documented in Sections "
    "3.1–3.3 carries into the Chișinău value, which the "
    "Manea et al. (2022) substitution of Section 3.3 would raise "
    "accordingly.",
    "The AAL ratio is the expected annual structural repair cost as a "
    "fraction of replacement value, accumulated over all return periods "
    "through Eq. 5; 0.5 % per year means about 5,000 euros per year per "
    "million euros of value, so values below 1 % per year are the "
    "expected order even at the most exposed European sites. The "
    "country-level ratios published with ESRM20, roughly 0.06 % (Italy) "
    "to 0.13 % (Albania) per year (Crowley et al., 2021), are bracketed "
    "by the per-building values of Figure 8, as a single low-ductility "
    "class at high-hazard city centers should. The published ESRM20 "
    "risk products stop at administrative aggregates; resolving the "
    "same quantity for one building class at one site is a capability "
    "the published services do not offer (bold in Figure 3). The "
    "Vrancea truncation deficit of Sections 3.1–3.3 carries into "
    "the Chișinău value.", tag="3.5-aal-trim")

# ===================== Discussion =======================================
sub("Hallucination — confident output that is nonetheless wrong "
    "— is the dominant failure mode of a large language model in "
    "any technical setting, with direct consequences if a wrong "
    "intensity, a misquoted code clause, or a fabricated formula "
    "propagates into a design decision. Recent surveys converge on one "
    "mitigation: confine the model to planning and translation, and "
    "delegate every numerical step to validated code (Lin et al., 2025; "
    "Y. Li et al., 2025). The architecture follows this principle "
    "literally. The agent never produces a hazard curve, a fragility "
    "value, a damage probability, or a loss number; every such quantity "
    "is computed by the numerical core through OpenQuake, the ESHM20 "
    "source files, and the ESRM20 fragility and vulnerability tables. "
    "Hallucination in the seismological content of the response is "
    "therefore structurally prevented.",
    "Hallucination, confident output that is nonetheless wrong, is the "
    "dominant failure mode of a language model in any technical "
    "setting. Recent surveys converge on one mitigation: confine the "
    "model to planning and translation and delegate every numerical "
    "step to validated code (Lin et al., 2025; Y. Li et al., 2025). The "
    "architecture follows this principle literally — the agent "
    "never produces a hazard curve, fragility value, damage "
    "probability, or loss number — so hallucination in the "
    "seismological content of a response is structurally prevented.",
    tag="disc-halluc-1")

sub("Two residual failure modes remain, and both are addressed at the "
    "protocol boundary. The first is that the model could invent the "
    "arguments to a tool call — a fabricated city name, an "
    "unphysical shear-wave velocity, an out-of-range return period "
    "— which the per-tool JSON Schema rejects before the handler "
    "runs (addressing the descriptive-quality concerns audited in "
    "public MCP catalogues by Hasan et al., 2026). The second is that "
    "the model could skip a tool entirely or misread its output; this "
    "is mitigated by keeping the endpoint catalogue small and shipping "
    "with the server a short skill description that names, for each "
    "user intent, the canonical call sequence and the sensible "
    "parameter values.",
    "Two residual failure modes remain. The model could invent the "
    "arguments to a call (a fabricated city, an unphysical shear-wave "
    "velocity), which the per-tool JSON Schema rejects before the "
    "handler runs (Hasan et al., 2026); or it could skip a tool or "
    "misread its output, which is mitigated by the small catalogue and "
    "by a shipped skill description that names the canonical call "
    "sequence for each user intent.", tag="disc-halluc-2")

sub("Every response also carries the source-model branches, GMM labels, "
    "data sources, and any approximation flag — for example, the "
    "fragility-only fallback path taken when a tabulated vulnerability "
    "function is absent — in named provenance fields, in line with "
    "the recommendations of Errico et al. (2025) for secure MCP "
    "deployments. The record-selection workflow additionally returns "
    "the actual filter bounds, the loosening stage reached, and the "
    "spectral-shape error norm, so that any departure from "
    "engineering-recommended ranges is visible to the user. The "
    "language model is not the source of seismological fact in this "
    "design; the ground truth lives in the validated code and the EFEHR "
    "data, and the agent guides the user through it.",
    "Every response also carries the source-model branches, GMM labels, "
    "data sources, and any approximation flag in named provenance "
    "fields (Errico et al., 2025), and the record-selection workflow "
    "returns its actual filter bounds and error norms, so departures "
    "from recommended ranges stay visible. The ground truth lives in "
    "the validated code and the EFEHR data; the agent guides the user "
    "through it.", tag="disc-halluc-3")

sub("The framework has four limitations. First, the default "
    "source-model and GMM subsets evaluate the dominant axes of the "
    "ESHM20 logic tree — by default, the three top-weight "
    "area-source-model branches, the two top-weight "
    "fault-and-smoothed-seismicity branches, and the central "
    "ground-motion branch of each tectonic region, i.e., the branches "
    "that carry most of the epistemic weight of the tree — but do "
    "not propagate every authorized branch; at sites where long-tail "
    "uncertainty matters structurally, a richer subset is required and "
    "the workflows accept it through optional arguments. Second, the "
    "custom-GMM override (Section 2.4) operates at tectonic-region "
    "level rather than at individual-source level, so studies that "
    "require distinct models for two sources sharing the same "
    "tectonic-region type must currently be orchestrated as separate "
    "MCP calls within the same conversational session. Third, a small "
    "number of taxonomy strings lack a tabulated ESRM20 vulnerability "
    "function and fall back to a fragility-only path with a provenance "
    "flag. Fourth, the topographic-slope shear-wave-velocity proxy of "
    "Heath et al. (2020) carries a typical uncertainty of ±50 %, "
    "so practitioners with measured values should override the proxy; "
    "sites outside the geographic envelope of the underlying models "
    "return an informative error rather than a silent extrapolation.",
    "The framework has four limitations. The default branch subsets "
    "evaluate the dominant axes of the ESHM20 logic tree but not every "
    "authorized branch; where long-tail uncertainty matters, a richer "
    "subset can be requested through optional arguments. The custom-GMM "
    "override operates per tectonic region, not per individual source. "
    "A few taxonomy strings lack a tabulated ESRM20 vulnerability "
    "function and fall back to a fragility-only path with a provenance "
    "flag. And the topographic-slope shear-wave-velocity proxy (Heath "
    "et al., 2020) carries roughly ±50 % uncertainty, so measured "
    "values should override it where available; sites outside the "
    "models’ envelope return an informative error rather than a "
    "silent extrapolation.", tag="disc-limits")

sub("The same design admits multi-agent extensions: separate agents "
    "could encapsulate competing source-model variants, GMM logic "
    "trees, or site-amplification assumptions, with a coordinator agent "
    "reconciling them into a consensus estimate and an inter-agent "
    "dispersion that operationalizes epistemic uncertainty at the "
    "orchestration layer rather than only inside the logic tree (Chen "
    "& Bao, 2025; Liu et al., 2026; Pantiukhin et al., 2025).",
    "Multi-agent extensions follow the same pattern: separate agents "
    "encapsulating competing source models, GMM trees, or "
    "site-amplification assumptions, reconciled by a coordinator whose "
    "inter-agent dispersion operationalizes epistemic uncertainty at "
    "the orchestration layer (Chen & Bao, 2025; Liu et al., 2026; "
    "Pantiukhin et al., 2025).", tag="disc-multiagent")

# ===================== Conclusions ======================================
sub("We have presented the first agentic interface for end-to-end "
    "probabilistic seismic hazard and risk analysis: an open-source "
    "server, addressable through the Model Context Protocol, that wraps "
    "the OpenQuake engine and the published European reference models "
    "behind twenty-four typed endpoints, supporting three usage modes "
    "— replication of the published products at any site, scale, "
    "or color scale; substitution of individual links of the model "
    "chain; and extension of the underlying data to products the "
    "original services do not provide. Benchmarked against the ESHM20 "
    "pan-European reference at seventy-three cities, the server "
    "reproduces spectral acceleration with a mean absolute error of "
    "0.12 ln-units at the 475-year return period and 0.14 at the "
    "2,475-year return period, with the small number of high-residual "
    "sites interpretable as long-tail uncertainty controlled by "
    "intermediate-depth seismicity rather than as implementation "
    "defects.",
    "We have presented the first agentic interface for end-to-end "
    "probabilistic seismic hazard and risk analysis: an open-source "
    "server, addressable through the Model Context Protocol, that wraps "
    "the OpenQuake engine and the published European reference models "
    "behind twenty-four typed endpoints and supports three usage modes "
    "— replication, substitution, and extension. Benchmarked "
    "against the ESHM20 pan-European reference at seventy-three cities, "
    "the server reproduces 475-year spectral accelerations within about "
    "13 % on average, and the few high-residual sites trace to "
    "long-tail uncertainty from intermediate-depth seismicity rather "
    "than to implementation defects.", tag="conclusions-trim")

# ===================== Captions =========================================
sub("Two user journeys through the same layered stack at Istanbul. (a) "
    "Peak ground acceleration at the 475-year return period, at the "
    "rock reference and at the soil of the city. (b) Average annual "
    "loss for an unreinforced-masonry dwelling, which reuses the cached "
    "hazard of (a). All values are those returned by the server in the "
    "verification session of Section 3.5 (Supplementary Table S3).",
    "Two user journeys through the layered stack at Istanbul: (a) "
    "475-year PGA at rock and at the soil of the city; (b) average "
    "annual loss for an unreinforced-masonry dwelling, reusing the "
    "cached hazard of (a). Values are those returned in the "
    "verification session (Supplementary Table S3).", tag="cap-fig2")

sub("The twenty-four endpoints grouped by user intent. Endpoints "
    "prefixed get_ return published ESHM20/ESRM20 content; endpoints "
    "prefixed compute_ run new calculations. Bold boxes mark "
    "capabilities not available from the existing EFEHR web services "
    "— conditional spectra, deterministic scenarios, surface "
    "spectra, per-building damage and loss, retrofit comparison, and "
    "record selection. Every hazard endpoint additionally accepts a "
    "per-tectonic-region GMM override (Section 2.4).",
    "The twenty-four endpoints grouped by user intent. get_ endpoints "
    "return published ESHM20/ESRM20 content; compute_ endpoints run new "
    "calculations; bold boxes mark capabilities not available from the "
    "EFEHR web services. Every hazard endpoint also accepts a "
    "per-tectonic-region GMM override (Section 2.4).", tag="cap-fig3")

sub("Figure 4. Replicated PGA hazard curves at representative panel "
    "cities (solid: this framework with its default branch subset, Vs30 "
    "= 800 m s⁻¹) against the EFEHR hazard service, which "
    "evaluates the complete ESHM20 logic tree (dotted). Horizontal "
    "dashed lines mark the 475- and 2,475-year return periods. The "
    "curves agree within 1–15 % at the 475-year level except at "
    "the Vrancea-dominated Bucharest site, where the truncated default "
    "subset omits deep-seismicity branches that carry significant "
    "weight (Sections 3.2–3.3).",
    "Figure 4. PGA hazard curves at representative cities, Vs30 = 800 m "
    "s⁻¹: this framework with its default branch subset (solid) "
    "against the EFEHR service evaluating the complete ESHM20 tree "
    "(dotted). Agreement is within 1–15 % at the 475-year level "
    "except at Vrancea-dominated Bucharest, where the truncated subset "
    "omits influential deep-seismicity branches (Sections "
    "3.2–3.3).", tag="cap-fig4")

sub("Uniform hazard spectra at the 475-year return period for the panel "
    "cities. (a) Rock reference (Vs30 = 800 m s⁻¹): this "
    "framework (solid) against the EFEHR full-logic-tree reference "
    "(dotted). (b) Surface spectra at each city’s proxy-derived "
    "Vs30 (solid; values in the legend) — a site-amplified "
    "product not available from the existing EFEHR services (bold in "
    "Figure 3).",
    "475-year uniform hazard spectra at the panel cities. (a) Rock "
    "reference: this framework (solid) against the EFEHR full-tree "
    "reference (dotted). (b) Surface spectra at each city’s "
    "proxy-derived Vs30, a site-amplified product the EFEHR services do "
    "not provide.", tag="cap-fig5")

sub("Hazard-curve view of the custom-GMM substitution at Vs30 = 800 m "
    "s⁻¹. (a) Shallow-crustal sites (Istanbul, Athens): the "
    "machine-learning ensemble of Sreenath et al. (2023) replaces the "
    "Kotha et al. (2020, 2022) backbone on the shallow-default region. "
    "(b) Vrancea-dominated sites (Bucharest, Chișinău): the "
    "regional model of Manea et al. (2022) replaces the BC Hydro slab "
    "variant on the non-subduction-deep region. Solid: substituted "
    "tree; dotted: this framework with the default ESHM20 GMMs; "
    "dash-dotted: EFEHR full-logic-tree reference. The substitution "
    "closes most of the Vrancea gap of Figure 4 while leaving the "
    "shallow-crustal sites nearly unchanged; craton, subduction, and "
    "volcanic regions retain their ESHM20 defaults throughout.",
    "PGA hazard curves under the custom-GMM substitution (Vs30 = 800 m "
    "s⁻¹). (a) The machine-learning ensemble of Sreenath et al. "
    "(2023) on the shallow-default region. (b) The regional Manea et "
    "al. (2022) model on the Vrancea deep region. Solid: substituted "
    "tree; dotted: default ESHM20 GMMs; wide translucent: EFEHR full "
    "tree. The substitution closes most of the Vrancea gap of Figure 4; "
    "all other tectonic regions keep their ESHM20 defaults.",
    tag="cap-fig6")

sub("Disaggregation, conditional spectrum, and record selection in one "
    "view. (a–c) Magnitude–distance distribution of the "
    "seven selected records (dots) against the mean (star) and mode "
    "(cross) of the hazard disaggregation at Vienna, Istanbul, and "
    "Reykjavík; panel titles report the spectral-shape error norm "
    "ε. (d) Conditional mean spectrum at Vienna (target ± "
    "σ band) with the selected-suite geometric mean and the "
    "conditioning anchor Sa(T* = 1 s). Conditional spectra and "
    "disaggregation-anchored record selection are not provided by the "
    "existing EFEHR services (bold in Figure 3).",
    "Disaggregation, conditional spectrum, and record selection. "
    "(a–c) Selected records (dots) against the disaggregation "
    "mean (star) and mode (cross) at Vienna, Istanbul, and "
    "Reykjavík, with the spectral-shape error norm ε in the "
    "titles. (d) Conditional mean spectrum at Vienna (± σ "
    "band) with the selected-suite geometric mean; neither product is "
    "available from the EFEHR services.", tag="cap-fig7")

sub("The percentage is the expected average annual structural repair "
    "cost as a fraction of the building’s replacement value (0.5 "
    "% per year ≈ 5,000 euros per year per million euros of "
    "value). Holding the building class fixed isolates the hazard and "
    "site contribution to risk; replacement costs are taken from the "
    "ESRM20 exposure model, and the per-building, per-site resolution "
    "is finer than the administrative aggregates published with "
    "ESRM20.",
    "The percentage is the expected annual structural repair cost as a "
    "fraction of replacement value. Holding the building class fixed "
    "isolates the hazard and site contribution; the per-building, "
    "per-site resolution is finer than the administrative aggregates "
    "published with ESRM20.", tag="cap-fig8")

DOC.write_text(s, encoding="utf-8", newline="")
print(f"{len(done)} edits applied; {len(miss)} missed")
for t, frag in miss:
    print("MISS:", t, "->", frag)
