# -*- coding: utf-8 -*-
"""Round 3b: the ten subs that missed in round 3 — entity-corrected
anchors and whole-paragraph replacements where Word split runs."""
import sys
from pathlib import Path

UNPACKED = Path(sys.argv[1])
DOC = UNPACKED / "word" / "document.xml"
s = DOC.read_text(encoding="utf-8")
done = []


def sub(old, new, tag=""):
    global s
    assert old in s, f"MISS ({tag}): {old[:90]!r}"
    s = s.replace(old, new, 1)
    done.append(tag)


def body_para(text):
    return ('<w:p w:rsidR="008C0A82" w:rsidRDefault="00317F43">'
            '<w:pPr><w:spacing w:after="140" w:line="300" '
            'w:lineRule="auto"/><w:jc w:val="both"/></w:pPr>'
            f'<w:r><w:t>{text}</w:t></w:r></w:p>')


def replace_para(frag, new_text, tag=""):
    global s
    i = s.find(frag)
    assert i >= 0, f"MISS para ({tag}): {frag[:80]!r}"
    start = s.rindex("<w:p ", 0, i)
    end = s.index("</w:p>", i) + len("</w:p>")
    s = s[:start] + body_para(new_text) + s[end:]
    done.append(tag)


# ---- abstract (whole paragraph) ----------------------------------------
replace_para(
    "Probabilistic seismic hazard and risk analyses are backbone",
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

# ---- catalogue paragraph (whole paragraph) -----------------------------
replace_para(
    "The agent sees a catalogue of twenty-four typed endpoints",
    "The agent sees a catalogue of twenty-four typed endpoints "
    "organized by user intent (Figure 3). The names follow a fixed "
    "convention: endpoints prefixed get_ return content published with "
    "ESHM20 or ESRM20 (model files, taxonomies, fragility tables, "
    "exposure, the active GMM logic tree), while endpoints prefixed "
    "compute_ run a new calculation. Setup and discovery endpoints "
    "prepare the session and expose introspection; hazard endpoints "
    "traverse the probabilistic chain from peak ground acceleration and "
    "uniform hazard spectra (bedrock and surface) to the conditional "
    "mean spectrum (Baker, 2011) and a deterministic scenario; risk and "
    "exposure endpoints turn intensity into consequence through "
    "fragility, damage-state probabilities, the loss-ratio integral, "
    "and exposure. Four engineering workflows compose these blocks into "
    "the questions a practitioner actually asks (surface spectrum with "
    "optional conditional mean spectrum, loss estimation, retrofit "
    "evaluation, and ESM record selection after Baker and Lee (2018) "
    "and Jayaram et al. (2011)), and a fifth group manages preferences "
    "and the HTML report. Each workflow absorbs the intermediate "
    "decisions, from site class to shear-wave velocity and from "
    "building name to conditioning period, so the user does not have "
    "to. Hazard curves, spectra, and maps mirror what the EFEHR web "
    "services already serve; the remaining endpoints, bold in Figure 3, "
    "are not available through those services. The catalogue is "
    "deliberately small: a smaller tool surface is easier to plan "
    "against and harder to misuse.", tag="catalogue-trim")

# ---- 3.1 map paragraph (entities) --------------------------------------
sub("The spatial pattern reproduces the regional structure of the "
    "ESHM20 source model: the highest hazard (PGA &gt; 0.30 g) "
    "concentrates along the Hellenic and Calabrian arcs, the Aegean "
    "back-arc, the Italian Apennines, eastern Anatolia, the Vrancea "
    "zone of Romania and Moldova, and the Icelandic rift system. "
    "Moderate hazard (0.10–0.30 g) spans the Dinaric Alps, the "
    "southern Iberian Peninsula, the Pyrenees, the southern "
    "Carpathians, and the Aegean islands, while the lowest values "
    "(&lt; 0.05 g) occupy the Fennoscandian shield, the Baltic states, "
    "the Russian Plain, the German lowlands, the British Isles, and the "
    "western half of France.",
    "The spatial pattern reproduces the regional structure of the "
    "ESHM20 source model, from the highest hazard along the Hellenic "
    "and Calabrian arcs, the Apennines, eastern Anatolia, the Vrancea "
    "zone, and the Icelandic rift (PGA &gt; 0.30 g) down to the stable "
    "north and west of the continent (&lt; 0.05 g).",
    tag="3.1-map-trim")

# ---- 3.4 first paragraph (whole paragraph) -----------------------------
replace_para(
    "We apply the record-selection workflow at the capital-city panel",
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

# ---- 3.5 first paragraph (whole paragraph) -----------------------------
replace_para(
    "An end-to-end loss-estimation run at the capital-city panel",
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

# ---- 3.5 AAL explanation (entity quote) --------------------------------
sub("The AAL ratio is the expected long-run annual structural repair "
    "cost expressed as a fraction of the building&#x2019;s replacement "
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

# ---- discussion hallucination p1 (whole paragraph) ---------------------
replace_para(
    "Hallucination — confident output that is nonetheless wrong",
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

# ---- multi-agent sentence (entity ampersand) ---------------------------
sub("The same design admits multi-agent extensions: separate agents "
    "could encapsulate competing source-model variants, GMM logic "
    "trees, or site-amplification assumptions, with a coordinator agent "
    "reconciling them into a consensus estimate and an inter-agent "
    "dispersion that operationalizes epistemic uncertainty at the "
    "orchestration layer rather than only inside the logic tree (Chen "
    "&amp; Bao, 2025; Liu et al., 2026; Pantiukhin et al., 2025).",
    "Multi-agent extensions follow the same pattern: separate agents "
    "encapsulating competing source models, GMM trees, or "
    "site-amplification assumptions, reconciled by a coordinator whose "
    "inter-agent dispersion operationalizes epistemic uncertainty at "
    "the orchestration layer (Chen &amp; Bao, 2025; Liu et al., 2026; "
    "Pantiukhin et al., 2025).", tag="disc-multiagent")

# ---- caption fig5 (entity quote) ---------------------------------------
sub("Uniform hazard spectra at the 475-year return period for the panel "
    "cities. (a) Rock reference (Vs30 = 800 m s⁻¹): this "
    "framework (solid) against the EFEHR full-logic-tree reference "
    "(dotted). (b) Surface spectra at each city&#x2019;s proxy-derived "
    "Vs30 (solid; values in the legend) — a site-amplified "
    "product not available from the existing EFEHR services (bold in "
    "Figure 3).",
    "475-year uniform hazard spectra at the panel cities. (a) Rock "
    "reference: this framework (solid) against the EFEHR full-tree "
    "reference (dotted). (b) Surface spectra at each city&#x2019;s "
    "proxy-derived Vs30, a site-amplified product the EFEHR services do "
    "not provide.", tag="cap-fig5")

# ---- caption fig8 (entity quote) ---------------------------------------
sub("The percentage is the expected average annual structural repair "
    "cost as a fraction of the building&#x2019;s replacement value (0.5 "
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
print(f"{len(done)} round-3b edits applied:")
for d in done:
    print(" -", d)
