# Skill: ESHM20 / ESRM20 — Seismic Hazard & Risk Assessment

---

## What This Skill Does

This skill enables you to query the **2020 European Seismic Hazard Model (ESHM20)** and **2020 European Seismic Risk Model (ESRM20)** through a conversational AI interface backed by an MCP server. You can assess seismic hazard, building damage, financial loss, and retrofit benefit for any European city — using plain language, no configuration files, no specialist software. Every computation also produces an inline plot, can be saved to disk, and can be aggregated into a self-contained HTML report.

**Coverage:** 44 European countries + Turkey, North Africa, Iceland, Canary Islands, Azores.  
**Engine:** OpenQuake hazardlib (classical PSHA, Poissonian).  
**Speed:** 5–60 s per site (warm cache: <1 s).

---

## Key Concepts (Plain Language)

| Term | What It Means to You |
|---|---|
| **Return Period (yr)** | How rare the shaking is. 475 yr = 10% chance in 50 years (standard design level). |
| **PGA (g)** | Peak Ground Acceleration — how hard the ground shakes. 0.1 g = noticeable; >0.3 g = damaging. |
| **SA(T) (g)** | Spectral Acceleration at period T — relevant shaking for buildings of height T. |
| **SD(T) (cm)** | Spectral Displacement — how far a building sways. |
| **UHS** | Uniform Hazard Spectrum — the envelope of SA at all periods for one return period. |
| **CMS** | Conditional Mean Spectrum — realistic spectrum for a specific building's period. More accurate than UHS for structural analysis. |
| **Vs30 (m/s)** | Soil stiffness. Rock ≈ 800 m/s, soft soil ≈ 150 m/s. Higher Vs30 = less amplification. |
| **EC8 Site Class** | Eurocode 8 soil classification: A (rock) → E (soft shallow soil). |
| **AAL** | Average Annual Loss — expected loss per year averaged over all possible earthquakes. |
| **Damage States** | Slight / Moderate / Extensive / Complete — four levels of structural damage. |
| **Fragility** | Probability of reaching each damage state at a given shaking level. |
| **GEM Taxonomy** | Standard building classification code (e.g., `CR-LFINF-CDM-0H4` = 4-storey RC frame). |
| **Disaggregation (M–R–ε)** | Which earthquake scenarios (magnitude, distance, epsilon) dominate the hazard at your site. |
| **TRT** | Tectonic Region Type. ESHM20 distinguishes 6: Shallow Default, Craton, Subduction Interface, Subduction Inslab, Non-Subduction Deep, Volcanic. |

---

## The 25 Tools — What to Ask

### Setup & Discovery

**`download_eshm20_data`**  
> "Download the ESHM20 source files to local cache."  
Run once before first computation. All subsequent calls read from disk — no internet needed.

**`get_city_location`**  
> "Where is Tirana?" / "Get coordinates for Naples, Italy."  
Returns latitude, longitude from city name. Useful before explicit lat/lon overrides.

**`cache_stats`**  
> "Show cache statistics." / "Is the L0 session store working?"  
Returns L0 (in-memory, <1 s), L1 (disk, ~10 ms) hit/miss counts and disk usage.

**`session_store_clear`**  
> "Clear the session cache." / "Force fresh PSHA on next call."  
Evicts all L0 entries. Use after changing Vs30 assumptions or source model files.

**`help`**  
> "Help." / "How do I compute a design spectrum?" / "What tools are available?"  
Discovery tool. No topic = full overview. `topic=compute_cms` = detailed guidance.

**`list_gmpes`**  
> "Which GMMs apply at this site?" / "How do I provide a custom GMM?"  
Returns the active ESHM20 GMPE logic tree per TRT for the user's site or region, plus the custom-GMM contract (signature, units, supported TRTs, copy-paste templates).

---

### Hazard Computation

**`compute_hazard`**  
> "What is the PGA in Lisbon for a 475-year return period?"  
> "Give me PGA and PGV in Istanbul at bedrock and surface."  
Returns PGA (g), optionally PGV (cm/s), at bedrock (Vs30=800 m/s) and site Vs30. Fastest single-number hazard check. Emits a hazard-curve plot.

**`compute_uhs`**  
> "Give me the uniform hazard spectrum for Athens at 475 years."  
> "What is the SA(1.0s) in Bucharest for a 2475-year return period?"  
Returns SA(T) and SD(T) at all 17 ESHM20 periods (0.05–5.0 s) + PGA, bedrock and surface. Emits a UHS plot in log-log axes.

**`compute_spectrum`**  
> "Full response spectrum for Madrid, 975-year return period, including PGV."  
Most complete single call: PGA, SA(T), SD(T), PGV at bedrock and surface. Emits a bedrock+surface spectrum plot.

**`compute_cms`**  
> "Conditional Mean Spectrum for Rome, T*=0.5s, 475-year return period."  
> "CMS for an RC mid-rise building in Thessaloniki." *(T* auto-set from building fragility IMT)*  
Returns CMS, conditional sigma, UHS, and M–R–ε disaggregation. Plot shows CMS with ±1σ envelope and UHS overlay. **Stateful:** if hazard was computed first for this site, PSHA is skipped (5 s vs 15 s).

---

### Vulnerability & Risk

**`compute_fragility`**  
> "Show fragility curves for an unreinforced masonry building."  
> "What is the probability of complete damage at 0.3 g for RC_midrise?"  
Pure lookup — no PSHA needed. Returns lognormal fragility parameters and P(DS≥ds | IML) curves for 4 damage states. Emits a 4-line fragility plot.

**`compute_damage`**  
> "What is the damage probability for a masonry building in Naples at 475 years?"  
> "Expected damage to RC_highrise in Istanbul at 2475-year shaking."  
Returns P(slight/moderate/extensive/complete) and expected loss ratio at the site hazard level. Emits a damage-state bar chart. **Stateful:** reuses L0 hazard if available.

**`compute_risk`**  
> "Average annual loss for an RC mid-rise building in Lisbon worth €1 million."  
> "AAL and return-period losses for masonry building in Athens, structural loss."  
Returns AAL (ratio and €), losses at 50/100/200/475/975/2475 yr return periods. Replacement cost auto-fetched from ESRM20 if not provided. Emits a loss-by-return-period bar chart. **Stateful:** reuses L0.

**`list_building_types`**  
> "What building types are available?" / "List all taxonomy aliases."  
Returns alias → GEM v3.1 taxonomy code table. Use to find the right `building_type` value.

**`get_city_exposure`**  
> "How many buildings are in Tirana within 30 km?" / "ESRM20 building stock for Skopje."  
Returns building counts, replacement costs, occupants from ESRM20 by occupancy type (Res/Com/Ind). Emits an inventory-by-occupancy and top-8 macro-taxonomy bar.

---

### Engineering Workflows (One-Call Pipelines)

**`design_spectrum`** *(structural design)*  
> "Design spectrum for Madrid, EC8 site class C, 475-year return period."  
> "Design spectrum for Istanbul with CMS at T*=1.0 s."  
One call → geocoding + USGS Vs30 + PSHA bedrock + PSHA surface + EC8 site parameters + CMS. Complete code-compliant design spectrum. Plot shows design spectrum with optional CMS overlay.

**`estimate_loss`** *(risk assessment)*  
> "Estimate losses for an unreinforced masonry building in Naples worth €800,000."  
> "Risk summary for RC_midrise in Bucharest, occupant loss type."  
One call → full PSHA + fragility + AAL + return-period loss table. Replacement cost auto-fetched if omitted. Plots: damage bar at design Tr + loss-by-Tr bar.

**`evaluate_retrofit`** *(cost-benefit analysis)*  
> "Compare AAL before and after retrofitting masonry buildings in Athens to confined masonry, worth €2 million."  
One call → two risk workflows (baseline + retrofitted) → AAL reduction (%), annual monetary benefit (€). Plot: side-by-side AAL bar.

**`compute_scenario`** *(deterministic scenario)*  
> "M6.5 earthquake at 20 km from a soft soil site (Vs30=200), RC mid-rise building."  
> "Scenario assessment for M7.0, 50 km, Vs30=400, active shallow crust."  
No source model needed. Returns median ±1σ SA/SD spectra + damage state probabilities at median and ±1σ ground motion levels. Completes in <2 s. Plots: scenario spectrum with ±1σ envelope + damage bar.

**`select_records`** *(NLTHA input)*  
> "Select 11 ground-motion records for Naples, RC mid-rise, return period 475 years."  
Matches the Conditional Mean Spectrum at the site's T* using Baker & Lee (2018) / Jayaram, Lin & Baker (2011). Writes a text file of ESM waveform-download URLs and (optionally) downloads the records.

---

### Output Preferences & Reports

**`set_preferences`**  
> "Use colour-blind safe palette." / "Don't save to disk, just show in chat." / "Save outputs to ./my_run/."  
Sets session-wide output preferences. Inherited by every subsequent compute tool — no per-call arguments. Accepts: `save_to_disk` (bool), `output_dir` (path, relative by default), `inline_image` (bool — embed PNG in chat), `color_mode` (`default` | `cvd_safe` | `deuteranopia` | `protanopia` | `tritanopia` | `monochrome`), `palette` (`wong` | `ibm` | `viridis` | `cividis` | `tab10`), `plot_scale` (`log-log` | `lin-log` | `lin-lin`), `auto_report` (bool — accumulate into the HTML report).

**`get_preferences`**  
> "Show me current preferences." / "Where are plots being saved?"  
Returns the current snapshot, including `output_dir` (relative path) and `output_dir_resolved` (the absolute path it expands to).

**`generate_report`**  
> "Save the report." / "Export everything as HTML."  
Renders the accumulated session results (every plot, every site, every interpretation) into a single self-contained HTML file with embedded plots, value tables, sticky sidebar of contents, and a one-line interpretation under each figure.

**`clear_report`**  
> "Start a fresh report." / "Empty the report buffer."  
Empties the in-memory accumulator without deleting files on disk.

**`show_report_status`**  
> "What's currently queued for the report?"  
Lists current sites, kinds, and total entry count in the report buffer.

---

## Plots, Palettes & the HTML Report

* **Every compute tool emits one or two plots.** Hazard curves, UHS, response spectra, and CMS are rendered log-log by default. Fragility uses log-x / linear-y. Damage, AAL-by-Tr, retrofit comparison, and exposure breakdowns are vertical bar charts with value labels. Scenario spectra carry a shaded ±1σ envelope.
* **Three publication options simultaneously:** every plot is (a) emitted inline in the chat response as a base-64 PNG, (b) saved to `reports/<session_id>/*.png` on disk (relative path — stays inside the project folder), and (c) queued into the session HTML report. Any of the three can be turned off via `set_preferences`.
* **Colour-blind safe by default.** The Wong (Nature Methods 2011) 8-colour palette is the default. Switch to `color_mode='monochrome'` for grayscale + line-style cycle, `tritanopia` for a cividis ramp, `protanopia` for the IBM Design palette, or `deuteranopia` for the explicit Wong mapping. All palettes are perceptually uniform under the corresponding CVD condition.
* **The HTML report** groups entries by site (so switching cities opens a new section automatically), embeds the PNG of every plot, shows the data table next to each figure, includes a one-sentence interpretation, and ships with a sticky table-of-contents sidebar for navigation. Output is a single `.html` file with no external dependencies — works offline.

---

## Custom GMM per TRT (research extension)

You can replace any TRT's ground-motion model with your own. Pass a `gmpe_override` argument on any compute call. Three accepted forms:

1. **Plain Python callable** wrapped in `UserGMM(predict, sigma_lnSa, name, trt)`. The predict function has signature `predict(mag, rjb, rrup, vs30, period) -> (ln_sa_mean, ln_sa_sigma)`:

| Argument | Unit | Meaning |
|---|---|---|
| `mag` | dimensionless | moment magnitude Mw |
| `rjb` | km | Joyner-Boore distance |
| `rrup` | km | closest-rupture distance |
| `vs30` | m/s | site time-averaged shear-wave velocity |
| `period` | s | spectral period; 0.0 for PGA |
| `ln_sa_mean` | ln(g) | natural log of median Sa in g |
| `ln_sa_sigma` | ln(g) | total log-std of ln(Sa), typical 0.50–0.75 |

2. **OpenQuake-registered GMM dict**: `{trt: [{"model": "AkkarEtAlRjb2014", "weight": 0.5}, ...]}` — useful to swap in any class from `openquake.hazardlib.gsim`.
3. **XML file** (path or string) following the OpenQuake `<logicTree applyToTectonicRegionType="...">` schema.

The override is **always per-TRT**. TRTs absent from the override keep their ESHM20 defaults. The active LT (with branch weights) is logged on every PSHA call and is also retrievable through `list_gmpes`.

---

## Building Type Aliases

| Alias | Description | GEM Taxonomy |
|---|---|---|
| `RC_lowrise` | 2-storey RC infill frame, low ductility | `CR-LFINF-CDL-0H2` |
| `RC_midrise` | 4-storey RC infill frame, moderate ductility *(default)* | `CR-LFINF-CDM-0H4` |
| `RC_highrise` | 8-storey RC dual system, high ductility | `CR-LDUAL-DUH-H8` |
| `masonry_unreinf` | 2-storey unreinforced clay-brick masonry | `MUR-CL99-LWAL-DNO-H2` |
| `masonry_confined` | 2-storey confined masonry, low ductility | `MCF-LWAL-DUL-H2` |
| `steel_moment` | 4-storey steel moment frame, moderate ductility | `S-LFM-DUM-H4` |
| `wood_light` | 1-storey light wood frame, low ductility | `W-LFM-DUL-H1` |

You can also pass a full GEM v3.1 taxonomy string directly as `building_type`.

---

## EC8 Site Classes → Vs30

| Class | Description | Typical Vs30 (m/s) |
|---|---|---|
| A | Rock or hard ground | 800 |
| B | Stiff soil (360–800 m/s) | 560 |
| C | Medium soil (180–360 m/s) | 270 |
| D | Soft soil (<180 m/s) | 150 |
| E | Shallow soft layer over rock | 100 |

---

## Inputs — Quick Reference

| Parameter | What to Provide | Example |
|---|---|---|
| `city` | European city name | `"Istanbul"` |
| `country` | Country hint (optional) | `"Turkey"` |
| `latitude` / `longitude` | Override coordinates (decimal degrees) | `41.01`, `28.95` |
| `return_period` | Return period in years | `475` (default), `2475`, `975` |
| `building_type` | Alias or GEM taxonomy | `"RC_midrise"`, `"masonry_unreinf"` |
| `replacement_cost` | Building value in any currency | `1000000` |
| `site_class` | EC8 class A–E | `"C"` |
| `T_star` | CMS conditioning period (seconds) | `0.5`, `1.0` |
| `site_vs30` | Override Vs30 (m/s) — overrides USGS auto | `300` |
| `loss_type` | `"structural"` (default) or `"occupants"` | `"occupants"` |
| `radius_km` | Exposure search radius | `30.0` (default) |
| `gmpe_mode` | `"1"` = central GMPE (default), `"3"` = 3-branch Gauss-Hermite | `"3"` |
| `gmpe_override` | `UserGMM`, dict, or XML path/string — custom GMM per TRT | see "Custom GMM" above |
| `n_asm` / `n_fsm` | Logic-tree branches (advanced) | `3` / `2` (defaults) |

---

## Recommended Workflows

### Structural Design
```
1. design_spectrum(city, site_class, return_period, T_star)
   → Full SA/SD spectrum + CMS + on-disk plot in one call
```

### Risk Assessment
```
1. estimate_loss(city, building_type, replacement_cost)
   → AAL + damage probabilities + return-period losses + 2 plots in one call
```

### Retrofit Decision
```
1. evaluate_retrofit(city, baseline_building, retrofitted_building, replacement_cost)
   → AAL before/after + annual saving + comparison bar in one call
```

### Stateful Multi-Step (fastest)
```
1. compute_hazard(city, return_period)       ← PSHA runs, stored in L0 cache
2. compute_damage(city, building_type)       ← L0 hit, free (<1 s)
3. compute_risk(city, building_type, replacement_cost)  ← L0 hit, free (<1 s)
4. compute_cms(city, T_star)                 ← L0 hit, PSHA skipped (5 s not 15 s)
5. generate_report()                          ← writes one HTML covering all 4 steps
```

### Scenario (no source model needed)
```
1. compute_scenario(magnitude, distance_km, vs30, tectonic_region, building_type)
   → Done in <2 s, scenario spectrum + damage bar
```

---

## Outputs — What You Get Back

Every tool returns a JSON object. Key fields:

| Field | Meaning |
|---|---|
| `PGA_g` | Peak Ground Acceleration in g |
| `SA_UHS_g` | Uniform Hazard Spectrum SA values (dict keyed by period string e.g. `"SA(0.5s)"`) |
| `SD_UHS_cm` | Spectral Displacement in cm |
| `CMS_Sa_g` | Conditional Mean Spectrum SA values |
| `CMS_conditional_sigma` | Per-period conditional standard deviation |
| `disaggregation` | Mean/mode M, R, ε at the conditioning period |
| `AAL_loss_ratio` | Average Annual Loss as fraction of replacement cost |
| `AAL_currency` | AAL in monetary units |
| `return_period_losses` | Loss at 50/100/200/475/975/2475 yr |
| `damage` | P(slight/moderate/extensive/complete) + expected loss ratio |
| `bedrock` | Results at reference rock Vs30=800 m/s |
| `surface` | Results at site Vs30 (auto-fetched from USGS) |
| `amplification` | Surface/bedrock ratio |
| `source_model` | Unique sources used, logic-tree mode, distance screening |
| `plot_saved_path` | Relative path to the on-disk PNG (when `save_to_disk=true`) |
| `from_cache` | `true` if served from L0/L1 cache (no PSHA recomputed) |

The MCP response additionally carries the rendered PNG as an `image` content block when `inline_image=true`, so Claude Desktop displays the plot directly in chat.

---

## Important Notes

- **Underscores in all names are always preserved** — function names, variable names, parameter names, taxonomy strings, IMT keys (e.g. `SA(0.5)`, `SD(1.0)`), file names. Never silently drop or replace underscores.
- **ESHM20 source files** are hosted at `gitlab.seismo.ethz.ch/efehr/eshm20`. Run `download_eshm20_data` once before first computation.
- **ESRM20 files** (exposure, fragility, vulnerability) are at `gitlab.seismo.ethz.ch/efehr/esrm20`. Fetched automatically when needed.
- **Vs30 is always auto-fetched** from the USGS Global Vs30 Mosaic (topographic proxy). Override with `site_vs30` if you have a measured value.
- **Fast mode** (default) uses the highest-weight ESHM20 logic-tree branch. Accuracy: within 10–15% of full logic-tree mean at 475 yr for active crustal sites.
- **Bedrock hazard** (Vs30=800 m/s) is always computed. Surface hazard is added automatically when site Vs30 differs significantly from bedrock.
- **Craton sites** (northern Germany, Scandinavia, Baltic states) automatically receive a craton ASM supplement to prevent zero hazard.
- **AAL requires the full SA hazard curve** at the building's natural period — not a single UHS snapshot. The server handles this automatically.
- **CMS T\*** is auto-matched to the building's ESRM20 fragility IMT when `building_type` is provided (e.g., a 4-storey RC frame → T*=0.5 s automatically).
- **Loss type `"occupants"`** returns expected injured/killed persons per year rather than monetary loss. Requires `loss_type="occupants"`.
- **Outside ESHM20 coverage** (non-European sites) returns zero source contributions with an informative error — not a silent wrong result.
- **GMPE override is always per-TRT.** A single `UserGMM` overrides only its declared TRT (default `"Shallow Default"`); other TRTs keep ESHM20 defaults. There is no "apply to all sources" path by design.

---

## Example Queries You Can Ask

```
"What is the PGA in Lisbon for a 475-year return period?"
"Give me the full design spectrum for Istanbul, EC8 site class C."
"What is the probability of complete damage to an unreinforced masonry building in Naples at 475 years?"
"Estimate the average annual loss for a 4-storey RC building in Athens worth €1.5 million."
"Compare seismic risk before and after retrofitting masonry buildings in Bucharest to confined masonry, €3 million value."
"Conditional Mean Spectrum for a steel moment frame building in Madrid at 975-year return period."
"M6.8 scenario earthquake at 15 km from a site with Vs30=250, RC mid-rise, active shallow crust."
"How many buildings are in Tirana? What is their replacement cost?"
"Show fragility curves for a high-rise RC building."

# Output preferences
"Use colour-blind safe palette."
"Save plots to ./paris_run/."
"Don't save to disk, just show in chat."
"Switch to monochrome mode."

# Custom GMM
"Which GMMs are active at this site?"
"Use Manea et al. (2022) for the Vrancea / Non-Subduction Deep TRT at Bucharest." (Vrancea dominates Bucharest hazard, not shallow sources.)
"Use AkkarEtAlRjb2014 instead of Kotha2020 for the Shallow Default TRT at Athens."
"Apply my Manea-2022 model to Non-Subduction Deep, keep ESHM20 defaults elsewhere."

# Reports
"Save the session report as HTML."
"What's queued in the report buffer?"
"Clear the report and start over."

# Switching cities mid-conversation
"Now do the same for Athens."
"Add Istanbul to the report."
```

---

## Data Sources & References

| Item | Source |
|---|---|
| ESHM20 source model | Danciu et al. (2021), `gitlab.seismo.ethz.ch/efehr/eshm20` |
| ESRM20 exposure | Crowley et al. (2021), `gitlab.seismo.ethz.ch/efehr/esrm20_exposure` |
| ESRM20 fragility/vulnerability | Crowley et al. (2021), `gitlab.seismo.ethz.ch/efehr/esrm20_vulnerability` |
| GMM — crustal (default) | KothaEtAl2020ESHM20 (Kotha et al. 2022) — includes Vs30 site amplification |
| GMM — subduction interface | BCHydroESHM20SInter (Abrahamson et al. 2016 variant) |
| GMM — subduction inslab / deep | BCHydroESHM20SSlab |
| GMM — volcanic | LanzanoLuzi2019shallow |
| GMM — craton | ESHM20Craton |
| Vs30 | USGS Global Vs30 Mosaic (Heath et al. 2020) |
| CMS correlation | Baker–Jayaram (2008) inter-period correlation model |
| Record selection | Baker & Lee (2018), Jayaram, Lin & Baker (2011) |
| Computation engine | OpenQuake hazardlib (`calc_hazard_curves`) |
| Colour-blind palette | Wong (2011) — Nature Methods 8(6):441 |
