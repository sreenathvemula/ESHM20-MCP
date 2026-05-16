# Skill: ESHM20 / ESRM20 — Seismic Hazard & Risk Assessment

---

## What This Skill Does

This skill enables you to query the **2020 European Seismic Hazard Model (ESHM20)** and **2020 European Seismic Risk Model (ESRM20)** through a conversational AI interface backed by an MCP server. You can assess seismic hazard, building damage, financial loss, and retrofit benefit for any European city — using plain language, no configuration files, no specialist software.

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

---

## The 20 Tools — What to Ask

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
Discovery tool. No topic = full overview. `topic=computecms` = detailed guidance.

---

### Hazard Computation

**`compute_hazard`**  
> "What is the PGA in Lisbon for a 475-year return period?"  
> "Give me PGA and PGV in Istanbul at bedrock and surface."  
Returns PGA (g), optionally PGV (cm/s), at bedrock (Vs30=800 m/s) and site Vs30. Fastest single-number hazard check.

**`compute_uhs`**  
> "Give me the uniform hazard spectrum for Athens at 475 years."  
> "What is the SA(1.0s) in Bucharest for a 2475-year return period?"  
Returns SA(T) and SD(T) at all 17 ESHM20 periods (0.05–5.0 s) + PGA, bedrock and surface.

**`compute_spectrum`**  
> "Full response spectrum for Madrid, 975-year return period, including PGV."  
Most complete single call: PGA, SA(T), SD(T), PGV at bedrock and surface.

**`compute_cms`**  
> "Conditional Mean Spectrum for Rome, T*=0.5s, 475-year return period."  
> "CMS for an RC mid-rise building in Thessaloniki." *(T* auto-set from building fragility IMT)*  
Returns CMS, conditional sigma, UHS, and M–R–ε disaggregation. **Stateful:** if hazard was computed first for this site, PSHA is skipped (5 s vs 15 s).

---

### Vulnerability & Risk

**`compute_fragility`**  
> "Show fragility curves for an unreinforced masonry building."  
> "What is the probability of complete damage at 0.3g for RCmidrise?"  
Pure lookup — no PSHA needed. Returns lognormal fragility parameters and P(DS≥ds | IML) curves for 4 damage states.

**`compute_damage`**  
> "What is the damage probability for a masonry building in Naples at 475 years?"  
> "Expected damage to RChighrise in Istanbul at 2475-year shaking."  
Returns P(slight/moderate/extensive/complete) and expected loss ratio at the site hazard level. **Stateful:** reuses L0 hazard if available.

**`compute_risk`**  
> "Average annual loss for an RC mid-rise building in Lisbon worth €1 million."  
> "AAL and return-period losses for masonry building in Athens, structural loss."  
Returns AAL (ratio and €), losses at 50/100/200/475/975/2475 yr return periods. Replacement cost auto-fetched from ESRM20 if not provided. **Stateful:** reuses L0.

**`list_building_types`**  
> "What building types are available?" / "List all taxonomy aliases."  
Returns alias → GEM v3.1 taxonomy code table. Use to find the right `buildingtype` value.

**`get_city_exposure`**  
> "How many buildings are in Tirana within 30 km?" / "ESRM20 building stock for Skopje."  
Returns building counts, replacement costs, occupants from ESRM20 by occupancy type (Res/Com/Ind).

---

### Engineering Workflows (One-Call Pipelines)

**`design_spectrum`** *(structural design)*  
> "Design spectrum for Madrid, EC8 site class C, 475-year return period."  
> "Design spectrum for Istanbul with CMS at T*=1.0s."  
One call → geocoding + USGS Vs30 + PSHA bedrock + PSHA surface + EC8 site parameters + CMS. Complete code-compliant design spectrum.

**`estimate_loss`** *(risk assessment)*  
> "Estimate losses for an unreinforced masonry building in Naples worth €800,000."  
> "Risk summary for RCmidrise in Bucharest, occupant loss type."  
One call → full PSHA + fragility + AAL + return-period loss table. Replacement cost auto-fetched if omitted.

**`evaluate_retrofit`** *(cost-benefit analysis)*  
> "Compare AAL before and after retrofitting masonry buildings in Athens to confined masonry, worth €2 million."  
One call → two risk workflows (baseline + retrofitted) → AAL reduction (%), annual monetary benefit (€).

**`compute_scenario`** *(deterministic scenario)*  
> "M6.5 earthquake at 20 km from a soft soil site (Vs30=200), RC mid-rise building."  
> "Scenario assessment for M7.0, 50 km, Vs30=400, active shallow crust."  
No source model needed. Returns median ±1σ SA/SD spectra + damage state probabilities at median and ±1σ ground motion levels. Completes in <2 s.

**`select_records`** *(time-history selection)*  
> "Give me 7 ground-motion records matching the CMS for Vienna at T*=1.0s, 475 yr."  
> "Select records for a high-rise RC building in Istanbul; broaden filters if needed."  
One call → CMS (Eqs. 2–3) + disaggregation centroid → ESM (Mascandola et al. 2026) candidate pool filtered on magnitude, Joyner–Boore distance, and Vs30 → Baker & Lee (2018) / Jayaram et al. (2011) optimisation against the conditional mean and conditional covariance. Returns the selected suite (event IDs, M, R, Vs30, scale factor), the spectral-shape error norm (ε), the loosening stage reached, and the candidate-pool counts. Automatically loosens filters in up to three stages; reports a transparent failure if no seven-record suite is achievable, so the user can re-call with broadened ranges.

**`compute_sensitivity`** *(epistemic-axis sweep)*  
> "How sensitive is the AAL in Oslo to the Vs30 assumption?"  
> "Four-axis sensitivity for an RC mid-rise in Bucharest at 475 yr."  
Sweeps up to four epistemic axes — site Vs30 (0.5× / 1.0× / 1.5× baseline), building taxonomy alias bracket, source-model branch counts, and ground-motion-model option — around a baseline configuration. Returns the relative range of PGA, SA(T*), and AAL on each axis, together with the dominant axis identification. Use this to inform whether long-tail uncertainty matters at a given site before committing to a full logic-tree run.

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

You can also pass a full GEM v3.1 taxonomy string directly as `buildingtype`.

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
| `building_type` | Alias or GEM taxonomy | `"RCmidrise"`, `"masonryunreinf"` |
| `replacement_cost` | Building value in any currency | `1000000` |
| `site_class` | EC8 class A–E | `"C"` |
| `T_star` | CMS conditioning period (seconds) | `0.5`, `1.0` |
| `site_vs30` | Override Vs30 (m/s) — overrides USGS auto | `300` |
| `loss_type` | `"structural"` (default) or `"occupants"` | `"occupants"` |
| `radius_km` | Exposure search radius | `30.0` (default) |
| `gmpe_mode` | `"1"` = central GMPE (default), `"3"` = 3-branch Gauss-Hermite | `"3"` |
| `n_asm` / `n_fsm` | Logic-tree branches (advanced) | `3` / `2` (defaults) |

---

## Recommended Workflows

### Structural Design
```
1. design_spectrum(city, siteclass, returnperiod, Tstar)
   → Full SA/SD spectrum + CMS in one call
```

### Risk Assessment
```
1. estimate_loss(city, buildingtype, replacementcost)
   → AAL + damage probabilities + return-period losses in one call
```

### Retrofit Decision
```
1. evaluate_retrofit(city, baselinebuilding, retrofittedbuilding, replacementcost)
   → AAL before/after + annual saving in one call
```

### Stateful Multi-Step (fastest)
```
1. compute_hazard(city, returnperiod)       ← PSHA runs, stored in L0 cache
2. compute_damage(city, buildingtype)       ← L0 hit, free (<1 s)
3. compute_risk(city, buildingtype, replacementcost)  ← L0 hit, free (<1 s)
4. compute_cms(city, Tstar)                 ← L0 hit, PSHA skipped (5 s not 15 s)
```

### Scenario (no source model needed)
```
1. compute_scenario(magnitude, distancekm, vs30, tectonicregion, buildingtype)
   → Done in <2 s
```

### Time-history selection
```
1. select_records(city, buildingtype, returnperiod, nrecords=7)
   → CMS + disaggregation + ESM filter + Baker–Lee optimisation in one call
```

### Epistemic-axis sweep
```
1. compute_sensitivity(city, buildingtype, returnperiod, axes=["vs30","building"])
   → Relative range of PGA, SA(T*), AAL on each axis + dominant axis
```

---

## Outputs — What You Get Back

Every tool returns a JSON object. Key fields:

| Field | Meaning |
|---|---|
| `PGA_g` | Peak Ground Acceleration in g |
| `SA_UHS_g` | Uniform Hazard Spectrum SA values (dict keyed by period string e.g. `"SA(0.5)"`) |
| `SD_UHS_cm` | Spectral Displacement in cm |
| `CMS_Sag` | Conditional Mean Spectrum SA values |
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
| `from_cache` | `true` if served from L0/L1 cache (no PSHA recomputed) |

---

## Important Notes

- **Underscores in all names are always preserved** — function names, variable names, parameter names, taxonomy strings, IMT keys (e.g. `SA(0.5)`, `SD(1.0)`), file names. Never silently drop or replace underscores.
- **ESHM20 source files** are hosted at `gitlab.seismo.ethz.ch/efehr/eshm20`. Run `download_eshm20_data` once before first computation.
- **ESRM20 files** (exposure, fragility, vulnerability) are at `gitlab.seismo.ethz.ch/efehr/esrm20`. Fetched automatically when needed.
- **Vs30 is always auto-fetched** from the USGS Global Vs30 Mosaic (topographic proxy). Override with `sitevs30` if you have a measured value.
- **Fast mode** (default) uses the highest-weight ESHM20 logic-tree branch. Accuracy: within 10–15% of full logic-tree mean at 475 yr for active crustal sites.
- **Bedrock hazard** (Vs30=800 m/s) is always computed. Surface hazard is added automatically when site Vs30 differs significantly from bedrock.
- **Craton sites** (northern Germany, Scandinavia, Baltic states) automatically receive a craton ASM supplement to prevent zero hazard.
- **AAL requires the full SA hazard curve** at the building's natural period — not a single UHS snapshot. The server handles this automatically.
- **CMS T* is auto-matched** to the building's ESRM20 fragility IMT when `building_type` is provided (e.g., a 4-storey RC frame → T*=0.5 s automatically).
- **Loss type `"occupants"`** returns expected injured/killed persons per year rather than monetary loss. Requires `loss_type="occupants"`.
- **Outside ESHM20 coverage** (non-European sites) returns zero source contributions with an informative error — not a silent wrong result.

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
"What building types are available?"
"Download ESHM20 data."
"Show cache statistics."
```

---

## Data Sources & References

| Item | Source |
|---|---|
| ESHM20 source model | Danciu et al. (2021), `gitlab.seismo.ethz.ch/efehr/eshm20` |
| ESRM20 exposure | Crowley et al. (2021), `gitlab.seismo.ethz.ch/efehr/esrm20_exposure` |
| ESRM20 fragility/vulnerability | Crowley et al. (2021), `gitlab.seismo.ethz.ch/efehr/esrm20_vulnerability` |
| GMPE — crustal | KothaEtAl2020ESHM20 (Kotha et al. 2022) — includes Vs30 site amplification |
| GMPE — subduction | BCHydroESHM20 (Abrahamson et al. 2016 variant) |
| GMPE — volcanic | LanzanoLuzi2019 |
| GMPE — craton | ESHM20Craton |
| Vs30 | USGS Global Vs30 Mosaic (Heath et al. 2020) |
| CMS correlation | Baker–Jayaram (2008) inter-period correlation model |
| Record-selection candidates | Engineering Strong-Motion database, Mascandola et al. (2026) |
| Record-selection algorithm | Baker & Lee (2018); Jayaram, Lin & Baker (2011) |
| Computation engine | OpenQuake hazardlib (`calc_hazard_curves`) |

---

## How to Cite

If you use this skill or the underlying server in academic work, please cite:

> Vemula, S., Gatti, F., & Jehel, P. (2026). *Agentic Probabilistic Seismic Hazard and Risk Analysis.* (Manuscript under review.)
