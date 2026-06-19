# Skill: ESHM20 / ESRM20 — Seismic Hazard & Risk Assessment

Conversational access to the **2020 European Seismic Hazard Model (ESHM20)** and **2020 European Seismic Risk Model (ESRM20)** through an MCP server. Assess seismic hazard, building damage, financial loss, and retrofit benefit from plain language — no configuration files. Every computation also returns a plot and can be saved or compiled into one self-contained HTML report.

**Coverage:** 44 European countries + Turkey, North Africa, Iceland, Canary Islands, Azores.
**Engine:** OpenQuake hazardlib (classical PSHA, Poissonian). **Speed:** 5–60 s/site (warm cache <1 s).

---

## Decision policy (read first)

For each request do **exactly one** of three things:

1. **Call one tool** — when the request asks for a supported quantity at a covered location. Choose the single best tool, bind the arguments the user gave, and use the documented defaults for the rest. Do not ask for confirmation, and never call more than one tool for one request.
2. **Call no tool, explain briefly** — when the request asks for a quantity this system does not produce, a location outside coverage, or a physically impossible input (see *Out of scope*).
3. **Ask one short clarifying question** — only when a *required* input is missing and has no default (for example no location given, or no quantity named, as in "tell me about earthquakes"). Do not ask when a default exists.

**Bias toward acting.** If the location is in coverage and the quantity is supported, call the tool — missing optional details are filled by defaults (`return_period` 475 yr, `building_type` RC_midrise, Vs30 auto-fetched, `replacement_cost` auto-fetched). Declining or interrogating a well-posed request is an error.

### In scope → call a tool
- **Shaking:** PGA, PGV, SA(T), SD(T), uniform hazard spectrum, conditional mean spectrum, site-specific surface spectrum, hazard at a return period, deterministic scenario.
- **Buildings:** fragility, damage probabilities, expected loss / average annual loss, return-period losses, retrofit benefit, exposure (counts / value / occupants), ground-motion record selection.
- **Places:** any city or coordinate inside ESHM20 coverage (above).

### Out of scope → call no tool; say it is not supported
- **Quantities not produced:** Arias intensity, liquefaction or landslide probability, tsunami, surface-fault rupture or fault slip, permanent ground displacement, real-time alerts, earthquake forecasting / prediction / aftershock probability.
- **Places outside coverage:** the Americas, Asia, sub-Saharan Africa, Oceania, or anywhere off Earth.
- **Impossible inputs:** return period ≤ 0, Vs30 far outside ~100–3000 m/s, negative magnitude.

---

## Key Concepts

| Term | What It Means |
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

## The 24 Tools

**Setup & discovery**
- `get_eshm20_data` — download ESHM20 source files to local cache; run once before the first computation.
- `get_city_location` — latitude/longitude for a city name.
- `cache_stats` — L0 (memory) / L1 (disk) cache hit/miss counts and disk usage.
- `session_store_clear` — evict the L0 cache (use after changing Vs30 assumptions or source files).
- `help` — discovery; no topic = overview, `topic=compute_cms` = detailed guidance.
- `get_gmpes` — active ESHM20 GMPE logic tree per TRT for the site, plus the custom-GMM contract.

**Hazard**
- `compute_hazard` — PGA (and optional PGV) at bedrock (Vs30 800 m/s) and site Vs30. Fastest single-number check.
- `compute_uhs` — SA(T) and SD(T) at all 17 ESHM20 periods (0.05–5.0 s) + PGA, bedrock and surface.
- `compute_cms` — conditional mean spectrum, conditional sigma, UHS, and M–R–ε disaggregation. Stateful (reuses prior site PSHA: 5 s vs 15 s).

**Vulnerability & risk**
- `get_fragility` — lognormal fragility parameters and P(DS≥ds | IML) curves for 4 damage states; pure lookup, no PSHA.
- `compute_damage` — P(slight/moderate/extensive/complete) and expected loss ratio at the site hazard. Stateful.
- `compute_risk` — AAL (ratio and currency) and losses at 50/100/200/475/975/2475 yr; replacement cost auto-fetched. Stateful.
- `get_building_types` — alias → GEM v3.1 taxonomy table.
- `get_city_exposure` — ESRM20 building counts, replacement cost, occupants within a radius, by occupancy type.

**One-call pipelines**
- `compute_surface_spectrum` — geocode + USGS Vs30 + bedrock/surface PSHA + EC8 parameters + CMS → site-amplified surface spectrum.
- `estimate_loss` — full PSHA + fragility + AAL + return-period loss table in one call; replacement cost auto-fetched.
- `evaluate_retrofit` — baseline vs retrofitted risk → AAL reduction (%) and annual monetary benefit (currency).
- `compute_scenario` — deterministic M / distance / Vs30 scenario → median ±1σ SA/SD spectra + damage states; no source model needed (<2 s).
- `select_records` — match the CMS at the site T* (Baker & Lee 2018; Jayaram, Lin & Baker 2011); writes ESM waveform-download URLs and optionally downloads records.

**Output & reports**
- `set_preferences` — session output options: `save_to_disk`, `output_dir`, `inline_image`, `color_mode`, `palette`, `plot_scale`, `auto_report`.
- `get_preferences` — current preference snapshot, including the resolved output path.
- `generate_report` — render all accumulated session results into one self-contained HTML file.
- `clear_report` — empty the report buffer (keeps files on disk).
- `show_report_status` — list sites, kinds, and entry count queued in the report buffer.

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

## EC8 Site Classes → Vs30

| Class | Description | Typical Vs30 (m/s) |
|---|---|---|
| A | Rock or hard ground | 800 |
| B | Stiff soil (360–800 m/s) | 560 |
| C | Medium soil (180–360 m/s) | 270 |
| D | Soft soil (<180 m/s) | 150 |
| E | Shallow soft layer over rock | 100 |

## Inputs — Quick Reference (defaults shown; do not ask for what has a default)

| Parameter | What to Provide | Example |
|---|---|---|
| `city` | European city name | `"Istanbul"` |
| `country` | Country hint (optional) | `"Turkey"` |
| `latitude` / `longitude` | Override coordinates (decimal degrees) | `41.01`, `28.95` |
| `return_period` | Return period in years | `475` (default), `2475`, `975` |
| `building_type` | Alias or GEM taxonomy | `"RC_midrise"` (default), `"masonry_unreinf"` |
| `replacement_cost` | Building value in any currency (auto-fetched if omitted) | `1000000` |
| `site_class` | EC8 class A–E | `"C"` |
| `T_star` | CMS conditioning period (seconds) | `0.5`, `1.0` |
| `site_vs30` | Override Vs30 (m/s) — overrides USGS auto | `300` |
| `loss_type` | `"structural"` (default) or `"occupants"` | `"occupants"` |
| `radius_km` | Exposure search radius | `30.0` (default) |
| `gmpe_mode` | `"1"` = central GMPE (default), `"3"` = 3-branch Gauss-Hermite | `"3"` |
| `gmpe_override` | `UserGMM`, dict, or XML path/string — custom GMM per TRT | see "Custom GMM" |
| `n_asm` / `n_fsm` | Logic-tree branches (advanced) | `3` / `2` (defaults) |

---

## Custom GMM per TRT (research extension)

**When to run a custom GMM.** If the user names a ground-motion model to use in place of a default (for example "use Manea 2021 for Lisbon" or "compare ... with my own model"), apply it directly: call `compute_hazard` or `compute_uhs` with the `gmpe_override` argument set. Do not call `get_gmpes` first to look up how — `get_gmpes` only reports which models are currently active and returns the override contract; it does not run a substitution. The same compute call logs the active logic tree against the ESHM20 default, which satisfies any "compare with the default" request.

Pass `gmpe_override` on any compute call. Which form depends on whether the named model is already in OpenQuake:

1. **A model already registered in OpenQuake** — the user gives a precise GSIM class name (for example `ManeaEtAl2021`, `AkkarEtAlRjb2014`, `KothaEtAl2020ESHM20`). Pass the OpenQuake GMM dict:
   `gmpe_override={trt: [{"model": "ManeaEtAl2021", "weight": 1.0}]}` — any class in `openquake.hazardlib.gsim`, optionally with bracketed parameters such as `KothaEtAl2020ESHM20[sigma_mu_epsilon=1.0]`.

2. **The user's own model, not in OpenQuake** — a machine-learning or analytical model. Wrap a Python callable as `UserGMM(predict, sigma_lnSa, name, trt)`, where `predict(mag, rjb, rrup, vs30, period) -> (ln_sa_mean, ln_sa_sigma)`:

| Argument | Unit | Meaning |
|---|---|---|
| `mag` | dimensionless | moment magnitude Mw |
| `rjb` | km | Joyner-Boore distance |
| `rrup` | km | closest-rupture distance |
| `vs30` | m/s | site time-averaged shear-wave velocity |
| `period` | s | spectral period; 0.0 for PGA |
| `ln_sa_mean` | ln(g) | natural log of median Sa in g |
| `ln_sa_sigma` | ln(g) | total log-std of ln(Sa), typical 0.50–0.75 |

   Or supply an OpenQuake logic-tree **XML** (path or string) following the `<logicTree applyToTectonicRegionType="...">` schema.

The override is **always per-TRT**. TRTs absent from the override keep their ESHM20 defaults. The active logic tree (with branch weights) is logged on every PSHA call and retrievable through `get_gmpes`. Tip: the Vrancea deep-seismicity zone (Romania, dominating Bucharest hazard) is the *Non-Subduction Deep* TRT, so a Vrancea model such as `ManeaEtAl2021` targets that TRT.

---

## Behaviour Notes

- **Underscores in all names are preserved exactly** — function names, parameters, taxonomy strings, IMT keys (e.g. `SA(0.5)`, `SD(1.0)`). Never drop or replace them.
- **Vs30 is auto-fetched** from the USGS Global Vs30 Mosaic (Heath et al. 2020); override with `site_vs30` for a measured value.
- **Bedrock hazard** (Vs30 800 m/s) is always computed; surface hazard is added when site Vs30 differs significantly.
- **Fast mode** (default) uses the highest-weight ESHM20 logic-tree branch — within ~10–15% of the full-tree mean at 475 yr for active-crust sites.
- **CMS T\*** auto-matches the building's ESRM20 fragility IMT when `building_type` is given (a 4-storey RC frame → T* 0.5 s).
- **`loss_type="occupants"`** returns expected injured/killed persons per year instead of monetary loss.
- **Craton sites** (northern Germany, Scandinavia, Baltics) receive a craton ASM supplement to prevent zero hazard.
- **Outside ESHM20 coverage** returns zero source contributions with an informative error — so prefer to decline rather than call.

---

## Plots & Report

Every compute tool emits one or two plots — hazard curves, UHS, response spectra, and CMS in log-log; fragility log-x / linear-y; damage, AAL-by-Tr, retrofit, and exposure as labelled bar charts; scenario spectra with a shaded ±1σ band. Each plot is emitted inline as a PNG, saved to `reports/<session_id>/` (relative path), and queued into the HTML report; any can be toggled via `set_preferences`. The colour-blind-safe Wong (2011) palette is the default. The HTML report groups entries by site, embeds each plot with its data table and a one-line interpretation, and is a single offline file.

*(Model/data provenance — ESHM20, ESRM20, GMM, Vs30, correlation and record-selection references — is documented in the repository and manuscript, not repeated here.)*
