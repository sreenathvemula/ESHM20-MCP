# ESHM20-MCP — European Seismic Hazard & Risk via Model Context Protocol

> **An AI-accessible PSHA and seismic risk engine for Europe**, exposing the European Seismic Hazard Model 2020 (ESHM20) and European Seismic Risk Model 2020 (ESRM20) as **25 callable MCP tools** backed by `openquake.hazardlib`. The server adds **conditional-spectrum ground-motion record selection** from the Engineering Strong-Motion (ESM) database and accepts **user-supplied custom ground-motion models (GMMs) per tectonic region type** — overriding the ESHM20 default GMPE logic tree on any single call.

ESHM20-MCP lets AI agents, engineering workflows, or automated pipelines compute seismic hazard and risk for any European site without writing OpenQuake configuration files. Inputs use natural-language parameters (city name, EC8 site class, building type); outputs are structured JSON ready for structural design, insurance pricing, or emergency planning.

### Two ways to use the server

| Mode | Front-end | Where the LLM runs |
|------|-----------|--------------------|
| **MCP integration** *(developer / power user)* | VS Code, Claude Code, Claude Desktop, Codex, or any MCP-aware host | The host process — model + tool routing handled by your existing client |
| **Web (Streamlit)** *(no-code, browser-based)* | HTML at `http://localhost:8501`, launched with one double-click | A local Streamlit process that calls **your** Anthropic / OpenRouter API key directly; results render as plots + downloadable HTML report |

The same 24 tools and the same OpenQuake-backed compute path serve both front-ends — the web app is a thin UI wrapper around the MCP tool registry, not a re-implementation. See [Running the server](#running-the-server) and [`STREAMLIT_README.md`](STREAMLIT_README.md) for setup details.

### Associated paper

The design, validation, and end-to-end demonstration of the server are described in:

> **Vemula, S., Gatti, F., Jehel, P., & Cotton, F. (2026).** *Agentic Probabilistic Seismic Hazard and Risk Analysis.* Manuscript under review.

Please cite the paper when using this software in academic work.

***

## Scientific Foundation

| Component | Source |
|-----------|--------|
| Seismic source model | ESHM20 v12e — Danciu et al. (2021) |
| GMPE logic tree | `KothaEtAl2020ESHM20` (crustal), `BCHydroESHM20SInter/SSlab` (subduction), `ESHM20Craton`, `LanzanoLuzi2019` (volcanic) |
| Custom user-GMM hook | Any Python callable `f(mag, rjb, rrup, vs30, period) → (ln_Sa_mean, ln_Sa_sigma)` bound to a specific TRT via `gmpe_override` — see [`CUSTOM_GMM_GUIDE.pdf`](CUSTOM_GMM_GUIDE.pdf) |
| Vulnerability / fragility | ESRM20 — Crowley et al. (2021); GitLab project 188 |
| Exposure model | ESRM20 — Res / Com / Ind per country; GitLab project 186 |
| Pre-computed risk | ESRM20 country- and Admin1-level AAL; GitLab project 269 |
| Site Vs30 | USGS Global Vs30 Mosaic (Heath et al. 2020) via ArcGIS identify |

Three geographic regions are handled automatically based on coordinates:

| Region key | Coverage |
|------------|---------|
| `main` | Continental Europe, British Isles, Turkey, North Africa |
| `iceland` | Iceland island + offshore ESHM20 extent |
| `swIslands` | Canary Islands, Azores, Madeira |

Each region uses its own source model logic tree, GMPE logic tree, site model file, and per-TRT maximum-distance table.

***

## Architecture

```
┌─ MCP client (VS Code / Claude Code / Claude Desktop / Codex / …)
│      JSON-RPC 2.0 over stdin/stdout
│
└─ Streamlit web app (browser at localhost:8501)
       Anthropic / OpenRouter API + native tool-use
                       │
                       ▼
              server.py  ──►  tools.py  ──►  domain_layer.py
                       │                          (engineering workflows)
                       │
                       ▼
                  hazard_kernel.py
                   (4-tier cache routing + GMM dispatch)
                       │
   ┌───────────────────┼────────────────────────┐
   ▼                   ▼                        ▼
 L0 SessionStore   L1+L2 HazardCache       L3 ClassicalPSHAEngine
 (in-proc dict,    (in-memory LRU +         (psha_engine.py)
  TTL 3600 s)       pickle disk +             │
                    bilinear interp)          │
                                              ├─ source_loader.py
                                              │  └─ nrml_parser.py ──► GitLab cache
                                              ├─ site_model.py
                                              ├─ vulnerability.py  ──► GitLab cache
                                              ├─ exposure.py       ──► GitLab cache
                                              └─ user_gmpe.py
                                                 (custom GMM hook, per TRT)
                       │
                       ▼
              plotting.py + report.py
              (figures, PNGs, self-contained HTML)
```

ESHM20 source model XML files are downloaded from `gitlab.seismo.ethz.ch` on first use and cached at `~/.eshm20_cache`. All subsequent runs are fully offline.

### Four-Tier Cache

Cache lookup order for every hazard computation:

| Level | Store | Latency | Eviction | Notes |
|-------|-------|---------|----------|-------|
| **L0** SessionStore | In-process Python dict | ~1 µs | TTL 3600 s + LRU-64 | Same-session: hcurves reused across `compute_hazard / damage / risk / cms` with zero recompute |
| **L1** HazardCache (memory) | In-process LRU | ~10 µs | LRU-512 entries | Cross-call but in-process |
| **L2** HazardCache (disk) | Pickle files under `~/.eshm20_cache/hazard_cache/` | ~10 ms | Manual / `clear_cache.py` | Cross-session persistence; key = (lat₀.₁°, lon₀.₁°, vs30/50, sorted IMTs, scientific knobs) |
| **L3** PSHA Engine | OpenQuake hazardlib | 5–60 s | (never cached misses) | Writes results back into L0 and L2 |

**Bilinear spatial interpolation** sits between L2 and L3: if the four 0.1° grid nodes surrounding the requested site are all in L2, hazard curves at the exact site are interpolated in log-space — no PSHA call is issued.

***

## Computation Mode

### `fast`mode

Loads the top-`N_ASM` (default 3) area-source model (ASM) branches and top-`N_FSM` (default 2) fault-source model (FSM) branches by logic-tree weight. Each family is rescaled so its weights sum to 0.5. Shared source types (deep, volcanic, interface, twin-graben, SSM point sources) are loaded once at their aggregated LT weight.

```
area_disc = 20 km
```

**GMPE selection** (configurable per call):
- `gmpe_mode="1"` *(default)* — highest-weight (central) GMPE branch per active TRT (1 call)
- `gmpe_mode="3"` — 3-branch Gauss-Hermite weighted mean per TRT (3 calls, more accurate)
- `gmpe_override=…` — **user-supplied GMM** that fully replaces the ESHM20 default for one or more TRTs (see [Custom GMM per TRT](#custom-gmm-per-trt))

**Why not a "full" mode?**  
ASM and SSM are mutually exclusive representations of background seismicity in ESHM20. Loading both simultaneously double-counts seismicity and distorts long-period SA hazard. Fast mode loads one complete fault+SSM+deep+volcanic+interface branch family, which is both correct and computationally tractable.

### Site Amplification

`vs30` is propagated directly to the GMPE site context. `KothaEtAl2020ESHM20` includes a built-in site amplification term (Kotha et al. 2022), so running at the actual site Vs30 automatically returns amplified surface-level hazard. Bedrock hazard uses `vs30 = 800 m/s`; surface hazard uses the USGS-resolved site Vs30.

***

## Custom GMM per TRT

Any hazard tool accepts an optional `gmpe_override` argument that replaces the ESHM20 GMPE logic tree for one or more tectonic region types (TRTs). Three input forms:

1. **Python callable** — wrap your function (analytic, ML, or otherwise) in `UserGMM(predict_fn, trt="…")` and pass it. Signature:

   ```python
   def my_gmm(mag, rjb, rrup, vs30, period):
       # ... return ln_Sa_mean, ln_Sa_sigma  (both floats)
       return ln_mean, ln_sigma
   ```

2. **OpenQuake-registered GMPE** via a per-TRT dict:

   ```python
   gmpe_override = {
       "Shallow Default": [{"model": "AkkarEtAlRjb2014", "weight": 1.0}],
       "Volcanic":        [{"model": "LanzanoLuzi2019", "weight": 1.0}],
   }
   ```

3. **OpenQuake `<logicTree>` XML** — file path or raw XML string.

TRTs not listed in the override keep their ESHM20 defaults. Weights are renormalised to 1.0 per TRT if needed. The override is validated (TRT name resolution + OpenQuake GSIM-class instantiation) before any PSHA is run; bad inputs return an explicit error.

Accepted TRT names (case-insensitive, aliases supported): `Shallow Default`, `Craton`, `Subduction Interface`, `Subduction Inslab`, `Non-Subduction Deep`, `Volcanic`, `Iceland Atlantic Active Region`.

Full contract, worked examples, and ML-model integration recipes: [`CUSTOM_GMM_GUIDE.pdf`](CUSTOM_GMM_GUIDE.pdf).

***

## Supported Intensity Measures

| IM | Unit | Notes |
|----|------|-------|
| PGA | g | `KothaEtAl2020ESHM20` direct output |
| SA(T) | g | 17 periods: 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0 s |
| SD(T) | cm | Derived: SA(T) × 980.665 × (T/2π)² |
| PGV | cm/s | `KothaEtAl2020ESHM20` direct output |

All SA periods share a uniform intensity level array of 100 log-spaced levels from 0.0001 to 4.0 g, satisfying OpenQuake's requirement for a common level array within a single `imtls` dict.

Arias Intensity, CAV, and significant duration are **not available** from the ESHM20 GMPEs.

***

## MCP Tools (25 total)

### Setup & Discovery

| Tool | Description |
|------|-------------|
| `get_eshm20_data` | Pre-fetch all ESHM20 source XML to `~/.eshm20_cache` |
| `get_city_location` | Geocode a European city → lat/lon |
| `cache_stats` | L0 SessionStore + L1/L2 HazardCache + parsed source cache statistics |
| `session_store_clear` | Evict all L0 SessionStore entries to force fresh PSHA on next call |
| `get_gmpes` | List OpenQuake-registered GSIMs valid for each ESHM20 TRT (useful before crafting a `gmpe_override`) |
| `help` | Discovery: overview of all tools, per-tool detail, workflow guidance |

### Hazard

| Tool | Description |
|------|-------------|
| `compute_hazard` | PGA (+ optionally PGV) at bedrock and surface |
| `compute_uhs` | Uniform Hazard Spectrum — SA(T) and SD(T) at all 17 periods |
| `compute_cms` | Conditional Mean Spectrum conditioned on SA(T\*) — Baker (2011); **stateful**: reuses L0 hcurves, skips PSHA |

### Vulnerability & Risk

| Tool | Description |
|------|-------------|
| `get_fragility` | Lognormal fragility curves P(DS≥ds\|IML) — no PSHA needed |
| `compute_damage` | Damage-state probabilities at the site hazard level |
| `compute_risk` | Average Annual Loss (AAL) by convolving ESHM20 hazard × ESRM20 vulnerability |
| `get_building_types` | Available building taxonomy aliases and GEM codes |

### Engineering Workflows (Domain Layer)

| Tool | Description |
|------|-------------|
| `compute_surface_spectrum` | City + EC8 site class → bedrock + site-amplified surface spectrum + CMS |
| `estimate_loss` | City + building type → AAL + damage at multiple return periods |
| `evaluate_retrofit` | Before/after building type → AAL reduction + annual monetary benefit |
| `compute_scenario` | Deterministic M/R/Vs30 → ground motion spectrum + building damage |
| `get_city_exposure` | ESRM20 building stock, replacement costs, and occupants at a site |
| `select_records` | Conditional-spectrum ground-motion record selection: CMS + disaggregation → ESM (Mascandola et al. 2026) candidates → Baker–Lee (2018) optimisation; returns selected suite + ε + loosening stage |

### Session, Preferences, and Reporting

| Tool | Description |
|------|-------------|
| `set_preferences` | Set session-scoped output preferences (colour-blind palette, save-to-disk toggle, inline-image toggle, output directory) — inherited by every downstream compute tool |
| `get_preferences` | Return the active preference set |
| `generate_report` | Build a single self-contained HTML report from every result in the session (embedded base64 PNGs, grouped by site) |
| `show_report_status` | Report queue: how many results are buffered, which sites/tools they cover |
| `clear_report` | Drop the buffered results without generating a report |

***

## Stateful Session Architecture

The server is **stateful**. Hazard curves computed by any tool call are stored in the L0 SessionStore for the duration of the session (TTL 3600 s). Recommended patterns:

```
# Structural design (2 PSHA calls: bedrock + site)
compute_surface_spectrum(city, site_class, T_star)
  → CMS reuses site hcurves from same call (PSHA not re-run)

# Risk assessment (1 PSHA call)
estimate_loss(city, building_type, replacement_cost)
  → damage + AAL + return-period losses share one PSHA

# Stacked tools (PSHA runs once; subsequent calls free)
compute_hazard(city) → L0 stored (~30 s)
compute_cms(city)    → L0 hit, PSHA skipped (~5 s)
compute_damage(city) → L0 hit (~1 µs)
compute_risk(city)   → L0 hit (~1 µs)
```

***

## Vulnerability Pipeline

Data sources (all from `gitlab.seismo.ethz.ch`):
- **Project 188** (`esrm20_vulnerability`): fragility/vulnerability XLSX files
- **Project 186** (`esrm20_exposure`): per-country exposure CSVs
- **Project 269** (ESRM20 risk): pre-computed `European_Risk_Country.csv` and `European_Risk_Admin1.csv`

Priority for vulnerability functions:
1. **Tabulated NRML XML** (`vulnerability_total-repl-cost_ESRM20_VariousIM.xml` or `vulnerability_loss-of-life_ESRM20_VariousIM.xml`) from project 192 — preferred for `compute_risk` and `estimate_loss`
2. **XLSX** (`esrm20_fragility_various_IM_lognormal.xlsx`, sheet "Final") from project 188 — used when NRML XML is unavailable
3. **Hardcoded FALLBACK_FRAGILITY** — last resort for common building types

AAL integration formula:

```
AAL = Σ_j |Δλ_j| × 0.5 × (L_j + L_{j+1})
```

where λ are annual exceedance rates and L are expected loss ratios from the vulnerability function. Integration over the full intensity range at the building's natural period (`SA(T)`) is mandatory — UHS point values must **never** be used as a substitute.

**Hard stop on incomplete hazard curves for risk**: if the engine returns missing SA(T) periods, the workflow raises an error rather than silently substituting PGA, which would corrupt AAL by a factor proportional to (PGA/SA(T))³.

**Replacement cost auto-fetch**: when the caller does not supply `replacement_cost`, the engine queries the ESRM20 exposure model within a 30 km radius and estimates per-building cost from nearest assets.

**Loss types supported**: `structural` (loss ratio × replacement cost, EUR) and `occupants` (fatality fraction × building occupants, persons/year).

***

## Building Taxonomy Aliases

| Alias | GEM Taxonomy | Description |
|-------|-------------|-------------|
| `RC_lowrise` | `CR-LFINF-CDL-0H2` | RC frame, low ductility, 1–3 floors |
| `RC_midrise` | `CR-LFINF-CDM-0H4` | RC frame, medium ductility, 3–6 floors |
| `RC_highrise` | `CR-LDUAL-DUH-H8` | RC dual-system, high ductility, 7+ floors |
| `masonry_unreinf` | `MUR-CL99-LWAL-DNO-H2` | Unreinforced clay masonry, no seismic design |
| `masonry_confined` | `MCF-LWAL-DUL-H2` | Confined masonry, low ductility |
| `steel_moment` | `S-LFM-DUM-H4` | Steel moment frame, medium ductility |
| `wood_light` | `W-LFM-DUL-H1` | Light wood frame, low ductility |

Use `get_building_types` for the full ESRM20 taxonomy list, or pass a GEM taxonomy string directly.

***

## EC8 Site Classification

| Class | Vs30 range | Representative Vs30 | Description |
|-------|-----------|-------------------|-------------|
| A | ≥ 800 m/s | 800 m/s | Rock or rock-like formation |
| B | 360–800 m/s | 580 m/s | Very dense sand/gravel or very stiff clay |
| C | 180–360 m/s | 270 m/s | Dense or medium-dense sand/gravel or stiff clay |
| D | < 180 m/s | 140 m/s | Loose-to-medium cohesionless or soft cohesive soil |
| E | profile-dependent | ~200 m/s proxy | Shallow soft alluvium (5–20 m) over rock |

Class A anchors to 800 m/s (ESHM20 / KothaEtAl2020 reference rock). Class E is profile-shape defined and cannot be inferred from Vs30 alone — a proxy Vs30 is used for the GMPE site term.

***

## Installation

```bash
git clone https://github.com/sreenathvemula/ESHM20-MCP
cd ESHM20-MCP
```

A conda environment is strongly recommended (OpenQuake requires specific NumPy/SciPy versions):

```bash
conda create -n opensees -c conda-forge python=3.12 openquake.engine -y
conda activate opensees
pip install requests openpyxl
```

For the **web (Streamlit) front-end**, add:

```bash
conda install -n opensees -c conda-forge streamlit anthropic -y
# optional, for OpenRouter routing:
pip install openai
```

### Optional dependencies

| Package | Required for |
|---------|-------------|
| `openpyxl` | Reading ESRM20 fragility/vulnerability XLSX files |
| `requests` | GitLab file downloads + USGS Vs30 lookup |
| `streamlit`, `anthropic` (and/or `openai`) | The browser web front-end |

***

## Running the Server

### A. MCP integration (VS Code, Claude Code, Claude Desktop, Codex, …)

```bash
python server.py
```

Logs are written to `~/.eshm20_mcp/server.log`. The server listens for JSON-RPC 2.0 messages on `stdin` and writes responses to `stdout`.

**VS Code / Claude Code (`.vscode/mcp.json`)**

```json
{
  "servers": {
    "ESHM20": {
      "type": "stdio",
      "command": "python",
      "args": ["path/to/server.py"]
    }
  }
}
```

**Claude Desktop (`claude_desktop_config.json`)**

```json
{
  "mcpServers": {
    "ESHM20": {
      "type": "stdio",
      "command": "python",
      "args": ["path/to/server.py"]
    }
  }
}
```

**Codex / other MCP hosts** — point any MCP-aware client at `python path/to/server.py` over stdio; no host-specific code is required.

### B. Web front-end (Streamlit, in a browser)

Double-click [`run_streamlit.bat`](run_streamlit.bat) on Windows. A console window opens and your default browser opens at `http://localhost:8501`. Paste your Anthropic or OpenRouter API key into the sidebar (held in the Streamlit process's RAM only — never written to disk) and use either the form-driven **Workspace** page or the natural-language **Chat** page. All 24 tools are reachable from both.

Full walkthrough: [`STREAMLIT_README.md`](STREAMLIT_README.md).

***

## First Use

```python
# 1. Pre-fetch ESHM20 source XMLs (~2–5 min, runs once)
get_eshm20_data()

# 2. Verify files on disk
cache_stats()

# 3. Structural design spectrum
compute_surface_spectrum(city="Rome", site_class="C")

# 4. Seismic risk for a building
estimate_loss(city="Istanbul", building_type="masonry_unreinf", replacement_cost=800000)

# 5. Custom GMM (e.g. an ML predictor) at one TRT
compute_hazard(
    city="Bucharest",
    gmpe_override={"Non-Subduction Deep": [{"model": "MyTrainedMLGMM"}]},
)
```

After the first download all computations run fully offline.

***

## Key Design Decisions

**Top-N LT branches in fast mode** — `run_fast` loads the top-3 ASM + top-2 FSM logic-tree branches (by weight), rescales each family to sum to 0.5, and adds shared source types at their aggregated weight. Area discretisation is 20 km (vs the official ESHM20 setting of 10 km), which reduces computation time by ~4× while preserving good accuracy for engineering purposes.

**Automatic area-disc retry loop** — if any AreaSource polygon is smaller than the configured discretisation, `_fix_area_disc_for_small_polygons` reduces the disc to 45% of the polygon's minimum extent. A full retry sequence [20→15→10 km] handles residual failures.

**Per-TRT per-region maximum distances** — `calc_hazard_curves` receives the ESHM20-official TRT distance cutoffs from `config.get_trt_distances()` (not OpenQuake's internal 300 km default). Deep/Vrancea sources receive 500 km; volcanic sources 50 km.

**Custom GMM hook** — a `gmpe_override` argument on any hazard tool replaces the ESHM20 GMPE logic tree at one or more TRTs with user code, OpenQuake-registered alternatives, or an OpenQuake `<logicTree>` XML. The override is validated before PSHA runs; unaffected TRTs keep their ESHM20 defaults.

**Hard stop on incomplete hazard curves for risk** — `compute_risk` and `estimate_loss` require the full λ(SA) curve at the building's natural period. If any of the 17 SA periods is missing from `hcurves`, the engine raises an error rather than silently falling back to PGA.

**USGS Vs30 enforced for city/coordinate workflows** — all city-based tools resolve Vs30 from the USGS Global Vs30 Mosaic (Heath et al. 2020) via ArcGIS identify (2 attempts, 15 s timeout each). The city-database fallback is used only when USGS is unavailable. User-supplied `site_vs30` overrides are only accepted by tools that explicitly document this.

**Tabulated ESRM20 vulnerability preferred over fragility fallback** — `compute_risk` and `estimate_loss` attempt the tabulated NRML XML from project 192 first. Fragility-based integration (xlsx + damage-to-loss ratios) is used only when the NRML XML is unavailable.

**CMS reuses L0 hcurves** — `compute_cms` calls `_hcurves_result()` first. If the site was already computed in the session (L0 hit), the hcurves dict is forwarded directly into `compute_cms()`, which skips the PSHA step and runs only disaggregation + GMPE evaluation (~5 s vs ~15 s).

**Serial OQ execution** — `OQ_DISTRIBUTE=no` is set before any OQ import. Multiprocessing overhead (forking + pickling site/source contexts) dominates runtime for single-site jobs (~30 sources). Serial mode is faster for the job sizes issued by this server.

***

## Validation

The `Validation/` directory groups the verification scripts and pinned outputs that back the associated paper:

- **`val_risk.py`** — offline unit tests (V1–V9) covering CSV parsing, cost identities, occupant formulas, AAL integration accuracy, return-period loss physics, and output schema completeness. Live integration tests (L1–L7) compare multi-city AAL-R rank ordering against the ESRM20 reference CSV and are enabled with `--live`.
- **`val_source.py`** — validates NRML source parsing and logic-tree branch loading.
- **`val_cms.py`** — validates Conditional Mean Spectrum physics (Baker–Jayaram correlation, disaggregation consistency).
- **`val_exposure.py`** — validates ESRM20 exposure CSV parsing, occupant formulas, and cost identities.
- **`val_vulnerability.py`**, **`val_damage_random.py`**, **`val_repl_random.py`** — fragility/vulnerability round-trip checks.
- **`psa_validation.py`** — compares the server hazard output against the SHARE pan-European reference at 73 European cities at the 475-year and 2,475-year return periods; pinned outputs are in `psa_share_475_2475.json` and `psa_val_fast_nasm3_nfsm2_gmpe1.json/.txt`.
- **`val_eshm20_extras.py`** — runs the end-to-end paper panel at three demonstration cities and at ten European capitals, plus conditional-spectrum record selection at the same panel. Pinned outputs are in `eshm20_10cities_extras_paper.csv` and `eshm20_10cities_extras_paper.json`.
- **`val_record_selection_baker.py`** — Baker–Lee (2018) record-selection algorithm validation against the published test cases.
- **`test_minimal_psha.py`**, **`test_end_to_end.py`**, **`test_mcp_rpc.py`** — smoke tests for the PSHA path, the full domain layer, and the MCP JSON-RPC layer respectively.
- **`PSA_From_API.py`** — compares server output against the SHARE/EFEHR hazard API for cross-validation of spectral accelerations.

```bash
python Validation/val_risk.py             # offline unit tests
python Validation/val_risk.py --live      # + live network tests (requires GitLab access)
python Validation/psa_validation.py       # regenerate the 73-city SHARE comparison
python Validation/val_eshm20_extras.py    # regenerate the 10-capital paper panel
```

### Agentic tool selection and the skill description (`Validation/agent_eval/`)

A separate evaluation isolates the agent's tool selection step — which endpoint it calls, and whether it should call one at all — from the numerical correctness checked above. A balanced set of 104 plain language prompts (`agent_eval_prompts_100.jsonl`; seven per capability, including deliberately out of scope and underspecified requests) is given to a model with the twenty four tool schemas attached, and the chosen tool and its arguments are scored against gold labels without executing any computation.

Each model is run with and without the shipped skill description (`ESHM20-ESRM20-skill.md`) as the system prompt: OpenAI gpt-4o-mini, Claude Haiku 4.5, Claude Sonnet 4.6, and the locally served Qwen2.5-7B and Qwen2.5-3B. The skill removes calls to tools for requests the server cannot answer and for underspecified prompts — on Qwen2.5-7B it raises routing accuracy from 87% to 93%, and on Claude Sonnet 4.6 it reaches 96% with no out of scope or vague tool calls. Per model traces and summaries are pinned as `tool_sel_results_*.jsonl` and `_summary.json`.

- **`run_tool_selection_eval.py`** — scores tool selection through an OpenAI compatible endpoint (GitHub Models, Ollama).
- **`run_haiku_eval.py`**, **`run_batch_eval.py`** — native Anthropic SDK runners with prompt caching (real time and Batch API).
- **`report_tool_selection.py`** — cross model comparison from the pinned traces.

```bash
python Validation/agent_eval/report_tool_selection.py   # cross model comparison
```

***

## Repository Structure

```
server.py              MCP JSON-RPC 2.0 server and 25-tool registry
tools.py               All 25 MCP tool implementations + stateful helpers
domain_layer.py        Engineering workflow layer (surface_spectrum, estimate_loss, …)
hazard_kernel.py       Engine abstraction + 4-tier cache routing (L0/L1/L2/L3)
hazard_cache.py        L1+L2 HazardCache with bilinear spatial interpolation
psha_engine.py         Classical PSHA engine (run_fast / compute_cms)
source_loader.py       ESHM20 source branch loading and LT weight resolution
nrml_parser.py         NRML 0.4/0.5 XML parser → OpenQuake source objects
site_model.py          ESHM20 site model parameter lookup (CSV + XML formats)
vulnerability.py       ESRM20 fragility/vulnerability + AAL integration
exposure.py            ESRM20 exposure model spatial queries
geocoder.py            European city → lat/lon (built-in DB + Nominatim fallback)
gitlab_cache.py        GitLab API download + local file cache
session_store.py       L0 in-process TTL+LRU SessionStore
session_prefs.py       Session-scoped output preferences (palette, save-to-disk, …)
config.py              Region routing, IM levels, GMPE fallback LTs, constants
esm_client.py          Engineering Strong-Motion (ESM) database client
record_selection.py    Conditional-spectrum record selection (Baker–Lee 2018)
user_gmpe.py           Custom user-supplied GMM hook (per TRT)
plotting.py            Matplotlib renderers with colour-blind-safe palettes
report.py              Self-contained HTML report builder
clear_cache.py         Utility: wipe ~/.eshm20_cache on disk

streamlit_app.py       Web front-end (Workspace / Chat / Results / Report pages)
run_streamlit.bat      Windows one-click Streamlit launcher
STREAMLIT_README.md    Web front-end walkthrough
CUSTOM_GMM_GUIDE.pdf   Custom-GMM contract, examples, ML integration recipes
ESHM20-ESRM20-skill.md Skill description for the 24 tools

Validation/            Verification scripts and pinned outputs for the paper
Figures/               Paper figures + generator scripts
PSA_From_API.py        Reference spectra from SHARE API (comparison utility)
USGS_Vs30.py           Standalone USGS Vs30 fetcher
```

***

## GitLab Data Sources

| Project ID | Namespace | Content |
|-----------|-----------|---------|
| 197 | `efehr/eshm20` | ESHM20 source XMLs, site models, GMPE logic trees |
| 188 | `efehr/esrm20_vulnerability` | Fragility XLSX, vulnerability XLSX |
| 186 | `efehr/esrm20_exposure` | Exposure CSVs per country (Res/Com/Ind) |
| 269 | ESRM20 risk | `European_Risk_Country.csv`, `European_Risk_Admin1.csv` |
| 192 | `efehr/esrm20` | NRML vulnerability XML, exposure-vulnerability mapping CSV |

All files are cached locally at `~/.eshm20_cache` after first download.

***

## References

1. Vemula S, Gatti F, Jehel P, Cotton F (2026). *Agentic Probabilistic Seismic Hazard and Risk Analysis.* Manuscript under review.
2. Danciu L et al. (2021). *The 2020 European Seismic Hazard Model.* EFEHR Technical Report 001. https://doi.org/10.12686/a15
3. Crowley H et al. (2021). *European Seismic Risk Model (ESRM20).* EFEHR Technical Report 002. DOI: 10.7414/EUC-EFEHR-TR002-ESRM20
4. Kotha SR et al. (2020). A regionally-adaptable ground-motion model for shallow crustal earthquakes in Europe. *Bull. Earthquake Eng.*
5. Kotha SR et al. (2022). A new approach to site amplification modelling for KothaEtAl2020. *Bull. Earthquake Eng.*
6. Baker JW (2011). Conditional Mean Spectrum: Tool for ground-motion selection. *J. Struct. Eng.* 137(3).
7. Baker JW & Jayaram N (2008). Correlation of spectral acceleration values from NGA ground motion models. *Earthquake Spectra* 24(1).
8. Baker JW & Lee C (2018). An improved algorithm for selecting ground motions to match a conditional spectrum. *J. Earthquake Eng.* 22(4).
9. Jayaram N, Lin T, Baker JW (2011). A computationally efficient ground-motion selection algorithm for matching a target response spectrum mean and variance. *Earthquake Spectra* 27(3).
10. Mascandola C et al. (2026). *The Engineering Strong-Motion database (ESM) v3.* In press. https://doi.org/10.13127/esm.3
11. Heath DC et al. (2020). A global hybrid Vs30 map with a topographic slope–based default and regional updates. *Bull. Seismol. Soc. Am.*
12. Pagani M et al. (2014). OpenQuake Engine: An open hazard (and risk) software for the Global Earthquake Model. *Seismol. Res. Lett.* 85(3), 692–702.
13. Anthropic (2024). *Introducing the Model Context Protocol.* https://www.anthropic.com/news/model-context-protocol
