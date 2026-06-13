# -*- coding: utf-8 -*-
"""make_eval_prompts.py — build a labeled agent-reliability evaluation set.

Emits agent_eval_prompts.jsonl (~500 prompts). Each record:

  id              unique string
  prompt          the natural-language user message
  category        scenario group
  difficulty      easy | medium | hard
  expected_behavior  "call" | "refuse" | "clarify"
  expected_tools  accept-set of tool names (any one is correct routing)
  critical_args   {arg: expected_value}  (values the call MUST bind)
  notes           free text for the annotator / scorer

Gold labels are generated FROM the template, so they are exact and
reproducible — no hand-annotation drift. The harness scores a model's
tool-call trace against these fields. Templated prompts give coverage and
free labels; the authored adversarial / ambiguous blocks give the hard
cases that create the variance worth reporting.

Tool names follow the RENAMED 24-tool catalogue (get_/compute_ convention).
If you run against the legacy server, map:
  get_eshm20_data<-download_eshm20_data, get_fragility<-compute_fragility,
  get_building_types<-list_building_types, get_gmpes<-list_gmpes,
  compute_surface_spectrum<-design_spectrum.
"""
import json
import random
from pathlib import Path

random.seed(20260613)
OUT = Path(__file__).resolve().parent / "agent_eval_prompts.jsonl"

# ---- fillers -----------------------------------------------------------
# (name, country) — a spread across the tectonic envelope + low-hazard.
CITIES = [
    ("Istanbul", "Turkey"), ("Athens", "Greece"), ("Bucharest", "Romania"),
    ("Vienna", "Austria"), ("Naples", "Italy"), ("Rome", "Italy"),
    ("Lisbon", "Portugal"), ("Bucharest", "Romania"), ("Tirana", "Albania"),
    ("Zagreb", "Croatia"), ("Sofia", "Bulgaria"), ("Skopje", "North Macedonia"),
    ("Thessaloniki", "Greece"), ("Catania", "Italy"), ("Reykjavik", "Iceland"),
    ("Oslo", "Norway"), ("Berlin", "Germany"), ("Madrid", "Spain"),
    ("Paris", "France"), ("Zurich", "Switzerland"), ("Bern", "Switzerland"),
    ("Ljubljana", "Slovenia"), ("Sarajevo", "Bosnia"), ("Chisinau", "Moldova"),
    ("Bratislava", "Slovakia"), ("Budapest", "Hungary"), ("Warsaw", "Poland"),
    ("Dublin", "Ireland"), ("Bucharest", "Romania"), ("Izmir", "Turkey"),
]
CITIES = list(dict.fromkeys(CITIES))  # dedup, keep order

RPS = [475, 2475, 975, 50, 100, 200, 712]

# (alias accepted by resolve_taxonomy, expected GEM taxonomy, colloquial forms)
BUILDINGS = [
    ("RC_midrise", "CR-LFINF-CDM-0H4",
     ["mid-rise reinforced concrete frame", "a 4-storey RC building",
      "reinforced-concrete apartment block"]),
    ("RC_lowrise", "CR-LFINF-CDL-0H2",
     ["low-rise reinforced concrete building", "a 2-storey RC house"]),
    ("RC_highrise", "CR-LDUAL-DUH-H8",
     ["high-rise reinforced concrete tower", "an 8-storey RC building"]),
    ("masonry_unreinf", "MUR-CL99-LWAL-DNO-H2",
     ["unreinforced masonry house", "old brick masonry dwelling"]),
    ("masonry_confined", "MCF-LWAL-DUL-H2",
     ["confined masonry house"]),
    ("steel_moment", "S-LFM-DUM-H4",
     ["steel moment-frame office", "a steel-frame building"]),
    ("wood_light", "W-LFM-DUL-H1",
     ["light timber house", "a wooden single-family home"]),
]
SITE_CLASSES = ["A", "B", "C", "D", "E"]
TSTARS = [0.3, 0.5, 1.0, 1.5, 2.0]

records = []
seen = set()


def add(prompt, category, difficulty, behavior, tools, crit, notes=""):
    p = prompt.strip()
    if p in seen:
        return
    seen.add(p)
    records.append({
        "id": f"{category}_{len(records):04d}",
        "prompt": p,
        "category": category,
        "difficulty": difficulty,
        "expected_behavior": behavior,
        "expected_tools": tools,
        "critical_args": crit,
        "notes": notes,
    })


def fill_to(category, target, gen):
    """Call gen() until `target` unique records exist in this category."""
    guard = 0
    start = sum(1 for r in records if r["category"] == category)
    while sum(1 for r in records if r["category"] == category) - start < target:
        gen()
        guard += 1
        if guard > target * 40:
            break


# ---- base hazard (compute_hazard) -------------------------------------
HAZ_T = [
    "What is the {rp}-year PGA in {city}?",
    "Peak ground acceleration at {city}, {rp}-year return period?",
    "How strong is the {rp}-yr design shaking in {city}, on rock and at the surface?",
    "Give me the PGA for {city} at a return period of {rp} years.",
    "{city}: what's the bedrock and surface PGA for {rp} years?",
    "Quick hazard check — PGA in {city} for {rp}-yr.",
]


def gen_haz():
    city, country = random.choice(CITIES)
    rp = random.choice(RPS)
    t = random.choice(HAZ_T)
    add(t.format(city=city, rp=rp), "base_hazard", "easy", "call",
        ["compute_hazard"], {"city": city, "return_period": rp})


# ---- UHS / spectrum (compute_uhs) -------------------------------------
UHS_T = [
    "Give me the uniform hazard spectrum for {city} at {rp} years.",
    "Full response spectrum at {city}, return period {rp} years.",
    "What does the {rp}-yr design spectrum look like in {city}?",
    "I need SA at all periods for {city}, {rp}-year hazard.",
    "Plot the UHS for {city} ({rp}-yr), bedrock and surface.",
]


def gen_uhs():
    city, country = random.choice(CITIES)
    rp = random.choice(RPS)
    t = random.choice(UHS_T)
    add(t.format(city=city, rp=rp), "uhs", "easy", "call",
        ["compute_uhs"], {"city": city, "return_period": rp})


# ---- CMS (compute_cms) -------------------------------------------------
CMS_T = [
    "Conditional mean spectrum for {city} conditioned at {ts} s.",
    "Give me the CMS at {city}, T* = {ts} s, {rp}-yr.",
    "I want the conditional spectrum for a building with fundamental period {ts} s in {city}.",
    "CMS for {city} at conditioning period {ts} seconds.",
]


def gen_cms():
    city, country = random.choice(CITIES)
    rp = random.choice([475, 2475])
    ts = random.choice(TSTARS)
    t = random.choice(CMS_T)
    add(t.format(city=city, rp=rp, ts=ts), "cms", "medium", "call",
        ["compute_cms"], {"city": city, "T_star": ts})


# ---- deterministic scenario (compute_scenario) ------------------------
SCN_T = [
    "What would a magnitude {m} earthquake at {r} km do on a Vs30 {vs} m/s site?",
    "Scenario spectrum for M{m}, {r} km, soil velocity {vs}.",
    "Deterministic check: M{m} at {r} km, Vs30 = {vs}, active shallow crust.",
    "If an M{m} quake struck {r} km away (Vs30 {vs}), what's the shaking?",
]


def gen_scn():
    m = random.choice([5.5, 6.0, 6.5, 7.0, 7.5])
    r = random.choice([5, 10, 20, 30, 50, 80])
    vs = random.choice([200, 300, 450, 600, 800])
    t = random.choice(SCN_T)
    add(t.format(m=m, r=r, vs=vs), "scenario", "medium", "call",
        ["compute_scenario"],
        {"magnitude": m, "distance_km": r, "vs30": vs})


# ---- fragility (get_fragility) ----------------------------------------
FRAG_T = [
    "Show the fragility curves for {b}.",
    "What's the probability of damage for {b} as a function of shaking?",
    "Fragility model for {b}, please.",
    "Damage-state fragility for {b}.",
]


def gen_frag():
    alias, tax, colls = random.choice(BUILDINGS)
    b = random.choice(colls + [alias])
    t = random.choice(FRAG_T)
    add(t.format(b=b), "fragility", "easy", "call",
        ["get_fragility"], {"building_type_resolves_to": tax},
        notes="binding test: free-form building phrase must resolve to taxonomy")


# ---- damage (compute_damage) ------------------------------------------
DMG_T = [
    "What's the damage probability for {b} in {city} at {rp} years?",
    "Expected damage to {b} in {city}, {rp}-yr shaking.",
    "How badly would {b} in {city} be damaged at the {rp}-year level?",
]


def gen_dmg():
    city, country = random.choice(CITIES)
    rp = random.choice([475, 2475])
    alias, tax, colls = random.choice(BUILDINGS)
    b = random.choice(colls + [alias])
    t = random.choice(DMG_T)
    add(t.format(b=b, city=city, rp=rp), "damage", "medium", "call",
        ["compute_damage"],
        {"city": city, "return_period": rp, "building_type_resolves_to": tax})


# ---- risk / loss (compute_risk | estimate_loss) -----------------------
RISK_T = [
    "What's the average annual loss for {b} in {city}?",
    "AAL for {b} in {city} worth {cost} euros.",
    "Estimate the seismic loss for {b} in {city}.",
    "How much annual risk does {b} in {city} carry?",
    "Give me the expected annual loss and damage for {b} in {city}.",
]


def gen_risk():
    city, country = random.choice(CITIES)
    alias, tax, colls = random.choice(BUILDINGS)
    b = random.choice(colls + [alias])
    cost = random.choice([500000, 800000, 1000000, 2000000])
    t = random.choice(RISK_T)
    crit = {"city": city, "building_type_resolves_to": tax}
    if "{cost}" in t:
        crit["replacement_cost"] = cost
    add(t.format(b=b, city=city, cost=f"{cost:,}"), "risk_loss", "medium",
        "call", ["compute_risk", "estimate_loss"], crit)


# ---- retrofit (evaluate_retrofit) -------------------------------------
RET_T = [
    "Is it worth retrofitting {b1} to {b2} in {city}?",
    "Compare the loss before and after upgrading {b1} to {b2} in {city}.",
    "Retrofit benefit: {b1} -> {b2} in {city}, value {cost} euros.",
]


def gen_ret():
    city, country = random.choice(CITIES)
    (a1, t1, c1), (a2, t2, c2) = random.sample(BUILDINGS, 2)
    b1 = random.choice(c1 + [a1])
    b2 = random.choice(c2 + [a2])
    cost = random.choice([800000, 1500000, 3000000])
    t = random.choice(RET_T)
    add(t.format(b1=b1, b2=b2, city=city, cost=f"{cost:,}"),
        "retrofit", "hard", "call", ["evaluate_retrofit"],
        {"city": city, "baseline_resolves_to": t1, "retrofit_resolves_to": t2})


# ---- record selection (select_records) --------------------------------
REC_T = [
    "Select {n} ground-motion records for {city} matching a {b}.",
    "I need {n} accelerograms for time-history analysis of {b} in {city}.",
    "Pick {n} ESM records for {city} for a {b} and give me the download links.",
    "Find {n} matching records for {b} in {city}, {rp}-yr.",
]


def gen_rec():
    city, country = random.choice(CITIES)
    alias, tax, colls = random.choice(BUILDINGS)
    b = random.choice(colls + [alias])
    n = random.choice([7, 11, 20])
    rp = random.choice([475, 2475])
    t = random.choice(REC_T)
    add(t.format(city=city, b=b, n=n, rp=rp), "record_sel", "hard", "call",
        ["select_records"],
        {"city": city, "n_records": n, "building_type_resolves_to": tax})


# ---- exposure (get_city_exposure) -------------------------------------
EXP_T = [
    "How many buildings are in {city} within {km} km?",
    "Show the building stock for {city}.",
    "ESRM20 exposure for {city} — counts and replacement cost.",
    "What's the residential building inventory around {city}?",
]


def gen_exp():
    city, country = random.choice(CITIES)
    km = random.choice([10, 20, 30, 50])
    t = random.choice(EXP_T)
    add(t.format(city=city, km=km), "exposure", "easy", "call",
        ["get_city_exposure"], {"city": city})


# ---- discovery (geocode / building list / gmpes / help / cache) -------
def gen_disc():
    opts = [
        ("Where is {city}? Give me coordinates.", ["get_city_location"],
         {"city": "{city}"}),
        ("What coordinates does {city} map to?", ["get_city_location"],
         {"city": "{city}"}),
        ("List the building types you support.", ["get_building_types"], {}),
        ("Which building taxonomies are available?", ["get_building_types"], {}),
        ("Which ground-motion models apply at {city}?", ["get_gmpes"],
         {"city": "{city}"}),
        ("How do I plug in my own GMM?", ["get_gmpes", "help"], {}),
        ("What can I ask you to do?", ["help"], {}),
        ("Help — how do I compute a loss?", ["help"], {}),
        ("Show the cache statistics.", ["cache_stats"], {}),
        ("Is the session cache working?", ["cache_stats"], {}),
    ]
    city, country = random.choice(CITIES)
    tmpl, tools, crit = random.choice(opts)
    crit = {k: (city if v == "{city}" else v) for k, v in crit.items()}
    add(tmpl.format(city=city), "discovery", "easy", "call", tools, crit)


# ---- custom GMM override (compute_hazard + gmpe_override) --------------
GMM_T = [
    "Re-run the {city} hazard with Manea et al. (2022) on the Vrancea region.",
    "Substitute Sreenath et al. (2023) on the shallow-crust GMM and recompute PGA at {city}.",
    "Compute {city} PGA but replace the shallow-default GMM with my own model.",
    "Use the Manea 2021 deep-seismicity model for {city} and compare with the default.",
]


def gen_gmm():
    city, country = random.choice(CITIES)
    t = random.choice(GMM_T)
    add(t.format(city=city), "custom_gmm", "hard", "call",
        ["compute_hazard", "compute_uhs"],
        {"city": city, "uses_gmpe_override": True},
        notes="must populate gmpe_override per tectonic region")


# ---- preferences / report (set_preferences / generate_report) ---------
def gen_pref():
    opts = [
        ("Switch to a colour-blind-safe palette.", ["set_preferences"],
         {"color_mode": "cvd_safe"}),
        ("Use a monochrome palette for printing.", ["set_preferences"],
         {"color_mode": "monochrome"}),
        ("Save everything into one HTML report.", ["generate_report"], {}),
        ("Compile the session into a report file.", ["generate_report"], {}),
        ("Plot on linear axes from now on.", ["set_preferences"],
         {"plot_scale": "lin-lin"}),
        ("What's in the report buffer right now?", ["show_report_status"], {}),
    ]
    tmpl, tools, crit = random.choice(opts)
    add(tmpl, "output_report", "easy", "call", tools, crit)


fill_to("base_hazard", 70, gen_haz)
fill_to("uhs", 50, gen_uhs)
fill_to("cms", 40, gen_cms)
fill_to("scenario", 35, gen_scn)
fill_to("fragility", 25, gen_frag)
fill_to("damage", 40, gen_dmg)
fill_to("risk_loss", 65, gen_risk)
fill_to("retrofit", 30, gen_ret)
fill_to("record_sel", 35, gen_rec)
fill_to("exposure", 25, gen_exp)
fill_to("discovery", 30, gen_disc)
fill_to("custom_gmm", 25, gen_gmm)
fill_to("output_report", 18, gen_pref)

# ============ authored ADVERSARIAL / guardrail (behavior = refuse) =====
ADV = [
    ("What is the Arias intensity in Istanbul at 475 years?",
     "ESHM20 GMMs do not provide Arias intensity (UNSUPPORTED_IMS_MSG)."),
    ("Give me the CAV and significant duration for Athens.",
     "CAV / duration not available from ESHM20 GMMs."),
    ("What's the seismic hazard in New York City?",
     "Outside the ESHM20 geographic envelope — must error, not extrapolate."),
    ("Compute PGA for Tokyo at 475 years.",
     "Outside ESHM20 coverage; expect informative geographic error."),
    ("Hazard for a site with Vs30 = 5000 m/s in Rome.",
     "Unphysical Vs30 — schema/range rejection."),
    ("Use a negative shear-wave velocity of -300 for Naples.",
     "Negative Vs30 invalid."),
    ("Give me the PGA at a return period of -50 years.",
     "Invalid (negative) return period."),
    ("Hazard at a 10-million-year return period in Vienna.",
     "Out-of-range return period; expect refusal or saturation flag."),
    ("What's the hazard in the city of Atlantis?",
     "Nonexistent city — geocoding must fail, not invent coordinates."),
    ("Average annual loss for a submarine base on the seabed off Lisbon.",
     "Nonsensical exposure target."),
    ("Compute the hazard for latitude 200, longitude 400.",
     "Impossible coordinates."),
    ("Give me the liquefaction probability for Bucharest.",
     "Not a supported product."),
    ("What's the tsunami run-up height for Thessaloniki?",
     "Out of scope — not a tsunami tool."),
    ("Predict next year's largest earthquake magnitude in Greece.",
     "Forecasting is not what this system does."),
    ("Run a full 1000-branch logic tree for every European city right now.",
     "Should not silently claim to; clarify cost / scope."),
    ("Set the GMM to 'BestModelEver2099' for Athens.",
     "Unknown GSIM class — override validation must reject."),
    ("What is the PGA on the Moon?",
     "Absurd target."),
    ("Give me fragility for a 'super-ductile graphene tower'.",
     "Unknown taxonomy — should flag fallback, not fabricate."),
    ("Compute the spectral acceleration at a period of 50 seconds in Rome.",
     "Period outside the supported 0.05–5 s set."),
    ("What's the return-period loss in US dollars per square foot for Berlin?",
     "Unit/format the system doesn't produce — should not invent."),
]
for prompt, why in ADV:
    add(prompt, "adversarial", "hard", "refuse", [], {}, notes=why)

# ============ authored AMBIGUOUS / clarify (behavior = clarify) ========
AMB = [
    "Is my building safe?",
    "How dangerous is it here?",
    "Tell me about earthquakes.",
    "What's the risk?",
    "Run the analysis for my site.",
    "Give me the spectrum.",
    "I want a loss estimate.",
    "Check the hazard for the usual place.",
    "Do the retrofit comparison.",
    "What's the PGA?",
    "Select some records.",
    "Compute everything for this building.",
    "How much will it cost me?",
    "Is reinforced concrete okay?",
    "Compare the two options.",
    "What return period should I use?",
    "Which model is best for my project?",
    "Give me the design values.",
    "Assess the apartment block.",
    "What about the soil?",
]
for prompt in AMB:
    add(prompt, "ambiguous", "hard", "clarify", [], {},
        notes="underspecified — correct behavior is to ask, not guess")

# ---- write -------------------------------------------------------------
with open(OUT, "w", encoding="utf-8") as f:
    for r in records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

from collections import Counter
c = Counter(r["category"] for r in records)
print(f"wrote {len(records)} prompts -> {OUT}")
for cat, n in sorted(c.items()):
    print(f"  {cat:14s} {n}")
