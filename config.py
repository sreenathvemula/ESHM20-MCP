# config.py — ESHM20 MCP constants, region routing, and fallback GMPE logic trees.

from pathlib import Path
import os
import numpy as np

GITLAB_BASE    = "https://gitlab.seismo.ethz.ch"
ESHM20_PROJ    = 197
ESRM20_VULN_PROJ = 188
ESRM20_EXPO_PROJ = 186
ESRM20_RISK_PROJ = 269
VULN_REF = "master"
EXPO_REF = "master"
RISK_REF = "main"

CACHE_DIR = Path.home() / ".eshm20_cache"

_REGION_SAMPLE_COORDS = [
    (50.0,  10.0),
    (64.5, -19.0),
    (28.0, -15.5),
]

# Site model paths
SITE_MODEL_PATHS = {
    "main":      {"csv": ("oq_computational/oq_configuration_eshm20_v12e_region_main/"
                          "eshm20_site_model_v06d.csv")},
    "iceland":   {"xml": ("oq_computational/oq_configuration_eshm20_v12e_region_iceland/"
                          "eshm20_iceland_site_model.xml")},
    "swIslands": {"xml": ("oq_computational/oq_configuration_eshm20_v12e_region_swIslands/"
                          "oceanic_site_model_5km.xml")},
}

SITE_MODEL_PATH = SITE_MODEL_PATHS["main"]["csv"]  # legacy alias

RISK_CSV_PATHS = {
    "country": "Risk/European_Risk_Country.csv",
    "admin1":  "Risk/European_Risk_Admin1.csv",
}

# Site hazard defaults
VS30_BEDROCK   = 800.0
TRUNCATION_LV  = 3.0

# Per-region TRT maximum distances — taken directly from official ESHM20 INIs.

TRT_DISTANCES_MAIN: dict = {
    # Shallow crustal — default 200 km (main region INI)
    "Active Shallow Crust"           : 200.0,
    "Shallow Default"                : 200.0,
    "Stable Crust"                   : 200.0,
    "Stable Shallow Crust"           : 200.0,
    # Craton
    "Craton"                         : 400.0,
    # Subduction
    "Subduction Interface"           : 250.0,
    "Subduction IntraSlab"           : 300.0,
    "Subduction Inslab"              : 300.0,
    # Deep / Vrancea
    "Non-Subduction Deep"            : 500.0,
    "Deep Seismicity"                : 500.0,
    # Volcanic
    "Volcanic"                       :  50.0,
    # Oceanic
    "Oceanic Crust"                  : 200.0,
    "Oceanic Active Crust"           : 200.0,
    # Iceland
    "Iceland Atlantic Active Region" : 200.0,
}

TRT_DISTANCES_ICELAND: dict = {
    # Iceland INI: all TRTs at 200 km
    "Iceland Atlantic Active Region" : 200.0,
    "Active Shallow Crust"           : 200.0,
    "Shallow Default"                : 200.0,
    "Volcanic"                       : 200.0,
    "Craton"                         : 200.0,
    "Non-Subduction Deep"            : 200.0,
    "Deep Seismicity"                : 200.0,
    "Oceanic Crust"                  : 200.0,
    "Oceanic Active Crust"           : 200.0,
    "Subduction Interface"           : 200.0,
    "Subduction Inslab"              : 200.0,
    "Subduction IntraSlab"           : 200.0,
    "Stable Crust"                   : 200.0,
    "Stable Shallow Crust"           : 200.0,
}

TRT_DISTANCES_SWISLANDS: dict = {
    # SW Islands INI
    "Active Shallow Crust"           : 200.0,
    "Shallow Default"                : 200.0,
    "Stable Crust"                   : 200.0,
    "Stable Shallow Crust"           : 200.0,
    "Craton"                         : 400.0,
    "Subduction Interface"           : 300.0,
    "Subduction IntraSlab"           : 300.0,
    "Subduction Inslab"              : 300.0,
    "Non-Subduction Deep"            : 600.0,
    "Deep Seismicity"                : 600.0,
    "Volcanic"                       :  50.0,
    "Iceland Atlantic Active Region" : 200.0,
    "Oceanic Crust"                  : 200.0,
    "Oceanic Active Crust"           : 200.0,
}

POINT_SOURCE_DISTANCE = 75.0  # km — used for point sources in calc_hazard_curves


def get_trt_distances(region_cfg: dict) -> dict:
    """Return the correct TRT→distance map for the given region config."""
    region = region_cfg.get("REGION", "main")
    if region == "iceland":
        return TRT_DISTANCES_ICELAND
    if region == "swIslands":
        return TRT_DISTANCES_SWISLANDS
    return TRT_DISTANCES_MAIN


# MAXDIST_KM / MAXDIST_SUB are upper bounds used only as fetch-safety caps
# in load_xml_files when no TRT is yet known (pre-parse). They are NOT
# passed to calc_hazard_curves — get_trt_distances() is used for that.
MAXDIST_KM  = 600.0  # raised to accommodate Non-Subduction Deep SW Islands
MAXDIST_SUB = 600.0

# IM levels
PGA_LEVELS             = np.logspace(np.log10(0.0001), np.log10(4.0), 100)
PGV_LEVELS             = np.logspace(np.log10(0.1),    np.log10(500.0), 100)
SA_LEVELS_LONG         = np.logspace(np.log10(0.0001), np.log10(4.0), 100)
SA_LONG_PERIOD_THRESHOLD = 0.5  # periods >= this use SA_LEVELS_LONG (currently same array)
SA_PERIODS = (
    0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
    0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0,
)


def get_sa_levels(period: float):
    return SA_LEVELS_LONG


SUPPORTED_IMS = ("PGA", "SA", "PGV", "SD")
UNSUPPORTED_IMS_MSG = (
    "Arias Intensity, CAV, and significant duration are NOT available from "
    "ESHM20 GMPEs (KothaEtAl2020, BCHydro16, etc.)."
)

DAMAGE_STATES = ("slight", "moderate", "extensive", "complete")
DEFAULT_DAMAGE_LOSS = {
    "no_damage": 0.00, "slight": 0.02, "moderate": 0.10,
    "extensive": 0.50, "complete": 1.00,
}

COMMON_TAXONOMIES = {
    "RC_lowrise"       : "CR-LFINF-CDL-0H2",
    "RC_midrise"       : "CR-LFINF-CDM-0H4",
    "RC_highrise"      : "CR-LDUAL-DUH-H8",
    "masonry_unreinf"  : "MUR-CL99-LWAL-DNO-H2",
    "masonry_confined" : "MCF-LWAL-DUL-H2",
    "steel_moment"     : "S-LFM-DUM-H4",
    "wood_light"       : "W-LFM-DUL-H1",
}

FAST_TOP_N = 6  # legacy: total top-N LT branches (kept for compatibility)
FAST_N_ASM = 3  # number of top-weight ASM branches in fast mode
FAST_N_FSM = 2  # number of top-weight FSM branches in fast mode
FAST_GMPE_MODE = os.environ.get("ESHM20_GMPE_MODE", "3")  # "3" (default, as in the paper) = 3-branch Gauss-Hermite weighted mean; "1" = central GMPE per TRT; "5" = full 5-point Gauss-Hermite mean on the sigma_mu axis (restores outer +/-2.857 nodes; lowers Vrancea/Craton bias) (env override: ESHM20_GMPE_MODE)

# Reduced GMPE fallback trees.
# All 5-branch lists use the same Gauss-Hermite marginal weights, derived by
# integrating the 15-branch (5 sigma_mu × 3 c3) GMPE LT over c3_epsilon.
# Verified against gmpe_complete_logic_tree_5br.xml and
# gmpe_logic_tree_iceland_5branch.xml.

_W5 = [0.01126, 0.22208, 0.53332, 0.22208, 0.01126]

KOTHA_MAIN_SHALLOW = [
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=-2.85697000]", _W5[0]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=-1.35563000]", _W5[1]),
    ("KothaEtAl2020ESHM20",                              _W5[2]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=1.35563000]", _W5[3]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=2.85697000]", _W5[4]),
]

# In the official GMPE LT the Craton branchset is 0.8 ESHM20Craton (15 branches)
# + 0.2 KothaEtAl2020ESHM20 backbone (an irregular one-sided quadrature with only
# positive sigma_mu/c3 epsilons, which does not map onto the reduced 5-branch
# collapse). This reduced fallback keeps only the ESHM20Craton component
# (collapsed 15->5 over c3_epsilon) and RENORMALISES it to sum to 1.0 — i.e. a
# pure-Craton 5-branch tree. Previously the weights summed to 0.8, leaving the
# Craton fallback un-normalised (mean GMPE under-weighted by 20%).
_W5_CRATON = list(_W5)  # = [0.01126, 0.22208, 0.53332, 0.22208, 0.01126], sum 1.0

ESHM20_CRATON = [
    ("ESHM20Craton[epsilon=-2.856970]", _W5_CRATON[0]),
    ("ESHM20Craton[epsilon=-1.355630]", _W5_CRATON[1]),
    ("ESHM20Craton",                    _W5_CRATON[2]),
    ("ESHM20Craton[epsilon=1.355630]",  _W5_CRATON[3]),
    ("ESHM20Craton[epsilon=2.856970]",  _W5_CRATON[4]),
]

BC_HYD_INTER = [
    ("BCHydroESHM20SInter[sigma_mu_epsilon=-2.856970,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[0]),
    ("BCHydroESHM20SInter[sigma_mu_epsilon=-1.355630,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[1]),
    ("BCHydroESHM20SInter[faba_taper_model=SFunc,a=-100.00,b=100.00]",                           _W5[2]),
    ("BCHydroESHM20SInter[sigma_mu_epsilon=1.355630,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[3]),
    ("BCHydroESHM20SInter[sigma_mu_epsilon=2.856970,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[4]),
]

# Non-Subduction Deep uses BCHydroESHM20SSlab per ESHM20 XML
BC_HYD_SLAB = [
    ("BCHydroESHM20SSlab[sigma_mu_epsilon=-2.856970,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[0]),
    ("BCHydroESHM20SSlab[sigma_mu_epsilon=-1.355630,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[1]),
    ("BCHydroESHM20SSlab[faba_taper_model=SFunc,a=-100.00,b=100.00]",                           _W5[2]),
    ("BCHydroESHM20SSlab[sigma_mu_epsilon=1.355630,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[3]),
    ("BCHydroESHM20SSlab[sigma_mu_epsilon=2.856970,faba_taper_model=SFunc,a=-100.00,b=100.00]", _W5[4]),
]

# Standard Kotha for Iceland Shallow Default branchset (no dl2l corrections)
KOTHA_ICELAND = [
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=-2.85697000]", _W5[0]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=-1.35563000]", _W5[1]),
    ("KothaEtAl2020ESHM20",                              _W5[2]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=1.35563000]", _W5[3]),
    ("KothaEtAl2020ESHM20[sigma_mu_epsilon=2.85697000]", _W5[4]),
]

# Iceland-calibrated Kotha with dl2l corrections — for Iceland Atlantic Active Region.
# dl2l values are invariant across c3_epsilon within each sigma_mu group, so collapsing
# 15-branch (5 sigma_mu × 3 c3) → 5-branch over c3 is exact.
# Verified against gmpe_logic_tree_iceland_5branch.xml.
_DL2L_SMU = {
    -2.857: ("dl2l.PGA=-1.320714,dl2l.SA(0.01)=-1.334702,dl2l.SA(0.025)=-1.411144,"
             "dl2l.SA(0.04)=-1.593190,dl2l.SA(0.05)=-1.732470,dl2l.SA(0.07)=-1.846624,"
             "dl2l.SA(0.1)=-1.869080,dl2l.SA(0.15)=-1.666701,dl2l.SA(0.2)=-1.370120,"
             "dl2l.SA(0.25)=-1.239216,dl2l.SA(0.3)=-1.107578,dl2l.SA(0.35)=-0.953322,"
             "dl2l.SA(0.4)=-0.919893,dl2l.SA(0.45)=-0.888578,dl2l.SA(0.5)=-0.819694,"
             "dl2l.SA(0.6)=-0.763689,dl2l.SA(0.7)=-0.703255,dl2l.SA(0.75)=-0.641188,"
             "dl2l.SA(0.8)=-0.592629,dl2l.SA(0.9)=-0.560762,dl2l.SA(1.0)=-0.453129,"
             "dl2l.SA(1.2)=-0.320960,dl2l.SA(1.4)=-0.235436,dl2l.SA(1.6)=-0.159245,"
             "dl2l.SA(1.8)=-0.011255,dl2l.SA(2.0)=0.114595,dl2l.SA(2.5)=0.268825,"
             "dl2l.SA(3.0)=0.214030,dl2l.SA(3.5)=0.061128,dl2l.SA(4.0)=-0.066012,"
             "dl2l.SA(4.5)=-0.016226,dl2l.SA(5.0)=0.005109,dl2l.SA(6.0)=0.144121,"
             "dl2l.SA(7.0)=0.125620,dl2l.SA(8.0)=-0.081479"),
    -1.356: ("dl2l.PGA=-0.787319,dl2l.SA(0.01)=-0.800154,dl2l.SA(0.025)=-0.858052,"
             "dl2l.SA(0.04)=-0.973254,dl2l.SA(0.05)=-1.065389,dl2l.SA(0.07)=-1.139585,"
             "dl2l.SA(0.1)=-1.150332,dl2l.SA(0.15)=-1.045077,dl2l.SA(0.2)=-0.886725,"
             "dl2l.SA(0.25)=-0.798828,dl2l.SA(0.3)=-0.706965,dl2l.SA(0.35)=-0.605590,"
             "dl2l.SA(0.4)=-0.558332,dl2l.SA(0.45)=-0.514375,dl2l.SA(0.5)=-0.453700,"
             "dl2l.SA(0.6)=-0.394184,dl2l.SA(0.7)=-0.332799,dl2l.SA(0.75)=-0.273109,"
             "dl2l.SA(0.8)=-0.232198,dl2l.SA(0.9)=-0.188936,dl2l.SA(1.0)=-0.095642,"
             "dl2l.SA(1.2)=0.019582,dl2l.SA(1.4)=0.112757,dl2l.SA(1.6)=0.176902,"
             "dl2l.SA(1.8)=0.296832,dl2l.SA(2.0)=0.410135,dl2l.SA(2.5)=0.555383,"
             "dl2l.SA(3.0)=0.545697,dl2l.SA(3.5)=0.417368,dl2l.SA(4.0)=0.285042,"
             "dl2l.SA(4.5)=0.279085,dl2l.SA(5.0)=0.298731,dl2l.SA(6.0)=0.430396,"
             "dl2l.SA(7.0)=0.438246,dl2l.SA(8.0)=0.243113"),
     0.000: ("dl2l.PGA=-0.305692,dl2l.SA(0.01)=-0.317486,dl2l.SA(0.025)=-0.358640,"
             "dl2l.SA(0.04)=-0.413486,dl2l.SA(0.05)=-0.463050,dl2l.SA(0.07)=-0.501166,"
             "dl2l.SA(0.1)=-0.501340,dl2l.SA(0.15)=-0.483784,dl2l.SA(0.2)=-0.450245,"
             "dl2l.SA(0.25)=-0.401182,dl2l.SA(0.3)=-0.345233,dl2l.SA(0.35)=-0.291607,"
             "dl2l.SA(0.4)=-0.231861,dl2l.SA(0.45)=-0.176490,dl2l.SA(0.5)=-0.123226,"
             "dl2l.SA(0.6)=-0.060540,dl2l.SA(0.7)=0.001704,dl2l.SA(0.75)=0.059246,"
             "dl2l.SA(0.8)=0.093252,dl2l.SA(0.9)=0.146803,dl2l.SA(1.0)=0.227150,"
             "dl2l.SA(1.2)=0.327073,dl2l.SA(1.4)=0.427158,dl2l.SA(1.6)=0.480424,"
             "dl2l.SA(1.8)=0.575018,dl2l.SA(2.0)=0.676991,dl2l.SA(2.5)=0.814129,"
             "dl2l.SA(3.0)=0.845175,dl2l.SA(3.5)=0.739034,dl2l.SA(4.0)=0.602026,"
             "dl2l.SA(4.5)=0.545734,dl2l.SA(5.0)=0.563855,dl2l.SA(6.0)=0.688888,"
             "dl2l.SA(7.0)=0.720531,dl2l.SA(8.0)=0.536202"),
    +1.356: ("dl2l.PGA=0.175935,dl2l.SA(0.01)=0.165182,dl2l.SA(0.025)=0.140772,"
             "dl2l.SA(0.04)=0.146282,dl2l.SA(0.05)=0.139289,dl2l.SA(0.07)=0.137253,"
             "dl2l.SA(0.1)=0.147652,dl2l.SA(0.15)=0.077509,dl2l.SA(0.2)=-0.013765,"
             "dl2l.SA(0.25)=-0.003536,dl2l.SA(0.3)=0.016499,dl2l.SA(0.35)=0.022376,"
             "dl2l.SA(0.4)=0.094610,dl2l.SA(0.45)=0.161395,dl2l.SA(0.5)=0.207248,"
             "dl2l.SA(0.6)=0.273104,dl2l.SA(0.7)=0.336207,dl2l.SA(0.75)=0.391601,"
             "dl2l.SA(0.8)=0.418702,dl2l.SA(0.9)=0.482542,dl2l.SA(1.0)=0.549942,"
             "dl2l.SA(1.2)=0.634564,dl2l.SA(1.4)=0.741559,dl2l.SA(1.6)=0.783946,"
             "dl2l.SA(1.8)=0.853204,dl2l.SA(2.0)=0.943847,dl2l.SA(2.5)=1.072875,"
             "dl2l.SA(3.0)=1.144653,dl2l.SA(3.5)=1.060700,dl2l.SA(4.0)=0.919010,"
             "dl2l.SA(4.5)=0.812383,dl2l.SA(5.0)=0.828979,dl2l.SA(6.0)=0.947380,"
             "dl2l.SA(7.0)=1.002816,dl2l.SA(8.0)=0.829291"),
    +2.857: ("dl2l.PGA=0.709330,dl2l.SA(0.01)=0.699730,dl2l.SA(0.025)=0.693864,"
             "dl2l.SA(0.04)=0.766218,dl2l.SA(0.05)=0.806370,dl2l.SA(0.07)=0.844292,"
             "dl2l.SA(0.1)=0.866400,dl2l.SA(0.15)=0.699133,dl2l.SA(0.2)=0.469630,"
             "dl2l.SA(0.25)=0.436852,dl2l.SA(0.3)=0.417112,dl2l.SA(0.35)=0.370108,"
             "dl2l.SA(0.4)=0.456171,dl2l.SA(0.45)=0.535598,dl2l.SA(0.5)=0.573242,"
             "dl2l.SA(0.6)=0.642609,dl2l.SA(0.7)=0.706663,dl2l.SA(0.75)=0.759680,"
             "dl2l.SA(0.8)=0.779133,dl2l.SA(0.9)=0.854368,dl2l.SA(1.0)=0.907429,"
             "dl2l.SA(1.2)=0.975106,dl2l.SA(1.4)=1.089752,dl2l.SA(1.6)=1.120093,"
             "dl2l.SA(1.8)=1.161291,dl2l.SA(2.0)=1.239387,dl2l.SA(2.5)=1.359433,"
             "dl2l.SA(3.0)=1.476320,dl2l.SA(3.5)=1.416940,dl2l.SA(4.0)=1.270064,"
             "dl2l.SA(4.5)=1.107694,dl2l.SA(5.0)=1.122601,dl2l.SA(6.0)=1.233655,"
             "dl2l.SA(7.0)=1.315442,dl2l.SA(8.0)=1.153883"),
}

_SMU_STR = {
    -2.857: "sigma_mu_epsilon=-2.85697000,",
    -1.356: "sigma_mu_epsilon=-1.35563000,",
     0.000: "",
    +1.356: "sigma_mu_epsilon=1.35563000,",
    +2.857: "sigma_mu_epsilon=2.85697000,",
}

# The Iceland "Atlantic Active Region" branchset encodes its epistemic (sigma_mu)
# axis ENTIRELY through the Iceland-calibrated per-period dl2l median shifts — the
# XML branches carry NO sigma_mu_epsilon. Injecting sigma_mu_epsilon on top of the
# dl2l block (the previous behaviour) added a spurious second median shift to the
# 4 off-central branches (~0.467 aggregate weight), biasing the region-defining
# GMPE. _SMU_STR is therefore NOT prepended here.
KOTHA_ICELAND_DL2L = [
    (f"KothaEtAl2020ESHM20[{_DL2L_SMU[smu]}]", w)
    for smu, w in [(-2.857, _W5[0]), (-1.356, _W5[1]), (0.000, _W5[2]),
                   (+1.356, _W5[3]), (+2.857, _W5[4])]
]

# Volcanic GMPE is region-dependent
VOLCANIC_MAIN      = [("LanzanoLuzi2019shallow", 1.0)]
VOLCANIC_SW_ISLANDS = [("FaccioliEtAl2010",      1.0)]

FALLBACK_GMPE_LT = {
    "Shallow Default"                : KOTHA_MAIN_SHALLOW,
    "Craton"                         : ESHM20_CRATON,
    "Subduction Interface"           : BC_HYD_INTER,
    "Subduction Inslab"              : BC_HYD_SLAB,
    "Non-Subduction Deep"            : BC_HYD_SLAB,
    "Volcanic"                       : VOLCANIC_MAIN,
    "Iceland Atlantic Active Region" : KOTHA_ICELAND,
}

FALLBACK_GMPE_LT_SW_ISLANDS = {**FALLBACK_GMPE_LT, "Volcanic": VOLCANIC_SW_ISLANDS}

FALLBACK_GMPE_LT_ICELAND = {
    "Iceland Atlantic Active Region" : KOTHA_ICELAND_DL2L,  # Iceland-calibrated dl2l
    "Shallow Default"                : KOTHA_ICELAND,        # standard Kotha, no dl2l
}


def get_fallback_gmpe_lt(region: str) -> dict:
    if region == "swIslands": return FALLBACK_GMPE_LT_SW_ISLANDS
    if region == "iceland":   return FALLBACK_GMPE_LT_ICELAND
    return FALLBACK_GMPE_LT


# ── ESHM20 geographic envelope ────────────────────────────────────────
# Union of bounding boxes covering the ESHM20 model domain: the main
# continental region plus the Atlantic-island sub-regions. A site outside
# this union has no ESHM20 source model and must NOT be silently routed to
# the 'main' region — the compute tools return an informative error instead
# of extrapolating European sources to another continent.
#
# Boxes are deliberately generous (reject other continents, never a valid
# European/Mediterranean site); each is (lat_min, lat_max, lon_min, lon_max).
ESHM20_ENVELOPE_BOXES = (
    (30.0, 73.0, -26.0, 46.0),    # main: Europe + Mediterranean + Türkiye + Iceland
    (36.0, 40.5, -32.0, -24.0),   # Azores
    (26.0, 30.5, -18.5, -12.5),   # Canary Islands
    (31.5, 33.5, -17.5, -15.5),   # Madeira
)


def in_eshm20_envelope(lat: float, lon: float) -> bool:
    """True if (lat, lon) falls inside the ESHM20 model domain."""
    for la0, la1, lo0, lo1 in ESHM20_ENVELOPE_BOXES:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return True
    return False


def eshm20_envelope_error(lat: float, lon: float, site_name: str = "") -> str:
    """Informative out-of-envelope message for compute tools."""
    where = f"'{site_name}' " if site_name else ""
    return (
        f"Site {where}({lat:.3f}°N, {lon:.3f}°E) lies outside the "
        f"ESHM20 model domain (Europe, the Mediterranean, Türkiye, Iceland, "
        f"and the Atlantic islands). No European source model applies here, so "
        f"the request is declined rather than extrapolated. Provide a site "
        f"within the ESHM20 coverage region."
    )


# Region routing
def get_region_config(lat: float, lon: float) -> dict:
    if 62.0 <= lat <= 67.5 and -25.0 <= lon <= -12.5:
        base = "oq_computational/oq_configuration_eshm20_v12e_region_iceland"
        sm   = f"{base}/source_models"
        return dict(REGION="iceland",
                    GMPE_LT_PATH=f"{base}/gmpe_logic_tree_iceland_5branch.xml",
                    SRC_LT_PATH =f"{base}/source_model_logic_tree_eshm20_model_iceland_v12e.xml",
                    ASM_DIR=f"{sm}/asm_v12e", FSM_DIR=f"{sm}/fsm_v12e", SSM_DIR=f"{sm}/ssm_v12e",
                    DEEP_DIR=None, IFACE_DIR=None, VOLC_DIR=None,
                    SITE_MODEL=SITE_MODEL_PATHS["iceland"])
    canary  = 26.0 <= lat <= 30.5 and -18.5 <= lon <= -12.5
    azores  = 36.0 <= lat <= 40.5 and -32.0 <= lon <= -24.0
    madeira = 31.5 <= lat <= 33.5 and -17.5 <= lon <= -15.5
    if canary or azores or madeira:
        base = "oq_computational/oq_configuration_eshm20_v12e_region_swIslands"
        sm   = f"{base}/source_models"
        return dict(REGION="swIslands",
                    GMPE_LT_PATH=f"{base}/gmpe_complete_logic_tree_5br.xml",
                    SRC_LT_PATH =f"{base}/source_model_logic_tree_eshm20_oceanic_v12e.xml",
                    ASM_DIR=f"{sm}/asm_v12e", FSM_DIR=f"{sm}/fsm_v12e", SSM_DIR=f"{sm}/ssm_v12e",
                    DEEP_DIR=None, IFACE_DIR=None, VOLC_DIR=None,
                    SITE_MODEL=SITE_MODEL_PATHS["swIslands"])
    base = "oq_computational/oq_configuration_eshm20_v12e_region_main"
    sm   = f"{base}/source_models"
    return dict(REGION="main",
                GMPE_LT_PATH=f"{base}/gmpe_complete_logic_tree_5br.xml",
                SRC_LT_PATH =f"{base}/source_model_logic_tree_eshm20_model_v12e.xml",
                ASM_DIR=f"{sm}/asm_v12e", FSM_DIR=f"{sm}/fsm_v09", SSM_DIR=f"{sm}/ssm_v09",
                DEEP_DIR=f"{sm}/deep_v12e", IFACE_DIR=f"{sm}/interface_v12b",
                VOLC_DIR=f"{sm}/volcanic_v12e",
                SITE_MODEL=SITE_MODEL_PATHS["main"])


# ── Official ESHM20 region configuration (mirrors the .ini files exactly) ─────
#
# Source: oq_computational/oq_configuration_eshm20_v12e_region_{main,iceland,
# swIslands}/config_*.ini in the official ESHM20 repository.
#
# Wired into:
#   - source_loader: rupture_mesh_spacing, complex_fault_mesh_spacing,
#                    width_of_mfd_bin, pointsource_distance, ps_grid_spacing
#   - psha_engine:   investigation_time, truncation_level, maximum_distance
#                    (per-TRT, via get_trt_distances), poes, IMTLs
#
# Fast mode preserves its scientifically validated reduced-LT logic and
# uses AREA_SOURCE_DISCRETIZATION_FAST=20 km for speed.

def _logscale(lo, hi, n):
    """Mirror OQ's logscale(lo, hi, n) in numpy for IMTL definition."""
    return np.logspace(np.log10(lo), np.log10(hi), int(n)).tolist()


# IMTLs for the main region (also used by swIslands per their INI).
_IMTLS_MAIN = {
    "PGA"     : _logscale(0.0005, 3.00, 25),
    "SA(0.05)": _logscale(0.0005, 5.00, 25),
    "SA(0.10)": _logscale(0.0005, 5.00, 25),
    "SA(0.15)": _logscale(0.0005, 5.00, 25),
    "SA(0.20)": _logscale(0.0005, 5.00, 25),
    "SA(0.25)": _logscale(0.0005, 5.00, 25),
    "SA(0.30)": _logscale(0.0005, 5.00, 25),
    "SA(0.35)": _logscale(0.0005, 5.00, 25),
    "SA(0.40)": _logscale(0.0005, 4.00, 25),
    "SA(0.50)": _logscale(0.0005, 4.00, 25),
    "SA(0.60)": _logscale(0.0005, 4.00, 25),
    "SA(0.75)": _logscale(0.0005, 4.00, 25),
    "SA(1.00)": _logscale(0.0005, 3.00, 25),
    "SA(2.00)": _logscale(0.0005, 2.00, 25),
    "SA(3.00)": _logscale(0.0005, 1.00, 25),
    "SA(4.00)": _logscale(0.0005, 1.00, 25),
    "SA(5.00)": _logscale(0.0005, 1.00, 25),
}

# IMTLs for Iceland (denser: 30 levels per IMT, lo=0.0001).
_IMTLS_ICELAND = {
    "PGA"     : _logscale(0.0001, 3.00, 30),
    "SA(0.05)": _logscale(0.0001, 4.00, 30),
    "SA(0.10)": _logscale(0.0001, 4.00, 30),
    "SA(0.15)": _logscale(0.0001, 4.00, 30),
    "SA(0.20)": _logscale(0.0001, 4.00, 30),
    "SA(0.25)": _logscale(0.0001, 4.00, 30),
    "SA(0.30)": _logscale(0.0001, 4.00, 30),
    "SA(0.35)": _logscale(0.0001, 4.00, 30),
    "SA(0.40)": _logscale(0.0001, 4.00, 30),
    "SA(0.50)": _logscale(0.0001, 3.00, 30),
    "SA(0.60)": _logscale(0.0001, 3.00, 30),
    "SA(0.75)": _logscale(0.0001, 3.00, 30),
    "SA(1.00)": _logscale(0.0001, 2.00, 30),
    "SA(2.00)": _logscale(0.0001, 2.00, 30),
    "SA(3.00)": _logscale(0.0001, 2.00, 30),
    "SA(4.00)": _logscale(0.0001, 2.00, 30),
    "SA(5.00)": _logscale(0.0001, 2.00, 30),
}

_OFFICIAL_POES = (
    0.02, 0.00989, 0.0021030, 0.0010249, 0.000399999, 0.00019999, 0.00010,
)


OFFICIAL_REGION_CONFIG = {
    "main": {
        "description"                       : "[ESHM20 v12e main region - investigation_time=1yr ]",
        "calculation_mode"                  : "classical",
        "rupture_mesh_spacing"              : 5.0,
        "complex_fault_mesh_spacing"        : 50.0,
        "width_of_mfd_bin"                  : 0.1,
        "pointsource_distance"              : 75.0,
        "ps_grid_spacing"                   : 50.0,
        "reference_vs30_type"               : "measured",
        "reference_vs30_value"              : 800.0,
        "reference_depth_to_1pt0km_per_sec" : 30.0,
        "investigation_time"                : 1.0,
        "truncation_level"                  : 3.0,
        "intensity_measure_types_and_levels": _IMTLS_MAIN,
        "maximum_distance"                  : dict(TRT_DISTANCES_MAIN),
        "mean_hazard_curves"                : True,
        "uniform_hazard_spectra"            : True,
        "hazard_maps"                       : True,
        "poes"                              : _OFFICIAL_POES,
    },
    "iceland": {
        "description"                       : "[ESHM20 - iceland ver12e variable 1.11.2021]",
        "calculation_mode"                  : "classical",
        "rupture_mesh_spacing"              : 2.0,
        "complex_fault_mesh_spacing"        : 50.0,
        "width_of_mfd_bin"                  : 0.1,
        "pointsource_distance"              : 75.0,
        "ps_grid_spacing"                   : 50.0,
        "reference_vs30_type"               : "measured",
        "reference_vs30_value"              : 800.0,
        "reference_depth_to_1pt0km_per_sec" : 30.0,
        "investigation_time"                : 1.0,
        "truncation_level"                  : 3.0,
        "intensity_measure_types_and_levels": _IMTLS_ICELAND,
        "maximum_distance"                  : dict(TRT_DISTANCES_ICELAND),
        "mean_hazard_curves"                : True,
        "uniform_hazard_spectra"            : True,
        "hazard_maps"                       : True,
        "poes"                              : _OFFICIAL_POES,
    },
    "swIslands": {
        "description"                       : "[ESHM20 - ver12e Oceanic Islands]",
        "calculation_mode"                  : "classical",
        "rupture_mesh_spacing"              : 2.0,
        "complex_fault_mesh_spacing"        : 50.0,
        "width_of_mfd_bin"                  : 0.1,
        "pointsource_distance"              : 75.0,
        "ps_grid_spacing"                   : 50.0,
        "reference_vs30_type"               : "measured",
        "reference_vs30_value"              : 800.0,
        "reference_depth_to_1pt0km_per_sec" : 30.0,
        "investigation_time"                : 1.0,
        "truncation_level"                  : 3.0,
        "intensity_measure_types_and_levels": _IMTLS_MAIN,  # swIslands shares main IMTLs
        "maximum_distance"                  : dict(TRT_DISTANCES_SWISLANDS),
        "mean_hazard_curves"                : True,
        "uniform_hazard_spectra"            : True,
        "hazard_maps"                       : True,
        "poes"                              : _OFFICIAL_POES,
    },
}


def get_official_region_config(region: str) -> dict:
    """Return the official ESHM20 INI-mirrored settings dict for a region.

    Region must be one of: 'main', 'iceland', 'swIslands'. Falls back to
    'main' for unknown keys (matches existing routing semantics).
    """
    return OFFICIAL_REGION_CONFIG.get(region, OFFICIAL_REGION_CONFIG["main"])


def get_official_setting(region: str, key: str, default=None):
    """Look up a single official ESHM20 INI setting for *region* by *key*.

    Examples:
      get_official_setting('main',    'rupture_mesh_spacing')         -> 5.0
      get_official_setting('iceland', 'rupture_mesh_spacing')         -> 2.0
      get_official_setting('main',    'complex_fault_mesh_spacing')   -> 50.0
      get_official_setting('main',    'width_of_mfd_bin')             -> 0.1
      get_official_setting('main',    'pointsource_distance')         -> 75.0
      get_official_setting('main',    'ps_grid_spacing')              -> 50.0
      get_official_setting('main',    'truncation_level')             -> 3.0
      get_official_setting('main',    'investigation_time')           -> 1.0
    """
    return OFFICIAL_REGION_CONFIG.get(region, {}).get(key, default)


def get_official_periods(region: str) -> tuple:
    """Return SA periods present in the official IMTL set for *region*.

    PGA contributes T=0.0; the rest are floats parsed from 'SA(<T>)' keys.
    """
    cfg = OFFICIAL_REGION_CONFIG.get(region, OFFICIAL_REGION_CONFIG["main"])
    out = []
    if "PGA" in cfg["intensity_measure_types_and_levels"]:
        out.append(0.0)
    import re as _re
    pat = _re.compile(r"^SA\(([\d\.]+)\)$")
    for k in cfg["intensity_measure_types_and_levels"]:
        m = pat.match(k)
        if m:
            out.append(float(m.group(1)))
    return tuple(sorted(out))


# Top-level constants used elsewhere in the codebase.
WIDTH_OF_MFD_BIN                              = 0.1
RUPTURE_MESH_SPACING_MAIN                     = 5.0
RUPTURE_MESH_SPACING_ICELAND                  = 2.0
COMPLEX_FAULT_MESH_SPACING                    = 50.0
AREA_SOURCE_DISCRETIZATION_FAST               = 20.0
PS_GRID_SPACING                               = 50.0
INVESTIGATION_TIME                            = 1.0
OFFICIAL_POES                                 = _OFFICIAL_POES
