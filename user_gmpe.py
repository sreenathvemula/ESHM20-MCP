"""
user_gmpe.py — register a user-supplied ground-motion model so the PSHA
pipeline calls it instead of the ESHM20 default logic tree.

==============================================================================
CONTRACT FOR A CUSTOM GMM (read this before writing your own)
==============================================================================

A custom ground-motion model is a Python function with this signature:

    def my_gmm(mag, rjb, rrup, vs30, period):
        # ...
        return ln_sa_mean, ln_sa_sigma     # both are floats

Inputs (all floats; the PSHA engine passes one rupture-site cell at a time):

    mag    — moment magnitude Mw                       [unitless, e.g. 6.5]
    rjb    — Joyner-Boore distance                     [km, e.g. 25.3]
    rrup   — closest-rupture distance                  [km, e.g. 27.1]
    vs30   — site Vs30 (time-averaged shear velocity)  [m/s, e.g. 760.0]
    period — spectral period; 0.0 for PGA              [s, e.g. 0.2]

Outputs (a tuple of two floats):

    ln_sa_mean  — natural log of the median spectral acceleration in g
                  (so the median Sa in g is math.exp(ln_sa_mean))
    ln_sa_sigma — total log-standard-deviation of ln(Sa), aleatory

Optional convenience: if your function returns ONLY ln_sa_mean (a single
float), pass a constant or callable sigma to UserGMM(...) via the
``sigma_lnSa=`` kwarg.

Variable-name convention (we follow OpenQuake): inside the engine the
function is called per (rupture-site) row, so vectorising helps speed
only via repeated calls with similar arguments — the wrapper handles
batching internally.

Tectonic-region-type (TRT) names accepted (must match exactly, or alias):

    "Shallow Default"                 (active shallow crust, most of Europe)
    "Craton"                          (stable continental — e.g. Russia, Baltic)
    "Subduction Interface"            (megathrust — e.g. Calabrian, Hellenic)
    "Subduction Inslab"               (intraslab — e.g. Vrancea shallow part)
    "Non-Subduction Deep"             (deep seismicity — Vrancea, Hindu Kush)
    "Volcanic"                        (volcanic provinces — Etna, Tyrrhenian)
    "Iceland Atlantic Active Region"  (Iceland-specific)

Aliases (case-insensitive): "active shallow crust", "stable crust",
"stable shallow crust", "subduction intraslab", "deep seismicity",
"volcanic" all resolve to the canonical names above.

==============================================================================
HOW TO PASS THE CUSTOM GMM TO A TOOL CALL
==============================================================================

Three supported input forms — pass any of them as ``gmpe_override=``:

  1. **Plain Python callable wrapped in UserGMM** — typical research
     workflow. The user has an analytic GMM, a scikit-learn / XGBoost /
     Keras / PyTorch predictor, or any other function that maps
     (mag, rjb, rrup, vs30, period) → (lnSa_mean, lnSa_sigma). Weight is
     1.0; ESHM20 GMM weights are *not* mixed in for that TRT.

  2. **OpenQuake-registered GMPE** via dict or XML — useful when the user
     wants to swap in an alternative published model that is already part
     of `openquake.hazardlib.gsim` (e.g. AkkarEtAlRjb2014).

  3. **Per-TRT mix** of (1) and (2) — different GMMs per tectonic region.

TRTs NOT mentioned in the override keep their ESHM20 defaults. A single
UserGMM(predict_fn) binds only to its declared TRT (``trt=`` kwarg);
overriding "Shallow Default" does NOT also override Vrancea / Volcanic /
Subduction unless the user lists them explicitly.

The PSHA engine consumes a uniform internal mapping
``{trt: [(gsim_str, weight), ...]}`` where ``gsim_str`` is either an
OpenQuake class name (with optional ``[params]`` suffix) or a synthetic
``"USER_GMM_<id>"`` key that points at a pre-instantiated wrapper held in
:data:`psha_engine._GSIM_INSTANCE_CACHE`.

Quick-start
-----------

Analytic callable::

    def my_gmm(mag, rjb, rrup, vs30, period):
        # any Python — returns natural-log Sa in g, plus total log-std
        lnSa = -1.5 + 1.0*mag - 1.0*math.log(max(rjb, 1.0)) - 0.5*math.log(vs30/760)
        return lnSa, 0.60
    gmm = UserGMM(my_gmm, name="MyAnalyticGMM")
    server_tool({..., "gmpe_override": gmm})

scikit-learn / XGBoost::

    import xgboost as xgb
    model = xgb.XGBRegressor(); model.load_model("my_gmm.json")
    gmm = from_ml_predictor(
        model,
        feature_fn = lambda M,Rj,Rr,Vs,T: [M, math.log(max(Rj,1)), math.log(Vs), T],
        sigma_lnSa = 0.55,                    # constant aleatory σ
        name       = "XGB_Italy_v1",
        trt        = "Active Shallow Crust",
    )

The OpenQuake PSHA loop integrates over the source rupture distribution
exactly as for any built-in GMPE; the only difference is that the GMM's
``compute()`` call routes to your Python function.

Limitations
-----------
- The wrapper assumes a single-component intensity measure (RotD50 by
  default). Per-component overrides are supported via the ``imc`` arg.
- The wrapper exposes only the TOTAL standard-deviation type. Between-
  and within-event splits can be added if needed.
- Per-call cost dominates: with a vectorised ML model and a long PSHA
  context list, the engine may evaluate predict() thousands of times;
  prefer batched ML predictors when latency matters.
"""
from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence, Union

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Canonical TRT vocabulary (must match source_loader._TRT_ALIAS targets)
# ---------------------------------------------------------------------
_KNOWN_TRTS = {
    "Shallow Default",
    "Craton",
    "Subduction Interface",
    "Subduction Inslab",
    "Non-Subduction Deep",
    "Volcanic",
    "Iceland Atlantic Active Region",
}


def _canonicalise_trt(name: str) -> str:
    from source_loader import _TRT_ALIAS
    key = name.strip()
    if key in _KNOWN_TRTS:
        return key
    norm = key.lower()
    if norm in _TRT_ALIAS:
        return _TRT_ALIAS[norm]
    for trt in _KNOWN_TRTS:
        if trt.lower() == norm:
            return trt
    return key


# ---------------------------------------------------------------------
# Path #1 — plain callable / ML model
# ---------------------------------------------------------------------

PredictFn = Callable[[float, float, float, float, float], Union[tuple, float]]
SigmaFn   = Union[float, Callable[[float, float], float]]


class UserGMM:
    """User-supplied ground-motion model with weight 1.0.

    Parameters
    ----------
    predict : callable
        Signature ``predict(mag, rjb, rrup, vs30, period) -> (lnSa_mean,
        lnSa_sigma)``. Returning only ``lnSa_mean`` is allowed if
        ``sigma_lnSa`` is supplied separately.

    sigma_lnSa : float | callable(mag, period) | None
        Total log-std of Sa. Required only if ``predict`` returns the
        mean alone. Constant default values reported for shallow-crustal
        European GMPEs are in the range 0.55–0.65.

    name : str
        Short label propagated to log messages and PSHA provenance.

    trt : str
        Tectonic region type this GMM applies to (canonical name or any
        alias resolved by :data:`source_loader._TRT_ALIAS`). Defaults to
        ``"Shallow Default"`` so an unqualified callable is applied to
        shallow-crustal sources only.

    imc : str | None
        Intensity-measure component, defaults to ``"RotD50"``. Override
        with ``"GMRotI50"``, ``"AveHor"``, etc. as appropriate for the
        wrapped model.
    """

    def __init__(
        self,
        predict: PredictFn,
        sigma_lnSa: Optional[SigmaFn] = None,
        *,
        name: str = "UserGMM",
        trt: str = "Shallow Default",
        imc: str = "RotD50",
    ):
        self.predict_raw = predict
        self.sigma_lnSa  = sigma_lnSa
        # Detect whether the user's predict() can receive the rupture
        # hypocentral depth (6th positional, named 'hypo_depth', or **kwargs).
        # Depth-aware GMMs (e.g. the SBR network) then get the real OQ depth
        # instead of a hardcoded default; 5-arg predict() stays unaffected.
        self._accepts_depth = False
        try:
            import inspect
            _params = inspect.signature(predict).parameters
            _pos = [p for p in _params.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD)]
            self._accepts_depth = (
                "hypo_depth" in _params
                or len(_pos) >= 6
                or any(p.kind == inspect.Parameter.VAR_KEYWORD
                       for p in _params.values())
            )
        except (TypeError, ValueError):
            pass
        self.name        = re.sub(r"[^A-Za-z0-9_]", "_", name) or "UserGMM"
        self.trt         = _canonicalise_trt(trt)
        if self.trt not in _KNOWN_TRTS:
            raise ValueError(
                f"unknown TRT {trt!r}; allowed: {sorted(_KNOWN_TRTS)}"
            )
        self.imc = imc

    def predict_lnSa(self, mag: float, rjb: float, rrup: float,
                     vs30: float, period: float,
                     hypo_depth: float | None = None) -> tuple[float, float]:
        """Standardised interface used by the OpenQuake wrapper.
        Calls the user's predict() and resolves the sigma.

        hypo_depth (rupture hypocentral depth, km) is forwarded to predict()
        only when that function declares it (see self._accepts_depth); legacy
        5-argument predict functions are called unchanged.
        """
        if self._accepts_depth and hypo_depth is not None:
            out = self.predict_raw(mag, rjb, rrup, vs30, period, hypo_depth)
        else:
            out = self.predict_raw(mag, rjb, rrup, vs30, period)
        if isinstance(out, tuple) or isinstance(out, list):
            if len(out) == 2:
                return float(out[0]), float(out[1])
            if len(out) == 1:
                mu = float(out[0])
            else:
                raise ValueError(
                    f"{self.name}: predict() returned tuple of length {len(out)}, "
                    f"expected 1 or 2"
                )
        else:
            mu = float(out)
        # Resolve sigma
        sig_src = self.sigma_lnSa
        if sig_src is None:
            raise ValueError(
                f"{self.name}: predict() returned only the mean and no "
                f"sigma_lnSa was supplied to UserGMM(...)"
            )
        if callable(sig_src):
            sg = float(sig_src(mag, period))
        else:
            sg = float(sig_src)
        return mu, sg

    def __repr__(self) -> str:
        return f"UserGMM(name={self.name!r}, trt={self.trt!r})"


# ML helper — wraps any scikit-learn-style .predict(X) object
def from_ml_predictor(
    model,
    *,
    feature_fn: Callable[[float, float, float, float, float], Sequence[float]],
    sigma_lnSa: SigmaFn,
    name: str = "ML_GMM",
    trt: str = "Shallow Default",
    imc: str = "RotD50",
    output_is_log: bool = True,
) -> UserGMM:
    """Wrap a scikit-learn / XGBoost / Keras / PyTorch predictor.

    Parameters
    ----------
    model : object
        Any object exposing ``predict(X_2d)`` and returning an array of
        Sa predictions. Common sklearn ``RandomForestRegressor``,
        ``GradientBoostingRegressor``, XGBoost ``XGBRegressor``, or a
        Keras ``Sequential.predict`` all match this contract.

    feature_fn : callable
        Maps a single (mag, rjb, rrup, vs30, period) tuple to the 1-D
        feature vector your model was trained on. Returning a list or
        numpy array of any length is fine — the wrapper reshapes to
        ``(1, n_features)`` before calling ``model.predict``.

    sigma_lnSa : float | callable
        Aleatory total log-std. If your model also predicts σ, write a
        ``predict_with_sigma`` callable yourself and instantiate
        :class:`UserGMM` directly.

    output_is_log : bool
        ``True`` (default): model returns ln(Sa).
        ``False``: model returns Sa in g — wrapper takes ``math.log()``.
    """
    import math
    import numpy as np

    def _predict(mag, rjb, rrup, vs30, period):
        feats = np.asarray(feature_fn(mag, rjb, rrup, vs30, period),
                           dtype=float).reshape(1, -1)
        y = model.predict(feats)
        val = float(y[0]) if hasattr(y, "__len__") else float(y)
        return val if output_is_log else math.log(max(val, 1e-30))

    return UserGMM(
        _predict, sigma_lnSa=sigma_lnSa,
        name=name, trt=trt, imc=imc,
    )


# ---------------------------------------------------------------------
# OpenQuake bridge — dynamic GMPE subclass per UserGMM
# ---------------------------------------------------------------------

_TRT_TO_OQ_CONST = {
    "Shallow Default"               : "ACTIVE_SHALLOW_CRUST",
    "Craton"                        : "STABLE_CONTINENTAL",
    "Subduction Interface"          : "SUBDUCTION_INTERFACE",
    "Subduction Inslab"             : "SUBDUCTION_INTRASLAB",
    "Non-Subduction Deep"           : "SUBDUCTION_INTRASLAB",  # closest match
    "Volcanic"                      : "VOLCANIC",
    "Iceland Atlantic Active Region": "ACTIVE_SHALLOW_CRUST",
}


def _build_oq_gmpe(user_gmm: UserGMM):
    """Build an OpenQuake GMPE subclass that delegates to user_gmm.predict_lnSa.

    Returns the *instance*, not the class. PSHA code will call
    instance.compute(ctx, imts, mean, sig, tau, phi) — we vectorise over
    the context entries and route every cell through user_gmm.
    """
    from openquake.hazardlib.gsim.base import GMPE
    from openquake.hazardlib import const
    from openquake.hazardlib.imt import PGA, SA
    import numpy as np

    trt_const = getattr(const.TRT, _TRT_TO_OQ_CONST[user_gmm.trt])
    imc_const = getattr(const.IMC, user_gmm.imc.upper(), const.IMC.RotD50)

    def _init(self):
        GMPE.__init__(self)
        self._user_gmm = user_gmm

    def _compute(self, ctx, imts, mean, sig, tau, phi):
        # ctx is a numpy recarray with fields: mag, rjb, rrup, vs30, ...
        mags  = np.asarray(ctx.mag,  dtype=float)
        rjbs  = (np.asarray(ctx.rjb,  dtype=float)
                 if "rjb" in ctx.dtype.names
                 else np.asarray(ctx.rrup, dtype=float))
        rrups = (np.asarray(ctx.rrup, dtype=float)
                 if "rrup" in ctx.dtype.names
                 else rjbs)
        vs30s = np.asarray(ctx.vs30, dtype=float)
        depths = (np.asarray(ctx.hypo_depth, dtype=float)
                  if "hypo_depth" in ctx.dtype.names else None)
        n_ctx = len(mags)
        # Vectorised fast-path: if the UserGMM exposes predict_vec(arrays...),
        # evaluate the whole context in one batched call instead of looping
        # scalar (which is fatally slow for torch/ONNX models).
        vec = getattr(self._user_gmm, "predict_vec", None)
        for i, imt in enumerate(imts):
            T = 0.0 if "PGA" in str(imt) else float(imt.period)
            if vec is not None:
                mu, sg = vec(mags, rjbs, rrups, vs30s, T, hypo_depth=depths)
                mean[i, :] = mu
                sig[i, :]  = sg
            else:
                for j in range(n_ctx):
                    mu, sg = self._user_gmm.predict_lnSa(
                        float(mags[j]), float(rjbs[j]),
                        float(rrups[j]), float(vs30s[j]), T,
                        hypo_depth=(float(depths[j]) if depths is not None else None),
                    )
                    mean[i, j] = mu
                    sig[i, j]  = sg
        tau[:] = 0.0
        phi[:] = sig

    # OpenQuake's metaclass checks compute.__annotations__["ctx"] is
    # the real numpy.recarray type. We set it explicitly here so the
    # `from __future__ import annotations` at the top of this module
    # doesn't stringify the annotation.
    _compute.__annotations__ = {"ctx": np.recarray}

    cls = type(
        f"UserGMPE_{user_gmm.name}",
        (GMPE,),
        {
            "DEFINED_FOR_TECTONIC_REGION_TYPE"        : trt_const,
            "DEFINED_FOR_INTENSITY_MEASURE_TYPES"     : {PGA, SA},
            "DEFINED_FOR_INTENSITY_MEASURE_COMPONENT" : imc_const,
            "DEFINED_FOR_STANDARD_DEVIATION_TYPES"    : {const.StdDev.TOTAL},
            "REQUIRES_SITES_PARAMETERS"               : {"vs30"},
            "REQUIRES_RUPTURE_PARAMETERS"             : (
                {"mag", "hypo_depth"}
                if getattr(user_gmm, "_accepts_depth", False) else {"mag"}
            ),
            "REQUIRES_DISTANCES"                      : {"rjb", "rrup"},
            "__init__"                                : _init,
            "compute"                                 : _compute,
        },
    )
    return cls()


def register_user_gmm(user_gmm: UserGMM) -> str:
    """Register a UserGMM with the psha_engine GSIM cache and return the
    synthetic gsim string the PSHA loop can use to look it up.

    The returned string is unique per :class:`UserGMM` instance, so
    re-registration of an updated model produces a fresh cache entry."""
    from psha_engine import _GSIM_INSTANCE_CACHE
    key = f"USER_GMM_{user_gmm.name}_{uuid.uuid4().hex[:8]}"
    _GSIM_INSTANCE_CACHE[key] = _build_oq_gmpe(user_gmm)
    logger.info(f"Registered user GMM {user_gmm.name!r} as gsim_str {key!r}")
    return key


# ---------------------------------------------------------------------
# Path #2 / #3 — OpenQuake-registered alternatives via XML or dict
# ---------------------------------------------------------------------

def _normalise_branch(branch):
    if isinstance(branch, Mapping):
        model = branch.get("model") or branch.get("gsim") or branch.get("uncertaintyModel")
        weight = branch.get("weight") or branch.get("uncertaintyWeight")
        if model is None or weight is None:
            raise ValueError(f"branch dict missing model/weight: {branch}")
        return str(model).strip(), float(weight)
    if isinstance(branch, Sequence) and not isinstance(branch, (str, bytes)):
        if len(branch) != 2:
            raise ValueError(f"branch tuple must have 2 elements: {branch!r}")
        return str(branch[0]).strip(), float(branch[1])
    raise TypeError(f"unsupported branch type: {type(branch).__name__}")


def _looks_like_xml(s: str) -> bool:
    return "<" in s and ">" in s and ("logicTree" in s or "nrml" in s)


def _load_from_xml(xml_text: str):
    from nrml_parser import parse_gmpe_lt
    lt = parse_gmpe_lt(xml_text)
    if not lt:
        raise ValueError(
            "Could not parse any GMPE branches from the supplied XML. "
            "Expected an OpenQuake <logicTree> with <logicTreeBranchSet "
            "uncertaintyType='gmpeModel' applyToTectonicRegionType='…'>."
        )
    return lt


# ---------------------------------------------------------------------
# Unified entrypoint
# ---------------------------------------------------------------------

def load_user_gmpe_lt(spec) -> dict[str, list[tuple[str, float]]]:
    """Coerce any supported spec into the canonical PSHA-internal mapping
    ``{trt: [(gsim_str, weight), ...]}``.

    Accepted ``spec`` types:
      * :class:`UserGMM`  → registers it; returns a single-branch tree
        with weight 1.0 under the GMM's declared TRT.
      * dict ``{trt: UserGMM | [(gsim_str, w) | UserGMM, ...]}`` →
        per-TRT mix.
      * dict ``{trt: [{"model": "Class", "weight": w}, ...]}`` →
        OQ-registered models.
      * :class:`pathlib.Path`, path string, or XML string → XML logic
        tree parsed via :func:`nrml_parser.parse_gmpe_lt`.
    """
    # Single UserGMM
    if isinstance(spec, UserGMM):
        key = register_user_gmm(spec)
        return {spec.trt: [(key, 1.0)]}

    # Path or XML string
    if isinstance(spec, Path):
        return _load_from_xml(spec.read_text(encoding="utf-8"))
    if isinstance(spec, str):
        if _looks_like_xml(spec):
            return _load_from_xml(spec)
        p = Path(spec)
        if p.is_file():
            return _load_from_xml(p.read_text(encoding="utf-8"))
        raise FileNotFoundError(
            f"GMPE override string is neither XML nor a readable file: {spec!r}"
        )

    # dict — may mix UserGMM and (gsim_str, weight)
    if isinstance(spec, Mapping):
        out: dict[str, list[tuple[str, float]]] = {}
        for trt, branches in spec.items():
            canon = _canonicalise_trt(str(trt))
            # Single UserGMM bound to this TRT
            if isinstance(branches, UserGMM):
                key = register_user_gmm(branches)
                out[canon] = [(key, 1.0)]
                continue
            if not isinstance(branches, (list, tuple)):
                raise TypeError(
                    f"branches for TRT '{trt}' must be list/tuple/UserGMM, "
                    f"got {type(branches).__name__}"
                )
            parsed = []
            for b in branches:
                if isinstance(b, UserGMM):
                    key = register_user_gmm(b)
                    parsed.append((key, 1.0))
                else:
                    parsed.append(_normalise_branch(b))
            out[canon] = parsed
        return out

    raise TypeError(f"unsupported spec type: {type(spec).__name__}")


def validate_user_gmpe_lt(
    lt: Mapping[str, Sequence[tuple[str, float]]],
    *,
    renormalise: bool = True,
    instantiate: bool = True,
    weight_tol: float = 1e-3,
) -> dict[str, list[tuple[str, float]]]:
    """Validate and lightly clean a parsed GMPE logic tree.

    - Per-TRT branch weights are renormalised to sum to 1.0 if they
      don't already (with a warning).
    - GSIM strings are checked for instantiability via
      :func:`psha_engine.instantiate_gsim`. Synthetic ``USER_GMM_*``
      keys are accepted iff they're already in
      :data:`psha_engine._GSIM_INSTANCE_CACHE`.
    """
    if not lt:
        raise ValueError("empty GMPE logic tree")

    cleaned: dict[str, list[tuple[str, float]]] = {}
    for trt, branches in lt.items():
        canon = _canonicalise_trt(str(trt))
        if canon not in _KNOWN_TRTS:
            raise ValueError(
                f"unknown tectonic region type {trt!r}. "
                f"Allowed: {sorted(_KNOWN_TRTS)}"
            )
        if not branches:
            raise ValueError(f"TRT '{canon}' has no branches")

        wts = [float(w) for _, w in branches]
        if any(w <= 0 for w in wts):
            raise ValueError(f"TRT '{canon}' has non-positive weight(s): {wts}")
        total = sum(wts)
        if abs(total - 1.0) > weight_tol:
            if renormalise:
                logger.warning(
                    f"GMPE LT TRT '{canon}' weights sum to {total:.4f}, "
                    f"renormalising to 1.0."
                )
                branches = [(g, w / total) for g, w in branches]
            else:
                raise ValueError(
                    f"TRT '{canon}' weights sum to {total:.4f}"
                )

        cleaned[canon] = [(str(g).strip(), float(w)) for g, w in branches]

    if instantiate:
        from psha_engine import instantiate_gsim, _GSIM_INSTANCE_CACHE
        for trt, branches in cleaned.items():
            for gsim_str, _ in branches:
                if gsim_str.startswith("USER_GMM_"):
                    if gsim_str not in _GSIM_INSTANCE_CACHE:
                        raise ValueError(
                            f"synthetic key {gsim_str!r} not in PSHA gsim cache; "
                            f"register the UserGMM before validating."
                        )
                    continue
                try:
                    instantiate_gsim(gsim_str)
                except Exception as e:
                    raise ValueError(
                        f"could not load GSIM {gsim_str!r} for TRT {trt!r}: {e}"
                    )

    logger.info(f"User GMPE LT validated: {list(cleaned)}")
    return cleaned


# ---------------------------------------------------------------------
# Examples — copy-paste templates for users
# ---------------------------------------------------------------------

def example_callable() -> UserGMM:
    """Trivial analytic GMM — Boore-shape median, constant σ_ln=0.6."""
    import math
    def _gmm(mag, rjb, rrup, vs30, period):
        amp = (1.0 if period <= 0.1 else
               1.0 + 0.5 * math.log(period / 0.1) / math.log(0.5 / 0.1)
               if period <= 0.5 else
               1.5 * (0.5 / period) ** 0.7)
        ln_sa = (-1.5 + 1.0 * mag
                 - 1.0 * math.log(max(rjb, 1.0))
                 - 0.5 * math.log(max(vs30, 200.0) / 760.0)
                 + math.log(amp))
        return ln_sa, 0.60
    return UserGMM(_gmm, name="ExampleAnalyticGMM",
                   trt="Shallow Default")


def example_dict() -> dict:
    """OpenQuake-registered alternative — two shallow-crustal models."""
    return {
        "Shallow Default": [
            {"model": "AkkarEtAlRjb2014", "weight": 0.5},
            {"model": "BindiEtAl2014Rjb", "weight": 0.5},
        ],
    }


def example_xml() -> str:
    return """<?xml version="1.0" encoding="utf-8"?>
<nrml xmlns="http://openquake.org/xmlns/nrml/0.5">
  <logicTree logicTreeID="UserSupplied">
    <logicTreeBranchSet
        applyToTectonicRegionType="Shallow Default"
        branchSetID="user_shallow"
        uncertaintyType="gmpeModel">
      <logicTreeBranch branchID="akkar2014">
        <uncertaintyModel>AkkarEtAlRjb2014</uncertaintyModel>
        <uncertaintyWeight>1.0</uncertaintyWeight>
      </logicTreeBranch>
    </logicTreeBranchSet>
  </logicTree>
</nrml>"""


def gmm_contract() -> dict:
    """Machine-readable description of the custom-GMM contract.

    The chat agent calls this through the ``get_gmpes`` MCP tool so the
    user sees, in one place, the function signature, units, supported
    TRTs, default region GMMs, and copy-paste templates.
    """
    return {
        "contract": {
            "signature": "predict(mag, rjb, rrup, vs30, period) -> (ln_sa_mean, ln_sa_sigma)",
            "inputs": {
                "mag":    {"description": "moment magnitude Mw", "units": "dimensionless", "example": 6.5},
                "rjb":    {"description": "Joyner-Boore distance",      "units": "km",  "example": 25.3},
                "rrup":   {"description": "closest-rupture distance",    "units": "km",  "example": 27.1},
                "vs30":   {"description": "site Vs30 (avg shear-wave velocity 0–30 m)", "units": "m/s", "example": 760.0},
                "period": {"description": "spectral period; 0.0 for PGA", "units": "s",  "example": 0.2},
            },
            "outputs": {
                "ln_sa_mean":  {"description": "natural log of median Sa in g (so median Sa[g] = exp(ln_sa_mean))",
                                "units": "ln(g)"},
                "ln_sa_sigma": {"description": "total log-std of ln(Sa); aleatory",
                                "units": "ln(g)", "typical_range": [0.50, 0.75]},
            },
            "sigma_options": (
                "If predict() returns only ln_sa_mean (a float), pass a "
                "constant or callable sigma_lnSa=... to UserGMM(...). "
                "Callable signature: sigma_fn(mag, period) -> float."
            ),
            "weight": "1.0 (the user GMM fully replaces the ESHM20 default for the chosen TRT).",
        },
        "supported_TRTs": sorted(_KNOWN_TRTS),
        "trt_aliases": {
            "active shallow crust"          : "Shallow Default",
            "stable crust"                  : "Craton",
            "stable shallow crust"          : "Craton",
            "subduction intraslab"          : "Subduction Inslab",
            "deep seismicity"               : "Non-Subduction Deep",
        },
        "how_to_pass": {
            "python_callable": (
                "from user_gmpe import UserGMM\n"
                "def my_gmm(mag, rjb, rrup, vs30, period):\n"
                "    import math\n"
                "    ln_sa = -1.5 + 1.0*mag - 1.0*math.log(max(rjb,1)) - 0.5*math.log(vs30/760)\n"
                "    return ln_sa, 0.60\n"
                "gmm = UserGMM(my_gmm, name='MyGMM', trt='Shallow Default')\n"
                "compute_hazard({'city':'Paris', 'gmpe_override': gmm})"
            ),
            "ml_predictor": (
                "from user_gmpe import from_ml_predictor\n"
                "import xgboost as xgb\n"
                "model = xgb.XGBRegressor(); model.load_model('my_gmm.json')\n"
                "import math\n"
                "gmm = from_ml_predictor(\n"
                "    model,\n"
                "    feature_fn = lambda M,Rj,Rr,Vs,T: [M, math.log(max(Rj,1)), math.log(Vs), T],\n"
                "    sigma_lnSa = 0.55, name='XGB_v1', trt='Shallow Default')"
            ),
            "openquake_dict": (
                "compute_hazard({'city':'Paris', 'gmpe_override': {\n"
                "    'Shallow Default': [\n"
                "        {'model':'AkkarEtAlRjb2014','weight':0.5},\n"
                "        {'model':'BindiEtAl2014Rjb','weight':0.5}]}})"
            ),
            "xml_path": (
                "compute_hazard({'city':'Paris', 'gmpe_override': '/path/to/user_gmpe_lt.xml'})"
            ),
        },
        "notes": [
            "TRTs absent from the override KEEP their ESHM20 default branches.",
            "Weights are renormalised to 1.0 per TRT if needed.",
            "A single UserGMM(predict_fn) overrides ONLY its declared TRT (default 'Shallow Default').",
            "Synthetic gsim_str keys for callable GMMs look like 'USER_GMM_<name>_<hex>'.",
            "The wrapper is single-component (RotD50 by default). Override via UserGMM(..., imc='GMRotI50').",
        ],
    }


def region_gmpe_summary(lat: float | None = None,
                         lon: float | None = None,
                         region: str | None = None) -> dict:
    """Snapshot of the active ESHM20 GMPE logic tree for a region.

    Useful for the chat agent to answer 'what GMMs apply at this site?'
    without running PSHA. Accepts either ``(lat, lon)`` (will route to
    the correct ESHM20 region) or a literal ``region`` name in
    {"main", "iceland", "swIslands"}. Defaults to "main".
    """
    from config import get_region_config, get_fallback_gmpe_lt
    if lat is not None and lon is not None:
        cfg = get_region_config(float(lat), float(lon))
    elif region == "iceland":
        cfg = get_region_config(64.5, -19.0)
    elif region == "swIslands":
        cfg = get_region_config(28.0, -15.5)
    else:
        cfg = get_region_config(50.0, 10.0)   # central Europe (main)

    try:
        from source_loader import get_gmpe_lt
        lt = get_gmpe_lt(cfg)
    except Exception:
        lt = get_fallback_gmpe_lt(cfg["REGION"])

    out: dict = {"region": cfg["REGION"], "n_TRTs": len(lt), "TRTs": {}}
    for trt in sorted(lt):
        branches = lt[trt]
        out["TRTs"][trt] = {
            "n_branches": len(branches),
            "branches"  : [
                {"model": (g.split("[", 1)[0] if "[" in g else g),
                 "full" : g,
                 "weight": round(float(w), 5)}
                for g, w in branches
            ],
        }
    return out


__all__ = [
    "UserGMM",
    "from_ml_predictor",
    "register_user_gmm",
    "load_user_gmpe_lt",
    "validate_user_gmpe_lt",
    "example_callable",
    "example_dict",
    "example_xml",
    "gmm_contract",
    "region_gmpe_summary",
]
