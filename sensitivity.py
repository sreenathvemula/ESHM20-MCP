"""
sensitivity.py — Epistemic & site sensitivity analysis for ESHM20 hazard and
ESRM20 risk.

Motivation
----------
The classical PSHA results returned by the engine are point estimates from
a particular logic-tree subset, a topographic-slope Vs30 proxy, and a single
building taxonomy. Real engineering decisions require understanding
*which* of those choices most affects the answer.

This module sweeps four axes and reports the resulting variation in
PGA at 475 yr, in Sa(T*) at the conditioning period, and (optionally) in
the structural Average Annual Loss:

  1. Source-model branches (n_asm, n_fsm)
        — propagates epistemic uncertainty in the ESHM20 area/fault LT
  2. Ground-motion-model (gmpe_mode)
        — central branch vs 3-branch Gauss-Hermite average
  3. Site Vs30
        — ±50 % around the USGS topographic-slope estimate
  4. Building taxonomy
        — neighbouring GEM building classes (only when a building_type
          is supplied and the user requests it)

Outputs
-------
For each axis, the workflow returns:
  - the parameter values tried;
  - the absolute PGA_475, Sa(T*)_475, and AAL_ratio at every value;
  - the absolute (max – min) and relative range with respect to the
    baseline value (the tornado-diagram metric);
  - a "dominant axis" ranking by relative range so the analyst sees which
    epistemic source actually drives the variability at this site.

Where possible (Vs30, building-type), the sweep reuses cached hazard
curves at the same site via the L0 SessionStore — only the vulnerability
convolution reruns. The (n_asm, n_fsm) and gmpe_mode axes do require
fresh PSHA passes because they change the cache key.

The output is JSON-serialisable so the MCP tool can return it directly.

Public API
----------
SensitivityAnalyzer.run(args) → dict
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# Default sweep ranges. Each entry is a list of (n_asm, n_fsm) tuples or
# gmpe_mode strings — they are the axes that change the cache key and
# therefore force fresh PSHA. Keep the lists short to bound the total
# runtime: with three (asm, fsm) and two gmpe_mode values, a cold-cache
# sweep at one site takes ~5-8 min on one core.
DEFAULT_ASM_FSM_GRID = [(1, 1), (3, 2), (5, 3)]
DEFAULT_GMPE_MODES   = ["1", "3"]

# Vs30 multipliers around the USGS baseline.
DEFAULT_VS30_FACTORS = [0.5, 1.0, 1.5]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _safe_rel_range(values: list[float], baseline: float) -> Optional[float]:
    """Return (max - min) / |baseline| as a relative range; None if baseline=0."""
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals or baseline is None or not np.isfinite(baseline) or baseline == 0:
        return None
    return (max(vals) - min(vals)) / abs(baseline)


def _abs_range(values: list[float]) -> Optional[float]:
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None
    return max(vals) - min(vals)


# Default brackets of GEM aliases used when the user does NOT supply an
# explicit `taxonomy_alternatives` list. Each bracket reflects a plausible
# epistemic uncertainty in building classification at the same site.
_TAXONOMY_BRACKETS = {
    "RC_lowrise"      : ["RC_lowrise",  "RC_midrise",   "masonry_confined"],
    "RC_midrise"      : ["RC_lowrise",  "RC_midrise",   "RC_highrise"],
    "RC_highrise"     : ["RC_midrise",  "RC_highrise",  "steel_moment"],
    "masonry_unreinf" : ["masonry_unreinf", "masonry_confined", "RC_lowrise"],
    "masonry_confined": ["masonry_unreinf", "masonry_confined", "RC_lowrise"],
    "steel_moment"    : ["RC_midrise",  "steel_moment", "RC_highrise"],
    "wood_light"      : ["wood_light",  "masonry_confined", "RC_lowrise"],
}


def _normalise_alias(s: str) -> str:
    """Tolerant lookup key: strip underscores/hyphens/spaces, lowercase.

    So 'RC_mid_rise', 'rc-midrise', 'RC midrise', 'RCMIDRISE' all collide
    onto the same bracket key 'rcmidrise'.
    """
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


# Pre-compute the normalised lookup for fast O(1) match.
_TAXONOMY_BRACKETS_NORM = {_normalise_alias(k): v for k, v in _TAXONOMY_BRACKETS.items()}


def _bracket_for(building_type: str) -> list[str]:
    """Return the alternatives bracket for a building alias, tolerant of
    common spelling variants. Falls back to the input if nothing matches."""
    return _TAXONOMY_BRACKETS_NORM.get(_normalise_alias(building_type),
                                        [building_type])


# ----------------------------------------------------------------------
# Sensitivity workflow
# ----------------------------------------------------------------------

class SensitivityAnalyzer:
    """
    Run a small parametric sweep around a user-defined baseline and report
    how the PGA, Sa(T*), and AAL respond to each axis.

    The orchestrator deliberately re-uses the existing kernel and domain
    layer so its results are bit-identical to what the user would obtain
    by running the same arguments one at a time through the existing
    tools — this is a transparency feature, not a separate model.
    """

    def run(self, args: dict) -> dict:
        # Local imports to keep cold start fast
        from domain_layer import _resolve_site_and_vs30
        from hazard_kernel import kernel
        from psha_engine    import hazard_to_level
        from vulnerability  import (
            compute_risk_from_hazard, get_fragility, resolve_taxonomy,
        )
        from config         import VS30_BEDROCK, PGA_LEVELS, get_sa_levels
        from openquake.hazardlib.imt import PGA as OQ_PGA, SA as OQ_SA
        import re

        lat, lon, site_name, loc_src, vs30_usgs, site_class, err = _resolve_site_and_vs30(args)
        if err:
            return {"success": False, "error": err}
        assert (lat is not None and lon is not None
                and vs30_usgs is not None and site_class is not None
                and loc_src is not None)

        return_period   = float(args.get("return_period", 475))
        building_type   = args.get("building_type",  "RC_mid_rise")
        replacement_cost = args.get("replacement_cost")
        include_axes    = args.get("axes", ["source_model", "gmpe", "vs30", "building"])
        if isinstance(include_axes, str):
            include_axes = [a.strip() for a in include_axes.split(",") if a.strip()]
        include_aal = bool(args.get("include_aal", True))

        # Configurable grids — accept either native python lists OR
        # comma/semicolon-separated strings (MCP-friendly).
        asm_fsm_grid = args.get("asm_fsm_grid") or DEFAULT_ASM_FSM_GRID
        gmpe_modes   = args.get("gmpe_modes")   or DEFAULT_GMPE_MODES
        vs30_factors = args.get("vs30_factors") or DEFAULT_VS30_FACTORS

        if isinstance(asm_fsm_grid, str):
            # "1,1;3,2;5,3"  →  [(1,1),(3,2),(5,3)]
            pairs = [p.strip() for p in asm_fsm_grid.split(";") if p.strip()]
            asm_fsm_grid = [tuple(int(x.strip()) for x in p.split(",")) for p in pairs]
        elif isinstance(asm_fsm_grid, list) and asm_fsm_grid and isinstance(asm_fsm_grid[0], list):
            asm_fsm_grid = [tuple(p) for p in asm_fsm_grid]
        if "asm_fsm_grid_default" in args:
            asm_fsm_grid = DEFAULT_ASM_FSM_GRID

        if isinstance(gmpe_modes, str):
            gmpe_modes = [m.strip() for m in gmpe_modes.split(",") if m.strip()]

        if isinstance(vs30_factors, str):
            vs30_factors = [float(v.strip()) for v in vs30_factors.split(",") if v.strip()]

        taxonomy_aliases = args.get("taxonomy_alternatives")
        if isinstance(taxonomy_aliases, str):
            taxonomy_aliases = [t.strip() for t in taxonomy_aliases.split(",") if t.strip()]
        if not taxonomy_aliases:
            taxonomy_aliases = _bracket_for(building_type)
        # Always include the baseline so its slot in the building-axis
        # output is comparable to the alternatives.
        if building_type and building_type not in taxonomy_aliases:
            taxonomy_aliases = [building_type] + list(taxonomy_aliases)

        logger.info(
            f"Sensitivity: {site_name}  Vs30_USGS={vs30_usgs:.0f}  "
            f"baseline_building={building_type}  axes={include_axes}"
        )

        # IMT used by the building's fragility (so Sa(T*) is meaningful)
        baseline_taxonomy = resolve_taxonomy(building_type)
        imt_used, _       = get_fragility(baseline_taxonomy)
        imt_used = str(imt_used)
        m_sa = re.search(r"SA\(([\d.]+)\)", imt_used)
        if m_sa:
            T_star  = float(m_sa.group(1))
            sa_key  = str(OQ_SA(T_star))
            sa_levels_T = get_sa_levels(T_star)
        else:
            T_star  = 0.0
            sa_key  = str(OQ_PGA())
            sa_levels_T = PGA_LEVELS

        # ---- Baseline run -------------------------------------------------
        baseline = self._single_point(
            kernel=kernel, lat=lat, lon=lon, vs30=vs30_usgs,
            n_asm=None, n_fsm=None, gmpe_mode=None,
            return_period=return_period,
            building_type=building_type,
            replacement_cost=replacement_cost,
            sa_key=sa_key, sa_levels_T=sa_levels_T,
            include_aal=include_aal,
            hazard_to_level=hazard_to_level,
            compute_risk_from_hazard=compute_risk_from_hazard,
            resolve_taxonomy=resolve_taxonomy,
            PGA_LEVELS=PGA_LEVELS,
            OQ_PGA=OQ_PGA,
        )

        if not baseline.get("success"):
            return {
                "success": False,
                "error"  : f"Baseline run failed: {baseline.get('error', 'unknown')}",
                "baseline": baseline,
            }

        # ---- Axis sweeps -------------------------------------------------
        results: dict = {
            "success"             : True,
            "site"                : {
                "name"          : site_name,
                "latitude"      : round(lat, 4),
                "longitude"     : round(lon, 4),
                "Vs30_USGS_m_s" : round(float(vs30_usgs), 1),
                "EC8_site_class": site_class,
                "geocode_source": loc_src,
            },
            "return_period_yr"    : return_period,
            "conditioning_period_s": T_star,
            "baseline_building"   : building_type,
            "baseline"            : baseline,
            "axes"                : {},
        }

        if "source_model" in include_axes:
            logger.info("Sensitivity: source-model axis ...")
            results["axes"]["source_model"] = self._sweep_source_model(
                kernel, lat, lon, vs30_usgs,
                asm_fsm_grid, return_period,
                building_type, replacement_cost,
                sa_key, sa_levels_T, include_aal,
                hazard_to_level, compute_risk_from_hazard,
                resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline,
            )

        if "gmpe" in include_axes:
            logger.info("Sensitivity: GMPE-mode axis ...")
            results["axes"]["gmpe"] = self._sweep_gmpe(
                kernel, lat, lon, vs30_usgs,
                gmpe_modes, return_period,
                building_type, replacement_cost,
                sa_key, sa_levels_T, include_aal,
                hazard_to_level, compute_risk_from_hazard,
                resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline,
            )

        if "vs30" in include_axes:
            logger.info("Sensitivity: Vs30 axis ...")
            results["axes"]["vs30"] = self._sweep_vs30(
                kernel, lat, lon, vs30_usgs,
                vs30_factors, return_period,
                building_type, replacement_cost,
                sa_key, sa_levels_T, include_aal,
                hazard_to_level, compute_risk_from_hazard,
                resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline,
            )

        if "building" in include_axes:
            logger.info("Sensitivity: building-taxonomy axis ...")
            results["axes"]["building"] = self._sweep_building(
                kernel, lat, lon, vs30_usgs,
                taxonomy_aliases, return_period,
                replacement_cost,
                sa_key, sa_levels_T, include_aal,
                hazard_to_level, compute_risk_from_hazard,
                resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline,
                get_fragility=get_fragility, get_sa_levels=get_sa_levels,
                OQ_SA=OQ_SA, sa_key_re=re,
            )

        # ---- Dominant axis ranking --------------------------------------
        ranking = []
        for axis_name, axis_data in results["axes"].items():
            if not axis_data.get("success"):
                continue
            ranking.append({
                "axis"             : axis_name,
                "PGA_rel_range"    : axis_data.get("PGA_surf_rel_range"),
                "SaT_rel_range"    : axis_data.get("SaT_surf_rel_range"),
                "AAL_rel_range"    : axis_data.get("AAL_rel_range"),
                "PGA_abs_range"    : axis_data.get("PGA_surf_abs_range"),
                "AAL_abs_range"    : axis_data.get("AAL_abs_range"),
            })
        # Rank by max(PGA_rel_range, AAL_rel_range)
        def _rk_key(r):
            v = [r.get("PGA_rel_range"), r.get("AAL_rel_range")]
            v = [x for x in v if x is not None]
            return max(v) if v else -1.0
        ranking.sort(key=_rk_key, reverse=True)
        results["dominant_axis_ranking"] = ranking
        results["interpretation"] = self._interpret(ranking, baseline, site_name, building_type)
        return results

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _single_point(self, *, kernel, lat, lon, vs30,
                      n_asm, n_fsm, gmpe_mode,
                      return_period, building_type, replacement_cost,
                      sa_key, sa_levels_T,
                      include_aal,
                      hazard_to_level, compute_risk_from_hazard,
                      resolve_taxonomy, PGA_LEVELS, OQ_PGA):
        """One PSHA + risk evaluation; returns scalars for the tornado axes."""
        try:
            hc = kernel.compute_hazard_curve(
                lat, lon, vs30=vs30, imts=["PGA", "SA"],
                n_asm=n_asm, n_fsm=n_fsm, gmpe_mode=gmpe_mode,
            )
        except Exception as e:
            return {"success": False, "error": f"PSHA failed: {e}"}
        try:
            hc_rock = kernel.compute_hazard_curve(
                lat, lon, vs30=800.0, imts=["PGA", "SA"],
                n_asm=n_asm, n_fsm=n_fsm, gmpe_mode=gmpe_mode,
            )
        except Exception as e:
            return {"success": False, "error": f"Bedrock PSHA failed: {e}"}

        pga_rates_surf = hc.hcurves.get(str(OQ_PGA()))
        pga_rates_rock = hc_rock.hcurves.get(str(OQ_PGA()))
        sa_rates       = hc.hcurves.get(sa_key)

        pga_surf = (hazard_to_level(pga_rates_surf, return_period, levels=PGA_LEVELS)
                    if pga_rates_surf is not None else None)
        pga_rock = (hazard_to_level(pga_rates_rock, return_period, levels=PGA_LEVELS)
                    if pga_rates_rock is not None else None)
        sa_T_surf = (hazard_to_level(sa_rates, return_period, levels=sa_levels_T)
                     if sa_rates is not None else None)

        out = {
            "success" : True,
            "PGA_rock_g" : (round(float(pga_rock), 5) if pga_rock is not None else None),
            "PGA_surf_g" : (round(float(pga_surf), 5) if pga_surf is not None else None),
            "SaT_surf_g" : (round(float(sa_T_surf), 5) if sa_T_surf is not None else None),
            "n_used"     : int(hc.n_used),
            "n_total"    : int(hc.n_total),
            "from_cache" : bool(hc.from_cache),
        }
        if include_aal:
            try:
                taxonomy = resolve_taxonomy(building_type)
                risk = compute_risk_from_hazard(
                    hc.hcurves, taxonomy,
                    replacement_cost=replacement_cost,
                    return_periods=[475],
                    loss_type="structural",
                )
                out["AAL_ratio"] = float(risk["AAL_ratio"])
                if replacement_cost is not None and risk.get("AAL_currency") is not None:
                    out["AAL_currency"] = float(risk["AAL_currency"])
            except Exception as e:
                out["AAL_error"] = str(e)
                out["AAL_ratio"] = None
        return out

    def _sweep_source_model(self, kernel, lat, lon, vs30, grid,
                            return_period, building_type, replacement_cost,
                            sa_key, sa_levels_T, include_aal,
                            hazard_to_level, compute_risk_from_hazard,
                            resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline):
        values = []
        for n_asm, n_fsm in grid:
            point = self._single_point(
                kernel=kernel, lat=lat, lon=lon, vs30=vs30,
                n_asm=int(n_asm), n_fsm=int(n_fsm), gmpe_mode=None,
                return_period=return_period,
                building_type=building_type,
                replacement_cost=replacement_cost,
                sa_key=sa_key, sa_levels_T=sa_levels_T,
                include_aal=include_aal,
                hazard_to_level=hazard_to_level,
                compute_risk_from_hazard=compute_risk_from_hazard,
                resolve_taxonomy=resolve_taxonomy,
                PGA_LEVELS=PGA_LEVELS, OQ_PGA=OQ_PGA,
            )
            point["n_asm"] = int(n_asm)
            point["n_fsm"] = int(n_fsm)
            values.append(point)
        return self._aggregate(values, baseline, axis_label="source_model")

    def _sweep_gmpe(self, kernel, lat, lon, vs30, modes,
                    return_period, building_type, replacement_cost,
                    sa_key, sa_levels_T, include_aal,
                    hazard_to_level, compute_risk_from_hazard,
                    resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline):
        values = []
        for m in modes:
            point = self._single_point(
                kernel=kernel, lat=lat, lon=lon, vs30=vs30,
                n_asm=None, n_fsm=None, gmpe_mode=str(m),
                return_period=return_period,
                building_type=building_type,
                replacement_cost=replacement_cost,
                sa_key=sa_key, sa_levels_T=sa_levels_T,
                include_aal=include_aal,
                hazard_to_level=hazard_to_level,
                compute_risk_from_hazard=compute_risk_from_hazard,
                resolve_taxonomy=resolve_taxonomy,
                PGA_LEVELS=PGA_LEVELS, OQ_PGA=OQ_PGA,
            )
            point["gmpe_mode"] = str(m)
            values.append(point)
        return self._aggregate(values, baseline, axis_label="gmpe")

    def _sweep_vs30(self, kernel, lat, lon, vs30_base, factors,
                    return_period, building_type, replacement_cost,
                    sa_key, sa_levels_T, include_aal,
                    hazard_to_level, compute_risk_from_hazard,
                    resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline):
        values = []
        for f in factors:
            vs30_trial = max(80.0, float(vs30_base) * float(f))
            point = self._single_point(
                kernel=kernel, lat=lat, lon=lon, vs30=vs30_trial,
                n_asm=None, n_fsm=None, gmpe_mode=None,
                return_period=return_period,
                building_type=building_type,
                replacement_cost=replacement_cost,
                sa_key=sa_key, sa_levels_T=sa_levels_T,
                include_aal=include_aal,
                hazard_to_level=hazard_to_level,
                compute_risk_from_hazard=compute_risk_from_hazard,
                resolve_taxonomy=resolve_taxonomy,
                PGA_LEVELS=PGA_LEVELS, OQ_PGA=OQ_PGA,
            )
            point["vs30_factor"] = float(f)
            point["Vs30_m_s"]    = round(float(vs30_trial), 1)
            values.append(point)
        return self._aggregate(values, baseline, axis_label="vs30")

    def _sweep_building(self, kernel, lat, lon, vs30, aliases,
                        return_period, replacement_cost,
                        sa_key_baseline, sa_levels_T_baseline, include_aal,
                        hazard_to_level, compute_risk_from_hazard,
                        resolve_taxonomy, PGA_LEVELS, OQ_PGA, baseline,
                        get_fragility, get_sa_levels, OQ_SA, sa_key_re):
        # Hazard is constant across building choices — single PSHA call
        try:
            hc = kernel.compute_hazard_curve(
                lat, lon, vs30=vs30, imts=["PGA", "SA"],
            )
        except Exception as e:
            return {"success": False, "error": f"PSHA failed: {e}",
                    "axis": "building"}

        try:
            hc_rock = kernel.compute_hazard_curve(
                lat, lon, vs30=800.0, imts=["PGA", "SA"],
            )
        except Exception as e:
            return {"success": False, "error": f"Bedrock PSHA failed: {e}",
                    "axis": "building"}

        pga_surf = hazard_to_level(
            hc.hcurves.get(str(OQ_PGA())), return_period, levels=PGA_LEVELS,
        )
        pga_rock = hazard_to_level(
            hc_rock.hcurves.get(str(OQ_PGA())), return_period, levels=PGA_LEVELS,
        )

        values = []
        for alias in aliases:
            try:
                taxonomy = resolve_taxonomy(alias)
            except Exception as e:
                values.append({"building_type": alias, "success": False, "error": str(e)})
                continue
            try:
                imt_used, _ = get_fragility(taxonomy)
                imt_used = str(imt_used)
                m_sa = sa_key_re.search(r"SA\(([\d.]+)\)", imt_used)
                if m_sa:
                    T_star_b = float(m_sa.group(1))
                    sa_key_b = str(OQ_SA(T_star_b))
                    sa_levels_T_b = get_sa_levels(T_star_b)
                else:
                    T_star_b      = 0.0
                    sa_key_b      = str(OQ_PGA())
                    sa_levels_T_b = PGA_LEVELS
                sa_rates_b = hc.hcurves.get(sa_key_b)
                sa_T_surf  = (hazard_to_level(sa_rates_b, return_period, levels=sa_levels_T_b)
                              if sa_rates_b is not None else None)
                aal_ratio  = None
                aal_currency = None
                if include_aal:
                    risk = compute_risk_from_hazard(
                        hc.hcurves, taxonomy,
                        replacement_cost=replacement_cost,
                        return_periods=[475], loss_type="structural",
                    )
                    aal_ratio = float(risk["AAL_ratio"])
                    if replacement_cost is not None and risk.get("AAL_currency") is not None:
                        aal_currency = float(risk["AAL_currency"])

                values.append({
                    "building_type" : alias,
                    "taxonomy_GEM"  : taxonomy,
                    "T_star_s"      : T_star_b,
                    "PGA_rock_g"    : round(float(pga_rock), 5),
                    "PGA_surf_g"    : round(float(pga_surf), 5),
                    "SaT_surf_g"    : (round(float(sa_T_surf), 5)
                                       if sa_T_surf is not None else None),
                    "AAL_ratio"     : aal_ratio,
                    "AAL_currency"  : aal_currency,
                    "success"       : True,
                })
            except Exception as e:
                values.append({"building_type": alias, "success": False, "error": str(e)})
        return self._aggregate(values, baseline, axis_label="building")

    @staticmethod
    def _aggregate(values: list[dict], baseline: dict, axis_label: str) -> dict:
        pga_s = [v.get("PGA_surf_g") for v in values if v.get("success")]
        saT_s = [v.get("SaT_surf_g") for v in values if v.get("success")]
        aal   = [v.get("AAL_ratio")  for v in values if v.get("success")]
        return {
            "axis"               : axis_label,
            "success"            : any(v.get("success") for v in values),
            "values"             : values,
            "baseline_PGA_surf_g": baseline.get("PGA_surf_g"),
            "baseline_SaT_surf_g": baseline.get("SaT_surf_g"),
            "baseline_AAL_ratio" : baseline.get("AAL_ratio"),
            "PGA_surf_min"       : (min(pga_s) if pga_s else None),
            "PGA_surf_max"       : (max(pga_s) if pga_s else None),
            "PGA_surf_abs_range" : _abs_range(pga_s),
            "PGA_surf_rel_range" : _safe_rel_range(pga_s, baseline.get("PGA_surf_g")),
            "SaT_surf_min"       : (min(saT_s) if saT_s else None),
            "SaT_surf_max"       : (max(saT_s) if saT_s else None),
            "SaT_surf_abs_range" : _abs_range(saT_s),
            "SaT_surf_rel_range" : _safe_rel_range(saT_s, baseline.get("SaT_surf_g")),
            "AAL_min"            : (min(aal) if aal else None),
            "AAL_max"            : (max(aal) if aal else None),
            "AAL_abs_range"      : _abs_range(aal),
            "AAL_rel_range"      : _safe_rel_range(aal, baseline.get("AAL_ratio")),
        }

    @staticmethod
    def _interpret(ranking: list[dict], baseline: dict, site_name: str, building_type: str) -> str:
        if not ranking:
            return "No axes ran successfully — cannot rank."
        lead = ranking[0]
        msg = (
            f"At {site_name} ({building_type}), the dominant epistemic axis is "
            f"'{lead['axis']}' with a PGA relative range of "
            f"{lead.get('PGA_rel_range') if lead.get('PGA_rel_range') is not None else 'n/a'}"
        )
        if lead.get("AAL_rel_range") is not None:
            msg += f" and an AAL relative range of {lead.get('AAL_rel_range'):.2f}"
        msg += (
            f". Baseline PGA_surf={baseline.get('PGA_surf_g')} g, "
            f"AAL_ratio={baseline.get('AAL_ratio')}. "
            "Larger relative ranges indicate that the corresponding "
            "uncertainty source contributes more to the spread of the "
            "engineering outputs at this site."
        )
        return msg


# Module-level singleton
sensitivity_analyzer = SensitivityAnalyzer()
