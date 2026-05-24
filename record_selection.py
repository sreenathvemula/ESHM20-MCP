"""
record_selection.py — Conditional-Spectrum ground motion record selection.

Implements the algorithm of Baker & Lee (2018), itself an evolution of
Jayaram, Lin & Baker (2011):

    Baker JW, Lee C (2018) An Improved Algorithm for Selecting Ground Motions
    to Match a Conditional Spectrum. Journal of Earthquake Engineering 22(4),
    708–723.

    Jayaram N, Lin T, Baker JW (2011) A Computationally Efficient Ground
    Motion Selection Algorithm for Matching a Target Response Spectrum Mean
    and Variance. Earthquake Spectra 27(3), 797–815.

Algorithm — three stages
------------------------
1. simulate_spectra(target_mean, target_cov, n_GM, n_trials, seed)
   Draw n_GM samples via Latin-Hypercube sampling from the multivariate
   normal target N(meanReq, covReq) (matches MATLAB's ``lhsnorm``), repeat
   n_trials times, and keep the trial that minimises
       weights[0]·||meanErr||² + weights[1]·||stdErr||² + weights[2]·||skewErr||²
   where ``stdErr`` uses the sample std (ddof=1) per MATLAB's default.

2. find_ground_motions(simulated, sampleBig, T_cond_idx, isScaled,
                       max_scale)
   For each simulated spectrum, find the database record minimising the
   sum-squared deviation of log-spectra at the target periods, applying a
   per-record scale factor (optionally).

3. optimize_ground_motions(selected, sampleBig, target_mean, target_std,
                           n_loop)
   Greedy refinement: for each record in the selected set, try replacing
   it with every other allowable candidate (within scale-factor bounds)
   and pick the replacement that minimises the weighted (mean, std)
   error. Early termination uses Baker's ``within_tolerance`` check
   (max percent error in median and σ below ``tol_pct``).  Repeat up to
   ``n_loop`` passes.

Inputs are taken from the CMS produced by ``compute_cms()``:
    target_mean = ln(CMS_Sa_g)     at the target periods
    target_cov  = CMS conditional covariance matrix (positive semi-definite)
    target_std  = sqrt(diag(target_cov))

The ``sampleBig`` matrix is built from the ESM per-event flatfiles (in g,
not cm/s²) via ``esm_client.extract_log_sa_matrix``.

Public API
----------
RecordSelector
    .select(targets, sampleBig, T_cond_idx, ...)  -> SelectionResult
SelectionResult.to_dict(), .summary_dataframe(), .ground_motion_summary
write_selection_to_textfile(result, df_records, ...) → writes a download list
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Data containers
# ----------------------------------------------------------------------

@dataclass
class TargetSpectrum:
    """Inputs that come from compute_cms()."""
    periods:     np.ndarray   # shape (n_T,) target periods in seconds
    mean_lnSa:   np.ndarray   # shape (n_T,) natural log mean Sa (g) at target periods
    cov_lnSa:    np.ndarray   # shape (n_T, n_T) conditional covariance matrix
    std_lnSa:    np.ndarray   # shape (n_T,) sqrt(diag(cov_lnSa))
    T_cond:      float        # conditioning period (s)
    sa_cond_g:   float        # target Sa at T_cond (g)
    cond:        bool = True  # conditional (True) or unconditional (False)


@dataclass
class SelectionResult:
    """Output of one RecordSelector.select() call."""
    record_indices:      np.ndarray   # shape (n_GM,) row indices into sampleBig
    scale_factors:       np.ndarray   # shape (n_GM,) linear scale factors
    log_sa_selected:     np.ndarray   # shape (n_GM, n_T) ln(Sa_record × scale)
    target:              TargetSpectrum
    iterations:          int
    final_mean_lnSa:     np.ndarray
    final_std_lnSa:      np.ndarray
    mean_error_norm:     float
    std_error_norm:      float
    stage:               str   = "optimised"
    seed:                int   = 0

    def to_dict(self) -> dict:
        return {
            "n_records"        : int(len(self.record_indices)),
            "record_indices"   : self.record_indices.tolist(),
            "scale_factors"    : [round(float(s), 4) for s in self.scale_factors],
            "target_periods_s" : [round(float(t), 4) for t in self.target.periods],
            "target_mean_Sa_g" : [round(float(np.exp(m)), 6) for m in self.target.mean_lnSa],
            "target_std_lnSa"  : [round(float(s), 4) for s in self.target.std_lnSa],
            "selected_mean_Sa_g": [round(float(np.exp(m)), 6) for m in self.final_mean_lnSa],
            "selected_std_lnSa": [round(float(s), 4) for s in self.final_std_lnSa],
            "mean_error_norm"  : round(float(self.mean_error_norm),  5),
            "std_error_norm"   : round(float(self.std_error_norm),   5),
            "iterations"       : int(self.iterations),
            "T_cond_s"         : round(float(self.target.T_cond), 4),
            "target_Sa_Tcond_g": round(float(self.target.sa_cond_g), 6),
            "conditional"      : bool(self.target.cond),
            "stage"            : str(self.stage),
            "seed"              : int(self.seed),
        }


# ----------------------------------------------------------------------
# Numerical helpers
# ----------------------------------------------------------------------

def _nearest_psd(A: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Project a symmetric matrix onto the nearest positive-semi-definite cone.

    Higham (1988) one-pass approximation: symmetrise, eigen-decompose,
    clip negative eigenvalues to zero, reconstruct. Tiny diagonal jitter
    is added so the Cholesky factorisation used by the simulator succeeds.
    """
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    w_clip = np.clip(w, eps, None)
    A_psd = (V * w_clip) @ V.T
    A_psd = 0.5 * (A_psd + A_psd.T)
    return A_psd


def _mvn_sample(mean: np.ndarray, cov: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw n samples from N(mean, cov), forcing cov PSD if needed."""
    cov_psd = _nearest_psd(cov)
    return rng.multivariate_normal(mean, cov_psd, size=n, check_valid="ignore")


def _lhsnorm(mean: np.ndarray, cov: np.ndarray, n: int,
             rng: np.random.Generator) -> np.ndarray:
    """Latin-Hypercube sampling from a multivariate normal — Python port of
    MATLAB's ``lhsnorm`` used in Baker's ``simulate_spectra.m``.

    1. Build n stratified samples per dimension via random permutations + jitter.
    2. Map through Φ⁻¹ to get standard normal LHS samples.
    3. Decorrelate against empirical correlation, then impose the target
       covariance via Cholesky (or eigendecomp fallback for PSD-only cov).
    """
    from scipy.stats import norm as _norm  # local import to keep numpy as the only hard dep
    n, d = int(n), mean.size
    U = np.zeros((n, d))
    for k in range(d):
        perm = rng.permutation(n)
        U[:, k] = (perm + rng.random(n)) / n
    Z = _norm.ppf(U)
    Z = Z - Z.mean(axis=0)
    emp_cov = np.cov(Z, rowvar=False, ddof=0) + 1e-12 * np.eye(d)
    try:
        Lc = np.linalg.cholesky(emp_cov)
        Z = np.linalg.solve(Lc, Z.T).T
    except np.linalg.LinAlgError:
        pass
    cov_psd = _nearest_psd(cov)
    w, V = np.linalg.eigh(cov_psd)
    w = np.clip(w, 1e-12, None)
    L_target = V @ np.diag(np.sqrt(w))
    return (Z @ L_target.T) + mean


def _sample_skewness(X: np.ndarray) -> np.ndarray:
    """Sample skewness along axis 0 (per-column). MATLAB skewness(...,1) flag."""
    m = X.mean(axis=0)
    Xc = X - m
    s2 = (Xc ** 2).mean(axis=0)
    s = np.sqrt(s2)
    s_safe = np.where(s > 0, s, 1.0)
    return (Xc ** 3).mean(axis=0) / (s_safe ** 3)


# ----------------------------------------------------------------------
# Stage 1 — simulate spectra
# ----------------------------------------------------------------------

def simulate_spectra(
    target:    TargetSpectrum,
    n_GM:      int,
    n_trials:  int = 20,
    weights:   tuple[float, float, float] = (1.0, 2.0, 0.3),
    seed:      int = 0,
    use_lhs:   bool = True,
) -> tuple[np.ndarray, dict]:
    """
    Return the simulated log-spectra trial (n_GM × n_T) that best matches
    the target mean, std and zero skewness.

    Matches Baker & Lee (2018) ``simulate_spectra.m`` when ``use_lhs=True``
    (Latin-Hypercube sampling via :func:`_lhsnorm`) and ``ddof=1`` in the
    std-error term (MATLAB's default).
    """
    rng = np.random.default_rng(seed if seed != 0 else None)
    sampler = _lhsnorm if use_lhs else _mvn_sample
    best_err = np.inf
    best_sample: Optional[np.ndarray] = None
    diag_stdevs = target.std_lnSa
    for k in range(n_trials):
        sample_ln = sampler(target.mean_lnSa, target.cov_lnSa, n_GM, rng)
        err_mean = sample_ln.mean(axis=0)              - target.mean_lnSa
        err_std  = sample_ln.std(axis=0, ddof=1)       - diag_stdevs   # MATLAB std() default
        err_skew = _sample_skewness(sample_ln)         # target skewness = 0
        total = (weights[0] * (err_mean ** 2).sum()
               + weights[1] * (err_std  ** 2).sum()
               + weights[2] * (err_skew ** 2).sum())
        if total < best_err:
            best_err = total
            best_sample = sample_ln
    assert best_sample is not None
    info = {"best_total_err": float(best_err), "n_trials": int(n_trials),
            "sampler": "lhsnorm" if use_lhs else "mvn"}
    return best_sample, info


# ----------------------------------------------------------------------
# Stage 2 — find best database record per simulated spectrum
# ----------------------------------------------------------------------

def find_ground_motions(
    simulated_ln:  np.ndarray,
    sampleBig_ln:  np.ndarray,
    T_cond_idx:    Optional[int],
    is_scaled:     bool,
    max_scale:     float,
    allowed_mask:  Optional[np.ndarray] = None,
    sa_cond_target_g: Optional[float] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For each simulated spectrum (row of simulated_ln), pick the database
    record minimising the sum-squared error in log space (with optional
    record-specific scale).

    Returns
    -------
    rec_ids       : (n_GM,) int indices into sampleBig
    scale_factors : (n_GM,) per-record scale factors (linear, not log)
    selected_ln   : (n_GM, n_T) log-spectra of selected, scaled records
    """
    n_GM, n_T   = simulated_ln.shape
    n_big       = sampleBig_ln.shape[0]
    rec_ids     = np.full(n_GM, -1, dtype=int)
    scale_facs  = np.ones(n_GM)
    selected_ln = np.zeros((n_GM, n_T))
    big_sa      = np.exp(sampleBig_ln)

    base_allowed = (
        np.ones(n_big, dtype=bool)
        if allowed_mask is None else np.asarray(allowed_mask, dtype=bool).copy()
    )

    for i in range(n_GM):
        sim_ln = simulated_ln[i]            # (n_T,)
        sim_sa = np.exp(sim_ln)

        if is_scaled:
            if T_cond_idx is not None:
                if sa_cond_target_g is not None:
                    scale = sa_cond_target_g / big_sa[:, T_cond_idx]
                else:
                    # Match this simulated spectrum's value at T_cond
                    scale = sim_sa[T_cond_idx] / big_sa[:, T_cond_idx]
            else:
                # Unconditional: regression-based scale per Jayaram 2011 eq (3)
                num = (big_sa * sim_sa[np.newaxis, :]).sum(axis=1)
                den = (big_sa ** 2).sum(axis=1)
                scale = num / np.maximum(den, 1e-30)
        else:
            scale = np.ones(n_big)

        # Error: sum((log(big*scale) - log(sim))^2)
        log_scale = np.log(np.maximum(scale, 1e-30))
        err = ((sampleBig_ln + log_scale[:, np.newaxis] - sim_ln[np.newaxis, :]) ** 2).sum(axis=1)

        # Exclude disallowed records and previously selected
        mask = base_allowed & (scale > 0) & (scale <= max_scale)
        if i > 0:
            mask[rec_ids[:i][rec_ids[:i] >= 0]] = False
        err = np.where(mask, err, np.inf)
        if not np.isfinite(err).any():
            raise RuntimeError(
                f"No allowable database record for simulated spectrum #{i+1}; "
                "loosen Mag/Rjb/Vs30 filters or raise max_scale."
            )
        j = int(np.argmin(err))
        rec_ids[i]    = j
        scale_facs[i] = scale[j]
        selected_ln[i] = sampleBig_ln[j] + log_scale[j]
    return rec_ids, scale_facs, selected_ln


# ----------------------------------------------------------------------
# Stage 3 — greedy optimisation
# ----------------------------------------------------------------------

def _spectrum_error(
    mean_lnSa:    np.ndarray,
    std_lnSa:     np.ndarray,
    target_mean:  np.ndarray,
    target_std:   np.ndarray,
    weights:      tuple[float, float],
) -> float:
    return (
        weights[0] * ((mean_lnSa - target_mean) ** 2).sum()
      + weights[1] * ((std_lnSa  - target_std)  ** 2).sum()
    )


def _baker_uncond_scale_grid(
    sampleBig_ln: np.ndarray,
    sampleSmall_ln: np.ndarray,
    target_mean: np.ndarray,
    target_std:  np.ndarray,
    weights:     tuple[float, float],
    max_scale:   float,
    scale_step:  float = 0.1,
) -> np.ndarray:
    """Per-candidate scale factor for the unconditional + scaled branch of
    Baker's ``optimize_ground_motions.m`` — a grid search over scales
    [0.1, 0.2, ..., max_scale] that minimises the SSE of (mean, σ) error
    when each candidate is appended to ``sampleSmall_ln``.

    Returns
    -------
    scale_fac : (n_big,) best scale per candidate (linear).
    """
    scales = np.arange(scale_step, max_scale + 0.5 * scale_step, scale_step)
    n_big = sampleBig_ln.shape[0]
    n_act = sampleSmall_ln.shape[0]
    n_tot = n_act + 1
    if n_act == 0:
        m_act = np.zeros(sampleBig_ln.shape[1])
        s2_act = np.zeros(sampleBig_ln.shape[1])
    else:
        m_act = sampleSmall_ln.mean(axis=0)
        s2_act = ((sampleSmall_ln - m_act) ** 2).sum(axis=0)  # Σ(x_k - m_act)^2

    best_scale = np.full(n_big, scales[0])
    best_dev = np.full(n_big, np.inf)
    for s in scales:
        cand = sampleBig_ln + np.log(s)                              # (n_big, n_T)
        test_mean = (m_act * n_act + cand) / n_tot                    # (n_big, n_T)
        # Σ (x_k - test_mean)^2 = s2_act + n_act * (m_act - test_mean)^2 + (cand - test_mean)^2
        sum_sq = (s2_act
                  + n_act * (m_act - test_mean) ** 2
                  + (cand - test_mean) ** 2)
        # MATLAB compute_scale_factor uses 1/(nGM-1) — sample variance
        var_part = sum_sq / max(n_tot - 1, 1)
        std_part = np.sqrt(np.maximum(var_part, 0.0))
        dev_mean = test_mean - target_mean
        dev_sig = std_part - target_std
        dev = (weights[0] * (dev_mean ** 2).sum(axis=1)
               + weights[1] * (dev_sig ** 2).sum(axis=1))
        better = dev < best_dev
        best_dev[better] = dev[better]
        best_scale[better] = s
    return best_scale


def _within_tolerance(
    selected_ln: np.ndarray,
    target_mean: np.ndarray,
    target_std:  np.ndarray,
    T_cond_idx:  Optional[int],
    tol_pct:     float,
) -> tuple[bool, float, float]:
    """Baker's ``within_tolerance.m`` check: percent error in median spectrum
    and in σ (excluding T_cond, since σ→0 there for a CMS)."""
    sel_mean = selected_ln.mean(axis=0)
    median_err_pct = float(np.max(
        np.abs(np.exp(sel_mean) - np.exp(target_mean)) / np.exp(target_mean)
    ) * 100.0)
    # MATLAB std() default is sample std (ddof=1)
    sel_std = selected_ln.std(axis=0, ddof=1)
    mask = np.ones_like(target_std, dtype=bool)
    if T_cond_idx is not None:
        mask[T_cond_idx] = False
    denom = np.where(target_std[mask] > 0, target_std[mask], 1.0)
    std_err_pct = float(np.max(
        np.abs(sel_std[mask] - target_std[mask]) / denom
    ) * 100.0)
    ok = (median_err_pct < tol_pct) and (std_err_pct < tol_pct)
    return ok, median_err_pct, std_err_pct


def optimize_ground_motions(
    rec_ids:        np.ndarray,
    selected_ln:    np.ndarray,
    sampleBig_ln:   np.ndarray,
    target:         TargetSpectrum,
    T_cond_idx:     Optional[int],
    is_scaled:      bool,
    max_scale:      float,
    n_loop:         int,
    weights:        tuple[float, float] = (1.0, 2.0),
    allowed_mask:   Optional[np.ndarray] = None,
    sa_cond_target_g: Optional[float] = None,
    tol_pct:        float = 10.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Greedy refinement loop matching Baker & Lee (2018)
    ``optimize_ground_motions.m``. Returns updated rec_ids, scale_facs,
    selected_ln, and the number of loops completed.

    Early termination uses Baker's ``within_tolerance`` check (max percent
    error in median and σ less than ``tol_pct``).
    """
    rec_ids     = rec_ids.copy()
    selected_ln = selected_ln.copy()
    n_GM, n_T   = selected_ln.shape
    n_big       = sampleBig_ln.shape[0]
    scale_facs  = np.zeros(n_GM)
    big_sa      = np.exp(sampleBig_ln)

    base_allowed = (
        np.ones(n_big, dtype=bool)
        if allowed_mask is None else np.asarray(allowed_mask, dtype=bool).copy()
    )

    # Precompute per-record scale factor when conditional + scaling enabled.
    if is_scaled and target.cond and T_cond_idx is not None:
        cond_target_g = sa_cond_target_g if sa_cond_target_g is not None else target.sa_cond_g
        scale_all = cond_target_g / np.maximum(big_sa[:, T_cond_idx], 1e-30)
    elif is_scaled and not target.cond:
        scale_all = None  # recomputed in-loop per Baker's compute_scale_factor
    else:
        scale_all = np.ones(n_big)

    iters_done = 0
    target_std = target.std_lnSa
    for loop in range(n_loop):
        for i in range(n_GM):
            # Remove record i from the active set
            active_ids = np.delete(rec_ids, i)
            active_ln  = np.delete(selected_ln, i, axis=0)

            if is_scaled and not target.cond:
                # Baker's compute_scale_factor.m: per-candidate grid search
                # over [0.1, 0.2, ..., max_scale] minimising weighted SSE.
                scale_all = _baker_uncond_scale_grid(
                    sampleBig_ln, active_ln,
                    target.mean_lnSa, target_std,
                    weights=weights, max_scale=max_scale)

            log_scale = np.log(np.maximum(scale_all, 1e-30))
            cand_ln   = sampleBig_ln + log_scale[:, np.newaxis]  # (n_big, n_T)

            # Baker uses strictly `<` maxScale in optimize stage; keep ≤ to
            # avoid rejecting exactly-equal records (numerically equivalent).
            mask = base_allowed & (scale_all > 0) & (scale_all <= max_scale)
            mask[active_ids[active_ids >= 0]] = False

            if not mask.any():
                continue

            # For each allowable candidate compute the test-set error.
            # Vectorised: form test_mean and test_std for every candidate.
            if len(active_ids) == 0:
                test_mean = cand_ln
                test_std  = np.zeros_like(cand_ln)
            else:
                m_act = active_ln.mean(axis=0)               # (n_T,)
                s_act = active_ln.std(axis=0, ddof=0)        # (n_T,)
                n_act = active_ln.shape[0]
                n_tot = n_act + 1
                # Combined mean / std (population, /n_tot) assuming we add candidate:
                test_mean = (m_act * n_act + cand_ln) / n_tot
                var_part1 = (n_act / n_tot) * (s_act ** 2 + (m_act - test_mean) ** 2)
                var_part2 = (1.0 / n_tot) * (cand_ln - test_mean) ** 2
                test_var  = var_part1 + var_part2
                test_std  = np.sqrt(np.maximum(test_var, 0.0))

            err_mean = test_mean - target.mean_lnSa[np.newaxis, :]
            err_std  = test_std  - target_std[np.newaxis, :]
            dev = (weights[0] * (err_mean ** 2).sum(axis=1)
                 + weights[1] * (err_std  ** 2).sum(axis=1))
            dev = np.where(mask, dev, np.inf)

            new_id = int(np.argmin(dev))
            rec_ids[i]      = new_id
            scale_facs[i]   = float(scale_all[new_id])
            selected_ln[i]  = cand_ln[new_id]
        iters_done += 1

        # Baker's within_tolerance early-termination check.
        ok, med_err, std_err = _within_tolerance(
            selected_ln, target.mean_lnSa, target_std, T_cond_idx, tol_pct)
        logger.info(
            f"optimize_ground_motions: loop {iters_done}/{n_loop} — "
            f"median err={med_err:.2f}%  σ err={std_err:.2f}%  "
            f"tol={tol_pct:.1f}%  within_tol={ok}"
        )
        if ok:
            break

    return rec_ids, scale_facs, selected_ln, iters_done


# ----------------------------------------------------------------------
# Selector facade
# ----------------------------------------------------------------------

class RecordSelector:
    """
    High-level facade that runs the three stages and returns a
    SelectionResult.
    """

    def __init__(self, weights: tuple[float, float, float] = (1.0, 2.0, 0.3),
                 n_trials: int = 20, tol_pct: float = 10.0,
                 use_lhs: bool = True):
        self.weights  = weights
        self.n_trials = int(n_trials)
        self.tol_pct  = float(tol_pct)
        self.use_lhs  = bool(use_lhs)

    def select(
        self,
        target:        TargetSpectrum,
        sampleBig_ln:  np.ndarray,
        T_cond_idx:    Optional[int] = None,
        n_GM:          int = 11,
        is_scaled:     bool  = True,
        max_scale:     float = 4.0,
        n_loop:        int = 2,
        allowed_mask:  Optional[np.ndarray] = None,
        seed:          int = 0,
        sa_cond_target_g: Optional[float] = None,
    ) -> SelectionResult:
        if sampleBig_ln.size == 0 or sampleBig_ln.shape[0] < n_GM:
            raise ValueError(
                f"Need at least n_GM={n_GM} candidate records; have "
                f"{0 if sampleBig_ln.size == 0 else sampleBig_ln.shape[0]}. "
                "Loosen Mag/Rjb/Vs30 filters."
            )

        # Stage 1: simulate
        simulated_ln, sim_info = simulate_spectra(
            target, n_GM=n_GM, n_trials=self.n_trials,
            weights=self.weights, seed=seed, use_lhs=self.use_lhs,
        )

        # Stage 2: find
        rec_ids, scale_facs, selected_ln = find_ground_motions(
            simulated_ln  = simulated_ln,
            sampleBig_ln  = sampleBig_ln,
            T_cond_idx    = T_cond_idx,
            is_scaled     = is_scaled,
            max_scale     = max_scale,
            allowed_mask  = allowed_mask,
            sa_cond_target_g = sa_cond_target_g if target.cond else None,
        )
        stage1_mean = selected_ln.mean(axis=0)
        stage1_std  = selected_ln.std(axis=0, ddof=0)

        # Stage 3: optimise
        rec_ids, scale_facs, selected_ln, iters = optimize_ground_motions(
            rec_ids       = rec_ids,
            selected_ln   = selected_ln,
            sampleBig_ln  = sampleBig_ln,
            target        = target,
            T_cond_idx    = T_cond_idx,
            is_scaled     = is_scaled,
            max_scale     = max_scale,
            n_loop        = n_loop,
            weights       = (self.weights[0], self.weights[1]),
            allowed_mask  = allowed_mask,
            sa_cond_target_g = sa_cond_target_g if target.cond else None,
            tol_pct       = self.tol_pct,
        )

        final_mean = selected_ln.mean(axis=0)
        final_std  = selected_ln.std(axis=0, ddof=0)
        mean_err   = float(np.linalg.norm(final_mean - target.mean_lnSa))
        std_err    = float(np.linalg.norm(final_std  - target.std_lnSa))
        logger.info(
            f"RecordSelector: n_GM={n_GM}  ‖meanErr‖={mean_err:.4f}  "
            f"‖stdErr‖={std_err:.4f}  iters={iters}"
        )

        return SelectionResult(
            record_indices  = rec_ids,
            scale_factors   = scale_facs,
            log_sa_selected = selected_ln,
            target          = target,
            iterations      = iters,
            final_mean_lnSa = final_mean,
            final_std_lnSa  = final_std,
            mean_error_norm = mean_err,
            std_error_norm  = std_err,
            seed            = seed,
        )


# ----------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------

def selection_summary_table(
    result:    SelectionResult,
    df_records: "pd.DataFrame",
):
    """Return a list of per-record dicts suitable for JSON serialisation."""
    import pandas as pd

    rows = []
    for k, ridx in enumerate(result.record_indices):
        rec = df_records.iloc[int(ridx)]
        rows.append({
            "rank"        : k + 1,
            "scale_factor": round(float(result.scale_factors[k]), 4),
            "esm_event_id": str(rec.get("esm_event_id", "")),
            "network"     : str(rec.get("network_code", "")),
            "station"     : str(rec.get("station_code", "")),
            "event_time"  : str(rec.get("event_time", "")),
            "Mw"          : (round(float(rec["_mag_best"]), 2)
                             if "_mag_best" in rec and pd.notna(rec["_mag_best"]) else None),
            "Rjb_km"      : (round(float(rec["_dist_best"]), 1)
                             if "_dist_best" in rec and pd.notna(rec["_dist_best"]) else None),
            "Vs30_m_s"    : (round(float(rec["_vs30_best"]), 0)
                             if "_vs30_best" in rec and pd.notna(rec["_vs30_best"]) else None),
            "fm_type"     : str(rec.get("fm_type_code", "")) or None,
        })
    return rows


def write_selection_to_textfile(
    result:        SelectionResult,
    df_records:    "pd.DataFrame",
    output_path:   str,
    target_label:  str = "",
    data_type:     str = "ACC",
    processing_type: str = "CV",
    fmt:           str = "ascii",
) -> str:
    """
    Write a human-readable text file containing one ESM web link per
    selected record so the user can click-download each waveform.
    """
    import datetime as _dt
    from esm_client import waveform_url

    lines = []
    lines.append("# ESM ground motion download list")
    lines.append(f"# generated: {_dt.datetime.utcnow().isoformat()}Z")
    if target_label:
        lines.append(f"# target   : {target_label}")
    lines.append(f"# T*       : {result.target.T_cond:.4f} s")
    lines.append(f"# Sa(T*)   : {result.target.sa_cond_g:.5f} g")
    lines.append(f"# n_records: {len(result.record_indices)}")
    lines.append(
        "# columns  : rank | esm_event_id | network | station | scale | "
        f"Mw | Rjb_km | Vs30 | URL (data-type={data_type}, "
        f"processing-type={processing_type}, format={fmt})"
    )
    lines.append("")

    for k, ridx in enumerate(result.record_indices):
        rec = df_records.iloc[int(ridx)]
        eid = str(rec.get("esm_event_id", ""))
        net = str(rec.get("network_code", ""))
        sta = str(rec.get("station_code", ""))
        url = waveform_url(eid, net, sta,
                           data_type=data_type,
                           processing_type=processing_type,
                           fmt=fmt)
        Mw   = rec.get("_mag_best",  float("nan"))
        Rjb  = rec.get("_dist_best", float("nan"))
        Vs30 = rec.get("_vs30_best", float("nan"))
        lines.append(
            f"{k+1:3d} | {eid:<28s} | {net:<3s} | {sta:<6s} | "
            f"scale={float(result.scale_factors[k]):6.3f} | "
            f"Mw={(Mw if Mw==Mw else float('nan')):4.2f} | "
            f"Rjb={(Rjb if Rjb==Rjb else float('nan')):6.1f} km | "
            f"Vs30={(Vs30 if Vs30==Vs30 else float('nan')):4.0f} m/s | "
            f"{url}"
        )
    lines.append("")
    lines.append("# Download instructions:")
    lines.append("#   click any URL to download the processed waveform")
    lines.append("#   (ASCII or HDF5 archive) for that record.")
    lines.append("#   Scaling factors are linear and apply to the acceleration time history.")
    lines.append("#   Cite ESM (Mascandola et al. 2026, DOI 10.13127/esm.3) when using.")

    out = "\n".join(lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(out)
    return output_path
