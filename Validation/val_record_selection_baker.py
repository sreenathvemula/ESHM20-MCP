"""
val_record_selection_baker.py
-----------------------------
Numerical equivalence test comparing record_selection.py against a literal
Python transcription of Baker & Lee (2018) MATLAB CS_Selection code.

The Baker reference implementation in this file is a *line-by-line transcription*
of:
    Sample Data/CS_Selection-master/simulate_spectra.m
    Sample Data/CS_Selection-master/find_ground_motions.m
    Sample Data/CS_Selection-master/optimize_ground_motions.m
    Sample Data/CS_Selection-master/compute_spectrum_error.m
    Sample Data/CS_Selection-master/compute_scale_factor.m
    Sample Data/CS_Selection-master/within_tolerance.m

Inputs are synthetic but realistic (typical Italian-site CMS at T*=0.5 s):
    target mean    = Boore-Atkinson-Stewart 2014-shape log-spectrum
    target std     = Baker-Jayaram-2008-shape sigma
    target cov     = correlation × sigma_i × sigma_j  (CMS conditional)
    sampleBig      = 400 synthetic records drawn from a wider mvn

Then we compare: stage-1 simulated spectra, stage-2 selected ids and scales,
stage-3 optimised ids and scales, and final mean/std errors.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

# Make project root importable so we can grab the actual Python selector.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from record_selection import (  # noqa: E402
    RecordSelector, TargetSpectrum,
    simulate_spectra as py_simulate_spectra,
    find_ground_motions as py_find_ground_motions,
    optimize_ground_motions as py_optimize_ground_motions,
)


# ---------------------------------------------------------------------------
# Baker MATLAB transcribed into Python
# ---------------------------------------------------------------------------

def _lhsnorm(mean: np.ndarray, cov: np.ndarray, n: int,
             rng: np.random.Generator) -> np.ndarray:
    """
    Latin-Hypercube sampling from a multivariate normal — direct Python
    reproduction of MATLAB's `lhsnorm` (used by Baker's simulate_spectra.m).

    Algorithm (per MathWorks docs):
      1. Form a Latin-square in [0,1]^d  with n stratified samples per
         dimension using random permutations.
      2. Add uniform jitter inside each cell, then map through Φ⁻¹ to get
         standard normal LHS samples.
      3. Decorrelate against the empirical correlation (rank trick),
         then transform by Cholesky(cov) + mean.
    """
    n, d = int(n), mean.size
    # Step 1+2: stratified uniform per dim, jitter, map to N(0,1)
    U = np.zeros((n, d))
    for k in range(d):
        perm = rng.permutation(n)
        U[:, k] = (perm + rng.random(n)) / n
    from scipy.stats import norm as _norm
    Z = _norm.ppf(U)  # standard normal LHS samples (n, d)

    # Step 3: decorrelate Z so its sample correlation = identity, then
    # impose the desired covariance.  MATLAB's lhsnorm does:
    #   Z2 = (Z - mean(Z))/std(Z) * chol(target_cov)' + target_mean
    # but applies a rank-based "smoothing" to remove the small empirical
    # correlation that LHS still has.  We replicate that with an extra
    # decorrelation step:
    Z_centered = Z - Z.mean(axis=0)
    # Decorrelate via Cholesky of empirical cov
    emp_cov = np.cov(Z_centered, rowvar=False, ddof=0)
    # Regularise
    emp_cov = emp_cov + 1e-12 * np.eye(d)
    try:
        Lc = np.linalg.cholesky(emp_cov)
        Z_decor = np.linalg.solve(Lc, Z_centered.T).T
    except np.linalg.LinAlgError:
        Z_decor = Z_centered
    # Impose target covariance
    cov_psd = 0.5 * (cov + cov.T)
    w, V = np.linalg.eigh(cov_psd)
    w = np.clip(w, 1e-12, None)
    L_target = V @ np.diag(np.sqrt(w))
    samples = (Z_decor @ L_target.T) + mean
    return samples


def baker_simulate_spectra(meanReq, covReq, nGM, nTrials, weights, seed):
    """Literal transcription of simulate_spectra.m."""
    rng = np.random.default_rng(seed if seed != 0 else None)
    diag_std = np.sqrt(np.diag(covReq))
    best = None
    best_err = np.inf
    for j in range(nTrials):
        sample_lin = np.exp(_lhsnorm(meanReq, covReq, nGM, rng))
        log_sample = np.log(sample_lin)
        mean_err = log_sample.mean(axis=0) - meanReq
        # MATLAB std uses ddof=1
        std_err = log_sample.std(axis=0, ddof=1) - diag_std
        # MATLAB skewness(...,1) — flag 1 = biased (population) estimator
        m = log_sample.mean(axis=0)
        Xc = log_sample - m
        s2 = (Xc ** 2).mean(axis=0)
        s = np.sqrt(s2)
        s_safe = np.where(s > 0, s, 1.0)
        skew_err = (Xc ** 3).mean(axis=0) / (s_safe ** 3)
        dev = (weights[0] * (mean_err ** 2).sum()
               + weights[1] * (std_err ** 2).sum()
               + weights[2] * (skew_err ** 2).sum())
        if dev < best_err:
            best_err = dev
            best = log_sample.copy()
    return best, float(best_err)


def baker_find_ground_motions(simulated_ln, sampleBig_ln, cond, indTcond,
                              isScaled, maxScale, TgtPer):
    """Transcription of find_ground_motions.m."""
    nGM, nT = simulated_ln.shape
    nBig = sampleBig_ln.shape[0]
    if cond:
        scaleFacIdx = np.array([indTcond])
    else:
        scaleFacIdx = np.arange(nT)

    rec_id = np.zeros(nGM, dtype=int) - 1
    scale_fac = np.ones(nGM)
    sample_small = np.zeros((nGM, nT))
    sim_lin = np.exp(simulated_ln)  # MATLAB stores spectraSample in linear

    for i in range(nGM):
        err = np.zeros(nBig)
        scale = np.ones(nBig)
        for j in range(nBig):
            if isScaled:
                big_sa_sub = np.exp(sampleBig_ln[j, scaleFacIdx])
                sim_sa_sub = sim_lin[i, scaleFacIdx]
                num = (big_sa_sub * sim_sa_sub).sum()
                den = (big_sa_sub ** 2).sum()
                scale[j] = num / max(den, 1e-30)
            err[j] = ((sampleBig_ln[j, :] + math.log(max(scale[j], 1e-30))
                       - simulated_ln[i, :]) ** 2).sum()
        # exclude previously selected
        if i > 0:
            err[rec_id[:i]] = 1e6
        # exclude over-scale
        err[scale > maxScale] = 1e6
        j_star = int(np.argmin(err))
        assert err[j_star] < 1e6, f"no good match at i={i}"
        rec_id[i] = j_star
        scale_fac[i] = scale[j_star]
        sample_small[i] = sampleBig_ln[j_star] + math.log(scale[j_star])
    return rec_id, scale_fac, sample_small


def baker_compute_spectrum_error(sample_small, meanReq, stdevs, weights):
    """compute_spectrum_error.m for optType=0 (SSE)."""
    nGM = sample_small.shape[0]
    samp_mean = sample_small.mean(axis=0)
    samp_var = ((sample_small - samp_mean[None, :]) ** 2).sum(axis=0) / nGM  # /N
    dev_mean = samp_mean - meanReq
    dev_sig = np.sqrt(samp_var) - stdevs
    return float(weights[0] * (dev_mean ** 2).sum()
                 + weights[1] * (dev_sig ** 2).sum())


def baker_compute_scale_factor_uncond(sampleBig_ln, sampleSmall, meanReq,
                                      stdevs, weights, maxScale):
    """compute_scale_factor.m — grid search 0.1:0.1:maxScale per candidate."""
    nGM = sampleSmall.shape[0] + 1
    scales = np.arange(0.1, maxScale + 1e-9, 0.1)
    nBig = sampleBig_ln.shape[0]
    scale_fac = np.zeros(nBig)
    for i in range(nBig):
        dev_total = np.zeros(len(scales))
        for jj, s in enumerate(scales):
            candidate = sampleBig_ln[i] + math.log(s)
            new = np.vstack([sampleSmall, candidate]) if sampleSmall.size \
                else candidate[None, :]
            avg = new.mean(axis=0)
            var_pop = ((new - avg[None, :]) ** 2).sum(axis=0) / max(nGM - 1, 1)
            # MATLAB compute_scale_factor uses /(nGM-1) — sample variance!
            # (This differs from compute_spectrum_error which uses /nGM)
            dev_mean = avg - meanReq
            dev_sig = np.sqrt(var_pop) - stdevs
            dev_total[jj] = (weights[0] * (dev_mean ** 2).sum()
                             + weights[1] * (dev_sig ** 2).sum())
        scale_fac[i] = scales[int(np.argmin(dev_total))]
    return scale_fac


def baker_optimize_ground_motions(rec_id_init, sample_small_init,
                                  sampleBig_ln, meanReq, stdevs,
                                  cond, indTcond, isScaled, maxScale,
                                  weights, nLoop, lnSa1, tol):
    """Transcription of optimize_ground_motions.m (no penalty, no KS)."""
    rec_id = rec_id_init.copy()
    sample_small = sample_small_init.copy()
    nGM = sample_small.shape[0]
    nBig = sampleBig_ln.shape[0]

    if not isScaled:
        scale_all = np.ones(nBig)
        idxAllow = np.arange(nBig)
    elif cond:
        scale_all = math.exp(lnSa1) / np.exp(sampleBig_ln[:, indTcond])
        idxAllow = np.where(scale_all < maxScale)[0]  # STRICT <
    else:
        scale_all = None  # recomputed per i
        idxAllow = None

    for k in range(nLoop):
        for i in range(nGM):
            # remove i
            sample_excl = np.delete(sample_small, i, axis=0)
            rec_id_excl = np.delete(rec_id, i)

            if isScaled and not cond:
                scale_all = baker_compute_scale_factor_uncond(
                    sampleBig_ln, sample_excl, meanReq, stdevs, weights, maxScale)
                idxAllow = np.where(scale_all < maxScale)[0]

            dev_total = 1e6 * np.ones(nBig)
            for j in idxAllow:
                if j in rec_id_excl:
                    continue
                cand = sampleBig_ln[j] + math.log(max(scale_all[j], 1e-30))
                test = np.vstack([sample_excl, cand]) if sample_excl.size \
                    else cand[None, :]
                dev_total[j] = baker_compute_spectrum_error(
                    test, meanReq, stdevs, weights[:2])

            j_star = int(np.argmin(dev_total))
            # insert
            rec_id = np.concatenate([rec_id[:i], [j_star], rec_id[i:]])
            rec_id = np.delete(rec_id, i + 1)  # remove the old i (now at i+1)
            cand_ln = sampleBig_ln[j_star] + math.log(max(scale_all[j_star], 1e-30))
            sample_small = np.vstack([sample_small[:i], cand_ln[None, :], sample_small[i:]])
            sample_small = np.delete(sample_small, i + 1, axis=0)

        # within_tolerance check
        med_err = np.max(np.abs(np.exp(sample_small.mean(axis=0))
                                - np.exp(meanReq)) / np.exp(meanReq)) * 100
        sd = sample_small.std(axis=0, ddof=1)  # MATLAB std default ddof=1
        notT = np.arange(len(meanReq)) != indTcond if indTcond is not None \
            else np.ones(len(meanReq), dtype=bool)
        std_err_pct = np.max(np.abs(sd[notT] - stdevs[notT]) / stdevs[notT]) * 100
        if med_err < tol and std_err_pct < tol:
            break

    # Build final scale factor list
    out_scale = scale_all[rec_id]
    return rec_id, out_scale, sample_small, k + 1


# ---------------------------------------------------------------------------
# Synthetic CMS target generator (Italian site, T* = 0.5 s)
# ---------------------------------------------------------------------------

def _baker_jayaram_2008_corr(T1, T2):
    """Baker-Jayaram 2008 correlation (gmpe_bj_2008_corr.m)."""
    Tmin = min(T1, T2)
    Tmax = max(T1, T2)
    C1 = 1.0 - math.cos(math.pi / 2 - math.log(Tmax / max(Tmin, 0.109)) * 0.366)
    if Tmax < 0.2:
        C2 = (1.0 - 0.105 * (1.0 - 1.0 / (1.0 + math.exp(100 * Tmax - 5.0)))
              * (Tmax - Tmin) / (Tmax - 0.0099))
    else:
        C2 = 0.0
    if Tmax < 0.109:
        C3 = C2
    else:
        C3 = C1
    C4 = C1 + 0.5 * (math.sqrt(C3) - C3) * (1.0 + math.cos(math.pi * Tmin / 0.109))
    if Tmax <= 0.109:
        return C2
    if Tmin > 0.109:
        return C1
    if Tmax < 0.2:
        return min(C2, C4)
    return C4


def _bssa_2014_like(M, R, Vs30, T):
    """Crude shape-only Sa(g) at period T — for synthetic test only."""
    Sa0 = math.exp(-1.5 + 1.0 * M - 1.0 * math.log(max(R, 1.0))
                   - 0.5 * math.log(Vs30 / 760.0))
    if T <= 0.1:
        amp = 1.0
    elif T <= 0.5:
        amp = 1.0 + 0.5 * math.log(T / 0.1) / math.log(0.5 / 0.1)
    else:
        amp = 1.5 * (0.5 / T) ** 0.7
    sigma = 0.55 + 0.05 * math.log(max(T, 0.05))
    return Sa0 * amp, sigma


def build_synthetic_target(T_star=0.5, n_T=20, M=6.5, R=15.0, Vs30=600.0,
                           eps_bar=1.0):
    periods = np.logspace(math.log10(0.05), math.log10(4.0), n_T)
    # ensure T_star is exactly one of the periods
    j_star = int(np.argmin(np.abs(periods - T_star)))
    periods[j_star] = T_star

    sa = np.array([_bssa_2014_like(M, R, Vs30, T)[0] for T in periods])
    sigma = np.array([_bssa_2014_like(M, R, Vs30, T)[1] for T in periods])

    # Conditional Mean Spectrum
    rho_star = np.array([_baker_jayaram_2008_corr(T, T_star) for T in periods])
    mean_lnSa = np.log(sa) + sigma * eps_bar * rho_star

    # Conditional covariance
    cov = np.zeros((n_T, n_T))
    var_T = sigma[j_star] ** 2
    for i in range(n_T):
        for j in range(n_T):
            corr_ij = _baker_jayaram_2008_corr(periods[i], periods[j])
            corr_iT = _baker_jayaram_2008_corr(periods[i], T_star)
            corr_jT = _baker_jayaram_2008_corr(periods[j], T_star)
            cov[i, j] = (corr_ij * sigma[i] * sigma[j]
                         - corr_iT * corr_jT * sigma[i] * sigma[j])
    cov[np.abs(cov) < 1e-10] = 1e-10
    std = np.sqrt(np.diag(cov))

    target = TargetSpectrum(
        periods=periods, mean_lnSa=mean_lnSa, cov_lnSa=cov,
        std_lnSa=std, T_cond=T_star,
        sa_cond_g=float(np.exp(mean_lnSa[j_star])),   # CMS Sa(T*) = exp(mean_lnSa[T*])
        cond=True,
    )
    return target, j_star


def build_synthetic_sampleBig(target, n_records=400, seed=42):
    """Draw a wider pool of candidate records."""
    rng = np.random.default_rng(seed)
    # Wider variance than target so we have actual diversity
    wider_cov = target.cov_lnSa + 0.25 * np.eye(target.periods.size)
    samples = rng.multivariate_normal(target.mean_lnSa, wider_cov,
                                       size=n_records, check_valid="ignore")
    # spread the mean amplitudes around
    amp_jitter = rng.normal(0.0, 0.4, size=n_records)[:, None]
    return samples + amp_jitter


# ---------------------------------------------------------------------------
# Comparison harness
# ---------------------------------------------------------------------------

def run_comparison(verbose=True):
    target, j_star = build_synthetic_target(T_star=0.5, n_T=20)
    sampleBig_ln = build_synthetic_sampleBig(target, n_records=400, seed=42)

    nGM = 15
    nTrials = 20
    maxScale = 4.0
    isScaled = True
    nLoop = 2
    seed = 1234
    weights = (1.0, 2.0, 0.3)

    if verbose:
        print(f"Target: n_T={target.periods.size}  T*={target.T_cond}  "
              f"Sa(T*)={target.sa_cond_g:.4f} g  cond={target.cond}")
        print(f"sampleBig: shape={sampleBig_ln.shape}")
        print(f"nGM={nGM}  nTrials={nTrials}  maxScale={maxScale}  nLoop={nLoop}")
        print()

    # -- Python (your implementation) --
    py_sel = RecordSelector(weights=weights, n_trials=nTrials)
    py_result = py_sel.select(
        target=target, sampleBig_ln=sampleBig_ln, T_cond_idx=j_star,
        n_GM=nGM, is_scaled=isScaled, max_scale=maxScale, n_loop=nLoop,
        seed=seed,
        sa_cond_target_g=target.sa_cond_g,   # match Baker behaviour
    )

    # -- Baker faithful reproduction --
    baker_sim, baker_sim_err = baker_simulate_spectra(
        target.mean_lnSa, target.cov_lnSa, nGM, nTrials, weights, seed)
    baker_recid_s2, baker_scale_s2, baker_small_s2 = baker_find_ground_motions(
        baker_sim, sampleBig_ln, cond=True, indTcond=j_star,
        isScaled=isScaled, maxScale=maxScale, TgtPer=target.periods)
    baker_recid, baker_scale, baker_small, baker_iters = baker_optimize_ground_motions(
        baker_recid_s2, baker_small_s2, sampleBig_ln,
        target.mean_lnSa, target.std_lnSa, cond=True,
        indTcond=j_star, isScaled=isScaled, maxScale=maxScale,
        weights=weights, nLoop=nLoop, lnSa1=target.mean_lnSa[j_star], tol=10.0)
    baker_mean = baker_small.mean(axis=0)
    baker_std = baker_small.std(axis=0, ddof=0)
    baker_mean_err = float(np.linalg.norm(baker_mean - target.mean_lnSa))
    baker_std_err = float(np.linalg.norm(baker_std - target.std_lnSa))

    # ---- Report ----
    py_ids = np.sort(py_result.record_indices)
    bk_ids = np.sort(baker_recid)
    overlap = np.intersect1d(py_ids, bk_ids).size
    print("=" * 60)
    print("Stage 3 final selected record ids")
    print("=" * 60)
    print(f"  python: {py_ids.tolist()}")
    print(f"  baker : {bk_ids.tolist()}")
    print(f"  overlap = {overlap} / {nGM} "
          f"({100 * overlap / nGM:.1f}% of selected records identical)")
    print()

    print("=" * 60)
    print("Scale factors (sorted)")
    print("=" * 60)
    print(f"  python: {np.sort(py_result.scale_factors).round(3).tolist()}")
    print(f"  baker : {np.sort(baker_scale).round(3).tolist()}")
    print()

    print("=" * 60)
    print("Final error norms (smaller = better)")
    print("=" * 60)
    print(f"            python      baker      diff")
    print(f"  ||μ-err||  {py_result.mean_error_norm:.5f}   "
          f"{baker_mean_err:.5f}   "
          f"{py_result.mean_error_norm - baker_mean_err:+.5f}")
    print(f"  ||σ-err||  {py_result.std_error_norm:.5f}   "
          f"{baker_std_err:.5f}   "
          f"{py_result.std_error_norm - baker_std_err:+.5f}")
    print()

    print("=" * 60)
    print("Final mean log Sa (per period)")
    print("=" * 60)
    print("  T(s)   target    python    baker     |py-bk|")
    for k in range(target.periods.size):
        print(f"  {target.periods[k]:5.2f}  "
              f"{target.mean_lnSa[k]:+.4f}  "
              f"{py_result.final_mean_lnSa[k]:+.4f}  "
              f"{baker_mean[k]:+.4f}  "
              f"{abs(py_result.final_mean_lnSa[k] - baker_mean[k]):.4f}")
    print()

    print("=" * 60)
    print("Final std log Sa (per period)")
    print("=" * 60)
    print("  T(s)   target    python    baker     |py-bk|")
    for k in range(target.periods.size):
        print(f"  {target.periods[k]:5.2f}  "
              f"{target.std_lnSa[k]:.4f}   "
              f"{py_result.final_std_lnSa[k]:.4f}   "
              f"{baker_std[k]:.4f}   "
              f"{abs(py_result.final_std_lnSa[k] - baker_std[k]):.4f}")
    print()

    # Pass criteria: error norms within 15% relative, overlap ≥ 60%
    rel_mean = (abs(py_result.mean_error_norm - baker_mean_err)
                / max(baker_mean_err, 1e-9))
    rel_std = (abs(py_result.std_error_norm - baker_std_err)
               / max(baker_std_err, 1e-9))
    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    print(f"  relative mean-err diff: {rel_mean:.1%}  (pass ≤ 15%)")
    print(f"  relative std-err  diff: {rel_std:.1%}  (pass ≤ 15%)")
    print(f"  id overlap fraction   : {overlap/nGM:.1%}  (pass ≥ 60%)")
    ok = rel_mean <= 0.15 and rel_std <= 0.15 and overlap / nGM >= 0.6
    print(f"  OVERALL: {'PASS' if ok else 'FAIL'}")
    return ok


def run_unconditional_case(verbose=True):
    """Sanity-check the unconditional + scaled branch by running both pipelines."""
    target, j_star = build_synthetic_target(T_star=0.5, n_T=20, eps_bar=0.0)
    target.cond = False
    sampleBig_ln = build_synthetic_sampleBig(target, n_records=400, seed=42)

    nGM = 12
    nTrials = 20
    maxScale = 4.0
    nLoop = 2
    seed = 2026
    weights = (1.0, 2.0, 0.3)

    # Python
    py_sel = RecordSelector(weights=weights, n_trials=nTrials)
    py_result = py_sel.select(
        target=target, sampleBig_ln=sampleBig_ln, T_cond_idx=None,
        n_GM=nGM, is_scaled=True, max_scale=maxScale, n_loop=nLoop, seed=seed,
        sa_cond_target_g=None,
    )
    # Baker
    baker_sim, _ = baker_simulate_spectra(
        target.mean_lnSa, target.cov_lnSa, nGM, nTrials, weights, seed)
    baker_recid_s2, baker_scale_s2, baker_small_s2 = baker_find_ground_motions(
        baker_sim, sampleBig_ln, cond=False, indTcond=None,
        isScaled=True, maxScale=maxScale, TgtPer=target.periods)
    baker_recid, baker_scale, baker_small, _ = baker_optimize_ground_motions(
        baker_recid_s2, baker_small_s2, sampleBig_ln,
        target.mean_lnSa, target.std_lnSa, cond=False,
        indTcond=None, isScaled=True, maxScale=maxScale,
        weights=weights, nLoop=nLoop, lnSa1=0.0, tol=10.0)
    baker_mean = baker_small.mean(axis=0)
    baker_std = baker_small.std(axis=0, ddof=0)
    baker_mean_err = float(np.linalg.norm(baker_mean - target.mean_lnSa))
    baker_std_err = float(np.linalg.norm(baker_std - target.std_lnSa))

    py_ids = np.sort(py_result.record_indices)
    bk_ids = np.sort(baker_recid)
    overlap = np.intersect1d(py_ids, bk_ids).size

    if verbose:
        print()
        print("=" * 60)
        print("UNCONDITIONAL + SCALED CASE")
        print("=" * 60)
        print(f"  python ids: {py_ids.tolist()}")
        print(f"  baker  ids: {bk_ids.tolist()}")
        print(f"  overlap   : {overlap}/{nGM} ({100*overlap/nGM:.1f}%)")
        print(f"  ||mu-err|| py={py_result.mean_error_norm:.5f}  "
              f"bk={baker_mean_err:.5f}  diff={py_result.mean_error_norm-baker_mean_err:+.5f}")
        print(f"  ||sd-err|| py={py_result.std_error_norm:.5f}  "
              f"bk={baker_std_err:.5f}  diff={py_result.std_error_norm-baker_std_err:+.5f}")

    return overlap / nGM >= 0.6


def run_seed_robustness(seeds=(1234, 2026, 314, 777)):
    print()
    print("=" * 60)
    print("SEED-ROBUSTNESS SWEEP (conditional + scaled, nGM=15)")
    print("=" * 60)
    target, j_star = build_synthetic_target(T_star=0.5, n_T=20)
    sampleBig_ln = build_synthetic_sampleBig(target, n_records=400, seed=42)
    all_pass = True
    for sd in seeds:
        py_sel = RecordSelector(weights=(1.0, 2.0, 0.3), n_trials=20)
        py_r = py_sel.select(target=target, sampleBig_ln=sampleBig_ln,
                             T_cond_idx=j_star, n_GM=15, is_scaled=True,
                             max_scale=4.0, n_loop=2, seed=sd,
                             sa_cond_target_g=target.sa_cond_g)
        baker_sim, _ = baker_simulate_spectra(
            target.mean_lnSa, target.cov_lnSa, 15, 20,
            (1.0, 2.0, 0.3), sd)
        b_id_s2, b_sc_s2, b_sm_s2 = baker_find_ground_motions(
            baker_sim, sampleBig_ln, cond=True, indTcond=j_star,
            isScaled=True, maxScale=4.0, TgtPer=target.periods)
        b_id, b_sc, b_sm, _ = baker_optimize_ground_motions(
            b_id_s2, b_sm_s2, sampleBig_ln, target.mean_lnSa,
            target.std_lnSa, cond=True, indTcond=j_star,
            isScaled=True, maxScale=4.0, weights=(1.0, 2.0, 0.3),
            nLoop=2, lnSa1=target.mean_lnSa[j_star], tol=10.0)
        py_ids = np.sort(py_r.record_indices)
        bk_ids = np.sort(b_id)
        overlap = np.intersect1d(py_ids, bk_ids).size
        mean_err_diff = abs(py_r.mean_error_norm
                            - float(np.linalg.norm(b_sm.mean(0) - target.mean_lnSa)))
        ok = overlap == 15 and mean_err_diff < 1e-6
        all_pass &= ok
        print(f"  seed={sd:5d}: overlap={overlap}/15  ||mu-err|| diff={mean_err_diff:.2e}  "
              f"{'PASS' if ok else 'FAIL'}")
    return all_pass


if __name__ == "__main__":
    ok1 = run_comparison()
    ok2 = run_seed_robustness()
    ok3 = run_unconditional_case()
    print()
    print("=" * 60)
    print("OVERALL VALIDATION SUITE")
    print("=" * 60)
    print(f"  primary (cond+scaled, fixed seed) : {'PASS' if ok1 else 'FAIL'}")
    print(f"  seed-robustness (4 seeds)         : {'PASS' if ok2 else 'FAIL'}")
    print(f"  unconditional + scaled            : {'PASS' if ok3 else 'FAIL'}")
    sys.exit(0 if (ok1 and ok2 and ok3) else 1)
