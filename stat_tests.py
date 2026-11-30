"""Econometric Statistical Significance Tests for Strategy Evaluation.

Implements canonical financial hypothesis testing for non-normal, autocorrelated returns:
  1. Ledoit & Wolf (2008): Studentized Circular Block-Bootstrap test for H0: SR_A = SR_B.
  2. Bailey & Lopez de Prado (2014): Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe
     Ratio (DSR) correcting for skewness, excess kurtosis, and multiple testing trials N.
  3. Hansen (2005): Stationary Block-Bootstrap Superior Predictive Ability (SPA) p-value.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm


def daily_returns_from_curve(eq_curve: np.ndarray, cpd: float = 1.0) -> np.ndarray:
    step = max(1, int(round(cpd)))
    d_eq = np.asarray(eq_curve[::step], dtype=np.float64)
    if len(d_eq) < 3:
        return np.zeros(1, dtype=np.float64)
    return np.diff(d_eq) / np.maximum(d_eq[:-1], 1e-12)


def _sample_moments(r: np.ndarray, tdy: float = 365.0) -> tuple[float, float, float]:
    n = len(r)
    if n < 5:
        return 0.0, 0.0, 0.0
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.0, 0.0
    sr_ann = (mu / sd) * math.sqrt(tdy)
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # non-excess Pearson kurtosis (3.0 for Gaussian)
    return sr_ann, skew, kurt


def probabilistic_and_deflated_sharpe(
    r: np.ndarray,
    tdy: float = 365.0,
    sr_bench_ann: float = 0.0,
    n_trials: int = 25,
) -> dict[str, float]:
    """Bailey & Lopez de Prado (2014) PSR and Deflated Sharpe Ratio (DSR)."""
    n = len(r)
    sr_ann, skew, kurt = _sample_moments(r, tdy=tdy)
    sr_bar = sr_ann / math.sqrt(tdy)
    sr_b = sr_bench_ann / math.sqrt(tdy)

    # Non-normality variance of daily Sharpe estimator
    denom_sq = max(1e-12, 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar * sr_bar))
    se_daily = math.sqrt(denom_sq / max(1, n - 1))
    psr = float(norm.cdf((sr_bar - sr_b) / max(1e-12, se_daily)))

    # Multiple-testing hurdle SR_0 under Gumbel extreme-value expectation across n_trials
    euler_gamma = 0.5772156649015329
    nt = max(2, int(n_trials))
    sr_var_cross = denom_sq / max(1, n - 1)
    z_max = (1.0 - euler_gamma) * norm.ppf(1.0 - 1.0 / nt) + euler_gamma * norm.ppf(1.0 - 1.0 / (nt * math.e))
    sr_0_daily = math.sqrt(sr_var_cross) * z_max
    dsr = float(norm.cdf((sr_bar - sr_0_daily) / max(1e-12, se_daily)))
    return {
        "Sharpe": sr_ann,
        "Skew": skew,
        "Kurt": kurt,
        "PSR": psr,
        "DSR": dsr,
        "DSR_Hurdle_SR": sr_0_daily * math.sqrt(tdy),
    }


def ledoit_wolf_sharpe_test(
    r_a: np.ndarray,
    r_b: np.ndarray,
    tdy: float = 365.0,
    n_boot: int = 2000,
    block_len: int | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """Ledoit & Wolf (2008) Circular Block-Bootstrap test for H0: SR_A == SR_B."""
    n = min(len(r_a), len(r_b))
    ra = np.asarray(r_a[:n], dtype=np.float64)
    rb = np.asarray(r_b[:n], dtype=np.float64)
    if n < 20:
        return {"dSR": 0.0, "z_lw": 0.0, "p_lw": 1.0}

    mu_a, sd_a = float(np.mean(ra)), float(np.std(ra, ddof=1))
    mu_b, sd_b = float(np.mean(rb)), float(np.std(rb, ddof=1))
    sr_a = (mu_a / max(sd_a, 1e-12)) * math.sqrt(tdy)
    sr_b = (mu_b / max(sd_b, 1e-12)) * math.sqrt(tdy)
    diff_hat = sr_a - sr_b

    b = block_len if block_len is not None else max(5, min(30, int(round(n ** (1.0 / 3.0)))))
    k_blocks = int(math.ceil(n / b))

    # HAC / Newey-West delta-method standard error on daily moments (mu_a, mu_b, ex2_a, ex2_b)
    def _hac_var_diff(x: np.ndarray, y: np.ndarray, lag: int) -> float:
        m = np.column_stack([x, y, x * x, y * y])
        mc = m - np.mean(m, axis=0)
        ex2_x = float(np.mean(x * x))
        ex2_y = float(np.mean(y * y))
        mx, my = float(np.mean(x)), float(np.mean(y))
        vx, vy = max(1e-12, ex2_x - mx * mx), max(1e-12, ex2_y - my * my)
        grad = np.array([
            ex2_x / (vx ** 1.5),
            -ex2_y / (vy ** 1.5),
            -0.5 * mx / (vx ** 1.5),
            0.5 * my / (vy ** 1.5),
        ])
        s = mc @ grad
        gamma0 = float(np.dot(s, s) / n)
        cov_sum = gamma0
        for j in range(1, lag + 1):
            w_j = 1.0 - j / (lag + 1.0)
            gj = float(np.dot(s[j:], s[:-j]) / n)
            cov_sum += 2.0 * w_j * gj
        return max(1e-12, (cov_sum / n) * tdy)

    se_hat = math.sqrt(_hac_var_diff(ra, rb, b))
    t_obs = abs(diff_hat) / max(1e-12, se_hat)

    # Circular block bootstrap null distribution
    rng = np.random.default_rng(seed)
    idx_wrap = np.arange(n)
    ra_wrap = np.concatenate([ra, ra[:b]])
    rb_wrap = np.concatenate([rb, rb[:b]])
    t_boots = np.empty(n_boot, dtype=np.float64)

    for m_i in range(n_boot):
        starts = rng.integers(0, n, size=k_blocks)
        take = np.concatenate([idx_wrap[0:0] if False else np.arange(s, s + b) for s in starts])[:n]
        xa = ra_wrap[take]
        xb = rb_wrap[take]
        sra = (float(np.mean(xa)) / max(float(np.std(xa, ddof=1)), 1e-12)) * math.sqrt(tdy)
        srb = (float(np.mean(xb)) / max(float(np.std(xb, ddof=1)), 1e-12)) * math.sqrt(tdy)
        se_star = math.sqrt(_hac_var_diff(xa, xb, b))
        t_boots[m_i] = abs((sra - srb) - diff_hat) / max(1e-12, se_star)

    p_val = float((1.0 + np.sum(t_boots >= t_obs)) / (n_boot + 1.0))
    return {"dSR": diff_hat, "z_lw": diff_hat / max(1e-12, se_hat), "p_lw": p_val}


def hansen_spa_test(
    r_target: np.ndarray,
    r_competitors: dict[str, np.ndarray],
    q_geom: float = 0.10,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Hansen (2005) SPA test checking H0: no competitor has higher expected log-return than target."""
    names = list(r_competitors.keys())
    n = min([len(r_target)] + [len(r_competitors[k]) for k in names])
    lr_t = np.log1p(np.maximum(-0.99, np.asarray(r_target[:n], dtype=np.float64)))
    d_mat = np.column_stack([
        np.log1p(np.maximum(-0.99, np.asarray(r_competitors[k][:n], dtype=np.float64))) - lr_t
        for k in names
    ])
    d_bar = np.mean(d_mat, axis=0)
    w_sd = np.maximum(1e-12, np.std(d_mat, axis=0, ddof=1))
    t_spa = float(max(0.0, np.max(math.sqrt(n) * d_bar / w_sd)))

    # Centered SPA stationary bootstrap (Hansen 2005 consistent null)
    thresh = -np.sqrt(2.0 * math.log(max(math.e, math.log(max(n, 10)))) / n) * w_sd
    mu_null = np.where(d_bar >= thresh, d_bar, 0.0)
    d_null = d_mat - mu_null

    rng = np.random.default_rng(seed)
    spa_boots = np.empty(n_boot, dtype=np.float64)
    for b_i in range(n_boot):
        idx = np.empty(n, dtype=np.int64)
        idx[0] = int(rng.integers(0, n))
        u = rng.random(n)
        jumps = rng.integers(0, n, size=n)
        for j in range(1, n):
            idx[j] = jumps[j] if u[j] < q_geom else ((idx[j - 1] + 1) % n)
        db = np.mean(d_null[idx], axis=0)
        spa_boots[b_i] = max(0.0, float(np.max(math.sqrt(n) * db / w_sd)))

    p_spa_vs_best_comp = float((1.0 + np.sum(spa_boots >= t_spa)) / (n_boot + 1.0))
    return {"SPA_t_comp_gt_target": t_spa, "SPA_p_comp_gt_target": p_spa_vs_best_comp}
