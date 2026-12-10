"""Pareto-smoothed importance sampling (PSIS) tail diagnostics for proposal gating.

Implements the empirical Bayes Generalized Pareto Distribution (GPD) tail fit of
Zhang and Stephens (2009, Technometrics 51(3):316-325) with the weakly informative
prior shrinkage and quantile smoothing of Vehtari et al. (2024, JMLR 25(72):1-58).
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def fit_gpd_tail(exceedances: np.ndarray) -> tuple[float, float]:
    """Return (k_hat, sigma_hat) for positive sorted exceedances using Zhang-Stephens."""
    x = np.sort(np.asarray(exceedances, dtype=float))
    x = x[x > 0.0]
    m = len(x)
    if m < 5:
        return float("inf"), float("nan")

    x_max = float(x[-1])
    q25_idx = max(0, int(np.floor(0.25 * m + 0.5)) - 1)
    x_star = float(x[q25_idx])
    if x_star <= 0.0 or x_max <= 0.0:
        return float("inf"), float("nan")

    grid_n = 30 + int(np.floor(np.sqrt(m)))
    j = np.arange(1, grid_n + 1, dtype=float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        b_grid = (1.0 / x_max) + (1.0 - np.sqrt(grid_n / (j - 0.5))) / (3.0 * x_star)
        arg = 1.0 - np.outer(b_grid, x)
        if not np.all(arg > 0.0):
            arg = np.maximum(arg, np.finfo(float).tiny)
        k_grid = np.mean(np.log(arg), axis=1)
        ratio = -b_grid / k_grid
        valid_grid = np.isfinite(b_grid) & np.isfinite(k_grid) & np.isfinite(ratio) & (ratio > 0.0)
    if not np.any(valid_grid):
        return float("inf"), float("nan")

    b_grid = b_grid[valid_grid]
    k_grid = k_grid[valid_grid]
    ratio = ratio[valid_grid]
    log_lik = m * (np.log(ratio) - k_grid - 1.0)
    weights = np.exp(log_lik - logsumexp(log_lik))
    b_hat = float(np.dot(weights, b_grid))

    inner = 1.0 - b_hat * x
    if not np.all(inner > 0.0) or b_hat == 0.0:
        return float("inf"), float("nan")

    k_raw = float(np.mean(np.log(inner)))
    sigma_hat = float(-k_raw / b_hat)
    # Vehtari et al. (2024) weakly informative prior centered at 0.5 with weight 10.
    k_hat = float((m * k_raw + 5.0) / (m + 10.0))
    return k_hat, sigma_hat


def psis_diagnostics(log_ratios: np.ndarray) -> dict:
    """Compute PSIS Pareto-k and effective sample size fraction for log(target / proposal).

    Any NaN or +inf entry indicates a domain or numerical failure under the proposal
    and marks the diagnostic invalid (k_hat = inf) so the caller routes away from
    independence Metropolis-Hastings.
    """
    lw = np.asarray(log_ratios, dtype=float).ravel()
    total = len(lw)
    if total < 25:
        raise ValueError("PSIS diagnostics require at least 25 importance draws")

    has_bad = bool(np.isnan(lw).any() or np.isposinf(lw).any())
    neg_inf = int(np.isneginf(lw).sum())
    invalid = int(np.isnan(lw).sum() + np.isposinf(lw).sum())
    finite_mask = np.isfinite(lw)
    finite_count = int(finite_mask.sum())

    if not np.isposinf(lw).any() and finite_count >= 25:
        lw_max = float(np.max(lw[finite_mask]))
        shifted = np.where(finite_mask, lw - lw_max, -np.inf)
        max_raw_ratio = float(total * np.exp(-float(logsumexp(shifted))))
    else:
        lw_max = float("nan")
        shifted = np.full(total, -np.inf, dtype=float)
        max_raw_ratio = float("inf")

    if has_bad or finite_count < max(25, int(0.95 * total)):
        return {
            "valid": False,
            "k_hat": float("inf"),
            "ess_fraction": 0.0,
            "raw_ess_fraction": 0.0,
            "psis_ess_fraction": 0.0,
            "max_weight_ratio": float("inf"),
            "max_raw_weight_ratio": max_raw_ratio,
            "tail_samples": 0,
            "invalid_draws": invalid,
            "zero_density_draws": neg_inf,
        }

    raw_ess = float(np.exp(2.0 * logsumexp(shifted) - logsumexp(2.0 * shifted)) / total)

    m_tail = min(total // 5, int(np.ceil(3.0 * np.sqrt(total))))
    if m_tail < 5:
        return {
            "valid": False,
            "k_hat": float("inf"),
            "ess_fraction": 0.0,
            "raw_ess_fraction": raw_ess,
            "psis_ess_fraction": 0.0,
            "max_weight_ratio": float("inf"),
            "max_raw_weight_ratio": max_raw_ratio,
            "tail_samples": m_tail,
            "invalid_draws": invalid,
            "zero_density_draws": neg_inf,
        }

    order = np.argsort(shifted)
    sorted_lw = shifted[order]
    cutoff_lw = float(sorted_lw[total - m_tail - 1])
    if not np.isfinite(cutoff_lw):
        return {
            "valid": False,
            "k_hat": float("inf"),
            "ess_fraction": 0.0,
            "raw_ess_fraction": raw_ess,
            "psis_ess_fraction": 0.0,
            "max_weight_ratio": float("inf"),
            "max_raw_weight_ratio": max_raw_ratio,
            "tail_samples": m_tail,
            "invalid_draws": invalid,
            "zero_density_draws": neg_inf,
        }

    cutoff = float(np.exp(cutoff_lw))
    tail_ratios = np.exp(sorted_lw[total - m_tail :])
    exceedances = tail_ratios - cutoff

    # Near-constant log weights occur when the transport matches the target almost exactly.
    if float(exceedances[-1]) <= 1e-12 * max(1.0, cutoff):
        return {
            "valid": True,
            "k_hat": -0.5,
            "ess_fraction": raw_ess,
            "raw_ess_fraction": raw_ess,
            "psis_ess_fraction": raw_ess,
            "max_weight_ratio": max_raw_ratio,
            "max_raw_weight_ratio": max_raw_ratio,
            "tail_samples": m_tail,
            "invalid_draws": 0,
            "zero_density_draws": neg_inf,
        }

    k_hat, sigma_hat = fit_gpd_tail(exceedances)
    if not np.isfinite(k_hat) or not np.isfinite(sigma_hat) or sigma_hat <= 0.0:
        return {
            "valid": False,
            "k_hat": float("inf"),
            "ess_fraction": 0.0,
            "raw_ess_fraction": raw_ess,
            "psis_ess_fraction": 0.0,
            "max_weight_ratio": float("inf"),
            "max_raw_weight_ratio": max_raw_ratio,
            "tail_samples": m_tail,
            "invalid_draws": invalid,
            "zero_density_draws": neg_inf,
        }

    probs = (np.arange(1, m_tail + 1, dtype=float) - 0.5) / m_tail
    if abs(k_hat) < 1e-8:
        smoothed_tail = cutoff - sigma_hat * np.log1p(-probs)
    else:
        smoothed_tail = cutoff + sigma_hat * np.expm1(np.minimum(-k_hat * np.log1p(-probs), 500.0)) / k_hat
    max_ratio = float(tail_ratios[-1])
    smoothed_tail = np.minimum(np.maximum(smoothed_tail, cutoff), max_ratio)

    smoothed_lw = sorted_lw.copy()
    smoothed_lw[total - m_tail :] = np.log(smoothed_tail)
    lse_smoothed = float(logsumexp(smoothed_lw))
    psis_ess = float(
        np.exp(2.0 * lse_smoothed - float(logsumexp(2.0 * smoothed_lw))) / total
    )
    max_psis_ratio = float(total * np.exp(float(smoothed_lw[-1]) - lse_smoothed))
    ess_frac = min(raw_ess, psis_ess)
    return {
        "valid": True,
        "k_hat": k_hat,
        "ess_fraction": ess_frac,
        "raw_ess_fraction": raw_ess,
        "psis_ess_fraction": psis_ess,
        "max_weight_ratio": max_psis_ratio,
        "max_raw_weight_ratio": max_raw_ratio,
        "tail_samples": m_tail,
        "invalid_draws": 0,
        "zero_density_draws": neg_inf,
    }


def psis_smooth_weights(log_ratios: np.ndarray) -> tuple[np.ndarray, dict]:
    """Return normalized smoothed PSIS log-weights (logsumexp == 0) and diagnostics."""
    lw = np.asarray(log_ratios, dtype=float).ravel()
    diag = psis_diagnostics(lw)
    finite_mask = np.isfinite(lw)
    if not np.any(finite_mask):
        return np.full(len(lw), -np.log(max(len(lw), 1)), dtype=np.float64), diag

    lw_max = float(np.max(lw[finite_mask]))
    shifted = np.where(finite_mask, lw - lw_max, -np.inf)
    if not diag["valid"] or diag["k_hat"] <= -0.499999:
        norm_lw = shifted - float(logsumexp(shifted))
        return np.ascontiguousarray(norm_lw, dtype=np.float64), diag

    total = len(lw)
    m_tail = int(diag["tail_samples"])
    order = np.argsort(shifted)
    sorted_lw = shifted[order]
    cutoff = float(np.exp(sorted_lw[total - m_tail - 1]))
    tail_ratios = np.exp(sorted_lw[total - m_tail :])
    exceedances = tail_ratios - cutoff
    k_hat, sigma_hat = fit_gpd_tail(exceedances)
    if not (np.isfinite(k_hat) and np.isfinite(sigma_hat) and sigma_hat > 0.0):
        norm_lw = shifted - float(logsumexp(shifted))
        return np.ascontiguousarray(norm_lw, dtype=np.float64), diag

    probs = (np.arange(1, m_tail + 1, dtype=float) - 0.5) / m_tail
    if abs(k_hat) < 1e-8:
        smoothed_tail = cutoff - sigma_hat * np.log1p(-probs)
    else:
        smoothed_tail = cutoff + sigma_hat * np.expm1(np.minimum(-k_hat * np.log1p(-probs), 500.0)) / k_hat
    smoothed_tail = np.minimum(np.maximum(smoothed_tail, cutoff), float(tail_ratios[-1]))

    smoothed_sorted = sorted_lw.copy()
    smoothed_sorted[total - m_tail :] = np.log(smoothed_tail)
    out = np.empty(total, dtype=np.float64)
    out[order] = smoothed_sorted
    out -= float(logsumexp(out))
    return out, diag
