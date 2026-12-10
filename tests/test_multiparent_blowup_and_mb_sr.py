"""Unit and regression tests for 3-point multi-parent partial-precision Rao-Blackwell
blow-up pull-back (full-batch & shared mini-batch), bounded shared-batch sL-BFGS pilot,
and anchor control-variate PSIS-SIR."""
from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.special import expit, logsumexp

from weftmc import MiniBatchTarget, diagnose, fit_minibatch_vi, fit_sr_vi, fit_vi, sample
from weftmc.blowup import MultiParentPulledBackTarget, discover_perblock_multiparent_blowup


class _SyntheticMultiParentBaseTarget:
    """Non-quadratic multi-parent base target for finite-difference Jacobian and gradient checks."""

    def __init__(self, d: int = 14):
        self.dimension = d
        rng = np.random.default_rng(20261209)
        self.shift = rng.normal(scale=0.4, size=d)
        self.A = rng.normal(scale=0.25, size=(d, d))
        self.P = np.eye(d) + self.A.T @ self.A

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        dq = rows - self.shift[None, :]
        p_dq = dq @ self.P
        lp = -0.5 * np.einsum("ij,ij->i", dq, p_dq) - 0.01 * np.sum(dq ** 4, axis=1)
        if not score:
            return lp
        grad = -p_dq - 0.04 * (dq ** 3)
        return lp, grad


class _DiscoveryWithSymmetricCorrTarget:
    """Multi-block target with SD parent (alpha=-2), precision parent (alpha=+1),
    hyper-mean couplings, AND a symmetric U-shaped correlation coordinate that must be rejected."""

    def __init__(self):
        # Block layout:
        # 0: log_sigma (SD parent for u, alpha = -2)
        # 1: log_tau   (precision parent for w, alpha = +1)
        # 2: mu_u      (hyper-mean for u, slope = 1.0)
        # 3: mu_w      (hyper-mean for w, slope = -0.6)
        # 4: rho_raw   (symmetric U-shaped correlation parameter: curvature ~ cosh(rho_raw)^2)
        # 5..12: u.1..u.8   (8 children)
        # 13..20: w.1..w.8  (8 children)
        self.dimension = 21
        self.param_names = (
            ["log_sigma", "log_tau", "mu_u", "mu_w", "rho_raw"]
            + [f"u.{i + 1}" for i in range(8)]
            + [f"w.{i + 1}" for i in range(8)]
        )
        self.w0_u = np.linspace(0.25, 1.65, 8)
        self.w0_w = np.linspace(0.10, 0.90, 8)
        self.c_u = 1.4
        self.c_w = 0.85

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        v_sig = rows[:, 0:1]
        v_tau = rows[:, 1:2]
        mu_u = rows[:, 2:3]
        mu_w = rows[:, 3:4]
        rho_raw = rows[:, 4:5]
        u = rows[:, 5:13]
        w = rows[:, 13:21]

        k_u = self.c_u * np.exp(-2.0 * v_sig)
        k_w = self.c_w * np.exp(+1.0 * v_tau)
        # Symmetric U-shaped curvature multiplier (1 / (1 - tanh(rho_raw)^2) = cosh(rho_raw)^2):
        # H(+1) == H(-1), so (H(+1) - H(0)) * (H(0) - H(-1)) < 0 -> must NOT be falsely classified as exponential!
        sym_pen = 0.25 * (np.cosh(np.clip(rho_raw, -5.0, 5.0)) ** 2)

        du = u - mu_u
        dw = w - (-0.6 * mu_w)
        lp = (
            -0.5 * np.sum(rows[:, :5] ** 2, axis=1)
            - 0.5 * np.sum(self.w0_u[None, :] * (u - 0.3) ** 2, axis=1)
            - 0.5 * np.sum(self.w0_w[None, :] * (w + 0.2) ** 2, axis=1)
            - 0.5 * np.sum(k_u * (du ** 2), axis=1)
            - 0.5 * np.sum(k_w * (dw ** 2), axis=1)
            - 0.5 * np.sum(sym_pen * (u ** 2), axis=1)
        )
        if not score:
            return lp

        G = np.zeros_like(rows)
        G[:, :5] = -rows[:, :5]
        G[:, 0] += np.sum(k_u * (du ** 2), axis=1)
        G[:, 1] += -0.5 * np.sum(k_w * (dw ** 2), axis=1)
        G[:, 2] += np.sum(k_u * du, axis=1)
        G[:, 3] += -0.6 * np.sum(k_w * dw, axis=1)
        G[:, 4] += -0.25 * np.sum(
            np.sinh(2.0 * np.clip(rho_raw, -5.0, 5.0)) * (u ** 2), axis=1
        )
        G[:, 5:13] = -self.w0_u[None, :] * (u - 0.3) - k_u * du - sym_pen * u
        G[:, 13:21] = -self.w0_w[None, :] * (w + 0.2) - k_w * dw
        return lp, G


class _ExactGaussianFunnelHierarchy:
    """Hierarchical random-effects funnel with exact 1D numerical quadrature ground truth.

    Model:
      v = log_tau ~ N(v_prior, s_v^2)
      mu_0        ~ N(0, s_mu^2)
      u_j | mu_0, v ~ N(mu_0, exp(2 * v)),  j = 1..J
      y_i | u_{g[i]} ~ N(u_{g[i]}, sigma_y^2),  i = 1..N

    In centered coordinates (mu_0, v, u_1..u_J), joint MAP pins v deep in the funnel neck
    when group counts are sparse or moderate. Exact marginal moments of (mu_0, v, u_1..u_J)
    are available in closed form via 1D quadrature over v!
    """

    def __init__(
        self,
        *,
        J: int = 36,
        obs_per_group: np.ndarray | None = None,
        true_v: float = -0.35,
        true_mu0: float = 1.25,
        sigma_y: float = 2.2,
        v_prior: float = -0.6,
        s_v: float = 1.15,
        s_mu: float = 2.0,
        seed: int = 2026,
    ):
        rng = np.random.default_rng(seed)
        self.J = J
        self.dimension = 2 + J
        self.param_names = ["mu_0", "log_tau"] + [f"u.{j + 1}" for j in range(J)]
        self.sigma_y = sigma_y
        self.v_prior = v_prior
        self.s_v = s_v
        self.s_mu = s_mu

        if obs_per_group is None:
            # Sparse uneven groups: many 1-2 obs groups + a few 6-8 obs groups -> classic partial-precision funnel!
            counts = np.array([1 if j % 4 != 0 else 6 for j in range(J)], dtype=np.int64)
        else:
            counts = np.asarray(obs_per_group, dtype=np.int64)
        self.counts = counts
        self.N = int(np.sum(counts))
        self.group_idx = np.repeat(np.arange(J, dtype=np.int64), counts)
        u_true = true_mu0 + math.exp(true_v) * rng.normal(size=J)
        self.y = u_true[self.group_idx] + sigma_y * rng.normal(size=self.N)

        self.group_y_sum = np.bincount(self.group_idx, weights=self.y, minlength=J)
        self.group_y_sq = float(np.sum(self.y * self.y))
        self.mean_exact, self.sd_exact = self._compute_exact_moments()

    def _compute_exact_moments(self) -> tuple[np.ndarray, np.ndarray]:
        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        w_j = self.counts.astype(np.float64) * inv_sy2  # (J,)
        a_j = self.group_y_sum * inv_sy2                 # (J,)

        v_grid = np.linspace(self.v_prior - 6.5 * self.s_v, self.v_prior + 6.5 * self.s_v, 2500)
        dv = float(v_grid[1] - v_grid[0])
        k_v = np.exp(-2.0 * v_grid)[:, None]             # (G, 1), tau^{-2}
        p_j = w_j[None, :] + k_v                         # (G, J), conditional precision of u_j | mu_0, v

        # Integrate out u_1..u_J given (mu_0, v):
        # u_j | mu_0, v, y ~ N((a_j + k_v * mu_0) / p_j, 1 / p_j)
        # Marginal precision & linear term for mu_0 | v, y:
        lam_j = k_v / p_j                                # (G, J)
        eff_w_j = (w_j[None, :] * k_v) / p_j             # w_j * k_v / (w_j + k_v)
        prec_mu = (1.0 / (self.s_mu ** 2)) + np.sum(eff_w_j, axis=1)  # (G,)
        lin_mu = np.sum(lam_j * a_j[None, :], axis=1)                 # (G,)
        mean_mu_given_v = lin_mu / prec_mu
        var_mu_given_v = 1.0 / prec_mu

        # Marginal log p(v | y) up to additive constant:
        log_p_v = (
            -0.5 * ((v_grid - self.v_prior) / self.s_v) ** 2
            - self.J * v_grid
            - 0.5 * np.sum(np.log(p_j), axis=1)
            + 0.5 * np.sum((a_j[None, :] ** 2) / p_j, axis=1)
            - 0.5 * np.log(prec_mu)
            + 0.5 * (lin_mu ** 2) / prec_mu
        )
        log_w = log_p_v - float(logsumexp(log_p_v))
        w_grid = np.exp(log_w)
        assert dv > 0.0

        mean_v = float(np.sum(w_grid * v_grid))
        var_v = float(np.sum(w_grid * ((v_grid - mean_v) ** 2)))

        mean_mu = float(np.sum(w_grid * mean_mu_given_v))
        var_mu = float(np.sum(w_grid * (var_mu_given_v + (mean_mu_given_v - mean_mu) ** 2)))

        mean_u_given_v = (a_j[None, :] + k_v * mean_mu_given_v[:, None]) / p_j
        var_u_given_v = (1.0 / p_j) + (lam_j ** 2) * var_mu_given_v[:, None]
        mean_u = np.sum(w_grid[:, None] * mean_u_given_v, axis=0)
        var_u = np.sum(w_grid[:, None] * (var_u_given_v + (mean_u_given_v - mean_u[None, :]) ** 2), axis=0)

        mean_all = np.concatenate([[mean_mu, mean_v], mean_u])
        sd_all = np.sqrt(np.concatenate([[var_mu, var_v], var_u]))
        return mean_all, sd_all

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        mu0 = rows[:, 0:1]
        v = np.clip(rows[:, 1:2], -30.0, 30.0)
        u = rows[:, 2:]
        bad = np.abs(rows[:, 1]) > 28.0

        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        k_v = np.exp(-2.0 * v)
        du = u - mu0

        # Exact sufficient-statistic likelihood: sum_i (y_i - u_{g[i]})^2 = sum_i y_i^2 - 2 sum_j ysum_j u_j + sum_j n_j u_j^2
        quad_lik = (
            self.group_y_sq
            - 2.0 * (u @ self.group_y_sum)
            + np.sum((u * u) * self.counts[None, :], axis=1)
        )
        lp = (
            -0.5 * (mu0[:, 0] / self.s_mu) ** 2
            - 0.5 * ((v[:, 0] - self.v_prior) / self.s_v) ** 2
            - self.J * v[:, 0]
            - 0.5 * np.sum(k_v * (du * du), axis=1)
            - 0.5 * inv_sy2 * quad_lik
        )
        lp = np.where(bad | ~np.isfinite(lp), np.nan, lp)
        if not score:
            return lp

        G = np.empty_like(rows)
        G[:, 0] = -mu0[:, 0] / (self.s_mu ** 2) + np.sum(k_v * du, axis=1)
        G[:, 1] = -(v[:, 0] - self.v_prior) / (self.s_v ** 2) - self.J + np.sum(k_v * (du * du), axis=1)
        G[:, 2:] = -k_v * du + inv_sy2 * (self.group_y_sum[None, :] - self.counts[None, :] * u)
        G[np.isnan(lp)] = np.nan
        return lp, G

    def minibatch_logp_grad(self, q: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        scale = float(self.N) / float(len(idx))
        inv_sy2 = 1.0 / (self.sigma_y ** 2)
        mu0 = float(q[0])
        v = float(np.clip(q[1], -25.0, 25.0))
        u = q[2:]
        k_v = math.exp(-2.0 * v)
        du = u - mu0

        g_sub = self.group_idx[idx]
        y_sub = self.y[idx]
        res = y_sub - u[g_sub]

        lp = (
            -0.5 * (mu0 / self.s_mu) ** 2
            - 0.5 * ((v - self.v_prior) / self.s_v) ** 2
            - self.J * v
            - 0.5 * k_v * float(np.sum(du * du))
            - 0.5 * scale * inv_sy2 * float(np.sum(res * res))
        )
        score = np.empty_like(q)
        score[0] = -mu0 / (self.s_mu ** 2) + k_v * float(np.sum(du))
        score[1] = -(v - self.v_prior) / (self.s_v ** 2) - self.J + k_v * float(np.sum(du * du))
        lik_g = np.bincount(g_sub, weights=res, minlength=self.J)
        score[2:] = -k_v * du + scale * inv_sy2 * lik_g
        return lp, score


class _CenteredBernoulliFunnelGLMM:
    """Sparse centered hierarchical Bernoulli-logit funnel GLMM (d = 40, J = 36)."""

    def __init__(self, J: int = 36, seed: int = 1234):
        rng = np.random.default_rng(seed)
        self.J = J
        self.dimension = 4 + J
        self.param_names = ["alpha", "beta.1", "beta.2", "log_tau"] + [f"u.{j + 1}" for j in range(J)]
        counts = np.array([2 if j % 5 != 0 else 8 for j in range(J)], dtype=np.int64)
        self.group_idx = np.repeat(np.arange(J, dtype=np.int64), counts)
        self.N = len(self.group_idx)
        self.X = rng.normal(size=(self.N, 2))
        u_true = 0.70 * rng.normal(size=J)
        eta_true = -0.4 + self.X @ np.array([0.8, -0.6]) + u_true[self.group_idx]
        self.y = rng.binomial(1, expit(eta_true)).astype(np.float64)

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        alpha = rows[:, 0:1]
        beta = rows[:, 1:3]
        v = np.clip(rows[:, 3:4], -25.0, 25.0)
        u = rows[:, 4:]
        bad = np.abs(rows[:, 3]) > 24.0

        k_v = np.exp(-2.0 * v)
        eta = alpha + beta @ self.X.T + u[:, self.group_idx]  # (M, N)
        # Stable log Bernoulli likelihood: y * eta - log(1 + exp(eta))
        log1p_exp = np.logaddexp(0.0, eta)
        lp_lik = np.sum(self.y[None, :] * eta - log1p_exp, axis=1)
        lp = (
            -0.5 * (rows[:, 0] / 2.5) ** 2
            - 0.5 * np.sum((beta / 2.5) ** 2, axis=1)
            - 0.5 * ((v[:, 0] + 0.3) / 1.1) ** 2
            - self.J * v[:, 0]
            - 0.5 * np.sum(k_v * (u * u), axis=1)
            + lp_lik
        )
        lp = np.where(bad | ~np.isfinite(lp), np.nan, lp)
        if not score:
            return lp

        p_prob = expit(eta)
        diff = self.y[None, :] - p_prob  # (M, N)
        G = np.empty_like(rows)
        G[:, 0] = -rows[:, 0] / (2.5 ** 2) + np.sum(diff, axis=1)
        G[:, 1:3] = -beta / (2.5 ** 2) + diff @ self.X
        G[:, 3] = -(v[:, 0] + 0.3) / (1.1 ** 2) - self.J + np.sum(k_v * (u * u), axis=1)
        # Group-wise sum of diff
        G_u = np.zeros_like(u)
        for j in range(self.J):
            mask_j = self.group_idx == j
            G_u[:, j] = np.sum(diff[:, mask_j], axis=1)
        G[:, 4:] = -k_v * u + G_u
        G[np.isnan(lp)] = np.nan
        return lp, G


class TestMultiParentBlowupAndMiniBatchSR(unittest.TestCase):
    def test_multiparent_pullback_inverse_jacobian_and_exact_gradients(self):
        base = _SyntheticMultiParentBaseTarget(d=14)
        # Parents: 0 (alpha=-2), 1 (alpha=+1); hyper-means: [2, 3]; non-child scalar: 4; children: 5..13 (9)
        children = list(range(5, 14))
        rng = np.random.default_rng(42)
        spec = {
            "children": children,
            "w0": rng.uniform(0.15, 2.5, size=len(children)),
            "a0": rng.normal(scale=0.5, size=len(children)),
            "hm_cols": [2, 3],
            "hm_q0": np.array([0.2, -0.3], dtype=np.float64),
            "parent_terms": [
                {
                    "parent": 0,
                    "parent_name": "log_sigma",
                    "child_positions": list(range(len(children))),
                    "alpha": np.full(len(children), -2.0),
                    "c_prior": rng.uniform(0.6, 1.4, size=len(children)),
                    "mu0": rng.normal(scale=0.3, size=len(children)),
                    "hm_M": rng.normal(scale=0.5, size=(len(children), 2)),
                },
                {
                    "parent": 1,
                    "parent_name": "log_tau",
                    "child_positions": [0, 2, 4, 6, 8],
                    "alpha": np.full(5, 1.0),
                    "c_prior": rng.uniform(0.5, 1.2, size=5),
                    "mu0": rng.normal(scale=0.25, size=5),
                    "hm_M": rng.normal(scale=0.4, size=(5, 2)),
                },
            ],
        }
        pb = MultiParentPulledBackTarget(base, spec)

        # 1) Round-trip forward_map <-> inverse_map including extreme tail |alpha * xi_p| > 16
        Xi_test = rng.normal(scale=1.4, size=(12, base.dimension))
        Xi_test[0, 0] = 9.25   # |alpha * xi_0| = 18.5 > 16 (soft-clamped regime!)
        Xi_test[1, 0] = -8.75  # |alpha * xi_0| = 17.5 > 16
        Xi_test[2, 1] = 19.0   # |alpha * xi_1| = 19.0 > 16
        Q_mapped, log_jac = pb.forward_map(Xi_test)
        Xi_rec = pb.inverse_map(Q_mapped)
        np.testing.assert_allclose(Xi_rec, Xi_test, atol=1e-11, rtol=1e-11)
        xi_1d_rec = pb.inverse_map(Q_mapped[0])
        np.testing.assert_allclose(xi_1d_rec, Xi_test[0], atol=1e-11, rtol=1e-11)

        # 2) score=False and score=True return identical log densities
        lp_no_score = pb.evaluate(Xi_test, score=False)
        lp_with_score, G_xi = pb.evaluate(Xi_test, score=True)
        np.testing.assert_allclose(lp_no_score, lp_with_score, atol=1e-13, rtol=1e-13)

        # 3) Exact finite-difference verification of log-Jacobian and full chain-rule gradient
        #    at both interior and soft-clamped tail points!
        eps = 1e-6
        for row_idx in (0, 1, 2, 5):
            xi0 = Xi_test[row_idx]
            jac_fd = np.empty((base.dimension, base.dimension), dtype=np.float64)
            grad_fd = np.empty(base.dimension, dtype=np.float64)
            for j in range(base.dimension):
                dxi = np.zeros(base.dimension, dtype=np.float64)
                dxi[j] = eps
                qp, _ = pb.forward_one(xi0 + dxi)
                qm, _ = pb.forward_one(xi0 - dxi)
                jac_fd[:, j] = (qp - qm) / (2.0 * eps)
                lpp = float(pb.evaluate((xi0 + dxi)[None, :], score=False)[0])
                lpm = float(pb.evaluate((xi0 - dxi)[None, :], score=False)[0])
                grad_fd[j] = (lpp - lpm) / (2.0 * eps)

            sign, ld_fd = np.linalg.slogdet(jac_fd)
            self.assertGreater(sign, 0.0)
            np.testing.assert_allclose(log_jac[row_idx], ld_fd, atol=1e-6, rtol=1e-6)
            np.testing.assert_allclose(G_xi[row_idx], grad_fd, atol=1e-6, rtol=1e-6)

            # Verify 1D pullback matches 2D evaluate identically
            q0, _ = pb.forward_one(xi0)
            lp_q0, g_q0 = base.evaluate(q0[None, :], score=True)
            lp_1d, g_1d = pb.pullback_grad_1d(xi0, float(lp_q0[0]), g_q0[0])
            self.assertAlmostEqual(float(lp_1d), float(lp_with_score[row_idx]), places=12)
            np.testing.assert_allclose(g_1d, G_xi[row_idx], atol=1e-12, rtol=1e-12)

    def test_3point_perblock_discovery_and_symmetric_correlation_rejection(self):
        tgt = _DiscoveryWithSymmetricCorrTarget()

        def eval_rows(X: np.ndarray) -> np.ndarray:
            _, G = tgt.evaluate(X, score=True)
            return G

        spec = discover_perblock_multiparent_blowup(
            eval_rows,
            tgt.dimension,
            unc_names=tgt.param_names,
            base_point=np.array([0.3, -0.2, 0.5, -0.4, 0.7] + [0.0] * 16),
        )
        self.assertEqual(spec["children"], list(range(5, 21)))
        by_parent = {t["parent_name"]: t for t in spec["parent_terms"]}
        # Must discover log_sigma (alpha=-2) and log_tau (alpha=+1), and MUST reject rho_raw!
        self.assertIn("log_sigma", by_parent)
        self.assertIn("log_tau", by_parent)
        self.assertNotIn("rho_raw", by_parent)

        t_sig = by_parent["log_sigma"]
        np.testing.assert_allclose(t_sig["alpha"], -2.0, atol=1e-12)
        np.testing.assert_allclose(t_sig["c_prior"], tgt.c_u, atol=1e-3, rtol=1e-3)

        t_tau = by_parent["log_tau"]
        np.testing.assert_allclose(t_tau["alpha"], 1.0, atol=1e-12)
        np.testing.assert_allclose(t_tau["c_prior"], tgt.c_w, atol=1e-3, rtol=1e-3)

        # Hyper-mean slopes: mu_u has slope +1.0 on u, mu_w has slope -0.6 on w
        hm_names = [tgt.param_names[idx] for idx in spec["hm_cols"]]
        self.assertIn("mu_u", hm_names)
        self.assertIn("mu_w", hm_names)
        mu_u_col = hm_names.index("mu_u")
        mu_w_col = hm_names.index("mu_w")
        np.testing.assert_allclose(t_sig["hm_M"][:, mu_u_col], 1.0, atol=1e-3)
        np.testing.assert_allclose(t_tau["hm_M"][:, mu_w_col], -0.6, atol=1e-3)

    def test_high_j_centered_funnel_sr_vi_accuracy_determinism_and_sampler(self):
        # 1) Exact analytical check on J=36 centered Gaussian funnel with sparse uneven groups
        hier = _ExactGaussianFunnelHierarchy(J=36, seed=2026)
        res1 = fit_sr_vi(hier, draws=4000, threads=1, seed=911, warn_unreliable=False)
        res4 = fit_sr_vi(hier, draws=4000, threads=4, seed=911, warn_unreliable=False)

        # Bit-for-bit thread determinism across threads=1 and threads=4
        np.testing.assert_array_equal(res1.draws, res4.draws)
        np.testing.assert_array_equal(res1.proposal_draws, res4.proposal_draws)

        self.assertEqual(res1.diagnostics.get("selected_kind"), "multiparent_blowup")
        self.assertTrue(res1.diagnostics["multiparent_blowup"]["accepted"])
        self.assertTrue(res1.psis["valid"])
        self.assertLessEqual(res1.psis["k_hat"], 0.60)
        self.assertEqual(res1.reliability()["status"], "reliable")

        est_mean = np.mean(res1.draws, axis=0)
        est_sd = np.std(res1.draws, axis=0, ddof=1)
        rmse_z = float(np.sqrt(np.mean(((est_mean - hier.mean_exact) / hier.sd_exact) ** 2)))
        se_mae_pct = float(100.0 * np.mean(np.abs(est_sd - hier.sd_exact) / hier.sd_exact))
        self.assertLess(rmse_z, 0.08)
        self.assertLess(se_mae_pct, 5.0)
        # Specifically verify log_tau (index 1) escaped the centered MAP neck
        self.assertLess(abs(est_mean[1] - hier.mean_exact[1]) / hier.sd_exact[1], 0.12)
        self.assertLess(abs(est_sd[1] - hier.sd_exact[1]) / hier.sd_exact[1], 0.10)

        # PosteriorInsights / diagnose() preserves funnel_couplings on original coordinates
        ins = diagnose(res1)
        self.assertGreaterEqual(len(ins.funnel_couplings), 1)
        self.assertEqual(ins.funnel_couplings[0].parent_name, "log_tau")

        # Pure chart sampling and sample(target, vi_res) compatibility
        chart_draws = res1.sample_chart(draws=512, seed=911)
        self.assertEqual(chart_draws.shape, (512, hier.dimension))
        self.assertTrue(np.all(np.isfinite(chart_draws)))

        mcmc_draws, mcmc_info = sample(hier, res1, chains=2, warmup=40, draws=40, threads=1, seed=911)
        self.assertEqual(mcmc_draws.shape, (2, 40, hier.dimension))
        self.assertIn("production_kernel", mcmc_info)

        # 2) Non-Gaussian sparse centered Bernoulli-logit funnel GLMM (d=40, J=36)
        glmm = _CenteredBernoulliFunnelGLMM(J=36, seed=1234)
        res_aff = fit_vi(glmm, draws=3000, transport="affine", refine="never", threads=1, seed=911, warn_unreliable=False)
        res_glmm = fit_sr_vi(glmm, draws=3000, threads=1, seed=911, warn_unreliable=False)
        self.assertTrue(res_glmm.diagnostics["multiparent_blowup"]["accepted"])
        self.assertTrue(res_glmm.psis["valid"])
        self.assertLessEqual(res_glmm.psis["k_hat"], 0.65)
        self.assertLess(res_glmm.psis["k_hat"], res_aff.psis["k_hat"] - 0.15)

    def test_minibatch_sr_vi_uncentered_shift_blowup_and_control_variate_psis(self):
        # Part A: Uncentered shifted regression (|mu_*| ~ 55) + bounded sL-BFGS pilot + CV-PSIS-SIR
        rng = np.random.default_rng(707)
        N, d = 3200, 14
        X = rng.normal(size=(N, d))
        w_true = np.linspace(35.0, 68.0, d) * rng.choice([-1.0, 1.0], size=d)
        sigma_y = 1.5
        y = X @ w_true + sigma_y * rng.normal(size=N)
        prior_prec = np.full(d, 1e-4)  # weak prior so posterior mode stays at |w| ~ 35..68
        inv_s2 = 1.0 / (sigma_y ** 2)
        H_exact = np.diag(prior_prec) + inv_s2 * (X.T @ X)
        Sigma_exact = np.linalg.inv(H_exact)
        mu_exact = Sigma_exact @ (inv_s2 * (X.T @ y))
        sd_exact = np.sqrt(np.diag(Sigma_exact))

        def mb_shifted_fn(q: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
            scale = float(N) / float(len(idx))
            Xb = X[idx]
            res = y[idx] - Xb @ q
            lp = -0.5 * float(np.sum(prior_prec * (q * q))) - 0.5 * scale * inv_s2 * float(np.sum(res * res))
            g = -(prior_prec * q) + scale * inv_s2 * (Xb.T @ res)
            return lp, g

        def mb_shifted_batched(Q: np.ndarray, idx_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            B = idx_mat.shape[1]
            scale = float(N) / float(B)
            Xb = X[idx_mat]
            yb = y[idx_mat]
            res = yb - np.einsum("cbd,cd->cb", Xb, Q)
            lp = -0.5 * np.sum((Q * Q) * prior_prec[None, :], axis=1) - 0.5 * scale * inv_s2 * np.sum(res * res, axis=1)
            g = -(Q * prior_prec[None, :]) + scale * inv_s2 * np.einsum("cbd,cb->cd", Xb, res)
            return lp, g

        mb_shift = MiniBatchTarget(
            mb_shifted_fn,
            batched_minibatch_fn=mb_shifted_batched,
            dimension=d,
            num_obs=N,
            batch_size=160,
        )
        res_shift = fit_sr_vi(mb_shift, draws=2000, epochs=18.0, method="waives", chains=6, seed=2026)
        self.assertEqual(res_shift.diagnostics["optimizer"], "slbfgs_adamw")
        self.assertEqual(res_shift.psis["mode"], "control_variate_subsample")
        self.assertTrue(res_shift.psis["valid"])
        self.assertLess(res_shift.psis["k_hat"], 0.55)
        self.assertEqual(res_shift.reliability()["status"], "reliable")

        est_m = np.mean(res_shift.draws, axis=0)
        est_s = np.std(res_shift.draws, axis=0, ddof=1)
        mean_rmse = float(np.linalg.norm(est_m - mu_exact) / np.sqrt(d))
        sd_rel_err = float(np.linalg.norm(est_s - sd_exact) / np.linalg.norm(sd_exact))
        self.assertLess(mean_rmse, 0.02)
        self.assertLess(sd_rel_err, 0.16)

        # Score-only callback safety with optimizer="slbfgs_adamw"
        mb_score_only = MiniBatchTarget(
            lambda q, idx: mb_shifted_fn(q, idx)[1],
            dimension=d,
            num_obs=N,
            batch_size=160,
        )
        res_so = fit_minibatch_vi(
            mb_score_only,
            draws=1000,
            epochs=16.0,
            method="svrg",
            optimizer="slbfgs_adamw",
            weight_decay=0.0,
            seed=2026,
        )
        self.assertLess(float(np.linalg.norm(res_so.mean - mu_exact) / np.sqrt(d)), 0.02)

        # Part B: Hierarchical MiniBatchTarget with shared-batch multi-parent blow-up + CV-PSIS-SIR
        J_mb = 20
        counts_mb = np.full(J_mb, 20, dtype=np.int64)  # N = 400 >= 16 * 20 = 320, batch_size = 40 >= 20
        counts_mb[:10] = 6
        counts_mb[10:] = 34  # N = 400 with strong heterogeneity across groups
        hier_mb_prob = _ExactGaussianFunnelHierarchy(
            J=J_mb,
            obs_per_group=counts_mb,
            true_v=-0.30,
            sigma_y=3.0,
            seed=909,
        )
        mb_hier = MiniBatchTarget(
            hier_mb_prob.minibatch_logp_grad,
            dimension=hier_mb_prob.dimension,
            num_obs=hier_mb_prob.N,
            batch_size=40,
            param_names=hier_mb_prob.param_names,
        )
        res_hmb = fit_sr_vi(mb_hier, draws=2500, epochs=22.0, method="waives", chains=6, seed=911, warn_unreliable=False)
        self.assertEqual(res_hmb.diagnostics["selected_kind"], "multiparent_blowup")
        self.assertTrue(res_hmb.diagnostics["multiparent_blowup"]["accepted"])
        self.assertEqual(res_hmb.psis["mode"], "control_variate_subsample")
        self.assertTrue(res_hmb.psis["valid"])
        self.assertLess(res_hmb.psis["k_hat"], 0.65)

        h_mean = np.mean(res_hmb.draws, axis=0)
        h_sd = np.std(res_hmb.draws, axis=0, ddof=1)
        h_rmse_z = float(np.sqrt(np.mean(((h_mean - hier_mb_prob.mean_exact) / hier_mb_prob.sd_exact) ** 2)))
        h_se_mae = float(100.0 * np.mean(np.abs(h_sd - hier_mb_prob.sd_exact) / hier_mb_prob.sd_exact))
        self.assertLess(h_rmse_z, 0.12)
        self.assertLess(h_se_mae, 10.0)

    def test_unnamed_funnel_fallback_and_pullback_nuts_refinement(self):
        # Strip param_names to verify C++ parent_couplings block discovery fallback,
        # and run refine=True to verify pullback-space multi-chain NUTS refinement.
        hier_named = _ExactGaussianFunnelHierarchy(J=24, seed=404)

        class _UnnamedFunnelTarget:
            dimension = hier_named.dimension

            def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
                return hier_named.evaluate(q, score=score, strict=strict)

        unnamed = _UnnamedFunnelTarget()
        res_sr = fit_sr_vi(unnamed, draws=2500, threads=1, seed=911, warn_unreliable=False)
        self.assertEqual(res_sr.diagnostics.get("selected_kind"), "multiparent_blowup")
        self.assertTrue(res_sr.diagnostics["multiparent_blowup"]["accepted"])
        self.assertLessEqual(res_sr.psis["k_hat"], 0.65)

        res_ref = fit_vi(unnamed, draws=600, refine="always", threads=1, seed=911, warn_unreliable=False)
        self.assertTrue(res_ref.diagnostics["ensemble_refinement"]["enabled"])
        self.assertTrue(res_ref.diagnostics["ensemble_refinement"].get("pullback_space", False))
        self.assertIsNotNone(res_ref.ensemble_draws_3d)
        self.assertEqual(res_ref.draws.shape, (600, unnamed.dimension))

        ref_mean = np.mean(res_ref.draws, axis=0)
        ref_sd = np.std(res_ref.draws, axis=0, ddof=1)
        ref_rmse_z = float(np.sqrt(np.mean(((ref_mean - hier_named.mean_exact) / hier_named.sd_exact) ** 2)))
        ref_se_mae = float(100.0 * np.mean(np.abs(ref_sd - hier_named.sd_exact) / hier_named.sd_exact))
        self.assertLess(ref_rmse_z, 0.12)
        self.assertLess(ref_se_mae, 10.0)

    def test_iw_waives_debiases_skewed_heavy_tailed_and_heteroskedastic_minibatch(self):
        from scipy.special import digamma

        rng = np.random.default_rng(2026)
        N, d, B = 2000, 30, 100
        noise_scale_obs = np.linspace(0.5, 6.0, d)
        E_obs = rng.standard_normal((N, d)) * noise_scale_obs[None, :]
        E_obs -= E_obs.mean(axis=0, keepdims=True)

        # 1) Correlated rank-4 Gaussian with heteroskedastic mini-batch score noise (Sigma_SG != P)
        true_mu_g = rng.uniform(-1.5, 1.5, size=d)
        true_sd_g = np.exp(np.linspace(-0.8, 0.8, d))
        U_orth, _ = np.linalg.qr(rng.standard_normal((d, 4)))
        Sigma_g = (
            np.diag(true_sd_g**2)
            + (true_sd_g[:, None] * U_orth)
            @ np.diag([4.0, 2.5, 1.5, 1.0])
            @ (true_sd_g[:, None] * U_orth).T
        )
        P_g = np.linalg.inv(Sigma_g)
        true_marg_sd_g = np.sqrt(np.diag(Sigma_g))

        def mb_gauss(x: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
            diff = x - true_mu_g
            lp_exact = -0.5 * float(diff @ (P_g @ diff))
            s_exact = -(P_g @ diff)
            e_mean = E_obs[idx].mean(axis=0) * (N / max(len(idx), 1)) * 0.05
            return lp_exact + float(diff @ e_mean), s_exact + e_mean

        t_g = MiniBatchTarget(mb_gauss, dimension=d, num_obs=N, batch_size=B)
        res_w_g = fit_vi(t_g, method="waives", chains=8, epochs=12.0, rank=8, seed=42)
        res_iw_g = fit_vi(t_g, method="iw_waives", chains=8, epochs=12.0, rank=8, seed=42)

        self.assertEqual(res_iw_g.diagnostics["fitter"], "minibatch_iw_waives_iv")
        self.assertGreater(res_iw_g.diagnostics["cragg_donald_f"], 25.0)
        z_iw_g = float(np.sqrt(np.mean(((res_iw_g.mean - true_mu_g) / true_marg_sd_g) ** 2)))
        sd_w_g = float(np.mean(np.abs(res_w_g.marginal_scales - true_marg_sd_g) / true_marg_sd_g))
        sd_iw_g = float(np.mean(np.abs(res_iw_g.marginal_scales - true_marg_sd_g) / true_marg_sd_g))
        self.assertLess(z_iw_g, 0.08)
        self.assertLess(sd_iw_g, 0.10)
        self.assertLess(sd_iw_g, sd_w_g)

        # 2) Skewed Log-Gamma(2, 2) + Heavy-Tailed Student-t_4 + Gaussian with Sigma_SG != P
        true_mu_sh = np.zeros(d)
        true_sd_sh = np.zeros(d)
        true_mu_sh[:10] = float(digamma(2.0) - np.log(2.0))
        true_sd_sh[:10] = float(np.sqrt((np.pi**2 / 6.0) - 1.0))
        true_mu_sh[10:20] = 1.0
        true_sd_sh[10:20] = float(1.4 * np.sqrt(2.0))
        true_mu_sh[20:] = -0.5
        true_sd_sh[20:] = 0.7

        def mb_skew_heavy(x: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
            lp = 0.0
            g = np.zeros(d)
            x0 = np.clip(x[:10], -15.0, 15.0)
            lp += float(np.sum(2.0 * x0 - 2.0 * np.exp(x0)))
            g[:10] = 2.0 - 2.0 * np.exp(x0)
            u = (x[10:20] - 1.0) / 1.4
            lp += float(np.sum(-2.5 * np.log1p((u * u) / 4.0)))
            g[10:20] = -(5.0 * u) / (1.4 * (4.0 + u * u))
            ug = (x[20:] + 0.5) / 0.7
            lp += float(-0.5 * np.sum(ug * ug))
            g[20:] = -ug / 0.7
            e_mean = E_obs[idx].mean(axis=0) * (N / max(len(idx), 1)) * 0.08
            return lp + float(x @ e_mean), g + e_mean

        t_sh = MiniBatchTarget(mb_skew_heavy, dimension=d, num_obs=N, batch_size=B)
        res_w = fit_vi(t_sh, method="waives", chains=8, epochs=12.0, rank=8, seed=42)
        res_iw = fit_vi(t_sh, method="iw_waives", chains=8, epochs=12.0, rank=8, seed=42)
        res_sr_iw = fit_sr_vi(t_sh, method="waives", chains=8, epochs=12.0, rank=8, seed=42)

        self.assertEqual(res_sr_iw.diagnostics["method"], "iw_waives")
        z_w = float(np.sqrt(np.mean(((res_w.mean - true_mu_sh) / true_sd_sh) ** 2)))
        z_iw = float(np.sqrt(np.mean(((res_iw.mean - true_mu_sh) / true_sd_sh) ** 2)))
        z_sr_iw = float(np.sqrt(np.mean(((np.mean(res_sr_iw.draws, axis=0) - true_mu_sh) / true_sd_sh) ** 2)))
        sd_w = float(np.mean(np.abs(res_w.marginal_scales - true_sd_sh) / true_sd_sh))
        sd_iw = float(np.mean(np.abs(res_iw.marginal_scales - true_sd_sh) / true_sd_sh))
        sd_sr_iw = float(np.mean(np.abs(np.std(res_sr_iw.draws, axis=0, ddof=1) - true_sd_sh) / true_sd_sh))

        self.assertLess(z_iw, z_w)
        self.assertLess(sd_iw, sd_w)
        self.assertLess(z_sr_iw, 0.11)
        self.assertLess(sd_sr_iw, 0.16)
        self.assertLess(float(np.mean(res_iw.mean[:10])), -0.08)
        self.assertGreater(float(np.mean(res_iw.marginal_scales[10:20])), 1.30)

        # 3) Pure streaming mode (no full-dataset passes)
        def stream_fn(x: np.ndarray, stream_rng: np.random.Generator) -> tuple[float, np.ndarray]:
            idx = stream_rng.integers(0, N, size=B)
            return mb_skew_heavy(x, idx)

        t_stream = MiniBatchTarget(stream_fn, dimension=d, batch_size=B, streaming=True)
        res_st_iw = fit_vi(t_stream, method="iw_waives", chains=8, epochs=12.0, rank=8, seed=42)
        self.assertEqual(res_st_iw.diagnostics["full_pass_calls"], 0)
        self.assertLess(float(np.mean(res_st_iw.mean[:10])), -0.15)
        self.assertGreater(float(np.mean(res_st_iw.marginal_scales[10:20])), 1.45)

    def test_domain_exception_resilience_collinear_unscaled_mb_and_high_d_sir_guard(self):
        # 1) Unscaled intercept (|beta_0| ~ 25,000) + collinear covariate + domain RuntimeError on log_sigma < -15
        rng = np.random.default_rng(202612)
        N = 600
        height = rng.normal(loc=66.0, scale=3.8, size=N)
        X = np.column_stack([np.ones(N), height])
        beta_true = np.array([-25000.0, 620.0])
        sigma_true = 1200.0
        y = X @ beta_true + sigma_true * rng.normal(size=N)

        def mb_unscaled(q: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
            log_sig = float(q[2])
            if log_sig < -12.0 or log_sig > 25.0:
                raise RuntimeError("normal_lpdf: Scale parameter out of float domain")
            sig = math.exp(log_sig)
            inv_s2 = 1.0 / (sig * sig)
            scale = float(N) / float(len(idx))
            Xb = X[idx]
            res = y[idx] - Xb @ q[:2]
            rss = float(np.sum(res * res))
            lp = -scale * float(len(idx)) * log_sig - 0.5 * scale * inv_s2 * rss + log_sig
            g = np.empty(3, dtype=np.float64)
            g[:2] = scale * inv_s2 * (Xb.T @ res)
            g[2] = -scale * float(len(idx)) + scale * inv_s2 * rss + 1.0
            return lp, g

        def full_unscaled(q: np.ndarray) -> tuple[float, np.ndarray]:
            return mb_unscaled(q, np.arange(N, dtype=np.int64))

        mb_tgt = MiniBatchTarget(
            mb_unscaled,
            dimension=3,
            num_obs=N,
            batch_size=30,
            full_logp_grad=full_unscaled,
        )
        # Verify explicit boundary call returns (-inf, NaNs) instead of crashing
        lp_bad, g_bad = mb_tgt.eval_full(np.array([0.0, 0.0, -20.0]))
        self.assertEqual(lp_bad, -float("inf"))
        self.assertTrue(np.all(np.isnan(g_bad)))

        res_mb = fit_sr_vi(mb_tgt, draws=2000, epochs=16.0, method="waives", chains=8, seed=911, warn_unreliable=False)
        # Exact OLS posterior analytical reference for y = X beta + eps
        XtX_inv = np.linalg.inv(X.T @ X)
        beta_ols = XtX_inv @ (X.T @ y)
        s2_hat = float(np.sum((y - X @ beta_ols) ** 2)) / float(N - 2)
        se_beta = np.sqrt(np.diag(XtX_inv) * s2_hat)

        est_m = np.mean(res_mb.draws, axis=0)
        est_s = np.std(res_mb.draws, axis=0, ddof=1)
        z_beta = np.abs(est_m[:2] - beta_ols) / se_beta
        sd_err_beta = np.abs(est_s[:2] - se_beta) / se_beta
        self.assertTrue(np.all(z_beta < 0.08), f"z_beta={z_beta}")
        self.assertTrue(np.all(sd_err_beta < 0.05), f"sd_err_beta={sd_err_beta}")


if __name__ == "__main__":
    unittest.main()
