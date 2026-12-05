"""Unit and analytical calibration tests for MiniBatchTarget (SVRG Stein-VI and WAIVES-VI)
and high-dimensional C++ Stein-VI scaling."""
from __future__ import annotations

import unittest
import numpy as np

from weftmc import MiniBatchTarget, PosteriorInsights, VariationalResult, diagnose, fit_vi
from weftmc.minibatch_vi import _build_waives_drift_windows, _solve_waives_iv_or_gmm


class AnalyticalLargeLinearTarget:
    """N-row correlated Bayesian linear regression with exact analytical posterior N(mu_*, Sigma_*)."""

    def __init__(self, N: int = 8000, d: int = 36, rank: int = 6, seed: int = 2026):
        rng = np.random.default_rng(seed)
        self.N = N
        self.d = d
        # Low-rank collinearity + heteroskedastic Student-t row leverage so Sigma_SG != H
        F_lat = rng.normal(size=(N, rank))
        load = rng.normal(scale=0.50, size=(rank, d))
        chi = np.sqrt(rng.chisquare(df=4.5, size=(N, 1)) / 4.5)
        self.X = (0.85 * rng.normal(size=(N, d)) + F_lat @ load) / chi
        self.sigma_y = 1.4
        self.prior_prec = np.linspace(0.5, 3.0, d)

        w_true = rng.normal(scale=0.6, size=d)
        self.y = self.X @ w_true + self.sigma_y * rng.normal(size=N)

        inv_s2 = 1.0 / (self.sigma_y ** 2)
        self.H_exact = np.diag(self.prior_prec) + inv_s2 * (self.X.T @ self.X)
        self.Sigma_exact = np.linalg.inv(self.H_exact)
        self.mu_exact = self.Sigma_exact @ (inv_s2 * (self.X.T @ self.y))
        self.sd_exact = np.sqrt(np.diag(self.Sigma_exact))

    def minibatch_logp_grad(self, q: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
        scale = float(self.N) / float(len(idx))
        inv_s2 = 1.0 / (self.sigma_y ** 2)
        Xb = self.X[idx]
        res = self.y[idx] - Xb @ q
        lp = -0.5 * float(np.sum(self.prior_prec * (q * q))) - 0.5 * scale * inv_s2 * float(np.sum(res * res))
        score = -(self.prior_prec * q) + scale * inv_s2 * (Xb.T @ res)
        return lp, score

    def minibatch_score_only(self, q: np.ndarray, idx: np.ndarray) -> np.ndarray:
        _, score = self.minibatch_logp_grad(q, idx)
        return score

    def batched_minibatch_logp_grad(self, Q: np.ndarray, idx_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        C, _ = Q.shape
        B = idx_mat.shape[1]
        scale = float(self.N) / float(B)
        inv_s2 = 1.0 / (self.sigma_y ** 2)
        Xb = self.X[idx_mat]  # (C, B, d)
        yb = self.y[idx_mat]  # (C, B)
        res = yb - np.einsum("cbd,cd->cb", Xb, Q)
        lp = -0.5 * np.sum((Q * Q) * self.prior_prec[None, :], axis=1) - 0.5 * scale * inv_s2 * np.sum(res * res, axis=1)
        score = -(Q * self.prior_prec[None, :]) + scale * inv_s2 * np.einsum("cbd,cb->cd", Xb, res)
        return lp, score


class HighDimNonGaussianTarget:
    """d-dimensional weakly quartic target where Gaussian log-ratio SD scales as O(sqrt(d)) > 3.0."""

    def __init__(self, dim: int = 96, seed: int = 77):
        rng = np.random.default_rng(seed)
        self.dimension = dim
        self.scales = np.geomspace(0.2, 3.0, dim)
        self.shift = rng.normal(scale=0.5, size=dim)

    def evaluate(self, x: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(x)
        z = (rows - self.shift) / self.scales
        lp = -0.5 * np.sum(z * z, axis=1) - 0.08 * np.sum(z ** 4, axis=1)
        if not score:
            return lp
        grad = -(z + 0.32 * (z ** 3)) / self.scales
        return lp, grad


class TestMiniBatchAndLargeVi(unittest.TestCase):
    def test_svrg_minibatch_vi_recovers_analytical_posterior(self):
        problem = AnalyticalLargeLinearTarget(N=8000, d=36, rank=6, seed=123)
        names = [f"beta[{i}]" for i in range(6)] + [f"z_1.1.{i + 1}" for i in range(30)]
        target = MiniBatchTarget(
            problem.minibatch_logp_grad,
            dimension=problem.d,
            num_obs=problem.N,
            batch_size=200,
            param_names=names,
        )
        res = fit_vi(target, epochs=22.0, rank=10, method="svrg", psis_draws=64, seed=2026)
        self.assertIsInstance(res, VariationalResult)
        self.assertIsInstance(res.insights, PosteriorInsights)
        self.assertEqual(res.diagnostics["method"], "svrg")
        self.assertLess(res.diagnostics["effective_epochs"], 90.0)

        mean_rmse = float(np.linalg.norm(res.mean - problem.mu_exact) / np.sqrt(problem.d))
        sd_rel_err = float(np.linalg.norm(res.marginal_scales - problem.sd_exact) / np.linalg.norm(problem.sd_exact))
        self.assertLess(mean_rmse, 0.01)
        self.assertLess(sd_rel_err, 0.14)
        self.assertTrue(np.isfinite(res.psis["k_hat"]))
        self.assertLess(res.psis["k_hat"], 0.7)

        ins = diagnose(res)
        self.assertEqual(len(ins.ridge_ratios), problem.d)
        self.assertGreaterEqual(len(ins.centering_weights), 1)

    def test_streaming_waives_vi_auto_routing_and_cragg_donald_f(self):
        problem = AnalyticalLargeLinearTarget(N=8000, d=16, rank=4, seed=456)

        def streaming_oracle(q: np.ndarray, rng: np.random.Generator) -> np.ndarray:
            idx = rng.integers(0, problem.N, size=160)
            return problem.minibatch_score_only(q, idx)

        stream_target = MiniBatchTarget(streaming_oracle, dimension=problem.d, batch_size=160, streaming=True)
        with self.assertRaises(ValueError):
            fit_vi(stream_target, method="svrg", epochs=15.0)

        res = fit_vi(stream_target, method="auto", epochs=24.0, rank=6, seed=99)
        self.assertEqual(res.diagnostics["method"], "waives")
        self.assertEqual(res.diagnostics["fitter"], "minibatch_waives_iv")
        self.assertGreaterEqual(res.diagnostics["waives_chains"], 2)
        self.assertGreater(res.diagnostics["cragg_donald_f"], 3.0)

        mean_rmse = float(np.linalg.norm(res.mean - problem.mu_exact) / np.sqrt(problem.d))
        sd_rel_err = float(np.linalg.norm(res.marginal_scales - problem.sd_exact) / np.linalg.norm(problem.sd_exact))
        self.assertLess(mean_rmse, 0.025)
        self.assertLess(sd_rel_err, 0.35)

    def test_vectorized_multichain_panel_waives_and_ols_ablation(self):
        problem = AnalyticalLargeLinearTarget(N=8000, d=36, rank=6, seed=321)
        target = MiniBatchTarget(
            problem.minibatch_logp_grad,
            batched_minibatch_fn=problem.batched_minibatch_logp_grad,
            dimension=problem.d,
            num_obs=problem.N,
            batch_size=200,
        )
        res = fit_vi(target, epochs=16.0, rank=6, method="waives", chains=6, seed=2026)
        self.assertTrue(res.diagnostics["vectorized_batches"])
        self.assertEqual(res.diagnostics["waives_chains"], 6)
        self.assertGreater(res.diagnostics["cragg_donald_f"], 8.0)

        mean_rmse = float(np.linalg.norm(res.mean - problem.mu_exact) / np.sqrt(problem.d))
        sd_rel_err = float(np.linalg.norm(res.marginal_scales - problem.sd_exact) / np.linalg.norm(problem.sd_exact))
        self.assertLess(mean_rmse, 0.01)
        self.assertLess(sd_rel_err, 0.42)

        # Direct ablation on noisy multi-chain OU trajectories (Sigma_SG >> H):
        # Disjoint-window WAIVES IV eliminates within-window quadratic variation bias vs OLS.
        rng = np.random.default_rng(777)
        H_true = np.array([[1.8, -0.7, 0.2], [-0.7, 0.9, -0.3], [0.2, -0.3, 0.5]])
        C_mc, T_mc, dt = 24, 90, 0.04
        U_mc = np.zeros((C_mc, T_mc, 3))
        U_mc[:, 0, :] = rng.normal(scale=0.6, size=(C_mc, 3))
        noise_scale = np.array([4.5, 3.0, 5.5])  # heteroskedastic Sigma_SG != H_true
        for t in range(T_mc - 1):
            drift = -(U_mc[:, t, :] @ H_true.T)
            shock = rng.normal(size=(C_mc, 3)) * noise_scale[None, :]
            U_mc[:, t + 1, :] = U_mc[:, t, :] + dt * drift + np.sqrt(dt) * shock

        w_iv = _build_waives_drift_windows(U_mc, dt, L=7, gap=2, nlags=1, stride=3, contemporaneous_ols=False)
        th_iv = _solve_waives_iv_or_gmm(w_iv["Z"], w_iv["A"], w_iv["B"], K=w_iv["K"], M_phi=w_iv["M_phi"])
        H_iv = -0.5 * (th_iv[1:].T + th_iv[1:])

        w_ols = _build_waives_drift_windows(U_mc, dt, L=7, gap=2, nlags=1, stride=3, contemporaneous_ols=True)
        th_ols = _solve_waives_iv_or_gmm(w_ols["Z"], w_ols["A"], w_ols["B"], K=w_ols["K"], M_phi=w_ols["M_phi"])
        H_ols = -0.5 * (th_ols[1:].T + th_ols[1:])

        err_iv = float(np.linalg.norm(H_iv - H_true))
        err_ols = float(np.linalg.norm(H_ols - H_true))
        self.assertLess(err_iv, 0.35)
        self.assertGreater(err_ols, 3.0 * err_iv)

    def test_1d_callback_fallback_and_single_chain_waives(self):
        problem = AnalyticalLargeLinearTarget(N=4000, d=14, rank=4, seed=654)

        def strict_1d_fn(q: np.ndarray, idx: np.ndarray) -> np.ndarray:
            if q.ndim != 1:
                raise ValueError("1D parameter vector required")
            return problem.minibatch_score_only(q, idx)

        t_fallback = MiniBatchTarget(strict_1d_fn, dimension=problem.d, num_obs=problem.N, batch_size=200)
        res_mc = fit_vi(t_fallback, epochs=14.0, rank=5, method="waives", chains=6, seed=42)
        self.assertFalse(res_mc.diagnostics["vectorized_batches"])
        self.assertEqual(res_mc.diagnostics["waives_chains"], 6)
        self.assertLess(float(np.linalg.norm(res_mc.mean - problem.mu_exact) / np.sqrt(problem.d)), 0.025)

        t_single = MiniBatchTarget(strict_1d_fn, dimension=problem.d, num_obs=problem.N, batch_size=200)
        res_1 = fit_vi(t_single, epochs=18.0, rank=5, method="waives", chains=1, seed=42)
        self.assertEqual(res_1.diagnostics["waives_chains"], 1)
        self.assertLess(float(np.linalg.norm(res_1.mean - problem.mu_exact) / np.sqrt(problem.d)), 0.03)

    def test_score_only_indexed_minibatch_target(self):
        problem = AnalyticalLargeLinearTarget(N=4000, d=20, rank=4, seed=789)
        target = MiniBatchTarget(
            problem.minibatch_score_only,
            dimension=problem.d,
            num_obs=problem.N,
            batch_size=200,
        )
        res = fit_vi(target, epochs=18.0, rank=6, method="svrg", seed=55)
        mean_rmse = float(np.linalg.norm(res.mean - problem.mu_exact) / np.sqrt(problem.d))
        self.assertLess(mean_rmse, 0.015)
        self.assertEqual(res.draws.shape, (2000, problem.d))

    def test_high_dim_cpp_stein_vi_skips_wasteful_shared_coupling(self):
        target = HighDimNonGaussianTarget(dim=96, seed=77)
        res_unref = fit_vi(target, start=np.zeros(target.dimension), rank=24, refine=False, seed=2026, threads=1)
        self.assertEqual(res_unref.diagnostics["termination_reason"], "shared_coupling_skipped_high_dim")
        self.assertLess(res_unref.diagnostics["gradient_calls"], 4500)
        res = fit_vi(target, start=np.zeros(target.dimension), rank=24, seed=2026, threads=1)
        self.assertEqual(res.diagnostics["termination_reason"], "shared_coupling_skipped_high_dim")
        self.assertLess(res.diagnostics["stein_gradient_calls"], 4500)
        self.assertTrue(res.diagnostics["ensemble_refinement"]["enabled"])
        mean_err = float(np.linalg.norm(res.mean - target.shift) / np.sqrt(target.dimension))
        self.assertLess(mean_err, 0.05)

    def test_stable_adamw_spike_clipping_and_paired_block_covariate_ridge(self):
        # 1) Stiff exponential/quadratic multi-block target + optimizer modes ('stable_adamw', 'adamw', 'adam')
        problem = AnalyticalLargeLinearTarget(N=4000, d=24, rank=4, seed=909)
        names = [f"rawpopmeans.{i + 1}" for i in range(12)] + [f"tipredeffectparams.{i + 1}" for i in range(12)]
        for opt_mode in ("stable_adamw", "adamw", "adam"):
            mb = MiniBatchTarget(
                problem.minibatch_logp_grad,
                batched_minibatch_fn=problem.batched_minibatch_logp_grad,
                dimension=problem.d,
                num_obs=problem.N,
                batch_size=200,
                param_names=names,
            )
            res_opt = fit_vi(mb, start=np.full(problem.d, 1.5), epochs=18.0, rank=6, method="svrg", optimizer=opt_mode, seed=11)
            self.assertEqual(res_opt.diagnostics["optimizer"], opt_mode)
            tol = 0.02 if opt_mode == "stable_adamw" else 0.025
            self.assertLess(float(np.linalg.norm(res_opt.mean - problem.mu_exact) / np.sqrt(problem.d)), tol)

        # Stiff asymmetrical exponential-barrier block: per-block RMS clipping in StableAdamW remains finite & accurate
        def stiff_block_fn(q: np.ndarray, idx: np.ndarray) -> tuple[float, np.ndarray]:
            lp_lin, g_lin = problem.minibatch_logp_grad(q, idx)
            z_stiff = np.clip(2.5 * (q[:12] - problem.mu_exact[:12]), -16.0, 16.0)
            lp_pen = -200.0 * float(np.sum(np.cosh(z_stiff) - 1.0))
            g_pen = np.zeros_like(q)
            g_pen[:12] = -500.0 * np.sinh(z_stiff)
            return lp_lin + lp_pen, g_lin + g_pen

        mb_stiff = MiniBatchTarget(stiff_block_fn, dimension=problem.d, num_obs=problem.N, batch_size=200, param_names=names)
        res_stiff = fit_vi(mb_stiff, start=np.full(problem.d, 1.5), epochs=20.0, rank=6, method="svrg", optimizer="stable_adamw", seed=21)
        self.assertTrue(np.all(np.isfinite(res_stiff.mean)))
        self.assertLess(float(np.linalg.norm(res_stiff.mean - problem.mu_exact) / np.sqrt(problem.d)), 0.025)

        with self.assertRaises(ValueError):
            fit_vi(mb, optimizer="unknown_opt")

        # 2) Paired-block uncentered binary predictor (TI in {0, 1}, mean = 0.50) ridge detection
        rng = np.random.default_rng(1234)
        m_blk = 10
        N_sub = 600
        ti = np.concatenate([np.zeros(N_sub // 2), np.ones(N_sub // 2)])  # uncentered mean = 0.50
        y_mat = 1.2 + (-0.8) * ti[:, None] + 0.08 * rng.standard_normal((N_sub, m_blk))

        class PairedCovariateTarget:
            dimension = 2 * m_blk
            param_names = [f"rawpopmeans.{k + 1}" for k in range(m_blk)] + [
                f"tipredeffectparams.{k + 1}" for k in range(m_blk)
            ]

            def evaluate(self, x: np.ndarray, *, score: bool = False, strict: bool = True):
                rows = np.atleast_2d(x)
                alpha = rows[:, :m_blk]
                beta = rows[:, m_blk:]
                # pred[n, i, k] = alpha[n, k] + ti[i] * beta[n, k]
                res = y_mat[None, :, :] - (alpha[:, None, :] + ti[None, :, None] * beta[:, None, :])
                inv_s2 = 1.0 / (0.08 ** 2)
                lp = -0.5 * np.sum(rows ** 2, axis=1) - 0.5 * inv_s2 * np.sum(res ** 2, axis=(1, 2))
                if not score:
                    return lp
                g_alpha = -alpha + inv_s2 * np.sum(res, axis=1)
                g_beta = -beta + inv_s2 * np.sum(res * ti[None, :, None], axis=1)
                return lp, np.hstack([g_alpha, g_beta])

        ins_pair = diagnose(PairedCovariateTarget(), rank=2 * m_blk, threads=1, transport="affine", seed=55)
        self.assertGreaterEqual(len(ins_pair.s2z_ridges), 1)
        r0 = ins_pair.s2z_ridges[0]
        self.assertEqual(r0.anchor_param, "rawpopmeans")
        self.assertEqual(r0.group_name, "tipredeffectparams")
        self.assertIn("0.50", r0.recommendation)


if __name__ == "__main__":
    unittest.main()
