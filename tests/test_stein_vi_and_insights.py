"""Unit and analytical calibration tests for parallel O(d*r) Stein-IV VI and PosteriorInsights."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tests.stan_models import compiled_fixture
from tests.test_sampler import PermutedFunnel
from weftmc import NonlinearLinkFinding, PosteriorInsights, StanTarget, VariationalResult, diagnose, fit_vi
from weftmc.cli import main as cli_main
from weftmc.insights import probe_stan_constraints


class LowRankCorrelatedGaussian:
    """Exact Gaussian target with d coordinates and rank-r off-diagonal structure."""

    def __init__(self, dim: int, rank: int, seed: int = 2026):
        rng = np.random.default_rng(seed)
        self.dimension = dim
        self.rank = rank
        self.mean = rng.normal(scale=2.5, size=dim)
        d_scale = np.exp(rng.uniform(-1.1, 1.1, size=dim))
        q_mat, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
        mults = np.exp(np.linspace(-1.8, 2.4, rank))
        b_mat = d_scale[:, None] * (np.eye(dim) + q_mat @ np.diag(mults - 1.0) @ q_mat.T)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            self.cov = b_mat @ b_mat.T
            self.prec = np.linalg.inv(self.cov)
            self.log_norm = -0.5 * (dim * np.log(2.0 * np.pi) + np.linalg.slogdet(self.cov)[1])

    def evaluate(self, x, *, score=False, strict=True):
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            diff = x - self.mean
            grad = -(diff @ self.prec)
            lp = self.log_norm + 0.5 * np.sum(diff * grad, axis=1)
        return (lp, grad) if score else lp


class SyntheticPartialCenteringTarget:
    """Standardized random-effect target z_i ~ N(0, 1), y_i | z_i ~ N(tau * z_i, 1) with exact lambda_g."""

    def __init__(self, group_size: int, target_lambda: float):
        # Exact conditional precision = 1 + tau^2 => sigma_cond^2 = 1 / (1 + tau^2)
        # => lambda = 1 - sigma_cond^2 = tau^2 / (1 + tau^2) => tau^2 = lambda / (1 - lambda).
        self.dimension = group_size
        self.param_names = [f"z_1.1.{i + 1}" for i in range(group_size)]
        tau_sq = target_lambda / (1.0 - target_lambda)
        self.prec_diag = np.full(group_size, 1.0 + tau_sq, dtype=np.float64)

    def evaluate(self, x, *, score=False, strict=True):
        lp = -0.5 * np.sum((x * x) * self.prec_diag, axis=1)
        if not score:
            return lp
        grad = -(x * self.prec_diag)
        return lp, grad


class SyntheticInterceptRidgeTarget:
    """Model y_k ~ N(Intercept + r_k, sigma_obs^2), Intercept ~ N(0, 5^2), r_k ~ N(0, 1)."""

    def __init__(self, group_size: int = 18, sigma_obs: float = 0.05, s2z: bool = False):
        self.group_size = group_size
        self.sigma_obs = sigma_obs
        self.s2z = s2z
        if s2z:
            # Isometric sum-to-zero basis H in R^{G x (G-1)}: columns orthonormal, 1^T H = 0.
            g = group_size
            raw = np.zeros((g, g - 1), dtype=np.float64)
            for j in range(g - 1):
                raw[: j + 1, j] = 1.0
                raw[j + 1, j] = -(j + 1)
                raw[:, j] /= np.linalg.norm(raw[:, j])
            self.helmert = raw
            self.dimension = 1 + (g - 1)
            self.param_names = ["Intercept", *[f"r_1.{k + 1}" for k in range(g - 1)]]
        else:
            self.helmert = None
            self.dimension = 1 + group_size
            self.param_names = ["Intercept", *[f"r_1.{k + 1}" for k in range(group_size)]]

        rng = np.random.default_rng(77)
        true_r = rng.normal(size=group_size)
        true_r -= true_r.mean()
        self.y = 1.5 + true_r + rng.normal(scale=sigma_obs, size=group_size)

    def exact_covariance_and_precision(self):
        g = self.group_size
        inv_o2 = 1.0 / (self.sigma_obs**2)
        if self.s2z:
            d = self.dimension
            prec = np.zeros((d, d), dtype=np.float64)
            prec[0, 0] = 1.0 / 25.0 + g * inv_o2
            prec[1:, 1:] = (1.0 + inv_o2) * np.eye(g - 1)
        else:
            d = self.dimension
            prec = np.zeros((d, d), dtype=np.float64)
            prec[0, 0] = 1.0 / 25.0 + g * inv_o2
            prec[0, 1:] = inv_o2
            prec[1:, 0] = inv_o2
            prec[1:, 1:] = (1.0 + inv_o2) * np.eye(g)
        return np.linalg.inv(prec), prec

    def evaluate(self, x, *, score=False, strict=True):
        intercept = x[:, 0:1]
        if self.s2z:
            r_raw = x[:, 1:]
            r_vec = r_raw @ self.helmert.T
            prior_lp = -0.5 * (x[:, 0] ** 2 / 25.0 + np.sum(r_raw * r_raw, axis=1))
        else:
            r_vec = x[:, 1:]
            prior_lp = -0.5 * (x[:, 0] ** 2 / 25.0 + np.sum(r_vec * r_vec, axis=1))
        resid = self.y[None, :] - (intercept + r_vec)
        inv_o2 = 1.0 / (self.sigma_obs**2)
        lp = prior_lp - 0.5 * inv_o2 * np.sum(resid * resid, axis=1)
        if not score:
            return lp
        grad = np.empty_like(x)
        grad[:, 0] = -x[:, 0] / 25.0 + inv_o2 * np.sum(resid, axis=1)
        if self.s2z:
            grad[:, 1:] = -x[:, 1:] + inv_o2 * (resid @ self.helmert)
        else:
            grad[:, 1:] = -r_vec + inv_o2 * resid
        return lp, grad


class SyntheticGrowthBoundaryTarget:
    """Logistic-growth Poisson count model I(t) = I0*exp(r*t) / (1 + I0*(exp(r*t) - 1)), r = beta - gamma."""

    def __init__(self, *, reparam: bool = False):
        self.reparam = reparam
        self.dimension = 3
        self.n_pop = 800.0
        self.ts = np.linspace(1.0, 10.0, 45, dtype=np.float64)
        rng = np.random.default_rng(1234)
        beta_true, gamma_true, i0_true = 2.0, 0.5, 1.0 / 800.0
        r_true = beta_true - gamma_true
        ert = np.exp(r_true * self.ts)
        lam_true = self.n_pop * (i0_true * ert) / (1.0 + (beta_true / r_true) * i0_true * (ert - 1.0))
        self.y = rng.poisson(lam_true).astype(np.float64)

        w = self.y + 0.5
        self.t_ref = float(np.sum(w * self.ts) / np.sum(w))
        i_ref = min(0.5, max(1.0 / self.n_pop, float(np.sum(w * self.y) / np.sum(w)) / self.n_pop))
        self.logit_i_ref = float(np.log(i_ref / (1.0 - i_ref)))

        if reparam:
            self.param_names = ["u_r", "u_gamma", "z_I_ref"]
            self.constraints = [
                {"kind": "identity", "lower": None, "upper": None},
                {"kind": "identity", "lower": None, "upper": None},
                {"kind": "identity", "lower": None, "upper": None},
            ]
        else:
            self.param_names = ["theta.1", "theta.2", "S0"]
            self.constraints = [
                {"kind": "exp_lower", "lower": 0.0, "upper": None},
                {"kind": "exp_lower", "lower": 0.0, "upper": None},
                {"kind": "logit_bounded", "lower": 0.0, "upper": 1.0},
            ]

    @staticmethod
    def _softplus(u: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, u)

    @staticmethod
    def _sigmoid(u: np.ndarray) -> np.ndarray:
        return np.where(u >= 0.0, 1.0 / (1.0 + np.exp(-u)), np.exp(u) / (1.0 + np.exp(u)))

    def _logp_single(self, q: np.ndarray) -> float:
        if self.reparam:
            u_r, u_g, z_ref = float(q[0]), float(q[1]), float(q[2])
            if abs(u_r) > 40.0 or abs(u_g) > 40.0 or abs(z_ref) > 40.0:
                return -np.inf
            r = float(np.logaddexp(0.0, u_r))
            gamma = float(np.logaddexp(0.0, u_g))
            beta = gamma + r
            u_i0 = self.logit_i_ref + z_ref - r * self.t_ref
            if abs(u_i0) > 60.0:
                return -np.inf
            i0 = 1.0 / (1.0 + np.exp(-u_i0))
            log_jac = (
                -float(np.logaddexp(0.0, -u_r))
                - float(np.logaddexp(0.0, -u_g))
                - float(np.logaddexp(0.0, -u_i0))
                - float(np.logaddexp(0.0, u_i0))
            )
        else:
            z_b, z_g, z_s0 = float(q[0]), float(q[1]), float(q[2])
            if abs(z_b) > 20.0 or abs(z_g) > 20.0 or abs(z_s0) > 40.0:
                return -np.inf
            beta = float(np.exp(z_b))
            gamma = float(np.exp(z_g))
            r = beta - gamma
            i0 = 1.0 / (1.0 + np.exp(z_s0))
            log_jac = z_b + z_g - float(np.logaddexp(0.0, -z_s0)) - float(np.logaddexp(0.0, z_s0))

        log_b = float(np.log(max(beta, 1e-300)))
        log_g = float(np.log(max(gamma, 1e-300)))
        prior_lp = -0.5 * (log_b * log_b + log_g * log_g) - log_b - log_g

        if r <= 1e-6:
            return -np.inf
        rt = r * self.ts
        if np.max(rt) > 80.0:
            return -np.inf
        ert = np.exp(rt)
        denom = 1.0 + (beta / r) * i0 * (ert - 1.0)
        if np.any(denom <= 0.0):
            return -np.inf
        lam = np.maximum(self.n_pop * (i0 * ert) / denom, 1e-300)
        ll = float(np.sum(self.y * np.log(lam) - lam))
        return prior_lp + log_jac + ll

    def evaluate(self, x, *, score=False, strict=True):
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        lp = np.array([self._logp_single(x[i]) for i in range(n)], dtype=np.float64)
        if not score:
            return lp
        grad = np.zeros_like(x)
        eps = 1e-6
        for i in range(n):
            if not np.isfinite(lp[i]):
                grad[i] = np.nan
                continue
            for j in range(3):
                xp = x[i].copy()
                xm = x[i].copy()
                xp[j] += eps
                xm[j] -= eps
                grad[i, j] = (self._logp_single(xp) - self._logp_single(xm)) / (2.0 * eps)
        return lp, grad


class SteinViAndInsightsTests(unittest.TestCase):
    def test_low_rank_gaussian_d250_r20_exact_recovery_in_four_passes(self):
        target = LowRankCorrelatedGaussian(dim=250, rank=20, seed=1234)
        res = fit_vi(
            target,
            start=np.zeros(250),
            draws=2000,
            rank=24,
            threads=4,
            transport="affine",
            stein_passes=4,
            seed=911,
        )
        self.assertIsInstance(res, VariationalResult)
        self.assertLessEqual(len(res.diagnostics["stein_passes"]), 4)
        np.testing.assert_allclose(res.mean, target.mean, atol=0.02, rtol=0.01)

        # Reconstruct fitted covariance B0 B0^T and compare against exact 250x250 covariance.
        d = 250
        q_mat = res.basis_directions.T  # d x r
        mults = res.basis_multipliers
        b_fit = res.basis_diagonal[:, None] * (
            np.eye(d) + (q_mat @ np.diag(mults - 1.0) @ q_mat.T if len(mults) else 0.0)
        )
        cov_fit = b_fit @ b_fit.T
        rel_cov_err = np.linalg.norm(cov_fit - target.cov, "fro") / np.linalg.norm(target.cov, "fro")
        self.assertLess(rel_cov_err, 0.03)

        exact_marg_sd = np.sqrt(np.diag(target.cov))
        exact_cond_sd = 1.0 / np.sqrt(np.diag(target.prec))
        np.testing.assert_allclose(res.marginal_scales, exact_marg_sd, rtol=0.03)
        np.testing.assert_allclose(res.conditional_scales, exact_cond_sd, rtol=0.03)
        self.assertTrue(res.psis["valid"])
        self.assertLess(res.psis["k_hat"], 0.25)
        self.assertGreater(res.psis["ess_fraction"], 0.85)

    def test_bit_identical_multithreaded_determinism_stan_and_callback(self):
        # 1. Compiled BridgeStan model (funnel_permuted, d=25)
        stan_data = json.dumps({"D": 25, "parent_idx": 14})
        lib_path = compiled_fixture("funnel_permuted")
        t1 = StanTarget(lib_path, stan_data, seed=77)
        t4 = StanTarget(lib_path, stan_data, seed=77)
        x0 = np.linspace(-0.3, 0.3, 25)

        r1 = fit_vi(t1, start=x0, draws=1200, threads=1, seed=505)
        r4 = fit_vi(t4, start=x0, draws=1200, threads=4, seed=505)
        self.assertEqual(r1.diagnostics["threads"], 1)
        self.assertEqual(r4.diagnostics["threads"], 4)
        np.testing.assert_array_equal(r1.mean, r4.mean)
        np.testing.assert_array_equal(r1.marginal_scales, r4.marginal_scales)
        np.testing.assert_array_equal(r1.conditional_scales, r4.conditional_scales)
        np.testing.assert_array_equal(r1.proposal_draws, r4.proposal_draws)
        np.testing.assert_array_equal(r1.log_weights, r4.log_weights)
        np.testing.assert_array_equal(r1.draws, r4.draws)

        # 2. Custom Python callback target
        py_target = LowRankCorrelatedGaussian(dim=40, rank=6, seed=99)
        p1 = fit_vi(py_target, draws=1024, threads=1, seed=606)
        p4 = fit_vi(py_target, draws=1024, threads=4, seed=606)
        np.testing.assert_array_equal(p1.mean, p4.mean)
        np.testing.assert_array_equal(p1.draws, p4.draws)

    def test_partial_centering_calibration_and_s2z_ridge_detection(self):
        expected_classes = [
            (0.02, "non_centered_optimal"),
            (0.50, "partial_centering_recommended"),
            (0.98, "centered_or_s2z_recommended"),
        ]
        for lam_true, cls_expected in expected_classes:
            with self.subTest(lambda_true=lam_true):
                target = SyntheticPartialCenteringTarget(group_size=24, target_lambda=lam_true)
                ins = diagnose(target, threads=2, transport="affine", seed=303)
                self.assertIsInstance(ins, PosteriorInsights)
                self.assertEqual(len(ins.centering_weights), 1)
                cw = ins.centering_weights[0]
                self.assertAlmostEqual(cw.lambda_weight, lam_true, delta=0.02)
                self.assertEqual(cw.classification, cls_expected)

        # Unconstrained Intercept + sum_k r_k model vs isometric sum-to-zero (s2z) counterpart.
        non_s2z = SyntheticInterceptRidgeTarget(group_size=18, sigma_obs=0.05, s2z=False)
        cov_ex, prec_ex = non_s2z.exact_covariance_and_precision()
        rho_exact = np.sqrt(np.diag(cov_ex) * np.diag(prec_ex))
        res_bad = fit_vi(non_s2z, threads=2, transport="affine", seed=404)
        np.testing.assert_allclose(res_bad.ridge_ratios, rho_exact, rtol=0.02)
        self.assertGreater(res_bad.ridge_ratios[0], 15.0)
        self.assertEqual(len(res_bad.insights.s2z_ridges), 1)
        ridge = res_bad.insights.s2z_ridges[0]
        self.assertEqual(ridge.anchor_param, "Intercept")
        self.assertEqual(ridge.group_name, "r_1")
        self.assertGreater(abs(ridge.group_sum_correlation), 0.95)
        self.assertGreater(ridge.sum_coherence, 0.95)

        s2z_target = SyntheticInterceptRidgeTarget(group_size=18, sigma_obs=0.05, s2z=True)
        res_good = fit_vi(s2z_target, threads=2, transport="affine", seed=404)
        self.assertAlmostEqual(float(res_good.ridge_ratios[0]), 1.0, delta=0.02)
        self.assertEqual(len(res_good.insights.s2z_ridges), 0)

    def test_funnel_parent_coupling_and_cli_vi_mode(self):
        funnel = PermutedFunnel(dim=20, parent=7)
        ins = diagnose(funnel, start=np.zeros(20), threads=2, seed=808)
        self.assertEqual(len(ins.funnel_couplings), 1)
        fc = ins.funnel_couplings[0]
        self.assertEqual(fc.parent_index, 7)
        self.assertEqual(fc.num_children, 19)
        self.assertGreater(fc.mean_r2, 0.35)
        self.assertEqual(fc.slope_sign, "positive")

        simplex_lib = compiled_fixture("simplex")
        with tempfile.TemporaryDirectory() as tmp:
            out_npz = Path(tmp) / "vi_simplex.npz"
            buf_table = io.StringIO()
            with contextlib.redirect_stdout(buf_table):
                cli_main(
                    [
                        "vi",
                        str(simplex_lib),
                        "--draws",
                        "300",
                        "--threads",
                        "2",
                        "--insights",
                        "table",
                        "--out",
                        str(out_npz),
                    ]
                )
            self.assertTrue(out_npz.is_file())
            self.assertIn("PosteriorInsights", buf_table.getvalue())
            archive = np.load(out_npz)
            self.assertEqual(archive["unconstrained"].shape, (300, 4))
            self.assertEqual(archive["parameters"].shape, (300, 5))
            np.testing.assert_allclose(archive["parameters"].sum(axis=1), 1.0, atol=1e-12)

            # JSON insights without --out
            buf_json = io.StringIO()
            with contextlib.redirect_stdout(buf_json):
                cli_main(["vi", str(simplex_lib), "--draws", "200", "--insights", "json"])
            parsed = json.loads(buf_json.getvalue())
            self.assertEqual(parsed["dimension"], 4)

    def test_nonlinear_rate_and_boundary_lever_advisor_and_stan_constraint_probing(self):
        # 1. Verify exact parameter-only Stan constraint probing across fixture types.
        simplex_t = StanTarget(compiled_fixture("simplex"), "{}", seed=11)
        s_specs = probe_stan_constraints(simplex_t.model)
        self.assertTrue(all(sp["kind"] == "structured" for sp in s_specs))

        funnel_t = StanTarget(compiled_fixture("funnel"), "{}", seed=11)
        f_specs = probe_stan_constraints(funnel_t.model)
        self.assertTrue(all(sp["kind"] == "identity" for sp in f_specs))

        lv_data = (Path(__file__).resolve().parent / "fixtures" / "lotka_volterra" / "data.json").read_text()
        lv_t = StanTarget(compiled_fixture("lotka_volterra"), lv_data, seed=11)
        lv_specs = probe_stan_constraints(lv_t.model)
        self.assertTrue(all(sp["kind"] == "exp_lower" and sp["lower"] == 0.0 for sp in lv_specs))

        # 2. Verify nonlinear rate-difference + boundary lever-arm advisor before and after reparameterization.
        bad_growth = SyntheticGrowthBoundaryTarget(reparam=False)
        vi_bad = fit_vi(bad_growth, draws=1200, threads=1, seed=1234)
        nl_bad = vi_bad.insights.nonlinear_couplings
        self.assertEqual(len(nl_bad), 2)
        self.assertIsInstance(nl_bad[0], NonlinearLinkFinding)
        kinds = {f.kind for f in nl_bad}
        self.assertEqual(kinds, {"difference_rate_softplus", "boundary_lever_arm"})
        lever = next(f for f in nl_bad if f.kind == "boundary_lever_arm")
        self.assertEqual(lever.primary_param, "S0")
        self.assertGreater(lever.coupling_correlation, 0.65)
        self.assertGreater(lever.implied_shift, 1.5)
        self.assertIn("Nonlinear Link & Boundary Couplings:", vi_bad.summary())
        self.assertEqual(len(vi_bad.insights.to_dict()["nonlinear_couplings"]), 2)

        good_growth = SyntheticGrowthBoundaryTarget(reparam=True)
        vi_good = fit_vi(good_growth, draws=1200, threads=1, seed=1234)
        self.assertEqual(len(vi_good.insights.nonlinear_couplings), 0)
        self.assertLess(vi_good.psis["k_hat"], 0.48)
        self.assertGreater(vi_good.psis["ess_fraction"], 0.60)

        # 3. Verify compiled SIR ODE Stan models (examples/sir.stan vs examples/sir_reparam.stan).
        sir_data = json.dumps({
            "n_obs": 15,
            "n_pop": 763,
            "t0": 0.0,
            "ts": [float(t) for t in range(1, 16)],
            "y": [1, 3, 8, 28, 75, 221, 291, 255, 235, 190, 125, 70, 28, 12, 5],
        })
        sir_bad = fit_vi(StanTarget(compiled_fixture("sir"), sir_data, seed=1234), draws=1000, threads=2, seed=1234)
        self.assertEqual(
            {f.kind for f in sir_bad.insights.nonlinear_couplings},
            {"difference_rate_softplus", "boundary_lever_arm"},
        )
        sir_good = fit_vi(StanTarget(compiled_fixture("sir_reparam"), sir_data, seed=1234), draws=1000, threads=2, seed=1234)
        self.assertEqual(len(sir_good.insights.nonlinear_couplings), 0)
        self.assertLess(sir_good.psis["k_hat"], 0.25)
        self.assertGreater(sir_good.psis["ess_fraction"], 0.75)


if __name__ == "__main__":
    unittest.main()
