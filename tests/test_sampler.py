"""Unit, Jacobian, PSIS calibration, and adversarial posterior tests for WeftMC."""
from __future__ import annotations

import ctypes as ct
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from arviz_stats.base import array_stats as stats
from scipy.integrate import dblquad
from scipy.special import logsumexp, ndtr

from tests.stan_models import compiled_fixture
from weftmc import PythonTargetAdapter, StanTarget, psis_diagnostics, sample
from weftmc.bridge import NativePlan, load_batch, load_kernel
from weftmc.cli import main as cli_main
from weftmc.sampler import trial_pool


class CorrelatedGaussian:
    def __init__(self):
        self.mean = np.array([2.0, -1.0, 0.5])
        self.cov = np.array([[2.2, 1.1, -0.6], [1.1, 1.4, 0.3], [-0.6, 0.3, 0.9]])
        self.prec = np.linalg.inv(self.cov)

    def evaluate(self, x, *, score=False, strict=True):
        diff = x - self.mean
        g = -diff @ self.prec
        lp = 0.5 * np.sum(diff * g, axis=-1)
        return (lp, g) if score else lp


class PermutedFunnel:
    """Exact Neal's funnel: y ~ N(0, 3^2), x_j | y ~ N(0, exp(y)) for j != parent."""

    def __init__(self, dim: int, parent: int):
        self.dimension = dim
        self.parent = parent
        self.fibers = np.array([j for j in range(dim) if j != parent], dtype=int)

    def evaluate(self, x, *, score=False, strict=True):
        with np.errstate(over="ignore", invalid="ignore"):
            y = x[:, self.parent]
            xf = x[:, self.fibers]
            m = len(self.fibers)
            inv_var = np.exp(np.clip(-y, -600.0, 600.0))
            quad_f = np.sum(xf * xf, axis=1) * inv_var
            lp = (
                -0.5 * (y * y / 9.0 + np.log(2.0 * np.pi * 9.0))
                - 0.5 * (m * np.log(2.0 * np.pi) + m * y + quad_f)
            )
            bad = (np.abs(y) > 600.0) | ~np.isfinite(lp)
            lp = np.where(bad, np.nan, lp)
            if not score:
                return lp
            grad = np.empty_like(x)
            grad[:, self.fibers] = -xf * inv_var[:, None]
            grad[:, self.parent] = -y / 9.0 - 0.5 * m + 0.5 * quad_f
            bad_g = bad | ~np.all(np.isfinite(grad), axis=1)
            lp = np.where(bad_g, np.nan, lp)
            grad[bad_g] = np.nan
            return lp, grad


class NonGaussianQuartic:
    """Smooth target with quartic coupling for exact transport objective gradient checks."""

    def __init__(self, dim: int):
        self.dimension = dim

    def evaluate(self, x, *, score=False, strict=True):
        lp = -0.5 * np.sum(x * x, axis=1) - 0.05 * np.sum(x**4, axis=1)
        if not score:
            return lp
        grad = -x - 0.20 * (x**3)
        return lp, grad


def _orthonormal_rows(rng: np.random.Generator, r: int, d: int) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, r)))
    return np.ascontiguousarray(q.T, dtype=np.float64)


class TransportAndPsisUnitTests(unittest.TestCase):
    def test_low_rank_transport_bijectivity_jacobian_and_objective_gradients(self):
        rng = np.random.default_rng(101)
        lib = load_kernel()
        d, r_basis, r_trans = 7, 2, 3
        mean = rng.normal(size=d)
        basis_diag = np.exp(rng.uniform(-0.5, 0.6, size=d))
        basis_dirs = _orthonormal_rows(rng, r_basis, d)
        basis_mults = np.array([0.65, 1.85], dtype=np.float64)
        trans_dirs = _orthonormal_rows(rng, r_trans, d)
        lower = r_trans * (r_trans - 1) // 2
        n_params = 2 * r_trans + 2 * lower
        params = rng.normal(scale=0.6, size=n_params)
        params[r_trans : 2 * r_trans] = np.array([0.4, -2.2, 3.8])

        plan_ptr = ct.c_void_p()
        err = ct.create_string_buffer(2048)
        rc = lib.weft_create_low_rank_plan(
            d,
            r_basis,
            mean,
            basis_diag,
            basis_dirs.ctypes.data,
            basis_mults.ctypes.data,
            r_trans,
            trans_dirs.ctypes.data,
            n_params,
            params.ctypes.data,
            ct.byref(plan_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc, 0, err.value.decode())
        plan = NativePlan(lib, int(plan_ptr.value), d, {})
        try:
            z_batch = rng.normal(size=(16, d))
            q_batch = plan.forward(z_batch)
            z_back = plan.inverse(q_batch)
            q_back = plan.forward(z_back)
            np.testing.assert_allclose(z_back, z_batch, atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(q_back, q_batch, atol=1e-9, rtol=1e-9)

            z0 = rng.normal(size=d)
            g_phys = rng.normal(size=d)
            logdet, pullback, logdet_grad = plan.jacobian_ops(z0, g_phys)

            eps = 1e-6
            jac_fd = np.empty((d, d))
            ld_fd = np.empty(d)
            for j in range(d):
                dz = np.zeros(d)
                dz[j] = eps
                qp = plan.forward(z0 + dz)
                qm = plan.forward(z0 - dz)
                jac_fd[:, j] = (qp - qm) / (2.0 * eps)
                lp_p, _, _ = plan.jacobian_ops(z0 + dz, g_phys)
                lp_m, _, _ = plan.jacobian_ops(z0 - dz, g_phys)
                ld_fd[j] = (lp_p - lp_m) / (2.0 * eps)

            sign, expected_logdet = np.linalg.slogdet(jac_fd)
            self.assertGreater(sign, 0.0)
            np.testing.assert_allclose(logdet, expected_logdet, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(pullback, jac_fd.T @ g_phys, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(logdet_grad, ld_fd, atol=1e-8, rtol=1e-8)
        finally:
            plan.close()

        # Verify SharedCouplingTransportObjective analytic gradients against finite differences.
        adapter = PythonTargetAdapter(NonGaussianQuartic(d), d)
        prev_params = rng.normal(scale=0.3, size=n_params)
        eval_params = rng.normal(scale=0.4, size=n_params)

        def eval_obj(p_vec):
            obj_val = ct.c_double()
            grad_out = np.empty(n_params, dtype=np.float64)
            rc_o = lib.weft_eval_low_rank_objective_callback(
                adapter.callback,
                None,
                d,
                r_basis,
                mean,
                basis_diag,
                basis_dirs.ctypes.data,
                basis_mults.ctypes.data,
                r_trans,
                trans_dirs.ctypes.data,
                n_params,
                prev_params,
                np.ascontiguousarray(p_vec, dtype=np.float64),
                8,
                424242,
                0.5,
                ct.byref(obj_val),
                grad_out,
                err,
                len(err),
            )
            self.assertEqual(rc_o, 0, err.value.decode())
            return float(obj_val.value), grad_out

        _, grad_analytic = eval_obj(eval_params)
        grad_fd = np.empty(n_params)
        step = 1e-6
        for k in range(n_params):
            dp = np.zeros(n_params)
            dp[k] = step
            fp, _ = eval_obj(eval_params + dp)
            fm, _ = eval_obj(eval_params - dp)
            grad_fd[k] = (fp - fm) / (2.0 * step)
        np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-6, atol=1e-7)

    def test_hierarchical_transport_bijectivity_jacobian_and_objective_gradients(self):
        rng = np.random.default_rng(202)
        lib = load_kernel()
        d, r_basis = 9, 2
        parents = np.array([5, 2], dtype=np.int32)
        fibers = np.array([0, 1, 3, 4, 6, 7, 8], dtype=np.int32)
        r, m = len(parents), len(fibers)
        low = r * (r - 1) // 2
        n_params = 2 * r + 3 * low + 2 * m + 2 * m * r

        mean = rng.normal(size=d)
        basis_diag = np.exp(rng.uniform(-0.4, 0.5, size=d))
        basis_dirs = _orthonormal_rows(rng, r_basis, d)
        basis_mults = np.array([0.8, 1.5], dtype=np.float64)
        params = rng.normal(scale=0.45, size=n_params)

        plan_ptr = ct.c_void_p()
        err = ct.create_string_buffer(2048)
        rc = lib.weft_create_hierarchical_plan(
            d,
            r_basis,
            mean,
            basis_diag,
            basis_dirs.ctypes.data,
            basis_mults.ctypes.data,
            r,
            parents,
            m,
            fibers,
            n_params,
            params,
            ct.byref(plan_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc, 0, err.value.decode())
        plan = NativePlan(lib, int(plan_ptr.value), d, {})
        try:
            z_batch = rng.normal(size=(20, d))
            q_batch = plan.forward(z_batch)
            z_back = plan.inverse(q_batch)
            q_back = plan.forward(z_back)
            np.testing.assert_allclose(z_back, z_batch, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(q_back, q_batch, atol=1e-12, rtol=1e-12)

            z0 = rng.normal(size=d)
            g_phys = rng.normal(size=d)
            logdet, pullback, logdet_grad = plan.jacobian_ops(z0, g_phys)

            eps = 1e-6
            jac_fd = np.empty((d, d))
            ld_fd = np.empty(d)
            for j in range(d):
                dz = np.zeros(d)
                dz[j] = eps
                qp = plan.forward(z0 + dz)
                qm = plan.forward(z0 - dz)
                jac_fd[:, j] = (qp - qm) / (2.0 * eps)
                lp_p, _, _ = plan.jacobian_ops(z0 + dz, g_phys)
                lp_m, _, _ = plan.jacobian_ops(z0 - dz, g_phys)
                ld_fd[j] = (lp_p - lp_m) / (2.0 * eps)

            sign, expected_logdet = np.linalg.slogdet(jac_fd)
            self.assertGreater(sign, 0.0)
            np.testing.assert_allclose(logdet, expected_logdet, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(pullback, jac_fd.T @ g_phys, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(logdet_grad, ld_fd, atol=1e-8, rtol=1e-8)
        finally:
            plan.close()

        # Verify HierarchicalTransportObjective analytic gradients against finite differences.
        adapter = PythonTargetAdapter(NonGaussianQuartic(d), d)
        prev_params = rng.normal(scale=0.25, size=n_params)
        eval_params = rng.normal(scale=0.35, size=n_params)

        def eval_h_obj(p_vec):
            obj_val = ct.c_double()
            grad_out = np.empty(n_params, dtype=np.float64)
            rc_o = lib.weft_eval_hierarchical_objective_callback(
                adapter.callback,
                None,
                d,
                r_basis,
                mean,
                basis_diag,
                basis_dirs.ctypes.data,
                basis_mults.ctypes.data,
                r,
                parents,
                m,
                fibers,
                n_params,
                prev_params,
                np.ascontiguousarray(p_vec, dtype=np.float64),
                6,
                987654,
                0.5,
                0.02,
                ct.byref(obj_val),
                grad_out,
                err,
                len(err),
            )
            self.assertEqual(rc_o, 0, err.value.decode())
            return float(obj_val.value), grad_out

        _, grad_analytic = eval_h_obj(eval_params)
        grad_fd = np.empty(n_params)
        step = 1e-6
        for k in range(n_params):
            dp = np.zeros(n_params)
            dp[k] = step
            fp, _ = eval_h_obj(eval_params + dp)
            fm, _ = eval_h_obj(eval_params - dp)
            grad_fd[k] = (fp - fm) / (2.0 * step)
        np.testing.assert_allclose(grad_analytic, grad_fd, rtol=1e-6, atol=1e-7)

    def test_psis_khat_analytical_calibration_and_nan_rejection(self):
        rng = np.random.default_rng(707)
        z = rng.normal(size=4096)

        # Overdispersed proposal (sigma_q = 1.25 > sigma_pi = 1.0): bounded upper weights, k < 0.2
        lw_good = -0.5 * z * z - (-0.5 * (z / 1.25) ** 2 - np.log(1.25))
        good = psis_diagnostics(lw_good)
        self.assertTrue(good["valid"])
        self.assertLess(good["k_hat"], 0.20)
        self.assertGreater(good["ess_fraction"], 0.85)

        # Underdispersed proposal (sigma_q = 1.0 < sigma_pi = 2.5 => true k = 1 - 1/6.25 = 0.84 > 0.5)
        lw_heavy = -0.5 * (z / 2.5) ** 2 - np.log(2.5) - (-0.5 * z * z)
        heavy = psis_diagnostics(lw_heavy)
        self.assertTrue(heavy["valid"])
        self.assertGreater(heavy["k_hat"], 0.55)

        # Any NaN invalidates the proposal for independence MH.
        lw_nan = lw_good.copy()
        lw_nan[17] = np.nan
        bad = psis_diagnostics(lw_nan)
        self.assertFalse(bad["valid"])
        self.assertTrue(np.isinf(bad["k_hat"]))
        self.assertEqual(bad["invalid_draws"], 1)


class AdversarialSamplerTests(unittest.TestCase):
    def test_bimodal_separated_starts_preserve_basins_without_pooling(self):
        # Separated bimodal mixture: 0.5 * N(-8 e_1, I_4) + 0.5 * N(+8 e_1, I_4).
        # Per-chain fitting must NOT pool modes across chains, so chains started in
        # opposite modes remain unmixed under local/per-chain MTM and R-hat > 1.5 flags it.
        d = 4
        mu = np.zeros(d)
        mu[0] = 8.0

        def evaluate(x, *, score=False, strict=True):
            lp_neg = -0.5 * np.sum((x + mu) ** 2, axis=1)
            lp_pos = -0.5 * np.sum((x - mu) ** 2, axis=1)
            lp = np.logaddexp(lp_neg, lp_pos) - np.log(2.0)
            if not score:
                return lp
            w_pos = np.exp(lp_pos - np.logaddexp(lp_neg, lp_pos))[:, None]
            grad = (1.0 - w_pos) * (-(x + mu)) + w_pos * (-(x - mu))
            return lp, grad

        starts = np.array(
            [
                [-8.2, 0.1, -0.1, 0.2],
                [-7.8, -0.2, 0.2, -0.1],
                [7.9, 0.1, 0.0, -0.2],
                [8.3, -0.1, -0.2, 0.1],
            ]
        )
        draws, info = sample(
            SimpleNamespace(evaluate=evaluate),
            starts,
            draws=800,
            warmup=64,
            seed=909,
            kernel="mtm",
        )
        self.assertEqual(info["production_kernel"], "variational_mtm")
        self.assertLess(draws[0, :, 0].mean(), -7.0)
        self.assertLess(draws[1, :, 0].mean(), -7.0)
        self.assertGreater(draws[2, :, 0].mean(), 7.0)
        self.assertGreater(draws[3, :, 0].mean(), 7.0)
        rhat = float(stats.rhat(draws[:, :, 0], method="rank"))
        self.assertGreater(rhat, 1.5)

    def test_neals_funnel_across_dimensions_and_permuted_parents(self):
        exact_neck_prob = float(ndtr(-2.0))  # P(N(0, 3^2) < -6) = Phi(-2) = 0.02275013

        for dim, parent, seed in ((10, 4, 1401), (25, 17, 1402), (64, 39, 1403)):
            with self.subTest(backend="python", dim=dim, parent=parent):
                target = PermutedFunnel(dim, parent)
                rng = np.random.default_rng(seed)
                starts = rng.normal(scale=0.5, size=(4, dim))
                draws, info = sample(target, starts, draws=1000, warmup=400, seed=seed)

                # Every chain's O(d) odd log-curvature detector should identify the true parent.
                for ch_diag in info["transport_chains"]:
                    self.assertIn(parent, ch_diag["detected_parents"])

                y = draws[:, :, parent]
                fibers = [j for j in range(dim) if j != parent]
                z_std = draws[:, :, fibers] * np.exp(-0.5 * y[:, :, None])
                rhat_y = float(stats.rhat(y, method="rank"))
                bulk_y = float(stats.ess(y, method="bulk"))
                tail_y = float(stats.ess(y, method="tail", prob=(0.05, 0.95)))

                self.assertLessEqual(rhat_y, 1.02)
                self.assertGreaterEqual(bulk_y, 400.0)
                self.assertGreaterEqual(tail_y, 400.0)
                self.assertAlmostEqual(float(y.mean()), 0.0, delta=0.30)
                self.assertAlmostEqual(float(y.std()), 3.0, delta=0.30)
                self.assertAlmostEqual(float(np.mean(z_std**2)), 1.0, delta=0.12)
                self.assertAlmostEqual(float(np.mean(y < -6.0)), exact_neck_prob, delta=0.015)

        # Compiled Stan target with single `vector[25] theta` (no scalar parameter-name clue)
        # and permuted parent_idx = 14 (0-based index 13).
        stan_data = json.dumps({"D": 25, "parent_idx": 14})
        stan_target = StanTarget(compiled_fixture("funnel_permuted"), stan_data, seed=55)
        starts_stan = np.random.default_rng(1404).normal(scale=0.5, size=(4, 25))
        draws_s, info_s = sample(stan_target, starts_stan, draws=1000, warmup=400, seed=1404)
        for ch_diag in info_s["transport_chains"]:
            self.assertIn(13, ch_diag["detected_parents"])
        y_s = draws_s[:, :, 13]
        self.assertLessEqual(float(stats.rhat(y_s, method="rank")), 1.02)
        self.assertGreaterEqual(float(stats.ess(y_s, method="bulk")), 400.0)
        self.assertAlmostEqual(float(y_s.std()), 3.0, delta=0.30)
        self.assertAlmostEqual(float(np.mean(y_s < -6.0)), exact_neck_prob, delta=0.015)

    def test_custom_python_banana_and_additive_constant_validation(self):
        # 2D banana: x0 ~ N(0, 2^2), x1 | x0 ~ N(0.25 * (x0^2 - 4), 0.5^2)
        # Exact moments: E[x0] = 0, Var(x0) = 4, E[x1] = 0,
        # Var(x1) = 0.25^2 * Var(x0^2) + 0.25 = 0.0625 * (2 * 16) + 0.25 = 2.25.
        def banana_eval(x, *, score=False, strict=True):
            with np.errstate(over="ignore", invalid="ignore"):
                x0, x1 = x[:, 0], x[:, 1]
                res = x1 - 0.25 * (x0 * x0 - 4.0)
                lp = -0.5 * (x0 * x0 / 4.0 + res * res / 0.25)
                if not score:
                    return lp
                g0 = -x0 / 4.0 + (res / 0.25) * (0.5 * x0)
                g1 = -res / 0.25
                return lp, np.column_stack([g0, g1])

        starts = np.array([[-1.0, -0.5], [1.2, 0.2], [0.0, -1.0], [-2.0, 0.5]])
        draws, info = sample(SimpleNamespace(evaluate=banana_eval), starts, draws=1200, seed=314)
        flat = draws.reshape(-1, 2)
        self.assertLessEqual(float(stats.rhat(draws[:, :, 0], method="rank")), 1.02)
        self.assertLessEqual(float(stats.rhat(draws[:, :, 1], method="rank")), 1.02)
        np.testing.assert_allclose(flat.mean(axis=0), [0.0, 0.0], atol=0.18)
        np.testing.assert_allclose(flat.var(axis=0), [4.0, 2.25], atol=0.35)
        self.assertGreater(info["gradient_calls"], 0)

        # Verify numerical quadrature agreement on E[cos(x1)]
        norm_const, _ = dblquad(
            lambda x1, x0: np.exp(banana_eval(np.array([[x0, x1]]))[0]),
            -12.0,
            12.0,
            -12.0,
            20.0,
        )
        cos_num, _ = dblquad(
            lambda x1, x0: np.cos(x1) * np.exp(banana_eval(np.array([[x0, x1]]))[0]),
            -12.0,
            12.0,
            -12.0,
            20.0,
        )
        self.assertAlmostEqual(float(np.mean(np.cos(flat[:, 1]))), cos_num / norm_const, delta=0.05)

        # Inconsistent additive constants between score=False and score=True must raise ValueError.
        def inconsistent_eval(x, *, score=False, strict=True):
            lp, g = banana_eval(x, score=True)
            return (lp + 5.0, g) if score else lp

        with self.assertRaises(ValueError):
            sample(SimpleNamespace(evaluate=inconsistent_eval), starts, draws=100, seed=1)

        # Programming exceptions inside the callback must propagate out of C++, never be swallowed.
        calls = {"n": 0}

        def buggy_eval(x, *, score=False, strict=True):
            calls["n"] += 1
            if calls["n"] > 4:
                raise ZeroDivisionError("intentional callback bug")
            return banana_eval(x, score=score, strict=strict)

        with self.assertRaises(ZeroDivisionError):
            sample(SimpleNamespace(evaluate=buggy_eval), starts, draws=50, seed=2)

    def test_detailed_balance_for_shared_siblings_and_select_path(self):
        q = np.array([0.15, 0.65, 0.20])
        pi = np.array([0.35, 0.10, 0.55])
        w = pi / q
        for k in (1, 2, 4):
            transition = np.zeros((3, 3))
            for trials in itertools.product(range(3), repeat=k):
                trials_arr = np.array(trials)
                total = w[trials_arr].sum()
                mass = q[trials_arr].prod()
                for y in trials_arr:
                    for x in range(3):
                        take = min(1.0, total / (total - w[y] + w[x]))
                        prob = mass * w[y] / total
                        transition[x, y] += prob * take
                        transition[x, x] += prob * (1.0 - take)
            flow = pi[:, None] * transition
            np.testing.assert_allclose(flow, flow.T, atol=1e-14)
            np.testing.assert_allclose(transition.sum(axis=1), 1.0, atol=1e-13)

        rng = np.random.default_rng(66)
        lib = load_batch()
        for k in (1, 4):
            weights = rng.normal(scale=5.0, size=(400, k))
            weights[::7] = -np.inf
            idx, chosen, rest = trial_pool(rng, weights)
            logu = -rng.exponential(size=len(weights))
            got = np.empty(len(weights), dtype=np.int32)
            lib.select_path(len(weights), 1.0, np.ascontiguousarray(chosen), rest, logu, got)
            last, current = -1, 1.0
            for i, row in enumerate(weights):
                backward = row.copy()
                backward[idx[i]] = current
                if np.isfinite(chosen[i]) and logu[i] < logsumexp(row) - logsumexp(backward):
                    last, current = i, chosen[i]
                self.assertEqual(last, got[i])

    def test_gaussian_psis_mtm_gate_and_deterministic_seed_replay(self):
        target = CorrelatedGaussian()
        x0 = np.array([[-2.0, 1.0, 0.0], [2.0, 4.0, -1.0], [0.0, 0.0, 0.5], [-1.0, -3.0, 2.0]])
        a, info = sample(target, x0, draws=2300, warmup=32, seed=411)
        b, _ = sample(target, x0, draws=2300, warmup=32, seed=411)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(info["production_kernel"], "variational_mtm")
        self.assertTrue(info["psis_gate"]["passed"])
        self.assertLess(info["psis_gate"]["max_k_hat"], 0.5)
        np.testing.assert_allclose(a.mean(axis=(0, 1)), target.mean, atol=0.06)
        np.testing.assert_allclose(np.cov(a.reshape(-1, 3).T), target.cov, atol=0.09)
        self.assertEqual(len(info["acceptance"]), 4)

        # Also verify exact deterministic seed replay on the C++ NUTS path.
        p1, info_p1 = sample(target, x0, draws=200, warmup=50, seed=512, kernel="nuts")
        p2, _ = sample(target, x0, draws=200, warmup=50, seed=512, kernel="nuts")
        np.testing.assert_array_equal(p1, p2)
        self.assertEqual(info_p1["production_kernel"], "nuts")

        with self.assertRaises(ValueError):
            sample(target, x0, draws=0)

    def test_ode_lotka_volterra_sensitivity_and_sampling(self):
        fixture = Path(__file__).parent / "fixtures" / "lotka_volterra"
        target = StanTarget(compiled_fixture("lotka_volterra"), str(fixture / "data.json"))
        starts = json.loads((fixture / "starts.json").read_text())
        points = np.stack([target.model.param_unconstrain_json(json.dumps(p)) for p in starts[:4]])
        info = target.select_density(points)
        self.assertTrue(info["sensitivity_density"])
        self.assertGreater(info["nonfinite_value_only_starts"], 0)
        exact = [target.model.log_density_gradient(x, propto=False, jacobian=True)[0] for x in points]
        np.testing.assert_allclose(target.evaluate(points), exact, rtol=1e-14)

        draws, run_info = sample(target, points[:2], draws=100, warmup=60, seed=777)
        self.assertEqual(draws.shape, (2, 100, target.dimension))
        self.assertTrue(np.isfinite(draws).all())
        self.assertGreater(run_info["gradient_calls"], 0)

    def test_stan_batch_and_cli_round_trip(self):
        simplex_lib = compiled_fixture("simplex")
        target = StanTarget(simplex_lib, "{}")
        x = np.random.default_rng(3).normal(size=(9, 4))
        con = target.transform(x)
        np.testing.assert_allclose(con.sum(axis=1), 1.0)
        np.testing.assert_allclose(target.transform(con, inverse=True), x, atol=1e-13)
        lp, g = target.evaluate(x, score=True)
        for i, row in enumerate(x):
            expected, grad = target.model.log_density_gradient(row, propto=False, jacobian=True)
            np.testing.assert_allclose([lp[i], target.evaluate(row[None])[0]], expected)
            np.testing.assert_allclose(g[i], grad)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "draws.csv"
            rc = target.batch.write_draws_csv(bytes(csv_path), b"a,b,c,d,e", len(x), 5, con)
            self.assertEqual(rc, 0)
            np.testing.assert_allclose(np.loadtxt(csv_path, delimiter=",", skiprows=1), con)

            npz_path = Path(tmp) / "simplex_out.npz"
            cli_main(
                [
                    str(simplex_lib),
                    "--chains",
                    "2",
                    "--draws",
                    "250",
                    "--seed",
                    "19",
                    "--out",
                    str(npz_path),
                ]
            )
            self.assertTrue(npz_path.is_file())
            archive = np.load(npz_path)
            self.assertEqual(archive["unconstrained"].shape, (2, 250, 4))
            self.assertEqual(archive["parameters"].shape, (2, 250, 5))
            np.testing.assert_allclose(archive["parameters"].sum(axis=-1), 1.0, atol=1e-12)
            diag = json.loads(str(archive["diagnostics"]))
            self.assertIn(diag["production_kernel"], ("variational_mtm", "nuts"))

    def test_hard_unconstrained_boundary_and_extreme_initial_potential(self):
        # Regression test for two failure modes exposed by Discourse 41542 models:
        # 1) An implicit hard positivity boundary q[:, 0] > 0 in unconstrained space
        #    started at q0 in [0.08, 0.35] while coordinate 1 sits at mean 5000 (sd 40),
        #    testing coordinate-wise boundary backoff without shrinking interior scales.
        # 2) Extreme initial potential U(x0) ~ 2e18 on coordinate 2 (mean 2e5, sd 1e-4)
        #    where float64 precision loss rounds unit perturbations to zero.
        d = 14
        mu = np.zeros(d)
        mu[0] = 2.5
        mu[1] = 5000.0
        mu[2] = 200000.0
        sd = np.ones(d)
        sd[0] = 0.25
        sd[1] = 40.0
        sd[2] = 1e-4

        def evaluate(x, *, score=False, strict=True):
            valid = x[:, 0] > 0.0
            diff = (x - mu) / sd
            lp = np.where(valid, -0.5 * np.sum(diff * diff, axis=1), np.nan)
            if not score:
                return lp
            grad = -diff / sd
            grad[~valid] = np.nan
            return lp, grad

        rng = np.random.default_rng(41542)
        starts = rng.uniform(-1.0, 1.0, size=(4, d))
        starts[:, 0] = np.array([0.08, 0.15, 0.22, 0.35])
        init_lp = evaluate(starts)
        self.assertTrue(np.all(init_lp < -1e18))

        draws, info = sample(
            SimpleNamespace(evaluate=evaluate),
            starts,
            draws=600,
            warmup=300,
            seed=41542,
        )
        self.assertTrue(np.isfinite(draws).all())
        self.assertTrue(np.all(draws[:, :, 0] > 0.0))
        for j, tol in ((0, 0.05), (1, 8.0), (2, 2e-5)):
            self.assertLessEqual(float(stats.rhat(draws[:, :, j], method="rank")), 1.02)
            self.assertAlmostEqual(float(draws[:, :, j].mean()), float(mu[j]), delta=tol)

    def test_ensemble_warmup_nuts_and_mtm_and_thread_determinism(self):
        from weftmc import fit_vi

        stan_target = StanTarget(compiled_fixture("simplex"), "{}")
        vi_res = fit_vi(stan_target, draws=256, threads=4, refine="never", seed=911)

        d_t1, info_t1 = sample(
            stan_target,
            vi_res,
            chains=64,
            draws=50,
            warmup=20,
            kernel="nuts",
            ensemble_warmup=True,
            threads=1,
            seed=911,
        )
        d_t4, info_t4 = sample(
            stan_target,
            vi_res,
            chains=64,
            draws=50,
            warmup=20,
            kernel="nuts",
            ensemble_warmup=True,
            threads=4,
            seed=911,
        )
        self.assertEqual(d_t1.shape, (64, 50, stan_target.dimension))
        self.assertTrue(info_t1["ensemble_warmup"])
        self.assertEqual(info_t1["warmup"], 20)
        np.testing.assert_array_equal(d_t1, d_t4)
        self.assertGreaterEqual(info_t4["ensemble_details"]["pooled_metric_updates"], 1)

        d_mtm, info_mtm = sample(
            stan_target,
            vi_res,
            chains=64,
            draws=50,
            ensemble_warmup="auto",
            threads=4,
            seed=911,
        )
        self.assertEqual(d_mtm.shape, (64, 50, stan_target.dimension))
        self.assertTrue(info_mtm["ensemble_warmup"])
        self.assertTrue(np.isfinite(d_mtm).all())


if __name__ == "__main__":
    unittest.main()
