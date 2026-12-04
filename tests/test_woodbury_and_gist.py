"""Jacobian, involution, funnel tail-quantile, and warmup refit tests for Woodbury & GIST."""
from __future__ import annotations

import ctypes as ct
import json
from types import SimpleNamespace
import unittest

from arviz_stats.base import array_stats as stats
import numpy as np
from scipy.integrate import dblquad
from scipy.stats import norm

from weftmc import PythonTargetAdapter, sample
from weftmc.bridge import NativePlan, load_kernel


def _orthonormal_rows(rng: np.random.Generator, r: int, d: int) -> np.ndarray:
    if r == 0:
        return np.empty((0, d), dtype=np.float64)
    q, _ = np.linalg.qr(rng.normal(size=(d, r)))
    return np.ascontiguousarray(q.T, dtype=np.float64)


def _woodbury_param_count(q: int, p: int) -> int:
    low = p * (p - 1) // 2
    return 2 * p + 3 * low + 3 * q + 3 * q * p


def _quantile_mcse(chains_2d: np.ndarray, prob: float, exact_density_at_q: float) -> float:
    """Order-statistic MCSE of empirical quantile at level prob accounting for chain autocorrelation."""
    indicators = (chains_2d <= np.quantile(chains_2d, prob)).astype(np.float64)
    ess_ind = float(stats.ess(indicators, method="bulk"))
    if not np.isfinite(ess_ind) or ess_ind <= 10.0:
        ess_ind = float(chains_2d.size) / 4.0
    var_q = prob * (1.0 - prob) / (max(ess_ind, 10.0) * (exact_density_at_q**2))
    return float(np.sqrt(var_q))


class WoodburyAndGistTests(unittest.TestCase):
    def test_woodbury_conditional_transport_bijectivity_and_jacobian_d12_and_d120(self):
        lib = load_kernel()

        for d, p_cnt, r_basis, r_wb, seed in (
            (12, 2, 2, 4, 202601),
            (120, 3, 4, 6, 202602),
        ):
            with self.subTest(dim=d, parents=p_cnt, wb_rank=r_wb):
                rng = np.random.default_rng(seed)
                perm = rng.permutation(d)
                parents = np.ascontiguousarray(perm[:p_cnt], dtype=np.int32)
                fibers = np.ascontiguousarray(perm[p_cnt:], dtype=np.int32)
                q_cnt = d - p_cnt

                mean = rng.normal(scale=0.8, size=d)
                basis_diag = np.exp(rng.uniform(-0.35, 0.45, size=d))
                basis_dirs = _orthonormal_rows(rng, r_basis, d)
                basis_mults = np.exp(rng.uniform(-0.5, 0.7, size=r_basis))

                lambda0 = np.exp(rng.uniform(-0.6, 0.8, size=q_cnt))
                # Make two columns of U_r share identical singular value to stress repeated eigenvalues in Loewner D_g.
                u_orth, _ = np.linalg.qr(rng.normal(size=(q_cnt, r_wb)))
                col_scales = np.array([1.4, 1.4] + list(rng.uniform(0.5, 1.8, size=r_wb - 2)))
                u_mat = np.ascontiguousarray(u_orth * col_scales[None, :], dtype=np.float64)
                linear_rhs = rng.normal(scale=0.5, size=q_cnt)

                n_params = _woodbury_param_count(q_cnt, p_cnt)
                params = rng.normal(scale=0.35, size=n_params)

                plan_ptr = ct.c_void_p()
                err = ct.create_string_buffer(2048)
                rc = lib.weft_create_woodbury_plan(
                    d,
                    r_basis,
                    mean,
                    basis_diag,
                    basis_dirs.ctypes.data,
                    basis_mults.ctypes.data,
                    p_cnt,
                    parents,
                    q_cnt,
                    fibers,
                    lambda0,
                    r_wb,
                    u_mat.ctypes.data,
                    linear_rhs,
                    n_params,
                    params,
                    ct.byref(plan_ptr),
                    err,
                    len(err),
                )
                self.assertEqual(rc, 0, err.value.decode())
                plan = NativePlan(lib, int(plan_ptr.value), d, {})
                try:
                    # 1) Bijectivity across 24 draws (< 1e-12).
                    z_batch = rng.normal(size=(24, d))
                    q_batch = plan.forward(z_batch)
                    z_back = plan.inverse(q_batch)
                    q_back = plan.forward(z_back)
                    np.testing.assert_allclose(z_back, z_batch, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(q_back, q_batch, atol=1e-12, rtol=1e-12)

                    # 2) Verify capacitance Cholesky L_C(h) L_C(h)^T == I_r + W(h)^T Lambda_0^{-1} W(h).
                    h_test = rng.normal(size=p_cnt)
                    l_cap = plan.capacitance_cholesky(h_test, r_wb)
                    low = p_cnt * (p_cnt - 1) // 2
                    off_wb = 2 * p_cnt + 3 * low + 2 * q_cnt + 2 * q_cnt * p_cnt
                    wb_intercept = params[off_wb : off_wb + q_cnt]
                    wb_slope = params[off_wb + q_cnt :].reshape(q_cnt, p_cnt)
                    raw_a = wb_intercept + wb_slope @ h_test
                    a_h = np.exp(8.0 * np.tanh(raw_a / 8.0))
                    w_h = a_h[:, None] * u_mat
                    expected_cap = np.eye(r_wb) + w_h.T @ ((1.0 / lambda0)[:, None] * w_h)
                    np.testing.assert_allclose(l_cap @ l_cap.T, expected_cap, atol=1e-12, rtol=1e-12)

                    # 3) Finite-difference check on log_abs_det_jacobian, pullback, and log_abs_det_gradient (< 1e-8).
                    z0 = rng.normal(size=d)
                    g_phys = rng.normal(size=d)
                    logdet, pullback, logdet_grad = plan.jacobian_ops(z0, g_phys)

                    eps = 1e-6
                    jac_fd = np.empty((d, d), dtype=np.float64)
                    ld_fd = np.empty(d, dtype=np.float64)
                    for j in range(d):
                        dz = np.zeros(d, dtype=np.float64)
                        dz[j] = eps
                        qp = plan.forward(z0 + dz)
                        qm = plan.forward(z0 - dz)
                        jac_fd[:, j] = (qp - qm) / (2.0 * eps)
                        ld_p, _, _ = plan.jacobian_ops(z0 + dz, g_phys)
                        ld_m, _, _ = plan.jacobian_ops(z0 - dz, g_phys)
                        ld_fd[j] = (ld_p - ld_m) / (2.0 * eps)

                    with np.errstate(all="ignore"):
                        sign, expected_logdet = np.linalg.slogdet(jac_fd)
                    self.assertGreater(sign, 0.0)
                    np.testing.assert_allclose(logdet, expected_logdet, atol=1e-8, rtol=1e-8)
                    np.testing.assert_allclose(pullback, jac_fd.T @ g_phys, atol=1e-8, rtol=1e-8)
                    np.testing.assert_allclose(logdet_grad, ld_fd, atol=1e-8, rtol=1e-8)
                finally:
                    plan.close()

    def test_gist_involution_and_gaussian_zero_energy_error(self):
        lib = load_kernel()
        err = ct.create_string_buffer(2048)

        def run_involution(adapter, d: int, z: np.ndarray, p: np.ndarray, level: int, tau: float):
            out_z = np.empty(d, dtype=np.float64)
            out_p = np.empty(d, dtype=np.float64)
            e_err = ct.c_double()
            e_span = ct.c_double()
            g_calls = ct.c_int()
            valid = ct.c_int()
            rc = lib.weft_gist_involution_check_callback(
                adapter.callback,
                None,
                d,
                np.ascontiguousarray(z, dtype=np.float64),
                np.ascontiguousarray(p, dtype=np.float64),
                level,
                tau,
                out_z,
                out_p,
                ct.byref(e_err),
                ct.byref(e_span),
                ct.byref(g_calls),
                ct.byref(valid),
                err,
                len(err),
            )
            self.assertEqual(rc, 0, err.value.decode())
            self.assertEqual(int(valid.value), 1)
            return out_z, out_p, float(e_err.value), float(e_span.value), int(g_calls.value)

        # 1) Zero energy error at k = 0 on standard Gaussians for tau = 1.1 across d in {12, 80}.
        for d in (12, 80):
            rng = np.random.default_rng(700 + d)

            def std_gauss_eval(x, *, score=False, strict=True):
                lp = -0.5 * np.sum(x * x, axis=1) - 1.2345
                return (lp, -x) if score else lp

            adapter = PythonTargetAdapter(SimpleNamespace(evaluate=std_gauss_eval), d)
            z0 = rng.normal(scale=1.5, size=d)
            p0 = rng.normal(scale=1.2, size=d)
            z1, p1, e_err, e_span, g_calls = run_involution(adapter, d, z0, p0, level=0, tau=1.1)
            self.assertEqual(g_calls, 2)  # 1 root + 1 microstep
            self.assertLess(abs(e_err), 1e-13)
            self.assertLess(e_span, 1e-13)
            # And involution F_0(F_0(z0, p0)) == (z0, p0)
            z2, p2, _, _, _ = run_involution(adapter, d, z1, p1, level=0, tau=1.1)
            np.testing.assert_allclose(z2, z0, atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(p2, p0, atol=1e-13, rtol=1e-13)

        # 2) Exact involution F_k(F_k(z, p)) == (z, p) on a non-Gaussian quartic-banana target for k = 0..3.
        d_ng = 10
        rng = np.random.default_rng(909)

        def non_gaussian_eval(x, *, score=False, strict=True):
            res = x[:, 1] - 0.3 * (x[:, 0] ** 2 - 1.0)
            lp = -0.5 * np.sum(x * x, axis=1) - 0.08 * np.sum(x**4, axis=1) - 1.5 * res * res
            if not score:
                return lp
            grad = -x - 0.32 * (x**3)
            grad[:, 1] -= 3.0 * res
            grad[:, 0] += 1.8 * res * x[:, 0]
            return lp, grad

        ng_adapter = PythonTargetAdapter(SimpleNamespace(evaluate=non_gaussian_eval), d_ng)
        z0 = rng.normal(scale=0.8, size=d_ng)
        p0 = rng.normal(scale=0.9, size=d_ng)
        for level in (0, 1, 2, 3):
            z1, p1, _, _, g_calls = run_involution(ng_adapter, d_ng, z0, p0, level=level, tau=1.1)
            self.assertEqual(g_calls, 1 + (1 << level))
            z2, p2, _, _, _ = run_involution(ng_adapter, d_ng, z1, p1, level=level, tau=1.1)
            np.testing.assert_allclose(z2, z0, atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(p2, p0, atol=1e-12, rtol=1e-12)

    def test_gist_neals_funnel_tail_quantiles_and_curved_ridge(self):
        # 1) Neal's funnel: tau ~ N(0, 3^2), x_j | tau ~ N(0, exp(tau)) for j = 1..15.
        dim_f = 16

        def funnel_eval(x, *, score=False, strict=True):
            with np.errstate(over="ignore", invalid="ignore"):
                tau = x[:, 0]
                xf = x[:, 1:]
                m = dim_f - 1
                inv_v = np.exp(np.clip(-tau, -500.0, 500.0))
                quad = np.sum(xf * xf, axis=1) * inv_v
                lp = -0.5 * (tau * tau / 9.0 + m * tau + quad)
                bad = (np.abs(tau) > 500.0) | ~np.isfinite(lp)
                lp = np.where(bad, np.nan, lp)
                if not score:
                    return lp
                grad = np.empty_like(x)
                grad[:, 0] = -tau / 9.0 - 0.5 * m + 0.5 * quad
                grad[:, 1:] = -xf * inv_v[:, None]
                bad_g = bad | ~np.all(np.isfinite(grad), axis=1)
                lp = np.where(bad_g, np.nan, lp)
                grad[bad_g] = np.nan
                return lp, grad

        funnel_target = SimpleNamespace(evaluate=funnel_eval, dimension=dim_f)
        starts_f = np.random.default_rng(3101).normal(scale=0.5, size=(4, dim_f))
        draws_f, info_f = sample(
            funnel_target,
            starts_f,
            draws=2500,
            warmup=400,
            seed=3101,
            kernel="gist",
            transport="woodbury",
        )
        self.assertEqual(info_f["production_kernel"], "gist")
        tau_draws = draws_f[:, :, 0]
        self.assertLessEqual(float(stats.rhat(tau_draws, method="rank")), 1.02)
        self.assertGreaterEqual(float(stats.ess(tau_draws, method="bulk")), 600.0)
        self.assertGreaterEqual(float(stats.ess(tau_draws, method="tail", prob=(0.05, 0.95))), 600.0)

        for prob in (0.01, 0.05):
            exact_q = float(3.0 * norm.ppf(prob))
            exact_pdf = float(norm.pdf(exact_q, loc=0.0, scale=3.0))
            emp_q = float(np.quantile(tau_draws, prob))
            mcse_q = _quantile_mcse(tau_draws, prob, exact_pdf)
            self.assertLessEqual(
                abs(emp_q - exact_q),
                4.0 * mcse_q,
                msg=f"Funnel tau {int(100*prob)}% quantile {emp_q:.4f} vs exact {exact_q:.4f} (4*MCSE={4*mcse_q:.4f})",
            )

        # Also check raw unwhitened funnel (transport='none') exercises local dyadic refinement levels k >= 3.
        starts_raw = np.random.default_rng(3102).normal(scale=0.4, size=(2, 6))

        def small_funnel_eval(x, *, score=False, strict=True):
            with np.errstate(over="ignore", invalid="ignore"):
                tau = x[:, 0]
                xf = x[:, 1:]
                m = 5
                inv_v = np.exp(np.clip(-tau, -500.0, 500.0))
                quad = np.sum(xf * xf, axis=1) * inv_v
                lp = -0.5 * (tau * tau / 9.0 + m * tau + quad)
                if not score:
                    return lp
                grad = np.empty_like(x)
                grad[:, 0] = -tau / 9.0 - 0.5 * m + 0.5 * quad
                grad[:, 1:] = -xf * inv_v[:, None]
                return lp, grad

        _, info_raw = sample(
            SimpleNamespace(evaluate=small_funnel_eval, dimension=6),
            starts_raw,
            draws=600,
            warmup=250,
            seed=3102,
            kernel="gist",
            transport="none",
        )
        self.assertTrue(any(ch["max_level_used"] >= 3 for ch in info_raw["gist_chains"]))

        # 2) Curved 6D banana ridge: x0 ~ N(0, 4), x1 | x0 ~ N(0.25 * (x0^2 - 4), 0.25), x_{2..5} ~ N(0, 1).
        dim_b = 6

        def curved_ridge_eval(x, *, score=False, strict=True):
            x0, x1 = x[:, 0], x[:, 1]
            res = x1 - 0.25 * (x0 * x0 - 4.0)
            rest = x[:, 2:]
            lp = -0.5 * (x0 * x0 / 4.0 + res * res / 0.25 + np.sum(rest * rest, axis=1))
            if not score:
                return lp
            grad = np.empty_like(x)
            grad[:, 0] = -x0 / 4.0 + (res / 0.25) * (0.5 * x0)
            grad[:, 1] = -res / 0.25
            grad[:, 2:] = -rest
            return lp, grad

        starts_b = np.random.default_rng(4201).normal(scale=0.8, size=(4, dim_b))
        draws_b, info_b = sample(
            SimpleNamespace(evaluate=curved_ridge_eval, dimension=dim_b),
            starts_b,
            draws=2000,
            warmup=400,
            seed=4201,
            kernel="gist",
        )
        self.assertEqual(info_b["production_kernel"], "gist")
        self.assertLessEqual(float(stats.rhat(draws_b[:, :, 0], method="rank")), 1.02)
        self.assertLessEqual(float(stats.rhat(draws_b[:, :, 1], method="rank")), 1.02)
        flat_b = draws_b.reshape(-1, dim_b)
        np.testing.assert_allclose(flat_b[:, :2].mean(axis=0), [0.0, 0.0], atol=0.16)
        np.testing.assert_allclose(flat_b[:, :2].var(axis=0), [4.0, 2.25], atol=0.32)

        norm_c, _ = dblquad(
            lambda x1, x0: np.exp(-0.5 * (x0 * x0 / 4.0 + (x1 - 0.25 * (x0 * x0 - 4.0)) ** 2 / 0.25)),
            -12.0,
            12.0,
            -12.0,
            20.0,
        )
        cos_c, _ = dblquad(
            lambda x1, x0: np.cos(x1)
            * np.exp(-0.5 * (x0 * x0 / 4.0 + (x1 - 0.25 * (x0 * x0 - 4.0)) ** 2 / 0.25)),
            -12.0,
            12.0,
            -12.0,
            20.0,
        )
        cos_draws = np.cos(draws_b[:, :, 1])
        ess_cos = float(stats.ess(cos_draws, method="bulk"))
        mcse_cos = float(np.std(cos_draws) / np.sqrt(max(ess_cos, 20.0)))
        self.assertLessEqual(abs(float(np.mean(cos_draws)) - cos_c / norm_c), 4.0 * mcse_cos)

    def test_warmup_pi_side_stein_refit_and_psis_gate2_upgrade(self):
        lib = load_kernel()
        d = 14
        rng = np.random.default_rng(8801)
        u_true, _ = np.linalg.qr(rng.normal(size=(d, 3)))
        cov_true = np.diag(np.linspace(0.7, 2.2, d)) + 4.5 * (u_true @ u_true.T)
        prec_true = np.linalg.inv(cov_true)
        mu_true = rng.uniform(-2.5, 2.5, size=d)

        def target_eval(x, *, score=False, strict=True):
            diff = x - mu_true
            g = -diff @ prec_true
            lp = 0.5 * np.sum(diff * g, axis=-1)
            return (lp, g) if score else lp

        # Build deliberately miscentered, 3x underdispersed initial affine plans so PSIS Gate #1 fails (k_hat > 0.7).
        n_chains = 2
        bad_plans: list[NativePlan] = []
        err = ct.create_string_buffer(2048)
        for c in range(n_chains):
            bad_mean = mu_true + rng.normal(scale=2.2, size=d)
            bad_diag = np.full(d, 0.32, dtype=np.float64)
            plan_ptr = ct.c_void_p()
            rc = lib.weft_create_low_rank_plan(
                d,
                0,
                bad_mean,
                bad_diag,
                None,
                None,
                0,
                None,
                0,
                None,
                ct.byref(plan_ptr),
                err,
                len(err),
            )
            self.assertEqual(rc, 0, err.value.decode())
            bad_plans.append(NativePlan(lib, int(plan_ptr.value), d, {"selected_kind": "affine"}))

        try:
            starts = mu_true[None, :] + rng.normal(scale=0.5, size=(n_chains, d))
            draws, info = sample(
                SimpleNamespace(evaluate=target_eval, dimension=d),
                starts,
                draws=1600,
                seed=8802,
                kernel="auto",
                _initial_plans=bad_plans,
            )
            gate = info["psis_gate"]
            self.assertFalse(gate["gate1_passed"])
            self.assertTrue(all(g1["k_hat"] > 0.65 for g1 in gate["gate1_chains"]))
            self.assertTrue(all(r is not None and r["adopted"] for r in gate["warmup_refit"]))
            for r in gate["warmup_refit"]:
                self.assertLess(r["selected_score_residual_rms"], 0.45 * r["initial_score_residual_rms"])
            self.assertTrue(gate["passed"])
            self.assertLess(gate["max_k_hat"], 0.5)
            self.assertEqual(info["production_kernel"], "variational_mtm")

            flat = draws.reshape(-1, d)
            np.testing.assert_allclose(flat.mean(axis=0), mu_true, atol=0.14)
            np.testing.assert_allclose(np.cov(flat.T), cov_true, atol=0.35)
        finally:
            for p in bad_plans:
                p.close()

        # Direct zero-evaluation C++ trajectory refit check on scale-modulated Woodbury precision:
        # h ~ N(0, 1), w | h ~ N(0, (I_q + exp(2 h) u u^T)^{-1} exp(h)).
        d_wb = 10
        q_wb = d_wb - 1
        rng_w = np.random.default_rng(8803)
        u_dir = rng_w.normal(size=q_wb)
        u_dir /= np.linalg.norm(u_dir)

        n_traj = 120
        q_traj = np.empty((n_traj, d_wb), dtype=np.float64)
        g_traj = np.empty((n_traj, d_wb), dtype=np.float64)
        for t in range(n_traj):
            h = float(rng_w.normal())
            prec_w = np.exp(-h) * (np.eye(q_wb) + np.exp(1.6 * h) * np.outer(u_dir, u_dir))
            cov_w = np.linalg.inv(prec_w)
            w = rng_w.multivariate_normal(np.zeros(q_wb), cov_w)
            q_traj[t, 0] = h
            q_traj[t, 1:] = w
            # Negative log-density gradients grad U = -score
            g_traj[t, 1:] = prec_w @ w
            g_traj[t, 0] = h

        init_ptr = ct.c_void_p()
        rc0 = lib.weft_create_low_rank_plan(
            d_wb,
            0,
            np.zeros(d_wb, dtype=np.float64),
            np.ones(d_wb, dtype=np.float64),
            None,
            None,
            0,
            None,
            0,
            None,
            ct.byref(init_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc0, 0)
        init_plan = NativePlan(lib, int(init_ptr.value), d_wb, {})
        refit_ptr = ct.c_void_p()
        diag_buf = ct.create_string_buffer(16384)
        try:
            rc_r = lib.weft_refit_trajectory_plan(
                init_plan.ptr,
                n_traj,
                d_wb,
                q_traj,
                g_traj,
                1,
                ct.byref(refit_ptr),
                diag_buf,
                len(diag_buf),
                err,
                len(err),
            )
            self.assertEqual(rc_r, 0, err.value.decode())
            r_diag = json.loads(diag_buf.value.decode())
            refit_plan = NativePlan(lib, int(refit_ptr.value), d_wb, r_diag)
            try:
                self.assertTrue(r_diag["updated"])
                self.assertEqual(r_diag["selected_kind"], "woodbury")
                self.assertLess(r_diag["selected_score_residual_rms"], r_diag["initial_score_residual_rms"])
            finally:
                refit_plan.close()
        finally:
            init_plan.close()


if __name__ == "__main__":
    unittest.main()
