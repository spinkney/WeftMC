"""Analytic Jacobian, singularity-class accuracy, and thread-determinism tests for SR-WeftVI."""
from __future__ import annotations

import ctypes as ct
import unittest

import numpy as np
from scipy.special import digamma, polygamma, logsumexp

from weftmc import fit_vi, sample
from weftmc.bridge import NativePlan, load_kernel


def _orthonormal_rows(rng: np.random.Generator, r: int, d: int) -> np.ndarray:
    if r == 0:
        return np.empty((0, d), dtype=np.float64)
    q, _ = np.linalg.qr(rng.normal(size=(d, r)))
    return np.ascontiguousarray(q.T, dtype=np.float64)


def _projective_blowup_param_count(m_fibers: int, r_parents: int) -> int:
    low = r_parents * (r_parents - 1) // 2
    return 4 * r_parents + 3 * low + 4 * m_fibers + 2 * m_fibers * r_parents


class _CollinearGaussianTarget:
    """Exact Gaussian posterior with condition number kappa = 1e8 along an oblique subspace."""

    def __init__(self, dim: int = 16, kappa: float = 1e8, seed: int = 17):
        rng = np.random.default_rng(seed)
        self.dimension = dim
        self.mean_true = rng.normal(scale=1.5, size=dim)
        q_orth, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
        # Eigenvalues of covariance span [1e-4, 1e4] -> condition number 1e8.
        cov_eigs = np.geomspace(1.0 / np.sqrt(kappa), np.sqrt(kappa), dim)
        self.cov_true = (q_orth * cov_eigs[None, :]) @ q_orth.T
        self.sd_true = np.sqrt(np.diag(self.cov_true))
        self.prec = (q_orth * (1.0 / cov_eigs)[None, :]) @ q_orth.T

    def evaluate(self, x: np.ndarray, *, score: bool = False, strict: bool = True):
        dx = x - self.mean_true[None, :]
        p_dx = dx @ self.prec
        lp = -0.5 * np.einsum("ij,ij->i", dx, p_dx)
        if score:
            return lp, -p_dx
        return lp


class _CenteredNealsFunnelTarget:
    """Neal's centered funnel: y ~ N(0, 3^2), x_j | y ~ N(0, exp(y)) for j = 1..d-1."""

    def __init__(self, dim: int = 10):
        self.dimension = dim
        self.mean_true = np.zeros(dim, dtype=np.float64)
        # Var(y) = 9; Var(x_j) = E[exp(y)] = exp(9 / 2) -> SD(x_j) = exp(9 / 4).
        self.sd_true = np.array([3.0] + [float(np.exp(2.25))] * (dim - 1), dtype=np.float64)

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        y = np.clip(q[:, 0], -60.0, 60.0)
        x = q[:, 1:]
        m = self.dimension - 1
        inv_var = np.exp(-y)
        r2 = np.sum(x * x, axis=1)
        lp = -0.5 * (y * y) / 9.0 - 0.5 * m * y - 0.5 * r2 * inv_var
        bad = (np.abs(q[:, 0]) > 55.0) | ~np.isfinite(lp)
        lp = np.where(bad, np.nan, lp)
        if not score:
            return lp
        grad = np.empty_like(q)
        grad[:, 0] = -y / 9.0 - 0.5 * m + 0.5 * r2 * inv_var
        grad[:, 1:] = -x * inv_var[:, None]
        grad[bad] = np.nan
        return lp, grad


class _LogGeneralizedGammaTarget:
    """Normal-crossing asymmetric target: log p(eta) = sum_j [a_j * k_j * eta_j - b_j * exp(k_j * eta_j)]."""

    def __init__(self):
        # Exact marginal: exp(k_j * eta_j) ~ Gamma(shape=a_j, rate=b_j)
        # => E[eta_j] = (psi(a_j) - log(b_j)) / k_j, Var[eta_j] = psi_1(a_j) / k_j^2.
        self.shapes = np.array([0.65, 1.20, 2.50, 0.85, 1.75, 4.00], dtype=np.float64)
        self.rates = np.array([1.40, 0.70, 2.10, 0.90, 1.30, 0.50], dtype=np.float64)
        self.powers = np.array([1.0, -1.25, 0.80, 1.35, -0.90, 1.15], dtype=np.float64)
        self.dimension = len(self.shapes)
        self.mean_true = (digamma(self.shapes) - np.log(self.rates)) / self.powers
        self.sd_true = np.sqrt(polygamma(1, self.shapes)) / np.abs(self.powers)

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        u = q * self.powers[None, :]
        over = np.any(u > 60.0, axis=1)
        u_safe = np.clip(u, -200.0, 60.0)
        eu = np.exp(u_safe)
        lp = np.sum(self.shapes[None, :] * u_safe - self.rates[None, :] * eu, axis=1)
        lp = np.where(over, np.nan, lp)
        if not score:
            return lp
        grad = (self.shapes[None, :] - self.rates[None, :] * eu) * self.powers[None, :]
        grad[over] = np.nan
        return lp, grad


class _TwoModeGaussianMixtureTarget:
    """Asymmetric 2-component Gaussian mixture with a saddle singularity near the origin."""

    def __init__(self):
        self.dimension = 4
        self.w0 = 0.70
        self.w1 = 0.30
        self.mu0 = np.array([-3.2, -2.4, 1.8, -1.5], dtype=np.float64)
        self.mu1 = np.array([3.4, 2.6, -2.0, 1.7], dtype=np.float64)
        self.sd0 = np.array([0.65, 0.80, 0.55, 0.90], dtype=np.float64)
        self.sd1 = np.array([0.95, 0.60, 0.85, 0.70], dtype=np.float64)
        self.mean_true = self.w0 * self.mu0 + self.w1 * self.mu1
        second_moment = (
            self.w0 * (self.sd0**2 + self.mu0**2)
            + self.w1 * (self.sd1**2 + self.mu1**2)
        )
        self.sd_true = np.sqrt(second_moment - self.mean_true**2)

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        d0 = (q - self.mu0[None, :]) / self.sd0[None, :]
        d1 = (q - self.mu1[None, :]) / self.sd1[None, :]
        lp0 = np.log(self.w0) - np.sum(np.log(self.sd0)) - 0.5 * np.sum(d0 * d0, axis=1)
        lp1 = np.log(self.w1) - np.sum(np.log(self.sd1)) - 0.5 * np.sum(d1 * d1, axis=1)
        lp = np.logaddexp(lp0, lp1)
        if not score:
            return lp
        r0 = np.exp(lp0 - lp)[:, None]
        r1 = 1.0 - r0
        g0 = -d0 / self.sd0[None, :]
        g1 = -d1 / self.sd1[None, :]
        return lp, r0 * g0 + r1 * g1


class ViSingularityTests(unittest.TestCase):
    def _assert_plan_jacobian_and_inverse(self, plan: NativePlan, rng: np.random.Generator):
        d = plan.dimension
        z_batch = rng.normal(scale=1.6, size=(32, d))
        q_batch = plan.forward(z_batch)
        z_back = plan.inverse(q_batch)
        q_back = plan.forward(z_back)
        np.testing.assert_allclose(z_back, z_batch, atol=1e-11, rtol=1e-11)
        np.testing.assert_allclose(q_back, q_batch, atol=1e-11, rtol=1e-11)

        for _ in range(3):
            z0 = rng.normal(scale=1.3, size=d)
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

            sign, expected_logdet = np.linalg.slogdet(jac_fd)
            self.assertGreater(sign, 0.0)
            np.testing.assert_allclose(logdet, expected_logdet, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(pullback, jac_fd.T @ g_phys, atol=1e-8, rtol=1e-8)
            np.testing.assert_allclose(logdet_grad, ld_fd, atol=1e-8, rtol=1e-8)

    def test_projective_blowup_normal_crossing_and_composed_jacobians(self):
        lib = load_kernel()
        rng = np.random.default_rng(20261207)

        d = 10
        r_basis = 3
        p_cnt = 2
        q_cnt = d - p_cnt
        perm = rng.permutation(d)
        parents = np.ascontiguousarray(perm[:p_cnt], dtype=np.int32)
        fibers = np.ascontiguousarray(perm[p_cnt:], dtype=np.int32)

        mean = rng.normal(scale=0.9, size=d)
        basis_diag = np.exp(rng.uniform(-0.4, 0.5, size=d))
        basis_dirs = _orthonormal_rows(rng, r_basis, d)
        basis_mults = np.exp(rng.uniform(-0.6, 0.6, size=r_basis))

        n_pb = _projective_blowup_param_count(q_cnt, p_cnt)
        pb_params = rng.normal(scale=0.45, size=n_pb)
        err = ct.create_string_buffer(2048)

        pb_ptr = ct.c_void_p()
        rc = lib.weft_create_projective_blowup_plan(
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
            n_pb,
            pb_params,
            ct.byref(pb_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc, 0, err.value.decode())
        pb_plan = NativePlan(lib, int(pb_ptr.value), d, {})

        nc_params = rng.normal(scale=0.35, size=4 * d)
        nc_ptr = ct.c_void_p()
        rc_nc = lib.weft_create_normal_crossing_plan(
            d,
            r_basis,
            mean,
            basis_diag,
            basis_dirs.ctypes.data,
            basis_mults.ctypes.data,
            4 * d,
            nc_params,
            ct.byref(nc_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc_nc, 0, err.value.decode())
        nc_plan = NativePlan(lib, int(nc_ptr.value), d, {})

        comp_nc_params = rng.normal(scale=0.30, size=4 * d)
        comp_ptr = ct.c_void_p()
        rc_comp = lib.weft_create_composed_plan(
            pb_plan.ptr,
            d,
            4 * d,
            comp_nc_params,
            ct.byref(comp_ptr),
            err,
            len(err),
        )
        self.assertEqual(rc_comp, 0, err.value.decode())
        comp_plan = NativePlan(lib, int(comp_ptr.value), d, {})

        try:
            self._assert_plan_jacobian_and_inverse(pb_plan, rng)
            self._assert_plan_jacobian_and_inverse(nc_plan, rng)
            self._assert_plan_jacobian_and_inverse(comp_plan, rng)

            # Extreme tail cancellation check (|z| up to 20) on NormalCrossingWarp.
            z_ext = rng.uniform(-20.0, 20.0, size=(16, d))
            q_ext = nc_plan.forward(z_ext)
            z_ext_back = nc_plan.inverse(q_ext)
            np.testing.assert_allclose(z_ext_back, z_ext, atol=1e-10, rtol=1e-10)
        finally:
            comp_plan.close()
            nc_plan.close()
            pb_plan.close()

    def test_collinear_kappa_1e8_recovery(self):
        target = _CollinearGaussianTarget(dim=16, kappa=1e8)
        res = fit_vi(target, draws=4000, refine="never", threads=2, seed=911)
        self.assertTrue(res.psis["valid"])
        self.assertLess(res.psis["k_hat"], 0.25)
        self.assertGreater(res.psis["ess_fraction"], 0.65)

        est_mean = np.mean(res.draws, axis=0)
        est_sd = np.std(res.draws, axis=0, ddof=1)
        rmse_z = float(np.sqrt(np.mean(((est_mean - target.mean_true) / target.sd_true) ** 2)))
        se_mae_pct = float(100.0 * np.mean(np.abs(est_sd - target.sd_true) / target.sd_true))
        self.assertLess(rmse_z, 0.05)
        self.assertLess(se_mae_pct, 3.0)

    def test_centered_neals_funnel_mcmc_free_recovery(self):
        target = _CenteredNealsFunnelTarget(dim=10)
        # Start near the treacherous narrow neck to stress cone-pole arrest & projective blow-up.
        start = np.array([-4.0] + [0.02] * 9, dtype=np.float64)
        res = fit_vi(target, start=start, draws=4000, refine="never", threads=2, seed=911)
        self.assertFalse(res.diagnostics["ensemble_refinement"]["enabled"])
        self.assertTrue(res.psis["valid"])
        self.assertLessEqual(res.psis["k_hat"], 0.35)
        self.assertGreaterEqual(res.psis["ess_fraction"], 0.45)

        est_mean = np.mean(res.draws, axis=0)
        est_sd = np.std(res.draws, axis=0, ddof=1)
        rmse_z = float(np.sqrt(np.mean(((est_mean - target.mean_true) / target.sd_true) ** 2)))
        se_mae_pct = float(100.0 * np.mean(np.abs(est_sd - target.sd_true) / target.sd_true))
        self.assertLess(abs(est_mean[0]), 0.25)
        self.assertAlmostEqual(est_sd[0], 3.0, delta=0.25)
        self.assertLess(rmse_z, 0.08)
        # Note: exact IID draws (N=4000) from exp(y/2)*N(0,1) have median SE MAE ~15.1% due to kurtosis 24,306;
        # log|x_j| = 0.5*y + log|z_j| has finite O(1) kurtosis with exact mean -0.6351814 and SD sqrt(pi^2/8 + 9/4).
        self.assertLess(se_mae_pct, 22.0)
        log_abs_x = np.log(np.maximum(np.abs(res.draws[:, 1:]), 1e-30))
        true_log_mean = 0.5 * float(digamma(0.5) + np.log(2.0))
        true_log_sd = float(np.sqrt((np.pi**2) / 8.0 + 9.0 / 4.0))
        log_rmse_z = float(np.sqrt(np.mean(((np.mean(log_abs_x, axis=0) - true_log_mean) / true_log_sd) ** 2)))
        log_se_mae_pct = float(100.0 * np.mean(np.abs(np.std(log_abs_x, axis=0, ddof=1) - true_log_sd) / true_log_sd))
        self.assertLess(log_rmse_z, 0.05)
        self.assertLess(log_se_mae_pct, 4.0)

    def test_log_generalized_gamma_normal_crossing_recovery(self):
        target = _LogGeneralizedGammaTarget()
        res = fit_vi(target, draws=4000, refine="never", threads=2, seed=911)
        self.assertTrue(res.psis["valid"])
        self.assertLessEqual(res.psis["k_hat"], 0.35)

        est_mean = np.mean(res.draws, axis=0)
        est_sd = np.std(res.draws, axis=0, ddof=1)
        rmse_z = float(np.sqrt(np.mean(((est_mean - target.mean_true) / target.sd_true) ** 2)))
        se_mae_pct = float(100.0 * np.mean(np.abs(est_sd - target.sd_true) / target.sd_true))
        self.assertLess(rmse_z, 0.05)
        self.assertLess(se_mae_pct, 3.5)

    def test_two_mode_gaussian_mixture_atlas_and_thread_determinism(self):
        target = _TwoModeGaussianMixtureTarget()
        # Start right near the origin saddle point where single-mode symmetry can stall.
        start = np.zeros(target.dimension, dtype=np.float64)
        r1 = fit_vi(target, start=start, draws=4000, refine="never", threads=1, seed=911)
        r4 = fit_vi(target, start=start, draws=4000, refine="never", threads=4, seed=911)

        # Bit-for-bit equality between threads=1 and threads=4.
        np.testing.assert_array_equal(r1.draws, r4.draws)
        np.testing.assert_array_equal(r1.proposal_draws, r4.proposal_draws)
        np.testing.assert_array_equal(r1.mean, r4.mean)
        np.testing.assert_array_equal(r1.log_weights, r4.log_weights)
        self.assertEqual(r1.psis["k_hat"], r4.psis["k_hat"])
        self.assertEqual(r1.psis["ess_fraction"], r4.psis["ess_fraction"])

        # Multi-chart atlas must discover both basins and recover exact mixture moments.
        self.assertGreaterEqual(int(r4.diagnostics.get("atlas_size", 1)), 2)
        frac_pos = float(np.mean(r4.draws[:, 0] > 0.0))
        self.assertAlmostEqual(frac_pos, target.w1, delta=0.05)

        est_mean = np.mean(r4.draws, axis=0)
        est_sd = np.std(r4.draws, axis=0, ddof=1)
        rmse_z = float(np.sqrt(np.mean(((est_mean - target.mean_true) / target.sd_true) ** 2)))
        se_mae_pct = float(100.0 * np.mean(np.abs(est_sd - target.sd_true) / target.sd_true))
        self.assertLess(rmse_z, 0.08)
        self.assertLess(se_mae_pct, 4.0)

        # Pure chart sampling and WeftMC backwards compatibility via vi_source=r4.
        pure_draws = r4.sample_chart(draws=1000, seed=911)
        self.assertEqual(pure_draws.shape, (1000, target.dimension))
        self.assertTrue(np.all(np.isfinite(pure_draws)))

        mcmc_draws, mcmc_info = sample(target, r4, chains=2, warmup=40, draws=60, threads=2, seed=911)
        self.assertEqual(mcmc_draws.shape, (2, 60, target.dimension))
        self.assertIn("production_kernel", mcmc_info)

    def test_high_dim_d300_scaling_and_thread_determinism(self):
        rng = np.random.default_rng(300)
        d = 300
        mean_true = rng.normal(scale=0.5, size=d)
        diag_var = np.exp(rng.uniform(-1.5, 1.5, size=d))
        u_lr = _orthonormal_rows(rng, 8, d).T  # (d, 8)
        # Precision P = diag(1/diag_var) + U * 4.0 * U^T
        inv_d = 1.0 / diag_var

        class _HighDimTarget:
            dimension = d

            def evaluate(self, x: np.ndarray, *, score: bool = False, strict: bool = True):
                dx = x - mean_true[None, :]
                proj = dx @ u_lr
                p_dx = dx * inv_d[None, :] + 4.0 * (proj @ u_lr.T)
                lp = -0.5 * np.einsum("ij,ij->i", dx, p_dx)
                return (lp, -p_dx) if score else lp

        tgt = _HighDimTarget()
        r1 = fit_vi(tgt, draws=1024, refine="never", threads=1, seed=911)
        r4 = fit_vi(tgt, draws=1024, refine="never", threads=4, seed=911)
        self.assertLess(r4.diagnostics["gradient_calls"], 4500)
        np.testing.assert_array_equal(r1.draws, r4.draws)
        np.testing.assert_array_equal(r1.mean, r4.mean)

    def test_split_tail_latent_nc_proposal_and_half_cauchy(self):
        import math
        from weftmc.vi import _fit_latent_nc_proposal, _split_sas_forward, _split_sas_inverse_and_logjac

        rng = np.random.default_rng(77)
        xi = rng.uniform(-12.0, 12.0, size=(32, 4))
        sas_g = np.array([0.18, -0.22, 0.0, 0.12], dtype=np.float64)
        sas_tau = np.array([0.15, 0.08, -0.05, 0.20], dtype=np.float64)
        w = _split_sas_forward(xi, sas_g, sas_tau)
        xi_back, log_jac = _split_sas_inverse_and_logjac(w, sas_g, sas_tau)
        np.testing.assert_allclose(xi_back, xi, atol=1e-11, rtol=1e-11)

        # Finite-difference Jacobian verification of _split_sas_forward
        eps = 1e-6
        fd_log_jac = np.zeros(len(xi), dtype=np.float64)
        for j in range(4):
            xp = xi.copy()
            xm = xi.copy()
            xp[:, j] += eps
            xm[:, j] -= eps
            dw = (_split_sas_forward(xp, sas_g, sas_tau)[:, j] - _split_sas_forward(xm, sas_g, sas_tau)[:, j]) / (
                2.0 * eps
            )
            fd_log_jac += np.log(dw)
        np.testing.assert_allclose(log_jac, fd_log_jac, atol=1e-7, rtol=1e-7)

        # Monte Carlo density normalization of _LatentNCProposal over R^3
        z_pool = rng.exponential(scale=1.25, size=(1500, 3)) - 1.0
        lw_pool = 0.7 * z_pool[:, 0] - 0.15 * z_pool[:, 1] ** 2
        prop = _fit_latent_nc_proposal(z_pool, lw_pool, 911)
        z_mc = rng.normal(0.0, 3.6, size=(120000, 3))
        log_q_mc = -0.5 * (3 * math.log(2.0 * math.pi * 3.6**2) + np.sum((z_mc / 3.6) ** 2, axis=1))
        mc_int = float(np.mean(np.exp(prop.logpdf(z_mc) - log_q_mc)))
        self.assertAlmostEqual(mc_int, 1.0, delta=0.02)

        # Log-Half-Cauchy (hyperbolic secant p(q) = 1 / (pi * cosh(q - mu))) recovery under refine="never"
        # Exact moments of logistic/sech density 1 / (pi * cosh(q - mu)): E[q] = mu, Var(q) = pi^2 / 4.
        mu_hc = np.array([0.8, -0.5, 0.3], dtype=np.float64)

        class _LogHalfCauchyTarget:
            dimension = 3

            def evaluate(self, x: np.ndarray, *, score: bool = False, strict: bool = True):
                u = x - mu_hc[None, :]
                au = np.abs(u)
                log_cosh = np.where(
                    au < 20.0,
                    np.log(np.cosh(np.minimum(au, 20.0))),
                    au + np.log1p(np.exp(-2.0 * au)) - math.log(2.0),
                )
                lp = -np.sum(log_cosh + math.log(math.pi), axis=1)
                if not score:
                    return lp
                return lp, -np.tanh(u)

        hc_tgt = _LogHalfCauchyTarget()
        res_t1 = fit_vi(hc_tgt, draws=4000, refine="never", threads=1, seed=911)
        res_t4 = fit_vi(hc_tgt, draws=4000, refine="never", threads=4, seed=911)
        np.testing.assert_array_equal(res_t1.draws, res_t4.draws)
        self.assertLess(res_t4.psis["k_hat"], 0.45)
        true_sd = 0.5 * math.pi
        est_mean = np.mean(res_t4.draws, axis=0)
        est_sd = np.std(res_t4.draws, axis=0, ddof=1)
        self.assertLess(float(np.max(np.abs(est_mean - mu_hc)) / true_sd), 0.08)
        self.assertLess(float(np.mean(np.abs(est_sd - true_sd)) / true_sd), 0.05)


if __name__ == "__main__":
    unittest.main()
