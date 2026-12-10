"""Unit and regression tests for native C++ multi-parent blow-up maps,
Embedded Block-Laplace IS / Block-Diagonal VI (EBL), active-SAS fast paths,
and machine-verified exact symmetry orbit symmetrization."""
from __future__ import annotations

import ctypes as ct
import math
import unittest

import numpy as np

from weftmc import fit_sr_vi, fit_vi
from weftmc.blowup import MultiParentPulledBackTarget
from weftmc.bridge import PackedBlowupSpec, load_kernel
from weftmc.ebl import discover_ebl_structure
from weftmc.vi import (
    PythonTargetAdapter,
    _LatentNCProposal,
    _apply_verified_symmetry,
    _fit_latent_nc_proposal,
    _split_sas_inverse_and_logjac,
)
from tests.stan_models import compiled_fixture


class _NonLinearBaseTarget:
    def __init__(self, d: int):
        self.dimension = d
        rng = np.random.default_rng(20261210)
        self.shift = rng.normal(scale=0.35, size=d)
        A = rng.normal(scale=0.2, size=(d, d))
        self.P = np.eye(d) + A.T @ A

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        dq = rows - self.shift[None, :]
        p_dq = dq @ self.P
        lp = -0.5 * np.einsum("ij,ij->i", dq, p_dq) - 0.015 * np.sum(dq ** 4, axis=1)
        if not score:
            return lp
        return lp, -p_dq - 0.06 * (dq ** 3)


class _BlockDiagonalSkewTarget:
    """K independent 2D mildly skewed/correlated blocks (g = 0)."""

    def __init__(self, n_blocks: int = 16):
        self.n_blocks = n_blocks
        self.dimension = 2 * n_blocks
        self.param_names = [f"b_{k}.{j}" for k in range(n_blocks) for j in range(2)]
        self.mu = np.tile(np.array([0.4, -0.3]), n_blocks)
        self.rho = 0.72
        self.P2 = np.linalg.inv(np.array([[1.0, self.rho], [self.rho, 1.0]]))

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        dq = (rows - self.mu[None, :]).reshape(len(rows), self.n_blocks, 2)
        p_dq = np.einsum("ij,nkj->nki", self.P2, dq)
        lp = -0.5 * np.sum(dq * p_dq, axis=(1, 2))
        if not score:
            return lp
        grad = (-p_dq).reshape(len(rows), self.dimension)
        return lp, grad


class _CenteredBlockArrowheadTarget:
    """Centered hierarchical funnel with exact 1D numerical quadrature moments.

    Global params: g = [mu, log_tau] (indices 0, 1).
    Local blocks: K independent scalar children u_k | mu, log_tau ~ N(mu, exp(2*log_tau)),
    observed through y_k | u_k ~ N(u_k, sigma_y^2).
    """

    def __init__(self, k_groups: int = 24, sigma_y: float = 0.65):
        self.k_groups = k_groups
        self.sigma_y = sigma_y
        self.dimension = 2 + k_groups
        self.param_names = ["mu", "log_tau"] + [f"u.{k + 1}" for k in range(k_groups)]
        rng = np.random.default_rng(7711)
        self.y = rng.normal(loc=0.35, scale=0.45, size=k_groups)
        self.mu_sd = 2.0
        self.v_mean = -1.2
        self.v_sd = 0.85

    def exact_moments(self) -> tuple[np.ndarray, np.ndarray]:
        v_grid = np.linspace(self.v_mean - 7.0 * self.v_sd, self.v_mean + 7.0 * self.v_sd, 4001)
        dv = v_grid[1] - v_grid[0]
        tau2 = np.exp(2.0 * v_grid)
        s2 = self.sigma_y ** 2
        w_eff = 1.0 / (tau2 + s2)
        prec_mu = (1.0 / (self.mu_sd ** 2)) + self.k_groups * w_eff
        var_mu = 1.0 / prec_mu
        mean_mu = var_mu * (w_eff * float(np.sum(self.y)))

        y_bar = float(np.mean(self.y))
        ss_y = float(np.sum((self.y - y_bar) ** 2))
        log_like = (
            -0.5 * self.k_groups * np.log(tau2 + s2)
            - 0.5 * ss_y * w_eff
            - 0.5 * self.k_groups * w_eff * (y_bar ** 2)
            + 0.5 * (mean_mu ** 2) * prec_mu
            - 0.5 * np.log(prec_mu)
        )
        log_prior_v = -0.5 * ((v_grid - self.v_mean) / self.v_sd) ** 2
        lw = log_like + log_prior_v
        lw -= np.max(lw)
        pv = np.exp(lw)
        pv /= np.sum(pv) * dv
        w = pv * dv

        mean = np.zeros(self.dimension, dtype=np.float64)
        sd = np.zeros(self.dimension, dtype=np.float64)
        mean[0] = float(np.sum(w * mean_mu))
        sd[0] = math.sqrt(float(np.sum(w * (var_mu + (mean_mu - mean[0]) ** 2))))
        mean[1] = float(np.sum(w * v_grid))
        sd[1] = math.sqrt(float(np.sum(w * ((v_grid - mean[1]) ** 2))))

        inv_s2 = 1.0 / s2
        inv_tau2 = 1.0 / tau2
        prec_u = inv_s2 + inv_tau2
        lam = inv_tau2 / prec_u
        for k in range(self.k_groups):
            uk_cond_mean = (self.y[k] * inv_s2) / prec_u + lam * mean_mu
            uk_cond_var = (1.0 / prec_u) + (lam ** 2) * var_mu
            mean[2 + k] = float(np.sum(w * uk_cond_mean))
            sd[2 + k] = math.sqrt(float(np.sum(w * (uk_cond_var + (uk_cond_mean - mean[2 + k]) ** 2))))
        return mean, sd

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        mu = rows[:, 0:1]
        v = np.clip(rows[:, 1:2], -20.0, 20.0)
        u = rows[:, 2:]
        inv_tau2 = np.exp(-2.0 * v)
        inv_s2 = 1.0 / (self.sigma_y ** 2)
        du = u - mu
        dy = u - self.y[None, :]
        lp = (
            -0.5 * (rows[:, 0] / self.mu_sd) ** 2
            - 0.5 * ((rows[:, 1] - self.v_mean) / self.v_sd) ** 2
            - self.k_groups * rows[:, 1]
            - 0.5 * np.sum(inv_tau2 * (du ** 2), axis=1)
            - 0.5 * inv_s2 * np.sum(dy ** 2, axis=1)
        )
        if not score:
            return lp
        G = np.zeros_like(rows)
        G[:, 0] = -rows[:, 0] / (self.mu_sd ** 2) + np.sum(inv_tau2 * du, axis=1)
        G[:, 1] = -(rows[:, 1] - self.v_mean) / (self.v_sd ** 2) - self.k_groups + np.sum(inv_tau2 * (du ** 2), axis=1)
        G[:, 2:] = -inv_tau2 * du - inv_s2 * dy
        return lp, G


class _DenseConditionalLatentTarget:
    """Dense coupled latent field f (16D) modulated by 2 global scale/length hyperparams (K = 1)."""

    def __init__(self, n_lat: int = 16):
        self.n_lat = n_lat
        self.dimension = 2 + n_lat
        self.param_names = ["log_alpha", "log_rho"] + [f"f.{i + 1}" for i in range(n_lat)]
        self.x = np.linspace(-1.0, 1.0, n_lat)
        self.d2 = (self.x[:, None] - self.x[None, :]) ** 2
        rng = np.random.default_rng(31415)
        self.y = np.sin(2.2 * self.x) + rng.normal(scale=0.35, size=n_lat)
        self.sigma_y = 0.35

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        n = len(rows)
        lp = np.empty(n, dtype=np.float64)
        G = np.empty_like(rows) if score else None
        inv_s2 = 1.0 / (self.sigma_y ** 2)
        I_n = np.eye(self.n_lat)
        for i in range(n):
            la = float(np.clip(rows[i, 0], -6.0, 6.0))
            lr = float(np.clip(rows[i, 1], -6.0, 6.0))
            f = rows[i, 2:]
            a2 = math.exp(2.0 * la)
            r2 = math.exp(2.0 * lr)
            K = a2 * np.exp(-0.5 * self.d2 / r2) + 1e-3 * I_n
            L = np.linalg.cholesky(K)
            y_w = np.linalg.solve(L, f)
            Kinv_f = np.linalg.solve(L.T, y_w)
            logdet_K = 2.0 * float(np.sum(np.log(np.diag(L))))
            dy = f - self.y
            lp[i] = (
                -0.5 * (la ** 2 + lr ** 2)
                - 0.5 * logdet_K
                - 0.5 * float(np.dot(f, Kinv_f))
                - 0.5 * inv_s2 * float(np.dot(dy, dy))
            )
            if G is not None:
                Kinv = np.linalg.solve(L.T, np.linalg.solve(L, I_n))
                K_no_jit = K - 1e-3 * I_n
                dK_dla = 2.0 * K_no_jit
                dK_dlr = K_no_jit * (self.d2 / r2)
                G[i, 0] = -la - 0.5 * float(np.sum(Kinv * dK_dla)) + 0.5 * float(Kinv_f @ (dK_dla @ Kinv_f))
                G[i, 1] = -lr - 0.5 * float(np.sum(Kinv * dK_dlr)) + 0.5 * float(Kinv_f @ (dK_dlr @ Kinv_f))
                G[i, 2:] = -Kinv_f - inv_s2 * dy
        return (lp, G) if score else lp


class _OrthogonalMatrixTarget:
    """Matrix parameter X (5x2) with exact O(2) invariance X -> X Q, plus vector v (4) with Z2 sign invariance."""

    def __init__(self, *, break_invariance: bool = False):
        self.break_invariance = break_invariance
        self.dimension = 14
        self.param_names = [f"X.{r}.{c}" for r in range(1, 6) for c in range(1, 3)] + [
            f"v.{i}" for i in range(1, 5)
        ]
        rng = np.random.default_rng(4242)
        X_ref = rng.normal(size=(5, 2))
        self.S = X_ref @ X_ref.T

    def evaluate(self, q: np.ndarray, *, score: bool = False, strict: bool = True):
        rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
        X = rows[:, :10].reshape(len(rows), 5, 2)
        v = rows[:, 10:14]
        G_mat = np.einsum("nmd,nkd->nmk", X, X) - self.S[None, :, :]
        lp = -0.5 * np.sum(G_mat ** 2, axis=(1, 2)) - 0.5 * np.sum(X ** 2, axis=(1, 2)) - 0.5 * np.sum(v ** 2, axis=1)
        if self.break_invariance:
            lp = lp + 0.7 * X[:, 0, 0] + 0.5 * v[:, 0]
        if not score:
            return lp
        raise NotImplementedError


class TestNativeBlowupAndEbl(unittest.TestCase):
    def test_native_cpp_blowup_map_matches_python_to_machine_precision(self) -> None:
        d = 12
        base = _NonLinearBaseTarget(d)
        spec = {
            "dim": d,
            "children": [4, 5, 6, 7, 8, 9, 10, 11],
            "w0": np.linspace(0.5, 2.5, 8),
            "a0": np.linspace(-0.2, 0.3, 8),
            "parent_terms": [
                {
                    "parent": 0,
                    "parent_name": "log_sigma",
                    "child_positions": [0, 1, 2, 3, 4, 5],
                    "alpha": np.array([-2.0, -2.0, -1.8, -2.0, -1.9, -2.0]),
                    "c_prior": np.array([1.2, 0.8, 1.5, 0.9, 1.1, 1.3]),
                    "mu0": np.array([0.1, -0.2, 0.3, 0.0, -0.1, 0.2]),
                    "hm_M": np.array(
                        [
                            [0.8, 0.0],
                            [0.6, -0.2],
                            [0.5, 0.1],
                            [0.0, 0.9],
                            [0.2, 0.7],
                            [0.0, 0.5],
                        ],
                        dtype=np.float64,
                    ),
                },
                {
                    "parent": 1,
                    "parent_name": "log_tau",
                    "child_positions": [3, 4, 5, 6, 7],
                    "alpha": np.array([1.0, 1.2, 1.0, -1.5, -1.6]),
                    "c_prior": np.array([0.7, 0.9, 0.6, 1.4, 1.1]),
                    "mu0": np.array([-0.15, 0.25, 0.05, -0.3, 0.4]),
                    "hm_M": np.array(
                        [
                            [0.1, 0.4],
                            [-0.2, 0.3],
                            [0.0, -0.5],
                            [-0.3, 0.6],
                            [0.4, -0.4],
                        ],
                        dtype=np.float64,
                    ),
                },
            ],
            "hm_cols": [2, 3],
            "hm_q0": np.array([0.25, -0.35], dtype=np.float64),
            "c_cap": 4.0,
        }
        py_pb = MultiParentPulledBackTarget(base, spec)
        packed = PackedBlowupSpec(spec)
        lib = load_kernel()

        rng = np.random.default_rng(123456)
        xi = rng.normal(scale=1.5, size=(16, d))
        # Include saturated parent coordinates beyond c_cap = 4.0 to exercise soft-clamp derivatives.
        xi[0, 0] = 8.5
        xi[1, 0] = -9.2
        xi[2, 1] = 7.4

        q_py, ld_py = py_pb.forward_map(xi)
        lp_q, g_q = base.evaluate(q_py, score=True)
        lp_py, g_py = py_pb.evaluate(xi, score=True)

        q_cpp = np.empty_like(q_py)
        ld_cpp = np.empty_like(ld_py)
        g_cpp = np.empty_like(g_py)
        err = ct.create_string_buffer(2048)
        g_u_q = np.ascontiguousarray(-g_q, dtype=np.float64)
        rc = lib.weft_eval_blowup_map(
            d,
            packed.byref(),
            len(xi),
            np.ascontiguousarray(xi, dtype=np.float64),
            g_u_q.ctypes.data,
            q_cpp.ctypes.data,
            ld_cpp.ctypes.data,
            g_cpp.ctypes.data,
            err,
            len(err),
        )
        self.assertEqual(rc, 0, err.value.decode())
        self.assertLess(float(np.max(np.abs(q_cpp - q_py))), 1e-13)
        self.assertLess(float(np.max(np.abs(ld_cpp - ld_py))), 1e-13)
        self.assertLess(float(np.max(np.abs((lp_q + ld_cpp) - lp_py))), 1e-13)
        self.assertLess(float(np.max(np.abs(-g_cpp - g_py))), 1e-13)

    def test_active_sas_fast_path_matches_full_sas(self) -> None:
        rng = np.random.default_rng(999)
        d = 24
        prop = _LatentNCProposal(
            mean=rng.normal(scale=0.3, size=d),
            diag_scale=np.exp(rng.normal(scale=0.15, size=d)),
            V=np.linalg.qr(rng.normal(size=(d, 3)))[0],
            mults=np.array([1.2, 0.85, 1.35]),
            Q_full=None,
            eig_mults=None,
            sas_g=np.zeros(d, dtype=np.float64),
            sas_tau=np.zeros(d, dtype=np.float64),
            sas_mean=np.zeros(d, dtype=np.float64),
            log_det_affine=0.0,
        )
        prop.log_det_affine = float(np.sum(np.log(prop.diag_scale)) + np.sum(np.log(prop.mults)))
        z = prop.sample(777, 128)
        lp_fast = prop.logpdf(z)

        # Force non-fast evaluation by passing through _split_sas_inverse_and_logjac directly
        u = (z - prop.mean[None, :]) / prop.diag_scale[None, :]
        w = u + ((u @ prop.V) * (1.0 / prop.mults - 1.0)[None, :]) @ prop.V.T
        eps, lj = _split_sas_inverse_and_logjac(w + prop.sas_mean[None, :], prop.sas_g, prop.sas_tau)
        self.assertLess(float(np.max(np.abs(eps - w))), 1e-14)
        self.assertLess(float(np.max(np.abs(lj))), 1e-14)
        self.assertTrue(np.all(np.isfinite(lp_fast)))

        # Regression check: exactly 24 finite log-weights must safely return identity (PSIS requires >= 25).
        z_small = rng.normal(size=(40, 4))
        lw_24 = np.full(40, -np.inf, dtype=np.float64)
        lw_24[:24] = rng.normal(scale=0.5, size=24)
        prop_24 = _fit_latent_nc_proposal(z_small, lw_24, 1234)
        self.assertTrue(np.allclose(prop_24.mean, 0.0))
        self.assertTrue(np.allclose(prop_24.diag_scale, 1.0))

    def test_ebl_block_diagonal_discovery_and_accuracy(self) -> None:
        tgt = _BlockDiagonalSkewTarget(n_blocks=16)
        part = discover_ebl_structure(
            lambda X: tgt.evaluate(X, score=True),
            tgt.dimension,
            np.zeros(tgt.dimension),
            unc_names=tgt.param_names,
            seed64=123,
        )
        self.assertIsNotNone(part)
        assert part is not None
        self.assertEqual(part["kind"], "block_diagonal")
        self.assertEqual(part["g_dim"], 0)
        self.assertEqual(len(part["blocks"]), 16)
        self.assertEqual(part["b_max"], 2)

        res = fit_sr_vi(tgt, draws=2000, seed=911, warn_unreliable=False)
        mean_err = float(np.sqrt(np.mean((res.draws.mean(axis=0) - tgt.mu) ** 2)))
        sd_err = float(np.mean(np.abs(res.draws.std(axis=0, ddof=1) - 1.0)))
        self.assertLess(mean_err, 0.08)
        self.assertLess(sd_err, 0.05)

    def test_ebl_centered_block_arrowhead_exact_moments(self) -> None:
        tgt = _CenteredBlockArrowheadTarget(k_groups=24, sigma_y=0.65)
        part = discover_ebl_structure(
            lambda X: tgt.evaluate(X, score=True),
            tgt.dimension,
            np.zeros(tgt.dimension),
            unc_names=tgt.param_names,
            seed64=456,
        )
        self.assertIsNotNone(part)
        assert part is not None
        self.assertEqual(part["kind"], "block_arrowhead")
        self.assertEqual(part["g_dim"], 2)
        self.assertEqual(len(part["blocks"]), 24)

        ref_mean, ref_sd = tgt.exact_moments()
        res = fit_sr_vi(tgt, draws=3000, seed=911, warn_unreliable=False)
        rmse_z = float(np.sqrt(np.mean(((res.draws.mean(axis=0) - ref_mean) / ref_sd) ** 2)))
        sd_mae = float(np.mean(np.abs(res.draws.std(axis=0, ddof=1) - ref_sd) / ref_sd))
        self.assertLess(rmse_z, 0.10)
        self.assertLess(sd_mae, 0.05)

    def test_ebl_dense_gp_discovery_and_fit(self) -> None:
        tgt = _DenseConditionalLatentTarget(n_lat=16)
        part = discover_ebl_structure(
            lambda X: tgt.evaluate(X, score=True),
            tgt.dimension,
            np.zeros(tgt.dimension),
            unc_names=tgt.param_names,
            seed64=789,
        )
        self.assertIsNotNone(part)
        assert part is not None
        self.assertEqual(part["kind"], "dense_gp_laplace")
        self.assertEqual(part["g_dim"], 2)
        self.assertEqual(part["b_max"], 16)

        res = fit_sr_vi(tgt, draws=2000, seed=911, warn_unreliable=False)
        self.assertTrue(np.all(np.isfinite(res.draws)))
        self.assertEqual(res.draws.shape, (2000, tgt.dimension))
        self.assertLess(float(res.psis["k_hat"]), 0.70)

        # fit_vi(refine="auto") runs EBL before NUTS fallback: base k_hat > 0.5 drops below 0.5 via EBL,
        # skipping NUTS refinement cleanly.
        res_auto = fit_vi(tgt, draws=2000, refine="auto", seed=911, warn_unreliable=False)
        self.assertEqual(res_auto.diagnostics["selected_kind"], "ebl_dense_gp_laplace")
        self.assertTrue(bool((res_auto.diagnostics.get("ebl") or {}).get("accepted")))
        self.assertGreater(float(res_auto.diagnostics["ebl"]["base_k_hat"]), 0.50)
        self.assertLessEqual(float(res_auto.psis["k_hat"]), 0.50)
        self.assertFalse(bool(res_auto.diagnostics["ensemble_refinement"].get("enabled")))
        self.assertTrue(np.all(np.isfinite(res_auto.draws)))

    def test_stan_native_blowup_and_ebl_thread_determinism(self) -> None:
        funnel_so = compiled_fixture("funnel")
        r1 = fit_sr_vi(funnel_so, draws=1024, threads=1, seed=911, warn_unreliable=False)
        r4 = fit_sr_vi(funnel_so, draws=1024, threads=4, seed=911, warn_unreliable=False)
        self.assertTrue(np.array_equal(r1.draws, r4.draws))
        self.assertEqual(r1.diagnostics["selected_kind"], r4.diagnostics["selected_kind"])
        self.assertEqual(r1.diagnostics["gradient_calls"], r4.diagnostics["gradient_calls"])

    def test_verified_symmetry_orbit_positive_and_negative(self) -> None:
        rng = np.random.default_rng(2026)
        # Positive test: draws concentrated in a single mode of O(2) x Z2 target.
        tgt_sym = _OrthogonalMatrixTarget(break_invariance=False)
        adapter_sym = PythonTargetAdapter(tgt_sym, tgt_sym.dimension)
        base_draws = rng.normal(loc=1.5, scale=0.25, size=(2000, tgt_sym.dimension))
        lp_before = tgt_sym.evaluate(base_draws, score=False)

        sym_draws, sym_diag = _apply_verified_symmetry(
            base_draws,
            adapter_sym,
            False,
            unc_names=tgt_sym.param_names,
            con_names=tgt_sym.param_names,
            seed64=12345,
        )
        self.assertIsNotNone(sym_diag)
        assert sym_diag is not None
        groups = {o["block"]: o["group"] for o in sym_diag["orbits"]}
        self.assertEqual(groups.get("X"), "O(2)")
        self.assertEqual(groups.get("v"), "Z2_sign")
        # Exact density preservation on every transformed draw.
        lp_after = tgt_sym.evaluate(sym_draws, score=False)
        self.assertLess(float(np.max(np.abs(lp_after - lp_before))), 1e-11)
        # Symmetrized draws now have ~0 mean across both orbits.
        self.assertLess(float(np.max(np.abs(sym_draws.mean(axis=0)))), 0.15)

        # Negative test: broken invariance MUST leave draws completely untouched.
        tgt_asym = _OrthogonalMatrixTarget(break_invariance=True)
        adapter_asym = PythonTargetAdapter(tgt_asym, tgt_asym.dimension)
        out_asym, diag_asym = _apply_verified_symmetry(
            base_draws,
            adapter_asym,
            False,
            unc_names=tgt_asym.param_names,
            con_names=tgt_asym.param_names,
            seed64=12345,
        )
        self.assertIsNone(diag_asym)
        self.assertTrue(np.array_equal(out_asym, base_draws))

    def test_ebl_path_b_linear_s2z_and_small_cholesky_vs_nonlinear_large(self) -> None:
        tgt = _DenseConditionalLatentTarget(n_lat=12)
        # Rename blocks to mimic sum_to_zero_vector[14] (12 unc -> 14 con) + cholesky_factor_corr[2] (1 unc -> 4 con)
        unc_names = ["tau", "L_Omega.1"] + [f"z_s2z.{i + 1}" for i in range(12)]
        con_names = (
            ["tau", "L_Omega.1.1", "L_Omega.2.1", "L_Omega.1.2", "L_Omega.2.2"]
            + [f"z_s2z.{i + 1}" for i in range(14)]
        )

        # Linear sum-to-zero constrain map on z_s2z (last 12 unc -> 14 con) + nonlinear Cholesky on L_Omega.1
        def linear_s2z_constrain(q: np.ndarray) -> np.ndarray:
            q = np.asarray(q, dtype=np.float64)
            z = q[2:]
            r = np.tanh(q[1])
            s2z_con = np.concatenate([z, [-np.sum(z[:6]), -np.sum(z[6:])]])
            return np.concatenate([[np.exp(q[0]), 1.0, r, 0.0, np.sqrt(max(1.0 - r * r, 1e-12))], s2z_con])

        part_lin = discover_ebl_structure(
            lambda X: tgt.evaluate(X, score=True),
            tgt.dimension,
            np.zeros(tgt.dimension),
            unc_names=unc_names,
            constrained_names=con_names,
            constrain_fn=linear_s2z_constrain,
            seed64=789,
        )
        self.assertIsNotNone(part_lin)
        assert part_lin is not None
        self.assertEqual(part_lin["kind"], "dense_gp_laplace")
        self.assertEqual(part_lin["g_dim"], 2)
        self.assertEqual(part_lin["b_max"], 12)

        # Nonlinear simplex-like constrain map on large block MUST still be rejected.
        def nonlinear_large_constrain(q: np.ndarray) -> np.ndarray:
            q = np.asarray(q, dtype=np.float64)
            z = q[2:]
            ez = np.exp(np.clip(np.concatenate([z, [0.0, 0.0]]), -20.0, 20.0))
            simp = ez / np.sum(ez)
            return np.concatenate([[np.exp(q[0]), 1.0, np.tanh(q[1]), 0.0, 1.0], simp])

        part_nl = discover_ebl_structure(
            lambda X: tgt.evaluate(X, score=True),
            tgt.dimension,
            np.zeros(tgt.dimension),
            unc_names=unc_names,
            constrained_names=con_names,
            constrain_fn=nonlinear_large_constrain,
            seed64=789,
        )
        self.assertIsNone(part_nl)

    def test_ebl_exact_conditional_multi_seed_stability(self) -> None:
        tgt = _CenteredBlockArrowheadTarget(k_groups=12, sigma_y=0.65)
        ref_mean, ref_sd = tgt.exact_moments()
        for seed in (42, 101, 102, 103):
            res = fit_sr_vi(tgt, draws=2000, seed=seed, warn_unreliable=False)
            self.assertLess(float(res.psis["k_hat"]), 0.50, msg=f"seed={seed}")
            rmse_z = float(np.sqrt(np.mean(((res.draws.mean(axis=0) - ref_mean) / ref_sd) ** 2)))
            self.assertLess(rmse_z, 0.12, msg=f"seed={seed}")

    def test_select_density_vi_tolerance_split(self) -> None:
        from weftmc.bridge import StanTarget

        class _StubStan(StanTarget):
            def __init__(self, diff: float, fast_nonfinite: bool = False):
                self.dimension = 2
                self.sensitivity_density = False
                self.vi_sensitivity_density = False
                self.fast_eval_seconds = 0.0
                self.grad_eval_seconds = 0.0
                self._diff = diff
                self._fast_nonfinite = fast_nonfinite

            def evaluate(self, x, *, score=False, strict=True, threads=1, use_vi_density=False):
                n = len(x)
                base = np.full(n, -10.0, dtype=np.float64)
                if score:
                    return base, np.zeros_like(x)
                if self._fast_nonfinite:
                    return np.full(n, np.nan, dtype=np.float64)
                return base + self._diff

        pts = np.zeros((2, 2), dtype=np.float64)
        # 1e-7 ODE tolerance diff: strict sensitivity_density=True for NUTS, vi_sensitivity_density=False for VI.
        s_ode = _StubStan(diff=1.5e-7)
        dc_ode = s_ode.select_density(pts)
        self.assertTrue(dc_ode["sensitivity_density"])
        self.assertFalse(dc_ode["vi_sensitivity_density"])
        self.assertGreaterEqual(dc_ode["fast_eval_seconds"], 0.0)
        self.assertGreaterEqual(dc_ode["grad_eval_seconds"], 0.0)

        # Large discrepancy (1e-3) or non-finite fast eval: both strict and VI sensitivity flags MUST be True.
        s_big = _StubStan(diff=1e-3)
        dc_big = s_big.select_density(pts)
        self.assertTrue(dc_big["sensitivity_density"])
        self.assertTrue(dc_big["vi_sensitivity_density"])

        s_nan = _StubStan(diff=0.0, fast_nonfinite=True)
        dc_nan = s_nan.select_density(pts)
        self.assertTrue(dc_nan["sensitivity_density"])
        self.assertTrue(dc_nan["vi_sensitivity_density"])

    def test_diagonal_frame_nuts_refinement_warmup_and_fidelity(self) -> None:
        from unittest import mock
        import weftmc.vi as vi_mod

        captured: list[tuple[int, float, int]] = []
        orig_cfg = vi_mod.WeftViRefineConfig

        def _capture_cfg(**kw):
            captured.append((int(kw["warmup"]), float(kw["target_fidelity"]), int(kw["diagonal_frame"])))
            raise RuntimeError("stop_after_cfg")

        class _DummyPlan:
            ptr = 1

        dummy_backend = mock.MagicMock()
        dummy_lib = mock.MagicMock()
        with mock.patch.object(vi_mod, "WeftViRefineConfig", side_effect=_capture_cfg):
            for d, diag_flag, exp_wu, exp_tf in [
                (40, True, 500, 0.90),
                (16, True, 250, 0.90),
                (40, False, 150, 0.95),
                (16, False, 200, 0.95),
            ]:
                captured.clear()
                with self.assertRaisesRegex(RuntimeError, "stop_after_cfg"):
                    vi_mod._stein_chart_nuts_refine(
                        dummy_lib,
                        dummy_backend,
                        False,
                        _DummyPlan(),
                        mean0=np.zeros(d),
                        marginal_scales=np.ones(d),
                        sir_draws=np.zeros((8, d)),
                        proposal_draws=np.zeros((8, d)),
                        log_weights=np.zeros(8),
                        draws=128,
                        threads=1,
                        seed64=42,
                        diagonal_frame=diag_flag,
                    )
                self.assertEqual(captured, [(exp_wu, exp_tf, int(diag_flag))])

    def test_slow_vi_eval_adaptive_neval_cap(self) -> None:
        from unittest import mock
        import weftmc.vi as vi_mod

        class _SimpleGauss:
            dimension = 4

            def evaluate(self, q, *, score=False, strict=True):
                rows = np.atleast_2d(np.asarray(q, dtype=np.float64))
                lp = -0.5 * np.sum(rows * rows, axis=1)
                if not score:
                    return lp
                return lp, -rows

        # Simulate elapsed wall time > 15 ms per Stein gradient call via perf_counter mock.
        tick = [0.0]

        def _fake_clock() -> float:
            val = tick[0]
            tick[0] += 5.0
            return val

        with mock.patch.object(vi_mod.time, "perf_counter", side_effect=_fake_clock):
            res_slow = fit_vi(_SimpleGauss(), draws=512, refine="never", seed=42, warn_unreliable=False)
        self.assertTrue(bool(res_slow.diagnostics.get("slow_vi_eval_cap")))
        self.assertLessEqual(int(res_slow.diagnostics["psis_eval_draws"]), 2048)
        self.assertEqual(res_slow.draws.shape, (512, 4))

        # Explicit psis_draws overrides the slow-model cap.
        tick[0] = 0.0
        with mock.patch.object(vi_mod.time, "perf_counter", side_effect=_fake_clock):
            res_explicit = fit_vi(
                _SimpleGauss(), draws=512, psis_draws=4096, refine="never", seed=42, warn_unreliable=False
            )
        self.assertFalse(bool(res_explicit.diagnostics.get("slow_vi_eval_cap")))
        self.assertEqual(int(res_explicit.diagnostics["psis_eval_draws"]), 4096)


if __name__ == "__main__":
    unittest.main()
