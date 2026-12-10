"""Native-accelerated Embedded Block-Laplace Importance Sampling (EBL-IS) and Block-Diagonal VI.

Automatically discovers exact block-diagonal (g = 0), exact block-arrowhead (K >= 2 independent
conditional blocks coupled through g global variables), and dense conditional latent-field (K = 1,
small hyperparameter vector modulating a large latent block) structures via sparse Hessian probing
and randomized Hessian-vector product verification.

For Stan targets, all parallel conditional Block-Newton solves and conditional draw evaluations
execute natively in C++17 across BridgeStan worker handles with exact bit-for-bit determinism
across thread counts.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import ctypes as ct
import math
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaincinv, gammaln, logsumexp, ndtri
from scipy.stats import qmc

from .bridge import PackedEblSpec, WeftEvalCounts, load_kernel, resolve_threads
from .psis import psis_smooth_weights


def _spd_cholesky_block(
    H: np.ndarray,
    floor_rel: float = 1e-6,
    floor_abs: float = 1e-6,
) -> tuple[np.ndarray, float, bool]:
    H_s = 0.5 * (H + H.T)
    if not np.all(np.isfinite(H_s)):
        H_s = np.where(np.isfinite(H_s), H_s, 0.0)
        np.fill_diagonal(H_s, np.maximum(np.diag(H_s), 1.0))
    mx_d = max(float(np.max(np.diag(H_s))), 1.0)
    eff_fl = max(floor_abs, floor_rel * mx_d)
    try:
        L = np.linalg.cholesky(H_s)
        dmin = float(np.min(np.diag(L)))
        if np.isfinite(dmin) and dmin > math.sqrt(eff_fl):
            return L, float(np.sum(np.log(np.diag(L)))), False
    except np.linalg.LinAlgError:
        pass
    evals, evecs = np.linalg.eigh(H_s)
    mx = max(float(np.max(evals)), 1.0)
    fl = max(floor_abs, floor_rel * mx)
    evals_c = np.maximum(np.where(np.isfinite(evals), evals, fl), fl)
    H_spd = (evecs * evals_c[None, :]) @ evecs.T
    H_spd = 0.5 * (H_spd + H_spd.T)
    try:
        L = np.linalg.cholesky(H_spd)
    except np.linalg.LinAlgError:
        L = np.linalg.cholesky(H_spd + fl * np.eye(len(H_spd)))
    return L, float(np.sum(np.log(np.maximum(np.diag(L), 1e-15)))), True


def _student_t_qmc_draws(
    seed64: int,
    n: int,
    dim: int,
    df: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Thread-independent antithetic scrambled-Sobol draws from radial Student-t_df(0, I_dim)."""
    m = (n + 1) // 2
    rng = np.random.default_rng(int(seed64) & 0xFFFFFFFFFFFFFFFF)
    k_p2 = max(1, int(math.ceil(math.log2(max(m, 2)))))
    sobol = qmc.Sobol(d=dim + 1, scramble=True, rng=rng)
    u = np.clip(sobol.random_base2(k_p2)[:m], 1e-10, 1.0 - 1e-10)
    g = ndtri(u[:, :dim])
    chi2 = 2.0 * gammaincinv(0.5 * df, u[:, dim])
    sc = np.sqrt(df / np.maximum(chi2, 1e-12))
    pos = g * sc[:, None]
    z = np.empty((2 * m, dim), dtype=np.float64)
    z[0::2] = pos
    z[1::2] = -pos
    z = np.ascontiguousarray(z[:n], dtype=np.float64)
    r2 = np.sum(z * z, axis=1)
    c_t = float(
        gammaln(0.5 * (df + dim))
        - gammaln(0.5 * df)
        - 0.5 * dim * math.log(df * math.pi)
    )
    logpdf = c_t - 0.5 * (df + dim) * np.log1p(r2 / df)
    return z, logpdf


class _EblOptStop(Exception):
    """Deterministic evaluation-budget stop raised inside scipy.optimize.minimize."""


class _EblEvaluator:
    """Dispatches EBL marginal solves and conditional draw evaluations to C++ (Stan) or NumPy (Python)."""

    def __init__(
        self,
        backend: Any,
        is_stan: bool,
        dim: int,
        globals_list: list[int],
        blocks: list[list[int]],
        threads: int | str,
        kernel_lib: Any = None,
    ) -> None:
        self.backend = backend
        self.is_stan = bool(is_stan)
        self.dim = int(dim)
        self.globals_list = [int(i) for i in globals_list]
        self.g_dim = len(self.globals_list)
        self.blocks = [[int(i) for i in b] for b in blocks]
        self.b_max = max(len(b) for b in self.blocks)
        self.d_local = sum(len(b) for b in self.blocks)
        self.threads = threads
        self.kernel_lib = kernel_lib if kernel_lib is not None else (load_kernel() if is_stan else None)
        self.packed = PackedEblSpec(dim, self.globals_list, self.blocks)
        self.grad_calls: int = 0
        self.lp_calls: int = 0

    def eval_score_batch(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        self.grad_calls += len(X_c)
        if self.is_stan:
            lp, G = self.backend.evaluate(X_c, score=True, strict=False, threads=self.threads)
            return np.asarray(lp, dtype=np.float64), np.asarray(G, dtype=np.float64)
        lp, G = self.backend.target.evaluate(X_c, score=True, strict=False)
        lp_a = np.asarray(lp, dtype=np.float64)
        G_a = np.asarray(G, dtype=np.float64)
        self.backend.score_calls += len(X_c)
        self.backend.invalid_pilot += int(np.count_nonzero(~np.isfinite(lp_a)))
        return lp_a, G_a

    def eval_lp_batch(self, X: np.ndarray) -> np.ndarray:
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        self.lp_calls += len(X_c)
        if self.is_stan:
            lp = self.backend.evaluate(
                X_c, score=False, strict=False, threads=self.threads, use_vi_density=True
            )
            return np.asarray(lp, dtype=np.float64)
        lp = self.backend.target.evaluate(X_c, score=False, strict=False)
        lp_a = np.asarray(lp, dtype=np.float64)
        self.backend.lp_calls += len(X_c)
        self.backend.invalid_pilot += int(np.count_nonzero(~np.isfinite(lp_a)))
        return lp_a

    def eval_marginal_batch(
        self,
        xg_batch: np.ndarray | None,
        q_init: np.ndarray,
        *,
        per_row_init: bool = False,
        max_newton: int = 16,
        tol: float = 1e-7,
        fd_eps: float = 1e-5,
        need_q: bool = True,
        need_L: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        if xg_batch is None:
            n_g = 1 if not per_row_init else int(q_init.shape[0])
            xg_c = None
        else:
            xg_c = np.ascontiguousarray(np.atleast_2d(xg_batch), dtype=np.float64)
            n_g = int(xg_c.shape[0])
        q_init_c = np.ascontiguousarray(q_init, dtype=np.float64)

        if self.is_stan:
            eff_t, model_arr = self.backend.worker_models(self.threads, need_grad=True)
            m = self.backend.model
            out_valid = np.zeros(n_g, dtype=np.int32)
            out_floored = np.zeros(n_g, dtype=np.int32)
            out_marg = np.full(n_g, np.nan, dtype=np.float64)
            out_lp = np.full(n_g, np.nan, dtype=np.float64)
            out_ld = np.full(n_g, np.nan, dtype=np.float64)
            out_q = np.full((n_g, self.dim), np.nan, dtype=np.float64) if need_q else None
            out_L = (
                np.full((n_g, self.packed.total_L_elems), np.nan, dtype=np.float64)
                if need_L
                else None
            )
            counts = WeftEvalCounts()
            err_buf = ct.create_string_buffer(4096)
            vi_sens = int(
                bool(getattr(self.backend, "vi_sensitivity_density", self.backend.sensitivity_density))
            )
            rc = self.kernel_lib.weft_ebl_eval_marginal_batch_stan(
                eff_t,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                vi_sens,
                self.packed.byref(),
                n_g,
                xg_c.ctypes.data if (xg_c is not None and self.g_dim > 0) else None,
                q_init_c,
                int(bool(per_row_init)),
                int(max_newton),
                float(tol),
                float(fd_eps),
                out_valid.ctypes.data,
                out_floored.ctypes.data,
                out_marg.ctypes.data,
                out_lp.ctypes.data,
                out_ld.ctypes.data,
                out_q.ctypes.data if out_q is not None else None,
                out_L.ctypes.data if out_L is not None else None,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
            self.backend.record_native_counts(counts)
            self.grad_calls += int(counts.grad_calls)
            self.lp_calls += int(counts.lp_calls)
            if rc != 0:
                raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
            return out_valid.astype(bool), out_floored.astype(bool), out_marg, out_lp, out_ld, out_q, out_L

        # Pure-Python fallback for custom non-Stan targets.
        out_valid = np.zeros(n_g, dtype=bool)
        out_floored = np.zeros(n_g, dtype=bool)
        out_marg = np.full(n_g, np.nan, dtype=np.float64)
        out_lp = np.full(n_g, np.nan, dtype=np.float64)
        out_ld = np.full(n_g, np.nan, dtype=np.float64)
        out_q = np.full((n_g, self.dim), np.nan, dtype=np.float64) if need_q else None
        out_L = np.full((n_g, self.packed.total_L_elems), np.nan, dtype=np.float64) if need_L else None
        local_idx = [i for b in self.blocks for i in b]

        for m_i in range(n_g):
            q = (q_init_c[m_i] if per_row_init else q_init_c).copy()
            if self.g_dim > 0 and xg_c is not None:
                if not np.all(np.isfinite(xg_c[m_i])) or np.any(np.abs(xg_c[m_i]) > 35.0):
                    continue
                q[self.globals_list] = xg_c[m_i]
            lp_a, g_a = self.eval_score_batch(q[None, :])
            lp = float(lp_a[0])
            g = g_a[0]
            if not (np.isfinite(lp) and np.all(np.isfinite(g))):
                continue
            L_list: list[np.ndarray] = []
            ld = 0.0
            floored = False
            ok_m = True
            for it in range(max_newton):
                X_h = np.repeat(q[None, :], self.b_max, axis=0)
                for c in range(self.b_max):
                    for b in self.blocks:
                        if c < len(b):
                            X_h[c, b[c]] += fd_eps
                lp_h, G_h = self.eval_score_batch(X_h)
                if not (np.all(np.isfinite(lp_h)) and np.all(np.isfinite(G_h))):
                    ok_m = False
                    break
                dG = -(G_h - g[None, :]) / fd_eps
                L_list = []
                ld = 0.0
                floored = False
                dq = np.zeros(self.dim, dtype=np.float64)
                max_w = 0.0
                for b in self.blocks:
                    mb = len(b)
                    Hb = np.empty((mb, mb), dtype=np.float64)
                    for c in range(mb):
                        Hb[:, c] = dG[c, b]
                    Lb, ldb, flb = _spd_cholesky_block(Hb, 1e-7, 1e-7)
                    L_list.append(Lb)
                    ld += ldb
                    floored = floored or flb
                    y = np.linalg.solve(Lb, g[b])
                    max_w = max(max_w, float(np.linalg.norm(y)))
                    dq[b] = np.linalg.solve(Lb.T, y)
                if max_w < tol:
                    break
                if max_w > 15.0:
                    dq *= 15.0 / max_w
                slope = float(np.dot(g[local_idx], dq[local_idx]))
                alpha = 1.0
                acc = False
                for _ in range(14):
                    q_try = q + alpha * dq
                    lp_t, g_t = self.eval_score_batch(q_try[None, :])
                    if (
                        np.isfinite(lp_t[0])
                        and np.all(np.isfinite(g_t[0]))
                        and lp_t[0] >= lp + 1e-4 * alpha * max(slope, 0.0) - 1e-10
                    ):
                        q = q_try
                        lp = float(lp_t[0])
                        g = g_t[0]
                        acc = True
                        break
                    alpha *= 0.5
                if not acc:
                    break
                post_w = max(
                    float(np.linalg.norm(np.linalg.solve(Lb, g[b])))
                    for b, Lb in zip(self.blocks, L_list)
                )
                if post_w < tol:
                    exact_quad = it == 0 and alpha == 1.0 and post_w < 1e-6 * max(max_w, 1e-8)
                    if not exact_quad:
                        X_h = np.repeat(q[None, :], self.b_max, axis=0)
                        for c in range(self.b_max):
                            for b in self.blocks:
                                if c < len(b):
                                    X_h[c, b[c]] += fd_eps
                        lp_h, G_h = self.eval_score_batch(X_h)
                        if not (np.all(np.isfinite(lp_h)) and np.all(np.isfinite(G_h))):
                            ok_m = False
                            break
                        dG = -(G_h - g[None, :]) / fd_eps
                        L_list = []
                        ld = 0.0
                        floored = False
                        for b in self.blocks:
                            mb = len(b)
                            Hb = np.empty((mb, mb), dtype=np.float64)
                            for c in range(mb):
                                Hb[:, c] = dG[c, b]
                            Lb, ldb, flb = _spd_cholesky_block(Hb, 1e-7, 1e-7)
                            L_list.append(Lb)
                            ld += ldb
                            floored = floored or flb
                    break
            if ok_m and np.isfinite(lp - ld):
                out_valid[m_i] = True
                out_floored[m_i] = floored
                out_marg[m_i] = lp - ld
                out_lp[m_i] = lp
                out_ld[m_i] = ld
                if out_q is not None:
                    out_q[m_i] = q
                if out_L is not None:
                    for k, Lb in enumerate(L_list):
                        o0 = self.packed.L_offsets[k]
                        o1 = self.packed.L_offsets[k + 1]
                        out_L[m_i, o0:o1] = Lb.ravel()
        return out_valid, out_floored, out_marg, out_lp, out_ld, out_q, out_L

    def eval_cond_draws(
        self,
        q_modes: np.ndarray,
        L_blocks: np.ndarray,
        z_local: np.ndarray,
        *,
        need_grad: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        qm_c = np.ascontiguousarray(np.atleast_2d(q_modes), dtype=np.float64)
        L_c = np.ascontiguousarray(np.atleast_2d(L_blocks), dtype=np.float64)
        z_c = np.ascontiguousarray(z_local, dtype=np.float64)
        n_g = int(qm_c.shape[0])
        total_rows = int(z_c.shape[0])
        n_per_g = total_rows // max(n_g, 1)

        if self.is_stan:
            vi_sens_b = bool(
                getattr(self.backend, "vi_sensitivity_density", self.backend.sensitivity_density)
            )
            use_grad = bool(need_grad) or vi_sens_b
            eff_t, model_arr = self.backend.worker_models(self.threads, need_grad=use_grad)
            m = self.backend.model
            out_q = np.empty((total_rows, self.dim), dtype=np.float64)
            out_lp = np.empty(total_rows, dtype=np.float64)
            out_g = np.empty((total_rows, self.dim), dtype=np.float64) if need_grad else None
            counts = WeftEvalCounts()
            err_buf = ct.create_string_buffer(4096)
            rc = self.kernel_lib.weft_ebl_eval_cond_draws_stan(
                eff_t,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(vi_sens_b),
                self.packed.byref(),
                n_g,
                n_per_g,
                qm_c,
                L_c,
                z_c,
                int(bool(need_grad)),
                out_q,
                out_lp,
                out_g.ctypes.data if out_g is not None else None,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
            self.backend.record_native_counts(counts)
            self.grad_calls += int(counts.grad_calls)
            self.lp_calls += int(counts.lp_calls)
            if rc != 0:
                raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
            return out_q, out_lp, out_g

        # Pure-Python fallback
        out_q = np.repeat(qm_c, n_per_g, axis=0)
        for m_i in range(n_g):
            r0 = m_i * n_per_g
            r1 = r0 + n_per_g
            z_off = 0
            for k, b in enumerate(self.blocks):
                mb = len(b)
                o0 = self.packed.L_offsets[k]
                o1 = self.packed.L_offsets[k + 1]
                Lk = L_c[m_i, o0:o1].reshape(mb, mb)
                zb = z_c[r0:r1, z_off : z_off + mb]
                z_off += mb
                out_q[r0:r1, b] += np.linalg.solve(Lk.T, zb.T).T
        if need_grad:
            out_lp, out_g = self.eval_score_batch(out_q)
            return out_q, out_lp, out_g
        out_lp = self.eval_lp_batch(out_q)
        return out_q, out_lp, None


def _eval_block_arrowhead_hessian(
    eval_score_fn,
    q: np.ndarray,
    g_at_q: np.ndarray,
    blocks: list[list[int]],
    globals_list: list[int],
    eps: float = 1e-4,
):
    d = len(q)
    b_max = max(len(b) for b in blocks)
    g_dim = len(globals_list)
    n_probes = b_max + g_dim
    X = np.repeat(q[None, :], n_probes, axis=0)
    for c in range(b_max):
        for b in blocks:
            if c < len(b):
                X[c, b[c]] += eps
    for gi, idx in enumerate(globals_list):
        X[b_max + gi, idx] += eps
    _, G = eval_score_fn(X)
    if not np.all(np.isfinite(G)):
        return None
    dG = -(G - g_at_q[None, :]) / eps
    H_blocks = []
    for b in blocks:
        m = len(b)
        Hb = np.empty((m, m), dtype=np.float64)
        for c in range(m):
            Hb[:, c] = dG[c, b]
        H_blocks.append(0.5 * (Hb + Hb.T))
    H_LG = np.zeros((d, g_dim), dtype=np.float64)
    H_GG = np.zeros((g_dim, g_dim), dtype=np.float64)
    if g_dim > 0:
        for gi in range(g_dim):
            H_LG[:, gi] = dG[b_max + gi, :]
        H_GG = H_LG[globals_list, :]
        H_GG = 0.5 * (H_GG + H_GG.T)
    return H_blocks, H_LG, H_GG


def _apply_block_arrowhead(H_blocks, H_LG, H_GG, blocks, globals_list, v):
    d = len(v)
    out = np.zeros(d, dtype=np.float64)
    g_dim = len(globals_list)
    v_g = v[globals_list] if g_dim > 0 else None
    for b, Hb in zip(blocks, H_blocks):
        out[b] = Hb @ v[b]
        if g_dim > 0:
            out[b] += H_LG[b, :] @ v_g
    if g_dim > 0:
        out[globals_list] = H_GG @ v_g
        for b in blocks:
            out[globals_list] += H_LG[b, :].T @ v[b]
    return out


def discover_ebl_structure(
    eval_score_fn,
    dim: int,
    x0: np.ndarray,
    *,
    unc_names: Sequence[str] | None = None,
    constrained_names: Sequence[str] | None = None,
    constrain_fn=None,
    seed64: int = 12345,
) -> dict[str, Any] | None:
    """Discover exact block-diagonal/arrowhead (K >= 2) or dense conditional latent field (K = 1)."""
    if dim < 4 or dim > 1500:
        return None
    rng = np.random.default_rng((int(seed64) ^ 0xEB1D15C07E51) & 0xFFFFFFFFFFFFFFFF)
    q_probe = np.asarray(x0, dtype=np.float64).copy() + rng.normal(0.0, 0.25, size=dim)
    lp0, g0 = eval_score_fn(q_probe[None, :])
    if not (np.isfinite(lp0[0]) and np.all(np.isfinite(g0[0]))):
        q_probe = np.asarray(x0, dtype=np.float64).copy()
        lp0, g0 = eval_score_fn(q_probe[None, :])
        if not (np.isfinite(lp0[0]) and np.all(np.isfinite(g0[0]))):
            return None

    base_blocks: dict[str, list[int]] = {}
    if unc_names is not None and len(unc_names) == dim:
        for i, nm in enumerate(unc_names):
            base = str(nm).replace("[", ".").split(".")[0]
            base_blocks.setdefault(base, []).append(i)

    probe_set = {0, 1, min(2, dim - 1), max(0, dim - 3), max(0, dim - 2), dim - 1}
    probe_set.update(int(x) for x in np.linspace(0, dim - 1, min(14, dim), dtype=int))
    for idxs in base_blocks.values():
        probe_set.add(idxs[0])
        if len(idxs) > 1:
            probe_set.add(idxs[1])
        if len(idxs) > 2:
            probe_set.add(idxs[-1])
    probe_idx = sorted(probe_set)
    if len(probe_idx) > min(dim, 36):
        small_p = [i for idxs in base_blocks.values() if len(idxs) <= 8 for i in idxs[:2]]
        large_p = [i for idxs in base_blocks.values() if len(idxs) > 8 for i in (idxs[0], idxs[1], idxs[-1])]
        probe_idx = sorted(set(small_p + large_p + [0, 1, dim - 2, dim - 1]))[:36]

    eps = 1e-4
    X_p = np.repeat(q_probe[None, :], len(probe_idx), axis=0)
    for k, j in enumerate(probe_idx):
        X_p[k, j] += eps
    _, G_p = eval_score_fn(X_p)
    if not np.all(np.isfinite(G_p)):
        return None

    supports: dict[int, set[int]] = {}
    for k, j in enumerate(probe_idx):
        col = (G_p[k] - g0[0]) / eps
        mx = float(np.max(np.abs(col)))
        if not np.isfinite(mx) or mx <= 0.0:
            return None
        nz = set(int(i) for i in np.where(np.abs(col) > 1e-12 * max(mx, 1.0))[0])
        nz.add(j)
        supports[j] = nz

    sizes = sorted(len(supports[j]) for j in probe_idx)
    min_sz = sizes[0]
    dense_thresh = max(min(dim - 1, max(2 * min_sz + 2, int(0.45 * dim))), 3)
    sparse_js = [j for j in probe_idx if len(supports[j]) < dense_thresh]
    dense_js = [j for j in probe_idx if len(supports[j]) >= dense_thresh]

    if len(sparse_js) >= 2:
        indep_sparse: list[int] = []
        for j in sorted(sparse_js, key=lambda x: (len(supports[x]), x)):
            if all(j not in supports[prev] for prev in indep_sparse):
                indep_sparse.append(j)
        if len(indep_sparse) >= 2:
            g_counts: dict[int, int] = {}
            for j in indep_sparse:
                for idx in supports[j]:
                    g_counts[idx] = g_counts.get(idx, 0) + 1
            globals_set = {idx for idx, cnt in g_counts.items() if cnt >= 2}
            globals_set.update(dense_js)
            sample_locals = []
            for j in sparse_js:
                if j in globals_set:
                    continue
                blk = sorted(supports[j] - globals_set)
                if blk:
                    sample_locals.append((j, blk))

            if sample_locals:
                local_all = sorted(set(range(dim)) - globals_set)
                local_set = set(local_all)
                blk_sizes = [len(blk) for _, blk in sample_locals]
                b_size = max(set(blk_sizes), key=blk_sizes.count)
                rep_blks = [blk for _, blk in sample_locals if len(blk) == b_size]
                sample_b = rep_blks[0]

                blocks: list[list[int]] | None = None
                if len(local_all) % b_size == 0 and all(
                    b == list(range(b[0], b[0] + b_size)) for b in rep_blks
                ):
                    cand = [
                        local_all[k * b_size : (k + 1) * b_size]
                        for k in range(len(local_all) // b_size)
                    ]
                    b_map = {idx: set(b) for b in cand for idx in b}
                    if all(set(blk).issubset(b_map.get(j, set())) for j, blk in sample_locals):
                        blocks = cand
                if blocks is None and len(local_all) % b_size == 0:
                    offsets = [x - sample_b[0] for x in sample_b]
                    if all([x - b[0] for x in b] == offsets for b in rep_blks):
                        used: set[int] = set()
                        cand = []
                        ok_p = True
                        for idx in local_all:
                            if idx in used:
                                continue
                            grp = [idx + off for off in offsets]
                            if any(g not in local_set or g in used for g in grp):
                                ok_p = False
                                break
                            cand.append(grp)
                            used.update(grp)
                        if ok_p and len(used) == len(local_all):
                            blocks = cand

                if blocks is not None and len(blocks) >= 2:
                    globals_list = sorted(globals_set)
                    b_max = max(len(b) for b in blocks)
                    # Reject degenerate split where a single large named block was split across globals & locals.
                    bad_named_split = False
                    for b_idxs in base_blocks.values():
                        if len(b_idxs) >= 6:
                            in_g = sum(1 for i in b_idxs if i in globals_set)
                            if 1 <= in_g < len(b_idxs):
                                bad_named_split = True
                                break
                    if (
                        not bad_named_split
                        and b_max <= 40
                        and len(globals_list) <= 20
                        and b_max + len(globals_list) <= min(56, max(dim - 1, 16))
                    ):
                        hess_res = _eval_block_arrowhead_hessian(
                            eval_score_fn, q_probe, g0[0], blocks, globals_list, eps=eps
                        )
                        if hess_res is not None:
                            H_blocks, H_LG, H_GG = hess_res
                            V = rng.choice([-1.0, 1.0], size=(2, dim))
                            X_v = np.vstack(
                                [
                                    q_probe + eps * V[0],
                                    q_probe - eps * V[0],
                                    q_probe + eps * V[1],
                                    q_probe - eps * V[1],
                                ]
                            )
                            _, G_v = eval_score_fn(X_v)
                            if np.all(np.isfinite(G_v)):
                                max_rel_err = 0.0
                                for t in range(2):
                                    hv_true = -(G_v[2 * t] - G_v[2 * t + 1]) / (2.0 * eps)
                                    hv_pred = _apply_block_arrowhead(
                                        H_blocks, H_LG, H_GG, blocks, globals_list, V[t]
                                    )
                                    rel = float(
                                        np.linalg.norm(hv_true - hv_pred)
                                        / max(np.linalg.norm(hv_true), 1e-12)
                                    )
                                    max_rel_err = max(max_rel_err, rel)
                                if max_rel_err < 1e-3:
                                    return {
                                        "kind": "block_diagonal" if len(globals_list) == 0 else "block_arrowhead",
                                        "blocks": blocks,
                                        "globals": globals_list,
                                        "b_max": b_max,
                                        "g_dim": len(globals_list),
                                        "verify_rel_err": max_rel_err,
                                    }

    # Path B: Dense conditional latent field (K = 1, GP / HSGP / spatial / sum-to-zero latent block modulated by <= 10 hyperparams).
    if base_blocks:
        nonlinear_large_manifold: set[str] = set()
        if constrained_names is not None and unc_names is not None and len(unc_names) == dim:
            con_counts = Counter(str(nm).replace("[", ".").split(".")[0] for nm in constrained_names)
            c0_probe: np.ndarray | None = None
            for b, idxs in base_blocks.items():
                if len(idxs) >= 8 and b in con_counts and con_counts[b] != len(idxs):
                    is_linear_constraint = False
                    if constrain_fn is not None:
                        try:
                            if c0_probe is None:
                                c0_probe = np.asarray(constrain_fn(q_probe), dtype=np.float64)
                            v_lin = np.zeros(dim, dtype=np.float64)
                            v_lin[idxs] = rng.normal(0.0, 0.35, size=len(idxs))
                            cp = np.asarray(constrain_fn(q_probe + v_lin), dtype=np.float64)
                            cm = np.asarray(constrain_fn(q_probe - v_lin), dtype=np.float64)
                            if (
                                np.all(np.isfinite(c0_probe))
                                and np.all(np.isfinite(cp))
                                and np.all(np.isfinite(cm))
                            ):
                                scale_c = max(1.0, float(np.max(np.abs(c0_probe))))
                                lin_err = float(np.max(np.abs(cp + cm - 2.0 * c0_probe))) / scale_c
                                is_linear_constraint = lin_err < 1e-10
                        except Exception:
                            is_linear_constraint = False
                    if not is_linear_constraint:
                        nonlinear_large_manifold.add(b)
        # Small globals (<= 4 unc params) are integrated via Student-t / Split-Tail NC DMIS, so
        # constrained blocks like cholesky_factor_corr[2..3] or small simplices are valid globals.
        small_idx = sorted(
            i
            for b, idxs in base_blocks.items()
            if len(idxs) <= 4
            for i in idxs
        )
        large_idx = sorted(
            i
            for b, idxs in base_blocks.items()
            if len(idxs) >= 8 and b not in nonlinear_large_manifold
            for i in idxs
        )
        if (
            1 <= len(small_idx) <= 10
            and 8 <= len(large_idx) <= 70
            and len(small_idx) + len(large_idx) == dim
        ):
            v_r = np.zeros(dim, dtype=np.float64)
            v_r[large_idx] = rng.choice([-1.0, 1.0], size=len(large_idx))
            rows = [q_probe + eps * v_r, q_probe - eps * v_r]
            for p in small_idx:
                qp = q_probe.copy()
                qp[p] += 0.5
                rows.extend([qp + eps * v_r, qp - eps * v_r])
            _, G_c = eval_score_fn(np.stack(rows))
            if np.all(np.isfinite(G_c)):
                hv0 = -(G_c[0, large_idx] - G_c[1, large_idx]) / (2.0 * eps)
                hv0_norm = max(float(np.linalg.norm(hv0)), 1e-8)
                mod_cnt = 0
                for k in range(len(small_idx)):
                    hvp = -(G_c[2 + 2 * k, large_idx] - G_c[3 + 2 * k, large_idx]) / (2.0 * eps)
                    if float(np.linalg.norm(hvp - hv0) / hv0_norm) > 0.05:
                        mod_cnt += 1
                if mod_cnt > 0:
                    return {
                        "kind": "dense_gp_laplace",
                        "blocks": [large_idx],
                        "globals": small_idx,
                        "b_max": len(large_idx),
                        "g_dim": len(small_idx),
                        "verify_rel_err": 0.0,
                    }
    return None


def _eval_marginal_grad_batch(
    ev: _EblEvaluator,
    xg: np.ndarray,
    q_anchor: np.ndarray,
    v0: float,
    h: float = 1e-3,
    max_newton: int = 12,
    forward_only: bool = False,
) -> np.ndarray:
    """Evaluate central- or forward-diff gradient of -marg(xg) in ONE parallel batch."""
    g_dim = len(xg)
    if forward_only:
        X_pts = np.repeat(xg[None, :], g_dim, axis=0)
        for j in range(g_dim):
            X_pts[j, j] += h
        val_ok, _, marg, _, _, _, _ = ev.eval_marginal_batch(
            X_pts, q_anchor, per_row_init=False, max_newton=max_newton, tol=1e-7, need_q=False, need_L=False
        )
        return np.where(val_ok & np.isfinite(marg), -(marg - v0) / h, 0.0)

    X_pts = np.repeat(xg[None, :], 2 * g_dim, axis=0)
    for j in range(g_dim):
        X_pts[2 * j, j] += h
        X_pts[2 * j + 1, j] -= h
    val_ok, _, marg, _, _, _, _ = ev.eval_marginal_batch(
        X_pts, q_anchor, per_row_init=False, max_newton=max_newton, tol=1e-7, need_q=False, need_L=False
    )
    grad = np.zeros(g_dim, dtype=np.float64)
    for j in range(g_dim):
        ok_p = bool(val_ok[2 * j]) and np.isfinite(marg[2 * j])
        ok_m = bool(val_ok[2 * j + 1]) and np.isfinite(marg[2 * j + 1])
        if ok_p and ok_m:
            grad[j] = -(marg[2 * j] - marg[2 * j + 1]) / (2.0 * h)
        elif ok_p:
            grad[j] = -(marg[2 * j] - v0) / h
        elif ok_m:
            grad[j] = -(v0 - marg[2 * j + 1]) / h
    return grad


def _eval_marginal_grad_and_hess_batch(
    ev: _EblEvaluator,
    xg: np.ndarray,
    q_anchor: np.ndarray,
    v0: float,
    h: float = 2e-2,
    max_newton: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate O(h^2) gradient and full symmetric Hessian of -marg(xg) in ONE parallel batch (g^2 + g pts)."""
    g_dim = len(xg)
    pts: list[np.ndarray] = []
    # First 2*g points: +h e_i, -h e_i
    for i in range(g_dim):
        xp = xg.copy(); xp[i] += h
        xm = xg.copy(); xm[i] -= h
        pts.append(xp)
        pts.append(xm)
    # Next g*(g-1) points: +h e_i + h e_j, -h e_i - h e_j for i < j
    pairs: list[tuple[int, int]] = []
    for i in range(g_dim):
        for j in range(i + 1, g_dim):
            xpp = xg.copy(); xpp[i] += h; xpp[j] += h
            xmm = xg.copy(); xmm[i] -= h; xmm[j] -= h
            pts.append(xpp)
            pts.append(xmm)
            pairs.append((i, j))

    val_ok, _, marg, _, _, _, _ = ev.eval_marginal_batch(
        np.stack(pts), q_anchor, per_row_init=False, max_newton=max_newton, tol=1e-7, need_q=False, need_L=False
    )

    grad = np.zeros(g_dim, dtype=np.float64)
    H = np.eye(g_dim, dtype=np.float64)
    fp = np.full(g_dim, np.nan)
    fm = np.full(g_dim, np.nan)
    for i in range(g_dim):
        ok_p = bool(val_ok[2 * i]) and np.isfinite(marg[2 * i])
        ok_m = bool(val_ok[2 * i + 1]) and np.isfinite(marg[2 * i + 1])
        if ok_p:
            fp[i] = marg[2 * i]
        if ok_m:
            fm[i] = marg[2 * i + 1]
        if ok_p and ok_m:
            grad[i] = -(fp[i] - fm[i]) / (2.0 * h)
            # Negative Hessian of marg = Hessian of (-marg)
            H[i, i] = -(fp[i] + fm[i] - 2.0 * v0) / (h * h)
        elif ok_p:
            grad[i] = -(fp[i] - v0) / h
        elif ok_m:
            grad[i] = -(v0 - fm[i]) / h

    off = 2 * g_dim
    for idx_p, (i, j) in enumerate(pairs):
        kpp = off + 2 * idx_p
        kmm = kpp + 1
        if (
            bool(val_ok[kpp])
            and bool(val_ok[kmm])
            and np.isfinite(marg[kpp])
            and np.isfinite(marg[kmm])
            and np.isfinite(fp[i])
            and np.isfinite(fm[i])
            and np.isfinite(fp[j])
            and np.isfinite(fm[j])
        ):
            # Exact O(h^2) stencil for -d^2 marg / (dx_i dx_j)
            hij = -(
                (marg[kpp] + marg[kmm]) - (fp[i] + fm[i]) - (fp[j] + fm[j]) + 2.0 * v0
            ) / (2.0 * h * h)
            if np.isfinite(hij):
                H[i, j] = hij
                H[j, i] = hij
    return grad, H


def _polish_blocks_stein(
    blocks: list[list[int]],
    L_offsets: list[int],
    q_mode: np.ndarray,
    L_flat: np.ndarray,
    z_half: np.ndarray,
    G_pos: np.ndarray,
    G_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Per-block Stein mean and precision polish from antithetic probe pairs."""
    q_mean = q_mode.copy()
    L_pol_flat = L_flat.copy()
    logdet_total = 0.0
    fin_pair = np.all(np.isfinite(G_pos), axis=1) & np.all(np.isfinite(G_neg), axis=1)
    n_ok = int(np.count_nonzero(fin_pair))
    if n_ok < 4:
        for k, b in enumerate(blocks):
            mb = len(b)
            Lk = L_flat[L_offsets[k] : L_offsets[k + 1]].reshape(mb, mb)
            logdet_total += float(np.sum(np.log(np.maximum(np.diag(Lk), 1e-15))))
        return q_mean, L_pol_flat, logdet_total

    z_ok = z_half[fin_pair]
    gp_ok = G_pos[fin_pair]
    gn_ok = G_neg[fin_pair]
    z_off = 0
    for k, b in enumerate(blocks):
        mb = len(b)
        o0, o1 = L_offsets[k], L_offsets[k + 1]
        Lb = L_flat[o0:o1].reshape(mb, mb)
        zb = z_ok[:, z_off : z_off + mb]
        z_off += mb
        if n_ok <= mb + 1:
            logdet_total += float(np.sum(np.log(np.maximum(np.diag(Lb), 1e-15))))
            continue
        sp = np.linalg.solve(Lb, gp_ok[:, b].T).T
        sn = np.linalg.solve(Lb, gn_ok[:, b].T).T
        s_avg = 0.5 * np.mean(sp + sn, axis=0)
        Y = -0.5 * (sp - sn)
        Pw = np.linalg.lstsq(zb, Y, rcond=None)[0].T
        Pw = 0.5 * (Pw + Pw.T)
        ev_w, evec_w = np.linalg.eigh(Pw)
        ev_w = np.clip(np.where(np.isfinite(ev_w), ev_w, 1.0), 0.2, 5.0)
        Pw_spd = (evec_w * ev_w[None, :]) @ evec_w.T
        Pw_spd = 0.5 * (Pw_spd + Pw_spd.T)
        Lp_w, ld_pw, _ = _spd_cholesky_block(Pw_spd, 1e-6, 1e-6)
        delta_w = np.linalg.solve(Pw_spd, s_avg)
        dn = float(np.linalg.norm(delta_w))
        if dn > 2.5:
            delta_w *= 2.5 / dn
        q_mean[b] += np.linalg.solve(Lb.T, delta_w)
        # Updated precision P_new = Lb @ Pw_spd @ Lb.T = (Lb @ Lp_w)(Lb @ Lp_w)^T -> re-Cholesky to lower-tri!
        L_prod = Lb @ Lp_w
        P_new = L_prod @ L_prod.T
        L_new, ld_new, _ = _spd_cholesky_block(P_new, 1e-7, 1e-7)
        L_pol_flat[o0:o1] = L_new.ravel()
        logdet_total += ld_new
    return q_mean, L_pol_flat, logdet_total


def _systematic_sir_rows(
    rng: np.random.Generator,
    Q: np.ndarray,
    log_weights: np.ndarray,
    n_out: int,
) -> np.ndarray:
    m = len(Q)
    fin = np.isfinite(log_weights)
    if not np.any(fin):
        w = np.full(m, 1.0 / max(m, 1), dtype=np.float64)
    else:
        lw = np.where(fin, log_weights - float(logsumexp(log_weights[fin])), -np.inf)
        w = np.exp(lw)
        tot = float(np.sum(w))
        w = w / tot if tot > 0.0 else np.full(m, 1.0 / max(m, 1), dtype=np.float64)
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u = (float(rng.random()) + np.arange(n_out, dtype=np.float64)) / float(n_out)
    idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, m - 1)
    perm = rng.permutation(n_out)
    return np.ascontiguousarray(Q[idx[perm]], dtype=np.float64)


def _trimmed_elbo_local(lw: np.ndarray, min_finite: int = 16) -> float:
    fin = lw[np.isfinite(lw)]
    return float(np.mean(fin)) if len(fin) >= min_finite else -float("inf")


def _psis_ess_total(ps: dict, n_total: int, lw: np.ndarray) -> float:
    if bool(ps.get("valid", False)):
        return float(ps.get("ess_fraction", 0.0)) * float(n_total)
    fin = np.isfinite(lw)
    if not np.any(fin):
        return 0.0
    sh = lw[fin] - float(np.max(lw[fin]))
    return float(np.exp(2.0 * logsumexp(sh) - logsumexp(2.0 * sh)))


def fit_ebl_vi(
    backend: Any,
    is_stan: bool,
    dim: int,
    *,
    x0: np.ndarray,
    base_mean: np.ndarray | None,
    draws: int,
    n_eval: int,
    threads: int | str,
    seed64: int,
    unc_names: Sequence[str] | None = None,
    constrained_names: Sequence[str] | None = None,
    kernel_lib: Any = None,
    fit_nc_proposal_fn=None,
) -> dict[str, Any] | None:
    """Attempt native-accelerated Embedded Block-Laplace IS or Block-Diagonal VI.

    Returns a result dictionary (draws, proposal_draws, log_weights, raw_log_ratios, psis,
    diagnostics) or ``None`` if no verifiable structure exists or the solver aborts/fails.
    """
    t0 = time.perf_counter()

    def _eval_score_probe(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        if is_stan:
            lp, G = backend.evaluate(X_c, score=True, strict=False, threads=threads)
            return np.asarray(lp, dtype=np.float64), np.asarray(G, dtype=np.float64)
        lp, G = backend.target.evaluate(X_c, score=True, strict=False)
        lp_a = np.asarray(lp, dtype=np.float64)
        G_a = np.asarray(G, dtype=np.float64)
        backend.score_calls += len(X_c)
        backend.invalid_pilot += int(np.count_nonzero(~np.isfinite(lp_a)))
        return lp_a, G_a

    constrain_probe = (
        (lambda q_vec: backend.model.param_constrain(np.asarray(q_vec, dtype=np.float64), include_tp=False, include_gq=False))
        if is_stan
        else None
    )
    part = discover_ebl_structure(
        _eval_score_probe,
        dim,
        x0,
        unc_names=unc_names,
        constrained_names=constrained_names,
        constrain_fn=constrain_probe,
        seed64=seed64,
    )
    if part is None:
        return None

    blocks: list[list[int]] = part["blocks"]
    globals_list: list[int] = part["globals"]
    g_dim: int = int(part["g_dim"])
    b_max: int = int(part["b_max"])
    K = len(blocks)
    d_local = dim - g_dim

    ev = _EblEvaluator(backend, is_stan, dim, globals_list, blocks, threads, kernel_lib=kernel_lib)
    rng = np.random.default_rng((int(seed64) ^ 0xEB15A771E2026) & 0xFFFFFFFFFFFFFFFF)

    # -------------------------------------------------------------------------
    # Branch 1: Pure block-diagonal (g == 0), e.g., d_24607 (500 x 2x2 blocks)
    # -------------------------------------------------------------------------
    if g_dim == 0:
        q_start = np.asarray(base_mean if base_mean is not None else x0, dtype=np.float64).copy()
        if not np.all(np.isfinite(q_start)):
            q_start = np.asarray(x0, dtype=np.float64).copy()
        ok_v, _, _, _, _, q_m_arr, L_m_arr = ev.eval_marginal_batch(
            None, q_start, max_newton=14, tol=1e-7, need_q=True, need_L=True
        )
        if not bool(ok_v[0]) or q_m_arr is None or L_m_arr is None:
            return None
        q_mode = q_m_arr[0]
        L_mode = L_m_arr[0]

        n_pairs = 24
        z_half = rng.normal(size=(n_pairs, d_local))
        z_probe = np.empty((2 * n_pairs, d_local), dtype=np.float64)
        z_probe[0::2] = z_half
        z_probe[1::2] = -z_half
        _, _, G_pr = ev.eval_cond_draws(q_mode[None, :], L_mode[None, :], z_probe, need_grad=True)
        assert G_pr is not None
        q_mean, L_pol, ld_pol = _polish_blocks_stein(
            blocks, ev.packed.L_offsets, q_mode, L_mode, z_half, G_pr[0::2], G_pr[1::2]
        )

        n_q = max(draws, n_eval, 32)
        if n_q % 2 == 1:
            n_q += 1
        half_q = n_q // 2
        z_raw = rng.normal(size=(half_q, d_local))
        z_all = np.empty((n_q, d_local), dtype=np.float64)
        z_all[0::2] = z_raw
        z_all[1::2] = -z_raw

        Q_all, lp_all, _ = ev.eval_cond_draws(q_mean[None, :], L_pol[None, :], z_all, need_grad=False)
        log_q = -0.5 * (d_local * math.log(2.0 * math.pi) + np.sum(z_all * z_all, axis=1)) + ld_pol
        lw_joint = np.where(np.isfinite(lp_all), lp_all - log_q, -np.inf)
        sm_joint, ps_joint = psis_smooth_weights(lw_joint)
        ps_joint = dict(ps_joint)
        ps_joint["ess"] = float(_psis_ess_total(ps_joint, len(lw_joint), lw_joint))

        k_j = float(ps_joint.get("k_hat", float("inf")))
        ess_j = float(ps_joint.get("ess", 0.0))
        if bool(ps_joint.get("valid", False)) and np.isfinite(k_j) and k_j <= 0.55 and ess_j >= 180.0:
            sir_draws = _systematic_sir_rows(rng, Q_all, sm_joint, draws)
            ebl_mode = "block_diag_psis_sir"
        else:
            sir_draws = np.ascontiguousarray(Q_all[:draws], dtype=np.float64)
            ebl_mode = "block_diag_stein_qmc"

        return {
            "draws": sir_draws,
            "proposal_draws": np.ascontiguousarray(Q_all[:draws], dtype=np.float64),
            "log_weights": np.ascontiguousarray(sm_joint[:draws], dtype=np.float64),
            "raw_log_ratios": np.ascontiguousarray(lw_joint[:draws], dtype=np.float64),
            "psis": ps_joint,
            "joint_elbo": _trimmed_elbo_local(lw_joint),
            "ebl_kind": "ebl_block_diagonal",
            "diagnostics": {
                "enabled": True,
                "kind": part["kind"],
                "mode": ebl_mode,
                "num_blocks": K,
                "b_max": b_max,
                "g_dim": 0,
                "verify_rel_err": float(part["verify_rel_err"]),
                "joint_k_hat": k_j,
                "joint_ess": ess_j,
                "wall_seconds": float(time.perf_counter() - t0),
            },
        }

    # -------------------------------------------------------------------------
    # Branch 2: Embedded Block-Laplace IS (g >= 1)
    # -------------------------------------------------------------------------
    # Step 1: Safe deterministic start selection on 1-2 parallel marginal solves.
    cand_q = [np.asarray(x0, dtype=np.float64).copy()]
    cand_xg = [cand_q[0][globals_list].copy()]
    if base_mean is not None and np.all(np.isfinite(base_mean)):
        qb = np.clip(np.asarray(base_mean, dtype=np.float64), -10.0, 10.0)
        if float(np.linalg.norm(qb[globals_list] - cand_xg[0])) > 1e-3:
            cand_q.append(qb)
            cand_xg.append(qb[globals_list].copy())

    ok_s, fl_s, marg_s, _, _, qm_s, _ = ev.eval_marginal_batch(
        np.stack(cand_xg),
        np.stack(cand_q),
        per_row_init=True,
        max_newton=22,
        tol=1e-7,
        need_q=True,
        need_L=False,
    )
    if not np.any(ok_s) or qm_s is None:
        return None

    # Prefer unfloored valid starts (avoids plunged centered-funnel throats like d_15918).
    unfloored_valid = [i for i in range(len(cand_xg)) if bool(ok_s[i]) and not bool(fl_s[i]) and np.isfinite(marg_s[i])]
    valid_idxs = unfloored_valid if unfloored_valid else [i for i in range(len(cand_xg)) if bool(ok_s[i]) and np.isfinite(marg_s[i])]
    if not valid_idxs:
        return None
    best_s = max(valid_idxs, key=lambda i: float(marg_s[i]))
    xg = cand_xg[best_s].copy()
    v_cur = float(marg_s[best_s])
    q_anchor = qm_s[best_s].copy()
    has_unfloored_mode = not bool(fl_s[best_s])

    # Step 2: Parallel-gradient scipy BFGS in g-space (minimizing f(xg) = -marg(xg))
    # with strictly deterministic evaluation-count budgets (thread-count independent).
    q_anchor_box = [q_anchor.copy()]
    best_opt = [v_cur, xg.copy(), q_anchor.copy()]
    has_unfloored_box = [has_unfloored_mode]
    fast_fwd_g = (b_max >= 40)
    bfgs_evals = [0]
    max_bfgs_evals = 36 if fast_fwd_g else (42 if g_dim <= 12 else 48)
    opt_grad_budget = max(25_000, 750 * max(b_max, 1))

    def _bfgs_fg(xg_try: np.ndarray) -> tuple[float, np.ndarray]:
        if np.any(~np.isfinite(xg_try)) or np.any(np.abs(xg_try) > 25.0):
            return 1e12, np.zeros(g_dim, dtype=np.float64)
        if bfgs_evals[0] >= max_bfgs_evals or ev.grad_calls >= opt_grad_budget:
            raise _EblOptStop()
        bfgs_evals[0] += 1
        ok_t, fl_t, m_t, _, _, qm_t, _ = ev.eval_marginal_batch(
            xg_try[None, :], q_anchor_box[0], max_newton=22, tol=1e-7, need_q=True, need_L=False
        )
        if (
            not bool(ok_t[0])
            or not np.isfinite(m_t[0])
            or qm_t is None
            or (has_unfloored_box[0] and bool(fl_t[0]))
        ):
            return 1e12, np.zeros(g_dim, dtype=np.float64)
        v_t = float(m_t[0])
        q_t = qm_t[0].copy()
        if not bool(fl_t[0]):
            has_unfloored_box[0] = True
        if v_t > best_opt[0]:
            best_opt[0] = v_t
            best_opt[1] = xg_try.copy()
            best_opt[2] = q_t.copy()
        q_anchor_box[0] = q_t
        g_t = _eval_marginal_grad_batch(
            ev, xg_try, q_t, v_t, h=1e-3, max_newton=16 if fast_fwd_g else 18, forward_only=fast_fwd_g
        )
        return -v_t, g_t

    max_bfgs = 16 if fast_fwd_g else (28 if g_dim <= 12 else 30)
    res_opt = None
    try:
        res_opt = minimize(
            _bfgs_fg,
            xg,
            method="BFGS",
            jac=True,
            options={"gtol": 5e-2, "maxiter": max_bfgs},
        )
    except _EblOptStop:
        res_opt = None
    bfgs_iters = int(getattr(res_opt, "nit", bfgs_evals[0])) if res_opt is not None else bfgs_evals[0]
    B_inv = np.asarray(getattr(res_opt, "hess_inv", np.eye(g_dim)), dtype=np.float64) if res_opt is not None else np.eye(g_dim, dtype=np.float64)
    if B_inv.shape != (g_dim, g_dim) or not np.all(np.isfinite(B_inv)):
        B_inv = np.eye(g_dim, dtype=np.float64)
    xg = best_opt[1].copy()
    v_cur = float(best_opt[0])
    q_anchor = best_opt[2].copy()
    has_unfloored_mode = has_unfloored_box[0]
    g0_probe = ev.grad_calls
    g_cur = _eval_marginal_grad_batch(ev, xg, q_anchor, v_cur, h=1e-3, max_newton=18, forward_only=fast_fwd_g)
    n_g_probe = g_dim if fast_fwd_g else 2 * g_dim
    avg_grads_per_solve = float(ev.grad_calls - g0_probe) / float(max(n_g_probe, 1))
    cond_newton_smooth = avg_grads_per_solve <= 10.0 * float(b_max + 2)

    # Step 3: Exact parallel Newton polish + exact marginal Hessian in g-space
    # (for g <= 12, or g <= 20 when conditional blocks are small b_max <= 8, provided conditional Newton is smooth).
    newton_iters = 0
    cov_init: np.ndarray | None = None
    hess_grad_budget = opt_grad_budget + max(20_000, 500 * max(b_max, 1))
    if cond_newton_smooth and (g_dim <= 12 or (g_dim <= 20 and b_max <= 8)):
        max_newt_g = 1 if (b_max >= 40 or g_dim > 12) else 4
        for it_ng in range(max_newt_g):
            if it_ng > 0 and ev.grad_calls > hess_grad_budget:
                break
            h_n = 2e-2 if float(np.max(np.abs(g_cur))) < 0.5 else 1e-2
            g_n, H_n = _eval_marginal_grad_and_hess_batch(ev, xg, q_anchor, v_cur, h=h_n, max_newton=20)
            L_h, _, _ = _spd_cholesky_block(H_n, floor_rel=1e-5, floor_abs=1e-3)
            L_inv = np.linalg.solve(L_h, np.eye(g_dim, dtype=np.float64))
            cov_cand = L_inv.T @ L_inv
            cov_init = 0.5 * (cov_cand + cov_cand.T)

            step_g = np.linalg.solve(L_h.T, np.linalg.solve(L_h, -g_n))
            step_w = float(np.linalg.norm(np.linalg.solve(L_h, g_n)))
            if not np.isfinite(step_w) or step_w < 2e-2:
                break
            if float(np.max(np.abs(step_g))) > 3.5:
                step_g *= 3.5 / float(np.max(np.abs(step_g)))
            slope_n = float(np.dot(g_n, step_g))
            alpha = 1.0
            acc_n = False
            for _ in range(10):
                cand = xg + alpha * step_g
                if np.any(np.abs(cand) > 25.0):
                    alpha *= 0.5
                    continue
                ok_t, fl_t, m_t, _, _, qm_t, _ = ev.eval_marginal_batch(
                    cand[None, :], q_anchor, max_newton=22, tol=1e-7, need_q=True, need_L=False
                )
                if (
                    bool(ok_t[0])
                    and np.isfinite(m_t[0])
                    and qm_t is not None
                    and not (has_unfloored_mode and bool(fl_t[0]))
                    and (-float(m_t[0]) <= -v_cur + 1e-4 * alpha * min(slope_n, 0.0) + 1e-9)
                ):
                    xg = cand
                    v_cur = float(m_t[0])
                    q_anchor = qm_t[0].copy()
                    acc_n = True
                    newton_iters += 1
                    break
                alpha *= 0.5
            if not acc_n:
                break
            g_cur = _eval_marginal_grad_batch(ev, xg, q_anchor, v_cur, h=1e-3, max_newton=20, forward_only=fast_fwd_g)
        if (newton_iters > 0 and not fast_fwd_g and g_dim <= 12) or cov_init is None:
            _, H_f = _eval_marginal_grad_and_hess_batch(ev, xg, q_anchor, v_cur, h=2e-2, max_newton=20)
            L_h, _, _ = _spd_cholesky_block(H_f, floor_rel=1e-5, floor_abs=1e-3)
            L_inv = np.linalg.solve(L_h, np.eye(g_dim, dtype=np.float64))
            cov_init = 0.5 * (L_inv.T @ L_inv + (L_inv.T @ L_inv).T)
    else:
        # For 12 < g <= 20: measure exact diagonal curvature in ONE parallel batch (2*g pts)
        # and combine with BFGS correlation structure.
        h_c = 3e-2
        X_d = np.repeat(xg[None, :], 2 * g_dim, axis=0)
        for j in range(g_dim):
            X_d[2 * j, j] += h_c
            X_d[2 * j + 1, j] -= h_c
        ok_d, _, marg_d, _, _, _, _ = ev.eval_marginal_batch(
            X_d, q_anchor, max_newton=18, tol=1e-7, need_q=False, need_L=False
        )
        diag_curv = np.ones(g_dim, dtype=np.float64)
        for j in range(g_dim):
            if bool(ok_d[2 * j]) and bool(ok_d[2 * j + 1]) and np.isfinite(marg_d[2 * j]) and np.isfinite(marg_d[2 * j + 1]):
                cj = -(marg_d[2 * j] + marg_d[2 * j + 1] - 2.0 * v_cur) / (h_c * h_c)
                diag_curv[j] = max(cj, 0.25) if np.isfinite(cj) else 1.0
        sd_diag = 1.0 / np.sqrt(diag_curv)
        cov0 = 0.5 * (B_inv + B_inv.T)
        bfgs_sd = np.sqrt(np.maximum(np.diag(cov0), 1e-8))
        corr0 = (cov0 / bfgs_sd[:, None]) / bfgs_sd[None, :]
        corr0 = 0.5 * (corr0 + corr0.T)
        ec, vc = np.linalg.eigh(corr0)
        ec = np.clip(ec, 0.05, 20.0)
        corr_spd = (vc * ec[None, :]) @ vc.T
        cov_init = (corr_spd * sd_diag[:, None]) * sd_diag[None, :]
        cov_init = 0.5 * (cov_init + cov_init.T)

    assert cov_init is not None
    C0, ld_C0, _ = _spd_cholesky_block(cov_init, floor_rel=1e-7, floor_abs=1e-7)
    xg_mode = xg.copy()
    q_mode = q_anchor.copy()

    # Step 4: Parallel g-space adaptive importance sampling (with Student-t_4 in low g_dim for heavy tails).
    low_g_fast = (b_max <= 4 and g_dim <= 6 and dim <= 64)
    g_df_adapt = 4.0 if g_dim <= 6 else 5.0
    g_df_final = 4.0 if g_dim <= 6 else 6.0
    s_adapt = 1.35 if g_dim <= 6 else 1.25
    n_g_adapt = 96 if low_g_fast else (64 if g_dim >= 10 else (40 if b_max >= 25 else 48))

    z1, lq1_std = _student_t_qmc_draws(seed64 ^ 0x1111, n_g_adapt, g_dim, df=g_df_adapt)
    xg1 = xg_mode[None, :] + (s_adapt * z1) @ C0.T
    lq1 = lq1_std - (ld_C0 + g_dim * math.log(s_adapt))

    ok1, _, marg1, _, _, _, _ = ev.eval_marginal_batch(
        xg1, q_mode, max_newton=22, tol=1e-7, need_q=False, need_L=False
    )
    lw1 = np.where(ok1 & np.isfinite(marg1), marg1 - lq1, -np.inf)
    fin1 = np.isfinite(lw1)
    n_valid1 = int(np.count_nonzero(fin1))
    if n_valid1 < max(8, n_g_adapt // 4):
        return None
    _, ps_g1 = psis_smooth_weights(lw1)
    k_g1 = float(ps_g1.get("k_hat", float("inf")))
    ef_g1 = float(ps_g1.get("ess_fraction", 0.0))

    if n_valid1 >= max(8, g_dim + 2):
        lw_f = lw1[fin1]
        sh = lw_f - float(np.max(lw_f))
        target_neff = min(max(2.0 * g_dim + 8.0, 20.0), 0.5 * len(sh))
        tau = 1.0
        w_t = np.exp(sh - logsumexp(sh))
        neff = 1.0 / max(float(np.sum(w_t * w_t)), 1e-30)
        for _ in range(16):
            if neff >= target_neff:
                break
            tau *= 0.7
            w_t = np.exp(tau * sh - logsumexp(tau * sh))
            neff = 1.0 / max(float(np.sum(w_t * w_t)), 1e-30)
        xg_f = xg1[fin1]
        mu_g = w_t @ xg_f
        dx_g = xg_f - mu_g[None, :]
        cov_emp = (dx_g * w_t[:, None]).T @ dx_g
        # Strong shrinkage toward exact inverse-Hessian cov_init when neff is modest relative to g_dim
        # (prevents 64 noisy draws from corrupting an exact 15x15 Hessian covariance!).
        gam = neff / (neff + max(6.0, 2.5 * float(g_dim)))
        cov_g = gam * cov_emp + (1.0 - gam) * cov_init
        C_g, ld_Cg, _ = _spd_cholesky_block(cov_g, floor_rel=1e-6, floor_abs=1e-7)
    else:
        mu_g = xg_mode.copy()
        C_g = C0.copy()
        ld_Cg = ld_C0

    # Optional Round 2 Split-Tail SAS adaptation in standardized g-space ONLY when Student-t genuinely
    # struggles (k_g1 > 0.55 or ef_g1 < 0.15, e.g., curved/skewed HSGP hyperparams in mcycle_gp).
    # Avoid switching away from heavy-tailed Student-t_4 when Student-t_4 is already healthy (e.g. d_8999).
    use_nc_g = (
        fit_nc_proposal_fn is not None
        and g_dim <= 10
        and (not bool(ps_g1.get("valid", False)) or not np.isfinite(k_g1) or k_g1 > 0.55 or ef_g1 < 0.15)
    )

    if b_max >= 45:
        n_g_final = 160 if use_nc_g else 128
    elif K >= 10 and b_max >= 20:
        n_g_final = 64
    elif low_g_fast:
        n_g_final = 384 if use_nc_g else 512
    elif K == 1 and b_max <= 24 and g_dim <= 6:
        n_g_final = 256
    elif g_dim >= 10 and b_max <= 8:
        n_g_final = 256
    elif use_nc_g:
        n_g_final = 160
    else:
        n_g_final = 128

    if use_nc_g:
        u1 = np.linalg.solve(C_g, (xg1 - mu_g[None, :]).T).T
        prop_g1 = fit_nc_proposal_fn(u1, lw1, seed64 ^ 0x2222)
        n_g_r2 = 80 if b_max >= 40 else 96
        u2 = prop_g1.sample(seed64 ^ 0x3333, n_g_r2)
        xg2 = mu_g[None, :] + u2 @ C_g.T
        ok2, _, marg2, lp2, ld2, qm2, L2 = ev.eval_marginal_batch(
            xg2, q_mode, max_newton=22, tol=1e-7, need_q=True, need_L=True
        )
        if int(np.count_nonzero(ok2 & np.isfinite(marg2))) < max(8, n_g_r2 // 4):
            return None
        u_pool = np.vstack([u1, u2])
        marg_pool = np.concatenate([marg1, marg2])
        ok_pool = np.concatenate([ok1, ok2])
        xg_pool = np.vstack([xg1, xg2])
        z_in_1 = np.linalg.solve(C0, (xg_pool - xg_mode[None, :]).T).T / s_adapt
        r2_1 = np.sum(z_in_1 * z_in_1, axis=1)
        c_ta = float(
            gammaln(0.5 * (g_df_adapt + g_dim))
            - gammaln(0.5 * g_df_adapt)
            - 0.5 * g_dim * math.log(g_df_adapt * math.pi)
        )
        lq1_pool = (
            c_ta
            - 0.5 * (g_df_adapt + g_dim) * np.log1p(r2_1 / g_df_adapt)
            - (ld_C0 + g_dim * math.log(s_adapt))
        )
        lq2_pool = prop_g1.logpdf(u_pool) - ld_Cg
        a1 = float(n_g_adapt) / float(n_g_adapt + n_g_r2)
        a2 = float(n_g_r2) / float(n_g_adapt + n_g_r2)
        lq_dmis = np.logaddexp(math.log(a1) + lq1_pool, math.log(a2) + lq2_pool)
        lw_pool = np.where(ok_pool & np.isfinite(marg_pool), marg_pool - lq_dmis, -np.inf)
        prop_g_final = fit_nc_proposal_fn(u_pool, lw_pool, seed64 ^ 0x4444)

        u3 = prop_g_final.sample(seed64 ^ 0x5555, n_g_final)
        xg3 = mu_g[None, :] + u3 @ C_g.T
        ok3, _, marg3, lp3, ld3, qm3, L3 = ev.eval_marginal_batch(
            xg3, q_mode, max_newton=22, tol=1e-7, need_q=True, need_L=True
        )
        # Exact DMIS pool of Round 2 (prop_g1, n_g_r2) + Round 3 (prop_g_final, n_g_final)!
        u_23 = np.vstack([u2, u3])
        b2 = float(n_g_r2) / float(n_g_r2 + n_g_final)
        b3 = float(n_g_final) / float(n_g_r2 + n_g_final)
        log_qg = np.logaddexp(
            math.log(b2) + prop_g1.logpdf(u_23) - ld_Cg,
            math.log(b3) + prop_g_final.logpdf(u_23) - ld_Cg,
        )
        ok_f = np.concatenate([ok2, ok3])
        marg_f = np.concatenate([marg2, marg3])
        lp_f = np.concatenate([lp2, lp3])
        ld_f = np.concatenate([ld2, ld3])
        qm_f = np.vstack([qm2, qm3]) if (qm2 is not None and qm3 is not None) else None
        L_f = np.vstack([L2, L3]) if (L2 is not None and L3 is not None) else None
        n_g_total_eval = n_g_r2 + n_g_final
    else:
        s_f = 1.25 if g_dim <= 6 else 1.15
        z_g, lq_std = _student_t_qmc_draws(seed64 ^ 0x5555, n_g_final, g_dim, df=g_df_final)
        xg_pts = mu_g[None, :] + (s_f * z_g) @ C_g.T
        log_qg = lq_std - (ld_Cg + g_dim * math.log(s_f))
        ok_f, _, marg_f, lp_f, ld_f, qm_f, L_f = ev.eval_marginal_batch(
            xg_pts, q_mode, max_newton=22, tol=1e-7, need_q=True, need_L=True
        )
        n_g_total_eval = n_g_final
        xg_f_all = xg_pts

    valid_mask = ok_f & np.isfinite(marg_f) & np.isfinite(ld_f)
    n_valid_g = int(np.count_nonzero(valid_mask))
    if n_valid_g < max(25, n_g_total_eval // 4) or qm_f is None or L_f is None:
        return None

    qm_v = np.ascontiguousarray(qm_f[valid_mask], dtype=np.float64)
    L_v = np.ascontiguousarray(L_f[valid_mask], dtype=np.float64)
    ld_v = np.ascontiguousarray(ld_f[valid_mask], dtype=np.float64)
    marg_v = np.ascontiguousarray(marg_f[valid_mask], dtype=np.float64)
    lqg_v = np.ascontiguousarray(log_qg[valid_mask], dtype=np.float64)

    lap_lw = marg_v - lqg_v
    sm_lap, ps_lap = psis_smooth_weights(lap_lw)
    ps_lap = dict(ps_lap)
    ps_lap["ess"] = float(_psis_ess_total(ps_lap, n_valid_g, lap_lw))

    n_target_total = max(draws, 4096)
    R = max(4, int(math.ceil(n_target_total / float(n_valid_g))))
    if R % 2 == 1:
        R += 1
    use_def_cond = (K == 1 and d_local <= 80)
    if use_def_cond:
        R = max(R, 48)
    half_r = R // 2
    z_raw = rng.normal(size=(n_valid_g, half_r, d_local))
    tw_c, tdf_c, tsc_c = 0.15, 8.0, 1.25
    if use_def_cond:
        is_t_c = rng.random(size=(n_valid_g, half_r)) < tw_c
        if np.any(is_t_c):
            chi2_c = rng.chisquare(tdf_c, size=int(np.count_nonzero(is_t_c)))
            z_raw[is_t_c] *= (tsc_c * np.sqrt(tdf_c / np.maximum(chi2_c, 1e-12)))[:, None]
    z_cond = np.empty((n_valid_g, R, d_local), dtype=np.float64)
    z_cond[:, 0::2, :] = z_raw
    z_cond[:, 1::2, :] = -z_raw
    z_cond_flat = np.ascontiguousarray(z_cond.reshape(n_valid_g * R, d_local), dtype=np.float64)

    Q_all, lp_all, _ = ev.eval_cond_draws(qm_v, L_v, z_cond_flat, need_grad=False)
    r2_l = np.sum(z_cond_flat * z_cond_flat, axis=1)

    def _cond_base_logpdf(z_arr: np.ndarray) -> np.ndarray:
        r2_a = np.sum(z_arr * z_arr, axis=1)
        log_n = -0.5 * (d_local * math.log(2.0 * math.pi) + r2_a)
        if not use_def_cond:
            return log_n
        c_tc = float(
            gammaln(0.5 * (tdf_c + d_local))
            - gammaln(0.5 * tdf_c)
            - 0.5 * d_local * math.log(tdf_c * math.pi)
            - d_local * math.log(tsc_c)
        )
        log_t = c_tc - 0.5 * (tdf_c + d_local) * np.log1p(r2_a / (tdf_c * tsc_c * tsc_c))
        return np.logaddexp(math.log(1.0 - tw_c) + log_n, math.log(tw_c) + log_t)

    log_z_dens = _cond_base_logpdf(z_cond_flat)
    log_ql = log_z_dens + np.repeat(ld_v, R)
    log_q_all = np.repeat(lqg_v, R) + log_ql
    lw_joint = np.where(np.isfinite(lp_all), lp_all - log_q_all, -np.inf)

    def _joint_psis_from_cond(
        lw_vec: np.ndarray,
        sm_lap_vec: np.ndarray,
        ps_lap_dict: dict[str, Any],
        n_g_v: int,
        r_mult: int,
    ) -> tuple[np.ndarray, dict[str, Any], bool]:
        """Compute joint PSIS weights, guarding against R-fold tie artifacts on exact Gaussian conditionals."""
        sm_j, ps_j = psis_smooth_weights(lw_vec)
        ps_j = dict(ps_j)
        ps_j["ess"] = float(_psis_ess_total(ps_j, len(lw_vec), lw_vec))
        exact_cond = False
        if r_mult > 1 and n_g_v >= 25 and len(lw_vec) == n_g_v * r_mult:
            lw_mat = lw_vec.reshape(n_g_v, r_mult)
            fin_rows = np.all(np.isfinite(lw_mat), axis=1)
            if int(np.count_nonzero(fin_rows)) >= max(20, int(0.95 * n_g_v)):
                row_ptp = np.ptp(lw_mat[fin_rows], axis=1)
                if float(np.max(row_ptp)) < 1e-4:
                    exact_cond = True
                    sm_j = np.repeat(sm_lap_vec - math.log(float(r_mult)), r_mult)
                    ps_j["valid"] = bool(ps_lap_dict.get("valid", False))
                    ps_j["k_hat"] = float(ps_lap_dict.get("k_hat", float("inf")))
                    ps_j["ess_fraction"] = float(ps_lap_dict.get("ess_fraction", 0.0))
                    ps_j["psis_ess_fraction"] = float(ps_lap_dict.get("psis_ess_fraction", 0.0))
                    ps_j["ess"] = float(ps_lap_dict.get("ess_fraction", 0.0)) * float(len(lw_vec))
        return sm_j, ps_j, exact_cond

    sm_joint, ps_joint, exact_cond_flag = _joint_psis_from_cond(lw_joint, sm_lap, ps_lap, n_valid_g, R)

    k_joint = float(ps_joint.get("k_hat", float("inf")))
    ess_joint = float(ps_joint.get("ess", 0.0))
    k_lap = float(ps_lap.get("k_hat", float("inf")))
    ef_lap = float(ps_lap.get("ess_fraction", 0.0))

    mode_tag = "joint_IS"
    use_Q = Q_all
    use_lw_raw = lw_joint
    use_sm_lw = sm_joint
    use_psis = ps_joint
    resample_lw = sm_joint

    # If Student-t g-space joint_IS narrowly missed the k_hat gate (e.g. a single tail outlier or mild
    # skew in g-space while the Laplace marginal itself is healthy), run one exact DMIS boost round in g-space.
    if (
        not use_nc_g
        and fit_nc_proposal_fn is not None
        and g_dim <= 10
        and n_valid_g >= 32
        and ef_lap >= 0.12
        and not (bool(ps_joint.get("valid", False)) and np.isfinite(k_joint) and k_joint <= 0.65 and ess_joint >= 120.0)
    ):
        u_v0 = np.linalg.solve(C_g, (xg_f_all[valid_mask] - mu_g[None, :]).T).T
        prop_g_b = fit_nc_proposal_fn(u_v0, lap_lw, seed64 ^ 0xB005)
        n_g_b = min(256, n_g_final)
        u_b = prop_g_b.sample(seed64 ^ 0xB006, n_g_b)
        xg_b = mu_g[None, :] + u_b @ C_g.T
        ok_b, _, marg_b, lp_b, ld_b, qm_b, L_b = ev.eval_marginal_batch(
            xg_b, q_mode, max_newton=22, tol=1e-7, need_q=True, need_L=True
        )
        valid_b = ok_b & np.isfinite(marg_b) & np.isfinite(ld_b)
        n_valid_b = int(np.count_nonzero(valid_b))
        if n_valid_b >= max(16, n_g_b // 4) and qm_b is not None and L_b is not None:
            qm_bv = np.ascontiguousarray(qm_b[valid_b], dtype=np.float64)
            L_bv = np.ascontiguousarray(L_b[valid_b], dtype=np.float64)
            ld_bv = np.ascontiguousarray(ld_b[valid_b], dtype=np.float64)
            marg_bv = np.ascontiguousarray(marg_b[valid_b], dtype=np.float64)
            u_bv = u_b[valid_b]

            z_raw_b = rng.normal(size=(n_valid_b, half_r, d_local))
            if use_def_cond:
                is_t_b = rng.random(size=(n_valid_b, half_r)) < tw_c
                if np.any(is_t_b):
                    chi2_b = rng.chisquare(tdf_c, size=int(np.count_nonzero(is_t_b)))
                    z_raw_b[is_t_b] *= (tsc_c * np.sqrt(tdf_c / np.maximum(chi2_b, 1e-12)))[:, None]
            z_cond_b = np.empty((n_valid_b, R, d_local), dtype=np.float64)
            z_cond_b[:, 0::2, :] = z_raw_b
            z_cond_b[:, 1::2, :] = -z_raw_b
            z_cond_b_flat = np.ascontiguousarray(z_cond_b.reshape(n_valid_b * R, d_local), dtype=np.float64)
            Q_b, lp_b_c, _ = ev.eval_cond_draws(qm_bv, L_bv, z_cond_b_flat, need_grad=False)
            log_ql_b = _cond_base_logpdf(z_cond_b_flat) + np.repeat(ld_bv, R)

            # Exact balance-heuristic DMIS mixture density across Batch 0 (Student-t) and Batch 1 (prop_g_b).
            u_comb = np.vstack([u_v0, u_bv])
            z_comb_0 = u_comb / s_f
            r2_0 = np.sum(z_comb_0 * z_comb_0, axis=1)
            c_tf = float(
                gammaln(0.5 * (g_df_final + g_dim))
                - gammaln(0.5 * g_df_final)
                - 0.5 * g_dim * math.log(g_df_final * math.pi)
            )
            lq0_comb = (
                c_tf
                - 0.5 * (g_df_final + g_dim) * np.log1p(r2_0 / g_df_final)
                - (ld_Cg + g_dim * math.log(s_f))
            )
            lq1_comb = prop_g_b.logpdf(u_comb) - ld_Cg
            n_tot_g = float(n_g_final + n_g_b)
            lqg_comb = np.logaddexp(
                math.log(float(n_g_final) / n_tot_g) + lq0_comb,
                math.log(float(n_g_b) / n_tot_g) + lq1_comb,
            )
            marg_comb = np.concatenate([marg_v, marg_bv])
            lap_lw_c = marg_comb - lqg_comb
            sm_lap_c, ps_lap_c = psis_smooth_weights(lap_lw_c)
            ps_lap_c = dict(ps_lap_c)
            ps_lap_c["ess"] = float(_psis_ess_total(ps_lap_c, len(lap_lw_c), lap_lw_c))

            Q_comb = np.vstack([Q_all, Q_b])
            lp_comb = np.concatenate([lp_all, lp_b_c])
            log_ql_comb = np.concatenate([log_ql, log_ql_b])
            lw_comb = np.where(
                np.isfinite(lp_comb), lp_comb - (np.repeat(lqg_comb, R) + log_ql_comb), -np.inf
            )
            sm_comb, ps_comb, _ = _joint_psis_from_cond(lw_comb, sm_lap_c, ps_lap_c, len(marg_comb), R)
            k_comb = float(ps_comb.get("k_hat", float("inf")))
            ess_comb = float(ps_comb.get("ess", 0.0))

            if np.isfinite(k_comb) and (k_comb < k_joint or ess_comb > ess_joint):
                Q_all, lp_all, log_ql = Q_comb, lp_comb, log_ql_comb
                qm_v = np.vstack([qm_v, qm_bv])
                L_v = np.vstack([L_v, L_bv])
                ld_v = np.concatenate([ld_v, ld_bv])
                marg_v = marg_comb
                lqg_v = lqg_comb
                n_valid_g = len(marg_v)
                z_cond_flat = np.vstack([z_cond_flat, z_cond_b_flat])
                r2_l = np.sum(z_cond_flat * z_cond_flat, axis=1)
                lw_joint, sm_joint, ps_joint = lw_comb, sm_comb, ps_comb
                k_joint, ess_joint = k_comb, ess_comb
                lap_lw, sm_lap, ps_lap = lap_lw_c, sm_lap_c, ps_lap_c
                k_lap = float(ps_lap.get("k_hat", float("inf")))
                ef_lap = float(ps_lap.get("ess_fraction", 0.0))
                use_Q, use_lw_raw, use_sm_lw, use_psis, resample_lw = (
                    Q_all, lw_joint, sm_joint, ps_joint, sm_joint
                )
                use_nc_g = True

    # Fast zero-gradient pooled whitened conditional DMIS for dense K == 1 latent fields (e.g. heteroscedastic GPs)
    # when raw Laplace conditional has elevated joint k_hat > 0.65: corrects global conditional mean/scale shift
    # across all x_G points simultaneously with zero extra gradient or Newton calls!
    if (
        use_def_cond
        and fit_nc_proposal_fn is not None
        and not (bool(ps_joint.get("valid", False)) and np.isfinite(k_joint) and k_joint <= 0.65 and ess_joint >= 150.0)
        and bool(ps_lap.get("valid", False))
        and np.isfinite(k_lap)
        and k_lap <= 0.60
    ):
        lwc0 = np.where(np.isfinite(lp_all), lp_all - log_ql, -np.inf).reshape(n_valid_g, R)
        lw_fit0 = np.full((n_valid_g, R), -np.inf, dtype=np.float64)
        for m_i in range(n_valid_g):
            row = lwc0[m_i]
            fin_r = np.isfinite(row)
            if int(np.count_nonzero(fin_r)) >= 4:
                sh_r = row[fin_r] - float(np.max(row[fin_r]))
                tau_r = 1.0
                w_r = np.exp(sh_r - logsumexp(sh_r))
                for _ in range(12):
                    if 1.0 / max(float(np.sum(w_r * w_r)), 1e-30) >= 10.0:
                        break
                    tau_r *= 0.7
                    w_r = np.exp(tau_r * sh_r - logsumexp(tau_r * sh_r))
                full_wr = np.zeros(R, dtype=np.float64)
                full_wr[fin_r] = w_r
                lw_fit0[m_i] = sm_lap[m_i] + np.where(full_wr > 0.0, np.log(np.maximum(full_wr, 1e-300)), -np.inf)

        prop_L1 = fit_nc_proposal_fn(z_cond_flat, lw_fit0.reshape(-1), seed64 ^ 0x9001)
        # Keep fast affine+eigenbasis+Student-t in high-d conditional z-space (zero Python SAS loop overhead).
        prop_L1.sas_g[:] = 0.0
        prop_L1.sas_tau[:] = 0.0
        prop_L1.sas_mean[:] = 0.0
        R1 = 160
        z1_c = prop_L1.sample(seed64 ^ 0xA001, n_valid_g * R1)
        Q1_c, lp1_c, _ = ev.eval_cond_draws(qm_v, L_v, z1_c, need_grad=False)

        a0 = float(R) / float(R + R1)
        a1 = float(R1) / float(R + R1)
        Q_dm = np.vstack([Q_all, Q1_c])
        lp_dm = np.concatenate([lp_all, lp1_c])
        z_dm = np.vstack([z_cond_flat, z1_c])
        ld_dm = np.concatenate([np.repeat(ld_v, R), np.repeat(ld_v, R1)])
        lqg_dm = np.concatenate([np.repeat(lqg_v, R), np.repeat(lqg_v, R1)])
        lqz_dm = np.logaddexp(math.log(a0) + _cond_base_logpdf(z_dm), math.log(a1) + prop_L1.logpdf(z_dm))
        lw_dm = np.where(np.isfinite(lp_dm), lp_dm - (lqg_dm + lqz_dm + ld_dm), -np.inf)
        sm_dm, ps_dm = psis_smooth_weights(lw_dm)
        ps_dm = dict(ps_dm)
        ps_dm["ess"] = float(_psis_ess_total(ps_dm, len(lw_dm), lw_dm))
        k_dm = float(ps_dm.get("k_hat", float("inf")))
        ess_dm = float(ps_dm.get("ess", 0.0))
        # Optional 2nd fast zero-SAS conditional DMIS round (takes ~0.05s) if k_dm > 0.65
        if np.isfinite(k_dm) and 0.65 < k_dm <= 1.05:
            lwc_dm = np.where(np.isfinite(lp_dm), lp_dm - (lqz_dm + ld_dm), -np.inf)
            lw_fit1 = np.full(len(lw_dm), -np.inf, dtype=np.float64)
            # Re-normalize per m across R + R1 draws
            c0_m = lwc_dm[: n_valid_g * R].reshape(n_valid_g, R)
            c1_m = lwc_dm[n_valid_g * R :].reshape(n_valid_g, R1)
            c_all_m = np.hstack([c0_m, c1_m])
            fit_all_m = np.full_like(c_all_m, -np.inf)
            for m_i in range(n_valid_g):
                row = c_all_m[m_i]
                fin_r = np.isfinite(row)
                if int(np.count_nonzero(fin_r)) >= 4:
                    sh_r = row[fin_r] - float(np.max(row[fin_r]))
                    tau_r = 1.0
                    w_r = np.exp(sh_r - logsumexp(sh_r))
                    for _ in range(12):
                        if 1.0 / max(float(np.sum(w_r * w_r)), 1e-30) >= 16.0:
                            break
                        tau_r *= 0.7
                        w_r = np.exp(tau_r * sh_r - logsumexp(tau_r * sh_r))
                    full_wr = np.zeros(R + R1, dtype=np.float64)
                    full_wr[fin_r] = w_r
                    fit_all_m[m_i] = sm_lap[m_i] + np.where(full_wr > 0.0, np.log(np.maximum(full_wr, 1e-300)), -np.inf)
            lw_fit1[: n_valid_g * R] = fit_all_m[:, :R].reshape(-1)
            lw_fit1[n_valid_g * R :] = fit_all_m[:, R:].reshape(-1)
            prop_L2 = fit_nc_proposal_fn(z_dm, lw_fit1, seed64 ^ 0x9002)
            prop_L2.sas_g[:] = 0.0
            prop_L2.sas_tau[:] = 0.0
            prop_L2.sas_mean[:] = 0.0
            R2 = 224
            z2_c = prop_L2.sample(seed64 ^ 0xA002, n_valid_g * R2)
            Q2_c, lp2_c, _ = ev.eval_cond_draws(qm_v, L_v, z2_c, need_grad=False)
            R_tot2 = float(R + R1 + R2)
            Q_dm2 = np.vstack([Q_dm, Q2_c])
            lp_dm2 = np.concatenate([lp_dm, lp2_c])
            z_dm2 = np.vstack([z_dm, z2_c])
            ld_dm2 = np.concatenate([ld_dm, np.repeat(ld_v, R2)])
            lqg_dm2 = np.concatenate([lqg_dm, np.repeat(lqg_v, R2)])
            lqz_dm2 = logsumexp(
                np.vstack(
                    [
                        math.log(float(R) / R_tot2) + _cond_base_logpdf(z_dm2),
                        math.log(float(R1) / R_tot2) + prop_L1.logpdf(z_dm2),
                        math.log(float(R2) / R_tot2) + prop_L2.logpdf(z_dm2),
                    ]
                ),
                axis=0,
            )
            lw_dm2 = np.where(np.isfinite(lp_dm2), lp_dm2 - (lqg_dm2 + lqz_dm2 + ld_dm2), -np.inf)
            sm_dm2, ps_dm2 = psis_smooth_weights(lw_dm2)
            ps_dm2 = dict(ps_dm2)
            ps_dm2["ess"] = float(_psis_ess_total(ps_dm2, len(lw_dm2), lw_dm2))
            k_dm2 = float(ps_dm2.get("k_hat", float("inf")))
            ess_dm2 = float(ps_dm2.get("ess", 0.0))
            if np.isfinite(k_dm2) and (ess_dm2 > ess_dm or k_dm2 < k_dm):
                Q_dm, lw_dm, sm_dm, ps_dm, k_dm, ess_dm = Q_dm2, lw_dm2, sm_dm2, ps_dm2, k_dm2, ess_dm2

        if np.isfinite(k_dm) and (ess_dm > ess_joint or k_dm < k_joint):
            use_Q = Q_dm
            use_lw_raw = lw_dm
            use_sm_lw = sm_dm
            use_psis = ps_dm
            k_joint = k_dm
            ess_joint = ess_dm
            if ess_dm >= 200.0 and k_dm <= 0.90:
                resample_lw = sm_dm
                mode_tag = "cond_dmis_joint_IS"

    if mode_tag != "cond_dmis_joint_IS" and not (
        bool(ps_joint.get("valid", False)) and np.isfinite(k_joint) and k_joint <= 0.65 and ess_joint >= 120.0
    ):
        # High-K small-block non-Gaussian conditional fallback (e.g., d_15918 with 100 x 2x2 blocks):
        # polish each conditional block's mean & precision via 8 antithetic Stein pairs in parallel C++.
        if (
            K >= 10
            and b_max <= 8
            and bool(ps_lap.get("valid", False))
            and np.isfinite(k_lap)
            and k_lap <= 0.55
            and ef_lap >= 0.25
        ):
            n_sp = 8
            z_sh = rng.normal(size=(n_valid_g, n_sp, d_local))
            z_sp = np.empty((n_valid_g, 2 * n_sp, d_local), dtype=np.float64)
            z_sp[:, 0::2, :] = z_sh
            z_sp[:, 1::2, :] = -z_sh
            _, _, G_sp = ev.eval_cond_draws(
                qm_v, L_v, np.ascontiguousarray(z_sp.reshape(n_valid_g * 2 * n_sp, d_local)), need_grad=True
            )
            assert G_sp is not None
            G_sp_3d = G_sp.reshape(n_valid_g, 2 * n_sp, dim)
            qm_pol = np.empty_like(qm_v)
            L_pol = np.empty_like(L_v)
            ld_pol = np.empty_like(ld_v)
            for m_i in range(n_valid_g):
                qm_pol[m_i], L_pol[m_i], ld_pol[m_i] = _polish_blocks_stein(
                    blocks,
                    ev.packed.L_offsets,
                    qm_v[m_i],
                    L_v[m_i],
                    z_sh[m_i],
                    G_sp_3d[m_i, 0::2],
                    G_sp_3d[m_i, 1::2],
                )
            Q_pol, lp_pol, _ = ev.eval_cond_draws(qm_pol, L_pol, z_cond_flat, need_grad=False)
            log_ql_p = -0.5 * (d_local * math.log(2.0 * math.pi) + r2_l) + np.repeat(ld_pol, R)
            lw_pol = np.where(np.isfinite(lp_pol), lp_pol - (np.repeat(lqg_v, R) + log_ql_p), -np.inf)
            sm_pol, ps_pol = psis_smooth_weights(lw_pol)
            ps_pol = dict(ps_pol)
            ps_pol["ess"] = float(_psis_ess_total(ps_pol, len(lw_pol), lw_pol))
            k_pol = float(ps_pol.get("k_hat", float("inf")))
            ess_pol = float(ps_pol.get("ess", 0.0))

            use_Q = Q_pol
            use_lw_raw = lw_pol
            use_sm_lw = sm_pol
            use_psis = ps_pol
            if bool(ps_pol.get("valid", False)) and np.isfinite(k_pol) and k_pol <= 0.65 and ess_pol >= 120.0:
                resample_lw = sm_pol
                mode_tag = "cond_stein_joint_IS"
            else:
                resample_lw = np.repeat(sm_lap - math.log(R), R)
                mode_tag = "cond_stein_laplace_G"
        elif bool(ps_lap.get("valid", False)) and np.isfinite(k_lap) and k_lap <= 0.55 and ef_lap >= 0.25:
            resample_lw = np.repeat(sm_lap - math.log(R), R)
            mode_tag = "laplace_G"
        else:
            return None

    sir_draws = _systematic_sir_rows(rng, use_Q, resample_lw, draws)
    if not np.all(np.isfinite(sir_draws)):
        return None

    return {
        "draws": sir_draws,
        "proposal_draws": np.ascontiguousarray(use_Q[:draws], dtype=np.float64),
        "log_weights": np.ascontiguousarray(use_sm_lw[:draws], dtype=np.float64),
        "raw_log_ratios": np.ascontiguousarray(use_lw_raw[:draws], dtype=np.float64),
        "psis": use_psis,
        "joint_elbo": _trimmed_elbo_local(use_lw_raw),
        "laplace_g_psis": ps_lap,
        "ebl_kind": f"ebl_{part['kind']}",
        "diagnostics": {
            "enabled": True,
            "kind": part["kind"],
            "mode": mode_tag,
            "num_blocks": K,
            "b_max": b_max,
            "g_dim": g_dim,
            "verify_rel_err": float(part["verify_rel_err"]),
            "bfgs_iters": bfgs_iters,
            "newton_iters": newton_iters,
            "n_valid_g": n_valid_g,
            "n_g_final": n_g_final,
            "R_per_g": R,
            "used_nc_g": bool(use_nc_g),
            "joint_k_hat": float(use_psis.get("k_hat", float("inf"))),
            "joint_ess": float(use_psis.get("ess", 0.0)),
            "laplace_g_k_hat": k_lap,
            "laplace_g_ess_fraction": ef_lap,
            "wall_seconds": float(time.perf_counter() - t0),
        },
    }
