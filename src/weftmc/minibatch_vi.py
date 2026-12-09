"""Scalable O(d*r) standalone Variational Inference for large datasets (mini-batch & streaming).

Provides two complementary pure-VI covariance estimators without MCMC:
  1. ``method="svrg"`` (default for indexed MiniBatchTarget):
     Per-block StableAdamW + Fisher diagonal warm-start, 1-pass SVRG mode localization, two-fold
     cross-fitted O(d*r) subspace Stein probes combining burn-in ridge directions (P_w^{-1})
     with mini-batch score-residual directions (P_w), and Stein-preconditioned variance-reduced
     L-BFGS mode polish when needed. Antithetic pairs on shared mini-batches cancel both the
     SVRG full-data anchor and zero-order mini-batch score noise identically.
  2. ``method="waives"`` (default for streaming / unindexed stochastic targets; selectable anywhere):
     Implements the disjoint-window weak-form SDE instrumental variable of Ruzayqat, Bortz,
     and Dukic (arXiv:2611.23951, WAIVES) across ``C`` parallel preconditioned SGD chains
     initialized in antithetic dispersed pairs around a shared warm-start, pooling weak-form
     Messenger-Bortz bump equations (p in {4, 6, 8}) into a short-T, large-C panel IV/GMM
     system with Cragg-Donald first-stage F monitoring and automatic nlags=1 -> 2 escalation.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import time
from typing import Any

import numpy as np
from scipy.special import logsumexp

from .insights import build_posterior_insights
from .psis import psis_smooth_weights


class MiniBatchTarget:
    """Stochastic log-posterior / score target for large-N standalone Variational Inference.

    Sign convention matches ``StanTarget``: positive log-posterior density ``log pi(q)``
    and positive score ``grad_q log pi(q)``.

    Parameters
    ----------
    minibatch_fn:
        - Indexed mode (``streaming=False``): ``fn(q, batch_idx) -> (logp_est, score_est)``
          or ``fn(q, batch_idx) -> score_est``, where ``logp_est`` and ``score_est`` are
          unbiased full-scale estimates ``log p(q) + (N / |B|) sum_{i in B} log p(y_i | q)``
          and its gradient.
        - Streaming mode (``streaming=True``): ``fn(q, rng) -> (logp_est, score_est)`` or
          ``fn(q, rng) -> score_est`` (also accepts 1-argument ``fn(q)``).
    dimension:
        Number of unconstrained parameters ``d``.
    num_obs:
        Total dataset size ``N`` (required for indexed mode unless ``streaming=True``).
    batch_size:
        Mini-batch size ``|B|`` drawn per stochastic evaluation.
    full_logp_grad:
        Optional exact full-dataset callable ``fn(q) -> (logp, score)``. When omitted in
        indexed mode, exact full-pass anchors are computed automatically in 1.0 epoch by
        partitioning ``0..N-1`` into disjoint chunks and weighting by ``|B_m| / N``.
    batched_minibatch_fn:
        Optional vectorized multi-chain callable ``fn(Q, batch_indices) -> (logp_vec, score_mat)``
        or ``score_mat`` for ``Q`` of shape ``(C, d)`` and ``batch_indices`` of shape ``(C, |B|)``
        (or ``fn(Q, rng)`` in streaming mode). If omitted, ``eval_batches`` probes ``minibatch_fn``
        once on a 2D input and falls back to per-chain ``eval_batch`` calls if 1D-only.
    """

    def __init__(
        self,
        minibatch_fn: Callable[..., Any],
        *,
        dimension: int,
        num_obs: int | None = None,
        batch_size: int = 256,
        full_logp_grad: Callable[[np.ndarray], tuple[float, np.ndarray]] | None = None,
        batched_minibatch_fn: Callable[..., Any] | None = None,
        streaming: bool | None = None,
        param_names: Sequence[str] | None = None,
        groups: Mapping[str, Sequence[int]] | None = None,
    ) -> None:
        if int(dimension) < 1:
            raise ValueError("dimension must be a positive integer")
        if int(batch_size) < 1:
            raise ValueError("batch_size must be a positive integer")
        self.dimension = int(dimension)
        self.batch_size = int(batch_size)
        self.minibatch_fn = minibatch_fn
        self._batched_fn = batched_minibatch_fn
        self._full_fn = full_logp_grad
        self.param_names = list(param_names) if param_names is not None else None
        self.groups = dict(groups) if groups is not None else None

        if streaming is None:
            streaming = num_obs is None
        self.streaming = bool(streaming)
        if not self.streaming:
            if num_obs is None or int(num_obs) < 1:
                raise ValueError("num_obs must be a positive integer when streaming=False")
            self.num_obs: int | None = int(num_obs)
            self.batch_size = min(self.batch_size, self.num_obs)
        else:
            self.num_obs = int(num_obs) if num_obs is not None else None

        self.minibatch_calls = 0
        self.full_calls = 0
        self.obs_evaluated = 0
        self._has_logp: bool | None = None
        self._stream_takes_rng: bool | None = None
        self._supports_batched: bool | None = True if batched_minibatch_fn is not None else None
        self._batched_stream_takes_rng: bool | None = None

    @property
    def effective_epochs(self) -> float:
        if self.num_obs and self.num_obs > 0:
            return float(self.obs_evaluated) / float(self.num_obs)
        return float(self.minibatch_calls)

    def reset_counts(self) -> None:
        self.minibatch_calls = 0
        self.full_calls = 0
        self.obs_evaluated = 0

    def _unpack_eval(self, raw: Any) -> tuple[float | None, np.ndarray]:
        if isinstance(raw, tuple) and len(raw) == 2:
            lp_raw, g_raw = raw
            lp = float(lp_raw)
            g = np.asarray(g_raw, dtype=np.float64)
            self._has_logp = True
        else:
            lp = None
            g = np.asarray(raw, dtype=np.float64)
            if self._has_logp is None:
                self._has_logp = False
        if g.shape != (self.dimension,):
            raise ValueError(f"Expected score shape ({self.dimension},), got {g.shape}")
        return lp, g

    def eval_batch(
        self,
        q: np.ndarray,
        batch_idx: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[float | None, np.ndarray]:
        q_arr = np.asarray(q, dtype=np.float64)
        self.minibatch_calls += 1
        if self.streaming:
            if self._stream_takes_rng is None:
                try:
                    raw = self.minibatch_fn(q_arr, rng)
                    self._stream_takes_rng = True
                except TypeError:
                    raw = self.minibatch_fn(q_arr)
                    self._stream_takes_rng = False
            elif self._stream_takes_rng:
                raw = self.minibatch_fn(q_arr, rng)
            else:
                raw = self.minibatch_fn(q_arr)
            self.obs_evaluated += self.batch_size
            return self._unpack_eval(raw)

        assert self.num_obs is not None
        if batch_idx is None:
            if rng is None:
                rng = np.random.default_rng()
            batch_idx = rng.integers(0, self.num_obs, size=self.batch_size)
        self.obs_evaluated += len(batch_idx)
        raw = self.minibatch_fn(q_arr, batch_idx)
        return self._unpack_eval(raw)

    def _unpack_batched_eval(self, raw: Any, n_chains: int) -> tuple[np.ndarray | None, np.ndarray]:
        if isinstance(raw, tuple) and len(raw) == 2:
            lp_raw, g_raw = raw
            lp = np.asarray(lp_raw, dtype=np.float64).reshape(-1)
            if lp.shape != (n_chains,):
                raise ValueError(f"Expected batched logp shape ({n_chains},), got {lp.shape}")
            g = np.asarray(g_raw, dtype=np.float64)
            self._has_logp = True
        else:
            lp = None
            g = np.asarray(raw, dtype=np.float64)
            if self._has_logp is None:
                self._has_logp = False
        if g.shape != (n_chains, self.dimension):
            raise ValueError(f"Expected batched score shape ({n_chains}, {self.dimension}), got {g.shape}")
        return lp, g

    def eval_batches(
        self,
        Q: np.ndarray,
        batch_indices: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Evaluate ``C`` parameter vectors ``Q`` of shape ``(C, d)`` across ``C`` mini-batches."""
        Q_arr = np.asarray(Q, dtype=np.float64)
        if Q_arr.ndim == 1:
            Q_arr = Q_arr[None, :]
        C, d = Q_arr.shape
        if d != self.dimension:
            raise ValueError(f"Expected Q second dimension {self.dimension}, got {d}")
        if C == 1 and self._batched_fn is None and self._supports_batched is not True:
            idx0 = batch_indices[0] if batch_indices is not None else None
            lp0, g0 = self.eval_batch(Q_arr[0], batch_idx=idx0, rng=rng)
            return (np.array([lp0], dtype=np.float64) if lp0 is not None else None), g0[None, :]

        if not self.streaming:
            assert self.num_obs is not None
            if batch_indices is None:
                if rng is None:
                    rng = np.random.default_rng()
                batch_indices = rng.integers(0, self.num_obs, size=(C, self.batch_size))
            else:
                batch_indices = np.asarray(batch_indices, dtype=np.int64)

        fn_2d = self._batched_fn if self._batched_fn is not None else self.minibatch_fn
        if self._supports_batched is not False:
            try:
                if self.streaming:
                    if self._batched_stream_takes_rng is None:
                        try:
                            raw = fn_2d(Q_arr, rng)
                            self._batched_stream_takes_rng = True
                        except TypeError:
                            raw = fn_2d(Q_arr)
                            self._batched_stream_takes_rng = False
                    elif self._batched_stream_takes_rng:
                        raw = fn_2d(Q_arr, rng)
                    else:
                        raw = fn_2d(Q_arr)
                    lp_vec, g_mat = self._unpack_batched_eval(raw, C)
                    self._supports_batched = True
                    self.minibatch_calls += C
                    self.obs_evaluated += C * self.batch_size
                    return lp_vec, g_mat
                else:
                    assert batch_indices is not None
                    raw = fn_2d(Q_arr, batch_indices)
                    lp_vec, g_mat = self._unpack_batched_eval(raw, C)
                    self._supports_batched = True
                    self.minibatch_calls += C
                    self.obs_evaluated += int(batch_indices.size)
                    return lp_vec, g_mat
            except (TypeError, ValueError, IndexError):
                if self._batched_fn is not None:
                    raise
                self._supports_batched = False

        scores = np.zeros((C, self.dimension), dtype=np.float64)
        lps = np.zeros(C, dtype=np.float64)
        has_all_lp = True
        for c in range(C):
            idx_c = batch_indices[c] if (not self.streaming and batch_indices is not None) else None
            lp_c, g_c = self.eval_batch(Q_arr[c], batch_idx=idx_c, rng=rng)
            scores[c] = g_c
            if lp_c is None:
                has_all_lp = False
            elif has_all_lp:
                lps[c] = lp_c
        return (lps if has_all_lp else None), scores

    def eval_full(self, q: np.ndarray) -> tuple[float | None, np.ndarray]:
        """Evaluate exact full-dataset (logp, score) in 1.0 epoch."""
        q_arr = np.asarray(q, dtype=np.float64)
        if self._full_fn is not None:
            self.full_calls += 1
            if self.num_obs is not None:
                self.obs_evaluated += self.num_obs
            lp, g = self._full_fn(q_arr)
            self._has_logp = True
            return float(lp), np.asarray(g, dtype=np.float64)

        if self.streaming or self.num_obs is None:
            raise RuntimeError("eval_full requires num_obs (indexed mode) or full_logp_grad")

        self.full_calls += 1
        N = self.num_obs
        B = self.batch_size
        lp_acc = 0.0
        has_lp = True
        g_acc = np.zeros(self.dimension, dtype=np.float64)
        n_full_chunks = N // B
        if n_full_chunks >= 2 and self._supports_batched is not False:
            chunk_cap = 8
            for c0 in range(0, n_full_chunks, chunk_cap):
                c1 = min(c0 + chunk_cap, n_full_chunks)
                k_here = c1 - c0
                idx_mat = np.arange(c0 * B, c1 * B, dtype=np.int64).reshape(k_here, B)
                Q_rep = np.repeat(q_arr[None, :], k_here, axis=0)
                lp_vec, g_mat = self.eval_batches(Q_rep, batch_indices=idx_mat)
                w = float(B) / float(N)
                g_acc += w * np.sum(g_mat, axis=0)
                if lp_vec is None:
                    has_lp = False
                elif has_lp:
                    lp_acc += w * float(np.sum(lp_vec))
            rem_start = n_full_chunks * B
            if rem_start < N:
                idx = np.arange(rem_start, N, dtype=np.int64)
                w = float(N - rem_start) / float(N)
                lp_part, g_part = self.eval_batch(q_arr, batch_idx=idx)
                g_acc += w * g_part
                if lp_part is None:
                    has_lp = False
                elif has_lp:
                    lp_acc += w * lp_part
            return (lp_acc if has_lp else None), g_acc

        for start in range(0, N, B):
            end = min(start + B, N)
            idx = np.arange(start, end, dtype=np.int64)
            w = float(end - start) / float(N)
            lp_part, g_part = self.eval_batch(q_arr, batch_idx=idx)
            g_acc += w * g_part
            if lp_part is None:
                has_lp = False
            elif has_lp:
                lp_acc += w * lp_part
        return (lp_acc if has_lp else None), g_acc


# ---------------------------------------------------------------------------
# Messenger-Bortz WAIVES weak-form IV/GMM helpers (arXiv:2611.23951)
# ---------------------------------------------------------------------------

def _powers_bump_bank(
    L: int,
    dt: float,
    powers: tuple[int, ...] = (4, 6, 8),
) -> tuple[np.ndarray, np.ndarray]:
    """Compactly supported bump test functions w_p(u) ~ [u(1-u)]^p and time derivatives."""
    Tw = L * dt
    u = np.linspace(0.0, 1.0, L + 1)
    phis = []
    dphis = []
    for p in powers:
        raw = (u * (1.0 - u)) ** p
        c_p = 1.0 / (dt * float(np.sum(raw)))
        phi = c_p * raw
        dphi = (c_p / Tw) * p * ((u * (1.0 - u)) ** (p - 1)) * (1.0 - 2.0 * u)
        dphi[0] = 0.0
        dphi[-1] = 0.0
        phis.append(phi)
        dphis.append(dphi)
    return np.asarray(phis, dtype=np.float64), np.asarray(dphis, dtype=np.float64)


def _cragg_donald_f(Z1: np.ndarray, A1: np.ndarray) -> float:
    """Cragg-Donald first-stage F statistic (arXiv:2611.23951 Appendix B.3)."""
    K = A1.shape[0]
    m = Z1.shape[1]
    if K <= m + 2 or m == 0:
        return 0.0
    Zc = Z1 - Z1.mean(axis=0, keepdims=True)
    Ac = A1 - A1.mean(axis=0, keepdims=True)
    ZtZ = Zc.T @ Zc
    reg = 1e-12 * max(float(np.trace(ZtZ)) / m, 1e-30)
    Pi = np.linalg.solve(ZtZ + reg * np.eye(m), Zc.T @ Ac)
    A_hat = Zc @ Pi
    V = Ac - A_hat
    Sigma_vv = (V.T @ V) / float(max(1, K - m - 1))
    ev_v, evec_v = np.linalg.eigh(0.5 * (Sigma_vv + Sigma_vv.T))
    if float(np.min(ev_v)) <= 1e-18:
        return 0.0
    inv_sqrt_v = (evec_v * (1.0 / np.sqrt(ev_v))) @ evec_v.T
    M = inv_sqrt_v @ (A_hat.T @ A_hat) @ inv_sqrt_v / float(m)
    ev_m = np.linalg.eigvalsh(0.5 * (M + M.T))
    return float(max(0.0, np.min(ev_m)))


def _build_waives_drift_windows(
    U: np.ndarray,
    dt: float,
    L: int = 12,
    gap: int = 2,
    nlags: int = 1,
    stride: int = 4,
    powers: tuple[int, ...] = (4, 6, 8),
    contemporaneous_ols: bool = False,
) -> dict[str, Any]:
    """Build pooled weak-form SDE matrices (Z, A, B) across 1 or C parallel chains."""
    U_arr = np.asarray(U, dtype=np.float64)
    if U_arr.ndim == 2:
        U_arr = U_arr[None, :, :]
    C, T, d_p = U_arr.shape
    phi_bank, dphi_bank = _powers_bump_bank(L, dt, powers=powers)
    M_phi = len(powers)
    span_inst = 0 if contemporaneous_ols else nlags * (L + gap)
    total_pts = span_inst + L + 1
    starts = list(range(0, T - total_pts + 1, max(1, stride)))
    K = C * len(starts)
    if K < 3:
        return {"K": K, "F": 0.0}

    starts_arr = np.asarray(starts, dtype=np.int64)
    l_idx = np.arange(L + 1, dtype=np.int64)
    targ_idx = starts_arr[:, None] + span_inst + l_idx[None, :]
    U_targ_flat = U_arr[:, targ_idx, :].reshape(K, L + 1, d_p)

    a_u_all = dt * np.einsum("ml,kld->kmd", phi_bank, U_targ_flat)
    b_u_all = -dt * np.einsum("ml,kld->kmd", dphi_bank, U_targ_flat)

    if contemporaneous_ols:
        z_u_all = a_u_all.copy()
    else:
        z_lag_parts = []
        for lag in range(1, nlags + 1):
            inst_idx = starts_arr[:, None] + span_inst - lag * (L + gap) + l_idx[None, :]
            U_inst_flat = U_arr[:, inst_idx, :].reshape(K, L + 1, d_p)
            z_lag_parts.append(dt * np.einsum("ml,kld->kmd", phi_bank, U_inst_flat))
        z_u_all = np.concatenate(z_lag_parts, axis=2)

    ones_col = np.ones((K * M_phi, 1), dtype=np.float64)
    A_mat = np.hstack([ones_col, a_u_all.reshape(K * M_phi, d_p)])
    Z_mat = np.hstack([ones_col, z_u_all.reshape(K * M_phi, z_u_all.shape[2])])
    B_mat = b_u_all.reshape(K * M_phi, d_p)

    rep_idx = min(1, M_phi - 1)
    return {
        "K": K,
        "M_phi": M_phi,
        "A": A_mat,
        "Z": Z_mat,
        "B": B_mat,
        "F": _cragg_donald_f(z_u_all[:, rep_idx, :], a_u_all[:, rep_idx, :]),
    }


def _solve_waives_iv_or_gmm(
    Z: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    K: int,
    M_phi: int,
    ridge: float = 1e-6,
) -> np.ndarray:
    """Exact IV at nlags=1; per-window clustered two-step GMM at nlags>=2 (Eqs. 27-29)."""
    _, p_a = A.shape
    p_z = Z.shape[1]
    if p_z == p_a:
        ZtA = Z.T @ A
        reg = ridge * max(float(np.trace(np.abs(ZtA))) / max(p_a, 1), 1e-12)
        return np.linalg.solve(ZtA + reg * np.eye(p_a), Z.T @ B)

    ZtZ = Z.T @ Z
    reg_z = ridge * max(float(np.trace(ZtZ)) / max(p_z, 1), 1e-12)
    PZ_A = Z @ np.linalg.solve(ZtZ + reg_z * np.eye(p_z), Z.T @ A)
    At_PZA = A.T @ PZ_A
    reg_a = ridge * max(float(np.trace(np.abs(At_PZA))) / max(p_a, 1), 1e-12)
    theta_2sls = np.linalg.solve(At_PZA + reg_a * np.eye(p_a), PZ_A.T @ B)

    d_out = B.shape[1]
    theta_gmm = np.zeros((p_a, d_out), dtype=np.float64)
    Res = B - A @ theta_2sls
    for col in range(d_out):
        S_mom = np.zeros((p_z, p_z), dtype=np.float64)
        for k in range(K):
            sl = slice(k * M_phi, (k + 1) * M_phi)
            gk = Z[sl].T @ Res[sl, col]
            S_mom += np.outer(gk, gk)
        S_mom /= float(max(K, 1))
        tr_s = max(float(np.trace(S_mom)) / max(p_z, 1), 1e-12)
        W = np.linalg.inv(S_mom + 1e-4 * tr_s * np.eye(p_z))
        AtZ = A.T @ Z
        lhs = AtZ @ W @ AtZ.T
        rhs = AtZ @ W @ (Z.T @ B[:, col])
        reg_l = ridge * max(float(np.trace(np.abs(lhs))) / max(p_a, 1), 1e-12)
        theta_gmm[:, col] = np.linalg.solve(lhs + reg_l * np.eye(p_a), rhs)
    return theta_gmm


# ---------------------------------------------------------------------------
# Low-rank basis helpers matching C++ LowRankBasis: B = diag(D)[I + V diag(psi - 1) V^T]
# ---------------------------------------------------------------------------

def _apply_low_rank_basis(
    D_diag: np.ndarray,
    V_dirs: np.ndarray,       # shape (r, d) matching VariationalResult.basis_directions!
    psi_mults: np.ndarray,    # shape (r,)
    z: np.ndarray,            # shape (M, d) or (d,)
    *,
    transpose: bool = False,
) -> np.ndarray:
    """Apply B = diag(D)[I + V^T diag(psi - 1) V] (or B^T when transpose=True) in O(d*r)."""
    z_arr = np.asarray(z, dtype=np.float64)
    if V_dirs.size == 0:
        return z_arr * D_diag
    if transpose:
        if z_arr.ndim == 1:
            zd = D_diag * z_arr
            proj = V_dirs @ zd
            return zd + V_dirs.T @ ((psi_mults - 1.0) * proj)
        zd = z_arr * D_diag[None, :]
        proj = zd @ V_dirs.T
        return zd + (proj * (psi_mults - 1.0)) @ V_dirs
    if z_arr.ndim == 1:
        proj = V_dirs @ z_arr
        inner = z_arr + V_dirs.T @ ((psi_mults - 1.0) * proj)
        return D_diag * inner
    proj = z_arr @ V_dirs.T                         # (M, r)
    inner = z_arr + (proj * (psi_mults - 1.0)) @ V_dirs
    return inner * D_diag[None, :]


def _low_rank_scales(
    D_diag: np.ndarray,
    V_dirs: np.ndarray,       # (r, d)
    psi_mults: np.ndarray,    # (r,)
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact marginal_scales and conditional_scales in O(d*r) without d x d matrices."""
    if V_dirs.size == 0:
        s = D_diag.copy()
        return s, s.copy()
    # Sigma = diag(D) [I + V^T diag(psi^2 - 1) V] diag(D)
    v_sq = V_dirs ** 2  # (r, d)
    marg_var_mult = np.maximum(1.0 + ((psi_mults ** 2 - 1.0) @ v_sq), 1e-12)
    marginal = D_diag * np.sqrt(marg_var_mult)

    # P = Sigma^{-1} = diag(1/D) [I + V^T diag(psi^{-2} - 1) V] diag(1/D)
    prec_diag_mult = np.maximum(1.0 + ((1.0 / np.maximum(psi_mults ** 2, 1e-12) - 1.0) @ v_sq), 1e-12)
    conditional = D_diag / np.sqrt(prec_diag_mult)
    return marginal, conditional


def _factor_whitened_precision(
    B0_diag: np.ndarray,
    d_lam: np.ndarray,
    V_col: np.ndarray,        # (d, r) orthonormal columns
    P_sub: np.ndarray,        # (r, r) symmetric SPD precision in d_lam-whitened subspace
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor P_w = diag(d_lam)^{1/2} [I + V_col (P_sub - I) V_col^T] diag(d_lam)^{1/2}
    into LowRankBasis arrays (D_diag, V_dirs (r, d), psi_mults) with guaranteed SPD spectrum."""
    d = len(B0_diag)
    lam = np.clip(d_lam, 5e-4, 500.0)
    D_new = B0_diag / np.sqrt(lam)
    if V_col.size == 0 or P_sub.size == 0:
        return D_new, np.zeros((0, d), dtype=np.float64), np.zeros(0, dtype=np.float64)

    ev, evec = np.linalg.eigh(0.5 * (P_sub + P_sub.T))
    ev = np.clip(ev, 5e-3, 500.0)
    Q_p = V_col @ evec  # (d, r) orthonormal columns since V_col and evec are orthonormal
    psi_mults = 1.0 / np.sqrt(ev)
    return D_new, np.ascontiguousarray(Q_p.T, dtype=np.float64), np.ascontiguousarray(psi_mults, dtype=np.float64)


def _partition_optimizer_blocks(
    d: int,
    param_names: Sequence[str] | None,
    groups: Mapping[str, Sequence[int]] | None,
) -> list[np.ndarray]:
    """Partition 0..d-1 into tensor blocks (size >= min(8, d)) for per-block StableAdamW RMS clipping."""
    if d < 8:
        return [np.arange(d, dtype=np.int64)]

    raw_lists: list[list[int]] = []
    covered: set[int] = set()
    if groups:
        for idxs in groups.values():
            clean = [int(i) for i in idxs if 0 <= int(i) < d and int(i) not in covered]
            if clean:
                covered.update(clean)
                raw_lists.append(clean)
        rem = [j for j in range(d) if j not in covered]
        if rem:
            raw_lists.append(rem)
    elif param_names is not None and len(param_names) == d:
        by_top: dict[str, list[int]] = {}
        for j, nm in enumerate(param_names):
            top = str(nm).replace("[", ".").replace(",", ".").split(".")[0]
            by_top.setdefault(top, []).append(j)
        if len(by_top) > 1:
            raw_lists = list(by_top.values())

    if not raw_lists:
        return [np.arange(d, dtype=np.int64)]

    large_blocks: list[list[int]] = []
    small_pool: list[int] = []
    for blk in raw_lists:
        if len(blk) >= 8:
            large_blocks.append(blk)
        else:
            small_pool.extend(blk)

    if small_pool:
        if len(small_pool) >= 8 or not large_blocks:
            large_blocks.append(small_pool)
        else:
            smallest_idx = min(range(len(large_blocks)), key=lambda i: len(large_blocks[i]))
            large_blocks[smallest_idx] = large_blocks[smallest_idx] + small_pool

    return [np.asarray(blk, dtype=np.int64) for blk in large_blocks]


def _eval_antithetic_pairs(
    target: MiniBatchTarget,
    center: np.ndarray,
    offsets: np.ndarray,
    rng: np.random.Generator,
    b_indices: np.ndarray | None = None,
    chunk_pairs: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate (center + off_k, center - off_k) on shared mini-batches while preserving RNG draw order."""
    M, d = offsets.shape
    sp_out = np.zeros((M, d), dtype=np.float64)
    sn_out = np.zeros((M, d), dtype=np.float64)
    if M == 0:
        return sp_out, sn_out

    if not target.streaming and target.num_obs is not None:
        N = target.num_obs
        B = target.batch_size
        if b_indices is None:
            idx_all = np.vstack([rng.integers(0, N, size=B) for _ in range(M)])
        else:
            idx_all = b_indices

        if target._batched_fn is not None:
            for k0 in range(0, M, chunk_pairs):
                k1 = min(k0 + chunk_pairs, M)
                m_here = k1 - k0
                Q_chunk = np.empty((2 * m_here, d), dtype=np.float64)
                Q_chunk[0::2] = center[None, :] + offsets[k0:k1]
                Q_chunk[1::2] = center[None, :] - offsets[k0:k1]
                idx_chunk = np.repeat(idx_all[k0:k1], 2, axis=0)
                _, s_chunk = target.eval_batches(Q_chunk, batch_indices=idx_chunk)
                sp_out[k0:k1] = s_chunk[0::2]
                sn_out[k0:k1] = s_chunk[1::2]
            return sp_out, sn_out

        for k in range(M):
            off = offsets[k]
            _, sp_out[k] = target.eval_batch(center + off, batch_idx=idx_all[k], rng=rng)
            _, sn_out[k] = target.eval_batch(center - off, batch_idx=idx_all[k], rng=rng)
        return sp_out, sn_out

    for k in range(M):
        off = offsets[k]
        _, sp_out[k] = target.eval_batch(center + off, rng=rng)
        _, sn_out[k] = target.eval_batch(center - off, rng=rng)
    return sp_out, sn_out


def _calibrate_b0_rayleigh(
    target: MiniBatchTarget,
    center: np.ndarray,
    B0_diag: np.ndarray,
    n_cal_pairs: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Calibrate global scalar factor on B0_diag via directional finite-difference curvature."""
    if n_cal_pairs <= 0:
        return B0_diag
    d = target.dimension
    h_step = 1.5 if target.streaming else 0.25
    rv_list: list[np.ndarray] = []
    idx_list: list[np.ndarray] = []
    for _ in range(n_cal_pairs):
        rv_list.append(rng.choice([-1.0, 1.0], size=d))
        if not target.streaming and target.num_obs is not None:
            idx_list.append(rng.integers(0, target.num_obs, size=target.batch_size))
    rv_mat = np.vstack(rv_list)
    b_indices = np.vstack(idx_list) if idx_list else None
    offsets = h_step * rv_mat * B0_diag[None, :]
    sp_mat, sn_mat = _eval_antithetic_pairs(target, center, offsets, rng, b_indices=b_indices)
    rayleighs = []
    for k in range(n_cal_pairs):
        dg_neg = -(sp_mat[k] - sn_mat[k]) / (2.0 * h_step)
        ray = float(np.dot(rv_mat[k], B0_diag * dg_neg)) / float(d)
        if math.isfinite(ray) and ray > 1e-4:
            rayleighs.append(ray)
    if rayleighs:
        c_scale = float(np.clip(np.median(rayleighs), 1e-3, 1e3))
        return np.clip(B0_diag / math.sqrt(c_scale), 1e-6, 10.0)
    return B0_diag


def _stable_adamw_warmstart_and_scale(
    target: MiniBatchTarget,
    x0: np.ndarray,
    n_steps: int,
    rng: np.random.Generator,
    *,
    optimizer: str = "stable_adamw",
    lr: float | None = None,
    weight_decay: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """O(d) StableAdamW (Wortsman et al., NeurIPS 2023) warm-start + Fisher scale + Rayleigh calibration."""
    d = target.dimension
    q = x0.copy()
    m = np.zeros(d, dtype=np.float64)
    v = np.zeros(d, dtype=np.float64)
    use_rms_clip = optimizer in ("stable_adamw", "slbfgs_adamw")
    use_wd = optimizer in ("stable_adamw", "adamw", "slbfgs_adamw") and weight_decay > 0.0
    b1 = 0.9
    b2 = 0.995
    eps = 1e-8
    base_lr = float(lr) if lr is not None else (0.085 if use_rms_clip else 0.08)

    opt_blocks = _partition_optimizer_blocks(d, target.param_names, target.groups) if use_rms_clip else []

    n_cal_pairs = min(6, max(2, n_steps // 10))
    n_updates = max(8, n_steps - 2 * n_cal_pairs)
    wd_end = max(2, (3 * n_updates) // 4)
    tail_states: list[np.ndarray] = []

    perm = np.arange(0, dtype=np.int64)
    ptr = 0
    m_hat = np.zeros(d, dtype=np.float64)
    v_hat = np.ones(d, dtype=np.float64)

    for t in range(1, n_updates + 1):
        idx = None
        if not target.streaming and target.num_obs is not None:
            if ptr + target.batch_size > len(perm):
                perm = rng.permutation(target.num_obs)
                ptr = 0
            idx = perm[ptr : ptr + target.batch_size]
            ptr += target.batch_size
        _, score = target.eval_batch(q, batch_idx=idx, rng=rng)

        g_neg = -score
        if not np.all(np.isfinite(g_neg)):
            g_neg = np.where(np.isfinite(g_neg), g_neg, 0.0)

        m = b1 * m + (1.0 - b1) * g_neg
        v = b2 * v + (1.0 - b2) * (g_neg * g_neg)
        m_hat = m / (1.0 - b1 ** t)
        v_hat = v / (1.0 - b2 ** t)

        prog = float(t - 1) / float(max(1, n_updates - 1))
        lr_t = base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        if use_wd and t <= wd_end:
            wd_prog = float(t - 1) / float(max(1, wd_end - 1))
            wd_t = float(weight_decay) * 0.5 * (1.0 + math.cos(math.pi * wd_prog))
        else:
            wd_t = 0.0

        denom = np.sqrt(v_hat) + eps
        if use_rms_clip:
            u_ratio_sq = (g_neg * g_neg) / np.maximum(v_hat, eps * eps)
            for blk in opt_blocks:
                rms_b = math.sqrt(float(np.mean(u_ratio_sq[blk])))
                lr_eff = lr_t / max(1.0, rms_b)
                if wd_t > 0.0:
                    q[blk] = (1.0 - lr_eff * wd_t) * q[blk] - lr_eff * (m_hat[blk] / denom[blk])
                else:
                    q[blk] = q[blk] - lr_eff * (m_hat[blk] / denom[blk])
        else:
            if wd_t > 0.0:
                q = (1.0 - lr_t * wd_t) * q - lr_t * (m_hat / denom)
            else:
                q = q - lr_t * (m_hat / denom)

        if t > (3 * n_updates) // 4:
            tail_states.append(q.copy())

    m0 = np.mean(tail_states, axis=0) if tail_states else q.copy()
    v_var = np.maximum(v_hat - 0.85 * (m_hat * m_hat), 0.10 * v_hat)
    ratio_bn = (float(target.batch_size) / float(target.num_obs)) if (target.num_obs and target.num_obs > 0) else 0.02
    scaled_v = ratio_bn * v_var
    pos_v = scaled_v[scaled_v > 0.0]
    med_v = float(np.median(pos_v)) if len(pos_v) > 0 else 1.0
    prec_floor = max(0.10, min(1.0, 0.02 * med_v))
    h_diag_raw = np.maximum(scaled_v, prec_floor)
    B0_diag = np.clip(1.0 / np.sqrt(np.clip(h_diag_raw, 1e-3, 1e12)), 1e-6, 5.0)
    B0_diag = _calibrate_b0_rayleigh(target, m0, B0_diag, n_cal_pairs, rng)

    tail_mat = np.asarray(tail_states, dtype=np.float64) if len(tail_states) >= 2 else np.zeros((0, d))
    return m0, B0_diag, tail_mat


# Backwards-compatible alias for internal/benchmark callers
_adam_warmstart_and_scale = _stable_adamw_warmstart_and_scale


def _eval_subsample_chunks(
    target: MiniBatchTarget,
    q: np.ndarray,
    idx_chunks: np.ndarray,
) -> tuple[float | None, np.ndarray]:
    """Evaluate average (logp, score) over K_sub fixed B-sized chunks in parallel when supported."""
    k_sub = idx_chunks.shape[0]
    if k_sub == 1:
        return target.eval_batch(q, batch_idx=idx_chunks[0])
    if target._supports_batched is not False:
        lp_vec, g_mat = target.eval_batches(np.repeat(q[None, :], k_sub, axis=0), batch_indices=idx_chunks)
        lp_mean = float(np.mean(lp_vec)) if lp_vec is not None else None
        return lp_mean, np.mean(g_mat, axis=0)
    lp_sum = 0.0
    has_lp = True
    g_sum = np.zeros(target.dimension, dtype=np.float64)
    for c in range(k_sub):
        lp_c, g_c = target.eval_batch(q, batch_idx=idx_chunks[c])
        g_sum += g_c
        if lp_c is None:
            has_lp = False
        elif has_lp:
            lp_sum += lp_c
    return (lp_sum / float(k_sub) if has_lp else None), g_sum / float(k_sub)


def _stein_dane_mode_polish(
    target: MiniBatchTarget,
    q_init: np.ndarray,
    lp_init: float | None,
    s_init: np.ndarray,
    D_diag: np.ndarray,
    V_dirs: np.ndarray,
    psi_mults: np.ndarray,
    rng: np.random.Generator,
    max_outer: int = 2,
    inner_iters: int = 12,
) -> tuple[np.ndarray, float | None, np.ndarray]:
    """Variance-reduced L-BFGS mode polish preconditioned by the fitted Stein covariance B B^T."""
    assert not target.streaming and target.num_obs is not None
    d = len(q_init)
    N = target.num_obs
    B = target.batch_size
    n_total_chunks = max(1, N // B)
    k_sub = min(8, n_total_chunks, max(1, n_total_chunks // 4))

    q_curr = q_init.copy()
    lp_curr = lp_init
    s_curr = s_init.copy()
    gn_curr = float(np.linalg.norm(_apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_curr, transpose=True)))

    for _ in range(max_outer):
        if not math.isfinite(gn_curr) or gn_curr <= 0.20 * math.sqrt(d):
            break
        perm_obs = rng.permutation(N)
        idx_chunks = np.vstack([perm_obs[c * B : (c + 1) * B] for c in range(k_sub)])
        lp_sub0, s_sub0 = _eval_subsample_chunks(target, q_curr, idx_chunks)
        drift_corr = s_sub0 - s_curr
        prox_gamma = 0.015

        def obj_grad_z(z: np.ndarray) -> tuple[float | None, np.ndarray]:
            dq = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, z, transpose=False)
            lp_sub, s_sub = _eval_subsample_chunks(target, q_curr + dq, idx_chunks)
            g_phys = -s_sub + drift_corr
            g_z = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, g_phys, transpose=True) + prox_gamma * z
            if lp_sub is None or lp_sub0 is None or not math.isfinite(lp_sub):
                return None, g_z
            f_z = -(lp_sub - lp_sub0) + float(np.dot(drift_corr, dq)) + 0.5 * prox_gamma * float(np.dot(z, z))
            return f_z, g_z

        z = np.zeros(d, dtype=np.float64)
        f_val: float | None = 0.0 if lp_sub0 is not None else None
        g = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, -s_curr, transpose=True)
        s_hist: list[np.ndarray] = []
        y_hist: list[np.ndarray] = []
        rho_hist: list[float] = []

        for _ in range(inner_iters):
            gnorm = float(np.linalg.norm(g))
            if not math.isfinite(gnorm) or gnorm < 0.03 * math.sqrt(d):
                break
            q_dir = g.copy()
            alphas = [0.0] * len(s_hist)
            for i in range(len(s_hist) - 1, -1, -1):
                a_i = rho_hist[i] * float(np.dot(s_hist[i], q_dir))
                alphas[i] = a_i
                q_dir = q_dir - a_i * y_hist[i]
            if s_hist:
                sy = float(np.dot(s_hist[-1], y_hist[-1]))
                yy = float(np.dot(y_hist[-1], y_hist[-1]))
                r_dir = float(np.clip(sy / max(yy, 1e-18), 1e-2, 1e2)) * q_dir
            else:
                r_dir = q_dir / max(1.0, gnorm / (2.0 * math.sqrt(d)))
            for i in range(len(s_hist)):
                b_i = rho_hist[i] * float(np.dot(y_hist[i], r_dir))
                r_dir = r_dir + s_hist[i] * (alphas[i] - b_i)

            p_dir = -r_dir
            if float(np.dot(p_dir, g)) >= 0.0:
                p_dir = -g / max(1.0, gnorm / (2.0 * math.sqrt(d)))
            p_norm = float(np.linalg.norm(p_dir))
            if p_norm > 20.0 * math.sqrt(d):
                p_dir = p_dir * ((20.0 * math.sqrt(d)) / p_norm)

            dg0 = float(np.dot(p_dir, g))
            step = 1.0
            accepted = False
            z_next = z
            f_next = f_val
            g_next = g
            for bt in range(3):
                z_try = z + step * p_dir
                f_try, g_try = obj_grad_z(z_try)
                dg_try = float(np.dot(p_dir, g_try)) if np.all(np.isfinite(g_try)) else float("inf")
                if f_val is not None and f_try is not None and math.isfinite(f_try):
                    if f_try <= f_val + 1e-4 * step * dg0:
                        z_next, f_next, g_next = z_try, f_try, g_try
                        accepted = True
                        break
                elif np.all(np.isfinite(g_try)) and dg_try <= -1.5 * dg0:
                    z_next, f_next, g_next = z_try, f_try, g_try
                    accepted = True
                    break
                if bt == 0 and math.isfinite(dg_try) and (dg_try - dg0) > 1e-12:
                    step = float(np.clip(-dg0 / (dg_try - dg0), 0.10, 0.50))
                else:
                    step *= 0.35
            if not accepted:
                break
            s_vec = z_next - z
            y_vec = g_next - g
            sy_val = float(np.dot(s_vec, y_vec))
            if sy_val > 1e-12 * float(np.dot(s_vec, s_vec)):
                if len(s_hist) >= 10:
                    s_hist.pop(0); y_hist.pop(0); rho_hist.pop(0)
                s_hist.append(s_vec); y_hist.append(y_vec); rho_hist.append(1.0 / sy_val)
            z, f_val, g = z_next, f_next, g_next

        if float(np.linalg.norm(z)) <= 1e-12:
            break
        q_cand = q_curr + _apply_low_rank_basis(D_diag, V_dirs, psi_mults, z, transpose=False)
        lp_cand, s_cand = target.eval_full(q_cand)
        gn_cand = float(np.linalg.norm(_apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_cand, transpose=True)))
        improved = False
        if lp_curr is not None and lp_cand is not None and math.isfinite(lp_cand):
            improved = lp_cand > lp_curr
        elif math.isfinite(gn_cand):
            improved = gn_cand < gn_curr
        if improved:
            prev_gn = gn_curr
            q_curr, lp_curr, s_curr, gn_curr = q_cand, lp_cand, s_cand, gn_cand
            if gn_curr > 0.70 * prev_gn:
                break
        else:
            break

    return q_curr, lp_curr, s_curr


def _fit_svrg_stein_core(
    target: MiniBatchTarget,
    x0: np.ndarray,
    epochs: float,
    rank: int,
    rng: np.random.Generator,
    *,
    optimizer: str = "stable_adamw",
    weight_decay: float = 0.01,
) -> dict[str, Any]:
    """StableAdamW warm-start + full-epoch SVRG mode localization + Cross-Fitted Stein-VI."""
    assert not target.streaming and target.num_obs is not None
    d = target.dimension
    N = target.num_obs
    B = target.batch_size
    steps_per_ep = max(1.0, float(N) / float(B))

    eff_epochs = max(epochs, 8.0)
    n_svrg_outer = 2 if eff_epochs >= 28.0 else 1
    svrg_cost_ep = 3.0 * n_svrg_outer + 1.0
    adam_ep = max(3.5, min(0.28 * eff_epochs, eff_epochs - svrg_cost_ep - 3.0))
    m_anc, B0_diag, tail_q = _stable_adamw_warmstart_and_scale(
        target,
        x0,
        int(round(adam_ep * steps_per_ep)),
        rng,
        optimizer=optimizer,
        weight_decay=weight_decay,
    )

    ridge_traj: list[np.ndarray] = []
    svrg_steps = max(1, N // B)
    for outer_i in range(n_svrg_outer):
        _, s_full_i = target.eval_full(m_anc)
        perm = rng.permutation(N)
        idx_all = perm[: svrg_steps * B].reshape(svrg_steps, B)
        s_m_all = np.zeros((svrg_steps, d), dtype=np.float64)
        if target._batched_fn is not None and svrg_steps >= 2:
            chunk_cap = 8
            for c0 in range(0, svrg_steps, chunk_cap):
                c1 = min(c0 + chunk_cap, svrg_steps)
                k_here = c1 - c0
                _, g_mat = target.eval_batches(np.repeat(m_anc[None, :], k_here, axis=0), batch_indices=idx_all[c0:c1])
                s_m_all[c0:c1] = g_mat
        else:
            for c0 in range(svrg_steps):
                _, s_m_all[c0] = target.eval_batch(m_anc, batch_idx=idx_all[c0], rng=rng)

        q_in = m_anc.copy()
        eta_in = 0.018 if outer_i == 0 else 0.012
        tail_in: list[np.ndarray] = []
        for step_i in range(svrg_steps):
            _, s_q = target.eval_batch(q_in, batch_idx=idx_all[step_i], rng=rng)
            s_svrg_w = B0_diag * (s_q - s_m_all[step_i] + s_full_i)
            sn = float(np.linalg.norm(s_svrg_w))
            if not math.isfinite(sn):
                s_svrg_w = np.zeros(d, dtype=np.float64)
            elif sn > 8.0 * math.sqrt(d):
                s_svrg_w = s_svrg_w * ((8.0 * math.sqrt(d)) / sn)
            q_in = q_in + eta_in * B0_diag * s_svrg_w
            if step_i >= svrg_steps // 3:
                ridge_traj.append((q_in - m_anc) / B0_diag)
            if step_i >= (2 * svrg_steps) // 3:
                tail_in.append(q_in.copy())
        m_anc = np.mean(tail_in, axis=0) if tail_in else q_in

    lp_anc, s_full = target.eval_full(m_anc)

    rem_ep = max(2.0, eff_epochs - target.effective_epochs)
    n_pairs = max(20, int(round(0.5 * rem_ep * steps_per_ep)))
    n_fold1 = max(12, (3 * n_pairs) // 5)
    n_fold2 = max(8, n_pairs - n_fold1)

    U1 = rng.standard_normal((n_fold1, d))
    sp1, sn1 = _eval_antithetic_pairs(target, m_anc, U1 * B0_diag[None, :], rng)
    Y1 = -0.5 * (sp1 - sn1) * B0_diag[None, :]

    prior_w = 4.0
    den1 = np.sum(U1 * U1, axis=0) + prior_w
    d_lam = np.clip((np.sum(U1 * Y1, axis=0) + prior_w) / den1, 0.08, 12.0)
    sqrt_lam = np.sqrt(d_lam)
    inv_sqrt_lam = 1.0 / sqrt_lam

    r_cap = min(rank, d, max(2, n_fold2 - 2))
    cand_cols: list[np.ndarray] = []

    traj_blocks = []
    if len(tail_q) >= 4:
        tc = (tail_q - tail_q.mean(axis=0, keepdims=True)) / B0_diag[None, :]
        traj_blocks.append(tc * sqrt_lam[None, :])
    if len(ridge_traj) >= 4:
        rc = np.asarray(ridge_traj, dtype=np.float64)
        rc = (rc - rc.mean(axis=0, keepdims=True)) * sqrt_lam[None, :]
        traj_blocks.append(rc)

    r_ridge_want = max(1, r_cap // 3) if traj_blocks else 0
    if r_ridge_want > 0:
        T_all = np.vstack(traj_blocks)
        _, s_tr, Vt_tr = np.linalg.svd(T_all, full_matrices=False)
        for j in range(min(r_ridge_want, len(s_tr))):
            if s_tr[j] > 1e-10:
                cand_cols.append(Vt_tr[j])

    r_stiff_want = max(1, r_cap - len(cand_cols))
    R1 = (Y1 - d_lam[None, :] * U1) * inv_sqrt_lam[None, :]
    _, s_r1, Vt_r1 = np.linalg.svd(R1, full_matrices=False)
    for j in range(min(r_stiff_want, len(s_r1))):
        if s_r1[j] > 1e-10:
            cand_cols.append(Vt_r1[j])

    if cand_cols:
        V_sub, _ = np.linalg.qr(np.column_stack(cand_cols))
        r_eff = V_sub.shape[1]
    else:
        V_sub = np.zeros((d, 0), dtype=np.float64)
        r_eff = 0

    if r_eff > 0:
        A2 = rng.standard_normal((n_fold2, r_eff))
        U2_sub = (A2 @ V_sub.T) * inv_sqrt_lam[None, :]
        sp2, sn2 = _eval_antithetic_pairs(target, m_anc, U2_sub * B0_diag[None, :], rng)
        Y2_sc = -0.5 * (sp2 - sn2) * (B0_diag * inv_sqrt_lam)[None, :]
        Y2 = Y2_sc @ V_sub

        shrink_sub = max(4.0, 0.35 * float(r_eff))
        P_sub = np.linalg.solve(
            A2.T @ A2 + shrink_sub * np.eye(r_eff),
            A2.T @ Y2 + shrink_sub * np.eye(r_eff),
        )
        P_sub = 0.5 * (P_sub + P_sub.T)
        ev_p, evec_p = np.linalg.eigh(P_sub)
        P_sub = (evec_p * np.clip(ev_p, 0.10, 150.0)) @ evec_p.T

        d_0 = d_lam.copy()
        U1_sc = U1 * sqrt_lam[None, :]
        U1_proj = U1_sc @ V_sub
        den1_raw = np.sum(U1 * U1, axis=0)
        prior_pol = 20.0
        for _ in range(3):
            M_tmp = (sqrt_lam / np.sqrt(d_0))[:, None] * V_sub
            MtM_inv = np.linalg.inv(M_tmp.T @ M_tmp + 1e-8 * np.eye(r_eff))
            Theta = P_sub - MtM_inv
            off1 = ((U1_proj @ Theta) @ V_sub.T) * sqrt_lam[None, :]
            raw_c = np.sum(U1 * (Y1 - off1), axis=0) / np.maximum(den1_raw, 1e-8)
            pos_c = raw_c[raw_c > 0.0]
            med_c = float(np.median(pos_c)) if len(pos_c) > 0 else 1.0
            d_0 = np.clip((np.sum(U1 * (Y1 - off1), axis=0) + prior_pol * med_c) / (den1_raw + prior_pol), 0.02, 20.0)

        M_cols = (sqrt_lam / np.sqrt(d_0))[:, None] * V_sub
        Qw, Rw = np.linalg.qr(M_cols, mode="reduced")
        inner_mat = Rw @ P_sub @ Rw.T
        D_diag, V_dirs, psi_mults = _factor_whitened_precision(B0_diag, d_0, Qw, inner_mat)
    else:
        D_diag, V_dirs, psi_mults = _factor_whitened_precision(B0_diag, d_lam, np.zeros((d, 0)), np.zeros((0, 0)))

    # Exact preconditioned quasi-Newton / secant mode polish using the fitted Stein covariance Sigma = B B^T
    bt_s = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_full, transpose=True)
    if float(np.linalg.norm(bt_s)) > 0.35 * math.sqrt(d):
        mu_hat, lp_anc, s_full = _stein_dane_mode_polish(
            target, m_anc, lp_anc, s_full, D_diag, V_dirs, psi_mults, rng, max_outer=2, inner_iters=12
        )
    else:
        step_mu = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, bt_s, transpose=False)
        val_sz = min(N, max(4 * B, N // 4))
        val_idx = rng.choice(N, size=val_sz, replace=False)
        _, s_v0 = target.eval_batch(m_anc, batch_idx=val_idx, rng=rng)
        corr_v = s_v0 - s_full
        best_mu = m_anc
        best_gn = float(np.linalg.norm(D_diag * s_full))
        for eta_try in (1.0, 0.5, 0.2):
            m_try = m_anc + eta_try * step_mu
            _, s_vt = target.eval_batch(m_try, batch_idx=val_idx, rng=rng)
            gn = float(np.linalg.norm(D_diag * (s_vt - corr_v)))
            if math.isfinite(gn) and gn < 0.95 * best_gn:
                best_gn = gn
                best_mu = m_try
        mu_hat = best_mu

    res_fold1 = np.mean((Y1 * inv_sqrt_lam[None, :] - U1 * sqrt_lam[None, :]) ** 2, axis=0)

    return {
        "fitter": "minibatch_svrg_stein",
        "mean": mu_hat,
        "anchor_mean": m_anc,
        "anchor_lp": lp_anc,
        "anchor_score": s_full,
        "D_diag": D_diag,
        "V_dirs": V_dirs,
        "psi_mults": psi_mults,
        "score_res_ms": res_fold1,
        "fold1_pairs": n_fold1,
        "fold2_pairs": n_fold2,
        "optimizer": optimizer,
    }


def _fit_waives_sgd_core(
    target: MiniBatchTarget,
    x0: np.ndarray,
    epochs: float,
    rank: int,
    rng: np.random.Generator,
    chains: int | None = None,
    *,
    optimizer: str = "stable_adamw",
    weight_decay: float = 0.01,
) -> dict[str, Any]:
    """Panel multi-chain WAIVES weak-form SGD-SDE drift IV (arXiv:2611.23951)."""
    d = target.dimension
    steps_per_ep = (
        max(10.0, float(target.num_obs) / float(target.batch_size))
        if (target.num_obs and target.num_obs > 0)
        else 160.0
    )
    total_batches = max(160, int(round(epochs * steps_per_ep)))

    can_polish_mean = (
        not target.streaming
        and target.num_obs is not None
        and epochs >= 7.0
        and (chains is None or int(chains) >= 2)
    )
    polish_reserve = int(round(2.0 * steps_per_ep)) if can_polish_mean else 0

    if chains == 1:
        adam_steps = max(40, int(round(0.30 * total_batches)))
    else:
        adam_steps = max(min(120, total_batches // 3), min(int(round(2.5 * steps_per_ep)), int(round(0.30 * total_batches))))

    calls_before = target.minibatch_calls
    obs_before = target.obs_evaluated
    m0, B0_diag, _ = _stable_adamw_warmstart_and_scale(
        target,
        x0,
        adam_steps,
        rng,
        optimizer=optimizer,
        weight_decay=weight_decay,
    )
    if not target.streaming and target.num_obs is not None:
        used_warm = (target.obs_evaluated - obs_before) // max(target.batch_size, 1)
    else:
        used_warm = target.minibatch_calls - calls_before
    rem_batches = max(48, total_batches - used_warm - polish_reserve)

    if chains is None:
        auto_c = rem_batches // 95
        C = min(16, 2 * (auto_c // 2)) if auto_c >= 2 else 1
    else:
        C = int(chains)

    traj_steps = max(120 if C == 1 else 36, rem_batches // C)
    eta = 0.04

    if C >= 2:
        half = C // 2
        V0 = rng.standard_normal((half, d)) * 0.35
        u_curr = np.vstack([V0, -V0])
        if C % 2 == 1:
            u_curr = np.vstack([u_curr, np.zeros((1, d), dtype=np.float64)])
    else:
        u_curr = np.zeros((1, d), dtype=np.float64)

    U_tr = np.zeros((C, traj_steps, d), dtype=np.float64)
    S_sum = np.zeros(d, dtype=np.float64)
    skip = traj_steps // 6
    s_cnt = 0
    max_sn = 12.0 * math.sqrt(d)

    perm_buf = np.arange(0, dtype=np.int64)
    ptr = 0
    B_sz = target.batch_size

    for t in range(traj_steps):
        U_tr[:, t, :] = u_curr
        Q_all = m0[None, :] + u_curr * B0_diag[None, :]

        idx_mat = None
        if not target.streaming and target.num_obs is not None:
            need = C * B_sz
            while len(perm_buf) - ptr < need:
                perm_buf = np.concatenate([perm_buf[ptr:], rng.permutation(target.num_obs)])
                ptr = 0
            idx_mat = perm_buf[ptr : ptr + need].reshape(C, B_sz)
            ptr += need

        _, s_pos_mat = target.eval_batches(Q_all, batch_indices=idx_mat, rng=rng)
        s_w = s_pos_mat * B0_diag[None, :]
        s_norms = np.linalg.norm(s_w, axis=1, keepdims=True)
        bad_rows = ~np.all(np.isfinite(s_w), axis=1, keepdims=True)
        s_w = np.where(bad_rows, 0.0, np.where(s_norms > max_sn, s_w * (max_sn / np.maximum(s_norms, 1e-12)), s_w))
        if t >= skip:
            S_sum += s_w.sum(axis=0)
            s_cnt += C
        u_curr = u_curr + eta * s_w + math.sqrt(0.05 * eta) * rng.standard_normal((C, d))

    Ub = U_tr[:, skip:, :]
    u_bar = Ub.mean(axis=(0, 1))
    s_bar_pos = S_sum / float(max(s_cnt, 1))

    t_eff = Ub.shape[1]
    L_w = min(6 if C >= 2 else 8, max(5, t_eff // (12 if C >= 2 else 20)))
    gap_w = 2
    stride_w = max(2, L_w // 2)

    # 1) Coordinate-wise 1D WAIVES state-only drift IV across all C chains for diagonal d_lam
    w1d = _build_waives_drift_windows(Ub, eta, L=L_w, gap=gap_w, nlags=1, stride=stride_w)
    if w1d["K"] >= 4:
        Z1 = w1d["Z"][:, 1:]
        A1 = w1d["A"][:, 1:]
        B1 = w1d["B"]
        Zc = Z1 - Z1.mean(axis=0, keepdims=True)
        Ac = A1 - A1.mean(axis=0, keepdims=True)
        Bc = B1 - B1.mean(axis=0, keepdims=True)
        num = -np.sum(Zc * Bc, axis=0)
        den = np.sum(Zc * Ac, axis=0)
        raw_d = np.where(den > 1e-10, num / np.maximum(den, 1e-10), 1.0)
        w_eb = float(w1d["K"]) / float(w1d["K"] + 20.0)
        vis = w_eb * (np.maximum(den, 0.0) / (np.maximum(den, 0.0) + 0.02))
        d_lam = np.clip(vis * np.clip(raw_d, 0.015, 25.0) + (1.0 - vis) * 1.0, 0.015, 25.0)

        # 2) Extract O(d*r) subspace strictly from past instrument windows Zc (F_{a_k}-measurable!)
        r_eff = min(rank, d, max(1, w1d["K"] // 4))
        _, s_z, Vt_z = np.linalg.svd(Zc * np.sqrt(d_lam)[None, :], full_matrices=False)
        r_eff = min(r_eff, len(s_z))
        V_sub = Vt_z[:r_eff].T
    else:
        d_lam = np.ones(d, dtype=np.float64)
        V_sub = np.zeros((d, 0), dtype=np.float64)

    F_stat = 0.0
    used_nlags = 1
    K_win = int(w1d.get("K", 0))
    if V_sub.shape[1] > 0:
        Ub_proj = np.einsum("ctd,dr->ctr", Ub * np.sqrt(d_lam)[None, None, :], V_sub)
        w_sub = _build_waives_drift_windows(Ub_proj, eta, L=L_w, gap=gap_w, nlags=1, stride=stride_w)
        F_stat = float(w_sub.get("F", 0.0))
        K_win = int(w_sub.get("K", 0))
        if F_stat < 10.0:
            w_sub2 = _build_waives_drift_windows(Ub_proj, eta, L=L_w, gap=gap_w, nlags=2, stride=stride_w)
            if w_sub2["K"] >= 5 and float(w_sub2.get("F", 0.0)) >= F_stat:
                w_sub = w_sub2
                F_stat = float(w_sub2.get("F", 0.0))
                K_win = int(w_sub2.get("K", 0))
                used_nlags = 2
        if w_sub["K"] >= 4:
            Theta = _solve_waives_iv_or_gmm(w_sub["Z"], w_sub["A"], w_sub["B"], K=w_sub["K"], M_phi=w_sub["M_phi"])
            P_raw = -0.5 * (Theta[1:].T + Theta[1:])
            w_sub_eb = (F_stat / (F_stat + 8.0)) * (float(K_win) / float(K_win + 20.0))
            P_sub = w_sub_eb * P_raw + (1.0 - w_sub_eb) * np.eye(V_sub.shape[1])
            ev_ps, evec_ps = np.linalg.eigh(0.5 * (P_sub + P_sub.T))
            P_sub = (evec_ps * np.clip(ev_ps, 0.05, 50.0)) @ evec_ps.T
        else:
            P_sub = np.eye(V_sub.shape[1])
    else:
        P_sub = np.zeros((0, 0), dtype=np.float64)

    D_diag, V_dirs, psi_mults = _factor_whitened_precision(B0_diag, d_lam, V_sub, P_sub)

    q_bar = m0 + B0_diag * u_bar
    lp_anc: float | None = None
    s_anc: np.ndarray | None = None
    if can_polish_mean and C >= 2 and target.num_obs is not None:
        lp_anc, s_full = target.eval_full(q_bar)
        s_anc = s_full
        bt_s = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_full, transpose=True)
        if float(np.linalg.norm(bt_s)) > 0.35 * math.sqrt(d):
            mu_hat, lp_anc, s_anc = _stein_dane_mode_polish(
                target, q_bar, lp_anc, s_full, D_diag, V_dirs, psi_mults, rng, max_outer=2, inner_iters=12
            )
        else:
            step_mu = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, bt_s, transpose=False)
            m1 = q_bar + step_mu
            lp_m1, s_full1 = target.eval_full(m1)
            dg0 = -float(np.dot(step_mu, s_full))
            dg1 = -float(np.dot(step_mu, s_full1))
            gn0 = float(np.linalg.norm(D_diag * s_full))
            gn1 = float(np.linalg.norm(D_diag * s_full1))
            if np.all(np.isfinite(s_full1)) and gn1 <= gn0:
                bt_s1 = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_full1, transpose=True)
                step_mu1 = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, bt_s1, transpose=False)
                mu_hat = m1 + 0.5 * step_mu1 if gn1 < 0.5 * gn0 else m1
                lp_anc, s_anc = lp_m1, s_full1
            elif math.isfinite(dg1) and (dg1 - dg0) > 1e-12 and dg0 < 0.0:
                alpha_sec = float(np.clip(-dg0 / (dg1 - dg0), 0.10, 0.85))
                mu_hat = q_bar + alpha_sec * step_mu
            else:
                mu_hat = q_bar + 0.25 * step_mu
    else:
        s_phys = s_bar_pos / B0_diag
        bt_s = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, s_phys, transpose=True)
        mu_hat = q_bar + _apply_low_rank_basis(D_diag, V_dirs, psi_mults, bt_s, transpose=False)

    return {
        "fitter": "minibatch_waives_iv",
        "mean": mu_hat,
        "anchor_mean": q_bar if s_anc is not None else None,
        "anchor_lp": lp_anc,
        "anchor_score": s_anc,
        "D_diag": D_diag,
        "V_dirs": V_dirs,
        "psi_mults": psi_mults,
        "score_res_ms": np.zeros(d, dtype=np.float64),
        "cragg_donald_f": F_stat,
        "waives_nlags": used_nlags,
        "waives_windows": K_win,
        "waives_chains": C,
        "waives_steps_per_chain": traj_steps,
        "vectorized_batches": bool(target._supports_batched),
        "optimizer": optimizer,
    }


def _draw_shared_batch_idx(
    target: MiniBatchTarget,
    rng: np.random.Generator,
) -> np.ndarray | None:
    if target.streaming or target.num_obs is None:
        return None
    if target.num_obs <= 65536 and target.batch_size < target.num_obs:
        return rng.choice(target.num_obs, size=target.batch_size, replace=False)
    return rng.integers(0, target.num_obs, size=target.batch_size)


def _bounded_shared_batch_lbfgs_pilot(
    target: MiniBatchTarget,
    x0: np.ndarray,
    rng: np.random.Generator,
    *,
    max_steps: int = 64,
    history: int = 8,
    freeze_indices: Sequence[int] | None = None,
) -> np.ndarray:
    """Coordinate-bounded monotone shared-batch L-BFGS mode pilot for uncentered mini-batch targets.

    Caps each step to ``|Delta q_i| <= 2.0`` so logit/exp GLM links cannot overflow while
    still traversing ``|q_*| > 80`` uncentered regression shifts, stopping early once converged.
    """
    d = target.dimension
    q = np.asarray(x0, dtype=np.float64).reshape(d).copy()
    frz = np.asarray(list(freeze_indices), dtype=np.int64) if freeze_indices else None
    if frz is not None and len(frz) >= d:
        return q
    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []
    small_streak = 0

    _, s0 = target.eval_batch(q, batch_idx=_draw_shared_batch_idx(target, rng), rng=rng)
    if not np.all(np.isfinite(s0)):
        return q
    if frz is not None and len(frz) > 0:
        s0 = s0.copy()
        s0[frz] = 0.0
    g0 = -s0
    gn = float(np.linalg.norm(g0))
    step = np.clip(-0.15 * g0 / max(gn, 1.0), -1.0, 1.0)
    diag_h = np.maximum(np.abs(g0), 1.0)

    for step_idx in range(max_steps):
        b_idx = _draw_shared_batch_idx(target, rng)
        lp_old, s_old = target.eval_batch(q, batch_idx=b_idx, rng=rng)
        if not np.all(np.isfinite(s_old)):
            break
        if frz is not None and len(frz) > 0:
            s_old = s_old.copy()
            s_old[frz] = 0.0

        if float(np.dot(s_old, step)) <= 0.0:
            step = np.clip(
                0.15 * s_old / (np.maximum(diag_h, 1.0) + float(np.linalg.norm(s_old)) * 0.1),
                -1.5,
                1.5,
            )

        accepted = False
        q_cand = q
        s_new = s_old
        cur_step = np.clip(step, -2.0, 2.0)
        if frz is not None and len(frz) > 0:
            cur_step[frz] = 0.0
        for _bt in range(5):
            q_try = q + cur_step
            lp_try, s_try = target.eval_batch(q_try, batch_idx=b_idx, rng=rng)
            if np.all(np.isfinite(s_try)):
                if frz is not None and len(frz) > 0:
                    s_try = s_try.copy()
                    s_try[frz] = 0.0
                if lp_old is not None and lp_try is not None:
                    ok_step = bool(np.isfinite(lp_try) and lp_try >= lp_old)
                else:
                    phi0 = float(np.dot(s_old, cur_step))
                    phi1 = float(np.dot(s_try, cur_step))
                    ok_step = phi0 > 0.0 and phi1 >= -0.5 * phi0
                if ok_step:
                    q_cand = q_try
                    s_new = s_try
                    accepted = True
                    break
            cur_step *= 0.35

        if not accepted:
            continue

        sk = q_cand - q
        if step_idx >= 10 and float(np.max(np.abs(sk))) < 0.02:
            small_streak += 1
            if small_streak >= 2:
                q = q_cand
                break
        else:
            small_streak = 0
        yk = (-s_new) - (-s_old)
        sy = float(np.dot(sk, yk))
        if sy > 1e-9 * float(np.dot(sk, sk)):
            s_hist.append(sk)
            y_hist.append(yk)
            rho_hist.append(1.0 / sy)
            if len(s_hist) > history:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            sec_d = np.abs(yk) / (np.abs(sk) + 1e-6)
            vd = (np.abs(sk) > 1e-4) & (sec_d > 1e-4)
            if np.any(vd):
                diag_h[vd] = 0.7 * diag_h[vd] + 0.3 * np.clip(sec_d[vd], 1e-3, 1e8)

        q = q_cand
        q_dir = (-s_new).copy()
        alphas: list[float] = []
        for s_i, y_i, r_i in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_i = r_i * float(np.dot(s_i, q_dir))
            alphas.append(a_i)
            q_dir = q_dir - a_i * y_i
        if s_hist:
            gk = float(
                np.clip(
                    np.dot(s_hist[-1], y_hist[-1]) / max(float(np.dot(y_hist[-1], y_hist[-1])), 1e-12),
                    1e-5,
                    25.0,
                )
            )
            r_dir = gk * q_dir
        else:
            r_dir = q_dir / np.maximum(diag_h, 1e-2)
        for s_i, y_i, r_i, a_i in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b_i = r_i * float(np.dot(y_i, r_dir))
            r_dir = r_dir + s_i * (a_i - b_i)
        step = np.clip(-0.75 * r_dir, -2.0, 2.0)

    return q


def _control_variate_psis_audit(
    work_mb: MiniBatchTarget,
    m_xi: np.ndarray,
    xi_sub: np.ndarray,
    z_sub: np.ndarray,
    logdet_B: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Anchor + score linear control-variate subsampled importance log-ratios and PSIS fit."""
    from .sampler import latent_mixture_logpdf

    if work_mb.streaming or (work_mb.num_obs is None and work_mb._full_fn is None):
        return None
    m_pool, d = xi_sub.shape
    lp_star, g_star = work_mb.eval_full(m_xi)
    if lp_star is None or not math.isfinite(lp_star) or not np.all(np.isfinite(g_star)):
        return None

    if work_mb.num_obs is None:
        # Custom full_logp_grad without indexed observations: fall back to exact full_logp_grad.
        exact_lps = np.empty(m_pool, dtype=np.float64)
        for mi in range(m_pool):
            lpm, _ = work_mb.eval_full(xi_sub[mi])
            if lpm is None:
                return None
            exact_lps[mi] = float(lpm)
        lw_cv = np.where(
            np.isfinite(exact_lps),
            exact_lps + logdet_B - latent_mixture_logpdf(z_sub),
            -np.inf,
        )
        sm_lw, p_diag = psis_smooth_weights(lw_cv)
        p_diag = dict(p_diag)
        p_diag["mode"] = "exact_full_pass_subsample"
        p_diag["evaluated_draws"] = m_pool
        p_diag["ess"] = float(p_diag.get("ess_fraction", 0.0)) * m_pool
        return lw_cv, sm_lw, p_diag

    steps_per_ep = max(1.0, float(work_mb.num_obs) / float(work_mb.batch_size))
    k_cv = min(6, max(3, int(steps_per_ep // 4)))
    cv_idx = np.vstack([_draw_shared_batch_idx(work_mb, rng) for _ in range(k_cv)])
    lpb_mean, gb_mean = _eval_subsample_chunks(work_mb, m_xi, cv_idx)
    if lpb_mean is None or not math.isfinite(lpb_mean) or not np.all(np.isfinite(gb_mean)):
        return None

    lin_corr = (xi_sub - m_xi[None, :]) @ (g_star - gb_mean)
    lp_acc = np.zeros(m_pool, dtype=np.float64)
    valid_mask = np.ones(m_pool, dtype=bool)
    chunk_sz = 64

    for k in range(k_cv):
        bi = cv_idx[k]
        if work_mb._supports_batched is not False:
            for c0 in range(0, m_pool, chunk_sz):
                c1 = min(c0 + chunk_sz, m_pool)
                c_len = c1 - c0
                idx_rep = np.broadcast_to(bi[None, :], (c_len, len(bi)))
                lp_vec, _ = work_mb.eval_batches(xi_sub[c0:c1], batch_indices=idx_rep, rng=rng)
                if lp_vec is None:
                    return None
                fin_c = np.isfinite(lp_vec)
                valid_mask[c0:c1] &= fin_c
                lp_acc[c0:c1] += np.where(fin_c, lp_vec, 0.0)
        else:
            for mi in range(m_pool):
                if not valid_mask[mi]:
                    continue
                lpm, _ = work_mb.eval_batch(xi_sub[mi], batch_idx=bi, rng=rng)
                if lpm is None:
                    return None
                if not math.isfinite(lpm):
                    valid_mask[mi] = False
                else:
                    lp_acc[mi] += float(lpm)

    lp_est = np.where(
        valid_mask,
        float(lp_star) - float(lpb_mean) + (lp_acc / float(k_cv)) + lin_corr,
        -np.inf,
    )
    lw_cv = np.where(
        np.isfinite(lp_est),
        lp_est + logdet_B - latent_mixture_logpdf(z_sub),
        -np.inf,
    )
    sm_lw, p_diag = psis_smooth_weights(lw_cv)
    p_diag = dict(p_diag)
    p_diag["mode"] = "control_variate_subsample"
    p_diag["evaluated_draws"] = m_pool
    p_diag["control_variate_batches"] = k_cv
    p_diag["ess"] = float(p_diag.get("ess_fraction", 0.0)) * m_pool
    return lw_cv, sm_lw, p_diag


def fit_minibatch_vi(
    target: MiniBatchTarget,
    start: np.ndarray | Sequence[float] | None = None,
    *,
    draws: int = 2000,
    rank: int | None = None,
    epochs: float = 20.0,
    method: str = "auto",
    chains: int | None = None,
    optimizer: str = "stable_adamw",
    weight_decay: float = 0.01,
    transport: str = "auto",
    psis_draws: int = 0,
    psis_mode: str = "auto",
    seed: int = 911,
    prior_scales: float | Mapping[str, float] | np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
):
    """Fit scalable standalone VI on a ``MiniBatchTarget`` without MCMC."""
    from .sampler import _seed64, latent_mixture_draw, latent_mixture_logpdf
    from .vi import VariationalResult, _systematic_sir

    t0 = time.perf_counter()
    if method not in ("auto", "svrg", "waives"):
        raise ValueError("method must be 'auto', 'svrg', or 'waives'")
    if optimizer not in ("stable_adamw", "adamw", "adam", "slbfgs_adamw"):
        raise ValueError("optimizer must be 'stable_adamw', 'adamw', 'adam', or 'slbfgs_adamw'")
    if transport not in ("auto", "affine", "none", "woodbury", "blowup", "sr"):
        raise ValueError("transport must be 'auto', 'affine', 'blowup', 'sr', 'woodbury', or 'none'")
    if psis_mode not in ("auto", "exact", "control_variate", "none"):
        raise ValueError("psis_mode must be 'auto', 'exact', 'control_variate', or 'none'")
    if weight_decay < 0.0 or not math.isfinite(weight_decay):
        raise ValueError("weight_decay must be a nonnegative finite number")
    if epochs <= 0.0 or not math.isfinite(epochs):
        raise ValueError("epochs must be a positive finite number")
    if chains is not None and (isinstance(chains, bool) or not isinstance(chains, (int, np.integer)) or int(chains) < 1):
        raise ValueError("chains must be None or a positive integer")

    d = target.dimension
    if start is not None:
        x0 = np.asarray(start, dtype=np.float64).reshape(-1).copy()
        if len(x0) != d or not np.all(np.isfinite(x0)):
            raise ValueError(f"start must be a finite 1D vector of length {d}")
    else:
        x0 = np.zeros(d, dtype=np.float64)

    eff_rank = int(rank) if rank is not None else min(max(16, d // 8), 32, d)
    eff_rank = max(1, min(eff_rank, d, 64))

    resolved_method = method
    if resolved_method == "auto":
        resolved_method = "waives" if target.streaming else "svrg"
    elif resolved_method == "svrg" and target.streaming:
        raise ValueError("method='svrg' requires an indexed MiniBatchTarget (streaming=False)")

    fit_seq, draw_seq, psis_seq, sir_seq = np.random.SeedSequence(seed).spawn(4)
    fit_rng = np.random.default_rng(_seed64(fit_seq))
    calls0 = target.minibatch_calls
    obs0 = target.obs_evaluated
    full0 = target.full_calls

    resolved_names = param_names if param_names is not None else target.param_names
    resolved_groups = groups if groups is not None else target.groups

    use_slbfgs_pilot = optimizer == "slbfgs_adamw" or transport == "sr"
    sr_rng = np.random.default_rng(_seed64(np.random.SeedSequence(seed, spawn_key=(0x53524D42,))))

    # 1. Optional shared-batch multi-parent partial-precision Rao-Blackwell blow-up pull-back
    #    (discovered BEFORE mode optimization so sL-BFGS optimizes the singularity-free marginal
    #    pulled-back objective work_mb rather than falling into the centered -J*v -> +inf funnel neck!)
    want_blowup = transport in ("sr", "blowup") and not target.streaming and target.num_obs is not None
    spec: dict[str, Any] = {"children": []}
    pb_helper = None
    blowup_diag: dict[str, Any] | None = None
    if want_blowup and (resolved_names is not None or resolved_groups is not None):
        from .blowup import (
            MultiParentPulledBackTarget,
            _resolve_block_partition,
            discover_perblock_multiparent_blowup,
        )

        assert target.num_obs is not None
        cand_large, cand_bidx, _, _, _ = _resolve_block_partition(
            d,
            resolved_names,
            resolved_groups,
            None,
            max_large_blocks=10,
            max_small_candidates=24,
        )
        max_child_block = max((len(cand_bidx[b]) for b in cand_large), default=0)
        density_ok = max_child_block >= 5 and (
            transport == "blowup"
            or (
                target.num_obs >= 16 * max_child_block
                and target.batch_size >= max_child_block
            )
        )
        if density_ok:
            b_single = _draw_shared_batch_idx(target, sr_rng)
            assert b_single is not None
            single_chunk = b_single[None, :]

            n_total_chunks = max(1, target.num_obs // target.batch_size)
            k_cov = min(
                n_total_chunks,
                max(6, (16 * max_child_block + target.batch_size - 1) // target.batch_size),
            )
            perm_obs = sr_rng.permutation(target.num_obs)
            cov_chunks = np.vstack(
                [perm_obs[c * target.batch_size : (c + 1) * target.batch_size] for c in range(k_cov)]
            )

            def _eval_mb_single(X_rows: np.ndarray) -> np.ndarray:
                G_out = np.zeros_like(X_rows, dtype=np.float64)
                for r_i in range(len(X_rows)):
                    _, g_1 = _eval_subsample_chunks(target, X_rows[r_i], single_chunk)
                    G_out[r_i] = g_1
                return G_out

            def _eval_mb_cov_p0(X_rows: np.ndarray) -> np.ndarray:
                G_out = np.zeros_like(X_rows, dtype=np.float64)
                for r_i in range(len(X_rows)):
                    _, g_c = _eval_subsample_chunks(target, X_rows[r_i], cov_chunks)
                    G_out[r_i] = g_c
                return G_out

            spec = discover_perblock_multiparent_blowup(
                _eval_mb_single,
                d,
                unc_names=resolved_names,
                eval_p0_rows_fn=_eval_mb_cov_p0,
                groups=resolved_groups,
                base_point=x0,
            )

    has_blowup = len(spec["children"]) > 0
    if has_blowup:
        from .blowup import MultiParentPulledBackTarget

        pb_helper = MultiParentPulledBackTarget(None, spec, dim=d)
        xi_init = pb_helper.inverse_map(x0)

        def _pb_mb_fn(xi_q: np.ndarray, b_idx):
            q1 = np.asarray(xi_q, dtype=np.float64)
            if q1.ndim != 1:
                raise ValueError("1D parameter vector required")
            q_phys, _ = pb_helper.forward_one(q1)
            lp_b, g_b = target.eval_batch(q_phys, batch_idx=b_idx, rng=sr_rng)
            lp_xi, g_xi = pb_helper.pullback_grad_1d(q1, lp_b, g_b)
            return (lp_xi, g_xi) if lp_xi is not None else g_xi

        _pb_batched_fn = None
        if target._batched_fn is not None or target._supports_batched is True:
            def _pb_batched_fn(Xi_mat: np.ndarray, idx_mat: np.ndarray):
                Xi_2d = np.atleast_2d(np.asarray(Xi_mat, dtype=np.float64))
                Q_phys, _ = pb_helper.forward_map(Xi_2d)
                lp_vec, G_phys = target.eval_batches(Q_phys, batch_indices=idx_mat, rng=sr_rng)
                lp_xi_v, G_xi = pb_helper.pullback_2d(Xi_2d, lp_vec, G_phys)
                return (lp_xi_v, G_xi) if lp_xi_v is not None else G_xi

        _pb_full_fn = None
        if not target.streaming and (target.num_obs is not None or target._full_fn is not None):
            def _pb_full_fn(xi_q: np.ndarray):
                q1 = np.asarray(xi_q, dtype=np.float64)
                q_phys, _ = pb_helper.forward_one(q1)
                lp_f, g_f = target.eval_full(q_phys)
                lp_xi, g_xi = pb_helper.pullback_grad_1d(q1, lp_f, g_f)
                return lp_xi, g_xi  # type: ignore[return-value]

        work_mb = MiniBatchTarget(
            _pb_mb_fn,
            batched_minibatch_fn=_pb_batched_fn,
            dimension=d,
            num_obs=target.num_obs,
            batch_size=target.batch_size,
            full_logp_grad=_pb_full_fn,
            streaming=target.streaming,
            param_names=resolved_names,
            groups=resolved_groups,
        )
        blowup_diag = {
            "enabled": True,
            "accepted": True,
            "num_children": len(spec["children"]),
            "parents": [
                {
                    "index": int(t["parent"]),
                    "name": str(t["parent_name"]),
                    "num_children": len(t["child_positions"]),
                    "median_alpha": float(np.median(t["alpha"])),
                }
                for t in spec["parent_terms"]
            ],
        }
    else:
        xi_init = x0
        work_mb = target

    # 2. Bounded shared-batch sL-BFGS mode pilot in singularity-free work_mb coordinates
    #    (freezing Rao-Blackwellized children at xi_children = 0 -> q_children = mu_post(xi))
    if use_slbfgs_pilot:
        xi_start = _bounded_shared_batch_lbfgs_pilot(
            work_mb,
            xi_init,
            sr_rng,
            max_steps=64,
            freeze_indices=spec["children"] if has_blowup else None,
        )
    else:
        xi_start = xi_init

    eff_epochs = float(epochs)
    if transport == "sr" and resolved_method == "waives":
        steps_per_ep = (
            max(10.0, float(work_mb.num_obs) / float(work_mb.batch_size))
            if (work_mb.num_obs and work_mb.num_obs > 0)
            else 160.0
        )
        min_batches_sr = (int(chains) * 85.0) if chains is not None else 480.0
        eff_epochs = max(eff_epochs, min_batches_sr / steps_per_ep)

    if resolved_method == "svrg":
        core = _fit_svrg_stein_core(
            work_mb,
            xi_start,
            eff_epochs,
            eff_rank,
            fit_rng,
            optimizer=optimizer,
            weight_decay=float(weight_decay),
        )
    else:
        core = _fit_waives_sgd_core(
            work_mb,
            xi_start,
            eff_epochs,
            eff_rank,
            fit_rng,
            chains=chains,
            optimizer=optimizer,
            weight_decay=float(weight_decay),
        )

    m_xi = core["mean"]
    D_diag = core["D_diag"].copy()
    V_dirs = core["V_dirs"]
    psi_mults = core["psi_mults"]
    if has_blowup:
        # Rao-Blackwellized children xi_ch are standardized by sqrt(w0 + sum c_p exp(alpha v_p))
        # to unit conditional precision; shrink noisy mini-batch diagonal estimates toward 1.0
        # so single under-dispersed child coordinates cannot inflate importance-weight tails.
        ch_arr = np.asarray(spec["children"], dtype=np.int64)
        D_diag[ch_arr] = np.clip(0.25 * D_diag[ch_arr] + 0.75, 0.88, 1.30)
    marg_scales_xi, cond_scales_xi = _low_rank_scales(D_diag, V_dirs, psi_mults)

    # Generate latent draws & map forward in O(draws * d * r)
    draw_rng = np.random.default_rng(_seed64(draw_seq))
    z_prop = latent_mixture_draw(draw_rng, draws, d)
    logdet_B = float(np.sum(np.log(np.maximum(D_diag, 1e-12)))) + (
        float(np.sum(np.log(np.maximum(psi_mults, 1e-12)))) if len(psi_mults) > 0 else 0.0
    )
    off_prop = _apply_low_rank_basis(D_diag, V_dirs, psi_mults, z_prop)
    xi_prop = m_xi[None, :] + off_prop
    if has_blowup and pb_helper is not None:
        q_prop, _ = pb_helper.forward_map(xi_prop)
    else:
        q_prop = xi_prop

    raw_lw = np.zeros(draws, dtype=np.float64)
    prop_log_weights = np.full(draws, -math.log(max(draws, 1)), dtype=np.float64)
    psis_info: dict[str, Any] = {
        "valid": False,
        "k_hat": float("nan"),
        "ess_fraction": 1.0,
        "mode": "gaussian_draws_only",
    }
    sir_draws = q_prop.copy()

    use_cv_psis = (
        psis_mode == "control_variate"
        or (psis_mode == "auto" and transport == "sr")
    ) and (
        not work_mb.streaming
        and (work_mb.num_obs is not None or work_mb._full_fn is not None)
        and (target._has_logp is not False)
    )

    n_psis = min(int(psis_draws), draws) if psis_draws > 0 else 0
    can_exact_psis = (
        not use_cv_psis
        and psis_mode in ("auto", "exact")
        and n_psis >= 25
        and not work_mb.streaming
        and (work_mb.num_obs is not None or work_mb._full_fn is not None)
        and (target._has_logp is not False)
    )

    if use_cv_psis:
        m_pool = min(int(psis_draws) if psis_draws >= 25 else max(1024, min(draws, 2048)), draws)
        if m_pool >= 25:
            psis_rng = np.random.default_rng(_seed64(psis_seq))
            cv_res = _control_variate_psis_audit(
                work_mb,
                m_xi,
                xi_prop[:m_pool],
                z_prop[:m_pool],
                logdet_B,
                psis_rng,
            )
            if cv_res is not None:
                lw_cv, sm_lw, p_diag = cv_res
                k_cv_hat = float(p_diag.get("k_hat", float("inf")))
                ess_cv = float(p_diag.get("ess", 0.0))
                if has_blowup and transport == "sr" and (not np.isfinite(k_cv_hat) or k_cv_hat > 0.85):
                    from .blowup import _trimmed_elbo

                    pb_cv_elbo = _trimmed_elbo(lw_cv)
                    fb_res = fit_minibatch_vi(
                        target,
                        start=start,
                        draws=draws,
                        rank=rank,
                        epochs=epochs,
                        method=resolved_method,
                        chains=chains,
                        optimizer=optimizer,
                        weight_decay=weight_decay,
                        transport="affine",
                        psis_draws=psis_draws,
                        psis_mode=psis_mode,
                        seed=seed,
                        prior_scales=prior_scales,
                        param_names=param_names,
                        groups=groups,
                    )
                    fb_cv_elbo = _trimmed_elbo(fb_res.raw_log_ratios[:m_pool])
                    fb_k = float(fb_res.psis.get("k_hat", float("inf")))
                    if (np.isfinite(fb_k) and fb_k <= 0.75) or (
                        np.isfinite(fb_cv_elbo) and (not np.isfinite(pb_cv_elbo) or fb_cv_elbo > pb_cv_elbo + 0.5)
                    ):
                        if blowup_diag is not None:
                            blowup_diag = dict(blowup_diag)
                            blowup_diag["accepted"] = False
                            blowup_diag["rejected_k_hat"] = k_cv_hat
                            fb_res.diagnostics["multiparent_blowup"] = blowup_diag
                        fb_res.diagnostics["minibatch_calls"] = int(target.minibatch_calls - calls0)
                        fb_res.diagnostics["full_pass_calls"] = int(target.full_calls - full0)
                        fb_res.diagnostics["obs_evaluated"] = int(target.obs_evaluated - obs0)
                        fb_res.diagnostics["effective_epochs"] = (
                            float(target.obs_evaluated - obs0) / float(target.num_obs)
                            if (target.num_obs and target.num_obs > 0)
                            else float("nan")
                        )
                        fb_res.diagnostics["wall_seconds"] = time.perf_counter() - t0
                        return fb_res

                psis_info = p_diag
                raw_lw[:m_pool] = lw_cv
                if m_pool == draws:
                    prop_log_weights = sm_lw
                if bool(p_diag.get("valid", False)) and np.isfinite(k_cv_hat) and k_cv_hat <= 0.70 and ess_cv >= 10.0:
                    sir_rng = np.random.default_rng(_seed64(sir_seq))
                    sir_draws = _systematic_sir(sir_rng, q_prop[:m_pool], sm_lw, draws)
                else:
                    # Unresampled Student-t(df=5) proposal tails have infinite MGF under exp()
                    # transforms; emit finite-MGF Gaussian variational chart draws when SIR is rejected.
                    sir_rng = np.random.default_rng(_seed64(sir_seq))
                    z_gauss = sir_rng.standard_normal((draws, d))
                    xi_gauss = m_xi[None, :] + _apply_low_rank_basis(D_diag, V_dirs, psi_mults, z_gauss)
                    sir_draws = pb_helper.forward_map(xi_gauss)[0] if (has_blowup and pb_helper is not None) else xi_gauss
    elif can_exact_psis:
        exact_lps = np.zeros(n_psis, dtype=np.float64)
        all_has_lp = True
        for idx_p in range(n_psis):
            lp_val, _ = work_mb.eval_full(xi_prop[idx_p])
            if lp_val is None:
                all_has_lp = False
                break
            exact_lps[idx_p] = lp_val
        if all_has_lp:
            lw_sub = exact_lps + logdet_B - latent_mixture_logpdf(z_prop[:n_psis])
            sm_lw, p_diag = psis_smooth_weights(lw_sub)
            p_diag["mode"] = "exact_full_pass_subsample"
            p_diag["evaluated_draws"] = n_psis
            p_diag["ess"] = float(p_diag.get("ess_fraction", 0.0)) * n_psis
            psis_info = p_diag
            raw_lw[:n_psis] = lw_sub
            if n_psis == draws:
                prop_log_weights = sm_lw
                sir_rng = np.random.default_rng(_seed64(sir_seq))
                sir_draws = _systematic_sir(sir_rng, q_prop, sm_lw, draws)

    if has_blowup and pb_helper is not None:
        mean = np.mean(sir_draws, axis=0)
        marg_scales = np.std(sir_draws, axis=0, ddof=1) if len(sir_draws) > 1 else marg_scales_xi
        cond_scales = cond_scales_xi.copy()
        s_at_m, _, _, _ = pb_helper._moments_and_caches(m_xi[None, :], need_caches=False)
        cond_scales[spec["children"]] = s_at_m[0] * cond_scales_xi[spec["children"]]
        mb_parent_couplings = tuple(
            {
                "parent_index": int(t["parent"]),
                "children": [int(spec["children"][cpos]) for cpos in t["child_positions"]],
                "log_scale_slope": float(-0.5 * np.median(t["alpha"])),
            }
            for t in spec["parent_terms"]
        )
        selected_kind = "multiparent_blowup"
    else:
        mean = m_xi
        marg_scales = marg_scales_xi
        cond_scales = cond_scales_xi
        mb_parent_couplings = ()
        selected_kind = "affine"

    insights = build_posterior_insights(
        dimension=d,
        param_names=resolved_names,
        constrained_param_names=None,
        basis_diagonal=D_diag,
        basis_directions=V_dirs,
        basis_multipliers=psi_mults,
        marginal_scales=marg_scales,
        conditional_scales=cond_scales,
        gaussian_score_residual_ms=core["score_res_ms"],
        transport_score_residual_ms=core["score_res_ms"],
        parent_couplings=mb_parent_couplings,
        psis=psis_info if np.isfinite(psis_info.get("k_hat", float("nan"))) else {"k_hat": 0.0, "ess_fraction": 1.0},
        transport_kind=selected_kind,
        prior_scales=prior_scales,
        groups=resolved_groups,
        mean=mean,
        proposal_draws=q_prop,
        constraint_specs=getattr(target, "constraints", None),
    )

    elapsed = time.perf_counter() - t0
    used_obs = target.obs_evaluated - obs0
    eff_ep_used = (float(used_obs) / float(target.num_obs)) if (target.num_obs and target.num_obs > 0) else float("nan")
    diagnostics: dict[str, Any] = {
        "fitter": core["fitter"],
        "method": resolved_method,
        "optimizer": core.get("optimizer", optimizer),
        "selected_kind": selected_kind,
        "basis_rank": int(len(psi_mults)),
        "minibatch_calls": int(target.minibatch_calls - calls0),
        "full_pass_calls": int(target.full_calls - full0),
        "obs_evaluated": int(used_obs),
        "effective_epochs": eff_ep_used,
        "psis": psis_info,
        "wall_seconds": elapsed,
    }
    if blowup_diag is not None:
        diagnostics["multiparent_blowup"] = blowup_diag
    if resolved_method == "waives":
        diagnostics["cragg_donald_f"] = core["cragg_donald_f"]
        diagnostics["waives_nlags"] = core["waives_nlags"]
        diagnostics["waives_windows"] = core["waives_windows"]
        diagnostics["waives_chains"] = core["waives_chains"]
        diagnostics["waives_steps_per_chain"] = core["waives_steps_per_chain"]
        diagnostics["vectorized_batches"] = core["vectorized_batches"]
    else:
        diagnostics["fold1_pairs"] = core["fold1_pairs"]
        diagnostics["fold2_pairs"] = core["fold2_pairs"]

    return VariationalResult(
        draws=sir_draws,
        proposal_draws=q_prop,
        latent_draws=z_prop,
        log_weights=prop_log_weights,
        raw_log_ratios=raw_lw,
        psis=psis_info,
        mean=mean,
        marginal_scales=marg_scales,
        conditional_scales=cond_scales,
        ridge_ratios=insights.ridge_ratios,
        basis_diagonal=D_diag,
        basis_directions=V_dirs,
        basis_multipliers=psi_mults,
        insights=insights,
        diagnostics=diagnostics,
        _stan_target=None,
    )
