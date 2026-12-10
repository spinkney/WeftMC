"""Per-block multi-parent partial-precision Rao-Blackwell blow-up pull-back.

Resolves high-J centered hierarchical funnel singularities in both full-batch
and shared mini-batch variational inference before optimization runs:

    prec_j(xi) = w0_j + eps + sum_{p} c_{p,j} * exp(u_eff(alpha_{p,j} * xi_p))
    mu_j(xi)   = [a0_j + sum_{p} c_{p,j} * exp(u_eff(alpha_{p,j} * xi_p)) * mu_{p,j}(xi_hm)] / prec_j(xi)
    q_j(xi)    = mu_j(xi) + xi_j / sqrt(prec_j(xi))

Using 3-point per-block curvature differencing at Delta v in {-1, 0, +1} separates
likelihood curvature w0_j, prior precision scale c_{p,j}, discrete precision exponent
alpha_{p,j} in {-2, -1, +1, +2}, and hyper-mean couplings M_p in O(d) vectorized
evaluations while rejecting non-exponential (e.g. symmetric correlation) couplings.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

import numpy as np

_PREC_FLOOR = 1e-12
_EXP_LINEAR_LIMIT = 14.0
_EXP_SAT_MARGIN = 2.0


def _soft_clamp_exp_arg(
    u: np.ndarray,
    limit: float = _EXP_LINEAR_LIMIT,
    margin: float = _EXP_SAT_MARGIN,
) -> tuple[np.ndarray, np.ndarray]:
    """C^1-smooth clamp: exact identity on |u| <= limit, smooth tanh saturation beyond."""
    u_arr = np.asarray(u, dtype=np.float64)
    abs_u = np.abs(u_arr)
    if not np.any(abs_u > limit):
        return u_arr, np.ones_like(u_arr)
    u_eff = u_arr.copy()
    du_eff = np.ones_like(u_arr)
    over = abs_u > limit
    excess = (abs_u[over] - limit) / margin
    th = np.tanh(excess)
    u_eff[over] = np.sign(u_arr[over]) * (limit + margin * th)
    du_eff[over] = 1.0 - th * th
    return u_eff, du_eff


def _trimmed_elbo(lw_raw: np.ndarray | None, min_finite: int = 16) -> float:
    """Mean finite raw importance log-ratio (variational ELBO estimate)."""
    if lw_raw is None:
        return -float("inf")
    arr = np.asarray(lw_raw, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    return float(np.mean(fin)) if len(fin) >= min_finite else -float("inf")


class MultiParentPulledBackTarget:
    """Block lower-triangular O(d) multi-parent Rao-Blackwell blow-up diffeomorphism."""

    def __init__(
        self,
        base: Any | None,
        spec: dict[str, Any],
        dim: int | None = None,
        *,
        threads: int | str = 1,
    ) -> None:
        self.base = base
        self.dimension = int(base.dimension) if base is not None else int(dim or 0)
        self.spec = spec
        self.threads = threads

    def _moments_and_caches(
        self,
        Xi: np.ndarray,
        *,
        need_caches: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]]:
        sp = self.spec
        ch = sp["children"]
        n = len(Xi)
        prec = np.broadcast_to((sp["w0"] + _PREC_FLOOR)[None, :], (n, len(ch))).copy()
        num = np.broadcast_to(sp["a0"][None, :], (n, len(ch))).copy()
        hm_cols = sp["hm_cols"]
        d_hm = (Xi[:, hm_cols] - sp["hm_q0"][None, :]) if len(hm_cols) > 0 else None

        caches: list[tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]] = []
        for term in sp["parent_terms"]:
            p = term["parent"]
            mask = term["child_positions"]
            al = term["alpha"][None, :]
            cp = term["c_prior"][None, :]
            u_raw = al * Xi[:, p : p + 1]
            u_eff, du_eff = _soft_clamp_exp_arg(u_raw)
            kp = cp * np.exp(u_eff)
            mu_p = term["mu0"][None, :]
            if d_hm is not None and term["hm_M"].shape[1] > 0:
                mu_p = mu_p + d_hm @ term["hm_M"].T
            prec[:, mask] += kp
            num[:, mask] += kp * mu_p
            if need_caches:
                caches.append((term, kp, mu_p, al * du_eff))

        s = 1.0 / np.sqrt(prec)
        mu_post = num / prec
        return s, mu_post, prec, caches

    def forward_map(self, Xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map pulled-back coordinates Xi (n, d) -> (Q (n, d), log_abs_det_jac (n,))."""
        Xi_2d = np.atleast_2d(np.asarray(Xi, dtype=np.float64))
        ch = self.spec["children"]
        if len(ch) == 0:
            return Xi_2d.copy(), np.zeros(len(Xi_2d), dtype=np.float64)
        s, mu_post, _, _ = self._moments_and_caches(Xi_2d, need_caches=False)
        Q = Xi_2d.copy()
        Q[:, ch] = mu_post + s * Xi_2d[:, ch]
        log_jac = np.sum(np.log(s), axis=1)
        return Q, log_jac

    def forward_one(self, xi_1d: np.ndarray) -> tuple[np.ndarray, float]:
        """Map a 1D vector xi (d,) -> (q (d,), log_abs_det_jac)."""
        q2, lj = self.forward_map(np.asarray(xi_1d, dtype=np.float64)[None, :])
        return q2[0], float(lj[0])

    def inverse_map(self, Q: np.ndarray) -> np.ndarray:
        """Exact closed-form O(d) inverse Q -> Xi (since parents and hm_cols are disjoint from children)."""
        Q_arr = np.asarray(Q, dtype=np.float64)
        was_1d = Q_arr.ndim == 1
        Q_2d = np.atleast_2d(Q_arr)
        ch = self.spec["children"]
        if len(ch) == 0:
            return Q_arr.copy()
        s, mu_post, _, _ = self._moments_and_caches(Q_2d, need_caches=False)
        Xi = Q_2d.copy()
        Xi[:, ch] = (Q_2d[:, ch] - mu_post) / s
        return Xi[0] if was_1d else Xi

    def pullback_2d(
        self,
        Xi: np.ndarray,
        lp_q: np.ndarray | None,
        G_q: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray]:
        """Pull back physical (logp, grad_q) evaluated at Q = forward_map(Xi) into Xi-space."""
        Xi_2d = np.atleast_2d(np.asarray(Xi, dtype=np.float64))
        G_2d = np.atleast_2d(np.asarray(G_q, dtype=np.float64))
        ch = self.spec["children"]
        if len(ch) == 0:
            lp_out = np.ascontiguousarray(lp_q, dtype=np.float64) if lp_q is not None else None
            return lp_out, np.ascontiguousarray(G_2d, dtype=np.float64)

        s, mu_post, prec, term_caches = self._moments_and_caches(Xi_2d, need_caches=True)
        assert prec is not None
        log_jac = np.sum(np.log(s), axis=1)
        hm_cols = self.spec["hm_cols"]

        G_xi = G_2d.copy()
        g_ch = G_2d[:, ch]
        xi_ch = Xi_2d[:, ch]

        for term, kp, mu_p, al_eff in term_caches:
            p = term["parent"]
            mask = term["child_positions"]
            prec_m = prec[:, mask]
            s_m = s[:, mask]
            mu_post_m = mu_post[:, mask]
            g_m = g_ch[:, mask]
            lam = kp / prec_m
            dq_dv = al_eff * lam * (mu_p - mu_post_m) - 0.5 * al_eff * lam * (s_m * xi_ch[:, mask])
            dlogjac_dv = np.sum(-0.5 * al_eff * lam, axis=1)
            G_xi[:, p] += np.sum(g_m * dq_dv, axis=1) + dlogjac_dv
            if len(hm_cols) > 0 and term["hm_M"].shape[1] > 0:
                G_xi[:, hm_cols] += (g_m * lam) @ term["hm_M"]

        G_xi[:, ch] = g_ch * s
        lp_out = (
            np.ascontiguousarray(np.asarray(lp_q, dtype=np.float64) + log_jac, dtype=np.float64)
            if lp_q is not None
            else None
        )
        return lp_out, np.ascontiguousarray(G_xi, dtype=np.float64)

    def pullback_grad_1d(
        self,
        xi_1d: np.ndarray,
        lp_q: float | None,
        g_q: np.ndarray,
    ) -> tuple[float | None, np.ndarray]:
        """Pull back a single 1D evaluation (lp_q, g_q) into Xi-space."""
        lp_arr = np.array([lp_q], dtype=np.float64) if lp_q is not None else None
        lp_out, G_out = self.pullback_2d(
            np.asarray(xi_1d, dtype=np.float64)[None, :],
            lp_arr,
            np.asarray(g_q, dtype=np.float64)[None, :],
        )
        return (float(lp_out[0]) if lp_out is not None else None), G_out[0]

    def _eval_base(self, Q: np.ndarray, *, score: bool, strict: bool):
        if hasattr(self.base, "worker_models"):
            return self.base.evaluate(Q, score=score, strict=strict, threads=self.threads)
        return self.base.evaluate(Q, score=score, strict=strict)

    def evaluate(self, Xi: np.ndarray, *, score: bool = True, strict: bool = False):
        """Target evaluation protocol matching StanTarget and custom Python targets."""
        if self.base is None:
            raise RuntimeError("MultiParentPulledBackTarget has no base target bound")
        Xi_2d = np.atleast_2d(np.asarray(Xi, dtype=np.float64))
        ch = self.spec["children"]
        if len(ch) == 0:
            return self._eval_base(Xi_2d, score=score, strict=strict)

        if not score:
            Q, log_jac = self.forward_map(Xi_2d)
            lp = self._eval_base(Q, score=False, strict=strict)
            if isinstance(lp, tuple):
                lp = lp[0]
            return np.ascontiguousarray(np.asarray(lp, dtype=np.float64) + log_jac, dtype=np.float64)

        s, mu_post, prec, term_caches = self._moments_and_caches(Xi_2d, need_caches=True)
        assert prec is not None
        Q = Xi_2d.copy()
        Q[:, ch] = mu_post + s * Xi_2d[:, ch]
        log_jac = np.sum(np.log(s), axis=1)

        lp, G = self._eval_base(Q, score=True, strict=strict)
        lp_arr = np.asarray(lp, dtype=np.float64)
        G_arr = np.asarray(G, dtype=np.float64)
        hm_cols = self.spec["hm_cols"]

        G_xi = G_arr.copy()
        g_ch = G_arr[:, ch]
        xi_ch = Xi_2d[:, ch]
        for term, kp, mu_p, al_eff in term_caches:
            p = term["parent"]
            mask = term["child_positions"]
            prec_m = prec[:, mask]
            s_m = s[:, mask]
            mu_post_m = mu_post[:, mask]
            g_m = g_ch[:, mask]
            lam = kp / prec_m
            dq_dv = al_eff * lam * (mu_p - mu_post_m) - 0.5 * al_eff * lam * (s_m * xi_ch[:, mask])
            dlogjac_dv = np.sum(-0.5 * al_eff * lam, axis=1)
            G_xi[:, p] += np.sum(g_m * dq_dv, axis=1) + dlogjac_dv
            if len(hm_cols) > 0 and term["hm_M"].shape[1] > 0:
                G_xi[:, hm_cols] += (g_m * lam) @ term["hm_M"]

        G_xi[:, ch] = g_ch * s
        bad = ~np.isfinite(lp_arr) | ~np.all(np.isfinite(G_arr), axis=1)
        if np.any(bad):
            G_xi[bad] = np.nan
        return (
            np.ascontiguousarray(lp_arr + log_jac, dtype=np.float64),
            np.ascontiguousarray(G_xi, dtype=np.float64),
        )


def _resolve_block_partition(
    d: int,
    unc_names: Sequence[str] | None,
    groups: Mapping[str, Sequence[int]] | None,
    parent_couplings: Sequence[Mapping[str, Any]] | None,
    *,
    constrained_names: Sequence[str] | None = None,
    conditional_scales: np.ndarray | None = None,
    max_large_blocks: int,
    max_small_candidates: int,
) -> tuple[list[str], dict[str, list[int]], list[int], dict[int, str], list[str]]:
    """Resolve parameter blocks into candidate child blocks (size >= 5) and parent indices (block size <= 8)."""
    labels: list[str]
    if unc_names is not None and len(unc_names) == d:
        labels = [str(nm) for nm in unc_names]
    else:
        labels = [f"x[{i}]" for i in range(d)]

    idx_to_block: dict[int, str] = {}
    blocks: dict[str, list[int]] = {}

    if unc_names is not None and len(unc_names) == d:
        base_names = [str(nm).replace("[", ".").split(".")[0] for nm in unc_names]
        counts = Counter(base_names)
        if len(counts) >= 2:
            for i, b in enumerate(base_names):
                idx_to_block[i] = b
                blocks.setdefault(b, []).append(i)

    if not blocks and groups:
        covered: set[int] = set()
        for gname, idxs in groups.items():
            clean = [int(i) for i in idxs if 0 <= int(i) < d and int(i) not in covered]
            if clean:
                covered.update(clean)
                bkey = str(gname)
                blocks[bkey] = clean
                for i in clean:
                    idx_to_block[i] = bkey
        for i in range(d):
            if i not in covered:
                bkey = f"_s_{i}"
                blocks[bkey] = [i]
                idx_to_block[i] = bkey

    if not blocks and parent_couplings:
        p_set = sorted(
            {
                int(pc["parent_index"])
                for pc in parent_couplings
                if "parent_index" in pc and 0 <= int(pc["parent_index"]) < d
            }
        )
        ch_set = sorted(
            {
                int(c)
                for pc in parent_couplings
                for c in pc.get("children", ())
                if 0 <= int(c) < d and int(c) not in p_set
            }
        )
        if p_set and len(ch_set) >= 5:
            # Separate global hyper-means lumped into parent_couplings["children"] on unnamed targets:
            # a hyper-mean coupled to J children has conditional precision ~J times a single child
            # (conditional_scale < 0.5 * median(conditional_scales[ch_set])).
            if conditional_scales is not None and len(conditional_scales) == d:
                cs_arr = np.asarray(conditional_scales, dtype=np.float64)
                cs_ch = cs_arr[ch_set]
                fin_cs = cs_ch[np.isfinite(cs_ch) & (cs_ch > 0.0)]
                if len(fin_cs) >= 5:
                    med_cs = float(np.median(fin_cs))
                    filtered_ch = [c for c in ch_set if not (np.isfinite(cs_arr[c]) and cs_arr[c] < 0.5 * med_cs)]
                    if len(filtered_ch) >= 5:
                        ch_set = filtered_ch
            blocks["_children"] = ch_set
            for c in ch_set:
                idx_to_block[c] = "_children"
            non_ch = [i for i in range(d) if i not in blocks["_children"]]
            if len(non_ch) <= max_small_candidates:
                for i in non_ch:
                    bkey = f"_p_{i}"
                    blocks[bkey] = [i]
                    idx_to_block[i] = bkey
            else:
                for i in p_set:
                    bkey = f"_p_{i}"
                    blocks[bkey] = [i]
                    idx_to_block[i] = bkey

    if not blocks:
        return [], {}, [], {}, labels

    # Exclude structured coupled-manifold blocks (simplex, sum_to_zero_vector, corr_matrix,
    # cholesky_factor_corr) whose constrained dimension differs from unconstrained dimension:
    # their unconstrained Helmert/stick-breaking coordinates mix elements with dense off-diagonal
    # likelihood curvature rather than diagonal separable random effects.
    coupled_manifold_blocks: set[str] = set()
    if constrained_names is not None and unc_names is not None and len(unc_names) == d:
        con_counts = Counter(str(nm).replace("[", ".").split(".")[0] for nm in constrained_names)
        for b, idxs in blocks.items():
            if b in con_counts and con_counts[b] != len(idxs):
                coupled_manifold_blocks.add(b)

    cand_large = [
        b
        for b, idxs in blocks.items()
        if len(idxs) >= 5 and b not in coupled_manifold_blocks
    ]
    if len(cand_large) > max_large_blocks:
        cand_large.sort(key=lambda b: (-len(blocks[b]), b))
        cand_large = cand_large[:max_large_blocks]
    large_blocks = sorted(cand_large)
    block_indices = {b: blocks[b] for b in large_blocks}

    max_large_len = max((len(block_indices[b]) for b in large_blocks), default=0)
    raw_small = [
        i
        for i in range(d)
        if i in idx_to_block
        and idx_to_block[i] not in coupled_manifold_blocks
        and len(blocks[idx_to_block[i]]) <= 8
        and len(blocks[idx_to_block[i]]) < max_large_len
    ]
    if len(raw_small) > max_small_candidates:
        pc_parents = {
            int(pc["parent_index"])
            for pc in (parent_couplings or ())
            if "parent_index" in pc
        }
        raw_small.sort(key=lambda i: (0 if i in pc_parents else 1, len(blocks[idx_to_block[i]]), i))
        raw_small = sorted(raw_small[:max_small_candidates])

    return large_blocks, block_indices, raw_small, idx_to_block, labels


def discover_perblock_multiparent_blowup(
    eval_batch_rows_fn: Callable[[np.ndarray], np.ndarray],
    d: int,
    unc_names: Sequence[str] | None = None,
    *,
    constrained_names: Sequence[str] | None = None,
    eval_p0_rows_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    parent_couplings: Sequence[Mapping[str, Any]] | None = None,
    conditional_scales: np.ndarray | None = None,
    base_point: np.ndarray | None = None,
    max_large_blocks: int = 10,
    max_small_candidates: int = 24,
) -> dict[str, Any]:
    """Discover additive exponential precision parents per parameter block on full-batch or shared mini-batch.

    When ``eval_p0_rows_fn`` is provided on a ``MiniBatchTarget``, all parent/hyper-mean differences
    run on a single shared mini-batch via ``eval_batch_rows_fn`` (where batch likelihood curvature
    and score noise cancel identically), while only the ``1 + 2 * len(large_blocks)`` baseline rows
    are evaluated on a stratified multi-batch subsample via ``eval_p0_rows_fn`` to estimate ``(w0, a0)``.
    """
    large_blocks, block_indices, small_idx, idx_to_block, labels = _resolve_block_partition(
        d,
        unc_names,
        groups,
        parent_couplings,
        constrained_names=constrained_names,
        conditional_scales=conditional_scales,
        max_large_blocks=max_large_blocks,
        max_small_candidates=max_small_candidates,
    )
    if not large_blocks or not small_idx:
        return {"children": []}

    large_idx = sorted(i for b in large_blocks for i in block_indices[b])
    g2l = {g_i: pos for pos, g_i in enumerate(large_idx)}
    lpos_block_size = np.array(
        [len(block_indices[idx_to_block[g_i]]) for g_i in large_idx],
        dtype=np.int64,
    )

    if base_point is None:
        base = np.zeros(d, dtype=np.float64)
    else:
        bp = np.asarray(base_point, dtype=np.float64).reshape(d)
        base = np.where(np.isfinite(bp), np.clip(bp, -6.0, 6.0), 0.0)
    base[large_idx] = 0.0
    h = 0.10

    p0_rows = [base.copy()]
    for b in large_blocks:
        rp = base.copy()
        rp[block_indices[b]] = +h
        rm = base.copy()
        rm[block_indices[b]] = -h
        p0_rows.extend([rp, rm])
    G0_all = np.asarray(eval_batch_rows_fn(np.stack(p0_rows)), dtype=np.float64)
    if G0_all.shape != (len(p0_rows), d) or not np.all(np.isfinite(G0_all[:, large_idx])):
        return {"children": []}

    g_v0 = G0_all[0, large_idx]
    H_v0 = np.zeros(len(large_idx), dtype=np.float64)
    for kb, b in enumerate(large_blocks):
        b_idx = block_indices[b]
        l_pos = [g2l[i] for i in b_idx]
        H_v0[l_pos] = -(G0_all[1 + 2 * kb, b_idx] - G0_all[2 + 2 * kb, b_idx]) / (2.0 * h)

    stride_per_dv = 1 + 2 * len(large_blocks)
    probe_rows = []
    for p in small_idx:
        for dv in (-1.0, +1.0):
            r0 = base.copy()
            r0[p] += dv
            probe_rows.append(r0)
            for b in large_blocks:
                rp = r0.copy()
                rp[block_indices[b]] = +h
                rm = r0.copy()
                rm[block_indices[b]] = -h
                probe_rows.extend([rp, rm])
    G_all = np.asarray(eval_batch_rows_fn(np.stack(probe_rows)), dtype=np.float64)
    if G_all.shape != (len(probe_rows), d):
        return {"children": []}

    raw_terms: list[dict[str, Any]] = []
    active_lpos: set[int] = set()
    for kp_i, p in enumerate(small_idx):
        p_block = idx_to_block[p]
        p_bsize = len(block_indices[p_block]) if p_block in block_indices else 1
        sub_m = G_all[(2 * kp_i) * stride_per_dv : (2 * kp_i + 1) * stride_per_dv]
        sub_p = G_all[(2 * kp_i + 1) * stride_per_dv : (2 * kp_i + 2) * stride_per_dv]
        if not (np.all(np.isfinite(sub_m[:, large_idx])) and np.all(np.isfinite(sub_p[:, large_idx]))):
            continue
        g_vp = sub_p[0, large_idx]
        H_vm = np.zeros(len(large_idx), dtype=np.float64)
        H_vp = np.zeros(len(large_idx), dtype=np.float64)
        for kb, b in enumerate(large_blocks):
            b_idx = block_indices[b]
            l_pos = [g2l[i] for i in b_idx]
            H_vm[l_pos] = -(sub_m[1 + 2 * kb, b_idx] - sub_m[2 + 2 * kb, b_idx]) / (2.0 * h)
            H_vp[l_pos] = -(sub_p[1 + 2 * kb, b_idx] - sub_p[2 + 2 * kb, b_idx]) / (2.0 * h)

        dp = H_vp - H_v0
        dm = H_v0 - H_vm
        # Enforce strict DAG ordering (child block strictly larger than parent block) + monotone curvature.
        ok = (lpos_block_size > p_bsize) & (dp * dm > 1e-6) & (np.abs(dp - dm) > 1e-4)
        pos_list: list[int] = []
        al_list: list[float] = []
        cp_list: list[float] = []
        b0_list: list[float] = []
        for lpos in np.where(ok)[0]:
            rat = float(dp[lpos] / dm[lpos])
            if not (math.exp(-2.5) <= rat <= math.exp(2.5)):
                continue
            al = math.log(rat)
            snapped = None
            for snap in (-2.0, -1.0, 1.0, 2.0):
                if abs(al - snap) < 0.15:
                    snapped = snap
                    break
            if snapped is None:
                continue
            c0 = float(dp[lpos] / (math.exp(snapped) - 1.0))
            if c0 <= 1e-5:
                continue
            b0 = float((g_vp[lpos] - g_v0[lpos]) / (math.exp(snapped) - 1.0))
            pos_list.append(int(lpos))
            al_list.append(snapped)
            cp_list.append(c0 * math.exp(-snapped * float(base[p])))
            b0_list.append(b0)
        if len(pos_list) >= 4:
            active_lpos.update(pos_list)
            raw_terms.append(
                {
                    "parent": int(p),
                    "parent_name": labels[p],
                    "lpos": pos_list,
                    "alpha": np.asarray(al_list, dtype=np.float64),
                    "c_prior": np.asarray(cp_list, dtype=np.float64),
                    "b_at_v0": np.asarray(b0_list, dtype=np.float64),
                }
            )

    if not active_lpos:
        return {"children": []}

    parent_set = {t["parent"] for t in raw_terms}
    # Ensure children and parents are strictly disjoint even if blocks had nested sizes.
    sorted_lpos = sorted(lp_i for lp_i in active_lpos if large_idx[lp_i] not in parent_set)
    if len(sorted_lpos) < 4:
        return {"children": []}

    lpos_to_cpos = {lp_i: ci for ci, lp_i in enumerate(sorted_lpos)}
    children = [large_idx[lp_i] for lp_i in sorted_lpos]
    child_set = set(children)
    hm_cols = [i for i in small_idx if i not in parent_set and i not in child_set]

    hm_d2: dict[int, np.ndarray] = {}
    if hm_cols:
        eps_m = 0.25
        rows_hm = []
        for m_i in hm_cols:
            r = base.copy()
            r[m_i] += eps_m
            rows_hm.append(r)
        G_hm0 = np.asarray(eval_batch_rows_fn(np.stack(rows_hm)), dtype=np.float64)
        if G_hm0.shape == (len(hm_cols), d) and np.all(np.isfinite(G_hm0[:, children])):
            dg_dm_v0 = (G_hm0[:, children] - G0_all[0, children][None, :]) / eps_m
            for t_idx, term in enumerate(raw_terms):
                p = term["parent"]
                r_p0 = base.copy()
                r_p0[p] += 0.7
                rows_phm = [r_p0]
                for m_i in hm_cols:
                    r = r_p0.copy()
                    r[m_i] += eps_m
                    rows_phm.append(r)
                G_phm = np.asarray(eval_batch_rows_fn(np.stack(rows_phm)), dtype=np.float64)
                if G_phm.shape == (1 + len(hm_cols), d) and np.all(np.isfinite(G_phm[:, children])):
                    dg_dm_vp = (G_phm[1:, children] - G_phm[0, children][None, :]) / eps_m
                    hm_d2[t_idx] = dg_dm_vp - dg_dm_v0
                else:
                    hm_cols = []
                    hm_d2.clear()
                    break
        else:
            hm_cols = []

    w0_base_H = H_v0
    a0_base_g = g_v0
    if eval_p0_rows_fn is not None:
        G0_cov = np.asarray(eval_p0_rows_fn(np.stack(p0_rows)), dtype=np.float64)
        if G0_cov.shape == (len(p0_rows), d) and np.all(np.isfinite(G0_cov[:, large_idx])):
            a0_base_g = G0_cov[0, large_idx]
            H_cov = np.zeros(len(large_idx), dtype=np.float64)
            for kb, b in enumerate(large_blocks):
                b_idx = block_indices[b]
                l_pos = [g2l[i] for i in b_idx]
                H_cov[l_pos] = -(G0_cov[1 + 2 * kb, b_idx] - G0_cov[2 + 2 * kb, b_idx]) / (2.0 * h)
            w0_base_H = H_cov

    w0 = w0_base_H[sorted_lpos].copy()
    a0 = a0_base_g[sorted_lpos].copy()
    parent_terms: list[dict[str, Any]] = []
    for t_idx, term in enumerate(raw_terms):
        keep_mask = [lp_i in lpos_to_cpos for lp_i in term["lpos"]]
        if sum(keep_mask) < 4:
            continue
        k_arr = np.asarray(keep_mask, dtype=bool)
        p = term["parent"]
        cpos = [lpos_to_cpos[lp_i] for lp_i, ok_k in zip(term["lpos"], keep_mask) if ok_k]
        al = term["alpha"][k_arr]
        cp = term["c_prior"][k_arr]
        c_v0 = cp * np.exp(al * float(base[p]))
        b0 = term["b_at_v0"][k_arr]
        w0[cpos] -= c_v0
        a0[cpos] -= b0
        mu0 = b0 / np.maximum(c_v0, 1e-8)

        if hm_cols and t_idx in hm_d2:
            diff_mat = hm_d2[t_idx][:, cpos]
            denom = c_v0[None, :] * (np.exp(0.7 * al)[None, :] - 1.0)
            M_p = (diff_mat / denom).T
            M_p = np.where(np.isfinite(M_p) & (np.abs(M_p) > 0.05), M_p, 0.0)
        else:
            M_p = np.zeros((len(cpos), 0), dtype=np.float64)

        parent_terms.append(
            {
                "parent": p,
                "parent_name": term["parent_name"],
                "child_positions": cpos,
                "alpha": al,
                "c_prior": cp,
                "mu0": mu0,
                "hm_M": M_p,
            }
        )

    if not parent_terms:
        return {"children": []}

    return {
        "children": children,
        "w0": np.maximum(w0, 0.0),
        "a0": a0,
        "hm_cols": hm_cols,
        "hm_q0": base[hm_cols].copy() if hm_cols else np.zeros(0, dtype=np.float64),
        "parent_terms": parent_terms,
    }
