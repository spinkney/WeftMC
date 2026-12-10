"""Batch BridgeStan access, custom Python target callbacks, and native kernel bindings."""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import numpy as np

from ._native import library_path

P = ct.c_void_p
I = ct.c_int
B = ct.c_bool
U64 = ct.c_uint64
DOUBLE = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
INT32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")

WEFT_EVAL_CB = ct.CFUNCTYPE(
    ct.c_int,
    ct.c_void_p,
    ct.c_int,
    ct.c_int,
    ct.POINTER(ct.c_double),
    ct.c_int,
    ct.POINTER(ct.c_double),
    ct.POINTER(ct.c_double),
    ct.c_char_p,
    ct.c_size_t,
)


class WeftPrepareConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("transport_mode", I),
        ("preserve_basin", I),
        ("pilot_iterations", I),
        ("pilot_refinements", I),
        ("pilot_paths", I),
        ("pilot_rank", I),
        ("pilot_probes", I),
        ("pilot_fit_budget", I),
        ("transport_rank", I),
        ("direction_pairs", I),
        ("objective_pairs", I),
        ("transport_steps", I),
        ("iterations_per_step", I),
        ("holdout_pairs", I),
        ("transport_fit_budget", I),
        ("tau", ct.c_double),
        ("enable_hierarchical", I),
    ]


class WeftNutsConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("warmup", I),
        ("draws", I),
        ("max_depth", I),
        ("min_size", I),
        ("step_size", ct.c_double),
        ("gamma", ct.c_double),
        ("step_jitter", ct.c_double),
        ("target_fidelity", ct.c_double),
        ("start_policy", I),
        ("step_guard", I),
        ("root_cache", I),
        ("lean_brackets", I),
        ("recovery_windows", I),
        ("refusal_flag", I),
    ]


class WeftEvalCounts(ct.Structure):
    _fields_ = [
        ("grad_calls", U64),
        ("lp_calls", U64),
        ("invalid_calls", U64),
    ]


class WeftSteinViConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("rank", I),
        ("lbfgs_iterations", I),
        ("lbfgs_history", I),
        ("stein_passes", I),
        ("holdout_pairs", I),
        ("direction_pairs", I),
        ("fit_budget", I),
        ("preserve_basin", I),
        ("transport_mode", I),
        ("transport_rank", I),
        ("transport_steps", I),
        ("transport_iterations", I),
        ("objective_pairs", I),
        ("tau", ct.c_double),
        ("enable_hierarchical", I),
    ]


class WeftGistConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("warmup", I),
        ("draws", I),
        ("max_level", I),
        ("sweeps_per_draw", I),
        ("macro_interval", ct.c_double),
        ("interval_jitter", ct.c_double),
        ("energy_scale", ct.c_double),
        ("stop_tolerance", ct.c_double),
        ("work_penalty", ct.c_double),
        ("uniform_mixture", ct.c_double),
        ("momentum_refresh", ct.c_double),
        ("selector_mode", I),
        ("start_policy", I),
    ]


class WeftWarmupRefitConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("burst_steps", I),
        ("start_policy", I),
        ("allow_woodbury", I),
    ]


class WeftViRefineConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("chains", I),
        ("warmup", I),
        ("draws_per_chain", I),
        ("max_depth", I),
        ("target_fidelity", ct.c_double),
        ("recovery_windows", I),
        ("diagonal_frame", I),
    ]


class WeftEnsembleNutsConfig(ct.Structure):
    _fields_ = [
        ("seed", U64),
        ("chains", I),
        ("warmup", I),
        ("draws_per_chain", I),
        ("max_depth", I),
        ("min_size", I),
        ("step_size", ct.c_double),
        ("gamma", ct.c_double),
        ("step_jitter", ct.c_double),
        ("target_fidelity", ct.c_double),
        ("start_policy", I),
        ("step_guard", I),
    ]


class WeftBlowupSpec(ct.Structure):
    _fields_ = [
        ("n_children", I),
        ("children", ct.POINTER(ct.c_int)),
        ("w0", ct.POINTER(ct.c_double)),
        ("a0", ct.POINTER(ct.c_double)),
        ("n_hm", I),
        ("hm_cols", ct.POINTER(ct.c_int)),
        ("hm_q0", ct.POINTER(ct.c_double)),
        ("n_terms", I),
        ("term_parents", ct.POINTER(ct.c_int)),
        ("term_offsets", ct.POINTER(ct.c_int)),
        ("term_child_pos", ct.POINTER(ct.c_int)),
        ("term_alpha", ct.POINTER(ct.c_double)),
        ("term_c_prior", ct.POINTER(ct.c_double)),
        ("term_mu0", ct.POINTER(ct.c_double)),
        ("term_has_hm", ct.POINTER(ct.c_int)),
        ("term_hm_M", ct.POINTER(ct.c_double)),
    ]


class PackedBlowupSpec:
    """Pins contiguous NumPy buffers backing a WeftBlowupSpec C struct."""

    def __init__(self, spec: dict):
        self._children = np.ascontiguousarray(spec["children"], dtype=np.int32)
        self._w0 = np.ascontiguousarray(spec["w0"], dtype=np.float64)
        self._a0 = np.ascontiguousarray(spec["a0"], dtype=np.float64)
        self._hm_cols = np.ascontiguousarray(spec["hm_cols"], dtype=np.int32)
        self._hm_q0 = np.ascontiguousarray(spec["hm_q0"], dtype=np.float64)
        n_ch = int(len(self._children))
        n_hm = int(len(self._hm_cols))
        terms = list(spec.get("parent_terms", ()))
        n_terms = len(terms)

        self._term_parents = np.array([int(t["parent"]) for t in terms], dtype=np.int32)
        offsets = [0]
        cpos_parts: list[np.ndarray] = []
        alpha_parts: list[np.ndarray] = []
        cp_parts: list[np.ndarray] = []
        mu0_parts: list[np.ndarray] = []
        has_hm = np.zeros(n_terms, dtype=np.int32)
        hm_parts: list[np.ndarray] = []
        for idx, t in enumerate(terms):
            cp_idx = np.ascontiguousarray(t["child_positions"], dtype=np.int32).ravel()
            mt = int(len(cp_idx))
            offsets.append(offsets[-1] + mt)
            cpos_parts.append(cp_idx)
            alpha_parts.append(np.ascontiguousarray(t["alpha"], dtype=np.float64).ravel())
            cp_parts.append(np.ascontiguousarray(t["c_prior"], dtype=np.float64).ravel())
            mu0_parts.append(np.ascontiguousarray(t["mu0"], dtype=np.float64).ravel())
            if n_hm > 0:
                hm_mat = np.ascontiguousarray(t["hm_M"], dtype=np.float64)
                if hm_mat.ndim == 2 and hm_mat.shape == (mt, n_hm):
                    has_hm[idx] = 1
                    hm_parts.append(hm_mat.ravel())
                else:
                    hm_parts.append(np.zeros(mt * n_hm, dtype=np.float64))

        self._term_offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self._term_child_pos = (
            np.ascontiguousarray(np.concatenate(cpos_parts), dtype=np.int32)
            if cpos_parts
            else np.empty(0, dtype=np.int32)
        )
        self._term_alpha = (
            np.ascontiguousarray(np.concatenate(alpha_parts), dtype=np.float64)
            if alpha_parts
            else np.empty(0, dtype=np.float64)
        )
        self._term_c_prior = (
            np.ascontiguousarray(np.concatenate(cp_parts), dtype=np.float64)
            if cp_parts
            else np.empty(0, dtype=np.float64)
        )
        self._term_mu0 = (
            np.ascontiguousarray(np.concatenate(mu0_parts), dtype=np.float64)
            if mu0_parts
            else np.empty(0, dtype=np.float64)
        )
        self._term_has_hm = np.ascontiguousarray(has_hm, dtype=np.int32)
        self._term_hm_M = (
            np.ascontiguousarray(np.concatenate(hm_parts), dtype=np.float64)
            if hm_parts
            else np.empty(0, dtype=np.float64)
        )

        i_ptr = ct.POINTER(ct.c_int)
        d_ptr = ct.POINTER(ct.c_double)
        self.struct = WeftBlowupSpec(
            n_children=n_ch,
            children=self._children.ctypes.data_as(i_ptr) if n_ch > 0 else None,
            w0=self._w0.ctypes.data_as(d_ptr) if n_ch > 0 else None,
            a0=self._a0.ctypes.data_as(d_ptr) if n_ch > 0 else None,
            n_hm=n_hm,
            hm_cols=self._hm_cols.ctypes.data_as(i_ptr) if n_hm > 0 else None,
            hm_q0=self._hm_q0.ctypes.data_as(d_ptr) if n_hm > 0 else None,
            n_terms=n_terms,
            term_parents=self._term_parents.ctypes.data_as(i_ptr) if n_terms > 0 else None,
            term_offsets=self._term_offsets.ctypes.data_as(i_ptr) if n_terms > 0 else None,
            term_child_pos=self._term_child_pos.ctypes.data_as(i_ptr) if len(self._term_child_pos) > 0 else None,
            term_alpha=self._term_alpha.ctypes.data_as(d_ptr) if len(self._term_alpha) > 0 else None,
            term_c_prior=self._term_c_prior.ctypes.data_as(d_ptr) if len(self._term_c_prior) > 0 else None,
            term_mu0=self._term_mu0.ctypes.data_as(d_ptr) if len(self._term_mu0) > 0 else None,
            term_has_hm=self._term_has_hm.ctypes.data_as(i_ptr) if n_terms > 0 else None,
            term_hm_M=self._term_hm_M.ctypes.data_as(d_ptr) if len(self._term_hm_M) > 0 else None,
        )

    def byref(self):
        return ct.byref(self.struct)


class WeftEblSpec(ct.Structure):
    _fields_ = [
        ("dim", I),
        ("g_dim", I),
        ("globals", ct.POINTER(ct.c_int)),
        ("n_blocks", I),
        ("block_offsets", ct.POINTER(ct.c_int)),
        ("block_indices", ct.POINTER(ct.c_int)),
    ]


class PackedEblSpec:
    """Pins contiguous NumPy buffers backing a WeftEblSpec C struct."""

    def __init__(self, dim: int, globals_list, blocks):
        self.dim = int(dim)
        self._globals = np.ascontiguousarray(globals_list, dtype=np.int32).ravel()
        self.g_dim = int(len(self._globals))
        offsets = [0]
        idx_parts: list[np.ndarray] = []
        l_offsets = [0]
        for b in blocks:
            arr = np.ascontiguousarray(b, dtype=np.int32).ravel()
            m = int(len(arr))
            offsets.append(offsets[-1] + m)
            l_offsets.append(l_offsets[-1] + m * m)
            idx_parts.append(arr)
        self.n_blocks = len(blocks)
        self.d_local = offsets[-1]
        self.L_offsets = l_offsets
        self.total_L_elems = l_offsets[-1]
        self._block_offsets = np.ascontiguousarray(offsets, dtype=np.int32)
        self._block_indices = (
            np.ascontiguousarray(np.concatenate(idx_parts), dtype=np.int32)
            if idx_parts
            else np.empty(0, dtype=np.int32)
        )
        i_ptr = ct.POINTER(ct.c_int)
        self.struct = WeftEblSpec(
            dim=self.dim,
            g_dim=self.g_dim,
            globals=self._globals.ctypes.data_as(i_ptr) if self.g_dim > 0 else None,
            n_blocks=self.n_blocks,
            block_offsets=self._block_offsets.ctypes.data_as(i_ptr),
            block_indices=self._block_indices.ctypes.data_as(i_ptr),
        )

    def byref(self):
        return ct.byref(self.struct)


def resolve_threads(threads: int | str = "auto") -> int:
    """Resolve thread count from 'auto', 'max', or an explicit positive integer."""
    if isinstance(threads, str):
        if threads not in ("auto", "max"):
            raise ValueError("threads must be 'auto', 'max', or a positive integer")
        for env_key in ("WEFTMC_THREADS", "STAN_NUM_THREADS"):
            raw = os.environ.get(env_key)
            if raw is not None:
                val = int(raw)
                if val >= 1:
                    return val
        cpu = os.cpu_count() or 1
        if threads == "max":
            return max(1, cpu)
        return max(1, min(cpu, 4))
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or int(threads) < 1:
        raise ValueError("threads must be 'auto', 'max', or a positive integer")
    return int(threads)


@lru_cache(maxsize=4)
def _cached_batch(resolved: str):
    lib = ct.CDLL(resolved)
    lib.batch_logp.argtypes = [P, P, P, P, I, I, DOUBLE, DOUBLE, P, B, P, ct.c_size_t]
    lib.batch_logp.restype = I
    lib.batch_transform.argtypes = [P, P, P, P, B, B, B, P, I, I, I, DOUBLE, DOUBLE, P, ct.c_size_t]
    lib.batch_transform.restype = I
    lib.select_path.argtypes = [I, ct.c_double, DOUBLE, DOUBLE, DOUBLE, INT32]
    lib.select_path.restype = None
    lib.write_draws_csv.argtypes = [ct.c_char_p, ct.c_char_p, I, I, DOUBLE]
    lib.write_draws_csv.restype = I
    return lib


def load_batch(path=None):
    libpath = Path(path) if path is not None else library_path("batch")
    return _cached_batch(str(libpath.resolve()))


@lru_cache(maxsize=4)
def _cached_kernel(resolved: str):
    lib = ct.CDLL(resolved)

    lib.weft_prepare_stan.argtypes = [
        P, P, P, P, I, I, DOUBLE, P,
        ct.POINTER(WeftPrepareConfig), ct.POINTER(P), ct.POINTER(WeftEvalCounts),
        P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_prepare_stan.restype = I

    lib.weft_prepare_callback.argtypes = [
        WEFT_EVAL_CB, P, I, DOUBLE, P,
        ct.POINTER(WeftPrepareConfig), ct.POINTER(P), ct.POINTER(WeftEvalCounts),
        P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_prepare_callback.restype = I

    lib.weft_free_plan.argtypes = [P]
    lib.weft_free_plan.restype = None

    lib.weft_fit_stein_vi_stan.argtypes = [
        I, ct.POINTER(P), P, P, P, I, I, DOUBLE, P,
        ct.POINTER(WeftSteinViConfig), ct.POINTER(P), ct.POINTER(WeftEvalCounts),
        P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_fit_stein_vi_stan.restype = I

    lib.weft_fit_stein_vi_callback.argtypes = [
        WEFT_EVAL_CB, P, I, I, DOUBLE, P,
        ct.POINTER(WeftSteinViConfig), ct.POINTER(P), ct.POINTER(WeftEvalCounts),
        P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_fit_stein_vi_callback.restype = I

    lib.weft_plan_get_stein_summary.argtypes = [
        P, I, I, ct.POINTER(I),
        DOUBLE, DOUBLE, P, P, DOUBLE, DOUBLE, DOUBLE, DOUBLE,
        P, ct.c_size_t,
    ]
    lib.weft_plan_get_stein_summary.restype = I

    lib.weft_eval_latent_stan_mt.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I, I, I,
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_eval_latent_stan_mt.restype = I

    lib.weft_plan_get_starts.argtypes = [P, I, DOUBLE, DOUBLE, P, ct.c_size_t]
    lib.weft_plan_get_starts.restype = I

    lib.weft_plan_forward.argtypes = [P, I, I, DOUBLE, DOUBLE, P, ct.c_size_t]
    lib.weft_plan_forward.restype = I

    lib.weft_plan_inverse.argtypes = [P, I, I, DOUBLE, DOUBLE, P, ct.c_size_t]
    lib.weft_plan_inverse.restype = I

    lib.weft_evaluate_latent_stan.argtypes = [
        P, P, P, P, P, I, I, I,
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_evaluate_latent_stan.restype = I

    lib.weft_evaluate_latent_callback.argtypes = [
        P, WEFT_EVAL_CB, P, I, I,
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_evaluate_latent_callback.restype = I

    lib.weft_sample_nuts_stan.argtypes = [
        P, P, P, P, P, I, DOUBLE,
        ct.POINTER(WeftNutsConfig), DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_nuts_stan.restype = I

    lib.weft_sample_nuts_callback.argtypes = [
        P, WEFT_EVAL_CB, P, DOUBLE,
        ct.POINTER(WeftNutsConfig), DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_nuts_callback.restype = I

    # Direct transport and objective test bindings
    lib.weft_create_low_rank_plan.argtypes = [
        I, I, DOUBLE, DOUBLE, P, P, I, P, I, P, ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_low_rank_plan.restype = I

    lib.weft_create_hierarchical_plan.argtypes = [
        I, I, DOUBLE, DOUBLE, P, P, I, INT32, I, INT32, I, DOUBLE, ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_hierarchical_plan.restype = I

    lib.weft_plan_jacobian_ops.argtypes = [
        P, I, DOUBLE, DOUBLE,
        ct.POINTER(ct.c_double), DOUBLE, DOUBLE,
        P, ct.c_size_t,
    ]
    lib.weft_plan_jacobian_ops.restype = I

    lib.weft_eval_low_rank_objective_callback.argtypes = [
        WEFT_EVAL_CB, P, I, I,
        DOUBLE, DOUBLE, P, P, I, P, I, DOUBLE, DOUBLE,
        I, U64, ct.c_double,
        ct.POINTER(ct.c_double), DOUBLE, P, ct.c_size_t,
    ]
    lib.weft_eval_low_rank_objective_callback.restype = I

    lib.weft_eval_hierarchical_objective_callback.argtypes = [
        WEFT_EVAL_CB, P, I, I,
        DOUBLE, DOUBLE, P, P, I, INT32, I, INT32, I, DOUBLE, DOUBLE,
        I, U64, ct.c_double, ct.c_double,
        ct.POINTER(ct.c_double), DOUBLE, P, ct.c_size_t,
    ]
    lib.weft_eval_hierarchical_objective_callback.restype = I

    lib.weft_warmup_refit_stan.argtypes = [
        P, P, P, P, P, I, DOUBLE,
        ct.POINTER(WeftWarmupRefitConfig), ct.POINTER(P), DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_warmup_refit_stan.restype = I

    lib.weft_warmup_refit_callback.argtypes = [
        P, WEFT_EVAL_CB, P, DOUBLE,
        ct.POINTER(WeftWarmupRefitConfig), ct.POINTER(P), DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_warmup_refit_callback.restype = I

    lib.weft_refit_trajectory_plan.argtypes = [
        P, I, I, DOUBLE, DOUBLE, I,
        ct.POINTER(P), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_refit_trajectory_plan.restype = I

    lib.weft_sample_gist_stan.argtypes = [
        P, P, P, P, P, I, DOUBLE,
        ct.POINTER(WeftGistConfig), DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_gist_stan.restype = I

    lib.weft_sample_gist_callback.argtypes = [
        P, WEFT_EVAL_CB, P, DOUBLE,
        ct.POINTER(WeftGistConfig), DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_gist_callback.restype = I

    lib.weft_create_woodbury_plan.argtypes = [
        I, I, DOUBLE, DOUBLE, P, P,
        I, INT32, I, INT32,
        DOUBLE, I, P, DOUBLE,
        I, DOUBLE,
        ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_woodbury_plan.restype = I

    lib.weft_woodbury_capacitance_cholesky.argtypes = [
        P, I, DOUBLE, I, DOUBLE, P, ct.c_size_t,
    ]
    lib.weft_woodbury_capacitance_cholesky.restype = I

    lib.weft_gist_involution_check_callback.argtypes = [
        WEFT_EVAL_CB, P, I,
        DOUBLE, DOUBLE, I, ct.c_double,
        DOUBLE, DOUBLE,
        ct.POINTER(ct.c_double), ct.POINTER(ct.c_double),
        ct.POINTER(I), ct.POINTER(I),
        P, ct.c_size_t,
    ]
    lib.weft_gist_involution_check_callback.restype = I

    lib.weft_refine_vi_stan.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I,
        DOUBLE, ct.POINTER(WeftViRefineConfig),
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_refine_vi_stan.restype = I

    lib.weft_refine_vi_callback.argtypes = [
        P, WEFT_EVAL_CB, P,
        DOUBLE, ct.POINTER(WeftViRefineConfig),
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_refine_vi_callback.restype = I

    lib.weft_clone_plan.argtypes = [P, ct.POINTER(P), P, ct.c_size_t]
    lib.weft_clone_plan.restype = I

    lib.weft_sample_ensemble_nuts_stan.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I,
        DOUBLE, ct.POINTER(WeftEnsembleNutsConfig),
        DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_ensemble_nuts_stan.restype = I

    lib.weft_sample_ensemble_nuts_callback.argtypes = [
        P, WEFT_EVAL_CB, P,
        DOUBLE, ct.POINTER(WeftEnsembleNutsConfig),
        DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_sample_ensemble_nuts_callback.restype = I

    lib.weft_plan_atlas_size.argtypes = [P]
    lib.weft_plan_atlas_size.restype = I

    lib.weft_plan_atlas_elbos.argtypes = [P, I, DOUBLE, P, ct.c_size_t]
    lib.weft_plan_atlas_elbos.restype = I

    lib.weft_plan_atlas_forward.argtypes = [
        P, I, I, DOUBLE, INT32, DOUBLE, P, ct.c_size_t,
    ]
    lib.weft_plan_atlas_forward.restype = I

    lib.weft_eval_atlas_stan_mt.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I, I, I, I,
        DOUBLE, INT32, DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_eval_atlas_stan_mt.restype = I

    lib.weft_eval_atlas_callback.argtypes = [
        P, WEFT_EVAL_CB, P, I, I, I, I,
        DOUBLE, INT32, DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_eval_atlas_callback.restype = I

    lib.weft_create_projective_blowup_plan.argtypes = [
        I, I, DOUBLE, DOUBLE, P, P, I, INT32, I, INT32, I, DOUBLE, ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_projective_blowup_plan.restype = I

    lib.weft_create_normal_crossing_plan.argtypes = [
        I, I, DOUBLE, DOUBLE, P, P, I, DOUBLE, ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_normal_crossing_plan.restype = I

    lib.weft_create_composed_plan.argtypes = [
        P, I, I, DOUBLE, ct.POINTER(P), P, ct.c_size_t,
    ]
    lib.weft_create_composed_plan.restype = I

    lib.weft_eval_blowup_map.argtypes = [
        I, ct.POINTER(WeftBlowupSpec), I, DOUBLE, P, P, P, P, P, ct.c_size_t,
    ]
    lib.weft_eval_blowup_map.restype = I

    lib.weft_fit_stein_vi_stan_blowup.argtypes = [
        I, ct.POINTER(P), P, P, P, I, I, ct.POINTER(WeftBlowupSpec), DOUBLE, P,
        ct.POINTER(WeftSteinViConfig), ct.POINTER(P), ct.POINTER(WeftEvalCounts),
        P, ct.c_size_t, P, ct.c_size_t,
    ]
    lib.weft_fit_stein_vi_stan_blowup.restype = I

    lib.weft_eval_latent_stan_blowup_mt.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I, ct.POINTER(WeftBlowupSpec), I, I,
        DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_eval_latent_stan_blowup_mt.restype = I

    lib.weft_eval_atlas_stan_blowup_mt.argtypes = [
        P, I, ct.POINTER(P), P, P, P, I, ct.POINTER(WeftBlowupSpec), I, I, I,
        DOUBLE, INT32, DOUBLE, DOUBLE, DOUBLE,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_eval_atlas_stan_blowup_mt.restype = I

    lib.weft_ebl_eval_marginal_batch_stan.argtypes = [
        I, ct.POINTER(P), P, P, P, I, ct.POINTER(WeftEblSpec),
        I, P, DOUBLE, I, I, ct.c_double, ct.c_double,
        P, P, P, P, P, P, P,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_ebl_eval_marginal_batch_stan.restype = I

    lib.weft_ebl_eval_cond_draws_stan.argtypes = [
        I, ct.POINTER(P), P, P, P, I, ct.POINTER(WeftEblSpec),
        I, I, DOUBLE, DOUBLE, DOUBLE, I,
        DOUBLE, DOUBLE, P,
        ct.POINTER(WeftEvalCounts), P, ct.c_size_t,
    ]
    lib.weft_ebl_eval_cond_draws_stan.restype = I

    return lib


def load_kernel(path=None):
    libpath = Path(path) if path is not None else library_path("kernel")
    return _cached_kernel(str(libpath.resolve()))


class NativePlan:
    """RAII wrapper around an opaque WeftPlan pointer owned by weftmc._native.kernel."""

    def __init__(self, kernel_lib, ptr: int, dimension: int, diagnostics: dict):
        self._lib = kernel_lib
        self._ptr = ct.c_void_p(ptr)
        self.dimension = dimension
        self.diagnostics = diagnostics

    @property
    def ptr(self) -> ct.c_void_p:
        if not self._ptr:
            raise RuntimeError("NativePlan has already been freed")
        return self._ptr

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z, dtype=np.float64)
        single = z_arr.ndim == 1
        if single:
            z_arr = z_arr[None, :]
        if z_arr.ndim != 2 or z_arr.shape[1] != self.dimension:
            raise ValueError("Invalid latent batch shape")
        out = np.empty_like(z_arr)
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_forward(
            self.ptr, z_arr.shape[0], self.dimension, z_arr, out, err, len(err)
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return out[0] if single else out

    def inverse(self, q: np.ndarray) -> np.ndarray:
        q_arr = np.ascontiguousarray(q, dtype=np.float64)
        single = q_arr.ndim == 1
        if single:
            q_arr = q_arr[None, :]
        if q_arr.ndim != 2 or q_arr.shape[1] != self.dimension:
            raise ValueError("Invalid physical batch shape")
        out = np.empty_like(q_arr)
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_inverse(
            self.ptr, q_arr.shape[0], self.dimension, q_arr, out, err, len(err)
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return out[0] if single else out

    def jacobian_ops(self, z: np.ndarray, phys_grad: np.ndarray):
        z_arr = np.ascontiguousarray(z, dtype=np.float64).ravel()
        g_arr = np.ascontiguousarray(phys_grad, dtype=np.float64).ravel()
        if len(z_arr) != self.dimension or len(g_arr) != self.dimension:
            raise ValueError("Invalid vector length for jacobian_ops")
        logdet = ct.c_double()
        pullback = np.empty(self.dimension, dtype=np.float64)
        logdet_grad = np.empty(self.dimension, dtype=np.float64)
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_jacobian_ops(
            self.ptr, self.dimension, z_arr, g_arr,
            ct.byref(logdet), pullback, logdet_grad, err, len(err),
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return float(logdet.value), pullback, logdet_grad

    def capacitance_cholesky(self, h: np.ndarray, r_woodbury: int) -> np.ndarray:
        h_arr = np.ascontiguousarray(h, dtype=np.float64).ravel()
        r = int(r_woodbury)
        out_l = np.zeros((r, r), dtype=np.float64)
        if r == 0:
            return out_l
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_woodbury_capacitance_cholesky(
            self.ptr, len(h_arr), h_arr, r, out_l, err, len(err)
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return out_l

    def stein_summary(self) -> dict[str, np.ndarray]:
        d = self.dimension
        max_rank = min(128, d)
        actual_rank = I(0)
        mean = np.empty(d, dtype=np.float64)
        diag = np.empty(d, dtype=np.float64)
        dirs = np.empty((max_rank, d), dtype=np.float64) if max_rank > 0 else np.empty((0, d), dtype=np.float64)
        mults = np.empty(max_rank, dtype=np.float64) if max_rank > 0 else np.empty(0, dtype=np.float64)
        marg_sd = np.empty(d, dtype=np.float64)
        cond_sd = np.empty(d, dtype=np.float64)
        gauss_res = np.empty(d, dtype=np.float64)
        trans_res = np.empty(d, dtype=np.float64)
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_get_stein_summary(
            self.ptr,
            d,
            max_rank,
            ct.byref(actual_rank),
            mean,
            diag,
            dirs.ctypes.data if max_rank > 0 else None,
            mults.ctypes.data if max_rank > 0 else None,
            marg_sd,
            cond_sd,
            gauss_res,
            trans_res,
            err,
            len(err),
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        r = int(actual_rank.value)
        return {
            "mean": mean,
            "basis_diagonal": diag,
            "basis_directions": dirs[:r].copy(),
            "basis_multipliers": mults[:r].copy(),
            "marginal_scales": marg_sd,
            "conditional_scales": cond_sd,
            "gaussian_score_residual_ms": gauss_res,
            "transport_score_residual_ms": trans_res,
        }

    @property
    def atlas_size(self) -> int:
        return int(self._lib.weft_plan_atlas_size(self.ptr))

    def atlas_elbos(self) -> np.ndarray:
        nc = self.atlas_size
        out = np.zeros(max(nc, 1), dtype=np.float64)
        if nc <= 0:
            return out[:0]
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_atlas_elbos(self.ptr, nc, out, err, len(err))
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return out

    def atlas_forward(self, z: np.ndarray, chart_ids: np.ndarray) -> np.ndarray:
        z_arr = np.ascontiguousarray(z, dtype=np.float64)
        c_arr = np.ascontiguousarray(chart_ids, dtype=np.int32).ravel()
        if z_arr.ndim != 2 or z_arr.shape[1] != self.dimension or len(c_arr) != z_arr.shape[0]:
            raise ValueError("Invalid latent batch or chart_ids shape for atlas_forward")
        out = np.empty_like(z_arr)
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_plan_atlas_forward(
            self.ptr, z_arr.shape[0], self.dimension, z_arr, c_arr, out, err, len(err)
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return out

    def clone(self) -> NativePlan:
        out_ptr = ct.c_void_p()
        err = ct.create_string_buffer(2048)
        rc = self._lib.weft_clone_plan(self.ptr, ct.byref(out_ptr), err, len(err))
        if rc != 0:
            raise FloatingPointError(err.value.decode(errors="replace"))
        return NativePlan(self._lib, int(out_ptr.value), self.dimension, dict(self.diagnostics))

    def close(self):
        if getattr(self, "_ptr", None) and self._ptr.value:
            self._lib.weft_free_plan(self._ptr)
            self._ptr = ct.c_void_p(None)

    def __del__(self):
        self.close()


class StanTarget:
    """Positive log density and score in Stan's unconstrained coordinates."""

    def __init__(
        self,
        library,
        data="{}",
        *,
        seed=12345,
        batch=None,
        stan_threads: bool = True,
        user_header: str | Path | None = None,
        stanc_args: Sequence[str] | None = None,
        make_args: Sequence[str] | None = None,
        rtol: float = 1e-9,
        atol: float = 1e-9,
        max_steps: int = 500_000,
    ):
        import bridgestan
        from .stan_io import find_companion_stan_file, prepare_stan_data, resolve_stan_library

        is_inline_code = isinstance(library, str) and ("{" in library or "\n" in library)
        if is_inline_code:
            resolved_lib, stan_file = resolve_stan_library(
                library,
                stan_threads=stan_threads,
                user_header=user_header,
                stanc_args=stanc_args,
                make_args=make_args,
            )
        else:
            lib_cand = Path(library)
            if lib_cand.suffix == ".stan" or " " in lib_cand.name:
                resolved_lib, stan_file = resolve_stan_library(
                    lib_cand,
                    stan_threads=stan_threads,
                    user_header=user_header,
                    stanc_args=stanc_args,
                    make_args=make_args,
                )
            else:
                resolved_lib = lib_cand
                stan_file = find_companion_stan_file(lib_cand) if lib_cand.exists() else None

        self.stan_path: Path | None = stan_file
        self.stan_source: str | None = stan_file.read_text() if stan_file and stan_file.is_file() else None
        data_arg, parsed_data = prepare_stan_data(
            data,
            stan_source=self.stan_source,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
        )
        self.data_dict: dict = parsed_data

        self.model = bridgestan.StanModel(resolved_lib, data=data_arg, seed=seed, warn=False)
        self._library = self.model.lib_path
        self._data = data_arg
        self._seed = seed
        self._workers = [self.model]
        self._thread_pool = None
        self._thread_pool_size = 0
        self.supports_threads = "STAN_THREADS=true" in self.model.model_info()
        self.dimension = self.model.param_unc_num()
        if self.dimension < 1:
            raise ValueError("Expected a positive number of unconstrained coordinates")
        self.batch = batch or load_batch()
        self.lp_calls = 0
        self.score_calls = 0
        self.invalid_pilot = 0
        self.sensitivity_density = False
        self.vi_sensitivity_density = False
        self.fast_eval_seconds = 0.0
        self.grad_eval_seconds = 0.0

    def schema(
        self,
        *,
        include_tp: bool = True,
        include_gq: bool = True,
        coords=None,
        dims=None,
        one_based: bool = True,
    ):
        """Automatically discover variable blocks, shapes, dims, and human-readable parameter labels."""
        from .stan_io import discover_stan_schema

        return discover_stan_schema(
            self.model,
            include_tp=include_tp,
            include_gq=include_gq,
            stan_source=self.stan_source,
            data=self.data_dict,
            coords=coords,
            dims=dims,
            one_based=one_based,
        )

    def parameter_labels(
        self,
        *,
        include_tp: bool = True,
        include_gq: bool = True,
        coords=None,
        dims=None,
        one_based: bool = True,
    ) -> list[str]:
        """Return formatted parameter names (e.g. ``theta[A,1]``) discovered automatically."""
        return list(
            self.schema(
                include_tp=include_tp,
                include_gq=include_gq,
                coords=coords,
                dims=dims,
                one_based=one_based,
            ).labels
        )

    def worker_models(self, threads: int | str = "auto", *, need_grad: bool = True):
        """Return a ctypes pointer array of independent BridgeStan model handles."""
        import bridgestan
        n_req = resolve_threads(threads)
        if n_req > 1 and need_grad and not self.supports_threads:
            if isinstance(threads, int):
                raise ValueError(
                    "BridgeStan model was compiled with STAN_THREADS=false; "
                    "recompile with make_args=['STAN_THREADS=true'] for multi-threaded gradients"
                )
            n_req = 1
        while len(self._workers) < n_req:
            self._workers.append(
                bridgestan.StanModel(self._library, data=self._data, seed=self._seed, warn=False)
            )
        arr_type = P * n_req
        return n_req, arr_type(*(w.model for w in self._workers[:n_req]))

    def record_native_counts(self, counts: WeftEvalCounts):
        self.score_calls += int(counts.grad_calls)
        self.lp_calls += int(counts.lp_calls)
        self.invalid_pilot += int(counts.invalid_calls)

    def select_density(self, starts):
        """Detect solvers whose floating-point path depends on autodiff."""
        import time

        n_starts = max(int(len(starts)), 1)
        self.sensitivity_density = False
        self.vi_sensitivity_density = False
        t0 = time.perf_counter()
        fast = self.evaluate(starts, strict=False)
        self.fast_eval_seconds = float((time.perf_counter() - t0) / n_starts)
        t1 = time.perf_counter()
        exact, _ = self.evaluate(starts, score=True, strict=False)
        self.grad_eval_seconds = float((time.perf_counter() - t1) / n_starts)
        finite = np.isfinite(fast) & np.isfinite(exact)
        delta = abs(fast[finite] - exact[finite])
        tolerance = 64 * np.finfo(float).eps * (1 + abs(exact[finite]))
        vi_tolerance = 1e-5 * (1.0 + abs(exact[finite]))
        finiteness_mismatch = bool(np.any(np.isfinite(fast) != np.isfinite(exact)))
        self.sensitivity_density = bool(np.any(delta > tolerance) or finiteness_mismatch)
        self.vi_sensitivity_density = bool(np.any(delta > vi_tolerance) or finiteness_mismatch)
        return dict(
            sensitivity_density=self.sensitivity_density,
            vi_sensitivity_density=self.vi_sensitivity_density,
            max_start_difference=float(delta.max(initial=0.0)),
            nonfinite_value_only_starts=int((~np.isfinite(fast)).sum()),
            fast_eval_seconds=self.fast_eval_seconds,
            grad_eval_seconds=self.grad_eval_seconds,
        )

    def evaluate(self, x, *, score=False, strict=True, threads: int | str = 1, use_vi_density: bool = False):
        x = np.ascontiguousarray(x, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.dimension or not np.isfinite(x).all():
            raise ValueError("Expected a finite batch in unconstrained coordinates")
        n, d = x.shape
        m = self.model
        lp = np.empty(n)
        sens_flag = self.vi_sensitivity_density if use_vi_density else self.sensitivity_density
        need_gradient = score or sens_flag
        grad = np.empty_like(x) if need_gradient else None
        if need_gradient:
            self.score_calls += n
        else:
            self.lp_calls += n

        n_req = resolve_threads(threads)
        if n_req > 1 and n >= 4:
            eff_t, _ = self.worker_models(n_req, need_grad=need_gradient)
        else:
            eff_t = 1

        if eff_t > 1 and n >= 4:
            from concurrent.futures import ThreadPoolExecutor

            n_chunks = min(eff_t, n)
            bounds = np.linspace(0, n, n_chunks + 1, dtype=int)

            def _run_slice(c_idx: int) -> tuple[int, int, str]:
                i0 = int(bounds[c_idx])
                i1 = int(bounds[c_idx + 1])
                cnt = i1 - i0
                if cnt <= 0:
                    return 0, i0, ""
                w_mod = self._workers[c_idx].model
                err_c = ct.create_string_buffer(2048)
                x_sub = x[i0:i1]
                lp_sub = lp[i0:i1]
                g_ptr = grad[i0:i1].ctypes.data if need_gradient else None  # type: ignore[index]
                fail_c = self.batch.batch_logp(
                    w_mod,
                    m.stanlib.bs_log_density,
                    m.stanlib.bs_log_density_gradient,
                    m.stanlib.bs_free_error_msg,
                    cnt,
                    d,
                    x_sub,
                    lp_sub,
                    g_ptr,
                    strict,
                    err_c,
                    len(err_c),
                )
                return int(fail_c), i0, (err_c.value.decode(errors="replace") if fail_c else "")

            if self._thread_pool is None or self._thread_pool_size < eff_t:
                if self._thread_pool is not None:
                    self._thread_pool.shutdown(wait=False)
                self._thread_pool = ThreadPoolExecutor(max_workers=eff_t)
                self._thread_pool_size = eff_t
            for fail_c, i0, msg_c in self._thread_pool.map(_run_slice, range(n_chunks)):
                if fail_c:
                    raise FloatingPointError(f"Stan density at row {i0 + fail_c - 1}: {msg_c}")
        else:
            error = ct.create_string_buffer(2048)
            failure = self.batch.batch_logp(
                m.model,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                n,
                d,
                x,
                lp,
                grad.ctypes.data if need_gradient else None,
                strict,
                error,
                len(error),
            )
            if failure:
                raise FloatingPointError(
                    f"Stan density at row {failure - 1}: {error.value.decode(errors='replace')}"
                )
        if not strict:
            self.invalid_pilot += int(np.count_nonzero(~np.isfinite(lp)))
        return (lp, grad) if score else lp

    def transform(self, x, *, inverse=False, outputs=False, seed=1):
        """Convert a batch. Full forward output includes generated quantities."""
        m = self.model
        if inverse and outputs:
            raise ValueError("Stan unconstraining accepts parameter columns only")
        x = np.ascontiguousarray(x, dtype=float)
        native = self.dimension
        physical = m.param_num(include_tp=outputs, include_gq=outputs)
        source, dest = (physical, native) if inverse else (native, physical)
        if x.ndim < 1 or x.shape[-1] != source or not np.isfinite(x).all():
            raise ValueError("Invalid transform input")
        count = x.size // source
        result = np.empty((*x.shape[:-1], dest))
        error = ct.create_string_buffer(2048)
        rng = m.new_rng(seed) if outputs else None
        failure = self.batch.batch_transform(
            m.model,
            m.stanlib.bs_param_constrain,
            m.stanlib.bs_param_unconstrain,
            m.stanlib.bs_free_error_msg,
            inverse,
            outputs,
            outputs,
            rng.ptr if rng else None,
            count,
            source,
            dest,
            x,
            result,
            error,
            len(error),
        )
        if failure:
            if not inverse and outputs:
                dest_no_gq = m.param_num(include_tp=True, include_gq=False)
                if dest_no_gq < dest:
                    res_no_gq = np.empty((*x.shape[:-1], dest_no_gq), dtype=float)
                    err_no_gq = ct.create_string_buffer(2048)
                    fail_no_gq = self.batch.batch_transform(
                        m.model,
                        m.stanlib.bs_param_constrain,
                        m.stanlib.bs_param_unconstrain,
                        m.stanlib.bs_free_error_msg,
                        False,
                        True,
                        False,
                        None,
                        count,
                        source,
                        dest_no_gq,
                        x,
                        res_no_gq,
                        err_no_gq,
                        len(err_no_gq),
                    )
                    if not fail_no_gq:
                        result.fill(np.nan)
                        result[..., :dest_no_gq] = res_no_gq
                        return result
            raise FloatingPointError(
                f"Stan transform at row {failure - 1}: {error.value.decode(errors='replace')}"
            )
        return result

    def __del__(self):
        pool = getattr(self, "_thread_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False)
            except Exception:
                pass
            self._thread_pool = None


class PythonTargetAdapter:
    """Bridge a custom Python target.evaluate(x, *, score=False, strict=True) into C++."""

    def __init__(self, target, dimension: int):
        if dimension < 1:
            raise ValueError("Target dimension must be positive")
        if hasattr(target, "dimension") and int(target.dimension) != dimension:
            raise ValueError("starts dimension does not match target.dimension")
        self.target = target
        self.dimension = int(dimension)
        self.lp_calls = 0
        self.score_calls = 0
        self.invalid_pilot = 0
        self.fatal_exception: BaseException | None = None
        self.callback = WEFT_EVAL_CB(self._eval_trampoline)

    def validate_starts(self, starts: np.ndarray) -> dict:
        lp_only = np.asarray(self.target.evaluate(starts, score=False, strict=True), dtype=float)
        self.lp_calls += len(starts)
        lp_grad_out = self.target.evaluate(starts, score=True, strict=True)
        self.score_calls += len(starts)
        if not isinstance(lp_grad_out, tuple) or len(lp_grad_out) != 2:
            raise ValueError("target.evaluate(x, score=True) must return (log_density, gradient)")
        lp_grad = np.asarray(lp_grad_out[0], dtype=float)
        grad = np.asarray(lp_grad_out[1], dtype=float)
        if lp_only.shape != (len(starts),) or lp_grad.shape != (len(starts),) or grad.shape != starts.shape:
            raise ValueError("target.evaluate returned invalid array shapes")
        if not (np.isfinite(lp_only).all() and np.isfinite(lp_grad).all() and np.isfinite(grad).all()):
            raise ValueError("Every starting point must have finite log density and gradient")
        diff = np.abs(lp_only - lp_grad)
        tol = 1e-8 * np.maximum(1.0, np.abs(lp_grad))
        if np.any(diff > tol):
            raise ValueError(
                "target.evaluate(x, score=False) and target.evaluate(x, score=True) "
                "must return identical additive constants"
            )
        return {"max_start_difference": float(diff.max(initial=0.0))}

    def record_native_counts(self, counts: WeftEvalCounts):
        self.score_calls += int(counts.grad_calls)
        self.lp_calls += int(counts.lp_calls)
        self.invalid_pilot += int(counts.invalid_calls)

    def reraise_if_fatal(self):
        if self.fatal_exception is not None:
            exc = self.fatal_exception
            self.fatal_exception = None
            raise exc

    def _eval_trampoline(self, _ctx, n, d, x_ptr, need_grad, lp_ptr, grad_ptr, err_ptr, err_len):
        try:
            x = np.ctypeslib.as_array(x_ptr, shape=(n, d)).copy()
            if need_grad:
                lp, grad = self.target.evaluate(x, score=True, strict=False)
                lp_arr = np.ascontiguousarray(lp, dtype=np.float64)
                grad_arr = np.ascontiguousarray(grad, dtype=np.float64)
                if lp_arr.shape != (n,) or grad_arr.shape != (n, d):
                    raise ValueError(
                        f"target.evaluate(score=True) returned shapes {lp_arr.shape}, {grad_arr.shape}; "
                        f"expected ({n},), ({n}, {d})"
                    )
                ct.memmove(lp_ptr, lp_arr.ctypes.data, n * 8)
                ct.memmove(grad_ptr, grad_arr.ctypes.data, n * d * 8)
            else:
                lp = self.target.evaluate(x, score=False, strict=False)
                lp_arr = np.ascontiguousarray(lp, dtype=np.float64)
                if lp_arr.shape != (n,):
                    raise ValueError(
                        f"target.evaluate(score=False) returned shape {lp_arr.shape}; expected ({n},)"
                    )
                ct.memmove(lp_ptr, lp_arr.ctypes.data, n * 8)
            return 0
        except FloatingPointError as exc:
            msg = str(exc).encode("utf-8", errors="replace")[: max(0, err_len - 1)]
            if err_ptr and err_len > 0:
                ct.memmove(err_ptr, msg + b"\x00", len(msg) + 1)
            return -1
        except BaseException as exc:
            self.fatal_exception = exc
            msg = f"{type(exc).__name__}: {exc}".encode("utf-8", errors="replace")[
                : max(0, err_len - 1)
            ]
            if err_ptr and err_len > 0:
                ct.memmove(err_ptr, msg + b"\x00", len(msg) + 1)
            return 1


def coerce_stan_target(
    target,
    data=None,
    *,
    seed: int = 12345,
    user_header: str | Path | None = None,
):
    """Convert a .stan path, BridgeStan .so path, or inline Stan code string into a StanTarget."""
    if isinstance(target, (str, Path)):
        return StanTarget(
            target,
            data if data is not None else "{}",
            seed=int(seed) & 0x7FFFFFFF,
            user_header=user_header,
        )
    if data is not None and not isinstance(target, StanTarget):
        raise ValueError("data=... can only be supplied when target is a Stan file, library path, or Stan code string")
    return target
