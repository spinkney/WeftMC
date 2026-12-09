"""Per-chain variational transport with PSIS-gated multiple-try MH and NUTS."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import time
import numpy as np
from scipy.special import gammaln

from .bridge import (
    NativePlan,
    PythonTargetAdapter,
    StanTarget,
    WeftEnsembleNutsConfig,
    WeftEvalCounts,
    WeftGistConfig,
    WeftNutsConfig,
    WeftPrepareConfig,
    WeftWarmupRefitConfig,
    coerce_stan_target,
    load_batch,
    load_kernel,
    resolve_threads,
)
from .diagnostics import format_trajectory_health, proposal_health, trajectory_health, warn_diagnostic
from .psis import psis_diagnostics, psis_smooth_weights

LOG2PI = float(np.log(2.0 * np.pi))
PSIS_DRAWS = 1024
PSIS_KHAT_THRESHOLD = 0.5
PSIS_ESS_THRESHOLD = 0.50
MIX_NORMAL_WEIGHT = 0.93
MIX_T_WEIGHT = 0.07
MIX_T_DF = 6.0
MIX_T_SCALE = 1.25


def latent_mixture_draw(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Sample from 0.93 * N(0, I_d) + 0.07 * radial_t(df=6, scale=1.25)."""
    z = rng.normal(size=(n, d))
    is_t = rng.random(n) >= MIX_NORMAL_WEIGHT
    m_t = int(np.count_nonzero(is_t))
    if m_t:
        chi2 = rng.chisquare(MIX_T_DF, size=(m_t, 1))
        z[is_t] *= MIX_T_SCALE * np.sqrt(MIX_T_DF / chi2)
    return np.ascontiguousarray(z, dtype=np.float64)


def latent_mixture_logpdf(z: np.ndarray) -> np.ndarray:
    """Exact log-density of 0.93 * N(0, I_d) + 0.07 * radial_t(df=6, scale=1.25)."""
    z = np.asarray(z, dtype=np.float64)
    d = z.shape[1]
    r2 = np.einsum("ij,ij->i", z, z)
    log_norm = -0.5 * (d * LOG2PI + r2)
    c_t = (
        gammaln(0.5 * (MIX_T_DF + d))
        - gammaln(0.5 * MIX_T_DF)
        - 0.5 * d * np.log(MIX_T_DF * np.pi)
        - d * np.log(MIX_T_SCALE)
    )
    log_t = c_t - 0.5 * (MIX_T_DF + d) * np.log1p(r2 / (MIX_T_DF * MIX_T_SCALE * MIX_T_SCALE))
    return np.logaddexp(np.log(MIX_NORMAL_WEIGHT) + log_norm, np.log(MIX_T_WEIGHT) + log_t)


def trial_pool(rng: np.random.Generator, weights: np.ndarray):
    """Select one proposal per row and return log weights of it and its siblings."""
    n, k = weights.shape
    if k == 1:
        return np.zeros(n, dtype=int), weights[:, 0].copy(), np.full(n, -np.inf)
    index = np.argmax(weights + rng.gumbel(size=weights.shape), axis=1)
    chosen = weights[np.arange(n), index].copy()
    rest = weights.copy()
    rest[np.arange(n), index] = -np.inf
    return index, chosen, np.logaddexp.reduce(rest, axis=1)


def _proposal_log_ratios(lp: np.ndarray, logq: np.ndarray) -> tuple[np.ndarray, int]:
    """Log importance ratios of a batch of independence proposals, and how many had no finite density.

    ``lp`` comes from ``_evaluate_latent(..., keep_infinite=True)``: -inf where the target has zero
    density, NaN where the evaluation failed (a non-finite point after the transport, an exception
    from the target, a NaN), and +inf where the target returned +inf. A zero-density proposal has log
    ratio -inf by definition, and a failed one is given the same, which is how Stan treats a rejected
    proposal: neither is ever selected, and a zero weight drops out of both sums of the acceptance
    ratio. A density of +inf cannot be given zero weight, and a proposal the mixture cannot score has
    no weight at all, so those stop the run.
    """
    if np.isposinf(lp).any():
        raise FloatingPointError(
            "The target returned a log density of +inf at a multiple-try proposal; "
            "an unbounded density cannot be sampled"
        )
    if not np.isfinite(logq).all():
        raise FloatingPointError("A production density or proposal is numerically undefined")
    undefined = ~np.isfinite(lp)
    rejected = int(np.count_nonzero(undefined))
    if rejected:
        lp = np.where(undefined, -np.inf, lp)
    return lp - logq, rejected


def _seed64(seq: np.random.SeedSequence) -> int:
    return int(seq.generate_state(1, dtype=np.uint64)[0])


def _make_prepare_config(seed64: int, transport_mode: int, dim: int = 16) -> WeftPrepareConfig:
    return WeftPrepareConfig(
        seed=seed64,
        transport_mode=transport_mode,
        preserve_basin=1,
        pilot_iterations=300 if dim < 16 else 400,
        pilot_refinements=400,
        pilot_paths=2,
        pilot_rank=min(max(dim, 24), 72),
        pilot_probes=8,
        pilot_fit_budget=max(8000, min(20000, 300 * dim)),
        transport_rank=8,
        direction_pairs=24,
        objective_pairs=16,
        transport_steps=4,
        iterations_per_step=30,
        holdout_pairs=32,
        transport_fit_budget=12000,
        tau=0.5,
        enable_hierarchical=1 if transport_mode in (2, 3) else 0,
    )


def _prepare_chain(
    kernel_lib,
    backend,
    is_stan: bool,
    x0: np.ndarray,
    seed64: int,
    transport_mode: int,
    *,
    model_ptr=None,
    out_counts: WeftEvalCounts | None = None,
) -> NativePlan:
    cfg = _make_prepare_config(seed64, transport_mode, backend.dimension)
    plan_ptr = ct.c_void_p()
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(65536)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        m = backend.model
        rc = kernel_lib.weft_prepare_stan(
            m.model if model_ptr is None else model_ptr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            backend.dimension,
            int(bool(backend.sensitivity_density)),
            x0_c,
            None,
            ct.byref(cfg),
            ct.byref(plan_ptr),
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        if out_counts is not None:
            out_counts.grad_calls = counts.grad_calls
            out_counts.lp_calls = counts.lp_calls
            out_counts.invalid_calls = counts.invalid_calls
        else:
            backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_prepare_callback(
            backend.callback,
            None,
            backend.dimension,
            x0_c,
            None,
            ct.byref(cfg),
            ct.byref(plan_ptr),
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))

    diagnostics = json.loads(diag_buf.value.decode("utf-8"))
    return NativePlan(kernel_lib, int(plan_ptr.value), backend.dimension, diagnostics)


def _evaluate_latent(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    z: np.ndarray,
    threads: int | str = 1,
    *,
    keep_infinite: bool = False,
):
    """Map latent points through the plan and return them with log density plus log determinant.

    A point without a finite log density comes back as NaN. With ``keep_infinite`` a density of -inf
    or +inf that the target returned without an error is kept instead, which is what separates a
    point of zero density from a failed evaluation; only the multiple-try loops ask for it, so the
    PSIS gate and every other caller see what they saw before.
    """
    z_c = np.ascontiguousarray(z, dtype=np.float64)
    n, d = z_c.shape
    out_q = np.empty((n, d), dtype=np.float64)
    out_lp = np.empty(n, dtype=np.float64)
    counts = WeftEvalCounts()
    err_buf = ct.create_string_buffer(4096)

    if is_stan:
        need_grad = bool(backend.sensitivity_density)
        eff_threads, model_arr = (
            backend.worker_models(threads, need_grad=need_grad)
            if n > 1 and threads != 1
            else (1, None)
        )
        m = backend.model
        if eff_threads > 1 and model_arr is not None:
            rc = kernel_lib.weft_eval_latent_stan_mt(
                plan.ptr,
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(need_grad),
                n,
                d,
                z_c,
                out_q,
                out_lp,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
        else:
            rc = kernel_lib.weft_evaluate_latent_stan(
                plan.ptr,
                m.model,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(need_grad),
                n,
                d,
                z_c,
                out_q,
                out_lp,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
        backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_evaluate_latent_callback(
            plan.ptr,
            backend.callback,
            None,
            n,
            d,
            z_c,
            out_q,
            out_lp,
            ct.byref(counts),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    if not keep_infinite:
        out_lp[np.isinf(out_lp)] = np.nan
    return out_q, out_lp


def _run_nuts_chain(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    x0: np.ndarray,
    seed64: int,
    warmup: int,
    draws: int,
    start_policy: str,
    *,
    model_ptr=None,
    out_counts: WeftEvalCounts | None = None,
):
    cfg = WeftNutsConfig(
        seed=seed64,
        warmup=warmup,
        draws=draws,
        max_depth=8 if backend.dimension < 8 else 10,
        min_size=8,
        step_size=0.2,
        gamma=0.0,
        step_jitter=0.2,
        target_fidelity=0.9,
        start_policy=1 if start_policy == "draw" else 0,
        step_guard=1,
        root_cache=1,
        lean_brackets=1,
        recovery_windows=2,
        refusal_flag=1,
    )
    out_draws = np.empty((draws, backend.dimension), dtype=np.float64)
    out_lp = np.empty(draws, dtype=np.float64)
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(65536)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        m = backend.model
        rc = kernel_lib.weft_sample_nuts_stan(
            plan.ptr,
            m.model if model_ptr is None else model_ptr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            int(bool(backend.sensitivity_density)),
            x0_c,
            ct.byref(cfg),
            out_draws,
            out_lp,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        if out_counts is not None:
            out_counts.grad_calls = counts.grad_calls
            out_counts.lp_calls = counts.lp_calls
            out_counts.invalid_calls = counts.invalid_calls
        else:
            backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_sample_nuts_callback(
            plan.ptr,
            backend.callback,
            None,
            x0_c,
            ct.byref(cfg),
            out_draws,
            out_lp,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    return out_draws, json.loads(diag_buf.value.decode("utf-8"))


def _warmup_refit_chain(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    x0: np.ndarray,
    seed64: int,
    burst_steps: int,
    start_policy: str,
    allow_woodbury: bool = True,
    *,
    model_ptr=None,
    out_counts: WeftEvalCounts | None = None,
) -> tuple[NativePlan, np.ndarray, dict]:
    cfg = WeftWarmupRefitConfig(
        seed=seed64,
        burst_steps=int(burst_steps),
        start_policy=1 if start_policy == "draw" else 0,
        allow_woodbury=1 if allow_woodbury else 0,
    )
    new_plan_ptr = ct.c_void_p()
    terminal_q = np.empty(backend.dimension, dtype=np.float64)
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(65536)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        m = backend.model
        rc = kernel_lib.weft_warmup_refit_stan(
            plan.ptr,
            m.model if model_ptr is None else model_ptr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            int(bool(backend.sensitivity_density)),
            x0_c,
            ct.byref(cfg),
            ct.byref(new_plan_ptr),
            terminal_q,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        if out_counts is not None:
            out_counts.grad_calls = counts.grad_calls
            out_counts.lp_calls = counts.lp_calls
            out_counts.invalid_calls = counts.invalid_calls
        else:
            backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_warmup_refit_callback(
            plan.ptr,
            backend.callback,
            None,
            x0_c,
            ct.byref(cfg),
            ct.byref(new_plan_ptr),
            terminal_q,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    diag = json.loads(diag_buf.value.decode("utf-8"))
    new_plan = NativePlan(kernel_lib, int(new_plan_ptr.value), backend.dimension, diag)
    return new_plan, terminal_q, diag


def _run_gist_chain(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    x0: np.ndarray,
    seed64: int,
    warmup: int,
    draws: int,
    start_policy: str,
    *,
    sweeps_per_draw: int = 2,
    max_level: int = 8,
    model_ptr=None,
    out_counts: WeftEvalCounts | None = None,
):
    cfg = WeftGistConfig(
        seed=seed64,
        warmup=warmup,
        draws=draws,
        max_level=max_level,
        sweeps_per_draw=sweeps_per_draw,
        macro_interval=1.15,
        interval_jitter=0.25,
        energy_scale=0.25,
        stop_tolerance=0.35,
        work_penalty=0.35,
        uniform_mixture=0.04,
        momentum_refresh=1.0,
        selector_mode=0,
        start_policy=1 if start_policy == "draw" else 0,
    )
    out_draws = np.empty((draws, backend.dimension), dtype=np.float64)
    out_lp = np.empty(draws, dtype=np.float64)
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(65536)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        m = backend.model
        rc = kernel_lib.weft_sample_gist_stan(
            plan.ptr,
            m.model if model_ptr is None else model_ptr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            int(bool(backend.sensitivity_density)),
            x0_c,
            ct.byref(cfg),
            out_draws,
            out_lp,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        if out_counts is not None:
            out_counts.grad_calls = counts.grad_calls
            out_counts.lp_calls = counts.lp_calls
            out_counts.invalid_calls = counts.invalid_calls
        else:
            backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_sample_gist_callback(
            plan.ptr,
            backend.callback,
            None,
            x0_c,
            ct.byref(cfg),
            out_draws,
            out_lp,
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    return out_draws, json.loads(diag_buf.value.decode("utf-8"))


def _run_mtm_chain(
    kernel_lib,
    batch_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    x0: np.ndarray,
    seed64: int,
    warmup: int,
    draws: int,
    tries: int,
    start_policy: str,
    threads: int | str = 1,
):
    rng = np.random.default_rng(seed64)
    d = backend.dimension
    z_start = np.empty(d, dtype=np.float64)
    q_start = np.empty(d, dtype=np.float64)
    err = ct.create_string_buffer(2048)
    rc = kernel_lib.weft_plan_get_starts(plan.ptr, d, z_start, q_start, err, len(err))
    if rc != 0:
        raise FloatingPointError(err.value.decode("utf-8", errors="replace"))

    if start_policy == "draw":
        z0 = z_start
    else:
        z0 = plan.inverse(x0)
        if np.linalg.norm(z0) > 4.0 * np.sqrt(max(d, 4)):
            z0 = z_start

    q0, lp0 = _evaluate_latent(kernel_lib, backend, is_stan, plan, z0[None, :], threads=1)
    current = float(lp0[0] - latent_mixture_logpdf(z0[None, :])[0])
    if not np.isfinite(current):
        z0 = z_start
        q0, lp0 = _evaluate_latent(kernel_lib, backend, is_stan, plan, z0[None, :], threads=1)
        current = float(lp0[0] - latent_mixture_logpdf(z0[None, :])[0])
    if not np.isfinite(current):
        raise FloatingPointError("Initial log importance ratio is nonfinite")

    state_q = q0[0].copy()
    out = np.empty((draws, d), dtype=np.float64)
    accepted = 0
    rejected = 0
    total_steps = warmup + draws

    for begin in range(0, total_steps, 2048):
        n = min(2048, total_steps - begin)
        z_cand = latent_mixture_draw(rng, n * tries, d)
        q_cand, lp_cand = _evaluate_latent(
            kernel_lib, backend, is_stan, plan, z_cand, threads=threads, keep_infinite=True
        )
        flat_ratios, n_rejected = _proposal_log_ratios(lp_cand, latent_mixture_logpdf(z_cand))
        rejected += n_rejected
        ratios = flat_ratios.reshape(n, tries)
        index, chosen, others = trial_pool(rng, ratios)
        sel_rows = np.arange(n) * tries + index
        q_sel = q_cand[sel_rows]
        path = np.empty(n, dtype=np.int32)
        batch_lib.select_path(
            n, current, np.ascontiguousarray(chosen), others, -rng.exponential(size=n), path
        )
        first = max(0, warmup - begin)
        if first < n:
            keep = path[first:]
            out[begin + first - warmup : begin + n - warmup] = np.where(
                keep[:, None] >= 0, q_sel[keep], state_q
            )
            accepted += int(np.count_nonzero(keep == np.arange(first, n)))
        if path[-1] >= 0:
            state_q = q_sel[path[-1]]
            current = float(chosen[path[-1]])

    return out, float(accepted / draws), rejected


def _run_mtm_ensemble(
    kernel_lib,
    batch_lib,
    backend,
    is_stan: bool,
    shared_plan: NativePlan,
    starts: np.ndarray,
    substreams: list,
    warmup: int,
    draws: int,
    tries: int,
    start_policy: str,
    threads: int | str = "auto",
    *,
    starts_from_pool: bool = False,
) -> tuple[np.ndarray, list[float], int]:
    """Evaluate multi-chain MTM proposals in batched multi-threaded C++ passes on a shared NativePlan."""
    n_chains, d = starts.shape
    z_start = np.empty(d, dtype=np.float64)
    q_start = np.empty(d, dtype=np.float64)
    err = ct.create_string_buffer(2048)
    rc = kernel_lib.weft_plan_get_starts(shared_plan.ptr, d, z_start, q_start, err, len(err))
    if rc != 0:
        raise FloatingPointError(err.value.decode("utf-8", errors="replace"))

    if start_policy == "draw":
        z0 = np.broadcast_to(z_start, (n_chains, d)).copy()
    else:
        z0 = shared_plan.inverse(starts)
        radii = np.linalg.norm(z0, axis=1)
        max_radius = (1.0e4 if starts_from_pool else 6.0) * np.sqrt(max(d, 4))
        bad_r = ~np.isfinite(radii) | (radii > max_radius)
        if np.any(bad_r):
            z0[bad_r] = z_start

    q0, lp0 = _evaluate_latent(kernel_lib, backend, is_stan, shared_plan, z0, threads=threads)
    curr_ratios = lp0 - latent_mixture_logpdf(z0)
    bad_init = ~np.isfinite(curr_ratios)
    if np.any(bad_init):
        q_fb, lp_fb = _evaluate_latent(
            kernel_lib, backend, is_stan, shared_plan, z_start[None, :], threads=1
        )
        fb_ratio = float(lp_fb[0] - latent_mixture_logpdf(z_start[None, :])[0])
        if not np.isfinite(fb_ratio):
            raise FloatingPointError("Initial log importance ratio is nonfinite")
        q0[bad_init] = q_fb[0]
        curr_ratios[bad_init] = fb_ratio

    rngs = [np.random.default_rng(_seed64(substreams[c][2])) for c in range(n_chains)]
    state_q = q0.copy()
    result = np.empty((n_chains, draws, d), dtype=np.float64)
    accepted = np.zeros(n_chains, dtype=np.int64)
    rejected = 0
    total_steps = warmup + draws

    # Chunk across steps so total batch rows per C++ call stays cache-friendly (<= ~32k points).
    chunk_steps = max(1, min(total_steps, max(32, 32768 // max(1, n_chains * tries))))
    for begin in range(0, total_steps, chunk_steps):
        n = min(chunk_steps, total_steps - begin)
        per_chain = n * tries
        z_batch = np.empty((n_chains * per_chain, d), dtype=np.float64)
        for c in range(n_chains):
            z_batch[c * per_chain : (c + 1) * per_chain] = latent_mixture_draw(rngs[c], per_chain, d)

        q_batch, lp_batch = _evaluate_latent(
            kernel_lib, backend, is_stan, shared_plan, z_batch, threads=threads, keep_infinite=True
        )
        all_ratios, n_rejected = _proposal_log_ratios(lp_batch, latent_mixture_logpdf(z_batch))
        rejected += n_rejected
        first = max(0, warmup - begin)
        for c in range(n_chains):
            sl = slice(c * per_chain, (c + 1) * per_chain)
            ratios_c = all_ratios[sl].reshape(n, tries)
            q_cand_c = q_batch[sl]
            index, chosen, others = trial_pool(rngs[c], ratios_c)
            q_sel = q_cand_c[np.arange(n) * tries + index]
            path = np.empty(n, dtype=np.int32)
            batch_lib.select_path(
                n,
                float(curr_ratios[c]),
                np.ascontiguousarray(chosen),
                others,
                -rngs[c].exponential(size=n),
                path,
            )
            if first < n:
                keep = path[first:]
                result[c, begin + first - warmup : begin + n - warmup] = np.where(
                    keep[:, None] >= 0, q_sel[keep], state_q[c]
                )
                accepted[c] += int(np.count_nonzero(keep == np.arange(first, n)))
            if path[-1] >= 0:
                state_q[c] = q_sel[path[-1]]
                curr_ratios[c] = float(chosen[path[-1]])

    return result, [float(a / draws) for a in accepted], rejected


def _run_ensemble_nuts(
    kernel_lib,
    backend,
    is_stan: bool,
    shared_plan: NativePlan,
    starts: np.ndarray,
    seed64: int,
    warmup: int,
    draws: int,
    start_policy: str,
    threads: int | str = "auto",
) -> tuple[np.ndarray, dict]:
    """Run C++17 cross-chain pooled ensemble warmup and dynamic work-stealing NUTS sampling."""
    n_chains, d = starts.shape
    cfg = WeftEnsembleNutsConfig(
        seed=int(seed64),
        chains=int(n_chains),
        warmup=int(warmup),
        draws_per_chain=int(draws),
        max_depth=8 if d < 8 else 10,
        min_size=4,
        step_size=0.25,
        gamma=0.0 if d <= 4096 else 0.5,
        step_jitter=0.2,
        target_fidelity=0.90,
        start_policy=1 if start_policy == "draw" else 0,
        step_guard=1,
    )
    out_3d = np.empty((n_chains, draws, d), dtype=np.float64)
    out_lp = np.empty((n_chains, draws), dtype=np.float64)
    counts = WeftEvalCounts()
    diag_cap = max(262144, 2048 * n_chains)
    diag_buf = ct.create_string_buffer(diag_cap)
    err_buf = ct.create_string_buffer(4096)
    starts_c = np.ascontiguousarray(starts, dtype=np.float64)

    if is_stan:
        n_req = min(n_chains, resolve_threads(threads))
        eff_w, model_arr = (
            backend.worker_models(n_req, need_grad=True)
            if n_req > 1 and backend.supports_threads
            else (1, None)
        )
        m = backend.model
        if model_arr is None or eff_w <= 1:
            eff_w = 1
            model_arr = (ct.c_void_p * 1)(m.model)
        rc = kernel_lib.weft_sample_ensemble_nuts_stan(
            shared_plan.ptr,
            eff_w,
            model_arr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            int(bool(backend.sensitivity_density)),
            starts_c.reshape(-1),
            ct.byref(cfg),
            out_3d.reshape(-1),
            out_lp.reshape(-1),
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_sample_ensemble_nuts_callback(
            shared_plan.ptr,
            backend.callback,
            None,
            starts_c.reshape(-1),
            ct.byref(cfg),
            out_3d.reshape(-1),
            out_lp.reshape(-1),
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    return out_3d, json.loads(diag_buf.value.decode("utf-8"))


def _parallel_stan_chains(backend, threads: int | str, n_chains: int, fn):
    """Execute per-chain C++ sampling/prep tasks concurrently across independent BridgeStan handles."""
    n_req = resolve_threads(threads)
    if n_chains <= 1 or n_req <= 1 or not backend.supports_threads:
        results = []
        for c in range(n_chains):
            cnt = WeftEvalCounts()
            val = fn(c, backend.model.model, cnt)
            backend.record_native_counts(cnt)
            results.append(val)
        return results

    n_workers = min(n_chains, n_req)
    eff_w, model_arr = backend.worker_models(n_workers, need_grad=True)
    if eff_w <= 1:
        results = []
        for c in range(n_chains):
            cnt = WeftEvalCounts()
            val = fn(c, backend.model.model, cnt)
            backend.record_native_counts(cnt)
            results.append(val)
        return results

    pool_q: queue.Queue = queue.Queue()
    for w_idx in range(eff_w):
        pool_q.put(model_arr[w_idx])

    def _run_one(c_idx: int):
        m_ptr = pool_q.get()
        try:
            cnt = WeftEvalCounts()
            val = fn(c_idx, m_ptr, cnt)
            return val, cnt
        finally:
            pool_q.put(m_ptr)

    with ThreadPoolExecutor(max_workers=eff_w) as ex:
        futs = [ex.submit(_run_one, c) for c in range(n_chains)]
        pairs = [f.result() for f in futs]

    out = []
    for val, cnt in pairs:
        backend.record_native_counts(cnt)
        out.append(val)
    return out


def _eval_finite_grad_mask(target, x: np.ndarray) -> np.ndarray:
    """Return boolean mask of rows in ``x`` with finite log density and gradient."""
    try:
        lp, grad = target.evaluate(x, score=True, strict=False)
        lp_arr = np.asarray(lp, dtype=np.float64)
        g_arr = np.asarray(grad, dtype=np.float64)
        return np.isfinite(lp_arr) & np.all(np.isfinite(g_arr), axis=1)
    except Exception:
        mask = np.zeros(len(x), dtype=bool)
        for i in range(len(x)):
            try:
                lp_i, g_i = target.evaluate(x[i : i + 1], score=True, strict=False)
                mask[i] = bool(np.isfinite(lp_i[0]) and np.all(np.isfinite(g_i)))
            except Exception:
                mask[i] = False
        return mask


def _default_unconstrained_starts(target, count: int, seed: int) -> np.ndarray:
    """Generate ``count`` dispersed unconstrained initial states with finite log density and gradient."""
    if not hasattr(target, "dimension"):
        raise ValueError("Pass starts=... or supply a target with a .dimension attribute")
    dim = int(target.dimension)
    if dim < 1:
        raise ValueError("Target dimension must be positive")
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x494E4954,)))
    found: list[np.ndarray] = []
    for radius in (2.0, 0.5, 0.1, 0.01):
        need = count - len(found)
        if need <= 0:
            break
        batch_n = max(need * 4, 16)
        cands = rng.uniform(-radius, radius, size=(batch_n, dim))
        ok = _eval_finite_grad_mask(target, cands)
        for row in cands[ok]:
            found.append(np.ascontiguousarray(row, dtype=np.float64))
            if len(found) == count:
                return np.stack(found)
    z0 = np.zeros((1, dim), dtype=np.float64)
    if _eval_finite_grad_mask(target, z0)[0]:
        while len(found) < count:
            cand = z0 + (0.0 if not found else 1e-3) * rng.normal(size=(1, dim))
            if _eval_finite_grad_mask(target, cand)[0]:
                found.append(np.ascontiguousarray(cand[0], dtype=np.float64))
            else:
                found.append(np.ascontiguousarray(z0[0], dtype=np.float64))
        return np.stack(found[:count])
    raise ValueError("Could not find finite unconstrained initial states in [-2, 2]. Supply starts=...")


def _ensure_finite_grad_starts(target, starts: np.ndarray, seed: int) -> np.ndarray:
    """Replace any auto-selected starting row whose autodiff gradient is non-finite."""
    ok = _eval_finite_grad_mask(target, starts)
    if bool(np.all(ok)):
        return starts
    out = np.array(starts, dtype=np.float64, copy=True)
    good = out[ok]
    if len(good) == 0:
        return _default_unconstrained_starts(target, len(out), seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x46495853,)))
    bad_idxs = np.where(~ok)[0]
    for idx in bad_idxs:
        base = good[int(idx) % len(good)]
        replaced = False
        for scale in (1e-2, 1e-3, 0.0):
            cand = (base + scale * rng.normal(size=out.shape[1]))[None, :]
            if _eval_finite_grad_mask(target, cand)[0]:
                out[idx] = cand[0]
                replaced = True
                break
        if not replaced:
            out[idx] = base
    return out


def sample(
    target,
    starts=None,
    *,
    data: str | Path | Mapping | None = None,
    user_header: str | Path | None = None,
    draws: int = 2000,
    warmup: int | None = None,
    chains: int | None = None,
    seed: int = 911,
    kernel: str = "auto",
    transport: str = "auto",
    start_policy: str = "original",
    threads: int | str = "auto",
    warmup_refit: bool = True,
    use_vi_plan: bool = True,
    ensemble_warmup: bool | str = "auto",
    batch=None,
    _initial_plans: list[NativePlan] | None = None,
):
    """Return unconstrained posterior draws [chain, draw, coordinate] and diagnostics.

    ``target`` may be a ``StanTarget``, a ``.stan`` file path, a compiled BridgeStan ``_model.so``
    path, an inline Stan source string (with optional ``data=...``), or a custom Python target.
    ``starts`` may be ``None`` (automatic initialization), an ``(n_chains, dim)`` array of
    unconstrained initial states, a ``VariationalResult`` returned by ``fit_vi``, or a path to a
    saved WeftVI ``.npz`` archive. When ``starts is None`` and ``chains >= 16`` (or
    ``ensemble_warmup=True``), ``sample`` automatically fits a shared WeftVI chart and runs
    cross-chain pooled ensemble warmup.
    """
    from .vi import VariationalResult, fit_vi

    t_compile0 = time.perf_counter()
    was_coerced = isinstance(target, (str, Path))
    target = coerce_stan_target(target, data=data, seed=seed, user_header=user_header)
    compile_elapsed = (time.perf_counter() - t_compile0) if was_coerced else 0.0
    t_sample0 = time.perf_counter()

    if kernel not in ("auto", "mtm", "nuts", "gist"):
        raise ValueError("kernel must be 'auto', 'mtm', 'nuts', or 'gist'")
    if transport not in ("auto", "affine", "none", "woodbury"):
        raise ValueError("transport must be 'auto', 'affine', 'woodbury', or 'none'")
    if start_policy not in ("original", "draw"):
        raise ValueError("start_policy must be 'original' or 'draw'")
    if kernel == "mtm" and transport == "none":
        raise ValueError("kernel='mtm' requires transport='auto', 'affine', or 'woodbury'")
    if not (isinstance(ensemble_warmup, bool) or ensemble_warmup == "auto"):
        raise ValueError("ensemble_warmup must be True, False, or 'auto'")
    resolve_threads(threads)

    vi_source: VariationalResult | None = None
    if isinstance(starts, VariationalResult):
        vi_source = starts
    elif isinstance(starts, (str, Path)) and str(starts).endswith(".npz"):
        vi_source = VariationalResult.load_npz(
            starts, target=target if isinstance(target, StanTarget) else None
        )
    auto_starts = starts is None or vi_source is not None
    auto_vi_fitted = False

    if vi_source is not None:
        eff_chains = 4 if chains is None else int(chains)
        if isinstance(chains, bool) or eff_chains < 1:
            raise ValueError("chains must be a positive integer")
        starts = _ensure_finite_grad_starts(
            target, vi_source.initial_points(eff_chains, seed=None), seed
        )
    elif starts is None:
        if chains is not None and (isinstance(chains, bool) or not isinstance(chains, (int, np.integer)) or int(chains) < 1):
            raise ValueError("chains must be a positive integer")
        eff_chains = 4 if chains is None else int(chains)
        want_auto_vi = (ensemble_warmup is True) or (
            ensemble_warmup == "auto"
            and eff_chains >= 16
            and use_vi_plan
            and transport != "none"
        )
        if want_auto_vi:
            vi_source = fit_vi(
                target,
                draws=max(eff_chains * 4, PSIS_DRAWS),
                transport=transport,
                threads=threads,
                refine="never",
                seed=seed,
                warn_unreliable=False,
            )
            auto_vi_fitted = True
            starts = _ensure_finite_grad_starts(
                target, vi_source.initial_points(eff_chains, seed=None), seed
            )
        else:
            starts = _default_unconstrained_starts(target, eff_chains, seed)
    elif chains is not None:
        starts_tmp = np.asarray(starts, dtype=np.float64)
        if starts_tmp.ndim == 2 and len(starts_tmp) != int(chains):
            raise ValueError("starts row count does not match chains")

    starts = np.array(starts, dtype=np.float64, copy=True)
    valid_warmup = warmup is None or (
        isinstance(warmup, (int, np.integer)) and not isinstance(warmup, bool) and warmup >= 0
    )
    if (
        starts.ndim != 2
        or min(starts.shape) < 1
        or not np.isfinite(starts).all()
        or not isinstance(draws, (int, np.integer))
        or isinstance(draws, bool)
        or draws < 1
        or not valid_warmup
    ):
        raise ValueError("Invalid starts, warmup, or draw counts")

    n_chains, dim = starts.shape
    draws = int(draws)
    transport_mode = {"none": 0, "affine": 1, "auto": 2, "woodbury": 3}[transport]
    use_ensemble = (ensemble_warmup is True) or (
        ensemble_warmup == "auto"
        and n_chains >= 16
        and vi_source is not None
        and use_vi_plan
    )
    if use_ensemble and draws < 250:
        short_frac = min(1.0, max(0.0, (250.0 - float(draws)) / 150.0))
        eff_khat_threshold = PSIS_KHAT_THRESHOLD - 0.05 * short_frac
        eff_ess_threshold = PSIS_ESS_THRESHOLD + 0.15 * short_frac
    else:
        eff_khat_threshold = PSIS_KHAT_THRESHOLD
        eff_ess_threshold = PSIS_ESS_THRESHOLD

    is_stan = isinstance(target, StanTarget)
    if is_stan:
        if target.dimension != dim:
            raise ValueError("starts dimension does not match StanTarget.dimension")
        batch_lib = batch or target.batch
        density_check = target.select_density(starts)
        lp_starts, grad_starts = target.evaluate(starts, score=True, strict=True)
        if not (np.isfinite(lp_starts).all() and np.isfinite(grad_starts).all()):
            raise ValueError("Every starting point must have finite log density and gradient")
        backend = target
    else:
        batch_lib = batch or load_batch()
        backend = PythonTargetAdapter(target, dim)
        if auto_vi_fitted and vi_source is not None and isinstance(vi_source.diagnostics, Mapping):
            backend.score_calls += int(vi_source.diagnostics.get("gradient_calls", 0))
            backend.lp_calls += int(vi_source.diagnostics.get("log_density_calls", 0))
            backend.invalid_pilot += int(vi_source.diagnostics.get("invalid_evaluations", 0))
        density_check = backend.validate_starts(starts)

    kernel_lib = load_kernel()
    chain_streams = np.random.SeedSequence(seed).spawn(n_chains)
    substreams = [s.spawn(5) for s in chain_streams]

    plans: list[NativePlan] = []
    owns_plan: list[bool] = []
    preparation_forced_nuts = False
    ensemble_meta: dict | None = None
    ensemble_psis_override: dict | None = None
    winning_pool_q: np.ndarray | None = None
    winning_pool_raw_lw: np.ndarray | None = None
    try:
        if use_ensemble:
            def _psis_rank(p: dict) -> tuple:
                v_ok = bool(p.get("valid", False)) and np.isfinite(p.get("k_hat", float("inf")))
                gate_ok = (
                    v_ok
                    and float(p["k_hat"]) < eff_khat_threshold
                    and float(p.get("ess_fraction", 0.0)) >= eff_ess_threshold
                )
                chart_ok = (
                    v_ok
                    and float(p["k_hat"]) < PSIS_KHAT_THRESHOLD
                    and float(p.get("ess_fraction", 0.0)) >= PSIS_ESS_THRESHOLD
                )
                kv = float(p["k_hat"]) if v_ok else 1e9
                ef = float(p.get("ess_fraction", 0.0)) if v_ok else 0.0
                return (1 if gate_ok else 0, 1 if chart_ok else 0, 1 if v_ok else 0, -kv, ef)

            def _make_dispersed_starts(rng_d: np.random.Generator, count: int) -> np.ndarray:
                out_s = np.empty((count, dim), dtype=np.float64)
                for idx_s in range(count):
                    placed = False
                    for rad in (0.0 if idx_s == 0 else 2.0, 2.0, 0.5, 0.1, 0.01):
                        cand = (
                            np.zeros((1, dim), dtype=np.float64)
                            if rad == 0.0
                            else rng_d.uniform(-rad, rad, size=(1, dim))
                        )
                        try:
                            if is_stan:
                                lp_c, g_c = backend.evaluate(cand, score=True, strict=False)
                            else:
                                # A custom Python target is wrapped by PythonTargetAdapter, which has no evaluate.
                                backend.score_calls += 1
                                lp_c, g_c = backend.target.evaluate(cand, score=True, strict=False)
                        except FloatingPointError:
                            if not is_stan:
                                backend.invalid_pilot += 1
                            continue
                        if np.isfinite(lp_c[0]) and np.all(np.isfinite(g_c)):
                            out_s[idx_s] = cand[0]
                            placed = True
                            break
                    if not placed:
                        out_s[idx_s] = starts[idx_s % len(starts)]
                return out_s

            if _initial_plans is not None:
                shared_plan = _initial_plans[0]
                plans = [shared_plan] * n_chains
                owns_plan = [False] * n_chains
            elif transport_mode == 0:
                shared_plan = _prepare_chain(
                    kernel_lib, backend, is_stan, starts[0], _seed64(substreams[0][0]), 0
                )
                plans = [shared_plan] * n_chains
                owns_plan = [True] + [False] * (n_chains - 1)
            else:
                if vi_source is None:
                    from .vi import fit_vi as _fit_vi_shared

                    vi_source = _fit_vi_shared(
                        target,
                        start=starts[0],
                        draws=max(n_chains * 4, PSIS_DRAWS),
                        transport=transport,
                        threads=threads,
                        refine="never",
                        seed=seed,
                        warn_unreliable=False,
                    )
                    if not is_stan and isinstance(vi_source.diagnostics, Mapping):
                        backend.score_calls += int(vi_source.diagnostics.get("gradient_calls", 0))
                        backend.lp_calls += int(vi_source.diagnostics.get("log_density_calls", 0))
                        backend.invalid_pilot += int(vi_source.diagnostics.get("invalid_evaluations", 0))

                raw_vi_psis = (
                    vi_source.diagnostics.get("primary_chart_psis")
                    if isinstance(getattr(vi_source, "diagnostics", None), dict)
                    and isinstance(vi_source.diagnostics.get("primary_chart_psis"), dict)
                    else vi_source.psis
                )
                best_psis = dict(raw_vi_psis) if isinstance(raw_vi_psis, dict) else {"valid": False, "k_hat": float("inf"), "ess_fraction": 0.0}
                best_rank = _psis_rank(best_psis)
                primary_elbo = (
                    vi_source.diagnostics.get("primary_chart_elbo")
                    if isinstance(getattr(vi_source, "diagnostics", None), Mapping)
                    else None
                )
                if primary_elbo is not None and np.isfinite(primary_elbo):
                    vi_elbo = float(primary_elbo)
                else:
                    vi_rw = vi_source.raw_log_ratios[np.isfinite(vi_source.raw_log_ratios)]
                    vi_elbo = float(np.mean(vi_rw)) if len(vi_rw) > 0 else -float("inf")
                best_min_sd = (
                    float(np.nanmin(vi_source.marginal_scales))
                    if len(vi_source.marginal_scales) > 0 and np.any(np.isfinite(vi_source.marginal_scales))
                    else 1.0
                )
                winning_scout: NativePlan | None = None
                winning_starts: np.ndarray | None = None

                # When Stein-IV VI fails the base PSIS chart check, run parallel entropy-regularized
                # _prepare_chain scouts and select among charts near the top ELBO.
                if best_rank[1] == 0:
                    scout_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x534354,)))
                    n_scouts = min(4 if dim <= 64 else 2, n_chains)
                    scout_inits = _make_dispersed_starts(scout_rng, n_scouts)
                    scout_plans: list[NativePlan | None] = []
                    if is_stan and n_scouts > 1:
                        def _scout_task(s_idx: int, m_ptr, cnt: WeftEvalCounts):
                            s_seed = _seed64(substreams[s_idx][0])
                            try:
                                return _prepare_chain(
                                    kernel_lib,
                                    backend,
                                    True,
                                    scout_inits[s_idx],
                                    s_seed,
                                    transport_mode,
                                    model_ptr=m_ptr,
                                    out_counts=cnt,
                                )
                            except FloatingPointError:
                                return None

                        scout_plans = _parallel_stan_chains(backend, threads, n_scouts, _scout_task)
                    else:
                        for s_idx in range(n_scouts):
                            try:
                                scout_plans.append(
                                    _prepare_chain(
                                        kernel_lib,
                                        backend,
                                        is_stan,
                                        scout_inits[s_idx],
                                        _seed64(substreams[s_idx][0]),
                                        transport_mode,
                                    )
                                )
                            except FloatingPointError:
                                scout_plans.append(None)

                    n_eval_s = max(PSIS_DRAWS, n_chains * 4)
                    from .vi import _systematic_sir

                    evaluated_scouts: list[tuple[int, NativePlan, float, tuple, dict, float, np.ndarray, np.ndarray, np.ndarray]] = []
                    max_elbo = vi_elbo
                    for s_idx, sp in enumerate(scout_plans):
                        if sp is None:
                            continue
                        try:
                            z_s = latent_mixture_draw(scout_rng, n_eval_s, dim)
                            q_s, lp_s = _evaluate_latent(
                                kernel_lib, backend, is_stan, sp, z_s, threads=threads
                            )
                            lw_s = lp_s - latent_mixture_logpdf(z_s)
                            lw_fin = lw_s[np.isfinite(lw_s)]
                            if len(lw_fin) < 16:
                                sp.close()
                                continue
                            elbo_s = float(np.mean(lw_fin))
                            if elbo_s > max_elbo:
                                max_elbo = elbo_s
                            sm_lw, ps_s = psis_smooth_weights(lw_s)
                            rk_s = _psis_rank(ps_s)
                            finite_rows = np.all(np.isfinite(q_s), axis=1)
                            sd_min_s = (
                                float(np.min(np.std(q_s[finite_rows], axis=0)))
                                if int(np.count_nonzero(finite_rows)) >= 8
                                else 0.0
                            )
                            evaluated_scouts.append((s_idx, sp, elbo_s, rk_s, ps_s, sd_min_s, q_s, sm_lw, lw_s))
                        except FloatingPointError:
                            sp.close()

                    # Only consider candidate charts within 8 nats of the highest-ELBO basin
                    # so a locally Gaussian flatland mode with lower evidence never beats the posterior mode.
                    elbo_floor = max_elbo - 8.0 if np.isfinite(max_elbo) else -float("inf")
                    if vi_elbo < elbo_floor:
                        best_rank = (-1, -1, -1, -1e9, 0.0)

                    for s_idx, sp, elbo_s, rk_s, ps_s, sd_min_s, q_s, sm_lw, lw_s in evaluated_scouts:
                        if elbo_s >= elbo_floor and rk_s > best_rank:
                            if winning_scout is not None:
                                winning_scout.close()
                            winning_scout = sp
                            best_psis = ps_s
                            best_rank = rk_s
                            best_min_sd = sd_min_s
                            winning_pool_q = q_s
                            winning_pool_raw_lw = lw_s
                            sir_s = _systematic_sir(scout_rng, q_s, sm_lw, max(n_chains * 2, 128))
                            uniq: list[np.ndarray] = []
                            seen_b: set[bytes] = set()
                            order_w = np.argsort(-np.where(np.isfinite(sm_lw), sm_lw, -np.inf))
                            for cand_row in list(sir_s) + [q_s[int(i)] for i in order_w]:
                                if np.all(np.isfinite(cand_row)):
                                    kb = np.ascontiguousarray(cand_row, dtype=np.float64).tobytes()
                                    if kb not in seen_b:
                                        seen_b.add(kb)
                                        uniq.append(np.ascontiguousarray(cand_row, dtype=np.float64))
                                        if len(uniq) == n_chains:
                                            break
                            while len(uniq) < n_chains:
                                base_r = uniq[len(uniq) % max(1, len(uniq))] if uniq else scout_inits[s_idx]
                                uniq.append(np.ascontiguousarray(base_r + 1e-2 * scout_rng.normal(size=dim), dtype=np.float64))
                            winning_starts = np.stack(uniq[:n_chains])
                        else:
                            sp.close()

                # If even the best chart collapsed onto a boundary/funnel singularity (< 5e-4 SD with failed PSIS),
                # fall back to dispersed unconstrained starts so chains aren't trapped in a 1e-5 basis.
                if best_rank[1] == 0 and float(best_psis.get("k_hat", 99.0)) >= 0.70 and best_min_sd < 5e-4:
                    if winning_scout is not None:
                        winning_scout.close()
                        winning_scout = None
                    winning_pool_q = None
                    winning_pool_raw_lw = None
                    disp_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0x44495350,)))
                    starts = _make_dispersed_starts(disp_rng, n_chains)
                    shared_plan = _prepare_chain(
                        kernel_lib, backend, is_stan, starts[0], _seed64(substreams[0][0]), 0
                    )
                    plans = [shared_plan] * n_chains
                    owns_plan = [True] + [False] * (n_chains - 1)
                    preparation_forced_nuts = True
                elif winning_scout is not None:
                    shared_plan = winning_scout
                    if winning_starts is not None:
                        starts = winning_starts
                    plans = [shared_plan] * n_chains
                    owns_plan = [True] + [False] * (n_chains - 1)
                    # Re-audit a gate-passing scout on an independent holdout batch so selecting the best
                    # of multiple scouts does not admit a lucky sample; pool both batches for MTM starts.
                    if best_rank[0] == 1 and (kernel == "auto" or kernel == "mtm"):
                        hold_rng = np.random.default_rng(_seed64(substreams[0][1]))
                        z_hold = latent_mixture_draw(hold_rng, PSIS_DRAWS, dim)
                        q_hold, lp_hold = _evaluate_latent(
                            kernel_lib, backend, is_stan, shared_plan, z_hold, threads=threads
                        )
                        lw_hold = lp_hold - latent_mixture_logpdf(z_hold)
                        ensemble_psis_override = psis_diagnostics(lw_hold)
                        if winning_pool_q is not None and winning_pool_raw_lw is not None:
                            winning_pool_q = np.vstack([winning_pool_q, q_hold])
                            winning_pool_raw_lw = np.concatenate([winning_pool_raw_lw, lw_hold])
                    else:
                        ensemble_psis_override = best_psis
                else:
                    shared_plan = vi_source.to_plan()
                    plans = [shared_plan] * n_chains
                    owns_plan = [True] + [False] * (n_chains - 1)
                    ensemble_psis_override = best_psis
        elif _initial_plans is not None:
            if len(_initial_plans) != n_chains:
                raise ValueError("_initial_plans length must match starts chain count")
            for p in _initial_plans:
                plans.append(p)
                owns_plan.append(False)
        elif vi_source is not None and use_vi_plan and transport_mode != 0:
            for _ in range(n_chains):
                plans.append(vi_source.to_plan())
                owns_plan.append(True)
        elif is_stan:
            def _prep_task(c_idx: int, m_ptr, cnt: WeftEvalCounts):
                prep_seed = _seed64(substreams[c_idx][0])
                try:
                    return (
                        _prepare_chain(
                            kernel_lib,
                            backend,
                            True,
                            starts[c_idx],
                            prep_seed,
                            transport_mode,
                            model_ptr=m_ptr,
                            out_counts=cnt,
                        ),
                        False,
                    )
                except FloatingPointError as exc:
                    if kernel == "auto" and transport in ("auto", "woodbury"):
                        cnt_fb = WeftEvalCounts()
                        pl = _prepare_chain(
                            kernel_lib,
                            backend,
                            True,
                            starts[c_idx],
                            prep_seed,
                            0,
                            model_ptr=m_ptr,
                            out_counts=cnt_fb,
                        )
                        cnt.grad_calls += cnt_fb.grad_calls
                        cnt.lp_calls += cnt_fb.lp_calls
                        cnt.invalid_calls += cnt_fb.invalid_calls
                        pl.diagnostics["preparation_fallback"] = str(exc)
                        return pl, True
                    raise

            prep_out = _parallel_stan_chains(backend, threads, n_chains, _prep_task)
            for pl, fb_flag in prep_out:
                plans.append(pl)
                owns_plan.append(True)
                if fb_flag:
                    preparation_forced_nuts = True
        else:
            for c in range(n_chains):
                prep_seed = _seed64(substreams[c][0])
                try:
                    plan = _prepare_chain(
                        kernel_lib, backend, is_stan, starts[c], prep_seed, transport_mode
                    )
                except FloatingPointError as exc:
                    if kernel == "auto" and transport in ("auto", "woodbury"):
                        plan = _prepare_chain(kernel_lib, backend, is_stan, starts[c], prep_seed, 0)
                        plan.diagnostics["preparation_fallback"] = str(exc)
                        preparation_forced_nuts = True
                    else:
                        raise
                plans.append(plan)
                owns_plan.append(True)

        chain_psis: list[dict] = []
        gate1_psis: list[dict] = []
        gate2_psis: list[dict | None] = [None] * n_chains
        refit_records: list[dict | None] = [None] * n_chains
        chain_starts = starts.copy()
        chain_burst_done = [0] * n_chains

        if kernel == "mtm" or (kernel == "auto" and transport_mode != 0 and not preparation_forced_nuts):
            if use_ensemble and ensemble_psis_override is not None:
                for _ in range(n_chains):
                    diag1 = dict(ensemble_psis_override)
                    gate1_psis.append(diag1)
                    chain_psis.append(diag1)
            elif vi_source is not None and (use_vi_plan or use_ensemble) and isinstance(vi_source.psis, dict) and "k_hat" in vi_source.psis:
                src_psis = (
                    vi_source.diagnostics.get("primary_chart_psis")
                    if isinstance(getattr(vi_source, "diagnostics", None), dict)
                    and isinstance(vi_source.diagnostics.get("primary_chart_psis"), dict)
                    and "k_hat" in vi_source.diagnostics.get("primary_chart_psis", {})
                    else vi_source.psis
                )
                for _ in range(n_chains):
                    diag1 = dict(src_psis)
                    gate1_psis.append(diag1)
                    chain_psis.append(diag1)
            elif use_ensemble:
                psis_rng = np.random.default_rng(_seed64(substreams[0][1]))
                z_psis = latent_mixture_draw(psis_rng, PSIS_DRAWS, dim)
                _, lp_psis = _evaluate_latent(
                    kernel_lib, backend, is_stan, plans[0], z_psis, threads=threads
                )
                diag1 = psis_diagnostics(lp_psis - latent_mixture_logpdf(z_psis))
                for _ in range(n_chains):
                    gate1_psis.append(dict(diag1))
                    chain_psis.append(dict(diag1))
            else:
                for c in range(n_chains):
                    psis_rng = np.random.default_rng(_seed64(substreams[c][1]))
                    z_psis = latent_mixture_draw(psis_rng, PSIS_DRAWS, dim)
                    _, lp_psis = _evaluate_latent(
                        kernel_lib, backend, is_stan, plans[c], z_psis, threads=threads
                    )
                    lw_psis = lp_psis - latent_mixture_logpdf(z_psis)
                    diag1 = psis_diagnostics(lw_psis)
                    gate1_psis.append(diag1)
                    chain_psis.append(diag1)

        def _chain_passes(p: dict) -> bool:
            return bool(
                p["valid"]
                and p["k_hat"] < eff_khat_threshold
                and p["ess_fraction"] >= eff_ess_threshold
            )

        gate1_passed = bool(chain_psis and all(_chain_passes(p) for p in chain_psis))

        # Stage 2 Warmup pi-side Stein / Woodbury refitting & PSIS Gate #2:
        # When PSIS Gate #1 has k_hat >= 0.5 (or ESS < 0.50), run a short 75-150 transition
        # trajectory burst, refit the chart on collected pi-states and scores (zero extra
        # target calls), and evaluate PSIS Gate #2.
        planned_orbital_warmup = 500 if warmup is None else int(warmup)
        # Skip the 75-step burst refit when a pre-fitted full-batch WeftVI chart is supplied
        # in high dimension (dim > 64): ~57 burst states are rank-deficient (n < d) relative
        # to the multi-thousand-gradient Stein-IV chart and only add rejected refit overhead.
        if (
            kernel == "auto"
            and warmup_refit
            and not use_ensemble
            and not (vi_source is not None and use_vi_plan and dim > 64)
            and bool(chain_psis)
            and not gate1_passed
            and transport_mode != 0
            and not preparation_forced_nuts
            and planned_orbital_warmup >= 150
        ):
            burst_steps = min(max(75, planned_orbital_warmup // 5), 150)
            allow_wb = transport in ("auto", "woodbury")
            cand_plans: list[NativePlan | None] = [None] * n_chains
            cand_terms: list[np.ndarray | None] = [None] * n_chains
            mtm_still_possible = True
            try:
                all_affine = all(
                    plans[c].diagnostics.get("selected_kind", "affine") == "affine"
                    and not bool(plans[c].diagnostics.get("diagonal_fallback", False))
                    and not _chain_passes(chain_psis[c])
                    for c in range(n_chains)
                )
                if is_stan and all_affine and n_chains > 1:
                    def _refit_task(c_idx: int, m_ptr, cnt: WeftEvalCounts):
                        refit_seed = _seed64(substreams[c_idx][3])
                        try:
                            out_r = _warmup_refit_chain(
                                kernel_lib,
                                backend,
                                True,
                                plans[c_idx],
                                starts[c_idx],
                                refit_seed,
                                burst_steps,
                                start_policy,
                                allow_woodbury=allow_wb,
                                model_ptr=m_ptr,
                                out_counts=cnt,
                            )
                            return out_r, None
                        except FloatingPointError as exc:
                            return None, str(exc)

                    refit_out = _parallel_stan_chains(backend, threads, n_chains, _refit_task)
                    for c, (ok_val, err_txt) in enumerate(refit_out):
                        p1 = chain_psis[c]
                        if err_txt is not None or ok_val is None:
                            refit_records[c] = {"adopted": False, "error": err_txt or "refit failed"}
                            mtm_still_possible = False
                            continue
                        cand_plan, term_q, r_diag = ok_val
                        psis2_rng = np.random.default_rng(_seed64(substreams[c][4]))
                        z_psis2 = latent_mixture_draw(psis2_rng, PSIS_DRAWS, dim)
                        _, lp_psis2 = _evaluate_latent(
                            kernel_lib, backend, is_stan, cand_plan, z_psis2, threads=threads
                        )
                        p2 = psis_diagnostics(lp_psis2 - latent_mixture_logpdf(z_psis2))
                        gate2_psis[c] = p2
                        if not _chain_passes(p2):
                            mtm_still_possible = False
                        r_diag["gate1_k_hat"] = p1["k_hat"]
                        r_diag["gate2_k_hat"] = p2["k_hat"]
                        refit_records[c] = r_diag
                        cand_plans[c] = cand_plan
                        cand_terms[c] = term_q
                else:
                    for c in range(n_chains):
                        p1 = chain_psis[c]
                        if _chain_passes(p1):
                            continue
                        orig_kind_c = plans[c].diagnostics.get("selected_kind", "affine")
                        diag_fb_c = bool(plans[c].diagnostics.get("diagonal_fallback", False))
                        if not mtm_still_possible and (orig_kind_c != "affine" or diag_fb_c):
                            continue
                        refit_seed = _seed64(substreams[c][3])
                        try:
                            cand_plan, term_q, r_diag = _warmup_refit_chain(
                                kernel_lib,
                                backend,
                                is_stan,
                                plans[c],
                                starts[c],
                                refit_seed,
                                burst_steps,
                                start_policy,
                                allow_woodbury=allow_wb,
                            )
                        except FloatingPointError as exc:
                            refit_records[c] = {"adopted": False, "error": str(exc)}
                            mtm_still_possible = False
                            continue

                        psis2_rng = np.random.default_rng(_seed64(substreams[c][4]))
                        z_psis2 = latent_mixture_draw(psis2_rng, PSIS_DRAWS, dim)
                        _, lp_psis2 = _evaluate_latent(
                            kernel_lib, backend, is_stan, cand_plan, z_psis2, threads=threads
                        )
                        p2 = psis_diagnostics(lp_psis2 - latent_mixture_logpdf(z_psis2))
                        gate2_psis[c] = p2
                        if not _chain_passes(p2):
                            mtm_still_possible = False
                        r_diag["gate1_k_hat"] = p1["k_hat"]
                        r_diag["gate2_k_hat"] = p2["k_hat"]
                        refit_records[c] = r_diag
                        cand_plans[c] = cand_plan
                        cand_terms[c] = term_q

                can_mtm_all = all(
                    _chain_passes(chain_psis[c])
                    or (gate2_psis[c] is not None and _chain_passes(gate2_psis[c]))
                    for c in range(n_chains)
                )

                for c in range(n_chains):
                    cand_plan = cand_plans[c]
                    if cand_plan is None:
                        continue
                    p1 = chain_psis[c]
                    p2 = gate2_psis[c]
                    r_diag = refit_records[c]
                    assert p2 is not None and r_diag is not None
                    p1_k = p1["k_hat"] if np.isfinite(p1["k_hat"]) else float("inf")
                    p2_k = p2["k_hat"] if np.isfinite(p2["k_hat"]) else float("inf")

                    if can_mtm_all:
                        adopt = _chain_passes(p2)
                    else:
                        init_rms = r_diag.get("initial_score_residual_rms")
                        sel_rms = r_diag.get("selected_score_residual_rms")
                        rms_improved = bool(
                            init_rms is not None
                            and sel_rms is not None
                            and sel_rms < 0.85 * init_rms
                        )
                        orig_kind = plans[c].diagnostics.get("selected_kind", "affine")
                        diag_fb = bool(plans[c].diagnostics.get("diagonal_fallback", False))
                        adopt = bool(
                            orig_kind == "affine"
                            and not diag_fb
                            and p2["valid"]
                            and rms_improved
                            and sel_rms is not None
                            and sel_rms < 0.75
                            and (not p1["valid"] or p2_k < p1_k - 0.05)
                        )

                    r_diag["adopted"] = adopt
                    if adopt:
                        if owns_plan[c]:
                            plans[c].close()
                        plans[c] = cand_plan
                        cand_plans[c] = None
                        owns_plan[c] = True
                        chain_psis[c] = p2
                        if cand_terms[c] is not None and np.all(np.isfinite(cand_terms[c])):
                            chain_starts[c] = cand_terms[c]
                            chain_burst_done[c] = burst_steps
                    else:
                        cand_plan.close()
                        cand_plans[c] = None
            finally:
                for cp in cand_plans:
                    if cp is not None:
                        cp.close()

        gate_passed = bool(chain_psis and all(_chain_passes(p) for p in chain_psis))

        if kernel == "mtm":
            selected_kernel = "variational_mtm"
        elif kernel == "gist":
            selected_kernel = "gist"
        elif kernel == "nuts" or transport_mode == 0 or preparation_forced_nuts:
            selected_kernel = "nuts"
        elif gate_passed:
            selected_kernel = "variational_mtm"
        elif transport == "woodbury":
            selected_kernel = "gist"
        else:
            selected_kernel = "nuts"

        result = np.empty((n_chains, draws, dim), dtype=np.float64)
        acceptance: list[float] = []
        nuts_chains: list[dict] = []
        gist_chains: list[dict] = []
        tries: int | None = None
        proposals: int | None = None
        rejected_proposals: int | None = None

        if selected_kernel == "variational_mtm":
            min_ess_frac = min((p["ess_fraction"] for p in chain_psis), default=0.0)
            psis_tails = [float(p.get("max_weight_ratio", float("inf"))) for p in chain_psis]
            raw_tails = [float(p.get("max_raw_weight_ratio", float("inf"))) for p in chain_psis]
            fin_psis_tails = [w for w in psis_tails if math.isfinite(w)]
            fin_raw_tails = [w for w in raw_tails if math.isfinite(w)]
            unbounded_tail = bool(chain_psis) and not fin_psis_tails and not fin_raw_tails
            max_psis_tail = max(fin_psis_tails) if fin_psis_tails else (max(fin_raw_tails) if fin_raw_tails else 1.0)
            max_raw_tail = max(fin_raw_tails) if fin_raw_tails else max_psis_tail
            tail_for_tries = float("inf") if unbounded_tail else max(max_psis_tail, max_raw_tail)
            fin_k_vals = [float(p["k_hat"]) for p in chain_psis if np.isfinite(p.get("k_hat", float("inf")))]
            max_k_for_tries = (
                float("inf")
                if any(not np.isfinite(p.get("k_hat", float("inf"))) for p in chain_psis)
                else (max(fin_k_vals) if fin_k_vals else 0.0)
            )
            if min_ess_frac >= 0.90 and max_k_for_tries <= 0.25 and tail_for_tries <= 3.5:
                tries = 1
            elif min_ess_frac >= 0.35 and tail_for_tries <= 80.0:
                tries = 4
            else:
                tries = 8

            if use_ensemble:
                if unbounded_tail or not gate_passed:
                    default_mtm_warmup = 256
                else:
                    k_pos = max(0.0, min(0.70, max_k_for_tries if math.isfinite(max_k_for_tries) else 0.70))
                    horizon_ratio = max(1.0, float(n_chains * (20 + draws) * tries) / float(PSIS_DRAWS))
                    eff_tail = max(max_psis_tail, 0.75 * max_raw_tail) * (horizon_ratio ** k_pos)
                    default_mtm_warmup = min(
                        256, max(20, int(math.ceil(3.0 * eff_tail / float(tries))))
                    )
            else:
                default_mtm_warmup = 128
            actual_warmup = default_mtm_warmup if warmup is None else int(warmup)
            proposals = n_chains * (actual_warmup + draws) * tries
            rejected_proposals = 0
            if use_ensemble and n_chains > 1:
                starts_from_pool = False
                if start_policy == "original" and not preparation_forced_nuts:
                    mtm_init_rng = np.random.default_rng(
                        np.random.SeedSequence(seed, spawn_key=(0x4D544D53,))
                    )
                    if winning_pool_q is not None and winning_pool_raw_lw is not None:
                        from .vi import _systematic_sir

                        valid_rows = np.all(np.isfinite(winning_pool_q), axis=1) & np.isfinite(
                            winning_pool_raw_lw
                        )
                        if np.any(valid_rows):
                            chain_starts = _systematic_sir(
                                mtm_init_rng,
                                winning_pool_q[valid_rows],
                                winning_pool_raw_lw[valid_rows],
                                n_chains,
                            )
                            starts_from_pool = True
                    elif auto_starts and vi_source is not None:
                        chain_starts = vi_source._raw_sir_starts(n_chains, mtm_init_rng)
                        starts_from_pool = True
                result, acceptance, rejected_proposals = _run_mtm_ensemble(
                    kernel_lib,
                    batch_lib,
                    backend,
                    is_stan,
                    plans[0],
                    chain_starts,
                    substreams,
                    actual_warmup,
                    draws,
                    tries,
                    start_policy,
                    threads=threads,
                    starts_from_pool=starts_from_pool,
                )
            else:
                for c in range(n_chains):
                    sample_seed = _seed64(substreams[c][2])
                    chain_draws, acc, chain_rejected = _run_mtm_chain(
                        kernel_lib,
                        batch_lib,
                        backend,
                        is_stan,
                        plans[c],
                        chain_starts[c],
                        sample_seed,
                        actual_warmup,
                        draws,
                        tries,
                        start_policy,
                        threads=threads,
                    )
                    result[c] = chain_draws
                    acceptance.append(acc)
                    rejected_proposals += chain_rejected
        elif selected_kernel == "gist":
            actual_warmup = 400 if warmup is None else int(warmup)
            if is_stan:
                def _gist_task(c_idx: int, m_ptr, cnt: WeftEvalCounts):
                    rem_warmup = (
                        max(50, actual_warmup - chain_burst_done[c_idx])
                        if chain_burst_done[c_idx] > 0 and actual_warmup >= 100
                        else actual_warmup
                    )
                    sample_seed = _seed64(substreams[c_idx][2])
                    return _run_gist_chain(
                        kernel_lib,
                        backend,
                        True,
                        plans[c_idx],
                        chain_starts[c_idx],
                        sample_seed,
                        rem_warmup,
                        draws,
                        start_policy,
                        model_ptr=m_ptr,
                        out_counts=cnt,
                    )

                gist_out = _parallel_stan_chains(backend, threads, n_chains, _gist_task)
                for c, (chain_draws, g_diag) in enumerate(gist_out):
                    result[c] = chain_draws
                    gist_chains.append(g_diag)
                    acceptance.append(float(g_diag.get("accept_rate", 0.0)))
            else:
                for c in range(n_chains):
                    rem_warmup = (
                        max(50, actual_warmup - chain_burst_done[c])
                        if chain_burst_done[c] > 0 and actual_warmup >= 100
                        else actual_warmup
                    )
                    sample_seed = _seed64(substreams[c][2])
                    chain_draws, g_diag = _run_gist_chain(
                        kernel_lib,
                        backend,
                        is_stan,
                        plans[c],
                        chain_starts[c],
                        sample_seed,
                        rem_warmup,
                        draws,
                        start_policy,
                    )
                    result[c] = chain_draws
                    gist_chains.append(g_diag)
                    acceptance.append(float(g_diag.get("accept_rate", 0.0)))
        else:
            default_nuts_warmup = 20 if use_ensemble else 500
            if use_ensemble and preparation_forced_nuts and dim >= 32:
                # Cold-started fallback after singular VI collapse needs O(log/sqrt d) drift steps into typical set.
                eff_ens_warmup = max(int(warmup or 20), min(80, 20 + dim // 5))
            else:
                eff_ens_warmup = default_nuts_warmup if warmup is None else int(warmup)
            actual_warmup = eff_ens_warmup if use_ensemble else (default_nuts_warmup if warmup is None else int(warmup))
            if use_ensemble:
                ens_seed = _seed64(np.random.SeedSequence(seed, spawn_key=(0x454E53,)))
                result, ensemble_meta = _run_ensemble_nuts(
                    kernel_lib,
                    backend,
                    is_stan,
                    plans[0],
                    chain_starts,
                    ens_seed,
                    actual_warmup,
                    draws,
                    start_policy,
                    threads=threads,
                )
                nuts_chains = list(ensemble_meta.get("nuts_chains", []))
            elif is_stan:
                def _nuts_task(c_idx: int, m_ptr, cnt: WeftEvalCounts):
                    rem_warmup = (
                        max(250, actual_warmup - chain_burst_done[c_idx])
                        if chain_burst_done[c_idx] > 0 and actual_warmup >= 300
                        else actual_warmup
                    )
                    sample_seed = _seed64(substreams[c_idx][2])
                    return _run_nuts_chain(
                        kernel_lib,
                        backend,
                        True,
                        plans[c_idx],
                        chain_starts[c_idx],
                        sample_seed,
                        rem_warmup,
                        draws,
                        start_policy,
                        model_ptr=m_ptr,
                        out_counts=cnt,
                    )

                nuts_out = _parallel_stan_chains(backend, threads, n_chains, _nuts_task)
                for c, (chain_draws, p_diag) in enumerate(nuts_out):
                    result[c] = chain_draws
                    nuts_chains.append(p_diag)
            else:
                for c in range(n_chains):
                    rem_warmup = (
                        max(250, actual_warmup - chain_burst_done[c])
                        if chain_burst_done[c] > 0 and actual_warmup >= 300
                        else actual_warmup
                    )
                    sample_seed = _seed64(substreams[c][2])
                    chain_draws, p_diag = _run_nuts_chain(
                        kernel_lib,
                        backend,
                        is_stan,
                        plans[c],
                        chain_starts[c],
                        sample_seed,
                        rem_warmup,
                        draws,
                        start_policy,
                    )
                    result[c] = chain_draws
                    nuts_chains.append(p_diag)

        finite_khats = [p["k_hat"] for p in chain_psis if np.isfinite(p["k_hat"])]
        has_inf_khat = any(not np.isfinite(p["k_hat"]) for p in chain_psis)
        max_k_hat = (
            float("inf")
            if has_inf_khat
            else (float(max(finite_khats)) if finite_khats else None)
        )
        min_ess = float(min(p["ess_fraction"] for p in chain_psis)) if chain_psis else None
        psis_w_vals = [float(p.get("max_weight_ratio", float("inf"))) for p in chain_psis]
        raw_w_vals = [float(p.get("max_raw_weight_ratio", float("inf"))) for p in chain_psis]
        max_weight_ratio = (
            (float("inf") if any(not math.isfinite(w) for w in psis_w_vals) else float(max(psis_w_vals)))
            if chain_psis
            else None
        )
        max_raw_weight_ratio = (
            (float("inf") if any(not math.isfinite(w) for w in raw_w_vals) else float(max(raw_w_vals)))
            if chain_psis
            else None
        )

        info = {
            "production_kernel": selected_kernel,
            "requested_kernel": kernel,
            "requested_transport": transport,
            "start_policy": start_policy,
            "warmup": actual_warmup,
            "draws": draws,
            "chains": n_chains,
            "dimension": dim,
            "density_check": density_check,
            "psis_gate": {
                "evaluated": bool(chain_psis),
                "passed": gate_passed,
                "gate1_passed": gate1_passed,
                "draws_per_chain": PSIS_DRAWS if chain_psis else 0,
                "k_hat_threshold": eff_khat_threshold,
                "ess_fraction_threshold": eff_ess_threshold,
                "max_k_hat": max_k_hat,
                "min_ess_fraction": min_ess,
                "max_weight_ratio": max_weight_ratio,
                "max_raw_weight_ratio": max_raw_weight_ratio,
                "chains": chain_psis,
                "gate1_chains": gate1_psis,
                "gate2_chains": gate2_psis,
                "warmup_refit": refit_records,
            },
            "transport_chains": [p.diagnostics for p in plans],
            "tries": tries,
            "proposals": proposals,
            "rejected_proposals": rejected_proposals,
            "acceptance": acceptance,
            "nuts_chains": nuts_chains,
            "gist_chains": gist_chains,
            "ensemble_warmup": bool(use_ensemble),
            "ensemble_details": (
                {k: v for k, v in ensemble_meta.items() if k != "nuts_chains"}
                if ensemble_meta is not None
                else None
            ),
            "gradient_calls": int(backend.score_calls),
            "log_density_calls": int(backend.lp_calls),
            "invalid_pilot_evaluations": int(backend.invalid_pilot),
            "wall_seconds": float(time.perf_counter() - t_sample0),
            "compile_seconds": float(compile_elapsed),
        }
        info["health"] = _sampler_health(info)
        if info["health"] is not None and info["health"]["problems"]:
            warn_diagnostic(
                f"{selected_kernel} sampling failed a health check: "
                + "; ".join(info["health"]["problems"])
                + ". Check R-hat and ESS, and consider reparameterizing (weftmc.diagnose).",
                stacklevel=2,
            )
        return result, info
    finally:
        for p, owned in zip(plans, owns_plan):
            if owned:
                p.close()


def _sampler_health(info: Mapping) -> dict | None:
    """Health of a finished run.

    NUTS and GIST report trajectory health. The multiple-try kernel has no trajectories and reports
    only proposals that had no finite density, so its record is ``None`` when there were none.
    """
    kernel = info.get("production_kernel")
    if kernel == "nuts":
        chains = info.get("nuts_chains") or []
    elif kernel == "gist":
        chains = info.get("gist_chains") or []
    elif kernel == "variational_mtm":
        tail_ratio: float | None = None
        if info.get("ensemble_warmup"):
            gate = info.get("psis_gate") or {}
            w_psis = gate.get("max_weight_ratio")
            w_raw = gate.get("max_raw_weight_ratio")
            if w_psis is not None and math.isfinite(float(w_psis)):
                tail_ratio = float(w_psis)
            elif w_raw is not None:
                tail_ratio = float(w_raw)
            elif w_psis is not None:
                tail_ratio = float(w_psis)
            max_k = gate.get("max_k_hat")
            if (
                tail_ratio is not None
                and math.isfinite(tail_ratio)
                and max_k is not None
                and math.isfinite(float(max_k))
                and float(max_k) > 0.0
            ):
                k_eff = min(float(max_k), 0.85)
                m_gate = max(1, int(gate.get("draws_per_chain") or PSIS_DRAWS))
                pareto_scale = (0.02 ** (-k_eff / (1.0 - k_eff))) / max(1.0, float(m_gate) ** k_eff)
                tail_ratio *= max(1.0, pareto_scale)
        return proposal_health(
            info.get("proposals"),
            info.get("rejected_proposals"),
            chains=int(info.get("chains") or 0),
            max_weight_ratio=tail_ratio,
            warmup=info.get("warmup") if tail_ratio is not None else None,
            draws=info.get("draws") if tail_ratio is not None else None,
            tries=info.get("tries") if tail_ratio is not None else None,
        )
    else:
        return None
    # Ensemble chains are tens of draws long, so E-BFMI and depth-cap rates are pooled over chains.
    pooled = bool(info.get("ensemble_warmup")) and kernel == "nuts"
    details = info.get("ensemble_details") or {}
    return trajectory_health(
        chains,
        kernel=str(kernel),
        pooled_bfmi=details.get("ensemble_bfmi") if pooled else None,
        pooled=pooled,
    )


@dataclass
class SampleResult:
    """Ergonomic MCMC posterior container with constrained Stan arrays, summaries, and nested R-hat."""

    draws: np.ndarray
    unconstrained: np.ndarray
    diagnostics: dict
    wall_seconds: float
    _stan_target: StanTarget | None = None
    _outputs: bool = True

    def health(self) -> dict | None:
        """Trajectory health: reflected steps, E-BFMI, depth-cap rate, flagged chains, and ``problems``.

        The multiple-try Metropolis kernel has no trajectories. Its record holds ``proposals``,
        ``rejected_proposals`` (those with no finite log density) and ``problems``, and is ``None``
        when every proposal evaluated.
        """
        health = self.diagnostics.get("health")
        if health is None and "production_kernel" in self.diagnostics:
            health = _sampler_health(self.diagnostics)
        return health

    def constrain(self, *, outputs: bool = True, seed: int = 1) -> np.ndarray:
        """Return 3D ``(chains, draws, n_params)`` constrained Stan draws."""
        if self._stan_target is None:
            return self.draws
        if bool(outputs) == bool(self._outputs):
            return self.draws
        if self._outputs and not outputs:
            n_p = int(self._stan_target.model.param_num(include_tp=False, include_gq=False))
            return self.draws[..., :n_p]
        return self._stan_target.transform(self.unconstrained, outputs=outputs, seed=seed)

    def parameter_labels(
        self,
        *,
        outputs: bool | None = None,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        one_based: bool = True,
    ) -> list[str]:
        """Return discovered parameter labels matching ``constrain(outputs=...)``."""
        eff_out = self._outputs if outputs is None else bool(outputs)
        if self._stan_target is None:
            d = int(self.draws.shape[-1])
            return [f"x[{j + (1 if one_based else 0)}]" for j in range(d)]
        return self._stan_target.parameter_labels(
            include_tp=eff_out,
            include_gq=eff_out,
            coords=coords,
            dims=dims,
            one_based=one_based,
        )

    def to_dict(self, *, outputs: bool | None = None) -> dict[str, np.ndarray]:
        """Return named posterior draws shaped ``(chains, draws, *var_shape)``."""
        eff_out = self._outputs if outputs is None else bool(outputs)
        cache = getattr(self, "_draws_dict_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_draws_dict_cache", cache)
        if eff_out in cache:
            return dict(cache[eff_out])

        if self._stan_target is not None:
            from .stan_io import extract_structured_draws

            flat = self.constrain(outputs=eff_out)
            schema = self._stan_target.schema(include_tp=eff_out, include_gq=eff_out)
            structured = extract_structured_draws(schema, flat)
        else:
            labels = self.parameter_labels(outputs=eff_out)
            structured = {lbl: self.draws[..., j] for j, lbl in enumerate(labels)}
        cache[eff_out] = structured
        return dict(structured)

    def __getitem__(self, name: str) -> np.ndarray:
        """Look up a structured Stan variable's 3D draws by name (e.g. ``fit['theta']``)."""
        return self.to_dict(outputs=self._outputs)[name]

    def posterior_summary(
        self,
        *,
        outputs: bool | None = None,
        ci_prob: float = 0.89,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        superchain_ids: Sequence[int] | None = None,
    ) -> list[dict]:
        """Compute posterior summary rows including ESS, split R-hat, and nested R-hat (when chains >= 16)."""
        from .stan_io import summarize_draws

        eff_out = self._outputs if outputs is None else bool(outputs)
        arr = self.constrain(outputs=eff_out)
        names = self.parameter_labels(outputs=eff_out, coords=coords, dims=dims)
        return summarize_draws(arr, names, ci_prob=ci_prob, superchain_ids=superchain_ids)

    def format_posterior_table(
        self,
        *,
        outputs: bool | None = None,
        prefixes: Sequence[str] | None = None,
        ci_prob: float = 0.89,
        digits: int = 3,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        superchain_ids: Sequence[int] | None = None,
    ) -> str:
        """Format an aligned plain-text MCMC posterior summary table."""
        from .stan_io import format_summary_table

        rows = self.posterior_summary(
            outputs=outputs,
            ci_prob=ci_prob,
            coords=coords,
            dims=dims,
            superchain_ids=superchain_ids,
        )
        if prefixes:
            pfx = tuple(prefixes)
            filtered = [r for r in rows if str(r["name"]).startswith(pfx)]
            if filtered:
                rows = filtered
        return format_summary_table(rows, ci_prob=ci_prob, digits=digits, include_mcmc_cols=True)

    def summary(
        self,
        *,
        outputs: bool | None = None,
        prefixes: Sequence[str] | None = None,
        ci_prob: float = 0.89,
        digits: int = 3,
    ) -> str:
        """Format a run header plus posterior summary table (with nested R-hat when chains >= 16)."""
        n_c, n_d, _ = self.unconstrained.shape
        kern = self.diagnostics.get("production_kernel", "nuts")
        ens = bool(self.diagnostics.get("ensemble_warmup", False))
        w_steps = self.diagnostics.get("warmup", 0)
        grads = self.diagnostics.get("gradient_calls", 0)
        header = (
            f"SampleResult: {n_c} chains x {n_d} draws ({kern}, "
            f"ensemble_warmup={ens}, warmup={w_steps}, "
            f"grad_calls={grads}, wall={self.wall_seconds:.3f}s)"
        )
        health = self.health()
        if health is not None:
            header += f"\nHealth: {format_trajectory_health(health)}"
            if health["problems"]:
                header += "\nWARNING: " + "; ".join(health["problems"])
        table = self.format_posterior_table(
            outputs=outputs,
            prefixes=prefixes,
            ci_prob=ci_prob,
            digits=digits,
        )
        return f"{header}\n{table}"

    def save_csv(
        self,
        path: str | Path,
        *,
        outputs: bool | None = None,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
    ) -> Path:
        """Write constrained 3D draws with discovered labels to CSV."""
        from .stan_io import write_draws_table_csv

        eff_out = self._outputs if outputs is None else bool(outputs)
        arr = self.constrain(outputs=eff_out)
        names = self.parameter_labels(outputs=eff_out, coords=coords, dims=dims)
        return write_draws_table_csv(path, names, arr)

    def save_npz(
        self,
        path: str | Path,
        *,
        outputs: bool | None = None,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
    ) -> Path:
        """Save unconstrained draws, constrained parameters/outputs, and diagnostics to NPZ."""
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        eff_out = self._outputs if outputs is None else bool(outputs)
        con = self.constrain(outputs=eff_out)
        payload: dict = {
            "unconstrained": self.unconstrained,
            "parameters": self.constrain(outputs=False) if self._stan_target is not None else con,
            "outputs": con,
            "parameter_names": np.array(self.parameter_labels(outputs=eff_out, coords=coords, dims=dims)),
            "diagnostics": json.dumps(self.diagnostics, default=str),
        }
        np.savez(out_p, **payload)
        return out_p


def sample_stan(
    target,
    data: str | Path | Mapping | None = None,
    *,
    starts=None,
    chains: int = 4,
    draws: int = 1000,
    warmup: int | None = None,
    threads: int | str = "auto",
    seed: int = 911,
    kernel: str = "auto",
    transport: str = "auto",
    ensemble_warmup: bool | str = "auto",
    outputs: bool = True,
    user_header: str | Path | None = None,
    **kwargs,
) -> SampleResult:
    """Compile (if needed) and sample a Stan model, returning a ``SampleResult`` with constrained draws."""
    t_compile0 = time.perf_counter()
    was_coerced = isinstance(target, (str, Path))
    target_obj = coerce_stan_target(target, data=data, seed=seed, user_header=user_header)
    compile_elapsed = (time.perf_counter() - t_compile0) if was_coerced else 0.0

    t0 = time.perf_counter()
    unc, info = sample(
        target_obj,
        starts,
        draws=draws,
        warmup=warmup,
        chains=chains,
        seed=seed,
        kernel=kernel,
        transport=transport,
        threads=threads,
        ensemble_warmup=ensemble_warmup,
        **kwargs,
    )
    is_stan = isinstance(target_obj, StanTarget)
    con = target_obj.transform(unc, outputs=outputs, seed=seed) if is_stan else unc.copy()
    elapsed = time.perf_counter() - t0
    info = dict(info)
    info["wall_seconds"] = float(elapsed)
    info["compile_seconds"] = float(compile_elapsed)
    return SampleResult(
        draws=con,
        unconstrained=unc,
        diagnostics=info,
        wall_seconds=float(elapsed),
        _stan_target=target_obj if is_stan else None,
        _outputs=bool(outputs),
    )


def sample_ensemble(
    target,
    data: str | Path | Mapping | None = None,
    *,
    starts=None,
    chains: int = 80,
    draws: int = 50,
    warmup: int | None = None,
    threads: int | str = "max",
    seed: int = 911,
    kernel: str = "auto",
    transport: str = "auto",
    outputs: bool = True,
    user_header: str | Path | None = None,
    **kwargs,
) -> SampleResult:
    """Run WeftMC cross-chain pooled ensemble warmup (default 80 chains x 50 draws, ~20 warmup steps)."""
    return sample_stan(
        target,
        data=data,
        starts=starts,
        chains=chains,
        draws=draws,
        warmup=warmup,
        threads=threads,
        seed=seed,
        kernel=kernel,
        transport=transport,
        ensemble_warmup=True,
        outputs=outputs,
        user_header=user_header,
        **kwargs,
    )
