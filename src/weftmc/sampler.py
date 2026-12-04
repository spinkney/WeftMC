"""Per-chain variational transport with PSIS-gated multiple-try MH and NUTS."""
from __future__ import annotations

import ctypes as ct
import json
import numpy as np
from scipy.special import gammaln

from .bridge import (
    NativePlan,
    PythonTargetAdapter,
    StanTarget,
    WeftEvalCounts,
    WeftGistConfig,
    WeftNutsConfig,
    WeftPrepareConfig,
    WeftWarmupRefitConfig,
    load_batch,
    load_kernel,
    resolve_threads,
)
from .psis import psis_diagnostics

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


def _prepare_chain(kernel_lib, backend, is_stan: bool, x0: np.ndarray, seed64: int, transport_mode: int) -> NativePlan:
    cfg = _make_prepare_config(seed64, transport_mode, backend.dimension)
    plan_ptr = ct.c_void_p()
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(65536)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        m = backend.model
        rc = kernel_lib.weft_prepare_stan(
            m.model,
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
):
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
            m.model,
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
            m.model,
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
            m.model,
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
    total_steps = warmup + draws

    for begin in range(0, total_steps, 2048):
        n = min(2048, total_steps - begin)
        z_cand = latent_mixture_draw(rng, n * tries, d)
        q_cand, lp_cand = _evaluate_latent(kernel_lib, backend, is_stan, plan, z_cand, threads=threads)
        logq_cand = latent_mixture_logpdf(z_cand)
        if np.isnan(lp_cand).any() or np.isposinf(lp_cand).any() or not np.isfinite(logq_cand).all():
            raise FloatingPointError("A production density or proposal is numerically undefined")
        ratios = (lp_cand - logq_cand).reshape(n, tries)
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

    return out, float(accepted / draws)


def sample(
    target,
    starts,
    *,
    draws: int = 2000,
    warmup: int | None = None,
    seed: int = 911,
    kernel: str = "auto",
    transport: str = "auto",
    start_policy: str = "original",
    threads: int | str = "auto",
    warmup_refit: bool = True,
    batch=None,
    _initial_plans: list[NativePlan] | None = None,
):
    """Return unconstrained posterior draws [chain, draw, coordinate] and diagnostics.

    Each chain independently fits a variational Gaussian and transport map anchored to
    its supplied starting point without pooling states or proposals across chains. When
    kernel='auto', WeftMC evaluates PSIS Gate #1 on 1,024 latent draws per chain. If
    k_hat >= 0.5, a short warmup trajectory burst refits the chart on collected pi-states
    and scores (zero extra target evaluations) and evaluates PSIS Gate #2 before selecting
    multiple-try Metropolis, Bou-Rabee GIST harmonic split dynamics, or streaming NUTS.
    """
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

    if kernel not in ("auto", "mtm", "nuts", "gist"):
        raise ValueError("kernel must be 'auto', 'mtm', 'nuts', or 'gist'")
    if transport not in ("auto", "affine", "none", "woodbury"):
        raise ValueError("transport must be 'auto', 'affine', 'woodbury', or 'none'")
    if start_policy not in ("original", "draw"):
        raise ValueError("start_policy must be 'original' or 'draw'")
    if kernel == "mtm" and transport == "none":
        raise ValueError("kernel='mtm' requires transport='auto', 'affine', or 'woodbury'")
    resolve_threads(threads)

    n_chains, dim = starts.shape
    draws = int(draws)
    transport_mode = {"none": 0, "affine": 1, "auto": 2, "woodbury": 3}[transport]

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
        density_check = backend.validate_starts(starts)

    kernel_lib = load_kernel()
    chain_streams = np.random.SeedSequence(seed).spawn(n_chains)
    substreams = [s.spawn(5) for s in chain_streams]

    plans: list[NativePlan] = []
    owns_plan: list[bool] = []
    preparation_forced_nuts = False
    try:
        if _initial_plans is not None:
            if len(_initial_plans) != n_chains:
                raise ValueError("_initial_plans length must match starts chain count")
            for p in _initial_plans:
                plans.append(p)
                owns_plan.append(False)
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
                and p["k_hat"] < PSIS_KHAT_THRESHOLD
                and p["ess_fraction"] >= PSIS_ESS_THRESHOLD
            )

        gate1_passed = bool(chain_psis and all(_chain_passes(p) for p in chain_psis))

        # Stage 2 Warmup pi-side Stein / Woodbury refitting & PSIS Gate #2:
        # When PSIS Gate #1 has k_hat >= 0.5 (or ESS < 0.50), run a short 75-150 transition
        # trajectory burst, refit the chart on collected pi-states and scores (zero extra
        # target calls), and evaluate PSIS Gate #2.
        planned_orbital_warmup = 500 if warmup is None else int(warmup)
        if (
            kernel == "auto"
            and warmup_refit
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

        if selected_kernel == "variational_mtm":
            actual_warmup = 128 if warmup is None else int(warmup)
            min_ess_frac = min((p["ess_fraction"] for p in chain_psis), default=0.0)
            tries = 1 if min_ess_frac >= 0.80 else (4 if min_ess_frac >= 0.35 else 8)
            for c in range(n_chains):
                sample_seed = _seed64(substreams[c][2])
                chain_draws, acc = _run_mtm_chain(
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
        elif selected_kernel == "gist":
            actual_warmup = 400 if warmup is None else int(warmup)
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
            actual_warmup = 500 if warmup is None else int(warmup)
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
                "k_hat_threshold": PSIS_KHAT_THRESHOLD,
                "ess_fraction_threshold": PSIS_ESS_THRESHOLD,
                "max_k_hat": max_k_hat,
                "min_ess_fraction": min_ess,
                "chains": chain_psis,
                "gate1_chains": gate1_psis,
                "gate2_chains": gate2_psis,
                "warmup_refit": refit_records,
            },
            "transport_chains": [p.diagnostics for p in plans],
            "tries": tries,
            "acceptance": acceptance,
            "nuts_chains": nuts_chains,
            "gist_chains": gist_chains,
            "gradient_calls": int(backend.score_calls),
            "log_density_calls": int(backend.lp_calls),
            "invalid_pilot_evaluations": int(backend.invalid_pilot),
        }
        return result, info
    finally:
        for p, owned in zip(plans, owns_plan):
            if owned:
                p.close()
