"""Standalone parallel O(d*r) Stein-IV variational inference and posterior diagnostics."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes as ct
from dataclasses import dataclass
import json
import time
import numpy as np
from scipy.special import logsumexp

from .bridge import (
    NativePlan,
    PythonTargetAdapter,
    StanTarget,
    WeftEvalCounts,
    WeftSteinViConfig,
    load_kernel,
    resolve_threads,
)
from .insights import PosteriorInsights, build_posterior_insights, probe_stan_constraints
from .psis import psis_diagnostics, psis_smooth_weights
from .sampler import PSIS_DRAWS, _seed64, latent_mixture_draw, latent_mixture_logpdf


@dataclass
class VariationalResult:
    """Variational posterior approximation, PSIS-SIR draws, and Reparameterization Advisor."""

    draws: np.ndarray
    proposal_draws: np.ndarray
    latent_draws: np.ndarray
    log_weights: np.ndarray
    raw_log_ratios: np.ndarray
    psis: dict
    mean: np.ndarray
    marginal_scales: np.ndarray
    conditional_scales: np.ndarray
    ridge_ratios: np.ndarray
    basis_diagonal: np.ndarray
    basis_directions: np.ndarray
    basis_multipliers: np.ndarray
    insights: PosteriorInsights
    diagnostics: dict
    _stan_target: StanTarget | None = None

    def constrain(
        self,
        *,
        outputs: bool = False,
        resampled: bool = True,
        seed: int = 1,
    ) -> np.ndarray:
        """Transform unconstrained draws to Stan's constrained parameter space."""
        if self._stan_target is None:
            raise TypeError("constrain() requires fit_vi to be called on a StanTarget")
        source = self.draws if resampled else self.proposal_draws
        return self._stan_target.transform(source, outputs=outputs, seed=seed)

    def summary(self) -> str:
        """Format a concise terminal summary of VI fit quality and reparameterization advice."""
        d = len(self.mean)
        k_hat = self.psis.get("k_hat", float("inf"))
        k_str = f"{k_hat:.3f}" if np.isfinite(k_hat) else "inf"
        ess_pct = 100.0 * float(self.psis.get("ess_fraction", 0.0))
        header = (
            f"VariationalResult: d={d}, draws={len(self.draws)}, "
            f"threads={self.diagnostics.get('threads', 1)}, "
            f"transport={self.diagnostics.get('selected_kind', 'affine')}, "
            f"PSIS k_hat={k_str}, ESS={ess_pct:.1f}%, "
            f"grad_calls={self.diagnostics.get('gradient_calls', 0)}, "
            f"wall={self.diagnostics.get('wall_seconds', 0.0):.3f}s"
        )
        return header + "\n" + "-" * len(header) + "\n" + self.insights.summary()


def _systematic_sir(rng: np.random.Generator, proposal_draws: np.ndarray, log_weights: np.ndarray, n_out: int) -> np.ndarray:
    """Low-variance systematic importance resampling with random output permutation."""
    m = len(proposal_draws)
    if m == 0:
        raise ValueError("Cannot resample an empty proposal array")
    finite = np.isfinite(log_weights)
    if not np.any(finite):
        weights = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        lw = np.where(finite, log_weights - float(logsumexp(log_weights[finite])), -np.inf)
        weights = np.exp(lw)
        total = float(np.sum(weights))
        weights = weights / total if total > 0.0 else np.full(m, 1.0 / m, dtype=np.float64)
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    u = (float(rng.random()) + np.arange(n_out, dtype=np.float64)) / float(n_out)
    idx = np.clip(np.searchsorted(cdf, u, side="right"), 0, m - 1)
    perm = rng.permutation(n_out)
    return np.ascontiguousarray(proposal_draws[idx[perm]], dtype=np.float64)


def _find_default_start(backend, is_stan: bool, dim: int, init_seq: np.random.SeedSequence) -> np.ndarray:
    """Deterministically locate a finite starting vector when start=None."""
    zero = np.zeros((1, dim), dtype=np.float64)
    if is_stan:
        lp0, g0 = backend.evaluate(zero, score=True, strict=False)
    else:
        lp0, g0 = backend.target.evaluate(zero, score=True, strict=False)
        backend.score_calls += 1
    if np.isfinite(lp0[0]) and np.all(np.isfinite(g0[0])):
        return zero[0].copy()

    rng = np.random.default_rng(_seed64(init_seq))
    for attempt in range(300):
        radius = 2.0 if attempt < 100 else (0.5 if attempt < 200 else 0.1)
        cand = rng.uniform(-radius, radius, size=(1, dim))
        if is_stan:
            lp, g = backend.evaluate(cand, score=True, strict=False)
        else:
            lp, g = backend.target.evaluate(cand, score=True, strict=False)
            backend.score_calls += 1
        if np.isfinite(lp[0]) and np.all(np.isfinite(g[0])):
            return cand[0].copy()
    raise ValueError("Could not find a finite initial point in 300 attempts; pass start=...")


def _fit_stein_plan(
    kernel_lib,
    backend,
    is_stan: bool,
    x0: np.ndarray,
    seed64: int,
    *,
    rank: int,
    threads: int | str,
    transport_mode: int,
    preserve_basin: bool,
    stein_passes: int,
    lbfgs_iterations: int | None = None,
    holdout_pairs: int = 32,
) -> tuple[NativePlan, int]:
    dim = backend.dimension
    eff_lbfgs = int(lbfgs_iterations) if lbfgs_iterations is not None else (200 if dim < 64 else 300)
    cfg = WeftSteinViConfig(
        seed=seed64,
        rank=rank,
        lbfgs_iterations=eff_lbfgs,
        lbfgs_history=min(max(dim, 8), 24),
        stein_passes=stein_passes,
        holdout_pairs=int(holdout_pairs),
        direction_pairs=min(32, max(8, int(holdout_pairs))),
        fit_budget=max(8000, min(32000, 300 * dim)),
        preserve_basin=1 if preserve_basin else 0,
        transport_mode=transport_mode,
        transport_rank=8,
        transport_steps=4,
        transport_iterations=30,
        objective_pairs=16,
        tau=0.5,
        enable_hierarchical=1 if transport_mode in (2, 3) else 0,
    )
    plan_ptr = ct.c_void_p()
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(131072)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        eff_threads, model_arr = backend.worker_models(threads, need_grad=True)
        m = backend.model
        rc = kernel_lib.weft_fit_stein_vi_stan(
            eff_threads,
            model_arr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            dim,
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
        eff_threads = resolve_threads(threads)
        rc = kernel_lib.weft_fit_stein_vi_callback(
            backend.callback,
            None,
            dim,
            eff_threads,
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
    return NativePlan(kernel_lib, int(plan_ptr.value), dim, diagnostics), eff_threads


def _evaluate_latent_mt(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    z: np.ndarray,
    threads: int | str,
) -> tuple[np.ndarray, np.ndarray]:
    z_c = np.ascontiguousarray(z, dtype=np.float64)
    n, d = z_c.shape
    out_q = np.empty((n, d), dtype=np.float64)
    out_lp = np.empty(n, dtype=np.float64)
    counts = WeftEvalCounts()
    err_buf = ct.create_string_buffer(4096)

    if is_stan:
        need_grad = bool(backend.sensitivity_density)
        eff_threads, model_arr = backend.worker_models(threads, need_grad=need_grad)
        m = backend.model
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


def fit_vi(
    target,
    start: np.ndarray | Sequence[float] | None = None,
    *,
    draws: int = 2000,
    rank: int | None = None,
    threads: int | str = "auto",
    transport: str = "auto",
    seed: int = 911,
    preserve_basin: bool = False,
    stein_passes: int = 5,
    lbfgs_iterations: int | None = None,
    holdout_pairs: int = 32,
    epochs: float = 20.0,
    method: str = "auto",
    chains: int | None = None,
    optimizer: str = "stable_adamw",
    weight_decay: float = 0.01,
    psis_draws: int = 0,
    prior_scales: float | Mapping[str, float] | np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
) -> VariationalResult:
    """Fit parallel O(d*r) Stein-IV VI + transport, compute PSIS-SIR draws, and build PosteriorInsights."""
    from .minibatch_vi import MiniBatchTarget, fit_minibatch_vi

    if isinstance(target, MiniBatchTarget):
        return fit_minibatch_vi(
            target,
            start=start,
            draws=draws,
            rank=rank,
            epochs=epochs,
            method=method,
            chains=chains,
            optimizer=optimizer,
            weight_decay=weight_decay,
            psis_draws=psis_draws,
            seed=seed,
            prior_scales=prior_scales,
            param_names=param_names,
            groups=groups,
        )

    t0 = time.perf_counter()
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or int(draws) < 1:
        raise ValueError("draws must be a positive integer")
    draws = int(draws)
    if transport not in ("auto", "affine", "none", "woodbury"):
        raise ValueError("transport must be 'auto', 'affine', 'woodbury', or 'none'")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or int(rank) < 1):
        raise ValueError("rank must be None or a positive integer")
    if isinstance(stein_passes, bool) or not isinstance(stein_passes, (int, np.integer)) or int(stein_passes) < 0:
        raise ValueError("stein_passes must be a nonnegative integer")
    if lbfgs_iterations is not None and (
        isinstance(lbfgs_iterations, bool) or not isinstance(lbfgs_iterations, (int, np.integer)) or int(lbfgs_iterations) < 0
    ):
        raise ValueError("lbfgs_iterations must be None or a nonnegative integer")
    if isinstance(holdout_pairs, bool) or not isinstance(holdout_pairs, (int, np.integer)) or int(holdout_pairs) < 4:
        raise ValueError("holdout_pairs must be an integer >= 4")
    resolve_threads(threads)

    is_stan = isinstance(target, StanTarget)
    if start is not None:
        start_arr = np.array(start, dtype=np.float64, copy=True)
        if start_arr.ndim == 1:
            start_rows = start_arr[None, :]
        elif start_arr.ndim == 2 and len(start_arr) >= 1:
            start_rows = start_arr
        else:
            raise ValueError("start must be a 1D (d,) or 2D (k, d) finite array")
        if not np.all(np.isfinite(start_rows)):
            raise ValueError("start must contain only finite coordinates")
        dim = int(start_rows.shape[1])
    else:
        if hasattr(target, "dimension"):
            dim = int(target.dimension)
        else:
            raise ValueError("Pass start=... or supply a target with a .dimension attribute")
        start_rows = None

    if dim < 1:
        raise ValueError("Target dimension must be positive")
    if is_stan and target.dimension != dim:
        raise ValueError("start dimension does not match StanTarget.dimension")

    init_seq, fit_seq, psis_seq, sir_seq = np.random.SeedSequence(seed).spawn(4)

    if is_stan:
        backend = target
        grad0, lp0, inv0 = backend.score_calls, backend.lp_calls, backend.invalid_pilot
        if start_rows is None:
            x0_rows = _find_default_start(backend, True, dim, init_seq)[None, :]
        else:
            x0_rows = start_rows
        density_check = backend.select_density(x0_rows)
        lp_s, grad_s = backend.evaluate(x0_rows, score=True, strict=True)
        if not (np.all(np.isfinite(lp_s)) and np.all(np.isfinite(grad_s))):
            raise ValueError("Starting point must have finite log density and gradient")
    else:
        backend = PythonTargetAdapter(target, dim)
        grad0, lp0, inv0 = 0, 0, 0
        if start_rows is None:
            x0_rows = _find_default_start(backend, False, dim, init_seq)[None, :]
        else:
            x0_rows = start_rows
        density_check = backend.validate_starts(x0_rows)

    eff_rank = int(rank) if rank is not None else min(max(dim, 24), 64)
    eff_rank = min(eff_rank, min(dim, 128))
    transport_mode = {"none": 0, "affine": 1, "auto": 2, "woodbury": 3}[transport]
    kernel_lib = load_kernel()

    plans: list[NativePlan] = []
    best_plan: NativePlan | None = None
    eff_threads = 1
    fit_subseeds = fit_seq.spawn(len(x0_rows))

    try:
        for idx, row in enumerate(x0_rows):
            plan_i, nt_i = _fit_stein_plan(
                kernel_lib,
                backend,
                is_stan,
                row,
                _seed64(fit_subseeds[idx]),
                rank=eff_rank,
                threads=threads,
                transport_mode=transport_mode,
                preserve_basin=preserve_basin,
                stein_passes=int(stein_passes),
                lbfgs_iterations=lbfgs_iterations,
                holdout_pairs=int(holdout_pairs),
            )
            eff_threads = nt_i
            plans.append(plan_i)
            if best_plan is None:
                best_plan = plan_i
            else:
                ev_curr = best_plan.diagnostics.get("selected_audit", {}).get("mean")
                ev_cand = plan_i.diagnostics.get("selected_audit", {}).get("mean")
                if ev_cand is not None and (ev_curr is None or ev_cand > ev_curr):
                    best_plan = plan_i

        assert best_plan is not None
        stein_arrays = best_plan.stein_summary()

        # Draw max(draws, PSIS_DRAWS) latent points by default, or max(draws, psis_draws) when psis_draws > 0.
        n_eval = max(draws, int(psis_draws)) if int(psis_draws) > 0 else max(draws, PSIS_DRAWS)
        psis_rng = np.random.default_rng(_seed64(psis_seq))
        z_all = latent_mixture_draw(psis_rng, n_eval, dim)
        q_all, lp_all = _evaluate_latent_mt(kernel_lib, backend, is_stan, best_plan, z_all, threads)
        lw_all = lp_all - latent_mixture_logpdf(z_all)

        smoothed_lw_all, psis_info = psis_smooth_weights(lw_all)
        z_prop = np.ascontiguousarray(z_all[:draws], dtype=np.float64)
        q_prop = np.ascontiguousarray(q_all[:draws], dtype=np.float64)
        raw_lw = np.ascontiguousarray(lw_all[:draws], dtype=np.float64)
        if draws == n_eval:
            prop_log_weights = smoothed_lw_all
        elif draws >= 25:
            prop_log_weights, _ = psis_smooth_weights(raw_lw)
        else:
            finite_sub = np.isfinite(raw_lw)
            if np.any(finite_sub):
                sh = np.where(finite_sub, raw_lw - float(np.max(raw_lw[finite_sub])), -np.inf)
                prop_log_weights = sh - float(logsumexp(sh))
            else:
                prop_log_weights = np.full(draws, -np.log(max(draws, 1)), dtype=np.float64)

        sir_rng = np.random.default_rng(_seed64(sir_seq))
        sir_draws = _systematic_sir(sir_rng, q_all, smoothed_lw_all, draws)

        resolved_names: Sequence[str] | None = param_names
        if resolved_names is None:
            if is_stan:
                resolved_names = backend.model.param_unc_names()
            elif hasattr(target, "param_names"):
                resolved_names = getattr(target, "param_names")
        resolved_groups = groups if groups is not None else getattr(target, "groups", None)

        resolved_con_names = backend.model.param_names() if is_stan and param_names is None else None
        resolved_constraints = (
            probe_stan_constraints(backend.model)
            if is_stan
            else getattr(target, "constraints", None)
        )

        insights = build_posterior_insights(
            dimension=dim,
            param_names=resolved_names,
            constrained_param_names=resolved_con_names,
            basis_diagonal=stein_arrays["basis_diagonal"],
            basis_directions=stein_arrays["basis_directions"],
            basis_multipliers=stein_arrays["basis_multipliers"],
            marginal_scales=stein_arrays["marginal_scales"],
            conditional_scales=stein_arrays["conditional_scales"],
            gaussian_score_residual_ms=stein_arrays["gaussian_score_residual_ms"],
            transport_score_residual_ms=stein_arrays["transport_score_residual_ms"],
            parent_couplings=best_plan.diagnostics.get("parent_couplings", ()),
            psis=psis_info,
            transport_kind=str(best_plan.diagnostics.get("selected_kind", "affine")),
            prior_scales=prior_scales,
            groups=resolved_groups,
            mean=stein_arrays["mean"],
            proposal_draws=q_prop,
            constraint_specs=resolved_constraints,
        )

        elapsed = time.perf_counter() - t0
        diagnostics = dict(best_plan.diagnostics)
        diagnostics.update(
            threads=eff_threads,
            requested_threads=threads,
            draws=draws,
            psis_eval_draws=n_eval,
            density_check=density_check,
            psis=psis_info,
            constraint_specs=resolved_constraints,
            transport_score_residual_ms=stein_arrays["transport_score_residual_ms"],
            gradient_calls=int(backend.score_calls - grad0),
            log_density_calls=int(backend.lp_calls - lp0),
            invalid_evaluations=int(backend.invalid_pilot - inv0),
            wall_seconds=elapsed,
        )

        return VariationalResult(
            draws=sir_draws,
            proposal_draws=q_prop,
            latent_draws=z_prop,
            log_weights=prop_log_weights,
            raw_log_ratios=raw_lw,
            psis=psis_info,
            mean=stein_arrays["mean"],
            marginal_scales=stein_arrays["marginal_scales"],
            conditional_scales=stein_arrays["conditional_scales"],
            ridge_ratios=insights.ridge_ratios,
            basis_diagonal=stein_arrays["basis_diagonal"],
            basis_directions=stein_arrays["basis_directions"],
            basis_multipliers=stein_arrays["basis_multipliers"],
            insights=insights,
            diagnostics=diagnostics,
            _stan_target=backend if is_stan else None,
        )
    finally:
        for p in plans:
            p.close()


def diagnose(
    target_or_result,
    start: np.ndarray | Sequence[float] | None = None,
    *,
    draws: int = 1024,
    rank: int | None = None,
    threads: int | str = "auto",
    transport: str = "auto",
    seed: int = 911,
    prior_scales: float | Mapping[str, float] | np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
) -> PosteriorInsights:
    """Return PosteriorInsights (s2z ridges, partial-centering weights, funnel couplings)."""
    if isinstance(target_or_result, VariationalResult):
        res = target_or_result
        if prior_scales is None and param_names is None and groups is None:
            return res.insights
        return build_posterior_insights(
            dimension=len(res.mean),
            param_names=param_names if param_names is not None else res.insights.parameter_names,
            basis_diagonal=res.basis_diagonal,
            basis_directions=res.basis_directions,
            basis_multipliers=res.basis_multipliers,
            marginal_scales=res.marginal_scales,
            conditional_scales=res.conditional_scales,
            gaussian_score_residual_ms=res.insights.score_residual_ms,
            transport_score_residual_ms=res.diagnostics.get("transport_score_residual_ms", res.insights.score_residual_ms),
            parent_couplings=res.diagnostics.get("parent_couplings", ()),
            psis=res.psis,
            transport_kind=str(res.diagnostics.get("selected_kind", "affine")),
            prior_scales=prior_scales,
            groups=groups,
            mean=res.mean,
            proposal_draws=res.proposal_draws,
            constraint_specs=res.diagnostics.get("constraint_specs"),
        )
    vi_res = fit_vi(
        target_or_result,
        start=start,
        draws=draws,
        rank=rank,
        threads=threads,
        transport=transport,
        seed=seed,
        prior_scales=prior_scales,
        param_names=param_names,
        groups=groups,
    )
    return vi_res.insights
