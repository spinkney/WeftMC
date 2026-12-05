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
    WeftViRefineConfig,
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
    ensemble_draws_3d: np.ndarray | None = None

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

    def parameter_labels(
        self,
        *,
        outputs: bool = True,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        one_based: bool = True,
    ) -> list[str]:
        """Return automatically discovered Stan parameter labels."""
        if self._stan_target is None:
            return list(self.insights.parameter_names)
        return self._stan_target.parameter_labels(
            include_tp=outputs,
            include_gq=outputs,
            coords=coords,
            dims=dims,
            one_based=one_based,
        )

    def posterior_summary(
        self,
        *,
        outputs: bool = True,
        resampled: bool = True,
        ci_prob: float = 0.89,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        seed: int = 1,
    ) -> list[dict]:
        """Compute posterior summary rows with automatic Stan parameter label discovery."""
        from .stan_io import summarize_draws

        if resampled and self.ensemble_draws_3d is not None:
            p_chains, r_steps, d_dim = self.ensemble_draws_3d.shape
            flat_ens = self.ensemble_draws_3d.reshape(-1, d_dim)
            if self._stan_target is not None:
                flat_con = self._stan_target.transform(flat_ens, outputs=outputs, seed=seed)
                arr_3d = flat_con.reshape(p_chains, r_steps, -1)
                names = self.parameter_labels(outputs=outputs, coords=coords, dims=dims)
            else:
                arr_3d = self.ensemble_draws_3d
                names = list(self.insights.parameter_names)
            return summarize_draws(arr_3d, names, ci_prob=ci_prob)

        if self._stan_target is not None:
            arr = self.constrain(outputs=outputs, resampled=resampled, seed=seed)
            names = self.parameter_labels(outputs=outputs, coords=coords, dims=dims)
        else:
            arr = self.draws if resampled else self.proposal_draws
            names = list(self.insights.parameter_names)
        eff_n = float(self.psis.get("ess", 0.0)) or (float(self.psis.get("ess_fraction", 0.0)) * len(arr))
        return summarize_draws(arr, names, ci_prob=ci_prob, psis_ess=eff_n)

    def format_posterior_table(
        self,
        *,
        outputs: bool = True,
        resampled: bool = True,
        prefixes: Sequence[str] | None = None,
        ci_prob: float = 0.89,
        digits: int = 4,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        seed: int = 1,
    ) -> str:
        """Format a plain-text posterior summary table without manual PARAMS/DIMS boilerplate."""
        from .stan_io import format_summary_table

        rows = self.posterior_summary(
            outputs=outputs,
            resampled=resampled,
            ci_prob=ci_prob,
            coords=coords,
            dims=dims,
            seed=seed,
        )
        if prefixes:
            pfx = tuple(prefixes)
            filtered = [r for r in rows if str(r["name"]).startswith(pfx)]
            if filtered:
                rows = filtered
        has_mc = bool(resampled and self.ensemble_draws_3d is not None)
        return format_summary_table(rows, ci_prob=ci_prob, digits=digits, include_mcmc_cols=has_mc)

    def save_csv(
        self,
        path,
        *,
        outputs: bool = True,
        resampled: bool = True,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        seed: int = 1,
    ):
        """Write constrained (and optionally TP + GQ) draws with auto-discovered labels to CSV."""
        from .stan_io import write_draws_table_csv

        if self._stan_target is not None:
            arr = self.constrain(outputs=outputs, resampled=resampled, seed=seed)
            names = self.parameter_labels(outputs=outputs, coords=coords, dims=dims)
        else:
            arr = self.draws if resampled else self.proposal_draws
            names = list(self.insights.parameter_names)
        return write_draws_table_csv(path, names, arr)

    def initial_points(self, chains: int = 4, *, seed: int | None = None) -> np.ndarray:
        """Select ``chains`` distinct unconstrained starting points from the VI posterior draws."""
        if isinstance(chains, bool) or not isinstance(chains, (int, np.integer)) or int(chains) < 1:
            raise ValueError("chains must be a positive integer")
        k = int(chains)
        d = int(self.mean.shape[0])

        # Gather unique finite draws from resampled SIR draws first, then top-weighted proposal draws.
        candidates: list[np.ndarray] = []
        seen: set[bytes] = set()

        if seed is None and len(self.draws) >= k:
            grid = np.linspace(0, len(self.draws) - 1, k, dtype=int)
            pool_order = list(self.draws[grid]) + list(self.draws)
        elif seed is not None and len(self.draws) > 0:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(self.draws))
            pool_order = list(self.draws[perm])
        else:
            pool_order = list(self.draws)

        for row in pool_order:
            arr = np.ascontiguousarray(row, dtype=np.float64)
            if arr.shape == (d,) and np.all(np.isfinite(arr)):
                key = arr.tobytes()
                if key not in seen:
                    seen.add(key)
                    candidates.append(arr)
                    if len(candidates) == k:
                        return np.stack(candidates)

        if len(self.proposal_draws) > 0:
            order = np.argsort(-np.where(np.isfinite(self.log_weights), self.log_weights, -np.inf))
            for idx in order:
                arr = np.ascontiguousarray(self.proposal_draws[int(idx)], dtype=np.float64)
                if arr.shape == (d,) and np.all(np.isfinite(arr)):
                    key = arr.tobytes()
                    if key not in seen:
                        seen.add(key)
                        candidates.append(arr)
                        if len(candidates) == k:
                            return np.stack(candidates)

        rng_pad = np.random.default_rng(911 if seed is None else seed)
        scale = np.where(np.isfinite(self.marginal_scales) & (self.marginal_scales > 0), self.marginal_scales, 0.1)
        while len(candidates) < k:
            jitter = self.mean + 0.25 * scale * rng_pad.normal(size=d)
            candidates.append(np.ascontiguousarray(jitter, dtype=np.float64))
        return np.stack(candidates[:k])

    def to_plan(self) -> NativePlan:
        """Construct an affine NativePlan from the fitted Stein-IV Gaussian preconditioning basis."""
        lib = load_kernel()
        d = int(self.mean.shape[0])
        mean_c = np.ascontiguousarray(self.mean, dtype=np.float64)
        diag_c = np.ascontiguousarray(self.basis_diagonal, dtype=np.float64)
        dirs_c = np.ascontiguousarray(self.basis_directions, dtype=np.float64)
        mults_c = np.ascontiguousarray(self.basis_multipliers, dtype=np.float64)
        r_basis = int(len(mults_c))
        empty_f64 = np.empty(0, dtype=np.float64)
        plan_ptr = ct.c_void_p()
        err = ct.create_string_buffer(2048)
        rc = lib.weft_create_low_rank_plan(
            d,
            r_basis,
            mean_c,
            diag_c,
            dirs_c.ctypes.data if r_basis > 0 else empty_f64.ctypes.data,
            mults_c.ctypes.data if r_basis > 0 else empty_f64.ctypes.data,
            0,
            empty_f64.ctypes.data,
            0,
            empty_f64.ctypes.data,
            ct.byref(plan_ptr),
            err,
            len(err),
        )
        if rc != 0:
            raise FloatingPointError(err.value.decode("utf-8", errors="replace"))
        diag_meta = {
            "selected_kind": "affine",
            "diagonal_fallback": False,
            "source": "stein_vi",
            "subspace_rank": r_basis,
        }
        return NativePlan(lib, int(plan_ptr.value), d, diag_meta)

    def save_npz(
        self,
        path,
        *,
        outputs: bool = True,
        coords: Mapping[str, Sequence[str]] | None = None,
        dims: Mapping[str, Sequence[str]] | None = None,
        seed: int = 1,
    ):
        """Save unconstrained draws, proposal draws, Stein-IV basis, PSIS log-weights, and outputs to NPZ."""
        from pathlib import Path as _Path

        out_p = _Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict = {
            "unconstrained": self.draws,
            "proposal_draws": self.proposal_draws,
            "latent_draws": self.latent_draws,
            "log_weights": self.log_weights,
            "raw_log_ratios": self.raw_log_ratios,
            "mean": self.mean,
            "marginal_scales": self.marginal_scales,
            "conditional_scales": self.conditional_scales,
            "basis_diagonal": self.basis_diagonal,
            "basis_directions": self.basis_directions,
            "basis_multipliers": self.basis_multipliers,
            "psis": json.dumps(self.psis),
            "insights": json.dumps(self.insights.to_dict()),
        }
        if self.ensemble_draws_3d is not None:
            payload["ensemble_draws_3d"] = self.ensemble_draws_3d
        if self._stan_target is not None:
            all_out = self.constrain(outputs=outputs, resampled=True, seed=seed)
            n_p = self._stan_target.model.param_num()
            payload["parameters"] = all_out[:, :n_p]
            payload["outputs"] = all_out
            payload["parameter_names"] = np.array(
                self.parameter_labels(outputs=outputs, coords=coords, dims=dims)
            )
        np.savez(out_p, **payload)
        return out_p

    @classmethod
    def load_npz(cls, path, *, target: StanTarget | None = None, rank: int | None = None) -> VariationalResult:
        """Restore a VariationalResult (including Stein-IV preconditioning basis) from a saved NPZ archive."""
        with np.load(path, allow_pickle=False) as archive:
            files = set(archive.files)
            draws = np.ascontiguousarray(archive["unconstrained"], dtype=np.float64)
            prop = (
                np.ascontiguousarray(archive["proposal_draws"], dtype=np.float64)
                if "proposal_draws" in files
                else draws.copy()
            )
            d = int(draws.shape[1])
            latent = (
                np.ascontiguousarray(archive["latent_draws"], dtype=np.float64)
                if "latent_draws" in files
                else np.zeros_like(prop)
            )
            lw = (
                np.ascontiguousarray(archive["log_weights"], dtype=np.float64)
                if "log_weights" in files
                else np.full(len(prop), -np.log(max(len(prop), 1)), dtype=np.float64)
            )
            raw_lr = (
                np.ascontiguousarray(archive["raw_log_ratios"], dtype=np.float64)
                if "raw_log_ratios" in files
                else lw.copy()
            )
            ens_3d = (
                np.ascontiguousarray(archive["ensemble_draws_3d"], dtype=np.float64)
                if "ensemble_draws_3d" in files
                else None
            )
            diag_saved = json.loads(str(archive["diagnostics"])) if "diagnostics" in files else None
            ins_dict = json.loads(str(archive["insights"])) if "insights" in files else {}
            psis_dict = (
                json.loads(str(archive["psis"]))
                if "psis" in files
                else ins_dict.get("psis", psis_diagnostics(raw_lr))
            )

            if {"mean", "basis_diagonal", "basis_directions", "basis_multipliers"}.issubset(files):
                mean = np.ascontiguousarray(archive["mean"], dtype=np.float64)
                b_diag = np.ascontiguousarray(archive["basis_diagonal"], dtype=np.float64)
                b_dirs = np.ascontiguousarray(archive["basis_directions"], dtype=np.float64)
                b_mults = np.ascontiguousarray(archive["basis_multipliers"], dtype=np.float64)
                marg_sd = (
                    np.ascontiguousarray(archive["marginal_scales"], dtype=np.float64)
                    if "marginal_scales" in files
                    else b_diag.copy()
                )
                cond_sd = (
                    np.ascontiguousarray(archive["conditional_scales"], dtype=np.float64)
                    if "conditional_scales" in files
                    else b_diag.copy()
                )
            else:
                # Reconstruct the Stein-IV Gaussian basis from proposal_draws (drawn from 0.93 N(0,I) + 0.07 t_6(1.25)).
                var_z = 0.93 + 0.07 * (1.25**2) * (6.0 / 4.0)
                mean = np.mean(prop, axis=0)
                centered = prop - mean
                cov = (centered.T @ centered) / max(1.0, (len(prop) - 1) * var_z)
                marg_var = np.maximum(np.diag(cov), 1e-8)
                b_diag = np.sqrt(marg_var)
                inv_d = 1.0 / b_diag
                corr = (cov * inv_d[:, None]) * inv_d[None, :]
                corr = 0.5 * (corr + corr.T)
                evals, evecs = np.linalg.eigh(corr)
                evals = np.clip(evals, 1e-4, 1e4)
                eff_r = min(d, 128, int(rank) if rank is not None else min(max(d, 24), 64))
                top_idx = np.argsort(-np.abs(np.log(evals)))[:eff_r]
                b_dirs = np.ascontiguousarray(evecs[:, top_idx].T, dtype=np.float64)
                b_mults = np.ascontiguousarray(np.sqrt(evals[top_idx]), dtype=np.float64)
                marg_sd = b_diag.copy()
                prec_diag = np.diag(np.linalg.pinv(cov, rcond=1e-8))
                cond_sd = 1.0 / np.sqrt(np.maximum(prec_diag, 1e-8))

        p_names = ins_dict.get("parameter_names")
        if p_names is None and target is not None:
            from .stan_io import resolve_unconstrained_names

            p_names, _ = resolve_unconstrained_names(target.model)
        gauss_res = np.zeros(d, dtype=np.float64)
        insights = build_posterior_insights(
            dimension=d,
            param_names=p_names,
            basis_diagonal=b_diag,
            basis_directions=b_dirs,
            basis_multipliers=b_mults,
            marginal_scales=marg_sd,
            conditional_scales=cond_sd,
            gaussian_score_residual_ms=gauss_res,
            transport_score_residual_ms=gauss_res,
            parent_couplings=(),
            psis=psis_dict,
            transport_kind="affine",
            mean=mean,
            proposal_draws=prop,
            stan_source=getattr(target, "stan_source", None) if target is not None else None,
        )
        return cls(
            draws=draws,
            proposal_draws=prop,
            latent_draws=latent,
            log_weights=lw,
            raw_log_ratios=raw_lr,
            psis=psis_dict,
            mean=mean,
            marginal_scales=marg_sd,
            conditional_scales=cond_sd,
            ridge_ratios=insights.ridge_ratios,
            basis_diagonal=b_diag,
            basis_directions=b_dirs,
            basis_multipliers=b_mults,
            insights=insights,
            diagnostics=diag_saved if isinstance(diag_saved, dict) else {"selected_kind": "affine", "source": str(path)},
            _stan_target=target,
            ensemble_draws_3d=ens_3d,
        )

    def reparameterize_stan(
        self,
        *,
        stan_source=None,
        output_path=None,
        tricks: str | Sequence[str] = "auto",
    ):
        """Automatically reparameterize the underlying Stan model using PosteriorInsights."""
        from .reparam import reparameterize_stan

        src = stan_source
        data = None
        if self._stan_target is not None:
            if src is None:
                src = self._stan_target.stan_path or self._stan_target.stan_source
            data = self._stan_target.data_dict
        if src is None:
            raise ValueError("Pass stan_source=... or fit_vi on a StanTarget with a companion .stan file")
        return reparameterize_stan(
            src,
            insights=self.insights,
            data=data,
            tricks=tricks,
            output_path=output_path,
        )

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
        ref = self.diagnostics.get("ensemble_refinement")
        if isinstance(ref, Mapping) and ref.get("enabled"):
            header += (
                f"\nTrajectoryRefinement: method={ref.get('method', 'stein_nuts')}, "
                f"chains={ref.get('chains')}, warmup={ref.get('warmup_steps')}, "
                f"draws_per_chain={ref.get('draws_per_chain')}, "
                f"grads={ref.get('gradient_calls', 0)}, wall={ref.get('wall_seconds', 0.0):.3f}s"
            )
        return header + "\n" + "-" * min(124, max(len(line) for line in header.splitlines())) + "\n" + self.insights.summary()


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


def _stein_chart_nuts_refine(
    kernel_lib,
    backend,
    is_stan: bool,
    best_plan: NativePlan,
    *,
    mean0: np.ndarray,
    marginal_scales: np.ndarray,
    sir_draws: np.ndarray,
    proposal_draws: np.ndarray,
    log_weights: np.ndarray,
    draws: int,
    threads: int | str,
    seed64: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run native C++17 multi-chain NUTS inside the fitted Stein-IV chart when PSIS k_hat > 0.5.

    Chains run concurrently across ``WorkerPool`` worker threads (with 16 MB POSIX stacks) while
    deriving per-chain SplitMix64 seeds solely from ``seed64`` and chain index, ensuring exact
    bit-for-bit reproducibility across single-threaded and multi-threaded execution.
    """
    t0 = time.perf_counter()
    d = int(mean0.shape[0])
    n_chains = 4 if d <= 16 else 8
    draws_per_chain = max(32, int(np.ceil(draws / float(n_chains))))
    warmup_steps = 200 if d <= 32 else 120

    # Select n_chains distinct finite starting states from SIR and top-weighted proposal draws.
    candidates: list[np.ndarray] = []
    seen: set[bytes] = set()
    if len(sir_draws) >= n_chains:
        grid = np.linspace(0, len(sir_draws) - 1, n_chains, dtype=int)
        ordered_sir = list(sir_draws[grid]) + list(sir_draws)
    else:
        ordered_sir = list(sir_draws)
    order_prop = np.argsort(-np.where(np.isfinite(log_weights), log_weights, -np.inf))
    for row in ordered_sir + [proposal_draws[int(i)] for i in order_prop]:
        arr = np.ascontiguousarray(row, dtype=np.float64)
        if arr.shape == (d,) and np.all(np.isfinite(arr)):
            key = arr.tobytes()
            if key not in seen:
                seen.add(key)
                candidates.append(arr)
                if len(candidates) == n_chains:
                    break
    rng_pad = np.random.default_rng(seed64)
    scale = np.where(np.isfinite(marginal_scales) & (marginal_scales > 0), marginal_scales, 0.1)
    while len(candidates) < n_chains:
        candidates.append(np.ascontiguousarray(mean0 + 0.2 * scale * rng_pad.normal(size=d), dtype=np.float64))
    starts_c = np.ascontiguousarray(np.stack(candidates[:n_chains]), dtype=np.float64)

    cfg = WeftViRefineConfig(
        seed=int(seed64),
        chains=n_chains,
        warmup=warmup_steps,
        draws_per_chain=draws_per_chain,
        max_depth=8 if d < 8 else 10,
        target_fidelity=0.95,
        recovery_windows=2 if d <= 32 else 1,
    )
    out_3d = np.empty((n_chains, draws_per_chain, d), dtype=np.float64)
    out_inter = np.empty((n_chains * draws_per_chain, d), dtype=np.float64)
    out_lp = np.empty((n_chains, draws_per_chain), dtype=np.float64)
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(131072)
    err_buf = ct.create_string_buffer(4096)

    if is_stan:
        eff_w, model_arr = (
            backend.worker_models(threads, need_grad=True)
            if threads != 1
            else (1, None)
        )
        m = backend.model
        if model_arr is None or eff_w <= 1:
            eff_w = 1
            model_arr = (ct.c_void_p * 1)(m.model)
        rc = kernel_lib.weft_refine_vi_stan(
            best_plan.ptr,
            eff_w,
            model_arr,
            m.stanlib.bs_log_density,
            m.stanlib.bs_log_density_gradient,
            m.stanlib.bs_free_error_msg,
            int(bool(backend.sensitivity_density)),
            starts_c.reshape(-1),
            ct.byref(cfg),
            out_3d.reshape(-1),
            out_inter.reshape(-1),
            out_lp.reshape(-1),
            ct.byref(counts),
            diag_buf,
            len(diag_buf),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
    else:
        rc = kernel_lib.weft_refine_vi_callback(
            best_plan.ptr,
            backend.callback,
            None,
            starts_c.reshape(-1),
            ct.byref(cfg),
            out_3d.reshape(-1),
            out_inter.reshape(-1),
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

    ref_info = json.loads(diag_buf.value.decode("utf-8"))
    ref_info["wall_seconds"] = float(time.perf_counter() - t0)
    draws_2d = np.ascontiguousarray(out_inter[:draws], dtype=np.float64)
    return draws_2d, out_3d, ref_info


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
    refine: str | bool = "auto",
    refine_k_threshold: float = 0.5,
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
    if isinstance(refine, bool):
        refine_mode = "always" if refine else "never"
    elif refine in ("auto", "always", "never"):
        refine_mode = str(refine)
    else:
        raise ValueError("refine must be 'auto', 'always', 'never', or a bool")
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

    init_seq, fit_seq, psis_seq, sir_seq, ref_seq = np.random.SeedSequence(seed).spawn(5)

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
        stein_grads = int(backend.score_calls - grad0)

        k_val = float(psis_info.get("k_hat", float("inf")))
        need_refine = refine_mode == "always" or (
            refine_mode == "auto" and (not bool(psis_info.get("valid", False)) or not np.isfinite(k_val) or k_val > float(refine_k_threshold))
        )
        ens_draws_3d: np.ndarray | None = None
        ref_info: dict = {"enabled": False}
        final_draws = sir_draws
        if need_refine:
            ref_draws_2d, ref_3d, ref_info = _stein_chart_nuts_refine(
                kernel_lib,
                backend,
                is_stan,
                best_plan,
                mean0=stein_arrays["mean"],
                marginal_scales=stein_arrays["marginal_scales"],
                sir_draws=sir_draws,
                proposal_draws=q_prop,
                log_weights=prop_log_weights,
                draws=draws,
                threads=threads,
                seed64=_seed64(ref_seq),
            )
            if ref_info.get("enabled"):
                final_draws = ref_draws_2d
                ens_draws_3d = ref_3d

        resolved_names: Sequence[str] | None = param_names
        auto_groups: Mapping[str, Sequence[int]] | None = None
        if resolved_names is None:
            if is_stan:
                from .stan_io import resolve_unconstrained_names

                resolved_names, fam_groups = resolve_unconstrained_names(backend.model)
                if fam_groups:
                    auto_groups = fam_groups
            elif hasattr(target, "param_names"):
                resolved_names = getattr(target, "param_names")
        resolved_groups = (
            groups
            if groups is not None
            else (auto_groups if auto_groups is not None else getattr(target, "groups", None))
        )

        resolved_con_names = backend.model.param_names() if is_stan and param_names is None else None
        resolved_constraints = (
            probe_stan_constraints(backend.model)
            if is_stan
            else getattr(target, "constraints", None)
        )
        stan_src = getattr(backend, "stan_source", None) if is_stan else None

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
            stan_source=stan_src,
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
            ensemble_refinement=ref_info,
            constraint_specs=resolved_constraints,
            transport_score_residual_ms=stein_arrays["transport_score_residual_ms"],
            stein_gradient_calls=stein_grads,
            gradient_calls=int(backend.score_calls - grad0),
            log_density_calls=int(backend.lp_calls - lp0),
            invalid_evaluations=int(backend.invalid_pilot - inv0),
            wall_seconds=elapsed,
        )

        return VariationalResult(
            draws=final_draws,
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
            ensemble_draws_3d=ens_draws_3d,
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
        refine=False,
        seed=seed,
        prior_scales=prior_scales,
        param_names=param_names,
        groups=groups,
    )
    return vi_res.insights
