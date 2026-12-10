"""Standalone parallel O(d*r) Stein-IV variational inference and posterior diagnostics."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes as ct
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
from scipy.special import gammaincinv, gammaln, logsumexp, ndtri
from scipy.stats import qmc

from .bridge import (
    NativePlan,
    PackedBlowupSpec,
    PythonTargetAdapter,
    StanTarget,
    WeftEvalCounts,
    WeftSteinViConfig,
    WeftViRefineConfig,
    coerce_stan_target,
    load_kernel,
    resolve_threads,
)
from .diagnostics import (
    PSIS_K_HAT_RELIABLE,
    format_trajectory_health,
    psis_is_reliable,
    trajectory_health,
    warn_diagnostic,
)
from .insights import PosteriorInsights, build_posterior_insights, probe_stan_constraints
from .psis import psis_diagnostics, psis_smooth_weights
from .sampler import (
    MIX_NORMAL_WEIGHT,
    MIX_T_DF,
    MIX_T_SCALE,
    MIX_T_WEIGHT,
    PSIS_DRAWS,
    _seed64,
    latent_mixture_draw,
    latent_mixture_logpdf,
)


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
    _native_plan: NativePlan | None = None
    _sir_pool_draws: np.ndarray | None = None
    _sir_pool_raw_log_ratios: np.ndarray | None = None
    _blowup_plan: NativePlan | None = None
    _blowup_target: object | None = None
    _blowup_atlas_weights: list[float] | None = None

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

    def to_dict(
        self,
        *,
        outputs: bool = True,
        resampled: bool = True,
        seed: int = 1,
    ) -> dict[str, np.ndarray]:
        """Return named posterior draws as structured NumPy arrays matching Stan variable shapes."""
        cache = getattr(self, "_draws_dict_cache", None)
        if cache is None:
            cache = {}
            object.__setattr__(self, "_draws_dict_cache", cache)
        key = (bool(outputs), bool(resampled), int(seed))
        if key in cache:
            return dict(cache[key])

        if self._stan_target is not None:
            from .stan_io import extract_structured_draws

            flat = self.constrain(outputs=outputs, resampled=resampled, seed=seed)
            schema = self._stan_target.schema(include_tp=outputs, include_gq=outputs)
            structured = extract_structured_draws(schema, flat)
        else:
            arr = self.draws if resampled else self.proposal_draws
            structured = {
                str(name): arr[:, j]
                for j, name in enumerate(self.insights.parameter_names)
            }
        cache[key] = structured
        return dict(structured)

    def __getitem__(self, name: str) -> np.ndarray:
        """Look up a structured Stan variable's posterior draws by name (e.g. ``vi['theta']``)."""
        return self.to_dict(outputs=True)[name]

    def reliability(self) -> dict:
        """Say how far ``draws`` can be trusted as a posterior sample.

        ``status`` is one of

        - ``"refined"``: the draws come from the trajectory refinement and it passed its health checks;
        - ``"refinement_problems"``: refined, but the refinement chains failed a health check;
        - ``"reliable"``: PSIS-SIR draws with a valid PSIS fit and k-hat at or below 0.7;
        - ``"unreliable"``: PSIS-SIR draws whose k-hat exceeds 0.7 or whose PSIS fit is invalid;
        - ``"unchecked"``: PSIS could not be evaluated (mini-batch target without a full-data density).

        ``message`` is ``None`` unless the status calls for a warning.
        """
        n_draws = int(len(self.draws))
        k_hat = self.psis.get("k_hat", float("nan"))
        k_val = float(k_hat) if k_hat is not None else float("nan")
        ess_fraction = float(self.psis.get("ess_fraction", 0.0) or 0.0)
        # PSIS is evaluated on the proposal pool, which is larger than ``draws`` when the fit
        # evaluates extra proposals; the effective sample size refers to that pool.
        proposals = int(
            self.diagnostics.get("psis_eval_draws") or self.psis.get("evaluated_draws") or n_draws
        )
        ess = self.psis.get("ess")
        ess_val = float(ess) if ess is not None and np.isfinite(ess) else ess_fraction * proposals
        out = {
            "refined": self.ensemble_draws_3d is not None,
            "k_hat": k_val,
            "ess": ess_val,
            "ess_fraction": ess_fraction,
            "proposals": proposals,
            "draws": n_draws,
            "distinct_draws": _count_distinct_rows(self.draws),
            "status": "reliable",
            "message": None,
        }
        refinement = self.diagnostics.get("ensemble_refinement")
        if out["refined"]:
            health = refinement.get("health") if isinstance(refinement, Mapping) else None
            problems = list(health.get("problems", ())) if isinstance(health, Mapping) else []
            out["status"] = "refinement_problems" if problems else "refined"
            if problems:
                out["message"] = (
                    "The trajectory refinement of the variational draws failed a health check: "
                    + "; ".join(problems)
                    + ". Reparameterize the model (see .insights) or use sample()."
                )
            return out
        if self.psis.get("mode") == "gaussian_draws_only":
            out["status"] = "unchecked"
            return out
        if not psis_is_reliable(self.psis):
            k_txt = f"{k_val:.2f}" if np.isfinite(k_val) else "not finite"
            out["status"] = "unreliable"
            out["message"] = (
                f"PSIS k_hat is {k_txt} (reliable at or below {PSIS_K_HAT_RELIABLE}): the importance "
                f"weights carry an effective sample size of {ess_val:.1f} from {proposals} proposals, and "
                f"the {n_draws} returned draws hold {out['distinct_draws']} distinct values. These "
                "unrefined variational draws are not a reliable posterior sample. Use "
                'fit_vi(refine="auto") or sample(), or reparameterize the model (see .insights).'
            )
        return out

    def _reliability_header(self, *, resampled: bool = True) -> list[str]:
        """Lines shown above a posterior table so its provenance is visible where it is read."""
        if not resampled:
            return ["Unweighted draws from the variational chart (not importance-resampled)."]
        rel = self.reliability()
        if rel["refined"]:
            return [f"WARNING: {rel['message']}"] if rel["message"] else []
        if rel["status"] == "unchecked":
            return ["Draws from the variational approximation; PSIS was not evaluated for this target."]
        k_txt = f"{rel['k_hat']:.2f}" if np.isfinite(rel["k_hat"]) else "inf"
        lines = [
            f"PSIS-SIR draws, no MCMC: k_hat={k_txt}, ESS={rel['ess']:.1f} of {rel['proposals']} proposals "
            f"({100.0 * rel['ess_fraction']:.1f}%), {rel['distinct_draws']} distinct among {rel['draws']} draws"
        ]
        if rel["status"] == "unreliable":
            lines.append(
                f"WARNING: k_hat exceeds {PSIS_K_HAT_RELIABLE}, so this table is not a reliable posterior "
                'summary. Use fit_vi(refine="auto") or sample(), or reparameterize (see .insights).'
            )
        return lines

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
        table = format_summary_table(rows, ci_prob=ci_prob, digits=digits, include_mcmc_cols=has_mc)
        header = self._reliability_header(resampled=resampled)
        return "\n".join([*header, table]) if header else table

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

    def _raw_sir_starts(self, chains: int, rng: np.random.Generator) -> np.ndarray:
        """Sample ``chains`` starting states with replacement from untruncated importance weights.

        PSIS smoothing clips the largest weights and ``initial_points`` deduplicates draws, both of
        which under-populate high-weight regions when initializing short independence-MTM chains.
        """
        k = int(chains)
        if self.ensemble_draws_3d is not None and len(self.draws) > 0:
            finite = np.all(np.isfinite(self.draws), axis=1)
            if np.any(finite):
                pool = self.draws[finite]
                return _systematic_sir(rng, pool, np.zeros(len(pool), dtype=np.float64), k)
        pool_q = self._sir_pool_draws if self._sir_pool_draws is not None else self.proposal_draws
        pool_lw = (
            self._sir_pool_raw_log_ratios
            if self._sir_pool_raw_log_ratios is not None
            else self.raw_log_ratios
        )
        if len(pool_q) > 0 and len(pool_q) == len(pool_lw):
            valid = np.all(np.isfinite(pool_q), axis=1) & np.isfinite(pool_lw)
            if np.any(valid):
                return _systematic_sir(rng, pool_q[valid], pool_lw[valid], k)
        return self.initial_points(k, seed=int(rng.integers(0, 2**31 - 1)))

    def sample_chart(self, draws: int = 4000, *, seed: int = 911) -> np.ndarray:
        """Draw pure QMC N(0, I_d) samples pushed through the fitted chart/atlas with zero target calls."""
        if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or int(draws) < 1:
            raise ValueError("draws must be a positive integer")
        n = int(draws)
        d = int(self.mean.shape[0])
        s64 = _seed64(np.random.SeedSequence(seed, spawn_key=(0x43485254,)))
        z = _qmc_antithetic_standard_normal(s64, n, d)
        if (
            self._blowup_target is not None
            and self._blowup_plan is not None
            and getattr(self._blowup_plan, "_ptr", None)
            and self._blowup_plan._ptr.value
        ):
            nc_b = self._blowup_plan.atlas_size
            if nc_b > 1:
                raw_wb = self._blowup_atlas_weights
                if raw_wb is not None and len(raw_wb) == nc_b:
                    wb = np.asarray(raw_wb, dtype=np.float64)
                    wb = np.where(np.isfinite(wb) & (wb > 0.0), wb, 1.0 / nc_b)
                    wb /= float(np.sum(wb))
                else:
                    wb = _compute_atlas_prior_weights(self._blowup_plan.atlas_elbos())
                cids_b, _ = _allocate_chart_ids(s64 ^ 0x9E3779B97F4A7C15, n, wb)
                xi_draws = self._blowup_plan.atlas_forward(z, cids_b)
            else:
                xi_draws = self._blowup_plan.forward(z)
            q_draws, _ = self._blowup_target.forward_map(xi_draws)  # type: ignore[attr-defined]
            return q_draws
        if (
            self._native_plan is not None
            and getattr(self._native_plan, "_ptr", None)
            and self._native_plan._ptr.value
        ):
            nc = self._native_plan.atlas_size
            if nc > 1:
                raw_w = self.diagnostics.get("atlas_prior_weights")
                if raw_w is not None and len(raw_w) == nc:
                    w = np.asarray(raw_w, dtype=np.float64)
                    w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0 / nc)
                    w /= float(np.sum(w))
                else:
                    w = _compute_atlas_prior_weights(self._native_plan.atlas_elbos())
                chart_ids, _ = _allocate_chart_ids(s64 ^ 0x9E3779B97F4A7C15, n, w)
                return self._native_plan.atlas_forward(z, chart_ids)
            return self._native_plan.forward(z)
        plan = self.to_plan(affine_only=True)
        try:
            return plan.forward(z)
        finally:
            plan.close()

    def to_plan(self, *, affine_only: bool = False) -> NativePlan:
        """Clone the fitted NativePlan (including nonlinear transport), or build the affine Stein-IV basis."""
        if (
            not affine_only
            and self._native_plan is not None
            and getattr(self._native_plan, "_ptr", None)
            and self._native_plan._ptr.value
        ):
            return self._native_plan.clone()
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
        saved_constraints = diag_saved.get("constraint_specs") if isinstance(diag_saved, Mapping) else None
        if saved_constraints is None and target is not None:
            saved_constraints = probe_stan_constraints(target.model)
        con_names = target.model.param_names() if target is not None and ins_dict.get("parameter_names") is None else None
        gauss_res = np.zeros(d, dtype=np.float64)
        insights = build_posterior_insights(
            dimension=d,
            param_names=p_names,
            constrained_param_names=con_names,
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
            constraint_specs=saved_constraints,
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
            health = ref.get("health")
            if isinstance(health, Mapping):
                header += f"\nRefinementHealth: {format_trajectory_health(health)}"
        rule = "-" * min(124, max(len(line) for line in header.splitlines()))
        message = self.reliability()["message"]
        if message:
            header += f"\nWARNING: {message}"
        return header + "\n" + rule + "\n" + self.insights.summary()


def _qmc_antithetic_standard_normal(seed64: int, n: int, dim: int) -> np.ndarray:
    """Thread-independent scrambled Sobol (dim <= 128) or radially stratified (dim > 128) antithetic N(0, I_d)."""
    m = (n + 1) // 2
    if m <= 0:
        return np.empty((0, dim), dtype=np.float64)
    rng = np.random.default_rng(int(seed64) & 0xFFFFFFFFFFFFFFFF)
    if dim <= 128:
        k_pow2 = max(1, int(math.ceil(math.log2(max(m, 2)))))
        eng = qmc.Sobol(d=dim, scramble=True, rng=rng)
        u = np.clip(eng.random_base2(k_pow2)[:m], 1e-12, 1.0 - 1e-12)
        g = ndtri(u)
    else:
        raw = rng.normal(size=(m, dim))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms > 1e-15, norms, 1.0)
        u_rad = (np.arange(m, dtype=np.float64) + rng.random(m)) / float(m)
        rng.shuffle(u_rad)
        u_rad = np.clip(u_rad, 1e-12, 1.0 - 1e-12)
        radii = np.sqrt(2.0 * gammaincinv(0.5 * float(dim), u_rad))
        g = (raw / norms) * radii[:, None]
    paired = np.empty((2 * m, dim), dtype=np.float64)
    paired[0::2] = g
    paired[1::2] = -g
    return np.ascontiguousarray(paired[:n], dtype=np.float64)


def _custom_mixture_draw(
    seed64: int,
    n: int,
    dim: int,
    t_weight: float = MIX_T_WEIGHT,
    t_df: float = MIX_T_DF,
    t_scale: float = MIX_T_SCALE,
) -> np.ndarray:
    """Scrambled Sobol (dim <= 128) or radially stratified (dim > 128) antithetic draws from
    (1 - t_weight) * N(0, I_d) + t_weight * radial_t(df=t_df, scale=t_scale).
    """
    m = (n + 1) // 2
    if m <= 0:
        return np.empty((0, dim), dtype=np.float64)
    norm_weight = 1.0 - float(t_weight)
    rng = np.random.default_rng(int(seed64) & 0xFFFFFFFFFFFFFFFF)
    if dim <= 128:
        k_pow2 = max(1, int(math.ceil(math.log2(max(m, 2)))))
        eng = qmc.Sobol(d=dim + 2, scramble=True, rng=rng)
        u = np.clip(eng.random_base2(k_pow2)[:m], 1e-12, 1.0 - 1e-12)
        g = ndtri(u[:, :dim])
        is_t = u[:, dim] >= norm_weight
        if np.any(is_t):
            chi2 = 2.0 * gammaincinv(0.5 * float(t_df), u[is_t, dim + 1])
            scale_t = float(t_scale) * np.sqrt(float(t_df) / np.maximum(chi2, 1e-12))
            g[is_t] *= scale_t[:, None]
    else:
        raw = rng.normal(size=(m, dim))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        norms = np.where(norms > 1e-15, norms, 1.0)
        u_rad = (np.arange(m, dtype=np.float64) + rng.random(m)) / float(m)
        rng.shuffle(u_rad)
        u_rad = np.clip(u_rad, 1e-12, 1.0 - 1e-12)
        radii = np.sqrt(2.0 * gammaincinv(0.5 * float(dim), u_rad))
        g = (raw / norms) * radii[:, None]
        u_mix = (np.arange(m, dtype=np.float64) + rng.random(m)) / float(m)
        rng.shuffle(u_mix)
        is_t = u_mix >= norm_weight
        m_t = int(np.count_nonzero(is_t))
        if m_t > 0:
            u_chi = (np.arange(m_t, dtype=np.float64) + rng.random(m_t)) / float(m_t)
            rng.shuffle(u_chi)
            u_chi = np.clip(u_chi, 1e-12, 1.0 - 1e-12)
            chi2 = 2.0 * gammaincinv(0.5 * float(t_df), u_chi)
            g[is_t] *= (float(t_scale) * np.sqrt(float(t_df) / np.maximum(chi2, 1e-12)))[:, None]
    paired = np.empty((2 * m, dim), dtype=np.float64)
    paired[0::2] = g
    paired[1::2] = -g
    return np.ascontiguousarray(paired[:n], dtype=np.float64)


def _custom_mixture_logpdf(
    z: np.ndarray,
    t_weight: float = MIX_T_WEIGHT,
    t_df: float = MIX_T_DF,
    t_scale: float = MIX_T_SCALE,
) -> np.ndarray:
    """Exact log-density of (1 - t_weight) * N(0, I_d) + t_weight * radial_t(df=t_df, scale=t_scale)."""
    if t_weight == MIX_T_WEIGHT and t_df == MIX_T_DF and t_scale == MIX_T_SCALE:
        return latent_mixture_logpdf(z)
    z_arr = np.asarray(z, dtype=np.float64)
    d = z_arr.shape[1]
    r2 = np.einsum("ij,ij->i", z_arr, z_arr)
    log2pi = math.log(2.0 * math.pi)
    log_norm = -0.5 * (d * log2pi + r2)
    c_t = (
        float(gammaln(0.5 * (t_df + d)))
        - float(gammaln(0.5 * t_df))
        - 0.5 * d * math.log(t_df * math.pi)
        - d * math.log(t_scale)
    )
    log_t = c_t - 0.5 * (t_df + d) * np.log1p(r2 / (t_df * t_scale * t_scale))
    return np.logaddexp(math.log(1.0 - t_weight) + log_norm, math.log(t_weight) + log_t)


def _qmc_antithetic_mixture_draw(seed64: int, n: int, dim: int) -> np.ndarray:
    return _custom_mixture_draw(seed64, n, dim, MIX_T_WEIGHT, MIX_T_DF, MIX_T_SCALE)


def _compute_atlas_prior_weights(elbos: np.ndarray) -> np.ndarray:
    """Compute tempered bridge-ELBO chart allocation weights with a minimum floor per chart."""
    nc = int(len(elbos))
    if nc <= 1:
        return np.ones(max(nc, 1), dtype=np.float64)
    fin = np.isfinite(elbos)
    if not np.any(fin):
        return np.full(nc, 1.0 / nc, dtype=np.float64)
    e_max = float(np.max(elbos[fin]))
    scaled = np.where(fin, (elbos - e_max) / 2.0, -30.0)
    raw_w = np.exp(np.clip(scaled, -30.0, 0.0))
    raw_w /= float(np.sum(raw_w))
    min_floor = min(0.12, 0.35 / float(nc))
    w = (1.0 - nc * min_floor) * raw_w + min_floor
    w /= float(np.sum(w))
    return np.ascontiguousarray(w, dtype=np.float64)


def _allocate_chart_ids(seed64: int, n: int, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically allocate integer draw counts (preserving antithetic pairs) across charts."""
    nc = int(len(weights))
    if nc <= 1:
        return np.zeros(n, dtype=np.int32), np.array([float(n)], dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(np.sum(w))
    m_pairs = n // 2
    rem_single = n - 2 * m_pairs
    pair_targets = w * float(m_pairs)
    pair_counts = np.floor(pair_targets).astype(np.int64)
    # Guarantee at least 1 antithetic pair per active chart when m_pairs >= nc.
    if m_pairs >= nc:
        for c in range(nc):
            if w[c] > 0.0 and pair_counts[c] == 0:
                donor = int(np.argmax(pair_counts))
                if pair_counts[donor] > 1:
                    pair_counts[donor] -= 1
                    pair_counts[c] = 1
    shortfall = int(m_pairs - int(np.sum(pair_counts)))
    if shortfall > 0:
        frac = pair_targets - pair_counts
        for c in np.argsort(-frac)[:shortfall]:
            pair_counts[int(c)] += 1
    elif shortfall < 0:
        for c in np.argsort(-pair_counts)[: (-shortfall)]:
            if pair_counts[int(c)] > 0:
                pair_counts[int(c)] -= 1

    counts = 2 * pair_counts
    if rem_single > 0:
        counts[int(np.argmax(w))] += rem_single

    # Interleave pairs across charts in deterministic stratified order so prefix slices [:draws] are balanced.
    pair_chart = np.repeat(np.arange(nc, dtype=np.int32), pair_counts)
    rng = np.random.default_rng(int(seed64) & 0xFFFFFFFFFFFFFFFF)
    rng.shuffle(pair_chart)
    chart_ids = np.empty(n, dtype=np.int32)
    chart_ids[: 2 * m_pairs : 2] = pair_chart
    chart_ids[1 : 2 * m_pairs : 2] = pair_chart
    if rem_single > 0:
        chart_ids[-1] = int(np.argmax(w))
    actual_fracs = counts.astype(np.float64) / float(max(n, 1))
    return np.ascontiguousarray(chart_ids, dtype=np.int32), actual_fracs


def _evaluate_atlas_mt(
    kernel_lib,
    backend,
    is_stan: bool,
    plan: NativePlan,
    z: np.ndarray,
    chart_ids: np.ndarray,
    threads: int | str,
    *,
    blowup_spec: PackedBlowupSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate multi-chart atlas forward map, physical logp, and per-chart log proposal densities."""
    z_c = np.ascontiguousarray(z, dtype=np.float64)
    cid_c = np.ascontiguousarray(chart_ids, dtype=np.int32).ravel()
    n, d = z_c.shape
    n_charts = plan.atlas_size
    out_q = np.empty((n, d), dtype=np.float64)
    out_phys_lp = np.empty(n, dtype=np.float64)
    out_chart_log_q = np.empty((n, n_charts), dtype=np.float64)
    counts = WeftEvalCounts()
    err_buf = ct.create_string_buffer(4096)

    if is_stan:
        need_grad = bool(getattr(backend, "vi_sensitivity_density", backend.sensitivity_density))
        eff_threads, model_arr = backend.worker_models(threads, need_grad=need_grad)
        m = backend.model
        if blowup_spec is not None:
            rc = kernel_lib.weft_eval_atlas_stan_blowup_mt(
                plan.ptr,
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(need_grad),
                blowup_spec.byref(),
                n,
                d,
                n_charts,
                z_c,
                cid_c,
                out_q,
                out_phys_lp,
                out_chart_log_q,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
        else:
            rc = kernel_lib.weft_eval_atlas_stan_mt(
                plan.ptr,
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(need_grad),
                n,
                d,
                n_charts,
                z_c,
                cid_c,
                out_q,
                out_phys_lp,
                out_chart_log_q,
                ct.byref(counts),
                err_buf,
                len(err_buf),
            )
        backend.record_native_counts(counts)
    else:
        eff_threads = resolve_threads(threads)
        rc = kernel_lib.weft_eval_atlas_callback(
            plan.ptr,
            backend.callback,
            None,
            eff_threads,
            n,
            d,
            n_charts,
            z_c,
            cid_c,
            out_q,
            out_phys_lp,
            out_chart_log_q,
            ct.byref(counts),
            err_buf,
            len(err_buf),
        )
        backend.record_native_counts(counts)
        if rc == 2:
            backend.reraise_if_fatal()

    if rc != 0:
        raise FloatingPointError(err_buf.value.decode("utf-8", errors="replace"))
    return out_q, out_phys_lp, out_chart_log_q


def _sanitize_is_log_ratios(q: np.ndarray, raw_lw: np.ndarray) -> np.ndarray:
    """Convert out-of-support target rejections (finite q, NaN log_density) to -inf zero-density weights."""
    finite_q = np.all(np.isfinite(q), axis=1)
    return np.where(finite_q & np.isnan(raw_lw), -np.inf, raw_lw)


def _log_cosh_vec(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    return np.where(
        ax < 20.0,
        np.log(np.cosh(np.minimum(ax, 20.0))),
        ax + np.log1p(np.exp(-2.0 * ax)) - math.log(2.0),
    )


def _split_sas_forward(xi: np.ndarray, sas_g: np.ndarray, sas_tau: np.ndarray) -> np.ndarray:
    """Vectorized split-tail asymmetric-exponent Sinh-Arcsinh forward map psi(xi; g, tau)."""
    exp_tau = np.exp(sas_tau)[None, :]
    c0 = exp_tau * np.cosh(sas_g)[None, :]
    c1 = exp_tau * np.sinh(sas_g)[None, :]
    alpha = np.arcsinh(xi)
    s_alpha = np.hypot(1.0, alpha)
    s_alpha_m1 = (alpha * alpha) / (1.0 + s_alpha)
    theta = c0 * alpha + c1 * s_alpha_m1
    return np.sinh(theta) / c0


def _split_sas_inverse_and_logjac(
    w: np.ndarray,
    sas_g: np.ndarray,
    sas_tau: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form rationalized quadratic inverse + 1 Newton polish step and exact log |det J|."""
    exp_tau = np.exp(sas_tau)[None, :]
    c0 = exp_tau * np.cosh(sas_g)[None, :]
    c1 = exp_tau * np.sinh(sas_g)[None, :]
    d_sq = exp_tau * exp_tau
    theta0 = np.arcsinh(c0 * w)
    y = theta0 + c1
    disc_root = np.hypot(y, exp_tau)
    pos_branch = (c1 * y) > 0.0
    denom_pos = np.where(pos_branch, c0 * y + c1 * disc_root, 1.0)
    alpha = np.where(
        pos_branch,
        (theta0 * (theta0 + 2.0 * c1)) / denom_pos,
        (c0 * y - c1 * disc_root) / d_sq,
    )
    xi = np.sinh(alpha)

    # One vectorized Newton polish step for machine-precision round-trip accuracy.
    alpha_p = np.arcsinh(xi)
    s_alpha = np.hypot(1.0, alpha_p)
    s_alpha_m1 = (alpha_p * alpha_p) / (1.0 + s_alpha)
    theta = c0 * alpha_p + c1 * s_alpha_m1
    u_alpha = np.arcsinh(alpha_p)
    log_theta_alpha = sas_tau[None, :] + _log_cosh_vec(u_alpha + sas_g[None, :]) - np.log(s_alpha)
    log_dpsi = _log_cosh_vec(theta) + log_theta_alpha - np.log(c0) - 0.5 * np.log1p(xi * xi)
    psi_val = np.sinh(theta) / c0
    dpsi = np.exp(np.clip(log_dpsi, -60.0, 60.0))
    xi = xi - np.where(dpsi > 1e-25, (psi_val - w) / dpsi, 0.0)

    alpha_p = np.arcsinh(xi)
    s_alpha = np.hypot(1.0, alpha_p)
    s_alpha_m1 = (alpha_p * alpha_p) / (1.0 + s_alpha)
    theta = c0 * alpha_p + c1 * s_alpha_m1
    u_alpha = np.arcsinh(alpha_p)
    log_theta_alpha = sas_tau[None, :] + _log_cosh_vec(u_alpha + sas_g[None, :]) - np.log(s_alpha)
    log_jac = np.sum(_log_cosh_vec(theta) + log_theta_alpha - np.log(c0) - 0.5 * np.log1p(xi * xi), axis=1)
    return xi, log_jac


@dataclass
class _LatentNCProposal:
    """Invertible O(d*r) latent Split-Tail Normal-Crossing + eigen/low-rank + diagonal AIS proposal g(z)."""

    mean: np.ndarray               # (d,)
    diag_scale: np.ndarray         # (d,) > 0
    V: np.ndarray                  # (d, r) orthonormal columns (used when Q_full is None)
    mults: np.ndarray              # (r,) > 0
    Q_full: np.ndarray | None      # (d, d) orthogonal eigenbasis when d <= 64
    eig_mults: np.ndarray | None   # (d,) > 0 eigen-multipliers when Q_full is not None
    sas_g: np.ndarray              # (d,) 0.5 * log(tail_pos / tail_neg)
    sas_tau: np.ndarray            # (d,) 0.5 * log(tail_pos * tail_neg)
    sas_mean: np.ndarray           # (d,) E_{xi ~ q0}[psi(xi; sas_g, sas_tau)]
    log_det_affine: float
    t_weight: float = MIX_T_WEIGHT
    t_df: float = MIX_T_DF
    t_scale: float = MIX_T_SCALE

    @classmethod
    def identity(cls, dim: int) -> _LatentNCProposal:
        return cls(
            mean=np.zeros(dim, dtype=np.float64),
            diag_scale=np.ones(dim, dtype=np.float64),
            V=np.zeros((dim, 0), dtype=np.float64),
            mults=np.zeros(0, dtype=np.float64),
            Q_full=None,
            eig_mults=None,
            sas_g=np.zeros(dim, dtype=np.float64),
            sas_tau=np.zeros(dim, dtype=np.float64),
            sas_mean=np.zeros(dim, dtype=np.float64),
            log_det_affine=0.0,
            t_weight=MIX_T_WEIGHT,
            t_df=MIX_T_DF,
            t_scale=MIX_T_SCALE,
        )

    def sample(self, seed64: int, n: int) -> np.ndarray:
        dim = len(self.mean)
        xi = _custom_mixture_draw(seed64, n, dim, self.t_weight, self.t_df, self.t_scale)
        active = (np.abs(self.sas_g) > 1e-12) | (np.abs(self.sas_tau) > 1e-12)
        if np.any(active):
            if np.all(active):
                eta = _split_sas_forward(xi, self.sas_g, self.sas_tau) - self.sas_mean[None, :]
            else:
                eta = xi.copy()
                eta[:, active] = (
                    _split_sas_forward(xi[:, active], self.sas_g[active], self.sas_tau[active])
                    - self.sas_mean[None, active]
                )
        else:
            eta = xi
        if self.Q_full is not None and self.eig_mults is not None:
            u = (eta * self.eig_mults[None, :]) @ self.Q_full.T
        elif self.V.shape[1] > 0:
            proj = eta @ self.V
            u = eta + (proj * (self.mults - 1.0)[None, :]) @ self.V.T
        else:
            u = eta
        return np.ascontiguousarray(self.mean[None, :] + u * self.diag_scale[None, :], dtype=np.float64)

    def logpdf(self, z: np.ndarray) -> np.ndarray:
        u = (z - self.mean[None, :]) / self.diag_scale[None, :]
        if self.Q_full is not None and self.eig_mults is not None:
            eta = (u @ self.Q_full) / self.eig_mults[None, :]
        elif self.V.shape[1] > 0:
            proj = u @ self.V
            eta = u + (proj * (1.0 / self.mults - 1.0)[None, :]) @ self.V.T
        else:
            eta = u
        active = (np.abs(self.sas_g) > 1e-12) | (np.abs(self.sas_tau) > 1e-12)
        if np.any(active):
            if np.all(active):
                w = eta + self.sas_mean[None, :]
                xi, log_sas_jac = _split_sas_inverse_and_logjac(w, self.sas_g, self.sas_tau)
            else:
                xi = eta.copy()
                w_act = eta[:, active] + self.sas_mean[None, active]
                xi_act, log_sas_jac = _split_sas_inverse_and_logjac(
                    w_act, self.sas_g[active], self.sas_tau[active]
                )
                xi[:, active] = xi_act
        else:
            xi = eta
            log_sas_jac = 0.0
        log_q0 = _custom_mixture_logpdf(xi, self.t_weight, self.t_df, self.t_scale)
        return log_q0 - (self.log_det_affine + log_sas_jac)


def _temper_weights_for_fit(lw: np.ndarray, min_neff: float) -> tuple[np.ndarray, float]:
    """Return normalized weights (and effective sample size) tempered only if raw ESS < min_neff."""
    fin = np.isfinite(lw)
    n_fin = int(np.count_nonzero(fin))
    if n_fin == 0:
        w = np.full(len(lw), 1.0 / max(len(lw), 1), dtype=np.float64)
        return w, float(len(lw))
    lw_max = float(np.max(lw[fin]))
    shifted = np.where(fin, lw - lw_max, -np.inf)

    def _eval_tau(tau: float) -> tuple[np.ndarray, float]:
        s = np.where(fin, tau * shifted, -np.inf)
        lse = float(logsumexp(s))
        w_t = np.exp(s - lse)
        neff = 1.0 / max(float(np.sum(w_t * w_t)), 1e-30)
        return w_t, neff

    w1, neff1 = _eval_tau(1.0)
    target_neff = min(float(min_neff), 0.5 * float(n_fin))
    if neff1 >= target_neff or n_fin <= 8:
        return w1, neff1

    lo, hi = 1e-3, 1.0
    best_w, best_neff = w1, neff1
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        wm, nm = _eval_tau(mid)
        best_w, best_neff = wm, nm
        if nm < target_neff:
            hi = mid
        else:
            lo = mid
    return best_w, best_neff


def _estimate_sas_1d_mean(
    sas_g: np.ndarray,
    sas_tau: np.ndarray,
    t_weight: float,
    t_df: float,
    t_scale: float,
) -> np.ndarray:
    """Exact 1D quadrature of E_{xi_1 ~ q0_1}[psi(xi_1; g, tau)] on a 256-point symmetric grid."""
    if not (np.any(np.abs(sas_g) > 1e-12) or np.any(np.abs(sas_tau) > 1e-12)):
        return np.zeros_like(sas_g)
    m_half = 128
    probs = (np.arange(m_half, dtype=np.float64) + 0.5) / float(2 * m_half)
    # 0.5 + probs in (0.5, 1.0) -> positive half quantiles of N(0, 1) and Student-t_df
    q_norm = ndtri(0.5 + probs)
    # 1D marginal of radial_t(df, scale) is standard 1D Student-t(df, scale)!
    # Use exact relationship: if U ~ Beta(0.5, df/2), |T| = sqrt(df * U / (1 - U)).
    # Even simpler via Gauss-Hermite / Monte-Carlo free antithetic quantiles:
    from scipy.special import stdtrit

    q_t = float(t_scale) * stdtrit(float(t_df), 0.5 + probs)
    xi_pos = np.concatenate([q_norm, q_t])[:, None]  # (256, 1)
    xi_sym = np.vstack([xi_pos, -xi_pos])            # (512, 1)
    w_norm = np.full(m_half, (1.0 - float(t_weight)) / float(2 * m_half), dtype=np.float64)
    w_t = np.full(m_half, float(t_weight) / float(2 * m_half), dtype=np.float64)
    w_sym = np.concatenate([w_norm, w_t, w_norm, w_t])
    psi_grid = _split_sas_forward(np.broadcast_to(xi_sym, (len(xi_sym), len(sas_g))), sas_g, sas_tau)
    return np.ascontiguousarray(w_sym @ psi_grid, dtype=np.float64)


def _fit_latent_nc_proposal(z_pool: np.ndarray, lw_pool: np.ndarray, seed64: int) -> _LatentNCProposal:
    """Fit an O(d*r) latent Split-Tail Normal-Crossing + eigen/low-rank + diagonal proposal."""
    n, d = z_pool.shape
    fin = np.isfinite(lw_pool) & np.all(np.isfinite(z_pool), axis=1)
    if int(np.count_nonzero(fin)) < 25:
        return _LatentNCProposal.identity(d)

    z_f = z_pool[fin]
    lw_f = lw_pool[fin]
    raw_neff = _raw_ess_total(lw_f)
    _, ps = psis_smooth_weights(lw_f)
    w, neff = _temper_weights_for_fit(lw_f, min_neff=40.0)
    k_est = float(ps.get("k_hat", 0.65))
    if not math.isfinite(k_est):
        k_est = 0.85

    # Heavier defensive Student-t base tail only when raw_neff >= 80 and k_hat > 0.50 in low dimension.
    if d <= 8 and raw_neff >= 80.0 and k_est > 0.55:
        t_weight = 0.25
        t_df = 3.0
        t_scale = 1.30
    elif d <= 16 and raw_neff >= 80.0 and k_est > 0.50:
        t_weight = 0.22
        t_df = 3.5
        t_scale = 1.25
    else:
        t_weight = MIX_T_WEIGHT
        t_df = MIX_T_DF
        t_scale = MIX_T_SCALE

    var_q0 = (1.0 - t_weight) + t_weight * (t_scale**2) * (t_df / (t_df - 2.0))
    sd_q0 = math.sqrt(var_q0)

    # High-dimensional James-Stein / soft-thresholded guard (d >= 128 with small untempered ESS):
    # prevents noisy 40-sample weighted averages from shifting hundreds of coordinates simultaneously.
    high_dim_low_ess = (d >= 128) and (raw_neff < max(48.0, 0.25 * float(d)))
    mu_emp = w @ z_f
    if high_dim_low_ess:
        thresh = 2.2 * sd_q0 / math.sqrt(max(neff, 8.0))
        mu_st = np.sign(mu_emp) * np.maximum(0.0, np.abs(mu_emp) - thresh)
        norm_sq = float(np.sum(mu_emp * mu_emp)) / max(var_q0, 1e-12)
        js = max(0.0, 1.0 - float(d - 2) / max(neff * norm_sq, 1e-12))
        gamma_mu = float(raw_neff / (raw_neff + 24.0))
        mu = np.where(np.abs(mu_st) > 0.0, gamma_mu * mu_st, gamma_mu * js * mu_emp)
        dz = z_f - mu[None, :]
        var_emp = w @ (dz * dz)
        gamma_var = float(raw_neff / (raw_neff + 36.0))
        diag_scale = np.clip(1.03 * np.sqrt(gamma_var * (var_emp / var_q0) + (1.0 - gamma_var)), 0.35, 4.0)
        gamma = gamma_var
    else:
        gamma = float(neff / (neff + 18.0))
        mu = gamma * mu_emp
        dz = z_f - mu[None, :]
        var_emp = w @ (dz * dz)
        overdisp = 1.085 + 0.16 * min(max(k_est - 0.35, 0.0), 0.90)
        min_dscale = 0.985 if k_est > 0.38 else 0.18
        diag_scale = np.clip(overdisp * np.sqrt(gamma * (var_emp / var_q0) + (1.0 - gamma)), min_dscale, 7.5)

    u = dz / diag_scale[None, :]
    V = np.zeros((d, 0), dtype=np.float64)
    mults = np.zeros(0, dtype=np.float64)
    Q_full: np.ndarray | None = None
    eig_mults: np.ndarray | None = None

    allow_rotation = (not high_dim_low_ess) or (raw_neff >= 64.0)
    max_rank = min(d, 20 if d <= 80 else 32, max(0, int(neff // 8))) if allow_rotation else 0

    if allow_rotation and max_rank > 0:
        if len(u) > 2048:
            top_idx = np.argpartition(-w, 2048)[:2048]
            w_sub = w[top_idx]
            w_sub = w_sub / float(np.sum(w_sub))
            u_sub = u[top_idx]
        else:
            w_sub = w
            u_sub = u
        x_w = (np.sqrt(w_sub)[:, None] * u_sub) / sd_q0
        if d <= 8 and raw_neff >= 120.0:
            # Exact orthogonal eigenbasis when N_eff / d >= 15 (zero Marchenko-Pastur shrinkage bias):
            # aligns split-tail SAS directly with curved 2D-8D saturation ridges (e.g. Michaelis-Menten K_m/V_m).
            cov = x_w.T @ x_w
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            shrunk = gamma * np.maximum(evals, 1e-4) + (1.0 - gamma)
            min_em = 0.96 if k_est > 0.40 else 0.25
            eig_mults = np.ascontiguousarray(np.clip(1.02 * np.sqrt(shrunk), min_em, 5.5), dtype=np.float64)
            Q_full = np.ascontiguousarray(evecs, dtype=np.float64)
        elif d <= 80:
            cov = x_w.T @ x_w
            cov = 0.5 * (cov + cov.T)
            evals, evecs = np.linalg.eigh(cov)
            shrunk = gamma * np.maximum(evals, 1e-4) + (1.0 - gamma)
            min_m = 0.985 if k_est > 0.38 else 0.25
            m_all = np.clip(1.025 * np.sqrt(shrunk), min_m, 5.0)
            order = np.argsort(-np.abs(np.log(m_all)))[:max_rank]
            keep = [int(k) for k in order if abs(math.log(float(m_all[int(k)]))) > 0.05]
            if keep:
                V = np.ascontiguousarray(evecs[:, keep], dtype=np.float64)
                mults = np.ascontiguousarray(m_all[keep], dtype=np.float64)
        else:
            # O(N * d * r) randomized subspace SVD without forming a d x d covariance matrix.
            rng = np.random.default_rng(int(seed64) & 0xFFFFFFFFFFFFFFFF)
            k_proj = min(d, max_rank + 8)
            omega = rng.normal(size=(d, k_proj))
            sketch = x_w.T @ (x_w @ omega)
            q_orth, _ = np.linalg.qr(sketch, mode="reduced")
            proj = x_w @ q_orth
            small_cov = proj.T @ proj
            small_cov = 0.5 * (small_cov + small_cov.T)
            evals, small_vecs = np.linalg.eigh(small_cov)
            shrunk = gamma * np.maximum(evals, 1e-4) + (1.0 - gamma)
            m_all = np.clip(1.02 * np.sqrt(shrunk), 0.25, 5.0)
            order = np.argsort(-np.abs(np.log(m_all)))[:max_rank]
            keep = [int(k) for k in order if abs(math.log(float(m_all[int(k)]))) > 0.05]
            if keep:
                V = np.ascontiguousarray(q_orth @ small_vecs[:, keep], dtype=np.float64)
                mults = np.ascontiguousarray(m_all[keep], dtype=np.float64)

    # Split-tail asymmetric-exponent SAS calibration: strictly gated on untempered raw_neff >= 64
    # so low-ESS high-d models (raw_neff < 64 tempered to 40) never fit noisy per-coordinate tail warps.
    sas_g = np.zeros(d, dtype=np.float64)
    sas_tau = np.zeros(d, dtype=np.float64)
    sas_mean = np.zeros(d, dtype=np.float64)
    allow_sas = (raw_neff >= 64.0) and (d <= 80 or raw_neff >= max(160.0, 2.0 * float(d)))
    if allow_sas:
        if Q_full is not None and eig_mults is not None:
            w_white = (u @ Q_full) / eig_mults[None, :]
        elif V.shape[1] > 0:
            w_white = u + ((u @ V) * (1.0 / mults - 1.0)[None, :]) @ V.T
        else:
            w_white = u

        std_w = np.clip(w_white / sd_q0, -20.0, 20.0)
        m1 = w @ std_w
        xc = std_w - m1[None, :]

        pos_m = xc > 0.0
        neg_m = xc < 0.0
        rms_pos = np.sqrt(2.0 * np.sum(np.where(pos_m, w[:, None] * xc * xc, 0.0), axis=0))
        rms_neg = np.sqrt(2.0 * np.sum(np.where(neg_m, w[:, None] * xc * xc, 0.0), axis=0))

        # Direct exceedance log-ratio slope on genuine tail exceedances (|xc| > 1.5 and lw_f > lw_med + 0.5):
        # avoids diluting +5 sigma saturation rays (e.g. Michaelis-Menten K_m/V_m) with bulk points at |xc| ~ 1.4.
        lw_med = float(np.median(lw_f))
        dlw = np.clip(lw_f - lw_med, 0.0, 25.0)[:, None]
        hi_exc = (xc > 1.5) & (dlw > 0.5)
        lo_exc = (xc < -1.5) & (dlw > 0.5)
        cnt_hi = np.sum(hi_exc, axis=0)
        cnt_lo = np.sum(lo_exc, axis=0)
        slope_pos = np.where(
            cnt_hi >= 4,
            np.sum(np.where(hi_exc, dlw / np.maximum(xc, 1.5), 0.0), axis=0) / np.maximum(cnt_hi, 1),
            0.0,
        )
        slope_neg = np.where(
            cnt_lo >= 4,
            np.sum(np.where(lo_exc, dlw / np.maximum(-xc, 1.5), 0.0), axis=0) / np.maximum(cnt_lo, 1),
            0.0,
        )

        min_tail = 0.96 if k_est > 0.38 else 0.90
        max_tail = 1.75 if (d <= 8 and k_est > 0.55) else 1.62
        tail_pos = np.clip(1.0 + gamma * (0.28 * (rms_pos - 1.0) + 0.30 * slope_pos), min_tail, max_tail)
        tail_neg = np.clip(1.0 + gamma * (0.28 * (rms_neg - 1.0) + 0.30 * slope_neg), min_tail, max_tail)
        tail_pos = np.where(np.abs(tail_pos - 1.0) > 0.025, tail_pos, 1.0)
        tail_neg = np.where(np.abs(tail_neg - 1.0) > 0.025, tail_neg, 1.0)

        sas_g = np.ascontiguousarray(0.5 * np.log(tail_pos / tail_neg), dtype=np.float64)
        sas_tau = np.ascontiguousarray(0.5 * np.log(tail_pos * tail_neg), dtype=np.float64)
        sas_mean = _estimate_sas_1d_mean(sas_g, sas_tau, t_weight, t_df, t_scale)

    if Q_full is not None and eig_mults is not None:
        log_det = float(np.sum(np.log(diag_scale)) + np.sum(np.log(eig_mults)))
    else:
        log_det = float(np.sum(np.log(diag_scale)) + (np.sum(np.log(mults)) if len(mults) > 0 else 0.0))
    return _LatentNCProposal(
        mean=np.ascontiguousarray(mu, dtype=np.float64),
        diag_scale=np.ascontiguousarray(diag_scale, dtype=np.float64),
        V=V,
        mults=mults,
        Q_full=Q_full,
        eig_mults=eig_mults,
        sas_g=sas_g,
        sas_tau=sas_tau,
        sas_mean=sas_mean,
        log_det_affine=log_det,
        t_weight=t_weight,
        t_df=t_df,
        t_scale=t_scale,
    )


def _raw_ess_total(lw: np.ndarray) -> float:
    fin = np.isfinite(lw)
    if not np.any(fin):
        return 0.0
    sh = lw[fin] - float(np.max(lw[fin]))
    return float(np.exp(2.0 * logsumexp(sh) - logsumexp(2.0 * sh)))


def _psis_total_ess(psis_dict: dict, n_total: int, lw: np.ndarray) -> float:
    if bool(psis_dict.get("valid", False)):
        return float(psis_dict.get("ess_fraction", 0.0)) * float(n_total)
    return _raw_ess_total(lw)


def _run_zero_grad_ais_polish(
    kernel_lib,
    backend,
    is_stan: bool,
    best_plan: NativePlan,
    *,
    z_init: np.ndarray,
    q_init: np.ndarray,
    lp_init: np.ndarray,
    lw_init: np.ndarray,
    psis_init: dict,
    chart_ids_init: np.ndarray | None,
    phys_lp_init: np.ndarray | None,
    chart_log_q_init: np.ndarray | None,
    threads: int | str,
    ais_seq: np.random.SeedSequence,
    batch_draws: int,
    max_rounds: int = 2,
    blowup_spec: PackedBlowupSpec | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, dict]:
    """Run up to ``max_rounds`` batched score=False latent AIS rounds with DMIS balance pooling."""
    n0, dim = z_init.shape
    n_charts = best_plan.atlas_size
    round_seeds = ais_seq.spawn(max_rounds * 2)
    rounds_records: list[dict] = []

    best_q_pool = q_init
    best_lw_pool = lw_init
    best_psis = dict(psis_init)
    best_ess = _psis_total_ess(best_psis, len(best_lw_pool), best_lw_pool)

    # Multi-chart mode: rebalance draw allocation toward empirical posterior mode masses using DMIS.
    if n_charts > 1 and chart_ids_init is not None and phys_lp_init is not None and chart_log_q_init is not None:
        all_q = [q_init]
        all_phys_lp = [phys_lp_init]
        all_chart_lq = [chart_log_q_init]
        chart_counts = np.bincount(chart_ids_init, minlength=n_charts).astype(np.float64)

        cur_lw = lw_init
        cur_chart_lq = chart_log_q_init
        for r_idx in range(max_rounds):
            w_fit, _ = _temper_weights_for_fit(cur_lw, min_neff=32.0)
            mix_fracs = chart_counts / float(np.sum(chart_counts))
            log_mix_terms = cur_chart_lq + np.log(np.maximum(mix_fracs, 1e-12))[None, :]
            log_denom = logsumexp(log_mix_terms, axis=1, keepdims=True)
            resp = np.exp(np.where(np.isfinite(log_denom), log_mix_terms - log_denom, -np.log(n_charts)))
            post_chart_w = w_fit @ resp
            post_chart_w = np.clip(post_chart_w, 0.03, 1.0)
            post_chart_w /= float(np.sum(post_chart_w))

            # If one chart carries > 97% of posterior mass, switch remaining rounds to primary-chart latent AIS.
            dom_c = int(np.argmax(post_chart_w))
            if dom_c == 0 and float(post_chart_w[0]) > 0.97:
                mask0 = chart_ids_init == 0
                if int(np.count_nonzero(mask0)) >= 256:
                    z0_only = z_init[mask0]
                    q0_only = q_init[mask0]
                    # lp_latent = phys_lp + logdet = phys_lp - chart_log_q[:, 0] + log_q0(z)
                    lp0_only = phys_lp_init[mask0] - chart_log_q_init[mask0, 0] + latent_mixture_logpdf(z0_only)
                    lw0_only = _sanitize_is_log_ratios(q0_only, lp0_only - latent_mixture_logpdf(z0_only))
                    _, ps0_only = psis_smooth_weights(lw0_only)
                    sub_q, sub_lw, sub_raw_lw, sub_ps, sub_info = _run_zero_grad_ais_polish(
                        kernel_lib,
                        backend,
                        is_stan,
                        best_plan,
                        z_init=z0_only,
                        q_init=q0_only,
                        lp_init=lp0_only,
                        lw_init=lw0_only,
                        psis_init=ps0_only,
                        chart_ids_init=None,
                        phys_lp_init=None,
                        chart_log_q_init=None,
                        threads=threads,
                        ais_seq=ais_seq,
                        batch_draws=batch_draws,
                        max_rounds=max_rounds - r_idx,
                        blowup_spec=blowup_spec,
                    )
                    if _psis_total_ess(sub_ps, len(sub_raw_lw), sub_raw_lw) > best_ess:
                        return sub_q, sub_lw, sub_raw_lw, sub_ps, sub_info
                break

            s_draw = _seed64(round_seeds[2 * r_idx])
            s_cid = _seed64(round_seeds[2 * r_idx + 1])
            z_r = _qmc_antithetic_mixture_draw(s_draw, batch_draws, dim)
            cid_r, _ = _allocate_chart_ids(s_cid, batch_draws, post_chart_w)
            q_r, phys_lp_r, chart_lq_r = _evaluate_atlas_mt(
                kernel_lib, backend, is_stan, best_plan, z_r, cid_r, threads, blowup_spec=blowup_spec
            )
            all_q.append(q_r)
            all_phys_lp.append(phys_lp_r)
            all_chart_lq.append(chart_lq_r)
            chart_counts += np.bincount(cid_r, minlength=n_charts).astype(np.float64)

            q_pool = np.vstack(all_q)
            phys_pool = np.concatenate(all_phys_lp)
            clq_pool = np.vstack(all_chart_lq)
            dmis_fracs = chart_counts / float(np.sum(chart_counts))
            log_q_dmis = logsumexp(clq_pool + np.log(np.maximum(dmis_fracs, 1e-12))[None, :], axis=1)
            lw_pool = _sanitize_is_log_ratios(q_pool, phys_pool - log_q_dmis)
            _, ps_pool = psis_smooth_weights(lw_pool)
            ess_pool = _psis_total_ess(ps_pool, len(lw_pool), lw_pool)

            accepted = bool(ess_pool > best_ess or float(ps_pool.get("k_hat", float("inf"))) < float(best_psis.get("k_hat", float("inf"))))
            rounds_records.append(
                {
                    "round": r_idx + 1,
                    "mode": "atlas_dmis",
                    "draws": batch_draws,
                    "k_hat": float(ps_pool.get("k_hat", float("inf"))),
                    "ess_fraction": float(ps_pool.get("ess_fraction", 0.0)),
                    "total_ess": ess_pool,
                    "accepted": accepted,
                }
            )
            cur_lw = lw_pool
            cur_chart_lq = clq_pool
            if accepted:
                best_q_pool = q_pool
                best_lw_pool = lw_pool
                best_psis = ps_pool
                best_ess = ess_pool
            if bool(best_psis.get("valid", False)) and float(best_psis["k_hat"]) <= 0.35 and float(best_psis["ess_fraction"]) >= 0.40:
                break

        sm_best, best_psis = psis_smooth_weights(best_lw_pool)
        best_psis = dict(best_psis)
        best_psis["ess"] = float(best_ess)
        return best_q_pool, sm_best, best_lw_pool, best_psis, {"enabled": True, "rounds": len(rounds_records), "history": rounds_records}

    # Single-chart latent Split-Tail Normal-Crossing + eigen/low-rank + diagonal AIS with DMIS balance pooling.
    sens_heavy = bool(is_stan and getattr(backend, "vi_sensitivity_density", backend.sensitivity_density))
    max_cap_rounds = max(max_rounds, 3 if (dim <= 64 and not sens_heavy) else max_rounds)
    extra_seeds = ais_seq.spawn(max_cap_rounds * 2 + 2)
    proposals: list[_LatentNCProposal] = [_LatentNCProposal.identity(dim)]
    counts_per_prop: list[int] = [n0]
    z_chunks: list[np.ndarray] = [z_init]
    q_chunks: list[np.ndarray] = [q_init]
    lp_chunks: list[np.ndarray] = [lp_init]
    # log_g_rows[s] holds [log g_s(z^(0)), ..., log g_s(z^(t))] concatenated.
    log_g_rows: list[np.ndarray] = [latent_mixture_logpdf(z_init)]

    cur_z_pool = z_init
    cur_lw_pool = lw_init

    for r_idx in range(max_cap_rounds):
        if r_idx >= max_rounds:
            # Deterministic 3rd round on low/medium-d targets (d <= 64) when residual tail mismatch persists.
            cur_k = float(best_psis.get("k_hat", float("inf")))
            if not (dim <= 64 and 0.35 < cur_k < 1.15):
                break

        s_fit = _seed64(extra_seeds[2 * r_idx])
        s_draw = _seed64(extra_seeds[2 * r_idx + 1])
        prop_r = _fit_latent_nc_proposal(cur_z_pool, cur_lw_pool, s_fit)
        z_r = prop_r.sample(s_draw, batch_draws)
        q_r, lp_r = _evaluate_latent_mt(
            kernel_lib, backend, is_stan, best_plan, z_r, threads, blowup_spec=blowup_spec
        )

        for s_prev in range(len(proposals)):
            log_g_rows[s_prev] = np.concatenate([log_g_rows[s_prev], proposals[s_prev].logpdf(z_r)])

        proposals.append(prop_r)
        counts_per_prop.append(batch_draws)
        z_chunks.append(z_r)
        q_chunks.append(q_r)
        lp_chunks.append(lp_r)

        z_pool = np.vstack(z_chunks)
        q_pool = np.vstack(q_chunks)
        lp_pool = np.concatenate(lp_chunks)
        log_g_rows.append(prop_r.logpdf(z_pool))

        n_pool = len(z_pool)
        log_alphas = np.log(np.asarray(counts_per_prop, dtype=np.float64) / float(n_pool))
        stacked_log_g = np.vstack([log_alphas[s] + log_g_rows[s] for s in range(len(proposals))])
        log_g_dmis = logsumexp(stacked_log_g, axis=0)

        lw_pool = _sanitize_is_log_ratios(q_pool, lp_pool - log_g_dmis)
        _, ps_pool = psis_smooth_weights(lw_pool)
        ess_pool = _psis_total_ess(ps_pool, n_pool, lw_pool)

        prev_k = float(best_psis.get("k_hat", float("inf")))
        new_k = float(ps_pool.get("k_hat", float("inf")))
        degraded_tail = bool(np.isfinite(prev_k) and prev_k <= 0.55 and (not np.isfinite(new_k) or new_k > max(0.72, prev_k + 0.22)))
        if degraded_tail:
            accepted = False
        elif dim >= 128:
            # High-d guard: require genuine >=24-particle AND >=15% ESS gain (or k_hat drop with ESS >= 64)
            # so degenerate 1-particle -> 1.2-particle noise never overwrites the chart proposal.
            accepted = bool(
                ess_pool > max(best_ess + 24.0, 1.15 * best_ess)
                or (ess_pool >= 64.0 and np.isfinite(new_k) and new_k < prev_k - 0.05)
            )
        else:
            accepted = bool(ess_pool > best_ess or (np.isfinite(new_k) and new_k < prev_k))

        rounds_records.append(
            {
                "round": r_idx + 1,
                "mode": "latent_nc_dmis",
                "draws": batch_draws,
                "rank": d_rot if (d_rot := (dim if prop_r.Q_full is not None else int(prop_r.V.shape[1]))) else 0,
                "k_hat": new_k,
                "ess_fraction": float(ps_pool.get("ess_fraction", 0.0)),
                "total_ess": ess_pool,
                "accepted": accepted,
            }
        )
        cur_z_pool = z_pool
        cur_lw_pool = lw_pool
        if accepted:
            best_q_pool = q_pool
            best_lw_pool = lw_pool
            best_psis = ps_pool
            best_ess = ess_pool

        if bool(best_psis.get("valid", False)) and (
            (float(best_psis["k_hat"]) <= 0.35 and float(best_psis["ess_fraction"]) >= 0.40)
            or (float(best_psis["k_hat"]) <= 0.45 and float(best_psis["ess_fraction"]) >= 0.80)
        ):
            break

    # Zero-cost undiluted adapted-only DMIS check (dim <= 64, >= 2 adapted rounds => >= 4,096 adapted draws):
    # Drops unadapted Round-0 draws whenever adapted proposals have higher per-draw ESS efficiency or better tails.
    if dim <= 64 and len(proposals) >= 3:
        q_adapt = np.vstack(q_chunks[1:])
        lp_adapt = np.concatenate(lp_chunks[1:])
        n_adapt = len(q_adapt)
        adapt_counts = np.asarray(counts_per_prop[1:], dtype=np.float64)
        log_a_adapt = np.log(adapt_counts / float(n_adapt))
        stacked_adapt = np.vstack([log_a_adapt[s - 1] + log_g_rows[s][n0:] for s in range(1, len(proposals))])
        log_g_adapt = logsumexp(stacked_adapt, axis=0)
        lw_adapt = _sanitize_is_log_ratios(q_adapt, lp_adapt - log_g_adapt)
        _, ps_adapt = psis_smooth_weights(lw_adapt)
        ess_adapt = _psis_total_ess(ps_adapt, n_adapt, lw_adapt)
        k_adapt = float(ps_adapt.get("k_hat", float("inf")))
        k_cur = float(best_psis.get("k_hat", float("inf")))
        ef_adapt = float(ps_adapt.get("ess_fraction", 0.0))
        ef_cur = float(best_psis.get("ess_fraction", 0.0))
        if np.isfinite(k_adapt) and ess_adapt >= 250.0 and (
            (k_adapt <= 0.48 and (ess_adapt > best_ess or (k_adapt < k_cur - 0.04 and ess_adapt >= 0.88 * min(best_ess, float(n_adapt)))))
            or (ess_adapt >= 600.0 and k_adapt <= max(0.52, k_cur + 0.015) and ef_adapt > ef_cur + 0.025)
            or (k_adapt <= 0.56 and k_adapt < k_cur - 0.03 and ef_adapt > ef_cur + 0.05)
            or (k_cur > 0.65 and k_adapt <= 0.65 and k_adapt < k_cur - 0.05 and ess_adapt >= 500.0)
        ):
            best_q_pool = q_adapt
            best_lw_pool = lw_adapt
            best_psis = ps_adapt
            best_ess = ess_adapt

    # Deterministic undiluted final adapted proposal check on low/medium-d targets (d <= 64) when
    # early rounds diluted the DMIS denominator (either k_hat > 0.36 or ess_fraction < 0.42):
    if dim <= 64 and len(proposals) >= 2 and not sens_heavy:
        k_cur = float(best_psis.get("k_hat", float("inf")))
        ef_cur = float(best_psis.get("ess_fraction", 0.0))
        if k_cur > 0.36 or ef_cur < 0.42:
            prop_last = proposals[-1]
            z_last = z_chunks[-1]
            q_last = q_chunks[-1]
            lp_last = lp_chunks[-1]
            lw_last1 = _sanitize_is_log_ratios(q_last, lp_last - prop_last.logpdf(z_last))
            _, ps_last1 = psis_smooth_weights(lw_last1)
            k_last1 = float(ps_last1.get("k_hat", float("inf")))
            ef_last1 = float(ps_last1.get("ess_fraction", 0.0))
            if np.isfinite(k_last1) and ef_last1 >= 0.14 and (
                (k_last1 < k_cur - 0.04 and ef_last1 >= max(0.18, ef_cur))
                or (ef_last1 > ef_cur + 0.08 and k_last1 <= k_cur + 0.03)
            ):
                # Top up prop_last with one fresh QMC batch so the undiluted pool has >= 2 * batch_draws (~4,096) draws.
                s_top = _seed64(extra_seeds[-1])
                z_top = prop_last.sample(s_top, max(batch_draws, n0 - len(q_last)))
                q_top, lp_top = _evaluate_latent_mt(
                    kernel_lib, backend, is_stan, best_plan, z_top, threads, blowup_spec=blowup_spec
                )
                q_undil = np.vstack([q_last, q_top])
                lp_undil = np.concatenate([lp_last, lp_top])
                z_undil = np.vstack([z_last, z_top])
                lw_undil = _sanitize_is_log_ratios(q_undil, lp_undil - prop_last.logpdf(z_undil))
                _, ps_undil = psis_smooth_weights(lw_undil)
                ess_undil = _psis_total_ess(ps_undil, len(lw_undil), lw_undil)
                k_undil = float(ps_undil.get("k_hat", float("inf")))
                ef_undil = float(ps_undil.get("ess_fraction", 0.0))
                if np.isfinite(k_undil) and (
                    ess_undil > best_ess
                    or (ef_undil > ef_cur + 0.05 and ess_undil >= 400.0 and k_undil <= max(0.52, k_cur + 0.02))
                    or (k_undil < k_cur - 0.04 and ess_undil >= max(350.0, 0.78 * min(best_ess, float(len(q_undil)))))
                    or (k_cur > 0.64 and k_undil <= 0.60 and ess_undil >= max(600.0, 0.30 * float(len(q_undil))))
                ):
                    best_q_pool = q_undil
                    best_lw_pool = lw_undil
                    best_psis = ps_undil
                    best_ess = ess_undil
                    rounds_records.append(
                        {
                            "round": len(rounds_records) + 1,
                            "mode": "latent_nc_undiluted",
                            "draws": len(z_top),
                            "k_hat": k_undil,
                            "ess_fraction": ef_undil,
                            "total_ess": ess_undil,
                            "accepted": True,
                        }
                    )

    sm_best, best_psis = psis_smooth_weights(best_lw_pool)
    best_psis = dict(best_psis)
    best_psis["ess"] = float(best_ess)
    return best_q_pool, sm_best, best_lw_pool, best_psis, {"enabled": True, "rounds": len(rounds_records), "history": rounds_records}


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


def _draw_sir_for_vi(
    sir_rng: np.random.Generator,
    sir_s64: int,
    q_sir_pool: np.ndarray,
    lw_sir_pool: np.ndarray,
    raw_lw_sir_pool: np.ndarray,
    psis_info: Mapping,
    *,
    draws: int,
    dim: int,
    refine_mode: str,
    plan: NativePlan,
    atlas_weights: Sequence[float] | None = None,
    pb_tgt: object | None = None,
) -> np.ndarray:
    """Produce posterior draws via PSIS-SIR, ESS-tempered SIR, or finite-MGF QMC chart fallback.

    Preserves exact untempered PSIS diagnostics in ``result.psis`` while preventing degenerate
    low-ESS importance weights (e.g. 1-particle collapse in d >= 32) from corrupting ``refine='never'`` draws.
    """
    if refine_mode != "never":
        return _systematic_sir(sir_rng, q_sir_pool, lw_sir_pool, draws)

    k_cur = float(psis_info.get("k_hat", float("inf")))
    ess_cur = float(psis_info.get("ess", 0.0))
    if np.isfinite(k_cur) and k_cur <= 0.52 and ess_cur >= 180.0:
        return _systematic_sir(sir_rng, q_sir_pool, lw_sir_pool, draws)

    inv_cnt = int(psis_info.get("invalid_draws", 0)) + int(psis_info.get("zero_density_draws", 0))
    if dim >= 32 and (not np.isfinite(k_cur) or k_cur > 1.15) and ess_cur < 16.0 and inv_cnt == 0:
        z_g = _qmc_antithetic_standard_normal(sir_s64 ^ 0x4348525453495201, draws, dim)
        nc = plan.atlas_size
        if nc > 1:
            if atlas_weights is not None and len(atlas_weights) == nc:
                wb = np.asarray(atlas_weights, dtype=np.float64)
                wb = np.where(np.isfinite(wb) & (wb > 0.0), wb, 1.0 / nc)
                wb /= float(np.sum(wb))
            else:
                wb = _compute_atlas_prior_weights(plan.atlas_elbos())
            cids, _ = _allocate_chart_ids(sir_s64 ^ 0x9E3779B97F4A7C15, draws, wb)
            q_g = plan.atlas_forward(z_g, cids)
        else:
            q_g = plan.forward(z_g)
        if pb_tgt is not None:
            q_g, _ = pb_tgt.forward_map(q_g)  # type: ignore[attr-defined]
        if np.all(np.isfinite(q_g)):
            return np.ascontiguousarray(q_g, dtype=np.float64)

    n_fin = int(np.count_nonzero(np.isfinite(raw_lw_sir_pool)))
    if ess_cur < 180.0 and n_fin >= 32:
        target_neff = min(180.0, 0.30 * float(n_fin))
        if ess_cur < target_neff:
            w_temp, _ = _temper_weights_for_fit(raw_lw_sir_pool, min_neff=target_neff)
            lw_temp = np.where(w_temp > 0.0, np.log(np.maximum(w_temp, 1e-300)), -np.inf)
            return _systematic_sir(sir_rng, q_sir_pool, lw_temp, draws)

    return _systematic_sir(sir_rng, q_sir_pool, lw_sir_pool, draws)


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
    enable_hierarchical: bool | None = None,
    blowup_spec: PackedBlowupSpec | None = None,
) -> tuple[NativePlan, int]:
    dim = backend.dimension
    eff_lbfgs = (
        int(lbfgs_iterations)
        if lbfgs_iterations is not None
        else (140 if dim <= 12 else (200 if dim < 128 else 180))
    )
    if dim <= 20:
        eff_fit_budget = max(10000, min(16000, 800 * dim))
    elif dim <= 128:
        eff_fit_budget = max(10000, min(22000, 240 * dim))
    else:
        eff_fit_budget = 8500
    eff_passes = min(int(stein_passes), 4) if dim >= 256 else int(stein_passes)
    hier_flag = (
        int(bool(enable_hierarchical))
        if enable_hierarchical is not None
        else (1 if transport_mode in (2, 3) else 0)
    )
    cfg = WeftSteinViConfig(
        seed=seed64,
        rank=rank,
        lbfgs_iterations=eff_lbfgs,
        lbfgs_history=min(max(dim, 8), 24),
        stein_passes=eff_passes,
        holdout_pairs=int(holdout_pairs),
        direction_pairs=min(32, max(8, int(holdout_pairs))),
        fit_budget=eff_fit_budget,
        preserve_basin=1 if preserve_basin else 0,
        transport_mode=transport_mode,
        transport_rank=8,
        transport_steps=4,
        transport_iterations=26,
        objective_pairs=16,
        tau=0.5,
        enable_hierarchical=hier_flag,
    )
    plan_ptr = ct.c_void_p()
    counts = WeftEvalCounts()
    diag_buf = ct.create_string_buffer(131072)
    err_buf = ct.create_string_buffer(4096)
    x0_c = np.ascontiguousarray(x0, dtype=np.float64)

    if is_stan:
        eff_threads, model_arr = backend.worker_models(threads, need_grad=True)
        m = backend.model
        vi_sens = int(bool(getattr(backend, "vi_sensitivity_density", backend.sensitivity_density)))
        if blowup_spec is not None:
            rc = kernel_lib.weft_fit_stein_vi_stan_blowup(
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                dim,
                vi_sens,
                blowup_spec.byref(),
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
        else:
            rc = kernel_lib.weft_fit_stein_vi_stan(
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                dim,
                vi_sens,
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
    *,
    blowup_spec: PackedBlowupSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    z_c = np.ascontiguousarray(z, dtype=np.float64)
    n, d = z_c.shape
    out_q = np.empty((n, d), dtype=np.float64)
    out_lp = np.empty(n, dtype=np.float64)
    counts = WeftEvalCounts()
    err_buf = ct.create_string_buffer(4096)

    if is_stan:
        need_grad = bool(getattr(backend, "vi_sensitivity_density", backend.sensitivity_density))
        eff_threads, model_arr = backend.worker_models(threads, need_grad=need_grad)
        m = backend.model
        if blowup_spec is not None:
            rc = kernel_lib.weft_eval_latent_stan_blowup_mt(
                plan.ptr,
                eff_threads,
                model_arr,
                m.stanlib.bs_log_density,
                m.stanlib.bs_log_density_gradient,
                m.stanlib.bs_free_error_msg,
                int(need_grad),
                blowup_spec.byref(),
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
    # The native evaluators report a log density of -inf or +inf as such. Everything in this module
    # (the PSIS gate above all) reads any evaluation without a finite density as NaN, as before.
    out_lp[np.isinf(out_lp)] = np.nan
    return out_q, out_lp


def _apply_verified_symmetry(
    draws_arr: np.ndarray,
    backend,
    is_stan: bool,
    *,
    unc_names: Sequence[str] | None,
    con_names: Sequence[str] | None,
    seed64: int,
) -> tuple[np.ndarray, dict | None]:
    """Machine-verified exact volume-preserving O(D)/SO(D) and Z2 sign-flip orbit symmetrization.

    Tests candidate unconstrained matrix blocks (M x D, M >= 4, D in {2,3,4}) and vector blocks
    (len >= 4) at 3 distinct posterior draws using value-only logp probes; applies uniform Haar
    orbit symmetrization ONLY when |lp(g.x) - lp(x)| / max(1, |lp(x)|) < 1e-8 across all probes.
    """
    import re
    from collections import Counter

    n_draws, dim = draws_arr.shape
    if n_draws < 16 or dim < 4 or unc_names is None or len(unc_names) != dim:
        return draws_arr, None

    con_counts: Counter[str] | None = None
    if con_names is not None:
        con_counts = Counter(str(nm).replace("[", ".").split(".")[0] for nm in con_names)

    pat = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\.(\d+)(?:\.(\d+))?|\[(\d+)(?:,(\d+))?\])$")
    parsed_2d: dict[str, list[tuple[int, int, int]]] = {}
    parsed_1d: dict[str, list[tuple[int, int]]] = {}
    base_totals: Counter[str] = Counter()
    for idx, nm in enumerate(unc_names):
        s = str(nm)
        base = s.replace("[", ".").split(".")[0]
        base_totals[base] += 1
        m = pat.match(s)
        if not m:
            continue
        b = m.group(1)
        if m.group(3) is not None or m.group(5) is not None:
            i1 = int(m.group(2) if m.group(2) is not None else m.group(4))
            i2 = int(m.group(3) if m.group(3) is not None else m.group(5))
            parsed_2d.setdefault(b, []).append((i1, i2, idx))
        else:
            i1 = int(m.group(2) if m.group(2) is not None else m.group(4))
            parsed_1d.setdefault(b, []).append((i1, idx))

    cand_mats: list[tuple[str, np.ndarray]] = []
    for b, entries in sorted(parsed_2d.items()):
        if len(entries) != base_totals[b]:
            continue
        if con_counts is not None and b in con_counts and con_counts[b] != len(entries):
            continue
        r_vals = sorted({e[0] for e in entries})
        c_vals = sorted({e[1] for e in entries})
        nr, nc = len(r_vals), len(c_vals)
        if nr * nc != len(entries):
            continue
        r_map = {v: i for i, v in enumerate(r_vals)}
        c_map = {v: i for i, v in enumerate(c_vals)}
        grid = np.full((nr, nc), -1, dtype=np.int64)
        for rv, cv, idx in entries:
            grid[r_map[rv], c_map[cv]] = idx
        if np.any(grid < 0):
            continue
        if nr >= 4 and nc in (2, 3, 4):
            cand_mats.append((b, grid))
        elif nc >= 4 and nr in (2, 3, 4):
            cand_mats.append((b, grid.T.copy()))

    cand_vecs: list[tuple[str, np.ndarray]] = []
    for b, entries in sorted(parsed_1d.items()):
        if len(entries) != base_totals[b] or len(entries) < 4:
            continue
        if con_counts is not None and b in con_counts and con_counts[b] != len(entries):
            continue
        entries_s = sorted(entries, key=lambda e: e[0])
        cand_vecs.append((b, np.array([e[1] for e in entries_s], dtype=np.int64)))

    if not cand_mats and not cand_vecs:
        return draws_arr, None

    # Select 3 distinct finite probe rows.
    probe_rows: list[np.ndarray] = []
    seen_b: set[bytes] = set()
    for p_idx in (0, n_draws // 3, (2 * n_draws) // 3, n_draws // 2, n_draws - 1):
        row = draws_arr[p_idx]
        if np.all(np.isfinite(row)):
            kb = row.tobytes()
            if kb not in seen_b:
                seen_b.add(kb)
                probe_rows.append(row.copy())
                if len(probe_rows) == 3:
                    break
    if len(probe_rows) < 2:
        return draws_arr, None
    X0 = np.stack(probe_rows)
    n_p = len(X0)

    def _eval_lp_sym(X: np.ndarray) -> np.ndarray:
        X_c = np.ascontiguousarray(X, dtype=np.float64)
        if is_stan:
            return np.asarray(
                backend.evaluate(X_c, score=False, strict=False, threads=1, use_vi_density=True),
                dtype=np.float64,
            )
        lp_p = np.asarray(backend.target.evaluate(X_c, score=False, strict=False), dtype=np.float64)
        backend.lp_calls += len(X_c)
        return lp_p

    lp0 = _eval_lp_sym(X0)
    if not np.all(np.isfinite(lp0)):
        return draws_arr, None
    denom = np.maximum(1.0, np.abs(lp0))

    rng = np.random.default_rng((int(seed64) ^ 0x57310B172026) & 0xFFFFFFFFFFFFFFFF)
    out = draws_arr.copy()
    applied: list[dict] = []

    for b, grid in cand_mats:
        M, D = grid.shape
        K0 = X0[:, grid]  # (n_p, M, D)
        if float(np.max(np.abs(K0))) < 1e-4:
            continue
        # Deterministic nontrivial SO(D) rotation (det=+1) and O(D)\SO(D) reflection (det=-1)
        A = rng.normal(size=(D, D))
        Q_pos, R_pos = np.linalg.qr(A)
        sgn = np.sign(np.diag(R_pos))
        sgn[sgn == 0.0] = 1.0
        Q_pos = Q_pos * sgn[None, :]
        if float(np.linalg.det(Q_pos)) < 0.0:
            Q_pos[:, 0] *= -1.0
        Q_neg = Q_pos.copy()
        Q_neg[:, 0] *= -1.0

        X_pos = X0.copy()
        X_pos[:, grid] = np.einsum("nmd,dk->nmk", K0, Q_pos)
        X_neg = X0.copy()
        X_neg[:, grid] = np.einsum("nmd,dk->nmk", K0, Q_neg)
        if float(np.max(np.abs(X_pos - X0))) < 1e-4 or float(np.max(np.abs(X_neg - X0))) < 1e-4:
            continue

        lp_test = _eval_lp_sym(np.vstack([X_pos, X_neg]))
        if not np.all(np.isfinite(lp_test)):
            continue
        rel_pos = float(np.max(np.abs(lp_test[:n_p] - lp0) / denom))
        rel_neg = float(np.max(np.abs(lp_test[n_p:] - lp0) / denom))
        if rel_pos < 1e-8:
            full_od = rel_neg < 1e-8
            # Uniform Haar matrices via Mezzadri's QR correction.
            G_h = rng.normal(size=(n_draws, D, D))
            Q_h, R_h = np.linalg.qr(G_h)
            d_r = np.sign(np.diagonal(R_h, axis1=-2, axis2=-1))
            d_r[d_r == 0.0] = 1.0
            Q_h = Q_h * d_r[:, None, :]
            if not full_od:
                dets = np.linalg.det(Q_h)
                neg_m = dets < 0.0
                if np.any(neg_m):
                    Q_h[neg_m, :, 0] *= -1.0
            out[:, grid] = np.einsum("nmd,ndk->nmk", out[:, grid], Q_h)
            applied.append(
                {
                    "block": b,
                    "group": f"O({D})" if full_od else f"SO({D})",
                    "shape": [int(M), int(D)],
                    "max_rel_diff": float(max(rel_pos, rel_neg) if full_od else rel_pos),
                }
            )

    for b, idxs in cand_vecs:
        if float(np.max(np.abs(X0[:, idxs]))) < 1e-4:
            continue
        X_flip = X0.copy()
        X_flip[:, idxs] *= -1.0
        lp_flip = _eval_lp_sym(X_flip)
        if not np.all(np.isfinite(lp_flip)):
            continue
        rel_flip = float(np.max(np.abs(lp_flip - lp0) / denom))
        if rel_flip < 1e-8:
            signs = np.ones(n_draws, dtype=np.float64)
            signs[n_draws // 2 :] = -1.0
            rng.shuffle(signs)
            out[:, idxs] *= signs[:, None]
            applied.append(
                {
                    "block": b,
                    "group": "Z2_sign",
                    "len": int(len(idxs)),
                    "max_rel_diff": rel_flip,
                }
            )

    if not applied:
        return draws_arr, None
    return np.ascontiguousarray(out, dtype=np.float64), {"enabled": True, "orbits": applied}


def _count_distinct_rows(draws: np.ndarray) -> int:
    """Number of distinct rows, from a random one-dimensional projection (O(n d + n log n))."""
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        return int(len(arr))
    weights = np.random.default_rng(0x5EED).standard_normal(arr.shape[1])
    with np.errstate(invalid="ignore", over="ignore"):
        projected = arr @ weights
    return int(len(np.unique(projected[np.isfinite(projected)]))) + int(np.sum(~np.isfinite(projected)))


def _warn_if_unreliable(result: "VariationalResult", *, stacklevel: int = 2) -> None:
    message = result.reliability()["message"]
    if message:
        warn_diagnostic(message, stacklevel=stacklevel + 1)


def _refinement_needs_diagonal_frame(plan_diagnostics: Mapping, dim: int) -> bool:
    """Apply fit_transport's diagonal-fallback rule to the chart the refinement is about to run in.

    ``native/include/weftmc/transport.hpp`` drops a chart's frozen off-diagonal directions when
    ``d >= 12`` and the held-out log-ratio standard deviation of the affine chart exceeds
    ``max(1.45, 0.071 * sqrt(d))``. ``refinement_plan`` in ``native/weft_kernel.cpp`` strips any
    nonlinear transport back to the Gaussian affine chart, so when ``selected_kind`` is nonlinear we
    audit ``gaussian_holdout`` (the affine chart refinement runs in) rather than ``selected_audit``.
    """
    if dim < 12:
        return False
    kind = plan_diagnostics.get("selected_kind", "affine")
    gauss_audit = plan_diagnostics.get("gaussian_holdout")
    thresh = max(1.45, 0.071 * float(np.sqrt(dim)))
    if kind != "affine" and isinstance(gauss_audit, Mapping) and gauss_audit:
        audit = gauss_audit
    else:
        audit = plan_diagnostics.get("selected_audit") or {}
        if kind == "affine" and isinstance(gauss_audit, Mapping) and gauss_audit:
            if audit.get("invalid") or gauss_audit.get("invalid"):
                return True
            asd = audit.get("log_ratio_sd")
            gsd = gauss_audit.get("log_ratio_sd")
            if asd is not None and gsd is not None and np.isfinite(asd) and np.isfinite(gsd):
                return max(float(asd), float(gsd)) > thresh
    if audit.get("invalid"):
        return True
    log_ratio_sd = audit.get("log_ratio_sd")
    if log_ratio_sd is None or not np.isfinite(log_ratio_sd):
        return True
    return float(log_ratio_sd) > thresh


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
    diagonal_frame: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run native C++17 multi-chain NUTS inside the fitted Stein-IV chart when PSIS k_hat > 0.5.

    With ``diagonal_frame=True`` the chains run in the chart's marginal-scale diagonal frame and adapt
    a transient diagonal metric, as ``sample`` does on its ``diagonal_fallback`` charts, instead of
    trusting the chart's frozen low-rank directions.

    Chains run concurrently across ``WorkerPool`` worker threads (with 16 MB POSIX stacks) while
    deriving per-chain SplitMix64 seeds solely from ``seed64`` and chain index, ensuring exact
    bit-for-bit reproducibility across single-threaded and multi-threaded execution.
    """
    t0 = time.perf_counter()
    d = int(mean0.shape[0])
    n_chains = 4
    draws_per_chain = max(32, int(np.ceil(draws / float(n_chains))))
    if diagonal_frame:
        warmup_steps = 250 if d < 32 else 500
        eff_target_fidelity = 0.90
    else:
        warmup_steps = 200 if d <= 32 else 150
        eff_target_fidelity = 0.95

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
        target_fidelity=eff_target_fidelity,
        recovery_windows=2,
        diagonal_frame=int(bool(diagonal_frame)),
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
    data: str | Path | Mapping | None = None,
    user_header: str | Path | None = None,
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
    psis_mode: str = "auto",
    prior_scales: float | Mapping[str, float] | np.ndarray | None = None,
    param_names: Sequence[str] | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    warn_unreliable: bool = True,
) -> VariationalResult:
    """Fit parallel O(d*r) Stein-IV VI + transport, compute PSIS-SIR draws, and build PosteriorInsights.

    With ``warn_unreliable=True`` (the default) a ``WeftDiagnosticWarning`` is raised when the returned
    draws fail a reliability check: unrefined PSIS-SIR draws with k-hat above 0.7 or an invalid PSIS
    fit, or refined draws whose trajectory chains failed a health check. ``VariationalResult.reliability()``
    holds the same verdict. Pass ``False`` when only the chart or the insights are used.
    """
    from .minibatch_vi import MiniBatchTarget, fit_minibatch_vi

    if isinstance(target, MiniBatchTarget):
        mb_result = fit_minibatch_vi(
            target,
            start=start,
            draws=draws,
            rank=rank,
            epochs=epochs,
            method=method,
            chains=chains,
            optimizer=optimizer,
            weight_decay=weight_decay,
            transport=transport,
            psis_draws=psis_draws,
            psis_mode=psis_mode,
            seed=seed,
            prior_scales=prior_scales,
            param_names=param_names,
            groups=groups,
        )
        if warn_unreliable:
            _warn_if_unreliable(mb_result)
        return mb_result

    t_compile0 = time.perf_counter()
    was_coerced = isinstance(target, (str, Path))
    target = coerce_stan_target(target, data=data, seed=seed, user_header=user_header)
    compile_elapsed = (time.perf_counter() - t_compile0) if was_coerced else 0.0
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

    init_seq, fit_seq, psis_seq, sir_seq, ref_seq, ais_seq = np.random.SeedSequence(seed).spawn(6)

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
        stein_grads_pre_psis = max(int(backend.score_calls - grad0), 1)
        stein_eval_sec = (time.perf_counter() - t0) / float(stein_grads_pre_psis)
        if is_stan:
            vi_sens_active = bool(getattr(backend, "vi_sensitivity_density", backend.sensitivity_density))
            vi_eval_sec = float(
                density_check.get("grad_eval_seconds", 0.0)
                if vi_sens_active
                else density_check.get("fast_eval_seconds", 0.0)
            )
            if vi_sens_active and stein_eval_sec > 0.0:
                vi_eval_sec = min(vi_eval_sec, stein_eval_sec)
            slow_vi_eval = vi_eval_sec > 0.010 and stein_eval_sec > 0.005
        else:
            vi_eval_sec = stein_eval_sec
            slow_vi_eval = vi_eval_sec > 0.010

        # Draw max(draws, PSIS_DRAWS) latent QMC points by default, or max(draws, psis_draws) when psis_draws > 0.
        # On slow models (>10 ms per VI log-density evaluation), adaptively cap default n_eval so PSIS/AIS stay fast.
        if int(psis_draws) > 0:
            n_eval = max(draws, int(psis_draws))
        else:
            n_eval = max(draws, PSIS_DRAWS)
            if slow_vi_eval:
                n_eval = min(n_eval, 1024 if vi_eval_sec > 0.040 else 2048)
        psis_s64 = _seed64(psis_seq)
        z_all = _qmc_antithetic_mixture_draw(psis_s64, n_eval, dim)
        n_charts = best_plan.atlas_size
        atlas_prior_weights: list[float] = [1.0]
        chart_ids_all: np.ndarray | None = None
        phys_lp_all: np.ndarray | None = None
        chart_log_q_all: np.ndarray | None = None
        lp_all_latent: np.ndarray

        if n_charts > 1:
            prior_w_arr = _compute_atlas_prior_weights(best_plan.atlas_elbos())
            atlas_prior_weights = [float(v) for v in prior_w_arr]
            chart_ids_all, actual_fracs = _allocate_chart_ids(
                psis_s64 ^ 0xD1B54A32D192ED03, n_eval, prior_w_arr
            )
            q_all, phys_lp_all, chart_log_q_all = _evaluate_atlas_mt(
                kernel_lib, backend, is_stan, best_plan, z_all, chart_ids_all, threads
            )
            log_q_mix = logsumexp(
                chart_log_q_all + np.log(np.maximum(actual_fracs, 1e-12))[None, :], axis=1
            )
            strict_lw_all = phys_lp_all - log_q_mix
            mask0 = chart_ids_all == 0
            # A single primary chart cannot serve as a global independence-MTM proposal when
            # genuine secondary modes exist across a saddle barrier.
            primary_chart_psis = {
                "valid": False,
                "k_hat": float("inf"),
                "ess_fraction": 0.0,
                "raw_ess_fraction": 0.0,
                "psis_ess_fraction": 0.0,
                "max_weight_ratio": float("inf"),
                "max_raw_weight_ratio": float("inf"),
                "tail_samples": 0,
                "invalid_draws": 0,
                "zero_density_draws": 0,
                "multimodal_atlas": True,
            }
            lp_all_latent = strict_lw_all + latent_mixture_logpdf(z_all)
        else:
            q_all, lp_all_latent = _evaluate_latent_mt(
                kernel_lib, backend, is_stan, best_plan, z_all, threads
            )
            strict_lw_all = lp_all_latent - latent_mixture_logpdf(z_all)
            primary_chart_psis = psis_diagnostics(strict_lw_all)

        # In strictly MCMC-free mode (refine="never"), out-of-support target rejections (finite q, NaN lp)
        # carry zero posterior density (lw = -inf); for MTM / auto-NUTS gating, primary_chart_psis stays strict.
        lw_all = _sanitize_is_log_ratios(q_all, strict_lw_all) if refine_mode == "never" else strict_lw_all

        smoothed_lw_all, psis_info = psis_smooth_weights(lw_all)
        psis_info = dict(psis_info)
        psis_info["ess"] = float(_psis_total_ess(psis_info, len(lw_all), lw_all))

        z_prop = np.ascontiguousarray(z_all[:draws], dtype=np.float64)
        q_prop = np.ascontiguousarray(q_all[:draws], dtype=np.float64)
        raw_lw = np.ascontiguousarray(lw_all[:draws], dtype=np.float64)
        if len(raw_lw) == len(smoothed_lw_all):
            prop_log_weights = smoothed_lw_all
        elif len(raw_lw) >= 25:
            prop_log_weights, _ = psis_smooth_weights(raw_lw)
        else:
            finite_sub = np.isfinite(raw_lw)
            if np.any(finite_sub):
                sh = np.where(finite_sub, raw_lw - float(np.max(raw_lw[finite_sub])), -np.inf)
                prop_log_weights = sh - float(logsumexp(sh))
            else:
                prop_log_weights = np.full(len(raw_lw), -np.log(max(len(raw_lw), 1)), dtype=np.float64)

        stein_grads = int(backend.score_calls - grad0)

        q_sir_pool = q_all
        lw_sir_pool = smoothed_lw_all
        raw_lw_sir_pool = lw_all
        ais_info: dict = {"enabled": False, "rounds": 0}
        ais_batch = min(1024 if slow_vi_eval else 2048, max(512, min(draws, n_eval)))
        ais_max_rounds = 1 if slow_vi_eval else 2

        def _maybe_run_base_ais() -> None:
            nonlocal q_sir_pool, lw_sir_pool, raw_lw_sir_pool, psis_info, ais_info
            if ais_info.get("enabled"):
                return
            k_b = float(psis_info.get("k_hat", float("inf")))
            ef_b = float(psis_info.get("ess_fraction", 0.0))
            ess_b = float(psis_info.get("ess", 0.0))
            skip_base = (
                (bool(psis_info.get("valid", False)) and k_b <= 0.35 and ef_b >= 0.40)
                or (dim >= 128 and (not np.isfinite(k_b) or k_b > 1.35) and ess_b < 24.0)
            )
            if refine_mode == "never" and transport not in ("none", "affine") and not skip_base:
                q_sir_pool, lw_sir_pool, raw_lw_sir_pool, psis_info, ais_info = _run_zero_grad_ais_polish(
                    kernel_lib,
                    backend,
                    is_stan,
                    best_plan,
                    z_init=z_all,
                    q_init=q_all,
                    lp_init=lp_all_latent,
                    lw_init=lw_all,
                    psis_init=psis_info,
                    chart_ids_init=chart_ids_all,
                    phys_lp_init=phys_lp_all,
                    chart_log_q_init=chart_log_q_all,
                    threads=threads,
                    ais_seq=ais_seq,
                    batch_draws=ais_batch,
                    max_rounds=ais_max_rounds,
                )

        base_q_prop = q_prop
        base_rw_fin = raw_lw[np.isfinite(raw_lw)]
        base_chart_elbo = float(np.mean(base_rw_fin)) if len(base_rw_fin) > 0 else -float("inf")
        k_init_val = float(psis_info.get("k_hat", float("inf")))
        ess_init_frac = float(psis_info.get("ess_fraction", 0.0) or 0.0)
        sel_kind_str = str(best_plan.diagnostics.get("selected_kind", "affine"))
        no_cpp_blowup = ("projective_blowup" not in sel_kind_str) and (sel_kind_str != "composed")

        # If initial base chart has moderate tail (k <= 0.85), run base AIS first so k_val reflects
        # polished base tails; if severe funnel collapse (k > 0.85), probe multi-parent blowup BEFORE
        # wasting 4,096+ AIS evaluations on an unpulled-back funnel neck.
        if np.isfinite(k_init_val) and k_init_val <= 0.85:
            _maybe_run_base_ais()

        k_val = float(psis_info.get("k_hat", float("inf")))
        ess_frac_val = float(psis_info.get("ess_fraction", 0.0) or 0.0)

        blowup_diag: dict | None = None
        saved_blowup_plan: NativePlan | None = None
        saved_blowup_target: object | None = None
        saved_blowup_atlas_weights: list[float] | None = None
        pb_refine_ctx: dict | None = None
        extra_parent_couplings: list[dict] = []
        sir_draws: np.ndarray | None = None

        if (
            transport == "auto"
            and dim <= 600
            and (
                not bool(psis_info.get("valid", False))
                or not np.isfinite(k_val)
                or k_val > 0.50
                or (no_cpp_blowup and (k_val > 0.35 or ess_frac_val < 0.35))
            )
        ):
            from .blowup import (
                MultiParentPulledBackTarget,
                _trimmed_elbo,
                discover_perblock_multiparent_blowup,
            )

            if param_names is not None:
                unc_for_probe: Sequence[str] | None = param_names
            elif is_stan:
                unc_for_probe = backend.model.param_unc_names()
            elif hasattr(target, "param_names"):
                unc_for_probe = getattr(target, "param_names")
            else:
                unc_for_probe = None
            groups_for_probe = groups if groups is not None else getattr(target, "groups", None)
            pc_for_probe = best_plan.diagnostics.get("parent_couplings", ())

            def _eval_probe_rows(X_rows: np.ndarray) -> np.ndarray:
                if is_stan:
                    _, G_p = backend.evaluate(X_rows, score=True, strict=False, threads=threads)
                    return np.asarray(G_p, dtype=np.float64)
                lp_p, G_p = target.evaluate(X_rows, score=True, strict=False)
                backend.score_calls += len(X_rows)
                backend.invalid_pilot += int(
                    np.count_nonzero(~np.isfinite(np.asarray(lp_p, dtype=np.float64)))
                )
                return np.asarray(G_p, dtype=np.float64)

            con_for_probe = (
                backend.model.param_names(include_tp=False, include_gq=False)
                if is_stan and param_names is None
                else None
            )
            try:
                spec = discover_perblock_multiparent_blowup(
                    _eval_probe_rows,
                    dim,
                    unc_names=unc_for_probe,
                    constrained_names=con_for_probe,
                    groups=groups_for_probe,
                    parent_couplings=pc_for_probe,
                    conditional_scales=stein_arrays["conditional_scales"],
                    base_point=stein_arrays["mean"],
                )
            except FloatingPointError:
                spec = {"children": []}

            if spec["children"]:
                for term in spec["parent_terms"]:
                    extra_parent_couplings.append(
                        {
                            "parent_index": int(term["parent"]),
                            "children": [int(spec["children"][cpos]) for cpos in term["child_positions"]],
                            "log_scale_slope": float(-0.5 * np.median(term["alpha"])),
                        }
                    )

                pb_tgt = MultiParentPulledBackTarget(
                    backend if is_stan else target,
                    spec,
                    threads=threads,
                )
                pb_adapter = PythonTargetAdapter(pb_tgt, dim)
                pb_packed = PackedBlowupSpec(spec) if is_stan else None
                pb_eval_backend = backend if is_stan else pb_adapter
                pb_eval_is_stan = bool(is_stan)
                pb_plans: list[NativePlan] = []
                try:
                    pb_init_seq, pb_fit_seq, pb_psis_seq, pb_sir_seq, _pb_ref_seq, pb_ais_seq = (
                        np.random.SeedSequence(seed).spawn(6)
                    )
                    if start_rows is None:
                        xi0_rows = _find_default_start(pb_adapter, False, dim, pb_init_seq)[None, :]
                    else:
                        xi_cand = pb_tgt.inverse_map(start_rows)
                        lp_c, g_c = pb_tgt.evaluate(xi_cand, score=True, strict=False)
                        if not is_stan:
                            pb_adapter.score_calls += len(xi_cand)
                        if np.all(np.isfinite(lp_c)) and np.all(np.isfinite(g_c)):
                            xi0_rows = xi_cand
                        else:
                            xi0_rows = _find_default_start(pb_adapter, False, dim, pb_init_seq)[None, :]

                    pb_fit_subseeds = pb_fit_seq.spawn(len(xi0_rows))
                    pb_best_plan: NativePlan | None = None
                    for idx_pb, row_pb in enumerate(xi0_rows):
                        plan_pb, _ = _fit_stein_plan(
                            kernel_lib,
                            pb_eval_backend,
                            pb_eval_is_stan,
                            row_pb,
                            _seed64(pb_fit_subseeds[idx_pb]),
                            rank=eff_rank,
                            threads=threads,
                            transport_mode=transport_mode,
                            preserve_basin=preserve_basin,
                            stein_passes=int(stein_passes),
                            lbfgs_iterations=lbfgs_iterations,
                            holdout_pairs=int(holdout_pairs),
                            enable_hierarchical=False,
                            blowup_spec=pb_packed,
                        )
                        pb_plans.append(plan_pb)
                        if pb_best_plan is None:
                            pb_best_plan = plan_pb
                        else:
                            ev_c0 = pb_best_plan.diagnostics.get("selected_audit", {}).get("mean")
                            ev_c1 = plan_pb.diagnostics.get("selected_audit", {}).get("mean")
                            if ev_c1 is not None and (ev_c0 is None or ev_c1 > ev_c0):
                                pb_best_plan = plan_pb

                    assert pb_best_plan is not None
                    pb_stein_arrays = pb_best_plan.stein_summary()
                    pb_psis_s64 = _seed64(pb_psis_seq)
                    z_pb = _qmc_antithetic_mixture_draw(pb_psis_s64, n_eval, dim)
                    pb_n_charts = pb_best_plan.atlas_size
                    pb_atlas_weights = [1.0]
                    pb_cids: np.ndarray | None = None
                    pb_phys_lp: np.ndarray | None = None
                    pb_chart_lq: np.ndarray | None = None
                    pb_screen_rejected = False

                    if pb_n_charts > 1:
                        pb_pw = _compute_atlas_prior_weights(pb_best_plan.atlas_elbos())
                        pb_atlas_weights = [float(v) for v in pb_pw]
                        pb_cids, pb_fracs = _allocate_chart_ids(
                            pb_psis_s64 ^ 0xD1B54A32D192ED03, n_eval, pb_pw
                        )
                        xi_all, pb_phys_lp, pb_chart_lq = _evaluate_atlas_mt(
                            kernel_lib,
                            pb_eval_backend,
                            pb_eval_is_stan,
                            pb_best_plan,
                            z_pb,
                            pb_cids,
                            threads,
                            blowup_spec=pb_packed,
                        )
                        pb_lq_mix = logsumexp(
                            pb_chart_lq + np.log(np.maximum(pb_fracs, 1e-12))[None, :], axis=1
                        )
                        pb_strict_lw = pb_phys_lp - pb_lq_mix
                        pb_lp_latent = pb_strict_lw + latent_mixture_logpdf(z_pb)
                    else:
                        # Fast 512-draw QMC screen in refine="never" mode to avoid evaluating 4,000+ draws
                        # on a collapsed pullback; accepted pullbacks reuse the first 512 draws identically.
                        n_scr = 512
                        if refine_mode == "never" and n_eval > n_scr + 256:
                            xi_scr, lp_scr = _evaluate_latent_mt(
                                kernel_lib,
                                pb_eval_backend,
                                pb_eval_is_stan,
                                pb_best_plan,
                                z_pb[:n_scr],
                                threads,
                                blowup_spec=pb_packed,
                            )
                            lw_scr = _sanitize_is_log_ratios(
                                xi_scr, lp_scr - latent_mixture_logpdf(z_pb[:n_scr])
                            )
                            _, ps_scr = psis_smooth_weights(lw_scr)
                            k_scr = float(ps_scr.get("k_hat", float("inf")))
                            ess_scr = float(_psis_total_ess(ps_scr, len(lw_scr), lw_scr))
                            elbo_scr = _trimmed_elbo(lw_scr)
                            if (
                                not np.isfinite(elbo_scr)
                                or (
                                    (not np.isfinite(k_scr) or k_scr > 1.35)
                                    and ess_scr < 12.0
                                    and np.isfinite(base_chart_elbo)
                                    and elbo_scr < base_chart_elbo - 5.0
                                )
                                or (
                                    dim >= 64
                                    and (not np.isfinite(k_scr) or k_scr > 1.50)
                                    and ess_scr < 8.0
                                    and np.isfinite(k_init_val)
                                    and k_init_val <= 0.85
                                )
                            ):
                                pb_screen_rejected = True
                                xi_all = xi_scr
                                pb_lp_latent = lp_scr
                                pb_strict_lw = lp_scr - latent_mixture_logpdf(z_pb[:n_scr])
                            else:
                                xi_rest, lp_rest = _evaluate_latent_mt(
                                    kernel_lib,
                                    pb_eval_backend,
                                    pb_eval_is_stan,
                                    pb_best_plan,
                                    z_pb[n_scr:],
                                    threads,
                                    blowup_spec=pb_packed,
                                )
                                xi_all = np.vstack([xi_scr, xi_rest])
                                pb_lp_latent = np.concatenate([lp_scr, lp_rest])
                                pb_strict_lw = pb_lp_latent - latent_mixture_logpdf(z_pb)
                        else:
                            xi_all, pb_lp_latent = _evaluate_latent_mt(
                                kernel_lib,
                                pb_eval_backend,
                                pb_eval_is_stan,
                                pb_best_plan,
                                z_pb,
                                threads,
                                blowup_spec=pb_packed,
                            )
                            pb_strict_lw = pb_lp_latent - latent_mixture_logpdf(z_pb)

                    pb_lw_all = (
                        _sanitize_is_log_ratios(xi_all, pb_strict_lw)
                        if refine_mode == "never"
                        else pb_strict_lw
                    )
                    pb_sm_lw_all, pb_psis_info = psis_smooth_weights(pb_lw_all)
                    pb_psis_info = dict(pb_psis_info)
                    pb_psis_info["ess"] = float(_psis_total_ess(pb_psis_info, len(pb_lw_all), pb_lw_all))

                    xi_sir_pool = xi_all
                    pb_lw_sir_pool = pb_sm_lw_all
                    pb_raw_lw_sir_pool = pb_lw_all
                    pb_ais_info: dict = {"enabled": False, "rounds": 0}
                    k_pb0 = float(pb_psis_info.get("k_hat", float("inf")))
                    ef_pb0 = float(pb_psis_info.get("ess_fraction", 0.0))
                    ess_pb0 = float(pb_psis_info.get("ess", 0.0))
                    pb_skip_ais = (
                        pb_screen_rejected
                        or (bool(pb_psis_info.get("valid", False)) and k_pb0 <= 0.35 and ef_pb0 >= 0.40)
                        or (dim >= 128 and (not np.isfinite(k_pb0) or k_pb0 > 1.35) and ess_pb0 < 24.0)
                    )
                    if not pb_skip_ais and (
                        refine_mode == "never"
                        or (
                            refine_mode == "auto"
                            and float(pb_psis_info.get("k_hat", float("inf"))) > float(refine_k_threshold)
                        )
                    ):
                        (
                            xi_sir_pool,
                            pb_lw_sir_pool,
                            pb_raw_lw_sir_pool,
                            pb_psis_info,
                            pb_ais_info,
                        ) = _run_zero_grad_ais_polish(
                            kernel_lib,
                            pb_eval_backend,
                            pb_eval_is_stan,
                            pb_best_plan,
                            z_init=z_pb,
                            q_init=xi_all,
                            lp_init=pb_lp_latent,
                            lw_init=pb_lw_all,
                            psis_init=pb_psis_info,
                            chart_ids_init=pb_cids,
                            phys_lp_init=pb_phys_lp,
                            chart_log_q_init=pb_chart_lq,
                            threads=threads,
                            ais_seq=pb_ais_seq,
                            batch_draws=ais_batch,
                            max_rounds=ais_max_rounds,
                            blowup_spec=pb_packed,
                        )

                    k_pb = float(pb_psis_info.get("k_hat", float("inf")))
                    ess_frac_pb = float(pb_psis_info.get("ess_fraction", 0.0) or 0.0)
                    if not ais_info.get("enabled") and (
                        pb_screen_rejected or not np.isfinite(k_pb) or k_pb > 0.60 or ess_frac_pb < 0.05
                    ):
                        _maybe_run_base_ais()
                        k_val = float(psis_info.get("k_hat", float("inf")))
                        ess_frac_val = float(psis_info.get("ess_fraction", 0.0) or 0.0)
                    elbo_base = _trimmed_elbo(raw_lw_sir_pool)
                    elbo_pb = _trimmed_elbo(pb_raw_lw_sir_pool)
                    if pb_screen_rejected:
                        accept_pb = False
                        q_pb_prop = base_q_prop
                        q_pb_sir_pool = q_sir_pool
                        xi_prop = np.ascontiguousarray(xi_all, dtype=np.float64)
                    else:
                        xi_prop = np.ascontiguousarray(xi_all[:draws], dtype=np.float64)
                        q_pb_prop, _ = pb_tgt.forward_map(xi_prop)
                        q_pb_sir_pool, _ = pb_tgt.forward_map(xi_sir_pool)

                        base_moderate_tail = (
                            bool(psis_info.get("valid", False))
                            and np.isfinite(k_val)
                            and k_val <= 0.60
                            and ess_frac_val >= 0.02
                        )
                        pb_tail_nondegraded = (
                            not base_moderate_tail
                            or (k_pb <= k_val + 0.045 and ess_frac_pb >= 0.80 * ess_frac_val)
                        )
                        pb_k_acceptable = (
                            k_pb <= 0.75
                            or (
                                refine_mode == "never"
                                and (not np.isfinite(k_val) or k_val > 1.0)
                                and k_pb <= min(1.05, (k_val - 0.25) if np.isfinite(k_val) else 1.05)
                                and np.isfinite(elbo_base)
                                and elbo_pb > elbo_base + 2.0
                            )
                        )

                        accept_pb = (
                            bool(pb_psis_info.get("valid", False))
                            and np.isfinite(elbo_pb)
                            and np.isfinite(k_pb)
                            and pb_k_acceptable
                            and pb_tail_nondegraded
                            and (
                                not np.isfinite(elbo_base)
                                or elbo_pb > elbo_base + 0.25
                                or k_pb < k_val - 0.08
                            )
                            and bool(np.all(np.isfinite(q_pb_prop)))
                            and bool(np.all(np.isfinite(q_pb_sir_pool)))
                        )
                    blowup_diag = {
                        "enabled": True,
                        "accepted": bool(accept_pb),
                        "base_k_hat": k_val,
                        "pullback_k_hat": k_pb,
                        "base_elbo": elbo_base,
                        "pullback_elbo": elbo_pb,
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

                    if accept_pb:
                        z_prop = np.ascontiguousarray(z_pb[:draws], dtype=np.float64)
                        q_prop = np.ascontiguousarray(q_pb_prop, dtype=np.float64)
                        raw_lw = np.ascontiguousarray(pb_lw_all[:draws], dtype=np.float64)
                        if len(raw_lw) == len(pb_sm_lw_all):
                            prop_log_weights = pb_sm_lw_all
                        elif len(raw_lw) >= 25:
                            prop_log_weights, _ = psis_smooth_weights(raw_lw)
                        else:
                            fin_sub = np.isfinite(raw_lw)
                            if np.any(fin_sub):
                                sh_pb = np.where(fin_sub, raw_lw - float(np.max(raw_lw[fin_sub])), -np.inf)
                                prop_log_weights = sh_pb - float(logsumexp(sh_pb))
                            else:
                                prop_log_weights = np.full(len(raw_lw), -np.log(max(len(raw_lw), 1)), dtype=np.float64)

                        q_sir_pool = np.ascontiguousarray(q_pb_sir_pool, dtype=np.float64)
                        lw_sir_pool = pb_lw_sir_pool
                        raw_lw_sir_pool = pb_raw_lw_sir_pool
                        psis_info = pb_psis_info
                        ais_info = pb_ais_info
                        pb_sir_s64 = _seed64(pb_sir_seq)
                        pb_sir_rng = np.random.default_rng(pb_sir_s64)
                        xi_sir_draws = _systematic_sir(np.random.default_rng(pb_sir_s64), xi_sir_pool, pb_lw_sir_pool, draws)
                        if refine_mode == "never":
                            sir_draws = _draw_sir_for_vi(
                                pb_sir_rng,
                                pb_sir_s64,
                                q_sir_pool,
                                pb_lw_sir_pool,
                                pb_raw_lw_sir_pool,
                                pb_psis_info,
                                draws=draws,
                                dim=dim,
                                refine_mode=refine_mode,
                                plan=pb_best_plan,
                                atlas_weights=pb_atlas_weights,
                                pb_tgt=pb_tgt,
                            )
                        else:
                            q_sir_mapped, _ = pb_tgt.forward_map(xi_sir_draws)
                            sir_draws = np.ascontiguousarray(q_sir_mapped, dtype=np.float64)
                        k_val = k_pb
                        saved_blowup_plan = pb_best_plan.clone()
                        saved_blowup_target = pb_tgt
                        saved_blowup_atlas_weights = pb_atlas_weights
                        pb_refine_ctx = {
                            "adapter": pb_adapter,
                            "plan": saved_blowup_plan,
                            "mean0": pb_stein_arrays["mean"],
                            "marginal_scales": pb_stein_arrays["marginal_scales"],
                            "xi_sir_draws": xi_sir_draws,
                            "xi_prop": xi_prop,
                            "diag_frame": _refinement_needs_diagonal_frame(pb_best_plan.diagnostics, dim),
                            "pb_tgt": pb_tgt,
                        }
                except FloatingPointError:
                    pass
                finally:
                    if not is_stan:
                        backend.score_calls += pb_adapter.score_calls
                        backend.lp_calls += pb_adapter.lp_calls
                        backend.invalid_pilot += pb_adapter.invalid_pilot
                    for p_pb in pb_plans:
                        p_pb.close()

        if sir_draws is None:
            _maybe_run_base_ais()
            k_val = float(psis_info.get("k_hat", float("inf")))
            sir_s64 = _seed64(sir_seq)
            sir_rng = np.random.default_rng(sir_s64)
            sir_draws = _draw_sir_for_vi(
                sir_rng,
                sir_s64,
                q_sir_pool,
                lw_sir_pool,
                raw_lw_sir_pool,
                psis_info,
                draws=draws,
                dim=dim,
                refine_mode=refine_mode,
                plan=best_plan,
                atlas_weights=atlas_prior_weights,
                pb_tgt=None,
            )

        ebl_diag: dict | None = None
        ebl_accepted_kind: str | None = None
        sym_diag: dict | None = None

        if refine_mode in ("never", "auto") and transport == "auto" and 4 <= dim <= 1500:
            k_pre_ebl = float(psis_info.get("k_hat", float("inf")))
            ef_pre_ebl = float(psis_info.get("ess_fraction", 0.0) or 0.0)
            valid_pre_ebl = bool(psis_info.get("valid", False))
            pre_ebl_has_blowup = (not no_cpp_blowup) or bool(blowup_diag is not None and blowup_diag.get("accepted"))
            ebl_k_thresh = float(refine_k_threshold) if refine_mode == "auto" else 0.50
            if (
                not valid_pre_ebl
                or not np.isfinite(k_pre_ebl)
                or k_pre_ebl > ebl_k_thresh
                or (refine_mode == "never" and not pre_ebl_has_blowup and ef_pre_ebl < 0.15)
            ):
                from .blowup import _trimmed_elbo as _ebl_trimmed_elbo
                from .ebl import fit_ebl_vi

                unc_ebl = (
                    param_names
                    if param_names is not None
                    else (
                        backend.model.param_unc_names()
                        if is_stan
                        else getattr(target, "param_names", None)
                    )
                )
                con_ebl = (
                    backend.model.param_names(include_tp=False, include_gq=False)
                    if is_stan and param_names is None
                    else None
                )
                try:
                    ebl_res = fit_ebl_vi(
                        backend,
                        is_stan,
                        dim,
                        x0=x0_rows[0],
                        base_mean=stein_arrays["mean"],
                        draws=draws,
                        n_eval=n_eval,
                        threads=threads,
                        seed64=_seed64(ais_seq) ^ 0xEB1001,
                        unc_names=unc_ebl,
                        constrained_names=con_ebl,
                        kernel_lib=kernel_lib,
                        fit_nc_proposal_fn=_fit_latent_nc_proposal,
                    )
                except FloatingPointError:
                    ebl_res = None

                if ebl_res is not None:
                    ebl_dg = dict(ebl_res["diagnostics"])
                    ebl_mode = str(ebl_dg.get("mode", ""))
                    ebl_ps = ebl_res["psis"]
                    k_ebl = float(ebl_ps.get("k_hat", float("inf")))
                    ef_ebl = float(ebl_ps.get("ess_fraction", 0.0) or 0.0)
                    ess_ebl = float(ebl_ps.get("ess", 0.0) or 0.0)
                    elbo_cur = _ebl_trimmed_elbo(raw_lw_sir_pool)
                    elbo_ebl = float(ebl_res.get("joint_elbo", -float("inf")))
                    k_lap = float(ebl_dg.get("laplace_g_k_hat", float("inf")))
                    ef_lap = float(ebl_dg.get("laplace_g_ess_fraction", 0.0) or 0.0)

                    accept_ebl = False
                    if ebl_mode in ("joint_IS", "cond_dmis_joint_IS", "cond_stein_joint_IS", "block_diag_psis_sir"):
                        if bool(ebl_ps.get("valid", False)) and np.isfinite(k_ebl) and ess_ebl >= 120.0:
                            if (
                                (not valid_pre_ebl or not np.isfinite(k_pre_ebl) or k_pre_ebl > 0.70)
                                and (k_ebl < k_pre_ebl - 0.10 or (np.isfinite(elbo_ebl) and (not np.isfinite(elbo_cur) or elbo_ebl > elbo_cur + 0.5)))
                            ) or (
                                k_ebl < k_pre_ebl - 0.08
                                and (not np.isfinite(elbo_cur) or (np.isfinite(elbo_ebl) and elbo_ebl >= elbo_cur - 0.25))
                            ) or (
                                k_ebl <= 0.35
                                and ef_ebl > ef_pre_ebl + 0.10
                                and (not np.isfinite(elbo_cur) or (np.isfinite(elbo_ebl) and elbo_ebl >= elbo_cur - 0.10))
                            ):
                                accept_ebl = True
                    elif ebl_mode == "block_diag_stein_qmc":
                        if (
                            (not valid_pre_ebl or not np.isfinite(k_pre_ebl) or k_pre_ebl > 0.75)
                            and np.isfinite(elbo_ebl)
                            and (not np.isfinite(elbo_cur) or elbo_ebl > elbo_cur + 1.0)
                        ):
                            accept_ebl = True
                    elif ebl_mode in ("cond_stein_laplace_G", "laplace_G"):
                        if (
                            (not valid_pre_ebl or not np.isfinite(k_pre_ebl) or k_pre_ebl > 0.75)
                            and np.isfinite(k_lap)
                            and k_lap <= 0.55
                            and ef_lap >= 0.25
                            and (
                                not np.isfinite(elbo_cur)
                                or (np.isfinite(elbo_ebl) and elbo_ebl > elbo_cur + 0.25)
                                or (np.isfinite(k_ebl) and k_ebl < k_pre_ebl - 0.10)
                            )
                        ):
                            accept_ebl = True

                    # In refine="auto", if a multi-parent blow-up pullback context is active for NUTS
                    # refinement and EBL did not clear the refinement k_hat gate, keep the pullback space
                    # for NUTS rather than discarding it for physical-space draws that still need NUTS.
                    ebl_clears_refine = (
                        bool(ebl_ps.get("valid", False))
                        and np.isfinite(k_ebl)
                        and k_ebl <= float(refine_k_threshold)
                    )
                    if refine_mode == "auto" and pb_refine_ctx is not None and not ebl_clears_refine:
                        accept_ebl = False

                    ebl_dg["accepted"] = bool(accept_ebl)
                    ebl_dg["base_k_hat"] = k_pre_ebl
                    ebl_dg["base_elbo"] = elbo_cur
                    ebl_dg["ebl_elbo"] = elbo_ebl
                    ebl_diag = ebl_dg
                    if accept_ebl and bool(np.all(np.isfinite(ebl_res["draws"]))):
                        sir_draws = np.ascontiguousarray(ebl_res["draws"], dtype=np.float64)
                        q_prop = np.ascontiguousarray(ebl_res["proposal_draws"], dtype=np.float64)
                        prop_log_weights = np.ascontiguousarray(ebl_res["log_weights"], dtype=np.float64)
                        raw_lw = np.ascontiguousarray(ebl_res["raw_log_ratios"], dtype=np.float64)
                        q_sir_pool = q_prop
                        lw_sir_pool = prop_log_weights
                        raw_lw_sir_pool = raw_lw
                        psis_info = dict(ebl_ps)
                        k_val = k_ebl
                        ebl_accepted_kind = str(ebl_res["ebl_kind"])
                        pb_refine_ctx = None

        if refine_mode == "never" and transport == "auto":
            unc_sym = (
                param_names
                if param_names is not None
                else (
                    backend.model.param_unc_names()
                    if is_stan
                    else getattr(target, "param_names", None)
                )
            )
            con_sym = (
                backend.model.param_names(include_tp=False, include_gq=False)
                if is_stan and param_names is None
                else None
            )
            sir_draws, sym_diag = _apply_verified_symmetry(
                sir_draws,
                backend,
                is_stan,
                unc_names=unc_sym,
                con_names=con_sym,
                seed64=_seed64(sir_seq) ^ 0x5731,
            )

        need_refine = refine_mode == "always" or (
            refine_mode == "auto" and (not bool(psis_info.get("valid", False)) or not np.isfinite(k_val) or k_val > float(refine_k_threshold))
        )
        ens_draws_3d: np.ndarray | None = None
        ref_info: dict = {"enabled": False}
        final_draws = sir_draws
        if need_refine:
            if pb_refine_ctx is not None:
                pb_ref_ad = pb_refine_ctx["adapter"]
                pb_sc0, pb_lp0, pb_inv0 = pb_ref_ad.score_calls, pb_ref_ad.lp_calls, pb_ref_ad.invalid_pilot
                try:
                    xi_ref_2d, xi_ref_3d, ref_info = _stein_chart_nuts_refine(
                        kernel_lib,
                        pb_ref_ad,
                        False,
                        pb_refine_ctx["plan"],
                        mean0=pb_refine_ctx["mean0"],
                        marginal_scales=pb_refine_ctx["marginal_scales"],
                        sir_draws=pb_refine_ctx["xi_sir_draws"],
                        proposal_draws=pb_refine_ctx["xi_prop"],
                        log_weights=prop_log_weights,
                        draws=draws,
                        threads=threads,
                        seed64=_seed64(ref_seq),
                        diagonal_frame=pb_refine_ctx["diag_frame"],
                    )
                    if ref_info.get("enabled"):
                        pb_map_tgt = pb_refine_ctx["pb_tgt"]
                        q_ref_2d, _ = pb_map_tgt.forward_map(xi_ref_2d)
                        n_ch_r, n_st_r, d_r = xi_ref_3d.shape
                        q_ref_3d_flat, _ = pb_map_tgt.forward_map(xi_ref_3d.reshape(-1, d_r))
                        final_draws = np.ascontiguousarray(q_ref_2d, dtype=np.float64)
                        ens_draws_3d = np.ascontiguousarray(
                            q_ref_3d_flat.reshape(n_ch_r, n_st_r, d_r), dtype=np.float64
                        )
                        ref_info["health"] = trajectory_health(ref_info.get("nuts_chains", ()))
                        ref_info["pullback_space"] = True
                finally:
                    if not is_stan:
                        backend.score_calls += pb_ref_ad.score_calls - pb_sc0
                        backend.lp_calls += pb_ref_ad.lp_calls - pb_lp0
                        backend.invalid_pilot += pb_ref_ad.invalid_pilot - pb_inv0
            else:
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
                    diagonal_frame=_refinement_needs_diagonal_frame(best_plan.diagnostics, dim),
                )
                if ref_info.get("enabled"):
                    final_draws = ref_draws_2d
                    ens_draws_3d = ref_3d
                    ref_info["health"] = trajectory_health(ref_info.get("nuts_chains", ()))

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

        merged_parent_couplings = list(best_plan.diagnostics.get("parent_couplings", ()))
        if extra_parent_couplings:
            seen_parents = {int(pc["parent_index"]) for pc in merged_parent_couplings if "parent_index" in pc}
            for epc in extra_parent_couplings:
                if int(epc["parent_index"]) not in seen_parents:
                    merged_parent_couplings.append(epc)
                    seen_parents.add(int(epc["parent_index"]))

        eff_transport_kind = (
            ebl_accepted_kind
            if ebl_accepted_kind is not None
            else (
                "multiparent_blowup"
                if (blowup_diag is not None and blowup_diag.get("accepted"))
                else str(best_plan.diagnostics.get("selected_kind", "affine"))
            )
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
            parent_couplings=merged_parent_couplings,
            psis=psis_info,
            transport_kind=eff_transport_kind,
            prior_scales=prior_scales,
            groups=resolved_groups,
            mean=stein_arrays["mean"],
            proposal_draws=base_q_prop,
            constraint_specs=resolved_constraints,
            stan_source=stan_src,
        )

        elapsed = time.perf_counter() - t0
        diagnostics = dict(best_plan.diagnostics)
        diagnostics.update(
            threads=eff_threads,
            requested_threads=threads,
            draws=draws,
            psis_eval_draws=len(q_sir_pool),
            slow_vi_eval_cap=bool(slow_vi_eval and int(psis_draws) <= 0),
            density_check=density_check,
            psis=psis_info,
            primary_chart_psis=primary_chart_psis,
            primary_chart_elbo=base_chart_elbo,
            atlas_prior_weights=atlas_prior_weights,
            ais_polish=ais_info,
            ensemble_refinement=ref_info,
            constraint_specs=resolved_constraints,
            transport_score_residual_ms=stein_arrays["transport_score_residual_ms"],
            stein_gradient_calls=stein_grads,
            gradient_calls=int(backend.score_calls - grad0),
            log_density_calls=int(backend.lp_calls - lp0),
            invalid_evaluations=int(backend.invalid_pilot - inv0),
            wall_seconds=elapsed,
            compile_seconds=compile_elapsed,
        )
        if blowup_diag is not None:
            diagnostics["multiparent_blowup"] = blowup_diag
            if blowup_diag.get("accepted"):
                diagnostics["selected_kind"] = "multiparent_blowup"
        if ebl_diag is not None:
            diagnostics["ebl"] = ebl_diag
            if ebl_accepted_kind is not None:
                diagnostics["selected_kind"] = ebl_accepted_kind
        if sym_diag is not None:
            diagnostics["symmetry_orbit"] = sym_diag

        saved_plan = best_plan.clone()
        result = VariationalResult(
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
            _native_plan=saved_plan,
            _sir_pool_draws=q_sir_pool,
            _sir_pool_raw_log_ratios=raw_lw_sir_pool,
            _blowup_plan=saved_blowup_plan,
            _blowup_target=saved_blowup_target,
            _blowup_atlas_weights=saved_blowup_atlas_weights,
        )
        if warn_unreliable:
            _warn_if_unreliable(result)
        return result
    finally:
        for p in plans:
            p.close()


def fit_sr_vi(
    target,
    data: str | Path | Mapping | None = None,
    *,
    draws: int = 4000,
    threads: int | str = "auto",
    seed: int = 911,
    user_header: str | Path | None = None,
    **kwargs,
) -> VariationalResult:
    """Fit Singularity-Resolved WeftVI (SR-WeftVI) with strictly zero MCMC transitions (refine='never').

    Accepts a ``StanTarget``, a ``.stan`` file path, a compiled BridgeStan ``_model.so`` path,
    an inline Stan program string, a custom Python target, or a ``MiniBatchTarget``.
    """
    from .minibatch_vi import MiniBatchTarget

    if isinstance(target, MiniBatchTarget):
        kwargs = dict(kwargs)
        kwargs.setdefault("transport", "sr")
        kwargs.setdefault("optimizer", "slbfgs_adamw")
        kwargs.setdefault("weight_decay", 0.0)
        kwargs.setdefault("psis_mode", "control_variate")
    return fit_vi(
        target,
        data=data,
        user_header=user_header,
        draws=draws,
        threads=threads,
        refine="never",
        seed=seed,
        **kwargs,
    )


def diagnose(
    target_or_result,
    start: np.ndarray | Sequence[float] | None = None,
    *,
    data: str | Path | Mapping | None = None,
    user_header: str | Path | None = None,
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
        stan_target = res._stan_target
        auto_groups: Mapping[str, Sequence[int]] | None = None
        if groups is None and param_names is None and stan_target is not None:
            from .stan_io import resolve_unconstrained_names

            _, fam_groups = resolve_unconstrained_names(stan_target.model)
            if fam_groups:
                auto_groups = fam_groups
        resolved_con_names = (
            stan_target.model.param_names()
            if stan_target is not None and param_names is None
            else None
        )
        return build_posterior_insights(
            dimension=len(res.mean),
            param_names=param_names if param_names is not None else res.insights.parameter_names,
            constrained_param_names=resolved_con_names,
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
            groups=groups if groups is not None else auto_groups,
            mean=res.mean,
            proposal_draws=res.proposal_draws,
            constraint_specs=res.diagnostics.get("constraint_specs"),
            stan_source=getattr(stan_target, "stan_source", None) if stan_target is not None else None,
        )
    vi_res = fit_vi(
        target_or_result,
        start=start,
        data=data,
        user_header=user_header,
        draws=draws,
        rank=rank,
        threads=threads,
        transport=transport,
        refine=False,
        seed=seed,
        prior_scales=prior_scales,
        param_names=param_names,
        groups=groups,
        warn_unreliable=False,
    )
    return vi_res.insights
