"""Reparameterization Advisor and structural diagnostics from Stein-IV posteriors."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
import numpy as np

from .diagnostics import PSIS_K_HAT_RELIABLE


@dataclass(frozen=True)
class S2ZRidgeFinding:
    """Detected sum-to-zero (s2z) translation/collinearity ridge between an anchor and a group."""

    anchor_param: str
    anchor_index: int | None
    anchor_rho: float
    anchor_marginal_sd: float
    anchor_conditional_sd: float
    group_name: str
    stan_block: str
    group_size: int
    group_max_rho: float
    group_median_rho: float
    group_sum_correlation: float
    eigenvector_index: int | None
    multiplier: float
    anchor_loading: float
    mean_group_loading: float
    sum_coherence: float
    recommendation: str

    def to_dict(self) -> dict:
        return {
            "anchor_param": self.anchor_param,
            "anchor_index": self.anchor_index,
            "anchor_rho": self.anchor_rho,
            "anchor_marginal_sd": self.anchor_marginal_sd,
            "anchor_conditional_sd": self.anchor_conditional_sd,
            "group_name": self.group_name,
            "stan_block": self.stan_block,
            "group_size": self.group_size,
            "group_max_rho": self.group_max_rho,
            "group_median_rho": self.group_median_rho,
            "group_sum_correlation": self.group_sum_correlation,
            "eigenvector_index": self.eigenvector_index,
            "multiplier": self.multiplier,
            "anchor_loading": self.anchor_loading,
            "mean_group_loading": self.mean_group_loading,
            "sum_coherence": self.sum_coherence,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class CenteringAdvice:
    """Partial-centering weight lambda_g in [0, 1] for a hierarchical group."""

    group_name: str
    stan_block: str
    size: int
    lambda_weight: float
    classification: str
    median_conditional_sd: float
    prior_sd: float
    max_rho: float
    s2z_coupled: bool
    recommendation: str
    # Where prior_sd came from: "explicit" (prior_scales=...), "stan_source" (the block's sampling
    # statement), or "unit_default" (assumed standardized, prior sd 1).
    prior_sd_source: str = "unit_default"
    # Scale parameter the Stan program uses as the block's prior scale, if any.
    scale_parent: str | None = None
    # Median over the block of 1/cond_sd^2 - 1/prior_sd^2: the likelihood precision of one effect in
    # the block's own units, which is the variance-stabilizing partial-centering weight.
    likelihood_precision: float | None = None
    # False when the variational fit behind these numbers failed the PSIS k-hat check.
    reliable: bool = True
    # 1/cond_sd^2 - 1/prior_sd^2 for each element of the block, in declaration order.
    element_likelihood_precisions: tuple[float, ...] | None = None
    # Smallest and largest per-element centering weight 1 - cond_sd^2 / prior_sd^2.
    lambda_range: tuple[float, float] | None = None
    # True when the elements' likelihood precisions differ enough that one centering choice leaves
    # some element's conditional scale off by more than CENTERING_SPREAD_LIMIT ** 0.5 at the upper
    # end of the scale parameter's range. See _centering_spread.
    heterogeneous: bool = False

    def to_dict(self) -> dict:
        return {
            "group_name": self.group_name,
            "stan_block": self.stan_block,
            "size": self.size,
            "lambda_weight": self.lambda_weight,
            "classification": self.classification,
            "median_conditional_sd": self.median_conditional_sd,
            "prior_sd": self.prior_sd,
            "max_rho": self.max_rho,
            "s2z_coupled": self.s2z_coupled,
            "recommendation": self.recommendation,
            "prior_sd_source": self.prior_sd_source,
            "scale_parent": self.scale_parent,
            "likelihood_precision": self.likelihood_precision,
            "reliable": self.reliable,
            "element_likelihood_precisions": (
                None
                if self.element_likelihood_precisions is None
                else list(self.element_likelihood_precisions)
            ),
            "lambda_range": None if self.lambda_range is None else list(self.lambda_range),
            "heterogeneous": self.heterogeneous,
        }


@dataclass(frozen=True)
class FunnelCoupling:
    """Scale parent -> modulated fiber children detected via antithetic odd log-curvature."""

    parent_index: int
    parent_name: str
    num_children: int
    children_indices: tuple[int, ...]
    children_blocks: tuple[str, ...]
    mean_r2: float
    max_r2: float
    log_scale_slope: float
    slope_sign: str

    def to_dict(self) -> dict:
        return {
            "parent_index": self.parent_index,
            "parent_name": self.parent_name,
            "num_children": self.num_children,
            "children_indices": list(self.children_indices),
            "children_blocks": list(self.children_blocks),
            "mean_r2": self.mean_r2,
            "max_r2": self.max_r2,
            "log_scale_slope": self.log_scale_slope,
            "slope_sign": self.slope_sign,
        }


@dataclass(frozen=True)
class BlockDiagnostic:
    """Per-block variance inflation, partial-centering weight, and Fisher score residual."""

    block_name: str
    stan_block: str
    size: int
    indices: tuple[int, ...]
    max_rho: float
    median_rho: float
    score_residual_ms: float
    transport_residual_ms: float
    shape_class: str
    lambda_weight: float | None

    def to_dict(self) -> dict:
        return {
            "block_name": self.block_name,
            "stan_block": self.stan_block,
            "size": self.size,
            "max_rho": self.max_rho,
            "median_rho": self.median_rho,
            "score_residual_ms": self.score_residual_ms,
            "transport_residual_ms": self.transport_residual_ms,
            "shape_class": self.shape_class,
            "lambda_weight": self.lambda_weight,
        }


@dataclass(frozen=True)
class NonlinearLinkFinding:
    """Detected nonlinear link curvature, difference-rate collinearity, or boundary lever arm."""

    kind: str
    primary_param: str
    partner_param: str | None
    indices: tuple[int, ...]
    constraint_kind: str
    unconstrained_mean: float
    z_shift_sds: float
    score_residual_ms: float
    transport_residual_ms: float
    coupling_correlation: float | None
    implied_shift: float | None
    recommendation: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "primary_param": self.primary_param,
            "partner_param": self.partner_param,
            "indices": list(self.indices),
            "constraint_kind": self.constraint_kind,
            "unconstrained_mean": self.unconstrained_mean,
            "z_shift_sds": self.z_shift_sds,
            "score_residual_ms": self.score_residual_ms,
            "transport_residual_ms": self.transport_residual_ms,
            "coupling_correlation": self.coupling_correlation,
            "implied_shift": self.implied_shift,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class ReparameterizationTrick:
    """Actionable Stan reparameterization recipe matched from geometry and/or Stan source."""

    kind: str
    target_param: str
    partner_param: str | None
    stan_block: str
    severity: float
    auto_applicable: bool
    summary: str
    stan_snippet: str

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "target_param": self.target_param,
            "partner_param": self.partner_param,
            "stan_block": self.stan_block,
            "severity": self.severity,
            "auto_applicable": self.auto_applicable,
            "summary": self.summary,
            "stan_snippet": self.stan_snippet,
        }


@dataclass(frozen=True)
class PosteriorInsights:
    """Structured posterior geometry diagnostics and reparameterization advice."""

    dimension: int
    basis_rank: int
    transport_kind: str
    psis_k_hat: float
    psis_ess_fraction: float
    parameter_names: tuple[str, ...]
    marginal_scales: np.ndarray
    conditional_scales: np.ndarray
    ridge_ratios: np.ndarray
    score_residual_ms: np.ndarray
    s2z_ridges: tuple[S2ZRidgeFinding, ...]
    centering_weights: tuple[CenteringAdvice, ...]
    funnel_couplings: tuple[FunnelCoupling, ...]
    block_diagnostics: tuple[BlockDiagnostic, ...]
    nonlinear_couplings: tuple[NonlinearLinkFinding, ...] = ()
    reparameterizations: tuple[ReparameterizationTrick, ...] = ()

    def to_dict(self) -> dict:
        return {
            "dimension": self.dimension,
            "basis_rank": self.basis_rank,
            "transport_kind": self.transport_kind,
            "psis_k_hat": self.psis_k_hat if np.isfinite(self.psis_k_hat) else None,
            "psis_ess_fraction": self.psis_ess_fraction,
            "max_ridge_ratio": float(np.max(self.ridge_ratios)) if len(self.ridge_ratios) else 1.0,
            "s2z_ridges": [r.to_dict() for r in self.s2z_ridges],
            "centering_weights": [c.to_dict() for c in self.centering_weights],
            "funnel_couplings": [f.to_dict() for f in self.funnel_couplings],
            "nonlinear_couplings": [n.to_dict() for n in self.nonlinear_couplings],
            "reparameterizations": [t.to_dict() for t in self.reparameterizations],
            "block_diagnostics": [b.to_dict() for b in self.block_diagnostics],
        }

    def summary(self) -> str:
        k_str = f"{self.psis_k_hat:.3f}" if np.isfinite(self.psis_k_hat) else "inf"
        lines = [
            f"PosteriorInsights (d={self.dimension}, rank={self.basis_rank}, "
            f"transport={self.transport_kind}, PSIS k_hat={k_str}, ESS={100.0 * self.psis_ess_fraction:.1f}%)",
            "",
            "Parameter Blocks:",
            f"  {'Block':<20} {'Size':>5} {'Max rho':>9} {'Med rho':>9} {'Score res':>10} {'Shape':<16}",
        ]
        for b in self.block_diagnostics:
            lines.append(
                f"  {b.block_name:<20} {b.size:>5d} {b.max_rho:>9.2f} {b.median_rho:>9.2f} "
                f"{b.score_residual_ms:>10.4f} {b.shape_class:<16}"
            )

        lines.append("")
        if self.s2z_ridges:
            lines.append("Sum-to-Zero (s2z) Collinearity Ridges:")
            for r in self.s2z_ridges:
                lines.append(
                    f"  - {r.anchor_param} (rho={r.anchor_rho:.2f}) <-> {r.group_name}[{r.group_size}] "
                    f"(corr={r.group_sum_correlation:+.3f}, coherence={r.sum_coherence:.2f}, "
                    f"mult={r.multiplier:.2f}): {r.recommendation}"
                )
        else:
            lines.append("Sum-to-Zero (s2z) Collinearity Ridges: none detected (all anchor rho <= 4.0).")

        lines.append("")
        if self.centering_weights:
            lines.append("Partial-Centering Weights:")
            for c in self.centering_weights:
                if c.prior_sd_source == "stan_source":
                    origin = f"from {c.scale_parent}" if c.scale_parent else "from the Stan program"
                elif c.prior_sd_source == "explicit":
                    origin = "from prior_scales"
                else:
                    origin = "assumed"
                spread = (
                    f", elements {c.lambda_range[0]:.2f} to {c.lambda_range[1]:.2f}"
                    if c.heterogeneous and c.lambda_range is not None
                    else ""
                )
                lines.append(
                    f"  - {c.group_name}[{c.size}]: lambda={c.lambda_weight:.3f}{spread} "
                    f"(prior sd {c.prior_sd:.3g} {origin}, cond sd {c.median_conditional_sd:.3g}) -> "
                    f"{c.classification} ({c.recommendation})"
                )
            if any(not c.reliable for c in self.centering_weights):
                lines.append(
                    f"  Low confidence: PSIS k_hat={k_str} exceeds {PSIS_K_HAT_RELIABLE}, and these weights are "
                    "evaluated at the variational estimate of each scale."
                )
        else:
            lines.append("Partial-Centering Weights: no hierarchical blocks detected.")

        lines.append("")
        if self.funnel_couplings:
            lines.append("Funnel Scale-Parent Couplings:")
            for f in self.funnel_couplings:
                blks = ", ".join(f.children_blocks) if f.children_blocks else "fibers"
                lines.append(
                    f"  - {f.parent_name} (idx {f.parent_index}) -> {f.num_children} children ({blks}): "
                    f"mean R2={f.mean_r2:.2f}, max R2={f.max_r2:.2f}, "
                    f"log-scale slope={f.log_scale_slope:+.3f} ({f.slope_sign})"
                )
        else:
            lines.append("Funnel Scale-Parent Couplings: none detected.")

        lines.append("")
        if self.nonlinear_couplings:
            lines.append("Nonlinear Link & Boundary Couplings:")
            for n in self.nonlinear_couplings:
                partner_txt = f" <-> {n.partner_param}" if n.partner_param else ""
                lines.append(f"  - {n.primary_param}{partner_txt} ({n.kind}): {n.recommendation}")
        else:
            lines.append("Nonlinear Link & Boundary Couplings: none detected.")

        if self.reparameterizations:
            lines.append("")
            lines.append("Reparameterization Tricks:")
            for t in self.reparameterizations:
                partner_txt = f" <-> {t.partner_param}" if t.partner_param else ""
                auto_tag = " [auto]" if t.auto_applicable else ""
                lines.append(f"  - {t.target_param}{partner_txt} ({t.kind}{auto_tag}): {t.summary}")

        return "\n".join(lines)


def _split_stan_name(name: str) -> list[str]:
    clean = name.replace("[", ".").replace("]", "").replace(",", ".")
    return [p for p in clean.split(".") if p]


def _apply_b0(
    x: np.ndarray,
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
) -> np.ndarray:
    """Compute B0 @ x for x of shape (..., d) in O(d*r), where B0 = D [I + Q^T (m - 1) Q]."""
    if len(mults) == 0:
        return x * diag
    proj = x @ dirs.T
    return (x + (proj * (mults - 1.0)) @ dirs) * diag


def _apply_b0_transpose(
    x: np.ndarray,
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
) -> np.ndarray:
    """Compute B0^T @ x for x of shape (..., d) in O(d*r), where B0 = D [I + Q^T (m - 1) Q]."""
    dx = x * diag
    if len(mults) == 0:
        return dx
    proj = dx @ dirs.T
    return dx + (proj * (mults - 1.0)) @ dirs


def _apply_b0_inv(
    x: np.ndarray,
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
) -> np.ndarray:
    """Compute B0^{-1} @ x = [I + Q^T (1/m - 1) Q] (x / D) in O(d*r)."""
    u = x / diag
    if len(mults) == 0:
        return u
    proj = u @ dirs.T
    return u + (proj * (1.0 / mults - 1.0)) @ dirs


def _apply_b0_inv_transpose(
    x: np.ndarray,
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
) -> np.ndarray:
    """Compute B0^{-T} @ x = D^{-1} [I + Q^T (1/m - 1) Q] x in O(d*r)."""
    if len(mults) == 0:
        return x / diag
    proj = x @ dirs.T
    return (x + (proj * (1.0 / mults - 1.0)) @ dirs) / diag


def _partition_blocks(
    param_names: Sequence[str],
    d: int,
    explicit_groups: Mapping[str, Sequence[int]] | None,
    parent_indices: set[int],
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
    ridge_ratios: np.ndarray,
) -> list[tuple[str, str, list[int]]]:
    """Return ordered list of (block_name, stan_block, indices)."""
    if explicit_groups:
        covered: set[int] = set()
        blocks: list[tuple[str, str, list[int]]] = []
        for gname, idxs in explicit_groups.items():
            clean_idx = [int(i) for i in idxs if 0 <= int(i) < d and int(i) not in covered]
            if clean_idx:
                covered.update(clean_idx)
                blocks.append((str(gname), str(gname).split(".")[0], clean_idx))
        for j in range(d):
            if j not in covered:
                nm = param_names[j]
                blocks.append((nm, _split_stan_name(nm)[0], [j]))
        return blocks

    is_generic = all(re.fullmatch(r"x\[\d+\]", nm) is not None for nm in param_names)
    if not is_generic:
        top_groups: dict[str, list[tuple[int, list[str]]]] = {}
        for j, nm in enumerate(param_names):
            parts = _split_stan_name(nm)
            top = parts[0] if parts else f"x_{j}"
            top_groups.setdefault(top, []).append((j, parts))

        # Keep single-parameter Stan vector even if unnamed (e.g. `theta.1..25`): if a single vector
        # contains a detected funnel parent, split the parent out so parent != fiber block.
        if len(top_groups) == 1 and parent_indices:
            only_top, entries = next(iter(top_groups.items()))
            blocks = []
            fibs = []
            for j, _ in entries:
                if j in parent_indices:
                    blocks.append((param_names[j], only_top, [j]))
                else:
                    fibs.append(j)
            if fibs:
                blocks.append((only_top, only_top, fibs))
            return blocks

        blocks = []
        for top, entries in top_groups.items():
            # Split 2D random-effect matrices `z_1.row.col` into `z_1.row` when each row has >= 2 cols.
            if all(len(parts) >= 3 and parts[1].isdigit() for _, parts in entries):
                sub: dict[str, list[int]] = {}
                for j, parts in entries:
                    sub.setdefault(f"{top}.{parts[1]}", []).append(j)
                if all(len(v) >= 2 for v in sub.values()):
                    for sname, sidxs in sub.items():
                        blocks.append((sname, top, sidxs))
                    continue
            blocks.append((top, top, [j for j, _ in entries]))
        return blocks

    # Generic unnamed target `x[0]..x[d-1]`: separate scale parents and high-rho anchor scalars
    # from coherent multi-coordinate groups.
    anchors: set[int] = set(parent_indices)
    if len(mults) > 0 and d >= 4:
        top_k = int(np.argmax(np.abs(np.log(np.maximum(mults, 1e-12)))))
        if mults[top_k] > 1.8:
            w_phys = diag * (mults[top_k] * dirs[top_k])
            high_rho = [j for j in range(d) if j not in anchors and ridge_ratios[j] > 4.0]
            if high_rho:
                # Anchor is the coordinate with largest |w_phys| or distinct sign/scale if followed by >=3 peers.
                j_max = max(high_rho, key=lambda j: (ridge_ratios[j], abs(w_phys[j])))
                others = [j for j in range(d) if j != j_max and j not in anchors]
                if len(others) >= 2:
                    coh = abs(float(np.sum(w_phys[others]))) / max(
                        np.sqrt(len(others) * float(np.sum(w_phys[others] ** 2))), 1e-30
                    )
                    if coh > 0.55:
                        anchors.add(j_max)

    blocks = []
    remaining = []
    for j in range(d):
        if j in anchors:
            blocks.append((param_names[j], param_names[j], [j]))
        else:
            remaining.append(j)
    if len(remaining) >= 2:
        blocks.append(("group_1", "group_1", remaining))
    elif len(remaining) == 1:
        j = remaining[0]
        blocks.append((param_names[j], param_names[j], [j]))
    return blocks


def _is_scale_or_corr_block(stan_block: str) -> bool:
    low = stan_block.lower()
    if low in ("sigma", "tau", "nu", "shape", "phi"):
        return True
    if low.startswith(("sd_", "l_", "cor_", "chol_", "hs_", "sds_")):
        return True
    if low.endswith(("_sigma", "_sd", "_scale")):
        return True
    return False


def _is_random_effect_block(
    block_name: str,
    stan_block: str,
    size: int,
    has_explicit_re_prefix: bool,
    explicit_prior: bool,
) -> bool:
    if size < 2:
        return False
    if explicit_prior:
        return True
    if _is_scale_or_corr_block(stan_block):
        return False
    low = stan_block.lower()
    re_prefixes = ("z_", "r_", "re_", "u_", "eta", "theta", "alpha", "group", "rand", "effect")
    if low == "z" or low == "r" or low.startswith(re_prefixes):
        return True
    if has_explicit_re_prefix:
        return False
    return size >= 3


def _resolve_prior_sd(
    block_name: str,
    stan_block: str,
    indices: list[int],
    prior_scales: float | Mapping[str, float] | np.ndarray | None,
    d: int,
) -> tuple[np.ndarray, bool]:
    if prior_scales is None:
        return np.ones(len(indices), dtype=np.float64), False
    if isinstance(prior_scales, (int, float, np.floating)):
        val = float(prior_scales)
        if not (np.isfinite(val) and val > 0.0):
            raise ValueError("prior_scales must be positive and finite")
        return np.full(len(indices), val, dtype=np.float64), True
    if isinstance(prior_scales, Mapping):
        if block_name in prior_scales:
            val = float(prior_scales[block_name])
            return np.full(len(indices), val, dtype=np.float64), True
        if stan_block in prior_scales:
            val = float(prior_scales[stan_block])
            return np.full(len(indices), val, dtype=np.float64), True
        return np.ones(len(indices), dtype=np.float64), False
    arr = np.asarray(prior_scales, dtype=np.float64).ravel()
    if len(arr) != d or not np.all(np.isfinite(arr)) or not np.all(arr > 0.0):
        raise ValueError("Array prior_scales must have length target.dimension and positive entries")
    return arr[indices], True


@dataclass(frozen=True)
class _SourcePrior:
    """Prior scale of a parameter block read from its Stan sampling statement."""

    scale: float              # effective prior sd in unconstrained coordinates: E_q[scale^-2]^(-1/2)
    parent: str | None        # scale parameter name when the scale is a parameter
    distribution: str         # "normal", "lognormal" or "std_normal"
    upper_scale: float | None = None   # 95% point of the scale under the variational marginal


_NUMERIC_LITERAL_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_]\w*$")


def _prior_precision_of_scale(
    scale_index: int,
    mean_vec: np.ndarray,
    marg_sd: np.ndarray,
    constraint_specs: Sequence[Mapping],
) -> float | None:
    """E_q[tau^-2] for a scalar scale parameter tau under the Gaussian variational marginal.

    At a reverse-KL optimum a Gaussian fit's precision equals the expected negative Hessian, so the
    prior part of a centered block's conditional precision is E_q[1/tau^2], not 1/E_q[tau]^2. For
    ``real<lower=0>`` the unconstrained coordinate is u = log tau ~ N(m, s^2), which gives
    exp(-2m + 2s^2) in closed form. The variance term is capped at s = 1 so a diffuse fit cannot
    dominate it. Other constraints use the plug-in value at the variational mean.
    """
    spec = constraint_specs[scale_index]
    kind = spec.get("kind")
    m = float(mean_vec[scale_index])
    if kind == "exp_lower" and float(spec.get("lower") or 0.0) == 0.0:
        s = min(float(marg_sd[scale_index]), 1.0) if np.isfinite(marg_sd[scale_index]) else 0.0
        log_prec = -2.0 * m + 2.0 * s * s
        return float(np.exp(log_prec)) if abs(log_prec) < 700.0 else None
    if kind == "identity":
        tau = m
    elif kind == "exp_lower":
        tau = float(spec.get("lower") or 0.0) + float(np.exp(m)) if abs(m) < 700.0 else float("nan")
    elif kind == "logit_bounded" and spec.get("lower") is not None and spec.get("upper") is not None:
        lb, ub = float(spec["lower"]), float(spec["upper"])
        tau = lb + (ub - lb) / (1.0 + float(np.exp(-m))) if abs(m) < 700.0 else float("nan")
    else:
        return None
    if not np.isfinite(tau) or tau <= 0.0:
        return None
    return float(1.0 / (tau * tau))


# A centering choice that leaves an element's conditional precision off by this factor, and so its
# conditional scale off by the square root, does not fit that element.
CENTERING_SPREAD_LIMIT = 4.0


def _scale_upper_quantile(
    scale_index: int,
    mean_vec: np.ndarray,
    marg_sd: np.ndarray,
    constraint_specs: Sequence[Mapping],
) -> float | None:
    """95% point of a scalar scale parameter tau under the Gaussian variational marginal.

    The unconstrained coordinate is u ~ N(m, s^2), so the point is the constraining transform of
    m + 1.645 s. The standard deviation is capped at 2 so a diffuse fit cannot send it to infinity.
    """
    spec = constraint_specs[scale_index]
    kind = spec.get("kind")
    s = float(marg_sd[scale_index]) if np.isfinite(marg_sd[scale_index]) else 0.0
    u = float(mean_vec[scale_index]) + 1.645 * min(max(s, 0.0), 2.0)
    if not np.isfinite(u) or abs(u) >= 700.0:
        return None
    if kind == "identity":
        tau = u
    elif kind == "exp_lower":
        tau = float(spec.get("lower") or 0.0) + float(np.exp(u))
    elif kind == "logit_bounded" and spec.get("lower") is not None and spec.get("upper") is not None:
        lb, ub = float(spec["lower"]), float(spec["upper"])
        tau = lb + (ub - lb) / (1.0 + float(np.exp(-u)))
    else:
        return None
    return float(tau) if np.isfinite(tau) and tau > 0.0 else None


def _centering_spread(
    element_precisions: np.ndarray, block_precision: float, upper_scale: float
) -> tuple[float, float]:
    """Smallest and largest (1 + w_i t^2) / (1 + w t^2) over a block, at t = upper_scale.

    Write an effect as x_i = m + s(tau) z_i with s(tau) = tau / sqrt(1 + w tau^2), prior
    x_i ~ normal(m, tau) and likelihood precision w_i. The conditional precision of x_i is
    w_i + 1 / tau^2, so that of z_i is s(tau)^2 (w_i + 1 / tau^2) = (1 + w_i tau^2) / (1 + w tau^2).
    It tends to 1 as tau -> 0 whatever w is and to w_i / w as tau grows, so a block weight w that
    does not match w_i shows as a funnel in z_i at the upper end of tau, which is where this
    evaluates it.
    """
    t_sq = float(upper_scale) ** 2
    ratios = (1.0 + np.asarray(element_precisions, dtype=np.float64) * t_sq) / (
        1.0 + float(block_precision) * t_sq
    )
    return float(np.min(ratios)), float(np.max(ratios))


def _source_prior_scales(
    stan_source: str | None,
    names: Sequence[str],
    mean_vec: np.ndarray | None,
    marg_sd: np.ndarray,
    constraint_specs: Sequence[Mapping] | None,
) -> dict[str, _SourcePrior]:
    """Prior scale of every parameter block that the Stan program gives a normal-family prior.

    Handles ``x ~ std_normal()``, ``x ~ normal(m, s)`` and ``x ~ lognormal(m, s)`` (and their
    ``_lpdf`` forms) where ``s`` is a numeric literal or a scalar parameter. A normal prior applies
    to unconstrained blocks and a lognormal prior to ``<lower=0>`` blocks, so that ``s`` is the prior
    standard deviation of the block's unconstrained coordinates, which is what cond_sd measures.
    """
    if not stan_source:
        return {}
    from .reparam import _ParamDecl, _iter_dist_calls, _parse_param_decls
    from .stan_io import split_stan_blocks, strip_stan_comments

    try:
        blocks_src = split_stan_blocks(stan_source)
    except Exception:
        return {}
    if "parameters" not in blocks_src or "model" not in blocks_src:
        return {}
    decls = {
        item.name: item
        for item in _parse_param_decls(blocks_src["parameters"][2])
        if isinstance(item, _ParamDecl)
    }
    model_clean = strip_stan_comments(blocks_src["model"][2])
    index_of = {nm: j for j, nm in enumerate(names)}
    have_specs = (
        constraint_specs is not None and mean_vec is not None and len(constraint_specs) == len(names)
    )

    def _block_kinds(block: str) -> set[str]:
        if not have_specs:
            return set()
        return {
            str(constraint_specs[j].get("kind"))
            for j, nm in enumerate(names)
            if _split_stan_name(nm)[:1] == [block]
        }

    def _scale(expr: str) -> tuple[float | None, str | None, float | None]:
        text = expr.strip()
        if _NUMERIC_LITERAL_RE.match(text):
            val = float(text)
            return (val, None, None) if np.isfinite(val) and val > 0.0 else (None, None, None)
        if not (_IDENTIFIER_RE.match(text) and text in decls and text in index_of and have_specs):
            return None, None, None
        decl = decls[text]
        if decl.type_kw != "real" or decl.array_size or decl.size_expr:
            return None, None, None
        prec = _prior_precision_of_scale(index_of[text], mean_vec, marg_sd, constraint_specs)
        if prec is None or not np.isfinite(prec) or prec <= 0.0:
            return None, None, None
        upper = _scale_upper_quantile(index_of[text], mean_vec, marg_sd, constraint_specs)
        return float(prec ** -0.5), text, upper

    out: dict[str, _SourcePrior] = {}
    for lhs, _, _ in _iter_dist_calls(model_clean, "std_normal"):
        if lhs in decls and lhs not in out and _block_kinds(lhs) <= {"identity"}:
            out[lhs] = _SourcePrior(scale=1.0, parent=None, distribution="std_normal")
    for dist, allowed in (("normal", {"identity"}), ("lognormal", {"exp_lower"})):
        for lhs, args, _ in _iter_dist_calls(model_clean, dist):
            if lhs not in decls or lhs in out or len(args) != 2:
                continue
            kinds = _block_kinds(lhs)
            if not kinds or not kinds <= allowed:
                continue
            val, parent, upper = _scale(args[1])
            if val is not None:
                out[lhs] = _SourcePrior(scale=val, parent=parent, distribution=dist, upper_scale=upper)
    return out


def _format_stan_param(name: str) -> str:
    parts = name.split(".")
    if len(parts) > 1 and all(p.isdigit() for p in parts[1:]):
        return f"{parts[0]}[{','.join(parts[1:])}]"
    return name


def probe_stan_constraints(stan_model) -> list[dict]:
    """Classify each unconstrained coordinate's Stan constraint in 4 parameter-only evaluations."""
    d = int(stan_model.param_unc_num())
    unc_names = list(stan_model.param_unc_names())
    con_names = list(stan_model.param_names(include_tp=False, include_gq=False))
    specs: list[dict] = [{"kind": "unknown", "lower": None, "upper": None} for _ in range(d)]
    if d == 0 or len(unc_names) != d:
        return specs

    try:
        c0 = np.asarray(
            stan_model.param_constrain(np.zeros(d, dtype=np.float64), include_tp=False, include_gq=False),
            dtype=np.float64,
        )
        cp1 = np.asarray(
            stan_model.param_constrain(np.ones(d, dtype=np.float64), include_tp=False, include_gq=False),
            dtype=np.float64,
        )
        cm1 = np.asarray(
            stan_model.param_constrain(-np.ones(d, dtype=np.float64), include_tp=False, include_gq=False),
            dtype=np.float64,
        )
        cp2 = np.asarray(
            stan_model.param_constrain(np.full(d, 2.0, dtype=np.float64), include_tp=False, include_gq=False),
            dtype=np.float64,
        )
    except Exception:
        return specs

    unc_top_counts: dict[str, int] = {}
    for nm in unc_names:
        pts = _split_stan_name(nm)
        if pts:
            unc_top_counts[pts[0]] = unc_top_counts.get(pts[0], 0) + 1

    con_top_counts: dict[str, int] = {}
    con_name_to_idx: dict[str, int] = {}
    for k, nm in enumerate(con_names):
        con_name_to_idx[nm] = k
        pts = _split_stan_name(nm)
        if pts:
            con_top_counts[pts[0]] = con_top_counts.get(pts[0], 0) + 1

    alpha1 = 1.0 / (1.0 + np.exp(-1.0)) - 0.5
    alpha2 = 1.0 / (1.0 + np.exp(-2.0)) - 0.5
    logit_ratio = alpha2 / alpha1

    for j, unm in enumerate(unc_names):
        pts = _split_stan_name(unm)
        top = pts[0] if pts else ""
        if unc_top_counts.get(top, -1) != con_top_counts.get(top, -2) or unm not in con_name_to_idx:
            specs[j] = {"kind": "structured", "lower": None, "upper": None}
            continue
        k = con_name_to_idx[unm]
        y0, yp1, ym1, yp2 = float(c0[k]), float(cp1[k]), float(cm1[k]), float(cp2[k])
        if not np.all(np.isfinite([y0, yp1, ym1, yp2])):
            continue
        dp1 = yp1 - y0
        dm1 = y0 - ym1
        dp2 = yp2 - y0
        if abs(dp1 - 1.0) <= 1e-5 and abs(dm1 - 1.0) <= 1e-5 and abs(dp2 - 2.0) <= 1e-5:
            specs[j] = {"kind": "identity", "lower": None, "upper": None}
        elif dp1 > 0.0 and abs(dp1 - dm1) <= 1e-5 * max(1.0, dp1) and abs(dp2 - 2.0 * dp1) <= 1e-4 * max(1.0, dp1):
            specs[j] = {"kind": "affine", "lower": None, "upper": None}
        elif dp1 > 0.0 and dm1 > 0.0 and abs(dp1 / dm1 - np.e) <= 1e-3:
            lb = float(y0 - dm1 / (1.0 - np.exp(-1.0)))
            if abs(lb) < 1e-9:
                lb = 0.0
            specs[j] = {"kind": "exp_lower", "lower": lb, "upper": None}
        elif dp1 < 0.0 and dm1 < 0.0 and abs((-dp1) / (-dm1) - np.e) <= 1e-3:
            ub = float(y0 + (-dm1) / (1.0 - np.exp(-1.0)))
            if abs(ub) < 1e-9:
                ub = 0.0
            specs[j] = {"kind": "exp_upper", "lower": None, "upper": ub}
        elif dp1 > 0.0 and abs(dp1 - dm1) <= 1e-4 * max(1.0, dp1) and abs(dp2 / dp1 - logit_ratio) <= 1e-3:
            span = float(dp1 / alpha1)
            lb = float(y0 - 0.5 * span)
            ub = float(y0 + 0.5 * span)
            if abs(lb) < 1e-9:
                lb = 0.0
            if abs(ub - 1.0) < 1e-9:
                ub = 1.0
            specs[j] = {"kind": "logit_bounded", "lower": lb, "upper": ub}

    return specs


def _is_initial_state_block(stan_block: str) -> bool:
    low = stan_block.lower()
    if low in ("init", "y_init", "z_init", "x_init", "u_init", "state0", "y0", "z0", "x0"):
        return True
    if low.endswith(("_init", "_0")):
        return True
    return False


def _detect_nonlinear_couplings(
    *,
    names: Sequence[str],
    raw_blocks: list[tuple[str, str, list[int]]],
    mean_vec: np.ndarray,
    diag: np.ndarray,
    dirs: np.ndarray,
    mults: np.ndarray,
    marg_sd: np.ndarray,
    cond_sd: np.ndarray,
    gauss_res: np.ndarray,
    trans_res: np.ndarray,
    psis_k_hat: float,
    parent_set: set[int],
    constraint_specs: Sequence[Mapping] | None,
    proposal_draws: np.ndarray | None,
) -> tuple[NonlinearLinkFinding, ...]:
    d = len(names)
    if d == 0:
        return ()

    specs = (
        list(constraint_specs)
        if constraint_specs is not None and len(constraint_specs) == d
        else [{"kind": "unknown", "lower": None, "upper": None} for _ in range(d)]
    )

    if proposal_draws is not None and proposal_draws.ndim == 2 and proposal_draws.shape[1] == d and len(proposal_draws) >= 32:
        q_draws = np.asarray(proposal_draws, dtype=np.float64)
    else:
        rng = np.random.default_rng(20260312)
        z_syn = rng.normal(size=(512, d))
        q_draws = mean_vec[None, :] + _apply_b0(z_syn, diag, dirs, mults)

    # Identify boundary-pinned logit coordinates upfront so rate pairs coupled to an initial
    # compartment fraction are recognized even when post-peak decay flips rate partial correlation.
    pinned_logit_indices: list[int] = []
    for _, sblock, bidxs in raw_blocks:
        if _is_scale_or_corr_block(sblock) or len(bidxs) != 1:
            continue
        j = bidxs[0]
        if j in parent_set:
            continue
        ckind = str(specs[j].get("kind", "unknown"))
        mj = float(mean_vec[j])
        z_sds = float(abs(mj) / max(marg_sd[j], 1e-12))
        ridge_j = float(marg_sd[j] / max(cond_sd[j], 1e-12))
        if ckind == "logit_bounded" and abs(mj) >= 3.5 and z_sds >= 6.0 and (
            float(gauss_res[j]) >= 10.0 or psis_k_hat >= 0.5 or ridge_j >= 2.5
        ):
            pinned_logit_indices.append(j)

    findings: list[NonlinearLinkFinding] = []
    rate_vec_for_lever: np.ndarray | None = None
    rate_partner_label: str | None = None
    handled_exp: set[int] = set()

    # 1. Detect positive-rate (<lower=0>) difference ridges and double-exponential log links.
    pair_candidates: list[tuple[str, int, int]] = []
    singleton_exp: list[tuple[str, int]] = []
    for bname, sblock, bidxs in raw_blocks:
        if _is_scale_or_corr_block(sblock) or _is_initial_state_block(sblock):
            continue
        if len(bidxs) == 2 and all(
            specs[j].get("kind") == "exp_lower" and abs(float(specs[j].get("lower") or 0.0)) <= 1e-6
            for j in bidxs
        ):
            pair_candidates.append((bname, bidxs[0], bidxs[1]))
            continue
        exp_zero = [
            j
            for j in bidxs
            if j not in parent_set
            and specs[j].get("kind") == "exp_lower"
            and abs(float(specs[j].get("lower") or 0.0)) <= 1e-6
        ]
        if len(exp_zero) == 1 and len(bidxs) == 1:
            singleton_exp.append((bname, exp_zero[0]))

    if not pair_candidates and len(singleton_exp) == 2 and d <= 16:
        pair_candidates.append(
            (f"{singleton_exp[0][0]},{singleton_exp[1][0]}", singleton_exp[0][1], singleton_exp[1][1])
        )

    for grp_label, ja, jb in pair_candidates:
        max_g = max(float(gauss_res[ja]), float(gauss_res[jb]))
        max_t = max(float(trans_res[ja]), float(trans_res[jb]))
        max_ridge = max(
            float(marg_sd[ja] / max(cond_sd[ja], 1e-12)),
            float(marg_sd[jb] / max(cond_sd[jb], 1e-12)),
        )
        if max_ridge < 2.5 and (max_g < 1.0 or (psis_k_hat < 0.5 and max_t < 0.5)):
            continue
        theta_a = np.exp(np.clip(q_draws[:, ja], -40.0, 40.0))
        theta_b = np.exp(np.clip(q_draws[:, jb], -40.0, 40.0))
        if float(np.median(theta_a)) >= float(np.median(theta_b)):
            j_grow, j_dec = ja, jb
            th_grow, th_dec = theta_a, theta_b
        else:
            j_grow, j_dec = jb, ja
            th_grow, th_dec = theta_b, theta_a
        r_draws = th_grow - th_dec
        r_med = float(np.median(r_draws))
        if r_med <= 0.0:
            continue

        # Require either direct difference-ridge partial correlation (pcorr >= 0.15)
        # or strong lever-arm coupling (|corr| >= 0.50) to a boundary-pinned logit state.
        ea = np.zeros(d, dtype=np.float64)
        ea[j_grow] = 1.0
        ua = _apply_b0_inv(ea, diag, dirs, mults)
        pa = _apply_b0_inv_transpose(ua, diag, dirs, mults)
        pcorr_ab = float(-pa[j_dec] * cond_sd[j_grow] * cond_sd[j_dec])
        has_lever_partner = False
        if np.std(r_draws) > 1e-12:
            for jl in pinned_logit_indices:
                u_sm = -q_draws[:, jl] if mean_vec[jl] > 0.0 else q_draws[:, jl]
                if np.std(u_sm) > 1e-12 and float(np.corrcoef(u_sm, r_draws)[0, 1]) <= -0.50:
                    has_lever_partner = True
                    break
        if pcorr_ab < 0.15 and not has_lever_partner:
            continue

        handled_exp.update((ja, jb))
        p_grow = _format_stan_param(names[j_grow])
        p_dec = _format_stan_param(names[j_dec])
        if rate_vec_for_lever is None:
            rate_vec_for_lever = r_draws
            rate_partner_label = grp_label if "," not in grp_label else f"({p_grow} - {p_dec})"
        corr_con = float(np.corrcoef(th_grow, th_dec)[0, 1]) if np.std(th_grow) > 0 and np.std(th_dec) > 0 else 0.0
        rec = (
            f"Parameterize net growth r = {p_grow} - {p_dec} = log1p_exp(u_r) and "
            f"{p_dec} = log1p_exp(u_gamma) so {p_grow} = {p_dec} + r decouples net growth "
            f"from recovery/decay and avoids the double exponential exp(t * exp(z)) "
            f"(net rate ~ {r_med:.2f}; add target += log_inv_logit(u_r) + log_inv_logit(u_gamma))."
        )
        findings.append(
            NonlinearLinkFinding(
                kind="difference_rate_softplus",
                primary_param=p_grow,
                partner_param=p_dec,
                indices=(j_grow, j_dec),
                constraint_kind="exp_lower",
                unconstrained_mean=float(mean_vec[j_grow]),
                z_shift_sds=float(abs(mean_vec[j_grow]) / max(marg_sd[j_grow], 1e-12)),
                score_residual_ms=float(0.5 * (gauss_res[ja] + gauss_res[jb])),
                transport_residual_ms=float(0.5 * (trans_res[ja] + trans_res[jb])),
                coupling_correlation=corr_con,
                implied_shift=r_med,
                recommendation=rec,
            )
        )

    for _, j in singleton_exp:
        if j in handled_exp:
            continue
        if float(gauss_res[j]) < 50.0 or (psis_k_hat < 0.5 and float(trans_res[j]) < 1.0):
            continue
        pj = _format_stan_param(names[j])
        th_j = np.exp(np.clip(q_draws[:, j], -40.0, 40.0))
        if rate_vec_for_lever is None:
            rate_vec_for_lever = th_j
            rate_partner_label = pj
        rec = (
            f"Replace log-link <lower=0> on {pj} with softplus {pj} = log1p_exp(u) "
            f"(add target += log_inv_logit(u)) to avoid double-exponential curvature exp(t * exp(z))."
        )
        findings.append(
            NonlinearLinkFinding(
                kind="super_exponential_softplus",
                primary_param=pj,
                partner_param=None,
                indices=(j,),
                constraint_kind="exp_lower",
                unconstrained_mean=float(mean_vec[j]),
                z_shift_sds=float(abs(mean_vec[j]) / max(marg_sd[j], 1e-12)),
                score_residual_ms=float(gauss_res[j]),
                transport_residual_ms=float(trans_res[j]),
                coupling_correlation=None,
                implied_shift=None,
                recommendation=rec,
            )
        )

    # 2. Detect boundary-pinned logit parameters and initial-state time-lever couplings.
    for bname, sblock, bidxs in raw_blocks:
        if _is_scale_or_corr_block(sblock) or len(bidxs) != 1:
            continue
        j = bidxs[0]
        if j in parent_set:
            continue
        ckind = str(specs[j].get("kind", "unknown"))
        mj = float(mean_vec[j])
        z_sds = float(abs(mj) / max(marg_sd[j], 1e-12))

        is_logit = ckind == "logit_bounded"
        is_generic_extreme = (
            ckind == "unknown"
            and abs(mj) >= 4.5
            and z_sds >= 10.0
            and float(gauss_res[j]) >= 25.0
            and psis_k_hat >= 0.5
        )
        if not (is_logit or is_generic_extreme):
            continue
        ridge_j = float(marg_sd[j] / max(cond_sd[j], 1e-12))
        if abs(mj) < 3.5 or z_sds < 6.0 or (float(gauss_res[j]) < 10.0 and psis_k_hat < 0.5 and ridge_j < 2.5):
            continue

        pj = _format_stan_param(names[j])
        lb = float(specs[j].get("lower") if specs[j].get("lower") is not None else 0.0)
        ub = float(specs[j].get("upper") if specs[j].get("upper") is not None else 1.0)
        unit_bounds = abs(lb) <= 1e-9 and abs(ub - 1.0) <= 1e-9
        upper_pinned = mj > 0.0
        u_small = -q_draws[:, j] if upper_pinned else q_draws[:, j]
        small_frac = float(1.0 / (1.0 + np.exp(abs(mj))))

        corr_lever: float | None = None
        dt_hat: float | None = None
        if rate_vec_for_lever is not None and np.std(rate_vec_for_lever) > 1e-12 and np.std(u_small) > 1e-12:
            corr_u_r = float(np.corrcoef(u_small, rate_vec_for_lever)[0, 1])
            corr_raw = float(np.corrcoef(q_draws[:, j], rate_vec_for_lever)[0, 1])
            cand_dt = float(-np.cov(u_small, rate_vec_for_lever)[0, 1] / np.var(rate_vec_for_lever))
            if corr_u_r <= -0.50 and cand_dt > 0.05:
                corr_lever = corr_raw
                dt_hat = cand_dt

        if corr_lever is not None and dt_hat is not None:
            if unit_bounds and upper_pinned:
                rec = (
                    f"{pj} is pinned near upper bound 1 (z={mj:+.2f}, {z_sds:.1f} SDs from z=0; "
                    f"1 - {pj} ~ {small_frac:.2e}) and coupled to net growth r (corr={corr_lever:+.3f}, "
                    f"implied t_ref - t0 = {dt_hat:.2f}). Anchor complement log-odds at the count-weighted "
                    f"rising-phase time t_ref in transformed data and pull back to t0 via "
                    f"u_I0 = logit(i_ref) + z_I_ref - r * (t_ref - t0), {pj} = 1 - inv_logit(u_I0) "
                    f"(add target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0))."
                )
            elif unit_bounds and not upper_pinned:
                rec = (
                    f"{pj} is pinned near lower bound 0 (z={mj:+.2f}, {z_sds:.1f} SDs from z=0; "
                    f"{pj} ~ {small_frac:.2e}) and coupled to net growth r (corr={corr_lever:+.3f}, "
                    f"implied t_ref - t0 = {dt_hat:.2f}). Anchor log-odds at the count-weighted "
                    f"rising-phase time t_ref in transformed data and pull back to t0 via "
                    f"u_I0 = logit(i_ref) + z_I_ref - r * (t_ref - t0), {pj} = inv_logit(u_I0) "
                    f"(add target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0))."
                )
            else:
                bnd_val = ub if upper_pinned else lb
                rec = (
                    f"{pj} is pinned near bound {bnd_val:g} (z={mj:+.2f}, {z_sds:.1f} SDs from z=0) "
                    f"and coupled to net growth r (corr={corr_lever:+.3f}, implied t_ref - t0 = {dt_hat:.2f}). "
                    f"Anchor boundary log-odds at rising-phase time t_ref in transformed data and pull back "
                    f"via u_0 = logit_ref + z_ref - r * (t_ref - t0) with exact logistic Jacobian."
                )
            findings.append(
                NonlinearLinkFinding(
                    kind="boundary_lever_arm",
                    primary_param=pj,
                    partner_param=rate_partner_label,
                    indices=(j,),
                    constraint_kind="logit_bounded" if is_logit else "unknown",
                    unconstrained_mean=mj,
                    z_shift_sds=z_sds,
                    score_residual_ms=float(gauss_res[j]),
                    transport_residual_ms=float(trans_res[j]),
                    coupling_correlation=corr_lever,
                    implied_shift=dt_hat,
                    recommendation=rec,
                )
            )
        else:
            bnd_val = ub if upper_pinned else lb
            if unit_bounds and upper_pinned:
                rec = (
                    f"{pj} is pinned near upper bound 1 (z={mj:+.2f}, {z_sds:.1f} SDs from z=0; "
                    f"1 - {pj} ~ {small_frac:.2e}). Replace bounded {pj} with an unconstrained log-odds "
                    f"offset u_I0 = logit(i_ref) + z_I0, {pj} = 1 - inv_logit(u_I0) "
                    f"(add target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0))."
                )
            else:
                rec = (
                    f"{pj} is pinned near bound {bnd_val:g} (z={mj:+.2f}, {z_sds:.1f} SDs from z=0). "
                    f"Shift unconstrained log-odds origin to a reference fraction in transformed data "
                    f"with exact logistic Jacobian."
                )
            findings.append(
                NonlinearLinkFinding(
                    kind="boundary_logit_offset",
                    primary_param=pj,
                    partner_param=None,
                    indices=(j,),
                    constraint_kind="logit_bounded" if is_logit else "unknown",
                    unconstrained_mean=mj,
                    z_shift_sds=z_sds,
                    score_residual_ms=float(gauss_res[j]),
                    transport_residual_ms=float(trans_res[j]),
                    coupling_correlation=None,
                    implied_shift=None,
                    recommendation=rec,
                )
            )

    return tuple(findings)


def _detect_reparameterization_tricks(
    *,
    names: Sequence[str],
    raw_blocks: list[tuple[str, str, list[int]]],
    block_diags: Sequence[BlockDiagnostic],
    s2z_findings: Sequence[S2ZRidgeFinding],
    centering_list: Sequence[CenteringAdvice],
    funnel_list: Sequence[FunnelCoupling],
    nonlinear_findings: Sequence[NonlinearLinkFinding],
    ridge_ratios: np.ndarray,
    gauss_res: np.ndarray,
    psis_k_hat: float,
    constraint_specs: Sequence[Mapping] | None,
    proposal_draws: np.ndarray | None,
    stan_source: str | None,
) -> tuple[ReparameterizationTrick, ...]:
    """Detect actionable Stan reparameterizations combining posterior geometry and Stan source idioms."""
    from .stan_io import split_stan_blocks, strip_stan_comments

    d = len(names)
    tricks: list[ReparameterizationTrick] = []
    seen_kinds_targets: set[tuple[str, str]] = set()

    def _add(trick: ReparameterizationTrick) -> None:
        key = (trick.kind, trick.target_param)
        if key not in seen_kinds_targets:
            seen_kinds_targets.add(key)
            tricks.append(trick)

    diag_by_block = {b.block_name: b for b in block_diags}
    diag_by_sblock: dict[str, list[BlockDiagnostic]] = {}
    for b in block_diags:
        diag_by_sblock.setdefault(b.stan_block, []).append(b)

    blocks_src = split_stan_blocks(stan_source) if stan_source else {}
    params_src = strip_stan_comments(blocks_src["parameters"][2]) if "parameters" in blocks_src else ""
    tp_src = strip_stan_comments(blocks_src["transformed parameters"][2]) if "transformed parameters" in blocks_src else ""
    model_src = strip_stan_comments(blocks_src["model"][2]) if "model" in blocks_src else ""
    func_src = strip_stan_comments(blocks_src["functions"][2]) if "functions" in blocks_src else ""

    declared_params = set(re.findall(r"\b(\w+)\s*;", params_src))

    # 1. Uncentered exponential priors and hyperpriors (Stan Discourse #21224):
    #    sigma ~ exponential(rate) or exponential_lpdf(sigma | rate) on <lower=0> parameter.
    for m in re.finditer(
        r"\b(\w+)\s*~\s*exponential\s*\(\s*([^)]+)\)|exponential_lpdf\s*\(\s*(\w+)\s*\|\s*([^)]+)\)",
        model_src,
    ):
        pname = (m.group(1) or m.group(3) or "").strip()
        rate_expr = (m.group(2) or m.group(4) or "").strip()
        if pname not in declared_params:
            continue
        b_list = diag_by_sblock.get(pname, ())
        sev = max((b.score_residual_ms for b in b_list), default=0.5)
        rate_is_param = any(tok in declared_params for tok in re.findall(r"\b\w+\b", rate_expr))
        if rate_is_param or sev >= 0.25 or psis_k_hat >= 0.5:
            _add(
                ReparameterizationTrick(
                    kind="uncentered_exponential_icdf",
                    target_param=pname,
                    partner_param=rate_expr if rate_is_param else None,
                    stan_block=pname,
                    severity=float(max(sev, 1.0 if rate_is_param else 0.5)),
                    auto_applicable=True,
                    summary=(
                        f"Decouple exponential {'hyperprior' if rate_is_param else 'prior'} on {pname} "
                        f"(rate={rate_expr}) via overflow-safe inverse-CDF z_{pname} ~ logistic(0, 1): "
                        f"{pname} = log1p_exp(-z_{pname}) / ({rate_expr}) "
                        f"(equivalent to real<lower=0,upper=1> u; -{pname} = log(u)/rate without float64 u=1 underflow)."
                    ),
                    stan_snippet=(
                        f"parameters {{ real z_{pname}; }}\n"
                        f"transformed parameters {{\n"
                        f"  real<lower=0> {pname} = log1p_exp(-z_{pname}) / ({rate_expr});\n"
                        f"  jacobian += log_inv_logit(-z_{pname}) - log({rate_expr});\n"
                        f"}}"
                    ),
                )
            )

    # 2. Information-orthogonal Gamma shape-mean parameterization (Cox & Reid 1987; Stan Discourse #3220/15):
    #    y ~ gamma(alpha, beta) or gamma_lpdf(y | alpha, beta) where both alpha and beta are parameters.
    for m in re.finditer(
        r"~\s*gamma\s*\(\s*(\w+)\s*,\s*(\w+)\s*\)|gamma_lpdf\s*\([^|]+\|\s*(\w+)\s*,\s*(\w+)\s*\)",
        model_src,
    ):
        p_shape = (m.group(1) or m.group(3) or "").strip()
        p_rate = (m.group(2) or m.group(4) or "").strip()
        if p_shape in declared_params and p_rate in declared_params and p_shape != p_rate:
            sev = max(
                max((b.max_rho for b in diag_by_sblock.get(p_shape, ())), default=2.0),
                max((b.max_rho for b in diag_by_sblock.get(p_rate, ())), default=2.0),
            )
            _add(
                ReparameterizationTrick(
                    kind="gamma_shape_mean_orthogonal",
                    target_param=p_rate,
                    partner_param=p_shape,
                    stan_block=p_rate,
                    severity=float(sev),
                    auto_applicable=True,
                    summary=(
                        f"Orthogonalize Gamma(shape={p_shape}, rate={p_rate}) Fisher information via "
                        f"mean mu_{p_rate} = {p_shape} / {p_rate} and shape {p_shape} "
                        f"(E[-d^2 log p / d({p_shape}) d(mu)] = 0; set {p_rate} = {p_shape} / mu_{p_rate} "
                        f"with jacobian += log({p_shape}) - 2 * log(mu_{p_rate}))."
                    ),
                    stan_snippet=(
                        f"parameters {{ real<lower=0> {p_shape}; real<lower=0> mu_{p_rate}; }}\n"
                        f"transformed parameters {{\n"
                        f"  real<lower=0> {p_rate} = {p_shape} / mu_{p_rate};\n"
                        f"  jacobian += log({p_shape}) - 2 * log(mu_{p_rate});\n"
                        f"}}"
                    ),
                )
            )

    # 3. Cauchy inverse-CDF tangent parameterization (Stan User's Guide §22.7):
    for m in re.finditer(
        r"\b(\w+)\s*~\s*cauchy\s*\(\s*([^,]+),\s*([^)]+)\)|cauchy_lpdf\s*\(\s*(\w+)\s*\|\s*([^,]+),\s*([^)]+)\)",
        model_src,
    ):
        pname = (m.group(1) or m.group(4) or "").strip()
        loc_e = (m.group(2) or m.group(5) or "").strip()
        scl_e = (m.group(3) or m.group(6) or "").strip()
        if pname in declared_params and pname not in {t.target_param for t in tricks}:
            b_list = diag_by_sblock.get(pname, ())
            is_unbounded = bool(re.search(rf"\b(?:real|vector(?:\[[^\]]+\])?)\s+{pname}\s*;", params_src))
            sev = max((b.score_residual_ms for b in b_list), default=1.0)
            if is_unbounded and (sev >= 0.40 or psis_k_hat >= 0.5):
                _add(
                    ReparameterizationTrick(
                        kind="cauchy_tan_reparam",
                        target_param=pname,
                        partner_param=None,
                        stan_block=pname,
                        severity=float(sev),
                        auto_applicable=True,
                        summary=(
                            f"Remove polynomial Cauchy tails on {pname} via inverse-CDF tangent transform "
                            f"u_{pname} in (-pi/2, pi/2): {pname} = ({loc_e}) + ({scl_e}) * tan(u_{pname})."
                        ),
                        stan_snippet=(
                            f"parameters {{ real<lower=-0.5*pi(), upper=0.5*pi()> u_{pname}; }}\n"
                            f"transformed parameters {{\n"
                            f"  real {pname} = ({loc_e}) + ({scl_e}) * tan(u_{pname});\n"
                            f"  jacobian += log({scl_e}) - 2 * log(cos(u_{pname}));\n"
                            f"}}"
                        ),
                    )
                )

    # 4. Inverse-gamma / scaled_inv_chi_square softplus-squared precision link (Monster Gumbel-cliff fix):
    for m in re.finditer(
        r"(scaled_inv_chi_square_lpdf|inv_gamma_lpdf)\s*\(\s*(\w+)\s*\|",
        model_src,
    ):
        dist_fn, vname = m.group(1), m.group(2).strip()
        target_p = vname if vname in declared_params else None
        if target_p is None and tp_src:
            m_tp = re.search(rf"\b{vname}\s*=\s*[^;]*?\b(\w+)\s*;", tp_src)
            if m_tp and m_tp.group(1) in declared_params:
                target_p = m_tp.group(1)
        if target_p:
            b_list = diag_by_sblock.get(target_p, ())
            sev = max((b.score_residual_ms for b in b_list), default=0.6)
            if sev >= 0.40 or psis_k_hat >= 0.5:
                _add(
                    ReparameterizationTrick(
                        kind="inv_gamma_softplus_precision",
                        target_param=target_p,
                        partner_param=None,
                        stan_block=target_p,
                        severity=float(sev),
                        auto_applicable=True,
                        summary=(
                            f"Eliminate double-exponential Gumbel left cliff on {target_p} ({dist_fn}) via "
                            f"softplus-squared precision tau = inv_square(log(2)) * square(log1p_exp(-0.55 * z)), "
                            f"{target_p} = inv(tau) (O(z^2) Gaussian left tail, log-linear right tail)."
                        ),
                        stan_snippet=(
                            f"real u = 0.55 * z_{target_p}; real sp = log1p_exp(-u);\n"
                            f"real tau = inv_square(log(2.0)) * square(sp);\n"
                            f"{target_p} = inv(tau);"
                        ),
                    )
                )

    # 5. Truncated-normal hierarchy quantile non-centering (upper_bound_jacobian / -normal_lcdf):
    if ("upper_bound_jacobian" in tp_src or "lower_bound_jacobian" in tp_src) and (
        "normal_lcdf" in model_src or "normal_lccdf" in model_src
    ):
        m_ub = re.search(r"upper_bound_jacobian\s*\(\s*(\w+)(?:\[[^\]]+\])?\s*,\s*([^)]+)\)", tp_src)
        if m_ub and m_ub.group(1) in declared_params:
            t_param = m_ub.group(1)
            ub_expr = m_ub.group(2).strip()
            b_list = diag_by_sblock.get(t_param, ())
            sev = max((b.max_rho for b in b_list), default=2.0)
            _add(
                ReparameterizationTrick(
                    kind="truncated_normal_quantile",
                    target_param=t_param,
                    partner_param=ub_expr,
                    stan_block=t_param,
                    severity=float(sev),
                    auto_applicable=True,
                    summary=(
                        f"Replace centered upper_bound_jacobian({t_param}, {ub_expr}) with scale-matched "
                        f"truncated-normal quantile non-centering via std_normal_log_qf(std_normal_lcdf(z) + "
                        f"std_normal_lcdf(({ub_expr} - mu) / Sigma)) to eliminate Sigma funnel."
                    ),
                    stan_snippet=(
                        f"real log_p_ub = std_normal_lcdf(({ub_expr} - mu) / Sigma);\n"
                        f"real q = log_p_ub > -1e-15 ? z : std_normal_log_qf(std_normal_lcdf(z) + log_p_ub);\n"
                        f"real psi = mu + Sigma * q;"
                    ),
                )
            )

    # 6. Conjugate hypermean conditioning + orthogonal sample-mean / partial-centered s2z subject hierarchy:
    for m_h in re.finditer(r"normal_lpdf\s*\(\s*(\w+)\s*\[\s*\w+\s*\]\s*\|\s*(\w+)\s*,\s*([^)]+)\)", model_src):
        subj_var, mu_var, sig_expr = m_h.group(1), m_h.group(2), m_h.group(3).strip()
        if mu_var in declared_params:
            # Check if mu_var appears anywhere in likelihood outside prior / normal_lcdf
            mu_uses = len(re.findall(rf"\b{mu_var}\b", model_src))
            mu_prior_uses = len(re.findall(rf"normal_l(?:pdf|cdf|ccdf)\s*\([^;]*\b{mu_var}\b", model_src))
            b_mu = diag_by_sblock.get(mu_var, ())
            max_mu_rho = max((b.max_rho for b in b_mu), default=1.0)
            if mu_uses <= mu_prior_uses or max_mu_rho >= 3.0:
                _add(
                    ReparameterizationTrick(
                        kind="conjugate_hypermean",
                        target_param=mu_var,
                        partner_param=subj_var,
                        stan_block=mu_var,
                        severity=float(max_mu_rho),
                        auto_applicable=True,
                        summary=(
                            f"Condition likelihood-free hypermean {mu_var} on sample average mean({subj_var}) "
                            f"and {sig_expr} via exact conjugate Gaussian posterior m_mu + sqrt(v_mu) * z_mu "
                            f"(makes z_mu exact N(0, I) with rho=1.00 and score_res=0.0000)."
                        ),
                        stan_snippet=(
                            f"real v_mu = (s2 * sig2) / (sig2 + K * s2);\n"
                            f"real m_mu = (sig2 * M + K * s2 * bar_psi) / (sig2 + K * s2);\n"
                            f"{mu_var} = m_mu + sqrt(v_mu) * z_{mu_var}; jacobian += 0.5 * log(v_mu);"
                        ),
                    )
                )
            b_subj = diag_by_sblock.get(subj_var, ())
            subj_is_pair = bool(b_subj and sum(b.size for b in b_subj) == 2) or bool(
                re.search(rf"\b(?:vector|array)\s*\[\s*2\s*\][^\n;]*\b{re.escape(subj_var)}\s*;", params_src)
            )
            if subj_is_pair:
                _add(
                    ReparameterizationTrick(
                        kind="relative_pair_reparam",
                        target_param=subj_var,
                        partner_param=sig_expr,
                        stan_block=subj_var,
                        severity=float(max(max_mu_rho, 3.0)),
                        auto_applicable=True,
                        summary=(
                            f"Parameterize 2-element {subj_var} relative to {subj_var}[1] "
                            f"({subj_var}[2] = {subj_var}[1] + delta) instead of sum_to_zero_vector[2], "
                            f"which couples the two elements when one is better identified than the other."
                        ),
                        stan_snippet=(
                            f"psi[1] = m0 + s_ref * z_ref;\n"
                            f"psi[2] = psi[1] + m_rel + s_rel * z_rel;"
                        ),
                    )
                )
            else:
                _add(
                    ReparameterizationTrick(
                        kind="partial_centered_s2z",
                        target_param=subj_var,
                        partner_param=sig_expr,
                        stan_block=subj_var,
                        severity=float(max(max_mu_rho, 3.0)),
                        auto_applicable=True,
                        summary=(
                            f"Decompose {subj_var}[1..K] orthogonally into sample mean + sum_to_zero_vector[K] "
                            f"deviations scaled by s(Sigma) = Sigma / sqrt(1 + tau * Sigma^2) to break both "
                            f"{mu_var}<->{subj_var} ridges and {sig_expr} funnels."
                        ),
                        stan_snippet=(
                            f"real s_sub = Sigma / sqrt(1 + tau * square(Sigma));\n"
                            f"psi[k] = bar_psi + s_sub * z_subj[k]; // sum_to_zero_vector[K] z_subj"
                        ),
                    )
                )

    # 6b. Explicit 2-element sum_to_zero_vector[2] declarations in parameters:
    for m_s2 in re.finditer(r"\bsum_to_zero_vector\s*\[\s*2\s*\]\s+(\w+)\s*;", params_src):
        pname = m_s2.group(1)
        b_list = diag_by_sblock.get(pname, ())
        sev = max((b.max_rho for b in b_list), default=2.0)
        _add(
            ReparameterizationTrick(
                kind="relative_pair_reparam",
                target_param=pname,
                partner_param=None,
                stan_block=pname,
                severity=float(sev),
                auto_applicable=True,
                summary=(
                    f"Replace sum_to_zero_vector[2] {pname} with an offset relative to one reference element "
                    f"(e.g. [delta, 0]' in shift-invariant logits or eta[2] = eta[1] + delta with an intercept) "
                    f"to avoid anti-diagonal coupling between the two components."
                ),
                stan_snippet=(
                    f"parameters {{ real delta_{pname}; }}\n"
                    f"transformed parameters {{ vector[2] {pname} = [delta_{pname}, 0.0]'; }}"
                ),
            )
        )

    # 7. Michaelis-Menten saturation clearance coupling: V_max * Q / (K_m + Q) in ODE RHS or model:
    mm_match = re.search(r"\b(\w+)\s*\*\s*(\w+(?:\[[^\]]+\])?)\s*/\s*\(\s*(\w+)\s*\+\s*\2\s*\)", func_src + "\n" + model_src)
    if mm_match and "log_q_ref" not in tp_src and "mm_shift" not in tp_src:
        vmax_tok, state_tok, km_tok = mm_match.group(1), mm_match.group(2), mm_match.group(3)
        _add(
            ReparameterizationTrick(
                kind="michaelis_menten_clearance",
                target_param=vmax_tok,
                partner_param=km_tok,
                stan_block=vmax_tok,
                severity=5.0,
                auto_applicable=True,
                summary=(
                    f"Decouple Michaelis-Menten saturation ridge {vmax_tok} * {state_tok} / ({km_tok} + {state_tok}) "
                    f"via saturation-anchored log-clearance: log({vmax_tok}) = phi + log1p_exp(log({km_tok}) - log_q_ref) "
                    f"(unit-diagonal triangular map, zero extra log-Jacobian)."
                ),
                stan_snippet=(
                    f"psi_vmax = phi + log1p_exp(psi_km - log_q_ref) - log1p_exp(M_km - log_q_ref);"
                ),
            )
        )

    # 8. Pure geometry fallback when Stan source is unavailable: detect high-rho hierarchical partial centering.
    if not stan_source:
        for cw in centering_list:
            if 0.20 <= cw.lambda_weight <= 0.80 and cw.max_rho >= 2.0:
                if cw.size == 2:
                    _add(
                        ReparameterizationTrick(
                            kind="relative_pair_reparam",
                            target_param=cw.group_name,
                            partner_param=None,
                            stan_block=cw.stan_block,
                            severity=float(cw.max_rho),
                            auto_applicable=False,
                            summary=(
                                f"Parameterize 2-element {cw.group_name} relative to one reference element "
                                f"(psi[2] = psi[1] + delta, lambda={cw.lambda_weight:.2f}) instead of sum_to_zero_vector[2]."
                            ),
                            stan_snippet="psi[1] = mu + s_ref * z_ref; psi[2] = psi[1] + s_rel * z_rel;",
                        )
                    )
                else:
                    _add(
                        ReparameterizationTrick(
                            kind="partial_centered_s2z",
                            target_param=cw.group_name,
                            partner_param=None,
                            stan_block=cw.stan_block,
                            severity=float(cw.max_rho),
                            auto_applicable=False,
                            summary=(
                                f"Apply variance-stabilized partial centering s(Sigma) = Sigma / sqrt(1 + tau * Sigma^2) "
                                f"(lambda={cw.lambda_weight:.2f}) + sum_to_zero_vector on {cw.group_name}."
                            ),
                            stan_snippet="psi = bar_psi + (Sigma / sqrt(1 + tau * square(Sigma))) * z_subj;",
                        )
                    )

    return tuple(tricks)


def build_posterior_insights(
    *,
    dimension: int,
    param_names: Sequence[str] | None,
    constrained_param_names: Sequence[str] | None = None,
    basis_diagonal: np.ndarray,
    basis_directions: np.ndarray,
    basis_multipliers: np.ndarray,
    marginal_scales: np.ndarray,
    conditional_scales: np.ndarray,
    gaussian_score_residual_ms: np.ndarray,
    transport_score_residual_ms: np.ndarray,
    parent_couplings: Sequence[Mapping],
    psis: Mapping,
    transport_kind: str = "affine",
    prior_scales: float | Mapping[str, float] | np.ndarray | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    mean: np.ndarray | None = None,
    proposal_draws: np.ndarray | None = None,
    constraint_specs: Sequence[Mapping] | None = None,
    stan_source: str | None = None,
) -> PosteriorInsights:
    """Construct PosteriorInsights from a fitted Stein-IV low-rank + diagonal basis."""
    d = int(dimension)
    names = tuple(param_names) if param_names is not None else tuple(f"x[{j}]" for j in range(d))
    if len(names) != d:
        names = tuple(f"x[{j}]" for j in range(d))

    diag = np.asarray(basis_diagonal, dtype=np.float64).reshape(d)
    dirs = np.asarray(basis_directions, dtype=np.float64).reshape((-1, d))
    mults = np.asarray(basis_multipliers, dtype=np.float64).reshape(-1)
    marg_sd = np.asarray(marginal_scales, dtype=np.float64).reshape(d)
    cond_sd = np.asarray(conditional_scales, dtype=np.float64).reshape(d)
    gauss_res = np.asarray(gaussian_score_residual_ms, dtype=np.float64).reshape(d)
    trans_res = np.asarray(transport_score_residual_ms, dtype=np.float64).reshape(d)

    ridge_ratios = np.maximum(1.0, marg_sd / np.maximum(cond_sd, 1e-30))
    parent_set = {int(pc["parent_index"]) for pc in parent_couplings}

    raw_blocks = _partition_blocks(names, d, groups, parent_set, diag, dirs, mults, ridge_ratios)
    idx_to_block: dict[int, str] = {}
    for bname, _, bidxs in raw_blocks:
        for j in bidxs:
            idx_to_block[j] = bname

    # Detect blocks that already carry a sum-to-zero / simplex constraint in Stan
    # (constrained element count == unconstrained element count + 1).
    already_s2z_blocks: set[str] = set()
    if constrained_param_names is not None:
        con_counts: dict[str, int] = {}
        for cnm in constrained_param_names:
            cparts = _split_stan_name(cnm)
            if not cparts:
                continue
            top_c = cparts[0]
            con_counts[top_c] = con_counts.get(top_c, 0) + 1
            if len(cparts) >= 3 and cparts[1].isdigit():
                sub_c = f"{top_c}.{cparts[1]}"
                con_counts[sub_c] = con_counts.get(sub_c, 0) + 1
        for bname, sblock, bidxs in raw_blocks:
            if _is_scale_or_corr_block(sblock):
                continue
            if con_counts.get(bname, 0) == len(bidxs) + 1:
                already_s2z_blocks.add(bname)

    # Precompute group sum vectors v_g = B0^T 1_g in O(#groups * d * r) for exact s2z detection.
    multi_blocks = [
        (bname, sblock, bidxs)
        for bname, sblock, bidxs in raw_blocks
        if len(bidxs) >= 2 and not _is_scale_or_corr_block(sblock) and bname not in already_s2z_blocks
    ]
    group_sum_vecs: dict[str, tuple[np.ndarray, float]] = {}
    for bname, _, bidxs in multi_blocks:
        ind = np.zeros(d, dtype=np.float64)
        ind[bidxs] = 1.0
        vg = _apply_b0_transpose(ind, diag, dirs, mults)
        group_sum_vecs[bname] = (vg, float(np.linalg.norm(vg)))

    # Candidate location / intercept anchors: singletons or small fixed-effect blocks (size <= 6)
    # that are not scale/Cholesky parameters and have rho_j > 4.0.
    anchor_indices: list[int] = []
    for bname, sblock, bidxs in raw_blocks:
        if _is_scale_or_corr_block(sblock) or bname in group_sum_vecs:
            continue
        if len(bidxs) <= 8:
            for j in bidxs:
                if j not in parent_set and ridge_ratios[j] > 4.0:
                    anchor_indices.append(j)

    # Precompute physical mode loadings w_k = diag * mults[k] * dirs[k] for eigenvector reporting.
    r_basis = len(mults)
    phys_modes = (mults[:, None] * dirs) * diag[None, :] if r_basis > 0 else np.zeros((0, d))

    s2z_findings: list[S2ZRidgeFinding] = []
    s2z_coupled_groups: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()

    for j0 in anchor_indices:
        e_j0 = np.zeros(d, dtype=np.float64)
        e_j0[j0] = 1.0
        v_j0 = _apply_b0_transpose(e_j0, diag, dirs, mults)
        nrm_j0 = float(np.linalg.norm(v_j0))
        if nrm_j0 <= 0.0:
            continue
        cov_j0 = _apply_b0(v_j0, diag, dirs, mults)
        u_inv_j0 = _apply_b0_inv(e_j0, diag, dirs, mults)
        prec_j0 = _apply_b0_inv_transpose(u_inv_j0, diag, dirs, mults)

        for bname, sblock, bidxs in multi_blocks:
            vg, nrm_g = group_sum_vecs[bname]
            if nrm_g <= 0.0:
                continue
            corr = float(np.dot(v_j0, vg) / (nrm_j0 * nrm_g))
            grp_cov = cov_j0[bidxs]
            denom_cov = np.sqrt(len(bidxs) * float(np.sum(grp_cov * grp_cov)))
            cov_coherence = float(abs(np.sum(grp_cov)) / denom_cov) if denom_cov > 0.0 else abs(corr)

            # Direct precision partial correlation conditioned on hyperparameters (e.g. sd_1, L_1).
            p_part = -prec_j0[bidxs] * cond_sd[j0] * cond_sd[bidxs]
            p_norm = float(np.linalg.norm(p_part))
            denom_p = np.sqrt(len(bidxs) * float(np.sum(p_part * p_part)))
            part_coherence = float(abs(np.sum(p_part)) / denom_p) if denom_p > 0.0 else 0.0
            part_signed = float(np.sign(np.sum(p_part)) * min(1.0, p_norm) * part_coherence)

            marg_sign_frac = float(max(np.mean(grp_cov > 0.0), np.mean(grp_cov < 0.0)))
            part_sign_frac = float(max(np.mean(p_part > 0.0), np.mean(p_part < 0.0)))
            marg_match = abs(corr) >= 0.30 and cov_coherence >= 0.45 and marg_sign_frac >= 0.70
            part_match = p_norm >= 0.35 and part_coherence >= 0.55 and part_sign_frac >= 0.70
            hetero_sum_match = (
                ridge_ratios[j0] > 6.0
                and float(np.max(ridge_ratios[bidxs])) > 4.0
                and abs(corr) >= 0.30
                and p_norm >= 0.50
            )
            coherence = max(cov_coherence, part_coherence)
            eff_corr = corr if marg_match or abs(corr) >= abs(part_signed) else part_signed

            eig_idx: int | None = None
            eig_mult = 1.0
            anchor_load = 0.0
            mean_grp_load = 0.0
            if r_basis > 0:
                scores = np.array(
                    [
                        abs(phys_modes[k, j0]) * abs(float(np.sum(phys_modes[k, bidxs])))
                        for k in range(r_basis)
                    ]
                )
                k_best = int(np.argmax(scores))
                if scores[k_best] > 0.0:
                    eig_idx = k_best
                    eig_mult = float(mults[k_best])
                    anchor_load = float(phys_modes[k_best, j0] / max(marg_sd[j0], 1e-30))
                    grp_w = phys_modes[k_best, bidxs]
                    grp_m = np.maximum(marg_sd[bidxs], 1e-30)
                    mean_grp_load = float(np.mean(grp_w / grp_m))

            if marg_match or part_match or hetero_sum_match:
                pair_key = (names[j0], bname)
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                s2z_coupled_groups.add(bname)
                grp_rhos = ridge_ratios[bidxs]
                if len(bidxs) == 2:
                    j_ref, j_rel = (
                        (bidxs[0], bidxs[1])
                        if cond_sd[bidxs[0]] <= cond_sd[bidxs[1]]
                        else (bidxs[1], bidxs[0])
                    )
                    p_ref = _format_stan_param(names[j_ref])
                    p_rel = _format_stan_param(names[j_rel])
                    rec = (
                        f"Parameterize {bname} relative to {p_ref} (fix or anchor {p_ref} and estimate "
                        f"offset {p_rel} - {p_ref} instead of sum_to_zero_vector[2], which couples "
                        f"2-element vectors) to break translation ridge with {names[j0]} "
                        f"(rho={ridge_ratios[j0]:.1f})"
                    )
                else:
                    rec = (
                        f"Apply sum_to_zero_vector (s2z) constraint to {bname} "
                        f"to break translation ridge with {names[j0]} (rho={ridge_ratios[j0]:.1f})"
                    )
                s2z_findings.append(
                    S2ZRidgeFinding(
                        anchor_param=names[j0],
                        anchor_index=j0,
                        anchor_rho=float(ridge_ratios[j0]),
                        anchor_marginal_sd=float(marg_sd[j0]),
                        anchor_conditional_sd=float(cond_sd[j0]),
                        group_name=bname,
                        stan_block=sblock,
                        group_size=len(bidxs),
                        group_max_rho=float(np.max(grp_rhos)),
                        group_median_rho=float(np.median(grp_rhos)),
                        group_sum_correlation=eff_corr,
                        eigenvector_index=eig_idx,
                        multiplier=eig_mult,
                        anchor_loading=anchor_load,
                        mean_group_loading=mean_grp_load,
                        sum_coherence=coherence,
                        recommendation=rec,
                    )
                )

    # Also detect pure group-to-group or self sum-gauge ridges without an explicit scalar intercept
    # (e.g. two unanchored random-effect vectors alpha_i + beta_j with max_rho > 4.0).
    for idx_a, (bname, sblock, bidxs) in enumerate(multi_blocks):
        if bname in s2z_coupled_groups:
            continue
        grp_rhos = ridge_ratios[bidxs]
        if float(np.max(grp_rhos)) <= 4.0 or r_basis == 0:
            continue
        scores = np.array([abs(float(np.sum(phys_modes[k, bidxs]))) for k in range(r_basis)])
        k_best = int(np.argmax(scores))
        if mults[k_best] <= 2.0:
            continue
        grp_w = phys_modes[k_best, bidxs]
        denom_coh = np.sqrt(len(bidxs) * float(np.sum(grp_w * grp_w)))
        coherence = float(abs(np.sum(grp_w)) / denom_coh) if denom_coh > 0.0 else 0.0
        # Check whether another group shares the ridge sum.
        partner_name = "group_mean_gauge"
        best_corr = coherence
        vg_a, nrm_a = group_sum_vecs[bname]
        for idx_b, (bname_b, _, _) in enumerate(multi_blocks):
            if idx_b == idx_a:
                continue
            vg_b, nrm_b = group_sum_vecs[bname_b]
            if nrm_a > 0.0 and nrm_b > 0.0:
                c_ab = float(np.dot(vg_a, vg_b) / (nrm_a * nrm_b))
                if abs(c_ab) > abs(best_corr) or (abs(c_ab) >= 0.50 and partner_name == "group_mean_gauge"):
                    partner_name = bname_b
                    best_corr = c_ab
        if coherence >= 0.70:
            s2z_coupled_groups.add(bname)
            if len(bidxs) == 2:
                j_ref, j_rel = (
                    (bidxs[0], bidxs[1])
                    if cond_sd[bidxs[0]] <= cond_sd[bidxs[1]]
                    else (bidxs[1], bidxs[0])
                )
                p_ref = _format_stan_param(names[j_ref])
                p_rel = _format_stan_param(names[j_rel])
                self_rec = (
                    f"Parameterize {bname} relative to {p_ref} (estimate {p_rel} - {p_ref} "
                    f"instead of sum_to_zero_vector[2]; max rho={np.max(grp_rhos):.1f})"
                )
            else:
                self_rec = f"Apply sum_to_zero_vector (s2z) constraint to {bname} (max rho={np.max(grp_rhos):.1f})"
            s2z_findings.append(
                S2ZRidgeFinding(
                    anchor_param=partner_name,
                    anchor_index=None,
                    anchor_rho=float(np.max(grp_rhos)),
                    anchor_marginal_sd=float(np.median(marg_sd[bidxs])),
                    anchor_conditional_sd=float(np.median(cond_sd[bidxs])),
                    group_name=bname,
                    stan_block=sblock,
                    group_size=len(bidxs),
                    group_max_rho=float(np.max(grp_rhos)),
                    group_median_rho=float(np.median(grp_rhos)),
                    group_sum_correlation=best_corr,
                    eigenvector_index=k_best,
                    multiplier=float(mults[k_best]),
                    anchor_loading=0.0,
                    mean_group_loading=float(np.mean(grp_w / np.maximum(marg_sd[bidxs], 1e-30))),
                    sum_coherence=coherence,
                    recommendation=self_rec,
                )
            )

    # Detect elementwise paired-block covariate-centering ridges between equal-length vectors
    # (e.g. intercept vector alpha[k] + slope vector beta[k] * x_i with uncentered predictor x_i).
    if r_basis > 0:
        slope_tokens = ("tipred", "beta", "effect", "slope", "coef")
        for idx_a in range(len(multi_blocks)):
            bname_a, sblock_a, idxs_a = multi_blocks[idx_a]
            if bname_a in s2z_coupled_groups:
                continue
            for idx_b in range(idx_a + 1, len(multi_blocks)):
                bname_b, sblock_b, idxs_b = multi_blocks[idx_b]
                if bname_b in s2z_coupled_groups or len(idxs_a) != len(idxs_b):
                    continue
                max_rho_pair = min(float(np.max(ridge_ratios[idxs_a])), float(np.max(ridge_ratios[idxs_b])))
                if max_rho_pair <= 1.35:
                    continue
                ia = np.asarray(idxs_a, dtype=np.int64)
                ib = np.asarray(idxs_b, dtype=np.int64)
                a_is_slope = any(tok in bname_a.lower() for tok in slope_tokens)
                b_is_slope = any(tok in bname_b.lower() for tok in slope_tokens)
                if a_is_slope and not b_is_slope:
                    anc_name, grp_name, grp_sblock, i_anc, i_grp = bname_b, bname_a, sblock_a, ib, ia
                else:
                    anc_name, grp_name, grp_sblock, i_anc, i_grp = bname_a, bname_b, sblock_b, ia, ib

                v_anc = dirs[:, i_anc]  # (r, m)
                v_grp = dirs[:, i_grp]  # (r, m)
                cov_pair = diag[i_anc] * diag[i_grp] * np.sum(((mults ** 2 - 1.0)[:, None]) * v_anc * v_grp, axis=0)
                corr_pair = cov_pair / np.maximum(marg_sd[i_anc] * marg_sd[i_grp], 1e-30)
                prec_pair = np.sum(
                    ((1.0 / np.maximum(mults ** 2, 1e-12) - 1.0)[:, None]) * v_anc * v_grp,
                    axis=0,
                ) / np.maximum(diag[i_anc] * diag[i_grp], 1e-30)
                part_pair = -prec_pair * cond_sd[i_anc] * cond_sd[i_grp]

                eff_pair = np.where(np.abs(corr_pair) >= np.abs(part_pair), corr_pair, part_pair)
                active = (np.maximum(ridge_ratios[i_anc], ridge_ratios[i_grp]) > 1.32) & (np.abs(eff_pair) >= 0.65)
                min_active = 1 if max_rho_pair > 3.0 else max(2, len(i_anc) // 5)
                if int(np.sum(active)) < min_active:
                    continue
                act_vals = eff_pair[active]
                denom_act = np.sqrt(len(act_vals) * float(np.sum(act_vals * act_vals)))
                coh_pair = float(abs(np.sum(act_vals)) / denom_act) if denom_act > 0.0 else 0.0
                if coh_pair < 0.70:
                    continue

                var_grp = np.maximum(marg_sd[i_grp] ** 2, 1e-30)
                c_shifts = -cov_pair[active] / var_grp[active]
                c_hat = float(np.median(c_shifts))
                pair_scores = np.sum(np.abs(phys_modes[:, i_anc] * phys_modes[:, i_grp]), axis=1)
                k_best = int(np.argmax(pair_scores))
                best_signed = float(np.sign(np.median(act_vals)) * np.max(np.abs(act_vals)))
                s2z_findings.append(
                    S2ZRidgeFinding(
                        anchor_param=anc_name,
                        anchor_index=None,
                        anchor_rho=float(np.max(ridge_ratios[i_anc])),
                        anchor_marginal_sd=float(np.median(marg_sd[i_anc])),
                        anchor_conditional_sd=float(np.median(cond_sd[i_anc])),
                        group_name=grp_name,
                        stan_block=grp_sblock,
                        group_size=len(i_grp),
                        group_max_rho=float(np.max(ridge_ratios[i_grp])),
                        group_median_rho=float(np.median(ridge_ratios[i_grp])),
                        group_sum_correlation=best_signed,
                        eigenvector_index=k_best,
                        multiplier=float(mults[k_best]),
                        anchor_loading=float(np.mean(phys_modes[k_best, i_anc] / np.maximum(marg_sd[i_anc], 1e-30))),
                        mean_group_loading=float(np.mean(phys_modes[k_best, i_grp] / np.maximum(marg_sd[i_grp], 1e-30))),
                        sum_coherence=coh_pair,
                        recommendation=(
                            f"Center covariate coupling between {anc_name} and {grp_name}: "
                            f"reparameterize {anc_name} = {anc_name}_c - ({c_hat:.2f}) * {grp_name} "
                            f"(or center predictor column by {c_hat:.2f}; max |corr|={np.max(np.abs(act_vals)):.2f})"
                        ),
                    )
                )

    # Partial-centering weights per hierarchical group.
    has_explicit_re = any(
        sblock.lower() in ("z", "r") or sblock.lower().startswith(("z_", "r_", "re_", "u_"))
        for _, sblock, bidxs in raw_blocks
        if len(bidxs) >= 2
    )
    centering_list: list[CenteringAdvice] = []
    lambda_by_block: dict[str, float] = {}
    mean_for_scales = np.asarray(mean, dtype=np.float64).reshape(d) if mean is not None else None
    source_priors = _source_prior_scales(stan_source, names, mean_for_scales, marg_sd, constraint_specs)
    centering_k_hat = float(psis.get("k_hat", float("inf")))
    centering_reliable = bool(np.isfinite(centering_k_hat) and centering_k_hat <= PSIS_K_HAT_RELIABLE)

    for bname, sblock, bidxs in raw_blocks:
        prior_vec, explicit_prior = _resolve_prior_sd(bname, sblock, bidxs, prior_scales, d)
        # Without an explicit prior scale, read it from the block's own sampling statement. A block
        # declared `x ~ normal(m, tau)` is centered on the scale tau; measuring it against prior sd 1
        # reports lambda near 1 for any effect known to better than a fraction of a unit.
        src_prior = None if explicit_prior else source_priors.get(sblock)
        if src_prior is not None:
            prior_vec = np.full(len(bidxs), src_prior.scale, dtype=np.float64)
        hierarchical = src_prior is not None and src_prior.parent is not None
        if (
            not explicit_prior
            and src_prior is None
            and constraint_specs is not None
            and len(constraint_specs) == d
        ):
            if all(constraint_specs[j].get("kind") in ("exp_lower", "exp_upper", "logit_bounded") for j in bidxs):
                continue
        if hierarchical:
            if len(bidxs) < 2:
                continue
        elif not _is_random_effect_block(bname, sblock, len(bidxs), has_explicit_re, explicit_prior):
            continue
        block_cond = np.maximum(cond_sd[bidxs], 1e-150)
        ratios_sq = (block_cond / prior_vec) ** 2
        lam_g = float(np.clip(1.0 - float(np.median(ratios_sq)), 0.0, 1.0))
        # 1/cond_sd^2 = 1/sigma_lik^2 + 1/prior_sd^2 for a Gaussian block, so the difference is the
        # likelihood precision of one effect in the block's own units.
        elem_precision = np.maximum(block_cond ** -2 - prior_vec ** -2, 0.0)
        lik_precision = float(np.median(elem_precision))
        elem_lam = np.clip(1.0 - ratios_sq, 0.0, 1.0)
        lam_range = (float(np.min(elem_lam)), float(np.max(elem_lam)))
        # The median describes a block whose elements carry similar information. Groups of very
        # different size do not: the well-informed elements want centering and the rest do not.
        heterogeneous = False
        if hierarchical and len(bidxs) >= 3 and src_prior.upper_scale is not None:
            spread_lo, spread_hi = _centering_spread(elem_precision, lik_precision, src_prior.upper_scale)
            heterogeneous = bool(
                spread_hi >= CENTERING_SPREAD_LIMIT or spread_lo <= 1.0 / CENTERING_SPREAD_LIMIT
            )
        lambda_by_block[bname] = lam_g
        coupled = bname in s2z_coupled_groups
        pair_suffix = " + parameterize relative to reference element" if len(bidxs) == 2 else " + add s2z constraint"
        parent_nm = src_prior.parent if hierarchical else None
        if heterogeneous:
            cls = "partial_centering_recommended"
            rec = (
                f"Use per-element partial centering s_i({parent_nm}) = {parent_nm} / sqrt(1 + w_i * {parent_nm}^2): "
                f"the elements' likelihood precisions w_i run from {float(np.min(elem_precision)):.3g} to "
                f"{float(np.max(elem_precision)):.3g}, so no single centering choice fits the block"
            ) + (pair_suffix if coupled else "")
        elif lam_g < 0.20:
            cls = "non_centered_optimal"
            rec = (
                (
                    f"Non-center on {parent_nm}: {sblock} = mean + {parent_nm} * z (lambda={lam_g:.2f})"
                    if hierarchical
                    else f"Keep non-centered parameterization (lambda={lam_g:.2f})"
                )
                + (pair_suffix if coupled else "")
            )
        elif lam_g <= 0.80:
            cls = "partial_centering_recommended"
            rec = (
                (
                    f"Use partial centering s({parent_nm}) = {parent_nm} / sqrt(1 + w * {parent_nm}^2) "
                    f"with w = {lik_precision:.3g}, the likelihood precision of one effect (lambda={lam_g:.2f})"
                    if hierarchical
                    else f"Use partial centering with weight lambda={lam_g:.2f}"
                )
                + (pair_suffix if coupled else "")
            )
        else:
            cls = "centered_or_s2z_recommended"
            rec = (
                (
                    "Use centered parameterization + relative offset from reference element"
                    if len(bidxs) == 2
                    else "Use centered parameterization + sum_to_zero_vector (s2z)"
                )
                if coupled
                else (
                    f"Keep centered parameterization (strong data precision, lambda={lam_g:.2f})"
                    if hierarchical
                    else f"Use centered parameterization (strong data precision, lambda={lam_g:.2f})"
                )
            )
        centering_list.append(
            CenteringAdvice(
                group_name=bname,
                stan_block=sblock,
                size=len(bidxs),
                lambda_weight=lam_g,
                classification=cls,
                median_conditional_sd=float(np.median(cond_sd[bidxs])),
                prior_sd=float(np.median(prior_vec)),
                max_rho=float(np.max(ridge_ratios[bidxs])),
                s2z_coupled=coupled,
                recommendation=rec,
                prior_sd_source=(
                    "explicit" if explicit_prior else ("stan_source" if src_prior is not None else "unit_default")
                ),
                scale_parent=parent_nm,
                likelihood_precision=lik_precision,
                reliable=centering_reliable,
                element_likelihood_precisions=tuple(float(v) for v in elem_precision),
                lambda_range=lam_range,
                heterogeneous=heterogeneous,
            )
        )

    # Funnel parent -> child coupling map.
    funnel_list: list[FunnelCoupling] = []
    for pc in parent_couplings:
        p_idx = int(pc["parent_index"])
        c_idxs = tuple(int(c) for c in pc.get("children", ()))
        c_blocks = tuple(dict.fromkeys(idx_to_block.get(c, f"x[{c}]") for c in c_idxs))
        slope = float(pc.get("log_scale_slope", 0.0))
        sign_str = "positive" if slope >= 0.0 else "negative"
        funnel_list.append(
            FunnelCoupling(
                parent_index=p_idx,
                parent_name=names[p_idx] if 0 <= p_idx < d else f"x[{p_idx}]",
                num_children=len(c_idxs),
                children_indices=c_idxs,
                children_blocks=c_blocks,
                mean_r2=float(pc.get("mean_r2", 0.0)),
                max_r2=float(pc.get("max_r2", 0.0)),
                log_scale_slope=slope,
                slope_sign=sign_str,
            )
        )

    # Per-block score-residual breakdown.
    block_diags: list[BlockDiagnostic] = []
    for bname, sblock, bidxs in raw_blocks:
        g_ms = float(np.mean(gauss_res[bidxs]))
        t_ms = float(np.mean(trans_res[bidxs]))
        if g_ms < 0.05:
            shape = "gaussian"
        elif g_ms < 0.35:
            shape = "mild_nongaussian"
        else:
            shape = "skewed_or_funnel"
        block_diags.append(
            BlockDiagnostic(
                block_name=bname,
                stan_block=sblock,
                size=len(bidxs),
                indices=tuple(bidxs),
                max_rho=float(np.max(ridge_ratios[bidxs])),
                median_rho=float(np.median(ridge_ratios[bidxs])),
                score_residual_ms=g_ms,
                transport_residual_ms=t_ms,
                shape_class=shape,
                lambda_weight=lambda_by_block.get(bname),
            )
        )

    mean_vec = np.asarray(mean, dtype=np.float64).reshape(d) if mean is not None else np.zeros(d, dtype=np.float64)
    k_hat_val = float(psis.get("k_hat", float("inf")))
    nonlinear_findings = _detect_nonlinear_couplings(
        names=names,
        raw_blocks=raw_blocks,
        mean_vec=mean_vec,
        diag=diag,
        dirs=dirs,
        mults=mults,
        marg_sd=marg_sd,
        cond_sd=cond_sd,
        gauss_res=gauss_res,
        trans_res=trans_res,
        psis_k_hat=k_hat_val,
        parent_set=parent_set,
        constraint_specs=constraint_specs,
        proposal_draws=proposal_draws,
    )

    reparam_tricks = _detect_reparameterization_tricks(
        names=names,
        raw_blocks=raw_blocks,
        block_diags=block_diags,
        s2z_findings=s2z_findings,
        centering_list=centering_list,
        funnel_list=funnel_list,
        nonlinear_findings=nonlinear_findings,
        ridge_ratios=ridge_ratios,
        gauss_res=gauss_res,
        psis_k_hat=k_hat_val,
        constraint_specs=constraint_specs,
        proposal_draws=proposal_draws,
        stan_source=stan_source,
    )

    return PosteriorInsights(
        dimension=d,
        basis_rank=r_basis,
        transport_kind=transport_kind,
        psis_k_hat=k_hat_val,
        psis_ess_fraction=float(psis.get("ess_fraction", 0.0)),
        parameter_names=names,
        marginal_scales=marg_sd,
        conditional_scales=cond_sd,
        ridge_ratios=ridge_ratios,
        score_residual_ms=gauss_res,
        s2z_ridges=tuple(s2z_findings),
        centering_weights=tuple(centering_list),
        funnel_couplings=tuple(funnel_list),
        block_diagnostics=tuple(block_diags),
        nonlinear_couplings=nonlinear_findings,
        reparameterizations=reparam_tricks,
    )
