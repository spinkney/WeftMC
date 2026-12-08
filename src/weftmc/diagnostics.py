"""Reliability thresholds, sampler health summaries, and the warning category WeftMC raises for them."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import warnings


class WeftDiagnosticWarning(UserWarning):
    """A returned result failed a reliability check.

    The checks are PSIS k-hat, reflected steps, E-BFMI, tree depth, and rejected proposals.
    """


# Vehtari, Simpson, Gelman, Yao and Gabry (2024, JMLR 25(72)): PSIS estimates are not reliable at
# practical sample sizes once the Pareto shape estimate exceeds 0.7.
PSIS_K_HAT_RELIABLE = 0.7
# Trajectory health thresholds, shared with the qualification rules in benchmarks/protocol.py.
MIN_BFMI = 0.3
MAX_DEPTH_CAP_FRACTION = 0.01
# The PSIS gate admits the multiple-try kernel only if none of its 1,024 draws from the proposal
# fails to evaluate, which excludes failure rates much above 1 in 1,000 (a rate of 0.3% passes the
# gate 5% of the time). A production rate above that means the gate was bypassed (kernel="mtm") or
# its sample was unlucky.
MAX_REJECTED_PROPOSAL_FRACTION = 1.0e-3


def psis_is_reliable(psis: Mapping) -> bool:
    """True when a PSIS record is valid with a finite k-hat at or below ``PSIS_K_HAT_RELIABLE``."""
    k_hat = psis.get("k_hat", float("inf"))
    try:
        k_val = float(k_hat)
    except (TypeError, ValueError):
        return False
    return bool(psis.get("valid", False)) and math.isfinite(k_val) and k_val <= PSIS_K_HAT_RELIABLE


def _finite(value) -> float | None:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def trajectory_health(
    chains: Sequence[Mapping],
    *,
    kernel: str = "nuts",
    pooled_bfmi: float | None = None,
    pooled: bool = False,
) -> dict:
    """Summarize per-chain trajectory diagnostics from the native NUTS or GIST kernels.

    ``reflected_steps`` counts retained leapfrog steps that produced a non-finite position, potential,
    gradient or energy and were completed by momentum reflection (``retained_numerical_failures``).
    These are the non-finite subset of what CmdStan reports as divergent transitions.

    With ``pooled=True`` (short-chain ensembles) E-BFMI and the depth-cap fraction are taken over all
    chains together, because 50-draw chains are too short for per-chain values to mean anything.
    """
    chains = [c for c in chains if isinstance(c, Mapping)]
    reflected = [int(c.get("retained_numerical_failures", 0) or 0) for c in chains]
    warmup_reflected = [int(c.get("warmup_numerical_failures", 0) or 0) for c in chains]
    bfmis = [b for b in (_finite(c.get("bfmi")) for c in chains) if b is not None]
    cap_fracs = [f for f in (_finite(c.get("depth_cap_fraction")) for c in chains) if f is not None]
    cap_hits = [int(c.get("depth_cap_hits", 0) or 0) for c in chains]

    min_bfmi = min(bfmis) if bfmis else None
    depth_cap_fraction = max(cap_fracs) if cap_fracs else 0.0
    if pooled:
        pooled_val = _finite(pooled_bfmi)
        if pooled_val is not None:
            min_bfmi = pooled_val
        depth_cap_fraction = (sum(cap_fracs) / len(cap_fracs)) if cap_fracs else 0.0

    health = {
        "kernel": kernel,
        "chains": len(chains),
        "pooled": bool(pooled),
        "reflected_steps": int(sum(reflected)),
        "reflected_chains": int(sum(1 for r in reflected if r > 0)),
        "warmup_reflected_steps": int(sum(warmup_reflected)),
        "min_bfmi": min_bfmi,
        "depth_cap_fraction": float(depth_cap_fraction),
        "depth_cap_hits": int(sum(cap_hits)),
        "flagged_chains": int(sum(1 for c in chains if c.get("flagged"))),
    }
    health["problems"] = trajectory_problems(health)
    return health


def trajectory_problems(health: Mapping) -> list[str]:
    """Plain-language list of the trajectory checks a run failed; empty when it passed all of them."""
    problems: list[str] = []
    n_chains = int(health.get("chains", 0))
    reflected = int(health.get("reflected_steps", 0))
    if reflected > 0:
        problems.append(
            f"{reflected} retained leapfrog step(s) hit a non-finite value and were reflected "
            f"({int(health.get('reflected_chains', 0))} of {n_chains} chains); "
            "CmdStan would report these as divergent transitions"
        )
    min_bfmi = health.get("min_bfmi")
    if min_bfmi is not None and min_bfmi < MIN_BFMI:
        scope = "pooled E-BFMI" if health.get("pooled") else "lowest per-chain E-BFMI"
        problems.append(f"{scope} is {min_bfmi:.2f}, below {MIN_BFMI:.2f}")
    cap = float(health.get("depth_cap_fraction", 0.0) or 0.0)
    if cap > MAX_DEPTH_CAP_FRACTION:
        scope = "of all transitions" if health.get("pooled") else "of transitions in the worst chain"
        problems.append(f"{100.0 * cap:.1f}% {scope} stopped at the tree-depth cap")
    flagged = int(health.get("flagged_chains", 0))
    if flagged > 0:
        problems.append(f"warmup readiness was flagged in {flagged} of {n_chains} chains")
    return problems


def proposal_health(proposals: int | None, rejected: int | None, *, chains: int = 0) -> dict | None:
    """Health record of a multiple-try Metropolis run, or ``None`` when every proposal evaluated.

    ``rejected_proposals`` counts independence proposals, warmup included, whose log density was not
    finite: the target threw, overflowed, or returned -inf there. They carry zero weight and are never
    selected. A few in tens of thousands are far-tail draws from the proposal's Student-t component
    and cost nothing; a rate above ``MAX_REJECTED_PROPOSAL_FRACTION`` is reported as a problem.
    """
    n_rejected = int(rejected or 0)
    if n_rejected <= 0:
        return None
    n_total = int(proposals or 0)
    fraction = (n_rejected / n_total) if n_total > 0 else float("nan")
    problems: list[str] = []
    if n_total > 0 and fraction > MAX_REJECTED_PROPOSAL_FRACTION:
        problems.append(
            f"{n_rejected} of {n_total} proposals ({100.0 * fraction:.2f}%) had no finite log density and were "
            f"rejected, more than the {100.0 * MAX_REJECTED_PROPOSAL_FRACTION:.1f}% the PSIS gate (no failure in "
            "1,024 draws) is sized to exclude; the proposal reaches where the model cannot be evaluated"
        )
    return {
        "kernel": "variational_mtm",
        "chains": int(chains),
        "proposals": n_total,
        "rejected_proposals": n_rejected,
        "rejected_fraction": fraction,
        "problems": problems,
    }


def format_trajectory_health(health: Mapping) -> str:
    """One-line health record for summary headers."""
    if "rejected_proposals" in health:
        return f"rejected_proposals={int(health['rejected_proposals'])} of {int(health.get('proposals', 0))}"
    bfmi = health.get("min_bfmi")
    bfmi_txt = f"{bfmi:.2f}" if bfmi is not None else "n/a"
    label = "E-BFMI" if health.get("pooled") else "min E-BFMI"
    return (
        f"reflected_steps={int(health.get('reflected_steps', 0))}, {label}={bfmi_txt}, "
        f"depth_cap={100.0 * float(health.get('depth_cap_fraction', 0.0) or 0.0):.1f}%, "
        f"flagged_chains={int(health.get('flagged_chains', 0))}"
    )


def warn_diagnostic(message: str, *, stacklevel: int = 2) -> None:
    """Raise a ``WeftDiagnosticWarning`` attributed to the caller's caller by default."""
    warnings.warn(message, WeftDiagnosticWarning, stacklevel=stacklevel + 1)
