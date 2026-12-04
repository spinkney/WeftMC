"""Report timings, gradient efficiency, and total evaluation efficiency across baselines."""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

from .gradient_replay import draw_record, read
from .protocol import STAN_BASELINES
from .run import PANELS, sha


def original_timers(path):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        text = stream.read().decode("ascii")
    phases = {}
    for name in ("Warm-up", "Sampling", "Total"):
        (value,) = re.findall(r"([\d.eE+-]+) seconds \(" + name + r"\)", text)
        phases[name] = float(value)
    return phases


def arm_result(archive, replays, case, seed, arm, audited, expected):
    folder = archive / case / str(seed) / arm
    result_path = folder / "result.json"
    result = read(result_path)
    for key in ("status", "passed", "min_ess", "seconds", "ess_per_second"):
        if result.get(key) != expected.get(key):
            raise ValueError(f"{case}/{seed}/{arm}: archived result differs from summary")
    if result["status"] != "ok":
        return dict(
            status=result["status"],
            qualified=False,
            original_result_sha256=sha(result_path),
            seconds=None,
            wall_seconds=None,
            min_ess=None,
            gradients=None,
            density_only=None,
            total_evaluations=None,
            ess_per_gradient=None,
            ess_per_eval=None,
            ess_per_second=None,
        )
    seconds, ess = result["seconds"], result["min_ess"]
    if seconds <= 0 or not math.isclose(ess / seconds, result["ess_per_second"], rel_tol=1e-12):
        raise ValueError("Invalid ESS or timer")

    detail = {}
    if arm == "weftmc":
        grad = result["gradient_calls"]
        density = result["log_density_calls"]
        detail["production_kernel"] = result["pilot"]["production_kernel"]
        for chain in range(1, 5):
            saved = folder / f"chain-{chain}.csv"
            if sha(saved) != audited["raw_chain_sha256"][str(saved.relative_to(archive))]:
                raise ValueError(f"Original chain hash differs: {saved}")
    else:
        chains, timers = [], []
        pf_grad = pf_density = 0
        if arm == "stan_pathfinder_dense":
            pf_replay = read(replays / case / str(seed) / arm / "pathfinder.json")
            pf_grad = int(pf_replay["gradients"])
            pf_density = int(pf_replay["density_only"])
        for chain in range(1, 5):
            saved = folder / f"chain-{chain}.csv"
            if sha(saved) != audited["raw_chain_sha256"][str(saved.relative_to(archive))]:
                raise ValueError(f"Original chain hash differs: {saved}")
            path = replays / case / str(seed) / arm / saved.name
            count = read(path.with_suffix(".json"))
            archived_rows = draw_record(saved)
            if draw_record(path) != archived_rows or any(
                count[k] != v for k, v in archived_rows.items()
            ):
                raise ValueError(f"Counted replay differs from original draws: {saved}")
            matches = re.findall(
                r"^WEFTMC_MODEL_CALLS (\d+) (\d+)$", path.with_suffix(".log").read_text(), re.M
            )
            if (
                matches != [(str(count["gradients"]), str(count["density_only"]))]
                or count["retained_gradients"] != count["leapfrogs"] + count["rows"]
                or count["initialization_and_warmup_gradients"] + count["retained_gradients"]
                != count["gradients"]
            ):
                raise ValueError(f"Inconsistent gradient counter: {path}")
            timers.append(original_timers(saved))
            chains.append(count)
        pf_time = result.get("pathfinder_seconds") or 0.0
        if not math.isclose(pf_time + sum(t["Total"] for t in timers), seconds, rel_tol=1e-12):
            raise ValueError(f"Stan timer differs for {case}/{seed}/{arm}")
        grad = pf_grad + sum(c["gradients"] for c in chains)
        density = pf_density + sum(c["density_only"] for c in chains)
        detail.update(
            chains=chains,
            pathfinder_gradients=pf_grad if arm == "stan_pathfinder_dense" else None,
            pathfinder_density_only=pf_density if arm == "stan_pathfinder_dense" else None,
            warmup_seconds=sum(t["Warm-up"] for t in timers),
            sampling_seconds=sum(t["Sampling"] for t in timers),
        )
    if grad <= 0 or density < 0:
        raise ValueError(f"Invalid evaluation counts for {case}/{seed}/{arm}")
    total_evals = grad + density
    return dict(
        status="ok",
        qualified=result["passed"],
        original_result_sha256=sha(result_path),
        seconds=seconds,
        wall_seconds=result["wall_seconds"],
        min_ess=ess,
        gradients=grad,
        density_only=density,
        total_evaluations=total_evals,
        ess_per_gradient=ess / grad,
        ess_per_eval=ess / total_evals,
        ess_per_second=result["ess_per_second"],
        **detail,
    )


def _summarize_values(values):
    if not values:
        return None
    return dict(
        count=len(values),
        gradient_calls=sum(a["gradients"] for a in values),
        density_only_calls=sum(a["density_only"] for a in values),
        total_evaluations=sum(a["total_evaluations"] for a in values),
        total_seconds=sum(a["seconds"] for a in values),
        total_wall_seconds=sum(a["wall_seconds"] for a in values),
        median_seconds=median(a["seconds"] for a in values),
        median_min_ess=median(a["min_ess"] for a in values),
        median_ess_per_gradient=median(a["ess_per_gradient"] for a in values),
        median_ess_per_eval=median(a["ess_per_eval"] for a in values),
        median_ess_per_second=median(a["ess_per_second"] for a in values),
    )


def report(archive, replays):
    manifest = read(archive / "manifest.json")
    panel = manifest["panel"] if isinstance(manifest["panel"], str) else "families"
    design = read(PANELS[panel])
    audited, score = read(archive / "audit.json"), read(archive / "summary.json")
    arms = manifest.get("arms", ["weftmc", *STAN_BASELINES])
    primary_baseline = score.get("primary_baseline", "stan_dense")

    cases, completed_groups = {}, []
    for case in manifest["models"]:
        result = score["cases"][case]
        if result["win"] != audited["verified_wins"][case]:
            raise ValueError(f"Audit decision mismatch: {case}")
        by_seed = {}
        for seed, row in zip(design["seeds"], result["repetitions"], strict=True):
            group = {
                arm: arm_result(archive, replays, case, seed, arm, audited, row[arm])
                for arm in arms
            }
            if all(a["status"] == "ok" for a in group.values()):
                completed_groups.append(group)
            by_seed[seed] = group
        cases[case] = dict(
            win_vs_primary=result["win"],
            wins_by_baseline=result["wins_by_baseline"],
            by_seed=by_seed,
        )

    totals = {arm: _summarize_values([g[arm] for g in completed_groups]) for arm in arms}
    weft_vals = [g["weftmc"] for g in completed_groups]
    stratified = {
        k: _summarize_values([v for v in weft_vals if v.get("production_kernel") == k])
        for k in ("variational_mtm", "nuts")
    }

    return dict(
        panel=panel,
        primary_baseline=primary_baseline,
        arms=arms,
        seeds=design["seeds"],
        original_audit_sha256=sha(archive / "audit.json"),
        original_summary_sha256=sha(archive / "summary.json"),
        n_completed=len(completed_groups),
        run_statistics=totals,
        weftmc_by_kernel=stratified,
        cases=cases,
    )


def fmt(x):
    return "—" if x is None else f"{x:.4g}"


def table(data):
    base = data["primary_baseline"]
    rows = [
        f"| Posterior | Seed | Kernel | WeftMC ESS/eval | WeftMC ESS/grad | {base} ESS/grad | WeftMC s | {base} s | ESS/s ratio |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case, case_result in data["cases"].items():
        for index, (seed, group) in enumerate(case_result["by_seed"].items()):
            w, s = group["weftmc"], group[base]
            ratio = (
                w["ess_per_second"] / s["ess_per_second"]
                if s["ess_per_second"] and w["status"] == "ok"
                else None
            )
            mark = "‡" if w["status"] == "ok" and not w["qualified"] else ""
            mark += "†" if s["status"] == "ok" and not s["qualified"] else ""
            label = f"`{case}`" if index == 0 else ""
            kern = w.get("production_kernel", "—")
            rows.append(
                f"| {label} | {seed} | {kern} | {fmt(w['ess_per_eval'])} | {fmt(w['ess_per_gradient'])} "
                f"| {fmt(s['ess_per_gradient'])} | {fmt(w['seconds'])} | {fmt(s['seconds'])} | {fmt(ratio)}{mark} |"
            )
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replays", type=Path)
    parser.add_argument("--table", action="store_true", help="Print a Markdown table instead of JSON")
    args = parser.parse_args()
    result = report(args.archive.resolve(), args.replays.resolve())
    print(table(result) if args.table else json.dumps(result, indent=2, allow_nan=False))
