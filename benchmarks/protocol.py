"""Timing, moment checks, and multi-baseline comparisons against CmdStan 2.40.0."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import tempfile
import time
import warnings
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from statistics import median

import numpy as np
from arviz_stats.base import array_stats as stats

from weftmc import StanTarget, sample

CHAINS, DRAWS, WARMUP = 4, 2000, 1000
PATHFINDER_WARMUP = 500
STAN_BASELINES = ("stan_dense", "stan_pathfinder_dense", "stan_diag")


def json_safe(value):
    """Strict JSON: undefined quantities are null, never silently zero."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(json_safe(value), f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(f.name, path)


def flat_to_stan_json(names: list[str], values: np.ndarray) -> dict:
    """Convert a flat constrained parameter vector into a Stan init JSON dictionary."""
    grouped: dict[str, list[tuple[tuple[int, ...], float]]] = defaultdict(list)
    for name, val in zip(names, values, strict=True):
        parts = name.split(".")
        base = parts[0]
        idx = tuple(int(p) - 1 for p in parts[1:])
        grouped[base].append((idx, float(val)))
    out = {}
    for base, items in grouped.items():
        if items[0][0] == ():
            out[base] = items[0][1]
        else:
            ndim = len(items[0][0])
            shape = tuple(max(idx[d] for idx, _ in items) + 1 for d in range(ndim))
            arr = np.empty(shape, dtype=float)
            for idx, val in items:
                arr[idx] = val
            out[base] = arr.tolist()
    return out


def _regularized_inv_metric(unconstrained_draws: np.ndarray) -> np.ndarray:
    d = unconstrained_draws.shape[1]
    if len(unconstrained_draws) < 4:
        return np.eye(d, dtype=float)
    if d == 1:
        var = float(np.var(unconstrained_draws[:, 0], ddof=1))
        var = var if np.isfinite(var) and var > 1e-6 else 1.0
        return np.array([[var]], dtype=float)
    cov = np.cov(unconstrained_draws.T, ddof=1)
    if not np.isfinite(cov).all():
        return np.eye(d, dtype=float)
    diag = np.maximum(np.diag(cov), 1e-4)
    cov = 0.95 * cov + 0.05 * np.diag(diag)
    cov = 0.5 * (cov + cov.T)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.clip(vals, 1e-6, 1e6)
    reg = (vecs * vals) @ vecs.T
    return 0.5 * (reg + reg.T)


def run_candidate(model, x, data, seed, folder, batch):
    start = time.perf_counter()
    target = StanTarget(model["library"], str(data), batch=batch)
    # threads=1: the benchmark library is built without STAN_THREADS, so it must never be
    # evaluated concurrently, whatever the environment says.
    native, info = sample(target, x, draws=DRAWS, seed=seed, batch=batch, threads=1)
    output = np.stack(
        [target.transform(a, outputs=True, seed=seed + chain) for chain, a in enumerate(native)]
    )
    names = target.model.param_names(include_tp=True, include_gq=True)
    for c, chain in enumerate(output, 1):
        rc = batch.write_draws_csv(
            os.fsencode(folder / f"chain-{c}.csv"),
            ",".join(names).encode(),
            len(chain),
            len(names),
            chain,
        )
        if rc:
            raise OSError("Could not write constrained draws")
    elapsed = time.perf_counter() - start
    count = target.model.param_num()
    np.save(folder / "native.npy", native)
    total_evals = int(target.score_calls + target.lp_calls)
    return (
        native,
        output[..., :count],
        dict(
            seconds=elapsed,
            wall_seconds=elapsed,
            output_names=names,
            log_density_calls=int(target.lp_calls),
            gradient_calls=int(target.score_calls),
            total_evaluations=total_evals,
            invalid_pilot_evaluations=int(target.invalid_pilot),
            pilot=info,
        ),
    )


def _parse_stan_chains(folder, adapter, names):
    elapsed = 0.0
    timing, values, hmc_stats = [], [], []
    for chain in range(1, CHAINS + 1):
        path = folder / f"chain-{chain}.csv"
        lines = path.read_text().splitlines()
        clock = [
            float(m.group(1))
            for line in lines
            if (m := re.search(r"([\d.eE+-]+) seconds \(Total\)", line))
        ]
        if len(clock) != 1 or clock[0] <= 0:
            raise ValueError(f"Missing native CmdStan timer in {path}")
        elapsed += clock[0]
        timing.extend(clock)
        rows = csv.reader(line for line in lines if line and not line.startswith("#"))
        header = next(rows)
        a = np.array(list(rows), dtype=float)
        if a.shape != (DRAWS, len(header)):
            raise ValueError(f"Invalid draw count in {path}")
        values.append(a[:, [header.index(n) for n in names]])
        energy = a[:, header.index("energy__")]
        var_e = float(np.var(energy))
        bfmi = float(np.mean(np.diff(energy) ** 2) / var_e) if var_e > 0 else 0.0
        hmc_stats.append(
            dict(
                divergences=int(a[:, header.index("divergent__")].sum()),
                max_depth_fraction=float(np.mean(a[:, header.index("treedepth__")] >= 10)),
                bfmi=bfmi,
            )
        )
    physical = np.stack(values)
    native = adapter.transform(physical, inverse=True)
    return native, physical, elapsed, timing, hmc_stats


def run_stan(model, x, data, seed, folder, adapter, names, *, mode="stan_dense"):
    if mode not in STAN_BASELINES:
        raise ValueError(f"Unsupported Stan baseline mode: {mode}")

    metric = "diag_e" if mode == "stan_diag" else "dense_e"
    began = time.perf_counter()
    pf_seconds = 0.0
    pf_failed = False

    if mode == "stan_pathfinder_dense":
        pf_csv = folder / "pathfinder.csv"
        pf_cmd = [
            model["executable"],
            "pathfinder",
            "num_paths=4",
            "num_draws=1000",
            "num_psis_draws=1000",
            "psis_resample=1",
            "data",
            f"file={data}",
            "random",
            f"seed={seed}",
            "output",
            f"file={pf_csv}",
            "sig_figs=15",
            "refresh=0",
        ]
        save(folder / "command-pathfinder.json", pf_cmd)
        pf_start = time.perf_counter()
        with (folder / "pathfinder.log").open("w") as log:
            proc = subprocess.run(pf_cmd, stdout=log, stderr=subprocess.STDOUT, timeout=300)
        pf_wall = time.perf_counter() - pf_start

        if proc.returncode == 0 and pf_csv.exists():
            pf_lines = pf_csv.read_text().splitlines()
            pf_clock = [
                float(m.group(1))
                for line in pf_lines
                if (m := re.search(r"([\d.eE+-]+) seconds \(Total\)", line))
            ]
            # CmdStan prints 0.000000 for sub-millisecond Pathfinder runs; floor at wall time if zero.
            pf_seconds = pf_clock[0] if pf_clock and pf_clock[0] > 0 else pf_wall
            pf_rows = csv.reader(line for line in pf_lines if line and not line.startswith("#"))
            pf_header = next(pf_rows)
            pf_arr = np.array(list(pf_rows), dtype=float)
            pf_phys = pf_arr[:, [pf_header.index(n) for n in names]]
            pf_unc = adapter.transform(pf_phys, inverse=True)
            inv_metric = _regularized_inv_metric(pf_unc)
            save(folder / "inv_metric.json", {"inv_metric": inv_metric.tolist()})
            pf_inits_phys = adapter.transform(pf_unc[:CHAINS])
            for chain in range(1, CHAINS + 1):
                save(folder / f"pf-init-{chain}.json", flat_to_stan_json(names, pf_inits_phys[chain - 1]))
        else:
            pf_failed = True
            pf_seconds = pf_wall
            d = adapter.dimension
            save(folder / "inv_metric.json", {"inv_metric": np.eye(d).tolist()})
            for chain in range(1, CHAINS + 1):
                src = (folder.parent / f"init-{chain}.json").read_text()
                (folder / f"pf-init-{chain}.json").write_text(src)

        for chain in range(1, CHAINS + 1):
            path = folder / f"chain-{chain}.csv"
            command = [
                model["executable"],
                f"id={chain}",
                "sample",
                f"num_samples={DRAWS}",
                f"num_warmup={PATHFINDER_WARMUP}",
                "adapt",
                "delta=0.8",
                "algorithm=hmc",
                "engine=nuts",
                "max_depth=10",
                "metric=dense_e",
                f"metric_file={folder / 'inv_metric.json'}",
                "data",
                f"file={data}",
                f"init={folder / f'pf-init-{chain}.json'}",
                "random",
                f"seed={seed}",
                "output",
                f"file={path}",
                "sig_figs=15",
                "refresh=0",
            ]
            with (folder / f"chain-{chain}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
            save(folder / f"command-{chain}.json", command)
    else:
        for chain in range(1, CHAINS + 1):
            path = folder / f"chain-{chain}.csv"
            command = [
                model["executable"],
                f"id={chain}",
                "sample",
                f"num_samples={DRAWS}",
                f"num_warmup={WARMUP}",
                "adapt",
                "delta=0.8",
                "algorithm=hmc",
                "engine=nuts",
                "max_depth=10",
                f"metric={metric}",
                "data",
                f"file={data}",
                f"init={folder.parent / f'init-{chain}.json'}",
                "random",
                f"seed={seed}",
                "output",
                f"file={path}",
                "sig_figs=15",
                "refresh=0",
            ]
            with (folder / f"chain-{chain}.log").open("w") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
            save(folder / f"command-{chain}.json", command)

    outer = time.perf_counter() - began
    native, physical, hmc_seconds, timing, hmc_stats = _parse_stan_chains(folder, adapter, names)
    total_seconds = pf_seconds + hmc_seconds
    meta = dict(
        mode=mode,
        metric=metric,
        seconds=total_seconds,
        hmc_seconds=hmc_seconds,
        pathfinder_seconds=pf_seconds if mode == "stan_pathfinder_dense" else None,
        pathfinder_failed=pf_failed if mode == "stan_pathfinder_dense" else None,
        wall_seconds=outer,
        chain_seconds=timing,
        hmc=hmc_stats,
    )
    return native, physical, meta


def candidate_diagnostic_failures(pilot_info: dict) -> list[str]:
    failures = []
    if pilot_info.get("production_kernel") in ("nuts", "gist"):
        chains = (
            pilot_info.get("nuts_chains", [])
            if pilot_info.get("production_kernel") == "nuts"
            else pilot_info.get("gist_chains", [])
        )
        if any(h.get("flagged") for h in chains):
            failures.append("warmup_flagged")
        if any(h.get("depth_cap_fraction", 0.0) > 0.01 for h in chains):
            failures.append("max_depth")
        if any(h.get("bfmi") is None or not (h["bfmi"] >= 0.3) for h in chains):
            failures.append("bfmi")
        # A reflected leapfrog step (non-finite position, potential, gradient or energy) is the
        # non-finite subset of what CmdStan counts as a divergent transition. CmdStan arms fail on
        # any divergence, so the WeftMC arm fails on any retained reflected step.
        if any(int(h.get("retained_numerical_failures", 0) or 0) > 0 for h in chains):
            failures.append("numerical_failures")
    return failures


def summarize(directory, panel, seeds, arms=("weftmc", *STAN_BASELINES)):
    stan_arms = [a for a in arms if a != "weftmc"]
    primary_baseline = "stan_dense" if "stan_dense" in stan_arms else stan_arms[0]
    cases = {}
    by_baseline_wins = {b: 0 for b in stan_arms}
    kernel_counts = {"variational_mtm": 0, "nuts": 0, "gist": 0}

    for case in panel:
        repetitions = []
        per_baseline_case_pass = {b: [] for b in stan_arms}
        for seed in seeds:
            row = {}
            for arm in arms:
                path = directory / case / str(seed) / arm / "result.json"
                if path.exists():
                    r = json.loads(path.read_text())
                    entry = {
                        k: r.get(k)
                        for k in (
                            "status",
                            "seconds",
                            "wall_seconds",
                            "passed",
                            "min_ess",
                            "max_rhat",
                            "max_reference_z",
                            "failed",
                            "ess_per_second",
                            "ess_per_gradient",
                            "ess_per_eval",
                            "production_kernel",
                            "error",
                        )
                    }
                    row[arm] = entry
            cand = row.get("weftmc")
            if cand and cand.get("production_kernel") in kernel_counts:
                kernel_counts[cand["production_kernel"]] += 1

            comparisons = {}
            for b in stan_arms:
                base = row.get(b)
                if cand and base:
                    complete = cand["status"] == "ok" and base["status"] == "ok"
                    win = bool(
                        complete
                        and cand["passed"]
                        and cand["ess_per_second"] is not None
                        and base["ess_per_second"] is not None
                        and cand["ess_per_second"] > base["ess_per_second"]
                    )
                    ratio = (
                        cand["ess_per_second"] / base["ess_per_second"]
                        if complete and base["ess_per_second"] and base["ess_per_second"] > 0
                        else None
                    )
                    comparisons[b] = dict(win=win, ess_per_second_ratio=ratio)
                    per_baseline_case_pass[b].append(win)
            row["comparisons"] = comparisons
            if primary_baseline in comparisons:
                row["win"] = comparisons[primary_baseline]["win"]
                row["ratio"] = comparisons[primary_baseline]["ess_per_second_ratio"]
            repetitions.append(row)

        case_wins_by_baseline = {
            b: bool(vals and all(vals) and len(vals) == len(seeds))
            for b, vals in per_baseline_case_pass.items()
        }
        for b, won in case_wins_by_baseline.items():
            if won:
                by_baseline_wins[b] += 1
        cases[case] = dict(
            win=case_wins_by_baseline.get(primary_baseline, False),
            wins_by_baseline=case_wins_by_baseline,
            repetitions=repetitions,
        )

    ratios_by_baseline = {}
    for b in stan_arms:
        vals = [
            rep["comparisons"][b]["ess_per_second_ratio"]
            for c in cases.values()
            for rep in c["repetitions"]
            if b in rep.get("comparisons", {})
            and rep["comparisons"][b]["ess_per_second_ratio"] is not None
        ]
        ratios_by_baseline[b] = median(vals) if vals else None

    report = dict(
        primary_baseline=primary_baseline,
        wins=by_baseline_wins.get(primary_baseline, 0),
        wins_by_baseline=by_baseline_wins,
        median_ess_per_second_ratio_by_baseline=ratios_by_baseline,
        weftmc_kernel_counts=kernel_counts,
        denominator=len(panel),
        cases=cases,
    )
    save(directory / "summary.json", report)
    return report


def bracket(name):
    base, *indices = name.split(".")
    return base + "[" + ",".join(indices) + "]" if indices else base


def assess_target(target, native, physical, names, reference, diagnostic_only=()):
    """Score published transformed coordinates and check every physical parameter."""
    if not diagnostic_only:
        return assess(native, physical, names, reference)
    param_names = [bracket(n) for n in names]
    if set(diagnostic_only) != set(param_names) - set(reference):
        raise ValueError("Unreferenced physical parameters differ from the registration")
    transformed_names = target.model.param_names(include_tp=True)
    required = set(reference) - set(param_names)
    indices = [i for i, n in enumerate(transformed_names) if bracket(n) in required]
    if {bracket(transformed_names[i]) for i in indices} != required:
        raise ValueError("Published coordinates are missing from the model")
    transformed = target.transform(native, outputs=True)[..., indices]
    values = np.concatenate((physical, transformed), axis=-1)
    coords = [*names, *(transformed_names[i] for i in indices)]
    return assess(native, values, coords, reference, diagnostic_only)


def assess(native, constrained, names, reference, diagnostic_only=()):
    if native.shape[:2] != (4, 2000) or constrained.shape != (4, 2000, len(names)):
        raise ValueError("Incomplete retained ensemble")
    series = {bracket(name): constrained[..., i] for i, name in enumerate(names)}
    if set(series) != set(reference) | set(diagnostic_only) or set(reference) & set(diagnostic_only):
        raise ValueError("Compiled parameter names differ from the registered moments")
    refs = {k: [(m["mean"], m["mcse"]) for m in moments] for k, moments in reference.items()}

    details = {}
    for name, values in series.items():
        v = np.ascontiguousarray(values, dtype=float)
        row = {"mean": float(v.mean()), "checks": [], "passed": False}
        details[name] = row
        if not np.isfinite(v).all() or np.any(np.all(v == v[:, :1], axis=1)):
            row.update(reason="nonfinite or constant chain", bulk=0.0, tail=0.0, rhat=None)
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ess_values = v
            if name in diagnostic_only:
                scaled = v / np.max(np.abs(v))
                centered = scaled - np.median(scaled)
                ess_values = centered / np.max(np.abs(centered))
            row.update(
                bulk=float(stats.ess(ess_values, method="bulk")),
                tail=float(stats.ess(ess_values, method="tail", prob=(0.05, 0.95))),
                rhat=float(stats.rhat(v, method="rank")),
            )
            for power, (truth, se) in enumerate(refs.get(name, []), 1):
                observed = v if power == 1 else v * v
                mcse = float(stats.mcse(observed, method="mean"))
                error = abs(observed.mean() - truth) / np.hypot(mcse, se)
                row["checks"].append(
                    dict(
                        moment=power,
                        observed=float(observed.mean()),
                        reference=float(truth),
                        mcse=mcse,
                        reference_mcse=se,
                        z=float(error),
                    )
                )
        row["passed"] = (
            row["rhat"] <= 1.01
            and row["bulk"] >= 400
            and row["tail"] >= 400
            and all(c["z"] <= 4 for c in row["checks"])
        )
    minimum = min(
        min(row["bulk"], row["tail"]) if np.isfinite([row["bulk"], row["tail"]]).all() else 0.0
        for row in details.values()
    )
    errors = [c["z"] for row in details.values() for c in row["checks"]]
    finite_rhat = [row["rhat"] for row in details.values() if row["rhat"] is not None]
    return dict(
        passed=all(row["passed"] for row in details.values()),
        min_ess=minimum,
        max_rhat=max(finite_rhat, default=None),
        max_reference_z=max(errors, default=None),
        failed=[name for name, row in details.items() if not row["passed"]],
        details=details,
    )
