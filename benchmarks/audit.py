"""Recompute registered case decisions and diagnostics from retained chain files."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from weftmc import StanTarget
from weftmc._native import library_path
from weftmc.bridge import load_batch
from .protocol import STAN_BASELINES, assess_target, candidate_diagnostic_failures, save
from .run import HERE, PANELS, sha


def read_draws(path, expected_rows=2000):
    text = path.read_text()
    lines = [s for s in text.splitlines() if s and not s.startswith("#")]
    names = lines[0].split(",")
    values = np.loadtxt(lines[1:], delimiter=",", ndmin=2)
    if expected_rows is not None and values.shape != (expected_rows, len(names)):
        raise AssertionError(f"Wrong draw count or columns in {path}")
    return text, names, values


def check_serialized_density(model, target, data, physical, native, expected, saved):
    """Resolve an lp__ discrepancy at the last printed digit of a parameter."""
    with tempfile.TemporaryDirectory() as tmp:
        positions, output = Path(tmp) / "x.json", Path(tmp) / "lp.csv"
        positions.write_text(json.dumps({"params_r": native.tolist()}))
        subprocess.run(
            [
                model["executable"],
                "log_prob",
                f"unconstrained_params={positions}",
                "jacobian=1",
                "data",
                f"file={data}",
                "output",
                f"file={output}",
                "sig_figs=17",
            ],
            capture_output=True,
            check=True,
        )
        lines = [s for s in output.read_text().splitlines() if s and not s.startswith("#")]
        direct = np.loadtxt(lines[1:], delimiter=",", ndmin=2)[:, 0]
    np.testing.assert_allclose(direct, expected, atol=2e-6, rtol=0)
    grad = np.stack(
        [target.model.log_density_gradient(x, propto=True, jacobian=True)[1] for x in native]
    )
    magnitude = np.maximum(abs(physical), np.finfo(float).tiny)
    delta = 0.5 * 10.0 ** (np.floor(np.log10(magnitude)) - 14) + np.spacing(magnitude)
    bound = np.zeros(len(native))
    for i in range(physical.shape[1]):
        high, low = physical.copy(), physical.copy()
        high[:, i] += delta[:, i]
        low[:, i] -= delta[:, i]
        upper = target.transform(high, inverse=True) - native
        lower = target.transform(low, inverse=True) - native
        bound += np.maximum(abs((grad * lower).sum(axis=1)), abs((grad * upper).sum(axis=1)))
    if not np.all(abs(direct - saved) <= bound + 2e-6):
        raise AssertionError("Printed-coordinate precision does not explain the stored lp__")
    return dict(
        max_same_input_difference=float(max(abs(direct - expected))),
        max_saved_lp_difference=float(max(abs(direct - saved))),
        max_estimated_rounding_error=float(bound.max()),
    )


def audit(folder, report):
    manifest = json.loads((folder / "manifest.json").read_text())
    panel_name = manifest.get("panel", "families")
    panel_file = PANELS[panel_name] if isinstance(panel_name, str) else PANELS["families"]
    registration = json.loads(panel_file.read_text())
    summary = json.loads((folder / "summary.json").read_text())
    arms = manifest.get("arms", ["weftmc", *STAN_BASELINES])
    stan_arms = [a for a in arms if a != "weftmc"]
    primary_baseline = summary.get(
        "primary_baseline", "stan_dense" if "stan_dense" in stan_arms else stan_arms[0]
    )

    batch = load_batch()
    if set(manifest["models"]) != set(summary["cases"]):
        raise ValueError("Incomplete denominator")
    if "panel_sha256" in manifest and sha(panel_file) != manifest["panel_sha256"]:
        raise ValueError("Panel inputs changed since the run")
    for name, expected in manifest.get("native_sha256", {}).items():
        if sha(library_path(name)) != expected:
            raise ValueError(f"Native kernel changed: {name}")
    seeds = [s[-1] if isinstance(s, list) else s for s in manifest["seeds"]]
    if seeds != registration["seeds"]:
        raise ValueError("Run used different seeds")

    hashes, observed_by_baseline, rate_residuals, serialization = (
        {},
        {b: {} for b in stan_arms},
        [],
        {},
    )
    max_density_error = 0.0
    total_draws = 0

    for case, saved_model in manifest["models"].items():
        model = dict(saved_model)
        for key in ("library", "executable"):
            model[key] = str(folder / model[key])
        for key in ("library", "source", "executable", "data", "reference"):
            if key in model and sha(model[key]) != model[key + "_sha256"]:
                raise AssertionError(f"Model artifact changed: {case} {key}")
        case_dir = HERE / "cases" / case
        model_record = registration["models"][case]
        reference_path = case_dir / "reference.json"
        if sha(reference_path) != model_record["reference_sha256"]:
            raise ValueError(f"{case}: reference changed")
        reference = json.loads(reference_path.read_text())["moments"]
        registered_starts = json.loads((case_dir / "starts.json").read_text())

        passed_vs = {b: [] for b in stan_arms}
        for rep, seed in enumerate(seeds):
            loc = folder / case / str(seed)
            target = StanTarget(model["library"], str(loc / "data.json"), batch=batch)
            if (loc / "data.json").read_text() != (case_dir / "data.json").read_text():
                raise ValueError(f"{case}: scored data mismatch")
            starts = np.load(loc / "initial.npy")
            params = target.model.param_names()
            for c, x in enumerate(starts, 1):
                if json.loads((loc / f"init-{c}.json").read_text()) != registered_starts[4 * rep + c - 1]:
                    raise ValueError(f"{case}: scored start mismatch")
                expected = target.model.param_unconstrain_json((loc / f"init-{c}.json").read_text())
                np.testing.assert_allclose(expected, x, rtol=1e-13, atol=1e-13)

            arm_scores = {}
            for arm in arms:
                run = loc / arm
                result = json.loads((run / "result.json").read_text())
                if result["status"] != "ok":
                    arm_scores[arm] = (False, None)
                    continue

                expected_metric = "diag_e" if arm == "stan_diag" else "dense_e"
                physical, times, stan_flags = [], [], []
                for c in range(1, 5):
                    path = run / f"chain-{c}.csv"
                    raw, names, values = read_draws(path)
                    hashes[str(path.relative_to(folder))] = hashlib.sha256(raw.encode()).hexdigest()
                    p = values[:, [names.index(k) for k in params]]
                    physical.append(p)
                    total_draws += len(p)

                    if arm != "weftmc":
                        if not all(
                            f"# stan_version_{k} = {v}\n" in raw
                            for k, v in (("major", 2), ("minor", 40), ("patch", 0))
                        ):
                            raise AssertionError("Wrong CmdStan version")
                        if not re.search(rf"^#\s+seed = {seed}$", raw, re.M) or not re.search(
                            rf"^#\s+metric = {expected_metric}(?: |$)", raw, re.M
                        ):
                            raise AssertionError(f"Wrong CmdStan configuration in {path}")
                        times.append(
                            float(re.search(r"([\d.eE+-]+) seconds \(Total\)", raw).group(1))
                        )
                        idx = [0, 997, 1999]
                        xs = target.transform(p[idx], inverse=True)
                        lp = np.array(
                            [target.model.log_density(z, propto=True, jacobian=True) for z in xs]
                        )
                        saved = values[idx, names.index("lp__")]
                        discrepancy = float(np.max(abs((lp - lp[0]) - (saved - saved[0]))))
                        if not np.allclose(lp - lp[0], saved - saved[0], atol=2e-6, rtol=1e-8):
                            checked = check_serialized_density(
                                model, target, loc / "data.json", p[idx], xs, lp, saved
                            )
                            serialization[str(path.relative_to(folder))] = checked
                            discrepancy = checked["max_same_input_difference"]
                        max_density_error = max(max_density_error, discrepancy)
                        energy = values[:, names.index("energy__")]
                        var_e = float(np.var(energy))
                        bfmi = float(np.mean(np.diff(energy) ** 2) / var_e) if var_e > 0 else 0.0
                        stan_flags.append(
                            np.any(values[:, names.index("divergent__")])
                            or np.mean(values[:, names.index("treedepth__")] >= 10) > 0.01
                            or not (bfmi >= 0.3)
                        )

                p = np.stack(physical)
                if arm == "weftmc":
                    n = np.load(run / "native.npy")
                    np.testing.assert_allclose(target.transform(n), p, atol=1e-12, rtol=1e-13)
                    seconds = result["seconds"]
                else:
                    n = target.transform(p, inverse=True)
                    pf_time = result.get("pathfinder_seconds") or 0.0
                    if arm == "stan_pathfinder_dense":
                        pf_csv = run / "pathfinder.csv"
                        if pf_csv.exists():
                            pf_raw = pf_csv.read_text()
                            hashes[str(pf_csv.relative_to(folder))] = hashlib.sha256(
                                pf_raw.encode()
                            ).hexdigest()
                    seconds = pf_time + sum(times)
                    np.testing.assert_allclose(seconds, result["seconds"], rtol=1e-12)

                check = assess_target(
                    target, n, p, params, reference, model_record.get("diagnostic_only", ())
                )
                qualified = check["passed"] and not any(stan_flags)
                if arm == "weftmc":
                    qualified = qualified and not candidate_diagnostic_failures(result["pilot"])
                if qualified != result["passed"]:
                    raise AssertionError(f"Qualification mismatch on {case}/{seed}/{arm}")
                rate = check["min_ess"] / seconds
                rate_residuals.append(abs(rate - result["ess_per_second"]) / max(1.0, rate))
                np.testing.assert_allclose(rate, result["ess_per_second"], rtol=0.001, atol=1e-6)
                arm_scores[arm] = (qualified, rate)

            cand_qual, cand_rate = arm_scores["weftmc"]
            for b in stan_arms:
                _, base_rate = arm_scores[b]
                passed_vs[b].append(
                    bool(cand_qual and cand_rate is not None and base_rate is not None and cand_rate > base_rate)
                )

        for b in stan_arms:
            observed_by_baseline[b][case] = all(passed_vs[b])
            expected_case_win = summary["cases"][case]["wins_by_baseline"][b]
            if observed_by_baseline[b][case] != expected_case_win:
                raise AssertionError(f"Case decision mismatch on {case} vs {b}")

    for b in stan_arms:
        if sum(observed_by_baseline[b].values()) != summary["wins_by_baseline"][b]:
            raise AssertionError(f"Incorrect win count vs {b}")

    primary_wins = sum(observed_by_baseline[primary_baseline].values())
    save(
        report,
        dict(
            primary_baseline=primary_baseline,
            wins=primary_wins,
            wins_by_baseline={b: sum(v.values()) for b, v in observed_by_baseline.items()},
            cases=len(manifest["models"]),
            retained_draws_read=total_draws,
            chains_read=len(hashes),
            verified_wins=observed_by_baseline[primary_baseline],
            verified_wins_by_baseline=observed_by_baseline,
            max_cmdstan_bridgestan_log_ratio_error=max_density_error,
            csv_rounding_rechecks=serialization,
            max_relative_rate_difference=max(rate_residuals, default=0.0),
            raw_chain_sha256=hashes,
        ),
    )
    print(
        folder.name,
        primary_wins,
        "/",
        len(manifest["models"]),
        f"vs {primary_baseline};",
        total_draws,
        "draws verified",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, help="Write the audit to this path")
    args = parser.parse_args()
    audit(args.directory.resolve(), args.report or args.directory / "audit.json")
