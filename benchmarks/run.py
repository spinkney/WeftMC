"""Run a registered PosteriorDB panel against CmdStan 2.40.0 baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import traceback
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
PANELS = {
    "families": HERE / "panel.json",
    "walnutpie": HERE / "walnutpie.json",
    "holdout": HERE / "holdout_panel.json",
}
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "STAN_NUM_THREADS")


def read(path):
    return Path(path).read_text()


def sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def compile_case(case, record, out, cmdstan, cached=None):
    import bridgestan

    inputs = HERE / "cases" / case
    source = inputs / record["stan_file"]
    for key, path in (
        ("source", source),
        ("data", inputs / "data.json"),
        ("starts", inputs / "starts.json"),
        ("reference", inputs / "reference.json"),
    ):
        if sha(path) != record[key + "_sha256"]:
            raise ValueError(f"{case}: {key} differs from the stored registration")
    build = out / "build" / case
    for name in ("cmdstan", "bridge"):
        directory = build / name
        directory.mkdir(parents=True)
        shutil.copyfile(source, directory / source.name)
    executable = build / "cmdstan" / source.stem
    if cached is None:
        with (build / "cmdstan.log").open("w") as log:
            subprocess.run(
                ["make", str(executable)],
                cwd=cmdstan,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        # Default flags, matching the CmdStan executable above. The protocol is single-threaded, and
        # STAN_THREADS=true makes the autodiff tape thread-local: 1.32x the time per gradient on
        # tests/fixtures/collatz, a cost the CmdStan arms did not pay.
        library = bridgestan.compile_model(build / "bridge" / source.name)
    else:
        if cached["source_sha256"] != record["source_sha256"]:
            raise ValueError(f"{case}: compiled cache was built from another Stan source")
        library = build / "bridge" / (source.stem + "_model.so")
        for key, dest in (("executable", executable), ("library", library)):
            shutil.copy2(cached[key], dest)
            if sha(dest) != cached[key + "_sha256"]:
                raise ValueError(f"{case}: cached {key} hash mismatch")
    return dict(
        library=str(library),
        executable=str(executable),
        library_sha256=sha(library),
        executable_sha256=sha(executable),
        inputs_sha256={k: v for k, v in record.items() if k.endswith("_sha256")},
    )


def run(out, cmdstan, requested, panel_name="families", cache_path=None, baselines=None):
    import numpy as np
    from weftmc import StanTarget
    from weftmc._native import library_path
    from weftmc.bridge import load_batch
    from .protocol import (
        STAN_BASELINES,
        assess_target,
        candidate_diagnostic_failures,
        run_candidate,
        run_stan,
        save,
        summarize,
    )

    stan_arms = list(dict.fromkeys(baselines)) if baselines else list(STAN_BASELINES)
    arms = ["weftmc", *stan_arms]

    panel = json.loads(read(PANELS[panel_name]))
    cache = json.loads(read(cache_path)) if cache_path else None
    selected = [case for case in panel["models"] if not requested or case in requested]
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        panel=panel_name,
        panel_sha256=sha(PANELS[panel_name]),
        exposure_status=panel.get("exposure_status", "development_regression"),
        arms=arms,
        cases=selected,
        seeds=panel["seeds"],
        versions={
            "cmdstan": "2.40.0",
            **{n: version(n) for n in ("weftmc", "numpy", "scipy", "bridgestan", "arviz-stats")},
        },
        native_sha256={n: sha(library_path(n)) for n in ("batch", "kernel")},
        threads={k: os.environ[k] for k in THREADS},
        models={},
    )
    save(out / "manifest.json", manifest)
    for case in selected:
        model = compile_case(case, panel["models"][case], out, cmdstan, cache[case] if cache else None)
        manifest["models"][case] = {
            k: str(Path(v).relative_to(out)) if k in ("executable", "library") else v
            for k, v in model.items()
        }
        save(out / "manifest.json", manifest)

    batch = load_batch()
    for case in selected:
        model = dict(manifest["models"][case])
        for key in ("executable", "library"):
            model[key] = str(out / model[key])
        inputs = HERE / "cases" / case
        starts = json.loads(read(inputs / "starts.json"))
        reference = json.loads(read(inputs / "reference.json"))["moments"]
        ordinal = list(panel["models"]).index(case)
        for rep, seed in enumerate(panel["seeds"]):
            loc = out / case / str(seed)
            loc.mkdir(parents=True)
            data = loc / "data.json"
            data.write_text(read(inputs / "data.json"))
            target = StanTarget(model["library"], str(data), batch=batch)
            names = target.model.param_names()
            params = starts[rep * 4 : rep * 4 + 4]
            x = np.stack([target.model.param_unconstrain_json(json.dumps(p)) for p in params])
            np.save(loc / "initial.npy", x)
            for chain, p in enumerate(params, 1):
                save(loc / f"init-{chain}.json", p)

            # Rotate execution order across cases and seeds to balance thermal effects.
            shift = (ordinal + rep) % len(arms)
            order = arms[shift:] + arms[:shift]
            for arm in order:
                folder = loc / arm
                folder.mkdir()
                try:
                    if arm == "weftmc":
                        n, p, result = run_candidate(model, x, data, seed, folder, batch)
                        result["production_kernel"] = result["pilot"]["production_kernel"]
                    else:
                        n, p, result = run_stan(model, x, data, seed, folder, target, names, mode=arm)
                    result.update(
                        assess_target(
                            target,
                            n,
                            p,
                            names,
                            reference,
                            panel["models"][case].get("diagnostic_only", ()),
                        )
                    )
                    if arm == "weftmc":
                        result["failed"].extend(candidate_diagnostic_failures(result["pilot"]))
                        grads = result["gradient_calls"]
                        evals = result["total_evaluations"]
                        result["ess_per_gradient"] = result["min_ess"] / grads if grads > 0 else None
                        result["ess_per_eval"] = result["min_ess"] / evals if evals > 0 else None
                    else:
                        for flag, bad in (
                            ("divergences", any(h["divergences"] for h in result["hmc"])),
                            ("max_depth", any(h["max_depth_fraction"] > 0.01 for h in result["hmc"])),
                            ("bfmi", any(not h["bfmi"] >= 0.3 for h in result["hmc"])),
                        ):
                            if bad:
                                result["failed"].append(flag)
                    result.update(
                        status="ok",
                        passed=not result["failed"],
                        ess_per_second=result["min_ess"] / result["seconds"],
                    )
                except Exception as exc:
                    result = dict(
                        status="error",
                        passed=False,
                        error=str(exc),
                        traceback=traceback.format_exc(),
                    )
                save(folder / "result.json", result)
                print(case, seed, arm, result["status"], result["passed"], flush=True)
            summary = summarize(out, selected, panel["seeds"], arms)
    print(
        f"{summary['wins']}/{summary['denominator']} cases won against {summary['primary_baseline']} on all seeds",
        flush=True,
    )


def main():
    from .protocol import STAN_BASELINES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory for builds and raw chains")
    parser.add_argument(
        "--cmdstan",
        type=Path,
        default=Path(os.getenv("CMDSTAN", Path.home() / ".cmdstan/cmdstan-2.40.0")),
    )
    parser.add_argument("--panel", choices=PANELS, default="families")
    parser.add_argument("--compiled", type=Path, help="Optional cache manifest of source and binary hashes")
    parser.add_argument("--case", action="append", help="Run an individual case from the selected panel")
    parser.add_argument(
        "--baseline",
        action="append",
        choices=STAN_BASELINES,
        help="CmdStan baseline(s) to run (default: stan_dense, stan_pathfinder_dense, stan_diag)",
    )
    args = parser.parse_args()
    choices = json.loads(read(PANELS[args.panel]))["models"]
    if args.case and not set(args.case).issubset(choices):
        parser.error("Requested case outside the selected panel")
    makefile = args.cmdstan / "makefile"
    if not makefile.is_file():
        parser.error("Set --cmdstan or CMDSTAN to a built CmdStan 2.40.0 toolchain")
    if not re.search(r"^CMDSTAN_VERSION\s*:?=\s*2\.40\.0\s*$", makefile.read_text(), re.M):
        parser.error("The registered benchmark requires CmdStan 2.40.0")
    if args.out.exists():
        parser.error(f"Choose a new output directory: {args.out}")
    for key in THREADS:
        os.environ[key] = "1"
    run(args.out.resolve(), args.cmdstan.resolve(), args.case, args.panel, args.compiled, args.baseline)


if __name__ == "__main__":
    main()
