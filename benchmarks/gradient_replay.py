"""Count target evaluations in deterministic replays of CmdStan 2.40.0 baselines."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .protocol import STAN_BASELINES
from .run import HERE, PANELS, sha

COUNTER = r"""
#include <cstdio>
namespace {
struct model_evaluation_counts {
  unsigned long long grad = 0, density = 0;
  ~model_evaluation_counts() {
    std::fprintf(stderr, "\nWEFTMC_MODEL_CALLS %llu %llu\n", grad, density);
  }
} counts_for_replay;
}
"""
ENTRY = re.compile(
    r"(log_prob_impl\(VecR& params_r__, VecI& params_i__,[^{}]+?\{\s*"
    r"using T__ = stan::scalar_type_t<VecR>;)"
)
COUNT_CALL = (
    "\n    if constexpr (std::is_arithmetic_v<T__>) ++counts_for_replay.density;"
    "\n    else ++counts_for_replay.grad;"
)


def read(path):
    return json.loads(path.read_text())


def instrument(case, record, directory, cmdstan):
    folder = directory / "build" / case
    folder.mkdir(parents=True, exist_ok=True)
    source = HERE / "cases" / case / record["stan_file"]
    if sha(source) != record["source_sha256"]:
        raise ValueError(f"Changed Stan source: {case}")
    source = Path(shutil.copyfile(source, folder / source.name))
    header = source.with_suffix(".hpp")
    subprocess.run(
        [str(cmdstan / "bin/stanc"), f"--filename-in-msg={source.name}", f"--o={header}", str(source)],
        check=True,
    )
    counted, matches = ENTRY.subn(lambda m: m.group() + COUNT_CALL, header.read_text())
    if matches != 2:
        raise ValueError(f"{case}: expected both stanc 2.40.0 log-density entry points")
    header.write_text(COUNTER + counted)
    binary = source.with_suffix("")
    with (folder / "compile.log").open("w") as log:
        subprocess.run(
            ["make", "PRECOMPILED_HEADERS=false", str(binary)],
            cwd=cmdstan,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return binary


def draw_record(path, *, has_leapfrog=True):
    digest = hashlib.sha256()
    rows = 0
    leaps = 0
    with path.open("rb") as stream:
        lines = (line for line in stream if line.strip() and not line.startswith(b"#"))
        header = next(lines)
        digest.update(header)
        columns = next(csv.reader([header.decode()]))
        leapfrog = columns.index("n_leapfrog__") if has_leapfrog else None
        for line in lines:
            digest.update(line)
            if leapfrog is not None:
                leaps += int(line.split(b",", leapfrog + 1)[leapfrog])
            rows += 1
    return dict(rows=rows, draw_sha256=digest.hexdigest(), leapfrogs=leaps)


def replay_chain(job):
    case, seed, arm, chain, binary, archive, output, chain_hash = job
    original_seed_dir = archive / case / str(seed)
    orig_arm = original_seed_dir / arm
    folder = output / case / str(seed) / arm
    folder.mkdir(parents=True, exist_ok=True)
    saved = orig_arm / f"chain-{chain}.csv"
    if sha(saved) != chain_hash:
        raise ValueError(f"Original audit hash mismatch: {saved}")
    expected = draw_record(saved)
    path = folder / f"chain-{chain}.csv"
    logpath = path.with_suffix(".log")
    command = list(read(orig_arm / f"command-{chain}.json"))
    command[0] = str(binary)
    command[command.index("data") + 1] = f"file={original_seed_dir / 'data.json'}"
    init_idx = next(i for i, v in enumerate(command) if v.startswith("init="))
    if arm == "stan_pathfinder_dense":
        command[init_idx] = f"init={orig_arm / f'pf-init-{chain}.json'}"
        m_idx = next(i for i, v in enumerate(command) if v.startswith("metric_file="))
        command[m_idx] = f"metric_file={orig_arm / 'inv_metric.json'}"
    else:
        command[init_idx] = f"init={original_seed_dir / f'init-{chain}.json'}"
    command[command.index("output") + 1] = f"file={path}"
    with logpath.open("w") as log:
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            env={**os.environ, "STAN_NUM_THREADS": "1"},
        )
    actual = draw_record(path)
    if actual != expected or actual["rows"] != 2000:
        raise ValueError(f"{case}/{seed}/{arm}/{chain}: retained draws differ from archive")
    matches = re.findall(r"^WEFTMC_MODEL_CALLS (\d+) (\d+)$", logpath.read_text(), re.M)
    if len(matches) != 1:
        raise ValueError(f"{case}/{seed}/{arm}/{chain}: missing target counters")
    grad, density = map(int, matches[0])
    retained = actual["leapfrogs"] + actual["rows"]
    if density < 1 or grad <= retained:
        raise ValueError(f"{case}/{seed}/{arm}/{chain}: incomplete gradient count")
    record = dict(
        gradients=grad,
        density_only=density,
        retained_gradients=retained,
        initialization_and_warmup_gradients=grad - retained,
        **actual,
    )
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def replay_pathfinder(job):
    case, seed, arm, binary, archive, output, pf_hash = job
    original_seed_dir = archive / case / str(seed)
    orig_arm = original_seed_dir / arm
    folder = output / case / str(seed) / arm
    folder.mkdir(parents=True, exist_ok=True)
    saved = orig_arm / "pathfinder.csv"
    path = folder / "pathfinder.csv"
    logpath = path.with_suffix(".log")
    command = list(read(orig_arm / "command-pathfinder.json"))
    command[0] = str(binary)
    command[command.index("data") + 1] = f"file={original_seed_dir / 'data.json'}"
    command[command.index("output") + 1] = f"file={path}"
    with logpath.open("w") as log:
        proc = subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "STAN_NUM_THREADS": "1"},
        )
    matches = re.findall(r"^WEFTMC_MODEL_CALLS (\d+) (\d+)$", logpath.read_text(), re.M)
    if len(matches) != 1:
        raise ValueError(f"{case}/{seed}/{arm}/pathfinder: missing target counters")
    grad, density = map(int, matches[0])
    if saved.exists() and pf_hash is not None:
        if sha(saved) != pf_hash:
            raise ValueError(f"Original pathfinder hash mismatch: {saved}")
        if proc.returncode != 0 or draw_record(path, has_leapfrog=False) != draw_record(
            saved, has_leapfrog=False
        ):
            raise ValueError(f"{case}/{seed}/{arm}/pathfinder: draws differ from archive")
    record = dict(gradients=grad, density_only=density, returncode=proc.returncode)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def run(archive, directory, cmdstan, cases, jobs):
    manifest = read(archive / "manifest.json")
    panel_name = manifest["panel"] if isinstance(manifest["panel"], str) else "families"
    registration = PANELS[panel_name]
    design = read(registration)
    audit = read(archive / "audit.json")
    arms = [a for a in manifest.get("arms", list(STAN_BASELINES)) if a != "weftmc"]
    seeds = [s[-1] if isinstance(s, list) else s for s in manifest["seeds"]]
    if (
        not set(manifest["models"]).issubset(design["models"])
        or seeds != design["seeds"]
        or ("panel_sha256" in manifest and sha(registration) != manifest["panel_sha256"])
    ):
        raise ValueError("Archived panel differs from registration")
    if not re.search(r"^CMDSTAN_VERSION\s*:?=\s*2\.40\.0\s*$", (cmdstan / "makefile").read_text(), re.M):
        raise ValueError("This replay counts CmdStan 2.40.0")
    members = list(manifest["models"]) if not cases else list(dict.fromkeys(cases))
    if set(members) - manifest["models"].keys():
        raise ValueError("Unknown posterior")
    directory.mkdir(parents=True, exist_ok=False)
    tasks = []
    with ThreadPoolExecutor(max_workers=jobs) as workers:
        for case in members:
            binary = instrument(case, design["models"][case], directory, cmdstan)
            for seed in design["seeds"]:
                for arm in arms:
                    stan_dir = archive / case / str(seed) / arm
                    if not (stan_dir / "result.json").exists():
                        continue
                    if read(stan_dir / "result.json")["status"] != "ok":
                        continue
                    if arm == "stan_pathfinder_dense":
                        pf_rel = str((stan_dir / "pathfinder.csv").relative_to(archive))
                        pf_hash = audit["raw_chain_sha256"].get(pf_rel)
                        tasks.append(
                            (
                                f"{case}/{seed}/{arm}/pathfinder",
                                workers.submit(
                                    replay_pathfinder,
                                    (case, seed, arm, binary, archive, directory, pf_hash),
                                ),
                            )
                        )
                    for chain in range(1, 5):
                        rel = str((stan_dir / f"chain-{chain}.csv").relative_to(archive))
                        job = (
                            case,
                            seed,
                            arm,
                            chain,
                            binary,
                            archive,
                            directory,
                            audit["raw_chain_sha256"][rel],
                        )
                        tasks.append((f"{case}/{seed}/{arm}/chain-{chain}", workers.submit(replay_chain, job)))
            print("Built", case, flush=True)
        for label, task in tasks:
            task.result()
            print("Verified", label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New directory for verification replays")
    parser.add_argument("--cmdstan", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2, help="Independent untimed chain replays")
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    run(args.archive.resolve(), args.out.resolve(), args.cmdstan.resolve(), args.case, args.jobs)
