"""Sample or fit Stein-IV VI on a compiled BridgeStan model and inspect posterior geometry."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from .bridge import StanTarget
from .reparam import reparameterize_stan
from .sampler import SampleResult, sample
from .vi import diagnose, fit_vi


def _json_clean(value):
    if isinstance(value, Mapping):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_clean(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _parse_threads_arg(raw: str) -> int | str:
    if raw in ("auto", "max"):
        return raw
    val = int(raw)
    if val < 1:
        raise ValueError("threads must be 'auto', 'max', or a positive integer")
    return val


def initial_points(target, args, count: int):
    if args.init:
        if str(args.init).endswith(".npz"):
            from .vi import VariationalResult

            return VariationalResult.load_npz(args.init, target=target)
        entries = json.loads(args.init.read_text())
        if isinstance(entries, Mapping):
            entries = [entries]
        if not isinstance(entries, list) or len(entries) < count:
            raise ValueError(f"--init expects at least {count} complete Stan parameter dictionary(s)")
        return np.stack([target.model.param_unconstrain_json(json.dumps(v)) for v in entries[:count]])
    rng = np.random.default_rng(np.random.SeedSequence(args.seed, spawn_key=(0x494E4954,)))
    starts = []
    for _ in range(count):
        for attempt in range(150):
            radius = 2.0 if attempt < 80 else (0.5 if attempt < 120 else 0.1)
            x = rng.uniform(-radius, radius, size=(1, target.dimension))
            lp, grad = target.evaluate(x, score=True, strict=False)
            if np.isfinite(lp[0]) and np.isfinite(grad[0]).all():
                starts.append(x[0])
                break
        else:
            raise ValueError("Could not initialize a chain in 150 attempts. Supply --init.")
    return np.stack(starts)


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "reparam":
        rp = argparse.ArgumentParser(description="Automatically reparameterize a Stan model.")
        rp.add_argument("stan_file", type=Path, help="Input .stan file")
        rp.add_argument("--data", type=Path, help="Optional Stan data JSON (runs VI advisor first when --guided)")
        rp.add_argument("--out", type=Path, help="Output .stan file (prints to stdout if omitted)")
        rp.add_argument("--guided", action="store_true", help="Fit Stein-IV VI first to calibrate partial centering")
        rp.add_argument("--threads", type=str, default="auto")
        rp.add_argument("--user-header", type=Path, help="External C++ USER_HEADER file (used with --guided)")
        rp.add_argument("--seed", type=int, default=911)
        r_args = rp.parse_args(raw_argv[1:])
        ins = None
        if r_args.guided:
            tgt = StanTarget(
                r_args.stan_file,
                r_args.data or "{}",
                seed=r_args.seed,
                user_header=r_args.user_header,
            )
            ins = diagnose(tgt, threads=_parse_threads_arg(r_args.threads), seed=r_args.seed)
        res = reparameterize_stan(r_args.stan_file, insights=ins, output_path=r_args.out)
        if r_args.out is None:
            print(res.stan_code, end="")
        else:
            print(res.summary())
        return

    subcommand_mode = None
    if raw_argv and raw_argv[0] in ("vi", "sample"):
        subcommand_mode = raw_argv.pop(0)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="Stan .stan source file or compiled BridgeStan library")
    parser.add_argument("--data", type=Path, help="Stan data JSON")
    parser.add_argument("--user-header", type=Path, help="External C++ USER_HEADER file (enables --allow-undefined)")
    parser.add_argument("--out", type=Path, help="Optional NPZ output file (prints posterior summary table if omitted)")
    parser.add_argument("--init", type=Path, help="JSON list of constrained initial values")
    parser.add_argument(
        "--mode",
        choices=("auto", "vi", "sample"),
        default=subcommand_mode or "auto",
        help="Execution mode: standalone 'vi', full MCMC 'sample', or 'auto' (default)",
    )
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--rank", type=int, default=None, help="Low-rank Stein-IV basis rank")
    parser.add_argument(
        "--threads",
        type=str,
        default="auto",
        help="Worker threads for batch BridgeStan evaluations ('auto' or positive integer)",
    )
    parser.add_argument(
        "--insights",
        nargs="?",
        const="table",
        choices=("table", "json"),
        default=None,
        help="Print Reparameterization Advisor insights as 'table' (default) or 'json'",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=None,
        help="Discarded warmup transitions (default: 128 for MTM, 500 for NUTS)",
    )
    parser.add_argument(
        "--kernel",
        choices=("auto", "mtm", "nuts", "gist"),
        default="auto",
        help="Transition kernel policy (default: auto PSIS gate)",
    )
    parser.add_argument(
        "--transport",
        choices=("auto", "affine", "none", "woodbury"),
        default="auto",
        help="Variational transport family (default: auto)",
    )
    parser.add_argument(
        "--refine",
        choices=("auto", "always", "never"),
        default="auto",
        help="C++17 Stein-chart NUTS VI refinement when PSIS k_hat > 0.5 (default: auto when saving draws)",
    )
    parser.add_argument(
        "--start-policy",
        choices=("original", "draw"),
        default="original",
        help="Start each chain at its supplied state or a fresh transport draw",
    )
    parser.add_argument("--seed", type=int, default=911)
    args = parser.parse_args(raw_argv)

    try:
        threads = _parse_threads_arg(args.threads)
    except ValueError as exc:
        parser.error(str(exc))

    if (
        args.chains < 1
        or args.draws < 1
        or (args.rank is not None and args.rank < 1)
        or (args.warmup is not None and args.warmup < 0)
        or not 0 <= args.seed < 2**32
    ):
        parser.error("Invalid chain count, draw count, rank, warmup, or seed")

    if args.out is not None and args.out.exists():
        parser.error(f"Output already exists: {args.out}")

    target = StanTarget(
        args.model.resolve(),
        str(args.data.resolve()) if args.data else "{}",
        seed=args.seed,
        user_header=args.user_header.resolve() if args.user_header else None,
    )

    if args.mode == "vi":
        start_vec = initial_points(target, args, 1)[0] if args.init else None
        eff_refine = (
            "never"
            if (args.refine == "auto" and args.out is None and args.insights is not None)
            else args.refine
        )
        res = fit_vi(
            target,
            start=start_vec,
            draws=args.draws,
            rank=args.rank,
            threads=threads,
            transport=args.transport,
            refine=eff_refine,
            seed=args.seed,
            # The table and summary printed below carry the same verdict; --insights without --out
            # prints no draws at all.
            warn_unreliable=False,
        )
        if args.out is not None:
            parameters = res.constrain()
            args.out.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
                package = Path(tmp) / "vi_draws.npz"
                np.savez(
                    package,
                    unconstrained=res.draws,
                    proposal_draws=res.proposal_draws,
                    log_weights=res.log_weights,
                    parameters=parameters,
                    parameter_names=np.array(target.model.param_names()),
                    insights=json.dumps(_json_clean(res.insights.to_dict()), allow_nan=False),
                    diagnostics=json.dumps(_json_clean(res.diagnostics), allow_nan=False),
                )
                os.link(package, args.out)
            k_val = res.psis.get("k_hat", float("inf"))
            k_txt = f"{k_val:.3f}" if np.isfinite(k_val) else "inf"
            if args.insights != "json":
                ref_enabled = bool(res.diagnostics.get("ensemble_refinement", {}).get("enabled", False))
                draw_kind = "Stein-NUTS refined draws" if ref_enabled else "PSIS-SIR draws"
                print(
                    f"{args.out}  {args.draws} {draw_kind} "
                    f"(stein_iv, k_hat={k_txt}, threads={res.diagnostics['threads']})"
                )
            saved_message = res.reliability()["message"]
            if saved_message:
                print(f"WARNING: {saved_message}", file=sys.stderr)
        if args.insights == "json":
            print(json.dumps(_json_clean(res.insights.to_dict()), indent=2, allow_nan=False))
        elif args.insights == "table":
            print(res.summary())
        elif args.out is None:
            print(res.summary().splitlines()[0])
            print(res.format_posterior_table())
        return

    if args.init is None and args.chains >= 16 and args.transport != "none":
        starts = fit_vi(
            target,
            draws=max(args.chains * 4, 1024),
            rank=args.rank,
            threads=threads,
            transport=args.transport,
            refine="never",
            seed=args.seed,
            warn_unreliable=False,
        )
    else:
        starts = initial_points(target, args, args.chains)

    native, info = sample(
        target,
        starts,
        draws=args.draws,
        warmup=args.warmup,
        chains=args.chains,
        seed=args.seed,
        kernel=args.kernel,
        transport=args.transport,
        start_policy=args.start_policy,
        threads=threads,
        batch=target.batch,
    )
    starts_arr = starts.initial_points(args.chains) if hasattr(starts, "initial_points") else starts
    insights_obj = None
    if args.insights is not None:
        insights_obj = diagnose(
            target,
            start=starts_arr[0],
            rank=args.rank,
            threads=threads,
            transport=args.transport,
            seed=args.seed,
        )
        info["insights"] = insights_obj.to_dict()

    info.update(
        seed=args.seed,
        gradient_calls=target.score_calls,
        log_density_calls=target.lp_calls,
        invalid_pilot_evaluations=target.invalid_pilot,
    )
    if args.out is not None:
        parameters = target.transform(native)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
            package = Path(tmp) / "draws.npz"
            np.savez(
                package,
                unconstrained=native,
                parameters=parameters,
                initial=starts_arr,
                parameter_names=np.array(target.model.param_names()),
                diagnostics=json.dumps(_json_clean(info), allow_nan=False),
            )
            os.link(package, args.out)
        if args.insights == "json" and insights_obj is not None:
            print(json.dumps(_json_clean(insights_obj.to_dict()), indent=2, allow_nan=False))
        else:
            print(
                f"{args.out}  {args.chains} chains x {args.draws} retained draws "
                f"({info['production_kernel']})"
            )
            if args.insights == "table" and insights_obj is not None:
                print(insights_obj.summary())
    else:
        if args.insights == "json" and insights_obj is not None:
            print(json.dumps(_json_clean(insights_obj.to_dict()), indent=2, allow_nan=False))
        else:
            fit_res = SampleResult(
                draws=target.transform(native, outputs=True, seed=args.seed),
                unconstrained=native,
                diagnostics=info,
                wall_seconds=float(info.get("wall_seconds", 0.0)),
                _stan_target=target,
                _outputs=True,
            )
            print(fit_res.summary())
            if args.insights == "table" and insights_obj is not None:
                print()
                print(insights_obj.summary())


if __name__ == "__main__":
    main()
