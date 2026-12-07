"""Run SR-WeftVI (0 s MCMC) and WeftMC 80x50 on centered Eight Schools or any Stan model.

Usage:
    python examples/demo_sr_vi_and_80x50.py
    python examples/demo_sr_vi_and_80x50.py --stan my_model.stan --data my_data.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

from weftmc import StanTarget, fit_sr_vi, sample_ensemble, sample_stan

CENTERED_EIGHT_SCHOOLS_STAN = """
data {
  int<lower=0> J;
  array[J] real y;
  array[J] real<lower=0> sigma;
}
parameters {
  array[J] real theta;
  real mu;
  real<lower=0> tau;
}
model {
  tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
  mu ~ normal(0, 5);
}
"""

EIGHT_SCHOOLS_DATA = {
    "J": 8,
    "y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
    "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stan", type=Path, help="Path to a .stan file or BridgeStan _model.so")
    parser.add_argument("--data", type=Path, help="Path to a Stan data .json file")
    parser.add_argument("--draws-vi", type=int, default=4000)
    parser.add_argument("--chains", type=int, default=80)
    parser.add_argument("--draws", type=int, default=50)
    parser.add_argument("--four-chain", action="store_true", help="Also run 4 x 1,000 WeftMC")
    parser.add_argument("--seed", type=int, default=911)
    args = parser.parse_args()

    model_src: str | Path = args.stan if args.stan is not None else CENTERED_EIGHT_SCHOOLS_STAN
    model_data = args.data if args.stan is not None else EIGHT_SCHOOLS_DATA
    target = StanTarget(model_src, model_data if model_data is not None else "{}", seed=args.seed)

    print("=== 1. SR-WeftVI (0 s MCMC, refine='never') ===")
    vi = fit_sr_vi(target, draws=args.draws_vi, threads=4, seed=args.seed)
    print(vi.summary().splitlines()[0])
    print(vi.format_posterior_table())
    print()

    print(f"=== 2. WeftMC {args.chains}x{args.draws} (pooled ensemble warmup, threads='max') ===")
    fit_ens = sample_ensemble(
        target,
        chains=args.chains,
        draws=args.draws,
        threads="max",
        seed=args.seed,
    )
    print(fit_ens.summary())

    if args.four_chain:
        print("\n=== 3. WeftMC 4x1000 (per-chain transport + 4 threads) ===")
        fit_4c = sample_stan(target, chains=4, draws=1000, threads=4, seed=args.seed)
        print(fit_4c.summary())


if __name__ == "__main__":
    main()
