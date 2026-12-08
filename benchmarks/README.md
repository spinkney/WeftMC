# WeftMC benchmarks against CmdStan 2.40.0

This directory evaluates WeftMC on PosteriorDB models against three CmdStan 2.40.0 baselines under single-threaded execution (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `STAN_NUM_THREADS=1`). Both the CmdStan executable and the BridgeStan library are compiled with default flags (no `STAN_THREADS`), so the two arms pay the same cost per gradient, and the WeftMC arm calls `sample(..., threads=1)`:

1. **`stan_dense` (primary baseline):** CmdStan NUTS with `metric=dense_e`, `num_warmup=1000`, `num_samples=2000`, `delta=0.8`, `max_depth=10`.
2. **`stan_pathfinder_dense`:** CmdStan multi-path Pathfinder (`num_paths=4`, `num_draws=1000`, `num_psis_draws=1000`, `psis_resample=1`), whose unconstrained sample covariance and draws initialize a 4-chain `metric=dense_e` NUTS run with `num_warmup=500`, `num_samples=2000`. Both Pathfinder and NUTS runtime and model evaluations are charged to this arm.
3. **`stan_diag`:** CmdStan NUTS with `metric=diag_e`, `num_warmup=1000`, `num_samples=2000`, `delta=0.8`, `max_depth=10`.

## Panel separation: development regression vs untouched holdout

To prevent benchmark tuning leakage, panels are divided by prior exposure:

- **Untouched holdout (`--panel holdout`, [holdout_panel.json](holdout_panel.json)):** Six published PosteriorDB models with reference draws (`kilpisjarvi_mod-kilpisjarvi`, `nes_logit_data-nes_logit_model`, `dogs-dogs_hierarchical`, `radon_mn-radon_pooled`, `earnings-logearn_interaction_z`, `mesquite-mesquite`) that were not executed during sampler development. Each entry records whether both its Stan program and dataset are new (`untouched_program_and_data`), its Stan program is new (`untouched_program_new_model`), or its PosteriorDB model/data pair is new (`untouched_posterior_id`).
- **Development regression (`--panel families` in [panel.json](panel.json) and `--panel walnutpie` in [walnutpie.json](walnutpie.json)):** Previously evaluated PosteriorDB models retained for regression testing of accuracy, diagnostics, and runtime.

## Qualification and efficiency metrics

Each run executes four serial chains of 2,000 retained draws per seed across two seeds, rotating arm execution order across models and seeds. A run passes qualification when every scored parameter satisfies:

- rank-normalized $\widehat R \le 1.01$,
- rank-based bulk ESS $\ge 400$ and tail ESS $\ge 400$,
- first and second posterior moments within four combined Monte Carlo standard errors of the reference moments, and
- sampler health checks: zero divergences, tree-depth cap hits $\le 1$%, and E-BFMI $\ge 0.30$ for CmdStan NUTS; unflagged warmup readiness, zero retained reflected leapfrog steps (`retained_numerical_failures`, the non-finite subset of CmdStan's divergences), depth-cap hits $\le 1$%, and E-BFMI $\ge 0.30$ when WeftMC selects `nuts`.

Because `variational_mtm` evaluates density-only proposals after gradient-based variational transport fitting whereas `nuts` and CmdStan NUTS evaluate gradients at every trajectory step, reports record three efficiency measures side by side and stratify WeftMC summaries by `production_kernel`:

- **`ESS/s`:** minimum bulk/tail ESS divided by four-chain runtime (including BridgeStan loading, variational/transport fitting, PSIS gating, warmup, sampling, constraining, and CSV output for WeftMC; summed native `Total` chain timers plus Pathfinder time for CmdStan, alongside outer wall-clock seconds).
- **`ESS/eval`:** minimum ESS divided by total model calls (`gradient_calls + log_density_calls`).
- **`ESS/grad`:** minimum ESS divided by full gradient calls across initialization, fitting, warmup, and retained sampling.

## Holdout evaluation results (CmdStan 2.40.0)

The results below and the records in `evidence/` were produced before two protocol changes: the BridgeStan library was built with `STAN_THREADS=true` (slower per gradient single-threaded), and reflected leapfrog steps did not count against the WeftMC arm. The stored evidence does not record reflected-step counts, so qualification under the current rule, and timings under the current build, need a rerun of `--panel holdout`.

Executing the six staged PosteriorDB holdout models once after freezing sampler development (`--panel holdout`, two seeds of four 2,000-draw chains per arm, 384,000 total retained draws audited in [evidence/holdout-audit.json](evidence/holdout-audit.json) and 156 CmdStan replays counted in [evidence/holdout-efficiency.json](evidence/holdout-efficiency.json)) gave:

- **Qualification:** `weftmc` and `stan_dense` passed all moment, $\widehat R \le 1.01$, bulk/tail $\text{ESS} \ge 400$, and sampler-health checks on 12/12 runs; `stan_pathfinder_dense` and `stan_diag` passed 10/12 runs, hitting the `max_depth=10` cap on both seeds of `kilpisjarvi_mod-kilpisjarvi`.
- **All-seed case wins by `ESS/s`:** `weftmc` beat `stan_dense` on 4/6 models (median `ESS/s` ratio `2.06x`, total runtime `12.42 s` vs `25.35 s` native / `27.83 s` wall and `744,782` vs `7,693,847` gradient calls), `stan_pathfinder_dense` on 3/6 models under the strict both-seeds rule (median `ESS/s` ratio `1.79x`), and `stan_diag` on 5/6 models (median `ESS/s` ratio `3.54x`).
- **Kernel stratification:** The PSIS gate selected `variational_mtm` on 8/12 runs (median `7,711 ESS/s`, `0.215 ESS/grad`, `0.136 ESS/eval`) and `nuts` on 4/12 runs (median `3,338 ESS/s`, `0.0263 ESS/grad`, `0.0255 ESS/eval`).

| Posterior | Seed | Kernel | WeftMC ESS/eval | WeftMC ESS/grad | stan_dense ESS/grad | WeftMC s | stan_dense s | ESS/s ratio |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `kilpisjarvi_mod-kilpisjarvi` | 518209 | variational_mtm | 0.06096 | 0.1074 | 0.0008099 | 0.1103 | 4.018 | 79.28 |
|  | 629317 | nuts | 0.02819 | 0.02905 | 0.0007102 | 0.7761 | 4.712 | 9.855 |
| `nes_logit_data-nes_logit_model` | 518209 | variational_mtm | 0.2058 | 0.3341 | 0.09078 | 0.2348 | 0.408 | 2.19 |
|  | 629317 | variational_mtm | 0.1801 | 0.2848 | 0.08376 | 0.2345 | 0.376 | 1.994 |
| `dogs-dogs_hierarchical` | 518209 | nuts | 0.04035 | 0.04192 | 0.09208 | 4.107 | 2.063 | 0.4375 |
|  | 629317 | variational_mtm | 0.1568 | 0.2548 | 0.06974 | 1.146 | 2.272 | 2.314 |
| `radon_mn-radon_pooled` | 518209 | variational_mtm | 0.1156 | 0.1746 | 0.08808 | 0.739 | 1.852 | 1.815 |
|  | 629317 | variational_mtm | 0.1863 | 0.2877 | 0.07638 | 0.6956 | 1.887 | 3.439 |
| `earnings-logearn_interaction_z` | 518209 | variational_mtm | 0.07894 | 0.1662 | 0.07562 | 1.247 | 2.749 | 2.134 |
|  | 629317 | variational_mtm | 0.05747 | 0.07773 | 0.07405 | 1.227 | 2.687 | 1.064 |
| `mesquite-mesquite` | 518209 | nuts | 0.0228 | 0.02348 | 0.01433 | 0.9487 | 1.167 | 0.744 |
|  | 629317 | nuts | 0.02208 | 0.02273 | 0.01459 | 0.956 | 1.158 | 0.702 |

## Running and auditing benchmarks

Install the benchmark dependencies and ensure `CMDSTAN` points to CmdStan 2.40.0 and `BRIDGESTAN` points to BridgeStan 2.9.x:

```sh
python -m pip install -e '.[benchmark]'
python -m benchmarks.run --panel families --out benchmark-runs/families
python -m benchmarks.audit benchmark-runs/families
```

Use `--case <posterior>` to run specific models and `--baseline stan_dense` (repeatable) to select a subset of CmdStan baselines during smoke tests. To count exact CmdStan gradient and density-only evaluations via deterministic byte-verified replays and print the efficiency table:

```sh
python -m benchmarks.gradient_replay benchmark-runs/families --cmdstan "$CMDSTAN" --out benchmark-runs/families-counts
python -m benchmarks.efficiency benchmark-runs/families benchmark-runs/families-counts --table
```
