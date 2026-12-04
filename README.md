# WeftMC

WeftMC samples continuous Bayesian posteriors by fitting a per-chain variational Gaussian and triangular transport map, checking proposal tail behavior with Pareto-smoothed importance sampling (PSIS), and running either per-chain multiple-try Metropolis or streaming NUTS in the transported coordinates. It accepts compiled Stan models through BridgeStan and custom Python targets that provide a batched log density and gradient.

## Install

Use Python 3.10 or later, a C99 compiler, and a C++17 compiler. No external C++ libraries (such as Eigen) are required; the wheel compiles `weftmc._native.batch` and `weftmc._native.kernel` directly from `native/`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
```

To install `arviz-stats` for running the PosteriorDB benchmark and audit scripts, install `python -m pip install '.[benchmark]'`.

## Sample a Stan model

Compile the five-component simplex example with a configured BridgeStan toolchain and sample four chains:

```sh
python -c "import bridgestan; bridgestan.compile_model('examples/simplex.stan')"
weftmc examples/simplex_model.so --chains 4 --draws 2000 --seed 911 --out draws.npz
```

Pass `--data data.json` for models with data and `--init starts.json` to supply one constrained parameter dictionary per chain. Optional flags select `--kernel {auto,mtm,nuts}`, `--transport {auto,affine,none}`, and `--start-policy {original,draw}`. The output `.npz` archive contains `unconstrained` and `parameters` arrays of shape `(chains, draws, dim)`, `parameter_names`, `initial`, and a JSON `diagnostics` record.

```python
import numpy as np
from weftmc import StanTarget, sample

target = StanTarget("examples/simplex_model.so", "{}")
starts = np.random.default_rng(42).normal(size=(4, target.dimension))
unconstrained, diagnostics = sample(target, starts, draws=2000, seed=911)
parameters = target.transform(unconstrained)
print(parameters.shape, diagnostics["production_kernel"])
```

Custom Python targets implement `evaluate(points, *, score=False, strict=True)`, returning a 1D array of log densities when `score=False` and `(log_densities, gradients)` when `score=True`, with identical additive constants on both paths.

## Standalone variational inference, diagnostics, and large-dataset mini-batch VI

`fit_vi` and `diagnose` fit an $O(d \cdot r)$ low-rank plus diagonal variational approximation (with optional triangular transport on full-batch targets) and build `PosteriorInsights` without running MCMC. The Reparameterization Advisor reports four structural families:

1. **Sum-to-zero and covariate-centering ridges (`s2z_ridges`):** Translation ridges between scalar anchors and random-effect groups ($\rho_j = \sigma_{\mathrm{marg}, j} / \sigma_{\mathrm{cond}, j} > 4$) and elementwise intercept-slope couplings on uncentered predictors.
2. **Partial-centering weights (`centering_weights`):** Per-block shrinkage weights $`\lambda_g = \mathrm{clip}(1 - \mathrm{med}_{i}(\sigma_{\mathrm{cond}, i}^2 / \sigma_{\mathrm{prior}, i}^2), 0, 1)`$ separating non-centered ($`\lambda_g < 0.20`$), partially centered, and centered ($`\lambda_g > 0.80`$) regimes.
3. **Funnel scale-parent couplings (`funnel_couplings`):** Scale parents modulating downstream fiber blocks, detected from antithetic odd log-curvature residuals.
4. **Nonlinear link and boundary lever-arm couplings (`nonlinear_couplings`):** Probes each Stan coordinate's parameter constraint in four `param_constrain` evaluations (without running `transformed parameters` or ODE solvers) and combines the result with Fisher score residuals and variational proposal covariances to flag:
   - Positive growth/decay rate pairs (`difference_rate_softplus`), recommending `log1p_exp` softplus links $r = \theta_1 - \theta_2 = \log(1 + e^{u_r})$ and $\theta_2 = \log(1 + e^{u_\gamma})$ with $\theta_1 = \theta_2 + r$ so net growth decouples from decay and avoids the double exponential $\exp(t e^{z_r})$.
   - Boundary-pinned `[0, 1]` states coupled to a growth rate across an observation lever arm (`boundary_lever_arm`), estimating $t_{\mathrm{ref}} - t_0 = -\mathrm{Cov}(u_{I_0}, r) / \mathrm{Var}(r)$ and recommending $u_{I_0} = \mathrm{logit}(i_{\mathrm{ref}}) + z_{I,\mathrm{ref}} - r(t_{\mathrm{ref}} - t_0)$ anchored at the rising-phase time $t_{\mathrm{ref}}$ in `transformed data` (see [docs/advisor.md](docs/advisor.md)).

```python
from weftmc import MiniBatchTarget, StanTarget, fit_vi

# Full-batch Stan target (supports multi-threaded gradient evaluation)
vi = fit_vi(StanTarget("examples/simplex_model.so", "{}"), draws=2000, seed=911)
print(vi.psis["k_hat"], vi.insights.summary())

# Large-N mini-batch target (method="svrg" for indexed data, method="waives" for panel SGD IV)
mb = MiniBatchTarget(
    minibatch_logp_grad,
    dimension=d,
    num_obs=N,
    batch_size=256,
    batched_minibatch_fn=batched_logp_grad,  # optional (C, d) -> ((C,), (C, d)) fast path
)
vi_mb = fit_vi(mb, epochs=12.0, rank=20, method="waives", chains=12, seed=911)
```

### Nonlinear ODE diagnosis and reparameterization (`examples/sir.stan`)

Compile the compartmental SIR ODE example ([examples/sir.stan](examples/sir.stan)) and run the advisor on the 30-point pre-peak dataset ([examples/sir_data.json](examples/sir_data.json)):

```sh
python -c "import bridgestan; bridgestan.compile_model('examples/sir.stan', make_args=['STAN_THREADS=true'])"
weftmc vi examples/sir_model.so --data examples/sir_data.json --threads 4 --insights
```

In ~50 ms (without running MCMC or touching `ode_rk45` during constraint probing), WeftMC flags the variational failure (`PSIS k_hat = 5.009, ESS = 0.1%`) and prints both reparameterizations:

```text
Nonlinear Link & Boundary Couplings:
  - theta[1] <-> theta[2] (difference_rate_softplus): Parameterize net growth r = theta[1] - theta[2] = log1p_exp(u_r) and theta[2] = log1p_exp(u_gamma) so theta[1] = theta[2] + r decouples net growth from recovery/decay and avoids the double exponential exp(t * exp(z)) (net rate ~ 0.72; add target += log_inv_logit(u_r) + log_inv_logit(u_gamma)).
  - S0 <-> theta (boundary_lever_arm): S0 is pinned near upper bound 1 (z=+4.40, 96.2 SDs from z=0; 1 - S0 ~ 1.21e-02) and coupled to net growth r (corr=+0.944, implied t_ref - t0 = 3.08). Anchor complement log-odds at the count-weighted rising-phase time t_ref in transformed data and pull back to t0 via u_I0 = logit(i_ref) + z_I_ref - r * (t_ref - t0), S0 = 1 - inv_logit(u_I0) (add target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0)).
```

Applying both changes in [examples/sir_reparam.stan](examples/sir_reparam.stan) clears all warnings, drops `PSIS k_hat` from `5.009` to `0.579` (`58.7%` ESS; `-0.102` and `85.8%` ESS on the full 15-day outbreak), and raises 4-chain `weftmc.sample` throughput on the pre-peak split from `3.6 ESS/s` to `355.3 ESS/s`. Full step-by-step equations and Stan code are in [docs/advisor.md](docs/advisor.md).

For indexed datasets (`streaming=False`), `method="svrg"` (the default when `method="auto"`) runs a per-block `StableAdamW` warm-start (`optimizer="stable_adamw"`, with `"adamw"` and `"adam"` also selectable), a full-epoch SVRG refinement, two-fold cross-fitted subspace Stein probes combining burn-in ridge directions with mini-batch score residuals, and a Stein-preconditioned variance-reduced L-BFGS mode polish when residual gradient norms remain elevated. For streaming or unindexed stochastic gradients (`streaming=True` or `method="waives"`), `fit_vi` pools $C$ short parallel preconditioned SGD chains (`chains="auto"` or an explicit integer) initialized in antithetic dispersed pairs around a shared `StableAdamW` warm-start, applying the disjoint-window weak-form SDE instrumental variable of Ruzayqat, Bortz, and Dukić (`arXiv:2611.23951`) with Cragg–Donald first-stage $F$ monitoring and two-step GMM escalation. Supplying a 2D-capable `minibatch_fn` or `batched_minibatch_fn` evaluates concurrent probes and all $C$ chains synchronously in `eval_batches`.

## Method overview

Each chain runs independently from its supplied start without cross-chain state or proposal pooling:

1. **Variational pilot (`variational_pilot.hpp`):** Pathfinder-style L-BFGS inverse-secant scouts and matrix-free Hessian-vector products initialize a low-rank plus diagonal Gaussian factor $B_0$, refined by reparameterized reverse-KL optimization.
2. **Triangular transport (`transport.hpp`):** Antithetic odd log-curvature correlation detects global hierarchical scale parents in 48 gradient evaluations at any dimension $d$ ($O(d \cdot r)$ operations). Depending on residual structure and held-out reverse-KL validation, WeftMC selects `HierarchicalTransport`, subspace `LowRankTransport`, or the affine variational map.
3. **PSIS gate and transition kernel (`psis.py`, `weft_kernel.cpp`):** On 1,024 latent draws per chain from a $0.93\,\mathcal N(0, I) + 0.07\,t_6(0, 1.25^2 I)$ mixture, WeftMC estimates the PSIS Pareto $\hat k$ tail index. When every chain satisfies $\hat k < 0.5$ and $\widehat{\mathrm{ESS}}_{\mathrm{PSIS}}/M \ge 0.50$, each chain runs per-chain multiple-try Metropolis (`variational_mtm`); otherwise each chain runs C++17 streaming NUTS (`nuts`) on the exact Jacobian-corrected `TransportedTarget` with dual-averaged step sizes and residual diagonal adaptation.

Full mathematical and algorithmic details are in [docs/method.md](docs/method.md).

## Repository layout

`setup.py` compiles the C99 and C++17 sources in `native/` into `weftmc._native.batch` and `weftmc._native.kernel`, which the Python package in `src/weftmc/` loads via `ctypes`:

- **`native/` (compiled C99 and C++17 engines):** Calls BridgeStan's C ABI function pointers directly in C/C++ so inner optimization and trajectory loops do not cross into Python on every evaluation.
  - [native/batch.c](native/batch.c) (`weftmc._native.batch`, C99): batched `log_density` / `log_density_gradient` calls (`batch_logp`), batched `param_constrain` / `param_unconstrain` (`batch_transform`), the MTM acceptance scan (`select_path`), and CSV draw output.
  - [native/weft_kernel.cpp](native/weft_kernel.cpp) and `native/include/weftmc/*.hpp` (`weftmc._native.kernel`, C++17): L-BFGS variational pilots ([variational_pilot.hpp](native/include/weftmc/variational_pilot.hpp)), multi-threaded full-batch Stein-IV VI ([stein_vi.hpp](native/include/weftmc/stein_vi.hpp)), hierarchical/low-rank/Woodbury coordinate transports ([transport.hpp](native/include/weftmc/transport.hpp), [woodbury_chart.hpp](native/include/weftmc/woodbury_chart.hpp)), trajectory NUTS and warmup adaptation ([core.hpp](native/include/weftmc/core.hpp), [adaptation.hpp](native/include/weftmc/adaptation.hpp)), and harmonic-split GIST ([gist_split.hpp](native/include/weftmc/gist_split.hpp)).
- **`src/weftmc/` (Python package, `import weftmc`):** Public API, PSIS gating, stochastic mini-batch VI, and structural diagnostics.
  - [src/weftmc/bridge.py](src/weftmc/bridge.py): `ctypes` bindings for `_native.batch` and `_native.kernel`, `StanTarget`, and Python callback marshaling.
  - [src/weftmc/sampler.py](src/weftmc/sampler.py) and [src/weftmc/psis.py](src/weftmc/psis.py): `weftmc.sample()` per-chain seeding and routing, PSIS Pareto $\hat k$ estimation, `variational_mtm` proposal batching, and Stage-2 burst refits.
  - [src/weftmc/vi.py](src/weftmc/vi.py) and [src/weftmc/minibatch_vi.py](src/weftmc/minibatch_vi.py): `weftmc.fit_vi()`, `MiniBatchTarget`, `StableAdamW`, SVRG-Stein, and multi-chain Panel WAIVES.
  - [src/weftmc/insights.py](src/weftmc/insights.py) and [src/weftmc/cli.py](src/weftmc/cli.py): `weftmc.diagnose()` (`PosteriorInsights` and BridgeStan constraint probing) and the `weftmc` command-line entrypoint.

## Benchmarks and tests

The benchmark suite in [benchmarks/README.md](benchmarks/README.md) compares WeftMC against CmdStan 2.40.0 across three baselines: dense-metric NUTS (`stan_dense`), multi-path Pathfinder followed by dense-metric NUTS (`stan_pathfinder_dense`), and diagonal-metric NUTS (`stan_diag`), reporting wall time (`ESS/s`), total evaluations (`ESS/eval`), and kernel-stratified gradient counts (`ESS/grad`). Exposed development regression panels (`panel.json`, `walnutpie.json`) are separated from the six PosteriorDB holdout models (`holdout_panel.json`), whose audited CmdStan 2.40.0 records are stored in `benchmarks/evidence/` (12/12 runs qualified, 4/6 all-seed `ESS/s` wins against `stan_dense`, median `ESS/s` ratio `2.06x`).

Run the unit and integration test suite with:

```sh
python -m unittest discover -s tests -t . -v
```

WeftMC is licensed under BSD-3-Clause in [LICENSE](LICENSE). Additional sources and third-party license notices are in [NOTICE.md](NOTICE.md).
