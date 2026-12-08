# Reparameterization Advisor (`PosteriorInsights`)

`weftmc.diagnose` and `weftmc.fit_vi` inspect posterior geometry from a single $O(d \cdot r)$ Stein-IV variational fit—without running Markov chain Monte Carlo—and return a `PosteriorInsights` report via Python or the CLI (`weftmc vi model.so --data data.json --insights`).

## Running the advisor

From the command line:

```sh
python -c "import bridgestan; bridgestan.compile_model('examples/sir.stan', make_args=['STAN_THREADS=true'])"
weftmc vi examples/sir_model.so --data examples/sir_data.json --threads 4 --insights
```

From Python:

```python
from weftmc import StanTarget, fit_vi

target = StanTarget("examples/sir_model.so", data="examples/sir_data.json")
vi = fit_vi(target, draws=2000, threads=4, seed=1234)
print(vi.summary())
```

Pass `--insights json` on the CLI or call `vi.insights.to_dict()` in Python for machine-readable output.

## Four structural diagnostic families

Given the fitted low-rank plus diagonal scale factor $B_0$, marginal standard deviations $\sigma_{\mathrm{marg}, j}$, conditional standard deviations $\sigma_{\mathrm{cond}, j}$, coordinatewise Gaussian and post-transport Fisher score residuals, and proposal draws, `PosteriorInsights` checks four structural families:

1. **Sum-to-zero and covariate-centering ridges (`s2z_ridges`).** Evaluates marginal and conditional correlations between high-inflation scalar anchors ($\rho_j = \sigma_{\mathrm{marg}, j} / \sigma_{\mathrm{cond}, j} > 4$) and random-effect block sums $B_0^\top \mathbf 1_g$ in $O(d \cdot r)$ time, recommending `sum_to_zero_vector` when an intercept shifts against an unanchored group vector. Also checks equal-length parameter blocks for elementwise intercept-slope collinearity caused by uncentered covariates.
2. **Hierarchical partial-centering weights (`centering_weights`).** For Gaussian random-effect blocks with prior scale $\sigma_{\mathrm{prior}, i}$, computes

$$
\lambda_g = \mathrm{clip}\Bigl(1 - \mathrm{med}_{i \in g}\frac{\sigma_{\mathrm{cond}, i}^2}{\sigma_{\mathrm{prior}, i}^2},\; 0,\; 1\Bigr),
$$

   recommending non-centered ($\lambda_g < 0.20$), partially centered ($0.20 \le \lambda_g \le 0.80$), or centered / `sum_to_zero_vector` ($\lambda_g > 0.80$) parameterizations. The prior scale is taken, in order, from `prior_scales=...`; from the block's own sampling statement in the Stan program (`x ~ std_normal()` gives 1, `x ~ normal(m, 2.5)` gives 2.5, and `x ~ normal(m, tau)` with a scalar parameter `tau` gives $\mathrm{E}_q[\tau^{-2}]^{-1/2}$ under the variational marginal of `tau`); and otherwise assumed to be 1, which is right only for a standardized block. Each entry reports `prior_sd_source`, the `scale_parent`, and the `likelihood_precision` $\mathrm{med}_i(\sigma_{\mathrm{cond}, i}^{-2} - \sigma_{\mathrm{prior}, i}^{-2})$, which is the precision the data give one effect in the block's own units. The weights are evaluated at the variational estimate of each scale, so entries carry `reliable = False` and the summary says so when PSIS $\hat k > 0.7$.

   The median describes a block whose effects carry similar information. When group sizes differ widely it does not: the well-informed effects want centering and the rest do not. Each entry therefore also reports `element_likelihood_precisions`, $w_i = \sigma_{\mathrm{cond}, i}^{-2} - \sigma_{\mathrm{prior}, i}^{-2}$ for each effect, and `lambda_range`, the smallest and largest per-effect $\lambda_i$. Under a block weight $w$ the conditional precision of the standardized effect $z_i$ is $(1 + w_i\tau^2) / (1 + w\tau^2)$ (item 5 below), which is 1 as $\tau \to 0$ and $w_i / w$ as $\tau$ grows. A hierarchical block of three or more effects is marked `heterogeneous = True` when that ratio leaves $[1/4, 4]$ for some effect at $\tau_{95}$, the 95% point of the scale under its variational marginal: one weight would then leave that effect's conditional scale off by a factor of two or more in the upper tail of $\tau$, which is where the residual funnel sits. The summary shows the per-effect range for such blocks and recommends per-element partial centering.
3. **Funnel scale-parent couplings (`funnel_couplings`).** Uses 48 antithetic gradient evaluations around the mode to cancel even $\log\lvert x_j \rvert$ terms and isolate parent coordinates whose displacements linearly modulate the conditional log-scales of downstream fiber blocks.
4. **Nonlinear link and boundary lever-arm couplings (`nonlinear_couplings`).** Calls `probe_stan_constraints` at four reference vectors ($`z \in \{\mathbf 0, +\mathbf 1, -\mathbf 1, +2\mathbf 1\}`$ with `include_tp=False, include_gq=False`, `~0.25 ms`, without evaluating `transformed parameters` or ODE solvers) to classify each 1-to-1 Stan coordinate as `identity`, `affine`, `exp_lower` ($`a + e^z`$), `exp_upper` ($`b - e^z`$), or `logit_bounded` ($`a + (b - a)\mathrm{logit}^{-1}(z)`$), then checks for coupled exponential rate ridges and boundary-pinned initial states.
5. **Automatic posterior-preserving Stan rewrites (`reparameterizations` and `weftmc.reparameterize_stan`).** Combines Stan source inspection with `PosteriorInsights` diagnostics to detect and rewrite:
   - `uncentered_exponential_icdf`: logistic-softplus inverse-CDF `x = log1p_exp(-z) / rate` with `jacobian += log_inv_logit(-z) - log(rate)` for exponential priors and hierarchical exponential hyperpriors, avoiding float64 `1.0` rounding under `-log(inv_logit(z))`.
   - `gamma_shape_mean_orthogonal`: Cox–Reid (1987) orthogonal `(shape, mean)` parameterization `beta = alpha / mu_beta` with `jacobian += log(alpha) - 2 * log(mu_beta)`.
   - `cauchy_tan_reparam`: bounded tangent inverse-CDF `u in (-pi/2, pi/2)` (or `(0, pi/2)` for `<lower=0>` Half-Cauchy priors) with `jacobian += log(scale) - 2 * log(cos(u))`.
   - `inv_gamma_softplus_precision`: scale-anchored softplus-squared precision link eliminating the `-exp(-u)` Gumbel left cliff on `inv_gamma` and `scaled_inv_chi_square` variance parameters.
   - `conjugate_hypermean` and `partial_centered_s2z`: exact conditional Gaussian updates for likelihood-free hypermeans paired with sample-mean plus variance-stabilized `sum_to_zero_vector` group deviations. The deviations use the scale $s(\tau) = \tau / \sqrt{1 + w\tau^2}$. For an effect $x_i = m + s(\tau) z_i$ with $x_i \sim \mathcal N(m, \tau^2)$ and a Gaussian likelihood of standard deviation $\sigma_i$ for $x_i$, the conditional precision of $z_i$ is $(\tau^2 + \sigma_i^2) / ((1 + w\tau^2)\sigma_i^2)$, which equals 1 for every $\tau$ exactly when $w = 1/\sigma_i^2$. Unguided rewrites use $w = 0$ (non-centered); guided rewrites use the advisor's `likelihood_precision` for the block. The posterior is preserved for any $w \ge 0$. For a block marked `heterogeneous`, guided rewrites use one weight per effect, $s_i(\tau) = \tau / \sqrt{1 + w_i\tau^2}$ with $w_i$ from `element_likelihood_precisions`, so every $z_i$ has unit conditional precision at every $\tau$. The effects are $x = a\mathbf 1 + D z$ with $D = \mathrm{diag}(s_i)$, $a = m_0 + s_{\mathrm{bar}} z_{\mathrm{bar}}$ and $z$ a `sum_to_zero_vector`; the block mean that the hypermean is conditioned on is computed from $x$, since $a$ is the mean only when the scales are equal. Writing $z = Qu$ with $Q$ an orthonormal basis of the sum-to-zero subspace, the Jacobian of $(z_{\mathrm{bar}}, u) \mapsto x$ is $\lvert\det[s_{\mathrm{bar}}\mathbf 1 \mid DQ]\rvert = s_{\mathrm{bar}} \prod_i s_i \cdot \mathbf 1^\top D^{-1} \mathbf 1 / \sqrt K$, which reduces to $s_{\mathrm{bar}} s^{K-1} \sqrt K$ for equal scales. The weights are written as a vector literal (blocks of up to 1,000 effects; larger ones keep the block weight), so the generated program runs only on data with the same groups in the same order. `StanReparamResult.summary()` states the weight used for each block and marks unguided rewrites as not calibrated.
   - `truncated_normal_quantile`, `michaelis_menten_clearance`, and `sir_growth_anchor`: exact `std_normal_log_qf` quantile non-centering on upper/lower-truncated hierarchies, saturation-anchored Michaelis–Menten clearance decoupling, and global $C^\infty$ `(log_R0, log_gamma, z_I_ref)` SIR reparameterization.

Run the rewriter directly from the CLI or Python:

```sh
weftmc reparam model.stan --out model_reparam.stan
weftmc reparam model.stan --data data.json --guided --out model_reparam.stan
```

---

## Walkthrough: Nonlinear SIR ODE (`examples/sir.stan` $\to$ `examples/sir_reparam.stan`)

[examples/sir.stan](../examples/sir.stan) integrates the compartmental SIR system

$$
\frac{\mathrm d S}{\mathrm d t} = -\beta S I, \qquad \frac{\mathrm d I}{\mathrm d t} = \beta S I - \gamma I, \qquad \frac{\mathrm d R}{\mathrm d t} = \gamma I
$$

from $`t_0 = 0`$ with $`y_{\mathrm{init}} = (S_0, 1 - S_0, 0)`$ in a population of $`N = 763`$, modeling infected counts $`y_i \sim \mathrm{Poisson}(N I(t_i))`$ under `array[2] real<lower=0> theta` ($`(\beta, \gamma) \sim \mathrm{Lognormal}(0, 1)`$) and `real<lower=0, upper=1> S0` ($`S_0 \sim \mathrm{Beta}(1, 1)`$). [examples/sir_data.json](../examples/sir_data.json) contains $`n = 30`$ pre-peak observations across days $`t \in [1.0, 5.1]`$.

### Step 1: Inspect the baseline advisor report

Running `fit_vi` on `examples/sir.stan` with `examples/sir_data.json` finishes in ~50 ms and prints:

```text
VariationalResult: d=3, draws=2000, threads=4, transport=low_rank, PSIS k_hat=5.009, ESS=0.1%, grad_calls=5419, wall=0.052s
---------------------------------------------------------------------------------------------------------------------------
PosteriorInsights (d=3, rank=3, transport=low_rank, PSIS k_hat=5.009, ESS=0.1%)

Parameter Blocks:
  Block                 Size   Max rho   Med rho  Score res Shape           
  theta                    2      1.24      1.14   326.4929 skewed_or_funnel
  S0                       1      1.25      1.25    98.8252 skewed_or_funnel

Sum-to-Zero (s2z) Collinearity Ridges: none detected (all anchor rho <= 4.0).

Partial-Centering Weights: no hierarchical blocks detected.

Funnel Scale-Parent Couplings: none detected.

Nonlinear Link & Boundary Couplings:
  - theta[1] <-> theta[2] (difference_rate_softplus): Parameterize net growth r = theta[1] - theta[2] = log1p_exp(u_r) and theta[2] = log1p_exp(u_gamma) so theta[1] = theta[2] + r decouples net growth from recovery/decay and avoids the double exponential exp(t * exp(z)) (net rate ~ 0.72; add target += log_inv_logit(u_r) + log_inv_logit(u_gamma)).
  - S0 <-> theta (boundary_lever_arm): S0 is pinned near upper bound 1 (z=+4.40, 96.2 SDs from z=0; 1 - S0 ~ 1.21e-02) and coupled to net growth r (corr=+0.944, implied t_ref - t0 = 3.08). Anchor complement log-odds at the count-weighted rising-phase time t_ref in transformed data and pull back to t0 via u_I0 = logit(i_ref) + z_I_ref - r * (t_ref - t0), S0 = 1 - inv_logit(u_I0) (add target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0)).
```

`PSIS k_hat = 5.009` (`0.1%` ESS) flags that the variational fit stalled, and `Nonlinear Link & Boundary Couplings` explains both geometric causes:

1. **Growth-decay collinearity and double-exponential log link (`difference_rate_softplus`).** While $S(t) \approx 1$, $\mathrm d I / \mathrm d t \approx (\beta - \gamma) I$, so expected counts follow $\lambda(t) \approx N I_0 e^{r t}$ with net growth rate $r = \beta - \gamma$. Pre-peak data constrain $r$ tightly while leaving $\gamma$ wide ($\mathrm{Corr}(\beta, \gamma) = 0.987$ in MCMC), bending $e^{z_1} - e^{z_2} = r$ in log-rate coordinates. Declaring `<lower=0>` also sets $r = e^{z_r}$, making $\lambda(t) \propto \exp(t e^{z_r})$ doubly exponential in $z_r$.
2. **Boundary origin trap and observation lever arm (`boundary_lever_arm`).** `real<lower=0, upper=1> S0` puts unconstrained `z = 0` at $S_0 = 0.50$ ($381.5$ initially infected out of $763$), over 8 logit units from the posterior at $\mathrm{logit}(S_0) = +8.13$. Because $\log\lambda(t) \approx u_{I_0} + r(t - t_0)$ is observed over $t \in [1.0, 5.1]$ (mean $\bar t = 3.05$) rather than at $t_0 = 0$, the advisor's slope $-\mathrm{Cov}(u_{I_0}, r)/\mathrm{Var}(r) = 3.08$ recovers the time lever arm $t_{\mathrm{ref}} - t_0$.

### Step 2: Apply the advisor reparameterization (`examples/sir_reparam.stan`)

[examples/sir_reparam.stan](../examples/sir_reparam.stan) applies both recommendations directly, restricting to a growing outbreak ($\beta > \gamma > 0$) and adding the exact softplus and logistic Jacobians:

```stan
transformed data {
  int k_peak = 1;
  for (i in 2:n_obs) {
    if (y[i] > y[k_peak]) k_peak = i;
  }
  real w_sum = 0.0;
  real wt_sum = 0.0;
  real wy_sum = 0.0;
  for (i in 1:k_peak) {
    real w = y[i] + 0.5;
    w_sum += w;
    wt_sum += w * ts[i];
    wy_sum += w * y[i];
  }
  real t_ref = wt_sum / w_sum;
  real dt_ref = t_ref - t0;
  real i_ref = fmin(0.5, fmax(1.0 / n_pop, (wy_sum / w_sum) / n_pop));
  real logit_i_ref = logit(i_ref);
}

parameters {
  real u_r;     // softplus net growth rate: r = log1p_exp(u_r) = beta - gamma > 0
  real u_gamma; // softplus recovery rate:   gamma = log1p_exp(u_gamma) > 0
  real z_I_ref; // log-odds offset of infected fraction anchored at t_ref
}

transformed parameters {
  real r     = log1p_exp(u_r);
  real gamma = log1p_exp(u_gamma);
  real beta  = gamma + r;
  array[2] real theta = {beta, gamma};

  real u_I0 = logit_i_ref + z_I_ref - r * dt_ref;
  real I0   = inv_logit(u_I0);
  real S0   = 1.0 - I0;
  // ... identical ode_rk45 call ...
}

model {
  theta ~ lognormal(0, 1);
  target += log_inv_logit(u_r) + log_inv_logit(u_gamma);
  target += beta_lpdf(S0 | 1, 1) + log_inv_logit(u_I0) + log1m_inv_logit(u_I0);
  y ~ poisson(lambda);
}
```

Re-running `weftmc vi` on `examples/sir_reparam.stan` clears all warnings, lowers `PSIS k_hat` from `5.009` to `0.579` (`58.7%` ESS; `-0.102` and `85.8%` ESS on the full 15-day outbreak), drops every block's score residual to `0.10–0.28` (`mild_nongaussian`), and raises 4-chain `weftmc.sample` throughput on the 5-day pre-peak split from `3.6 ESS/s` ($\widehat R = 1.04$) to `355.3 ESS/s` ($\widehat R = 1.001$):

```text
PosteriorInsights (d=3, rank=3, transport=low_rank, PSIS k_hat=0.579, ESS=58.7%)

Parameter Blocks:
  Block                 Size   Max rho   Med rho  Score res Shape           
  u_r                      1      1.57      1.57     0.1043 mild_nongaussian
  u_gamma                  1      2.13      2.13     0.2827 mild_nongaussian
  z_I_ref                  1      1.99      1.99     0.1840 mild_nongaussian

Nonlinear Link & Boundary Couplings: none detected.
```
