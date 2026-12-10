# weftmc (R package)

R interface to [WeftMC](https://github.com/spinkney/WeftMC) for Singularity-Resolved WeftVI (`fit_sr_vi`), Embedded Block-Laplace IS and PSIS-gated NUTS refinement (`fit_vi`), structural diagnostics (`diagnose_stan`), automatic Stan reparameterization (`reparameterize_stan`), and 4-chain or 80-chain ensemble MCMC (`sample_stan`, `sample_ensemble`). Returned draws are `posterior` objects (`draws_matrix` or `draws_array`) with `as_draws*()` and `summary()` methods.

## Installation

Install the Python `weftmc` package into an environment first, then install the R package from this directory:

```bash
R CMD INSTALL r
```

Or from GitHub:

```r
remotes::install_github("spinkney/WeftMC", subdir = "r")
```

If `weftmc` lives in a virtual environment not on `PATH`, register its Python executable once:

```r
weftmc::set_weftmc_python("/path/to/WeftMC/.venv/bin/python", persist = TRUE)
```

## Example

```r
library(weftmc)
library(posterior)

stan_code <- "
data {
  int<lower=0> J;
  array[J] real y;
  array[J] real<lower=0> sigma;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[J] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau);
  y ~ normal(theta, sigma);
}
"

dat <- list(
  J = 8L,
  y = c(28, 8, -3, 7, -1, 1, 18, 12),
  sigma = c(15, 10, 16, 11, 9, 11, 10, 18)
)

fit <- fit_vi(stan_code, data = dat, draws = 4000, refine = "auto")
fit_sr <- fit_sr_vi(stan_code, data = dat, draws = 4000)

summary(fit, mean, sd, quantile2)
rv <- as_draws_rvars(fit)
```
