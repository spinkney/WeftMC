library(weftmc)
library(posterior)

# Test Stan data JSON serialization (always runs even without Python)
tmp <- tempfile("weftmc_test_")
dir.create(tmp)
on.exit(unlink(tmp, recursive = TRUE), add = TRUE)

jpath <- weftmc:::.prepare_stan_data(
  list(
    N = 1L,
    flag = TRUE,
    x_arr1 = array(3.5, dim = 1L),
    M = matrix(c(1, 2, 3, 4), nrow = 2L, byrow = TRUE)
  ),
  tmp
)
jtxt <- paste(readLines(jpath), collapse = "")
stopifnot(grepl('"N":1', jtxt, fixed = TRUE))
stopifnot(grepl('"flag":1', jtxt, fixed = TRUE))
stopifnot(grepl('"x_arr1":[3.5]', jtxt, fixed = TRUE))
stopifnot(grepl('"M":[[1,2],[3,4]]', jtxt, fixed = TRUE))

# End-to-end Stan tests when WeftMC Python environment is available
if (weftmc_available()) {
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

  fit_sr <- fit_sr_vi(stan_code, data = dat, draws = 2000L, seed = 911L)
  stopifnot(inherits(fit_sr, "weftmc_vi"))
  stopifnot(!fit_sr$refined)
  stopifnot(identical(ndraws(as_draws_matrix(fit_sr)), 2000L))
  stopifnot(all(c("mu", "tau", "theta[1]", "theta[8]") %in% variables(fit_sr$draws)))
  stopifnot(!"draw" %in% variables(fit_sr$draws))
  s_sr <- summary(fit_sr, mean, sd)
  stopifnot(nrow(s_sr) == 10L)
  rv <- as_draws_rvars(fit_sr)
  stopifnot(length(rv$theta) == 8L)

  fit_auto <- fit_vi(stan_code, data = dat, draws = 2000L, refine = "auto", seed = 911L)
  stopifnot(inherits(fit_auto, "weftmc_vi"))
  stopifnot(fit_auto$psis$k_hat <= 0.5)

  ins <- diagnose_stan(stan_code, data = dat, draws = 512L, seed = 911L)
  stopifnot(inherits(ins, "weftmc_insights"))
  stopifnot(nzchar(ins$summary))

  rep <- reparameterize_stan(stan_code, data = dat, guided = TRUE, seed = 911L)
  stopifnot(inherits(rep, "weftmc_reparam"))
  stopifnot(nzchar(rep$stan_code))

  mc <- sample_stan(stan_code, data = dat, chains = 2L, draws = 250L, seed = 911L)
  stopifnot(inherits(mc, "weftmc_mcmc"))
  stopifnot(identical(nchains(mc$draws), 2L))
  stopifnot(identical(niterations(mc$draws), 250L))
  s_mc <- summary(mc)
  stopifnot("rhat" %in% names(s_mc))
}
