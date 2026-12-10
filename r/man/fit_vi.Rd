\name{fit_vi}
\alias{fit_vi}
\alias{fit_sr_vi}
\alias{weftvi_stan}
\title{Fit Variational Inference on a Stan Model with WeftMC}
\usage{
fit_vi(
  stan_model,
  data = NULL,
  draws = 4000L,
  refine = c("auto", "never", "always"),
  transport = c("auto", "affine", "woodbury", "none"),
  threads = "auto",
  seed = 911L,
  outputs = TRUE,
  rank = NULL,
  refine_k_threshold = 0.5,
  user_header = NULL,
  warn_unreliable = TRUE,
  python = NULL
)

fit_sr_vi(
  stan_model,
  data = NULL,
  draws = 4000L,
  threads = "auto",
  seed = 911L,
  outputs = TRUE,
  user_header = NULL,
  warn_unreliable = TRUE,
  python = NULL
)

weftvi_stan(
  stan_model,
  data = NULL,
  draws = 4000L,
  refine = c("auto", "never", "always"),
  transport = c("auto", "affine", "woodbury", "none"),
  threads = "auto",
  seed = 911L,
  outputs = TRUE,
  rank = NULL,
  refine_k_threshold = 0.5,
  user_header = NULL,
  warn_unreliable = TRUE,
  python = NULL
)
}
\arguments{
\item{stan_model}{Path to a \code{.stan} file, a compiled BridgeStan
\code{_model.so}, an inline Stan program string, or a \code{CmdStanModel}.}

\item{data}{Named R \code{list} of Stan data, path to a Stan JSON file, or
\code{NULL}. Wrap length-1 Stan arrays in \code{I(x)} or
\code{array(x, dim = 1)} to preserve JSON array brackets.}

\item{draws}{Number of posterior draws to return (default \code{4000L}).}

\item{refine}{One of \code{"auto"} (default: attempts Embedded Block-Laplace IS
when \code{k_hat > refine_k_threshold}, falling back to 4-chain C++17 NUTS only
if \code{k_hat} stays above threshold), \code{"never"} (pure SR-WeftVI, 0 s
MCMC), or \code{"always"} (always run C++17 NUTS refinement).}

\item{transport}{Transport family: \code{"auto"}, \code{"affine"},
\code{"woodbury"}, or \code{"none"}.}

\item{threads}{Worker threads: \code{"auto"}, \code{"max"}, or a positive integer.}

\item{seed}{Integer random seed (default \code{911L}).}

\item{outputs}{Logical; include \code{transformed parameters} and
\code{generated quantities} in returned draws (default \code{TRUE}).}

\item{rank}{Optional integer low-rank Stein-IV basis rank.}

\item{refine_k_threshold}{PSIS \code{k_hat} threshold for \code{refine = "auto"}
(default \code{0.5}).}

\item{user_header}{Optional path to an external C++ \code{USER_HEADER} file.}

\item{warn_unreliable}{Logical; warn when unrefined PSIS \code{k_hat > 0.7} or
refinement chains report trajectory health problems (default \code{TRUE}).}

\item{python}{Optional explicit path to a Python executable with \code{weftmc}
installed.}
}
\value{
An object of class \code{"weftmc_vi"} with \code{$draws} (a \pkg{posterior}
\code{draws_matrix} or, when refined, a 4-chain \code{draws_array}),
\code{$psis}, \code{$reliability}, \code{$selected_kind}, \code{$refined},
\code{$ebl}, \code{$symmetry_orbit}, \code{$wall_seconds},
\code{$compile_seconds}, and \code{$table}. Supports \code{print()},
\code{summary()}, and \pkg{posterior} \code{as_draws*()} methods.
}
\description{
Fits WeftMC Stein-IV VI with algebraic blow-up, Woodbury conditional transports,
Sinh-Arcsinh normal-crossing warps, forward-density latent AIS, native C++17
Embedded Block-Laplace IS and Block-Diagonal VI, machine-verified exact symmetry
orbits, and optional PSIS-gated C++17 NUTS refinement.
}
\examples{
\dontrun{
library(weftmc)
library(posterior)

stan_code <- "
data { int<lower=0> J; array[J] real y; array[J] real<lower=0> sigma; }
parameters { real mu; real<lower=0> tau; vector[J] theta; }
model {
  mu ~ normal(0, 5); tau ~ cauchy(0, 5);
  theta ~ normal(mu, tau); y ~ normal(theta, sigma);
}
"
dat <- list(J = 8L, y = c(28, 8, -3, 7, -1, 1, 18, 12),
            sigma = c(15, 10, 16, 11, 9, 11, 10, 18))

fit <- fit_vi(stan_code, data = dat, refine = "auto")
summary(fit)
rv <- as_draws_rvars(fit)
}
}
