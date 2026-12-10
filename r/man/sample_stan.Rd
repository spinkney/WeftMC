\name{sample_stan}
\alias{sample_stan}
\alias{sample_ensemble}
\title{Sample Stan Models with WeftMC 4-Chain or Ensemble MCMC}
\usage{
sample_stan(
  stan_model,
  data = NULL,
  chains = 4L,
  draws = 1000L,
  warmup = NULL,
  threads = "auto",
  seed = 911L,
  outputs = TRUE,
  user_header = NULL,
  python = NULL
)

sample_ensemble(
  stan_model,
  data = NULL,
  chains = 80L,
  draws = 50L,
  warmup = NULL,
  threads = "max",
  seed = 911L,
  outputs = TRUE,
  user_header = NULL,
  python = NULL
)
}
\arguments{
\item{stan_model}{Path to a \code{.stan} file, compiled BridgeStan
\code{_model.so}, inline Stan program string, or \code{CmdStanModel}.}

\item{data}{Named R \code{list} of Stan data, path to a Stan JSON file, or
\code{NULL}.}

\item{chains}{Number of chains (default \code{4L} for \code{sample_stan()},
\code{80L} for \code{sample_ensemble()}).}

\item{draws}{Retained draws per chain (default \code{1000L} for
\code{sample_stan()}, \code{50L} for \code{sample_ensemble()}).}

\item{warmup}{Optional number of warmup transitions.}

\item{threads}{Worker threads (\code{"auto"} for \code{sample_stan()},
\code{"max"} for \code{sample_ensemble()}, or a positive integer).}

\item{seed}{Integer random seed (default \code{911L}).}

\item{outputs}{Logical; include \code{transformed parameters} and
\code{generated quantities} in returned draws (default \code{TRUE}).}

\item{user_header}{Optional path to an external C++ \code{USER_HEADER} file.}

\item{python}{Optional explicit path to a Python executable with \code{weftmc}
installed.}
}
\value{
An object of class \code{"weftmc_mcmc"} whose \code{$draws} is a
\pkg{posterior} \code{draws_array} supporting \code{print()},
\code{summary()}, and \pkg{posterior} \code{as_draws*()} methods.
}
\description{
Runs WeftMC variational-warp MCMC in either independent-chain mode
(\code{sample_stan()}) or pooled-warmup parallel ensemble mode
(\code{sample_ensemble()}).
}
