\name{diagnose_stan}
\alias{diagnose_stan}
\alias{reparameterize_stan}
\title{Diagnose and Automatically Reparameterize Stan Models}
\usage{
diagnose_stan(
  stan_model,
  data = NULL,
  draws = 1024L,
  threads = "auto",
  seed = 911L,
  user_header = NULL,
  python = NULL
)

reparameterize_stan(
  stan_model,
  data = NULL,
  guided = TRUE,
  output_path = NULL,
  threads = "auto",
  seed = 911L,
  user_header = NULL,
  python = NULL
)
}
\arguments{
\item{stan_model}{Path to a \code{.stan} file, inline Stan program string, or
\code{CmdStanModel}. \code{diagnose_stan()} also accepts a compiled BridgeStan
\code{_model.so}.}

\item{data}{Named R \code{list} of Stan data, path to a Stan JSON file, or
\code{NULL}.}

\item{draws}{Number of pilot draws for \code{diagnose_stan()} (default \code{1024L}).}

\item{guided}{Logical; if \code{TRUE} (default), run \code{diagnose()} first to
calibrate partial-centering weights from data.}

\item{output_path}{Optional path to write the rewritten \code{.stan} program.}

\item{threads}{Worker threads: \code{"auto"}, \code{"max"}, or a positive integer.}

\item{seed}{Integer random seed (default \code{911L}).}

\item{user_header}{Optional path to an external C++ \code{USER_HEADER} file.}

\item{python}{Optional explicit path to a Python executable with \code{weftmc}
installed.}
}
\value{
\code{diagnose_stan()} returns an object of class \code{"weftmc_insights"} with
\code{$summary}, \code{$parameter_names}, \code{$ridge_ratios},
\code{$marginal_scales}, \code{$conditional_scales}, and \code{$psis}.
\code{reparameterize_stan()} returns an object of class \code{"weftmc_reparam"}
with \code{$stan_code}, \code{$summary}, and \code{$applied}.
}
\description{
\code{diagnose_stan()} extracts variance-inflation ridge ratios, centering
weights, funnel couplings, and nonlinear boundary levers from Stein-IV VI
without running MCMC. \code{reparameterize_stan()} rewrites Stan 2.36+ programs
with exact \code{jacobian +=} blocks.
}
