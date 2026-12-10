.run_sample_impl <- function(
  command,
  stan_model,
  data,
  chains,
  draws,
  warmup,
  threads,
  seed,
  outputs,
  user_header,
  python
) {
  tmp_dir <- tempfile("weftmc_mcmc_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  draws_csv <- file.path(tmp_dir, "draws.csv")
  meta_json <- file.path(tmp_dir, "meta.json")
  cfg <- list(
    command = command,
    model = .resolve_stan_model(stan_model),
    data = .prepare_stan_data(data, tmp_dir),
    chains = as.integer(chains),
    draws = as.integer(draws),
    warmup = if (is.null(warmup)) NULL else as.integer(warmup),
    threads = if (is.numeric(threads)) as.integer(threads) else as.character(threads),
    seed = as.integer(seed),
    outputs = isTRUE(outputs),
    user_header = if (is.null(user_header)) NULL else normalizePath(user_header, mustWork = TRUE),
    draws_csv = draws_csv,
    meta_json = meta_json
  )

  meta <- .run_weftmc_bridge(cfg, tmp_dir, python = python)
  draws_arr <- .read_draws_csv(draws_csv, has_chains = TRUE)
  structure(
    list(
      draws = draws_arr,
      wall_seconds = meta$wall_seconds,
      compile_seconds = meta$compile_seconds,
      production_kernel = meta$production_kernel,
      gradient_calls = meta$gradient_calls,
      health = meta$health,
      table = meta$table
    ),
    class = "weftmc_mcmc"
  )
}

#' Sample a Stan Model with Independent-Chain WeftMC
#'
#' Runs 4-chain (default) WeftMC MCMC using variational coordinate warps and
#' PSIS-gated multiple-try Metropolis or NUTS.
#'
#' @inheritParams fit_vi
#' @param chains Number of MCMC chains (default \code{4L}).
#' @param draws Retained draws per chain (default \code{1000L}).
#' @param warmup Optional number of warmup transitions.
#' @return An object of class \code{"weftmc_mcmc"} whose \code{$draws} is a
#'   \pkg{posterior} \code{draws_array}.
#' @export
sample_stan <- function(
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
) {
  .run_sample_impl(
    command = "sample",
    stan_model = stan_model,
    data = data,
    chains = chains,
    draws = draws,
    warmup = warmup,
    threads = threads,
    seed = seed,
    outputs = outputs,
    user_header = user_header,
    python = python
  )
}

#' Sample a Stan Model with Massively Parallel WeftMC Ensemble MCMC
#'
#' Runs short parallel chains (default \code{80 x 50}) with pooled warmup and
#' nested R-hat diagnostics.
#'
#' @inheritParams sample_stan
#' @param chains Number of ensemble chains (default \code{80L}).
#' @param draws Retained draws per chain (default \code{50L}).
#' @param threads Worker threads (default \code{"max"}).
#' @return An object of class \code{"weftmc_mcmc"} whose \code{$draws} is a
#'   \pkg{posterior} \code{draws_array}.
#' @export
sample_ensemble <- function(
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
) {
  .run_sample_impl(
    command = "sample_ensemble",
    stan_model = stan_model,
    data = data,
    chains = chains,
    draws = draws,
    warmup = warmup,
    threads = threads,
    seed = seed,
    outputs = outputs,
    user_header = user_header,
    python = python
  )
}

#' @export
print.weftmc_mcmc <- function(x, ...) {
  cat(x$table, "\n", sep = "")
  invisible(x)
}

#' @export
summary.weftmc_mcmc <- function(object, ...) {
  posterior::summarise_draws(object$draws, ...)
}

#' @export
as_draws.weftmc_mcmc <- function(x, ...) posterior::as_draws(x$draws, ...)

#' @export
as_draws_array.weftmc_mcmc <- function(x, ...) posterior::as_draws_array(x$draws, ...)

#' @export
as_draws_matrix.weftmc_mcmc <- function(x, ...) posterior::as_draws_matrix(x$draws, ...)

#' @export
as_draws_df.weftmc_mcmc <- function(x, ...) posterior::as_draws_df(x$draws, ...)

#' @export
as_draws_rvars.weftmc_mcmc <- function(x, ...) posterior::as_draws_rvars(x$draws, ...)
