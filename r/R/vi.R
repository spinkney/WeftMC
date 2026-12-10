#' Fit Variational Inference on a Stan Model with WeftMC
#'
#' Fits Stein-IV VI with algebraic blow-up (including native C++17 multi-parent
#' pull-backs), Woodbury conditional transports, Sinh-Arcsinh normal-crossing
#' warps, forward-density latent AIS, Embedded Block-Laplace IS / Block-Diagonal
#' VI, and optional PSIS-gated C++17 NUTS refinement.
#'
#' @param stan_model Path to a \code{.stan} file, a compiled BridgeStan
#'   \code{_model.so}, an inline Stan program string, or a \code{CmdStanModel}.
#' @param data Named R \code{list} of Stan data, path to a Stan JSON file, or
#'   \code{NULL}. Wrap length-1 Stan arrays/vectors in \code{I(x)} or
#'   \code{array(x, dim = 1)} to preserve JSON array brackets.
#' @param draws Number of posterior draws to return (default \code{4000L}).
#' @param refine One of \code{"auto"} (default: runs EBL first when
#'   \code{k_hat > refine_k_threshold}, falling back to 4-chain C++17 NUTS only
#'   if \code{k_hat} stays above threshold), \code{"never"} (pure SR-WeftVI, 0 s
#'   MCMC), or \code{"always"} (always run C++17 NUTS refinement).
#' @param transport Transport family: \code{"auto"} (default), \code{"affine"},
#'   \code{"woodbury"}, or \code{"none"}.
#' @param threads Worker threads: \code{"auto"} (default), \code{"max"}, or a
#'   positive integer.
#' @param seed Integer random seed (default \code{911L}).
#' @param outputs Logical; include \code{transformed parameters} and
#'   \code{generated quantities} in returned draws (default \code{TRUE}).
#' @param rank Optional integer low-rank Stein-IV basis rank.
#' @param refine_k_threshold PSIS \code{k_hat} threshold for \code{refine = "auto"}
#'   (default \code{0.5}).
#' @param user_header Optional path to an external C++ \code{USER_HEADER} file.
#' @param warn_unreliable Logical; warn when unrefined PSIS \code{k_hat > 0.7}
#'   or refinement chains report trajectory health problems (default \code{TRUE}).
#' @param python Optional explicit path to a Python executable with
#'   \code{weftmc} installed.
#' @return An object of class \code{"weftmc_vi"} containing \code{$draws} (a
#'   \pkg{posterior} \code{draws_matrix} or, when refined, 4-chain
#'   \code{draws_array}), \code{$psis}, \code{$reliability},
#'   \code{$selected_kind}, \code{$refined}, \code{$ebl},
#'   \code{$symmetry_orbit}, \code{$wall_seconds}, \code{$compile_seconds}, and
#'   \code{$table}.
#' @export
fit_vi <- function(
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
) {
  if (is.logical(refine) && length(refine) == 1L) {
    refine <- if (isTRUE(refine)) "always" else "never"
  } else {
    refine <- match.arg(refine)
  }
  transport <- match.arg(transport)

  tmp_dir <- tempfile("weftmc_vi_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  draws_csv <- file.path(tmp_dir, "draws.csv")
  meta_json <- file.path(tmp_dir, "meta.json")
  cfg <- list(
    command = "vi",
    model = .resolve_stan_model(stan_model),
    data = .prepare_stan_data(data, tmp_dir),
    draws = as.integer(draws),
    refine = refine,
    transport = transport,
    threads = if (is.numeric(threads)) as.integer(threads) else as.character(threads),
    seed = as.integer(seed),
    outputs = isTRUE(outputs),
    rank = if (is.null(rank)) NULL else as.integer(rank),
    refine_k_threshold = as.numeric(refine_k_threshold),
    user_header = if (is.null(user_header)) NULL else normalizePath(user_header, mustWork = TRUE),
    draws_csv = draws_csv,
    meta_json = meta_json
  )

  meta <- .run_weftmc_bridge(cfg, tmp_dir, python = python)
  draws_obj <- .read_draws_csv(draws_csv, has_chains = isTRUE(meta$has_chains))

  if (
    isTRUE(warn_unreliable) &&
      !is.null(meta$reliability$message) &&
      nzchar(as.character(meta$reliability$message))
  ) {
    warning(meta$reliability$message, call. = FALSE)
  }

  structure(
    list(
      draws = draws_obj,
      psis = meta$psis,
      reliability = meta$reliability,
      selected_kind = meta$selected_kind,
      refined = isTRUE(meta$refined),
      ebl = meta$ebl,
      symmetry_orbit = meta$symmetry_orbit,
      wall_seconds = meta$wall_seconds,
      compile_seconds = meta$compile_seconds,
      gradient_calls = meta$gradient_calls,
      log_density_calls = meta$log_density_calls,
      table = meta$table,
      insights_summary = meta$insights_summary
    ),
    class = "weftmc_vi"
  )
}

#' Fit Pure Singularity-Resolved WeftVI (0 s MCMC)
#'
#' Convenience wrapper calling \code{fit_vi(..., refine = "never")}.
#'
#' @inheritParams fit_vi
#' @return An object of class \code{"weftmc_vi"}.
#' @export
fit_sr_vi <- function(
  stan_model,
  data = NULL,
  draws = 4000L,
  threads = "auto",
  seed = 911L,
  outputs = TRUE,
  user_header = NULL,
  warn_unreliable = TRUE,
  python = NULL
) {
  fit_vi(
    stan_model = stan_model,
    data = data,
    draws = draws,
    refine = "never",
    transport = "auto",
    threads = threads,
    seed = seed,
    outputs = outputs,
    user_header = user_header,
    warn_unreliable = warn_unreliable,
    python = python
  )
}

#' Alias for \code{fit_vi}
#'
#' @inheritParams fit_vi
#' @return An object of class \code{"weftmc_vi"}.
#' @export
weftvi_stan <- fit_vi

#' Diagnose Stan Parameterization Geometry Without MCMC
#'
#' Runs Stein-IV VI to compute variance-inflation ridge ratios, Stan-source
#' partial-centering weights, funnel couplings, and nonlinear boundary levers.
#'
#' @inheritParams fit_vi
#' @param draws Number of pilot draws (default \code{1024L}).
#' @return An object of class \code{"weftmc_insights"}.
#' @export
diagnose_stan <- function(
  stan_model,
  data = NULL,
  draws = 1024L,
  threads = "auto",
  seed = 911L,
  user_header = NULL,
  python = NULL
) {
  tmp_dir <- tempfile("weftmc_diag_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  meta_json <- file.path(tmp_dir, "meta.json")
  cfg <- list(
    command = "diagnose",
    model = .resolve_stan_model(stan_model),
    data = .prepare_stan_data(data, tmp_dir),
    draws = as.integer(draws),
    threads = if (is.numeric(threads)) as.integer(threads) else as.character(threads),
    seed = as.integer(seed),
    user_header = if (is.null(user_header)) NULL else normalizePath(user_header, mustWork = TRUE),
    meta_json = meta_json
  )
  meta <- .run_weftmc_bridge(cfg, tmp_dir, python = python)
  structure(meta, class = "weftmc_insights")
}

#' Automatically Reparameterize a Stan Program
#'
#' Rewrites Stan \code{parameters} blocks with exact Stan 2.36+
#' \code{jacobian +=} reconstructions in \code{transformed parameters}.
#'
#' @inheritParams fit_vi
#' @param guided Logical; if \code{TRUE} (default), run \code{diagnose()} first
#'   to calibrate partial-centering weights from data.
#' @param output_path Optional file path to write the rewritten \code{.stan}
#'   program.
#' @return An object of class \code{"weftmc_reparam"} with \code{$stan_code},
#'   \code{$summary}, and \code{$applied}.
#' @export
reparameterize_stan <- function(
  stan_model,
  data = NULL,
  guided = TRUE,
  output_path = NULL,
  threads = "auto",
  seed = 911L,
  user_header = NULL,
  python = NULL
) {
  tmp_dir <- tempfile("weftmc_reparam_")
  dir.create(tmp_dir, recursive = TRUE)
  on.exit(unlink(tmp_dir, recursive = TRUE), add = TRUE)

  meta_json <- file.path(tmp_dir, "meta.json")
  cfg <- list(
    command = "reparam",
    model = .resolve_stan_model(stan_model),
    data = .prepare_stan_data(data, tmp_dir),
    guided = isTRUE(guided),
    output_path = if (is.null(output_path)) NULL else normalizePath(output_path, mustWork = FALSE),
    threads = if (is.numeric(threads)) as.integer(threads) else as.character(threads),
    seed = as.integer(seed),
    user_header = if (is.null(user_header)) NULL else normalizePath(user_header, mustWork = TRUE),
    meta_json = meta_json
  )
  meta <- .run_weftmc_bridge(cfg, tmp_dir, python = python)
  structure(meta, class = "weftmc_reparam")
}

#' @export
print.weftmc_vi <- function(x, ...) {
  k_txt <- if (is.null(x$psis$k_hat)) "NA" else sprintf("%.3f", as.numeric(x$psis$k_hat))
  cat(sprintf(
    "WeftVI fit (kind=%s, k_hat=%s, refined=%s, wall=%.3fs)\n",
    x$selected_kind,
    k_txt,
    if (isTRUE(x$refined)) "TRUE" else "FALSE",
    as.numeric(x$wall_seconds)
  ))
  cat(x$table, "\n", sep = "")
  invisible(x)
}

#' @export
summary.weftmc_vi <- function(object, ...) {
  posterior::summarise_draws(object$draws, ...)
}

#' @export
as_draws.weftmc_vi <- function(x, ...) posterior::as_draws(x$draws, ...)

#' @export
as_draws_matrix.weftmc_vi <- function(x, ...) posterior::as_draws_matrix(x$draws, ...)

#' @export
as_draws_df.weftmc_vi <- function(x, ...) posterior::as_draws_df(x$draws, ...)

#' @export
as_draws_rvars.weftmc_vi <- function(x, ...) posterior::as_draws_rvars(x$draws, ...)

#' @export
as_draws_array.weftmc_vi <- function(x, ...) posterior::as_draws_array(x$draws, ...)

#' @export
print.weftmc_insights <- function(x, ...) {
  cat(x$summary, "\n", sep = "")
  invisible(x)
}

#' @export
print.weftmc_reparam <- function(x, ...) {
  cat(x$summary, "\n", sep = "")
  invisible(x)
}
