.resolve_stan_model <- function(stan_model) {
  if (inherits(stan_model, "CmdStanModel")) {
    sf <- stan_model$stan_file()
    if (!is.character(sf) || length(sf) != 1L || !file.exists(sf)) {
      stop("CmdStanModel object does not have a valid stan_file().", call. = FALSE)
    }
    return(normalizePath(sf, mustWork = TRUE))
  }
  if (!is.character(stan_model) || length(stan_model) < 1L) {
    stop(
      "'stan_model' must be a .stan path, BridgeStan _model.so path, inline Stan string, or CmdStanModel.",
      call. = FALSE
    )
  }
  if (length(stan_model) == 1L && !grepl("\n", stan_model, fixed = TRUE) && file.exists(stan_model)) {
    return(normalizePath(stan_model, mustWork = TRUE))
  }
  paste(stan_model, collapse = "\n")
}

.sanitize_stan_datum <- function(x) {
  if (is.factor(x)) {
    x <- as.integer(x)
  } else if (is.logical(x)) {
    x <- as.integer(x)
  }
  # Preserve 1D arrays of length 1 as JSON arrays rather than unboxing to scalars.
  if (is.array(x) && length(dim(x)) == 1L) {
    return(I(as.vector(x)))
  }
  x
}

.prepare_stan_data <- function(data, tmp_dir) {
  if (is.null(data)) {
    return(NULL)
  }
  if (is.character(data) && length(data) == 1L) {
    if (!file.exists(data)) {
      stop("Data file not found: ", data, call. = FALSE)
    }
    return(normalizePath(data, mustWork = TRUE))
  }
  if (is.list(data)) {
    clean_list <- lapply(data, .sanitize_stan_datum)
    data_path <- file.path(tmp_dir, "data.json")
    jsonlite::write_json(
      clean_list,
      data_path,
      auto_unbox = TRUE,
      digits = NA,
      matrix = "rowmajor"
    )
    return(data_path)
  }
  stop("'data' must be NULL, a named list, or a path to a Stan JSON data file.", call. = FALSE)
}

.run_weftmc_bridge <- function(cfg, tmp_dir, python = NULL) {
  py <- weftmc_python(python = python, error = TRUE)
  bridge <- system.file("python", "weftmc_r_bridge.py", package = "weftmc")
  if (!nzchar(bridge) || !file.exists(bridge)) {
    stop("Internal weftmc R bridge script not found.", call. = FALSE)
  }

  cfg_json <- file.path(tmp_dir, "cfg.json")
  jsonlite::write_json(cfg, cfg_json, auto_unbox = TRUE, null = "null")

  out <- suppressWarnings(
    system2(py, args = c(shQuote(bridge), shQuote(cfg_json)), stdout = TRUE, stderr = TRUE)
  )
  status <- attr(out, "status")
  if (!is.null(status) && !identical(as.integer(status), 0L)) {
    msg <- paste(utils::tail(out, 25L), collapse = "\n")
    stop("weftmc failed (exit status ", status, "):\n", msg, call. = FALSE)
  }
  jsonlite::fromJSON(cfg$meta_json, simplifyVector = TRUE)
}

.read_draws_csv <- function(path, has_chains = FALSE) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    raw_df <- data.table::fread(path, data.table = FALSE, check.names = FALSE)
  } else {
    raw_df <- utils::read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  }

  if (isTRUE(has_chains) && all(c("chain", "draw") %in% names(raw_df))) {
    var_cols <- setdiff(names(raw_df), c("chain", "draw"))
    chains <- sort(unique(raw_df$chain))
    draws <- sort(unique(raw_df$draw))
    n_c <- length(chains)
    n_d <- length(draws)
    n_v <- length(var_cols)

    ord <- order(raw_df$chain, raw_df$draw)
    mat <- as.matrix(raw_df[ord, var_cols, drop = FALSE])
    storage.mode(mat) <- "double"

    arr <- array(NA_real_, dim = c(n_d, n_c, n_v), dimnames = list(
      iteration = NULL,
      chain = NULL,
      variable = var_cols
    ))
    for (ci in seq_len(n_c)) {
      r0 <- (ci - 1L) * n_d + 1L
      r1 <- ci * n_d
      arr[, ci, ] <- mat[r0:r1, , drop = FALSE]
    }
    return(posterior::as_draws_array(arr))
  }

  var_cols <- setdiff(names(raw_df), c("draw", "chain"))
  mat <- as.matrix(raw_df[, var_cols, drop = FALSE])
  storage.mode(mat) <- "double"
  colnames(mat) <- var_cols
  posterior::as_draws_matrix(mat)
}
