.weftmc_env <- new.env(parent = emptyenv())

.weftmc_config_file <- function() {
  file.path(tools::R_user_dir("weftmc", which = "config"), "python")
}

.can_import_weftmc <- function(py) {
  if (!is.character(py) || length(py) != 1L || !nzchar(py) || !file.exists(py)) {
    return(FALSE)
  }
  rc <- tryCatch(
    suppressWarnings(
      system2(py, args = c("-c", shQuote("import weftmc")), stdout = FALSE, stderr = FALSE)
    ),
    error = function(e) 1L
  )
  identical(as.integer(rc), 0L)
}

.clean_python_path <- function(p) {
  p <- path.expand(p)
  # Normalize the parent directory without resolving the final symlink so
  # Python virtualenvs (.venv/bin/python -> base python3) keep pyvenv.cfg intact.
  dir_p <- dirname(p)
  base_p <- basename(p)
  if (dir.exists(dir_p)) {
    return(file.path(normalizePath(dir_p, mustWork = FALSE), base_p))
  }
  p
}

#' Configure the Python executable used by weftmc
#'
#' Sets the Python executable (containing the installed \code{weftmc} Python
#' package) used by R functions in this package.
#'
#' @param path Path to a Python executable that can \code{import weftmc}.
#' @param persist Logical; if \code{TRUE}, save \code{path} in the user config
#'   directory (\code{tools::R_user_dir("weftmc", "config")}) so future R
#'   sessions find it automatically.
#' @return The normalized Python path, invisibly.
#' @export
set_weftmc_python <- function(path, persist = FALSE) {
  if (!is.character(path) || length(path) != 1L || !nzchar(path)) {
    stop("'path' must be a non-empty character string.", call. = FALSE)
  }
  norm_path <- .clean_python_path(path)
  if (!file.exists(norm_path)) {
    stop("Python executable not found: ", norm_path, call. = FALSE)
  }
  if (!.can_import_weftmc(norm_path)) {
    stop(
      "Python executable at '", norm_path,
      "' cannot import 'weftmc'. Install WeftMC into that environment first.",
      call. = FALSE
    )
  }
  .weftmc_env$python <- norm_path
  options(weftmc.python = norm_path)
  if (isTRUE(persist)) {
    cfg <- .weftmc_config_file()
    dir.create(dirname(cfg), recursive = TRUE, showWarnings = FALSE)
    writeLines(norm_path, cfg)
  }
  invisible(norm_path)
}

#' Locate the Python executable with weftmc installed
#'
#' Searches explicit argument, \code{getOption("weftmc.python")},
#' \code{Sys.getenv("WEFTMC_PYTHON")}, saved user config, active virtual or
#' conda environments, \code{weftmc} on \code{PATH}, a local \code{.venv}, and
#' \code{python3} on \code{PATH}.
#'
#' @param python Optional explicit path to a Python executable.
#' @param error Logical; if \code{TRUE} (default), throw an informative error
#'   when no Python environment with \code{weftmc} is found.
#' @return Path to the resolved Python executable, or \code{NULL} if
#'   \code{error = FALSE} and none was found.
#' @export
weftmc_python <- function(python = NULL, error = TRUE) {
  if (!is.null(python)) {
    cand <- .clean_python_path(python)
    if (.can_import_weftmc(cand)) {
      return(cand)
    }
    if (isTRUE(error)) {
      stop("Specified Python executable cannot import 'weftmc': ", cand, call. = FALSE)
    }
    return(NULL)
  }

  candidates <- character()
  opt_py <- getOption("weftmc.python")
  if (is.character(opt_py) && length(opt_py) == 1L && nzchar(opt_py)) {
    candidates <- c(candidates, path.expand(opt_py))
  }
  env_py <- Sys.getenv("WEFTMC_PYTHON", unset = "")
  if (nzchar(env_py)) {
    candidates <- c(candidates, path.expand(env_py))
  }
  if (!is.null(.weftmc_env$python)) {
    candidates <- c(candidates, .weftmc_env$python)
  }
  cfg_file <- .weftmc_config_file()
  if (file.exists(cfg_file)) {
    lines <- trimws(readLines(cfg_file, warn = FALSE))
    lines <- lines[nzchar(lines)]
    if (length(lines) > 0L) {
      candidates <- c(candidates, path.expand(lines[1L]))
    }
  }

  weft_cli <- unname(Sys.which("weftmc"))
  if (nzchar(weft_cli)) {
    bin_dir <- dirname(weft_cli)
    candidates <- c(
      candidates,
      file.path(bin_dir, "python"),
      file.path(bin_dir, "python3"),
      file.path(bin_dir, "python.exe")
    )
  }

  for (env_var in c("VIRTUAL_ENV", "CONDA_PREFIX")) {
    prefix <- Sys.getenv(env_var, unset = "")
    if (nzchar(prefix)) {
      candidates <- c(
        candidates,
        file.path(prefix, "bin", "python"),
        file.path(prefix, "Scripts", "python.exe")
      )
    }
  }

  candidates <- c(
    candidates,
    file.path(getwd(), ".venv", "bin", "python"),
    file.path(getwd(), ".venv", "Scripts", "python.exe"),
    unname(Sys.which("python3")),
    unname(Sys.which("python"))
  )

  candidates <- unique(candidates[nzchar(candidates)])
  for (cand in candidates) {
    norm_cand <- .clean_python_path(cand)
    if (.can_import_weftmc(norm_cand)) {
      .weftmc_env$python <- norm_cand
      return(norm_cand)
    }
  }

  if (isTRUE(error)) {
    stop(
      "Could not find a Python executable with 'weftmc' installed.\n",
      "Point R to your WeftMC environment with:\n",
      "  weftmc::set_weftmc_python(\"/path/to/.venv/bin/python\", persist = TRUE)\n",
      "or set the WEFTMC_PYTHON environment variable.",
      call. = FALSE
    )
  }
  NULL
}

#' Check whether the WeftMC Python engine is available
#'
#' @param python Optional explicit path to a Python executable.
#' @return Logical scalar (\code{TRUE} if \code{weftmc} can be imported).
#' @export
weftmc_available <- function(python = NULL) {
  !is.null(weftmc_python(python = python, error = FALSE))
}
