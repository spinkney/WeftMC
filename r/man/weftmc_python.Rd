\name{weftmc_python}
\alias{weftmc_python}
\alias{set_weftmc_python}
\alias{weftmc_available}
\title{Configure and Locate the WeftMC Python Engine}
\usage{
set_weftmc_python(path, persist = FALSE)

weftmc_python(python = NULL, error = TRUE)

weftmc_available(python = NULL)
}
\arguments{
\item{path}{Path to a Python executable that can \code{import weftmc}.}

\item{persist}{Logical; if \code{TRUE}, save \code{path} in
\code{tools::R_user_dir("weftmc", "config")} for future R sessions.}

\item{python}{Optional explicit path to a Python executable.}

\item{error}{Logical; if \code{TRUE} (default), throw an error when no Python
environment with \code{weftmc} is found.}
}
\value{
\code{set_weftmc_python()} returns the normalized path invisibly.
\code{weftmc_python()} returns the resolved executable path (or \code{NULL}
when \code{error = FALSE} and unavailable). \code{weftmc_available()} returns a
logical scalar.
}
\description{
Helpers to locate, check, and persist the Python executable backing the
\pkg{weftmc} R interface.
}
