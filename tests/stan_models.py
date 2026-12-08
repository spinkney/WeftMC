"""Compile isolated Stan fixtures once per test process."""
from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import bridgestan

_workspace = TemporaryDirectory(prefix="weftmc-tests-")
_root = Path(__file__).resolve().parents[1]
_sources = {
    "simplex": _root / "examples/simplex.stan",
    "sir": _root / "examples/sir.stan",
    "sir_reparam": _root / "examples/sir_reparam.stan",
    "funnel": _root / "tests/fixtures/funnel.stan",
    "funnel_permuted": _root / "tests/fixtures/funnel_permuted.stan",
    "lotka_volterra": _root / "tests/fixtures/lotka_volterra/lotka_volterra.stan",
    "collatz_centered": _root / "tests/fixtures/collatz/collatz_centered.stan",
    "density_modes": _root / "tests/fixtures/density_modes.stan",
}


@lru_cache(maxsize=None)
def compiled_fixture(name):
    source = _sources[name]
    staged = Path(_workspace.name) / source.name
    copyfile(source, staged)
    return bridgestan.compile_model(staged, make_args=["STAN_THREADS=true"])
