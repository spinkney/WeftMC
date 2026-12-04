"""Locate installed shared libraries without importing them as Python modules."""
from importlib.util import find_spec
from pathlib import Path


def library_path(name):
    spec = find_spec(f"{__name__}.{name}")
    if spec is None or spec.origin is None:
        raise ImportError(f"Missing WeftMC native kernel '{name}'. Install the project with python -m pip install .")
    return Path(spec.origin)
