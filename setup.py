"""Build the native C and C++17 ctypes libraries into platform wheels."""
from pathlib import Path
import sys

from setuptools import Extension, setup

cpp_flags = ["-std=c++17", "-O3", "-ffp-contract=off"]
link_flags = ["-pthread"] if sys.platform != "win32" else []
if sys.platform != "win32":
    cpp_flags.append("-pthread")

setup(
    ext_modules=[
        Extension(
            "weftmc._native.batch",
            ["native/batch.c"],
            libraries=["m"],
            extra_compile_args=["-std=c99", "-O3"],
        ),
        Extension(
            "weftmc._native.kernel",
            ["native/weft_kernel.cpp"],
            include_dirs=["native/include"],
            depends=[str(p) for p in sorted(Path("native/include").rglob("*.hpp"))],
            extra_compile_args=cpp_flags,
            extra_link_args=link_flags,
            language="c++",
        ),
    ],
    license_files=["LICENSE", "licenses/*", "NOTICE.md"],
)
