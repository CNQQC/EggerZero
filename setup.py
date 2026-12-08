"""Build script for optional C++17 pybind11 extension (`egger._native_fast`)."""

from __future__ import annotations

from setuptools import setup

ext_modules = []
cmdclass = {}

try:
    from pybind11.setup_helpers import Pybind11Extension, build_ext

    ext_modules = [
        Pybind11Extension(
            "egger._native_fast",
            ["egger/native_fast.cpp"],
            cxx_std=17,
            optional=True,
        )
    ]
    cmdclass = {"build_ext": build_ext}
except ImportError:
    pass

setup(
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
