"""Smoke tests: the installed package and its modules import cleanly."""

from __future__ import annotations

import importlib
import re
from importlib.metadata import PackageNotFoundError, version

import pytest

CORE_MODULES = [
    "maggpy.data_io",
    "maggpy.forward",
    "maggpy.mrd",
    "maggpy.population",
    "maggpy.prediction",
    "maggpy.sampling",
]


def test_version_is_well_formed():
    import maggpy

    assert re.fullmatch(r"\d+(?:\.\d+)+(?:[.\-+]?[0-9A-Za-z.\-+]+)?", maggpy.__version__)


def test_installed_metadata_matches_module_version():
    import maggpy

    try:
        installed_version = version("maggpy")
    except PackageNotFoundError:
        pytest.skip("MAGGPY is not installed; run 'pip install -e .'")

    assert installed_version == maggpy.__version__


@pytest.mark.parametrize("module", CORE_MODULES)
def test_core_modules_import(module):
    assert importlib.import_module(module) is not None
