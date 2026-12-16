"""Smoke tests: the installed package and its modules import cleanly."""

from __future__ import annotations

import importlib
import re
from importlib.metadata import PackageNotFoundError, version

import pytest

# Modules that must import with only the core dependencies installed.
#
# Deliberately excluded, will be modifying a lot of the nsbh stuff and plotting stuff in the near future:
# * maggpy.nsbh.montecarlo imports "..montecarlo", which does not exist, so the
#   module is currently unimportable (see proposed/README.md, "Findings").
# * maggpy.plotting_functions.* and maggpy.top_hat.plot need the optional
#   "plot" extra; they are covered by the tutorial notebooks, not by this list.
CORE_MODULES = [
    "maggpy._paths",
    "maggpy.data_io",
    "maggpy.nsbh.init",
    "maggpy.redshift",
    "maggpy.spectral_models",
    "maggpy.structured_jet.init",
    "maggpy.structured_jet.montecarlo",
    "maggpy.structured_jet.posteriors",
    "maggpy.structured_jet.predictions",
    "maggpy.structured_jet.prior_factory",
    "maggpy.top_hat.geometric_eff",
    "maggpy.top_hat.init",
    "maggpy.top_hat.montecarlo",
    "maggpy.utils",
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
