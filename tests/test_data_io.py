"""Readers for the catalogue."""

from __future__ import annotations

import numpy as np
import pytest

from maggpy._paths import PACKAGE_DATA_DIR, resolve_data_dir
from maggpy.data_io import catalogue_prep
from maggpy.utils import DEFAULT_LIMITS


def test_resolve_data_dir_defaults_to_package_data():
    resolved = resolve_data_dir()

    assert resolved == PACKAGE_DATA_DIR
    assert resolved.is_dir()


def test_resolve_data_dir_accepts_a_custom_path(tmp_path):
    assert resolve_data_dir(tmp_path) == tmp_path.resolve()


def test_package_ships_the_required_data_files(data_dir):
    expected = [
        "burst_catalog.dat",
        "mrd_fiducial/fiducial_A1_0_BNS.csv",
    ]

    for relative_path in expected:
        assert (data_dir / relative_path).is_file(), relative_path


def test_catalogue_prep_applies_the_default_limits(data_dir):
    result = catalogue_prep(data_dir)

    triggered = result["df_trig"]
    shaped = result["df_shape"]

    assert len(triggered) > 0
    assert len(shaped) > 0
    assert set(shaped.index).issubset(triggered.index)
    assert (triggered["FLUX_BATSE_64"] > DEFAULT_LIMITS["F_LIM"]).all()
    assert (triggered["T90"] < DEFAULT_LIMITS["T90_LIM"]).all()
    assert (shaped["PFLX_COMP_EPEAK"] > DEFAULT_LIMITS["EP_LIM_LOWER"]).all()
    assert (shaped["PFLX_COMP_EPEAK"] < DEFAULT_LIMITS["EP_LIM_UPPER"]).all()


def test_catalogue_prep_returns_consistent_counts_and_rate(data_dir):
    result = catalogue_prep(data_dir)

    triggered = result["df_trig"]
    shaped = result["df_shape"]
    trigger_years = (triggered["TRIGGER_TIME"].max() - triggered["TRIGGER_TIME"].min()) / 365.25

    assert result["triggered_events"] == len(triggered)
    assert result["trigger_years"] == pytest.approx(trigger_years)
    assert result["c_det"] == pytest.approx(len(triggered) / trigger_years)
    np.testing.assert_allclose(result["pflux"], shaped["FLUX_BATSE_64"])
    np.testing.assert_allclose(result["t90"], shaped["T90"])
    np.testing.assert_allclose(result["fluence"], shaped["FLUENCE_BATSE"])
    np.testing.assert_allclose(result["epeak"], shaped["PFLX_COMP_EPEAK"])
    np.testing.assert_allclose(result["trigger_time"], shaped["TRIGGER_TIME"])


def test_a_stricter_flux_limit_keeps_a_subset(data_dir):
    loose = catalogue_prep(data_dir)
    strict = catalogue_prep(data_dir, limits={**DEFAULT_LIMITS, "F_LIM": 10.0})

    assert 0 < len(strict["df_trig"]) <= len(loose["df_trig"])
    assert set(strict["df_trig"].index).issubset(loose["df_trig"].index)


def test_catalogue_prep_strict_boundaries_on_synthetic_data(tmp_path):
    import pandas as pd

    df = pd.DataFrame(
        {
            "FLUX_BATSE_64": [4.0, 10.0, 10.0, 10.0, 10.0],
            "T90": [1.0, 2.0, 1.0, 1.0, 1.0],
            "FLUENCE_BATSE": [1e-6, 1e-6, 1e-6, 2e-6, 3e-6],
            "PFLX_COMP_EPEAK": [100.0, 100.0, 50.0, 200.0, 10_000.0],
            "TRIGGER_TIME": [0.0, 10.0, 0.0, 365.25, 730.50],
        }
    )
    df.to_csv(tmp_path / "burst_catalog.dat", index=False)

    limits = {"F_LIM": 4.0, "T90_LIM": 2.0, "EP_LIM_LOWER": 50.0, "EP_LIM_UPPER": 10_000.0}
    res = catalogue_prep(tmp_path, limits=limits)

    # Rows 0 (flux == 4) and 1 (T90 == 2) fail trigger; rows 2, 3, 4 pass trigger
    assert res["triggered_events"] == 3
    assert res["trigger_years"] == pytest.approx(2.0)
    assert res["c_det"] == pytest.approx(1.5)
    # Only row 3 strictly satisfies 50 < epeak < 10_000
    assert len(res["df_shape"]) == 1
    np.testing.assert_allclose(res["epeak"], [200.0])


def test_resolve_data_dir_accepts_str_and_tilde(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows

    assert resolve_data_dir(str(tmp_path)) == tmp_path.resolve()
    assert resolve_data_dir("~/sub") == (tmp_path / "sub").resolve()
