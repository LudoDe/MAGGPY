"""Fixtures shared by the MAGGPY test suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Directory holding the data files shipped inside the installed package."""
    from maggpy._paths import resolve_data_dir

    path = resolve_data_dir()
    assert path.is_dir(), f"package data directory is missing: {path}"
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded generator, so every stochastic test is reproducible."""
    return np.random.default_rng(20241210)


@pytest.fixture
def mrd_file(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Small, well-formed merger-rate-density file and the arrays it holds."""
    z = np.linspace(0.0, 2.0, 201)
    rate = 10.0 * np.exp(-z)
    path = tmp_path / "mrd.csv"
    pd.DataFrame({"z": z, "rate": rate}).to_csv(path, index=False)
    return path, z, rate
