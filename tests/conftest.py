"""Fixtures shared by the MAGGPY test suite."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def data_dir() -> Path:
    """Directory holding the data files shipped inside the installed package."""
    from maggpy._paths import resolve_data_dir

    path = resolve_data_dir()
    assert path.is_dir(), f"package data directory is missing: {path}"
    return path
