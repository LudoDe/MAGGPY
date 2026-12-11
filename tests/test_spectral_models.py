"""Analytic properties of the smooth broken power law used by the fit."""

from __future__ import annotations

import numpy as np
import pytest

from maggpy.spectral_models import broken_power_law

DEFAULT_ALPHA = -0.67
DEFAULT_BETA = -2.59
DEFAULT_N = 2.0


def break_energy(e_peak: float, alpha: float, beta_s: float, n: float) -> float:
    """Energy at which the two power-law asymptotes meet (f == 1 there)."""
    eps = (-(2 + alpha) / (2 + beta_s)) ** (1 / (n * (alpha - beta_s)))
    return e_peak / eps


@pytest.mark.parametrize("e_peak", [1.0, 100.0, 10_000.0])
def test_is_unity_at_the_break_energy(e_peak):
    e_break = break_energy(e_peak, DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_N)

    assert broken_power_law(e_break, e_peak) == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize(
    ("alpha", "beta_s", "n"),
    [
        (DEFAULT_ALPHA, DEFAULT_BETA, DEFAULT_N),
        (-1.0, -2.5, 1.0),
        (-0.5, -3.0, 3.0),
    ],
)
def test_asymptotic_slopes_match_the_indices(alpha, beta_s, n):
    e_peak = 100.0
    low = np.array([1e-3, 1e-2]) * e_peak
    high = np.array([1e2, 1e3]) * e_peak

    low_slope = np.diff(np.log(broken_power_law(low, e_peak, alpha, beta_s, n))) / np.diff(
        np.log(low)
    )
    high_slope = np.diff(np.log(broken_power_law(high, e_peak, alpha, beta_s, n))) / np.diff(
        np.log(high)
    )

    assert low_slope[0] == pytest.approx(alpha, rel=1e-2)
    assert high_slope[0] == pytest.approx(beta_s, rel=1e-3)


def test_spectrum_is_positive_and_finite_over_the_fit_range():
    e_peak = 300.0
    energy = np.logspace(-3, 6, 200) * e_peak

    spectrum = broken_power_law(energy, e_peak)

    assert np.all(np.isfinite(spectrum))
    assert np.all(spectrum > 0)


def test_custom_indices_change_the_shape():
    energy = 10.0
    soft = broken_power_law(energy, 300.0, alpha=-1.2, beta_s=-2.6)
    hard = broken_power_law(energy, 300.0, alpha=-0.5, beta_s=-2.6)

    assert hard != soft
