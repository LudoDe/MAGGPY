"""Beaming (geometric) efficiencies for the top-hat jet model."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from maggpy.top_hat.geometric_eff import (
    _calculate_geometric_efficiency_lognormal_raw,
    create_geometric_efficiency_lognormal_interpolator,
    geometric_efficiency_fixed,
    geometric_efficiency_flat,
    geometric_efficiency_flat_midpoint,
    generate_theta_c_lognormal,  # TODO add the other generate theta_c_ functions
)


def test_fixed_efficiency_is_one_minus_cos():
    angles = np.array([0.0, 5.0, 10.0, 30.0])

    expected = 1.0 - np.cos(np.deg2rad(angles))

    np.testing.assert_allclose(geometric_efficiency_fixed(angles), expected)
    assert np.all(np.diff(expected) > 0)


@pytest.mark.parametrize(("theta_min", "theta_max"), [(1.0, 30.0), (10.0, 20.0)])
def test_flat_efficiency_matches_the_numeric_average(theta_min, theta_max):
    numeric = quad(
        lambda theta: 1.0 - np.cos(np.deg2rad(theta)),
        theta_min,
        theta_max,
    )[0] / (theta_max - theta_min)

    assert geometric_efficiency_flat(theta_max, theta_min) == pytest.approx(numeric)


def test_midpoint_and_explicit_bounds_agree():
    assert geometric_efficiency_flat_midpoint(12.0, half_width=6.0) == pytest.approx(
        geometric_efficiency_flat(18.0, 6.0)
    )


def test_midpoint_clamps_lower_bound_and_accepts_arrays():
    # 3.0 - 6.0 is negative and clamped to 1e-3
    assert geometric_efficiency_flat_midpoint(3.0, half_width=6.0) == pytest.approx(
        geometric_efficiency_flat(9.0, 1e-3)
    )

    mids = np.array([3.0, 12.0])
    out = geometric_efficiency_flat_midpoint(mids, half_width=6.0)
    assert out.shape == (2,)


def test_lognormal_interpolator_is_bounded_and_increases_with_the_median():
    interpolator = create_geometric_efficiency_lognormal_interpolator(n_points=51)
    grid = np.linspace(1.0, 25.0, 51)

    values = interpolator(grid)

    assert np.all((values >= 0.0) & (values <= 1.0))
    assert np.all(np.diff(values) > 0)
    assert interpolator(1.0) == pytest.approx(
        _calculate_geometric_efficiency_lognormal_raw(1.0), rel=1e-6
    )

    # Also test if it works away form the grid knots
    assert interpolator(7.3) == pytest.approx(
        _calculate_geometric_efficiency_lognormal_raw(7.3), rel=1e-4
    )
    assert interpolator(0.2) == pytest.approx(interpolator(1.0))
    assert interpolator(50.0) == pytest.approx(interpolator(25.0))


def test_generate_theta_c_lognormal_matches_raw_efficiency():
    np.random.seed(42)
    samples = generate_theta_c_lognormal(theta_c_med=5.0, sigma_theta_c=0.5, n_samples=50_000)

    assert samples.shape == (50_000,)
    assert np.all((samples >= 1.0) & (samples <= 45.0))
    assert np.mean(geometric_efficiency_fixed(samples)) == pytest.approx(
        _calculate_geometric_efficiency_lognormal_raw(5.0, sigma_theta_c=0.5),
        rel=2e-2,
    )
