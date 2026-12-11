"""Redshift distribution built from a merger-rate-density curve."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

from maggpy.redshift import get_redshift_quantities, sample_from_mrd, get_mrd_rate_interpolator


def test_quantities_are_returned_and_normalised(mrd_file):
    path, z_expected, rate_expected = mrd_file

    total_rate, local_rate, z_grid, density = get_redshift_quantities(path)

    assert total_rate > 0
    assert local_rate == pytest.approx(rate_expected[0])
    np.testing.assert_allclose(z_grid, z_expected)
    assert np.all(density >= 0)
    assert trapezoid(density, z_grid) == pytest.approx(1.0, rel=1e-12)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_redshift_quantities(tmp_path / "does_not_exist.csv")


def test_samples_follow_the_redshift_density(mrd_file):
    path, _, _ = mrd_file
    _, _, z_grid, density = get_redshift_quantities(path)
    samples = sample_from_mrd(z_grid, density, 20_000, rng=np.random.default_rng(7))

    below_one = z_grid <= 1.0
    expected_fraction = trapezoid(density[below_one], z_grid[below_one])

    assert samples.shape == (20_000,)
    assert samples.min() >= z_grid[0]
    assert samples.max() <= z_grid[-1]
    assert np.mean(samples <= 1.0) == pytest.approx(expected_fraction, abs=0.02)


def test_sampling_is_reproducible(mrd_file):
    path, _, _ = mrd_file
    _, _, z_grid, density = get_redshift_quantities(path)

    first = sample_from_mrd(z_grid, density, 500, rng=np.random.default_rng(3))
    second = sample_from_mrd(z_grid, density, 500, rng=np.random.default_rng(3))

    np.testing.assert_array_equal(first, second)


def test_sample_from_mrd_handles_non_uniform_grid():
    # Uniform P(z) = 0.5 on [0, 2], but 10x more points on [0, 1]
    z_grid = np.concatenate([np.linspace(0.0, 1.0, 100, endpoint=False), np.linspace(1.0, 2.0, 11)])
    density = np.full_like(z_grid, 0.5)

    samples = sample_from_mrd(z_grid, density, 20_000, rng=np.random.default_rng(7))

    assert np.mean(samples <= 1.0) == pytest.approx(0.5, abs=0.02)


def test_get_mrd_rate_interpolator(tmp_path):
    target_dir = (
        tmp_path / "populations" / "MRD" / "output_sigma0.1" / "fiducial_Hrad" / "A1.0" / "BNSs"
    )
    target_dir.mkdir(parents=True)
    dat_file = target_dir / "MRD_spread_15Z_40_No_MandF2017_0.1_No_No_0.dat"
    np.savetxt(dat_file, np.column_stack([[0.0, 1.0, 2.0], [100.0, 200.0, 300.0]]))

    R_z_interp, R_0 = get_mrd_rate_interpolator(tmp_path)

    assert R_0 == pytest.approx(100.0)
    assert R_z_interp(0.5) == pytest.approx(150.0)
    assert R_z_interp(3.0) == pytest.approx(400.0)  # verifies extrapolate
