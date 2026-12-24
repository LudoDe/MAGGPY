from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d
from scipy.integrate import cumulative_trapezoid

from .mrd import MRD
from .utils import DEFAULT_COSMOLOGY


def get_redshift_quantities(mrd_path: Path) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return all-sky rate, first tabulated rate, redshift grid and observer-frame density."""
    curve = MRD.from_file(mrd_path)
    total, density = curve.distribution(DEFAULT_COSMOLOGY)
    return total, curve.rate[0], curve.z, density


def sample_from_mrd(
    z_grid: np.ndarray,
    P_z_density: np.ndarray,
    n_samples: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Sample redshifts from the MRD probability distribution using inverse CDF.

    Parameters:
        z_grid      : Redshift grid
        P_z_density : P(z) density values
        n_samples   : Number of samples to draw
        rng         : Random number generator

    Returns:
        z_samples: Array of sampled redshifts
    """

    if rng is None:
        rng = np.random.default_rng(42)

    # Build CDF
    cdf = cumulative_trapezoid(
        P_z_density, z_grid, initial=0.0
    )  # np.cumsum(P_z_density) in case dz is not constant
    cdf = cdf / cdf[-1]  # Normalize
    cdf_interp = interp1d(
        cdf, z_grid, kind="linear", bounds_error=False, fill_value=(z_grid[0], z_grid[-1])
    )

    # Inverse CDF sampling
    u = rng.uniform(0, 1, n_samples)
    z_samples = cdf_interp(u)

    return z_samples


def get_mrd_rate_interpolator(
    datafiles: Path,
    population: str = "fiducial_Hrad",
    alpha: str = "A1.0",
    component: str = "BNSs",
    sigma: float = 0.1,
    filename: str = "MRD_spread_15Z_40_No_MandF2017_0.1_No_No_0.dat",
) -> tuple[Callable, float]:
    """
    Get an interpolator for R(z) - the merger rate density as function of redshift.

    Returns:
        R_z_interp: Interpolator for R(z) in Gpc^-3 yr^-1
        R_0: Local rate at z=0 in Gpc^-3 yr^-1
    """
    mrd_path = (
        datafiles
        / "populations"
        / "MRD"
        / f"output_sigma{sigma}"
        / population
        / alpha
        / component
        / filename
    )

    z_mrd, mrd = np.loadtxt(mrd_path, unpack=True)
    R_z_interp = interp1d(z_mrd, mrd, kind="linear", bounds_error=False, fill_value="extrapolate")
    R_0 = mrd[0]

    return R_z_interp, R_0
