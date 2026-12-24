from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from ..data_io import catalogue_prep
from ..mrd import MRD
from ..redshift import sample_from_mrd
from ..utils import compute_luminosity_distance
from .montecarlo import create_k_interpolator

SEED = 42  # Seed for reproducibility


@dataclass
class PopulationData:
    """MRD and Monte Carlo data shared by BNS and NSBH populations."""

    """Exact identification of one exported MRD curve."""
    mrd_path: Path
    # Fixed Monte Carlo sample
    z_arr: np.ndarray
    distances: np.ndarray

    # Underlying MRD
    z_grid: np.ndarray
    mrd_density: np.ndarray

    # Observer-frame redshift distribution
    P_z_density: np.ndarray
    total_merger_rate: float
    local_rate: float

    # Just to have everything in the same place
    k_interpolator: Callable


def load_population(
    mrd_path: Path,
    rng: np.random.Generator,
) -> PopulationData:
    """Load one exported MRD curve and construct its observer-frame P(z)."""

    curve = MRD.from_file(mrd_path)
    z_grid, mrd_density = curve.z, curve.rate
    total_rate, P_z_density = curve.distribution()

    z_arr = sample_from_mrd(
        z_grid,
        P_z_density,
        int(total_rate),
        rng=rng,
    )

    distances = compute_luminosity_distance(z_arr)
    k_interpolator = create_k_interpolator()
    return PopulationData(
        mrd_path=mrd_path,
        z_arr=z_arr,
        distances=distances,
        z_grid=z_grid,
        mrd_density=mrd_density,
        P_z_density=P_z_density,
        total_merger_rate=total_rate,
        local_rate=float(mrd_density[0]),
        k_interpolator=k_interpolator,
    )


def initialize_bns_simulation(
    datafiles: Path,
    mrd_path: Path,
    seed: int = 42,
) -> tuple[PopulationData, Mapping[str, np.ndarray]]:
    """Load one BNS MRD and the observed GBM catalogue.

    Unlike ``initialize_combined_simulation``, this function never resolves or
    reads an NSBH MRD file.
    """
    datafiles = Path(datafiles)

    bns_data = load_population(
        mrd_path=mrd_path,
        rng=np.random.default_rng(seed),
    )
    observations = catalogue_prep(datafiles=datafiles)

    print(
        f"BNS: R(z={bns_data.z_grid[0]:.3g})="
        f"{bns_data.local_rate:.2f} Gpc^-3 yr^-1; "
        f"all-sky rate={bns_data.total_merger_rate:.3e} yr^-1; "
        f"MC sample={len(bns_data.z_arr)}"
    )
    return bns_data, observations
