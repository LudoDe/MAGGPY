"""Compatibility layer for the original twelve NSBH scenarios."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ..forward import GBM, _kernel, _lognormal_beaming, fold, FLUX_EDGES, PEAK_EDGES
from ..top_hat.geometric_eff import geometric_efficiency_flat_midpoint

PARAMETERS = ("mu_E", "sigma_E", "theta_bns", "theta_nsbh", "A", "log10_L_bns", "log10_kappa")
BOUNDS = ((2.0, 4.2), (0.15, 1.2), (1.0, 25.0), (1.0, 25.0), (1.5, 6.0), (49.0, 54.0), (-2.0, 0.0))
EOS = ("DD2", "SFHo")
GEOMETRIES = ("midpoint", "lognormal")
FJ_BNS = (0.1, 0.5, 1.0)
SCENARIOS = tuple(product(GEOMETRIES, EOS, FJ_BNS))


def _curve_path(datafiles, population, alpha_ce, channel):
    alpha = f"A{alpha_ce:.1f}".replace(".", "_")
    series = channel if channel in ("BNS", "NSBH_uncut") else f"NSBH_{channel}_uniform_chi_0_1"
    return Path(datafiles) / "MRD_outputs" / f"{population}_{alpha}_{series}.csv"


@lru_cache(maxsize=256)
def _read_curve(path):
    return np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)


def population_grid(datafiles):
    manifest = pd.read_csv(Path(datafiles) / "MRD_outputs" / "MRD_manifest.csv")
    bns = manifest.loc[manifest.compact_object.eq("BNS")]
    return list(bns[["population", "alpha_value"]].itertuples(index=False, name=None))


def local_rates(datafiles, population, alpha_ce):
    return tuple(
        _read_curve(_curve_path(datafiles, population, alpha_ce, c))[1, 0]
        for c in ("BNS", "NSBH_uncut")
    )


class ForwardModel(GBM):
    def __init__(self, datafiles, population, alpha_ce):
        super().__init__(datafiles)
        rates = [
            _read_curve(_curve_path(datafiles, population, alpha_ce, c)) for c in ("BNS", *EOS)
        ]
        z, exposure, *self.response = _kernel(rates[0][0, 0], rates[0][0, -1], self.years)
        self.weights = np.array([np.interp(z, *rate) for rate in rates]) * exposure

    def unbeamed(self, theta):
        return fold(theta[0], theta[1], theta[4], theta[5], theta[6], self.weights, self.response)

    def evaluate(self, theta, scenarios=SCENARIOS, *, include_nsbh=True):
        """Return log likelihood, detected NSBH fraction and trigger count per scenario."""
        raw = self.unbeamed(theta)
        angles = theta[2:4]
        beams = {
            "midpoint": geometric_efficiency_flat_midpoint(angles),
            "lognormal": _lognormal_beaming(angles),
        }
        bns_eff = np.array([beams[g][0] * fj for g, _, fj in scenarios])
        nsbh_eff = np.array([beams[g][1] for g, _, _ in scenarios])
        nsbh_raw = raw[[EOS.index(eos) + 1 for _, eos, _ in scenarios]]
        nsbh_counts = (
            nsbh_eff[:, None, None] * nsbh_raw if include_nsbh else np.zeros_like(nsbh_raw)
        )
        cells = bns_eff[:, None, None] * raw[0] + nsbh_counts
        total = cells[:, :, 0]
        n_pred = total.sum(axis=1)
        eta = np.divide(
            nsbh_counts[:, :, 0].sum(axis=1),
            n_pred,
            out=np.full_like(n_pred, np.nan),
            where=n_pred > 0,
        )

        log_shape = self.log_shape(cells)
        log_rate = self.poisson(n_pred)
        return log_shape + log_rate, eta, n_pred
