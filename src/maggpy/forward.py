"""GBM response and Poisson likelihood, including triggers without a usable peak."""

from functools import lru_cache

import numpy as np
from astropy.cosmology import Planck18
from scipy.special import gammainc, gammaln, logsumexp, xlogy

from ._paths import resolve_data_dir
from .data_io import catalogue_prep
from .utils import DEFAULT_COSMOLOGY

FLUX_EDGES = np.array([4.0, 6.0, 9.0, 14.0, 24.0, 55.0, 120.0, np.inf])
PEAK_EDGES = np.geomspace(50.0, 10_000.0, 8)
LF_GRID = np.linspace(-18.0, 2.0, 4097)
LF_STEP = LF_GRID[1] - LF_GRID[0]


def quadrature(edges, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = np.diff(edges) / 2
    centre = (edges[:-1] + edges[1:]) / 2
    return centre[:, None] + half[:, None] * nodes, half[:, None] * weights


def _spectral_integral(log_lo, log_hi, peak, energy_weight):
    alpha, beta, smooth = -0.67, -2.59, 2.0
    peak_to_break = (-(2 + alpha) / (2 + beta)) ** (1 / (smooth * (alpha - beta)))
    nodes, weights = np.polynomial.legendre.leggauss(48)
    half = (log_hi - log_lo) / 2
    energy = ((log_hi + log_lo) / 2)[..., None] + half[..., None] * nodes
    ratio = energy - np.log(peak[..., None] / peak_to_break)
    spectrum = -np.logaddexp(-alpha * smooth * ratio, -beta * smooth * ratio) / smooth
    return half * np.sum(weights * np.exp(spectrum + (1 + energy_weight) * energy), axis=-1)


def fluxes(z, peak, luminosity, band=(50.0, 300.0)):
    """Photon and energy flux for observer-frame E_peak and band in keV."""
    log_z = np.log1p(z)
    energy = _spectral_integral(-log_z, np.log(10_000) - log_z, peak, 1)
    distance = DEFAULT_COSMOLOGY.luminosity_distance(z).to_value("cm")
    norm = luminosity / (4 * np.pi * distance**2 * energy)
    lo, hi = np.log(band)
    return (
        norm * 6.242e8 * _spectral_integral(lo, hi, peak, 0),
        norm * _spectral_integral(lo, hi, peak, 1),
    )


@lru_cache(maxsize=4)
def _kernel(z_min, z_max, exposure_years, *, refined=False, breaks=()):
    t, wt = quadrature(np.log1p([z_min, *breaks, z_max]), max(12, 48 // (len(breaks) + 1)))
    z = np.expm1(t.ravel())
    exposure = (
        4
        * np.pi
        * Planck18.differential_comoving_volume(z).to_value("Gpc3 / sr")
        * wt.ravel()
        * exposure_years
        * 0.6
    )
    edges = np.r_[[-7.0, -1.0, 0.5], np.log10(PEAK_EDGES), [5.25, 6.6, 12.0]]
    if refined:
        # Resolve narrow lognormal peaks just outside the fitted energy range.
        edges = np.r_[
            [-7.0, -2.0, -1.0, 0.0, 0.6, 1.15],
            np.log10(PEAK_EDGES),
            [4.55, 5.1, 5.7, 6.6, 8.0, 12.0],
        ]
    log_peak, peak_weight = quadrature(edges, 6)
    log_rest = log_peak.ravel() + np.log10(1 + z)[:, None]
    log_l = -np.log10(fluxes(z[:, None], 10.0 ** log_peak.ravel(), 1.0)[0])[:, :, None] + np.log10(
        FLUX_EDGES[:-1]
    )
    offsets = (log_l + LF_GRID[0]) / LF_STEP
    peak_index = np.searchsorted(np.log10(PEAK_EDGES), log_peak.ravel()) - 1
    return z, exposure, log_rest, peak_weight.ravel(), offsets, peak_index


ANGLE_GRID, ANGLE_WEIGHTS = quadrature(np.log10([1.0, 45.0]), 48)
LOGNORMAL_BEAMING = 1 - np.cos(np.deg2rad(10.0 ** ANGLE_GRID.ravel()))


def _lognormal_beaming(angles):
    weights = ANGLE_WEIGHTS.ravel() * np.exp(
        -0.5 * ((ANGLE_GRID.ravel() - np.log10(angles)[:, None]) / 0.5) ** 2
    )
    return (weights @ LOGNORMAL_BEAMING) / weights.sum(axis=1)


def fold(mu_E, sigma_E, A, log10_L_bns, log10_kappa, weights, response):
    """First channel is BNS. Remaining channels share the NSBH luminosity scale."""
    from ._fold import _fold

    table = gammainc(1 - 1 / A, 10.0 ** (A * LF_GRID))
    scales = np.full(len(weights), float(log10_L_bns))
    scales[1:] += log10_kappa
    return _fold(mu_E, sigma_E, scales / LF_STEP, table, weights, *response)


class GBM:
    """Flux-selected 64 ms GBM catalogue, with a uniform peak recovery prior per flux bin."""

    def __init__(self, datafiles=None):
        observations = catalogue_prep(resolve_data_dir(datafiles))
        self.years = observations["trigger_years"]
        self.pflux = observations["pflux"]
        self.epeak = observations["epeak"]
        flux = observations["df_trig"]["FLUX_BATSE_64"].to_numpy()
        peak = observations["df_trig"]["PFLX_COMP_EPEAK"].to_numpy()
        has_peak = (PEAK_EDGES[0] < peak) & (peak < PEAK_EDGES[-1])
        self.observed_spectral = np.histogram2d(
            flux[has_peak], peak[has_peak], bins=(FLUX_EDGES, PEAK_EDGES)
        )[0]
        self.observed_missing = np.histogram(flux[~has_peak], bins=FLUX_EDGES)[0]
        self.n_triggers = len(flux)
        found = self.observed_spectral.sum(axis=1)
        q, w = quadrature(
            np.array([0.0, 1.0]), (int((found + self.observed_missing).max()) + 2) // 2
        )
        self.q = q.ravel()
        self.q_log_weights = np.log(w.ravel()) + found[:, None] * np.log(self.q)
        self.factorial = gammaln(self.n_triggers + 1)

        self.cell_constant = (
            self.factorial
            - gammaln(self.observed_spectral + 1).sum()
            - gammaln(self.observed_missing + 1).sum()
        )

    def recovery(self, cells):
        # Integrate q^found (1 - q * in_band_fraction)^missing over q in [0,1].
        # Gauss-Legendre is exact for this polynomial at the chosen order.
        total = cells[:, :, 0]
        frac = np.divide(
            cells[:, :, 1:].sum(axis=2), total, out=np.zeros_like(total), where=total > 0
        )
        return self.q_log_weights + self.observed_missing[:, None] * np.log1p(
            -self.q * np.clip(frac, 0, 1)[..., None]
        )

    def log_shape(self, cells):
        total = cells[:, :, 0]
        n = total.sum(axis=1)
        norm = np.where(n > 0, n, 1.0)
        value = (
            xlogy(self.observed_spectral, cells[:, :, 1:] / norm[:, None, None]).sum(axis=(1, 2))
            + xlogy(self.observed_missing, total / norm[:, None]).sum(axis=1)
            + logsumexp(self.recovery(cells), axis=2).sum(axis=1)
        )
        return np.where(n > 0, value, -np.inf)

    def poisson(self, mu):
        return xlogy(self.n_triggers, mu) - mu - self.factorial

    def log_likelihood(self, cells):
        """Independent Poisson cells marginalized over peak recovery."""
        return self.log_shape(cells) + self.cell_constant + self.poisson(cells[:, :, 0].sum(axis=1))
