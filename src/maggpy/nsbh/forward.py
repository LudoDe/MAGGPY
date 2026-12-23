"""Deterministic top-hat BNS + NSBH trigger and usable-spectrum likelihood."""

from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
from numba import njit
from scipy.special import betainc, gammainc, gammaln, logsumexp, xlogy

from ..data_io import catalogue_prep
from ..top_hat.geometric_eff import geometric_efficiency_flat_midpoint
from ..utils import DEFAULT_COSMOLOGY

FLUX_EDGES = np.array([4., 6., 9., 14., 24., 55., 120., np.inf])
PEAK_EDGES = np.geomspace(50., 10_000., 8)
PARAMETERS = ("mu_E", "sigma_E", "theta_bns", "theta_nsbh", "A", "log10_L_bns", "log10_kappa")
BOUNDS = ((2., 4.2), (.15, 1.2), (1., 25.), (1., 25.), (1.5, 6.), (49., 54.), (-2., 0.))
EOS = ("DD2", "SFHo")
GEOMETRIES = ("midpoint", "lognormal")
FJ_BNS = (.1, .5, 1.)
SCENARIOS = tuple(product(GEOMETRIES, EOS, FJ_BNS))
LF_GRID = np.linspace(-18., 2., 4097)
LF_STEP = LF_GRID[1] - LF_GRID[0]


def quadrature(edges, order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = np.diff(edges) / 2
    centre = (edges[:-1] + edges[1:]) / 2
    return centre[:, None] + half[:, None] * nodes, half[:, None] * weights


def _spectral_integral(log_lo, log_hi, peak, energy_weight):
    alpha, beta, smooth = -.67, -2.59, 2.
    peak_to_break = (-(2 + alpha) / (2 + beta)) ** (1 / (smooth * (alpha - beta)))
    nodes, weights = np.polynomial.legendre.leggauss(48)
    half = (log_hi - log_lo) / 2
    energy = ((log_hi + log_lo) / 2)[..., None] + half[..., None] * nodes
    ratio = energy - np.log(peak[..., None] / peak_to_break)
    spectrum = -np.logaddexp(-alpha * smooth * ratio, -beta * smooth * ratio) / smooth
    return half * np.sum(weights * np.exp(spectrum + (1 + energy_weight) * energy), axis=-1)


def _flux_conversion(z, log_peak):
    log_z = np.log1p(z)[:, None]
    peak = 10. ** log_peak
    energy = _spectral_integral(-log_z, np.log(10_000) - log_z, peak, 1)
    photons = _spectral_integral(np.log(50.), np.log(300.), peak, 0)
    distance = DEFAULT_COSMOLOGY.luminosity_distance(z).to_value("cm")[:, None]
    return np.log10(4 * np.pi * distance**2 * energy / (6.242e8 * photons))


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
    return tuple(_read_curve(_curve_path(datafiles, population, alpha_ce, c))[1, 0]
                 for c in ("BNS", "NSBH_uncut"))


@lru_cache(maxsize=4)
def _kernel(z_min, z_max, exposure_years):
    t, wt = quadrature(np.log1p([z_min, z_max]), 48)
    z = np.expm1(t.ravel())
    exposure = (4 * np.pi * Planck18.differential_comoving_volume(z).to_value("Gpc3 / sr")
                * wt.ravel() * exposure_years * .6)
    edges = np.r_[[-7., -1., .5], np.log10(PEAK_EDGES), [5.25, 6.6, 12.]]
    log_peak, peak_weight = quadrature(edges, 6)
    log_rest = log_peak.ravel() + np.log10(1 + z)[:, None]
    log_l = _flux_conversion(z, log_peak.ravel())[:, :, None] + np.log10(FLUX_EDGES[:-1])
    offsets = (log_l + LF_GRID[0]) / LF_STEP
    peak_index = np.repeat(np.arange(len(edges) - 1) - 3, 6)
    return z, exposure, log_rest, peak_weight.ravel(), offsets, peak_index


ANGLE_GRID, ANGLE_WEIGHTS = quadrature(np.log10([1., 45.]), 48)
LOGNORMAL_BEAMING = 1 - np.cos(np.deg2rad(10. ** ANGLE_GRID.ravel()))


def _lognormal_beaming(angles):
    weights = ANGLE_WEIGHTS.ravel() * np.exp(
        -.5 * ((ANGLE_GRID.ravel() - np.log10(angles)[:, None]) / .5) ** 2)
    return (weights @ LOGNORMAL_BEAMING) / weights.sum(axis=1)


@njit(cache=True, nogil=True)
def _survival(table, index):
    if index <= 0.:
        return table[0]
    if index >= len(table) - 1:
        return table[-1]
    left = int(index)
    return table[left] + (index - left) * (table[left + 1] - table[left])


@njit(cache=True, nogil=True)
def _fold(theta, table, mr_weights, rest_peak, peak_weight, offsets, peaks):
    mean, sigma = theta[:2]
    band_count = 7
    counts = np.zeros((3, 7, 8))
    scales = np.array([theta[5], theta[5] + theta[6]]) / LF_STEP
    norm = np.sqrt(2 * np.pi) * sigma
    for i in range(len(rest_peak)):
        for j in range(len(peak_weight)):
            w = peak_weight[j] * np.exp(-.5 * ((rest_peak[i, j] - mean) / sigma) ** 2) / norm
            if w < 1e-14:
                continue
            peak_bin = peaks[j]
            for luminosity in range(2):
                previous = _survival(table, scales[luminosity] - offsets[i, j, 0])
                for flux_bin in range(7):
                    following = 0.
                    if flux_bin < 6:
                        following = _survival(table, scales[luminosity] - offsets[i, j, flux_bin + 1])
                    weighted = w * (previous - following)
                    previous = following
                    for channel in range(luminosity, 1 + 2 * luminosity):
                        count = weighted * mr_weights[channel, i]
                        counts[channel, flux_bin, 0] += count
                        if 0 <= peak_bin < band_count:
                            counts[channel, flux_bin, peak_bin + 1] += count
    return counts


class ForwardModel:
    """Fold one population and evaluate the twelve EOS, geometry and jet-fraction cases."""

    def __init__(self, datafiles, population, alpha_ce):
        observations = catalogue_prep(Path(datafiles))
        flux = observations["df_trig"]["FLUX_BATSE_64"].to_numpy()
        peak = observations["df_trig"]["PFLX_COMP_EPEAK"].to_numpy()
        has_peak = (PEAK_EDGES[0] < peak) & (peak < PEAK_EDGES[-1])
        self.observed_spectral = np.histogram2d(
            flux[has_peak], peak[has_peak], bins=(FLUX_EDGES, PEAK_EDGES))[0]
        self.observed_missing = np.histogram(flux[~has_peak], bins=FLUX_EDGES)[0]
        self.n_triggers = len(flux)
        found = self.observed_spectral.sum(axis=1)
        self.beta_a, self.beta_b = found + 1, self.observed_missing + 1
        self.log_beta = gammaln(self.beta_a) + gammaln(self.beta_b) - gammaln(self.beta_a + self.beta_b)
        q, w = quadrature(np.array([0., 1.]), (int((found + self.observed_missing).max()) + 2) // 2)
        self.q = q.ravel()
        self.q_log_weights = np.log(w.ravel()) + found[:, None] * np.log(self.q)
        self.factorial = gammaln(self.n_triggers + 1)

        rates = [_read_curve(_curve_path(datafiles, population, alpha_ce, c)) for c in ("BNS", *EOS)]
        z, exposure, *self.response = _kernel(rates[0][0, 0], rates[0][0, -1], observations["trigger_years"])
        self.weights = np.array([np.interp(z, *rate) for rate in rates]) * exposure

    def unbeamed(self, theta):
        """Expected flux and peak-energy cells before jet fractions and beaming."""
        table = gammainc(1 - 1 / theta[4], 10. ** (theta[4] * LF_GRID))
        return _fold(theta, table, self.weights, *self.response)

    def log_shape(self, cells):
        """Conditional likelihood given the number detected, including missing peaks."""
        total, spectra = cells[:, :, 0], cells[:, :, 1:]
        n_pred = total.sum(axis=1)
        valid = n_pred > 0
        norm = np.where(valid, n_pred, 1.)
        frac_in = np.clip(np.divide(spectra.sum(axis=2), total, out=np.zeros_like(total),
                                    where=total > 0), 0., 1.)
        recovery_mass = betainc(self.beta_a, self.beta_b, frac_in)
        valid_recovery = (recovery_mass > 0) & (frac_in > 0)
        log_recovery = (np.log(np.where(valid_recovery, recovery_mass, 1.))
                        - self.beta_a * np.log(np.where(valid_recovery, frac_in, 1.)) + self.log_beta)
        for scenario, flux_bin in np.argwhere(~valid_recovery):
            log_recovery[scenario, flux_bin] = logsumexp(
                self.q_log_weights[flux_bin] + self.observed_missing[flux_bin]
                * np.log1p(-self.q * frac_in[scenario, flux_bin]))
        log_shape = (xlogy(self.observed_spectral, spectra / norm[:, None, None]).sum(axis=(1, 2))
                     + xlogy(self.observed_missing, total / norm[:, None]).sum(axis=1)
                     + log_recovery.sum(axis=1))
        return np.where(valid, log_shape, -np.inf)

    def evaluate(self, theta, scenarios=SCENARIOS, *, include_nsbh=True):
        """Return log likelihood, detected NSBH fraction and trigger count per scenario."""
        raw = self.unbeamed(theta)
        angles = theta[2:4]
        beams = {"midpoint": geometric_efficiency_flat_midpoint(angles),
                 "lognormal": _lognormal_beaming(angles)}
        bns_eff = np.array([beams[g][0] * fj for g, _, fj in scenarios])
        nsbh_eff = np.array([beams[g][1] for g, _, _ in scenarios])
        nsbh_raw = raw[[EOS.index(eos) + 1 for _, eos, _ in scenarios]]
        nsbh_counts = nsbh_eff[:, None, None] * nsbh_raw if include_nsbh else np.zeros_like(nsbh_raw)
        cells = bns_eff[:, None, None] * raw[0] + nsbh_counts
        total = cells[:, :, 0]
        n_pred = total.sum(axis=1)
        eta = np.divide(nsbh_counts[:, :, 0].sum(axis=1), n_pred,
                        out=np.full_like(n_pred, np.nan), where=n_pred > 0)

        log_shape = self.log_shape(cells)
        log_rate = xlogy(self.n_triggers, n_pred) - n_pred - self.factorial
        return log_shape + log_rate, eta, n_pred
