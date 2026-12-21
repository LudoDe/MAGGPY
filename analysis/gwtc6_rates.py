"""Joint local BNS and NSBH rates from the GWTC-6.0 population release."""

from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

RECORD = 'https://zenodo.org/records/25102420'
FILES = {
    'Default CBC-6': 'FullpopSix_PLRedshift_Baseline_VarCut1_fullspectrum.h5',
    'PixelPop': 'PixelPop_m1q_VarCut1_fullspectrum.h5',
}
# Lower endpoint, median and upper endpoint of the published 90% interval, Table 2.
TABLE_2 = {
    'Default CBC-6': ((3.9, 15.4, 45.5), (5.6, 13.6, 27.0)),
    'PixelPop': ((6.0, 33.1, 107.7), (5.0, 13.8, 31.8)),
}
RATES = ['rate_bns', 'rate_nsbh']


def download_release(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = directory / name
        if not path.is_file():
            partial = path.with_suffix('.part')
            urlretrieve(f'{RECORD}/files/{name}?download=1', partial)
            partial.replace(path)


def _popsummary(path):
    from popsummary.popresult import PopulationResult

    return PopulationResult(fname=str(path))


def _pixel_area(log_m1, q, m1_bounds, m2_bounds):
    """Area in d ln(m1) dq per pixel that belongs to a Table 2 source class."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    x0 = np.clip(log_m1[:-1], *np.log(m1_bounds))
    x1 = np.clip(log_m1[1:], *np.log(m1_bounds))
    x = .5 * ((x1 - x0)[:, None] * nodes + (x1 + x0)[:, None])
    minimum, maximum = np.asarray(m2_bounds)[:, None, None] * np.exp(-x)[None, :, :]
    q_overlap = np.maximum(0, np.minimum(maximum[:, :, None], q[1:])
                           - np.maximum(minimum[:, :, None], q[:-1]))
    return .5 * (x1 - x0)[:, None] * np.einsum('ijk,j->ik', q_overlap, weights)


def _pixelpop_rates(result):
    (log_m1, q), joint = result.get_rates_on_grids('joint_pixelpop_rate')
    log_m1, q = np.unique(log_m1), np.unique(q)
    joint = joint.reshape(-1, len(log_m1) - 1, len(q) - 1)
    # The release stores absolute local rates per d ln(m1) dq. Match the
    # integral of the released local log-primary-mass marginal as a unit check.
    _, marginal = result.get_rates_on_grids('log_mass_1')
    total = np.einsum('sij,i,j->s', joint, np.diff(log_m1), np.diff(q))
    np.testing.assert_allclose(total, marginal[:, 1:] @ np.diff(log_m1), rtol=.025)
    areas = np.stack([_pixel_area(log_m1, q, limits, (1., 2.5))
                      for limits in ((1., 2.5), (2.5, 200.))])
    return np.einsum('sij,aij->sa', joint, areas)


def _default_rates(result, resolution):
    from gwpopulation.backend import set_backend
    from gwtc6_population_models import mass

    set_backend('numpy')
    mass.xp = np
    params = pd.DataFrame(result.get_hyperparameter_samples(),
                          columns=result.get_metadata('hyperparameters'))
    model = mass.BrokenPowerLawPlusPeaksSmoothedMassTripleRegionMassRatioDistribution(
        mmin=1., mmax=params.mmax.max())
    params = params[sorted(model.variable_names)]
    m1_grid, differential_rate = result.get_rates_on_grids('mass_1')
    local_total = trapezoid(differential_rate, x=np.ravel(m1_grid), axis=-1)

    # Integrate the LVK mass model in (m1, q). Use a secondary-mass
    # coordinate for quadrature and convert dm2 to dq with 1/m1.
    nodes, weights = np.polynomial.legendre.leggauss(resolution)
    grids, measures = [], []
    # Split the integral at the source-class boundary and LVK's m1=60
    # selection-support edge for binaries with m2 below 3 solar masses.
    for low, high in ((1., 2.5), (2.5, 60.), (60., 200.)):
        log_lo, log_hi = np.log([low, high])
        m1 = np.exp(.5 * ((log_hi - log_lo) * nodes + log_hi + log_lo))
        m2_upper = np.minimum(2.5, m1)
        m2 = 1. + .5 * (m2_upper - 1.) * (nodes[:, None] + 1.)
        q = m2 / m1
        measure = .25 * (log_hi - log_lo) * (m2_upper - 1.) * weights * weights[:, None]
        grids.append({'mass_1': np.broadcast_to(m1, q.shape), 'mass_2': m2, 'mass_ratio': q})
        measures.append(measure)
    # LVK's model caches the mass-ratio normalization interpolant. Use
    # one common grid so the cached coordinates match every evaluation.
    grid = {key: np.concatenate([g[key] for g in grids], axis=1) for key in grids[0]}
    measure = np.concatenate(measures, axis=1)
    fractions = np.empty((len(params), 2))
    with np.errstate(divide='ignore', invalid='ignore'):
        for i, draw in enumerate(params.to_dict('records')):
            density = model(grid, **draw) * measure
            fractions[i] = density[:, :resolution].sum(), density[:, resolution:].sum()
    if not np.isfinite(fractions).all() or (fractions < 0).any() or (fractions.sum(axis=1) > 1.01).any():
        raise ValueError('CBC-6 mass integrals are outside the probability domain.')
    return fractions * local_total[:, None]


def extract_release(directory, resolution=192):
    """Reconstruct aligned local rate pairs from the two released PopSummary files."""
    directory = Path(directory)
    frames = []
    for model, name in FILES.items():
        result = _popsummary(directory / name)
        rates = _pixelpop_rates(result) if model == 'PixelPop' else _default_rates(result, resolution)
        # The published PopSummary draws are posterior samples with equal
        # weight. Keep the two rates from each draw together throughout.
        frames.append(pd.DataFrame(rates, columns=RATES).assign(model=model, weight=1.))
    return pd.concat(frames, ignore_index=True)


def weighted_draws(draws, model_weights):
    """Normalize within each model, then apply explicit mixture probabilities."""
    mass = pd.Series(model_weights, dtype=float)
    if not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
        raise ValueError('Model weights must be finite, nonnegative and have positive sum.')
    if not set(mass[mass.gt(0)].index).issubset(draws.model):
        raise ValueError('A positively weighted model is missing from the posterior draws.')
    mixture = draws[draws.model.isin(mass[mass.gt(0)].index)].copy()
    if not np.isfinite(mixture[RATES + ['weight']]).all().all() or (mixture[RATES] <= 0).any().any():
        raise ValueError('Rate draws must be finite and positive, and weights must be finite.')
    if (mixture.weight < 0).any() or (mixture.groupby('model').weight.sum() <= 0).any():
        raise ValueError('Each model must have nonnegative weights with positive sum.')
    within = mixture.weight / mixture.groupby('model').weight.transform('sum')
    mixture.weight = within * mixture.model.map(mass / mass.sum())
    return mixture


def marginal_check(draws):
    """Compare reconstructed per-model marginals with the published Table 2 values."""
    rows = []
    for model, references in TABLE_2.items():
        part = draws[draws.model.eq(model)]
        for field, reference in zip(RATES, references):
            sorted_draws = part.sort_values(field)
            w = sorted_draws.weight.to_numpy()
            cdf = (w.cumsum() - .5 * w) / w.sum()
            sample = np.interp([.05, .50, .95], cdf, sorted_draws[field])
            for p, computed, published in zip((.05, .50, .95), sample, reference):
                rows.append(dict(model=model, rate=field, quantile=p, extracted=computed, table_2=published))
    return pd.DataFrame(rows)


class RateRegion:
    """Highest posterior density in linear rate coordinates on a log-spaced grid."""

    def __init__(self, draws, credible_mass=.95, grid_size=250, bandwidth=None):
        if not 0 < credible_mass < 1:
            raise ValueError('Credible mass must lie strictly between zero and one.')
        points = np.log(draws[RATES].to_numpy().T)
        self.kde = gaussian_kde(points, weights=draws.weight.to_numpy(), bw_method=bandwidth)
        pad = 5 * np.sqrt(np.diag(self.kde.covariance))
        edges = np.linspace(points.min(axis=1) - pad, points.max(axis=1) + pad, grid_size + 1)
        axes = np.exp(.5 * (edges[1:] + edges[:-1]))
        self.rate_bns, self.rate_nsbh = axes.T
        bns, nsbh = np.meshgrid(self.rate_bns, self.rate_nsbh, indexing='ij')
        log_kernel = self.kde.logpdf(np.log([bns.ravel(), nsbh.ravel()]))
        self.density = np.exp(log_kernel.reshape(bns.shape)) / (bns * nsbh)
        log_mass = log_kernel + np.log(np.prod(edges[1] - edges[0]))
        self.grid_mass = float(np.exp(logsumexp(log_mass)))
        mass = np.exp(log_mass - logsumexp(log_mass))
        order = np.argsort(self.density.ravel())[::-1]
        index = np.searchsorted(np.cumsum(mass[order]), credible_mass)
        self.level = self.density.ravel()[order[index]]
        self.enclosed_grid_mass = mass[order[:index + 1]].sum()

    def contains(self, rates):
        log_rates = np.log(np.asarray(rates).T)
        return self.kde.logpdf(log_rates) - log_rates.sum(axis=0) >= np.log(self.level)


def population_rates(datafiles, region=None):
    """Use intrinsic NSBH rates before EOS-dependent jet/disruption cuts."""
    from maggpy.nsbh.forward import local_rates, population_grid

    path = Path(datafiles) / 'MRD_outputs' / 'MRD_manifest.csv'
    manifest = pd.read_csv(path)
    labels = manifest[manifest.compact_object.eq('BNS')].set_index('population').model.to_dict()
    rows = []
    for population, alpha_ce in population_grid(datafiles):
        bns, nsbh = local_rates(datafiles, population, alpha_ce)
        rows.append((population, labels[population], alpha_ce, bns, nsbh, bns / nsbh))
    data = pd.DataFrame(rows, columns=['population', 'model', 'alpha_ce', *RATES, 'ratio'])
    data['compatible'] = region.contains(data[RATES]) if region is not None else pd.NA
    return data


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('release_dir', type=Path)
    parser.add_argument('output_csv', type=Path)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.download:
        download_release(args.release_dir)
    draws = extract_release(args.release_dir)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    draws.to_csv(args.output_csv, index=False)
    print(marginal_check(draws).round(2).to_string(index=False))
