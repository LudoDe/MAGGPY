"""Joint local BNS and NSBH rates from the GWTC-6.0 population release."""

from argparse import ArgumentParser
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from scipy.stats import gaussian_kde

RECORD = 'https://zenodo.org/records/25102420'
FILES = {
    'Default CBC-6': 'FullpopSix_PLRedshift_Baseline_VarCut1_fullspectrum.h5',
    'PixelPop': 'PixelPop_m1m2_MassCut_VarCut1_fullspectrum.h5',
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


def _pixel_area(log_m1, log_m2, m1_bounds, m2_bounds):
    """Area of each clipped log-mass pixel on the ordered-mass side m2 <= m1."""
    x = np.clip(log_m1, *np.log(m1_bounds))[:, None]
    y = np.clip(log_m2, *np.log(m2_bounds))[None, :]
    x_lo, x_hi = x[:-1], x[1:]
    y_lo, y_hi = y[:, :-1], y[:, 1:]
    start = np.maximum(x_lo, y_lo)
    stop = np.maximum(start, np.minimum(x_hi, y_hi))
    diagonal = (stop - start) * (.5 * (start + stop) - y_lo)
    rectangle = np.maximum(0, x_hi - np.maximum(x_lo, y_hi)) * (y_hi - y_lo)
    return diagonal + rectangle


def _pixelpop_rates(result):
    (log_m1, log_m2), joint = result.get_rates_on_grids('joint_pixelpop_rate')
    log_m1, log_m2 = np.unique(log_m1), np.unique(log_m2)
    joint = joint.reshape(-1, len(log_m1) - 1, len(log_m2) - 1)
    # PopSummary's stored marginal includes full diagonal pixels. Table 2
    # uses the physical m2 <= m1 area, applied below after this units check.
    _, marginal = result.get_rates_on_grids('log_mass_1')
    total = np.einsum('sij,i,j->s', joint, np.diff(log_m1), np.diff(log_m2))
    np.testing.assert_allclose(total, marginal[:, 1:] @ np.diff(log_m1), rtol=.025)
    areas = np.stack([_pixel_area(log_m1, log_m2, limits, (1., 2.5))
                      for limits in ((1., 2.5), (2.5, 200.))])
    return np.einsum('sij,aij->sa', joint, areas)


def _default_rates(result, resolution):
    from gwpopulation.backend import set_backend
    from gwtc6_population_models import mass

    set_backend('numpy')
    mass.xp = np
    params = pd.DataFrame(result.get_hyperparameter_samples(),
                          columns=result.get_metadata('hyperparameters'))
    m1_grid, local_density = result.get_rates_on_grids('mass_1')
    m1_grid = np.ravel(m1_grid)
    log_grid = np.log(m1_grid)
    ns_limit = 2.5

    # Every supported secondary below this primary-mass cut is a neutron star.
    below = m1_grid < ns_limit
    edge_rate = [np.interp(np.log(ns_limit), log_grid, row) for row in local_density]
    bns = trapezoid(np.column_stack([local_density[:, below], edge_rate]),
                    x=np.r_[m1_grid[below], ns_limit], axis=1)

    # The CBC-6 mass ratio model excludes m1 > 60 with m2 < 3. Within
    # support, integrate its smoothed conditional mass-ratio density on
    # either side of the NS boundary and normalize before integrating m1.
    nodes, weights = np.polynomial.legendre.leggauss(resolution)
    lo, hi = np.log([ns_limit, 60.])
    log_m1 = .5 * ((hi - lo) * nodes + lo + hi)
    primary = np.exp(log_m1)[None, :]
    dm1 = .5 * (hi - lo) * weights * primary.ravel()
    primary_rates = [np.interp(log_m1, log_grid, row) for row in local_density]
    smoothing = mass.BrokenPowerLawPlusPeaksSmoothedMassTripleRegionMassRatioDistribution.smoothing
    nsbh = np.empty(len(params))
    fields = ['beta_1', 'beta_2', 'beta_3', 'mlow_2', 'delta_m_2']
    with np.errstate(divide='ignore', invalid='ignore'):
        for i, (beta1, beta2, beta3, floor, delta) in enumerate(params[fields].itertuples(index=False, name=None)):
            probability = []
            for low, high in ((floor, ns_limit), (ns_limit, primary)):
                m2 = .5 * ((high - low) * nodes[:, None] + low + high)
                q = m2 / primary
                density = mass.triple_power_law_mass_ratio(primary, q, beta1, beta2, beta3, floor, ns_limit)
                dq = .5 * (high - low) / primary
                window = smoothing(primary * q, floor, primary, delta)
                probability.append(np.sum(weights[:, None] * dq * density * window, axis=0))
            ns_fraction = probability[0] / (probability[0] + probability[1])
            nsbh[i] = np.sum(primary_rates[i] * ns_fraction * dm1)
    rates = np.column_stack([bns, nsbh])
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('CBC-6 integration produced invalid local rates.')
    return rates


def extract_release(directory, resolution=112):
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

    def __init__(self, draws, credible_mass=.90, grid_size=250, smoothing=1.25):
        if not 0 < credible_mass < 1:
            raise ValueError('Credible mass must lie strictly between zero and one.')
        if not np.isfinite(smoothing) or smoothing <= 0:
            raise ValueError('Smoothing must be a positive multiple of Scott’s bandwidth.')
        self.credible_mass = credible_mass
        points = np.log(draws[RATES].to_numpy().T)
        self.kde = gaussian_kde(points, weights=draws.weight.to_numpy(), bw_method=lambda k: smoothing * k.scotts_factor())
        pad = 5 * np.sqrt(np.diag(self.kde.covariance))
        edges = np.linspace(points.min(axis=1) - pad, points.max(axis=1) + pad, grid_size + 1)
        axes = np.exp(.5 * (edges[1:] + edges[:-1]))
        self.rate_bns, self.rate_nsbh = axes.T
        bns, nsbh = np.meshgrid(self.rate_bns, self.rate_nsbh, indexing='ij')
        kernel = self.kde(np.log([bns.ravel(), nsbh.ravel()]))
        self.density = kernel.reshape(bns.shape) / (bns * nsbh)
        self.grid_mass = kernel.sum() * np.prod(edges[1] - edges[0])
        mass = kernel / kernel.sum()
        order = np.argsort(self.density.ravel())[::-1]
        index = np.searchsorted(np.cumsum(mass[order]), credible_mass)
        self.level = self.density.ravel()[order[index]]
        self.enclosed_grid_mass = mass[order[:index + 1]].sum()

    def contains(self, rates):
        log_rates = np.log(np.asarray(rates).T)
        return self.kde.logpdf(log_rates) - log_rates.sum(axis=0) >= np.log(self.level)


def population_rates(datafiles, region=None):
    """Use intrinsic NSBH rates before EOS-dependent jet/disruption cuts."""
    from nsbh_grid import curve_path

    path = Path(datafiles) / 'MRD_outputs' / 'MRD_manifest.csv'
    manifest = pd.read_csv(path)
    rows = []
    for row in manifest[manifest.compact_object.eq("BNS")].itertuples():
        def local_rate(channel):
            path = curve_path(datafiles, row.population, row.alpha_value, channel)
            return np.loadtxt(path, delimiter=",", skiprows=1, max_rows=1)[1]

        bns, nsbh = local_rate("BNS"), local_rate("NSBH_uncut")
        rows.append((row.population, row.model, row.alpha_value, bns, nsbh, bns / nsbh))
    data = pd.DataFrame(rows, columns=['population', 'model', 'alpha_ce', *RATES, 'ratio'])
    data['compatible'] = region.contains(data[RATES]) if region is not None else pd.NA
    return data


def selection(datafiles, results, smoothing=1.25):
    draws = pd.read_csv(results / "gwtc6_rate_draws.csv")
    region = RateRegion(weighted_draws(draws, {"Default CBC-6": .5, "PixelPop": .5}),
                        smoothing=smoothing)
    return region, population_rates(datafiles, region)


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
