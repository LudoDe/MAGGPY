"""Nessai sampling with shared spectral folds for jet-prior scans."""

from contextlib import nullcontext
from dataclasses import dataclass
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax

from .population import Analysis


def _physical(analysis, cube):
    p = analysis.parameters
    for name, (lo, hi) in analysis.priors.items():
        p[name] = lo + (hi - lo) * cube[name]
    return p


def _check_grid(first, case):
    if (
        case.spectral != first.spectral
        or case.jets.keys() != first.jets.keys()
        or any(jet.mrd is not first.jets[k].mrd for k, jet in case.jets.items())
        or case.data.years != first.data.years
        or not np.array_equal(case.data.observed_spectral, first.data.observed_spectral)
        or not np.array_equal(case.data.observed_missing, first.data.observed_missing)
    ):
        raise ValueError("Only jet fractions, angles and geometry may vary within a grid")


@dataclass
class _Bank:
    cube: np.ndarray
    raw: np.ndarray
    log_volume: np.ndarray

    def result(self, case):
        p = _physical(case, self.cube)
        cells = case._combine(self.raw, p)
        logw = self.log_volume + case.data.log_likelihood(cells)
        if not np.isfinite(logw).any():
            raise ValueError("No supported draws for a grid case")
        samples = pd.DataFrame({k: p[k] for k in case.priors}, index=range(len(self.cube)))
        return FitResult(case, samples, softmax(logw), cells, logsumexp(logw), self)


@dataclass
class FitResult:
    analysis: Analysis
    samples: pd.DataFrame
    weights: np.ndarray
    cells: np.ndarray
    logz: float
    _bank: _Bank

    def reweight(self, case):
        """Remap the original uniform draws to new jet priors without folding again."""
        _check_grid(self.analysis, case)
        if set(case.priors).difference(self._bank.cube.dtype.names):
            raise ValueError("Use fit_grid to introduce a new free parameter")
        return self._bank.result(case)

    @property
    def ess(self):
        return 1 / (self.weights @ self.weights)

    @property
    def mu(self):
        return self.cells[:, :, 0].sum(axis=1)

    @property
    def eta(self):
        """Fraction of expected triggers contributed by NSBH."""
        if "nsbh" not in self.analysis.jets:
            return np.zeros(len(self.weights))
        p = _physical(self.analysis, self._bank.cube)
        eff = self.analysis.jets["nsbh"].efficiency(p["fj_nsbh"], p["theta_nsbh"])
        rate = eff * self._bank.raw[:, 1, :, 0].sum(axis=1)
        return np.divide(rate, self.mu, out=np.zeros_like(rate), where=self.mu > 0)

    @property
    def log_poisson(self):
        return self.analysis.data.poisson(self.mu)

    def summary(self):
        """Posterior quantiles, including the expected trigger count."""

        def interval(x):
            order = np.argsort(x)
            w = self.weights[order]
            return np.interp([0.16, 0.5, 0.84], np.cumsum(w) - 0.5 * w, np.asarray(x)[order])

        cols = {**self.samples.to_dict("series"), "mu": self.mu}
        if "nsbh" in self.analysis.jets:
            cols["eta"] = self.eta
        return pd.DataFrame(
            {k: interval(v) for k, v in cols.items()}, index=["q16", "median", "q84"]
        ).T

    def draw(self, seed=None):
        """One joint posterior draw for Predict or Analysis.expected."""
        i = np.random.default_rng(seed).choice(len(self.weights), p=self.weights)
        return self.samples.iloc[i].to_dict()

    def _replicates(self, n, rng):
        if n < 1:
            raise ValueError("Request at least one replicate")
        rows = rng.choice(len(self.weights), n, p=self.weights)
        data = self.analysis.data
        cdf = softmax(data.recovery(self.cells[rows]), axis=-1).cumsum(axis=-1)
        idx = (cdf < rng.random((*cdf.shape[:2], 1))).sum(axis=-1)
        return rows, data.q[np.minimum(idx, len(data.q) - 1)]

    def ppc(self, n=1000, seed=None):
        """Replicate flux, usable peak and total counts for the same GBM exposure."""
        rng = np.random.default_rng(seed)
        rows, q = self._replicates(n, rng)
        cells = self.cells[rows]
        means = q[:, :, None] * cells[:, :, 1:]
        joint = rng.poisson(means)
        missing = rng.poisson(np.maximum(cells[:, :, 0] - means.sum(axis=-1), 0))
        flux = joint.sum(axis=2) + missing
        return dict(pflux=flux, epeak=joint.sum(axis=1), total=flux.sum(axis=1), joint=joint)

    def cdf_ppc(self, n=150, seed=None):
        """Unbinned GBM replicas. Both CDFs use bursts with a recovered peak."""
        from .forward import FLUX_EDGES, PEAK_EDGES
        from .prediction import Detector, Predict

        rng = np.random.default_rng(seed)
        rows, recovery = self._replicates(n, rng)
        years = self.analysis.data.years
        flux, peak, counts = [], [], []
        for row, q in zip(rows, recovery):
            sky = Predict(self.analysis, **self.samples.iloc[row].to_dict())
            cat = sky.catalogue([Detector("GBM")], years=years, seed=int(rng.integers(2**63)))
            f = cat.pflux_ph.to_numpy(float)
            e = cat.epeak_keV.to_numpy(float)
            index = np.searchsorted(FLUX_EDGES, f, side="right") - 1
            keep = (e > PEAK_EDGES[0]) & (e < PEAK_EDGES[-1]) & (rng.random(len(f)) < q[index])
            flux.append(f[keep])
            peak.append(e[keep])
            counts.append(len(f))
        return dict(pflux=flux, epeak=peak, total=np.asarray(counts))

    def plot_ppc(self, n=150, seed=None):
        """Plot empirical CDFs and the full trigger count using the MAGGPY style."""
        from .diagnostics import plot_ppc

        return plot_ppc(self.analysis.data, self.cdf_ppc(n, seed))


def fit_grid(analyses, *, nlive=400, stopping=0.2, seed=42, output=None):
    """Fit alternative jet priors in a single equal-weight mixture. Check each result's ESS."""
    from nessai.model import Model

    if not analyses:
        raise ValueError("Supply at least one analysis")
    first = analyses[0]
    for case in analyses[1:]:
        _check_grid(first, case)
    names = list(dict.fromkeys(k for case in analyses for k in case.priors))

    if not names:
        raise ValueError("No free parameters. Use Analysis.log_likelihood()")

    fixed = (
        first._fold(first.spectral) if not any(k in first.priors for k in first.spectral) else None
    )

    def fold_samples(x):
        if fixed is not None:
            return np.broadcast_to(fixed, (len(x), *fixed.shape))
        return np.stack([first._fold(_physical(first, row)) for row in x])

    if all(all(j.fj == 0 for j in case.jets.values()) for case in analyses):
        raise ValueError("No jets can produce triggers")

    class Cube(Model):
        def __init__(self):
            # Nessai needs two coordinates even for one free parameter.
            self.names = names if len(names) > 1 else names + ["aux"]
            self.bounds = {k: [0.0, 1.0] for k in self.names}

        def log_prior(self, x):
            return np.where(self.in_bounds(x), 0.0, -np.inf)

        def log_likelihood(self, x):
            x = np.atleast_1d(x)
            raw = fold_samples(x)
            loglike = [
                first.data.log_likelihood(case._combine(raw, _physical(case, x)))
                for case in analyses
            ]
            return logsumexp(loglike, axis=0) - np.log(len(analyses))

    location = TemporaryDirectory() if output is None else nullcontext(output)
    with location as directory:
        sampler = _run(Cube(), directory, seed, nlive, stopping)
        x = sampler.nested_samples
        logw = sampler.ns.state.log_posterior_weights
        keep = np.isfinite(x["logL"]) & np.isfinite(logw)
        x = x[keep]
        logw = logw[keep] - logsumexp(logw[keep])
        bank = _Bank(x, fold_samples(x), logw - x["logL"] + sampler.log_evidence)
        return [bank.result(case) for case in analyses]


def _run(model, directory, seed, nlive, stopping, epochs=40):
    from nessai.flowsampler import FlowSampler

    sampler = FlowSampler(
        model,
        output=str(directory),
        seed=seed,
        nlive=nlive,
        stopping=stopping,
        resume=False,
        checkpointing=False,
        plot=False,
        signal_handling=False,
        pytorch_threads=1,
        maximum_uninformed=3 * nlive,
        training_config={"max_epochs": epochs, "patience": 8, "batch_size": nlive},
        flow_config={"n_blocks": 3, "n_neurons": 32, "n_layers": 2},
    )
    sampler.run(plot=False, save=False)
    return sampler
