"""Conditional injection tests and a generic pointwise binomial P–P plot."""

from copy import copy

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import betaln, logsumexp
from scipy.stats import binom, norm, poisson, qmc

from maggpy.nsbh.forward import EOS, quadrature
from nsbh_geometry import beaming
from nsbh_plots import _legend


def rank(samples, weights, truth):
    """CDF at the injected value for a continuous parameter."""
    return float(weights[samples < truth].sum() / weights.sum())


def _inject_marks(forward, shape, n, rng):
    # Independent uniform spectral-recovery probabilities match the likelihood.
    q = rng.uniform(size=len(shape))
    measured = shape[:, 1:] * q[:, None]
    missing = shape[:, 0] - measured.sum(axis=1)
    probabilities = np.column_stack((missing, measured)).ravel()
    hist = rng.multinomial(n, probabilities / probabilities.sum()).reshape(shape.shape)
    data = copy(forward)
    data.observed_missing, data.observed_spectral = hist[:, 0], hist[:, 1:]
    found = data.observed_spectral.sum(axis=1)
    data.beta_a, data.beta_b = found + 1, data.observed_missing + 1
    data.log_beta = betaln(data.beta_a, data.beta_b)
    nodes, w = quadrature(np.array([0., 1.]), (int(hist.sum(axis=1).max()) + 2) // 2)
    data.q = nodes.ravel()
    data.q_log_weights = np.log(w.ravel()) + found[:, None] * np.log(data.q)
    return data


def injections(forward, joint, n=512, fj=.1, cap=25., geometry="midpoint", eos="DD2",
               seed=2503, power=12):
    """Fixed luminosity and spectrum. Fixed-size shape sample and independent Poisson count."""
    rng = np.random.default_rng(seed)
    beam, _ = beaming(geometry)
    theta = np.array([3.27, .35, 17., 17., 4.7, 52.5, -.4])
    raw = forward.unbeamed(theta)[[0, EOS.index(eos) + 1]]
    raw[0] *= fj
    rates = raw[:, :, 0].sum(axis=1)
    shapes = raw / rates[:, None, None]

    def transform(angles):
        counts = beam(angles) * rates[:angles.shape[-1]]
        total = counts.sum(axis=-1)
        eta = counts[..., -1] / total if joint else total * 0.
        return total, eta

    dim = 2 if joint else 1
    angles = 1 + (cap - 1) * qmc.Sobol(dim, seed=seed + 1).random_base2(power)
    mu, eta = transform(angles)
    rows = []
    for _ in range(n):
        truth = rng.uniform(1., cap, dim)
        mean, fraction = transform(truth)
        count = rng.poisson(mean)
        if joint:
            mix = (1 - fraction) * shapes[0] + fraction * shapes[1]
            mock = _inject_marks(forward, mix, forward.n_triggers, rng)
            e = eta[:, None, None]
            ll = mock.log_shape((1 - e) * shapes[0] + e * shapes[1])
        else:
            ll = np.zeros_like(mu)
        logp = poisson.logpmf(count, mu)
        shape_w = np.exp(ll - logsumexp(ll))
        # Randomize the jump at the observed discrete count for a uniform PIT.
        pit = shape_w @ (poisson.cdf(count - 1, mu) + rng.random() * np.exp(logp))
        weights = np.exp(ll + logp - logsumexp(ll + logp))
        row = dict(theta_bns=rank(angles[:, 0], weights, truth[0]),
                   mu=rank(mu, weights, mean), count_pit=pit)
        if joint:
            row.update(theta_nsbh=rank(angles[:, 1], weights, truth[1]),
                       eta=rank(eta, weights, fraction))
        rows.append(row)
    return pd.DataFrame(rows)


def pp_plot(ranks, title=None):
    """Map panel names to data frames, one row per injection and one column per rank."""
    fig, axes = plt.subplots(1, len(ranks), figsize=(3.55 * len(ranks), 3.95),
                             layout="constrained", squeeze=False, sharey=True)
    p = np.linspace(0, 1, 501)
    labels = {"theta_bns": r"$\theta_{\rm BNS}$", "theta_nsbh": r"$\theta_{\rm NSBH}$",
              "mu": r"$\mu$", "eta": r"$\eta_{\rm NSBH}$", "count_pit": "Count PIT"}
    handles = {}
    for j, (name, data) in enumerate(ranks.items()):
        ax = axes[0, j]
        n = len(data)
        if not n or not np.isfinite(data).all().all() or not data.apply(lambda a: a.between(0, 1).all()).all():
            raise ValueError("Supply finite ranks in [0,1] and include every injection.")
        for sigma, color in [(3, "#eaecef"), (2, "#cfd5dc"), (1, "#adb9c6")]:
            a = norm.sf(sigma)
            lo, hi = binom.ppf([[a], [1 - a]], n, p) / n
            handles[sigma] = ax.fill_between(p, lo, hi, color=color, label="$" + str(sigma) + r"\sigma$")
        ax.plot(p, p, color=".25", ls="--", lw=.9)
        for key in data:
            x = np.sort(data[key])
            handles[key], = ax.step(np.r_[0, x, 1], np.r_[0, np.arange(1, n + 1) / n, 1],
                                    where="post", lw=1.1, label=labels.get(key, key))
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Nominal probability",
               title=f"{name} ({n} injections)")
    axes[0, 0].set_ylabel("Fraction of ranks below threshold")
    _legend(fig, list(handles.values()))
    if title:
        fig.legends[0].set_title(title)
    return fig


def full_injections(forward, joint, n, nlive=160, seed=52, eos="DD2"):
    """Prior-predictive calibration of the full midpoint, fj=.1 Nessai posterior."""
    from tempfile import TemporaryDirectory
    from scipy.special import gammaln
    from maggpy.nsbh.forward import BOUNDS, PARAMETERS
    from nsbh_prediction import fit

    rng = np.random.default_rng(seed)
    beam, _ = beaming("midpoint")
    active = range(7) if joint else (0, 1, 2, 4, 5)
    results = []
    for _ in range(n):
        truth = rng.uniform(*np.array(BOUNDS).T)
        raw = forward.unbeamed(truth)
        cells = .1 * beam(truth[2]) * raw[0]
        if joint:
            cells += beam(truth[3]) * raw[EOS.index(eos) + 1]
        mean = cells[:, 0].sum()
        # Independent fixed-size marks and Poisson exposure, matching injections().
        mock = _inject_marks(forward, cells / mean, forward.n_triggers, rng)
        mock.n_triggers = rng.poisson(mean)
        mock.factorial = gammaln(mock.n_triggers + 1)
        with TemporaryDirectory() as folder:
            fit(mock, folder, joint, eos, nlive, int(rng.integers(1, 2**31)), full=True)
            with np.load(folder + "/samples.npz") as result:
                draws, weights, rates = result["theta"], result["weights"], result["rates"]
        mu = .1 * beam(draws[:, 2]) * rates[:, 0]
        if joint:
            mu += beam(draws[:, 3]) * rates[:, EOS.index(eos) + 1]
        row = {PARAMETERS[i]: rank(draws[:, i], weights, truth[i]) for i in active}
        row["mu"] = rank(mu, weights, mean)
        results.append(row)
    return pd.DataFrame(results)
