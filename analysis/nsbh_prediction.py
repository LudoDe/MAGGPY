"""Fit the conditional flux and peak-energy likelihood once, then predict counts."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from nessai.flowsampler import FlowSampler
from scipy.special import logsumexp

from maggpy.nsbh.forward import EOS, geometric_efficiency_flat_midpoint
from maggpy.nsbh.nessai_analysis import JetModel


class ShapeModel(JetModel):
    """Sample the flux and peak-energy likelihood. Angles are uniform coordinates."""

    def __init__(self, forward, joint, eos):
        super().__init__(forward, (("midpoint", eos, .5),), joint)
        self.joint = joint
        self.channels = [0, EOS.index(eos) + 1] if joint else [0]
        if not joint:
            self.columns.remove(2)
            self.names.remove("theta_bns")
            del self.bounds["theta_bns"]
            self.log_volume -= np.log(24.)

    def log_likelihood(self, x):
        rows = self.coordinates(np.atleast_1d(x))
        raw = np.stack([self.forward.unbeamed(t)[self.channels] for t in rows])
        if self.joint:
            b = geometric_efficiency_flat_midpoint(rows[:, 2:4])
            cells = .5 * b[:, 0, None, None] * raw[:, 0] + b[:, 1, None, None] * raw[:, 1]
        else:
            cells = raw[:, 0]
        return self.forward.log_shape(cells)


def fit(forward, folder, joint, eos="DD2", nlive=160, seed=71, full=False):
    """Use full=True for the original midpoint, fj=.1 shape-plus-count fit."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = (JetModel(forward, (("midpoint", eos, .1),), joint) if full
             else ShapeModel(forward, joint, eos))
    start = perf_counter()
    sampler = FlowSampler(
        model, output=str(folder), seed=seed, nlive=nlive, stopping=.1, resume=False,
        checkpointing=False, plot=False, signal_handling=False, pytorch_threads=1,
        maximum_uninformed=3 * nlive,
        training_config={"max_epochs": 40, "patience": 8, "batch_size": nlive},
        flow_config={"n_blocks": 3, "n_neurons": 32, "n_layers": 2})
    sampler.run(plot=False, save=False)
    elapsed = perf_counter() - start
    x = sampler.nested_samples
    logw = sampler.ns.state.log_posterior_weights
    weights = np.exp(logw - logsumexp(logw))
    theta = model.coordinates(x)
    raw = np.stack([forward.unbeamed(t) for t in theta])
    rates = raw[:, :, :, 0].sum(axis=2)
    channels = [0, EOS.index(eos) + 1] if joint else [0]
    cells = raw[:, channels]

    np.savez_compressed(folder / "samples.npz", theta=theta, rates=rates, weights=weights,
                        cells=cells, loglike=x["logL"], elapsed=elapsed, joint=joint, eos=eos, full=full, nlive=nlive)
    return elapsed


def rescale(forward, bank, fj, cap, beam):
    """Reuse fixed unit-uniform coordinates, updating the mixture likelihood."""
    if bool(bank["full"]):
        raise ValueError("Supply the shape-only samples.")
    if not 1 < cap <= 25:
        raise ValueError("Use a cap between 1 (exclusive) and 25 degrees.")
    if not bool(bank["joint"]):
        # The BNS shape is independent of angle. Integrate its uniform prior.
        nodes, weights = np.polynomial.legendre.leggauss(40)
        angles = 1 + (cap - 1) * (1 + nodes) / 2
        mu = fj * bank["rates"][:, :1] * beam(angles)
        return mu, bank["weights"][:, None] * weights / 2, fj * bank["rates"][:, 0] * beam(cap)

    angles = 1 + (cap - 1) * (bank["theta"][:, 2:4] - 1) / 24
    b = beam(angles)
    cells = (fj * b[:, 0, None, None] * bank["cells"][:, 0]
             + b[:, 1, None, None] * bank["cells"][:, 1])
    logw = forward.log_shape(cells) - bank["loglike"] + bank["logw"]
    mu = cells[:, :, 0].sum(axis=1)
    # Increase both contributions in proportion, preserving eta and the shape.
    ceiling = mu * beam(cap) / b.max(axis=1)
    return mu[:, None], np.exp(logw - logsumexp(logw))[:, None], ceiling


def scan(forward, folder, caps, geometry="midpoint", fractions=(.1, .5, 1.)):
    from scipy.special import gammainc
    from nsbh_geometry import beaming
    from nsbh_gwtc6_plots import _interval
    beam, _ = beaming(geometry)
    rows = []
    for case in ("bns", "joint"):
        with np.load(Path(folder) / f"{case}_shape" / "samples.npz") as f:
            bank = {k: f[k] for k in f.files}
        keep = (bank["weights"] > 0) & np.isfinite(bank["loglike"])
        for k in ("rates", "theta", "weights", "loglike", "cells"):
            bank[k] = bank[k][keep]
        bank["logw"] = np.log(bank["weights"])
        for fj in fractions:
            for cap in caps:
                mu, weights, ceiling = rescale(forward, bank, fj, cap, beam)
                q16, median, q84 = _interval(mu.ravel(), weights.ravel())
                # Poisson probability of at least N, integrated over the shape fit.
                tail = (weights * gammainc(forward.n_triggers, mu)).sum(axis=1)
                marginal = weights.sum(axis=1)
                rows.append(dict(fit=case, geometry=geometry, fj=fj, cap=cap,
                                 mu_lo=q16, mu=median, mu_hi=q84, upper_tail=tail.sum(),
                                 ess=1 / (marginal @ marginal),
                                 reachable=marginal @ (ceiling >= forward.n_triggers),
                                 tail_ess=1 / np.sum((tail / tail.sum())**2) if tail.sum() else 0.))
    return pd.DataFrame(rows)


def prediction_plot(data, observed, min_tail=30):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy.stats import norm
    from nsbh_angle_caps import FITS, JET_COLORS, _cap_axis
    from nsbh_plots import _legend

    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5.), sharex=True, sharey="row", layout="constrained")
    handles = []
    for j, (fit_name, label) in enumerate(FITS.items()):
        ax, tail = axes[:, j]
        ax.set_title(label)
        ax.axhline(observed, color="k", lw=1)
        for sigma in (1, 2):
            tail.axhline(norm.sf(sigma), ls="--", color=".4", lw=.9)
        for (fj, rows), color in zip(data[data.fit == fit_name].groupby("fj"), JET_COLORS):
            ax.plot(rows.cap, rows.mu, color=color)
            ax.fill_between(rows.cap, rows.mu_lo, rows.mu_hi, color=color, alpha=.12)
            tail.plot(rows.cap, rows.upper_tail.where(rows.tail_ess >= min_tail), color=color)
            if j == 0:
                handles.append(Line2D([], [], color=color, label=rf"$f_j^{{\rm BNS}}={fj:g}$"))
        ax.set_yscale("log")
        tail.set_ylim(bottom=0, top=max(.18, data.upper_tail.max() * 1.05))
        _cap_axis(tail, data.cap)
    axes[0, 0].set_ylabel(r"Shape-only $\mu$ (68 percent)")
    axes[1, 0].set_ylabel(r"$P(N_{\rm rep}\geq N_{\rm obs})$")
    handles += [Line2D([], [], color="k", label=rf"$N={observed}$"),
                Line2D([], [], color=".4", ls="--", label="One-sided 1 and 2 sigma")]
    _legend(fig, handles)
    return fig
