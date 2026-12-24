"""Empirical CDF checks for the GBM spectral sample and all triggers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .forward import FLUX_EDGES, PEAK_EDGES


def style():
    path = Path(__file__).with_name("style.mplstyle")
    if not path.exists():
        path = path.parents[2] / "configurations/style.mplstyle"
    return plt.style.context(
        [
            path,
            {
                "text.usetex": False,
                "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
            },
        ]
    )


def _cdf(ax, observed, samples, label, lower):
    observed = np.sort(observed)
    samples = [np.sort(s) for s in samples if len(s)]
    if not samples:
        raise ValueError("No recovered peaks in these replicates")
    x = np.geomspace(lower, observed[-1], 512)
    curves = [np.searchsorted(s, x, side="right") / len(s) for s in samples]
    lo, median, hi = np.quantile(curves, [0.05, 0.5, 0.95], axis=0)
    ax.fill_between(x, lo, hi, color="C0", alpha=0.22, label="90% predictive")
    ax.plot(x, median, color="C0", lw=2, label="Simulated")
    ax.step(
        observed,
        np.arange(1, len(observed) + 1) / len(observed),
        where="post",
        color="C1",
        lw=2,
        label="Observed",
    )
    ax.set(xlabel=label, xscale="log", xlim=(x[0], x[-1]), ylim=(0, 1.01))


def plot_ppc(data, rep):
    with style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
        _cdf(axes[0], data.pflux, rep["pflux"], r"Peak Flux (ph/cm$^2$/s)", FLUX_EDGES[0])
        _cdf(axes[1], data.epeak, rep["epeak"], "Peak Energy (keV)", PEAK_EDGES[0])
        axes[0].set_ylabel("CDF")
        axes[0].legend(loc="lower right", fontsize=11)
        axes[2].hist(rep["total"], bins=15, color="C0", alpha=0.7, density=True)
        axes[2].axvline(
            data.n_triggers, color="C1", ls="--", lw=2, label=f"Observed ({data.n_triggers})"
        )
        axes[2].set(xlabel="Total GBM triggers", ylabel="Density")
        axes[2].set_ylim(0, 1.18 * axes[2].get_ylim()[1])
        axes[2].legend(fontsize=11, loc="upper right")
        return fig
