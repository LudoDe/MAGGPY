"""Weighted posterior summaries and paper-style plots for the NSBH analysis."""

from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.ndimage import gaussian_filter1d

from maggpy.nsbh.forward import EOS, FJ_BNS, GEOMETRIES, PARAMETERS, SCENARIOS, local_rates
from maggpy.nsbh.nessai_analysis import scenario_file

QCBSE = (("qcbse", 3.), ("qcbse", 5.))
RE23 = (2.9, 15.4)
ALPHA_COLORS = {0.5: "#1d438c", 1.: "#8052ae", 3.: "#c45877", 5.: "#dd8736"}
EOS_LINE = {"DD2": "-", "SFHo": "--"}
GEOMETRY_LABEL = {"midpoint": "Flat midpoint", "lognormal": "Log-normal"}
PROBLEMATIC = {
    "midpoint": {
        .5: "F F5M K150 K265 LC LK LX NT NTC OPT QCBSE QHE RBSE SND",
        1.: "K150 K265 LC LK LX NT OPT QCBB QCBSE",
        3.: "K150 K265 QCBB QCBSE",
        5.: "F F19 F5M K150 K265 NT QCBB QCBSE QHE RBSE SND",
    },
    "lognormal": {
        .5: "K265 LC LK LX OPT QCBSE RBSE",
        1.: "LK LX",
        3.: "QCBSE",
        5.: "K265 OPT QCBB QCBSE RBSE",
    },
}


def configure_style():
    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.linewidth": 1.05,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "legend.frameon": False,
    })


def _quantiles(values, weights):
    order = np.argsort(values)
    sorted_weights = weights[order]
    cdf = (np.cumsum(sorted_weights) - sorted_weights / 2) / sorted_weights.sum()
    return np.interp([.05, .5, .95], cdf, values[order])


def _posterior(root, model, geometry, eos, fj):
    with np.load(scenario_file(root, model, (geometry, eos, fj))) as fit:
        positive = fit["weights"] > 0
        return fit["theta"][positive], fit["eta"][positive], fit["weights"][positive]


def summarize(root, datafiles, models):
    columns = ["population", "model", "alpha_ce", "geometry", "eos", "fj_bns",
               "rate_bns", "rate_nsbh", "ratio", "gwtc_compatible", "problematic", "ess"]
    summaries = ("eta", "theta_bns", "theta_nsbh", "triggers")
    labels = columns + [key+suffix for key in summaries for suffix in ("_lo", "", "_hi")]
    manifest = pd.read_csv(Path(datafiles) / "MRD_outputs" / "MRD_manifest.csv")
    codes = manifest[manifest.compact_object.eq("BNS")].set_index("population").model.to_dict()
    theta_columns = [PARAMETERS.index(name) for name in summaries[1:3]]

    rows = []
    for model in models:
        bns, nsbh = local_rates(datafiles, *model)
        code = codes[model[0]]
        for geometry, eos, fj in SCENARIOS:
            filename = scenario_file(root, model, (geometry, eos, fj))
            if not filename.is_file():
                continue
            with np.load(filename) as fit:
                weights = fit["weights"]
                positive = weights > 0
                angles = fit["theta"][positive][:, theta_columns]
                values = (fit["eta"][positive], *angles.T, fit["triggers"][positive])
                row = [model[0], code, model[1], geometry, eos, fj, bns, nsbh, bns / nsbh,
                       5.1 <= bns <= 154.7 and 6.7 <= nsbh <= 32.8,
                       code in PROBLEMATIC[geometry].get(model[1], "").split(), float(fit["ess"])]
                rows.append(row + [v for series in values for v in _quantiles(series, weights[positive])])
    return pd.DataFrame(rows, columns=labels)


def _line(ax, values, weights, limits, color, ls):
    bins = np.linspace(*limits, 101)
    histogram = np.histogram(values, bins=bins, weights=weights, density=True)[0]
    density = gaussian_filter1d(histogram, sigma=1.6, mode="reflect")
    ax.plot((bins[1:] + bins[:-1]) / 2, density, color=color, ls=ls, lw=1.55)
    ax.set_xlim(*limits)


def qcbse_distributions(root, geometry):
    """Eight panels in two rows, with fractions on the left and angles on the right."""
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6), layout="constrained")
    for row, model in enumerate(QCBSE):
        for col, fj in enumerate((.1, 1.)):
            fractions, angles = axes[row, col], axes[row, col + 2]
            for eos in EOS:
                theta, eta, weights = _posterior(root, model, geometry, eos, fj)
                for series, color in [(1 - eta, "black"), (eta, "#d62728")]:
                    _line(fractions, series, weights, (0., 1.), color, EOS_LINE[eos])
                for name, color in [("theta_bns", "black"), ("theta_nsbh", "#d62728")]:
                    _line(angles, theta[:, PARAMETERS.index(name)], weights, (1., 25.), color, EOS_LINE[eos])
            fractions.set_yscale("log")
            for ax in (fractions, angles):
                ax.text(.5, .93, rf"$\alpha_{{\rm CE}}={model[1]:.1f},\ f_j^{{\rm BNS}}={fj:g}$",
                        transform=ax.transAxes, ha="center", va="top",
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})
            if row == 1:
                fractions.set_xlabel("Population fraction")
                angles.set_xlabel("Opening angle (deg)")
    fraction_axes = axes[:, :2].ravel()
    top = max(line.get_ydata().max() for ax in fraction_axes for line in ax.lines)
    for ax in fraction_axes:
        ax.set_ylim(.05, 1.2 * top)
    for row in axes:
        row[0].set_ylabel("Posterior density")
    handles = [
        Line2D([], [], color="black", label=r"$\eta_{\rm BNS},\ \theta_{\rm BNS}$"),
        Line2D([], [], color="#d62728", label=r"$\eta_{\rm NSBH},\ \theta_{\rm NSBH}$"),
        *(Line2D([], [], color=".2", ls=EOS_LINE[eos], label=eos) for eos in EOS),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=4)
    return fig


def grid_figure(summary, geometry, quantity, only_problematic=False, qcbse_only=False):
    data = summary[summary.geometry.eq(geometry)]
    if qcbse_only:
        data = data[data.population.eq("qcbse") & data.alpha_ce.isin([3., 5.])]
    if only_problematic:
        data = data[data.problematic]
    if data.empty:
        raise ValueError(f"No {geometry} posterior summaries for this selection")
    fig, axes = plt.subplots(3, 2, figsize=(9.5, 9.2), layout="constrained", sharex=True, sharey=True)
    symbols = ("o", "v", "^", "<", ">", "s", "p", "P", "*", "h", "H", "D", "d", "X", "8", "x")
    markers = dict(zip(sorted(data.model.unique()), symbols))
    is_angle = quantity == "angles"
    for i, fj in enumerate(FJ_BNS):
        for j, eos in enumerate(EOS):
            ax = axes[i, j]
            part = data[data.fj_bns.eq(fj) & data.eos.eq(eos)].sort_values("gwtc_compatible")
            if is_angle:
                low, high = RE23
                ax.add_patch(Rectangle((low, low), high - low, high - low,
                                       facecolor="#e8e8e8", edgecolor="#626975", lw=1, zorder=0))
                ax.text(low + .4, low + .45, "RE23", color="#454953", fontsize=9)
                ax.set(xlim=(0, 26), ylim=(0, 26))
            else:
                ax.set(xscale="log", yscale="log")
            for row in part.itertuples():
                color = ALPHA_COLORS[row.alpha_ce]
                alpha = 1 if row.gwtc_compatible else .26
                marker = markers[row.model]
                if is_angle:
                    ax.plot(row.theta_bns, row.theta_nsbh, linestyle="none", marker=marker,
                            ms=5, color=color, alpha=alpha)
                else:
                    ax.errorbar(row.ratio, row.eta,
                                yerr=[[row.eta - row.eta_lo], [row.eta_hi - row.eta]],
                                fmt=marker, ms=4, color=color, alpha=alpha, elinewidth=.7)
            ax.text(.97, .94, rf"{eos}, $f_j^{{\rm BNS}}={fj:g}$", transform=ax.transAxes,
                    ha="right", va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})
    fig.supxlabel(r"$\theta_{\rm BNS}$ (deg)" if is_angle else r"$R_{\rm BNS}/R_{\rm NSBH}$")
    fig.supylabel(r"$\theta_{\rm NSBH}$ (deg)" if is_angle else r"$\eta_{\rm NSBH}^{\rm det}$")
    handles = [
        *(Line2D([], [], color=color, marker="o", linestyle="none", label=rf"$\alpha={a:g}$")
          for a, color in ALPHA_COLORS.items() if a in data.alpha_ce.unique()),
        *(Line2D([], [], color=".2", marker=marker, linestyle="none", label=model)
          for model, marker in markers.items()),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=7, fontsize=8.5)
    return fig


def qcbse_corner(root, geometry, alpha_ce, fj):
    names = ("A", "log10_kappa", "theta_bns", "theta_nsbh")
    labels = [r"$A$", r"$\log_{10}\kappa_{\rm NSBH}$",
              r"$\theta_{\rm BNS}$ (deg)", r"$\theta_{\rm NSBH}$ (deg)"]
    ranges = [(1.5, 6.), (-2., 0.), (1., 25.), (1., 25.)]
    columns = [PARAMETERS.index(name) for name in names]
    colors = {"DD2": "#252525", "SFHo": "#e98229"}
    fig = None
    for eos in EOS:
        theta, _, weights = _posterior(root, ("qcbse", alpha_ce), geometry, eos, fj)
        fig = corner.corner(
            theta[:, columns], weights=weights, labels=labels, range=ranges, fig=fig,
            color=colors[eos], bins=24, levels=(.68, .90), smooth=1., smooth1d=.7,
            plot_datapoints=False, plot_density=False, no_fill_contours=True,
            contour_kwargs={"linestyles": ["-", "--"]},
        )
    fig.suptitle(rf"QCBSE, $\alpha_{{\rm CE}}={alpha_ce:.1f}$, $f_j^{{\rm BNS}}={fj:g}$", y=.98)
    fig.legend(handles=[Line2D([], [], color=colors[eos], label=eos) for eos in EOS],
               loc="upper right", bbox_to_anchor=(.96, .96), frameon=True)
    return fig
