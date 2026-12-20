"""Weighted posterior summaries and paper-style plots for the NSBH analysis."""

from pathlib import Path
from shutil import which
from subprocess import DEVNULL, run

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
RE23_MEDIAN = 6.1
GWTC5_RATIO = (.46, 8.89)
GWTC5_BNS = (5.1, 154.7)
GWTC5_NSBH = (6.7, 32.8)
ALPHA_COLORS = {0.5: "#1d438c", 1.: "#8052ae", 3.: "#c45877", 5.: "#dd8736"}
EOS_LINE = {"DD2": "-", "SFHo": "--"}
MODEL_MARKERS = dict(zip(
    ("F", "F19", "F5M", "K150", "K265", "LC", "LK", "LX", "NT", "NTC",
     "OPT", "QCBB", "QCBSE", "QHE", "RBSE", "SND"),
    ("o", "v", "^", "<", ">", "s", "p", "P", "*", "h", "H", "D", "d", "X", "8", "x"),
))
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


def configure_style(repo):
    plt.style.use(Path(repo) / "configurations" / "style.mplstyle")
    tex_fonts = which("latex") and which("kpsewhich") and all(
        run(["kpsewhich", name], stdout=DEVNULL, check=False).returncode == 0
        for name in ("type1cm.sty", "type1ec.sty")
    )
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "figure.titlesize": 9, "text.usetex": bool(tex_fonts),
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    })


def _legend(fig, handles):
    fig.legend(handles=handles, loc="outside upper center", ncols=(len(handles) + 1) // 2,
               frameon=True, handlelength=1.15, columnspacing=.7,
               handletextpad=.3, borderpad=.35, labelspacing=.28)


def _population_handles(data):
    return [
        *(Line2D([], [], color=color, marker="o", linestyle="none", label=rf"$\alpha={a:g}$")
          for a, color in ALPHA_COLORS.items() if a in data.alpha_ce.unique()),
        *(Line2D([], [], color=".2", marker=MODEL_MARKERS[model], linestyle="none", label=model)
          for model in sorted(data.model.unique())),
    ]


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
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.65), layout="constrained")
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
    _legend(fig, handles)
    return fig


def bns_comparison(summary, bns_only):
    right = bns_only.rename(columns={f"theta_bns{s}": f"theta_bns_only{s}" for s in ("", "_lo", "_hi")})
    keys = ["population", "alpha_ce", "geometry", "fj_bns"]
    fields = ["theta_bns_only", "theta_bns_only_lo", "theta_bns_only_hi"]
    return summary.merge(right[keys + fields], on=keys, validate="many_to_one")


def grid_figure(summary, geometry, quantity, only_problematic=False, qcbse_only=False,
                show_credible_intervals=False, ratio_band=GWTC5_RATIO):
    data = summary[summary.geometry.eq(geometry)]
    if qcbse_only:
        data = data[data.population.eq("qcbse") & data.alpha_ce.isin([3., 5.])]
    if only_problematic:
        data = data[data.problematic]
    if data.empty:
        raise ValueError(f"No {geometry} posterior summaries for this selection")
    fields = {"eta": ("ratio", "eta", r"$R_{\rm BNS}/R_{\rm NSBH}$", r"$\eta_{\rm NSBH}^{\rm det}$"),
              "angles": ("theta_bns", "theta_nsbh", r"$\theta_{\rm BNS}$ (deg)", r"$\theta_{\rm NSBH}$ (deg)"),
              "eta_theta": ("theta_bns", "eta", r"$\theta_{\rm BNS}$ (deg)", r"$\eta_{\rm NSBH}^{\rm det}$"),
              "theta_shift": ("theta_bns_only", "theta_bns",
                              r"$\theta_{\rm BNS}$, BNS only (deg)", r"$\theta_{\rm BNS}$, BNS+NSBH (deg)")}
    x_key, y_key, x_label, y_label = fields[quantity]
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 7.0), layout="constrained", sharex=True, sharey=True)

    for i, fj in enumerate(reversed(FJ_BNS)):
        for j, eos in enumerate(EOS):
            ax = axes[i, j]
            part = data[data.fj_bns.eq(fj) & data.eos.eq(eos)].sort_values("gwtc_compatible")
            if quantity == "eta":
                ax.set_xscale("log")
                if ratio_band is not None:
                    ax.axvspan(*ratio_band, color=".88", zorder=0)
            else:
                ax.set_xlim(0, 26)
            if y_key == "eta":
                ax.set_yscale("log")
                ax.axhline(.5, color=".45", linestyle="--", linewidth=.7)
            else:
                ax.set_ylim(0, 26)
            if quantity in ("angles", "eta_theta", "theta_shift"):
                ax.axvline(RE23_MEDIAN, color=".45", linestyle=":", linewidth=.85)
            if quantity in ("angles", "theta_shift"):
                ax.axhline(RE23_MEDIAN, color=".45", linestyle=":", linewidth=.85)
            if quantity == "theta_shift":
                ax.plot((0, 26), (0, 26), color=".45", linestyle="--", linewidth=.75)
            for row in part.itertuples():
                x, y = getattr(row, x_key), getattr(row, y_key)
                color = ALPHA_COLORS[row.alpha_ce]
                alpha = 1 if row.gwtc_compatible else .26
                marker = MODEL_MARKERS[row.model]
                if show_credible_intervals:
                    xerr = ([[x - getattr(row, x_key+"_lo")], [getattr(row, x_key+"_hi") - x]]
                            if x_key != "ratio" else None)
                    yerr = [[y - getattr(row, y_key+"_lo")], [getattr(row, y_key+"_hi") - y]]
                    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=marker, ms=3.6,
                                color=color, alpha=alpha, elinewidth=.65, linestyle="none")
                else:
                    ax.plot(x, y, linestyle="none", marker=marker, ms=3.6, color=color, alpha=alpha)
            ax.text(.97, .94, rf"{eos}, $f_j^{{\rm BNS}}={fj:g}$", transform=ax.transAxes,
                    ha="right", va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})
    fig.supxlabel(x_label)
    fig.supylabel(y_label)
    _legend(fig, _population_handles(data))
    return fig


def rate_plane(summary, ratio_band=GWTC5_RATIO):
    data = summary.drop_duplicates(["population", "alpha_ce"]).sort_values("gwtc_compatible")
    fig, ax = plt.subplots(figsize=(7.1, 3.65), layout="constrained")
    x = np.geomspace(data.rate_nsbh.min() * .8, data.rate_nsbh.max() * 1.2, 200)
    ax.add_patch(Rectangle((GWTC5_NSBH[0], GWTC5_BNS[0]), np.ptp(GWTC5_NSBH), np.ptp(GWTC5_BNS),
                           facecolor="none", edgecolor=".35", linewidth=.9, zorder=1))
    if ratio_band is not None:
        ax.fill_between(x, ratio_band[0] * x, ratio_band[1] * x, color=".88", zorder=0)
    for row in data.itertuples():
        ax.plot(row.rate_nsbh, row.rate_bns, ls="none", marker=MODEL_MARKERS[row.model], ms=4.4,
                color=ALPHA_COLORS[row.alpha_ce], alpha=1 if row.gwtc_compatible else .35)
    ax.set(xscale="log", yscale="log", xlim=(x[0], x[-1]),
           ylim=(data.rate_bns.min() * .7, data.rate_bns.max() * 1.6),
           xlabel=r"$R_{\rm NSBH}(0)$ (Gpc$^{-3}$ yr$^{-1}$)",
           ylabel=r"$R_{\rm BNS}(0)$ (Gpc$^{-3}$ yr$^{-1}$)")
    _legend(fig, _population_handles(data))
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
