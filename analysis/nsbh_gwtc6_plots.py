"""Posterior summaries and figures for the GWTC-6.0 population selection."""

from pathlib import Path
from shutil import which
from subprocess import DEVNULL, run

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator
from scipy.ndimage import gaussian_filter1d
from scipy.special import xlogy

from nsbh_grid import ANGLE, EOS, FJ_BNS, PARAMETERS, scenario_file

COLUMN, PAGE = 88/25.4, 180/25.4
QCBSE = (("qcbse", 3.), ("qcbse", 5.))
ALPHA_COLORS = {0.5: "#1d438c", 1.: "#8052ae", 3.: "#c45877", 5.: "#dd8736"}
MODEL_MARKERS = dict(zip(
    ("F", "F19", "F5M", "K150", "K265", "LC", "LK", "LX", "NT", "NTC",
     "OPT", "QCBB", "QCBSE", "QHE", "RBSE", "SND"),
    ("o", "v", "^", "<", ">", "s", "p", "P", "*", "h", "H", "D", "d", "X", "8", "x"),
))

ANGLES = ("theta_bns", "theta_nsbh")
LABELS = {
    "theta_bns": r"$\theta_{\rm BNS}$ [deg]",
    "theta_nsbh": r"$\theta_{\rm NSBH}$ [deg]",
    "eta": r"$\eta_{\rm NSBH}^{\rm det}$",
    "ratio": r"$R_{\rm BNS}(0)/R_{\rm NSBH}(0)$",
    "rate_bns": r"$R_{\rm BNS}(0)$ [Gpc$^{-3}$ yr$^{-1}$]",
    "rate_nsbh": r"$R_{\rm NSBH}(0)$ [Gpc$^{-3}$ yr$^{-1}$]",
    "triggers": r"$\mu$",
}
RATE_FIELDS = ("ratio", "rate_bns", "rate_nsbh")


def configure_style(repo):
    plt.style.use(Path(repo) / "configurations" / "style.mplstyle")
    tex_fonts = which("latex") and which("kpsewhich") and all(
        run(["kpsewhich", name], stdout=DEVNULL, check=False).returncode == 0
        for name in ("type1cm.sty", "type1ec.sty")
    )
    plt.rcParams.update({
        "axes.grid": False, "savefig.bbox": None, "legend.frameon": False,
        "axes.linewidth": .8, "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.minor.width": .6, "ytick.minor.width": .6,
        "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.minor.size": 2, "ytick.minor.size": 2,
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "figure.titlesize": 9, "text.usetex": bool(tex_fonts),
        "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    })


def _legend(fig, handles, ncols=None):
    fig.legend(handles=handles, loc="outside upper center", ncols=ncols or (len(handles) + 1) // 2,
               frameon=False, handlelength=1.55, columnspacing=.7,
               handletextpad=.3, borderpad=.35, labelspacing=.28)


def _population_handles(data):
    return [
        *(Line2D([], [], color=color, marker="o", ms=4, linestyle="none", label=rf"$\alpha={a:g}$")
          for a, color in ALPHA_COLORS.items() if a in data.alpha_ce.unique()),
        *(Line2D([], [], color=".2", marker=MODEL_MARKERS[model], ms=4, linestyle="none", label=model)
          for model in sorted(data.model.unique())),
    ]


def _line(ax, values, weights, limits, color, ls):
    bins = np.linspace(*limits, 61)
    histogram = np.histogram(values, bins=bins, weights=weights, density=True)[0]
    density = gaussian_filter1d(histogram, sigma=1.6, mode="reflect")
    ax.plot((bins[1:] + bins[:-1]) / 2, density, color=color, ls=ls, lw=1.25)
    ax.set_xlim(*limits)


def posterior(roots, model, scenario):
    """Use the first available posterior, with refinements listed first."""
    paths = [scenario_file(root, model, scenario) for root in roots]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing posterior: {paths[0]}")
    with np.load(path) as fit:
        positive = fit["weights"] > 0
        arrays = {key: fit[key][positive] for key in ("theta", "weights", "eta", "triggers")}
    return {**arrays, "fit_source": path.parent.parent.name}


def _interval(values, weights, sorted_values=False):
    order = slice(None) if sorted_values else np.argsort(values)
    w = weights[order]
    cdf = (np.cumsum(w) - .5 * w) / w.sum()
    return np.interp((.16, .5, .84), cdf, values[order])


def summarize(membership, roots, geometry, eos=None):
    """Central weighted 68% intervals and binned KL for the sampled angles."""
    rows = []
    bns_only = eos is None
    for model in membership.to_dict("records"):
        key = (model["population"], model["alpha_ce"])
        for fj in FJ_BNS:
            fit = posterior(roots, key, (geometry, eos or EOS[0], fj))
            weights = fit["weights"] / fit["weights"].sum()
            row = {**model, "fj_bns": fj, "ess": 1 / np.sum(weights**2), "fit_source": fit["fit_source"]}
            series = {"triggers": fit["triggers"]}
            if not bns_only:
                series["eta"] = fit["eta"]
            for name in ANGLES[:1] if bns_only else ANGLES:
                col = PARAMETERS.index(name)
                series[name] = fit["theta"][:, col]
                # Equal-width bins under a flat angle prior. Use the same grid for both channels.
                bins = np.linspace(*ANGLE, 13)
                mass = np.histogram(series[name], bins, weights=weights)[0]
                row[f"{name}_kl_bits"] = np.sum(xlogy(mass, mass * (len(bins) - 1))) / np.log(2)
            for name, values in series.items():
                row[f"{name}_lo"], row[name], row[f"{name}_hi"] = _interval(values, weights)
            rows.append(row)
    return pd.DataFrame(rows)


def angle_widths(joint, bns):
    """Average width per case and average of matched f_j=1 / f_j=0.1 width ratios."""
    rows = []
    for fit, data, names in (("BNS only", bns, ANGLES[:1]), ("BNS + NSBH", joint, ANGLES)):
        compatible = data[data.compatible]
        for name in names:
            width = compatible[f"{name}_hi"] - compatible[f"{name}_lo"]
            pairs = compatible.assign(width=width).pivot(
                index=["population", "alpha_ce"], columns="fj_bns", values="width")
            prior_width = .68 * np.ptp(ANGLE)
            for fj in FJ_BNS:
                part = compatible.fj_bns.eq(fj)
                rows.append({"fit": fit, "angle": name, "fj_bns": fj, "populations": part.sum(),
                             "mean_width_deg": width[part].mean(),
                             "prior_width_deg": prior_width,
                             "mean_width_over_prior": width[part].mean() / prior_width,
                             "mean_KL_bits_12_bins": compatible.loc[part, f"{name}_kl_bits"].mean(),
                             "mean_width_fj1_over_fj": (pairs[1.] / pairs[fj]).mean()})
    return pd.DataFrame(rows)


def _panel(ax, data, x, y, intervals, fade=.20, grey_errors=False):
    for row in data.sort_values("compatible").itertuples(index=False):
        x_value, y_value = getattr(row, x), getattr(row, y)
        errors = []
        for name, value in ((x, x_value), (y, y_value)):
            if intervals and (pd.isna(row.compatible) or row.compatible) and hasattr(row, f"{name}_lo"):
                errors.append([[value - getattr(row, f"{name}_lo")],
                               [getattr(row, f"{name}_hi") - value]])
            else:
                errors.append(None)
        opacity = 1 if pd.isna(row.compatible) or row.compatible else fade
        color = ALPHA_COLORS[row.alpha_ce]
        if any(e is not None for e in errors):
            ax.errorbar(x_value, y_value, xerr=errors[0], yerr=errors[1], fmt="none",
                        ecolor=".4" if grey_errors else color, alpha=.30 if grey_errors else 1.,
                        elinewidth=.65, capsize=1.2, capthick=.65, zorder=1)
        ax.plot(x_value, y_value, marker=MODEL_MARKERS[row.model], ms=3.6,
                linestyle="none", color=color, alpha=opacity, zorder=2)
    if x in RATE_FIELDS:
        ax.set_xscale("log")
    if x.startswith("theta_bns") or x == "theta_nsbh":
        ax.set_xlim(0, 26)
    if y in ANGLES:
        ax.set_ylim(0, 26)


def _figure(data, columns, intervals, fade=.20, observed=None):
    """One row per jet fraction and one column per pair of variables."""
    fig, axes = plt.subplots(3, len(columns), figsize=(7.1, 6.05), layout="constrained",
                             sharex="col", sharey=True, squeeze=False)
    for j, (table, x, y, xlabel, title) in enumerate(columns):
        for i, fj in enumerate(FJ_BNS):
            ax = axes[i, j]
            _panel(ax, table[table.fj_bns.eq(fj)], x, y, intervals, fade=fade)
            if observed is not None:
                ax.axhline(observed, color=".45", lw=.75, ls="--", zorder=0)
            ax.text(.04, .94, rf"$f_j^{{\rm BNS}}={fj:g}$", transform=ax.transAxes, va="top")
        axes[-1, j].set_xlabel(xlabel)
        axes[0, j].set_title(title)
    fig.supylabel(LABELS[columns[0][2]])
    _legend(fig, _population_handles(data))
    return fig


def _eos_panels(tables, x, y, xlabel, ylabel, *, intervals=False, grey_errors=False, fade=.2):
    fig, axes = plt.subplots(2, 3, figsize=(PAGE, 4.65), layout="constrained",
                             sharex=True, sharey=True)
    for row, eos in zip(axes, EOS):
        data = tables[eos]
        for ax, fj in zip(row, FJ_BNS):
            part = data[data.fj_bns.eq(fj)]
            _panel(ax, part, x, y, intervals, fade, grey_errors)
            if y == "eta":
                ax.set_yscale("log")
            else:
                ax.plot([0, 26], [0, 26], color=".5", lw=.75, ls="--", zorder=0)
        row[0].set_ylabel(eos)
    for ax, fj in zip(axes[0], FJ_BNS):
        ax.set_title(rf"$f_j^{{\rm BNS}}={fj:g}$")
    fig.supxlabel(xlabel, fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    _legend(fig, _population_handles(tables[EOS[0]]))
    return fig


def eta_rates(joint, fade=.20):
    """Both EOS, all populations, posterior medians only."""
    return _eos_panels(joint, "ratio", "eta", LABELS["ratio"], LABELS["eta"], fade=fade)


def eta_angles(joint, intervals=True, fade=.20):
    return _figure(joint, [(joint, x, "eta", LABELS[x], "") for x in ANGLES], intervals, fade=fade)


def angle_pairs(joint, intervals=True):
    data = joint[joint.compatible]
    return _figure(data, [(data, "theta_bns", "theta_nsbh", LABELS["theta_bns"], "")], intervals)


def angle_shift(joint, bns, intervals=True, grey_errors=True):
    keys = ["population", "alpha_ce", "fj_bns"]
    fields = ["theta_bns", "theta_bns_lo", "theta_bns_hi"]
    baseline = bns[keys + fields].rename(columns={s: s.replace("theta_bns", "theta_bns_only")
                                                 for s in fields})
    tables = {eos: sample[sample.compatible].merge(baseline, on=keys, validate="one_to_one")
              for eos, sample in joint.items()}
    return _eos_panels(tables, "theta_bns_only", "theta_bns", LABELS["theta_bns"] + ", BNS only",
                       LABELS["theta_bns"] + ", BNS + NSBH", intervals=intervals,
                       grey_errors=grey_errors)


def trigger_check(joint, bns, observed, intervals=True):
    a, b = bns[bns.compatible], joint[joint.compatible]
    columns = [(d, "ratio", "triggers", LABELS["ratio"], label)
               for d, label in ((a, "BNS only"), (b, "BNS + NSBH"))]
    return _figure(b, columns, intervals, observed=observed)


def rate_plane(region, membership, fade=.20):
    fig, ax = plt.subplots(figsize=(COLUMN, 3.9), layout="constrained")
    ax.contour(region.rate_nsbh, region.rate_bns, region.density,
               levels=[region.level], colors=".2", linewidths=.9)
    _panel(ax, membership, "rate_nsbh", "rate_bns", False, fade=fade)
    ax.set(yscale="log", xlabel=LABELS["rate_nsbh"], ylabel=LABELS["rate_bns"],
           xlim=(.65, 600), ylim=(.06, 500))
    for axis, ticks in [(ax.xaxis, [1, 10, 100, 500]), (ax.yaxis, [.1, 1, 10, 100])]:
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        axis.set_minor_locator(LogLocator(subs=np.arange(2, 10)))
        axis.set_minor_formatter(plt.NullFormatter())
    _legend(fig, _population_handles(membership), ncols=4)
    ax.legend(handles=[Line2D([], [], color=".2", lw=.9, label="GWTC-6.0")], loc="lower left")
    return fig


def qcbse_focus(models, roots, geometry, intervals=False):
    """Color identifies the merger channel, line style identifies the EOS."""
    keys = [k for k in QCBSE if (models.population.eq(k[0]) & models.alpha_ce.eq(k[1])).any()]
    if not keys:
        return None
    fig, axes = plt.subplots(len(keys), 4, figsize=(PAGE, 1.75 * len(keys) + .65),
                             layout="constrained", squeeze=False, sharex="col")
    colors = ("black", "#d62728")
    for row, model in zip(axes, keys):
        row[0].set_ylabel(rf"$\alpha_{{\rm CE}}={model[1]:g}$")
        for j, fj in enumerate((.1, 1.)):
            for e, eos in enumerate(EOS):
                fit = posterior(roots, model, (geometry, eos, fj))
                for k, color in enumerate(colors):
                    eta = (1 - fit["eta"], fit["eta"])[k]
                    theta = fit["theta"][:, PARAMETERS.index(ANGLES[k])]
                    for ax, values, bounds in ((row[j], eta, (0., 1.)), (row[j+2], theta, ANGLE)):
                        _line(ax, values, fit["weights"], bounds, color, ("-", "--")[e])
                        if intervals:
                            lo, mid, hi = _interval(values, fit["weights"])
                            y = .06 + .055 * (2 * k + e)
                            ax.plot([lo, mid, hi], [y]*3, transform=ax.get_xaxis_transform(),
                                    color=color, ls=("-", "--")[e], marker="|", markevery=[1], lw=1.)
            row[j].set_yscale("log")
            row[j].set_ylim(.045, max(line.get_ydata().max() for line in row[j].lines)*1.3)
    for j, fj in enumerate((.1, 1., .1, 1.)):
        axes[0,j].set_title(rf"$f_j^{{\rm BNS}}={fj:g}$")
        axes[-1,j].set_xlabel(r"$\eta^{\rm det}$" if j < 2 else r"$\theta$ [deg]")
    fig.supylabel("Posterior density", fontsize=9)
    handles = [Line2D([], [], color=c, label=name) for c, name in zip(colors, ("BNS", "NSBH"))]
    handles += [Line2D([], [], color=".35", ls=ls, label=name) for ls,name in zip(("-", "--"), EOS)]
    _legend(fig, handles, ncols=4)
    return fig


def save_figure(fig, destination):
    if fig is not None:
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
        plt.show()
        plt.close(fig)


def qcbse_corner(roots, geometry, alpha_ce, fj):
    import corner

    names = ("A", "log10_kappa", "theta_bns", "theta_nsbh")
    labels = [r"$A$", r"$\log_{10}\kappa_{\rm NSBH}$",
              r"$\theta_{\rm BNS}$ [deg]", r"$\theta_{\rm NSBH}$ [deg]"]
    ranges = [(1.5, 6.), (-2., 0.), (1., 25.), (1., 25.)]
    columns = [PARAMETERS.index(name) for name in names]
    colors = {"DD2": "#252525", "SFHo": "#e98229"}
    fig = plt.figure(figsize=(PAGE, PAGE))
    for eos in EOS:
        # The historical refinements cover DD2 alone. Compare EOS from the same pass.
        fit = posterior(roots[-1:], ("qcbse", alpha_ce), (geometry, eos, fj))
        theta, weights = fit["theta"], fit["weights"]
        fig = corner.corner(
            theta[:, columns], weights=weights, labels=labels, range=ranges, fig=fig,
            color=colors[eos], bins=24, levels=(.68, .90), smooth=1.35, smooth1d=.9,
            label_kwargs={"fontsize": 11}, max_n_ticks=4,
            plot_datapoints=False, plot_density=False, no_fill_contours=True,
            contour_kwargs={"linestyles": ["-", "--"]},
        )
    for ax in fig.axes:
        ax.tick_params(labelsize=9)
    fig.suptitle(rf"QCBSE, $\alpha_{{\rm CE}}={alpha_ce:.1f}$, $f_j^{{\rm BNS}}={fj:g}$", y=.98, fontsize=11)
    fig.legend(handles=[Line2D([], [], color=colors[eos], label=eos) for eos in EOS],
               loc="upper right", bbox_to_anchor=(.96, .96), frameon=False, fontsize=10)
    return fig

def count_comparison(joint, bns, observed):
    keys = ["population", "model", "alpha_ce", "fj_bns", "ratio"]
    fields = keys + ["triggers_lo", "triggers", "triggers_hi"]
    counts = bns[fields].merge(joint[joint.compatible][fields], on=keys,
                               suffixes=("_bns", "_joint"), validate="one_to_one")
    for fit in ("bns", "joint"):
        counts[f"observed_in_68_{fit}"] = ((counts[f"triggers_lo_{fit}"] <= observed)
                                           & (observed <= counts[f"triggers_hi_{fit}"]))
    return counts


def all_population_samples(joint, membership, results, geometry):
    """Fill the compatible run with its complementary joint fits for Plot 2."""
    missing = membership[~membership.compatible]
    folder = results / "runs" / "remaining" / geometry / "joint"
    if all(len(data) == len(membership) * len(FJ_BNS) for data in joint.values()):
        return joint
    if not all(scenario_file(folder, (m.population, m.alpha_ce), (geometry, eos, fj)).is_file()
               for m in missing.itertuples() for eos in EOS for fj in FJ_BNS):
        return None
    result = {}
    for eos, data in joint.items():
        other = summarize(missing, [folder], geometry, eos)
        table = pd.concat([data, other], ignore_index=True)
        if len(table) != len(membership) * len(FJ_BNS) or table.duplicated(
                ["population", "alpha_ce", "fj_bns"]).any():
            return None
        result[eos] = table
    return result
