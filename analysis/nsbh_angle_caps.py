"""Reweight top-hat posteriors under nested upper angle limits."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.colors import AsinhNorm

from nsbh_grid import ANGLE, EOS, FJ_BNS, PARAMETERS
from nsbh_gwtc6_plots import PAGE, _interval, _legend, posterior


FITS = {"bns": "BNS only", "joint": "BNS + NSBH"}
COLORS = {"bns": "#21569a", "joint": "#c15425"}
KEYS = ["population", "model", "alpha_ce", "compatible", "fj_bns", "fit"]
JET_COLORS = ("#175f9f", "#c65c20", "#21836b")


def scan_fit(fit, joint, caps):
    """Truncate the uniform angular priors and renormalize the nested weights."""
    angle = fit["theta"][:, PARAMETERS.index("theta_bns")]
    if joint:
        angle = np.maximum(angle, fit["theta"][:, PARAMETERS.index("theta_nsbh")])
    order = np.argsort(fit["triggers"])
    angle, mu = angle[order], fit["triggers"][order]
    weights = fit["weights"][order] / fit["weights"].sum()
    for cap in caps:
        keep = angle <= cap
        mass = weights[keep].sum()
        if mass == 0:
            yield cap, 0., 0., np.nan, np.nan, np.nan
            continue
        w = weights[keep] / mass
        yield cap, mass, 1 / (w @ w), *_interval(mu[keep], w, sorted_values=True)


def scan_grid(membership, roots, caps, observed, min_ess, geometry, eos):
    caps = np.asarray(caps, dtype=float)
    if caps.ndim != 1 or len(caps) < 2 or not np.isfinite(caps).all() or min_ess <= 0:
        raise ValueError("Supply finite caps and a positive ESS threshold")
    if caps[0] != ANGLE[1] or np.any(np.diff(caps) >= 0) or caps[-1] <= ANGLE[0]:
        raise ValueError("Start at 25 degrees and decrease the cap toward the lower prior limit.")
    rows = []
    for pop in membership.itertuples():
        for fj in FJ_BNS:
            for channel in FITS:
                joint = channel == "joint"
                scenario = (geometry, eos if joint else EOS[0], fj)
                fit = posterior(roots[channel], (pop.population, pop.alpha_ce), scenario)
                key = (pop.population, pop.model, pop.alpha_ce, pop.compatible, fj, channel)
                for values in scan_fit(fit, joint, caps):
                    rows.append((*key, fit["fit_source"], *values))
    data = pd.DataFrame(rows, columns=KEYS + [
        "source", "cap", "retained_mass", "ess", "mu16", "mu", "mu84"])
    data["supported"] = data.ess >= min_ess
    data["z"] = (data.mu - observed) / np.sqrt(observed)
    data["poisson"] = data.z.abs() >= 1
    data["interval"] = (data.mu84 < observed) | (data.mu16 > observed)
    return data


def thresholds(data, criterion="poisson"):
    """First crossing on a descending grid, stopping at the first unsupported cut."""
    rows = []
    for keys, group in data.groupby(KEYS, sort=False):
        group = group.sort_values("cap", ascending=False).reset_index(drop=True)
        valid = group[group.supported.cummin()]
        hits = valid[valid[criterion]]
        crossing, previous = np.nan, np.nan
        if not hits.empty:
            i = hits.index[0]
            status = "already outside" if i == 0 else "crossing"
            if i:
                crossing, previous = valid.cap[i], valid.cap[i - 1]
            point = valid.iloc[i]
        elif len(valid) < len(group):
            status = "low ESS"
            point = group.iloc[len(valid)]
        else:
            status = "within range"
            point = group.iloc[-1]
        rows.append((*keys, status, crossing, previous, point.cap, point.mu, point.ess,
                     point.retained_mass, valid.cap.min(), int((valid[criterion].astype(int).diff() < 0).sum())))
    return pd.DataFrame(rows, columns=KEYS + [
        "status", "first_outside_deg", "previous_inside_deg", "marker_deg", "mu_at_marker",
        "ess_at_marker", "mass_at_marker", "lowest_supported_deg", "returns_inside"])


def _cap_axis(ax, caps):
    ax.set(xlim=(max(caps) + .25, min(caps) - .25), xlabel=r"$\theta_{\max}$ [deg]")
    ax.set_xticks(np.linspace(max(caps), min(caps), 6))


def example_figure(scans, observed, min_ess=30):
    """Compare BNS alone to the two EOS using the same count reference."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE, 3.05), layout="constrained", sharex=True)
    for ax, title, channels in zip(axes, FITS.values(), (["BNS"], EOS)):
        ax.set_title(title)
        ax.axhline(observed, color="k", lw=.9)
        for sign in (-1, 1):
            ax.axhline(observed + sign * np.sqrt(observed), ls=":", color=".4", lw=1.)
        for channel, style in zip(channels, ("-", "--")):
            data = scans[channel]
            for fj, color in zip(FJ_BNS, JET_COLORS):
                line = data[np.isclose(data.fj_bns, fj)].sort_values("cap")
                ax.plot(line.cap, line.mu.where(line.ess >= min_ess), color=color, ls=style, lw=1.3)
        _cap_axis(ax, data.cap)
    axes[0].set_ylabel(r"Expected GBM count $\mu$")
    handles = [Line2D([], [], color=c, label=rf"$f_j^{{\rm BNS}}={fj:g}$")
               for fj, c in zip(FJ_BNS, JET_COLORS)]
    handles += [Line2D([], [], color=".2", ls=style, label=eos)
                for eos, style in zip(EOS, ("-", "--"))]
    handles += [Line2D([], [], color="k", label=rf"$N={observed}$"),
                Line2D([], [], ls=":", color=".4", label=r"$N\pm\sqrt{N}$")]
    _legend(fig, handles, ncols=len(handles))
    return fig


def tension_figure(scans, min_ess=30):
    """Display actual grid cells with a shared signed scale. Grey marks low ESS."""
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.85), sharey=True, layout="constrained")
    for ax, channel in zip(axes, ("BNS", *EOS)):
        data = scans[channel]
        table = data.assign(T=data["T"].where(data.ess >= min_ess)).pivot(
            index="fj_bns", columns="cap", values="T")
        image = ax.pcolormesh(table.columns, table.index, table.values, shading="nearest",
                              cmap=plt.get_cmap("RdBu_r").with_extremes(bad=".75"),
                              norm=AsinhNorm(linear_width=.4, vmin=-8, vmax=8), rasterized=True)
        ax.set_title("BNS only" if channel == "BNS" else "BNS + NSBH, " + channel)
        ax.set(xlim=(table.columns.max(), table.columns.min()), ylim=(.1, 1.))
        ax.set_xticks(np.linspace(table.columns.min(), table.columns.max(), 6))
        ax.set_yticks([.1, .3, .5, .7, 1.])
    axes[0].set_ylabel(r"$f_j^{\rm BNS}$")
    fig.supxlabel(r"$\theta_{\max}$ [deg]", fontsize=9)
    fig.colorbar(image, ax=axes, label=r"$T$", extend="both", pad=.02, aspect=22,
                 ticks=[-8, -3, -1, -.3, 0, .3, 1, 3, 8], format="%g")
    return fig


def _fit_handles():
    return [Line2D([], [], color=COLORS[k], label=v) for k, v in FITS.items()]


def grid_figure(data, criterion="poisson"):
    """Count current discrepancies and unsupported cases on a fixed grid."""
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.85), sharey=True, layout="constrained")
    for ax, fj in zip(axes, FJ_BNS):
        ax.set_title(rf"$f_j^{{\rm BNS}}={fj:g}$")
        for fit, color in COLORS.items():
            group = data[(data.fj_bns == fj) & (data.fit == fit)]
            ok = group.groupby(KEYS).supported.cummin()
            counts = pd.DataFrame({"outside": ok & group[criterion], "unknown": ~ok})
            totals = counts.groupby(group.cap).sum()
            ax.plot(totals.index, totals.outside, color=color)
            ax.plot(totals.index, totals.unknown, color=color, ls="--")
        _cap_axis(ax, data.cap)
        ax.set_ylim(-.5, len(group[group.cap == group.cap.max()]) + .5)
    axes[0].set_ylabel("Populations")
    _legend(fig, [
        *_fit_handles(),
        Line2D([], [], color=".2", label=r"Outside $1\sigma$"),
        Line2D([], [], color=".2", ls="--", label="Insufficient samples"),
    ])
    return fig


def threshold_figure(table, caps):
    """Separate measured crossings from endpoint and support limits."""
    models = table[["model", "alpha_ce"]].drop_duplicates().reset_index(drop=True)
    symbols = {"crossing": "o", "already outside": "<", "within range": ">", "low ESS": "x"}
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.4 + .225 * len(models)),
                             sharey=True, layout="constrained")
    labels = [f"{row.model}  {row.alpha_ce:g}" for row in models.itertuples()]
    axes[0].set_yticks(range(len(models)), labels)
    axes[0].set_ylabel(r"Population and $\alpha_{\rm CE}$")
    table = table.merge(models.rename_axis("row").reset_index(), on=["model", "alpha_ce"])
    for ax, fj in zip(axes, FJ_BNS):
        for y in range(0, len(models), 2):
            ax.axhspan(y - .5, y + .5, color=".95", lw=0)
        group = table[table.fj_bns == fj]
        for (fit, status), points in group.groupby(["fit", "status"]):
            offset = -.17 if fit == "bns" else .17
            ax.scatter(points.marker_deg, points.row + offset, color=COLORS[fit],
                       marker=symbols[status], s=18, linewidths=1, clip_on=False, zorder=3)
        _cap_axis(ax, caps)
        ax.set(xlim=(max(caps) + .55, min(caps) - .55), ylim=(len(models) - .5, -.5),
               title=rf"$f_j^{{\rm BNS}}={fj:g}$")
        ax.tick_params(axis="y", length=0)
    _legend(fig, [
        *_fit_handles(),
        *(Line2D([], [], color=".2", marker=marker, ls="none", ms=5, label=label)
          for marker, label in zip(symbols.values(), [
              "First crossing", "Outside at start", "Within to end", "First low ESS"])),
    ])
    return fig
