"""Reweight top-hat posteriors under nested upper angle limits."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from nsbh_grid import ANGLE, EOS, FJ_BNS, PARAMETERS
from nsbh_gwtc6_plots import _interval, _legend, posterior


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
    ax.set(xlim=(max(caps) + .25, min(caps) - .25), xlabel=r"$\theta_{\max}$ (deg)")
    ax.set_xticks(np.arange(max(caps), min(caps) - .01, -2))


def example_figure(data, example, observed, min_ess, show_68=False):
    """Expected count and effective number of samples for one population."""
    pop, alpha = example
    selected = data[(data.population == pop) & (data.alpha_ce == alpha)]
    if selected.empty:
        raise ValueError(f"No posterior for {example}")
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.25), sharex=True, sharey="row",
                             height_ratios=(2.2, 1), layout="constrained")
    for j, (fit, name) in enumerate(FITS.items()):
        ax, support = axes[:, j]
        ax.set_title(rf"{selected.model.iloc[0]}, $\alpha_{{\rm CE}}={alpha:g}$, {name}")
        ax.axhline(observed, color="k", lw=1)
        for sign in (-1, 1):
            ax.axhline(observed + sign * np.sqrt(observed), ls="--", color=".35", lw=1)
        support.axhline(min_ess, ls=":", lw=1.2, color="k")
        for fj, color in zip(FJ_BNS, JET_COLORS):
            line = selected[(selected.fit == fit) & (selected.fj_bns == fj)]
            valid = line[line.supported.cummin()]
            ax.plot(valid.cap, valid.mu, color=color, lw=1.3)
            if show_68:
                ax.fill_between(valid.cap, valid.mu16, valid.mu84, color=color, alpha=.12)
            support.plot(line.cap, line.ess, color=color, lw=1.15)
        support.set_yscale("log")
        _cap_axis(support, data.cap)
    axes[0, 0].set_ylabel(r"Expected bursts $\mu$")
    axes[1, 0].set_ylabel("Effective samples")
    _legend(fig, [
        *(Line2D([], [], color=c, label=rf"$f_j^{{\rm BNS}}={fj:g}$")
          for fj, c in zip(FJ_BNS, JET_COLORS)),
        Line2D([], [], color="k", label=rf"$N={observed}$"),
        Line2D([], [], ls="--", color=".35", label=r"$N\pm\sqrt{N}$"),
        Line2D([], [], ls=":", color="k", label=f"ESS = {min_ess:g}"),
    ])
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
