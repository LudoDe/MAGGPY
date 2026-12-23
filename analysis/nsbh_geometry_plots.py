"""Count and angle plots from saved geometry scans."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from maggpy.nsbh.forward import FJ_BNS
from nsbh_angle_caps import FITS, JET_COLORS, _cap_axis
from nsbh_plots import _legend


def count_plot(data, title, observed, fractions=FJ_BNS, show_68=True, min_ess=100):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), layout="constrained",
                             sharex=True, sharey="row", height_ratios=(3, 1))
    handles = []
    for j, (fit, name) in enumerate(FITS.items()):
        ax, support = axes[:, j]
        ax.set_title(f"{title}, {name}")
        ax.axhline(observed, color="k", lw=1.1)
        for sign in (-1, 1):
            ax.axhline(observed + sign * np.sqrt(observed), ls="--", color=".35", lw=1)
        for fj, color in zip(FJ_BNS, JET_COLORS):
            if fj not in fractions:
                continue
            d = data[(data.fit == fit) & (data.fj == fj)].sort_values("cap")
            valid = d.ess >= min_ess
            ax.plot(d.cap, d.mu.where(valid), color=color, lw=1.4)
            if show_68:
                ax.fill_between(d.cap, d.mu_lo, d.mu_hi, where=valid, color=color, alpha=.14)
            support.plot(d.cap, d.ess, color=color, lw=1.25)
            if j == 0:
                handles.append(Line2D([], [], color=color, label=rf"$f_j^{{\rm BNS}}={fj:g}$"))
        support.set_yscale("log")
        support.axhline(min_ess, ls=":", lw=1, color=".3")
        _cap_axis(support, data.cap)
    axes[0, 0].set_ylabel(r"Expected bursts $\mu$")
    axes[1, 0].set_ylabel("Effective samples")
    handles += [Line2D([], [], color="k", label=rf"$N={observed}$"),
                Line2D([], [], ls="--", color=".35", label=r"$N\pm\sqrt{N}$"),
                Line2D([], [], ls=":", color=".3", label=f"ESS = {min_ess:g}")]
    if show_68:
        handles.append(Patch(facecolor=".75", label=r"$68\%$ posterior for $\mu$"))
    _legend(fig, handles)
    return fig


def angle_plot(folder, geometry, cap, title):
    """Compare weighted marginal densities at the original and restricted caps."""
    fig, axes = plt.subplots(3, 3, figsize=(7.1, 5.3), sharex=True, layout="constrained")
    rows = [("bns", 2, r"BNS only, $\theta_{\rm BNS}$"),
            ("joint", 2, r"Joint, $\theta_{\rm BNS}$"),
            ("joint", 3, r"Joint, $\theta_{\rm NSBH}$")]
    curves = [("nessai", ".2", "--", r"Nessai, $25^\circ$"),
              ("25", "#21569a", "-", r"Separated, $25^\circ$")]
    if cap != 25:
        curves.append((f"{cap:g}", "#bf4a1f", "-", rf"Separated, {cap:g}$^\circ$"))
    for j, fj in enumerate(FJ_BNS):
        axes[0, j].set_title(rf"$f_j^{{\rm BNS}}={fj:g}$")
        for ax, (fit, col, label) in zip(axes[:, j], rows):
            for suffix, color, ls, _ in curves:
                with np.load(folder / f"{geometry}_{fit}_{fj:g}_{suffix}.npz") as f:
                    upper = 25. if suffix == "nessai" else float(suffix)
                    bins = np.linspace(1., upper, round((upper - 1) * 2) + 1)
                    density, edges = np.histogram(f["theta"][:, col], bins, weights=f["weights"],
                                                  density=True)
                ax.stairs(density, edges, color=color, ls=ls, lw=1.1)
            ax.set(xlim=(1, 25.5), ylim=(0, None), xticks=[5, 10, 15, 20, 25])
            if j == 0:
                ax.set_ylabel(label)
        axes[-1, j].set_xlabel("Angle parameter (deg)")
    fig.supylabel("Posterior density per degree", fontsize=9)
    fig.legend(handles=[Line2D([], [], color=c, ls=ls, label=name) for _, c, ls, name in curves],
               loc="outside upper center", ncols=len(curves), frameon=True, title=title)
    return fig
