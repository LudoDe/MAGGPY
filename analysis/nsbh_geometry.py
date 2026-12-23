"""Posterior integration for top-hat jet populations with separable beaming."""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import gammainc, gammaincc, gammaincinv, gammainccinv, logsumexp, ndtri
from scipy.stats import chi2, multivariate_t, qmc

from maggpy.nsbh.forward import (
    BOUNDS, EOS, _lognormal_beaming, geometric_efficiency_flat_midpoint,
)
from nsbh_gwtc6_plots import _interval


def beaming(geometry):
    """Map the fitted angle parameter to a mean visible fraction."""
    angle = np.linspace(1., 25., 4801)
    functions = {"midpoint": geometric_efficiency_flat_midpoint, "lognormal": _lognormal_beaming}
    fraction = functions[geometry](angle)
    return PchipInterpolator(angle, fraction), PchipInterpolator(fraction, angle)


def propose(reference, joint, power, seed):
    """Fresh importance points. Nessai locates the proposal, never the target density."""
    cols = [0, 1, 4, 5, 6] if joint else [0, 1, 4, 5]
    x, w = reference["theta"][:, cols], reference["weights"]
    mean = np.average(x, axis=0, weights=w)
    cov = np.cov(x.T, aweights=w)
    # Include brighter luminosity functions for small caps. The Student tails
    # cover the entire prior box. Mixture components have equal probability.
    centers = np.tile(mean, (3, 1))
    centers[:, 3] += [0., .17, .35]
    dim = len(cols)
    u = qmc.Sobol(dim + 4, scramble=True, seed=seed).random_base2(power)
    offsets = ndtri(u[:, :dim]) @ np.linalg.cholesky(cov).T
    offsets *= np.sqrt(6 / chi2.ppf(u[:, dim], 6))[:, None]
    draws = centers[(3 * u[:, dim + 1]).astype(int)] + offsets
    lo, hi = np.array(BOUNDS)[cols].T
    keep = ((draws >= lo) & (draws <= hi)).all(axis=1)
    draws = draws[keep]
    log_q = logsumexp([multivariate_t.logpdf(draws, m, cov, df=6) for m in centers], axis=0)
    theta = np.tile(np.mean(BOUNDS, axis=1), (len(draws), 1))
    theta[:, cols] = draws
    return theta, log_q - np.log(len(centers)), u[keep, -2:]


def fold_shapes(model, reference, joint, eos, power, seed):
    theta, log_q, u = propose(reference, joint, power, seed)
    channels = [0, EOS.index(eos) + 1] if joint else [0]
    raw = np.stack([model.unbeamed(t)[channels] for t in theta])
    counts = raw[:, :, :, 0].sum(axis=2)
    shapes = raw / counts[:, :, None, None]
    base = -log_q if joint else model.log_shape(shapes[:, 0]) - log_q
    return dict(theta=theta, u=u, counts=counts, shapes=shapes, base=base)


def poisson_draw(n, lower, upper, u):
    """Gamma(N+1, 1) restricted to the attainable range, with its probability mass."""
    a = n + 1
    right = lower > a
    mu, mass = np.zeros_like(u), np.zeros_like(u)
    for mask, cdf, inverse in [(right, gammaincc, gammainccinv), (~right, gammainc, gammaincinv)]:
        lo, hi = cdf(a, lower[mask]), cdf(a, upper[mask])
        mass[mask] = abs(hi - lo)
        mu[mask] = inverse(a, (1 - u[mask]) * lo + u[mask] * hi)
    return mu, mass


def integrate(model, bank, fj, cap, mapping):
    """Joint posterior in the original flat angular coordinates at a single cap."""
    beam, angle = mapping
    if not 1 < cap <= 25:
        raise ValueError("The cap must lie in (1, 25] degrees.")
    bmin, bmax = beam(1.), beam(cap)
    rates = bank["counts"].copy()
    rates[:, 0] *= fj
    capacity = rates.sum(axis=1)
    mu, mass = poisson_draw(model.n_triggers, capacity * bmin, capacity * bmax, bank["u"][:, 0])
    keep = mass > 1e-280
    mu, rates = mu[keep], rates[keep]
    theta = bank["theta"][keep].copy()
    logw = bank["base"][keep] + np.log(mass[keep])
    joint = rates.shape[1] == 2
    if joint:
        # Draw the weaker channel's angle uniformly over its feasible interval.
        # Solve for the other angle and retain the interval length and Jacobian.
        weak, strong = rates.min(axis=1), rates.max(axis=1)
        low = angle(np.clip((mu - strong * bmax) / weak, bmin, bmax))
        high = angle(np.clip((mu - strong * bmin) / weak, bmin, bmax))
        small = low + bank["u"][keep, 1] * (high - low)
        large = angle(np.clip((mu - weak * beam(small)) / strong, bmin, bmax))
        bns_stronger = rates[:, 0] >= rates[:, 1]
        theta[:, 2] = np.where(bns_stronger, large, small)
        theta[:, 3] = np.where(bns_stronger, small, large)
        logw += np.log(high - low) - np.log(strong * beam(large, 1))
        eta = rates[:, 1] * beam(theta[:, 3]) / mu
        shapes = bank["shapes"][keep]
        f = eta[:, None, None]
        logw += model.log_shape((1 - f) * shapes[:, 0] + f * shapes[:, 1])
    else:
        theta[:, 2] = angle(np.clip(mu / rates[:, 0], bmin, bmax))
        logw -= np.log(rates[:, 0] * beam(theta[:, 2], 1))
        eta = np.zeros_like(mu)
    if not np.isfinite(logsumexp(logw)):
        raise ValueError("No supported draws. Check the proposal and caps.")
    # Constant flat-prior factors cancel within each cap. Do not compare evidences.
    return dict(theta=theta, triggers=mu, eta=eta, weights=np.exp(logw - logsumexp(logw)))


def summarize(draws, joint):
    w = draws["weights"]
    values = {"mu": draws["triggers"], "theta_bns": draws["theta"][:, 2],
              "log10_L0": draws["theta"][:, 5]}
    if joint:
        values.update(theta_nsbh=draws["theta"][:, 3], eta=draws["eta"])
    row = {"ess": w.sum()**2 / (w @ w), "max_weight": w.max() / w.sum()}
    for key, x in values.items():
        row[key + "_lo"], row[key], row[key + "_hi"] = _interval(x, w)
    return row


def scan(model, population, roots, output, caps, geometries, eos="DD2", power=15,
         seed=71, save_caps=(25., 20., 15.)):
    """Fold each proposal once. Reuse its shapes and uniforms for every cap and geometry."""
    from maggpy.nsbh.forward import FJ_BNS
    from nsbh_gwtc6_plots import posterior

    output.mkdir(parents=True, exist_ok=True)
    maps = {g: beaming(g) for g in geometries}
    rows, reference_rows = [], []
    for fit, paths in roots.items():
        joint = fit == "joint"
        equation = eos if joint else "DD2"
        for fj in FJ_BNS:
            anchor = posterior(paths, population, ("midpoint", equation, fj))
            bank = fold_shapes(model, anchor, joint, equation, power, seed + int(10 * fj) + 100 * joint)
            for geometry, mapping in maps.items():
                ref = posterior(paths, population, (geometry, equation, fj))
                key = dict(geometry=geometry, fit=fit, fj=fj)
                prefix = output / f"{geometry}_{fit}_{fj:g}"
                reference_rows.append({**key, "source": ref["fit_source"], **summarize(ref, joint)})
                np.savez_compressed(f"{prefix}_nessai.npz", theta=ref["theta"], weights=ref["weights"],
                                    triggers=ref["triggers"], eta=ref["eta"])
                for cap in caps:
                    draws = integrate(model, bank, fj, cap, mapping)
                    rows.append({**key, "cap": cap, "b_max": mapping[0](cap).item(),
                                 **summarize(draws, joint)})
                    if cap in save_caps:
                        np.savez_compressed(f"{prefix}_{cap:g}.npz", **draws)
    pd.DataFrame(rows).to_csv(output / "scan.csv", index=False)
    pd.DataFrame(reference_rows).to_csv(output / "nessai.csv", index=False)


def width_check(data, reference):
    """Match marginal 16th-to-84th percentile widths at the original 25 degree cap."""
    keys = ["geometry", "fit", "fj"]
    paired = data[data.cap == 25].merge(reference, on=keys, suffixes=("", "_ref"), validate="1:1")
    rows = []
    for name in ("theta_bns", "theta_nsbh", "mu"):
        width = paired[name + "_hi"] - paired[name + "_lo"]
        original = paired[name + "_hi_ref"] - paired[name + "_lo_ref"]
        rows.append(paired[keys + ["source"]].assign(parameter=name, nessai=original, new=width,
                                                    change_pct=100 * (width / original - 1)))
    return pd.concat(rows, ignore_index=True).dropna(subset=["new"])
