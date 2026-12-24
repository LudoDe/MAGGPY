"""Importance sampling of the GBM likelihood in effective BNS beaming fraction."""

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal

from maggpy import Analysis, GBM, Jet, MRD
from nsbh_grid import ANGLE, EOS, FJ_BNS, PARAMETERS, curve_path
from nsbh_gwtc6_plots import posterior


def _proposal(x, w):
    center = w @ x
    dx = x - center
    cov = (dx.T * w) @ dx
    return multivariate_normal(center, 1.5 * cov + np.diag(np.maximum(cov.diagonal() * 0.02, 1e-8)))


def _sample(case, proposals, n, rng):
    # Draw once, then discard points outside the prior. Do not resample per component.
    x = np.concatenate([p.rvs(size=n, random_state=rng) for p in proposals])
    bounds = np.array(list(case.spectral.values()))
    spec = x[:, : len(bounds)]
    valid = ((bounds[:, 0] <= spec) & (spec <= bounds[:, 1])).all(axis=1)
    if "nsbh" in case.jets:
        valid &= (x[:, -2] >= ANGLE[0]) & (x[:, -2] <= ANGLE[1])
    lo, hi = case.jets["bns"].efficiency(1.0, ANGLE)
    x = x[valid & (x[:, -1] >= np.log(0.1 * lo)) & (x[:, -1] <= np.log(hi))]
    if not len(x):
        return x, np.empty(0), np.empty(0)
    log_q = logsumexp([np.atleast_1d(p.logpdf(x)) for p in proposals], axis=0)
    mu, log_like = [], []
    for i in range(0, len(x), 1024):
        rows = x[i : i + 1024]
        raw = np.stack([case._fold(dict(zip(case.spectral, row))) for row in rows])
        cells = raw[:, 0] * np.exp(rows[:, -1, None, None])
        if "nsbh" in case.jets:
            cells += raw[:, 1] * case.jets["nsbh"].efficiency(1.0, rows[:, -2])[:, None, None]
        mu.extend(cells[:, :, 0].sum(axis=1))
        log_like.extend(case.data.log_likelihood(cells))
    return x, np.array(mu), np.array(log_like) - log_q


def _angles(x, inverse, fj, joint):
    # b = fj * <1-cos(theta)>. A flat angle prior induces |d theta/d log b|.
    log_beam = x[:, -1] - np.log(fj)
    theta = inverse(log_beam)
    if joint:
        theta = np.maximum(theta, x[:, -2])
    return theta, np.log(inverse(log_beam, 1))


def _surface(bank, inverse, joint, fractions, caps, observed):
    x, mu, logw = bank
    rows = []
    for fj in fractions:
        theta, jac = _angles(x, inverse, fj, joint)
        weight = logw + jac
        # Prefix sums in log space keep tight caps independent of the largest
        # weights at 25 degrees. The prior normalization cancels at each cap.
        order = np.argsort(theta)
        order = order[np.isfinite(weight[order]) & (mu[order] > 0)]
        idx = np.searchsorted(theta[order], caps, side="right")
        lw, lm = weight[order], np.log(mu[order])

        def cumulative(values):
            return np.r_[-np.inf, np.logaddexp.accumulate(values)][idx]

        total = cumulative(lw)
        with np.errstate(invalid="ignore"):
            ess = np.exp(2 * total - cumulative(2 * lw))
            mean = np.exp(cumulative(lw + lm) - total)
            var = np.maximum(0.0, np.exp(cumulative(lw + 2 * lm) - total) - mean**2)
        tension = (observed - mean) / np.sqrt(observed + var)
        rows.extend(
            zip(np.full(len(caps), fj), caps, np.nan_to_num(ess), mean, np.sqrt(var), tension)
        )
    return pd.DataFrame(rows, columns=["fj_bns", "cap", "ess", "mu", "sigma_sim", "T"])


def importance_scan(datafiles, roots, model, geometry, eos, fractions, caps, *, n=8192, seed=42):
    """Use saved fits to propose fresh draws. Evaluate each draw at most once per stage."""
    fractions, caps = np.asarray(fractions), np.asarray(caps)
    if not np.all((0.1 <= fractions) & (fractions <= 1)):
        raise ValueError("Jet fractions must lie between 0.1 and 1.")
    if not np.all((ANGLE[0] < caps) & (caps <= ANGLE[1])):
        raise ValueError("Caps must lie within the fitted angle prior.")
    if any(v.ndim != 1 or len(v) == 0 or len(np.unique(v)) != len(v) for v in (fractions, caps)):
        raise ValueError("Supply nonempty grids of unique values.")
    if n < 2:
        raise ValueError("Use at least two draws per proposal.")
    rng = np.random.default_rng(seed)

    def jet(channel):
        return Jet(MRD.from_file(curve_path(datafiles, *model, channel)), geometry=geometry)

    bns = jet("BNS")
    case = Analysis(bns, jet(eos) if eos else None, data=GBM(datafiles))
    angles = np.linspace(*ANGLE, 8193)
    inverse = PchipInterpolator(np.log(bns.efficiency(1.0, angles)), angles, extrapolate=False)
    proposals = []
    for fj in FJ_BNS:
        fit = posterior(roots, model, (geometry, eos or EOS[0], fj))
        fields = list(case.spectral) + (["theta_nsbh"] if eos else [])
        x = fit["theta"][:, [PARAMETERS.index(k) for k in fields]]
        log_b = np.log(bns.efficiency(fj, fit["theta"][:, PARAMETERS.index("theta_bns")]))
        proposals.append(
            _proposal(np.column_stack([x, log_b]), fit["weights"] / fit["weights"].sum())
        )

    # Shift pilot proposals towards the faintest permitted beams. The luminosity
    # shift only initializes the proposal, never the physical luminosity prior.
    lum = list(case.spectral).index("log10_L_bns")
    anchors = [(0.1, c) for c in (22, 19, 16, 14, 12, 10)]
    if eos:
        anchors += [(fj, c) for fj in (0.25, 0.5, 1.0) for c in (14, 10)]
    for fj, cap in anchors:
        base = min(FJ_BNS, key=lambda f: abs(np.log(f / fj)))
        start = proposals[FJ_BNS.index(base)]
        shift = np.log(bns.efficiency(fj, cap)[0] / bns.efficiency(base, 25)[0])
        center = start.mean.copy()
        center[-1] += shift
        center[lum] -= shift / np.log(10.0)
        scale = np.ones(len(center))
        if eos:
            center[-2] *= cap / 25
            scale[-2] = cap / 25
        cov = start.cov * np.outer(scale, scale)
        cov[lum, lum] += 0.15**2
        trial = multivariate_normal(center, cov)
        x, _, logw = _sample(case, [trial], 2048, rng)
        theta, jac = _angles(x, inverse, fj, bool(eos))
        keep = (theta <= cap) & np.isfinite(logw + jac)
        if keep.sum() > 10:
            w = softmax((logw + jac)[keep] * 0.55)
            proposal = _proposal(x[keep], w)
            if not eos:
                # Cover angles between anchors even if the posterior hugs a cap.
                proposal.cov[-1, -1] += 0.09**2
                proposal = multivariate_normal(proposal.mean, proposal.cov)
            proposals.append(proposal)
    bank = _sample(case, proposals, n, rng)
    table = _surface(bank, inverse, bool(eos), fractions, caps, case.data.n_triggers)
    # A cap can cut deep into a tail. For poorly covered cells use the first
    # pass as a pilot and replace those estimates with independent draws.
    weak = table[table.ess < 50].sort_values("ess")
    if weak.empty:
        return table
    x, _, logw = bank
    local = []
    targets = weak.groupby(["fj_bns", weak.cap.round(0)], sort=False).head(1) if eos else weak
    for row in targets.head(32).itertuples():
        theta, jac = _angles(x, inverse, row.fj_bns, bool(eos))
        keep = (theta <= row.cap) & np.isfinite(logw + jac)
        if keep.sum() > 10:
            w = softmax(0.3 * (logw + jac)[keep])
            local.append(_proposal(x[keep], w))
    if local:
        fresh = _sample(case, local + [proposals[0]], 2048, rng)
        refined = _surface(fresh, inverse, bool(eos), fractions, caps, case.data.n_triggers)
        table.loc[weak.index] = refined.loc[weak.index]
    return table
