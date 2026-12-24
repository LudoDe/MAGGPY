"""Numerical and layout checks for the A&A figures."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

import nsbh_gwtc6_plots as plots
from cap_sampling import _angles, _surface, _sample
from maggpy import Analysis, Jet, MRD
from nsbh_grid import EOS, FJ_BNS, remaining_grid, run_grid


def test_importance_weights_and_count_variance():
    # log b = log fj + log(theta) in this toy beam. The Jacobian equals theta.
    def inverse(log_beam, derivative=0):
        return np.exp(log_beam)

    x = np.column_stack([[4.0, 13.0, 7.0], np.log([1.0, 2.0, 4.0])])
    mu = np.array([295.0, 310.0, 340.0])
    logw = np.log([0.5, 0.4, 0.1])
    table = _surface((x, mu, logw), inverse, True, [0.5, 1.0], [25, 10, 2], 333)
    for row in table.itertuples():
        theta = np.exp(x[:, 1]) / row.fj_bns
        keep = np.maximum(theta, x[:, 0]) <= row.cap
        if not keep.any():
            assert row.ess == 0 and np.isnan(row.T)
            continue
        w = theta[keep] * np.exp(logw[keep])
        mean = np.average(mu[keep], weights=w)
        var = np.average((mu[keep] - mean) ** 2, weights=w)
        assert row.mu == pytest.approx(mean)
        assert row.ess == pytest.approx(w.sum() ** 2 / (w @ w))
        assert row.sigma_sim == pytest.approx(np.sqrt(var), abs=2e-5)
        assert row.T == pytest.approx((333 - mean) / np.sqrt(333 + var))


@pytest.mark.parametrize("geometry", ["fixed", "midpoint", "lognormal"])
def test_beam_inverse(geometry):
    jet = Jet(MRD([0, 1], [1, 1]), geometry=geometry)
    grid = np.linspace(1.0, 25.0, 8193)
    inverse = PchipInterpolator(np.log(jet.efficiency(1.0, grid)), grid, extrapolate=False)
    angles = np.array([2.4, 9.3, 17.0, 24.1])
    x = np.log(jet.efficiency(0.35, angles))[:, None]
    theta, jac = _angles(x, inverse, 0.35, False)
    np.testing.assert_allclose(theta, angles)
    delta = 1e-4
    derivative = (
        np.log(jet.efficiency(0.35, angles + delta)) - np.log(jet.efficiency(0.35, angles - delta))
    ) / (2 * delta)
    np.testing.assert_allclose(np.exp(jac), 1 / derivative, rtol=1e-5)


def test_likelihood_uses_both_channels():
    pytest.importorskip("numba")
    from scipy.stats import multivariate_normal

    bns = Jet(MRD([0, 1], [20, 10]), fj=0.5)
    case = Analysis(bns, Jet(bns.mrd))
    point = [3.25, 0.36, 3.0, 51.5, -0.4, 12.0, np.log(bns.efficiency(0.5, 15.0)[0])]
    proposal = multivariate_normal(point, np.eye(7) * 0.001)
    x, mu, logw = _sample(case, [proposal], 8, np.random.default_rng(42))
    angles = np.linspace(1.0, 25.0, 8193)
    inverse = PchipInterpolator(np.log(bns.efficiency(1.0, angles)), angles)
    assert len(x) == 8
    for i, row in enumerate(x):
        params = dict(zip(case.spectral, row))
        params.update(theta_bns=inverse(row[-1] - np.log(0.5)).item(), theta_nsbh=row[-2])
        assert case.expected(**params)[:, 0].sum() == pytest.approx(mu[i])
        assert case.log_likelihood(**params) == pytest.approx(logw[i] + proposal.logpdf(row))


def test_remaining_joint_only(tmp_path, monkeypatch):
    models = pd.DataFrame(
        dict(
            model=["QCBSE", "F"],
            population=["qcbse", "fiducial"],
            alpha_ce=[5.0, 1.0],
            compatible=[True, False],
        )
    )
    import nsbh_grid as grid

    calls = []

    def record(item, **kw):
        calls.append((item[1], kw))
        return item[1]

    monkeypatch.setattr(grid, "_run_population", record)
    out = tmp_path / "runs" / "compatible" / "midpoint"
    run_grid(models[:1], None, out, "midpoint", stopping=0.1)
    remaining_grid(tmp_path, "midpoint", models, None)
    assert len(calls) == 2
    key, settings = calls[-1]
    assert key == ("fiducial", 1.0) and settings["joint_only"]
    assert settings["stopping"] == 0.1 and settings["seed"] == 1212


def test_paper_panels():
    table = pd.DataFrame(
        [
            dict(
                population="qcbse",
                model="QCBSE",
                alpha_ce=a,
                compatible=a == 5,
                fj_bns=f,
                eta=0.2,
                ratio=2.0,
                theta_bns=8.0,
                theta_bns_lo=6.0,
                theta_bns_hi=10.0,
            )
            for f in FJ_BNS
            for a in (3.0, 5.0)
        ]
    )
    joint = {e: table for e in EOS}
    rate = plots.eta_rates(joint)
    shift = plots.angle_shift(joint, table)
    assert len(rate.axes) == len(shift.axes) == 6
    for ax in rate.axes:
        assert ax.get_yscale() == "log" and not ax.collections
        assert sorted(line.get_alpha() for line in ax.lines) == [0.2, 1.0]
    for ax in shift.axes:
        assert all(c.get_alpha() == 0.3 for c in ax.collections)
        assert sum(line.get_marker() == "d" for line in ax.lines) == 1
    plt.close("all")
