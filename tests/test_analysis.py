"""Regression checks for the analysis notebooks."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import nsbh_grid as grid
from gwtc6_rates import RATES, RateRegion, population_rates

DATA = Path(__file__).parents[1] / "datafiles"


def test_rate_region():
    rng = np.random.default_rng(42)
    draws = pd.DataFrame(np.exp(rng.normal(size=(500, 2))), columns=RATES)
    draws["weight"] = 1.0
    region = RateRegion(draws, grid_size=100)
    assert region.grid_mass == pytest.approx(1, abs=1e-4)
    assert 0.9 <= region.enclosed_grid_mass < 0.905
    x, y = np.meshgrid(region.rate_bns, region.rate_nsbh, indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel()])[::79]
    np.testing.assert_array_equal(
        region.contains(points), region.density.ravel()[::79] >= region.level
    )


@pytest.mark.skipif(not DATA.exists(), reason="Full grid is only in the checkout")
def test_grid(monkeypatch, tmp_path):
    models = population_rates(DATA)
    assert len(models) == 64
    calls = []

    def sample(cases, seed, **kwargs):
        calls.append(seed)
        assert tuple(a.jets["bns"].fj for a in cases) == grid.FJ_BNS
        assert all(j.geometry == "lognormal" for a in cases for j in a.jets.values())
        assert all(cases[0].jets["bns"].mrd is a.jets["bns"].mrd for a in cases)
        return [SimpleNamespace(analysis=a, ess=ess) for a, ess in zip(cases, (200, 15, 110))]

    def refit(self, **kwargs):
        assert self.jets["bns"].fj == 0.5
        return SimpleNamespace(analysis=self, ess=130)

    def save(fit, root, pop, alpha, eos, separate):
        fj = fit.analysis.jets["bns"].fj
        assert separate == (fj == 0.5)
        path = grid.scenario_file(root, (pop, alpha), ("lognormal", eos, fj))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        saved.add(path)

    saved = set()
    monkeypatch.setattr(grid, "fit_grid", sample)
    monkeypatch.setattr(grid.Analysis, "fit", refit)
    monkeypatch.setattr(grid, "save_fit", save)
    out = tmp_path / "runs" / "test" / "lognormal"
    grid.run_grid(models, DATA, out, "lognormal")
    assert len(saved) == 576
    assert len(set(calls)) == 192
    grid.run_grid(models, DATA, out, "lognormal")
    assert len(calls) == 192
    with pytest.raises(ValueError, match="settings"):
        grid.run_grid(models, DATA, out, "lognormal", nlive=48)
    subset, roots, folder = grid.load_grid(tmp_path, "test", "lognormal", models)
    assert len(subset) == 64 and folder == out
    assert roots["joint"] == [out / "joint"]


def test_caps():
    pytest.importorskip("matplotlib")
    from nsbh_angle_caps import scan_fit, thresholds

    theta = np.zeros((3, 7))
    theta[:, 2:4] = [[12, 23], [21, 10], [14, 14]]
    fit = dict(theta=theta, weights=np.array([0.2, 0.3, 0.5]), triggers=np.array([350, 300, 330]))
    full, cut, empty = list(scan_fit(fit, True, [25, 20, 10]))
    assert full[1] == pytest.approx(1)
    assert cut[1:] == pytest.approx((0.5, 1, 330, 330, 330))
    assert empty[1:3] == (0, 0) and np.isnan(empty[4])
    assert next(scan_fit(fit, False, [20]))[1] == pytest.approx(0.7)
    table = pd.DataFrame(
        dict(
            population="qcbse",
            model="QCBSE",
            alpha_ce=5.0,
            compatible=True,
            fj_bns=0.1,
            fit="joint",
            cap=[25, 24, 23],
            mu=[333, 330, 300],
            ess=[80, 20, 40],
            retained_mass=[1, 0.5, 0.3],
            supported=[True, False, True],
            poisson=[False, False, True],
        )
    )
    result = thresholds(table).iloc[0]
    assert result.status == "low ESS" and result.marker_deg == 24
    assert np.isnan(result.first_outside_deg)
    table["supported"] = True
    result = thresholds(table).iloc[0]
    assert result.status == "crossing" and result.previous_inside_deg == 24
    assert result.first_outside_deg == 23
