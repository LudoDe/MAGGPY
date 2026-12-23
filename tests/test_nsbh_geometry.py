"""Check the change of variables against direct integration in flat angles."""

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import poisson, qmc


class ToyCatalogue:
    n_triggers = 32

    def log_shape(self, cells):
        # The second cell measures the NSBH share of this two-component mixture.
        return -10 * (cells[:, 0, 1] - .4) ** 2


@pytest.mark.parametrize("geometry", ["midpoint", "lognormal"])
@pytest.mark.parametrize("rates", [(570.,), (800., 510.), (400., 800.)])
def test_flat_angle_measure(monkeypatch, geometry, rates):
    for package in ("numba", "nessai", "corner"):
        pytest.importorskip(package)
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "analysis"))
    from nsbh_geometry import beaming, integrate

    model = ToyCatalogue()
    mapping = beaming(geometry)
    cap = 17.
    u = qmc.Sobol(2, seed=172).random_base2(15)
    n = len(u)
    components = np.array([[[1., 0.]], [[1., 1.]]])[:len(rates)]
    bank = dict(theta=np.zeros((n, 7)), u=u, counts=np.tile(rates, (n, 1)),
                shapes=np.broadcast_to(components, (n, *components.shape)),
                base=np.zeros(n) if len(rates) == 2 else np.full(n, -1.6))
    result = integrate(model, bank, 1., cap, mapping)

    grid = np.linspace(1., cap, 801)
    a = (grid[1:] + grid[:-1]) / 2
    if len(rates) == 2:
        a, b = np.meshgrid(a, a)
        nsbh = rates[1] * mapping[0](b)
    else:
        nsbh = 0.
    mu = rates[0] * mapping[0](a) + nsbh
    weights = poisson.pmf(model.n_triggers, mu) * np.exp(-10 * (nsbh / mu - .4)**2)
    for expected, draws in [(a, result["theta"][:, 2]), (mu, result["triggers"]),
                            (nsbh / mu, result["eta"])]:
        assert np.allclose(np.average(expected, weights=weights),
                           result["weights"] @ draws, atol=.01)
