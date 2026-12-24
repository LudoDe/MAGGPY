from pathlib import Path
from types import SimpleNamespace

import numpy as np

from maggpy.nsbh.montecarlo import (
    create_log_probability_combined,
    generate_combined_population_tophat,
)
from maggpy.top_hat.init import PopulationData


def _population(rate):
    redshifts = np.array([0.1, 0.2, 0.3])
    return PopulationData(
        mrd_path=Path("fixture.csv"),
        z_arr=redshifts,
        distances=np.full(3, 5e26),
        z_grid=redshifts,
        mrd_density=np.ones(3),
        P_z_density=np.ones(3),
        total_merger_rate=rate,
        local_rate=1.0,
        k_interpolator=SimpleNamespace(ev=lambda e, z: np.full_like(e, 500.0)),
    )


def test_combined_likelihood_uses_current_population_and_catalogue():
    bns, nsbh = _population(5_000.0), _population(800.0)
    observations = {
        "trigger_years": 15.0,
        "triggered_events": 300,
        "pflux": np.geomspace(4.1, 150.0, 25),
        "epeak": np.geomspace(100.0, 350.0, 25),
    }
    logp = create_log_probability_combined(
        lambda theta: 0.0,
        bns,
        nsbh,
        None,
        lambda angle: 0.02,
        observations=observations,
        rng=np.random.default_rng(42),
    )
    result = logp([2.8, 2.25, 2.5, 0.25, 10.0, 9.0, 0.5])
    assert len(result) == 5
    assert np.all(np.isfinite(result))


def test_seeded_combined_population_preserves_input():
    bns, nsbh = _population(5_000.0), _population(800.0)
    params = [2.8, 2.25, 2.5, 0.25, 10.0, 9.0, 0.5]
    first = generate_combined_population_tophat(params, bns, nsbh, None, lambda angle: 0.02, seed=3)
    second = generate_combined_population_tophat(
        params, bns, nsbh, None, lambda angle: 0.02, seed=3
    )
    assert first["n_detected"] == first["n_bns_det"] + first["n_nsbh_det"]
    np.testing.assert_array_equal(first["origin"], second["origin"])
    np.testing.assert_array_equal(first["pflux"], second["pflux"])
    assert not hasattr(bns, "rng")
