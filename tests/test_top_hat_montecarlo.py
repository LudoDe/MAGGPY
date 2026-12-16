"""Core top-hat Monte Carlo helpers, checked in isolation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import emcee

from maggpy.top_hat.montecarlo import (
    apply_detection_cuts,
    create_move_strategy,
    montecarlo,
    check_and_resume_mcmc,
)


def test_apply_detection_cuts_uses_strict_thresholds():
    """
    While this doesn't really matter it checks for strict equality too
    """
    p_flux = np.array([1.0, 4.0, 10.0, 10.0, 10.0, 10.0])
    e_peak = np.array([100.0, 100.0, 50.0, 60.0, 10_000.0, 1e5])

    trigger, analysis = apply_detection_cuts(p_flux, e_peak)

    np.testing.assert_array_equal(trigger, [False, False, True, True, True, True])
    np.testing.assert_array_equal(analysis, [False, False, False, True, False, False])
    assert np.all(~analysis | trigger)


def test_move_strategy_is_a_weighted_pair():
    moves = create_move_strategy()

    assert len(moves) == 2
    assert sum(weight for _, weight in moves) == pytest.approx(1.0)


def fake_population():
    """Minimal stand-in for PopulationData"""
    return SimpleNamespace(
        z_arr=np.array([0.01, 0.05, 0.2, 0.5]),
        distances=np.array([1e26, 2e26, 1e27, 2e27]),
        k_interpolator=SimpleNamespace(ev=lambda log_e_peak, redshift: np.ones_like(log_e_peak)),
    )


def test_montecarlo_shapes_and_positivity():
    thetas = [2.0, 0.5, 2.5, 0.3, 0.0, 0.0, 0.1]

    result = montecarlo(thetas, 500, fake_population(), rng=np.random.default_rng(11))

    assert set(result) == {"p_flux", "E_p_obs", "z_arr", "L_p_obs"}
    assert all(values.shape == (500,) for values in result.values())
    assert np.all(result["p_flux"] > 0)
    assert np.all(result["E_p_obs"] > 0)
    assert np.all(result["L_p_obs"] > 0)
    assert result["z_arr"].min() >= 0.01
    assert result["z_arr"].max() <= 0.5


def test_montecarlo_is_reproducible():
    thetas = [2.0, 0.5, 2.5, 0.3, 0.0, 0.0, 0.1]

    first = montecarlo(thetas, 100, fake_population(), rng=np.random.default_rng(5))
    second = montecarlo(thetas, 100, fake_population(), rng=np.random.default_rng(5))

    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def test_montecarlo_flux_and_redshift_scaling():
    pop = SimpleNamespace(
        z_arr=np.array([1.0]),
        distances=np.array([1e27]),
        k_interpolator=SimpleNamespace(ev=lambda log_ep, z: np.full_like(log_ep, 2.0)),
    )
    # sigma_E_10 = 0 means that E_p_rest is exactly 10^2 = 100
    thetas = [2.0, 0.5, 2.0, 0.0]

    res = montecarlo(thetas, 10, pop, rng=np.random.default_rng(0))

    np.testing.assert_allclose(res["E_p_obs"], 100.0 / (1.0 + 1.0))
    expected_flux = res["L_p_obs"] / (4 * np.pi * (1e27**2) * 2.0) * 6.242e8
    np.testing.assert_allclose(res["p_flux"], expected_flux)


def test_check_and_resume_mcmc_lifecycle(tmp_path):
    backend_fn = tmp_path / "chain.h5"
    n_walkers, n_params = 6, 2
    init_called = 0

    def init_walkers(n):
        nonlocal init_called
        init_called += 1
        return np.random.default_rng(0).normal(size=(n, n_params))

    # Fresh run
    pos, remaining, backend = check_and_resume_mcmc(backend_fn, 5, init_walkers, n_walkers)
    assert remaining == 5
    assert init_called == 1

    # Simulate 3 completed steps
    sampler = emcee.EnsembleSampler(
        n_walkers, n_params, lambda x: -0.5 * np.sum(x**2), backend=backend
    )
    sampler.run_mcmc(pos, 3, progress=False)

    # Resume run
    _, remaining, _ = check_and_resume_mcmc(backend_fn, 5, init_walkers, n_walkers)
    assert remaining == 2
    assert init_called == 1  # not called again

    # Already complete
    _, remaining, _ = check_and_resume_mcmc(backend_fn, 3, init_walkers, n_walkers)
    assert remaining == 0
