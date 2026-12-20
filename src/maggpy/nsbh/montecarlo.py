"""
src/nsbh/montecarlo.py
======================
Combined BNS + NSBH Monte Carlo likelihood for the top-hat model
with lognormal θ_c geometric efficiency.

The observed sGRB catalogue is modelled as:

    detected sGRBs  =  (BNS-origin)  +  (NSBH-origin)

Both components share the same intrinsic GRB physics parameters:
    [A_index, L_L0, L_mu_E, sigma_E]

Population-specific parameters:
    theta_c_med_bns     Median θ_c for BNS (degrees, MCMC)
    theta_c_med_nsbh    Median θ_c for NSBH (degrees, MCMC)
    fj_bns              BNS jet-launching fraction (MCMC)
    fj_nsbh             NSBH jet-launching fraction (FIXED = 1)

Parameter vector (7-dim):
    [A_index, L_L0, L_mu_E, sigma_E, theta_c_med_bns, theta_c_med_nsbh, fj_bns]
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..top_hat.montecarlo import apply_detection_cuts, montecarlo
from ..utils import compute_luminosity_distance, poiss_log, score_func_cvm


# ── Constants ───────────────────────────────────────────────────────────────
GBM_EFF = 0.6  # GBM sky fraction
FJ_NSBH_FIXED = 1  # Fixed NSBH jet-launching fraction (prefactor)
N_MC_EVENTS = 10_000  # MC draw size per population


def _sampling_view(population, distances, k_interpolator):
    return SimpleNamespace(
        z_arr=population.z_arr,
        distances=distances if distances is not None else population.distances,
        k_interpolator=k_interpolator if k_interpolator is not None else population.k_interpolator,
    )


def _legacy_observations(population):
    return {
        "trigger_years": population.triggered_years,
        "c_det": population.yearly_rate,
        "pflux": population.pflux_data,
        "epeak": population.epeak_data,
    }


def _distances(population):
    stored = getattr(population, "distances", None)
    if stored is None:
        stored = compute_luminosity_distance(population.z_arr)
    return stored


# ══════════════════════════════════════════════════════════════════════════════
# Combined log-likelihood (top-hat, lognormal θ_c)
# ══════════════════════════════════════════════════════════════════════════════
def log_likelihood_combined_tophat_ln(
    thetas,
    bns_params,
    nsbh_data,
    bns_distances,
    nsbh_distances,
    k_interpolator,
    geom_eff_interp,
    n_events: int = N_MC_EVENTS,
    *,
    observations=None,
    rng=None,
):
    """
    Joint BNS + NSBH log-likelihood for the top-hat model (lognormal θ_c).

    Parameter vector (7-dim)
    ------------------------
    thetas = [A_index, L_L0, L_mu_E, sigma_E,
              theta_c_med_bns, theta_c_med_nsbh, fj_bns]

    Pass the catalogue returned by ``initialize_combined_simulation`` as
    ``observations`` when using ``PopulationData``.

    Returns
    -------
    tuple : (logL_total, logL_pflux, logL_epeak, logL_poisson, physics_eff)
    """
    A_index, L_L0, L_mu_E, sigma_E, theta_c_med_bns, theta_c_med_nsbh, fj_bns = thetas

    grb_thetas = [A_index, L_L0, L_mu_E, sigma_E]
    if observations is None:
        observations = _legacy_observations(bns_params)
    if rng is None:
        rng = getattr(bns_params, "rng", None)
    if rng is None:
        rng = np.random.default_rng()
    triggered_years = observations["trigger_years"]

    # ── Geometric efficiencies ──────────────────────────────────────────────
    geom_eff_bns = geom_eff_interp(theta_c_med_bns)
    geom_eff_nsbh = geom_eff_interp(theta_c_med_nsbh)

    epsilon_bns = geom_eff_bns * fj_bns
    epsilon_nsbh = geom_eff_nsbh * FJ_NSBH_FIXED

    # ── Expected intrinsic rates (events/year × GBM efficiency) ─────────────
    bns_rate = getattr(bns_params, "total_merger_rate", len(bns_params.z_arr))
    nsbh_rate = getattr(nsbh_data, "total_merger_rate", len(nsbh_data.z_arr))
    intrinsic_bns = epsilon_bns * bns_rate * GBM_EFF
    intrinsic_nsbh = epsilon_nsbh * nsbh_rate * GBM_EFF

    n_years = triggered_years

    # ── BNS Monte Carlo ────────────────────────────────────────────────────
    bns_results = montecarlo(
        grb_thetas,
        n_events,
        _sampling_view(bns_params, bns_distances, k_interpolator),
        rng=rng,
    )
    bns_trig, bns_analysis = apply_detection_cuts(
        bns_results["p_flux"],
        bns_results["E_p_obs"],
    )

    # ── NSBH Monte Carlo ───────────────────────────────────────────────────
    nsbh_results = montecarlo(
        grb_thetas,
        n_events,
        _sampling_view(nsbh_data, nsbh_distances, k_interpolator),
        rng=rng,
    )
    nsbh_trig, nsbh_analysis = apply_detection_cuts(
        nsbh_results["p_flux"],
        nsbh_results["E_p_obs"],
    )

    # ── Physics efficiencies (triggered / drawn) ───────────────────────────
    n_bns_trig = np.sum(bns_trig)
    n_nsbh_trig = np.sum(nsbh_trig)

    phys_eff_bns = n_bns_trig / n_events
    phys_eff_nsbh = n_nsbh_trig / n_events

    # ── Merge analysis-passing detections ──────────────────────────────────
    pflux_det = np.concatenate(
        [
            bns_results["p_flux"][bns_analysis],
            nsbh_results["p_flux"][nsbh_analysis],
        ]
    )
    epeak_det = np.concatenate(
        [
            bns_results["E_p_obs"][bns_analysis],
            nsbh_results["E_p_obs"][nsbh_analysis],
        ]
    )

    if len(pflux_det) <= 3:
        return -np.inf, -np.inf, -np.inf, -np.inf, 0.0

    # ── Shape likelihood (CvM on merged sample vs catalogue) ───────────────
    logL_pflux = score_func_cvm(pflux_det, observations["pflux"], rng)
    logL_epeak = score_func_cvm(epeak_det, observations["epeak"], rng)

    # ── Poisson rate likelihood ─────────────────────────────────────────────
    predicted_bns = intrinsic_bns * n_years * phys_eff_bns
    predicted_nsbh = intrinsic_nsbh * n_years * phys_eff_nsbh
    predicted_total = predicted_bns + predicted_nsbh

    observed_total = observations.get("triggered_events")
    if observed_total is None:
        observed_total = observations["c_det"] * triggered_years

    if not np.isfinite(predicted_total) or predicted_total <= 0:
        return -np.inf, -np.inf, -np.inf, -np.inf, 0.0

    logL_poisson = poiss_log(k=observed_total, mu=predicted_total)

    phys_eff_combined = (phys_eff_bns + phys_eff_nsbh) / 2

    return (
        logL_pflux + logL_epeak + logL_poisson,
        logL_pflux,
        logL_epeak,
        logL_poisson,
        phys_eff_combined,
    )


# ══════════════════════════════════════════════════════════════════════════════
# emcee wrapper
# ══════════════════════════════════════════════════════════════════════════════
def create_log_probability_combined(
    log_prior_func,
    bns_params,
    nsbh_data,
    k_interpolator,
    geom_eff_interp,
    n_events: int = N_MC_EVENTS,
    *,
    observations=None,
    rng=None,
):
    """
    Return a callable ``log_probability(thetas)`` for emcee.

    The returned function signature matches emcee's requirements:
        log_probability(thetas) → (log_prob, *blobs)
    """
    bns_distances = _distances(bns_params)
    nsbh_distances = _distances(nsbh_data)

    if observations is None:
        observations = _legacy_observations(bns_params)
    if rng is None:
        rng = getattr(bns_params, "rng", None)
    if rng is None:
        rng = np.random.default_rng()

    def log_probability(thetas):
        lp = log_prior_func(thetas)
        if not np.isfinite(lp):
            return -np.inf, 0.0, 0.0, 0.0, 0.0

        ll = log_likelihood_combined_tophat_ln(
            thetas,
            bns_params,
            nsbh_data,
            bns_distances,
            nsbh_distances,
            k_interpolator,
            geom_eff_interp,
            n_events=n_events,
            observations=observations,
            rng=rng,
        )
        if not np.isfinite(ll[0]):
            return -np.inf, 0.0, 0.0, 0.0, 0.0

        return lp + ll[0], ll[1], ll[2], ll[3], ll[4]

    return log_probability


# ══════════════════════════════════════════════════════════════════════════════
# PPC population generator
# ══════════════════════════════════════════════════════════════════════════════
def generate_combined_population_tophat(
    thetas,
    bns_params,
    nsbh_data,
    k_interpolator,
    geom_eff_interp,
    n_events: int = N_MC_EVENTS,
    seed: int | None = None,
) -> dict | None:
    """
    Generate a combined BNS + NSBH synthetic GRB population for PPCs.

    Parameter vector (7-dim):
        [A_index, L_L0, L_mu_E, sigma_E,
         theta_c_med_bns, theta_c_med_nsbh, fj_bns]

    Returns a dict with observable arrays plus ``origin`` (0=BNS, 1=NSBH).
    """
    A_index, L_L0, L_mu_E, sigma_E, _, _, _ = thetas
    grb_thetas = [A_index, L_L0, L_mu_E, sigma_E]

    rng = getattr(bns_params, "rng", None) if seed is None else np.random.default_rng(seed)
    if rng is None:
        rng = np.random.default_rng()

    bns_distances = _distances(bns_params)
    nsbh_distances = _distances(nsbh_data)

    # ── BNS ─────────────────────────────────────────────────────────────────
    bns_results = montecarlo(
        grb_thetas,
        n_events,
        _sampling_view(bns_params, bns_distances, k_interpolator),
        rng=rng,
    )
    _, bns_analysis = apply_detection_cuts(
        bns_results["p_flux"],
        bns_results["E_p_obs"],
    )

    # ── NSBH ────────────────────────────────────────────────────────────────
    nsbh_results = montecarlo(
        grb_thetas,
        n_events,
        _sampling_view(nsbh_data, nsbh_distances, k_interpolator),
        rng=rng,
    )
    _, nsbh_analysis = apply_detection_cuts(
        nsbh_results["p_flux"],
        nsbh_results["E_p_obs"],
    )

    n_bns = int(np.sum(bns_analysis))
    n_nsbh = int(np.sum(nsbh_analysis))

    if n_bns + n_nsbh == 0:
        return None

    pflux = np.concatenate(
        [
            bns_results["p_flux"][bns_analysis],
            nsbh_results["p_flux"][nsbh_analysis],
        ]
    )
    epeak = np.concatenate(
        [
            bns_results["E_p_obs"][bns_analysis],
            nsbh_results["E_p_obs"][nsbh_analysis],
        ]
    )
    z_det = np.concatenate(
        [
            bns_results["z_arr"][bns_analysis],
            nsbh_results["z_arr"][nsbh_analysis],
        ]
    )
    origin = np.concatenate(
        [
            np.zeros(n_bns, dtype=int),
            np.ones(n_nsbh, dtype=int),
        ]
    )

    return {
        "pflux": pflux,
        "epeak": epeak,
        "z_det": z_det,
        "origin": origin,
        "n_detected": n_bns + n_nsbh,
        "n_bns_det": n_bns,
        "n_nsbh_det": n_nsbh,
    }
