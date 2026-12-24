"""Public population workflow and checks against independent calculations."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import betaln
from scipy.stats import poisson

from maggpy import Analysis, Detector, GBM, Jet, MRD, Predict, fit_grid
from maggpy.forward import _kernel, fluxes
from maggpy.utils import DEFAULT_COSMOLOGY

SPECTRUM = dict(mu_E=3.25, sigma_E=0.36, A=3.0, log10_L_bns=51.5)


def test_madau():
    direct = MRD.madau(80)
    delayed = MRD.madau(80, delay_min_gyr=1.0)
    assert direct(0) == pytest.approx(delayed(0))
    assert direct(0) == pytest.approx(80)
    assert direct(1) == pytest.approx(
        80 * 2**2.7 * (1 + (1 / 2.9) ** 5.6) / (1 + (2 / 2.9) ** 5.6), rel=2e-5
    )
    assert delayed(1) < direct(1)
    assert delayed(15) == 0 < direct(15)
    with pytest.raises(ValueError):
        MRD.madau(80, delay_min_gyr=20.0)


@pytest.mark.parametrize("header,sep", [("z,rate", ","), ("", " "), ("z rate", " ")])
def test_numerical(tmp_path, header, sep):
    path = tmp_path / "curve"
    np.savetxt(path, [[0, 5], [1, 15]], delimiter=sep, header=header, comments="")
    np.testing.assert_allclose(MRD.from_file(path)([0, 0.5, 1, 1.1]), [5, 10, 15, 0])
    with pytest.raises(ValueError):
        MRD([0, 0], [1, 2])


def test_priors():
    m = MRD.madau(100)
    a = Analysis(Jet(m, angle=10, fj=(0.3, 0.5)), Jet(m, angle=(2, 7)), **SPECTRUM)
    assert a.priors == dict(fj_bns=(0.3, 0.5), theta_nsbh=(2, 7), log10_kappa=(-2, 0))
    with pytest.raises(ValueError):
        a.resolve(dict(fj_bns=0.6, theta_nsbh=4, log10_kappa=-1))
    with pytest.raises(ValueError):
        Jet(m, fj=(0.2, 1.1))
    with pytest.raises(ValueError):
        Jet(m, angle=-1)


def test_poisson_cells_with_missing_peaks():
    # If all peaks are in-band the recovery integral reduces to a beta function.
    data = GBM()
    assert data.n_triggers == 333
    assert data.observed_spectral.sum() == 268
    cells = np.ones((1, 7, 8))
    cells[:, :, 0] = 7
    expected = (
        poisson.logpmf(data.observed_spectral, 1).sum()
        + poisson.logpmf(data.observed_missing, 7).sum()
        + 7 * 7
        + betaln(1 + data.observed_spectral.sum(axis=1), 1 + data.observed_missing).sum()
    )
    assert data.log_likelihood(cells)[0] == pytest.approx(expected)
    assert data.log_likelihood(cells * 0)[0] == -np.inf


def test_peak_quadrature():
    _, _, rest, weights, *_ = _kernel(0, 15, 1)
    for mean in (2.0, 3.0, 4.2):
        mass = np.exp(-0.5 * ((rest - mean) / 0.15) ** 2) @ weights / (np.sqrt(2 * np.pi) * 0.15)
        np.testing.assert_allclose(mass, 1, atol=1.1e-5)


def test_joint_counts_and_analytic_scaling():
    pytest.importorskip("numba")
    m = MRD.madau(100)
    bns = Jet(m, geometry="fixed", angle=10, fj=0.5)
    nsbh = Jet(m, geometry="fixed", angle=10, fj=1.0)
    a = Analysis(bns, **SPECTRUM)
    joint = Analysis(bns, nsbh, **SPECTRUM, log10_kappa=0.0)
    np.testing.assert_allclose(joint.expected(), 3 * a.expected())
    assert np.isfinite(a.log_likelihood())
    assert np.all(a.expected()[:, 0] >= a.expected()[:, 1:].sum(axis=1))


def test_prediction():
    m = MRD([0, 0.1, 0.2], [100, 100, 100])
    a = Analysis(Jet(m, angle=30), Jet(m, angle=30), log10_kappa=-1, **SPECTRUM)
    sky = Predict(a)
    detectors = [
        Detector("a", threshold=0, coverage=1),
        Detector("b", threshold=1e-7, coverage=1, unit="erg/cm2/s"),
    ]
    cat = sky.catalogue(detectors, seed=10, flux="both")
    one = cat[cat.detector == "a"].set_index("event")
    two = cat[cat.detector == "b"].set_index("event")
    assert set(one.channel) == {"bns", "nsbh"}
    assert len(two) > 0
    pd.testing.assert_frame_equal(
        one[one.pflux_erg > 1e-7].drop(columns="detector"), two.drop(columns="detector")
    )
    kev = 6.242e8 * one.pflux_erg / one.pflux_ph
    assert kev.between(50, 300).all()
    energy = sky.catalogue(detectors, seed=10, flux="erg/cm2/s", epeak=False)
    pd.testing.assert_frame_equal(cat.drop(columns=["pflux_ph", "epeak_keV"]), energy)
    assert sky.catalogue([Detector("off", coverage=0)], seed=10).empty


def test_bolometric_flux():
    z = np.array([1.0])
    _, erg = fluxes(z, np.array([300.0]), 1e51, (0.5, 5000))
    d = DEFAULT_COSMOLOGY.luminosity_distance(z).to_value("cm")
    np.testing.assert_allclose(erg, 1e51 / (4 * np.pi * d**2))


def test_grid_and_reweight(monkeypatch, tmp_path):
    pytest.importorskip("nessai")
    pytest.importorskip("numba")
    m = MRD.madau(100)

    def model(cap):
        return Analysis(Jet(m, fj=0.5, angle=(1, cap)), **SPECTRUM)

    first, second = fit_grid([model(25), model(20)], nlive=32, stopping=1.0, seed=11)
    assert first.weights.sum() == pytest.approx(1)
    assert first.ess > 1
    assert np.all(second.samples.theta_bns <= 20)
    drawn = first.draw(4)
    assert np.isfinite(first.analysis.log_likelihood(**drawn))
    monkeypatch.setattr(Analysis, "_fold", lambda *args: pytest.fail("unexpected fold"))
    again = first.reweight(model(20))
    np.testing.assert_allclose(again.weights, second.weights)
    np.testing.assert_allclose(again.cells, second.cells)
    rep = first.ppc(200, seed=33)
    np.testing.assert_array_equal(rep["pflux"].sum(axis=1), rep["total"])
    np.testing.assert_array_equal(rep["joint"].sum(axis=1), rep["epeak"])
    assert abs(rep["total"].mean() - first.weights @ first.mu) < 10
    assert first.log_poisson.shape == first.weights.shape

    from nsbh_grid import save_fit

    path = save_fit(first, tmp_path, "example", 1)
    with np.load(path) as saved:
        np.testing.assert_array_equal(saved["theta"][:, 2], first.samples.theta_bns)
        np.testing.assert_allclose(saved["triggers"], first.mu)
        assert not saved["eta"].any()

    import matplotlib.pyplot as plt

    cdf = first.cdf_ppc(n=4, seed=9)
    for f, e, total in zip(cdf["pflux"], cdf["epeak"], cdf["total"]):
        assert len(f) == len(e) <= total
        assert np.all(f > 4) and np.all((e > 50) & (e < 10000))
    fig = first.plot_ppc(n=4, seed=9)
    for ax in fig.axes[:2]:
        assert ax.get_xscale() == "log"
        observed = ax.lines[-1].get_ydata()
        assert len(observed) == 268 and observed[-1] == 1
    plt.close(fig)


def test_delay_equations():
    from maggpy import PowerLawDelay, LogNormalDelay

    power = PowerLawDelay(min_gyr=0.02, alpha=1.5)
    assert power(0.01) == 0
    assert power(0.04) / power(0.02) == pytest.approx(2**-1.5)
    legacy = MRD.madau(80, delay_min_gyr=0.02, delay_index=-1.5)
    np.testing.assert_allclose(MRD.madau(80, delay=power).rate, legacy.rate)
    narrow = LogNormalDelay(median_gyr=0.3, sigma_ln=0.01)
    assert narrow(0.3 * np.exp(0.01)) * np.exp(0.01) / narrow(0.3) == pytest.approx(np.exp(-0.5))
    m = MRD.madau(80, delay=narrow)
    assert m(0) == pytest.approx(80)
    assert 0 < m(10) < m(2)
    with pytest.raises(ValueError):
        LogNormalDelay(0.1, 0)
    with pytest.raises(ValueError):
        MRD.madau(80, delay=power, delay_min_gyr=0.1)


def test_user_delay():
    from maggpy import LogNormalDelay

    d = LogNormalDelay(median_gyr=0.5, sigma_ln=0.6)
    custom = MRD.madau(80, delay=lambda t: 4 * d(t))
    expected = MRD.madau(80, delay=d)
    np.testing.assert_allclose(custom.rate, expected.rate, rtol=2e-4, atol=0.001)
    with pytest.raises(ValueError):
        MRD.madau(80, delay=lambda t: -1)
    with pytest.raises(ValueError):
        MRD.madau(80, delay=lambda t: 0)


def test_raw_bands_and_beaming():
    m = MRD([0, 0.1, 0.2], [100, 100, 100])
    sky = Predict(Analysis(Jet(m, angle=30), **SPECTRUM))
    bands = {"GBM": (50, 300), "Soft": (30, 150)}
    raw = sky.raw(bands, seed=10)
    assert (raw.groupby("event").size() == 2).all()
    np.testing.assert_allclose(raw.epeak_rest_keV, raw.epeak_keV * (1 + raw.z))
    for band, rows in raw.groupby("band"):
        ph, erg = fluxes(
            rows.z.to_numpy(), rows.epeak_keV.to_numpy(), rows.L_iso_erg_s.to_numpy(), bands[band]
        )
        np.testing.assert_allclose(rows.pflux_ph, ph, rtol=1e-7)
        np.testing.assert_allclose(rows.pflux_erg, erg, rtol=1e-7)
    detected = sky.catalogue([Detector("GBM", coverage=1)], seed=10)
    np.testing.assert_array_equal(
        detected.event, raw.event[(raw.band == "GBM") & (raw.pflux_ph > 4)]
    )
    intrinsic = sky.raw(bands, beamed=False, epeak=False, flux="ph/cm2/s", seed=10)
    assert len(intrinsic) > len(raw)
    assert not {"epeak_keV", "epeak_rest_keV", "pflux_erg"}.intersection(intrinsic)
    other = Predict(Analysis(Jet(m, angle=1), **SPECTRUM))
    pd.testing.assert_frame_equal(
        intrinsic, other.raw(bands, beamed=False, epeak=False, flux="ph/cm2/s", seed=10)
    )


@pytest.mark.parametrize("angle", [2.0, 12.0, 25.0])
@pytest.mark.parametrize("geometry", ["midpoint", "fixed", "lognormal"])
def test_beaming(geometry, angle):
    from scipy.integrate import quad

    jet = Jet(MRD([0, 1], [1, 1]), geometry=geometry)

    def beam(x):
        return 1 - np.cos(np.deg2rad(x))

    if geometry == "fixed":
        average = beam(angle)
    elif geometry == "midpoint":
        a, b = max(0.001, angle - 6), angle + 6
        average = quad(beam, a, b)[0] / (b - a)
    else:

        def pdf(x):
            return np.exp(-0.5 * (np.log10(x / angle) / 0.5) ** 2) / x

        average = quad(lambda x: beam(x) * pdf(x), 1, 45)[0] / quad(pdf, 1, 45)[0]
    assert jet.efficiency(0.5, angle)[0] == pytest.approx(0.5 * average)
