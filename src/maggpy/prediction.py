"""Simulate one sky and apply each detector's bandpass and trigger cuts."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from .forward import _spectral_integral
from .population import Analysis
from .utils import DEFAULT_COSMOLOGY, luminosity_gen

PHOTON = "ph/cm2/s"
ENERGY = "erg/cm2/s"


@dataclass(frozen=True)
class Detector:
    """Observer-frame band in keV and a peak-flux threshold in the stated unit."""

    name: str
    band: tuple[float, float] = (50.0, 300.0)
    threshold: float = 4.0
    unit: str = PHOTON
    coverage: float = 0.6

    def __post_init__(self):
        if not self.name or self.unit not in (PHOTON, ENERGY):
            raise ValueError("Provide a detector name and ph/cm2/s or erg/cm2/s")
        if (
            len(self.band) != 2
            or not 0 < self.band[0] < self.band[1] < np.inf
            or not 0 <= self.coverage <= 1
            or not 0 <= self.threshold < np.inf
        ):
            raise ValueError("Invalid detector band, coverage or threshold")


@lru_cache(maxsize=8)
def _source_grid(mrd):
    z = np.union1d(mrd.z, np.linspace(mrd.z[0], mrd.z[-1], 4097))
    cdf = cumulative_trapezoid(mrd.observer_rate(z), z, initial=0.0)
    distance = CubicSpline(z, DEFAULT_COSMOLOGY.luminosity_distance(z).to_value("cm"))
    return z, cdf, distance


@lru_cache(maxsize=32)
def _integral(lo, hi, weight):
    # The spectral shape depends only on E/E_peak. Tabulate each band once.
    log_peak = np.linspace(-40, 50, 4501)
    value = _spectral_integral(np.log(lo), np.log(hi), np.exp(log_peak), weight)
    return CubicSpline(log_peak, np.log(value))


def _band_flux(z, peak, bolometric, band):
    # Transform the rest-frame energy integral to observer energies.
    log_peak = np.log(peak)
    energy = _integral(1.0, 1e4, 1)(log_peak + np.log1p(z)) - 2 * np.log1p(z)
    ph = bolometric * 6.242e8 * np.exp(_integral(*band, 0)(log_peak) - energy)
    erg = bolometric * np.exp(_integral(*band, 1)(log_peak) - energy)
    return ph, erg


class Predict:
    """Generate detected top-hat bursts at one fixed population parameter point."""

    def __init__(self, analysis: Analysis, **values):
        self.jets = analysis.jets
        self.p = analysis.resolve(values)

    def _events(self, years, rng, beamed):
        p = self.p
        for name, jet in self.jets.items():
            m = jet.mrd
            z, cdf, distance = _source_grid(m)
            eff = p[f"fj_{name}"]
            if beamed:
                eff = jet.efficiency(eff, p[f"theta_{name}"])[0]
            count = rng.poisson(years * eff * cdf[-1])
            scale = p["log10_L_bns"] + (p["log10_kappa"] if name == "nsbh" else 0.0)
            for start in range(0, count, 10000):
                n = min(count - start, 10000)
                redshift = np.interp(rng.random(n) * cdf[-1], cdf, z)
                peak = 10.0 ** rng.normal(p["mu_E"], p["sigma_E"], n) / (1 + redshift)
                lum = 10.0**scale * luminosity_gen(p["A"], n, rng)
                yield name, redshift, peak, lum, lum / (4 * np.pi * distance(redshift) ** 2)

    def catalogue(self, detectors, *, years=1.0, flux=PHOTON, epeak=True, seed=None):
        """One row per detection. Matching event IDs indicate coincidences."""
        return self._catalogue(detectors, years, flux, epeak, seed, raw=False, beamed=True)

    def raw(self, bands, *, years=1.0, flux="both", epeak=True, seed=None, beamed=True):
        """One row per burst per named band, without coverage or threshold cuts.

        Set beamed=False to include every successful jet and report the flux
        it would have on axis. Jet production (fj) applies in both modes.
        """
        detectors = [Detector(name, band) for name, band in bands.items()]
        return self._catalogue(detectors, years, flux, epeak, seed, raw=True, beamed=beamed).rename(
            columns={"detector": "band"}
        )

    def _catalogue(self, detectors, years, flux, epeak, seed, raw, beamed):
        if flux not in (PHOTON, ENERGY, "both") or not 0 < years < np.inf:
            raise ValueError("Choose ph/cm2/s, erg/cm2/s or both and a positive exposure in years")
        detectors = list(detectors)
        if not detectors or len(set(d.name for d in detectors)) != len(detectors):
            raise ValueError("Supply detectors with unique names")
        rng, *coverage = [
            np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(1 + len(detectors))
        ]
        columns = ["event", "channel", "detector", "z"]
        if epeak:
            columns.append("epeak_keV")
            if raw:
                columns.append("epeak_rest_keV")
        if raw:
            columns.append("L_iso_erg_s")
        if flux != ENERGY:
            columns.append("pflux_ph")
        if flux != PHOTON:
            columns.append("pflux_erg")
        rows = []
        offset = 0
        for channel, z, peak, lum, bolometric in self._events(years, rng, beamed):
            for d, sky in zip(detectors, coverage):
                ph, erg = _band_flux(z, peak, bolometric, d.band)
                trigger = ph if d.unit == PHOTON else erg
                idx = (
                    np.arange(len(z))
                    if raw
                    else np.flatnonzero((trigger > d.threshold) & (sky.random(len(z)) < d.coverage))
                )
                if len(idx):
                    rows.append(
                        pd.DataFrame(
                            dict(
                                event=idx + offset,
                                channel=channel,
                                detector=d.name,
                                z=z[idx],
                                epeak_keV=peak[idx],
                                epeak_rest_keV=peak[idx] * (1 + z[idx]),
                                L_iso_erg_s=lum[idx],
                                pflux_ph=ph[idx],
                                pflux_erg=erg[idx],
                            ),
                            columns=columns,
                        )
                    )
            offset += len(z)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
