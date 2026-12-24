"""Simulate one sky and apply each detector's bandpass and trigger cuts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid

from .forward import fluxes
from .population import Analysis
from .utils import luminosity_gen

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
            not 0 < self.band[0] < self.band[1] < np.inf
            or not 0 <= self.coverage <= 1
            or not 0 <= self.threshold < np.inf
        ):
            raise ValueError("Invalid detector band, coverage or threshold")


class Predict:
    """Generate detected top-hat bursts at one fixed population parameter point."""

    def __init__(self, analysis: Analysis, **values):
        self.jets = analysis.jets
        self.p = analysis.resolve(values)

    def _events(self, years, rng):
        p = self.p
        for name, jet in self.jets.items():
            m = jet.mrd
            z = np.union1d(m.z, np.linspace(m.z[0], m.z[-1], 4097))
            cdf = cumulative_trapezoid(m.observer_rate(z), z, initial=0.0)
            eff = jet.efficiency(p[f"fj_{name}"], p[f"theta_{name}"])[0]
            count = rng.poisson(years * eff * cdf[-1])
            scale = p["log10_L_bns"] + (p["log10_kappa"] if name == "nsbh" else 0.0)
            for start in range(0, count, 10000):
                n = min(count - start, 10000)
                redshift = np.interp(rng.random(n) * cdf[-1], cdf, z)
                peak = 10.0 ** rng.normal(p["mu_E"], p["sigma_E"], n) / (1 + redshift)
                yield name, redshift, peak, 10.0**scale * luminosity_gen(p["A"], n, rng)

    def catalogue(self, detectors, *, years=1.0, flux=PHOTON, epeak=True, seed=None):
        """One row per detection. Matching event IDs indicate coincidences."""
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
        if flux != ENERGY:
            columns.append("pflux_ph")
        if flux != PHOTON:
            columns.append("pflux_erg")
        rows = []
        offset = 0
        for channel, z, peak, lum in self._events(years, rng):
            for d, sky in zip(detectors, coverage):
                ph, erg = fluxes(z, peak, lum, d.band)
                trigger = ph if d.unit == PHOTON else erg
                idx = np.flatnonzero((trigger > d.threshold) & (sky.random(len(z)) < d.coverage))
                if len(idx):
                    rows.append(
                        pd.DataFrame(
                            dict(
                                event=idx + offset,
                                channel=channel,
                                detector=d.name,
                                z=z[idx],
                                epeak_keV=peak[idx],
                                pflux_ph=ph[idx],
                                pflux_erg=erg[idx],
                            ),
                            columns=columns,
                        )
                    )
            offset += len(z)
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
