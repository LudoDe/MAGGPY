"""Source-frame merger rate densities in Gpc^-3 yr^-1."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.cosmology import Planck18
from scipy.integrate import trapezoid


@dataclass(frozen=True, eq=False)
class MRD:
    """Linear interpolation on the supplied grid, zero outside it."""

    z: np.ndarray
    rate: np.ndarray

    def __post_init__(self):
        z, rate = np.array(self.z, float), np.array(self.rate, float)
        if (
            z.ndim != 1
            or len(z) < 2
            or z.shape != rate.shape
            or not np.isfinite([z, rate]).all()
            or z[0] < 0
            or np.any(np.diff(z) <= 0)
            or np.any(rate < 0)
            or not rate.any()
        ):
            raise ValueError(
                "Supply increasing nonnegative z and finite nonnegative rates with positive support"
            )
        z.flags.writeable = rate.flags.writeable = False
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "rate", rate)

    def __call__(self, z):
        return np.interp(z, self.z, self.rate, left=0, right=0)

    def observer_rate(self, z, cosmology=Planck18):
        """All-sky observer-frame events per year per unit redshift."""
        volume = 4 * np.pi * cosmology.differential_comoving_volume(z).to_value("Gpc3 / sr")
        return self(z) * volume / (1 + np.asarray(z))

    def distribution(self, cosmology=Planck18):
        rate = self.observer_rate(self.z, cosmology)
        total = float(trapezoid(rate, self.z))
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Invalid integrated merger rate")
        return total, rate / total

    @classmethod
    def from_file(cls, path):
        """Read two columns (z, rate), comma or whitespace separated, with optional header."""
        with Path(path).open() as stream:
            first = next((s for s in stream if s.strip() and not s.lstrip().startswith("#")), "")
            delim = "," if "," in first else None
            try:
                float(first.split(delim)[0])
            except (ValueError, IndexError):
                pass
            else:
                stream.seek(0)
            z, rate = np.loadtxt(stream, delimiter=delim, unpack=True)
        return cls(z, rate)

    @classmethod
    def madau(
        cls, local_rate, *, a=2.7, b=2.9, c=5.6, z_max=15.0, delay_min_gyr=None, delay_index=-1.0
    ):
        """Madau–Dickinson history, optionally convolved with p(delay) ∝ delay**delay_index."""
        if not 0 < b < np.inf or not 0 < z_max < np.inf:
            raise ValueError("b and z_max must be positive and finite")
        z = np.expm1(np.linspace(0, np.log1p(z_max), 1025))

        z[-1] = z_max

        def history(x):
            return (1 + x) ** a / (1 + ((1 + x) / b) ** c)

        rate = history(z)
        if delay_min_gyr is not None:
            age = Planck18.age(z).value
            if not 0 < delay_min_gyr < age[0]:
                raise ValueError("Minimum delay must be positive and below the age of the Universe")
            # Integrate in log delay. Formation precedes the merger in cosmic time.
            nodes, weights = np.polynomial.legendre.leggauss(64)
            half = np.maximum(0, np.log(age / delay_min_gyr)) / 2
            delay = delay_min_gyr * np.exp(half[:, None] * (1 + nodes))
            formation_z = np.geomspace(1, 1e4, 4097) - 1
            formation_age = Planck18.age(formation_z).value
            sfr = np.interp(
                age[:, None] - delay, formation_age[::-1], history(formation_z)[::-1], left=0.0
            )
            rate = half * ((sfr * delay ** (1 + delay_index)) @ weights)
        return cls(z, local_rate * rate / rate[0])
