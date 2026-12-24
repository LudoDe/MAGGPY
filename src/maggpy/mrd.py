"""Source-frame merger rate densities in Gpc^-3 yr^-1."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.cosmology import Planck18
from scipy.integrate import quad_vec, trapezoid


@dataclass(frozen=True)
class PowerLawDelay:
    """Pracchia & Salafia (2026), Eq. 7. Density proportional to t**(-alpha)."""

    min_gyr: float = 0.02
    alpha: float = 1.0

    def __post_init__(self):
        if not 0 < self.min_gyr < np.inf or not np.isfinite(self.alpha):
            raise ValueError("Require positive min_gyr and finite alpha")

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        return np.where(t >= self.min_gyr, np.maximum(t, self.min_gyr) ** (-self.alpha), 0.0)


@dataclass(frozen=True)
class LogNormalDelay:
    """Eq. 8. Median in Gyr and standard deviation of ln(t/Gyr)."""

    median_gyr: float = 0.3
    sigma_ln: float = 1.0

    def __post_init__(self):
        if not 0 < self.median_gyr < np.inf or not 0 < self.sigma_ln < np.inf:
            raise ValueError("Require positive finite median_gyr and sigma_ln")

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        safe = np.where(t > 0, t, 1.0)
        x = np.log(safe / self.median_gyr) / self.sigma_ln
        return np.where(
            t > 0, np.exp(-0.5 * x * x) / (safe * self.sigma_ln * np.sqrt(2 * np.pi)), 0.0
        )


def _convolve(z, history, delay):
    age = Planck18.age(z).value
    formation_z = np.geomspace(1, 1e4, 4097) - 1
    formation_age = Planck18.age(formation_z).value[::-1]
    sfr = history(formation_z)[::-1]

    def formation(time):
        return np.interp(time, formation_age, sfr, left=0.0)

    if isinstance(delay, (PowerLawDelay, LogNormalDelay)):
        # Resolve even very narrow lognormals by integrating within ten log sigmas.
        if isinstance(delay, PowerLawDelay):
            lo, hi = np.log(delay.min_gyr), np.log(age)
        else:
            centre, width = np.log(delay.median_gyr), 10 * delay.sigma_ln
            lo, hi = centre - width, np.minimum(np.log(age), centre + width)
        nodes, weights = np.polynomial.legendre.leggauss(64)
        half = np.maximum(0, hi - lo) / 2
        t = np.exp(lo + half[:, None] * (1 + nodes))
        rate = half * ((formation(age[:, None] - t) * delay(t) * t) @ weights)
    else:

        def integrand(t):
            density = delay(t)
            if not 0 <= density < np.inf:
                raise ValueError("Delay density must be finite and nonnegative")
            return density * formation(age - t)

        rate, _, info = quad_vec(integrand, 0, age[0], epsrel=1e-5, full_output=True)
        if not info.success:
            raise ValueError("Delay convolution did not converge")
    if not np.isfinite(rate[0]) or rate[0] <= 0:
        raise ValueError(
            "Delay distribution has no resolved support within the age of the Universe"
        )
    return rate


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
        cls,
        local_rate,
        *,
        a=2.7,
        b=2.9,
        c=5.6,
        z_max=15.0,
        delay=None,
        delay_min_gyr=None,
        delay_index=None,
    ):
        """Convolve a star formation history with an optional delay density per Gyr.

        Use a delay model or a callable taking a scalar time in Gyr. The rate is
        normalized once at z=0. For Madau & Fragos use a=2.6, b=3.2, c=6.2.
        """
        if not 0 < b < np.inf or not 0 < z_max < np.inf:
            raise ValueError("b and z_max must be positive and finite")
        z = np.expm1(np.linspace(0, np.log1p(z_max), 1025))

        z[-1] = z_max

        def history(x):
            return (1 + x) ** a / (1 + ((1 + x) / b) ** c)

        if delay_min_gyr is not None or delay_index is not None:
            if delay is not None or delay_min_gyr is None:
                raise ValueError("Use delay or the legacy delay_min_gyr with optional delay_index")
            delay = PowerLawDelay(delay_min_gyr, 1.0 if delay_index is None else -delay_index)
        rate = history(z) if delay is None else _convolve(z, history, delay)
        return cls(z, local_rate * rate / rate[0])
