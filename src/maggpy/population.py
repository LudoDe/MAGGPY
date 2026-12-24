"""Top-hat populations and deterministic GBM predictions."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .forward import GBM, _kernel, _lognormal_beaming, fold
from .mrd import MRD

Parameter = float | tuple[float, float]


def _bounds(value):
    if np.isscalar(value) and np.isfinite(value):
        return value, value
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and np.isfinite(value).all()
        and value[0] < value[1]
    ):
        return value
    raise ValueError("Expected a finite value or a uniform prior (low, high)")


@dataclass(frozen=True)
class Jet:
    """Top-hat population. Angle is the common angle, midpoint or lognormal median in degrees."""

    mrd: MRD
    fj: Parameter = 1.0
    angle: Parameter = (1.0, 25.0)
    geometry: str = "midpoint"

    def __post_init__(self):
        if self.geometry not in ("fixed", "midpoint", "lognormal"):
            raise ValueError("Use fixed, midpoint or lognormal geometry")
        lo, hi = _bounds(self.fj)
        if not 0 <= lo <= hi <= 1:
            raise ValueError("fj must lie in [0, 1]")
        lo, hi = _bounds(self.angle)
        maximum = {"fixed": 90, "midpoint": 84, "lognormal": 45}[self.geometry]
        if not 0 < lo <= hi <= maximum:
            raise ValueError(f"Angle must lie in (0, {maximum}] degrees")

    def efficiency(self, fj, angle):
        angle = np.atleast_1d(angle)
        if self.geometry == "fixed":
            return fj * (1 - np.cos(np.deg2rad(angle)))
        if self.geometry == "lognormal":
            return fj * _lognormal_beaming(angle)
        lo = np.deg2rad(np.maximum(0.001, angle - 6))
        hi = np.deg2rad(angle + 6)
        return fj * (1 - (np.sin(hi) - np.sin(lo)) / (hi - lo))


class Analysis:
    """One or two merger channels with a shared rest-frame peak distribution."""

    def __init__(
        self,
        bns: Jet,
        nsbh: Jet | None = None,
        *,
        mu_E=(2.0, 4.2),
        sigma_E=(0.15, 1.2),
        A=(1.5, 6.0),
        log10_L_bns=(49.0, 54.0),
        log10_kappa=None,
        data=None,
    ):
        self.data = GBM() if data is None else data
        self.jets = {"bns": bns}
        self.spectral = dict(mu_E=mu_E, sigma_E=sigma_E, A=A, log10_L_bns=log10_L_bns)
        if nsbh is not None:
            self.jets["nsbh"] = nsbh
            self.spectral["log10_kappa"] = (-2.0, 0.0) if log10_kappa is None else log10_kappa
        elif log10_kappa is not None:
            raise ValueError("log10_kappa requires NSBH")
        for value in self.spectral.values():
            _bounds(value)
        if _bounds(A)[0] <= 1 or _bounds(sigma_E)[0] <= 0:
            raise ValueError("Require A > 1 and sigma_E > 0")

    @property
    def parameters(self):
        params = self.spectral.copy()
        for name, jet in self.jets.items():
            params[f"fj_{name}"] = jet.fj
            params[f"theta_{name}"] = jet.angle
        return params

    @property
    def priors(self):
        return {k: v for k, v in self.parameters.items() if isinstance(v, tuple)}

    @cached_property
    def response(self):
        curves = [jet.mrd for jet in self.jets.values()]
        # Keep each channel's support boundaries and knots of sparse tables.
        edges = np.unique(np.concatenate([m.z if len(m.z) <= 12 else m.z[[0, -1]] for m in curves]))
        z, exposure, *response = _kernel(
            edges[0], edges[-1], self.data.years, breaks=tuple(edges[1:-1])
        )
        weights = np.array([m(z) for m in curves]) * exposure
        if np.any(weights.sum(axis=1) == 0):
            raise ValueError(
                "Redshift grid missed an MRD. Trim zero-rate tails from the input table."
            )
        return weights, response

    def _fold(self, p):
        return fold(
            p["mu_E"],
            p["sigma_E"],
            p["A"],
            p["log10_L_bns"],
            p.get("log10_kappa", 0.0),
            *self.response,
        )

    def _combine(self, raw, p):
        cells = np.zeros_like(raw[:, 0])
        for i, (name, jet) in enumerate(self.jets.items()):
            eff = jet.efficiency(p[f"fj_{name}"], p[f"theta_{name}"])
            cells += eff[:, None, None] * raw[:, i]
        return cells

    def resolve(self, values):
        if values.keys() != self.priors.keys():
            raise ValueError(f"Supply exactly these free parameters: {list(self.priors)}")
        for name, (lo, hi) in self.priors.items():
            if not lo <= values[name] <= hi:
                raise ValueError(f"{name} outside prior")
        return {**self.parameters, **values}

    def expected(self, **values):
        """Rows are flux bins. Column 0 counts all triggers, columns 1: the in-band spectra before recovery."""
        p = self.resolve(values)
        return self._combine(self._fold(p)[None], p)[0]

    def log_likelihood(self, **values):
        return self.data.log_likelihood(self.expected(**values)[None])[0]

    def fit(self, *, nlive=400, stopping=0.2, seed=42, output=None):
        """Sample the joint Poisson likelihood with nessai."""
        from .sampling import fit_grid

        return fit_grid([self], nlive=nlive, stopping=stopping, seed=seed, output=output)[0]
