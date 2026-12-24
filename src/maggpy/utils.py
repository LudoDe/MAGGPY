from astropy.cosmology import FlatLambdaCDM, Planck18
from scipy.stats import gengamma

DEFAULT_LIMITS = {
    "F_LIM": 4,  # 4 ph/cm^2/s in 64 ms
    "T90_LIM": 2,  # s
    "EP_LIM_UPPER": 10_000,  # 10_000 keV
    "EP_LIM_LOWER": 50,  # 50 keV
}


def luminosity_gen(A, n, rng=None):
    """Generate luminosities from modified Schechter distribution (Salafia et al 2024)."""
    return gengamma.rvs(a=(A - 1) / A, c=-A, size=n, random_state=rng)


DEFAULT_COSMOLOGY = FlatLambdaCDM(H0=Planck18.H0, Om0=Planck18.Om0)
