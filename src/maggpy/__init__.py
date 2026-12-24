"""MAGGPY: multimessenger astronomy with gamma-ray bursts and gravitational waves in Python."""

__version__ = "0.1.1"

from .forward import GBM
from .mrd import MRD, LogNormalDelay, PowerLawDelay
from .population import Analysis, Jet
from .prediction import Detector, Predict
from .sampling import FitResult, fit_grid

__all__ = [
    "Analysis",
    "Detector",
    "Predict",
    "FitResult",
    "GBM",
    "Jet",
    "MRD",
    "LogNormalDelay",
    "PowerLawDelay",
    "fit_grid",
]
