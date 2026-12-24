from pathlib import Path

import pandas as pd

from .utils import DEFAULT_LIMITS


def catalogue_prep(datafiles, limits=DEFAULT_LIMITS):
    """GBM triggers and the subset with usable peak energies."""
    df = pd.read_csv(Path(datafiles) / "burst_catalog.dat")
    triggers = df[(df.FLUX_BATSE_64 > limits["F_LIM"]) & (df.T90 < limits["T90_LIM"])]
    shape = triggers[
        triggers.PFLX_COMP_EPEAK.between(
            limits["EP_LIM_LOWER"], limits["EP_LIM_UPPER"], inclusive="neither"
        )
    ]
    years = (triggers.TRIGGER_TIME.max() - triggers.TRIGGER_TIME.min()) / 365.25
    return {
        "df_trig": triggers,
        "df_shape": shape,
        "trigger_time": shape.TRIGGER_TIME.to_numpy(),
        "trigger_years": years,
        "triggered_events": len(triggers),
        "pflux": shape.FLUX_BATSE_64.to_numpy(),
        "t90": shape.T90.to_numpy(),
        "fluence": shape.FLUENCE_BATSE.to_numpy(),
        "epeak": shape.PFLX_COMP_EPEAK.to_numpy(),
        "c_det": len(triggers) / years,
    }
