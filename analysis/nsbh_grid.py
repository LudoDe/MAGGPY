"""One top-hat geometry per run, with a shared BNS baseline for both EOS."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from maggpy import Analysis, GBM, Jet, MRD, fit_grid

EOS = ("DD2", "SFHo")
FJ_BNS = (0.1, 0.5, 1.0)
ANGLE = (1.0, 25.0)
PARAMETERS = ("mu_E", "sigma_E", "theta_bns", "theta_nsbh", "A", "log10_L_bns", "log10_kappa")


def curve_path(datafiles, population, alpha_ce, channel):
    alpha = f"A{alpha_ce:.1f}".replace(".", "_")
    series = f"NSBH_{channel}_uniform_chi_0_1" if channel in EOS else channel
    return Path(datafiles) / "MRD_outputs" / f"{population}_{alpha}_{series}.csv"


def scenario_file(output, model, scenario):
    population, alpha_ce = model
    geometry, eos, fj = scenario
    return Path(output) / f"{population}_A{alpha_ce:g}" / f"{geometry}_{eos}_fj{fj:g}.npz"


def save_fit(fit, root, population, alpha_ce, eos="DD2", *, separate=False):
    """Keep the seven archive columns, including placeholders for absent channels."""
    jets = fit.analysis.jets
    bns = jets["bns"]
    if isinstance(bns.fj, tuple) or any(jet.geometry != bns.geometry for jet in jets.values()):
        raise ValueError("The plot grid requires a fixed BNS fraction and a common geometry")
    if "nsbh" in jets and jets["nsbh"].fj != 1:
        raise ValueError("The plot grid assumes fj_nsbh=1")
    path = scenario_file(root, (population, alpha_ce), (bns.geometry, eos, bns.fj))
    path.parent.mkdir(parents=True, exist_ok=True)
    params = fit.analysis.parameters
    theta = np.column_stack(
        [
            fit.samples[k] if k in fit.samples else np.full(len(fit.weights), params.get(k, np.nan))
            for k in PARAMETERS
        ]
    )
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as t:
        np.savez_compressed(
            t,
            theta=theta,
            weights=fit.weights,
            eta=fit.eta,
            triggers=fit.mu,
            ess=fit.ess,
            separate=separate,
        )
    Path(t.name).replace(path)
    return path


def _run_population(
    item, *, datafiles, output, geometry, min_ess, seed, joint_only=False, **settings
):
    index, model = item
    data = GBM(datafiles)
    bns = MRD.from_file(curve_path(datafiles, *model, "BNS"))
    for j, eos in enumerate((None, *EOS)):
        if joint_only and eos is None:
            continue
        folder = output / ("joint" if eos else "bns")
        # BNS-only archives use DD2 as a filename placeholder.
        tag = eos or EOS[0]
        paths = [scenario_file(folder, model, (geometry, tag, fj)) for fj in FJ_BNS]
        if all(path.is_file() for path in paths):
            continue
        nsbh = (
            Jet(MRD.from_file(curve_path(datafiles, *model, eos)), geometry=geometry, angle=ANGLE)
            if eos
            else None
        )
        cases = [
            Analysis(Jet(bns, fj=fj, angle=ANGLE, geometry=geometry), nsbh, data=data)
            for fj in FJ_BNS
        ]
        group_seed = seed + 12 * index + 4 * j
        fits = fit_grid(cases, seed=group_seed, **settings)
        for i, fit in enumerate(fits):
            if paths[i].is_file():
                continue
            separate = fit.ess < min_ess
            if separate:
                fit = cases[i].fit(seed=group_seed + i + 1, **settings)
            save_fit(fit, folder, *model, tag, separate=separate)
    return model


def run_grid(
    membership,
    datafiles,
    output,
    geometry,
    *,
    workers=1,
    nlive=320,
    stopping=0.1,
    min_ess=100,
    seed=1200,
    joint_only=False,
):
    """Resume a named run on the same population list and sampler settings."""
    if membership.empty or geometry not in ("midpoint", "fixed", "lognormal"):
        raise ValueError("Choose at least one population and a top-hat geometry")
    models = list(membership[["population", "alpha_ce"]].itertuples(index=False, name=None))
    settings = dict(geometry=geometry, nlive=nlive, stopping=stopping, min_ess=min_ess, seed=seed)
    if joint_only:
        settings["joint_only"] = True
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = output / "run.json"
    description = json.dumps(
        dict(**settings, models=models, angle=ANGLE, fj=FJ_BNS, eos=EOS), indent=2
    )
    if config.exists() and config.read_text() != description:
        raise ValueError("Run settings changed. Choose a new output directory.")
    config.write_text(description)
    run = partial(_run_population, datafiles=datafiles, output=output, **settings)

    def report(completed):
        for i, model in enumerate(completed, 1):
            print(f"{i}/{len(models)} {model}", flush=True)

    if workers == 1:
        report(map(run, enumerate(models)))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            report(pool.map(run, enumerate(models)))


def load_grid(results, label, geometry, membership):
    """Only the explicit archive mode looks for historical refinements and base fits."""
    folder = results / "runs" / label / geometry
    if label == "archive":
        roots = {
            k: [results / "posteriors" / f"{k}_{s}" for s in ("320", "base")]
            for k in ("bns", "joint")
        }
    else:
        config = json.loads((folder / "run.json").read_text())
        models = pd.DataFrame(config["models"], columns=["population", "alpha_ce"])
        membership = models.merge(membership, validate="one_to_one", how="left")
        if membership.model.isna().any():
            raise ValueError("The MRD manifest has changed since sampling")
        roots = {k: [folder / k] for k in ("bns", "joint")}
    return membership, roots, folder


def remaining_grid(results, geometry, membership, datafiles, workers=1):
    """Fit just the missing joint cases for the all-population ratio plot."""
    base = results / "runs" / "compatible" / geometry
    config = json.loads((base / "run.json").read_text())
    models, _, _ = load_grid(results, "compatible", geometry, membership)
    if not models.compatible.all() or len(models) != membership.compatible.sum():
        raise ValueError("The compatible run does not match the current GW selection")
    output = results / "runs" / "remaining" / geometry
    run_grid(
        membership[~membership.compatible],
        datafiles,
        output,
        geometry,
        workers=workers,
        joint_only=True,
        seed=config["seed"] + 12 * len(models),
        nlive=config["nlive"],
        stopping=config["stopping"],
        min_ess=config["min_ess"],
    )
