"""Nessai inference for the deterministic NSBH population analysis."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from nessai.model import Model
from scipy.special import logsumexp

from ..sampling import _run
from .forward import (
    BOUNDS,
    PARAMETERS,
    SCENARIOS,
    EOS,
    FJ_BNS,
    GEOMETRIES,
    ForwardModel,
    population_grid,
)


BNS_ONLY_SCENARIOS = tuple((g, EOS[0], fj) for g in GEOMETRIES for fj in FJ_BNS)


@dataclass(frozen=True)
class SamplingSettings:
    nlive: int = 400
    stopping: float = 0.2
    epochs: int = 40
    min_ess: float = 100
    seed: int = 1200


class JetModel(Model):
    def __init__(self, forward, scenarios, include_nsbh):
        self.forward = forward
        self.scenarios = scenarios
        self.include_nsbh = include_nsbh
        inactive = () if include_nsbh else ("theta_nsbh", "log10_kappa")
        self.columns = [i for i, name in enumerate(PARAMETERS) if name not in inactive]
        self.names = [PARAMETERS[i] for i in self.columns]
        self.bounds = {
            name: list(bounds) for name, bounds in zip(PARAMETERS, BOUNDS) if name in self.names
        }
        self.log_volume = sum(np.log(hi - lo) for lo, hi in self.bounds.values())

    def log_prior(self, x):
        return np.where(self.in_bounds(x), -self.log_volume, -np.inf)

    def coordinates(self, x):
        values = np.column_stack([x[name] for name in self.names])
        theta = np.broadcast_to(np.mean(BOUNDS, axis=1), (len(values), len(PARAMETERS))).copy()
        theta[:, self.columns] = values
        return theta

    def log_likelihood(self, x):
        log_norm = np.log(len(self.scenarios))
        return np.array(
            [
                logsumexp(
                    self.forward.evaluate(row, self.scenarios, include_nsbh=self.include_nsbh)[0]
                )
                - log_norm
                for row in self.coordinates(x)
            ]
        )


def _sample(forward, scenarios, settings, seed, directory, include_nsbh):
    model = JetModel(forward, scenarios, include_nsbh)
    sampler = _run(model, directory, seed, settings.nlive, settings.stopping, settings.epochs)
    nested = sampler.nested_samples
    return model.coordinates(nested), nested["logL"], sampler.ns.state.log_posterior_weights


def _reweight(forward, scenarios, theta, log_like, log_weight, include_nsbh):
    evaluated = [forward.evaluate(row, scenarios, include_nsbh=include_nsbh) for row in theta]
    target, eta, triggers = np.asarray(evaluated).transpose(1, 0, 2)
    raw = target + (log_weight - log_like)[:, None]
    weights = np.exp(raw - logsumexp(raw, axis=0))
    return weights, eta, triggers


def _save_case(path, theta, weights, eta, triggers, separate=False):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as t:
        temp = Path(t.name)
        np.savez_compressed(
            t,
            theta=theta,
            weights=weights,
            eta=eta,
            triggers=triggers,
            ess=1 / (weights @ weights),
            separate=separate,
        )
    temp.replace(path)


def scenario_file(output, model, scenario):
    population, alpha_ce = model
    geometry, eos, fj = scenario
    return Path(output) / f"{population}_A{alpha_ce:g}" / f"{geometry}_{eos}_fj{fj:g}.npz"


def save_fit(fit, root, population, alpha_ce, eos="DD2"):
    """Export a population-sampler result for NSBH_nessai_plots.ipynb."""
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
            fit.samples[k].to_numpy()
            if k in fit.samples
            else np.full(len(fit.weights), params.get(k, np.nan))
            for k in PARAMETERS
        ]
    )
    _save_case(path, theta, fit.weights, fit.eta, fit.mu)
    return path


def run_population(
    model, *, datafiles, output, settings=SamplingSettings(), scenarios=SCENARIOS, include_nsbh=True
):
    """Sample a likelihood mixture and recover each case by importance weighting.

    Cases with low effective sample size are sampled separately. Completed cases
    are reusable when the same output directory and settings are used.
    """
    output = Path(output)
    paths = [scenario_file(output, model, case) for case in scenarios]
    missing = [i for i, path in enumerate(paths) if not path.is_file()]
    if not missing:
        return model
    folder = paths[0].parent
    folder.mkdir(parents=True, exist_ok=True)
    forward = ForwardModel(datafiles, *model)
    active = tuple(scenarios[i] for i in missing)
    theta, ll, log_weights = _sample(
        forward, active, settings, settings.seed, folder / "mixture", include_nsbh
    )
    weights, eta, triggers = _reweight(forward, active, theta, ll, log_weights, include_nsbh)
    for j, i in enumerate(missing):
        weight = weights[:, j]
        separate = len(active) > 1 and 1 / (weight @ weight) < settings.min_ess
        if separate:
            draws, ll, log_weights = _sample(
                forward,
                (scenarios[i],),
                settings,
                settings.seed + i + 1,
                folder / paths[i].stem,
                include_nsbh,
            )
            w, fraction, count = _reweight(
                forward, (scenarios[i],), draws, ll, log_weights, include_nsbh
            )
            _save_case(paths[i], draws, w[:, 0], fraction[:, 0], count[:, 0], separate=True)
        else:
            _save_case(paths[i], theta, weight, eta[:, j], triggers[:, j])
    return model


def run_grid(
    models,
    *,
    datafiles,
    output,
    settings=SamplingSettings(),
    workers=1,
    scenarios=SCENARIOS,
    include_nsbh=True,
):
    run = partial(
        run_population,
        datafiles=datafiles,
        output=output,
        settings=settings,
        scenarios=scenarios,
        include_nsbh=include_nsbh,
    )
    if workers == 1:
        for i, model in enumerate(models, 1):
            print(f"{i}/{len(models)} {run(model)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, model in enumerate(pool.map(run, models), 1):
                print(f"{i}/{len(models)} {model}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--datafiles", type=Path, default=Path("datafiles"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--nlive", type=int, default=400)
    parser.add_argument("--stopping", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--min-ess", type=float, default=100)
    parser.add_argument("--qcbse-only", action="store_true")
    parser.add_argument("--bns-only", action="store_true")
    args = parser.parse_args()
    models = (
        [("qcbse", 3.0), ("qcbse", 5.0)] if args.qcbse_only else population_grid(args.datafiles)
    )
    settings = SamplingSettings(args.nlive, args.stopping, args.epochs, args.min_ess)
    scenarios = BNS_ONLY_SCENARIOS if args.bns_only else SCENARIOS
    run_grid(
        models,
        datafiles=args.datafiles,
        output=args.output,
        settings=settings,
        workers=args.workers,
        scenarios=scenarios,
        include_nsbh=not args.bns_only,
    )


if __name__ == "__main__":
    main()
