"""Nessai inference for the deterministic NSBH population analysis."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from nessai.flowsampler import FlowSampler
from nessai.model import Model
from scipy.special import logsumexp

from .forward import BOUNDS, PARAMETERS, SCENARIOS, ForwardModel, population_grid


@dataclass(frozen=True)
class SamplingSettings:
    nlive: int = 400
    stopping: float = .2
    epochs: int = 40
    min_ess: float = 100
    seed: int = 1200


class JetModel(Model):
    names = list(PARAMETERS)
    bounds = dict(zip(names, (list(bounds) for bounds in BOUNDS)))

    def __init__(self, forward, scenarios):
        self.forward = forward
        self.scenarios = scenarios

    def log_prior(self, x):
        volume = np.prod([hi - lo for lo, hi in BOUNDS])
        return np.where(self.in_bounds(x), -np.log(volume), -np.inf)

    def log_likelihood(self, x):
        values = np.column_stack([x[name] for name in self.names])
        log_norm = np.log(len(self.scenarios))
        return np.array([logsumexp(self.forward.evaluate(row, self.scenarios)[0]) - log_norm
                         for row in values])


def _sample(forward, scenarios, settings, seed, directory):
    sampler = FlowSampler(
        JetModel(forward, scenarios), output=str(directory), seed=seed, nlive=settings.nlive,
        stopping=settings.stopping, resume=False, checkpointing=False, plot=False,
        signal_handling=False, pytorch_threads=1, maximum_uninformed=3 * settings.nlive,
        training_config={"max_epochs": settings.epochs, "patience": 8, "batch_size": settings.nlive},
        flow_config={"n_blocks": 3, "n_neurons": 32, "n_layers": 2},
    )
    sampler.run(plot=False, save=False)
    nested = sampler.nested_samples
    theta = np.column_stack([nested[name] for name in PARAMETERS])
    return theta, nested["logL"], sampler.ns.state.log_posterior_weights


def _reweight(forward, scenarios, theta, log_like, log_weight):
    evaluated = [forward.evaluate(row, scenarios) for row in theta]
    target, eta, triggers = np.asarray(evaluated).transpose(1, 0, 2)
    raw = target + (log_weight - log_like)[:, None]
    weights = np.exp(raw - logsumexp(raw, axis=0))
    return weights, eta, triggers


def _save_case(path, theta, weights, eta, triggers, separate=False):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as t:
        temp = Path(t.name)
        np.savez_compressed(t, theta=theta, weights=weights, eta=eta, triggers=triggers,
                            ess=1 / (weights @ weights), separate=separate)
    temp.replace(path)


def scenario_file(output, model, scenario):
    population, alpha_ce = model
    geometry, eos, fj = scenario
    return Path(output) / f"{population}_A{alpha_ce:g}" / f"{geometry}_{eos}_fj{fj:g}.npz"


def run_population(model, *, datafiles, output, settings=SamplingSettings(), scenarios=SCENARIOS):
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
    theta, ll, log_weights = _sample(forward, active, settings, settings.seed, folder / "mixture")
    weights, eta, triggers = _reweight(forward, active, theta, ll, log_weights)
    for j, i in enumerate(missing):
        weight = weights[:, j]
        separate = len(active) > 1 and 1 / (weight @ weight) < settings.min_ess
        if separate:
            draws, ll, log_weights = _sample(forward, (scenarios[i],), settings, settings.seed + i + 1,
                                             folder / paths[i].stem)
            w, fraction, count = _reweight(forward, (scenarios[i],), draws, ll, log_weights)
            _save_case(paths[i], draws, w[:, 0], fraction[:, 0], count[:, 0], separate=True)
        else:
            _save_case(paths[i], theta, weight, eta[:, j], triggers[:, j])
    return model


def run_grid(models, *, datafiles, output, settings=SamplingSettings(), workers=1, scenarios=SCENARIOS):
    run = partial(run_population, datafiles=datafiles, output=output, settings=settings, scenarios=scenarios)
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
    parser.add_argument("--stopping", type=float, default=.2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--min-ess", type=float, default=100)
    parser.add_argument("--qcbse-only", action="store_true")
    args = parser.parse_args()
    models = [("qcbse", 3.), ("qcbse", 5.)] if args.qcbse_only else population_grid(args.datafiles)
    settings = SamplingSettings(args.nlive, args.stopping, args.epochs, args.min_ess)
    run_grid(models, datafiles=args.datafiles, output=args.output, settings=settings, workers=args.workers)


if __name__ == "__main__":
    main()
