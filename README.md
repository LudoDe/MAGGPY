# MAGGPY

<img src="https://raw.githubusercontent.com/LudoDe/MAGGPY/main/LOGO.png"
     alt="MAGGPY logo" width="160">

<p align="center">
  <b>Multimessenger Astronomy for GRBs and Gravitational Waves in Python</b>
</p>

[![PyPI version](https://img.shields.io/pypi/v/maggpy)](https://pypi.org/project/maggpy/)
[![CI](https://github.com/LudoDe/MAGGPY/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LudoDe/MAGGPY/actions/workflows/ci.yml)

MAGGPY infers short gamma-ray burst populations from the Fermi/GBM catalogue and simulates detections. Start with the [population sampler notebook](Tutorials/population_sampler.ipynb).

## Quick start

From this checkout with Python 3.10 or 3.11 run

```bash
python -m pip install -e ".[inference,notebooks]"
```

```python
from maggpy import MRD, Jet, Analysis, Predict, Detector, PowerLawDelay, LogNormalDelay

bns = MRD.madau(120, delay=PowerLawDelay(min_gyr=0.02, alpha=1))
model = Analysis(Jet(bns, fj=0.5, angle=(1, 25)))
fit = model.fit(nlive=400, seed=71)
print(fit.summary())
fig = fit.plot_ppc(seed=1)

sky = Predict(model, **fit.draw(seed=3))
catalogue = sky.catalogue([Detector("GBM")], years=1, flux="both", seed=4)
```

## Model choices

- **Rate** in source-frame Gpc⁻³ yr⁻¹. Use `MRD.from_file(path)` for a two-column table of redshift and rate, or `MRD(z, rate)` for arrays. Interpolation is linear and rates vanish outside the grid. `MRD.madau(local_rate)` uses the Madau–Dickinson history.
- **Jets** use numbers for fixed values and pairs for uniform priors. Angles are in degrees. Geometry can be `"fixed"` (one opening angle), `"midpoint"` (uniform ±6° clipped below at 0.001°) or `"lognormal"` (0.5 dex spread truncated to 1–45°).
- **Spectrum** uses a smooth broken power law and a lognormal rest-frame peak in keV. Override `mu_E`, `sigma_E`, luminosity slope `A`, `log10_L_bns` (erg/s) and, for joint fits, `log10_kappa` (NSBH/BNS luminosity scale ratio) on `Analysis`. Inspect `model.priors` for the free parameters.

```python
nsbh = MRD.from_file("datafiles/MRD_outputs/fiducial_A1_0_NSBH_DD2_uniform_chi_0_1.csv")
joint = Analysis(
    Jet(bns, fj=(0.1, 1), angle=12, geometry="fixed"),
    Jet(nsbh, fj=1, angle=(1, 20), geometry="lognormal"),
)
```

### Delay times

The delay models follow [Pracchia & Salafia (2026), Eqs. 7–9](https://arxiv.org/abs/2601.03861). `PowerLawDelay` uses $t^{-\alpha}$ above the minimum. `LogNormalDelay` takes the median in Gyr and the scatter in natural log time. A custom function takes a scalar delay in Gyr and returns a finite nonnegative density per Gyr. MAGGPY integrates over cosmic time and scales the result once to match the supplied local rate.

```python
delayed = MRD.madau(120, delay=LogNormalDelay(median_gyr=0.3, sigma_ln=1))
custom = MRD.madau(120, delay=lambda t: 1 / (1 + t / 0.3)**2)
```

For the paper’s Madau–Fragos formation history pass `a=2.6, b=3.2, c=6.2` to `MRD.madau`. The delay parameters specify each channel's history before fitting.

## Likelihood and scans

The top-hat sampler folds each channel onto a grid of 64 ms peak photon flux (50–300 keV) and observer-frame peak energy. GBM exposure uses 60% sky coverage. The Poisson likelihood includes flux-only triggers and integrates a uniform peak-recovery probability per flux bin. The total-count term enters once. `fit.plot_ppc()` compares unbinned empirical CDFs for the recovered spectral sample and shows all triggers in the count panel. `fit.cdf_ppc()` returns the simulated arrays. Use `fit.ppc()` for replicated binned counts and `fit.log_poisson` for the rate term. `fit.samples` are nested samples with posterior weights `fit.weights`. For two channels, `fit.eta` gives the expected NSBH fraction of detections.

Each channel's counts scale by `fj * mean(1 - cos(angle))`. The spectral fold is shared across the following cases.

```python
from maggpy import fit_grid

tight = Analysis(Jet(bns, fj=1, angle=(1, 15)))
trial = fit.reweight(tight)
print(trial.ess)
baseline, alternative = fit_grid([model, tight], nlive=400)
```

Reuse the same MRD objects, data and spectral priors. Reweighting remaps existing uniform coordinates to new jet bounds. Use a grid to introduce free jet parameters or improve overlap. Check each effective sample size and refit poorly sampled cases separately. The notebook uses small demonstration runs.

## Detector catalogues

```python
soft = Detector("Soft", band=(30, 150), threshold=3e-8, unit="erg/cm2/s", coverage=0.75)
events = sky.catalogue([Detector("GBM"), soft], flux="both", epeak=True, seed=20)
```

Choose `"ph/cm2/s"`, `"erg/cm2/s"` or `"both"` independently of the trigger unit. Each detector uses its own band, hard threshold and independent coverage draw on a shared sky. Match event IDs for coincidences. Peaks are simulated before measurement losses.

### Uncut catalogues

```python
bands = {"GBM": (50, 300), "Soft": (30, 150)}
raw = sky.raw(bands, years=1, seed=20)
intrinsic = sky.raw(bands, years=1, beamed=False, seed=20)
```

Each event is evaluated in every band without threshold or coverage cuts. The default retains only jets pointing at us. Set `beamed=False` for all successful jets with the fluxes they would have on axis. Both include the physical jet fraction. Use `L_iso_erg_s` and `epeak_rest_keV` for source-frame distributions.

## Reproduce the NSBH figures

Install `".[nsbh-analysis,notebooks]"` and open [NSBH_nessai_plots](analysis/NSBH_nessai_plots.ipynb). The notebook reads `gwtc6_rate_draws.csv` and `posteriors/` from `nsbh_gwtc6_results/`. These large inputs are separate from the checkout. Use the archived runs or generate them with [NSBH_nessai_runs](analysis/NSBH_nessai_runs.ipynb) using grid mode with appendix scenarios and BNS-only fits enabled. Set `CREDIBLE_MASS` to 0.90 for the angle-cap figures or 0.95 for the original main-branch selection. Each selection writes to a separate folder.

To add a new fit to the plotting grid, use the same numerical MRDs, fixed fractions and common geometry as the corresponding grid case. For example, from the checkout root

```python
from maggpy.nsbh.nessai_analysis import save_fit

prefix = "datafiles/MRD_outputs/qcbse_A3_0_"
bns = MRD.from_file(prefix + "BNS.csv")
nsbh = MRD.from_file(prefix + "NSBH_DD2_uniform_chi_0_1.csv")
fit = Analysis(Jet(bns, fj=0.5), Jet(nsbh)).fit()
save_fit(fit, "nsbh_gwtc6_results/posteriors/joint_new", "qcbse", 3, eos="DD2")
```

Set `RUN_LABEL = "new"` in the plot notebook. Missing cases fall back to the baseline grid. The historical figures assume flat 1–25° angle priors.

## Other workflows

The original [catalogue preparation](Tutorials/tutorial0_data_preparation.ipynb), [top-hat MCMC](Tutorials/tutorial1_tophat.ipynb), [structured jet](Tutorials/tutorial2_structured_jet.ipynb) and [GWFish](Tutorials/tutorial3_gwfish_joint_detections.ipynb) notebooks remain available. Install the relevant extras with `python -m pip install -e ".[plot,gw,fermi,notebooks]"`. The original NSBH grid scripts in `analysis/` use the `nsbh-analysis` extra.

For development install `".[inference,dev]"` and run `python -m pytest`.

## 🍉 Citation

If you use MAGGPY in your work, please cite:

> A. L. De Santis, S. Ronchini, F. Santoliquido and M. Branchesi,
> “Constraining binary neutron star population synthesis models using short gamma-ray burst data,”
> *Astronomy & Astrophysics*, 710, A388 (2026).
> https://doi.org/10.1051/0004-6361/202659597

Full citation metadata is available in [`CITATION.cff`](CITATION.cff). GitHub also provides a **Cite this repository** button on the repository page.

## 🍉 Questions and problems

If you find a bug, have trouble reproducing a result, or have a question about the package, please [open an issue](https://github.com/LudoDe/MAGGPY/issues).

## 🍉 License

MAGGPY is distributed under the [BSD 3-Clause License](LICENSE).
