# MAGGPY

<img src="https://raw.githubusercontent.com/LudoDe/MAGGPY/main/LOGO.png"
     alt="MAGGPY logo" width="160">

<p align="center">
  <b>Multimessenger Astronomy for GRBs and Gravitational Waves in Python</b>
</p>

[![PyPI version](https://img.shields.io/pypi/v/maggpy)](https://pypi.org/project/maggpy/)
[![CI](https://github.com/LudoDe/MAGGPY/actions/workflows/ci.yml/badge.svg?branch=population-sampler)](https://github.com/LudoDe/MAGGPY/actions/workflows/ci.yml)

MAGGPY infers short gamma-ray burst populations from the Fermi/GBM catalogue and simulates detections. See the [NSBH analysis](#nsbh-analysis) for the 64-population grid or the [population sampler](Tutorials/population_sampler.ipynb) for a single model.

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

## NSBH analysis

Install with `python -m pip install -e ".[nsbh-analysis,notebooks]"` in the checkout. The GWTC-6.0 draws are included. Keep the same `GEOMETRY` and `RUN` in the three notebooks.

1. [Run NESSAI](analysis/NSBH_nessai_runs.ipynb) with `RUN = "compatible"` for the 20 GW-selected populations. The default midpoint run uses 320 live points and `stopping=0.1`. The last cell fits only the other 44 populations for Figure 2, using the settings saved in the compatible run. Skip this cell if you only need the selected sample.
2. [Make the paper figures](analysis/NSBH_nessai_plots.ipynb). The local-rate plane uses all 64 MRDs and fits an 88 mm column. The remaining figures use 180 mm. Figure 2 requires joint fits for all 64 populations and is skipped until these are available. The angle comparison uses only compatible models. Set `GREY_ERRORS` for lighter error bars, `SHOW_ERRORS` for visibility and `SHOW_QCBSE_INTERVALS` for QCBSE intervals.
3. [Scan μ versus cap](analysis/NSBH_mu_vs_cap.ipynb). The default example is QCBSE with $\alpha_{\rm CE}=5$. Change `EXAMPLE` to select another fitted population. Figures 5 and 6 use the same draws across a grid of 151 caps from 25° to 10° and 46 BNS jet fractions from 0.1 to 1. Set `FRACTIONS` to change the map. The original population-wide truncation check remains available with `CHECK_GRID`.

For a short run choose `"pilot"`. For BNS-only and joint fits for all 64 populations choose `"grid"`. Each population has three BNS-only cases and six joint cases. BNS jet fractions are 0.1, 0.5 and 1. NSBH uses the DD2 or SFHo uniform-spin MRD and a jet fraction of 1. Each fitted angle has a uniform 1–25° prior. Each group of three fractions shares a NESSAI run via `fit_grid`. A case below the ESS threshold gets an independent fit. Rerunning skips completed files. Keep the same input data when resuming.

Results go to `nsbh_gwtc6_results/runs/<RUN>/<GEOMETRY>/`. The complementary joint fits go to `runs/remaining/<GEOMETRY>/`. For historical fits set `RUN = "archive"` in steps 2 and 3. This reads `nsbh_gwtc6_results/posteriors/{bns,joint}_{320,base}/`, preferring refinements except for the two-EOS corners. Fresh runs never fall back to the archive.

### Count tension

The saved fits initialize a Gaussian mixture over the spectral parameters, log effective BNS beaming fraction and, for joint fits, NSBH angle. Pilot draws cover smaller caps. Each fresh draw is folded once using the current GBM likelihood. For each BNS jet fraction the scan inverts the beaming relation, applies the Jacobian for a uniform angle prior and restricts both fitted angles to the cap. The lower bound stays at 1°. For midpoint geometry the cap limits the midpoint of the ±6° distribution.

The plotted count is the weighted posterior mean of $\mu$. The signed statistic is $T=(N-\mathrm{E}[\mu])/\sqrt{N+\mathrm{Var}(\mu)}$. Positive values mean too few expected triggers. This is a descriptive check since the same catalogue enters the fit. Weak cells get a second importance pass. The notebook leaves gaps and grey cells below the ESS threshold (default 30). Inspect the CSVs and check sensitivity to the seed and sample size before interpreting boundaries.

### GWTC-6.0 rates

The analysis reads `nsbh_gwtc6_results/gwtc6_rate_draws.csv` directly. Only to regenerate the file, use the [LVK release](https://zenodo.org/records/25102420) in an isolated environment from the repository root.

```bash
uv run --no-project --python 3.12 --with 'numpy>=2' --with pandas --with scipy \
  --with popsummary --with gwpopulation==1.4.0 --with gwtc6-population-models==1.0.0 \
  python analysis/gwtc6_rates.py nsbh_gwtc6_results/lvk_release \
  nsbh_gwtc6_results/gwtc6_rate_draws.csv --download
```

The 90% highest-density region mixes Default CBC-6 and PixelPop equally. The KDE uses log rates with 1.25 times Scott’s bandwidth. The threshold is computed in linear rates, with the same density used for plotting and membership. Use `selection(DATA, RESULTS, smoothing=1)` for the original bandwidth. The comparison uses the first BNS and **uncut** NSBH rates at redshift 0.01. Parameter error bars remain central 68% intervals.

### Earlier analyses

The structured-jet and MCMC implementations are deprecated on this branch. For the original tutorials and their dependencies, use [the previous checkout](https://github.com/LudoDe/MAGGPY/tree/715b9f696d25ec74d8aceab1233e29f4fbd064a5). For development install `".[nsbh-analysis,dev]"` and run `python -m pytest`.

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
