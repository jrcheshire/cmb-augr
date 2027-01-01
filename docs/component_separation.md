# Component separation

Simulate a multi-frequency sky, clean it at the map level, and forecast r from what remains. The
cleaning is differentiable in the noise and the beams. Needs the `compsep` extra, and `masking` for the
cut sky.

## In one call

```python
from augr.cleaning import nilc_cleaner
from augr.pipeline import ForecastConfig, run_forecast

config = ForecastConfig(
    freqs_ghz=(30.0, 44.0, 95.0, 150.0, 280.0),
    beam_fwhm_arcmin=(72.0, 52.0, 28.0, 20.0, 12.0),
    w_inv=(2.0e-6, 1.2e-6, 5.0e-7, 5.0e-7, 1.5e-6),    # polarization noise power, μK² sr
    cleaner=nilc_cleaner(),
    nside=64, lmax=128, ell_max=120,
    fg_model="d1s1",                                   # None: no foregrounds
    seed=0,
)
result = run_forecast(config)
print(result.sigma_r_baseline, result.delta_r)         # residual ignored in the fit: error and bias
print(result.sigma_r_gauss)                            # residual amplitude marginalized
```

`ForecastConfig.from_instrument(inst, cleaner, nside=..., lmax=...)` takes frequencies, beams, noise and
bandpasses from an `Instrument`. The result is the `ForecastResult` described in
[forecasting.md](forecasting.md#after-component-separation).

`clean_sky(config)` stops after the cleaning and returns the maps and spectra;
`forecast_cleaned(cleaned, config)` does the rest.

This path covers the full sky and scales the errors by `1/f_sky`. Without a mask that would count the
depth of a partial survey but not its foregrounds, so `f_sky < 1` raises unless
`allow_scalar_fsky_without_mask=True`. For a real mask see [cut_sky.md](cut_sky.md).

## Cleaners

| | needs | removes |
|---|---|---|
| `nilc_cleaner()` | nothing but the maps | whatever varies between bands, by minimum variance in needlet space |
| `cmilc_cleaner(freqs, moments=...)` | band centres, foreground SEDs | the same, with chosen foreground spectra nulled exactly |

Both bring all bands to the finest beam, split them into needlet bands, and combine them with weights
that preserve the CMB. cMILC (Remazeilles, Rotti & Chluba 2021, arXiv:2006.08628) also nulls dust,
synchrotron and the derivatives of their spectra: `CMILC06_MOMENTS` the two spectra and ∂/∂β_dust,
`CMILC08_MOMENTS` (default) also ∂/∂β_sync and ∂/∂T_dust. Each nulled spectrum costs noise and one band's
worth of freedom. Needlet bands with too few channels drop the last moments of the list first.

Options common to both:

- `clean_e=True` also cleans E modes, as the masked Wiener filter requires.
- `needlet_peaks` sets the needlet bands; the default is six, peaking at 8, 16, ... `lmax`.
- `beam_band_limit=0.1` leaves a channel out of needlet bands where its beam is less than a tenth of the
  common one.
- `localization_fwhm_arcmin` lets the weights vary over the sky.

**Weights fitted to the data remove some CMB by chance**: a fraction `(n_bands − 1)/N_modes` of it, per
needlet band. A small patch contains very few large-scale modes. With a localization, also set
`localization_min_modes`, which enlarges the patch per needlet band until it holds that many; otherwise
augr warns. Localized weights lower the noise and can raise the foreground residual, so compare the total
error.

A cleaner is any function `(band_qu, beams, *, lmax, nside)` whose result satisfies
`augr.cleaning.CleanerResult`: the cleaned map, plus `project`, which applies the same weights to other
maps.

## The residual template

Fitting an amplitude `A_res` needs a template of the residual foregrounds:

- `ResidualTemplateSource.ORACLE` (default) passes the true simulated foregrounds through the cleaner's
  weights. Only a simulation can do this.
- `ResidualTemplateSource.GNILC` estimates the foregrounds from the maps with GNILC (Remazeilles+ 2011),
  as an analysis of real data would, following Carones 2025 (arXiv:2510.20785).

`gnilc.gnilc_residual_template` offers more control:

- **`selection`** decides how many foreground modes are kept. `"aic"` (default) counts them, so the
  template jumps as the noise changes. `"smooth"` is differentiable; use it for gradients with localized
  weights.
- **`deproject_cmb`** removes the CMB from the foreground estimate. It is on by default with `"smooth"` and
  off with `"aic"`. Without it roughly half of the CMB B-mode power enters the template, which then
  **absorbs part of r**: with a PICO-like instrument and r = 0.01, fits came out 10 to 90% low, and about
  unbiased with it. It needs more bands than foreground modes, and raises otherwise (4 bands are too few).
- **`m_bias`** keeps extra modes beyond the criterion. The default of 1 is needed for the template to
  follow the true residual.

It does not remove the foreground bias that exists at r = 0.

## Simulated skies

`compsep_sims.generate_band_sky` draws the CMB and adds PySM foregrounds; `assemble_band_maps` adds noise.

| `fg_model` | dust | synchrotron | |
|---|---|---|---|
| `d1s1` | uniform-sky templates | | the simplest |
| `d10s5` | spectral parameters that vary over the sky | varying index | |
| `d10s6`, `d11s6` | `d11`: random small scales | random small scales | a new sky per seed |
| `d12s7` | six layers along the line of sight | index and curvature | the hardest to clean |
| `d10s5a2`, `d12s7a2` | | | with anomalous microwave emission |
| `d1s1a2co3`, `d12s7a2co3` | | | with anomalous microwave emission and CO lines |

- Skies with CO need a finite bandpass in every band, and raise for a monochromatic one.
- **Random foregrounds need `fg_seed_offset`** in `make_cutsky_mc_context`. Without it their small scales
  reuse the random numbers of the CMB.
- The lensing B modes are a Gaussian field with the right spectrum.
- Simulation `s` draws B from seed `s`, E from `s + 1` and the tensor part from `s + 2`. With consecutive seeds, the E modes of
  one simulation and the B modes of the next therefore share random numbers.
- Noise can follow a hit map (`hit_map=`, see [scan_strategy.md](scan_strategy.md)) and have a 1/f
  spectrum (`knee_ell`, `alpha_knee` of `assemble_band_maps`).
- PySM downloads its templates on first use.

## Using an external pipeline

`scripts/broom_residual_template.py` runs the NILC and GNILC of
[BROOM](https://github.com/alecarones/broom) on simulations, with the noise debiasing of Carones 2025,
Eq. 3.7, and writes the noise and residual spectra to `data/broom_outputs/`.
`scripts/validate_carones.py` reads them and runs the forecast. Any other pipeline's spectra can go
straight into [`forecast_from_spectra`](forecasting.md#after-component-separation).
