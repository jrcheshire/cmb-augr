# Instruments

An `Instrument` is a tuple of `Channel`s plus a mission duration and a sky fraction. It can come from
a preset, from a physical telescope design, or from your own numbers. Noise definitions are in
[conventions.md](conventions.md#noise).

## Channels

```python
from augr.instrument import Channel, Instrument

inst = Instrument(
    channels=(
        Channel(nu_ghz=95.0, n_detectors=2000, net_per_detector=40.0, beam_fwhm_arcmin=20.0),
        Channel(nu_ghz=150.0, n_detectors=4000, net_per_detector=38.0, beam_fwhm_arcmin=13.0,
                knee_ell=20.0, alpha_knee=2.0),
        Channel(nu_ghz=280.0, n_detectors=2000, net_per_detector=70.0, beam_fwhm_arcmin=7.0),
    ),
    mission_duration_years=4.0,
    f_sky=0.7,
)
```

`n_detectors` counts single-polarization detectors. Each channel has its own `ScalarEfficiency`, whose
factors multiply the integration time:

| preset | yield | observing | data cuts | cosmic rays | polarization | total |
|---|---|---|---|---|---|---|
| `L2_EFFICIENCY` (default) | 0.85 | 0.85 | 0.90 | 0.97 | 0.95 | 0.60 |
| `IDEALIZED_EFFICIENCY` | 0.85 | 0.95 | 0.90 | 0.97 | 0.95 | 0.67 |
| `PICO_EFFICIENCY` | 0.90 | 0.95 | 1 | 1 | 1 | 0.86 |
| `GROUND_EFFICIENCY` | 0.80 | 0.25 | 0.80 | 1 | 0.90 | 0.14 |

`noise_nl(channel, ells, years, f_sky)` is one channel's noise, `combined_noise_nl(inst, ells, "BB")`
the inverse-variance combination (`"TT"` for temperature).

## Presets

From `augr.config`, with the channel values of the cited publications:

| preset | bands | detectors | years | f_sky | source |
|---|---|---|---|---|---|
| `pico_like(aperture_m=1.4)` | 21, 21–799 GHz | 12,996 | 5 | 0.7 | Hanany+ 2019, Table 3.2 |
| `litebird_like()` | 15, 40–402 GHz | 4,508 | 3 | 0.7 | LiteBIRD 2023 |
| `so_like()` | 6, 27–280 GHz | 20,972 | 5 | 0.4 | Simons Observatory 2019, Table 1, LAT baseline |
| `cmbs4_like()` | 7, 30–270 GHz | 343,480 | 7 | 0.4 | approximate wide survey, see below |
| `simple_probe()` | 6, 30–500 GHz | 312 | 5 | 0.7 | none: a small instrument for tests |

- `pico_like` uses PICO's array NETs and efficiencies, and reproduces its published polarization depths
  (0.61 μK·arcmin combined) when the time is spread over the full sky. `aperture_m` scales the beams
  only.
- `litebird_like` has 22 channels, because detector groups with different beams at one frequency are
  separate channels.
- `so_like` is the large telescope's wide survey. The small telescopes, which target r, are not included.
- `cmbs4_like` has approximate depths that are not taken from a published table. Use it for rough comparisons only.
- The two ground-based presets have no 1/f noise; use `ell_min=30` or set `knee_ell`.

`cleaned_map_instrument(f_sky)` is a placeholder for a single component-separated map, whose noise
must be supplied ([forecasting.md](forecasting.md#after-component-separation)).

## Telescope designs

`augr.telescope` derives the channels from optics, focal plane and temperatures:

```python
from augr.telescope import (
    BandSpec, FocalPlaneSpec, PixelGroup, TelescopeDesign, ThermalSpec, to_instrument,
)
from augr.config import galactic_extra_loading

gal = galactic_extra_loading()
design = TelescopeDesign(
    focal_plane=FocalPlaneSpec(aperture_m=1.5, f_number=2.0, fp_diameter_m=0.4),
    thermal=ThermalSpec(T_telescope_K=4.0, emissivity=0.01, eta_optical=0.35),
    pixel_groups=(
        PixelGroup(bands=(BandSpec(85.0, extra_loading=gal), BandSpec(150.0, extra_loading=gal)),
                   area_fraction=0.6),
        PixelGroup(bands=(BandSpec(220.0, extra_loading=gal), BandSpec(340.0, extra_loading=gal)),
                   area_fraction=0.4),
    ),
    mission_duration_years=5.0,
    f_sky=0.7,
)
inst = to_instrument(design)
```

- **Beams** are diffraction limited, FWHM = 1.22 λ/D.
- **Detectors**: one feedhorn of diameter 2Fλ per pixel, λ being that of the lowest band in the group,
  hexagonally packed at 80% of ideal into the group's share of the focal plane. Each horn has two
  detectors per band. Area fractions must sum to 1.
- **NET** is photon noise for a single-mode detector: shot noise and photon bunching from the CMB,
  the telescope (`T_telescope_K`, `emissivity`), any further emitting stages
  (`ThermalSpec.extra_stages`), and `extra_loading`.

| design | aperture | focal ratio | focal plane | bands | optical efficiency |
|---|---|---|---|---|---|
| `probe_design(aperture_m=1.5)` | 1.5 m | f/2 | 0.4 m | 6, 30–340 GHz | 0.35 |
| `flagship_design()` | 3.0 m | f/2 | 0.6 m | 8, 30–500 GHz | 0.35 |
| `probe_idealized()` | 1.5 m | f/1.42 | 0.605 m | 12, 30–400 GHz | 0.50 |
| `flagship_idealized()` | 3.0 m | f/1.42 | 0.8 m | 16, 25–550 GHz | 0.50 |

The first two are deliberately conservative. The idealized ones take PICO's assumptions for
everything the choice of feedhorns does not fix, and are meant for comparison with PICO.

## Optical loading

`BandSpec.extra_loading` is a function of frequency in Hz that returns a photon occupation number,
added to the CMB's before the optical efficiency. It must be written with `jax.numpy` if the design is
to be differentiated.

`galactic_extra_loading()` gives the mean total-intensity dust and synchrotron emission outside the
Planck GAL070 mask (`config.GALACTIC_LOADING`; regenerate with
`scripts/calibrate_galactic_loading.py`). Its cost in NET is negligible below 300 GHz, about 3% at
615 GHz, and dominates above about 700 GHz. `probe_design` and `flagship_design` include it unless
`galactic_loading=False`. The idealized designs and the published presets do not.

Atmospheric loading for a ground or balloon instrument goes in the same way:

```python
import jax.numpy as jnp

def atmosphere(nu_hz, T_atm=25.0):
    x = 4.799e-11 * nu_hz / T_atm          # h nu / k T
    return 1.0 / jnp.expm1(x)

band = BandSpec(nu_ghz=90.0, extra_loading=atmosphere)
```

## Bandpasses

A channel is monochromatic unless it has a `fractional_bandwidth` (a top-hat) or an explicit
`Bandpass` (`augr.bandpass`: `tophat`, `smooth_tophat`, `from_profile`). Channels from `to_instrument`
carry the bandwidth of their `BandSpec`.

Bandpasses affect the simulated skies and the SEDs that cMILC removes
([component_separation.md](component_separation.md)). The analytic Fisher forecast evaluates
foregrounds at band centres. `Bandpass.smooth_tophat` is differentiable in centre and width.

## Cost

`augr.cost.CostModel` is a convex cost in aperture, detector count and mission length,
`base + a D^p + b N_det + c T`, for budget-constrained optimization. Its default coefficients are
placeholders that set the scale of a ~$1B mission; replace them with your own.
