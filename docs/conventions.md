# Conventions

Units, parameter names, binning, noise and sky-fraction definitions. Everything in augr follows
these unless a docstring says otherwise.

## Units

- Temperatures and maps are in μK, CMB thermodynamic units. Spectra are `C_ℓ` in μK² (not `D_ℓ`).
- Frequencies are in GHz, beams are FWHM in arcminutes, apertures in metres, angles in degrees.
- NETs are μK√s **per detector, in temperature**. The √2 to polarization is applied inside the noise
  calculation, not by the caller.
- White-noise power `w_inv` is in μK² sr: the polarization noise `N_ℓ` of the map before the beam is
  divided out. A map depth in μK·arcmin is `sqrt(w_inv) * 180 * 60 / π`. It is a noise power despite
  its name; do not invert it.

## Parameters

Parameters are passed as dictionaries keyed by name. Fiducial values are in `augr.config`.

| name | fiducial | meaning |
|---|---|---|
| `r` | 0 | tensor-to-scalar ratio |
| `A_lens` | 1 | lensing B-mode amplitude; absent when a delensed spectrum is supplied |
| `A_dust` | 4.7 | dust `D_ℓ^BB` at 353 GHz and ℓ = 80 [μK²] |
| `beta_dust`, `T_dust` | 1.6, 19.6 K | dust modified-blackbody index and temperature |
| `alpha_dust` | −0.58 | dust power law in ℓ |
| `A_sync` | 1.5 | synchrotron `D_ℓ^BB` at 23 GHz and ℓ = 80 [μK²] |
| `beta_sync` | −3.1 | synchrotron index, Rayleigh-Jeans units |
| `alpha_sync` | −0.6 | synchrotron power law in ℓ |
| `epsilon` | 0 | dust-synchrotron correlation |
| `Delta_dust` | 0 | dust frequency decorrelation |
| `A_res` | 1 | amplitude of a residual-foreground template; used only with that model |

`FIDUCIAL_BK15` holds these; the foreground values are the BK15 maximum-likelihood ones.
`FIDUCIAL_MOMENT` adds `c_sync`, `Delta_sync` and the moment amplitudes `omega_d_beta`, `omega_d_T`,
`omega_d_betaT`, `omega_s_beta`, `omega_s_c`, `omega_s_betac`, all zero
([foregrounds.md](foregrounds.md#moment-expansion)).

- The parameter vector is `SignalModel.parameter_names`: `r`, then `A_lens` if present, then the
  foreground model's parameters. Dictionary entries a model does not use are ignored.
- **Priors** are 1σ Gaussian widths added to the diagonal of the Fisher matrix.
  `DEFAULT_PRIORS` is 0.11 on `beta_dust` and 0.3 on `beta_sync`.
- **Fixed parameters** are removed before inversion. `DEFAULT_FIXED` is `["T_dust"]`.

## Binning and the data vector

`SignalModel(ell_min=2, ell_max=300, delta_ell=35, ell_per_bin_below=30)` uses one bin per multipole
below `ell_per_bin_below` and bins of width `delta_ell` above. Bin edges are inclusive, and the last
bin ends at `ell_max`, so it can be narrow.

The data vector runs over cross-spectra slowest and bins fastest: the spectrum of channels `(i, j)`,
`i ≤ j`, occupies `SignalModel.spectrum_slice(i, j)`.

The built-in `CMBSpectra` covers ℓ = 2 to 500 and returns **zero** above. Keep `ell_max ≤ 500`, or
load your own files. The reionization bump (ℓ ≲ 10) carries much of the constraint for a satellite;
use `ell_min=30` or so for a ground-based instrument.

## Noise

One channel's B-mode noise is

    N_ℓ = w_inv / B_ℓ² · [1 + (ℓ_knee/ℓ)^α]
    w_inv = 2 NET² · 4π f_sky / (N_det · η · t_mission)

with η the product of the `ScalarEfficiency` factors. Temperature noise is half of this, and noise is
uncorrelated between channels.

**Every noise spectrum passed to augr must have the beam divided out**, because the signal side
carries no beam. `instrument.deconvolve_noise_bb` converts a beam-convolved one.

## Sky fraction

Two different quantities are often called f_sky:

- **Depth**: the sky the integration time is spread over. It sets `w_inv`.
- **Mode count**: the sky kept in the analysis. It sets the number of modes,
  `ν_b = f_sky Σ(2ℓ+1)`.

`Instrument.f_sky` is used for both. A satellite that surveys the whole sky and is analysed on a mask
has depth fraction 1 and a smaller mode fraction: pass `depth_f_sky=1.0` to the functions in
`augr.optimize` and `augr.eig`, which separate the two.

For an apodized mask `w` the effective mode fraction is `⟨w²⟩²/⟨w⁴⟩`
(`augr.pseudo_cl.MaskMoments.f_sky_eff`), not the mean of the mask.

## Maps and harmonic coefficients

- HEALPix, RING ordering, Galactic coordinates. Q and U follow the HEALPix (COSMO) sign convention;
  negate U for IAU.
- Multi-band maps have shape `(n_band, 2, npix)`, the second axis being Q, U.
- Harmonic coefficients use healpy's triangular packing.

## Code conventions

- Instruments, designs and spectra are frozen dataclasses. Build a new one (`dataclasses.replace`)
  instead of changing one.
- Arguments that set shapes or select a code path (`nside`, `lmax`, iteration counts, `fullsky`,
  `remat`) must be ordinary Python values under `jax.jit`, not traced ones.
