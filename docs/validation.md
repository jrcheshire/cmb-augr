# Validation

What each part of augr is compared with, and how closely it agrees. "Gate" is the tolerance of the test.
Tolerances are not loosened to make a test pass.

## Fisher matrix

| check | reference | agreement | gate | test |
|---|---|---|---|---|
| channel-space formula | explicit bandpower covariance, well-conditioned case | 2e-12 | 1e-9 | `test_fisher_trace.py` |
| ℓ = 2 bin of PICO's 21 channels | 50-digit arithmetic | 5e-7 | | `test_fisher_trace.py` |
| `sigma_r_from_channels` | `FisherForecast` | | 1e-6 | `test_fisher_stability.py` |
| compiled against uncompiled σ(r), PICO | | | 1e-4 | `test_fisher_stability.py` |
| gradient of σ(r) | finite differences | same direction to 1e-6 | | `test_fisher_stability.py` |
| `pico_like` map depths | Hanany+ 2019, Table 3.2 | 4% per band, 0.605 against 0.612 μK·arcmin combined | | `test_config.py` |

`scripts/validate_pico.py` compares σ(r) with PICO's published forecasts and lists the differences in
assumptions. `scripts/validate_bk.py` follows σ(r) as BICEP/Keck data accumulated from 2013 to 2018.

## Delensing

Reference: plancklens, for the noise of `litebird_like` with maps used up to ℓ = 3000, and of `pico_like` up to
ℓ = 1000, where the maps are still signal-dominated at the limit (`data/n0_reference_*.npz`; to regenerate them, see
`scripts/n0_validation/README.md`).

| quantity, full sky | agreement | gate |
|---|---|---|
| TT, EE, EB, TB reconstruction noise, LiteBIRD, L = 10–2000 | about 1e-6 | 1e-3 |
| the same, PICO with maps to ℓ = 1000, L = 2–1000 | 6e-6 | 2e-5 |
| TE reconstruction noise, LiteBIRD, L = 10–1800 | 0 to 2.35% lower | 3e-2 |
| JAX against numpy implementation | | 1e-6 |
| residual from the kernel against CAMB's lensed BB, ℓ = 5, 10, 20 | | 1.5% |
| sampled against complete L grid: residual and derivative | | 5e-4 (study, not a test) |

TE differs because augr weights it for minimum variance with the TE spectrum in the filter and plancklens does
not, so augr's noise must be the lower one. TE carries 1 to 2% of the combined weight, and the effect on the
combined noise is below 0.1%. Derivations: `scripts/n0_validation/derivation.md`.

The Wigner 3j symbols agree with exact rational values (sympy) and with pywigxjpf to 1e-13 or better at
multipoles up to 3000 (`test_wigner.py`, `test_delensing.py`).

## Component separation

| check | agreement | test |
|---|---|---|
| harmonic transforms against healpy; jht against ducc0 | | `test_sht.py` |
| cMILC: CMB preserved, chosen spectra nulled | 1e-12 | `test_cmilc.py` |
| CMB lost to chance correlations against the predicted fraction | 15% | `test_band_localization.py` |
| GNILC with the CMB removed against BROOM's formula | 1e-9 | `test_gnilc_core.py` |
| bandpass-integrated CO lines against PySM | 4e-16 | `test_compsep_sims.py` |
| gradients against finite differences | 1e-5 to 2e-2 | `test_compsep_sims.py`, `test_cmilc.py`, `test_gnilc.py` |

**Carones 2025** (arXiv:2510.20785), LiteBIRD, NILC on the `d1s1` sky, 60% of the sky, r = 0.004, lensing
amplitude fixed: augr gives σ(r) = 1.37e-3 from BROOM's spectra, against the published 1.3e-3.
`scripts/validate_carones.py` does not use exactly these assumptions: it leaves the lensing amplitude free, and by
default takes r = 0.

## Cut sky

| check | agreement | gate | test |
|---|---|---|---|
| MASTER coupling matrix, JAX against NaMaster | 1.3e-15 | 1e-11 | `test_pseudo_cl_jax.py` |
| MASTER window functions, JAX against NaMaster | 2e-15 | 1e-10 | `test_pseudo_cl_jax.py` |
| MASTER recovery of an input B spectrum, average over bins | 0.998–0.999 | | `test_pseudo_cl.py` |
| dense Wiener solution against conjugate gradients | 4e-12 | 1e-10 | `test_masking.py` |
| mean Wiener spectrum against the exact response | χ² per degree of freedom 1.07 | < 2 | `test_masking.py` |

## Likelihoods

`test_likelihood_*.py` check that sampling the Gaussian likelihood reproduces the Fisher error, and that the
Hamimeche-Lewis one peaks at the input. `scripts/validate_hl_coverage.py` and `validate_hl_coverage_mc.py` measure
how often the intervals contain the true r.

## Scan strategy

| check | agreement | reference |
|---|---|---|
| `h_k`, k = 1, 2, 4, LiteBIRD scan | 0.008 absolute | Falcons.jl, time-domain simulation |
| polarization angles, South Pole | 1e-10 | BICEP/Keck MATLAB routine |

For a Planck-like scan the agreement holds away from the ecliptic poles. At the poles the simulated scan repeats
itself and the long-term average does not apply. Scripts: `scripts/falcons_validation/`.

## Not checked

- The in-house NILC and cMILC have not been compared with another code on the same maps.
- NaMaster and masked-Wiener results are tested separately, not against each other.
