# Delensing

Lensing turns E modes into B modes and sets a floor for sensitive instruments. augr can treat the
removal of that floor in two ways:

- **An amplitude**: `A_lens` in the fiducial parameters, 1 for no delensing. Fast, and right when the
  efficiency is known from elsewhere.
- **Self-consistently**: reconstruct the lensing potential from the instrument's own noise, and use the
  B-mode power that remains.

## Self-consistent delensing

```python
from augr.config import DEFAULT_FIXED, DEFAULT_PRIORS, FIDUCIAL_BK15, pico_like
from augr.delensing import iterate_delensing, load_lensing_spectra
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.instrument import combined_noise_nl
from augr.signal import SignalModel
from augr.spectra import CMBSpectra

inst = pico_like()
spectra = load_lensing_spectra()
nl_pol = combined_noise_nl(inst, spectra.ells, "BB")
nl_tt = combined_noise_nl(inst, spectra.ells, "TT")

res = iterate_delensing(spectra, nl_tt, nl_pol, nl_pol, l_max_qe=1000, L_max=1000)
print(res.A_lens_eff)                       # remaining fraction of the lensing power

signal = SignalModel(inst, GaussianForegroundModel(), CMBSpectra(),
                     delensed_bb=res.cl_bb_res, delensed_bb_ells=res.ls)
fiducial = {k: v for k, v in FIDUCIAL_BK15.items() if k != "A_lens"}
ff = FisherForecast(signal, inst, fiducial, priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)
print(ff.sigma("r"))
```

Each iteration

1. computes the reconstruction noise `N_0(L)` of the TT, TE, EE, EB and TB quadratic estimators
   (Hu & Okamoto 2002, Okamoto & Hu 2003) and combines them by inverse variance;
2. forms the B-mode power left after subtracting the Wiener-filtered lensing template
   (Smith+ 2012, arXiv:1010.0048, Eq. 12);
3. uses that lower B-mode power in the filters of the next iteration, at every multipole they use.

The noise spectra are functions on `spectra.ells` with the beam divided out. By default the residual is
returned on ℓ = 2 to 300, matching `SignalModel`; for a larger `ell_max`, pass a wider `ls`.

`l_max_qe` is the largest multipole of the maps used for the reconstruction. For a sensitive instrument
with a small beam, results are not converged at 1000, and large apertures gain from multipoles up to
3000 or more: check the value that matters to you at two settings. It limits both maps of the TT and TE estimators, but
one B- or E-mode leg of the full-sky EE, EB and TB estimators is not cut, and the flat-sky lensing template uses all
E modes.

## Flat-sky and full-sky

| | flat sky (`fullsky=False`) | full sky (`fullsky=True`) |
|---|---|---|
| geometry | Gauss-Legendre integral over the azimuth | Wigner 3j symbols |
| accuracy | wrong by `(L+1)²/L²` at the lowest L | exact |
| default in | `iterate_delensing` | `delens_residual_bb`, and the optimization functions |

Use the full sky for a satellite, where the lowest multipoles matter most. The `N_0` of each estimator is
evaluated at every L below 20 and at 100 to 130 larger values, then interpolated (`n_L_sample="auto"`);
`None` evaluates every L. The sampling changes the residual amplitude and its derivatives by less than
5e-4.

The full-sky calculation has two implementations that agree to 1e-6. `backend="numpy"` uses a pool of
processes (`AUGR_DELENS_WORKERS`). `backend="jax"` can be differentiated and run on a GPU. Runtimes,
memory and how to spread either over cores: [performance.md](performance.md).

## Estimator options

- `compute_n0_tt`, `_te`, `_ee`, `_eb`, `_tb` and `compute_n0_mv` give the reconstruction noise alone.
- `te_filter` of `compute_n0_te`: keep the default, `"ho02_exact"` (Hu & Okamoto 2002, Eq. 13).
  `"strict_diagonal"` leaves the TE spectrum out of the filter, as plancklens does, and exists for
  comparison with it. `"ho02_diag_approx"` can give a negative variance and exists only to reproduce old
  results.

Comparisons with plancklens: [validation.md](validation.md#delensing).

## In a design gradient

`delens_residual_bb(spectra, nl_tt, nl_ee, nl_bb, ...)` returns the residual spectrum and is differentiable
in the noise. The optimization functions use it so that a design is credited with the delensing it can
achieve: [optimization.md](optimization.md#delensing-that-follows-the-design).
