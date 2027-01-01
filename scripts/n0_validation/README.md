# Lensing reconstruction noise against plancklens

Compares augr's full-sky `N_0(L)` with [plancklens](https://github.com/carronj/plancklens). The plancklens results are
stored in `data/`, and the tests `TestN0*AgainstPlancklens` in `tests/test_delensing.py` check augr against them, so
plancklens is needed only to regenerate them. The estimators and the TE difference are described in
[derivation.md](derivation.md).

| reference | noise | maps used up to | spectra stored up to |
|---|---|---|---|
| `n0_reference_litebird.npz` | `litebird_like` | 3000 | 3000 |
| `n0_reference_pico_l1000.npz` | `pico_like` | 1000 | 2000 |

The second one shows whether augr leaves out the modes above the limit. The first cannot: LiteBIRD's noise at ℓ = 3000
is so high that those modes have no weight.

| file | purpose | needs |
|---|---|---|
| `run_plancklens.py` | builds the input spectra with augr, runs plancklens, writes the reference | plancklens, augr |
| `compare.py` | ratio of augr to the reference, printed per range of L and plotted in `figures/` | the reference |
| `controlled_input_test.py` | flat- and full-sky TT noise for constant spectra, where a closed form exists | optionally plancklens |
| `l_sampling_convergence.py` | error from computing `N_0` on a sampled L grid, which sets the default grid | |

## Conventions

- The estimator's response uses unlensed spectra, its filters lensed spectra plus noise (Hu & Okamoto 2002).
- `N_0(L)` has the units of `C_L^φφ`.
- augr combines the estimators by inverse variance, ignoring correlations between them (Hu & Okamoto 2002, Eq. 22).
  plancklens's `p_p` and `p` are joint estimators and have lower noise, so the combinations are not compared.
- plancklens needs its filters and weights set to zero below the minimum multipole. Otherwise the monopole and dipole
  enter the response and the low-L noise comes out far too small. `run_plancklens.py` does this.

## Regenerating the references

plancklens is installed from GitHub, in an environment of its own, from the root of the repository:

```bash
conda create -n n0val python=3.12 && conda activate n0val
pip install -e .
pip install "git+https://github.com/carronj/plancklens.git"
python scripts/n0_validation/run_plancklens.py      # writes n0_reference_litebird.npz next to the script

pixi run python scripts/n0_validation/compare.py    # in the augr environment
cp scripts/n0_validation/n0_reference_litebird.npz data/

python scripts/n0_validation/run_plancklens.py --instrument pico_like --lmax-ivf 1000 --lmax-spectra 2000 \
    --n-L 40 --out data/n0_reference_pico_l1000.npz

pixi run pytest tests/test_delensing.py -k AgainstPlancklens
```

The names of plancklens's estimators have changed between versions. If one is not found, look for `qe_key` in its source.
