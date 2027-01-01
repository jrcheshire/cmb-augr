# Crosslinking against Falcons.jl

Compares the year-averaged spin coefficients `h_k` of `augr.crosslinks` with the time-domain scan simulator
[Falcons.jl](https://github.com/yusuke-takase/Falcons.jl) (Takase 2025, arXiv:2503.03176). The formula, its derivation
and the results are in [derivation_and_lit_search.md](derivation_and_lit_search.md).

| file | purpose |
|---|---|
| `validate_hk.jl`, `validate_hk_planck.jl` | run Falcons.jl for a LiteBIRD-like and a Planck-like scan; write FITS maps |
| `compare_yearavg.py` | the closed form against the Falcons.jl maps, in rings of ecliptic latitude |
| `mc_truth.py` | the closed form against random scan phases, without a time stream |
| `compare_hk_to_envelope.py` | a simpler single-precession formula against the same maps; it does not agree, which is why the year average is needed |
| `plot_hitmaps.py` | hit maps from Falcons.jl |

The Python scripts carry their own implementation of the formula. `tests/test_crosslinks.py` ties `augr.crosslinks` to
the values found here.

## Running

Julia (1.10 or later) is not part of the pixi environment.

```bash
cd scripts/falcons_validation
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. validate_hk.jl              # about 10 minutes
julia --project=. validate_hk_planck.jl
cd ../..
pixi run python scripts/falcons_validation/compare_yearavg.py
pixi run python scripts/falcons_validation/plot_hitmaps.py
```

Outputs go to `data/falcons_validation/`. Figures and metadata are tracked; the FITS maps are not.
