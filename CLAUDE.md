# CLAUDE.md

Guidance for Claude Code (claude.ai/code) when working in this repository.

## What this is

`cmb-augr` (import name `augr`) is a JAX-native Fisher-forecasting pipeline
that goes from **physical telescope specs → per-channel noise → binned
cross-frequency BB data vector → Fisher matrix → marginalized σ(r)**, with
analytic Jacobians via `jax.jacfwd` and a differentiable σ(r) via
`jax.grad` for instrument optimization. The full chain is differentiable
end-to-end, so design parameters can be optimized directly.

```bash
pixi install                                # solve + install the locked conda + pypi env
pixi run test                               # fast pytest subset (slow tests deselected)
pixi run test-all                           # full pytest suite (includes slow)
pixi run validate-pico                      # reproduce the PICO sigma(r) cross-check
pixi run pytest tests/test_fisher.py -v     # single file
```

## Architecture

Knowing how the modules chain together matters more than any one file:

1. **`telescope.py` → `instrument.py`.** `probe_design()` /
   `flagship_design()` return a physical `TelescopeDesign` (aperture,
   f/#, focal plane, feedhorn packing, temperature, optical efficiency).
   `to_instrument(design)` derives a frozen `Instrument` (list of
   `Channel`s: frequency, NET, beam, n_det, efficiency).
   `combined_noise_nl(inst, ells, "BB")` yields the MV-combined noise
   spectrum. The `photon_noise_net` core models CMB + telescope graybody
   emission; per-band extra loading (galactic foregrounds at high ν,
   atmosphere for ground/balloon repurposings) attaches via the
   `extra_loading` callable on each `BandSpec` and is threaded through
   `to_instrument` automatically. **`augr.loading` supplies a
   physics-derived Galactic dust+synchrotron loading term** (occupation
   `n = I_ν c²/(2hν³)`; dust = τ_353-scaled GNILC MBB, sync = Commander
   power law), calibrated to the GAL070 science region in
   `config.GALACTIC_LOADING` (`scripts/calibrate_galactic_loading.py`).
   It is **default-ON** for the physical study designs (`probe_design`,
   `flagship_design`, and the packing forward `eig.physical_design_objective`
   — pass `galactic_loading=False` to disable), and **OFF** for the
   `_idealized` / `pico_like` presets so `validate_pico` still reproduces
   PICO. Negligible NET penalty at ν ≲ 300 GHz, ~3% at 615 GHz, dominant
   above ~700 GHz (dust overtakes the CMB Wien tail).
   Presets in `config.py`: `simple_probe`, `pico_like`,
   `litebird_like` (22 sub-array Channels per the LiteBIRD PTEP
   channel-specification table — each physical sub-array at a shared
   frequency is its own Channel so Fisher MV-combines them
   correctly), `so_like`, `cmbs4_like`, plus `_idealized` variants
   with PICO-style optics. A
   `deconvolve_noise_bb(noise, ells, fwhm_arcmin)` helper is available
   for users with beam-convolved noise who need the beam-deconvolved
   form required by the external-noise Fisher path.

2. **`foregrounds.py`.** Pluggable via structural `Protocol` — any
   class with `parameter_names` and `cl_bb(nu_i, nu_j, ells, params)`
   qualifies. Two built-ins: `GaussianForegroundModel` (BK15-style, 9
   params) and `MomentExpansionModel` (Chluba+ 2017, 17 params,
   reduces to Gaussian when moment amplitudes are zero). A
   `NullForegroundModel` is a no-op for the post-component-separation
   Fisher path. Default fiducials/priors/fixed-params sets live in
   `config.py` (`FIDUCIAL_BK15`, `FIDUCIAL_MOMENT`, `DEFAULT_PRIORS_*`,
   `DEFAULT_FIXED_*`).

3. **`spectra.py` + `signal.py`.** `CMBSpectra` loads CAMB templates
   from `augr/data/` (tensor r=1, lensing BB, unlensed TT/EE/TE/BB, φφ).
   `SignalModel(inst, fg_model, spectra, ell_min, ell_max, delta_ell,
   delensed_bb=None)` assembles the binned cross-frequency data vector
   D(params) and its Jacobian. Pass `delensed_bb=result.cl_bb_res` to
   use a self-consistent residual lensing spectrum instead of an
   `A_lens` multiplier. Pass `bandpower_window=W,
   bandpower_window_ells=...` to substitute a measured BPWF for the
   synthetic top-hat / Gaussian binning -- either a shared 2-D matrix
   (Phase 1) or a `{(i_ch, j_ch): W}` per-spectrum dict (Phase 2). See
   "Measured bandpower window functions" below.

4. **`covariance.py` → `fisher.py`.** `BandpowerCovariance` is the Knox
   formula across all frequency cross-spectra.
   `FisherForecast(signal, inst, fiducial, priors=..., fixed_params=...)`
   builds F = Jᵀ C⁻¹ J per bin, adds priors on the diagonal, and
   exposes `sigma(param)` (marginalized) and conditional constraints.
   `parameter_bias(ΔD)` and `bias_from_truth_model(signal_truth,
   fiducial_truth)` return the linear parameter bias
   `Δθ = (F + Λ)^{-1} · Jᵀ · C^{-1} · (D_truth - D_fit)` from a
   truth-vs-fit data-vector mismatch — used for forecasting Δr from
   unmodelled foreground complexity or any other un-fit ΔC_ℓ. Linear
   approximation; valid for |Δθ| ≲ few σ_θ. Standard derivation in
   Stompor+ 2016 (arXiv:1609.03807) and Amara & Refregier 2008
   (arXiv:0710.5171). `parameter_bias_iterative(ΔD, *, max_iter,
   tol, return_diagnostics)` / `bias_from_truth_model_iterative(...)`
   are Gauss-Newton refinements -- re-eval `J` and `F` at θ_k each
   iteration, covariance held at θ_fid (matches `sigma`'s convention).
   First step coincides with the linear formula; later steps clean up
   the O(δθ²) error when |Δθ| / σ is large. Convergence on
   `max_i |δθ_i / σ_i| < tol`; emits a `UserWarning` on max-iter
   exhaustion or non-finite step (no damping yet; if the truth sits
   outside the convergence basin of undamped Gauss-Newton, shrink ΔD
   or richen the fit model).
   Two solver paths. **Per-bin (default; synthetic top-hat / Gaussian
   binning):** the Knox block is the 4-point function of the bin's
   channel covariance M_b = S_b + N_b, so cond(Σ_b) = cond(M_b)² --
   ~1e28 at ℓ = 2 for PICO's 21 channels, beyond fp64. The per-bin path
   never forms Σ_b; it evaluates the exact identity
   `J_bᵀ Σ_b⁻¹ J_b = (ν_b/2) Tr[M_b⁻¹ ∂M_b M_b⁻¹ ∂M_b]` as a Gram
   matrix over a Cholesky factor of the diag-whitened M_b
   (`fisher._fisher_from_M_blocks`; bias RHS `_jt_cinv_d_from_M_blocks`;
   inputs from `covariance.bandpower_M_blocks[_from_noise]`). F is PSD
   by construction and needs only cond(M_b). **Full path** (measured
   BPWFs or `external_covariance`, where bins couple): prewhiten by
   ``D = sqrt(diag(cov))`` and ``jnp.linalg.solve`` the
   `(n_data, n_data)` system (`_fisher_from_full`), then
   ``0.5 * (F + F^T)``. ``optimize.sigma_r_from_channels`` and
   ``FisherForecast.sigma`` share the per-bin primitive, so they agree
   to fp64 precision at any allocation.

5. **`delensing.py` + `wigner.py`.** Optional self-consistent
   iterative QE delensing replacing the `A_lens` parameter.
   `load_lensing_spectra()` + `iterate_delensing(spec, nl_tt, nl_ee,
   nl_bb, fullsky=..., n_iter=...)` runs all 5 estimators (TT, TE, EE,
   EB, TB), MV-combines, Wiener-filters to get C_L^{φ,res}, applies
   the lensing kernel for residual C_ℓ^{BB}, and iterates. Flat-sky
   uses Gauss-Legendre quadrature (~2 min / 5 iter); full-sky uses
   Wigner-3j tables. Since issue #48 those tables are closed-form
   lookups (`augr/wigner_closed.py`, Kiddier & Gratton 2026: the (0,0,0)
   symbol from an O(lmax) `g(p)` table, the (0,-2,2) symbol from two
   shifted (0,0,0) symbols; the odd-J branch is derived in-house and
   gated against sympy/pywigxjpf) and the five N_0 estimators evaluate
   on a sampled L grid (`n_L_sample="auto"`, every L<20 plus
   `default_n_L_sample(L_max)` log-spaced points; `None` = every L, the
   old behaviour) -- see the runtime table in `README.md`. The numpy
   spin-2 production table stays on Schulten-Gordon (memory-bound as
   numpy elementwise work); `wigner3j_vectorized` refuses a grid that
   truncates any row's triangle, which is how the full-sky TE N_0 was
   ~20x too small at low L before #48.

   **Differentiable flat-sky delensing (issue #45, Stage 1).** The
   flat-sky path is `lax.scan` + `jnp` throughout, so it is a single
   `jax.jit` / `jax.grad` trace in the noise spectra. The pure core is
   `_delens_core(...)` (returns `(cl_bb_res, n0_mv, A_lens_eff,
   a_lens_history)` all as jnp); `iterate_delensing` is a thin wrapper
   that adds the host-side `DelensedSpectra` packaging (casts
   `A_lens_eff` to `float`, prints per-iteration `A_lens_eff` when
   `verbose`) — public API byte-identical. `delens_residual_bb(spectra,
   nl_tt, nl_ee, nl_bb, ...)` is the differentiable entry point the
   design forward consumes: close over `spectra` and the integer knobs
   (compile-time constants) and it is grad-traceable in the noise. jit
   gives ~2.2× over eager (FLOP-bound scan); one jitted grad solve is
   ~20 s at l_max_qe=1000 / ~90 s at l_max_qe=1500 on CPU.

   **Gradient checkpointing (`remat=`, default True).** The five N_0
   scans and the `lensing_kernel` scan run their bodies under
   `jax.checkpoint(..., prevent_cse=False)` via the `_scan` helper.
   Without it the reverse-mode tape is `O(l_max_qe² · n_phi)` — because
   `optimize._delens_from_combined_bb` ties `L_max` to `l_max_qe`, so a
   scan of length `l_max_qe` retains a dozen `(L_max, n_phi)`
   intermediates per step. Measured: 560 MB at l_max_qe=200 and 2.2 GB
   at 400 (exponent **1.994**), extrapolating to ~90 GB at the
   production 1000 — which is what `jax.grad` through
   `DelensCoupling.residual` actually allocated, and it OOM'd a 124 GB
   node at 1500 (217 GB single allocation). With `remat=True` the same
   tape is 2.79 MB / 4.30 MB (**200×** and **520×** smaller), and at
   full production config (n_phi=128, n_iter=5) grows at only
   ~0.033 MB per unit `l_max_qe`, i.e. **~134 MB at l_max_qe=4000**.
   Forward values are **bit-identical**; `jax.grad` moves by 1-2 ulp
   (3.4e-16 relative) from XLA re-fusing the recomputed forward, and
   `jax.jacfwd` is untouched. Cost is ~2× on gradient runtime, nothing
   on the value — the right trade, since at today's `l_max_qe` the
   gradient is ~0.2% of a design evaluation while memory was the whole
   constraint. **The kernel scan is remat'd too** even though it is only
   *linear* in `l_max_qe`: measured 1.65 MB per unit L, i.e. 6.6 GB at
   l_max_qe=4000, for ~1% extra runtime. Pass `remat=False` to opt out
   (time-bound, memory-rich callers); flat-sky only, ignored when
   `fullsky=True`. `remat` is read at **trace time**, so it must be a
   Python bool, never a traced value. Gates: `TestRematMemory` and
   `TestRematIsNumericallyTransparent` in `tests/test_delensing.py` —
   the memory one is deterministic on
   `memory_analysis().temp_size_in_bytes` (**not**
   `peak_memory_in_bytes`, which reads ~0 on a 655 MB tape) and gates
   ratios rather than absolute bytes, which are not portable across XLA
   versions.

   **Differentiable full-sky delensing (issue #45, Stage 3).**
   `fullsky=True` also has a pure-jnp, `jax.grad`-traceable path: pass
   `backend='jax'` to `iterate_delensing` (or `compute_n0_mv` /
   `residual_cl_bb`). `augr/wigner_jax.py` holds the traced-L Wigner
   cores `spin2_body` / `spin0_body` (closed-form tables for every
   (0,+-2,-+2) permutation -- one fused kernel per L -- with the
   Schulten-Gordon `lax.scan` retained as `_spin2_body_sg` for other m
   and as the test reference), and `augr/delensing_fullsky_jax.py`
   reimplements all five N_0 estimators + the lensing kernel with those,
   driving the per-L sweep via `_map` (= `lax.map`, `jax.checkpoint`ed
   per L when `remat`) over the static `_fullsky_L_samples` grid (uniform
   shapes via a global `l2_max = l_max + max(L_sample)`; no ProcessPool).
   Validated against sympy/pywigxjpf (1e-14 / 1e-13) and the numpy
   full-sky drivers (1e-6); `iterate_delensing(fullsky=True,
   backend='jax')` matches the numpy solve to 1e-6 and is grad-finite,
   with the remat'd tape 53 GB -> 324 MB at l_max_qe=800.
   `backend='numpy'` (default for `iterate_delensing`) keeps the
   ProcessPool path as the reference. **The design forward runs
   full-sky sampled by default (2026-09-06)**: `delens_residual_bb`,
   `DelensCoupling.build`, `make_optimization_context(delens=...)`;
   pass `fullsky=False` / `delens_fullsky=False` for flat-sky. The flip
   was measured, not argued: on Vista gg (144 cores, job 972604,
   `scripts/bench_wigner_closed.py`) the flat-sky design gradient at
   l_max_qe=1500 took 175 s (its `_scan` over l1 is serial by
   construction) while full-sky sampled took 14.4 s.
   On the 3-band fixture the full-sky residual is 1.1-1.4% below flat-sky
   and its `jax.grad` matches finite differences to 1e-8.

   **Slice the per-L sweep with `JAX_NUM_CPU_DEVICES=N`**, set in the
   environment *before* Python starts (JAX reads it once, at import).
   `N` counts JAX logical CPU devices -- a software partition of the one
   physical CPU into `N` shard targets, **not `N` cores and not GPUs**;
   all `N` share the node's XLA thread pool.
   `delensing_fullsky_jax._map` splits the L grid across them
   automatically; `AUGR_DELENS_NO_SHARD=1` opts out. Measured on Vista
   gg, 144 cores (job 974631), values agreeing to 1.7e-16: the design
   gradient at l_max_qe=3000 runs 52.1 s at 1 slice (8.0 GB), 16.9 s at
   4 (25.3 GB), 14.8 s at 16 (93.8 GB); at 1500, 14.1 s -> 4.1 s from 1
   to 4. **`N=4` is the measured point for a 144-core node, not a
   universal recommendation** -- the sampled L grid is only 117/125/142/149
   points at l_max_qe 800/1500/3000/4000, so 4 slices carry ~30 L each.
   Scale `N` down on a smaller node, and under an **outer**
   multiprocessing caller, which must divide it the way `process_pool`
   already divides `AUGR_DELENS_WORKERS` or the two levels oversubscribe.
   `iterate_delensing` does **not** benefit (7.0 / 7.1 / 8.5 s at 1 / 4 /
   16 slices -- five estimators in sequence that already fan out). The
   `l_batch` knob on the same map is a **measured negative** and stays at
   1: at l_max_qe=3000 it costs 53.8 s at 4 and 73.8 s at 16 against
   52.1 s sequential, for 2.5-7x the memory.

   **The map forward's per-sim loop shards the same way.**
   `spectrum_stages._sim_map` splits the MASTER branch's sim axis across every
   visible device -- the GPUs on a multi-GPU node, or `JAX_NUM_CPU_DEVICES` on
   CPU -- and `AUGR_SIM_NO_SHARD=1` opts out; `sim_batch` then vmaps that many
   sims per step on each device. It passes `check_vma=False` to `shard_map`,
   because jht's recursion-scan carries and ducc's `pure_callback` VJP outputs
   are built from constants and fail the varying-axis type check. Values match one
   device to ~1e-15 (`test_sharded_sim_axis_matches_one_device`). The CG
   masked-Wiener branch is not sharded; the dense one is, on accelerators only (see
   "Dense direct solve" below).

   **N₀ validation status (2026-05-07).** Validated against `plancklens`
   at the LiteBIRD-PTEP fiducial in `scripts/n0_validation/`:
   - **TT flat-sky**: machine-precision against the constant-Cℓ closed
     form (`controlled_input_test.py`).
   - **TT full-sky**: machine-precision against `plancklens 'ptt'`
     (max |ratio−1| ≈ 5e-8 in bulk-L, 9e-5 at L > 2000). Locked in by
     `tests/test_delensing.py::TestN0AgainstPlancklens`.
   - **EE/EB flat-sky**: implicitly validated (EE matches plancklens at
     high L to <1%; geometric flat-vs-full factor (L+1)²/L² explains
     the low-L gap).
   - **EE/EB/TB full-sky**: validated against `plancklens
     'pee' / 'p_eb' / 'p_tb'` (symmetrized parity-odd variants for
     EB / TB) to <1e-3 in bulk-L. Locked in by
     `tests/test_delensing.py::TestN0{EE,EB,TB}AgainstPlancklens`.
   - **TE full-sky**: validated against `plancklens 'p_te'`
     (symmetrized) to **<3e-2** in bulk-L = (10, 1800) with the default
     `te_filter='ho02_exact'` (measured: 0-2.35% below plancklens, as a
     minimum-variance filter should be). With `'strict_diagonal'`, which
     like plancklens's `fal['te']=0` leaves C_TE out of the filter, the
     difference is 5.4% and takes both signs, for a structural reason:
     `_compute_n0_te_fullsky` implements OkaHu 2003 Table I's
     *single-projection* spin-mixed response (spin-2 on E leg via
     `wigner3j_vectorized(m1=-2, m2=0)`, spin-0 on T leg via
     `wigner3j_000_vectorized`, summed and squared together as
     `(f_2 + f_0)^2`), with the spin-2 leg carrying the parity-even
     mask. Plancklens `'p_te'` is the symmetric estimator `g_pte +
     g_pet` whose variance carries an additional cross-Wick term
     `2 Cov(pte, pet)` that the single-projection form does not
     reproduce. With `fal['te']=0` the cross term is non-zero
     (`cls_ivfs[te] = cl_te / (C_TT_tot * C_EE_tot)` is non-zero),
     contributing a ~5% difference across mid-L. The C_TE
     zero-crossings near l~1850 amplify this to 10-20% relative
     residual where the response amplitude vanishes — the bulk-L
     band stops at L=1800 to keep the test gate informative.
     Production `compute_n0_te` now defaults to
     `te_filter='ho02_exact'` — HO02 Eq. 13 in full, on **both** the
     flat-sky and full-sky paths (`te_filter` used to be silently
     ignored unless `fullsky=True`). The numerator's first factor is
     `C_EE(l1)*C_TT(l2)`, transposed relative to the denominator's
     leading term; the denominator
     `C_TT(l1)C_EE(l2)C_EE(l1)C_TT(l2) - (C_TE(l1)C_TE(l2))^2` is
     non-negative by Cauchy-Schwarz. The previous default
     `'ho02_diag_approx'` (`C_TT(l1)*C_EE(l2) + C_TE(l1)*C_TE(l2)`) is
     **defective and retained only for reproducing pre-fix numbers**:
     it is not sign-definite, so ~2.1% of the (l1, phi) plane
     contributes negatively to an inverse variance, and
     N_0^TE(L=200) flips sign under phi-refinement
     (+5.1e13 -> -1.1e14 -> +5.7e13 at n_phi=128/256/512), tripping
     the `total > 0` guard and returning `inf`. The exact filter is
     finite and converges (<1e-3 across a 256->512 refinement).
     Impact **on the flat-sky path** is modest — L=2 agrees with the
     old default to 2e-4, L=50 to 1.8%. On the **full-sky** path it is
     not: N_0^TE moves ~1.8x at L=2 (measured jax-vs-numpy at
     l_min=2, l_max=250). Since TE carries only ~2% of the MV
     inverse-variance that still dilutes to ~0.065% on the MV-combined
     residual, which is why it reads as drift rather than a bug —
     `delensing_fullsky_jax.py` had to be ported in step with
     `delensing.py` or `TestFullSkyJaxBackend` fails at rtol 1e-6.
     Both backends default to `'ho02_exact'`; keep them in lockstep.
     Gate: `TestTEFilter` in
     `tests/test_delensing.py`. The plancklens harness still calls
     with `te_filter='strict_diagonal'` to align with
     `fal['te']=0` apples-to-apples, and that path is bit-identical
     to pre-fix. Per
     `compute_n0_te`'s docstring TE contributes ~1-2% to N_0^MV at
     space-experiment noise levels, so even a 5% TE residual propagates
     as <0.1% on N_0^MV and <1% on A_L for realistic delensing
     efficiencies — below the level where it would shift any sigma(r)
     decision, so **the full-sky path is production-grade for space-
     mission applications** (where the reionization bump dominates
     the sigma(r) constraint and the `(L+1)^2/L^2` flat-vs-full
     geometric correction matters at low L). Flat-sky remains the
     `iterate_delensing` default for runtime (~5x faster) but is no
     longer the math/physics preference. Path to closure (recovering
     <1e-3 like the other estimators): port `plancklens.nhl._get_nhl`'s
     leg-pair Wick logic to harmonic space; the leg-construction half
     is already in `augr/_qe.py` (43 tests bit-exact vs plancklens).
     Deferred — pairs naturally with future GMV / iterative-N_0 work.
     Full diagnosis in `scripts/n0_validation/derivation.md` "TE
     structural residual" section.

     The earlier "5-20x off in bulk-L" residual was a sign error in
     `augr.wigner._sg_b` (Schulten-Gordon recursion coefficient): the
     m_3 term had the wrong sign per SG 1975 Eq. 5, so the recursion
     produced wrong values for any (m_1, m_2) with m_3 = -(m_1+m_2)
     != 0. Affected every full-sky polarization path (EE, EB, TE,
     TB N_0; the lensing kernel). TT was unaffected because it uses
     `wigner3j_000_vectorized` (closed-form Racah path).
     `tests/test_wigner.py` locks in the sympy-truth regression so
     this can't reappear silently. The earlier "missing
     spin-lowering branch" / "two-branch fix" diagnosis in
     `scripts/n0_validation/derivation.md` was a misdiagnosis;
     `derivation.md` rewritten with the actual fix and traceback.

     **`iterate_delensing` defaults to `fullsky=False` (flat-sky
     path is unaffected and used in production forecasts); the bug
     only affected opt-in `fullsky=True` polarization N_0 and the
     full-sky lensing kernel's per-cell values, neither of which any
     production forecast consumed. The bug fix doesn't invalidate
     any prior sigma(r) numbers.**

     Foundation for any future plancklens-style GMV / iterative-N_0
     work: numpy-only port of plancklens's QE-leg machinery
     (`qeleg`, `qe`, `get_qes`, `qe_simplify`, `qe_proj`,
     `get_resp_legs`, `get_covresp`, `spin_cls`, `get_spin_raise/lower`)
     lives at `augr/_qe.py`, validated bit-for-bit by
     `tests/test_qe.py` (43 tests, all passing under
     PYTHONPATH=~/cmb/plancklens). Not consumed by any production
     code today; dormant infrastructure for the GMV reach.

   **plancklens-wrapper convention gotcha.** `run_plancklens.py` must
   apply plancklens's standard `fal[s][:l_min] = 0` and
   `cls_w[s][:l_min] = 0` (cf. `plancklens/n0s.py:137`); without it,
   `nl_tt[0:2] = 1.5e-7` floor → `fal[0:2] = 6.5e6` pollutes
   plancklens's QE response with monopole/dipole modes (inflates
   `r_gg` by ~1000× at low L, gives spuriously small N_0). Apparent
   "8000× discrepancy at L=2" earlier in the validation was this
   wrapper bug, not augr.

6. **`optimize.py`.** End-to-end differentiable σ(r).
   `make_optimization_context(...)` packs the static pieces;
   `sigma_r_from_channels(n_det, net, beam, eta, ctx)` (Tier 1) and
   `sigma_r_from_design(...)` (Tier 2, physical geometry) are both
   `jax.grad`-compatible.

   **Self-consistent delensing in the forward (issue #45 Stage 2).**
   `make_optimization_context(..., delens=..., lensing_spectra=...)`
   couples QE delensing into the differentiable forward so σ(r) credits
   the delensing a design can actually achieve (instead of the frozen
   A_lens=1 / fixed-`delensed_bb` behaviour). The design enters delensing
   only through the inverse-variance-combined **white** pol noise
   (`_combined_white_nl_bb`; 1/f ignored — the QE reconstruction is
   dominated by the ℓ~500-2000 lensing peak), and since the residual is
   additive in r the Jacobian stays structural — only the covariance
   signal `S` picks up the design-dependent residual, via a
   `delensed_bb_override` threaded `sigma_r_from_channels →
   bandpower_covariance_blocks_from_noise → cmb_bb_unbinned`. Two modes:
   `delens='recompute'` re-runs `delens_residual_bb` every eval (exact;
   ~tens of s/solve on CPU — cheap relative to the ~2 h map-based forward,
   dominant for the ms analytic forward); `delens='linearized'`
   precomputes the residual Jacobian `d(cl_bb_res)/d(nl_bb)` once
   (`jax.jacrev`, O(n_ls) solves — expensive build) and applies it
   linearly per eval (near-free, first-order). Default `delens=None` is
   byte-identical. The context is built in delensed mode at a reference
   solve, so recompute at the reference design reproduces the frozen
   residual exactly. **The forward runs the full-sky sampled QE by default
   since 2026-09-06 (JAX backend, item 5); `delens_fullsky=False` selects
   the flat-sky path.**

7. **`multipatch.py` + `sky_patches.py`.** `MultiPatchFisher` runs
   independent per-patch Fishers with shared spectral indices and
   per-patch amplitudes, then combines. Costs scale linearly in
   patches. Only `A_dust` and `A_sync` scale per patch; SED-shape
   params (`beta_*`, `T_dust`), decorrelation strengths
   (`Delta_dust`, `Delta_sync`), `c_sync`, and the moment-expansion
   variance parameters `omega_d_*` / `omega_s_*` are all global. The
   `omega_*` classification follows Chluba+ 2017 (arXiv:1701.00274)
   Eq. 8: `ω_{ij} = ⟨[p_i(r) - p̄_i][p_j(r) - p̄_j]⟩` is a pure
   sky-level central moment of spectral parameters, not bundled with
   amplitude. `MultiPatchFisher` builds a throwaway `SignalModel` in
   `__init__` to derive the parameter list, so delensed and
   residual-template modes are handled correctly.

8. **`hit_maps.py`.** `l2_hit_map(nside, alpha, beta, coord)` lifts
   the `sky_patches.l2_scan_depth` 1-D envelope onto HEALPix via
   `hp.Rotator`; input for BROOM's `path_hits_maps`.
   `mean_pixel_rescale_factor(hits)` returns
   `sqrt(max(H) · mean_surveyed(1/H))` — divide `depth_P` by this so
   the sky-averaged pixel noise variance matches spec (BROOM
   renormalizes hits to max=1 internally; without rescale, spec would
   describe the best pixel). For the defaults (α=50°, β=45°)
   `k ≈ 3`. Envelope-only: no sharp Deep Field ring, no
   per-feedhorn offsets, and the `θ_ecl < |β − α|` zero-fill is a
   single-precession-cycle artifact that doesn't reflect the year-long
   anti-sun sweep — don't use the model at extreme α ≫ β (e.g. Planck
   nominal β=0).

9. **`crosslinks.py`.**
   `h_k_map(nside, spin_angle_deg, precession_angle_deg, k, coord)`
   and `yearavg_h_k_1d(theta_ecl, ...)` give the year-averaged ergodic
   spin coefficients `h_k = ⟨e^{−ikψ}⟩` for an L2 scan. Closed form
   `h_k = (i)^k ⟨cos kA⟩_w` via 1-D adaptive quadrature over spin-axis
   colatitude `θ_S`, with Chebyshev substitution absorbing the
   integrable `1/√(boundary-distance)` singularities at the
   precession turning points and spin-circle tangencies.
   JAX-differentiable. **Conventions match `hit_maps.l2_hit_map`
   (Wallis: `spin_angle_deg` = boresight-to-spin half-angle), opposite
   of Takase / Falcons.jl** — internal vars use `spin`/`prec` words to
   sidestep. Phase prefactor `(i)^k` matches Falcons.jl's `ψ` sign
   convention; for direct east-of-north take complex conjugate.
   Validated against Falcons.jl at LiteBIRD-standard to within 0.008
   absolute everywhere bulk for k ∈ {1, 2, 4}; Planck-extreme bulk
   passes too, with pole-region disagreement traced to non-ergodicity
   of the integer-minute Falcons Planck preset (the closed form is the
   ergodic phase-space limit). Out of scope here: bias propagation
   `h_k → ΔC_ℓ^BB` (no `systematics.py` yet — the standard h_k
   factorization breaks for asymmetric-sidelobe × non-uniform FG; a
   Leloup-style end-to-end framework is the right tool there).

10. **`crosslinks_southpole.py` + `_chi2alpha.py`.** South Pole /
    BICEP-Keck companion to `crosslinks.py`. At lat = −90° the closed
    form reduces to a *finite weighted sum over the deck distribution*:
    no orbital phase-space integral, no Chebyshev quadrature. Public
    API: `h_k_boresight(deck_deg, weights, chi_deg, k)`,
    `h_k_offaxis(dec_deg, deck_deg, weights, r_deg, theta_fp_deg, chi_deg, k)`,
    `h_k_map_southpole(ra_grid, dec_grid, ...)`,
    `southpole_field_mask(...)`, `BA_DECK_ANGLES_8` constant.
    `_chi2alpha.py` is a JAX port of the BICEP/Keck `chi2alpha.m`
    polarization-angle routine, validated bit-exact against MATLAB at
    4 spot points (~1e-13). Two non-obvious results, locked in by
    tests: (a) for a *single detector* `|h_k|²` is invariant under
    `(r, θ_fp, dec)` — the off-axis correction enters only as a global
    phase; amplitude is set by the deck schedule alone. (b) BICEP
    Array's 8-deck cycle (45° step) null-suppresses h_k for k = 1..7
    cleanly — every spin moment in Wallis 2017's contamination list.
    (c) lat = −89.99° MAPO offset is `O(ε²) ~ 1e-7` because symmetric
    HA averaging kills the leading-order term; no `lat_deg` knob is
    exposed publicly. Pedagogical walkthrough in
    `scripts/southpole_derivation/`.

**Parameter-vector convention** (canonical list in `config.py`):

`FIDUCIAL_BK15` (12 entries): `r, A_lens, A_dust, beta_dust, alpha_dust,
T_dust, A_sync, beta_sync, alpha_sync, epsilon, Delta_dust, A_res`.

`FIDUCIAL_MOMENT` extends `FIDUCIAL_BK15` with 8 more entries:
`c_sync, Delta_sync, omega_d_beta, omega_d_T, omega_d_betaT,
omega_s_beta, omega_s_c, omega_s_betac` (20 entries total).

`A_res` is the post-component-separation residual-template amplitude;
it only enters the Fisher when `SignalModel` is constructed with
`residual_template_cl=...` (otherwise silently ignored). `A_lens`
similarly drops out in delensed mode. The `omega_*` parameters follow
the Chluba+ 2017 (arXiv:1701.00274) Eq. 8 sky-level central-moment
convention; naming is `omega_<species>_<quantity>` where species is
`d` (dust) or `s` (sync) and quantity is the spectral parameter
(`beta`, `T`, `c`) or pair (`betaT`, `betac`).

## Conventions

- **Frozen dataclasses everywhere** (`Instrument`, `Channel`,
  `TelescopeDesign`, `CMBSpectra`) — immutable, hashable, safe to pass
  across processes. Don't mutate; build new ones.
- **JAX 64-bit is enabled at import.** Keep arrays as `jnp`, not `np`,
  inside the Fisher/Jacobian path so JIT traces reuse. Numpy is fine
  for I/O and plotting.
- **Priors are 1σ Gaussian values**, added to F diagonal; fixed params
  are removed from the parameter vector before inversion. Both are
  specified by name (e.g. `priors={"beta_dust": 0.11}`).
- **Per-multipole vs binned.** `delta_ell` in `SignalModel` sets
  binning; set `delta_ell=1` for per-ℓ. The reionization bump (ℓ≲10)
  matters for space missions — lower `ell_min` to 2.
- **Validation discipline.** Prioritize careful validation over feature
  velocity. Do not relax test tolerances to make a test pass without
  explicit discussion; investigate the discrepancy.
  `scripts/validate_pico.py` is the canonical external check.
- **Parallelism uses `augr.parallel` + `augr.sweep`.** Scripts that
  need process-pool parallelism (BROOM MC, validate_pico case sweeps,
  JPL-side design sweeps) import `process_pool` /
  `parallel_map` / `pin_blas_env` from `augr.parallel` -- do not
  reimplement the spawn-context / BLAS-pin / `AUGR_DELENS_WORKERS`
  boilerplate per script. Embarrassingly-parallel sweeps over the
  differentiable forward (aperture grids, NET grids, eta grids) go
  through `augr.sweep` (`sigma_r_over_aperture` etc.) instead of a
  Python `for` loop. `iterate_delensing` keeps its own module-level
  lazy `ProcessPoolExecutor` for the per-L Wigner-3j parallelism
  (`AUGR_DELENS_WORKERS` env var), but imports `cpu_count` from
  `augr.parallel` so there is a single source of truth on the
  worker-count default.

## Invariants worth preserving

- **`SignalModel` public surface.** Typed properties: `bin_matrix`,
  `bin_edges` (`list[tuple[int, int]]`), `frequencies`,
  `foreground_model`. `covariance.py` / `fisher.py` use these; do not
  introduce new `signal_model._*` reaches.
- **`delensed_bb` range is enforced.** `SignalModel` raises
  `ValueError` if `delensed_bb_ells` does not span
  `[ell_min, ell_max]`. `iterate_delensing`'s default `ls=[2, 300]`
  matches the default `SignalModel` range; a user extending `ell_max`
  past 300 must also widen `ls`.
- **Self-consistent delensing uses exact Smith+ 2012 Eq. 12.**
  `iterate_delensing` threads `nl_ee` through `residual_cl_bb`, which
  builds both the standard kernel `K` and a `W_EE(ℓ_E)`-weighted
  `K_WEE` and returns
  `K @ [C_φφ(1 - W_φφ)] + (K - K_WEE) @ [C_φφ W_φφ]`. Fullsky
  iterations are ~2× the pre-W_EE runtime (15-25 min for n_iter=5).
  The BB in the EB/TB filters is delensed at every multipole the filters
  use, on an internal grid (`_filter_ls`; to `l_max_qe` in flat sky,
  `l_max_qe + L_max` in full sky, where the B leg is not cut), so the
  residual does not depend on the requested `ls`. Before 2026-12-31 it
  was delensed only inside `ls`: with `ls=[2, 300]` the iteration
  stalled and the residual was ~1.3-1.8x too high for PICO-like noise.
- **`FisherForecast.summary()` diagnostics.** Always reports Knox
  modes per bin and `cond(F)`. Emits WARNING lines when
  `min(ν_b) < 10` (Gaussian-likelihood breakdown at the reionization
  bump) or `cond(F) > 1e14` (near-degenerate parameters), and reports the smallest
  eigenvalue of the correlation-normalized F with a WARNING when it is
  negative (an indefinite F means a failed covariance solve; cond(F)
  does not catch it).
- **Localized cleaning needs enough modes per patch.** An ILC over `n_band` channels
  fitted to `N` modes removes `(n_band - 1) / N` of the CMB by chance. A fixed patch holds
  very few large-scale modes (about one at ℓ < 12 in 10°), so pass
  `localization_min_modes` (NILC, cMILC, GNILC), which enlarges the patch per needlet
  band; a fixed patch warns. `nilc.patch_modes` is the exact count, checked against
  simulation in `tests/test_band_localization.py`.
- **GNILC gradients: `selection="smooth"` with localized weights.** The default AIC
  selection is a step at a whitened eigenvalue of 4.505, and its gradient misses the
  per-pixel jumps. Without `deproject_cmb`, both pass about half the CMB B power into the
  template, which inflates it where foregrounds are below the lensing B power.
- **GNILC `deproject_cmb`** (on by default for `selection="smooth"`, off for `"aic"`)
  removes the CMB from the template exactly (BROOM `depro_cmb=0`). For many bands and faint residuals; it raises when the foreground modes
  and the CMB do not fit in the channels. Use it when fitting r with many bands: a
  template that passes CMB absorbs part of r (true r = 0.01 came out 10-90% low for a
  PICO-like instrument; about unbiased with it). It does not remove the foreground bias
  at r = 0.
- **Beam-deconvolved-noise contract.**
  `bandpower_covariance_blocks_from_noise` /
  `FisherForecast(external_noise_bb=...)` require beam-deconvolved
  noise spectra. NILC/GNILC outputs already are; raw `anafast`
  auto-spectra are not. Use
  `instrument.deconvolve_noise_bb(noise, ells, fwhm_arcmin)` if you
  need to convert.
- **Measured BPWFs imply beam-deconvolved external noise.**
  `FisherForecast` raises `ValueError` if `signal_model.has_measured_bpwf`
  is True and `external_noise_bb` is not supplied -- BPWFs released by
  real-data pipelines have the beam baked in, so analytic, beam-
  convolved noise would be inconsistent at every ℓ where `B_ℓ² < 1`.
  This is the same family of footgun as `requires_external_noise=True`
  on `cleaned_map_instrument`, with the trigger sitting on the signal
  side rather than the instrument side.
- **The per-bin Fisher works in channel space, never on Σ_b.**
  `_fisher_from_blocks` / `_cinv_d_blocks` (prewhitened solve against the
  231×231 Knox block) are kept only for external callers. At PICO
  conditioning they were wrong by 80-260% per element at ℓ = 2-6 and
  returned an *indefinite* F (min correlation eigenvalue -0.09 at
  ℓ = 2-300 with delensing) -- σ(r) moved only 0.1%, but the moment /
  decorrelation σ's were off 2-3× and jumped between neighbouring
  designs. The earlier mpmath validation checked only F[r,r] of bin 0.
  The trace form matches an mpmath (45 dps) evaluation of the Σ_b route
  at PICO ℓ = 2 to 2e-7. Gates: `tests/test_fisher_trace.py`.
  `optimize.sigma_r_from_*` and `FisherForecast.sigma` both use
  `_fisher_from_M_blocks` and agree bit-for-bit.

- **JIT vs eager: ~1e-5 wobble at PICO conditioning.** Top-level
  ``jax.jit`` over ``sigma_r_from_channels`` reorders XLA fusion of
  the per-bin scan that accumulates F across 38 bins; F[r,r] is
  bin-0-dominated so it's stable, but small off-diagonals drift by
  orders of magnitude and σ(r) inherits ~1e-5 relative shift.
  fp64-unavoidable without a deterministic-summation rewrite of the
  scan; `tests/test_fisher_stability.py::test_jit_eager_agreement`
  gates at ``rtol=1e-4``.

- **Gradient stability.** ``jax.grad`` through a solve against Σ_b at
  cond ~1e28 is noise-dominated (50-270% per-axis jit-vs-eager drift
  without whitening). The channel-space Cholesky form differentiates
  cleanly: `test_fisher_stability.py` finite-difference alignment gives
  ``cos(jax.grad, fd) = 1.000000`` at h=1e-2, and L-BFGS-B converges
  with σ_opt < σ_pico under both ``optimize.*`` and
  ``FisherForecast.sigma``.

## Measured bandpower window functions

The synthetic top-hat / Gaussian binning is replaced by a user-supplied
BPWF when `SignalModel` is constructed with `bandpower_window=...` and
`bandpower_window_ells=...`. The BPWF kernel encodes mask-mode coupling,
transfer-function corrections, and beam smoothing -- the kernel mapping
the underlying sky `C_ℓ` to the bandpower estimator from a real-data
analysis pipeline (BICEP/Keck releases, NaMaster / bk-jax outputs).

Two flavours of `bandpower_window`:

* **Shared** (Phase 1): a 2-D array of shape `(n_bins, n_ells)` applied
  identically to every cross-frequency spectrum.
* **Per-spectrum** (Phase 2): a `dict` `{(i_ch, j_ch): W}` carrying one
  `(n_bins, n_ells)` BPWF per cross-spectrum. Captures per-channel
  mask, transfer-function, and beam differences that BICEP/Keck-style
  multi-frequency releases (and bk-jax) produce. Either ordering
  `(i, j)` or `(j, i)` is accepted; entries are canonicalised to
  `(min, max)`. Every pair in `freq_pairs` must be supplied.

What changes when BPWFs are active (`signal_model.has_measured_bpwf =
True`):

- `bin_centers` derives from `Σ_ℓ ℓ W_b(ℓ) / Σ_ℓ W_b(ℓ)`. `bin_edges`
  becomes `None` (the (lo, hi) interval description is meaningless for
  an arbitrary BPWF). User-supplied W is **not** re-normalised --
  pipeline calibration is preserved.
- In **shared** mode, `bin_matrix` is the 2-D shared W. In
  **per-spectrum** mode, `bin_matrix` raises with a pointer to
  `bin_matrix_per_spectrum` (3-D tensor, shape
  `(n_pairs, n_bins, n_ells)`, ordered to match `freq_pairs`) and to
  the mode-agnostic accessor `bandpower_window_for(i_ch, j_ch)`.
  `is_per_spectrum_bpwf` is the public bool flag for downstream
  dispatch.
- The per-bin block-diagonal Knox approximation breaks: bins couple
  through `Σ_ℓ W_b(ℓ) W_{b'}(ℓ) (2ℓ+1)`. `bandpower_covariance` and
  `FisherForecast.compute()` automatically dispatch to the full-path
  Knox sum (`bandpower_covariance_full*`); the
  `bandpower_covariance_blocks*` entry points raise
  `NotImplementedError` in BPWF mode. The `_knox_full` einsum has two
  branches (rank-2 shared / rank-3 per-spectrum) so JAX sees the
  contraction structure; numerics are bit-identical to Phase 1 when a
  per-spectrum dict has all rows equal.
- `FisherForecast` requires `external_noise_bb` whenever
  `has_measured_bpwf` is True (BPWFs released by analysis pipelines
  have the beam baked in; pairing them with augr's analytic,
  beam-convolved noise would be inconsistent). Use
  `instrument.deconvolve_noise_bb` if the available noise array is
  still beam-convolved.
- `summary()` reports the BPWF Knox-mode count
  `Σ_ℓ W_b(ℓ)² (2ℓ+1) f_sky` from the first cross-spectrum's window in
  per-spectrum mode (matching the `bin_centers` first-pair convention)
  and tags the line `(BPWF, per-spec, first-pair)`. Sub-unity values
  are formatted in scientific notation so they don't collapse to
  "0.0" at small `f_sky`.

Loaders (`augr.bandpower_windows`):

- `load_bandpower_window(path)` -- single 2-D BPWF, shared use. Returns
  `(ells, W)`. Sniffs:
  - `.npy`: 2-D array `(n_ells, 1 + n_bins)`, column 0 = ℓ.
  - `.npz`: arrays `ells` (`(n_ells,)`) and `window` (`(n_bins, n_ells)`).
  - `.csv` / `.dat` / `.txt`: whitespace- or comma-delimited table,
    same layout as `.npy`. Lines starting with `#` are comments.
- `load_bandpower_window_set(spec)` -- per-spectrum dict for Phase 2.
  Returns `(ells, dict)`. Two input shapes:
  - **Directory / glob** of files named `bpwf_{i}_{j}.{ext}`
    (regex `bpwf_(\d+)_(\d+)\.<ext>`); each file is parsed with the
    single-file loader, channel indices come from the filename, and
    pair ordering is canonicalised. Duplicate canonicals (e.g. both
    `bpwf_0_1` and `bpwf_1_0`) raise.
  - **Single `.npz`** with arrays `ells` (`(n_ells,)`),
    `window` (`(n_pairs, n_bins, n_ells)`), and `freq_pairs`
    (`(n_pairs, 2)`). bk-jax's eventual cross-pair output uses this
    layout.

Phase 2.5 (deferred): asymmetric beams × non-uniform foregrounds. The
standard BPWF formalism factorises only for isotropic beams; the right
tool there is a Leloup-style end-to-end TOD framework, not a BPWF.

Motivating use case: linking augr's Fisher forecast to bk-jax's
real-data bandpower outputs (`~/bicepkeck/bk-jax/`), so the same
forecast machinery runs on BK24 / BK28 bandpowers.

`augr.pseudo_cl` (below) is the in-house *producer* of such a window:
`MasterBB.window` / `.window_ells` are already in this convention and on
the integer ℓ grid, so `SignalModel`'s per-row `np.interp` is the
identity and nothing is lost. `forecast_from_spectra` accepts
`bandpower_window=` / `bandpower_window_ells=` and threads them through.


## Masked-Wiener solves are preconditioned and must converge

Every masked-Wiener solve (`masking.masked_wiener_eb_alm`, via
`spectrum_stages.cutsky_bb_bandpower`) is jht's CG on the prior-whitened
system. jax's stock `cg` reports nothing, and at nside 128 / lmax 192 on
Planck GAL20 / GAL70 a 200-iteration budget stops at relative residual
1.2e-4 / 7.8e-4 (1e-8 needs 616 / 971 plain iterations). An unconverged filter
depends on the data, so the debias and any response matrix built from it are
wrong.

- `make_cutsky_mc_context(estimator="wiener")` and `mc_cutsky_bandpowers` build
  `masking.wiener_preconditioner` once (`wiener_precond=True`,
  `wiener_ell_split=32`: ℓ-diagonal plus the exact ℓ ≤ 32 block, 241 / 267
  iterations at that config). It changes iteration counts, not the solution.
  The block costs `2((ell_split+1)² − 4)` operator applications (~3 min at
  nside 128), per context and so per cleaner, since `inv_noise` carries the
  cleaner's `var_pix_ref`.
- `max_iter` defaults to 1000, `tol` to 1e-8. A solve ending at `max_iter`
  above `tol` raises: `RuntimeError` on the eager path, `eqx.error_if` in
  `mc_cutsky_cov_traced` (works under `jit` / `grad`; `wiener_check=False`
  only records). The worst residual and iteration count are on
  `CutskyMC` / `CutskyMCTraced.wiener_max_rel_residual` / `wiener_max_n_iter`.
- The backward pass's transpose solves use the same preconditioner and budget
  and report nothing, and they need more iterations than the forward ones
  (nside 16: capping at the forward need moves the gradient by 1.2e-9), so
  keep `max_iter` well above the recorded forward `wiener_max_n_iter`. Gate:
  the gradient is bitwise identical at budget 1000 and 5000.
- Two converged solutions agree only to the tolerance floor: at tol 1e-8 the
  per-ℓ bandpowers of one nside 16 / lmax 24 sim differ by 1e-8 – 5e-5
  relative between a preconditioned and a plain solve (largest on the E-only
  leakage leg, where C_BB is tiny). Gates comparing two Wiener paths must sit
  above that floor or tighten `tol`.
- **The r-Jacobian needs the exact window, not `bin_matrix @ C_tensor`.** The
  debias divides by one per-bin `F_b` calibrated on the lensing shape, but the
  sharp-mask filter couples ℓ. JPL CRN injections (nside 128, Planck GAL masks)
  measured σ(r) ~160x looser than the top-hat Jacobian at GAL20 and 1.3-1.7x at
  GAL70, for NILC and cMILC06 alike. `masking.wiener_normal_matrix` (dense `A`,
  `n_dof` operator applications, `8 n_dof²` bytes: 44 GB at lmax 192) →
  `wiener_bb_response` (`K`, one Cholesky of `P A P + I` plus the inverse of its
  trailing B block; `scale=` reuses one `A` across `var_pix_ref`, since `A` is
  linear in `N⁻¹`) → `debiased_window` (`W = bin K B_c² / F_b` with the *same*
  MC `F_b` that debiased the data, so `J_r = W @ C_tensor`). Use an explicit
  Jacobian (or `SignalModel(bandpower_window=W, ell_max=lmax)` with
  `external_covariance`) -- not for a bandpower-space A_res template, which
  `SignalModel` would push through `W` a second time. `CutskyMC` /
  `CutskyMCTraced.rec_transfer` give the per-sim transfer leg for MC errors.
  Gates: `tests/test_masking.py` (dense vs `jht.wiener`, `K` vs direct CG
  columns, MC mean of a power law) and
  `test_spectrum_stages.py::test_analytic_transfer_matches_the_mc_transfer`, each
  with a diagonal-`K` mutation that fails. Their MC checks must assert the
  solves converged: `masked_wiener_bb` reports truncation only via
  `return_info`, and at high S/N (cond 4.6e7 at nside 16) plain CG needs
  ~15,500 iterations.

- **Per-component residuals.** `compsep_sims.fg_eb_alm_components` gives the
  foreground split by PySM component (`(n_seeds, n_comp, n_band, 2, n_alm)`; the
  components keep their seeds from the combined preset, so they sum to
  `_fg_eb_alm` to ~2e-16, and `*Realization` components are redrawn rather than
  rebuilt). Pass it as `make_cutsky_mc_context(fg_comp_eb_alm=...)` -- shared, or
  per-sim with `n_sims + 1` entries (the last is the setup clean's) -- and
  `mc_cutsky_cov_traced(fg_residual=True)` adds one Wiener leg per component through
  the stored weights (`fg_residual_components` + per-sim; the two-component cross is
  `(total - a - b) / 2`). Wiener only. **Generated stochastic foregrounds need
  `fg_seed_offset`:** the CMB draws reseed numpy with `seed`, `seed+1`, `seed+2`,
  exactly a preset's first stochastic component's seeds at offset 0, so `d11s6`
  without an offset correlates d11's small scales with the sim's CMB. `None` keeps
  the legacy seeding (earlier `s6` / `d10s6` ensembles reproduce).
  **CO is line emission** (`d1s1a2co3`, `d12s7a2co3`): PySM's `COLines` emits only at
  a line's exact frequency, so grid sampling misses it. `_emission_iqu_bandpass` adds
  each in-grid line exactly (matches PySM's own integrator to 4e-16,
  `test_co_lines_bandpass_matches_pysm`), and a single-frequency evaluation of such a
  sky raises rather than silently dropping CO.

- **Dense direct solve (`wiener_solver="dense"`).** At nside 128 / lmax 192 the CG
  solves are 99% of the per-sim forward (6 legs x 333-568 iterations x ~98 ms on an
  M4 Max: 211-264 s/sim; the cleaner and leg projections are ~1.7 s). The system is
  `(M + I) y = P b` with `M = P (A / var_pix_ref) P` and `A` the **unit-noise**
  `wiener_normal_matrix`, so `masking.wiener_factor` factors it once (host LAPACK, or
  `on_device=True` for the GPU) and `masked_wiener_eb_alm_dense` solves every leg of a
  sim with two triangular solves. `make_cutsky_mc_context(wiener_solver="dense",
  wiener_normal=A or "A.npy")` probes `A` against the matrix-free operator
  (`normal_matrix_mismatch` < `tol`) before factoring and builds no preconditioner;
  `mc_cutsky_cov_traced` then allows `sim_batch > 1`. Cost: `8 n_dof²` bytes per copy
  of `A` (44 GB at lmax 192, ~140 GB at 256, as `lmax⁴`) and `n_dof³/3` flops once, so
  it serves low-ℓ filters. Same filter: against CG the gap is the CG's own error, falling
  ~100x per 100x in `tol` to <= 3.9e-13 at tol 1e-14 (fixture), gradient 2.5e-14.
  - **Pass the factor as an argument, never close over it.** JAX 0.10 compiles a
    closed-over array into the executable as a constant (a 44 GB constant). The dense
    branch hands the factor to one `jax.jit` as an argument; a caller that jits around
    `mc_cutsky_cov_traced` must pass the context as an argument too.
  - **The check is a re-evaluated residual.** With `wiener_check=True` each solve's
    `‖(M + I) y − P b‖ / ‖P b‖` is recomputed with the matrix-free operator (one apply per
    leg) and `eqx.branched_error_if` fires above `tol` or on a NaN, naming the residual's
    decade (the message is static under `jit`): ~1e-15 for the right filter, 0.06-1.1 for a
    factor built at another mask, hit map or `var_pix_ref`. `wiener_max_n_iter` is 0;
    `wiener_check=False` leaves the residual NaN.
  - **The solve is blocked (`masking._blocked_sweeps`), so the factor is never copied.**
    LAPACK and cuBLAS triangular solves take column-major input, and a solve on the whole
    factor can copy it first (`8 n_dof²`: the 41 GiB allocation that, with the autotuner's
    buffers, ran a GB200 out of memory in Vista job 1102023). Solving on `chol_t.T` avoided
    that under JAX 0.10, but JAX 0.12.1's CPU compiler fuses the transpose before it can be
    dropped. The blocked sweeps copy one block row at a time. On CPU (4 threads, n = 12,000)
    scratch is 3% of the factor and 6 right-hand sides solve 3.6x faster.
    `test_dense_solve_does_not_copy_the_factor` gates the compiled scratch on CPU, in the
    loop, batched and gradient forms too: a bare call can be clean while a loop copies.
    GPU scratch and speed of the blocked form are unmeasured.
  - **The factor is built on the host on every backend; the solves run on the device.**
    JAX 0.10.1's GPU Cholesky on GB200 is wrong at lmax 192 (Vista job 1105246): a synthetic
    SPD matrix factors to 2.5e-15 at n = 47,000 but 1.5e-1 at n = 74,490, bad from the first
    row block (no edge at row `2³¹/n`), and the real filter to 4e-4; whitening on the device
    matches the host to 1.3e-16, so the factorization itself is at fault. The host factor is exact (1.9e-15) and takes
    161 s on a gb node **with `OPENBLAS_NUM_THREADS` set** -- TACC batch jobs pin
    `OMP_NUM_THREADS=1`, which the pthreads OpenBLAS falls back to (3374 s).
    `wiener_factor_on_device=True` keeps the device route opt-in;
    `test_dense_context_factors_on_the_host_on_a_gpu_backend` gates the default.
  - **Not sharded over logical CPU devices.** They share one thread pool, so it buys
    nothing, and it issues large LAPACK calls concurrently from several threads: under
    osx-arm64 OpenBLAS 0.3.32 a 1242-DOF triangular solve (and `jnp.linalg.solve`)
    sharded over 2-4 `JAX_NUM_CPU_DEVICES` was off by 1e8-1e40 (exact under
    `OMP_NUM_THREADS=1`; small solves such as the cleaner's ILC weights sit below
    OpenBLAS's threading threshold). `spectrum_stages._DENSE_SHARD_CPU` keeps the dense
    branch unsharded on CPU; the tests flip it under `OMP_NUM_THREADS=1`.
  - **osx-arm64 uses Apple Accelerate** (`libblas` pinned to the `*accelerate` build).
    The same OpenBLAS segfaults in multithreaded `dpotrf` above n ~ 32,000 (both its
    openmp and pthreads builds), so it cannot factor the lmax-192 filter at all;
    Accelerate factors n = 74,490 in 329 s on an M4 Max and gets the concurrent calls
    right. Linux keeps OpenBLAS (pthreads builds; the 74,490 factor runs on Vista gg).

## MASTER pseudo-Cℓ on an apodized mask (`augr/pseudo_cl.py`)

Cut-sky BB bandpowers for an *already cleaned* map, with the mask's mode
coupling deconvolved via NaMaster. The complement to `augr/masking.py`:
that module is a differentiable, prior-regularized Wiener filter on a
**sharp** mask; this one is the standard MASTER deconvolution — prior-free,
**apodized**, and **not differentiable** (NaMaster is C). Nothing here can
sit inside a `jax.grad` of σ(r); it is consumed as a frozen BPWF plus an MC
covariance (`covariance.mc_bandpower_covariance` →
`FisherForecast(external_covariance=...)`).

Surface: `apodize_mask`, `mask_moments` → `MaskMoments` (`w1/w2/w4`,
`.f_sky_eff = w2²/w4`), `master_bin_edges`, and `MasterBB.build(...)` with
`field` / `field_from_b_alm` / `decouple` / `bb` / `window` / `save_window`.
Build fields once and cross them when several spectra come off the same maps
(the ilc consumer needs 4 fields but 7 spectra).

**Documented convention exception.** `MasterBB` owns an opaque
`NmtWorkspace` (a C handle), so unlike everything else in augr it is **not**
a frozen dataclass, not hashable, and not picklable. Do not hand one to a
process-pool worker — each worker calls `build()` itself, which costs ~19 ms
at nside 128 / lmax 256. That cheapness is also why there is no disk cache.
`purify_b` is part of the object's identity, not a per-call argument,
because the coupling matrix differs between the purified and unpurified
cases.

**Three NaMaster gotchas, all baked into `build()`:**
1. `NmtField(lmax=...)` must be explicit — it otherwise defaults to
   `3·nside−1` and mismatches the `NmtBin` lmax.
2. **`purify_b=True` raises unless `lmax_mask=lmax` is also passed** (the
   mask alm is built at `3·nside−1`, 73920 vs 33153 coefficients at
   lmax 256). `build()` promotes `lmax_mask=None` → `lmax` when purifying.
   For a strict purified-vs-plain comparison pass `lmax_mask=lmax` to
   *both*, so the arms differ only in `purify_b`.
3. `NmtBin.from_edges` infers its own lmax from the last edge and
   `from_fields` then rejects the mismatch — use the explicit
   `NmtBin(bpws=, ells=, weights=, lmax=)` form.

**Mode counting.** An apodized mask loses modes as `w2²/w4`, not `⟨w⟩`;
`masking.f_sky_of` returns the bare mean, which is correct only because
*its* masks are binary (`w^i = w`). Use `MaskMoments.f_sky_eff` for a Knox
`f_sky` on a tapered mask — `covariance.knox_sigma_from_measured_spectrum`
delegates exactly this to the caller and nothing in augr computes it
otherwise.

**Pure-B is opt-in and off by default.** A B-only input (e.g. a NILC output
where E was discarded upstream) has no E to leak, so purification buys
nothing and is numerically fragile on a near-binary mask. Turn it on only
for input that genuinely carries E.

Gate: `tests/test_pseudo_cl.py` recovers a known analytic input BB from
B-only sims, with truth = `W @ C_ℓ^{BB,theory}` — never a quantity derived
from the recovery. Measured margins are recorded in the test docstrings
(band-mean ratio 0.998–0.999, max per-bin deviation ≲1%). Mutation-verified:
dropping the deconvolution drives the ratio to 0.687. Note it does **not**
catch a missing apodization (a sharp mask recovers the mean just as well) —
the taper is for variance and `purify_b` stability, not mean bias.
⚠️ `tests/test_masking.py::test_namaster_mean_bandpower_crosscheck` is
**circular** and is not a gate; see the warning in its docstring.


## Post-component-separation forecasts (BROOM consumer mode)

For forecasts that consume an external component-separation pipeline
(NILC/GNILC via [BROOM](https://github.com/alecarones/broom) instead
of augr's built-in multifrequency FG model), two scripts live under
`scripts/`:

- `broom_residual_template.py` — BROOM driver. Runs NILC + GNILC +
  `estimate_residuals` + per-sim `anafast` across an MC loop, applies
  the Carones 2025 (arXiv:2510.20785) Eq. 3.7 noise debiasing, and
  writes three
  `(n_bins, 2)` npy pairs (ell_center, C_ell^BB) to
  `data/broom_outputs/`: `{tag}_nl_bb.npy` (post-NILC noise),
  `{tag}_tres_bb.npy` (debiased residual template), `{tag}_fgds_bb.npy`
  (ground-truth fgds residual, diagnostic). CLI knobs: `--nsims`,
  `--mask`, `--skip-compsep`, `--fg-model {d1s1,d10s5}`,
  `--hits-prefix`, `--knee-config`, `--cov-noise-debias`.
- `validate_carones.py` — augr-only consumer. Loads a tag's npy pair,
  builds a single-channel `cleaned_map_instrument` +
  `NullForegroundModel` + residual-template `SignalModel`, runs Fisher
  variants (baseline / `A_res` flat / `A_res` Gaussian), prints
  σ(r) and the 2×2 (r, A_res) Fisher condition-number diagnostic.

The `augr` API extensions supporting this mode:

- `foregrounds.NullForegroundModel` — Protocol-satisfying no-op
  foreground model (empty `parameter_names`, zero `cl_bb`). Drop-in
  replacement for the Gaussian / Moment models when the foregrounds
  have already been removed.
- `signal.SignalModel(..., residual_template_cl=..., residual_template_ells=...)`
  — appends `A_res` to the parameter vector and adds
  `A_res * T_res(ell)` to the data vector on i==j auto blocks only.
  `SignalModel.residual_bb_unbinned(params)` exposes the same
  `A_res * T_res` on the ℓ grid; `covariance._build_M` and
  `bandpower_covariance_blocks_from_noise` consume it so the Knox
  covariance `M = S + N` picks up the template on `i==j` blocks too.
  Template interpolation onto augr's ℓ grid uses nearest-neighbour
  extrapolation at ℓ below the first BROOM bin centre — zero-extrapolation
  there silently nulls the reionization-bump constraint.
- `fisher.FisherForecast(..., external_noise_bb=...)` — opt-in (default
  `None`), shape `(n_channels, n_ells)` on the SignalModel ell grid.
  When provided, routes covariance through
  `bandpower_covariance_blocks_from_noise`; the analytic path is
  unchanged.
- `config.cleaned_map_instrument(f_sky, mission_years=3.0, nu_ghz=150.0)`
  — single-channel placeholder `Instrument`. The only field that
  meaningfully enters Fisher in this mode is `f_sky` (Knox mode count);
  noise parameters are dummies expected to be overridden via
  `external_noise_bb`. The preset sets
  `Instrument.requires_external_noise=True` and `FisherForecast` raises
  `ValueError` if that flag is set and `external_noise_bb` is not
  supplied — catches the silent "analytic path with dummy NET=1 µK√s"
  footgun.
- `FIDUCIAL_BK15` / `FIDUCIAL_MOMENT` include `A_res=1.0`;
  `DEFAULT_PRIORS` / `DEFAULT_PRIORS_MOMENT` include `A_res=0.3`
  (conservative Gaussian default; drop from the priors dict to
  reproduce a flat prior).
