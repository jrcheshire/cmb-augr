"""mapbased_grad_characterization.py - gradients of the map-based Monte-Carlo sigma(r).

``optimize_mapbased.sigma_r_from_noise_design`` differentiates sigma(r) through a sample
covariance, so its gradient carries Monte-Carlo noise. This script measures whether that
gradient can drive a design descent and what one evaluation costs. Modes (``--mode``):

  demo          Descend on the detector allocation at fixed total (n_det = N_total *
                softmax(logits)) and print the sigma(r) gain over the uniform allocation on
                held-out sims. ``--optimizer adam`` draws new sims every
                ``--resample-every`` steps; ``lbfgs`` uses one fixed ensemble, which it
                overfits.
  stability     d sigma(r)/d NET on ``--n-batches`` independent ensembles: resultant
                length of the unit gradients (1 = aligned, 0 = random) and per-component
                scatter.
  beam          The same for the per-band beam FWHM and shape exponent.
  both          demo, then stability.
  ladder        demo at each of ``--n-sims-ladder``; writes JSON and a plot.
  profile       Time and peak memory of value and value+grad, split into MASTER coupling
                build, per-sim body and covariance/Fisher; writes JSON. ``--trace-dir``
                adds the time between device kernels (GPU only).
  nside-ladder  Per-sim time at each of ``--nside-ladder``, fitted to a power of nside.

The configuration is CMB-only at 90/150/220 GHz with the MASTER estimator. The covariance
requires n_sims > n_bins + 2 (Hartlap): at the default lmax 24, with one bin per ell, that is
at least 26 sims, more than the default ``--n-sims``. Needs the ``compsep`` extra (``masking``
with ``--backend jht``) and optax for ``--optimizer adam``.

Usage:
    pixi run python scripts/mapbased_grad_characterization.py --mode demo --n-sims 32
    pixi run python scripts/mapbased_grad_characterization.py --mode ladder \\
        --n-sims-ladder 32 48 96 --backend jht
    pixi run python scripts/mapbased_grad_characterization.py --mode profile \\
        --nside 128 --lmax 192 --profile-n-sims 40 80 --trace-dir prof_trace
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import resource
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from augr import masking as mk
from augr import sht
from augr.cleaning import nilc_cleaner
from augr.config import cleaned_map_instrument
from augr.delensing import load_lensing_spectra
from augr.design_opt import build_design_objectives, held_out_gain, stochastic_design_descent
from augr.foregrounds import NullForegroundModel
from augr.optimize import make_optimization_context
from augr.optimize_mapbased import (
    sigma_r_from_beam_design,
    sigma_r_from_noise_design,
    w_inv_from_noise_design,
)
from augr.signal import SignalModel
from augr.spectra import CMBSpectra
from augr.spectrum_stages import _sim_shard_devices, make_cutsky_mc_context

# --- fiducial design (3 bands) -----------------------------------------------
FREQS = (90.0, 150.0, 220.0)
BEAMS = (40.0, 30.0, 20.0)
N_DET = (200.0, 400.0, 200.0)
NET = (60.0, 50.0, 80.0)
ETA = (0.5, 0.5, 0.5)
MISSION_YEARS = 4.0
F_SKY = 0.6


def _priors(lmax):
    """Lensed EE and BB on ell = 0..lmax [uK^2]."""
    ls = load_lensing_spectra()
    cl_ee = jnp.clip(ls.cl_ee_len[: lmax + 1], 0.0, None)
    cl_bb = jnp.clip(ls.cl_bb_len[: lmax + 1], 0.0, None)
    return cl_ee, cl_bb


def _bin_matrix(ell_min, ell_max, delta_ell, ell_per_bin_below):
    """Binning matrix of the forecast SignalModel, shape (n_bins, n_ells)."""
    sm = SignalModel(
        instrument=cleaned_map_instrument(f_sky=F_SKY),
        foreground_model=NullForegroundModel(),
        cmb_spectra=CMBSpectra(),
        ell_min=ell_min,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
    )
    return jnp.asarray(sm.bin_matrix)


def _static_pieces(
    nside, lmax, delta_ell: int = 35, ell_per_bin_below: int = 30, ell_max_like: int = 300
):
    """The pieces common to all ensembles: binning, priors, cleaner, mask, OptimizationContext.

    Bins are one multipole wide below ``ell_per_bin_below`` and ``delta_ell`` wide above.
    ``ell_max_like`` is the last multipole of the r likelihood, capped at ``lmax``; cleaning
    and the MASTER coupling matrix still run to ``lmax``. ``n_bins``, and with it the minimum
    ``n_sims``, then stops growing with resolution.
    """
    ell_max = min(int(lmax), int(ell_max_like))
    cl_ee, cl_bb = _priors(lmax)
    bm = _bin_matrix(2, ell_max, delta_ell, ell_per_bin_below)
    true_b = mk.bin_spectrum(
        jnp.clip(CMBSpectra().cl_bb(jnp.arange(lmax + 1, dtype=float), 0.0), 0.0, None),
        bm,
        2,
    )
    # clean_e=False: the MASTER estimator reads only the cleaned B.
    cleaner = nilc_cleaner(clean_e=False)
    w_inv_fid = np.asarray(
        w_inv_from_noise_design(
            jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, F_SKY
        )
    )
    opt_ctx = make_optimization_context(
        cleaned_map_instrument(f_sky=F_SKY),
        NullForegroundModel(),
        CMBSpectra(),
        {"r": 0.0, "A_lens": 1.0},
        priors={},
        fixed_params=[],
        ell_min=2,
        ell_max=ell_max,
        delta_ell=delta_ell,
        ell_per_bin_below=ell_per_bin_below,
    )
    return {
        "cl_ee": cl_ee,
        "cl_bb": cl_bb,
        "bm": bm,
        "true_b": true_b,
        "cleaner": cleaner,
        "w_inv_fid": w_inv_fid,
        "opt_ctx": opt_ctx,
        "mask": mk.galactic_mask(nside, F_SKY),
        "nside": nside,
        "lmax": lmax,
    }


def _mc_ctx(pieces, base_seed, n_sims, var_pix_ref=None):
    """Cut-sky MC ensemble of ``n_sims`` sims at ``base_seed``.

    Ensembles of equal ``(n_sims, nside, lmax)`` reuse one compiled forward. Pass the same
    ``var_pix_ref`` to all of them so that the Wiener filter, if used, does not vary.
    """
    return make_cutsky_mc_context(
        cleaner=pieces["cleaner"],
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=pieces["w_inv_fid"],
        nside=pieces["nside"],
        lmax=pieces["lmax"],
        mask=pieces["mask"],
        cl_ee=pieces["cl_ee"],
        cl_bb_prior_unbeamed=pieces["cl_bb"],
        bin_matrix=pieces["bm"],
        ell_min=2,
        true_bb_binned=pieces["true_b"],
        n_sims=n_sims,
        base_seed=base_seed,
        fg_model=None,
        r_in=0.0,
        var_pix_ref=var_pix_ref,
    )


def build_contexts(
    base_seed, n_sims, *, nside, lmax, var_pix_ref=None, delta_ell=35, ell_per_bin_below=30,
    ell_max_like=300,
):
    """(mc_ctx, opt_ctx, cleaner) for one ensemble."""
    pieces = _static_pieces(nside, lmax, delta_ell, ell_per_bin_below, ell_max_like)
    mc_ctx = _mc_ctx(pieces, base_seed, n_sims, var_pix_ref=var_pix_ref)
    return mc_ctx, pieces["opt_ctx"], pieces["cleaner"]


# --- disjoint seeds + jitted objectives --------------------------------------
#
# An ensemble at ``base`` uses seeds ``[base, base + n_sims]``, the last one for the
# var_pix_ref setup clean. Bases SEED_STRIDE apart (>> n_sims) keep the train, validation
# and test ensembles independent.
SEED_STRIDE = 100_000
VAL_BASE = SEED_STRIDE  # the validation ensemble


def _train_base(resample_index, n_sims):
    """Seed base of the ``resample_index``-th train ensemble: consecutive disjoint blocks.

    The caller checks that the last block stays below ``VAL_BASE``.
    """
    return resample_index * (n_sims + 1)


def _test_base(i):
    """Seed base of the i-th held-out test ensemble."""
    return (i + 2) * SEED_STRIDE


def _make_objectives(pieces, n_total, sim_batch=1):
    """(value_fn, value_and_grad_fn) of sigma(r)(logits, mc_ctx) for the softmax allocation.

    Jitted over both arguments, so a new ensemble of the same shape does not recompile. The
    gradient is with respect to ``logits``.
    """
    opt_ctx = pieces["opt_ctx"]
    cleaner = pieces["cleaner"]
    net0 = jnp.asarray(NET)
    eta0 = jnp.asarray(ETA)

    def _loss(logits, mc_ctx):
        alloc = n_total * jax.nn.softmax(logits)
        return sigma_r_from_noise_design(
            alloc,
            net0,
            eta0,
            MISSION_YEARS,
            mc_ctx=mc_ctx,
            opt_ctx=opt_ctx,
            cleaner=cleaner,
            sim_batch=sim_batch,
        )

    return build_design_objectives(_loss)


# --- mode: stability ---------------------------------------------------------


def run_stability(args, var_pix_ref):
    """Direction stability of d sigma(r)/d NET over ``--n-batches`` ensembles."""
    net0 = jnp.asarray(NET)
    grads = []
    sigmas = []
    for b in range(args.n_batches):
        base_seed = 1000 * (b + 1)
        t0 = time.time()
        mc_ctx, opt_ctx, cleaner = build_contexts(
            base_seed,
            args.n_sims,
            nside=args.nside,
            lmax=args.lmax,
            var_pix_ref=var_pix_ref,
        )

        def loss(net, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner):
            return sigma_r_from_noise_design(
                jnp.asarray(N_DET),
                net,
                jnp.asarray(ETA),
                MISSION_YEARS,
                mc_ctx=mc_ctx,
                opt_ctx=opt_ctx,
                cleaner=cleaner,
            )

        s, g = jax.value_and_grad(loss)(net0)
        grads.append(np.asarray(g))
        sigmas.append(float(s))
        print(
            f"  batch {b} (seed {base_seed}): sigma(r)={float(s):.4e}  "
            f"grad={np.asarray(g)}  [{time.time() - t0:.0f}s]"
        )

    grads = np.stack(grads)  # (B, 3)
    sigmas = np.array(sigmas)
    units = grads / np.linalg.norm(grads, axis=1, keepdims=True)
    mean_unit = units.mean(axis=0)
    resultant = np.linalg.norm(mean_unit)  # R in [0, 1]
    mean_dir = mean_unit / resultant
    cos_to_mean = units @ mean_dir
    cov_per_comp = grads.std(axis=0) / np.abs(grads.mean(axis=0))

    print("\n=== gradient direction stability (wrt NET) ===")
    print(f"  n_sims={args.n_sims}  n_batches={args.n_batches}  nside={args.nside}")
    print(
        f"  sigma(r) across batches:  mean={sigmas.mean():.4e}  "
        f"std/mean={sigmas.std() / sigmas.mean():.3f}"
    )
    print(f"  resultant length R (1=aligned): {resultant:.4f}")
    print(f"  cosine to mean direction: min={cos_to_mean.min():.4f}  mean={cos_to_mean.mean():.4f}")
    print(f"  per-component CoV (std/|mean|): {cov_per_comp}")
    print("  interpretation: R near 1 and CoV small => the descent direction is")
    print("  MC-stable at this n_sims and the straight-through gradient is usable.")


# --- mode: beam --------------------------------------------------------------


def run_beam(args, var_pix_ref):
    """Per-band d sigma(r)/d FWHM and d sigma(r)/d p, and their stability over ensembles.

    A sensitivity readout, not an optimizer: with no cost on the beam, a descent would drive
    the FWHM to 0.
    """
    w_inv = w_inv_from_noise_design(
        jnp.asarray(N_DET), jnp.asarray(NET), jnp.asarray(ETA), MISSION_YEARS, F_SKY
    )
    fwhm0 = jnp.asarray(BEAMS)
    p0 = jnp.ones(len(BEAMS))
    grads = []  # concatenated [d/dfwhm, d/dp] per batch
    g_fwhm_rows, g_p_rows, sigmas = [], [], []
    for b in range(args.n_batches):
        base_seed = 1000 * (b + 1)
        t0 = time.time()
        mc_ctx, opt_ctx, cleaner = build_contexts(
            base_seed, args.n_sims, nside=args.nside, lmax=args.lmax, var_pix_ref=var_pix_ref
        )

        def loss(bf, bp, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner):
            return sigma_r_from_beam_design(
                bf, bp, w_inv=w_inv, mc_ctx=mc_ctx, opt_ctx=opt_ctx, cleaner=cleaner
            )

        s, (g_fwhm, g_p) = jax.value_and_grad(loss, argnums=(0, 1))(fwhm0, p0)
        g_fwhm, g_p = np.asarray(g_fwhm), np.asarray(g_p)
        grads.append(np.concatenate([g_fwhm, g_p]))
        g_fwhm_rows.append(g_fwhm)
        g_p_rows.append(g_p)
        sigmas.append(float(s))
        print(
            f"  batch {b} (seed {base_seed}): sigma(r)={float(s):.4e}  "
            f"d/dFWHM={g_fwhm}  d/dp={g_p}  [{time.time() - t0:.0f}s]"
        )

    grads = np.stack(grads)  # (B, 2*n_band)
    sigmas = np.array(sigmas)
    units = grads / np.linalg.norm(grads, axis=1, keepdims=True)
    mean_unit = units.mean(axis=0)
    resultant = np.linalg.norm(mean_unit)
    cov_per_comp = grads.std(axis=0) / np.maximum(np.abs(grads.mean(axis=0)), 1e-300)

    print("\n=== beam sensitivity + gradient direction stability ===")
    print(f"  n_sims={args.n_sims}  n_batches={args.n_batches}  nside={args.nside}")
    print(f"  bands (GHz): {FREQS}   reference FWHM (arcmin): {BEAMS}")
    print(
        f"  sigma(r) across batches:  mean={sigmas.mean():.4e}  "
        f"std/mean={sigmas.std() / sigmas.mean():.3f}"
    )
    print(f"  mean d sigma(r)/d FWHM [per band, 1/arcmin]: {np.stack(g_fwhm_rows).mean(axis=0)}")
    print(f"  mean d sigma(r)/d p    [per band]:           {np.stack(g_p_rows).mean(axis=0)}")
    print(f"  resultant length R (1=aligned): {resultant:.4f}")
    print(f"  per-component CoV (std/|mean|): {cov_per_comp}")
    print("  interpretation: the per-band partials say which beams move sigma(r) (a")
    print("  negative d/dFWHM means a finer beam helps); R near 1 + small CoV => the")
    print("  beam gradient is MC-stable at this n_sims. (No cost model: this is a")
    print("  sensitivity readout, not a beam optimizer.)")


# --- mode: demo --------------------------------------------------------------


def _descent_adam(args, pieces, n_sims, var_pix_ref, value_fn, vg_fn, val_ctx):
    """Adam on the logits with new sims every ``--resample-every`` steps.

    Wraps :func:`augr.design_opt.stochastic_design_descent`. Returns (history, logits_final,
    logits_best_on_val, build_s, per_eval_s), with ``history`` a list of
    (step, sigma_train, sigma_val). optax is imported here because the ``gpu`` environment
    does not ship it and the other modes must still run there.
    """
    import optax

    n_band = len(N_DET)
    n_resamples = (args.steps - 1) // args.resample_every
    assert _train_base(n_resamples, n_sims) + n_sims < VAL_BASE, (
        f"train seed blocks reach {_train_base(n_resamples, n_sims) + n_sims} >= "
        f"VAL_BASE={VAL_BASE}; reduce --steps / --resample-every span or raise SEED_STRIDE."
    )
    result = stochastic_design_descent(
        value_fn,
        vg_fn,
        jnp.zeros(n_band),
        make_train_ctx=lambda i: _mc_ctx(pieces, _train_base(i, n_sims), n_sims, var_pix_ref),
        val_ctx=val_ctx,
        optimizer=optax.adam(args.lr),
        steps=args.steps,
        resample_every=args.resample_every,
    )
    history = list(
        zip(
            result.steps.tolist(),
            result.train_curve.tolist(),
            result.val_curve.tolist(),
            strict=True,
        )
    )
    # build_s = 0: the ensemble draws happen inside the descent and are not timed.
    return (
        history,
        np.asarray(result.params_final),
        np.asarray(result.params_best),
        0.0,
        result.per_eval_s,
    )


def _descent_lbfgs(args, pieces, n_sims, var_pix_ref, value_fn, vg_fn, val_ctx):
    """L-BFGS-B on one fixed ensemble, which it overfits when run to convergence.

    Returns the same tuple as :func:`_descent_adam`.
    """
    n_band = len(N_DET)
    t_b = time.time()
    train_ctx = _mc_ctx(pieces, 0, n_sims, var_pix_ref)
    build_s = time.time() - t_b
    iterates = [np.zeros(n_band)]
    eval_times = []

    def scipy_vg(x):
        t_e = time.time()
        v, g = vg_fn(jnp.asarray(x), train_ctx)
        eval_times.append(time.time() - t_e)
        return float(v), np.asarray(g, dtype=np.float64)

    def cb(xk):
        iterates.append(np.array(xk))

    res = minimize(
        scipy_vg,
        iterates[0],
        jac=True,
        method="L-BFGS-B",
        callback=cb,
        options={"maxiter": args.maxiter, "maxfun": args.maxiter, "ftol": 1e-9, "gtol": 1e-7},
    )
    iterates.append(np.array(res.x))
    history = []
    for it, x in enumerate(iterates):
        s_tr = float(value_fn(jnp.asarray(x), train_ctx))
        s_va = float(value_fn(jnp.asarray(x), val_ctx))
        history.append((it, s_tr, s_va))
    val_curve = np.array([h[2] for h in history])
    logits_best = iterates[int(np.argmin(val_curve))]
    per_eval_s = float(np.median(eval_times[1:])) if len(eval_times) > 1 else eval_times[0]
    return history, np.asarray(res.x), np.asarray(logits_best), build_s, per_eval_s


def _plot_ucurve(args, n_sims, history, n_to_best):
    """Plot train and validation sigma(r) against the iterate."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    steps = [h[0] for h in history]
    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    ax.plot(steps, [h[1] for h in history], "o-", color="0.5", label="train sigma(r)")
    ax.plot(steps, [h[2] for h in history], "o-", color="C0", label="val sigma(r)")
    ax.axvline(history[n_to_best][0], color="C3", ls="--", lw=1.0, label="best-on-val")
    ax.set_xlabel("iterate")
    ax.set_ylabel("sigma(r)")
    ax.set_title(f"{args.optimizer} n_sims={n_sims}: train vs val")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = f"{args.out_prefix}_ucurve_{args.optimizer}_n{n_sims}.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  wrote {path}")


def run_demo(args, var_pix_ref, *, n_sims=None, return_metrics=False):
    """Descend on the allocation at fixed total detector count and test it on held-out sims.

    Keeps the iterate with the lowest sigma(r) on a fixed validation ensemble, and prints the
    gain over the uniform allocation on disjoint test ensembles for both the final and the
    best-on-validation design. ``n_sims`` overrides ``args.n_sims``; ``return_metrics``
    returns the results as a dict.
    """
    n_sims = args.n_sims if n_sims is None else n_sims
    n_total = float(sum(N_DET))
    n_band = len(N_DET)
    logits0 = np.zeros(n_band)

    pieces = _static_pieces(
        args.nside, args.lmax, args.delta_ell, args.ell_per_bin_below, args.ell_max_like
    )
    value_fn, vg_fn = _make_objectives(pieces, n_total, args.sim_batch)

    # Validation and test ensembles share the filter.
    val_ctx = _mc_ctx(pieces, VAL_BASE, n_sims, var_pix_ref)
    test_ctxs = [
        _mc_ctx(pieces, _test_base(i), n_sims, var_pix_ref) for i in range(args.n_test_ensembles)
    ]

    descent = _descent_adam if args.optimizer == "adam" else _descent_lbfgs
    print(f"Running {args.optimizer} descent (n_sims={n_sims}) ...")
    history, logits_final, logits_best, build_s, per_eval_s = descent(
        args, pieces, n_sims, var_pix_ref, value_fn, vg_fn, val_ctx
    )

    def alloc(lg):
        return np.asarray(n_total * jax.nn.softmax(jnp.asarray(lg)))

    s_val_unif = float(value_fn(jnp.asarray(logits0), val_ctx))
    s_val_final = float(value_fn(jnp.asarray(logits_final), val_ctx))
    s_val_best = float(value_fn(jnp.asarray(logits_best), val_ctx))
    val_impr_final = 100.0 * (s_val_unif - s_val_final) / s_val_unif
    val_impr_best = 100.0 * (s_val_unif - s_val_best) / s_val_unif
    n_to_best = int(np.argmin(np.array([h[2] for h in history])))

    gains_final = held_out_gain(value_fn, test_ctxs, logits0, logits_final)
    gains_best = held_out_gain(value_fn, test_ctxs, logits0, logits_best)
    # Generalization gap: validation gain of the final design minus its worst held-out gain.
    # Positive means the descent overfits.
    gen_gap_final = val_impr_final - float(gains_final.min())

    print(f"  steps={len(history)}  [build {build_s:.0f}s, steady eval {per_eval_s:.1f}s]")
    print(f"  n_det uniform     = {alloc(logits0)}")
    print(f"  n_det final       = {alloc(logits_final)}")
    print(f"  n_det best-on-val = {alloc(logits_best)}  (iterate {n_to_best})")
    print(f"  val improvement:  final={val_impr_final:+.2f}%   best-on-val={val_impr_best:+.2f}%")
    print(f"  generalization gap (val - held-out min at final): {gen_gap_final:+.2f}%")
    print("  held-out TEST gain vs uniform:")
    print(
        f"    final       : mean={gains_final.mean():+.2f}%  min={gains_final.min():+.2f}%  "
        f"(n={len(gains_final)})"
    )
    print(
        f"    best-on-val : mean={gains_best.mean():+.2f}%  min={gains_best.min():+.2f}%  "
        f"(n={len(gains_best)})"
    )
    if gains_best.min() > 0:
        print("  VERDICT: best-on-val design improves EVERY held-out ensemble => the")
        print("  descent generalizes; the straight-through gradient is usable.")
    else:
        print("  VERDICT: best-on-val held-out gain not all-positive => either no real")
        print("  design leverage at this config, or the protocol still overfits.")

    _plot_ucurve(args, n_sims, history, n_to_best)

    if return_metrics:
        return {
            "n_sims": int(n_sims),
            "optimizer": args.optimizer,
            "val_impr_final_pct": float(val_impr_final),
            "val_impr_best_pct": float(val_impr_best),
            "gen_gap_final_pct": float(gen_gap_final),
            "heldout_final_mean_pct": float(gains_final.mean()),
            "heldout_final_min_pct": float(gains_final.min()),
            "heldout_best_mean_pct": float(gains_best.mean()),
            "heldout_best_min_pct": float(gains_best.min()),
            "n_to_best": n_to_best,
            "build_s": float(build_s),
            "per_eval_s": float(per_eval_s),
            "alloc_final": alloc(logits_final).tolist(),
            "alloc_best": alloc(logits_best).tolist(),
        }
    return None


# --- mode: ladder ------------------------------------------------------------


def run_ladder(args):
    """Run the demo at each of ``--n-sims-ladder``; write a JSON table and a plot."""
    rows = []
    for n_sims in args.n_sims_ladder:
        print(f"\n########## ladder rung: n_sims = {n_sims} ##########")
        # var_pix_ref only tunes the filter; the debiasing absorbs it, so it may differ per rung.
        cal_ctx, _, _ = build_contexts(
            0, n_sims, nside=args.nside, lmax=args.lmax,
            delta_ell=args.delta_ell, ell_per_bin_below=args.ell_per_bin_below,
            ell_max_like=args.ell_max_like,
        )
        rows.append(run_demo(args, cal_ctx.var_pix_ref, n_sims=n_sims, return_metrics=True))

    print("\n=== n_sims ladder summary ===")
    print(
        f"  optimizer={args.optimizer} nside={args.nside} lmax={args.lmax} "
        f"backend={sht.get_sht_backend()}"
    )
    print(
        f"  {'n_sims':>7} {'ho_fin_min':>10} {'ho_best_min':>11} {'ho_best_mean':>12} "
        f"{'gen_gap':>9} {'eval_s':>8}"
    )
    for m in rows:
        print(
            f"  {m['n_sims']:>7d} {m['heldout_final_min_pct']:>10.1f} "
            f"{m['heldout_best_min_pct']:>11.1f} {m['heldout_best_mean_pct']:>12.1f} "
            f"{m['gen_gap_final_pct']:>9.1f} {m['per_eval_s']:>8.1f}"
        )
    closed = [m["n_sims"] for m in rows if m["heldout_best_min_pct"] > 0]
    if closed:
        print(f"  best-on-val generalizes (min-gain > 0) at n_sims in {sorted(closed)}.")
    else:
        print("  best-on-val held-out min-gain <= 0 at every rung -- no clean leverage.")
    print(
        "  (compare ho_fin_min vs ho_best_min: a large gap = the converged design "
        "overfits, early stopping recovers it.)"
    )

    payload = {
        "config": {
            "optimizer": args.optimizer,
            "nside": args.nside,
            "lmax": args.lmax,
            "maxiter": args.maxiter,
            "steps": args.steps,
            "lr": args.lr,
            "resample_every": args.resample_every,
            "n_test_ensembles": args.n_test_ensembles,
            "backend": sht.get_sht_backend(),
        },
        "rungs": rows,
    }
    with open(f"{args.out_prefix}.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n  wrote {args.out_prefix}.json")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib unavailable -- skipped plot)")
        return
    ns = [m["n_sims"] for m in rows]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.4))
    axL.axhline(0.0, color="0.6", lw=0.8, ls=":")
    axL.plot(ns, [m["heldout_final_min_pct"] for m in rows], "o-", color="0.5", label="final (min)")
    axL.plot(
        ns, [m["heldout_best_mean_pct"] for m in rows], "o-", color="C0", label="best-on-val (mean)"
    )
    axL.plot(
        ns, [m["heldout_best_min_pct"] for m in rows], "o-", color="C3", label="best-on-val (min)"
    )
    axL.set_xlabel("n_sims")
    axL.set_ylabel("held-out sigma(r) gain [%]")
    axL.set_title(f"{args.optimizer}: does the design generalize?")
    axL.legend(fontsize=8)
    axR.plot(ns, [m["per_eval_s"] for m in rows], "o-", color="C2")
    axR.set_xlabel("n_sims")
    axR.set_ylabel("steady-state value+grad eval [s]")
    axR.set_title(f"per-eval cost ({sht.get_sht_backend()})")
    fig.tight_layout()
    fig.savefig(f"{args.out_prefix}.png", dpi=140)
    print(f"  wrote {args.out_prefix}.png")


# --- mode: profile -----------------------------------------------------------
#
# The forward is one fused executable, so its phases are separated by regression: the time is
# ``coupling build + n_sims * body + covariance/Fisher``, and two n_sims give the body as the
# slope and the rest as the intercept, which the separately timed coupling build splits.
#
# Peak memory is a running maximum, so each phase reports the increment of that maximum.


def _peak_device_gb():
    """Peak device memory [GB], or None if the backend does not report it (CPU)."""
    try:
        stats = jax.local_devices()[0].memory_stats()
    except Exception:
        return None
    if not stats:
        return None
    for k in ("peak_bytes_in_use", "peak_bytes", "bytes_in_use"):
        if k in stats:
            return stats[k] / 1e9
    return None


def _peak_rss_gb():
    """Peak RSS of this process [GB]. ``ru_maxrss`` is bytes on macOS, kB on Linux."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


def _timed(fn, *args, repeat: int):
    """``(first-call seconds including compile, median steady-state seconds)``.

    Pass a new function object per variant: ``jax.jit`` caches by function object, so a reused
    one runs the first executable again.
    """
    t0 = time.perf_counter()
    out = jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    del out
    return first, float(np.median(ts))


def _coupling_build_fn(mc_ctx):
    """A new jitted MASTER coupling build, the one made once per evaluation.

    The mask is a traced argument so that XLA cannot constant-fold the build.
    """
    from augr.instrument import beam_bl
    from augr.pseudo_cl_jax import MasterBBJax

    ells = jnp.arange(int(mc_ctx.lmax) + 1, dtype=float)
    bl = beam_bl(ells, float(min(BEAMS)))

    def build(mask):
        m = MasterBBJax.build(
            mask,
            bin_edges=mc_ctx.master_bin_edges,
            nside=mc_ctx.nside,
            lmax=mc_ctx.lmax,
            lmax_mask=mc_ctx.lmax_mask,
            beam_bl=bl,
        )
        return m.window

    return jax.jit(build)


def _kernel_gap_histogram(trace_dir):
    """Kernel durations and gaps between kernels from the newest trace under ``trace_dir``.

    Returns None if the trace has no device stream, as on CPU: the ducc transforms are
    ``pure_callback``s and never appear as device kernels.
    """
    paths = sorted(glob.glob(os.path.join(trace_dir, "**", "*.trace.json.gz"), recursive=True))
    if not paths:
        return None
    with gzip.open(paths[-1], "rt") as fh:
        events = json.load(fh).get("traceEvents", [])
    pid_name, tid_name = {}, {}
    for e in events:
        if e.get("ph") != "M":
            continue
        if e.get("name") == "process_name":
            pid_name[e.get("pid")] = e.get("args", {}).get("name", "")
        elif e.get("name") == "thread_name":
            tid_name[(e.get("pid"), e.get("tid"))] = e.get("args", {}).get("name", "")
    # Kernels are on a device process, in the thread named "XLA Ops". The name is not
    # guaranteed, so fall back to every device thread except the known non-kernel ones, and
    # report the stream used: a renamed thread would otherwise look like a trace without gaps.
    on_device = [
        e for e in events if e.get("ph") == "X" and "/device:" in pid_name.get(e.get("pid"), "")
    ]
    if not on_device:
        return None
    not_kernels = {"XLA Modules", "Steps", "Launch Stats", "Source", "Framework Ops"}
    ops = [e for e in on_device if tid_name.get((e.get("pid"), e.get("tid"))) == "XLA Ops"]
    stream = "XLA Ops"
    if not ops:
        ops = [
            e
            for e in on_device
            if tid_name.get((e.get("pid"), e.get("tid")), "") not in not_kernels
        ]
        streams = sorted({tid_name.get((e.get("pid"), e.get("tid")), "?") for e in ops})
        stream = "fallback: " + ", ".join(streams)
    if not ops:
        return None
    ops.sort(key=lambda e: e["ts"])
    ts = np.array([float(e["ts"]) for e in ops])
    dur = np.array([float(e.get("dur", 0.0)) for e in ops])
    gaps = np.clip(ts[1:] - (ts[:-1] + dur[:-1]), 0.0, None)
    span = float((ts[-1] + dur[-1]) - ts[0])
    by_op = {}
    for e, d in zip(ops, dur, strict=True):
        by_op[e["name"]] = by_op.get(e["name"], 0.0) + float(d)
    return {
        "trace": paths[-1],
        "stream": stream,
        "n_kernels": len(ops),
        "kernel_us": float(dur.sum()),
        "gap_us": float(gaps.sum()),
        "span_us": span,
        "gap_fraction": float(gaps.sum() / span) if span > 0 else float("nan"),
        "gap_median_us": float(np.median(gaps)) if gaps.size else 0.0,
        "gap_p90_us": float(np.percentile(gaps, 90)) if gaps.size else 0.0,
        "kernel_median_us": float(np.median(dur)),
        "gaps": gaps,
        "top_ops": sorted(by_op.items(), key=lambda kv: -kv[1])[:10],
    }


_GAP_BUCKETS = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def _print_gap_histogram(h):
    print(f"  trace           : {h['trace']}")
    print(f"  device stream   : {h['stream']}")
    print(f"  kernels         : {h['n_kernels']}  (median {h['kernel_median_us']:.1f} us)")
    print(f"  in kernel       : {h['kernel_us'] / 1e3:.1f} ms")
    print(f"  between kernels : {h['gap_us'] / 1e3:.1f} ms")
    print(
        f"  GAP FRACTION    : {h['gap_fraction'] * 100:.1f}% of the {h['span_us'] / 1e3:.1f} ms span"
        f"   (median gap {h['gap_median_us']:.1f} us, p90 {h['gap_p90_us']:.1f} us)"
    )
    gaps = h["gaps"]
    print("  gap histogram (us):")
    lo = 0.0
    for hi in (*_GAP_BUCKETS, float("inf")):
        n = int(np.sum((gaps >= lo) & (gaps < hi)))
        frac = n / max(gaps.size, 1)
        label = f"  {lo:>5.0f}-{hi:<5.0f}" if np.isfinite(hi) else f"  {lo:>5.0f}+     "
        print(f"  {label} {n:>7d}  {'#' * round(40 * frac)}")
        lo = hi
    print("  top device ops by total time:")
    for name, us in h["top_ops"]:
        print(f"    {us / 1e3:>9.1f} ms  {name[:78]}")


def _phase_split(rows, split, n_lo, n_hi, c_steady):
    """Per-sim slope and once-per-evaluation intercept from two n_sims.

    ``c_steady``, the coupling build time, splits the intercept; the remainder is
    covariance/Fisher.
    """
    print("\n=== phase split (n_sims regression on the steady-state forward) ===")
    print(f"  {'':<11s} {'per-sim body':>14s} {'once-per-eval':>15s} {'of which coupling':>19s}")
    for what in ("value", "value+grad"):
        t_lo, t_hi = rows[(what, n_lo)][1], rows[(what, n_hi)][1]
        per_sim = (t_hi - t_lo) / (n_hi - n_lo)
        fixed = t_lo - per_sim * n_lo
        split[what] = {"per_sim_s": per_sim, "fixed_s": fixed, "coupling_s": c_steady}
        print(
            f"  {what:<11s} {per_sim:>13.4f}s {fixed:>14.3f}s {c_steady:>18.3f}s"
            f"   (residual = covariance/Fisher {fixed - c_steady:+.3f}s)"
        )
    print(
        "  A negative residual means the two-point regression has resolved the "
        "intercept no better than its own noise -- widen --profile-n-sims or "
        "--repeat before reading it."
    )


def _peak_fp64_flops(n: int = 4096, repeat: int = 3) -> float:
    """Measured fp64 matrix-multiply rate of this device [FLOP/s]."""
    a = jax.random.normal(jax.random.PRNGKey(0), (n, n), dtype=jnp.float64)
    mm = jax.jit(lambda x: x @ x)
    jax.block_until_ready(mm(a))
    t0 = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(mm(a))
    return 2 * n**3 / ((time.perf_counter() - t0) / repeat)


def _arithmetic_bound(fn, logits, ctx, n_sims, steady_s, rate):
    """Bounds on the share of runtime spent in fp64 arithmetic, without a profiler.

    ``cost_analysis`` counts a loop body once whatever its trip count, so the true flops lie
    between that count and ``n_sims`` times it. Costs one extra compile.
    """
    compiled = jax.jit(fn).lower(logits, ctx).compile()
    ca = compiled.cost_analysis()
    ca = ca[0] if isinstance(ca, list | tuple) else ca
    static = float(ca.get("flops", float("nan")))
    lo, hi = static / rate, static * n_sims / rate
    return {
        "static_flops": static,
        "peak_fp64_flops_per_s": rate,
        "arith_s_low": lo,
        "arith_s_high": hi,
        "arith_frac_low": lo / steady_s,
        "arith_frac_high": hi / steady_s,
    }


def run_profile(args):
    """Time and peak memory of each phase, for value and for value+grad; writes JSON."""
    n_lo, n_hi = args.profile_n_sims
    if n_hi <= n_lo:
        raise SystemExit(f"--profile-n-sims needs an increasing pair, got {n_lo} {n_hi}")
    backend = sht.get_sht_backend()
    print("=== configuration ===")
    print(f"  sht backend     : {backend}")
    print(f"  jht fft mode    : {args.fft_mode if backend == 'jht' else '-'}")
    print(f"  jax backend     : {jax.default_backend()}")
    for d in jax.devices():
        print(f"  device          : {d} kind={getattr(d, 'device_kind', '?')}")
    print(f"  nside / lmax    : {args.nside} / {args.lmax}")
    print(f"  likelihood bins : ell 2..{min(args.lmax, args.ell_max_like)}")
    print(f"  n_sims rungs    : {n_lo}, {n_hi}   (repeat {args.repeat})")
    print(f"  sim devices     : {_sim_shard_devices()}   (sim_batch {args.sim_batch})")
    print(f"  rss at entry    : {_peak_rss_gb():.2f} GB", flush=True)

    rows = {}
    marks = []

    def mark(label):
        marks.append((label, _peak_device_gb(), _peak_rss_gb()))

    mark("entry")

    print("\n=== phase: context build (outside the jit) ===", flush=True)
    t0 = time.perf_counter()
    pieces = _static_pieces(
        args.nside, args.lmax, args.delta_ell, args.ell_per_bin_below, args.ell_max_like
    )
    t_static = time.perf_counter() - t0
    # Check the Hartlap floor before building the ensembles; the forward raises below it.
    n_bins = int(np.asarray(pieces["bm"]).shape[0])
    if n_lo <= n_bins + 2:
        raise SystemExit(
            f"--profile-n-sims {n_lo} {n_hi}: the low rung is at or below the Hartlap "
            f"floor (n_sims > n_bins + 2 = {n_bins + 2} at lmax={args.lmax}, "
            f"likelihood bins to ell={min(args.lmax, args.ell_max_like)}, "
            f"{n_bins} bins). Raise it; the MC covariance is refused below that."
        )
    print(f"  bins / Hartlap floor  {n_bins} / n_sims > {n_bins + 2}")
    mark("static pieces")
    ctxs = {}
    t_ctx = {}
    for n in (n_lo, n_hi):
        t0 = time.perf_counter()
        ctxs[n] = jax.block_until_ready(_mc_ctx(pieces, 0, n))
        t_ctx[n] = time.perf_counter() - t0
        mark(f"mc_ctx n_sims={n}")
        print(f"  mc_ctx(n_sims={n:>3d})  {t_ctx[n]:8.2f} s", flush=True)
    print(f"  static pieces     {t_static:8.2f} s")

    print("\n=== phase: MASTER coupling build (once per evaluation, in-trace) ===", flush=True)
    build = _coupling_build_fn(ctxs[n_lo])
    mask = ctxs[n_lo].mask
    c_first, c_steady = _timed(build, mask, repeat=args.repeat)
    mark("coupling build")
    print(f"  compile + first   {c_first:8.2f} s")
    print(f"  steady state      {c_steady:8.3f} s")
    del build
    jax.clear_caches()

    print("\n=== phase: full forward, value and value+grad ===", flush=True)
    n_total = float(sum(N_DET))
    logits = jnp.zeros(len(FREQS))
    # A new function object per variant (see _timed). The last one is kept for the trace and
    # arithmetic legs below, which would otherwise recompile it.
    traced_vg = None
    if args.trace_only:
        if not args.trace_dir:
            raise SystemExit("--trace-only needs --trace-dir; there is nothing else to do.")
        print("  --trace-only: skipping the timing rungs.", flush=True)
    plan = [("value+grad", n_hi)] if args.trace_only else [
        (w, n) for w in ("value", "value+grad") for n in (n_lo, n_hi)
    ]
    for what, n in plan:
        value_fn, vg_fn = _make_objectives(pieces, n_total, args.sim_batch)
        fn = value_fn if what == "value" else vg_fn
        first, steady = _timed(fn, logits, ctxs[n], repeat=args.repeat)
        rows[(what, n)] = (first, steady)
        mark(f"{what} n_sims={n}")
        print(
            f"  {what:<11s} n_sims={n:>3d}   compile+first {first:8.2f} s"
            f"   steady {steady:8.3f} s",
            flush=True,
        )
        keep = (args.trace_dir or not args.skip_arith) and what == "value+grad" and n == n_hi
        if keep:
            traced_vg = fn
        del value_fn, vg_fn, fn
        if not keep:
            jax.clear_caches()

    split, grad_tax = {}, float("nan")
    if args.trace_only:
        print("\n  (phase split skipped: --trace-only ran one rung.)")
    else:
        _phase_split(rows, split, n_lo, n_hi, c_steady)
        grad_tax = rows[("value+grad", n_hi)][1] / max(rows[("value", n_hi)][1], 1e-12)
        print(f"  value+grad / value at n_sims={n_hi}: {grad_tax:.2f}x")

    print("\n=== peak memory (monotone high-water mark; increments) ===")
    print(f"  {'phase':<24s} {'device GB':>10s} {'d(device)':>10s} {'rss GB':>8s} {'d(rss)':>8s}")
    prev_dev, prev_rss = None, None
    for label, dev, rss in marks:
        d_dev = "-" if (dev is None or prev_dev is None) else f"{dev - prev_dev:+.3f}"
        d_rss = "-" if prev_rss is None else f"{rss - prev_rss:+.3f}"
        dev_s = "-" if dev is None else f"{dev:.3f}"
        print(f"  {label:<24s} {dev_s:>10s} {d_dev:>10s} {rss:>8.2f} {d_rss:>8s}")
        prev_dev, prev_rss = dev, rss
    if marks[-1][1] is None:
        print("  (device counters absent: the CPU backend does not report them; rss is the gate.)")

    arith = None

    # Written here and again after each later leg, because those legs (an extra compile, the
    # trace) may fail or be killed.
    def _payload(hist):
        return {
            "config": {
                "sht_backend": backend,
                "jax_backend": jax.default_backend(),
                "devices": [str(d) for d in jax.devices()],
                "nside": args.nside,
                "lmax": args.lmax,
                "ell_max_like": min(args.lmax, args.ell_max_like),
                "fft_mode": args.fft_mode if backend == "jht" else None,
                "n_sims": [n_lo, n_hi],
                "n_bins": n_bins,
                "repeat": args.repeat,
                "sim_devices": _sim_shard_devices(),
                "sim_batch": args.sim_batch,
            },
            "context_build_s": {"static": t_static, **{str(k): v for k, v in t_ctx.items()}},
            "coupling_build_s": {"compile_first": c_first, "steady": c_steady},
            "forward_s": {
                f"{w}/{n}": {"compile_first": v[0], "steady": v[1]} for (w, n), v in rows.items()
            },
            "phase_split_s": split,
            "grad_tax": grad_tax,
            "peak_gb": [{"phase": lb, "device": dv, "rss": rs} for lb, dv, rs in marks],
            "arithmetic": arith,
            "kernel_gap": None
            if hist is None
            else {k: v for k, v in hist.items() if k != "gaps"},
        }

    out = f"{args.out_prefix}_profile.json"

    def _write(hist):
        with open(out, "w") as fh:
            json.dump(_payload(hist), fh, indent=2)
        print(f"  wrote {out}", flush=True)

    print()
    _write(None)

    if not args.skip_arith and traced_vg is not None:
        print("\n=== arithmetic intensity (no profiler; one extra compile) ===", flush=True)
        rate = _peak_fp64_flops()
        print(f"  measured fp64   : {rate / 1e12:.2f} TFLOP/s", flush=True)
        steady_ref = rows[("value+grad", n_hi)][1]
        arith = _arithmetic_bound(traced_vg, logits, ctxs[n_hi], n_hi, steady_ref, rate)
        print(f"  static flops    : {arith['static_flops']:.4g}  (scan body counted once)")
        if backend == "ducc":
            print(
                "  NOTE: on the ducc backend the transforms are pure_callbacks into C++, "
                "so their flops never reach cost_analysis and this share is a LOWER "
                "bound on a number that is already small. Read it on jht."
            )
        print(
            f"  arithmetic      : {arith['arith_s_low'] * 1e3:.3f} ms to "
            f"{arith['arith_s_high'] * 1e3:.3f} ms of the {steady_ref:.2f} s measured"
        )
        print(
            f"  ARITHMETIC SHARE: {arith['arith_frac_low'] * 100:.5f}% to "
            f"{arith['arith_frac_high'] * 100:.5f}%"
            + (
                "   -> NOT arithmetic-bound: the cost is kernel launches and memory"
                if arith["arith_frac_high"] < 0.05
                else "   -> arithmetic is a real share; read the bracket"
            ),
            flush=True,
        )
        _write(None)

    hist = None
    if args.trace_dir:
        print(
            f"\n=== kernel-gap histogram (value+grad, {args.trace_repeat} traced call(s)) ===",
            flush=True,
        )
        vg_fn = traced_vg
        # Near the steady state if the executable was reused, near the compile time if not.
        t0 = time.perf_counter()
        jax.block_until_ready(vg_fn(logits, ctxs[n_hi]))
        t_warm = time.perf_counter() - t0
        steady_ref = rows[("value+grad", n_hi)][1]
        print(
            f"  warm-up call    : {t_warm:.3f} s vs steady {steady_ref:.3f} s and "
            f"compile {rows[('value+grad', n_hi)][0]:.1f} s"
            + ("  (reused)" if t_warm < 3 * steady_ref else "  (RECOMPILED?)"),
            flush=True,
        )
        # Capturing several long calls can abort with CUDA_ERROR_LAUNCH_FAILED, and the histogram
        # needs the kernel sequence of one call only; hence --trace-repeat 1 by default.
        try:
            with jax.profiler.trace(args.trace_dir):
                for _ in range(args.trace_repeat):
                    jax.block_until_ready(vg_fn(logits, ctxs[n_hi]))
            hist = _kernel_gap_histogram(args.trace_dir)
        except Exception as exc:  # report what was kept, then re-raise
            print(f"  TRACE LEG FAILED: {type(exc).__name__}: {exc}", flush=True)
            print(
                f"  The timings and the memory table are already in {out} and are "
                "unaffected -- only the kernel-gap histogram is missing. Re-run with "
                "--trace-dir alone against a warm process, or drop it.",
                flush=True,
            )
            raise
        if hist is None:
            print("  no device stream in the trace.")
            print("  On CPU this is the answer, not a failure: augr's ducc transforms are")
            print("  pure_callbacks into C++, so they are invisible as device kernels and")
            print("  the launch-latency question is not even posed on this backend.")
        else:
            _print_gap_histogram(hist)
        del vg_fn
        jax.clear_caches()
        _write(hist)


def run_nside_ladder(args):
    """Fit the per-sim value+grad time to a power of nside; writes JSON.

    At each nside the per-sim time is the slope between two n_sims just above that
    resolution's Hartlap floor. Use three or more resolutions: two leave no residual to check
    the fit.
    """
    rows = []
    out = f"{args.out_prefix}_nside_ladder.json"

    def _write(fit):
        # Rewritten after every rung, so a later failure keeps the finished ones.
        payload = {"config": {"sht_backend": sht.get_sht_backend(),
                              "jax_backend": jax.default_backend(),
                              "fft_mode": args.fft_mode,
                              "lmax_factor": args.lmax_factor, "repeat": args.repeat,
                              "sim_devices": _sim_shard_devices(),
                              "sim_batch": args.sim_batch,
                              "ell_max_like": args.ell_max_like,
                              "xla_mem_fraction": os.environ.get(
                                  "XLA_PYTHON_CLIENT_MEM_FRACTION")},
                   "rungs": rows, "fit": fit}
        with open(out, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"  wrote {out}", flush=True)

    for nside in args.nside_ladder:
        lmax = round(args.lmax_factor * nside)
        pieces = _static_pieces(
            nside, lmax, args.delta_ell, args.ell_per_bin_below, args.ell_max_like
        )
        n_bins = int(np.asarray(pieces["bm"]).shape[0])
        n_lo = n_bins + 3  # just above the Hartlap floor
        counts = tuple(args.ladder_n_sims) if args.ladder_n_sims else (n_lo, 2 * n_lo)
        if min(counts) <= n_bins + 2:
            raise ValueError(
                f"--ladder-n-sims {counts} at nside={nside}: Hartlap needs "
                f"n_sims > n_bins + 2 = {n_bins + 2}."
            )
        print(
            f"\n########## nside={nside} lmax={lmax} bins={n_bins} "
            f"sims={','.join(str(n) for n in counts)} ##########",
            flush=True,
        )
        steady, first, peak_dev = {}, {}, {}
        for n in counts:
            ctx = jax.block_until_ready(_mc_ctx(pieces, 0, n))
            _, vg_fn = _make_objectives(pieces, float(sum(N_DET)), args.sim_batch)
            first[n], steady[n] = _timed(vg_fn, jnp.zeros(len(FREQS)), ctx, repeat=args.repeat)
            peak_dev[n] = _peak_device_gb()
            print(
                f"  value+grad n_sims={n:>4d}  compile+first {first[n]:8.1f} s  "
                f"steady {steady[n]:8.3f} s  peak device {peak_dev[n]} GB  "
                f"rss {_peak_rss_gb():.2f} GB",
                flush=True,
            )
            del ctx, vg_fn
            jax.clear_caches()
        per_sim = None
        if len(counts) >= 2:
            lo, hi = min(counts), max(counts)
            per_sim = (steady[hi] - steady[lo]) / (hi - lo)
            print(f"  per-sim body: {per_sim:.4f} s", flush=True)
        else:
            print("  one n_sims in this process: no per-sim slope.", flush=True)
        # Running maxima: a rung's peak includes the earlier rungs.
        rows.append({"nside": nside, "lmax": lmax, "n_bins": n_bins,
                     "n_sims": list(counts), "steady_s": [steady[n] for n in counts],
                     "compile_first_s": [first[n] for n in counts],
                     "peak_device_gb_after": [peak_dev[n] for n in counts],
                     "per_sim_s": per_sim,
                     "peak_device_gb": _peak_device_gb(), "peak_rss_gb": _peak_rss_gb()})
        _write(None)

    print("\n=== measured resolution scaling ===")
    print(f"  {'nside':>6} {'bins':>5} {'per-sim':>10}")
    for r in rows:
        ps = "n/a" if r["per_sim_s"] is None else f"{r['per_sim_s']:.4f}s"
        print(f"  {r['nside']:>6} {r['n_bins']:>5} {ps:>10}")
    fit = None
    fit_rows = [r for r in rows if r["per_sim_s"] is not None]
    if len(fit_rows) >= 2:
        x = np.log(np.array([r["nside"] for r in fit_rows], dtype=float))
        y = np.log(np.array([r["per_sim_s"] for r in fit_rows], dtype=float))
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        fit = {"exponent": float(slope), "log_residuals": resid.tolist()}
        print(f"  per_sim ~ nside^{slope:.3f}   (max |log resid| {np.abs(resid).max():.3f})")
        if len(fit_rows) == 2:
            print("  TWO POINTS: this exponent has no residual to check it against.")
        print(
            "  An EVALUATION costs this times n_sims. With --ell-max-like capping the "
            "bandpowers, n_bins (and so the Hartlap sim floor) is constant across "
            "rungs, so the evaluation exponent equals the per-sim one."
        )
    _write(fit)


def main():
    """Parse the options and run the selected mode."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode",
        choices=["demo", "stability", "beam", "both", "ladder", "profile", "nside-ladder"],
        default="demo",
    )
    p.add_argument("--n-sims", type=int, default=12)
    p.add_argument(
        "--n-sims-ladder",
        type=int,
        nargs="+",
        default=[12, 24, 48, 96],
        help="ladder: n_sims rungs to sweep",
    )
    p.add_argument("--nside", type=int, default=16)
    p.add_argument("--lmax", type=int, default=24)
    p.add_argument("--n-batches", type=int, default=4, help="stability: # CRN ensembles")
    p.add_argument(
        "--optimizer",
        choices=["adam", "lbfgs"],
        default="adam",
        help="demo: adam = re-randomized-CRN stochastic descent (the fix); "
        "lbfgs = fixed-CRN baseline (exhibits the optimism gap).",
    )
    p.add_argument("--steps", type=int, default=60, help="demo (adam): number of Adam steps")
    p.add_argument(
        "--lr", type=float, default=0.05, help="demo (adam): Adam learning rate on logits"
    )
    p.add_argument(
        "--resample-every",
        type=int,
        default=1,
        help="demo (adam): re-draw the train CRN ensemble every K steps (1 = fresh each step).",
    )
    p.add_argument("--maxiter", type=int, default=12, help="demo (lbfgs): L-BFGS-B max iters")
    p.add_argument(
        "--n-test-ensembles",
        type=int,
        default=3,
        help="demo: # disjoint held-out TEST ensembles for the generalization check.",
    )
    p.add_argument("--backend", choices=["ducc", "jht"], default="ducc")
    p.add_argument(
        "--fft-mode",
        choices=["unrolled", "looped"],
        default="looped",
        help="jht azimuth FFT mode (jht backend only). 'looped' is what production "
        "uses; 'unrolled' compiles one kernel per ring length, so its compile time "
        "and host memory grow with nside.",
    )
    p.add_argument(
        "--out-prefix", default="grad_char_ladder", help="ladder/demo: JSON/PNG output path prefix"
    )
    p.add_argument(
        "--profile-n-sims",
        type=int,
        nargs=2,
        default=[6, 12],
        metavar=("LO", "HI"),
        help="profile: the two n_sims rungs the per-sim/fixed split is regressed on.",
    )
    p.add_argument(
        "--repeat", type=int, default=3, help="profile: steady-state repeats per timing (median)."
    )
    p.add_argument(
        "--sim-batch",
        type=int,
        default=1,
        help="sims vmapped into each step of the per-sim map (per device when sharded). "
        "The sim axis is sharded over every visible device unless AUGR_SIM_NO_SHARD=1.",
    )
    p.add_argument(
        "--trace-dir",
        default=None,
        help="profile: capture a JAX profiler trace here and report the kernel-gap "
        "histogram. Needs a device stream, so it is a GPU-backend diagnostic.",
    )
    p.add_argument(
        "--delta-ell",
        type=int,
        default=35,
        help="bin width above --ell-per-bin-below (SignalModel's default; the "
        "measured sigma(r) is insensitive to it above ell=30).",
    )
    p.add_argument(
        "--ell-per-bin-below",
        type=int,
        default=30,
        help="per-ell bins below this multipole -- the reionization bump, which is "
        "where a space mission's constraint actually lives.",
    )
    p.add_argument(
        "--ell-max-like",
        type=int,
        default=300,
        help="last multipole of the r likelihood's bandpowers, independent of the map "
        "--lmax (capped at it). Cleaning and delensing still run to --lmax; r lives "
        "at ell < ~300, so the bin count -- and the Hartlap floor -- stop growing "
        "with resolution.",
    )
    p.add_argument(
        "--nside-ladder",
        type=int,
        nargs="+",
        default=[64, 128, 192],
        help="nside-ladder: resolutions to measure the per-sim scaling exponent over.",
    )
    p.add_argument(
        "--lmax-factor",
        type=float,
        default=1.5,
        help="nside-ladder: lmax = factor * nside at every rung, so the exponent is "
        "measured along the line the production configs actually sit on.",
    )
    p.add_argument(
        "--ladder-n-sims",
        type=int,
        nargs="+",
        default=None,
        help="nside-ladder: sim counts to time at every rung, replacing the default "
        "(n_bins+3, 2*(n_bins+3)). One count per process is the high-nside mode: a "
        "second program in the same process can fail on a fragmented GPU pool when "
        "one evaluation nearly fills the card. A single count gives no per-sim slope.",
    )
    p.add_argument(
        "--skip-arith",
        action="store_true",
        help="profile: skip the arithmetic-intensity bound. It costs one extra "
        "compile (the cost analysis needs a Compiled and re-lowering does not hit "
        "the cache), and it is the no-profiler answer to launch- vs arithmetic-bound.",
    )
    p.add_argument(
        "--trace-repeat",
        type=int,
        default=1,
        help="profile: calls to capture inside the profiler (default 1). The gap "
        "histogram needs one call's kernel sequence, not an average, and tracing a "
        "105 s call three times is what appears to overrun the device tracer.",
    )
    p.add_argument(
        "--trace-only",
        action="store_true",
        help="profile: skip the timing rungs and compile only value+grad at the high "
        "rung, for a re-run that just wants the kernel-gap histogram. At nside=128 "
        "that is one ~23 min compile instead of four.",
    )
    args = p.parse_args()

    sht.set_sht_backend(args.backend)
    print(f"SHT backend: {sht.get_sht_backend()}")
    if args.backend == "jht":
        import jht

        jht.set_azimuth_fft_mode(args.fft_mode)
        print(f"jht azimuth FFT mode: {jht.get_azimuth_fft_mode()}")

    if args.mode == "ladder":
        print("\n########## MODE: ladder ##########")
        run_ladder(args)
        return

    if args.mode == "nside-ladder":
        print("\n########## MODE: nside-ladder ##########")
        run_nside_ladder(args)
        return

    if args.mode == "profile":
        print("\n########## MODE: profile ##########")
        run_profile(args)
        return

    # One var_pix_ref for all ensembles, so that only the sims differ. It is None for the MASTER
    # estimator, which has no Wiener filter.
    print("Calibrating shared var_pix_ref ...")
    cal_ctx, _, _ = build_contexts(
        0, args.n_sims, nside=args.nside, lmax=args.lmax,
        delta_ell=args.delta_ell, ell_per_bin_below=args.ell_per_bin_below,
    )
    var_pix_ref = cal_ctx.var_pix_ref
    print(
        "  var_pix_ref = none (MASTER: no Wiener filter)"
        if var_pix_ref is None
        else f"  var_pix_ref = {var_pix_ref:.4e}"
    )

    if args.mode in ("demo", "both"):
        print("\n########## MODE: demo ##########")
        run_demo(args, var_pix_ref)
    if args.mode in ("stability", "both"):
        print("\n########## MODE: stability ##########")
        run_stability(args, var_pix_ref)
    if args.mode == "beam":
        print("\n########## MODE: beam ##########")
        run_beam(args, var_pix_ref)


if __name__ == "__main__":
    main()
