"""spectrum_stages.py — cut-sky masked-Wiener Monte-Carlo spectrum stage.

The full-sky in-house path (:func:`augr.nilc_forecast.nilc_spectra`) forms cleaned
B-mode spectra with ``alm2cl`` and a scalar ``1/f_sky`` correction — it does not model
realistic sky coverage, where the spin-2 E/B split is ambiguous and the leaked-E
*cosmic variance* inflates the B error bars by a mask-dependent factor. This module is
the cut-sky replacement: a Monte-Carlo ensemble that, per sim,

1. builds a per-band sky (CMB E+B + optional PySM FG) + noise,
2. runs a **spin-2 Q/U cleaner** (``clean_e=True``) → cleaned Q/U map at the common
   resolution ``B_c``,
3. estimates the cut-sky ``C_ℓ^{BB}`` with the masked-Wiener filter
   (:func:`augr.masking.masked_wiener_bb`) and bins it,
4. debiases (multiplicative transfer ``F_b`` + additive E→B leakage),

and returns the per-sim debiased bandpowers plus their Monte-Carlo covariance
(:func:`augr.covariance.mc_bandpower_covariance`) for
``FisherForecast(external_covariance=...)``.

Transfer / leakage via projection (not re-cleaning)
---------------------------------------------------
The multiplicative transfer ``F_b`` (filter suppression of true B) and the additive
E→B leakage template come from **projecting the CMB component of each sim through that
sim's own cleaner weights**, not from separately re-cleaning B-only / E-only sims. For
a *blind* ILC the weights are realization-dependent (derived from the full data), so
re-cleaning a foreground-free B-only sim would solve a different (noise-only)
covariance and measure the transfer of a differently-weighted map. Projecting the CMB
component through the matched full-sim weights — exactly the decomposition
:func:`augr.nilc_forecast.nilc_spectra` already uses for ``nl_post`` / ``cl_residual_fg``
— is self-consistent and keeps ``F_b`` / leakage free of noise and FG-residual
contamination. On the full sky a pure-E map carries no B and vice versa, so
``result.project`` (B) and ``result.project_e`` (E) cleanly separate the cleaned CMB-B
(transfer) from the cleaned CMB-E (leakage) out of the single ``cmb_qu`` band set.

Because the leakage enters the debias as a per-bin *additive constant* and the transfer
as a per-bin *multiplicative rescale*, neither shifts the **covariance** beyond the
deterministic ``Cov_debiased = diag(1/F) · Cov(C_rec) · diag(1/F)`` — they set the data
vector, while the σ(r) width is carried by ``Cov(C_rec)`` rescaled onto the true,
beam-free bandpower scale (matching the Fisher Jacobian).

Conventions follow :mod:`augr.masking`: galactic-frame maps, sharp ``|b|``-cut mask
folded into ``inv_noise``, signal priors fixed at r=0 (lensed EE / lensing BB) and
beamed by ``B_c`` so the transfer absorbs ``B_c²`` on debias.
"""

from __future__ import annotations

import dataclasses
import functools
import os
from dataclasses import dataclass

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import masking as mk
from . import sht
from .cleaning import Cleaner
from .compsep_sims import (
    HarmonicSky,
    _beam_fg_eb,
    assemble_band_maps,
    beam_harmonic_sky,
    fg_model_is_static,
    harmonic_sky,
    static_fg_eb_alm,
)
from .covariance import mc_bandpower_covariance
from .instrument import beam_bl
from .parallel import parallel_map
from .pseudo_cl_jax import MasterBBJax
from .sht import alm_size, synthesis_pol
from .spectra import CMBSpectra


@dataclass(frozen=True)
class CutskyMC:
    """Output of :func:`mc_cutsky_bandpowers`: debiased bandpowers + MC covariance.

    Attributes
    ----------
    debiased_bandpowers
        Per-sim debiased binned ``C_b^{BB}`` (beam-free, true scale), ``(n_sims,
        n_bins)`` — the ensemble whose sample covariance is :attr:`covariance` and
        whose mean is :attr:`mean_bandpower`.
    covariance
        Hartlap-corrected MC covariance ``(n_bins, n_bins)`` for
        ``FisherForecast(external_covariance=...)``.
    transfer, leakage
        The debias pieces: multiplicative transfer ``F_b`` (from the cleaned CMB-B
        through the masked-Wiener filter) and additive E→B leakage template ``leak_b``
        (from the cleaned CMB-E), each ``(n_bins,)``.
    mean_bandpower
        Ensemble-mean debiased bandpower ``(n_bins,)`` (the data vector; not used by
        the σ(r) width, which depends only on the Jacobian and covariance).
    f_sky
        Realized sky fraction ``⟨mask⟩``.
    n_sims, var_pix_ref
        Ensemble size and the per-pixel noise variance used in the Wiener filter's
        ``inv_noise`` (a filter knob; a mismatch only de-tunes the filter, absorbed by
        ``F_b``).
    rec_full
        The RAW (pre-debias) per-sim bandpowers ``(n_sims, n_bins)``, before the
        ``F_b`` / ``leak_b`` correction is applied. Optional (``None`` by default);
        populated by :func:`mc_cutsky_bandpowers`. Lets a caller cross-debias one
        ensemble's raw recs with another ensemble's frozen ``transfer`` / ``leakage``
        (e.g. an SBC train/test split — see ``augr.sbc``).
    rec_transfer
        The per-sim RAW transfer-leg bandpowers ``(n_sims, n_bins)`` (cleaned CMB-B
        through the filter) whose mean over ``true_bb_binned`` is :attr:`transfer`;
        gives the transfer's MC error. Populated by :func:`mc_cutsky_bandpowers`.
    wiener_max_rel_residual, wiener_max_n_iter
        Worst final CG relative residual and largest iteration count over every
        masked-Wiener solve in the ensemble (see :func:`mc_cutsky_bandpowers`).
    """

    debiased_bandpowers: np.ndarray
    covariance: np.ndarray
    transfer: np.ndarray
    leakage: np.ndarray
    mean_bandpower: np.ndarray
    f_sky: float
    n_sims: int
    var_pix_ref: float
    rec_full: np.ndarray | None = None
    rec_transfer: np.ndarray | None = None
    wiener_max_rel_residual: float | None = None
    wiener_max_n_iter: int | None = None


def beamed_prior(cl: jax.Array, common_fwhm_arcmin: float, lmax: int) -> jax.Array:
    """Beam a beam-free signal prior by the common-resolution beam ``B_c²``.

    The masked-Wiener priors describe the *data* (beamed) covariance, so the lensed-EE
    / lensing-BB priors are multiplied by ``beam_bl(ℓ, B_c)²``; the transfer ``F_b``
    then absorbs the ``B_c²`` and debias recovers the beam-free ``C_ℓ``.
    """
    bl = beam_bl(jnp.arange(int(lmax) + 1, dtype=float), float(common_fwhm_arcmin))
    return jnp.clip(jnp.asarray(cl)[: int(lmax) + 1], 0.0, None) * bl**2


def cutsky_bb_bandpower(
    cleaned_qu: jax.Array,
    inv_noise: jax.Array,
    cl_ee_prior: jax.Array,
    cl_bb_prior: jax.Array,
    *,
    bin_matrix: jax.Array,
    ell_min: int,
    nside: int,
    lmax: int,
    max_iter: int = 1000,
    tol: float = 1e-8,
    precond=None,
    return_info: bool = False,
):
    """Raw binned ``C_b^{BB}`` of one cleaned Q/U map via the masked-Wiener estimator.

    Thin compose of :func:`augr.masking.masked_wiener_bb` (filter-suppressed,
    leakage-contaminated per-ℓ B power) and :func:`augr.masking.bin_spectrum`. The
    debias (:func:`augr.masking.debias_bandpower`) is applied at the ensemble level by
    :func:`mc_cutsky_bandpowers`. ``precond`` / ``return_info`` pass through to
    :func:`augr.masking.masked_wiener_eb_alm`; ``return_info`` gives ``(binned,
    SolveInfo)``.
    """
    out = mk.masked_wiener_bb(
        cleaned_qu,
        inv_noise,
        cl_ee_prior,
        cl_bb_prior,
        nside=int(nside),
        lmax=int(lmax),
        max_iter=max_iter,
        tol=tol,
        precond=precond,
        return_info=return_info,
    )
    if return_info:
        cl, info = out
        return mk.bin_spectrum(cl, bin_matrix, ell_min), info
    return mk.bin_spectrum(out, bin_matrix, ell_min)


def cutsky_bb_bandpower_dense(
    cleaned_qu_legs: jax.Array,
    inv_noise: jax.Array,
    factor: mk.WienerFactor,
    *,
    bin_matrix: jax.Array,
    ell_min: int,
    nside: int,
    lmax: int,
    return_info: bool = False,
):
    """Raw binned ``C_b^{BB}`` of a stack of cleaned Q/U maps ``(n, 2, npix)`` → ``(n, n_bins)``.

    :func:`cutsky_bb_bandpower` with the direct solve
    (:func:`augr.masking.masked_wiener_bb_dense`): every map in one pair of triangular
    solves. ``return_info`` gives ``(binned, SolveInfo)`` with per-map residuals.
    """
    out = mk.masked_wiener_bb_dense(
        cleaned_qu_legs, inv_noise, factor, nside=int(nside), lmax=int(lmax),
        return_info=return_info,
    )
    cl, info = out if return_info else (out, None)
    binned = jax.vmap(lambda c: mk.bin_spectrum(c, bin_matrix, ell_min))(cl)
    return (binned, info) if return_info else binned


_WIENER_LEGS = ("data", "transfer (CMB B)", "leakage (CMB E)", "fg_residual")


def _wiener_unconverged(n_iter, rel_residual, max_iter: int, tol: float):
    """True where a CG solve stopped at ``max_iter`` with its residual still above ``tol``."""
    return (n_iter >= max_iter) & (rel_residual > tol)


def _build_wiener_precond(inv_noise, cl_ee_prior, cl_bb_prior, *, nside, lmax, enabled, ell_split):
    """The masked-Wiener preconditioner, or ``None`` when ``enabled`` is False."""
    if not enabled:
        return None
    return mk.wiener_preconditioner(
        inv_noise, cl_ee_prior, cl_bb_prior, nside=int(nside), lmax=int(lmax),
        ell_split=ell_split,
    )


def _cleaned_b_qu(result, band_qu: jax.Array) -> jax.Array:
    """Cleaned **B-only** Q/U from projecting ``band_qu`` through the B weights."""
    b_alm = result.project(band_qu)
    _t, q, u = synthesis_pol(
        jnp.zeros_like(b_alm),
        jnp.zeros_like(b_alm),
        b_alm,
        lmax=result.lmax,
        nside=result.nside,
    )
    return jnp.stack([q, u], axis=0)


def _cleaned_e_qu(result, band_qu: jax.Array) -> jax.Array:
    """Cleaned **E-only** Q/U from projecting ``band_qu`` through the E weights."""
    e_alm = result.project_e(band_qu)
    _t, q, u = synthesis_pol(
        jnp.zeros_like(e_alm),
        e_alm,
        jnp.zeros_like(e_alm),
        lmax=result.lmax,
        nside=result.nside,
    )
    return jnp.stack([q, u], axis=0)


def _build_sim(
    seed: int,
    *,
    freqs_ghz,
    beam_fwhm_arcmin,
    w_inv,
    nside,
    lmax,
    fg_model,
    r_in,
    cl_ee,
    spectra,
    hit_map,
    knee_ell,
    alpha_knee,
    bandpasses=None,
):
    """One sim's beamed sky + total band maps. Returns ``(sky, total)``."""
    hsky = harmonic_sky(
        tuple(freqs_ghz),
        spectra=spectra,
        r_in=float(r_in),
        nside=int(nside),
        lmax=int(lmax),
        fg_model=fg_model,
        cmb_seed=int(seed),
        cl_ee=cl_ee,
        bandpasses=bandpasses,
    )
    sky = beam_harmonic_sky(hsky, tuple(beam_fwhm_arcmin))
    total = assemble_band_maps(
        sky,
        jnp.asarray(w_inv),
        hit_map,
        noise_key=jax.random.PRNGKey(int(seed)),
        knee_ell=knee_ell,
        alpha_knee=alpha_knee,
    )
    return sky, total


def _one_sim(bundle: dict, seed: int):
    """One MC realization: build sim → clean → the three masked-Wiener legs.

    Module-level (not a closure) so it is picklable under the spawn pool; the per-sim
    invariant inputs travel in ``bundle`` (see :func:`mc_cutsky_bandpowers`), bound via
    ``functools.partial`` so the bundle is pickled once per chunk, not per sim. The serial
    path calls it identically, so results are bit-identical to the worker count.
    """
    sky, total = _build_sim(seed, **bundle["sim_kw"])
    cleaner = bundle["cleaner"]
    beams = bundle["beam_fwhm_arcmin"]
    lmax, nside = bundle["lmax"], bundle["nside"]
    result = cleaner(total, beams, lmax=lmax, nside=nside)
    priors = (bundle["inv_noise"], bundle["cl_ee_prior"], bundle["cl_bb_prior"])
    bp_kw = dict(bundle["bp_kw"], return_info=True)
    legs = (
        result.cleaned_qu(),
        _cleaned_b_qu(result, sky.cmb_qu),
        _cleaned_e_qu(result, sky.cmb_qu),
    )
    out = [cutsky_bb_bandpower(qu, *priors, **bp_kw) for qu in legs]
    recs = tuple(np.asarray(rec) for rec, _ in out)
    n_iter = np.array([int(info.n_iter) for _, info in out])
    rel = np.array([float(info.rel_residual) for _, info in out])
    return (*recs, n_iter, rel)


def mc_cutsky_bandpowers(
    *,
    cleaner: Cleaner,
    freqs_ghz,
    beam_fwhm_arcmin,
    w_inv,
    nside: int,
    lmax: int,
    mask: jax.Array,
    cl_ee: jax.Array,
    cl_bb_prior_unbeamed: jax.Array,
    bin_matrix: jax.Array,
    ell_min: int,
    true_bb_binned: jax.Array,
    n_sims: int,
    base_seed: int = 0,
    fg_model: str | None = "d1s1",
    r_in: float = 0.0,
    hit_map: jax.Array | None = None,
    var_pix_ref: float | None = None,
    knee_ell: jax.Array | None = None,
    alpha_knee: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-8,
    workers: int = 1,
    spectra: CMBSpectra | None = None,
    bandpasses=None,
    wiener_precond: bool = True,
    wiener_ell_split: int | None = 32,
) -> CutskyMC:
    """Run the cut-sky masked-Wiener MC ensemble → debiased bandpowers + covariance.

    The ``cleaner`` MUST be a spin-2 Q/U cleaner (built with ``clean_e=True``, e.g.
    ``nilc_cleaner(clean_e=True)``); each sim is cleaned once and the data / transfer /
    leakage legs are projected from that single result (see module docstring).

    Parameters
    ----------
    cleaner
        A spin-2 :class:`augr.cleaning.Cleaner` (``clean_e=True``).
    freqs_ghz, beam_fwhm_arcmin, w_inv
        Per-band centers [GHz], beams [arcmin], white-noise power [μK²·sr].
    nside, lmax
        HEALPix resolution and band limit.
    mask
        Binary/weight mask ``(npix,)`` (folded into ``inv_noise``).
    cl_ee
        Lensed EE on ℓ=0..lmax — the source of the CMB E realization AND (beamed by
        ``B_c``) the masked-Wiener EE prior. Use
        ``delensing.load_lensing_spectra().cl_ee_len``.
    cl_bb_prior_unbeamed
        Lensing BB on ℓ=0..lmax — the masked-Wiener BB prior at r=0 (beamed by ``B_c``).
    bin_matrix, ell_min
        Binning from the forecast ``SignalModel`` (so the MC bins match the Fisher bins
        exactly). ``bin_matrix`` is ``(n_bins, n_ells)`` over ``[ell_min, ell_max]``.
    true_bb_binned
        Binned input ``C_b^{BB}`` (beam-free) at ``r_in`` — the transfer denominator.
    n_sims, base_seed
        Ensemble size and the first CRN seed (sims use ``base_seed .. base_seed +
        n_sims - 1``; the ``var_pix_ref`` setup clean uses ``base_seed + n_sims``).
    fg_model, r_in
        PySM preset (``None`` = CMB-only) and the input tensor ratio of the sims.
    hit_map
        Relative exposure ``(npix,)``; ``None`` → uniform.
    var_pix_ref
        Wiener-filter per-pixel noise variance [μK²]. ``None`` → estimated from a
        representative cleaned-noise map (recommended). A filter knob only: a mismatch
        de-tunes the filter (absorbed by ``F_b``), it does not bias the result.
    knee_ell, alpha_knee
        Optional 1/f noise (``None`` → white).
    workers
        Process-pool workers for the ensemble (``1`` → serial). ``>1`` runs the per-sim
        loop over a spawn pool and requires a **picklable** ``cleaner``:
        :func:`augr.cleaning.nilc_cleaner` qualifies (it returns a ``functools.partial`` of
        the module-level ``nilc_clean``); ``cmilc_cleaner`` does not yet, so use serial with
        cMILC. Results are bit-identical to the worker count (per-sim CRN seeds). BLAS is
        pinned to 1 thread in workers, so ducc threads follow ``DUCC0_NUM_THREADS`` /
        ``OMP_NUM_THREADS`` — keep ``workers × ducc-threads ≈ cpu_count`` to avoid
        oversubscription (see ``reference_ducc_omp_threading``).
    spectra
        ``CMBSpectra`` provider (default: a fresh ``CMBSpectra()``).
    bandpasses
        Optional per-band ``Bandpass`` to bandpass-integrate the foreground sims
        (match the cleaner's color-corrected SEDs); ``None`` → monochromatic.
    max_iter, tol
        Masked-Wiener CG budget and relative-residual tolerance. Any solve that ends
        at ``max_iter`` above ``tol`` raises ``RuntimeError``: an unconverged filter
        depends on the data and biases the debias.
    wiener_precond, wiener_ell_split
        Build :func:`augr.masking.wiener_preconditioner` once (exact block on
        ``ℓ ≤ wiener_ell_split``; ``None`` = diagonal only) and use it in every solve.
        It changes iteration counts, not the solution; the block costs
        ``2((ell_split+1)² − 4)`` operator applications (~3 min at nside 128).
    """
    spectra = CMBSpectra() if spectra is None else spectra
    freqs_ghz = tuple(float(f) for f in freqs_ghz)
    beam_fwhm_arcmin = tuple(float(b) for b in beam_fwhm_arcmin)
    npix = 12 * int(nside) ** 2
    hit_map = jnp.ones(npix) if hit_map is None else jnp.asarray(hit_map)
    common_fwhm = float(min(beam_fwhm_arcmin))
    cl_ee_prior = beamed_prior(cl_ee, common_fwhm, lmax)
    cl_bb_prior = beamed_prior(cl_bb_prior_unbeamed, common_fwhm, lmax)

    sim_kw = dict(
        freqs_ghz=freqs_ghz,
        beam_fwhm_arcmin=beam_fwhm_arcmin,
        w_inv=w_inv,
        nside=nside,
        lmax=lmax,
        fg_model=fg_model,
        r_in=r_in,
        cl_ee=cl_ee,
        spectra=spectra,
        hit_map=hit_map,
        knee_ell=knee_ell,
        alpha_knee=alpha_knee,
        bandpasses=bandpasses,
    )

    # var_pix_ref: the cleaned-map noise variance at the maximum-exposure pixel (filter
    # knob, inv_noise_map's convention), from one setup clean's cleaned-noise map.
    if var_pix_ref is None:
        sky0, total0 = _build_sim(base_seed + n_sims, **sim_kw)
        res0 = cleaner(total0, beam_fwhm_arcmin, lmax=lmax, nside=nside)
        noise0 = total0 - sky0.cmb_qu - sky0.fg_qu
        cn = _cleaned_b_qu(res0, noise0) + _cleaned_e_qu(res0, noise0)
        var_pix_ref = mk.var_pix_ref_from_noise(cn, hit_map, mask)

    inv_noise = mk.inv_noise_map(hit_map, var_pix_ref, mask=mask)
    precond = _build_wiener_precond(
        inv_noise, cl_ee_prior, cl_bb_prior, nside=nside, lmax=lmax,
        enabled=wiener_precond, ell_split=wiener_ell_split,
    )

    bp_kw = dict(
        bin_matrix=jnp.asarray(bin_matrix),
        ell_min=int(ell_min),
        nside=int(nside),
        lmax=int(lmax),
        max_iter=max_iter,
        tol=tol,
        precond=precond,
    )

    bundle = {
        "sim_kw": sim_kw,
        "cleaner": cleaner,
        "beam_fwhm_arcmin": beam_fwhm_arcmin,
        "lmax": lmax,
        "nside": nside,
        "inv_noise": inv_noise,
        "cl_ee_prior": cl_ee_prior,
        "cl_bb_prior": cl_bb_prior,
        "bp_kw": bp_kw,
    }
    seeds = list(range(int(base_seed), int(base_seed) + int(n_sims)))
    # workers > 1 needs a picklable `cleaner` (nilc_cleaner is picklable; cmilc_cleaner is
    # not yet) — the bundle rides on the partial, pickled ~once per chunk.
    chunksize = max(1, len(seeds) // (workers * 2)) if workers > 1 else 1
    out = parallel_map(
        functools.partial(_one_sim, bundle), seeds, workers=workers, chunksize=chunksize
    )
    rec_full = jnp.asarray(np.stack([o[0] for o in out], axis=0))
    rec_b = jnp.asarray(np.stack([o[1] for o in out], axis=0))
    rec_e = jnp.asarray(np.stack([o[2] for o in out], axis=0))
    n_iter = np.stack([o[3] for o in out], axis=0)  # (n_sims, 3 legs)
    rel = np.stack([o[4] for o in out], axis=0)
    bad = np.asarray(_wiener_unconverged(n_iter, rel, max_iter, tol))
    if bad.any():
        i, leg = (int(x) for x in np.argwhere(bad)[0])
        raise RuntimeError(
            f"masked-Wiener CG did not converge: {int(bad.sum())} of {bad.size} solves "
            f"hit max_iter={max_iter} above tol={tol:g} (first: sim seed {seeds[i]}, "
            f"{_WIENER_LEGS[leg]} leg, rel_residual {rel[i, leg]:.2e}). Raise max_iter "
            f"or enable wiener_precond."
        )

    transfer = mk.transfer_function(rec_b, jnp.asarray(true_bb_binned))
    leakage = mk.leakage_template(rec_e)
    debiased = mk.debias_bandpower(rec_full, transfer, leakage)
    cov = mc_bandpower_covariance(debiased, hartlap=True)

    return CutskyMC(
        debiased_bandpowers=np.asarray(debiased),
        covariance=np.asarray(cov),
        transfer=np.asarray(transfer),
        leakage=np.asarray(leakage),
        mean_bandpower=np.asarray(jnp.mean(debiased, axis=0)),
        f_sky=mk.f_sky_of(mask),
        n_sims=int(n_sims),
        var_pix_ref=float(var_pix_ref),
        rec_full=np.asarray(rec_full),
        rec_transfer=np.asarray(rec_b),
        wiener_max_rel_residual=float(rel.max()),
        wiener_max_n_iter=int(n_iter.max()),
    )


# ---------------------------------------------------------------------------
# differentiable (jax.grad-in-w_inv) cut-sky MC
# ---------------------------------------------------------------------------
#
# :func:`mc_cutsky_bandpowers` above is the forward path: a process-pool ensemble
# returning numpy arrays, right for large-nsims forecasts but NOT differentiable
# (parallel_map + np.asarray break the JAX trace, and each sim rebuilds the PySM /
# synalm sky inside the loop, which is not traceable either).
#
# The pair below is the differentiable sibling for end-to-end instrument
# optimization. It splits the work at the traceability boundary:
#
#   * :func:`make_cutsky_mc_context` (EAGER) does the non-traceable, design-
#     independent work ONCE: the per-sim **unbeamed** HarmonicSky ensemble (PySM
#     emission + synalm draws) and the frozen Wiener-filter ``inv_noise`` (a fiducial
#     ``var_pix_ref``). Beaming is deferred to the traced forward.
#   * :func:`mc_cutsky_cov_traced` (TRACED) beams the sky in-trace, then runs noise ->
#     clean -> masked-Wiener -> bandpowers -> debias -> sample covariance, all
#     ``jnp``, as a function of the per-band noise amplitude ``w_inv`` AND the per-band
#     beams (FWHM + shape ``p``). Compose it with
#     ``optimize.sigma_r_from_external_cov`` for a ``jax.grad``-able map-based σ(r).
#
# The differentiable levers here are ``w_inv`` (set by NET / n_det / efficiency /
# mission_years / f_sky) and the per-band **beams** (``beam_fwhm`` / ``beam_p``,
# default to the frozen reference for the noise-only path). The cleaner's discrete
# needlet-channel mask is handled by a jnp + ``stop_gradient`` mask (exact forward,
# frozen jump), so the beams flow the gradient. ``var_pix_ref`` and the Wiener prior
# are frozen at the reference design (filter knobs; a mismatch only de-tunes the
# filter and is absorbed by the transfer ``F_b``, not a bias) — the standard CRN
# treatment, here also covering the beam dependence of the filter.


class CutskyMCContext(eqx.Module):
    """Eager, design-independent precompute for :func:`mc_cutsky_cov_traced`.

    Holds the non-traceable, ``w_inv``-independent pieces of the cut-sky MC so the
    traced forward only carries the noise -> clean -> spectrum path. Built by
    :func:`make_cutsky_mc_context`; passed (un-differentiated) to
    :func:`mc_cutsky_cov_traced`.

    An ``eqx.Module`` (pytree): the array fields + the batched ``harmonic_skies`` /
    ``noise_keys`` are traced leaves, the binning / resolution / loop config are
    ``static`` (in the treedef). So the whole context can be passed as a traced
    argument to a jitted ``mc_cutsky_cov_traced`` -- different CRN ensembles share
    one compiled executable -- and the ``harmonic_skies`` leaves carry the leading
    sim axis that :func:`mc_cutsky_cov_traced`'s ``lax.map`` iterates.

    The ensemble is stored **unbeamed** (per-sim :class:`HarmonicSky` E/B alm) so
    the per-band beaming runs *inside* the traced forward — that is what makes the
    beams (FWHM + shape ``p``) differentiable design knobs alongside ``w_inv``.
    ``beam_fwhm_arcmin`` / ``beam_shape_p`` are the concrete *reference* beams (used
    for the frozen ``var_pix_ref`` filter on the Wiener path, and as the default
    when a beam design is not supplied to :func:`mc_cutsky_cov_traced`).
    """

    harmonic_skies: (
        HarmonicSky  # batched HarmonicSky (unbeamed; leaves carry a sim axis)
    )
    noise_keys: (
        jax.Array
    )  # (n_sims, 2) stacked PRNGKeys (CRN; fixed across the gradient)
    beam_fwhm_arcmin: tuple = eqx.field(
        static=True
    )  # concrete reference per-band beams
    # concrete reference shape exponents (None = Gaussian)
    beam_shape_p: tuple | None = eqx.field(static=True)
    # ``None`` on a MASTER context: the inverse-noise filter exists only for the
    # masked-Wiener estimator, which is the only branch that reads it.
    inv_noise: jax.Array | None
    cl_ee_prior: jax.Array
    cl_bb_prior: jax.Array
    bin_matrix: jax.Array
    ell_min: int = eqx.field(static=True)
    true_bb_binned: jax.Array
    hit_map: jax.Array
    knee_ell: jax.Array | None
    alpha_knee: float = eqx.field(static=True)
    nside: int = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    max_iter: int = eqx.field(static=True)
    tol: float = eqx.field(static=True)
    n_sims: int = eqx.field(static=True)
    # ``None`` on a MASTER context: it exists only to build ``inv_noise``.
    var_pix_ref: float | None = eqx.field(static=True)
    f_sky: float = eqx.field(static=True)
    # --- MASTER estimator path (default: the masked-Wiener path, unchanged) ---
    # ``mask`` is a TRACED leaf, unlike ``f_sky``: it is the sky-coverage design
    # coordinate. The Wiener path never reads it (its mask is already folded into
    # ``inv_noise``), so carrying it costs nothing there.
    mask: jax.Array | None = None
    # Lensing BB of the realization (ell = 0..lmax), stored when the sky ensemble
    # was drawn with a lensing/tensor split. It is the DENOMINATOR of the delensing
    # rescale in mc_cutsky_cov_traced(cl_bb_res=...): the sims carry full lensing B,
    # and sqrt(C_res / C_lens) turns that into the design's residual in-trace.
    cl_bb_lens_ref: jax.Array | None = None
    # ``jht.WienerPreconditioner`` for the masked-Wiener solves (built once for
    # ``inv_noise`` and the priors); ``None`` on MASTER, when disabled, or under the
    # dense solver.
    wiener_precond: tuple | None = None
    # ``masking.WienerFactor`` of the filter when ``wiener_solver == "dense"`` (``n_dof²``
    # floats: 44 GB at lmax 192). Pass the context to a jitted caller as an argument,
    # never close over it: a closed-over array is compiled in as a constant.
    wiener_factor: mk.WienerFactor | None = None
    wiener_solver: str = eqx.field(static=True, default="cg")
    estimator: str = eqx.field(static=True, default="master")
    lmax_mask: int | None = eqx.field(static=True, default=None)
    # Derived eagerly from bin_matrix (a traced leaf, so it cannot be read
    # in-trace) and therefore static. Guarantees the MASTER bins are the Fisher
    # bins rather than a parallel definition that can drift.
    master_bin_edges: tuple | None = eqx.field(static=True, default=None)
    # Which pixels the cleaner's empirical covariance is fitted on: "full" (every
    # pixel, the cleaner default) or "mask" (the analysis mask, passed as the
    # cleaner's ``cov_weight``). Global-weight cleaners only.
    cleaner_cov: str = eqx.field(static=True, default="full")
    # Per-sim, per-band calibration gains ``g`` (n_sims, n_band), or ``None``. The MASTER
    # branch scales each band's sky (CMB + FG) by ``1 + g`` before noise is added.
    band_gains: jax.Array | None = None


class CutskyMCTraced(eqx.Module):
    """Output of :func:`mc_cutsky_cov_traced` — the differentiable analogue of
    :class:`CutskyMC`, with all fields as traced ``jnp`` arrays (no ``np.asarray``).

    An ``eqx.Module`` (pytree) so ``mc_cutsky_cov_traced`` can be ``jax.jit``-ed
    (its output must be a pytree). Feed :attr:`covariance` to
    ``optimize.sigma_r_from_external_cov`` (or ``FisherForecast(external_covariance=...)``
    for the forward value).
    """

    covariance: jax.Array
    debiased_bandpowers: jax.Array
    transfer: jax.Array
    leakage: jax.Array
    mean_bandpower: jax.Array
    f_sky: float = eqx.field(static=True)
    n_sims: int = eqx.field(static=True)
    # MC-mean BB bandpowers of the cleaner's residual FOREGROUND, i.e. the
    # cleaner's own weights applied to the foreground-only maps, on the debiased
    # scale of mean_bandpower. This is the unmodelled component the fit does not
    # describe, so it is the Delta-D that drives the r-bias
    # (eig.delta_r_from_residual). None unless the traced forward was called with
    # fg_residual=True.
    fg_residual_bandpower: jax.Array | None = None
    # Worst final CG relative residual / largest iteration count over every
    # masked-Wiener solve in the ensemble. None on the MASTER branch.
    wiener_max_rel_residual: jax.Array | None = None
    wiener_max_n_iter: jax.Array | None = None
    # Per-sim raw transfer-leg bandpowers (n_sims, n_bins), whose mean over the truth
    # is `transfer` (its MC error). None on the MASTER branch.
    rec_transfer: jax.Array | None = None
    # Per-sim residual-foreground bandpowers (n_sims, n_bins) on the same debiased
    # scale; their mean is fg_residual_bandpower. Masked-Wiener branch, fg_residual.
    fg_residual_per_sim: jax.Array | None = None
    # The residual split by PySM component when the context carries fg_comp_eb_alm:
    # mean (n_comp, n_bins) and per-sim (n_sims, n_comp, n_bins), debiased scale. For
    # two components the cross is (total - first - second) / 2.
    fg_residual_components: jax.Array | None = None
    fg_residual_components_per_sim: jax.Array | None = None
    # MASTER branch, residual="unmodelled": the MC-mean bandpower the fit does not model,
    # C_full - C(cmb) - C(noise) through the cleaner's own weights, i.e. the foreground
    # residual plus every chance-correlation cross term (cmb x noise, cmb x fg,
    # noise x fg); and that cross-term part alone, unmodelled - fg_residual_bandpower.
    unmodelled_bandpower: jax.Array | None = None
    chance_bandpower: jax.Array | None = None
    # MASTER branch, residual="unmodelled", with band gains: the MC-mean change in the
    # cleaned CMB from the gains, C(project((1+g) cmb)) - C(project(cmb)) through the same
    # weights. The analysis models the CMB at unit response, so this is unmodelled too; it
    # is not part of unmodelled_bandpower (which treats the gained CMB as modelled).
    response_bandpower: jax.Array | None = None


def make_cutsky_mc_context(
    *,
    cleaner: Cleaner,
    freqs_ghz,
    beam_fwhm_arcmin,
    w_inv,
    nside: int,
    lmax: int,
    mask: jax.Array,
    cl_ee: jax.Array,
    cl_bb_prior_unbeamed: jax.Array,
    bin_matrix: jax.Array,
    ell_min: int,
    true_bb_binned: jax.Array,
    n_sims: int,
    base_seed: int = 0,
    fg_model: str | None = "d1s1",
    r_in: float = 0.0,
    hit_map: jax.Array | None = None,
    var_pix_ref: float | None = None,
    harmonic_skies: HarmonicSky | None = None,
    noise_keys: jax.Array | None = None,
    fg_eb_alm: jax.Array | None = None,
    knee_ell: jax.Array | None = None,
    alpha_knee: float = 1.0,
    max_iter: int = 1000,
    tol: float = 1e-8,
    spectra: CMBSpectra | None = None,
    bandpasses=None,
    beam_shape_p=None,
    estimator: str = "master",
    lmax_mask: int | None = None,
    split_lensing: bool = False,
    share_fg: bool = True,
    wiener_precond: bool = True,
    wiener_ell_split: int | None = 32,
    fg_comp_eb_alm=None,
    fg_seed_offset: int | None = None,
    wiener_solver: str = "cg",
    wiener_normal=None,
    wiener_factor_on_device: bool = False,
    cleaner_cov: str = "full",
    gain_rms=None,
) -> CutskyMCContext:
    """Eager precompute for the differentiable cut-sky MC.

    Builds, once, the per-sim **unbeamed** :class:`HarmonicSky` ensemble (the
    non-traceable PySM emission + ``synalm`` draws) and packs the binning / prior
    statics. For ``estimator="wiener"`` it also builds the Wiener filter
    ``inv_noise`` at a frozen ``var_pix_ref``, derived from one setup clean;
    ``estimator="master"`` (the default) never reads ``inv_noise`` and so skips
    that clean, leaving both fields ``None``.
    The per-band beaming is deferred to the *traced* forward
    (:func:`mc_cutsky_cov_traced`) so the beams (FWHM + shape ``p``) are
    differentiable design knobs in addition to ``w_inv``; ``beam_fwhm_arcmin`` /
    ``beam_shape_p`` here are the concrete *reference* beams (the frozen filter +
    the default when no beam design is supplied to the traced forward).

    Parameters mirror :func:`mc_cutsky_bandpowers`; ``w_inv`` here is the *fiducial*
    per-band noise power used to set ``var_pix_ref`` (the traced forward varies
    ``w_inv`` around it). ``var_pix_ref`` may be supplied to skip the setup clean.

    ``harmonic_skies`` / ``noise_keys`` (optional): a precomputed sky ensemble, e.g.
    from :func:`load_sky_cache` on a pysm3-less env (the aarch64 GPU). When supplied,
    the PySM foreground generation is skipped entirely (``noise_keys`` must accompany
    it, and ``var_pix_ref`` too on the Wiener path, which would otherwise need a
    freshly generated sky; ``n_sims`` is taken from the cached ensemble).
    The remaining pieces (inv_noise, priors, binning) are rebuilt locally -- they need
    no pysm3. Generate the cache once with :func:`save_sky_cache` on a pysm3-capable
    machine; this decouples the slow FG sim from the GPU forward and pins the FG
    realizations.

    ``split_lensing`` (default False) draws each sim's CMB B as separate lensing +
    tensor components and records the lensing BB spectrum on the context, which is
    the precondition for the **delensing design knob**:
    :func:`mc_cutsky_cov_traced` ``cl_bb_res=`` then rescales the sims' lensing B to
    the design's residual in-trace. Without it the Monte-Carlo covariance is stuck at
    ``A_lens = 1`` no matter what the design does. Costs one extra ``synalm`` per sim
    and one ``(lmax+1)`` array; at ``r_in = 0`` the realizations are unchanged.

    ``share_fg`` (default True) collapses the foreground ensemble to the single
    sky it already is for the deterministic PySM presets -- see
    :func:`share_constant_fg` for the sizes, which reach 610 GB -> 0.79 GB at
    nside=1024. Applied to a cached ensemble too, so an existing cache gets the
    saving on load. A genuinely varying ensemble (the stochastic ``d10s6`` /
    ``s6`` presets) is **kept per-sim** rather than raising: that is the correct
    representation for those models, not an error. Pass ``share_fg=False`` to keep
    the per-sim ensemble unconditionally.

    When generating (no ``harmonic_skies``), a static preset's foreground is built
    **once** and attached to the stacked CMB ensemble, so PySM runs once rather than
    ``n_sims`` times; a stochastic preset, or ``share_fg=False``, keeps the per-sim
    generation.

    ``fg_eb_alm`` (optional, ``(n_band, 2, n_alm)``): a precomputed shared foreground,
    e.g. from :func:`load_fg_cache` on a pysm3-less env. The CMB E/B and noise keys are
    still drawn from ``base_seed``, so the ensemble matches a generated one exactly.
    ``fg_model`` is not read when it is supplied; the caller checks the cache's
    ``fg_model``. Exclusive with ``harmonic_skies``.

    ``wiener_precond`` / ``wiener_ell_split`` (Wiener path only): build
    :func:`augr.masking.wiener_preconditioner` once for ``inv_noise`` and the priors
    (exact block on ``ℓ ≤ wiener_ell_split``; ``None`` = diagonal only). It changes
    iteration counts, not the solution; the block costs ``2((ell_split+1)² − 4)``
    operator applications (~3 min at nside 128), paid per context and so per cleaner
    (``inv_noise`` carries the cleaner's ``var_pix_ref``). ``max_iter`` / ``tol`` are
    the CG budget; :func:`mc_cutsky_cov_traced` raises on any unconverged solve.

    ``fg_comp_eb_alm`` (optional): the foreground split by PySM component, from
    :func:`augr.compsep_sims.fg_eb_alm_components`. Either one shared stack
    ``(n_comp, n_band, 2, n_alm)`` (a static preset) or a per-sim one
    ``(n_sims + 1, n_comp, n_band, 2, n_alm)`` whose last entry is the setup-clean
    sim's (``base_seed + n_sims``). The sims' total foreground is its component sum,
    and ``mc_cutsky_cov_traced(fg_residual=True)`` then reports one residual per
    component. ``fg_model`` is not read. Exclusive with ``fg_eb_alm`` and
    ``harmonic_skies``.

    ``fg_seed_offset`` (optional, generated foregrounds only): draw each sim's
    foreground at ``fg_seed = seed + fg_seed_offset`` instead of the CMB seed. The CMB
    draws reseed numpy's global RNG with ``seed``, ``seed + 1`` and ``seed + 2``, which
    are the very seeds a preset's first stochastic component gets at offset 0 (see
    :func:`augr.compsep_sims._component_seeds`) -- so without an offset, ``d11``'s
    small scales replay the CMB's random draws. ``None`` (default) keeps that legacy
    seeding, so earlier ``s6`` / ``d10s6`` ensembles reproduce.

    ``wiener_solver`` (Wiener path only): ``"cg"`` (default) solves every map with jht's
    preconditioned CG; ``"dense"`` factors the filter once (:func:`augr.masking.wiener_factor`)
    and solves each sim's legs with two triangular solves -- the same filter to the CG
    tolerance, ~100x faster per sim at nside 128, and batchable / shardable over sims.
    It needs ``wiener_normal``: the **unit-noise** :func:`augr.masking.wiener_normal_matrix`
    for this mask and hit map (``inv_noise_map(hit_map, 1.0, mask=mask)``), as an array
    or a ``.npy`` path. A path is loaded and factored in place; an array is copied, so
    peak memory is two ``A``-sized arrays. Before factoring, ``A`` is probed against the
    matrix-free operator (:func:`augr.masking.normal_matrix_mismatch`, must be below
    ``tol``) so a matrix for another mask or hit map is refused. The factor is built on
    the host on every backend and copied to the default device, where the solves run;
    ``wiener_factor_on_device=True`` factors on the device instead, which is wrong on
    GB200 at lmax 192 (see :func:`augr.masking.wiener_factor`). The
    preconditioner is not built under ``"dense"``.

    ``cleaner_cov`` selects the sky the cleaner's weights are fitted on: ``"full"``
    (default; every pixel, the cleaner's own behaviour, byte-identical to before) or
    ``"mask"`` (the analysis mask, passed to the cleaner as ``cov_weight`` in the setup
    clean and in every sim of :func:`mc_cutsky_cov_traced`, where a ``mask=`` override
    on the MASTER branch is used instead). Full-sky weights are tuned to the Galactic
    plane, which the analysis then discards; at a 10-band 10-1000 GHz design they put
    the noise in the masked region ~6x above mask-fit weights at l ~ 100. ``"mask"``
    needs a global-weight cleaner (localized NILC/cMILC raise).

    ``gain_rms`` (optional, ``(n_band,)``): per-band calibration-gain rms. Each sim draws
    ``g ~ N(0, gain_rms)`` per band from its noise key (``fold_in(key, GAIN_STREAM)``, so a
    sim's gains do not depend on ``n_sims``), and the MASTER branch observes
    ``(1 + g) (CMB + FG) + noise``; the foreground and CMB projections use the gain-scaled
    maps. MASTER only.
    """
    if cleaner_cov not in ("full", "mask"):
        raise ValueError(f"cleaner_cov must be 'full' or 'mask', got {cleaner_cov!r}")
    if cleaner_cov == "mask" and mask is None:
        raise ValueError("cleaner_cov='mask' needs a mask")
    cov_kw = {"cov_weight": jnp.asarray(mask)} if cleaner_cov == "mask" else {}
    # The inverse-noise filter -- and hence var_pix_ref and the setup clean that
    # derives it -- exists only for the masked-Wiener estimator. MASTER never
    # reads inv_noise, so on that path the setup clean is dead work; skipping it
    # is also what lets a clean_e=False cleaner build a context at all, since the
    # clean's noise leg calls project_e().
    needs_inv_noise = str(estimator) != "master"
    if wiener_solver not in ("cg", "dense"):
        raise ValueError(f"wiener_solver must be 'cg' or 'dense', got {wiener_solver!r}")
    dense = wiener_solver == "dense"
    if dense and not needs_inv_noise:
        raise ValueError("wiener_solver='dense' applies to estimator='wiener' only")
    if dense and wiener_normal is None:
        raise ValueError(
            "wiener_solver='dense' needs wiener_normal: the unit-noise "
            "masking.wiener_normal_matrix(inv_noise_map(hit_map, 1.0, mask=mask)) of this "
            "mask and hit map, as an array or a .npy path"
        )
    spectra = CMBSpectra() if spectra is None else spectra
    freqs_ghz = tuple(float(f) for f in freqs_ghz)
    beam_fwhm_arcmin = tuple(float(b) for b in beam_fwhm_arcmin)
    beam_shape_p = (
        None if beam_shape_p is None else tuple(float(p) for p in beam_shape_p)
    )
    npix = 12 * int(nside) ** 2
    hit_map = jnp.ones(npix) if hit_map is None else jnp.asarray(hit_map)
    common_fwhm = float(min(beam_fwhm_arcmin))
    cl_ee_prior = beamed_prior(cl_ee, common_fwhm, lmax)
    cl_bb_prior = beamed_prior(cl_bb_prior_unbeamed, common_fwhm, lmax)

    if fg_eb_alm is not None and harmonic_skies is not None:
        raise ValueError("pass fg_eb_alm or harmonic_skies, not both.")
    shared_fg = None
    shared_comp = None
    per_sim_comp = None
    if fg_comp_eb_alm is not None:
        if fg_eb_alm is not None or harmonic_skies is not None:
            raise ValueError("fg_comp_eb_alm is exclusive with fg_eb_alm and harmonic_skies.")
        comp = np.asarray(fg_comp_eb_alm)
        tail = (len(freqs_ghz), 2, alm_size(int(lmax)))
        if comp.ndim == 4 and comp.shape[1:] == tail:
            shared_comp = jnp.asarray(comp)
            shared_fg = jnp.sum(shared_comp, axis=0)
        elif comp.ndim == 5 and comp.shape[2:] == tail and comp.shape[0] == int(n_sims) + 1:
            per_sim_comp = comp
        else:
            raise ValueError(
                f"fg_comp_eb_alm has shape {comp.shape}; expected (n_comp, *{tail}) or "
                f"(n_sims + 1 = {int(n_sims) + 1}, n_comp, *{tail})."
            )
    elif fg_eb_alm is not None:
        shared_fg = jnp.asarray(fg_eb_alm)
        expected = (len(freqs_ghz), 2, alm_size(int(lmax)))
        if tuple(shared_fg.shape) != expected:
            raise ValueError(
                f"fg_eb_alm has shape {tuple(shared_fg.shape)}; expected {expected} "
                f"(n_band, 2, n_alm at lmax={int(lmax)})."
            )
    elif (
        harmonic_skies is None
        and fg_model is not None
        and share_fg
        and fg_model_is_static(fg_model)
    ):
        shared_fg = static_fg_eb_alm(
            freqs_ghz, fg_model, int(lmax), int(nside), bandpasses=bandpasses
        )

    supplied_fg = shared_fg is not None or per_sim_comp is not None

    def _hsky(seed: int, *, attach_fg: bool = True) -> HarmonicSky:
        sky = harmonic_sky(
            freqs_ghz,
            spectra=spectra,
            r_in=float(r_in),
            nside=int(nside),
            lmax=int(lmax),
            fg_model=None if supplied_fg else fg_model,
            cmb_seed=int(seed),
            fg_seed=None if fg_seed_offset is None else int(seed) + int(fg_seed_offset),
            cl_ee=cl_ee,
            bandpasses=bandpasses,
            split_lensing=split_lensing,
        )
        if shared_fg is not None and attach_fg:
            sky = dataclasses.replace(sky, fg_eb_alm=shared_fg, fg_comp_eb_alm=shared_comp)
        if per_sim_comp is not None and attach_fg:
            j = int(seed) - int(base_seed)  # the setup sim is j = n_sims, the last entry
            comp_j = jnp.asarray(per_sim_comp[j])
            sky = dataclasses.replace(
                sky, fg_eb_alm=jnp.sum(comp_j, axis=0), fg_comp_eb_alm=comp_j
            )
        return sky

    if harmonic_skies is None:
        seeds = list(range(int(base_seed), int(base_seed) + int(n_sims)))
        # Stack the per-sim ensemble into ONE batched (unbeamed) HarmonicSky (the alm
        # leaves get a leading sim axis; the static fields are shared) + stacked keys, so
        # the traced forward can lax.map over the sim axis instead of Python-unrolling the
        # cleaner n_sims times (O(1) compile, scan-accumulated memory -> higher n_sims).
        _hsky_tuple = tuple(_hsky(s, attach_fg=False) for s in seeds)
        harmonic_skies = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *_hsky_tuple)
        if shared_fg is not None:
            harmonic_skies = dataclasses.replace(
                harmonic_skies, fg_eb_alm=shared_fg, fg_comp_eb_alm=shared_comp
            )
        if per_sim_comp is not None:
            comp = jnp.asarray(per_sim_comp[: int(n_sims)])
            harmonic_skies = dataclasses.replace(
                harmonic_skies, fg_eb_alm=jnp.sum(comp, axis=1), fg_comp_eb_alm=comp
            )
        noise_keys = jnp.stack([jax.random.PRNGKey(int(s)) for s in seeds], axis=0)
    else:
        # Precomputed FG sky ensemble -- e.g. loaded from a sky cache (save_sky_cache /
        # load_sky_cache) on a pysm3-less env (the aarch64 GPU). No PySM is touched here.
        # noise_keys + var_pix_ref must accompany it (the setup clean below would otherwise
        # need a freshly generated sky); n_sims is taken from the cached ensemble.
        if noise_keys is None:
            raise ValueError(
                "noise_keys must be supplied when harmonic_skies is precomputed."
            )
        if needs_inv_noise and var_pix_ref is None:
            raise ValueError(
                f"var_pix_ref must be supplied when harmonic_skies is precomputed "
                f"and estimator={estimator!r} (the setup clean needs a generated "
                f"sky otherwise). estimator='master' needs no var_pix_ref at all."
            )
        n_sims = int(harmonic_skies.cmb_b_alm.shape[0])
        if split_lensing and harmonic_skies.cmb_b_lens_alm is None:
            raise ValueError(
                "split_lensing=True but the supplied harmonic_skies carry no "
                "cmb_b_lens_alm -- regenerate the sky cache with split_lensing=True "
                "(the split is a property of the draw, not of the context)."
            )
        if int(noise_keys.shape[0]) != n_sims:
            raise ValueError(
                f"noise_keys has {int(noise_keys.shape[0])} sims but harmonic_skies has {n_sims}."
            )

    # Applied to a generated AND a cached ensemble: a cache written before this
    # existed still carries n_sims copies, and gets collapsed on load here.
    if share_fg:
        harmonic_skies = share_constant_fg(harmonic_skies, strict=False)

    # var_pix_ref: frozen filter knob from one setup clean at the fiducial w_inv +
    # reference beams (matches mc_cutsky_bandpowers; uses the base_seed + n_sims sim).
    if needs_inv_noise and var_pix_ref is None:
        sky0 = beam_harmonic_sky(
            _hsky(base_seed + n_sims), beam_fwhm_arcmin, beam_shape_p
        )
        total0 = assemble_band_maps(
            sky0,
            jnp.asarray(w_inv),
            hit_map,
            noise_key=jax.random.PRNGKey(int(base_seed + n_sims)),
            knee_ell=knee_ell,
            alpha_knee=alpha_knee,
        )
        res0 = cleaner(total0, beam_fwhm_arcmin, beam_shape_p, lmax=lmax, nside=nside,
                       **cov_kw)
        noise0 = total0 - sky0.cmb_qu - sky0.fg_qu
        cn = _cleaned_b_qu(res0, noise0) + _cleaned_e_qu(res0, noise0)
        var_pix_ref = mk.var_pix_ref_from_noise(cn, hit_map, mask)

    inv_noise = (
        mk.inv_noise_map(hit_map, var_pix_ref, mask=mask) if needs_inv_noise else None
    )
    wiener_pc = _build_wiener_precond(
        inv_noise, cl_ee_prior, cl_bb_prior, nside=nside, lmax=lmax,
        enabled=needs_inv_noise and wiener_precond and not dense, ell_split=wiener_ell_split,
    )
    factor = None
    if dense:
        from_path = isinstance(wiener_normal, (str, os.PathLike))
        normal = np.load(wiener_normal) if from_path else wiener_normal
        unit = mk.inv_noise_map(hit_map, 1.0, mask=mask)
        mismatch = mk.normal_matrix_mismatch(normal, unit, nside=nside, lmax=lmax)
        if not mismatch < tol:
            raise ValueError(
                f"wiener_normal does not describe this mask / hit map at unit noise: "
                f"|A v - op(v)| / |op(v)| = {mismatch:.2e} (tol {tol:g})"
            )
        on_device = bool(wiener_factor_on_device)
        factor = mk.wiener_factor(
            normal, cl_ee_prior, cl_bb_prior, lmax=lmax, var_pix_ref=var_pix_ref,
            on_device=on_device, overwrite=from_path and not on_device,
        )
        del normal

    return CutskyMCContext(
        harmonic_skies=harmonic_skies,
        noise_keys=noise_keys,
        beam_fwhm_arcmin=beam_fwhm_arcmin,
        beam_shape_p=beam_shape_p,
        inv_noise=inv_noise,
        cl_ee_prior=cl_ee_prior,
        cl_bb_prior=cl_bb_prior,
        bin_matrix=jnp.asarray(bin_matrix),
        ell_min=int(ell_min),
        true_bb_binned=jnp.asarray(true_bb_binned),
        hit_map=hit_map,
        knee_ell=knee_ell,
        alpha_knee=alpha_knee,
        nside=int(nside),
        lmax=int(lmax),
        max_iter=int(max_iter),
        tol=float(tol),
        n_sims=int(n_sims),
        var_pix_ref=None if var_pix_ref is None else float(var_pix_ref),
        f_sky=mk.f_sky_of(mask),
        mask=jnp.asarray(mask),
        cl_bb_lens_ref=(
            jnp.asarray(spectra.cl_lensing(jnp.arange(int(lmax) + 1, dtype=float)))
            if harmonic_skies.cmb_b_lens_alm is not None
            else None
        ),
        wiener_precond=wiener_pc,
        wiener_factor=factor,
        wiener_solver=str(wiener_solver),
        estimator=str(estimator),
        lmax_mask=None if lmax_mask is None else int(lmax_mask),
        master_bin_edges=(_edges_from_bin_matrix(bin_matrix, ell_min)
                          if str(estimator) == "master" else None),
        cleaner_cov=str(cleaner_cov),
        band_gains=_band_gains(gain_rms, noise_keys, len(freqs_ghz), estimator),
    )


GAIN_STREAM = 0x6A17  # fold_in tag: calibration gains drawn from each sim's noise key


def _band_gains(gain_rms, noise_keys, n_band: int, estimator: str):
    """``(n_sims, n_band)`` gains ``g ~ N(0, gain_rms)`` from the sims' noise keys, or None."""
    if gain_rms is None:
        return None
    if str(estimator) != "master":
        raise ValueError("gain_rms is implemented on estimator='master' only")
    rms = jnp.asarray(gain_rms, dtype=float)
    if rms.shape != (n_band,):
        raise ValueError(f"gain_rms has shape {tuple(rms.shape)}; expected ({n_band},)")
    if bool(jnp.any(rms < 0)):
        raise ValueError("gain_rms must be non-negative")
    draw = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, GAIN_STREAM), (n_band,)))
    return draw(noise_keys) * rms


@dataclass(frozen=True)
class SkyCache:
    """A serialized foreground-sky ensemble for a pysm3-less env (the aarch64 GPU).

    Holds the PySM-dependent pieces of a :class:`CutskyMCContext` -- the per-sim
    ``HarmonicSky`` ensemble (CMB + foreground alm), the noise CRN keys, and the
    filter-normalization ``var_pix_ref`` (``None`` for a MASTER context, which
    builds no filter) -- plus the config metadata used to validate
    that the GPU-side build matches the generation. Produced by :func:`save_sky_cache`
    on a pysm3-capable machine; consumed via ``make_cutsky_mc_context(
    harmonic_skies=cache.harmonic_skies, noise_keys=cache.noise_keys,
    var_pix_ref=cache.var_pix_ref, ...)``.
    """

    harmonic_skies: HarmonicSky
    noise_keys: jax.Array
    # ``None`` when the context was built for estimator='master', which skips the
    # setup clean entirely. Feed it straight back to make_cutsky_mc_context.
    var_pix_ref: float | None
    freqs_ghz: tuple[float, ...]
    beam_fwhm_arcmin: tuple[float, ...]
    nside: int
    lmax: int
    n_sims: int
    f_sky: float
    fg_model: str
    base_seed: int


def save_sky_cache(path, ctx: CutskyMCContext, *, fg_model, base_seed: int = 0) -> None:
    """Serialize the PySM-dependent sky ensemble of a built ``ctx`` to ``path`` (.npz).

    The only pysm3-requiring pieces of :func:`make_cutsky_mc_context` are the foreground
    ``HarmonicSky`` ensemble and the setup-clean ``var_pix_ref``. Build the context once
    on a pysm3-capable machine, save it here, scp the file, then rebuild on a pysm3-less
    env via :func:`load_sky_cache` + ``make_cutsky_mc_context(harmonic_skies=...,
    noise_keys=..., var_pix_ref=...)``. ``fg_model`` / ``base_seed`` are recorded as
    metadata (not otherwise recoverable from ``ctx``). The full per-sim ensemble is
    stored (so stochastic small-scale models like d10/d12 are captured, not just one
    deterministic d1s1 template).
    """
    hs = ctx.harmonic_skies
    if hs.fg_comp_eb_alm is not None:
        raise NotImplementedError(
            "save_sky_cache does not store per-component foregrounds "
            "(fg_comp_eb_alm); save fg_eb_alm_components' output instead and pass it "
            "back as make_cutsky_mc_context(fg_comp_eb_alm=...)."
        )
    blob = dict(
        cmb_b_alm=np.asarray(hs.cmb_b_alm),
        noise_keys=np.asarray(ctx.noise_keys),
        freqs_ghz=np.asarray(hs.freqs_ghz, dtype=float),
        beam_fwhm_arcmin=np.asarray(ctx.beam_fwhm_arcmin, dtype=float),
        nside=np.asarray(int(ctx.nside)),
        lmax=np.asarray(int(ctx.lmax)),
        r_in=np.asarray(float(hs.r_in)),
        n_sims=np.asarray(int(ctx.n_sims)),
        f_sky=np.asarray(float(ctx.f_sky)),
        base_seed=np.asarray(int(base_seed)),
        fg_model=np.asarray(str(fg_model)),
        has_fg=np.asarray(hs.fg_eb_alm is not None),
        has_cmb_e=np.asarray(hs.cmb_e_alm is not None),
        # The lensing/tensor split must survive the cache: the production EIG runs
        # load their skies here (pysm3-less nodes), and a cache that dropped it
        # would strand them at A_lens = 1.
        has_cmb_b_lens=np.asarray(hs.cmb_b_lens_alm is not None),
        # Absent on a MASTER context. Written as a presence flag + optional key
        # (the has_fg / has_cmb_e idiom) rather than a NaN sentinel, so an older
        # augr reading a newer cache fails loudly instead of filtering a NaN.
        has_var_pix_ref=np.asarray(ctx.var_pix_ref is not None),
    )
    if ctx.var_pix_ref is not None:
        blob["var_pix_ref"] = np.asarray(float(ctx.var_pix_ref))
    if hs.fg_eb_alm is not None:
        blob["fg_eb_alm"] = np.asarray(hs.fg_eb_alm)
    if hs.cmb_e_alm is not None:
        blob["cmb_e_alm"] = np.asarray(hs.cmb_e_alm)
    if hs.cmb_b_lens_alm is not None:
        blob["cmb_b_lens_alm"] = np.asarray(hs.cmb_b_lens_alm)
    np.savez(path, **blob)


def load_sky_cache(path) -> SkyCache:
    """Load a :class:`SkyCache` written by :func:`save_sky_cache` (no pysm3 required)."""
    z = np.load(path, allow_pickle=False)
    fg = jnp.asarray(z["fg_eb_alm"]) if bool(z["has_fg"]) else None
    cmb_e = jnp.asarray(z["cmb_e_alm"]) if bool(z["has_cmb_e"]) else None
    # Absent key (not just False) on caches written before the split existed.
    b_lens = (
        jnp.asarray(z["cmb_b_lens_alm"])
        if bool(z.get("has_cmb_b_lens", np.asarray(False)))
        else None
    )
    # Default True: caches written before MASTER could skip the setup clean have
    # no flag and always carry a var_pix_ref, so they load exactly as before.
    var_pix_ref = (
        float(z["var_pix_ref"])
        if bool(z.get("has_var_pix_ref", np.asarray(True)))
        else None
    )
    freqs = tuple(float(f) for f in z["freqs_ghz"])
    hs = HarmonicSky(
        freqs_ghz=freqs,
        nside=int(z["nside"]),
        lmax=int(z["lmax"]),
        r_in=float(z["r_in"]),
        cmb_b_alm=jnp.asarray(z["cmb_b_alm"]),
        fg_eb_alm=fg,
        cmb_e_alm=cmb_e,
        cmb_b_lens_alm=b_lens,
    )
    return SkyCache(
        harmonic_skies=hs,
        noise_keys=jnp.asarray(z["noise_keys"]),
        var_pix_ref=var_pix_ref,
        freqs_ghz=freqs,
        beam_fwhm_arcmin=tuple(float(b) for b in z["beam_fwhm_arcmin"]),
        nside=int(z["nside"]),
        lmax=int(z["lmax"]),
        n_sims=int(z["n_sims"]),
        f_sky=float(z["f_sky"]),
        fg_model=str(z["fg_model"]),
        base_seed=int(z["base_seed"]),
    )


@dataclass(frozen=True)
class FgCache:
    """One static foreground sky, shared by every sim and every seed block.

    ``fg_eb_alm`` is ``(n_band, 2, n_alm)``, unbeamed; pass it to
    ``make_cutsky_mc_context(fg_eb_alm=...)``, which draws the CMB and noise from
    ``base_seed`` as usual. Unlike :class:`SkyCache` it carries no per-sim data, so
    one file serves any ``n_sims`` and any ensemble. The caller checks the metadata
    against its run (bands, nside, lmax, fg_model); bandpasses are not recorded.
    """

    fg_eb_alm: jax.Array
    fg_model: str
    freqs_ghz: tuple[float, ...]
    nside: int
    lmax: int


def save_fg_cache(path, fg_eb_alm, *, fg_model: str, freqs_ghz, nside: int, lmax: int) -> None:
    """Write a static foreground (e.g. from ``compsep_sims.static_fg_eb_alm``) to ``path`` (.npz)."""
    fg = np.asarray(fg_eb_alm)
    freqs = np.asarray(tuple(float(f) for f in freqs_ghz), dtype=float)
    expected = (freqs.size, 2, alm_size(int(lmax)))
    if fg.shape != expected:
        raise ValueError(f"fg_eb_alm has shape {fg.shape}; expected {expected}.")
    np.savez(
        path,
        fg_eb_alm=fg,
        fg_model=np.asarray(str(fg_model)),
        freqs_ghz=freqs,
        nside=np.asarray(int(nside)),
        lmax=np.asarray(int(lmax)),
    )


def load_fg_cache(path) -> FgCache:
    """Load an :class:`FgCache` written by :func:`save_fg_cache` (no pysm3 required)."""
    z = np.load(path, allow_pickle=False)
    return FgCache(
        fg_eb_alm=jnp.asarray(z["fg_eb_alm"]),
        fg_model=str(z["fg_model"]),
        freqs_ghz=tuple(float(f) for f in z["freqs_ghz"]),
        nside=int(z["nside"]),
        lmax=int(z["lmax"]),
    )


def _edges_from_bin_matrix(bin_matrix, ell_min: int) -> tuple[tuple[int, int], ...]:
    """Inclusive ``(lo, hi)`` edges implied by a SignalModel bin matrix.

    Read off the nonzero support of each row rather than taken as a separate
    argument, so the MASTER bins cannot drift from the Fisher bins they must
    match. Raises on a non-contiguous row -- a gappy bin would silently mean
    something different to the two estimators.
    """
    bm = np.asarray(bin_matrix)
    edges = []
    for i, row in enumerate(bm):
        nz = np.nonzero(row)[0]
        if nz.size == 0:
            raise ValueError(f"bin {i} of bin_matrix has empty support.")
        if nz.size != nz[-1] - nz[0] + 1:
            raise ValueError(
                f"bin {i} of bin_matrix is non-contiguous; MASTER bins must be "
                "contiguous l ranges."
            )
        edges.append((int(nz[0]) + int(ell_min), int(nz[-1]) + int(ell_min)))
    return tuple(edges)


def _lens_scale(ctx: CutskyMCContext, cl_bb_res, cl_bb_res_ells):
    """Per-ell factor turning the sims' full lensing B into the design's residual.

    ``sqrt(C_res / C_lens)`` on ``ell = 0..lmax``, with ``C_res`` interpolated onto
    that grid. Traced in ``cl_bb_res``, so a design-dependent residual (from
    :class:`augr.optimize.DelensCoupling`) carries its gradient into the Monte-Carlo
    covariance. Returns ``None`` when no residual is supplied (delensing off).

    Guarded for **gradients**, not just values: ``sqrt`` has an infinite derivative
    at zero, and both ``C_lens`` (at ell < 2) and ``C_res`` (under perfect delensing)
    legitimately hit zero, so a plain ``sqrt(clip(res, 0) / lens)`` returns a correct
    value with a NaN gradient. The double-``where`` keeps the traced branch away from
    the singular point in both the forward and backward pass; the factor is defined
    as zero wherever there is no lensing power to rescale.
    """
    if cl_bb_res is None:
        return None
    if ctx.cl_bb_lens_ref is None:
        raise ValueError(
            "cl_bb_res= needs a lensing/tensor-split sky ensemble; build the context "
            "with make_cutsky_mc_context(split_lensing=True). Without the split there "
            "is no lensing component to rescale, and scaling the total B would "
            "rescale the tensor signal (r) with it."
        )
    ells = jnp.arange(int(ctx.lmax) + 1, dtype=float)
    res = jnp.interp(
        ells, jnp.asarray(cl_bb_res_ells, dtype=float), jnp.asarray(cl_bb_res)
    )
    lens = jnp.asarray(ctx.cl_bb_lens_ref)
    # Double-where: the inner where keeps the *backward* pass off the singular
    # branch too (a plain where still differentiates the dead branch).
    ok = lens > 0.0
    ratio = jnp.where(ok, jnp.clip(res, 0.0, None) / jnp.where(ok, lens, 1.0), 0.0)
    pos = ratio > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, ratio, 1.0)), 0.0)


def share_constant_fg(hsky: HarmonicSky, *, strict: bool = True) -> HarmonicSky:
    """Collapse a per-sim foreground ensemble to the single sky they all are.

    PySM's fixed-template components (``d1``/``d10``/``s1``/``s5``, i.e. the
    ``d1s1`` and ``d10s5`` presets) ignore ``fg_seed`` entirely, so every sim in a
    batched :class:`HarmonicSky` carries a **bit-identical** ``fg_eb_alm`` --
    verified on a production cache and by regenerating at two seeds. Storing
    ``n_sims`` copies of it is the largest resident array in the cut-sky MC:
    ``(n_sims, n_band, 2, n_alm)`` complex128 reaches 610 GB at nside=1024 and
    4.9 TB at nside=2048, against 0.8 GB / 3.2 GB for the one sky.

    Returns a sky whose ``fg_eb_alm`` has lost its leading sim axis (rank 3 rather
    than 4). Rank is what marks it shared -- unambiguous, unlike a leading-axis
    length that could coincide with ``n_band``.

    The check is exact equality, not a tolerance: the deterministic case is
    bit-identical, so any departure at all means the model genuinely draws per sim
    and sharing would silently replace an ensemble with its first realization.

    ``strict=True`` (default) **raises** on a varying ensemble -- use it when you
    believe the model is deterministic and want to be told if it is not.
    ``strict=False`` returns the ensemble untouched instead, which is what
    :func:`make_cutsky_mc_context` wants: the stochastic ``*Realization`` presets
    (``d10s6``, ``s6``) genuinely vary, and keeping them per-sim is correct rather
    than exceptional.
    """
    fg = hsky.fg_eb_alm
    if fg is None:
        return hsky
    fg = jnp.asarray(fg)
    if fg.ndim == 3:
        return hsky  # already shared
    if fg.ndim != 4:
        raise ValueError(
            f"fg_eb_alm must be (n_sims, n_band, 2, n_alm) or (n_band, 2, n_alm); "
            f"got shape {fg.shape}."
        )
    dev = float(jnp.max(jnp.abs(fg - fg[0:1])))
    if dev != 0.0:
        if not strict:
            return hsky
        raise ValueError(
            f"the foreground ensemble varies across sims (max|fg[i] - fg[0]| = "
            f"{dev:g}), so it cannot be shared. That is expected for a stochastic "
            f"PySM preset (a *Realization component, e.g. d10s6 / s6); those must "
            f"keep the per-sim ensemble."
        )
    out = dataclasses.replace(hsky, fg_eb_alm=fg[0])
    comp = hsky.fg_comp_eb_alm
    if comp is not None and jnp.asarray(comp).ndim == 5:
        # The components of a constant total are constant too (they are drawn from
        # the same seeds); collapse them alongside, and refuse if they are not.
        comp = jnp.asarray(comp)
        if float(jnp.max(jnp.abs(comp - comp[0:1]))) != 0.0:
            raise ValueError(
                "fg_eb_alm is constant across sims but fg_comp_eb_alm is not; the "
                "components do not belong to this total."
            )
        out = dataclasses.replace(out, fg_comp_eb_alm=comp[0])
    return out


def _split_shared_fg_comp(hsky: HarmonicSky) -> tuple[HarmonicSky, jax.Array | None]:
    """:func:`_split_shared_fg` for ``fg_comp_eb_alm``: peel off a shared (rank-4)
    component stack; a per-sim (rank-5) one stays in the mapped pytree."""
    comp = hsky.fg_comp_eb_alm
    if comp is None or jnp.asarray(comp).ndim == 5:
        return hsky, None
    return dataclasses.replace(hsky, fg_comp_eb_alm=None), jnp.asarray(comp)


def _split_shared_fg(hsky: HarmonicSky) -> tuple[HarmonicSky, jax.Array | None]:
    """Peel a shared (rank-3) ``fg_eb_alm`` off, so every remaining leaf is per-sim.

    ``_sim_map`` requires every leaf of ``xs`` to carry the sim axis, so a shared
    foreground cannot travel in the mapped pytree; it goes through ``consts``.
    Returns ``(sky_without_fg, shared_fg_or_None)``; a per-sim (rank-4) ensemble is
    returned untouched with ``None``.
    """
    fg = hsky.fg_eb_alm
    if fg is None or jnp.asarray(fg).ndim == 4:
        return hsky, None
    return dataclasses.replace(hsky, fg_eb_alm=None), jnp.asarray(fg)


_SIM_NO_SHARD_ENV = "AUGR_SIM_NO_SHARD"


def _sim_shard_devices() -> int:
    """Devices a ``shard=True`` per-sim map splits over (1 = no sharding).

    ``jax.device_count()``: the visible GPUs, or ``JAX_NUM_CPU_DEVICES`` logical
    devices on CPU. JAX fixes it at import, so it is baked in at trace time.
    ``AUGR_SIM_NO_SHARD=1`` forces 1.
    """
    if os.environ.get(_SIM_NO_SHARD_ENV, "") not in ("", "0"):
        return 1
    return int(jax.device_count())


@functools.lru_cache(maxsize=4)
def _sim_mesh(n_dev: int):
    """Cached 1-D mesh over the sim axis; ``AxisType.Auto`` for the reason in
    :func:`augr.delensing_fullsky_jax._l_mesh`."""
    return jax.make_mesh((n_dev,), ("sims",), axis_types=(jax.sharding.AxisType.Auto,))


def _sim_map(
    body, xs, *, remat: bool, sim_batch: int = 1, consts: tuple = (), shard: bool = False
):
    """``lax.map`` over ``body(sim, *consts)``, optionally checkpointed, batched and sharded.

    Sibling of :func:`augr.delensing_fullsky_jax._map`, for the per-sim compsep
    body rather than the per-L QE body. ``xs`` is a pytree (the batched
    ``HarmonicSky`` and the noise keys), every leaf carrying the sim axis first.

    ``consts`` are passed to every step *unmapped* -- values that are the same for
    every sim, e.g. a foreground shared across the ensemble. They are arguments
    rather than closures for the reason the delensing sibling documents: a value
    carrying a mesh sharding cannot be closed over inside a later ``shard_map``,
    so a body that closes over one cannot be sharded later. Note ``jax.vmap`` maps
    over *every* positional argument by default, so ``consts`` are bound into the
    step before the vmap rather than passed through it.

    ``remat=True`` stores only the per-sim inputs and recomputes the body on the
    backward pass. Reverse mode otherwise retains *every* sim's residuals, and the
    body's largest are the ``(J, n_band, npix)`` needlet coefficient arrays, so the
    tape is ``n_sims`` times a per-sim cost growing as ``npix``. Measured on the
    design gradient: peak memory is linear in ``n_sims`` at 0.069 GB/sim
    (nside=64) and 0.267 GB/sim (nside=128), an exponent of 1.95 against npix's 2.
    Since ``n_bins`` grows with lmax and Hartlap refuses ``n_sims <= n_bins + 2``,
    the sim count cannot be held fixed as resolution rises, and the product
    reaches terabytes by nside=1024. No ``policy=``: the large candidates are
    precisely what must not be retained.

    ``sim_batch > 1`` vmaps that many sims into each sequential step, trading
    memory back for larger kernels. It reassociates reductions, so agreement with
    ``sim_batch=1`` is **measured, not exact**. It is also not safe to raise
    blindly on the masked-Wiener branch, whose body runs a ``while_loop`` CG
    (``jht.wiener``): under ``vmap`` that loop runs until every lane has
    converged, so the batch costs the max over its members. Default 1.

    ``shard=True`` splits the sim axis across :func:`_sim_shard_devices` devices
    with ``shard_map``; each device runs the same sequential (or batched) map over
    its slice. Padding goes to a multiple of ``sim_batch * n_dev`` and a padded slot
    costs a full sim. Anything the body needs that could carry a mesh sharding --
    i.e. descends from the caller's traced inputs -- must come through ``consts``.

    ``sim_batch == 1`` on one device is an early return to a plain ``lax.map``, so
    with ``remat=False`` the trace is exactly the pre-checkpoint one.

    ``remat`` is read at **trace time** and must be a Python ``bool``, never a
    traced value.
    """
    if isinstance(sim_batch, bool) or not isinstance(sim_batch, int) or sim_batch < 1:
        raise ValueError(f"sim_batch must be a Python int >= 1, got {sim_batch!r}")
    if not isinstance(remat, bool):
        raise ValueError(f"remat must be a Python bool (trace-time), got {remat!r}")

    leaves = jax.tree.leaves(xs)
    if not leaves:
        raise ValueError("xs carries no arrays to map over.")
    n = leaves[0].shape[0]

    # Stored jht tables scoped by the caller (sht.legendre_tables) enter the body as one
    # more const and are re-scoped inside it, so a sharded body never closes over them.
    scoped = sht.scoped_tables()
    if scoped:
        n_c = len(consts)
        consts = (*consts, scoped)
        body_unscoped = body

        def body(v, *cs):
            with sht.legendre_tables(cs[n_c]):
                return body_unscoped(v, *cs[:n_c])

    # Bind consts here, so neither lax.map nor vmap ever sees them as a mapped
    # argument (vmap's in_axes default would map them along axis 0).
    def bound(v):
        return body(v, *consts)

    plain = body if not consts else bound

    n_dev = _sim_shard_devices() if shard else 1
    if sim_batch == 1 and n_dev == 1:
        step = jax.checkpoint(plain, prevent_cse=False) if remat else plain
        return jax.lax.map(step, xs)

    def local_map(x, *cs):
        """Map over one device's slice; its length is a multiple of ``sim_batch``."""
        def one(v):
            return body(v, *cs)

        # vmap FIRST, checkpoint SECOND: one batch is one recompute unit. The
        # consts are closed over here, so the vmap never maps them.
        step = jax.vmap(one) if sim_batch > 1 else one
        if remat:
            step = jax.checkpoint(step, prevent_cse=False)
        if sim_batch == 1:
            return jax.lax.map(step, x)
        batched = jax.tree.map(lambda a: a.reshape((-1, sim_batch, *a.shape[1:])), x)
        out = jax.lax.map(step, batched)
        return jax.tree.map(lambda a: a.reshape((-1, *a.shape[2:])), out)

    multiple = sim_batch * n_dev
    n_pad = -(-n // multiple) * multiple
    if n_pad != n:
        # A padded slot costs a full slot; repeat the last sim and trim the
        # output below. Every sim costs the same, so which row is repeated
        # affects only the wasted work, not the result.
        xs = jax.tree.map(
            lambda a: jnp.concatenate([a, jnp.repeat(a[-1:], n_pad - n, axis=0)]), xs
        )
    if n_dev == 1:
        out = local_map(xs, *consts)
    else:
        # check_vma=False: with it on, every per-device value is typed "varying over
        # sims", and kernels that build a value from constants -- jht's recursion
        # scan carries, ducc's pure_callback VJP outputs -- come out untyped and
        # are rejected. The body has no collectives and the output is concatenated
        # over sims, so there is no replication promise for the check to guard.
        sharded = jax.shard_map(
            local_map,
            mesh=_sim_mesh(n_dev),
            in_specs=(jax.P("sims"), *((jax.P(),) * len(consts))),
            out_specs=jax.P("sims"),
            check_vma=False,
        )
        # jit: JAX cannot evaluate the body's checkpoint / custom_vjp calls eagerly
        # inside a shard_map. Under an outer jit this is an inlined call.
        out = jax.jit(sharded)(xs, *consts)
    return jax.tree.map(lambda a: a[:n], out)


def _mc_cutsky_cov_master(
    w_inv, ctx, cleaner, bf, bp, mask, lens_scale, fg_residual, *,
    remat: bool = True, sim_batch: int = 1, residual: str = "fg",
) -> CutskyMCTraced:
    """MASTER branch of :func:`mc_cutsky_cov_traced`.

    Structurally simpler than the masked-Wiener branch, in a way that is the
    point rather than a detail:

    * **One leg per sim, not three.** MASTER is unbiased by construction, so the
      transfer ``F_b`` and the E->B leakage template have nothing to calibrate --
      they are exactly 1 and 0. The B-only and E-only projections exist solely to
      measure them, so they are not run.
    * **The mask is used directly**, not folded into ``inv_noise``. MASTER is a
      mode deconvolution, not an inverse-variance filter, so it takes no noise
      weighting and no signal prior at all.
    * **The beam is explicit.** With no ``F_b`` to absorb ``B_c^2`` it goes into
      the coupling matrix, at the common resolution the cleaner delivers.
    * **``sim_batch > 1`` is structurally safe here**, unlike on the masked-Wiener
      branch. The caution in :func:`_sim_map` is about vmapping a ``while_loop``
      CG, which makes a batch cost its slowest lane; this branch's forward traces
      to **zero** ``while`` primitives (pinned by a test), so batching only trades
      memory for larger kernels. It still reassociates reductions, so agreement
      with ``sim_batch=1`` is measured rather than exact.

    It consumes the cleaned **B alm**, not ``cleaned_qu()``. That is not a
    micro-optimization: the full cleaned Q/U carries the cleaned *E* as well, and
    lensing EE is ~100x BB, so masking leaks a large real E power into pseudo-BB.
    The 2x2 decoupling removes that in the mean but not in variance. Measured at
    nside=16/lmax=24 with 40 sims, feeding cleaned_qu() inflates the lowest-bin
    fractional scatter from 0.21 to 0.94 and sigma(r) from 6.4e-3 to 8.7e-2 --
    against 5.6e-3 for the masked-Wiener reference. Taking the B alm restores
    the pure-B-by-construction property the cleaner already provides (E is
    discarded at ``common_resolution_b_alm``), and is what the NaMaster workflow
    does via ``MasterBB.field_from_b_alm``. No BB information is lost: the
    cleaned E carries none.

    The estimator is built once, outside the per-sim loop: the coupling matrix
    depends on the mask and beams, not on the realization.

    **This branch never reads the cleaner's E solution**, only ``cleaned_b_alm`` and,
    under ``fg_residual``, ``project()`` -- which applies the stored *B* weights.
    Those come from ``_global_weights`` on the B needlet array alone, so the B
    solution is bit-identical with or without ``clean_e`` (gated in
    ``tests/test_nilc.py``), while ``clean_e=True`` costs a second full
    ``(J, n_band, npix)`` needlet array and its recomposition on every sim.

    That saving **is** available: :func:`make_cutsky_mc_context` skips its
    ``var_pix_ref`` setup clean entirely for ``estimator="master"`` (leaving
    ``ctx.var_pix_ref`` and ``ctx.inv_noise`` as ``None``), so a ``clean_e=False``
    cleaner builds a context on this path. The setup clean was dead work here --
    ``var_pix_ref`` exists only to build ``inv_noise``, which the masked-Wiener
    branch consumes and this one does not -- and skipping it also drops one extra
    sky generation and one full cleaner solve per context build.
    """
    m = ctx.mask if mask is None else jnp.asarray(mask)
    if m is None:
        raise ValueError(
            "estimator='master' needs a mask on the context (or a mask= override); "
            "got None. The Wiener path folds its mask into inv_noise, MASTER does not."
        )
    if ctx.master_bin_edges is None:
        raise ValueError(
            "estimator='master' needs master_bin_edges; build the context via "
            "make_cutsky_mc_context(estimator='master') so they are derived from "
            "bin_matrix."
        )
    ells = jnp.arange(int(ctx.lmax) + 1, dtype=float)
    common_fwhm = jnp.min(jnp.asarray(bf))
    master = MasterBBJax.build(
        m,
        bin_edges=ctx.master_bin_edges,
        nside=ctx.nside,
        lmax=ctx.lmax,
        lmax_mask=ctx.lmax_mask,
        beam_bl=beam_bl(ells, common_fwhm),
    )

    # A shared (rank-3) foreground cannot ride in the mapped pytree -- every leaf
    # there must carry the sim axis -- so it travels as a scan constant and is
    # re-attached inside the body. Per-sim compute is therefore unchanged; what
    # changes is that one sky is stored instead of n_sims copies of it.
    mapped_skies, shared_fg_alm = _split_shared_fg(ctx.harmonic_skies)
    fg_consts = () if shared_fg_alm is None else (shared_fg_alm,)
    # Weights fitted on the analysis mask (the same `m` MASTER uses, override included),
    # or on every pixel. Closed over like `master`, which is built from `m` too.
    cov_kw = {"cov_weight": m} if ctx.cleaner_cov == "mask" else {}

    def _one(hsky, key, gain, w_inv, lens_scale, *shared_fg):
        if shared_fg:
            hsky = dataclasses.replace(hsky, fg_eb_alm=shared_fg[0])
        band_sky = beam_harmonic_sky(
            hsky, bf, bp, beam_fwhm_ref=ctx.beam_fwhm_arcmin, lens_scale=lens_scale
        )
        cmb_qu0 = band_sky.cmb_qu  # the CMB at unit response, for the response leg
        if gain is not None:  # calibration gains act on the sky, not on the noise
            scale = (1.0 + gain)[:, None, None]
            band_sky = dataclasses.replace(
                band_sky, cmb_qu=band_sky.cmb_qu * scale, fg_qu=band_sky.fg_qu * scale
            )
        total = assemble_band_maps(
            band_sky, w_inv, ctx.hit_map, noise_key=key,
            knee_ell=ctx.knee_ell, alpha_knee=ctx.alpha_knee,
        )
        result = cleaner(total, bf, bp, lmax=ctx.lmax, nside=ctx.nside, **cov_kw)
        full = master.bb_from_b_alm(result.cleaned_b_alm)
        if not fg_residual:
            return full, full  # second slot unused; keeps one lax.map signature
        # The cleaner's OWN weights applied to the foreground-only maps: what
        # survives cleaning, in the same estimator and bins as the data vector.
        # No second cleaner solve -- project() reuses the stored weights.
        b_fg = result.project(band_sky.fg_qu)
        c_fg = master.bb_from_b_alm(b_fg)
        if residual == "fg":
            return full, c_fg
        # C_full is bilinear in the band maps, so subtracting the two pieces the
        # analysis models -- the CMB and the noise, each through the same weights --
        # leaves the foreground residual plus every chance-correlation cross term.
        # With the weights fixed, project() is linear and cleaned_b_alm is
        # project(total), so the noise-only projection (noise = total - cmb - fg) is
        # cleaned_b_alm - b_cmb - b_fg: no third projection.
        b_cmb = result.project(band_sky.cmb_qu)
        c_cmb = master.bb_from_b_alm(b_cmb)
        c_noise = master.bb_from_b_alm(result.cleaned_b_alm - b_cmb - b_fg)
        if gain is None:
            return full, jnp.stack([c_fg, full - c_cmb - c_noise])
        # The gains' effect on the CMB through the same weights (one more projection).
        c_cmb0 = master.bb_from_b_alm(result.project(cmb_qu0))
        return full, jnp.stack([c_fg, full - c_cmb - c_noise, c_cmb - c_cmb0])

    # Sharded across every visible device. w_inv and lens_scale ride as consts,
    # not closures: lens_scale can come out of a CPU-sharded delensing solve, and
    # shard_map refuses to close over a value that carries a mesh sharding.
    gains = ctx.band_gains
    rec, rec_fg = _sim_map(
        lambda bk, *cs: _one(bk[0], bk[1], None if gains is None else bk[2], *cs),
        (mapped_skies, ctx.noise_keys) + (() if gains is None else (gains,)),
        remat=remat,
        sim_batch=sim_batch,
        consts=(w_inv, lens_scale, *fg_consts),
        shard=True,
    )
    n_bins = rec.shape[1]
    fg_mean = unmodelled = chance = response = None
    if fg_residual and residual == "fg":
        fg_mean = jnp.mean(rec_fg, axis=0)
    elif fg_residual and gains is not None:
        fg_mean, unmodelled, response = jnp.mean(rec_fg, axis=0)
        chance = unmodelled - fg_mean
    elif fg_residual:
        fg_mean, unmodelled = jnp.mean(rec_fg, axis=0)
        chance = unmodelled - fg_mean
    return CutskyMCTraced(
        covariance=mc_bandpower_covariance(rec, hartlap=True),
        debiased_bandpowers=rec,
        transfer=jnp.ones(n_bins),
        leakage=jnp.zeros(n_bins),
        mean_bandpower=jnp.mean(rec, axis=0),
        f_sky=ctx.f_sky,
        n_sims=ctx.n_sims,
        fg_residual_bandpower=fg_mean,
        unmodelled_bandpower=unmodelled,
        chance_bandpower=chance,
        response_bandpower=response,
    )


def mc_cutsky_cov_traced(
    w_inv: jax.Array,
    ctx: CutskyMCContext,
    cleaner: Cleaner,
    *,
    beam_fwhm: jax.Array | None = None,
    beam_p: jax.Array | None = None,
    mask: jax.Array | None = None,
    cl_bb_res=None,
    cl_bb_res_ells=None,
    fg_residual: bool = False,
    remat: bool = True,
    sim_batch: int = 1,
    wiener_check: bool = True,
    residual: str = "fg",
) -> CutskyMCTraced:
    """Differentiable cut-sky MC bandpower covariance as a function of ``w_inv`` (and beams).

    The ``jax.grad``-able sibling of :func:`mc_cutsky_bandpowers`: with the per-sim
    **unbeamed** ``HarmonicSky`` ensemble + ``inv_noise`` precomputed in ``ctx``
    (``var_pix_ref`` frozen), this beams the sky in-trace, then runs noise -> clean ->
    masked-Wiener -> bandpowers -> debias -> sample covariance entirely in ``jnp``,
    differentiable in the per-band noise amplitude ``w_inv`` under common random
    numbers (the ``ctx.noise_keys`` are fixed). Compose with
    ``optimize.sigma_r_from_external_cov(result.covariance, opt_ctx)`` for a
    ``jax.grad``-able map-based σ(r). Select the on-device jht SHT backend
    (``with sht.sht_backend("jht"): ...``) to run the whole thing on a GPU.

    ``beam_fwhm`` / ``beam_p`` (per-band FWHM [arcmin] / shape exponent) are the
    optional **beam design knobs**: leave them ``None`` (default) to use the frozen
    reference beams in ``ctx`` (the noise-only gradient path — the sky is beamed
    in-trace at the reference, numerically the previously-precomputed sky), or pass
    them as traced arrays for ``jax.grad`` of σ(r) w.r.t. the beams (via
    :func:`augr.optimize_mapbased.sigma_r_from_beam_design`). The cleaner's discrete
    needlet-channel mask is jnp + ``stop_gradient``, so the beam gradient is exact
    within a mask configuration and frozen across mask-membership jumps.

    ``cl_bb_res`` / ``cl_bb_res_ells`` (optional) are the **delensing design knob**:
    a residual lensing ``C_ell^BB`` (e.g.
    ``augr.optimize.DelensCoupling.residual(...)`` evaluated at this design) that the
    sims' lensing B is rescaled to, by ``sqrt(C_res / C_lens)`` per multipole. It
    requires a context built with ``split_lensing=True``. Leave both ``None``
    (default) and the sims stay at full lensing, i.e. ``A_lens = 1`` — which is a
    *choice about the sky*, not a neutral default: a design that delenses gets no
    credit for it in ``Sigma_hat``, so an aperture trade run this way is biased
    against aperture. The companion half of the coupling is the ``SignalModel``'s
    ``delensed_bb`` (:func:`augr.likelihood.from_cutsky.build_cutsky_signal_model`),
    which must be given the *same* residual so model and sims agree. On the
    masked-Wiener branch the transfer ``F_b`` is calibrated against the rescaled
    truth, ``true_bb_binned`` with its lensing part replaced by the residual; that
    assumes ``true_bb_binned`` is the binned ``spectra.cl_bb(ell, r_in)`` of the
    context's own spectra.

    ``fg_residual`` (default False) adds one extra leg per sim: the cleaner's own
    weights applied to the **foreground-only** maps, giving the MC-mean residual-FG
    bandpower on :attr:`CutskyMCTraced.fg_residual_bandpower`. That is the
    unmodelled component the fit does not describe, i.e. the ``Delta D`` that drives
    the r-bias -- see :func:`augr.eig.delta_r_from_residual`. It costs no second
    cleaner solve (``project`` reuses the stored weights), only one more spectrum --
    on the masked-Wiener branch, one more CG solve. The leg matches what each branch's
    data vector reads: MASTER takes the cleaned B alm, so its residual is the
    foreground B alone; the masked-Wiener data leg takes the cleaned E *and* B, so
    its residual includes the foreground E->B leakage the filter lets through (the
    leakage template removes only the CMB's), and is divided by the transfer ``F_b``
    so it sits on the debiased scale of ``mean_bandpower``.

    ``residual`` (default ``"fg"``, read only under ``fg_residual``) selects what counts
    as unmodelled. ``"unmodelled"`` (MASTER branch only) adds the CMB-only map through
    the same weights (one more projection per sim; the noise-only projection follows by
    linearity as the cleaned B alm minus the CMB and foreground projections) and reports
    ``unmodelled_bandpower = mean(C_full - C(cmb) - C(noise))``: the foreground residual
    plus the chance-correlation cross terms a blind ILC creates by fitting its weights to
    the data it cleans. That loss runs ~(n_band - 1) / n_modes per needlet band, so it is
    largest at the reionization bump and is paid in full by a near-empty band.
    ``chance_bandpower`` is the cross-term part alone. The convention is that the
    analysis models the CMB and the noise power through the weights exactly; everything
    else is bias. ``fg_residual_bandpower`` keeps its meaning. With band gains
    (``ctx.band_gains``) it also reports ``response_bandpower``, the mean of
    ``C(project((1+g) cmb)) - C(project(cmb))``: the gains' change to the cleaned CMB, which
    an analysis assuming calibrated bands does not model (one more projection per sim).

    The per-sim loop runs through :func:`_sim_map` over the batched
    ``ctx.harmonic_skies`` -- the cleaner body is traced once, so compile is O(1) in
    ``n_sims`` and the scan accumulates outputs instead of holding an
    ``n_sims``-deep unroll live.

    ``remat`` (default True) checkpoints that body: without it reverse mode retains
    every sim's residuals, and the tape is ``n_sims`` times a per-sim cost growing
    as ``npix`` -- terabytes by nside=1024. Values are bit-identical either way;
    see :func:`_sim_map`. ``sim_batch`` vmaps sims into each step and defaults to 1;
    on the masked-Wiener branch raising it batches a ``while_loop`` CG, so read
    :func:`_sim_map` before doing so. On the MASTER branch the sim axis is split
    across every visible device (the GPUs, or ``JAX_NUM_CPU_DEVICES`` on CPU);
    ``AUGR_SIM_NO_SHARD=1`` opts out. The masked-Wiener branch is safe to batch only under
    ``ctx.wiener_solver == "dense"``, and is then sharded across accelerators (not logical
    CPU devices).

    On the masked-Wiener branch every CG solve uses ``ctx.wiener_precond`` and reports
    its convergence: :attr:`CutskyMCTraced.wiener_max_rel_residual` /
    ``wiener_max_n_iter``. With ``wiener_check=True`` (default) a solve that ends at
    ``ctx.max_iter`` above ``ctx.tol`` raises (``eqx.error_if``; works under ``jit``
    and ``grad``, and fires at the first offending sim). ``wiener_check=False`` only
    records. The backward pass's transpose solves run with the same preconditioner and
    budget but report nothing. Under the dense solver the check is the re-evaluated
    residual of each direct solve (see :func:`_mc_cutsky_cov_wiener_dense`).

    The straight-through gradient flows through a *sample* covariance, so it carries
    Monte-Carlo noise -- characterise grad std vs ``n_sims`` before trusting a
    descent step.
    """
    w_inv = jnp.asarray(w_inv)
    # Beam design knobs: default to the frozen reference (the noise-only path, which
    # then beams in-trace at the reference beams — numerically the precomputed sky).
    # Supplying beam_fwhm / beam_p makes the beams traced (the beam-design gradient).
    bf = ctx.beam_fwhm_arcmin if beam_fwhm is None else beam_fwhm
    bp = ctx.beam_shape_p if beam_p is None else beam_p
    # Delensing design knob: rescale the sims' lensing B to this design's residual.
    lens_scale = _lens_scale(ctx, cl_bb_res, cl_bb_res_ells)
    if residual not in ("fg", "unmodelled"):
        raise ValueError(f"residual must be 'fg' or 'unmodelled', got {residual!r}")
    if residual == "unmodelled" and ctx.estimator != "master":
        raise NotImplementedError(
            "residual='unmodelled' is implemented on the MASTER branch only: the "
            "masked-Wiener data leg is transfer-debiased E+B, so its bilinear split "
            "needs its own derivation."
        )
    if ctx.estimator == "master":
        if ctx.harmonic_skies.fg_comp_eb_alm is not None:
            if fg_residual:
                raise NotImplementedError(
                    "per-component foreground residuals are implemented on the "
                    "masked-Wiener branch only."
                )
            # Unread here; drop it so a shared (rank-4) stack cannot be mapped as sims.
            ctx = dataclasses.replace(
                ctx,
                harmonic_skies=dataclasses.replace(ctx.harmonic_skies, fg_comp_eb_alm=None),
            )
        return _mc_cutsky_cov_master(
            w_inv, ctx, cleaner, bf, bp, mask, lens_scale, fg_residual,
            remat=remat, sim_batch=sim_batch, residual=residual,
        )
    if ctx.band_gains is not None:
        raise NotImplementedError("band_gains are implemented on the MASTER branch only")
    if mask is not None:
        raise ValueError(
            "mask= is only meaningful for estimator='master'. The masked-Wiener "
            "path folds its mask into inv_noise at context-build time, so an "
            "override here would be silently ignored."
        )
    if ctx.inv_noise is None:
        raise ValueError(
            "the masked-Wiener path needs ctx.inv_noise, but this context was "
            "built without it (estimator='master' skips the setup clean that "
            "derives var_pix_ref). Rebuild with "
            "make_cutsky_mc_context(estimator='wiener')."
        )
    if ctx.wiener_solver == "dense":
        return _mc_cutsky_cov_wiener_dense(
            w_inv, ctx, cleaner, bf, bp, lens_scale, fg_residual,
            remat=remat, sim_batch=sim_batch, wiener_check=wiener_check,
        )
    bp_kw = dict(
        bin_matrix=ctx.bin_matrix,
        ell_min=ctx.ell_min,
        nside=ctx.nside,
        lmax=ctx.lmax,
        max_iter=ctx.max_iter,
        tol=ctx.tol,
        precond=ctx.wiener_precond,
        return_info=True,
    )

    # Same shared-foreground handling as the MASTER branch; see the comment there.
    mapped_skies, shared_fg_alm = _split_shared_fg(ctx.harmonic_skies)
    mapped_skies, shared_comp_alm = _split_shared_fg_comp(mapped_skies)
    has_comp = ctx.harmonic_skies.fg_comp_eb_alm is not None
    fg_consts = tuple(c for c in (shared_fg_alm, shared_comp_alm) if c is not None)
    n_shared_fg = int(shared_fg_alm is not None)

    def _one(hsky, key, *consts):
        if n_shared_fg:
            hsky = dataclasses.replace(hsky, fg_eb_alm=consts[0])
        comp = consts[n_shared_fg] if len(consts) > n_shared_fg else hsky.fg_comp_eb_alm
        legs = _wiener_legs(
            ctx, cleaner, bf, bp, lens_scale, fg_residual, has_comp, hsky, key, w_inv, comp
        )
        out = [
            cutsky_bb_bandpower(
                qu, ctx.inv_noise, ctx.cl_ee_prior, ctx.cl_bb_prior, **bp_kw
            )
            for qu in legs
        ]
        recs = tuple(rec for rec, _ in out)
        n_iter = jnp.stack([info.n_iter for _, info in out])
        rel = jnp.stack([info.rel_residual for _, info in out])
        if wiener_check:
            recs = eqx.error_if(
                recs,
                jnp.any(_wiener_unconverged(n_iter, rel, ctx.max_iter, ctx.tol)),
                "masked-Wiener CG did not converge (a solve hit ctx.max_iter above "
                "ctx.tol). Raise max_iter, enable wiener_precond in "
                "make_cutsky_mc_context, or pass wiener_check=False to only record "
                "it in wiener_max_rel_residual.",
            )
        return (*recs, jnp.max(rel), jnp.max(n_iter))

    # Sequential scan over the sim axis: the cleaner body is traced ONCE and reused
    # per sim -- O(1) compile in n_sims, scan-accumulated outputs (no live
    # n_sims-deep unroll). ctx.harmonic_skies is a batched (unbeamed) HarmonicSky
    # (leading sim axis on its alm leaves); the map slices it back to a per-sim
    # HarmonicSky that `_one` beams in-trace. Scan rather than vmap is the default
    # here for a reason specific to THIS branch: `cutsky_bb_bandpower` runs a
    # `while_loop` CG (jht.wiener, run to convergence) three times per sim (four under
    # fg_residual), and vmapping a while_loop runs it until every lane converges --
    # so `sim_batch > 1` makes each batch cost its slowest member. Raise it only with a measurement.
    *recs, rel_max, n_iter_max = _sim_map(
        lambda bk, *cs: _one(bk[0], bk[1], *cs),
        (mapped_skies, ctx.noise_keys),
        remat=remat,
        sim_batch=sim_batch,
        consts=fg_consts,
    )
    return _wiener_traced_outputs(ctx, lens_scale, fg_residual, has_comp, recs, rel_max,
                                  n_iter_max)


def _wiener_legs(ctx, cleaner, bf, bp, lens_scale, fg_residual, has_comp, hsky, key, w_inv,
                 comp):
    """One sim's cleaned Q/U legs for the masked-Wiener estimator: data, CMB-B, CMB-E, and
    under ``fg_residual`` the foreground (and per-component) footprints."""
    # Beam the (frozen, unbeamed) per-sim harmonic sky in-trace, so the beams flow
    # the gradient. The BandSky static beam field carries the concrete reference
    # (metadata only; assemble_band_maps reads only cmb_qu / fg_qu).
    band_sky = beam_harmonic_sky(
        hsky, bf, bp, beam_fwhm_ref=ctx.beam_fwhm_arcmin, lens_scale=lens_scale
    )
    total = assemble_band_maps(
        band_sky,
        w_inv,
        ctx.hit_map,
        noise_key=key,
        knee_ell=ctx.knee_ell,
        alpha_knee=ctx.alpha_knee,
    )
    cov_kw = {"cov_weight": ctx.mask} if ctx.cleaner_cov == "mask" else {}
    result = cleaner(total, bf, bp, lmax=ctx.lmax, nside=ctx.nside, **cov_kw)
    legs = [
        result.cleaned_qu(),
        _cleaned_b_qu(result, band_sky.cmb_qu),
        _cleaned_e_qu(result, band_sky.cmb_qu),
    ]
    if fg_residual:
        # The foreground's footprint on rec_full: its cleaned E and B, through the
        # same filter. The E half is the foreground E->B leakage, which the CMB-E
        # leakage template does not remove.
        fg = band_sky.fg_qu
        legs.append(_cleaned_b_qu(result, fg) + _cleaned_e_qu(result, fg))
        if has_comp:
            # Each component through the same stored weights (project is linear in
            # its input, so the component maps sum to the total's cleaned map).
            for c in range(comp.shape[0]):
                fg_c = _beam_fg_eb(comp[c], bf, ctx.lmax, ctx.nside, beam_shape_p=bp)
                legs.append(_cleaned_b_qu(result, fg_c) + _cleaned_e_qu(result, fg_c))
    return legs


# Logical CPU devices share one thread pool, so sharding the dense branch over
# JAX_NUM_CPU_DEVICES buys nothing -- and it issues large LAPACK calls concurrently from
# several threads, which osx-arm64 OpenBLAS 0.3.32 got wrong (a sharded 1242-DOF triangular
# solve off by 1e8-1e40; exact under OMP_NUM_THREADS=1 or Accelerate, which the osx-arm64
# env now uses). Other BLAS builds are unchecked, so the dense branch shards over
# accelerators only. Tests flip this, under OMP_NUM_THREADS=1, to exercise the sharded path.
_DENSE_SHARD_CPU = False

# Decades of the residual reported by the dense check: the message is static under jit,
# so the residual is bucketed (index 0 is NaN / inf, then [1e-16, 1e-15), ..., >= 1e2).
_RESIDUAL_DECADES = np.arange(-16, 3)


def _dense_residual_bad(rel, tol: float):
    """True above ``tol`` or non-finite (``rel > tol`` alone lets a NaN through)."""
    return ~(rel <= tol)


def _residual_decade(rel):
    """Index of ``rel``'s decade into :func:`_dense_residual_msgs` (0 if non-finite)."""
    k = jnp.clip(jnp.floor(jnp.log10(rel)), _RESIDUAL_DECADES[0], _RESIDUAL_DECADES[-1])
    idx = (k - _RESIDUAL_DECADES[0]).astype(jnp.int32) + 1
    return jnp.where(jnp.isfinite(rel), idx, 0)


def _dense_residual_msgs(tol: float) -> tuple[str, ...]:
    """Messages for the dense residual check, one per :func:`_residual_decade` index."""
    head = "dense masked-Wiener solve has a residual "
    tail = (f" (tol {tol:g}): the factor does not describe ctx.inv_noise (built for another "
            "mask, hit map or var_pix_ref?), or the solve itself failed.")
    spans = [f"in [1e{k}, 1e{k + 1})" for k in _RESIDUAL_DECADES[:-1]]
    spans.append(f">= 1e{_RESIDUAL_DECADES[-1]}")
    return (head + "that is NaN or inf" + tail, *(head + s + tail for s in spans))


def _mc_cutsky_cov_wiener_dense(
    w_inv, ctx, cleaner, bf, bp, lens_scale, fg_residual, *, remat, sim_batch, wiener_check
) -> CutskyMCTraced:
    """Masked-Wiener branch of :func:`mc_cutsky_cov_traced` under ``ctx.wiener_solver == "dense"``.

    The legs are those of the CG branch; each sim solves all of them at once against
    ``ctx.wiener_factor``. With no ``while_loop`` left, ``sim_batch`` batches sims, and on
    an accelerator the sim axis is sharded across the visible devices (not over logical
    CPU devices: see ``_DENSE_SHARD_CPU``). The factor,
    ``inv_noise``, ``w_inv`` and ``lens_scale`` enter one ``jax.jit`` as arguments: a
    closed-over factor would be compiled in as a constant. ``wiener_check`` re-evaluates
    each solve's residual with the matrix-free operator and raises above ``ctx.tol``;
    without it ``wiener_max_rel_residual`` is NaN. ``wiener_max_n_iter`` is 0.
    """
    mapped_skies, shared_fg_alm = _split_shared_fg(ctx.harmonic_skies)
    mapped_skies, shared_comp_alm = _split_shared_fg_comp(mapped_skies)
    has_comp = ctx.harmonic_skies.fg_comp_eb_alm is not None
    fg_consts = tuple(c for c in (shared_fg_alm, shared_comp_alm) if c is not None)
    n_shared_fg = int(shared_fg_alm is not None)
    kw = dict(bin_matrix=ctx.bin_matrix, ell_min=ctx.ell_min, nside=ctx.nside, lmax=ctx.lmax,
              return_info=wiener_check)

    def _one(hsky, key, w_inv, lens_scale, inv_noise, factor, *consts):
        if n_shared_fg:
            hsky = dataclasses.replace(hsky, fg_eb_alm=consts[0])
        comp = consts[n_shared_fg] if len(consts) > n_shared_fg else hsky.fg_comp_eb_alm
        legs = _wiener_legs(
            ctx, cleaner, bf, bp, lens_scale, fg_residual, has_comp, hsky, key, w_inv, comp
        )
        out = cutsky_bb_bandpower_dense(jnp.stack(legs), inv_noise, factor, **kw)
        binned, info = out if wiener_check else (out, None)
        recs = tuple(binned[i] for i in range(len(legs)))
        if wiener_check:
            rel_max = jnp.max(info.rel_residual)
            recs = eqx.branched_error_if(
                recs, _dense_residual_bad(rel_max, ctx.tol), _residual_decade(rel_max),
                _dense_residual_msgs(ctx.tol),
            )
        else:
            rel_max = jnp.asarray(jnp.nan)
        return (*recs, rel_max, jnp.zeros((), jnp.int32))

    shard = jax.default_backend() != "cpu" or _DENSE_SHARD_CPU

    def run(xs, *consts):
        return _sim_map(
            lambda bk, *cs: _one(bk[0], bk[1], *cs), xs, remat=remat, sim_batch=sim_batch,
            consts=consts, shard=shard,
        )

    *recs, rel_max, n_iter_max = jax.jit(run)(
        (mapped_skies, ctx.noise_keys), w_inv, lens_scale, ctx.inv_noise, ctx.wiener_factor,
        *fg_consts,
    )
    return _wiener_traced_outputs(ctx, lens_scale, fg_residual, has_comp, recs, rel_max,
                                  n_iter_max)


def _wiener_traced_outputs(ctx, lens_scale, fg_residual, has_comp, recs, rel_max, n_iter_max):
    """Debias the per-sim Wiener legs and pack :class:`CutskyMCTraced` (both solvers)."""
    rec_full, rec_b, rec_e, *rec_fg = recs

    # The transfer's denominator is the binned power the sims' B actually carries.
    # Under cl_bb_res their lensing part is rescaled to the residual, so the full
    # lensing in true_bb_binned is swapped for lens_scale^2 * C_lens (= the residual).
    true_b = ctx.true_bb_binned
    if lens_scale is not None:
        true_b = true_b + mk.bin_spectrum(
            (lens_scale**2 - 1.0) * ctx.cl_bb_lens_ref, ctx.bin_matrix, ctx.ell_min
        )
    transfer = mk.transfer_function(rec_b, true_b)
    leakage = mk.leakage_template(rec_e)
    debiased = mk.debias_bandpower(rec_full, transfer, leakage)
    cov = mc_bandpower_covariance(debiased, hartlap=True)
    fg_per_sim = fg_mean = comp_per_sim = comp_mean = None
    if fg_residual:
        fg_per_sim = rec_fg[0] / transfer
        # Mean of the raw leg, then / F_b: the original order of operations, so the
        # total stays bit-identical to the pre-component output. The components follow
        # the same order, so (total - a - b) / 2 is formed from like quantities.
        fg_mean = jnp.mean(rec_fg[0], axis=0) / transfer
        if has_comp:
            raw = jnp.stack(rec_fg[1:], axis=1)
            comp_per_sim = raw / transfer
            comp_mean = jnp.mean(raw, axis=0) / transfer

    return CutskyMCTraced(
        covariance=cov,
        debiased_bandpowers=debiased,
        transfer=transfer,
        leakage=leakage,
        mean_bandpower=jnp.mean(debiased, axis=0),
        f_sky=ctx.f_sky,
        n_sims=ctx.n_sims,
        # Divided by F_b but NOT leakage-subtracted: debias's leakage term is the
        # CMB's, already removed from the data; the foreground's stays in it.
        fg_residual_bandpower=fg_mean,
        wiener_max_rel_residual=jnp.max(rel_max),
        wiener_max_n_iter=jnp.max(n_iter_max),
        rec_transfer=rec_b,
        fg_residual_per_sim=fg_per_sim,
        fg_residual_components=comp_mean,
        fg_residual_components_per_sim=comp_per_sim,
    )
