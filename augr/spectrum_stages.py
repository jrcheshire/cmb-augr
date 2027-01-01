"""spectrum_stages.py — Monte-Carlo covariance of cut-sky B-mode bandpowers after cleaning.

For each simulation: build the band maps (CMB E+B, foregrounds, noise), clean them with a
:class:`augr.cleaning.Cleaner`, estimate binned ``C_ℓ^{BB}`` on the masked sky, debias, and
take the sample covariance for ``FisherForecast(external_covariance=...)``.

* :func:`mc_cutsky_bandpowers`: eager, process-pool ensemble; masked-Wiener estimator.
* :func:`make_cutsky_mc_context` + :func:`mc_cutsky_cov_traced`: differentiable in the band
  noise, beams, mask and delensing residual; MASTER or masked-Wiener estimator.

The masked-Wiener transfer ``F_b`` and E→B leakage are measured by projecting each sim's CMB
through that sim's own cleaner weights. Do not clean B-only or E-only sims separately: ILC
weights depend on the data, so that would calibrate a different filter. The debias rescales
the covariance, ``diag(1/F) Cov(C_rec) diag(1/F)``, onto beam-free bandpowers.

Conventions follow :mod:`augr.masking`: Galactic-frame RING maps in μK, and priors at r = 0
beamed by the common resolution ``B_c``, so that ``F_b`` absorbs ``B_c²``.
See ``docs/cut_sky.md``.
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
    """Output of :func:`mc_cutsky_bandpowers`: debiased bandpowers and their MC covariance.

    Attributes
    ----------
    debiased_bandpowers
        Per-sim debiased binned ``C_b^{BB}`` (beam-free), ``(n_sims, n_bins)``.
    covariance
        Their Hartlap-corrected sample covariance ``(n_bins, n_bins)``, for
        ``FisherForecast(external_covariance=...)``.
    transfer, leakage
        Transfer ``F_b`` (from the cleaned CMB B) and additive E→B leakage (from the cleaned
        CMB E), each ``(n_bins,)``.
    mean_bandpower
        Ensemble mean of ``debiased_bandpowers``, ``(n_bins,)``.
    f_sky
        Mean of the mask.
    n_sims, var_pix_ref
        Ensemble size, and the per-pixel noise variance [μK²] of the Wiener filter.
    rec_full
        Raw (pre-debias) per-sim bandpowers ``(n_sims, n_bins)``, e.g. to debias one ensemble
        with another's ``transfer`` / ``leakage``.
    rec_transfer
        Raw per-sim transfer-leg bandpowers ``(n_sims, n_bins)``. Their mean over the binned
        truth is ``transfer``, so their scatter gives its MC error.
    wiener_max_rel_residual, wiener_max_n_iter
        Largest final CG relative residual and iteration count over all solves.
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
    """Signal prior ``cl · beam_bl(ℓ, B_c)²`` on ℓ = 0..lmax, clipped at 0.

    The masked-Wiener priors describe the beamed data. ``cl`` is beam-free [μK²].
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
    """Raw binned ``C_b^{BB}`` ``(n_bins,)`` of one cleaned Q/U map, masked-Wiener estimator.

    Not debiased. Arguments as in :func:`augr.masking.masked_wiener_bb` and
    :func:`augr.masking.bin_spectrum`; ``return_info`` gives ``(binned, SolveInfo)``.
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
    (:func:`augr.masking.masked_wiener_bb_dense`). ``return_info`` gives ``(binned,
    SolveInfo)`` with per-map residuals.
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
    """True where a CG solve stopped at ``max_iter`` above ``tol``, or its residual is NaN."""
    return ((n_iter >= max_iter) & (rel_residual > tol)) | (rel_residual != rel_residual)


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
    """One sim's beamed component maps and total band maps: ``(sky, total)``."""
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
    """One realization: simulate, clean, and filter the data, CMB-B and CMB-E legs.

    Returns ``(rec_full, rec_b, rec_e, n_iter, rel_residual)``, the last two per leg.
    Module-level so that it pickles under the spawn pool.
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
    """Masked-Wiener MC ensemble → debiased bandpowers and their covariance (not differentiable).

    Each sim is cleaned once; the transfer and leakage legs are projected through the same
    weights. Raises ``RuntimeError`` if any CG solve is unconverged, because a truncated
    filter depends on the data and biases the debias.

    Parameters
    ----------
    cleaner
        A spin-2 :class:`augr.cleaning.Cleaner`, built with ``clean_e=True``.
    freqs_ghz, beam_fwhm_arcmin, w_inv
        Per-band centres [GHz], beams [arcmin], white-noise power [μK²·sr].
    nside, lmax
        HEALPix resolution and band limit.
    mask
        Binary mask ``(npix,)``, folded into the filter's inverse noise.
    cl_ee
        Beam-free lensed EE [μK²] on ℓ = 0..lmax: the sims' E spectrum and the EE prior. Use
        ``delensing.load_lensing_spectra().cl_ee_len``.
    cl_bb_prior_unbeamed
        Beam-free lensing BB [μK²] on ℓ = 0..lmax, the BB prior.
    bin_matrix, ell_min
        Binning of the forecast ``SignalModel``, ``(n_bins, n_ells)`` from ``ell_min``.
    true_bb_binned
        Binned beam-free input ``C_b^{BB}`` at ``r_in``, the transfer's denominator.
    n_sims, base_seed
        Ensemble size and first seed. Sims use ``base_seed .. base_seed + n_sims - 1``; the
        setup clean for ``var_pix_ref`` uses ``base_seed + n_sims``. The Hartlap correction
        needs ``n_sims > n_bins + 2``.
    fg_model, r_in
        PySM preset (``None`` = CMB only) and the input tensor-to-scalar ratio.
    hit_map
        Relative exposure ``(npix,)``; ``None`` → uniform.
    var_pix_ref
        Filter noise variance per pixel [μK²]; ``None`` → estimated from one cleaned noise
        map. A mismatch makes the filter suboptimal but is absorbed by ``F_b``.
    knee_ell, alpha_knee
        Optional 1/f noise (``None`` → white).
    max_iter, tol
        CG iteration budget and relative-residual tolerance.
    workers
        Process-pool size (1 → serial). Results do not depend on it. ``workers > 1`` needs a
        picklable cleaner: ``nilc_cleaner`` is, ``cmilc_cleaner`` is not. Keep ``workers`` times
        the SHT threads (``DUCC0_NUM_THREADS`` / ``OMP_NUM_THREADS``) near the CPU count.
    spectra
        ``CMBSpectra`` of the sims; ``None`` → the default templates.
    bandpasses
        Per-band ``Bandpass`` for the foreground sims; ``None`` → band centres.
    wiener_precond, wiener_ell_split
        Use :func:`augr.masking.wiener_preconditioner` with this ``ell_split``, built once.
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

    # Cleaned-map noise variance at the maximum-exposure pixel, from one setup clean.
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
# differentiable cut-sky MC
# ---------------------------------------------------------------------------
#
# :func:`make_cutsky_mc_context` runs eagerly, once: the per-sim unbeamed skies (PySM and
# synalm are not traceable) and the Wiener filter at a fixed reference ``var_pix_ref``.
# :func:`mc_cutsky_cov_traced` beams the skies, adds noise, cleans, and forms the bandpower
# covariance, all traced. Noise and sky draws are common random numbers across designs.


class CutskyMCContext(eqx.Module):
    """Inputs of :func:`mc_cutsky_cov_traced` that are fixed across designs.

    Built by :func:`make_cutsky_mc_context`. A pytree: array fields are traced leaves; binning,
    resolution and solver settings are static. Pass it to a jitted function as an argument,
    because a closed-over ``wiener_factor`` would be compiled in as a constant.

    The skies are stored unbeamed so that the beams can be design parameters.
    ``beam_fwhm_arcmin`` / ``beam_shape_p`` are the reference beams: they set the Wiener filter
    and are the default when the traced forward is given none.
    """

    harmonic_skies: (
        HarmonicSky  # batched and unbeamed; per-sim leaves carry a leading sim axis
    )
    noise_keys: (
        jax.Array
    )  # (n_sims, 2) stacked PRNGKeys, fixed across designs
    beam_fwhm_arcmin: tuple = eqx.field(
        static=True
    )  # reference beams [arcmin]
    # reference beam shape exponents (None = Gaussian)
    beam_shape_p: tuple | None = eqx.field(static=True)
    # Wiener filter N⁻¹ (npix,) [μK⁻²], mask folded in; None on a MASTER context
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
    # noise level of inv_noise [μK²]; None on a MASTER context
    var_pix_ref: float | None = eqx.field(static=True)
    f_sky: float = eqx.field(static=True)
    # Analysis mask (npix,), a traced leaf. MASTER uses it directly; the Wiener path reads it only
    # for cleaner_cov="mask", since its filter mask is in inv_noise.
    mask: jax.Array | None = None
    # Beam-free lensing BB of the sims on ell = 0..lmax, the denominator of the delensing rescale
    # (cl_bb_res=); None unless the skies carry a lensing/tensor split.
    cl_bb_lens_ref: jax.Array | None = None
    # jht.WienerPreconditioner of the CG solver; None on MASTER, if disabled, or under dense
    wiener_precond: tuple | None = None
    # Cholesky factor for wiener_solver="dense" (8 n_dof² bytes: 44 GB at lmax 192)
    wiener_factor: mk.WienerFactor | None = None
    wiener_solver: str = eqx.field(static=True, default="cg")
    estimator: str = eqx.field(static=True, default="master")
    lmax_mask: int | None = eqx.field(static=True, default=None)
    # Inclusive (lo, hi) edges read from bin_matrix. Static: a traced leaf has no values in-trace.
    master_bin_edges: tuple | None = eqx.field(static=True, default=None)
    # Pixels the cleaner's covariance is fitted on: "full", or "mask" (passed as its cov_weight)
    cleaner_cov: str = eqx.field(static=True, default="full")
    # Calibration gains g (n_sims, n_band) or None; the sky (CMB + FG) is scaled by 1 + g before
    # noise is added. MASTER only.
    band_gains: jax.Array | None = None


class CutskyMCTraced(eqx.Module):
    """Output of :func:`mc_cutsky_cov_traced`: :class:`CutskyMC` as traced arrays, plus residuals.

    Feed ``covariance`` to ``optimize.sigma_r_from_external_cov`` or
    ``FisherForecast(external_covariance=...)``. All bandpowers are beam-free and debiased unless
    noted. ``f_sky`` is the mean of the context's mask; a ``mask=`` override does not change it.
    Optional fields are ``None`` when not computed.
    """

    covariance: jax.Array
    debiased_bandpowers: jax.Array
    transfer: jax.Array
    leakage: jax.Array
    mean_bandpower: jax.Array
    f_sky: float = eqx.field(static=True)
    n_sims: int = eqx.field(static=True)
    # Mean residual-foreground bandpowers (n_bins,): the cleaner's weights applied to the
    # foreground-only maps. This is the ΔD of eig.delta_r_from_residual. Needs fg_residual=True.
    fg_residual_bandpower: jax.Array | None = None
    # Largest relative residual / iteration count over all Wiener solves; None on MASTER
    wiener_max_rel_residual: jax.Array | None = None
    wiener_max_n_iter: jax.Array | None = None
    # Raw per-sim transfer leg (n_sims, n_bins), for the MC error of `transfer`; Wiener only
    rec_transfer: jax.Array | None = None
    # Per-sim residual-foreground bandpowers (n_sims, n_bins); Wiener only
    fg_residual_per_sim: jax.Array | None = None
    # Residual per PySM component when the context carries fg_comp_eb_alm: mean (n_comp, n_bins)
    # and per-sim (n_sims, n_comp, n_bins). For two components the cross term is
    # (total - first - second) / 2.
    fg_residual_components: jax.Array | None = None
    fg_residual_components_per_sim: jax.Array | None = None
    # MASTER with residual="unmodelled": the mean of C_full - C(cmb) - C(noise) through the
    # cleaner's weights, i.e. the foreground residual plus the chance-correlation cross terms;
    # and the cross terms alone.
    unmodelled_bandpower: jax.Array | None = None
    chance_bandpower: jax.Array | None = None
    # As above with band gains: the mean of C(project((1+g) cmb)) - C(project(cmb)), the gains'
    # change to the cleaned CMB. Not included in unmodelled_bandpower.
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
    """Precompute the simulated skies and the filter for :func:`mc_cutsky_cov_traced`.

    Parameters not listed are those of :func:`mc_cutsky_bandpowers`, and ``w_inv`` and the beams
    are the reference design: they set ``var_pix_ref`` and the default beams. The CMB, noise and
    setup-clean seeds are the same too.

    Parameters
    ----------
    estimator
        ``"master"`` (default; unbiased mode decoupling, takes an apodized mask, and any cleaner)
        or ``"wiener"`` (binary mask, spin-2 cleaner). MASTER builds no filter: ``inv_noise`` and
        ``var_pix_ref`` stay ``None`` and there is no setup clean.
    lmax_mask
        Band limit of the MASTER mask spectrum; ``None`` → ``3 nside − 1``.
    harmonic_skies, noise_keys
        Precomputed sky ensemble and its keys (:func:`load_sky_cache`), so that PySM is not
        needed. ``n_sims`` is taken from it, and the Wiener path then also needs ``var_pix_ref``.
    fg_eb_alm
        One precomputed unbeamed foreground ``(n_band, 2, n_alm)`` for all sims
        (:func:`load_fg_cache`). ``fg_model`` is then not read, so check it against the cache.
    fg_comp_eb_alm
        Foreground split by PySM component (:func:`augr.compsep_sims.fg_eb_alm_components`), for
        per-component residuals: shared ``(n_comp, n_band, 2, n_alm)``, or per-sim ``(n_sims + 1,
        n_comp, n_band, 2, n_alm)`` whose last entry is the setup clean's. Exclusive with
        ``fg_eb_alm`` and ``harmonic_skies``, which also exclude each other.
    share_fg
        Store one foreground when all sims have the same one (presets without a PySM
        ``*Realization`` component, e.g. ``d1s1``, ``d10s5``), and run PySM once for them.
        Stochastic presets keep one per sim.
    fg_seed_offset
        Generated foregrounds: draw them at ``seed + fg_seed_offset``. ``None`` reuses the CMB
        seed, which correlates the small scales of a stochastic first component (``d11``) with
        the CMB, so set an offset for stochastic presets.
    beam_shape_p
        Reference per-band beam shape exponents; ``None`` → Gaussian.
    split_lensing
        Draw lensing and tensor B separately, which ``cl_bb_res=`` in
        :func:`mc_cutsky_cov_traced` requires.
    wiener_solver
        ``"cg"``, or ``"dense"``: factor the filter once (:func:`augr.masking.wiener_factor`) and
        solve directly, which also allows ``sim_batch > 1``. Memory grows as ``lmax⁴``.
    wiener_normal
        For ``"dense"``: :func:`augr.masking.wiener_normal_matrix` at **unit** noise,
        ``inv_noise_map(hit_map, 1.0, mask=mask)``, as an array (copied) or a ``.npy`` path
        (factored in place). Refused if it does not match the matrix-free operator to ``tol``.
    wiener_factor_on_device
        Factor on the JAX device; see the warning in :func:`augr.masking.wiener_factor`.
    cleaner_cov
        Pixels the cleaner's weights are fitted on: ``"full"``, or ``"mask"`` (weighted by the
        analysis mask; global-weight cleaners only). Full-sky weights are tuned to the Galactic
        plane, which the analysis then discards.
    gain_rms
        Per-band calibration-gain rms ``(n_band,)``, MASTER only. Each sim draws
        ``g ~ N(0, gain_rms)`` and observes ``(1 + g)(CMB + FG) + noise``.
    """
    if cleaner_cov not in ("full", "mask"):
        raise ValueError(f"cleaner_cov must be 'full' or 'mask', got {cleaner_cov!r}")
    if cleaner_cov == "mask" and mask is None:
        raise ValueError("cleaner_cov='mask' needs a mask")
    cov_kw = {"cov_weight": jnp.asarray(mask)} if cleaner_cov == "mask" else {}
    # MASTER reads no inv_noise. Skipping its setup clean also lets a clean_e=False cleaner
    # build a context, since that clean calls project_e().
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
        # One batched sky (leading sim axis), so the traced forward maps over sims in one trace.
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

    if share_fg:
        harmonic_skies = share_constant_fg(harmonic_skies, strict=False)

    # Same setup clean as mc_cutsky_bandpowers (sim base_seed + n_sims).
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


GAIN_STREAM = 0x6A17  # fold_in tag for the gain draws from each sim's noise key


def _band_gains(gain_rms, noise_keys, n_band: int, estimator: str):
    """``(n_sims, n_band)`` gains ``g ~ N(0, gain_rms)`` from the sims' noise keys, or None.

    Folded from each sim's own key, so a sim's gains do not depend on ``n_sims``.
    """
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
    """A saved sky ensemble (:func:`save_sky_cache`), for building a context without PySM.

    Pass ``harmonic_skies``, ``noise_keys`` and ``var_pix_ref`` to
    :func:`make_cutsky_mc_context`. The other fields are metadata to check against the run.
    """

    harmonic_skies: HarmonicSky
    noise_keys: jax.Array
    # None for a MASTER context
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
    """Save the sky ensemble, noise keys and ``var_pix_ref`` of ``ctx`` to ``path`` (.npz).

    ``fg_model`` and ``base_seed`` are recorded as metadata; ``ctx`` does not carry them.
    Contexts with per-component foregrounds raise ``NotImplementedError``.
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
        has_cmb_b_lens=np.asarray(hs.cmb_b_lens_alm is not None),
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
    """Load a :class:`SkyCache` written by :func:`save_sky_cache`. Does not need pysm3."""
    z = np.load(path, allow_pickle=False)
    fg = jnp.asarray(z["fg_eb_alm"]) if bool(z["has_fg"]) else None
    cmb_e = jnp.asarray(z["cmb_e_alm"]) if bool(z["has_cmb_e"]) else None
    # Files may lack the two optional flags: no split, and a stored var_pix_ref.
    b_lens = (
        jnp.asarray(z["cmb_b_lens_alm"])
        if bool(z.get("has_cmb_b_lens", np.asarray(False)))
        else None
    )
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
    """One static foreground sky, usable with any ``n_sims`` and seeds.

    ``fg_eb_alm`` is ``(n_band, 2, n_alm)``, unbeamed; pass it to
    ``make_cutsky_mc_context(fg_eb_alm=...)``. Check the metadata against the run; the bandpasses
    are not recorded.
    """

    fg_eb_alm: jax.Array
    fg_model: str
    freqs_ghz: tuple[float, ...]
    nside: int
    lmax: int


def save_fg_cache(path, fg_eb_alm, *, fg_model: str, freqs_ghz, nside: int, lmax: int) -> None:
    """Save a static foreground (``compsep_sims.static_fg_eb_alm``) to ``path`` (.npz).

    ``fg_eb_alm`` is ``(n_band, 2, n_alm)``, unbeamed.
    """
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
    """Load an :class:`FgCache` written by :func:`save_fg_cache`. Does not need pysm3."""
    z = np.load(path, allow_pickle=False)
    return FgCache(
        fg_eb_alm=jnp.asarray(z["fg_eb_alm"]),
        fg_model=str(z["fg_model"]),
        freqs_ghz=tuple(float(f) for f in z["freqs_ghz"]),
        nside=int(z["nside"]),
        lmax=int(z["lmax"]),
    )


def _edges_from_bin_matrix(bin_matrix, ell_min: int) -> tuple[tuple[int, int], ...]:
    """Inclusive ``(lo, hi)`` bin edges from the nonzero support of each ``bin_matrix`` row.

    Keeps the MASTER bins equal to the Fisher bins. Raises on an empty or non-contiguous row.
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
    """Per-ℓ factor ``sqrt(C_res / C_lens)`` on ℓ = 0..lmax that delenses the sims' lensing B.

    ``C_res`` is interpolated linearly and held constant outside ``cl_bb_res_ells``. ``None`` if
    ``cl_bb_res`` is ``None``. Where ``C_lens`` or ``C_res`` is 0 the factor is 0; the double
    ``where`` keeps ``sqrt`` off its infinite derivative there, which would give a NaN gradient.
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
    ok = lens > 0.0
    ratio = jnp.where(ok, jnp.clip(res, 0.0, None) / jnp.where(ok, lens, 1.0), 0.0)
    pos = ratio > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, ratio, 1.0)), 0.0)


def share_constant_fg(hsky: HarmonicSky, *, strict: bool = True) -> HarmonicSky:
    """Collapse a per-sim foreground ensemble to one sky when all sims have the same one.

    PySM presets without a ``*Realization`` component ignore the seed, so their per-sim copies
    ``(n_sims, n_band, 2, n_alm)`` are identical. Returns a sky whose ``fg_eb_alm`` has no sim
    axis; its rank (3) is what marks it shared. Equality is exact, since any difference means
    the model draws per sim.

    If the ensemble varies, ``strict=True`` raises ``ValueError`` and ``strict=False`` returns it
    unchanged.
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
        # The components of a constant total are constant too.
        comp = jnp.asarray(comp)
        if float(jnp.max(jnp.abs(comp - comp[0:1]))) != 0.0:
            raise ValueError(
                "fg_eb_alm is constant across sims but fg_comp_eb_alm is not; the "
                "components do not belong to this total."
            )
        out = dataclasses.replace(out, fg_comp_eb_alm=comp[0])
    return out


def _split_shared_fg_comp(hsky: HarmonicSky) -> tuple[HarmonicSky, jax.Array | None]:
    """:func:`_split_shared_fg` for ``fg_comp_eb_alm``: shared is rank 4, per-sim is rank 5."""
    comp = hsky.fg_comp_eb_alm
    if comp is None or jnp.asarray(comp).ndim == 5:
        return hsky, None
    return dataclasses.replace(hsky, fg_comp_eb_alm=None), jnp.asarray(comp)


def _split_shared_fg(hsky: HarmonicSky) -> tuple[HarmonicSky, jax.Array | None]:
    """Split a shared (rank-3) ``fg_eb_alm`` off: ``(sky_without_fg, shared_fg or None)``.

    Every leaf that :func:`_sim_map` maps must carry the sim axis, so a shared foreground goes
    through ``consts``. A per-sim (rank-4) foreground stays in the sky.
    """
    fg = hsky.fg_eb_alm
    if fg is None or jnp.asarray(fg).ndim == 4:
        return hsky, None
    return dataclasses.replace(hsky, fg_eb_alm=None), jnp.asarray(fg)


_SIM_NO_SHARD_ENV = "AUGR_SIM_NO_SHARD"


def _sim_shard_devices() -> int:
    """Number of devices a ``shard=True`` per-sim map splits over (1 = no sharding).

    ``jax.device_count()``: the visible GPUs, or ``JAX_NUM_CPU_DEVICES`` logical devices on CPU
    (read by JAX at import). ``AUGR_SIM_NO_SHARD=1`` forces 1. Read at trace time.
    """
    if os.environ.get(_SIM_NO_SHARD_ENV, "") not in ("", "0"):
        return 1
    return int(jax.device_count())


@functools.lru_cache(maxsize=4)
def _sim_mesh(n_dev: int):
    """Cached 1-D device mesh over the sim axis.

    ``AxisType.Auto`` for the reason in :func:`augr.delensing_fullsky_jax._l_mesh`.
    """
    return jax.make_mesh((n_dev,), ("sims",), axis_types=(jax.sharding.AxisType.Auto,))


def _sim_map(
    body, xs, *, remat: bool, sim_batch: int = 1, consts: tuple = (), shard: bool = False
):
    """``lax.map`` of ``body(sim, *consts)`` over sims, optionally checkpointed, batched, sharded.

    Parameters
    ----------
    xs
        Pytree whose every leaf carries the sim axis first.
    remat
        Checkpoint the body, so reverse mode stores only the per-sim inputs. Without it the tape
        grows as ``n_sims · npix``. A Python bool, read at trace time.
    sim_batch
        Sims vmapped per step: more memory, larger kernels, and results equal only to rounding.
        Keep 1 for a body with a CG ``while_loop``, which under ``vmap`` runs until its slowest
        lane converges.
    consts
        Values common to all sims, passed unmapped. Anything that depends on the caller's traced
        inputs must come through here: ``shard_map`` cannot close over a value that carries a
        mesh sharding.
    shard
        Split the sim axis over :func:`_sim_shard_devices` devices. The sims are padded to a
        multiple of ``sim_batch · n_dev``, and a padded slot costs a full sim.
    """
    if isinstance(sim_batch, bool) or not isinstance(sim_batch, int) or sim_batch < 1:
        raise ValueError(f"sim_batch must be a Python int >= 1, got {sim_batch!r}")
    if not isinstance(remat, bool):
        raise ValueError(f"remat must be a Python bool (trace-time), got {remat!r}")

    leaves = jax.tree.leaves(xs)
    if not leaves:
        raise ValueError("xs carries no arrays to map over.")
    n = leaves[0].shape[0]

    # Caller-scoped jht tables enter as one more const: a sharded body cannot close over them.
    scoped = sht.scoped_tables()
    if scoped:
        n_c = len(consts)
        consts = (*consts, scoped)
        body_unscoped = body

        def body(v, *cs):
            with sht.legendre_tables(cs[n_c]):
                return body_unscoped(v, *cs[:n_c])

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

        # Checkpoint outside vmap, so one batch is one recompute unit. The consts are closed over,
        # so vmap does not map them.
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
        # Pad with copies of the last sim; the output is trimmed below.
        xs = jax.tree.map(
            lambda a: jnp.concatenate([a, jnp.repeat(a[-1:], n_pad - n, axis=0)]), xs
        )
    if n_dev == 1:
        out = local_map(xs, *consts)
    else:
        # check_vma=False: the check rejects kernels that build values from constants (jht's
        # recursion carries, ducc's pure_callback VJP outputs). It is safe to skip because the
        # body has no collectives.
        sharded = jax.shard_map(
            local_map,
            mesh=_sim_mesh(n_dev),
            in_specs=(jax.P("sims"), *((jax.P(),) * len(consts))),
            out_specs=jax.P("sims"),
            check_vma=False,
        )
        # JAX cannot evaluate checkpoint / custom_vjp calls eagerly inside a shard_map.
        out = jax.jit(sharded)(xs, *consts)
    return jax.tree.map(lambda a: a[:n], out)


def _mc_cutsky_cov_master(
    w_inv, ctx, cleaner, bf, bp, mask, lens_scale, fg_residual, *,
    remat: bool = True, sim_batch: int = 1, residual: str = "fg",
) -> CutskyMCTraced:
    """MASTER branch of :func:`mc_cutsky_cov_traced`.

    MASTER is unbiased, so the transfer is 1, the leakage is 0, and each sim needs one spectrum.
    The common-resolution beam goes into the coupling matrix. ``sim_batch > 1`` is safe here:
    the forward has no ``while_loop``.

    The estimator takes the cleaned B alm, not ``cleaned_qu()``. The cleaned Q/U also carries E,
    whose power is ~100x the lensing B; masking mixes it into B, and decoupling removes it in the
    mean but not in the variance. The cleaner's E solution is never read, so ``clean_e=False``
    works and saves a needlet transform per sim.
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

    mapped_skies, shared_fg_alm = _split_shared_fg(ctx.harmonic_skies)
    fg_consts = () if shared_fg_alm is None else (shared_fg_alm,)
    # The same mask that MASTER uses, including a mask= override.
    cov_kw = {"cov_weight": m} if ctx.cleaner_cov == "mask" else {}

    def _one(hsky, key, gain, w_inv, lens_scale, *shared_fg):
        if shared_fg:
            hsky = dataclasses.replace(hsky, fg_eb_alm=shared_fg[0])
        band_sky = beam_harmonic_sky(
            hsky, bf, bp, beam_fwhm_ref=ctx.beam_fwhm_arcmin, lens_scale=lens_scale
        )
        cmb_qu0 = band_sky.cmb_qu  # unit response
        if gain is not None:  # gains scale the sky, not the noise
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
            return full, full  # second slot unused
        # project() applies this sim's stored weights to the foreground-only maps.
        b_fg = result.project(band_sky.fg_qu)
        c_fg = master.bb_from_b_alm(b_fg)
        if residual == "fg":
            return full, c_fg
        # Subtract the two pieces the analysis models, the CMB and the noise. project() is linear
        # at fixed weights and cleaned_b_alm = project(total), so the cleaned noise is
        # cleaned_b_alm - b_cmb - b_fg.
        b_cmb = result.project(band_sky.cmb_qu)
        c_cmb = master.bb_from_b_alm(b_cmb)
        c_noise = master.bb_from_b_alm(result.cleaned_b_alm - b_cmb - b_fg)
        if gain is None:
            return full, jnp.stack([c_fg, full - c_cmb - c_noise])
        c_cmb0 = master.bb_from_b_alm(result.project(cmb_qu0))
        return full, jnp.stack([c_fg, full - c_cmb - c_noise, c_cmb - c_cmb0])

    # w_inv and lens_scale go through consts: lens_scale can carry a mesh sharding from the
    # delensing solve, and shard_map cannot close over that.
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
    """Differentiable MC bandpower covariance of a design, at fixed random numbers.

    Beams the context's skies, adds noise, cleans, estimates the bandpowers and takes their
    Hartlap-corrected sample covariance. Pass ``result.covariance`` to
    ``optimize.sigma_r_from_external_cov`` for a map-based σ(r). The gradient carries MC noise:
    check its scatter against ``n_sims`` before using it in a descent. For a GPU run, select the
    jht transform with ``sht.sht_backend("jht")``.

    Parameters
    ----------
    w_inv
        Per-band white-noise power ``(n_band,)`` [μK²·sr].
    ctx
        :func:`make_cutsky_mc_context`. Under ``jit``, pass it as an argument.
    cleaner
        The :class:`augr.cleaning.Cleaner`, normally the one ``ctx`` was built with. The
        masked-Wiener branch needs ``clean_e=True``.
    beam_fwhm, beam_p
        Per-band beams [arcmin] and shape exponents; ``None`` → the reference beams in ``ctx``.
        The cleaner's choice of channels per needlet band is held fixed in the gradient.
    mask
        MASTER only: replaces ``ctx.mask``, differentiable.
    cl_bb_res, cl_bb_res_ells
        Residual lensing ``C_ℓ^{BB}`` [μK²] of the design (e.g. ``optimize.DelensCoupling``), to
        which the sims' lensing B is rescaled. Needs ``split_lensing=True`` in the context. Give
        the ``SignalModel`` the same residual as ``delensed_bb``. ``None`` leaves full lensing,
        so the design gets no credit for delensing. On the Wiener branch ``ctx.true_bb_binned``
        must be the binned ``spectra.cl_bb(ell, r_in)`` of the context's spectra.
    fg_residual
        Also report the residual-foreground bandpowers, from the foreground-only maps through
        each sim's weights. On MASTER this is the foreground B. On the Wiener branch it includes
        the foreground's E→B leakage, which the debias does not remove, and is divided by ``F_b``.
    residual
        Read with ``fg_residual``. ``"unmodelled"`` (MASTER only) also reports
        ``unmodelled_bandpower = ⟨C_full − C(cmb) − C(noise)⟩``, which adds the chance
        correlations an ILC makes by fitting its weights to the data it cleans, about
        ``(n_band − 1) / n_modes`` per needlet band; ``chance_bandpower`` is that part alone. With
        band gains it reports ``response_bandpower`` as well.
    remat, sim_batch
        See :func:`_sim_map`. Keep ``sim_batch = 1`` with the Wiener CG solver.
    wiener_check
        Raise, also under ``jit`` and ``grad``, if a forward Wiener solve ends with a residual
        above ``ctx.tol``; ``False`` only records it. The backward pass's solves are never
        checked and can need more iterations, so keep ``ctx.max_iter`` well above
        ``wiener_max_n_iter``.

    The sim axis is split over all visible devices on MASTER, and over accelerators with the
    dense Wiener solver. ``AUGR_SIM_NO_SHARD=1`` turns this off.
    """
    w_inv = jnp.asarray(w_inv)
    bf = ctx.beam_fwhm_arcmin if beam_fwhm is None else beam_fwhm
    bp = ctx.beam_shape_p if beam_p is None else beam_p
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
    """One sim's cleaned Q/U legs for the masked-Wiener estimator.

    ``[data, CMB B, CMB E]``, then under ``fg_residual`` the total foreground and, if
    ``has_comp``, each component of ``comp`` ``(n_comp, n_band, 2, n_alm)``.
    """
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
        # Cleaned foreground E and B: the E part leaks into B, and the CMB leakage template does
        # not remove it.
        fg = band_sky.fg_qu
        legs.append(_cleaned_b_qu(result, fg) + _cleaned_e_qu(result, fg))
        if has_comp:
            for c in range(comp.shape[0]):
                fg_c = _beam_fg_eb(comp[c], bf, ctx.lmax, ctx.nside, beam_shape_p=bp)
                legs.append(_cleaned_b_qu(result, fg_c) + _cleaned_e_qu(result, fg_c))
    return legs


# Logical CPU devices share one thread pool, so sharding the dense solves over them gains
# nothing, and some BLAS builds (osx-arm64 OpenBLAS 0.3.32) return wrong results for large
# LAPACK calls issued concurrently. Set True only under OMP_NUM_THREADS=1.
_DENSE_SHARD_CPU = False

# Decades of the residual in the dense check's error, whose message must be static under jit.
# Index 0 is NaN / inf, then [1e-16, 1e-15), ..., >= 1e2.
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
    """Masked-Wiener branch of :func:`mc_cutsky_cov_traced` with the dense solver.

    Each sim solves all its legs at once against ``ctx.wiener_factor``. The factor enters the
    ``jax.jit`` as an argument: a closed-over array would be compiled in as a constant.
    ``wiener_check`` evaluates each residual with the matrix-free operator and raises above
    ``ctx.tol``; without it ``wiener_max_rel_residual`` is NaN. ``wiener_max_n_iter`` is 0.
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

    # The transfer's denominator is the B power the sims carry: under cl_bb_res, full lensing is
    # replaced by lens_scale² · C_lens.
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
        # Divided by F_b only: the leakage template is the CMB's.
        fg_residual_bandpower=fg_mean,
        wiener_max_rel_residual=jnp.max(rel_max),
        wiener_max_n_iter=jnp.max(n_iter_max),
        rec_transfer=rec_b,
        fg_residual_per_sim=fg_per_sim,
        fg_residual_components=comp_mean,
        fg_residual_components_per_sim=comp_per_sim,
    )
