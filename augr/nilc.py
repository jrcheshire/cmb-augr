"""nilc.py — differentiable empirical needlet ILC for B-mode component separation.

A blind, empirically-weighted needlet internal-linear-combination (NILC) cleaner
built entirely on the differentiable ``augr.sht`` primitives, so the cleaned-map
power spectra — and hence σ(r) and the FG-leakage bias Δr — are differentiable in
the per-band noise (and therefore the focal-plane allocation). "Empirical" means
the ILC weights come from the *data* covariance, not a foreground model: that is
required here, because the science question is exactly how well a blind cleaner
removes foregrounds the analytic model does not know about.

Pipeline (B-only, full-sky v1)
------------------------------
1. **Common resolution.** Per band, extract the B-mode alm (``map2alm`` spin-2,
   keep B) and bring every band to a common beam ``B_c`` (default the finest band's
   beam) by ``almxfl(B_alm, B_c/B_ν)`` in harmonic space. **This is the load-bearing
   step**: a coarse low-frequency beam (small aperture) is deconvolved up to the
   fine common resolution, inflating that band's *map-domain* white noise by
   ``(B_c/B_ν)²`` at small scales. The band then carries huge variance in the fine
   needlet bands and the ILC down-weights it to ~0, so it cannot clean small-scale
   synchrotron there — the mechanism that sets the minimum aperture ``D_min``.
2. **Needlet decomposition.** Cosine-needlet bandpass windows ``h_j(ℓ)`` (partition
   of unity, ``Σ_j h_j² = 1``) split each band's common-resolution B alm into
   needlet coefficient maps ``β_{j,b}`` (spin-0 synthesis of the windowed alm).
3. **Empirical covariance + ILC weights.** Per needlet band ``j`` build the
   cross-band covariance ``C_j`` (global full-sky average by default, or a
   Gaussian-localized per-pixel covariance if ``localization_fwhm`` is set) and the
   weights ``w_j = C_j⁻¹ a / (aᵀ C_j⁻¹ a)`` with ``a = 1`` (the CMB response is
   identical across bands in thermodynamic units once at common resolution). The
   constraint ``aᵀ w_j = 1`` is exact by construction, so the CMB is preserved.
4. **Recompose.** Clean each needlet band, ``s_j = Σ_b w_{j,b} β_{j,b}``, and sum
   back, ``cleaned_B_alm = Σ_j h_j · map2alm(s_j)`` — the cleaned B at resolution
   ``B_c``.

The same weights are applied to passive map sets (FG-only / noise-only / CMB-only)
via :meth:`NILCResult.project`, giving the residual-FG, post-NILC-noise, and
signal-transfer decompositions the forecast (Stage 4) consumes.

Conventions: B alm in healpy triangular packing; maps ``(n_band, 2, npix)`` Q/U
(HEALPix-internal); beams Gaussian via :func:`augr.instrument.beam_bl`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .instrument import beam_bl
from .sht import (
    almxfl,
    check_band_limit,
    get_sht_backend,
    map2alm,
    synthesis,
    synthesis_pol,
)

# ---------------------------------------------------------------------------
# per-band transform dispatch
# ---------------------------------------------------------------------------


def _map_transforms(fn, *xs):
    """Apply ``fn`` along the leading axis of ``xs``: vmapped on jht, looped on ducc.

    On jht the transforms batch natively, so ``vmap`` issues fewer, larger kernels.
    On ducc each transform is a ``pure_callback`` declared
    ``vmap_method="sequential"``, so ``vmap`` chains them into one strictly serial
    scan, whereas a Python loop leaves independent callbacks that XLA can run
    concurrently. Values and gradients are bit-identical either way.
    """
    if get_sht_backend() == "jht":
        return jax.vmap(fn)(*xs)
    outs = [fn(*(x[i] for x in xs)) for i in range(xs[0].shape[0])]
    return jax.tree.map(lambda *o: jnp.stack(o), *outs)


# ---------------------------------------------------------------------------
# cosine needlet bands
# ---------------------------------------------------------------------------


def cosine_needlet_bands(lmax: int, peaks) -> np.ndarray:
    """Cosine-needlet bandpass windows ``h_j(ℓ)``, shape ``(J, lmax+1)`` (numpy).

    ``peaks`` is an increasing sequence of ``J`` peak multipoles. Band 0 is flat
    (=1) below ``peaks[0]`` then cosine-tapers to ``peaks[1]``; the last band rises
    from ``peaks[-2]`` and is flat above ``peaks[-1]``; interior bands rise on
    ``[peaks[j-1], peaks[j]]`` and fall on ``[peaks[j], peaks[j+1]]``. Adjacent
    windows satisfy ``cos² + sin² = 1`` on their overlap, so ``Σ_j h_j(ℓ)² = 1``
    on ``[0, lmax]`` — a partition of unity in power, making the decompose/recompose
    round-trip exact.
    """
    peaks = sorted(int(p) for p in peaks)
    ell = np.arange(lmax + 1)
    n_bands = len(peaks)
    h = np.zeros((n_bands, lmax + 1))
    for j in range(n_bands):
        pj = peaks[j]
        left = peaks[j - 1] if j > 0 else None
        right = peaks[j + 1] if j < n_bands - 1 else None
        if left is None:  # flat below the first peak
            h[j, ell <= pj] = 1.0
        else:  # cosine rising edge [left, pj]
            mask = (ell >= left) & (ell <= pj)
            h[j, mask] = np.cos(np.pi / 2 * (pj - ell[mask]) / (pj - left))
        if right is None:  # flat above the last peak
            h[j, ell >= pj] = 1.0
        else:  # cosine falling edge [pj, right]
            mask = (ell >= pj) & (ell <= right)
            h[j, mask] = np.cos(np.pi / 2 * (ell[mask] - pj) / (right - pj))
    # NumPy (not jnp): the windows are static (lmax/peaks only, never the maps,
    # never differentiated). Keeping them concrete lets the cleaner body run under
    # jax.jit / lax.map -- `_needlet_channel_mask` does `np.asarray(needlet_bands)`,
    # which fails on a tracer. almxfl/synthesis promote the numpy constant to the
    # device, so the differentiable map path is unchanged. (lax.map + jit gate.)
    return np.asarray(h)


def default_needlet_peaks(lmax: int, n_bands: int = 6) -> list[int]:
    """Geometrically-spaced needlet peaks from ``ℓ≈8`` to ``lmax`` (``n_bands`` peaks)."""
    peaks = np.unique(np.round(np.geomspace(8, lmax, n_bands)).astype(int))
    peaks[-1] = lmax
    return peaks.tolist()


# ---------------------------------------------------------------------------
# common-resolution B-mode extraction
# ---------------------------------------------------------------------------


def common_resolution_b_alm(
    band_qu: jax.Array,
    beam_fwhm_arcmin,
    *,
    lmax: int,
    nside: int,
    n_iter: int = 3,
    common_fwhm_arcmin: float | None = None,
    beam_shape_p=None,
) -> tuple[jax.Array, jax.Array]:
    """Per-band Q/U → common-resolution B-mode alm, shape ``(n_band, Nlm)``.

    Each band's B alm is deconvolved from its own beam ``B_ν`` (generalized
    Gaussian, FWHM ``beam_fwhm_arcmin`` and shape exponent ``beam_shape_p`` — see
    :func:`augr.instrument.beam_bl`) and reconvolved to a **Gaussian** common beam
    ``B_c`` at ``common_fwhm_arcmin`` (default: the finest band's FWHM). The common
    beam is the internal reference everything is brought to; it cancels in the final
    debiased spectrum (the transfer function absorbs ``B_c``), so keeping it Gaussian
    decouples it from the per-band shape knobs. Returns the stacked B alms and the
    common FWHM used. Beams are kept ``jnp`` (not ``float``)-ed so the FWHM / shape
    are differentiable design knobs; concrete inputs are byte-identical to before.
    """
    beams = jnp.asarray(beam_fwhm_arcmin, dtype=float)
    n_band = beams.shape[0]
    ps = jnp.ones(n_band) if beam_shape_p is None else jnp.asarray(beam_shape_p, dtype=float)
    if common_fwhm_arcmin is None:
        common_fwhm_arcmin = jnp.min(beams)
    ells = jnp.arange(lmax + 1, dtype=float)
    bl_common = beam_bl(ells, common_fwhm_arcmin)
    def _one(qu_b, fwhm_b, p_b):
        eb = map2alm(qu_b, 2, lmax, nside, n_iter)  # (2, Nlm) = (E, B)
        ratio = bl_common / jnp.maximum(beam_bl(ells, fwhm_b, p_b), 1e-30)
        return almxfl(eb[1], ratio, lmax)

    return _map_transforms(_one, band_qu, beams, ps), common_fwhm_arcmin


def common_resolution_eb(
    band_qu: jax.Array,
    beam_fwhm_arcmin,
    *,
    lmax: int,
    nside: int,
    n_iter: int = 3,
    common_fwhm_arcmin: float | None = None,
    beam_shape_p=None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-band Q/U → common-resolution E *and* B alm, each shape ``(n_band, Nlm)``.

    The spin-2 companion to :func:`common_resolution_b_alm`: one ``map2alm(spin=2)``
    per band yields both E and B, each deconvolved from its band beam (FWHM +
    ``beam_shape_p``) and reconvolved to the Gaussian common beam
    ``common_fwhm_arcmin`` (default: the finest band's FWHM). Returns ``(e_alm,
    b_alm, common_fwhm)``. Used by the spin-2 Q/U cleaner (``clean_e=True``) so the
    cut-sky masked-Wiener estimator has a cleaned Q/U map to act on; the B-only path
    keeps using :func:`common_resolution_b_alm` unchanged (byte-identical, and without
    paying for the unused E leg).
    """
    beams = jnp.asarray(beam_fwhm_arcmin, dtype=float)
    n_band = beams.shape[0]
    ps = jnp.ones(n_band) if beam_shape_p is None else jnp.asarray(beam_shape_p, dtype=float)
    if common_fwhm_arcmin is None:
        common_fwhm_arcmin = jnp.min(beams)
    ells = jnp.arange(lmax + 1, dtype=float)
    bl_common = beam_bl(ells, common_fwhm_arcmin)
    def _one(qu_b, fwhm_b, p_b):
        eb = map2alm(qu_b, 2, lmax, nside, n_iter)  # (2, Nlm) = (E, B)
        ratio = bl_common / jnp.maximum(beam_bl(ells, fwhm_b, p_b), 1e-30)
        return almxfl(eb[0], ratio, lmax), almxfl(eb[1], ratio, lmax)

    e_alm, b_alm = _map_transforms(_one, band_qu, beams, ps)
    return e_alm, b_alm, common_fwhm_arcmin


# ---------------------------------------------------------------------------
# needlet decomposition / recomposition
# ---------------------------------------------------------------------------


def needlet_beta(
    b_alm: jax.Array,
    needlet_bands: jax.Array,
    *,
    lmax: int,
    nside: int,
    batch: int | None = None,
) -> jax.Array:
    """Common-resolution B alms → needlet coefficient maps, shape ``(J, n_band, npix)``.

    On jht the ``J * n_band`` transforms are ``vmap``ed: this is the dominant kernel
    count in the cleaner -- 126 transforms per sim at J=6, n_band=21 -- and the
    GPU design gradient is launch-bound, not arithmetic-bound (fp64 arithmetic is
    0.0002-0.011% of runtime), so issuing fewer, larger kernels is the win. On ducc
    they stay a loop, which lets XLA run the callbacks concurrently; see
    :func:`_map_transforms`. Values are bit-identical between the two forms.

    ``batch`` chunks the transforms through ``lax.map`` instead of issuing all
    ``J * n_band`` at once. It buys a flat **1.36x** on the cleaner's working set
    and **nothing further with width**: measured at nside=64, n_band=21, the
    transient is 384 MB unchunked and 282 / 282 / 288 / 284 MB at widths 42 / 21 /
    8 / 4. Chunking at all is the whole saving; how finely is irrelevant. So set it
    if you want that 1.36x, and leave the width at something coarse.

    What it does NOT do is make high resolution affordable, contrary to what a
    per-transform-buffer picture would suggest. The transient scales as ``npix``
    regardless of chunking -- 96.6 MB at nside=32 and 384.1 MB at nside=64, an
    exact 4x -- and sub-linearly in ``n_band`` (84.8 -> 384.1 MB from 3 to 21
    bands). XLA is evidently already sharing buffers across the batch. Extrapolated
    on that npix scaling, nside=2048 needs ~390 GB whether chunked or not, so the
    lever there is precision or resolution, not batch width.

    (PR #67's batched-SHT curve, where B=32 OOMs at nside=2048, measured standalone
    ``jht.synthesis`` calls on independent full maps -- a different allocation
    pattern from vmapped transforms inside one fused graph. It does not transfer.)
    """
    # vmap the window rather than indexing a (J, lmax+1) table directly: almxfl is
    # `alm * fl[ell]`, so a 2-D fl would be gathered along its FIRST axis.
    windowed = jax.vmap(lambda hj: almxfl(b_alm, hj, lmax))(needlet_bands)
    n_j, n_band, n_lm = windowed.shape
    flat = windowed.reshape(n_j * n_band, n_lm)

    def _one(a):
        return synthesis(a[None, :], 0, lmax, nside)[0]

    maps = _map_transforms(_one, flat) if batch is None else jax.lax.map(_one, flat, batch_size=batch)
    return maps.reshape(n_j, n_band, -1)


def combine_needlets(
    weights: jax.Array,
    beta: jax.Array,
    needlet_bands: jax.Array,
    *,
    lmax: int,
    nside: int,
    n_iter: int = 3,
) -> jax.Array:
    """Weight + recompose needlet maps into a single cleaned B alm, shape ``(Nlm,)``.

    ``s_j = Σ_b w_{j,b} β_{j,b}``; ``cleaned = Σ_j h_j · map2alm(s_j)``. ``weights``
    is ``(J, n_band)`` (global, pixel-constant) or ``(J, n_band, npix)``
    (localized); the ``einsum`` fuses the multiply+reduce so the
    ``(J, n_band, npix)`` product is never materialised — the memory saving for
    the global default at high nside.
    """
    if weights.ndim == 2:
        s = jnp.einsum("jb,jbp->jp", weights, beta)  # global: pixel-constant weights
    else:
        s = jnp.einsum("jbp,jbp->jp", weights, beta)  # localized: per-pixel weights
    acc = _map_transforms(
        lambda s_j, hj: almxfl(map2alm(s_j[None, :], 0, lmax, nside, n_iter)[0], hj, lmax),
        s,
        needlet_bands,
    )
    return jnp.sum(acc, axis=0)


# ---------------------------------------------------------------------------
# empirical ILC weights
# ---------------------------------------------------------------------------


def _whiten(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Prewhiten a channel covariance: ``C = D C̃ D`` with ``D = diag(sqrt(diag C))``.

    Returns ``(C̃, d)`` with ``C̃`` of unit diagonal and ``d = diag(D)``, ``(..., n)``.
    A zero diagonal (a channel with no data) maps to ``d = 1`` so the row stays
    finite; such channels are always inactive and decouple in the masked solve.
    In CMB thermodynamic units a wide band set has a diagonal spanning ~10 decades,
    so solving in the whitened basis (condition number set by the correlation
    structure, not the unit dynamic range) is the same treatment the Fisher path got
    in PRs #5/#6. The ILC weights are analytically invariant under the rescaling:
    ``C⁻¹ a = D⁻¹ C̃⁻¹ (D⁻¹ a)``.
    """
    diag = jnp.diagonal(cov, axis1=-2, axis2=-1)
    d = jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
    return cov / (d[..., :, None] * d[..., None, :]), d


def _ilc_weights_from_cov(cov: jax.Array) -> jax.Array:
    """ILC weights ``w = C⁻¹ a / (aᵀ C⁻¹ a)`` with ``a = 1``.

    ``cov`` is ``(..., n_band, n_band)``; returns ``(..., n_band)``. The
    constraint ``Σ_b w_b = 1`` holds exactly. The solve is prewhitened
    (:func:`_whiten`); ``cov`` is used as given, so apply :func:`_ridge` first if a
    ridge is wanted.
    """
    n_band = cov.shape[-1]
    a = jnp.ones((*cov.shape[:-2], n_band))
    ct, d = _whiten(cov)
    # Explicit rhs column so the batched (npix, n_band, n_band) solve is unambiguous.
    cinv_a = jnp.linalg.solve(ct, (a / d)[..., None])[..., 0] / d
    return cinv_a / jnp.sum(a * cinv_a, axis=-1, keepdims=True)


def _ridge(cov: jax.Array, ridge: float) -> jax.Array:
    """Add a per-channel relative ridge ``ridge · diag(diag C)`` for invertibility.

    ``ridge`` is a fraction of *each channel's own* variance, so the regularization
    is independent of the dynamic range across channels. cmb-augr #50: the earlier
    form ``ridge · tr(C)/n · I`` scaled by the *arithmetic mean* of the diagonal,
    which in CMB units at a 10-1000 GHz band set is set entirely by the submm
    channels and swamped the CMB-carrying ones (4.3× on the total residual, 7.6× on
    the foreground residual for NILC; 7.7× for cMILC), so that *adding* channels made
    the cleaning worse.
    """
    n_band = cov.shape[-1]
    diag = jnp.diagonal(cov, axis1=-2, axis2=-1)  # (..., n_band)
    eye = jnp.broadcast_to(jnp.eye(n_band), cov.shape)
    return cov + ridge * diag[..., :, None] * eye


def _ilc_weights_masked(cov: jax.Array, m: jax.Array, ridge: float) -> jax.Array:
    """ILC weights over the *active* channels of a band, ``(..., n_band)``.

    ``m`` is a ``(..., n_band)`` float 0/1 active mask. Reproduces the active-only
    solve ``w_A = (C_AA + ridge·diag(C_AA))⁻¹ 1 / norm`` with inactive ``w = 0`` — but
    over the full, fixed-shape ``n_band`` covariance so the cleaner stays
    ``jax.jit``-able and differentiable in the beams (the gather form
    ``np.nonzero(active)`` needs a *concrete* mask). Ridge the active diagonal
    (:func:`_ridge` restricted to ``m``), prewhiten (:func:`_whiten`, unit diagonal),
    then build the block-decoupled matrix ``C̃' = (m⊗m)·C̃ + diag(1-m)`` — zero every
    inactive cross-term and put a unit entry on the inactive diagonal — and solve
    ``C̃' x = D⁻¹ m``, ``w = D⁻¹ x``. The active block is then identical to the
    active-only system, the inactive rows decouple to ``w = 0``, and the normalization
    ``mᵀw`` is the active-only normalization. So the weights match the gather form to
    fp64, and are byte-identical when the mask is all-active (then the matrix is
    exactly the whitened ``_ridge(C)`` and ``m = 1``).
    """
    n_band = cov.shape[-1]
    eye = jnp.broadcast_to(jnp.eye(n_band), cov.shape)
    diag_c = jnp.diagonal(cov, axis1=-2, axis2=-1)  # (..., n_band)
    cov_r = cov + (ridge * m * diag_c)[..., :, None] * eye  # ridge the active diagonal only
    ct, d = _whiten(cov_r)
    m_outer = m[..., :, None] * m[..., None, :]  # (..., n_band, n_band)
    inactive_diag = (1.0 - m)[..., :, None] * eye  # unit entry on the inactive diagonal
    cov_masked = m_outer * ct + inactive_diag
    cinv_m = jnp.linalg.solve(cov_masked, (m / d)[..., None])[..., 0] / d  # (..., n_band)
    return cinv_m / jnp.sum(m * cinv_m, axis=-1, keepdims=True)


def _gaussian_smooth_map(
    x: jax.Array, fwhm_arcmin: float, *, lmax: int, nside: int, n_iter: int
) -> jax.Array:
    """Spatial Gaussian smoothing of a real map ``x (npix,)`` to FWHM ``fwhm_arcmin``.

    ``map2alm`` (spin-0) → multiply by the Gaussian ``b_ℓ`` → ``synthesis``. Shared by
    the localized-covariance paths of :func:`_localized_weights` (NILC) and the
    constrained-moment NILC (:mod:`augr.cmilc`) / localized GNILC, so there is one
    validated implementation of the per-pixel covariance localization.
    """
    ells = jnp.arange(lmax + 1, dtype=float)
    gauss = beam_bl(ells, fwhm_arcmin)
    alm = map2alm(x[None, :], 0, lmax, nside, n_iter)
    return synthesis(almxfl(alm, gauss, lmax), 0, lmax, nside)[0]


def _needlet_channel_mask(
    needlet_bands: np.ndarray,
    beam_fwhm_arcmin,
    common_fwhm_arcmin,
    lmax: int,
    threshold: float,
    *,
    beam_shape_p=None,
) -> jax.Array:
    """Which channels participate in each needlet band, ``(J, n_band)`` float 0/1.

    A channel joins needlet band ``j`` only where its beam retains enough support
    relative to the common-resolution beam over the band — specifically
    ``B_ν(ℓ_hi) / B_c(ℓ_hi) >= threshold`` at the band's upper support edge
    ``ℓ_hi``. This caps the common-resolution deconvolution amplification
    ``B_c/B_ν`` at ``1/threshold`` for any included channel, so a coarse low-ν
    beam is *excluded* from fine needlet bands instead of being deconvolved to
    astronomical noise there (the small-aperture / high-ℓ blow-up). The finest
    channel is the common beam, so its ratio is ~1 and it is active in every band;
    every band therefore retains at least one channel.

    The upper support edge ``ℓ_hi`` comes from the **static** needlet windows, so it
    is a plain integer per band. The membership test, however, is a function of the
    (possibly traced) beams, so the mask is built in ``jnp`` and wrapped in
    :func:`jax.lax.stop_gradient`: the **forward value is exact at any beam**, while
    the discrete enter/leave-a-band jump is frozen in the backward pass — the same
    treatment GNILC gives its subspace dimension ``m`` (:mod:`augr.gnilc`). Returning
    ``jnp`` (not numpy bool) is also what makes the cleaner body ``jax.jit``-able.
    """
    nb = np.asarray(needlet_bands)
    n_j = nb.shape[0]
    # Upper support edge per band — set by the static windows, not the beams.
    ell_hi = np.array(
        [int(np.nonzero(nb[j] > 1e-3)[0][-1]) if np.any(nb[j] > 1e-3) else 0 for j in range(n_j)],
        dtype=float,
    )  # (n_j,)
    ell_hi_j = jnp.asarray(ell_hi)
    beams = jnp.asarray(beam_fwhm_arcmin, dtype=float)
    n_band = beams.shape[0]
    ps = jnp.ones(n_band) if beam_shape_p is None else jnp.asarray(beam_shape_p, dtype=float)
    bl_common = jnp.maximum(beam_bl(ell_hi_j, common_fwhm_arcmin), 1e-30)  # (n_j,) Gaussian
    bl_band = jnp.stack(
        [beam_bl(ell_hi_j, beams[b], ps[b]) for b in range(n_band)], axis=1
    )  # (n_j, n_band)
    ratio = bl_band / bl_common[:, None]
    mask = jnp.where(ratio >= threshold, 1.0, 0.0)
    return jax.lax.stop_gradient(mask)


def _global_weights(
    beta: jax.Array, ridge: float, active: jax.Array, cov_weight: jax.Array | None = None
) -> jax.Array:
    """Spatially-constant weights per needlet band, shape ``(J, n_band)``.

    The empirical covariance is the full cross-band ``C_j = β_jβ_jᵀ / npix``, or with
    a per-pixel ``cov_weight`` ``w`` the weighted ``C_j = (β_j w)β_jᵀ / Σw`` (a binary
    analysis mask fits the weights on the sky the analysis keeps). The per-band float
    mask ``active[j]`` selects which channels enter the ILC via the fixed-shape masked
    solve :func:`_ilc_weights_masked` (excluded channels get weight exactly 0, so their
    deconvolution-inflated maps never enter the cleaned product). The weights are
    pixel-independent, returned as ``(J, n_band)`` and broadcast at apply time
    (``combine_needlets``) — *not* materialised to ``(J, n_band, npix)``, which would
    be a redundant ~13 GB at nside=1024.
    """
    n_j, _n_band, npix = beta.shape
    ws = []
    for j in range(n_j):
        if cov_weight is None:
            cov = (beta[j] @ beta[j].T) / npix  # (n_band, n_band)
        else:
            cov = ((beta[j] * cov_weight) @ beta[j].T) / jnp.sum(cov_weight)
        ws.append(_ilc_weights_masked(cov, active[j], ridge))  # (n_band,)
    return jnp.stack(ws, axis=0)  # (J, n_band)


#: Predicted fractional CMB loss above which a fixed localization patch warns.
_MAX_ILC_BIAS = 0.1
_MAX_PATCH_ARCMIN = 3600.0


def _legendre(x: np.ndarray, lmax: int):
    """Yield ``P_ℓ(x)`` for ``ℓ = 0..lmax``."""
    p0, p1 = np.ones_like(x), x
    yield p0
    for ell in range(1, lmax + 1):
        yield p1
        p0, p1 = p1, ((2 * ell + 1) * x * p1 - ell * p0) / (ell + 1)


def _squared_correlation_coefficients(needlet_bands) -> np.ndarray:
    """Legendre coefficients ``a_ℓ`` of ``ρ_j²``, ``ρ_j`` the needlet coefficients' angular
    correlation function; shape ``(J, lmax+1)``."""
    b2 = np.asarray(needlet_bands, dtype=float) ** 2
    lmax = b2.shape[1] - 1
    g = 2.0 * np.arange(lmax + 1) + 1.0
    x, wx = np.polynomial.legendre.leggauss(2 * lmax + 2)  # exact: degree <= 3 lmax
    rho = sum(np.outer(g[n] * b2[:, n], p) for n, p in enumerate(_legendre(x, lmax)))
    rho2 = (rho / (b2 @ g)[:, None]) ** 2 * wx
    return np.stack([0.5 * g[n] * (rho2 @ p) for n, p in enumerate(_legendre(x, lmax))], axis=1)


def patch_modes(needlet_bands, fwhm_arcmin: float | None) -> np.ndarray:
    """Independent modes per needlet band that set the weights at a pixel, shape ``(J,)``.

    ``1 / (g ⋆ ρ²)(0)``: ``g`` the normalized Gaussian patch, ``ρ`` the angular correlation
    of the needlet coefficients. For a patch much wider than the needlet this tends to
    ``σ²/2`` of the modes of the whole sky (``fwhm_arcmin=None``), half its effective area,
    because the pixel being cleaned sits where the patch weight peaks.
    """
    return 1.0 / _inverse_modes(_squared_correlation_coefficients(needlet_bands), fwhm_arcmin)


def _inverse_modes(a: np.ndarray, fwhm_arcmin) -> np.ndarray:
    if fwhm_arcmin is None:
        return a[:, 0]
    ell = np.arange(a.shape[1], dtype=float)
    return a @ np.asarray(beam_bl(jnp.asarray(ell), fwhm_arcmin))


def band_localization(
    needlet_bands, fwhm_arcmin: float | None, min_modes: float | None, n_band: int
) -> tuple[float | None, ...] | None:
    """Localization FWHM [arcmin] per needlet band; ``None`` entries mean global weights.

    An ILC over ``n_band`` channels fitted to ``N`` modes (:func:`patch_modes`) removes a
    fraction ``(n_band − 1) / N`` of the CMB by chance correlation (the ILC bias), so
    large-scale bands need large patches.

    ``min_modes`` enlarges each band's patch from ``fwhm_arcmin`` until it holds that many;
    a band that would need more than 60 deg is not localized. With ``min_modes=None`` every
    band uses ``fwhm_arcmin``, and a warning names the bands predicted to lose more than 10%.
    Returns ``None`` when ``fwhm_arcmin`` is ``None`` (global weights everywhere).

    Localized weights minimize the local variance: in clean regions they trade lower noise
    for more foreground residual than global weights, which the Galactic plane dominates.
    Compare the total error, not the foreground residual alone.
    """
    if fwhm_arcmin is None:
        if min_modes is not None:
            raise ValueError("localization_min_modes needs localization_fwhm_arcmin.")
        return None
    fwhm = float(fwhm_arcmin)
    # Evaluated now: the patches are static settings, also inside a jitted cleaner.
    with jax.ensure_compile_time_eval():
        a = _squared_correlation_coefficients(needlet_bands)
        if min_modes is None:
            bias = (n_band - 1) * _inverse_modes(a, fwhm)
            if (bad := np.nonzero(bias > _MAX_ILC_BIAS)[0]).size:
                warnings.warn(
                    f"localization_fwhm_arcmin={fwhm:g} leaves too few modes per patch in "
                    f"needlet bands {bad.tolist()}: predicted CMB loss (n_band - 1) / modes up "
                    f"to {bias.max():.2g}. Set localization_min_modes "
                    f"(e.g. {10 * (n_band - 1)}).",
                    stacklevel=3,
                )
            return (fwhm,) * len(a)
        if not min_modes > 0:
            raise ValueError(f"localization_min_modes must be positive, got {min_modes!r}")
        out = []
        for a_j in a[:, None]:
            lo, hi = fwhm, _MAX_PATCH_ARCMIN
            if 1.0 / _inverse_modes(a_j, lo)[0] >= min_modes:
                out.append(lo)
            elif lo >= hi or 1.0 / _inverse_modes(a_j, hi)[0] < min_modes:
                out.append(None)
            else:
                for _ in range(40):  # bisection: the count grows with the patch
                    mid = 0.5 * (lo + hi)
                    lo, hi = (
                        (lo, mid) if 1.0 / _inverse_modes(a_j, mid)[0] >= min_modes else (mid, hi)
                    )
                out.append(hi)
        return tuple(out)


def _per_band(fwhm_arcmin, n_j: int) -> tuple:
    """A scalar localization FWHM repeated per band; a per-band sequence unchanged."""
    return (fwhm_arcmin,) * n_j if np.ndim(fwhm_arcmin) == 0 else tuple(fwhm_arcmin)


def _localized_weights(
    beta: jax.Array,
    localization_fwhm_arcmin,
    *,
    lmax: int,
    nside: int,
    n_iter: int,
    ridge: float,
    active: jax.Array,
) -> jax.Array:
    """Per-pixel weights from a Gaussian-localized empirical covariance.

    ``C_j(p)_{bb'} = smooth(β_{j,b}·β_{j,b'})`` with a Gaussian of FWHM
    ``localization_fwhm_arcmin``: one value, or one per needlet band with ``None`` for
    global weights (:func:`band_localization`). As in
    :func:`_global_weights`, the per-pixel solve runs over the active channels of
    each needlet band via the masked covariance (excluded channels get weight 0).
    The full cross-band covariance is formed (all ``n_band²`` smoothed products) so
    the path is fixed-shape / differentiable in the beams; when masking actually
    excludes channels this does a little more smoothing work than the old gather,
    but the localized path is opt-in and the global default is unaffected.
    """
    n_j, n_band, npix = beta.shape
    fwhms = _per_band(localization_fwhm_arcmin, n_j)

    ws = []
    for j in range(n_j):
        if fwhms[j] is None:
            w = _global_weights(beta[j : j + 1], ridge, active[j : j + 1])[0]
            ws.append(jnp.broadcast_to(w[:, None], (n_band, npix)))
            continue

        def smooth(x, fwhm=fwhms[j]):  # spatial Gaussian smoothing of a real map (npix,)
            return _gaussian_smooth_map(x, fwhm, lmax=lmax, nside=nside, n_iter=n_iter)

        bj = beta[j]  # (n_band, npix) — all channels
        rows = [
            jnp.stack([smooth(bj[i] * bj[k]) for k in range(n_band)], axis=0) for i in range(n_band)
        ]
        cov = jnp.stack(rows, axis=0)  # (n_band, n_band, npix)
        cov = jnp.moveaxis(cov, 2, 0)  # (npix, n_band, n_band)
        m = jnp.broadcast_to(active[j], (cov.shape[0], n_band))  # (npix, n_band)
        w = _ilc_weights_masked(cov, m, ridge)  # (npix, n_band)
        ws.append(w.T)  # (n_band, npix)
    return jnp.stack(ws, axis=0)


# ---------------------------------------------------------------------------
# top-level driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NILCResult:
    """Output of :func:`nilc_clean`, with everything needed to project passives.

    Attributes
    ----------
    cleaned_b_alm
        Cleaned B-mode alm at the common resolution, shape ``(Nlm,)``.
    weights
        ILC weights: ``(J, n_band)`` for the global (pixel-constant) case, or
        ``(J, n_band, npix)`` for localized weights. ``combine_needlets`` /
        :meth:`project` broadcast the global form at apply time.
    needlet_bands
        Cosine-needlet windows used, shape ``(J, lmax+1)``.
    beam_fwhm_arcmin, common_fwhm_arcmin
        Per-band input beams and the common resolution they were brought to.
    lmax, nside, n_iter
        Transform configuration (so passives are projected identically).
    cleaned_e_alm, weights_e
        The spin-2 (Q/U cleaner) extension, populated only when the cleaner is run
        with ``clean_e=True`` (both ``None`` otherwise — the default B-only result is
        unchanged). ``cleaned_e_alm`` is the cleaned E-mode alm at the common
        resolution from an independent E-mode ILC solve (its own empirical
        covariance / constrained system), and ``weights_e`` are the E-mode needlet
        weights (so passive E maps project identically via :meth:`project_e`). With
        both legs present, :meth:`cleaned_qu` builds the cut-sky cleaned Q/U map.
    """

    cleaned_b_alm: jax.Array
    weights: jax.Array
    needlet_bands: jax.Array
    beam_fwhm_arcmin: tuple[float, ...]
    common_fwhm_arcmin: float
    lmax: int
    nside: int
    n_iter: int
    cleaned_e_alm: jax.Array | None = None
    weights_e: jax.Array | None = None
    beam_shape_p: jax.Array | None = None
    needlet_batch: int | None = None

    def project(self, passive_band_qu: jax.Array) -> jax.Array:
        """Apply the stored weights to another map set → its cleaned B alm.

        Use for FG-only / noise-only / CMB-only maps to get the residual-FG,
        post-NILC-noise, and signal-transfer pieces (same instrument beams).
        """
        b_alm, _ = common_resolution_b_alm(
            passive_band_qu,
            self.beam_fwhm_arcmin,
            lmax=self.lmax,
            nside=self.nside,
            n_iter=self.n_iter,
            common_fwhm_arcmin=self.common_fwhm_arcmin,
            beam_shape_p=self.beam_shape_p,
        )
        beta = needlet_beta(
            b_alm, self.needlet_bands, lmax=self.lmax, nside=self.nside, batch=self.needlet_batch
        )
        return combine_needlets(
            self.weights,
            beta,
            self.needlet_bands,
            lmax=self.lmax,
            nside=self.nside,
            n_iter=self.n_iter,
        )

    def project_e(self, passive_band_qu: jax.Array) -> jax.Array:
        """Apply the stored E-mode weights to another map set → its cleaned E alm.

        The E-mode companion to :meth:`project`; requires the cleaner to have been run
        with ``clean_e=True`` (``weights_e`` is otherwise ``None``). Used to project
        passive (noise-only / FG-only / CMB-only) E content through the same E ILC.
        """
        if self.weights_e is None:
            raise ValueError(
                "this NILCResult has no E-mode weights (cleaner run without "
                "clean_e=True); cannot project E."
            )
        e_alm, _b_alm, _fwhm = common_resolution_eb(
            passive_band_qu,
            self.beam_fwhm_arcmin,
            lmax=self.lmax,
            nside=self.nside,
            n_iter=self.n_iter,
            common_fwhm_arcmin=self.common_fwhm_arcmin,
            beam_shape_p=self.beam_shape_p,
        )
        beta = needlet_beta(
            e_alm, self.needlet_bands, lmax=self.lmax, nside=self.nside, batch=self.needlet_batch
        )
        return combine_needlets(
            self.weights_e,
            beta,
            self.needlet_bands,
            lmax=self.lmax,
            nside=self.nside,
            n_iter=self.n_iter,
        )

    def cleaned_qu(self) -> jax.Array:
        """Cleaned Q/U map ``(2, npix)`` at the common resolution from cleaned E and B.

        Requires ``clean_e=True`` at clean time. This is the spin-2 cleaned map the
        cut-sky masked-Wiener estimator (:mod:`augr.masking`) consumes. Both E and B
        sit at the common resolution ``B_c``, so the estimator's signal priors must be
        beamed by ``B_c`` (the transfer then absorbs ``B_c²`` on debias).
        """
        if self.cleaned_e_alm is None:
            raise ValueError(
                "this NILCResult has no cleaned E alm (cleaner run without "
                "clean_e=True); cannot build a Q/U map."
            )
        _t, q, u = synthesis_pol(
            jnp.zeros_like(self.cleaned_e_alm),
            self.cleaned_e_alm,
            self.cleaned_b_alm,
            lmax=self.lmax,
            nside=self.nside,
        )
        return jnp.stack([q, u], axis=0)


def nilc_clean(
    band_qu: jax.Array,
    beam_fwhm_arcmin,
    beam_shape_p=None,
    *,
    lmax: int,
    nside: int,
    needlet_peaks=None,
    localization_fwhm_arcmin: float | None = None,
    localization_min_modes: float | None = None,
    common_fwhm_arcmin: float | None = None,
    n_iter: int = 3,
    ridge: float = 1e-10,
    beam_band_limit: float = 0.1,
    clean_e: bool = False,
    needlet_batch: int | None = None,
    cov_weight: jax.Array | None = None,
) -> NILCResult:
    """Run the differentiable empirical needlet ILC on per-band Q/U maps.

    Parameters
    ----------
    band_qu
        Per-band Q/U maps, shape ``(n_band, 2, npix)`` [μK_CMB].
    beam_fwhm_arcmin
        Per-band beam FWHM [arcmin], length ``n_band``.
    lmax, nside
        Transform band limit and HEALPix resolution.
    needlet_peaks
        Peak multipoles for the cosine needlets (default
        :func:`default_needlet_peaks`).
    localization_fwhm_arcmin
        ``None`` → spatially-constant (global) weights per needlet band (default);
        a finite FWHM → spatially-varying weights from a Gaussian-localized
        empirical covariance.
    localization_min_modes
        Smallest number of independent needlet modes a localization patch may hold
        (:func:`band_localization`): each band's patch is enlarged until it does, and a band
        needing more than 60 deg gets global weights. ``None`` (default) uses
        ``localization_fwhm_arcmin`` in every band, with a warning where that is too small.
    common_fwhm_arcmin
        Common resolution to bring all bands to (default: finest band's beam).
    n_iter
        ``map2alm`` Jacobi iterations.
    ridge
        Diagonal regularization on the covariance before inversion, as a fraction of
        *each channel's own* variance (``C + ridge · diag(diag C)``); the solve is
        prewhitened so the result is independent of the dynamic range across
        channels (cmb-augr #50). The default is on the plateau even at a 10-1000 GHz
        band set; it exists for invertibility when a needlet band's empirical
        covariance is rank-deficient.
    beam_band_limit
        A channel joins a needlet band only where ``B_ν/B_c >= beam_band_limit``
        at the band's upper edge, capping the deconvolution amplification at
        ``1/beam_band_limit`` (default 0.1 → ≤10×). Excludes coarse low-ν channels
        from fine needlet bands instead of deconvolving them to astronomical noise
        — the fix for the small-aperture / high-ℓ covariance blow-up. At low lmax
        every channel resolves every band, so the mask is all-True and this is a
        no-op.
    clean_e
        ``False`` (default) → the B-only cleaner, byte-identical to before
        (``cleaned_e_alm`` / ``weights_e`` left ``None``). ``True`` → additionally run
        an *independent* E-mode ILC (its own empirical covariance, same needlet bands
        and active-channel mask) so :meth:`NILCResult.cleaned_qu` can build the cut-sky
        cleaned Q/U map for the masked-Wiener spectrum stage. Roughly doubles the clean
        cost (a second needlet decomposition + weight solve + recompose).
    cov_weight
        Optional per-pixel weight ``(npix,)`` on the empirical covariance the global
        weights are fitted to (``None`` → every pixel equally, the default). Pass the
        analysis mask to fit the weights on the sky the analysis keeps rather than on
        the full sky, Galactic plane included; the weights still apply everywhere.
        Global weights only: with ``localization_fwhm_arcmin`` set it raises
        ``NotImplementedError``.

    Returns
    -------
    :class:`NILCResult`.
    """
    if cov_weight is not None and localization_fwhm_arcmin is not None:
        raise NotImplementedError(
            "cov_weight is implemented for global weights only; localized weights would "
            "need smooth(w * beta beta^T) / smooth(w), which is not validated."
        )
    check_band_limit(lmax, nside)
    beams = jnp.asarray(beam_fwhm_arcmin, dtype=float)
    n_band = beams.shape[0]
    ps = jnp.ones(n_band) if beam_shape_p is None else jnp.asarray(beam_shape_p, dtype=float)
    if needlet_peaks is None:
        needlet_peaks = default_needlet_peaks(lmax)
    needlet_bands = cosine_needlet_bands(lmax, needlet_peaks)

    if clean_e:
        e_alm, b_alm, common_fwhm = common_resolution_eb(
            band_qu,
            beams,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            common_fwhm_arcmin=common_fwhm_arcmin,
            beam_shape_p=ps,
        )
    else:
        e_alm = None
        b_alm, common_fwhm = common_resolution_b_alm(
            band_qu,
            beams,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            common_fwhm_arcmin=common_fwhm_arcmin,
            beam_shape_p=ps,
        )

    active = _needlet_channel_mask(
        needlet_bands, beams, common_fwhm, lmax, beam_band_limit, beam_shape_p=ps
    )

    patches = band_localization(
        needlet_bands, localization_fwhm_arcmin, localization_min_modes, n_band
    )

    def _weights(beta_field):
        if patches is None:
            return _global_weights(beta_field, ridge, active, cov_weight)
        return _localized_weights(
            beta_field,
            patches,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            ridge=ridge,
            active=active,
        )

    beta = needlet_beta(b_alm, needlet_bands, lmax=lmax, nside=nside, batch=needlet_batch)
    weights = _weights(beta)
    cleaned = combine_needlets(weights, beta, needlet_bands, lmax=lmax, nside=nside, n_iter=n_iter)

    cleaned_e = None
    weights_e = None
    if clean_e:
        beta_e = needlet_beta(
            e_alm, needlet_bands, lmax=lmax, nside=nside, batch=needlet_batch
        )
        weights_e = _weights(beta_e)
        cleaned_e = combine_needlets(
            weights_e, beta_e, needlet_bands, lmax=lmax, nside=nside, n_iter=n_iter
        )

    return NILCResult(
        cleaned_b_alm=cleaned,
        weights=weights,
        needlet_bands=needlet_bands,
        beam_fwhm_arcmin=beams,
        common_fwhm_arcmin=common_fwhm,
        lmax=int(lmax),
        nside=int(nside),
        n_iter=int(n_iter),
        cleaned_e_alm=cleaned_e,
        weights_e=weights_e,
        beam_shape_p=ps,
        needlet_batch=needlet_batch,
    )
