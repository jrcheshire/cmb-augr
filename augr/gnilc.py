"""gnilc.py: generalized needlet ILC (GNILC) foreground-residual template.

Estimates the foregrounds from the data and passes the estimate through the NILC weights, to
give a template of the foreground residual in the cleaned map (Remazeilles+ 2011; Carones 2025,
arXiv:2510.20785). Per needlet band, over its active channels:

1. Covariances ``R`` of the total and ``R_n`` of the nuisance (CMB + noise) needlet maps.
2. Eigenvalues ``λ`` of ``M = R_n^{-1/2} R R_n^{-1/2}``: ~1 for nuisance modes, > 1 for foregrounds.
3. A mode selector ``P`` on the eigenvectors of ``M`` (``selection``, below).
4. The foreground estimator ``W = R_n^{1/2} P R_n^{-1/2}``, combined with the NILC weights ``w``
   into ``v = wᵀ W``. With ``B_c`` the common beam (Carones Eq. 3.7),

    T_res(ℓ) = [ Cℓ(v·β_tot) − Cℓ(v·β_noise) ] / f_sky / B_c²

``selection="aic"`` keeps the top ``m`` modes, with ``m`` from the eigenvalue AIC (modes with
``λ >` :data:`AIC_CUTOFF`) plus ``m_bias``. The AIC alone drops faint modes that survive in the
NILC residual, so ``m_bias=1`` is the template default. ``W`` jumps where ``m`` changes and
derivatives do not see it. ``selection="smooth"`` weights modes by a sigmoid in ``ln λ`` and is
differentiable everywhere.

Without ``deproject_cmb`` the template also carries part of the CMB, about half of its B power
at the default settings. That inflates a faint residual and, in a fit of r, the template then
absorbs primordial signal. ``deproject_cmb`` removes the CMB, and with it the part of the
foreground residual that looks like the CMB; it needs more active channels than foreground
modes. For a fit of r use ``selection="smooth"``, which deprojects by default.

:func:`gnilc_fg_estimator`, :func:`aic_dimension` and :func:`matsqrt_pair` act on channel
covariances only, so they work for any sky geometry. The map-level functions are B-only and
full-sky, with the conventions of :mod:`augr.nilc`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from .instrument import beam_bl
from .nilc import (
    _gaussian_smooth_map,
    _global_weights,
    _localized_weights,
    _needlet_channel_mask,
    _ridge,
    band_localization,
    combine_needlets,
    common_resolution_b_alm,
    cosine_needlet_bands,
    default_needlet_peaks,
    needlet_beta,
)
from .sht import alm2cl, check_band_limit

__all__ = [
    "GNILCResult",
    "aic_dimension",
    "alm2cl",
    "build_gnilc",
    "gnilc_fg_estimator",
    "gnilc_residual_template",
    "matsqrt_pair",
]

# ---------------------------------------------------------------------------
# small numerical helpers
# ---------------------------------------------------------------------------


def _sym(a: jax.Array) -> jax.Array:
    return 0.5 * (a + a.swapaxes(-1, -2))


def _spectral_jvp(vecs, divided, d_mat):
    """Derivative ``U (D ∘ Uᵀ dM U) Uᵀ`` of a function of a symmetric matrix.

    ``divided[..., i, j]`` is the divided difference ``(f(λ_i) − f(λ_j)) / (λ_i − λ_j)``
    (``f'`` on the diagonal). Differentiating ``eigh`` itself divides by every eigenvalue
    gap, and returns NaN when two eigenvalues coincide.
    """
    ut = vecs.swapaxes(-1, -2)
    return vecs @ (divided * (ut @ _sym(d_mat) @ vecs)) @ ut


@jax.custom_jvp
def _matsqrt_pair(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``(cov^{1/2}, cov^{-1/2})`` of a symmetric PD matrix ``(..., n, n)``, by ``eigh``."""
    return _matsqrt_parts(cov)[:2]


def _matsqrt_parts(cov):
    s, V = jnp.linalg.eigh(_sym(cov))
    s = jnp.maximum(s, jnp.finfo(cov.dtype).tiny)
    # ``[..., None, :]`` scales the eigenvector columns, also under a leading batch.
    sqrt_s = jnp.sqrt(s)[..., None, :]
    half = (V * sqrt_s) @ V.swapaxes(-1, -2)
    ihalf = (V / sqrt_s) @ V.swapaxes(-1, -2)
    return half, ihalf, jnp.sqrt(s), V


@_matsqrt_pair.defjvp
def _matsqrt_pair_jvp(primals, tangents):
    half, ihalf, r, V = _matsqrt_parts(primals[0])
    a, b = r[..., :, None], r[..., None, :]
    d_half = 1.0 / (a + b)
    return (half, ihalf), (
        _spectral_jvp(V, d_half, tangents[0]),
        _spectral_jvp(V, -d_half / (a * b), tangents[0]),
    )


#: Eigenvalue above which the AIC keeps a mode: the root of ``λ − ln λ − 1 = 2``.
AIC_CUTOFF = 4.505241495792883
#: Defaults of ``selection="smooth"``: about the same typical template error as ``"aic"`` with
#: ``m_bias=1``, and a smaller worst case.
SMOOTH_CUTOFF = 1.2
SMOOTH_WIDTH = 0.1


@partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def _smooth_projector(mat: jax.Array, cutoff: float, width: float) -> jax.Array:
    """``f(M)`` with ``f(λ) = sigmoid(ln(λ / cutoff) / width)``: a smooth mode selector.

    Tends to the projector onto the eigenvectors with ``λ > cutoff`` as ``width → 0``.
    """
    lam, u = jnp.linalg.eigh(mat)
    return (u * _smooth_keep(lam, cutoff, width)[..., None, :]) @ u.swapaxes(-1, -2)


_LAM_FLOOR = 1e-3  # whitened eigenvalues sit at ~1; only guards the log


def _smooth_keep(lam, cutoff, width):
    return jax.nn.sigmoid(jnp.log(jnp.maximum(lam, _LAM_FLOOR) / cutoff) / width)


@_smooth_projector.defjvp
def _smooth_projector_jvp(cutoff, width, primals, tangents):
    lam, u = jnp.linalg.eigh(primals[0])
    f = _smooth_keep(lam, cutoff, width)
    a, b = lam[..., :, None], lam[..., None, :]
    gap = a - b
    close = jnp.abs(gap) < 1e-5 * (jnp.abs(a) + jnp.abs(b))
    mid = 0.5 * (a + b)
    f_mid = _smooth_keep(mid, cutoff, width)
    slope = jnp.where(mid > _LAM_FLOOR, f_mid * (1.0 - f_mid) / (width * mid), 0.0)
    divided = jnp.where(
        close, slope, (f[..., :, None] - f[..., None, :]) / jnp.where(close, 1.0, gap)
    )
    out = (u * f[..., None, :]) @ u.swapaxes(-1, -2)
    return out, _spectral_jvp(u, divided, tangents[0])


@jax.custom_jvp
def _top_projector(mat: jax.Array, m: jax.Array) -> jax.Array:
    """Projector onto the ``m`` leading eigenvectors; ``m`` is held fixed in derivatives."""
    return _top_projector_parts(mat, m)[0]


def _top_projector_parts(mat, m):
    lam, u = jnp.linalg.eigh(mat)  # ascending
    n = mat.shape[-1]
    lam, u = jnp.flip(lam, axis=-1), jnp.flip(u, axis=-1)
    # m[..., None] and p[..., None, :] stay correct under a leading per-pixel batch.
    p = (jnp.arange(n) < m[..., None]).astype(mat.dtype)
    return (u * p[..., None, :]) @ u.swapaxes(-1, -2), lam, u, p


@_top_projector.defjvp
def _top_projector_jvp(primals, tangents):
    proj, lam, u, p = _top_projector_parts(*primals)
    gap = lam[..., :, None] - lam[..., None, :]
    step = p[..., :, None] - p[..., None, :]
    # Only kept-vs-dropped pairs count; a zero gap there has no derivative to give.
    safe = jnp.where(gap == 0.0, 1.0, gap)
    return proj, _spectral_jvp(u, jnp.where(gap == 0.0, 0.0, step / safe), tangents[0])


def _aic_m(lam_desc: jax.Array) -> jax.Array:
    """Foreground-subspace dimension from the eigenvalue AIC (Carones 2025, Eq. 3.5).

    ``m = argmin A(m)`` over ``[0, n]``, with ``A(m) = 2m + Σ_{k≥m}(λ_k − ln λ_k − 1)``.
    ``lam_desc`` holds the descending eigenvalues, shape ``(..., n)``; returns integers of
    shape ``(...,)``.

    Eigenvalues are clamped at 1: ``R = R_n + R_fg`` implies ``λ >= 1``, so a smaller value
    (from a regularization floor, say) carries no foreground. Unclamped, the diverging
    ``−ln λ`` would push ``m`` to ``n``.
    """
    lam = jnp.maximum(lam_desc, 1.0)
    n = lam.shape[-1]
    g = lam - jnp.log(lam) - 1.0  # (..., n)
    suffix = jnp.flip(jnp.cumsum(jnp.flip(g, axis=-1), axis=-1), axis=-1)  # Σ_{k≥m}, m=0..n-1
    a_head = 2.0 * jnp.arange(n, dtype=lam.dtype) + suffix  # A(m), m=0..n-1
    a_last = 2.0 * n * jnp.ones((*lam.shape[:-1], 1), dtype=lam.dtype)  # A(n) = 2n
    a_m = jnp.concatenate([a_head, a_last], axis=-1)  # (..., n+1)
    return jnp.argmin(a_m, axis=-1)


def _resolve_deproject(deproject_cmb: bool | None, selection: str) -> bool:
    """``None`` means: on for ``selection="smooth"``, off for ``"aic"``."""
    return selection == "smooth" if deproject_cmb is None else bool(deproject_cmb)


def _deproject(proj: jax.Array, sed: jax.Array) -> jax.Array:
    """Mode selector ``P`` changed so that it annihilates ``sed`` ``(..., n)``.

    ``P' = P − (P a) (Qa)ᵀ / (aᵀ Q a)`` with ``Q = I − P``: then ``P' a = 0``, and ``P' u = u``
    for every fully kept mode ``u``. It is the limit of a linear filter with signal
    covariance ``P (I − P)⁻¹`` and infinite variance along ``a``, so it holds for the smooth
    selector too. Undefined when ``a`` lies inside the kept subspace.
    """
    kept = jnp.einsum("...ij,...j->...i", proj, sed)
    rest = sed - kept
    norm = jnp.sum(sed * rest, axis=-1)[..., None, None]
    return proj - kept[..., :, None] * rest[..., None, :] / norm


def _gnilc_fg_estimator(
    cov_total: jax.Array,
    cov_nuis: jax.Array,
    *,
    m_bias: int = 0,
    ridge: float = 1e-10,
    selection: str = "aic",
    cutoff: float = SMOOTH_CUTOFF,
    width: float = SMOOTH_WIDTH,
    deproject_cmb: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """GNILC foreground-estimator matrix ``W (..., n, n)`` and subspace dimension ``m (...,)``.

    ``W = R_n^{1/2} P R_n^{-1/2}``, applied to a channel-stacked map, returns the per-channel
    foreground estimate. Leading axes of the covariances are batch axes (pixels, say).

    Parameters
    ----------
    cov_total, cov_nuis
        Channel covariances of the total and of the CMB + noise, ``(..., n, n)``, in CMB units.
    m_bias
        Modes kept beyond the AIC dimension (``"aic"`` only). Defaults to 0 here, and to 1 in
        :func:`build_gnilc`.
    ridge
        Relative ridge on both covariances (:func:`augr.nilc._ridge`).
    selection
        ``"aic"``: project onto the top ``m`` eigenvectors, with ``m`` fixed in derivatives.
        ``"smooth"``: :func:`_smooth_projector` at ``cutoff`` / ``width``, differentiable
        everywhere; ``m`` is then the effective dimension ``tr P`` (a float).
    deproject_cmb
        Make ``W`` annihilate the CMB (a vector of ones) and leave the fully kept modes unchanged
        (:func:`_deproject`). ``None``: on for ``"smooth"``, off for ``"aic"``. ``"aic"`` then
        keeps at most ``n − 1`` modes; the returned ``m`` is the value before that cap, and
        ``W`` means little when it exceeds ``n − 1``.
    """
    deproject_cmb = _resolve_deproject(deproject_cmb, selection)
    r = _ridge(cov_total, ridge)
    r_n = _ridge(cov_nuis, ridge)
    cn_half, cn_ihalf = _matsqrt_pair(r_n)
    m_mat = _sym(cn_ihalf @ r @ cn_ihalf)
    if selection == "aic":
        lam = jax.lax.stop_gradient(jnp.linalg.eigvalsh(jax.lax.stop_gradient(m_mat)))
        m = _aic_m(jnp.flip(lam, axis=-1)) + int(m_bias)
        cap = m_mat.shape[-1] - int(deproject_cmb)
        proj = _top_projector(m_mat, jnp.minimum(m, cap))
    elif selection == "smooth":
        proj = _smooth_projector(m_mat, float(cutoff), float(width))
        m = jnp.trace(proj, axis1=-2, axis2=-1)
    else:
        raise ValueError(f"selection must be 'aic' or 'smooth', got {selection!r}")
    if deproject_cmb:
        proj = _deproject(proj, jnp.sum(cn_ihalf, axis=-1))
    return cn_half @ proj @ cn_ihalf, m


# Public names of the functions that act on channel covariances only.
gnilc_fg_estimator = _gnilc_fg_estimator
aic_dimension = _aic_m
matsqrt_pair = _matsqrt_pair


def _localized_cov(beta_active, localization_fwhm_arcmin, *, lmax, nside, n_iter):
    """Gaussian-localized covariance ``(npix, n_act, n_act)`` of needlet maps ``(n_act, npix)``."""
    n_act = beta_active.shape[0]
    rows = [
        jnp.stack(
            [
                _gaussian_smooth_map(
                    beta_active[i] * beta_active[k],
                    localization_fwhm_arcmin,
                    lmax=lmax,
                    nside=nside,
                    n_iter=n_iter,
                )
                for k in range(n_act)
            ],
            axis=0,
        )
        for i in range(n_act)
    ]
    return jnp.moveaxis(jnp.stack(rows, axis=0), 2, 0)  # (npix, n_act, n_act)


_TOO_FEW_CHANNELS = (
    "deproject_cmb=True: in some needlet band the foreground modes and the CMB do not fit in "
    "the active channels (foreground dimension > channels - 1 in most of the sky), so the CMB "
    "cannot be separated. Use more frequency bands, a higher smooth_cutoff or a lower m_bias, "
    "or deproject_cmb=False (the template then contains CMB, and absorbs r in a fit)."
)


# ---------------------------------------------------------------------------
# GNILC result + builder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GNILCResult:
    """GNILC foreground-residual weights, with the NILC weights they are built on.

    Attributes
    ----------
    nilc_weights
        NILC weights ``w`` of the total data, shape ``(J, n_band)`` (global) or
        ``(J, n_band, npix)`` (localized).
    residual_weights
        Foreground-residual weights ``v_j = w_jᵀ W_j``, same shapes.
    needlet_bands
        Cosine-needlet windows, shape ``(J, lmax+1)``.
    beam_fwhm_arcmin, common_fwhm_arcmin
        Per-band input beam FWHMs and the common-resolution FWHM [arcmin].
    lmax, nside, n_iter
        Transform configuration, reused by the projections.
    m_per_band
        Foreground-subspace dimension per needlet band: scalars (global) or ``(npix,)`` maps
        (localized). Integers for ``selection="aic"``, floats for ``"smooth"``.
    """

    nilc_weights: jax.Array
    residual_weights: jax.Array
    needlet_bands: jax.Array
    beam_fwhm_arcmin: tuple[float, ...]
    common_fwhm_arcmin: float
    lmax: int
    nside: int
    n_iter: int
    m_per_band: tuple[jax.Array, ...]

    def _project(self, weights: jax.Array, band_qu: jax.Array) -> jax.Array:
        b_alm, _ = common_resolution_b_alm(
            band_qu,
            self.beam_fwhm_arcmin,
            lmax=self.lmax,
            nside=self.nside,
            n_iter=self.n_iter,
            common_fwhm_arcmin=self.common_fwhm_arcmin,
        )
        beta = needlet_beta(b_alm, self.needlet_bands, lmax=self.lmax, nside=self.nside)
        return combine_needlets(
            weights, beta, self.needlet_bands, lmax=self.lmax, nside=self.nside, n_iter=self.n_iter
        )

    def fg_residual_alm(self, band_qu: jax.Array) -> jax.Array:
        """Foreground-residual B alm: ``residual_weights`` on Q/U maps ``(n_band, 2, npix)``."""
        return self._project(self.residual_weights, band_qu)

    def nilc_clean_alm(self, band_qu: jax.Array) -> jax.Array:
        """NILC-cleaned B alm: ``nilc_weights`` applied to Q/U maps ``(n_band, 2, npix)``.

        For foreground-only maps this is the true residual that the template approximates.
        """
        return self._project(self.nilc_weights, band_qu)


def build_gnilc(
    total_qu: jax.Array,
    nuisance_qu: jax.Array,
    beam_fwhm_arcmin,
    *,
    lmax: int,
    nside: int,
    needlet_peaks=None,
    localization_fwhm_arcmin: float | None = None,
    localization_min_modes: float | None = None,
    m_bias: int = 1,
    ridge: float = 1e-10,
    selection: str = "aic",
    smooth_cutoff: float = SMOOTH_CUTOFF,
    smooth_width: float = SMOOTH_WIDTH,
    deproject_cmb: bool | None = None,
    n_iter: int = 3,
    beam_band_limit: float = 0.1,
    common_fwhm_arcmin: float | None = None,
) -> GNILCResult:
    """Build GNILC foreground-residual weights from total and nuisance (CMB + noise) maps.

    Parameters
    ----------
    total_qu, nuisance_qu
        Per-band Q/U maps, shape ``(n_band, 2, npix)`` [μK_CMB].
    beam_fwhm_arcmin
        Per-band FWHM [arcmin] of Gaussian beams; concrete (not traced).
    lmax, nside, needlet_peaks, localization_min_modes, ridge, n_iter, beam_band_limit,
    common_fwhm_arcmin
        As in :func:`augr.nilc.nilc_clean`.
    localization_fwhm_arcmin
        ``None`` (default) → one estimator per needlet band. A finite FWHM → covariances, mode
        selection, ``W`` and NILC weights per pixel, which adapts to the local foregrounds at
        the cost of an ``eigh`` per pixel. Set ``localization_min_modes`` with it: a small patch
        makes the large-scale template wrong in size and sign.
    m_bias
        Modes kept beyond the AIC dimension, for ``selection="aic"``.
    selection, smooth_cutoff, smooth_width
        Mode selection (:func:`gnilc_fg_estimator`). Use ``"smooth"`` for gradients of the
        localized path: with ``"aic"`` they miss the per-pixel jumps in ``m``.
    deproject_cmb
        Remove the CMB from the foreground estimate; ``None``: on for ``"smooth"``, off for
        ``"aic"``. Use it in any fit of r, where the template otherwise absorbs part of r. Raises
        at run time when the active channels are too few to separate the CMB.
    """
    check_band_limit(lmax, nside)
    beams = tuple(float(b) for b in beam_fwhm_arcmin)
    if needlet_peaks is None:
        needlet_peaks = default_needlet_peaks(lmax)
    bands = cosine_needlet_bands(lmax, needlet_peaks)
    common = min(beams) if common_fwhm_arcmin is None else float(common_fwhm_arcmin)

    b_tot, _ = common_resolution_b_alm(
        total_qu,
        beams,
        lmax=lmax,
        nside=nside,
        n_iter=n_iter,
        common_fwhm_arcmin=common,
    )
    b_nuis, _ = common_resolution_b_alm(
        nuisance_qu, beams, lmax=lmax, nside=nside, n_iter=n_iter, common_fwhm_arcmin=common
    )
    beta_tot = needlet_beta(b_tot, bands, lmax=lmax, nside=nside)
    beta_nuis = needlet_beta(b_nuis, bands, lmax=lmax, nside=nside)

    # The beams are plain floats, so the mask can be concrete even under jax.jit.
    with jax.ensure_compile_time_eval():
        active = np.asarray(_needlet_channel_mask(bands, beams, common, lmax, beam_band_limit))
    patches = band_localization(
        bands, localization_fwhm_arcmin, localization_min_modes, len(beams)
    )
    localized = patches is not None
    if localized:
        w_nilc = _localized_weights(
            beta_tot,
            patches,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            ridge=ridge,
            active=active,
        )  # (J, n_band, npix) per-pixel NILC CMB weights
    else:
        w_nilc = _global_weights(beta_tot, ridge, active)  # (J, n_band) NILC CMB weights

    deproject_cmb = _resolve_deproject(deproject_cmb, selection)
    estimator_kw = dict(
        m_bias=m_bias, ridge=ridge, selection=selection, cutoff=smooth_cutoff,
        width=smooth_width, deproject_cmb=deproject_cmb,
    )
    n_j, n_band, npix = beta_tot.shape
    v_rows = []
    m_per_band = []
    for j in range(n_j):
        idx = np.nonzero(active[j])[0]
        idx_j = jnp.asarray(idx)
        bt = beta_tot[j][idx]  # (n_active, npix)
        bn = beta_nuis[j][idx]
        if localized and patches[j] is not None:
            cov_t = _localized_cov(
                bt, patches[j], lmax=lmax, nside=nside, n_iter=n_iter
            )
            cov_n = _localized_cov(
                bn, patches[j], lmax=lmax, nside=nside, n_iter=n_iter
            )
            w_mat, m = _gnilc_fg_estimator(
                cov_t, cov_n, **estimator_kw
            )  # (npix,n,n),(npix,)
            # Compose per pixel: v(p) = w_NILC(p) · W(p) over the active channels.
            v_active = jnp.einsum("np,pnm->pm", w_nilc[j][idx_j], w_mat)  # (npix, n_active)
            v_rows.append(jnp.zeros((n_band, npix)).at[idx_j].set(v_active.T))  # (n_band, npix)
        else:
            cov_t = (bt @ bt.T) / npix
            cov_n = (bn @ bn.T) / npix
            w_mat, m = _gnilc_fg_estimator(cov_t, cov_n, **estimator_kw)
            w_j = w_nilc[j][idx_j, 0] if localized else w_nilc[j][idx_j]  # constant in pixels
            v_active = w_j @ w_mat  # (n_active,)
            v_rows.append(jnp.zeros(n_band).at[idx_j].set(v_active))
            if localized:
                v_rows[-1] = jnp.broadcast_to(v_rows[-1][:, None], (n_band, npix))
        if deproject_cmb:
            v_rows[-1] = eqx.error_if(
                v_rows[-1], jnp.mean(m > len(idx) - 1) > 0.5, _TOO_FEW_CHANNELS
            )
        # No int(): m is a tracer under jax.grad.
        m_per_band.append(m)
    v = jnp.stack(v_rows, axis=0)  # (J, n_band) global or (J, n_band, npix) localized

    return GNILCResult(
        nilc_weights=w_nilc,
        residual_weights=v,
        needlet_bands=bands,
        beam_fwhm_arcmin=beams,
        common_fwhm_arcmin=common,
        lmax=int(lmax),
        nside=int(nside),
        n_iter=int(n_iter),
        m_per_band=tuple(m_per_band),
    )


def gnilc_residual_template(
    total_qu: jax.Array,
    cmb_qu: jax.Array,
    noise_qu: jax.Array,
    beam_fwhm_arcmin,
    *,
    lmax: int,
    nside: int,
    needlet_peaks=None,
    localization_fwhm_arcmin: float | None = None,
    localization_min_modes: float | None = None,
    m_bias: int = 1,
    ridge: float = 1e-10,
    selection: str = "aic",
    smooth_cutoff: float = SMOOTH_CUTOFF,
    smooth_width: float = SMOOTH_WIDTH,
    deproject_cmb: bool | None = None,
    n_iter: int = 3,
    f_sky: float = 1.0,
    beam_band_limit: float = 0.1,
    common_fwhm_arcmin: float | None = None,
    return_result: bool = False,
):
    """GNILC foreground-residual BB template ``T_res(ℓ)`` for the ``A_res`` Fisher parameter.

        T_res(ℓ) = [ Cℓ(v·β_tot) − Cℓ(v·β_noise) ] / f_sky / B_c²     (Carones 2025, Eq. 3.7)

    Beam-deconvolved, as :class:`augr.signal.SignalModel` expects for ``residual_template_cl``.
    ``B_c²`` is floored at 1e-8.

    Parameters
    ----------
    total_qu, cmb_qu, noise_qu
        Total, CMB-only and noise-only Q/U maps, each ``(n_band, 2, npix)`` [μK_CMB].
        The nuisance covariance is that of ``cmb_qu + noise_qu``.
    beam_fwhm_arcmin, lmax, nside, needlet_peaks, localization_fwhm_arcmin,
    localization_min_modes, m_bias, ridge, selection, smooth_cutoff, smooth_width, deproject_cmb,
    n_iter, beam_band_limit, common_fwhm_arcmin
        As in :func:`build_gnilc`.
    f_sky
        Sky fraction the spectra are divided by; 1 for full-sky maps.
    return_result
        Also return the :class:`GNILCResult`.

    Returns
    -------
    ``(ells, cl_res)`` on ``ℓ = 0..lmax`` [μK²], plus the :class:`GNILCResult` if
    ``return_result``. ``cl_res`` can be negative.
    """
    result = build_gnilc(
        total_qu,
        cmb_qu + noise_qu,
        beam_fwhm_arcmin,
        lmax=lmax,
        nside=nside,
        needlet_peaks=needlet_peaks,
        localization_fwhm_arcmin=localization_fwhm_arcmin,
        localization_min_modes=localization_min_modes,
        m_bias=m_bias,
        ridge=ridge,
        selection=selection,
        smooth_cutoff=smooth_cutoff,
        smooth_width=smooth_width,
        deproject_cmb=deproject_cmb,
        n_iter=n_iter,
        beam_band_limit=beam_band_limit,
        common_fwhm_arcmin=common_fwhm_arcmin,
    )

    res_alm = result.fg_residual_alm(total_qu)
    nres_alm = result.fg_residual_alm(noise_qu)
    cl_res = (alm2cl(res_alm, lmax) - alm2cl(nres_alm, lmax)) / f_sky

    ells = jnp.arange(int(lmax) + 1, dtype=float)
    bl2 = jnp.maximum(beam_bl(ells, result.common_fwhm_arcmin) ** 2, 1e-8)
    cl_res = cl_res / bl2

    if return_result:
        return ells, cl_res, result
    return ells, cl_res
