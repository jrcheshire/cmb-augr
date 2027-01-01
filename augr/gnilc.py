"""gnilc.py — differentiable generalized needlet ILC (GNILC) foreground template.

A data-driven foreground-residual template for the post-component-separation Fisher
forecast, replacing the *oracle* template :mod:`augr.nilc_forecast` builds by projecting
the true ``fg_qu`` through the NILC weights. GNILC (Remazeilles+ 2011; Carones 2025,
arXiv:2510.20785) estimates the foregrounds *from the data* via a nuisance-whitened
subspace projection, then propagates that estimate through the NILC CMB weights and
noise-debiases (Carones Eq. 3.7).

Algorithm (per needlet band ``j``, over the active channels; matches BROOM ``gilcs.py``)
---------------------------------------------------------------------------------------
1. Total covariance ``R = (β_tot @ β_totᵀ)/npix`` and nuisance covariance
   ``R_n = (β_nuis @ β_nuisᵀ)/npix``, where ``β_nuis`` are the needlet coefficients of
   the **CMB+noise** maps. In a forecast we have those component maps exactly, so ``R_n``
   is formed directly — no separate nuisance simulations.
2. Whiten and eigendecompose ``M = R_n^{-1/2} R R_n^{-1/2}`` → eigenvalues ``λ`` (the
   nuisance/CMB modes sit at ``λ ≈ 1``, the foreground modes at ``λ > 1``).
3. Choose the foreground subspace dimension ``m`` by the eigenvalue AIC
   ``A(m) = 2m + Σ_{k≥m}(λ_k − ln λ_k − 1)`` (Carones Eq. 3.5), in pure JAX (no host
   callback). Since ``λ − ln λ − 1`` grows with ``λ > 1``, this keeps exactly the modes with
   ``λ > 4.505`` (:data:`AIC_CUTOFF`). The discrete ``m`` is held fixed in derivatives.
   ``selection="smooth"`` replaces the step by a sigmoid in ``ln λ``; see below.
4. The GNILC foreground-estimator matrix (BROOM ``W = F(FᵀR⁻¹F)⁻¹FᵀR⁻¹`` with
   ``F = R_n^{1/2}U_s``) collapses for the no-CMB-deprojection case to the fixed-shape
   spectral form ``W = R_n^{1/2} P_s R_n^{-1/2}``, where ``P_s = Σ_{k<m} u_k u_kᵀ`` is the
   orthogonal projector onto the top-``m`` whitened eigenvectors. This is differentiable
   in ``R``/``R_n``/``U`` with no masked-Gram inverse and no dynamic shapes.

Residual template
-----------------
``W`` is composed with the NILC CMB weights ``w`` (from :func:`augr.nilc._global_weights`
on the total). The composition collapses to a per-band vector ``v_j = w_jᵀ W_j``, so the
foreground residual in the cleaned map is ``combine_needlets(v, β)`` — reusing the NILC
recomposition. The template is

    T_res(ℓ) = [ Cℓ(v·β_tot) − Cℓ(v·β_noise) ] / f_sky / B_c²        (Carones Eq. 3.7)

(total minus the noise-only path, beam-deconvolved to the common resolution). Because
``W`` suppresses the nuisance subspace (CMB lives there), the template carries mostly
foregrounds, like the oracle; see below for the CMB it lets through.

``m_bias`` (verified finding)
-----------------------------
Pure AIC (``m_bias=0``) **under-selects** the foreground dimension for the residual-
template use case: the spatial-SED-variation leak modes — the part of the foreground that
actually survives NILC — sit just above the nuisance eigenvalue floor, so AIC's ``2m``
penalty drops them and the resulting template decouples in shape from the true residual
(verified at nside=64/d1s1: the GNILC/oracle ratio swings ~0.02–0.65 across ℓ). Including
**one extra mode** (``m_bias=1``) recovers them, and the global template then tracks the
oracle (true FG through the NILC weights) to O(1) across ℓ. This matches Carones 2025's
documented ``m_bias=[0,1,1,1]`` (+1 mode at the FG-relevant needlet scales), so the
user-facing defaults here are **``m_bias=1``**.

``selection`` and gradients
---------------------------
With ``selection="aic"`` the template jumps whenever a mode crosses the cutoff, and a
gradient at fixed ``m`` does not see the jumps. Global weights have a few well-separated
eigenvalues, so this is rare; per-pixel weights have some pixel about to jump at any design,
and the gradient disagrees with finite differences at every useful step size. With no
foregrounds, ``m_bias=1`` keeps one arbitrary mode. ``selection="smooth"`` (cutoff 1.2, width
0.1 in ``ln λ``) is differentiable in all these cases.

Without ``deproject_cmb``, both selections pass CMB into the template. Measured on a |b| > 24-34 deg mask (d1s1, d10s5,
d12s7; 4 and 9 bands; global and localized), as the mean over cases: 56% of the CMB B power
for ``aic`` with ``m_bias=1``, 43% for ``smooth``, 5% for ``m_bias=0``. The template is then
within a typical factor 1.4 of the true residual for the first two and 5 for the last. The
leak is invisible where foregrounds dominate, and inflates the template (up to ~4x for
``aic``, ~2.6x for ``smooth``) where the true residual is below the lensing B power.

``deproject_cmb``
-----------------
On by default for ``selection="smooth"``, off for ``"aic"``. Makes the foreground estimate
blind to the CMB, at the price of whatever part of the
foreground residual looks like the CMB (BROOM's ``depro_cmb=0``, and the same matrix when the
dropped modes carry no foreground). The template over the true residual, on the mask above
(three skies, 3 sims each):

* PICO-like, 21 bands: without it up to ~120x too high at l > 45, where the residual is a few
  percent of the lensing B power or less. With it, mostly 0.1-0.6 there, and 0.8-1.4 at
  l < 6 for d1s1 and d10s5; for d12s7 the large-scale template can have the wrong sign.
* 9 bands, bright residual: 0.5-0.9, against 0.3-4 without it.
* 4 bands: the foregrounds take 3-4 modes, which leaves none for the CMB, and it raises.

**For fitting r, a template that passes CMB also absorbs r.** Its CMB part holds the
primordial B modes, so the fitted amplitude removes signal. 1000 simulations per sky with a
PICO-like instrument, global weights, l = 2-99, template amplitude 1 +- 0.3, lensing known,
true r = 0.01; bias on r in units of 1e-4 (the scatter is 7-22):

============================  =====  =====  =====
template                      d1s1   d10s5  d12s7
============================  =====  =====  =====
none                          -6     +1     +6
``aic``, ``m_bias=1``         -15    -10    -29
``smooth``                    -17    -38    -93
``smooth``, deprojected       -6     0      +2
============================  =====  =====  =====

At r = 0 the deprojected template changes little: the foreground bias left without a template
(+4 for d10s5, +10 for d12s7) stays at +3 and +8, because the part of the residual that looks
like the CMB is the part it cannot see. With 9 bands the scatter on r exceeds these biases.

Geometry-agnostic core
----------------------
Steps 2–4 consume only channel-space covariance matrices — no maps, needlets, or SHTs —
so the core is public: :func:`gnilc_fg_estimator` (``(cov_total, cov_nuis) → (W, m)``),
:func:`aic_dimension`, :func:`matsqrt_pair`. Pipelines on other geometries (e.g. flat-sky
patches) supply their own per-domain covariances and handle everything downstream of
``W`` themselves; only the full-sky wrappers below need the ``[compsep]`` extra.

Scope: **global** per-needlet-band weights by default (with ``m_bias=1`` the template is
faithful without per-pixel domains); opt-in **per-pixel localization** via
``localization_fwhm_arcmin`` lets the AIC dimension and weights adapt to the local sky —
the foreground subspace rises where the spectral index varies (e.g. near the Galactic
plane), at the cost of per-pixel ``eigh``. B-only, full-sky, same conventions as :mod:`augr.nilc`. Requires the ``[compsep]``
extra (ducc0) for the SHTs.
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
    (``f'`` on the diagonal). Differentiating ``eigh`` itself instead divides by every
    eigenvalue gap, including gaps the result does not depend on, and returns NaN when
    two eigenvalues coincide.
    """
    ut = vecs.swapaxes(-1, -2)
    return vecs @ (divided * (ut @ _sym(d_mat) @ vecs)) @ ut


@jax.custom_jvp
def _matsqrt_pair(cov: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Symmetric ``(cov^{1/2}, cov^{-1/2})`` of a symmetric PD matrix via ``eigh``.

    Batches over a leading per-pixel dimension (``cov (npix, n, n)``)."""
    return _matsqrt_parts(cov)[:2]


def _matsqrt_parts(cov):
    s, V = jnp.linalg.eigh(_sym(cov))
    s = jnp.maximum(s, jnp.finfo(cov.dtype).tiny)
    # ``[..., None, :]`` scales the eigenvector columns (identity for the 2-D case),
    # so the column-scaling broadcasts under a leading per-pixel batch.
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
#: Defaults of ``selection="smooth"``: typical template error equal to ``aic`` with
#: ``m_bias=1`` and a smaller worst case over 12 masked skies (see the module docstring).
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
    """Eigenvalue-AIC foreground-subspace dimension (Carones Eq. 3.5 / BROOM ``_get_gilc_m``).

    ``A(m) = 2m + Σ_{k≥m}(λ_k − ln λ_k − 1)``, ``m = argmin_m A`` over ``m ∈ [0, n]``.
    Pure JAX (suffix cumulative-sum + ``argmin``), so it traces / jits / vmaps with **no
    host callback** — ``jax.pure_callback`` under ``jax.grad`` deadlocks on some platforms,
    and the callback is unnecessary here: the discrete ``m`` is non-differentiable and is
    frozen downstream by ``stop_gradient`` on the selector mask anyway. ``lam_desc`` is the
    descending eigenvalues, shape ``(..., n)``; returns the integer ``m``, shape ``(...,)``
    (a leading batch is supported for per-pixel localization).

    Eigenvalues are clamped at 1 before the penalty: the Eq 3.5 model is
    ``R = R_n + R_fg`` (PSD excess), so ``λ ≥ 1`` by construction and ``λ < 1`` can only
    mean the nuisance covariance over-models that direction (e.g. a regularization floor
    against a rank-deficient noiseless total) — such directions carry no foreground and
    must be AIC-neutral, not penalized into the subspace via the diverging ``−ln λ``
    (which otherwise saturates ``m = n`` and degrades ``W`` to the identity).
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
    """GNILC foreground-estimator matrix ``W`` (n×n) and subspace dimension ``m``.

    ``W = R_n^{1/2} P R_n^{-1/2}``, with ``P`` selecting the foreground eigenvectors of the
    whitened total covariance. Applied to a channel-stacked map it returns the per-channel
    foreground estimate. Batches over a leading per-pixel dimension (``cov_* (npix, n, n)``
    → ``W (npix, n, n)``, ``m (npix,)``) for localized GNILC.

    ``selection="aic"``: ``P`` projects onto the top ``m`` eigenvectors, ``m`` from the AIC
    plus ``m_bias``. Derivatives hold ``m`` fixed, so they miss the jumps in ``W`` where
    ``m`` changes; with one ``m`` per pixel some pixel is always about to jump, and the
    gradient is then wrong. ``selection="smooth"``: ``P`` is :func:`_smooth_projector` at
    ``cutoff`` / ``width``, differentiable everywhere; ``m`` is the (non-integer) effective
    dimension ``tr P``, and ``m_bias`` is not used.

    ``deproject_cmb`` (``None``: on for ``"smooth"``, off for ``"aic"``) makes ``W``
    annihilate the CMB (a vector of ones, in CMB
    temperature units) while returning the fully kept modes unchanged (:func:`_deproject`).
    The CMB then needs a dimension of its own: ``"aic"`` keeps at most ``n − 1`` modes, and
    the result means little when the returned ``m`` (before that cap) exceeds ``n − 1``.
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


# Public names for the geometry-agnostic core (see module docstring): consumes only
# channel-space covariances, so it is reusable outside the full-sky wrappers below.
gnilc_fg_estimator = _gnilc_fg_estimator
aic_dimension = _aic_m
matsqrt_pair = _matsqrt_pair


def _localized_cov(beta_active, localization_fwhm_arcmin, *, lmax, nside, n_iter):
    """Per-pixel Gaussian-localized covariance ``(npix, n_act, n_act)`` from the active
    needlet coefficient maps, via the shared :func:`augr.nilc._gaussian_smooth_map`
    (same construction as :func:`augr.nilc._localized_weights`)."""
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
    """GNILC weights for foreground-residual estimation, with the NILC CMB weights.

    Attributes
    ----------
    nilc_weights
        NILC CMB ILC weights ``w`` from the total data, shape ``(J, n_band)``.
    residual_weights
        Composed foreground-residual weights ``v_j = w_jᵀ W_j``, shape ``(J, n_band)``
        (global) or ``(J, n_band, npix)`` (localized).
        ``combine_needlets(residual_weights, β)`` is the foreground residual in the
        cleaned map.
    needlet_bands
        Cosine-needlet windows, shape ``(J, lmax+1)``.
    beam_fwhm_arcmin, common_fwhm_arcmin
        Per-band input beams and the common resolution.
    lmax, nside, n_iter
        Transform configuration (so passives project identically).
    m_per_band
        AIC foreground-subspace dimension per needlet band (diagnostic), as JAX int
        scalars (global) or ``(npix,)`` maps (localized); concrete in eager use. With
        ``selection="smooth"``, the effective dimension (a float).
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
        """Foreground-residual B alm: the composed GNILC×NILC weights applied to ``band_qu``."""
        return self._project(self.residual_weights, band_qu)

    def nilc_clean_alm(self, band_qu: jax.Array) -> jax.Array:
        """NILC-cleaned B alm: the CMB weights applied to ``band_qu``.

        Applied to the true ``fg_qu`` this is the *oracle* foreground residual the GNILC
        template approximates; applied to the total it is the NILC CMB map.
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
    """Build GNILC foreground-residual weights from total + nuisance (CMB+noise) maps.

    Parameters mirror :func:`augr.nilc.nilc_clean`; ``nuisance_qu`` is the CMB+noise
    map set whose covariance whitens the GNILC eigenproblem. ``m_bias`` defaults to 1
    (one mode beyond the AIC), which is needed for a faithful residual template and
    matches Carones 2025 — see the module docstring. Pass ``m_bias=0`` for pure AIC.

    ``localization_fwhm_arcmin`` (``None`` → global, the default): when finite, the
    covariances, the AIC dimension ``m``, the foreground estimator ``W`` and the NILC CMB
    weights are all computed **per pixel** from a Gaussian-localized covariance (FWHM
    ``localization_fwhm_arcmin``), so the foreground subspace adapts to the local sky — it
    rises where the spectral index varies (e.g. near the Galactic plane). ``m_per_band``
    then holds a per-pixel ``(npix,)`` map per band instead of a scalar, and
    ``residual_weights`` is ``(J, n_band, npix)``. Per-pixel ``eigh`` is heavy at high
    nside (cf. the localized-covariance memory note); validate at modest nside.
    ``localization_min_modes`` enlarges the patch in needlet bands where it would hold fewer
    modes (:func:`augr.nilc.band_localization`); with a fixed small patch the large-scale
    template is wrong in size and sign.

    ``selection`` / ``smooth_cutoff`` / ``smooth_width``: how foreground modes are kept
    (:func:`gnilc_fg_estimator`). Use ``selection="smooth"`` for gradients of the localized
    path: with the default ``"aic"`` they miss the per-pixel jumps in ``m``.

    ``deproject_cmb`` (``None``: on for ``"smooth"``, off for ``"aic"``) removes the CMB from
    the foreground estimate exactly. Use it with
    many bands, for the level of a faint residual and for any fit of r: otherwise the
    template absorbs part of r (module docstring). Raises when the channels are too few to
    separate the two.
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

    # The beams are plain floats here, so the mask is concrete even under jax.jit.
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
            # v_active = w_NILC (active) propagated through the GNILC FG estimator W.
            w_j = w_nilc[j][idx_j, 0] if localized else w_nilc[j][idx_j]  # constant in pixels
            v_active = w_j @ w_mat  # (n_active,)
            v_rows.append(jnp.zeros(n_band).at[idx_j].set(v_active))
            if localized:
                v_rows[-1] = jnp.broadcast_to(v_rows[-1][:, None], (n_band, npix))
        if deproject_cmb:
            v_rows[-1] = eqx.error_if(
                v_rows[-1], jnp.mean(m > len(idx) - 1) > 0.5, _TOO_FEW_CHANNELS
            )
        # Keep the AIC m as a JAX array (no int() — build_gnilc is traced under jax.grad
        # of the residual template); per-band scalar (global) or (npix,) map (localized).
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
    """GNILC foreground-residual BB template ``T_res(ℓ)`` for the ``A_res`` Fisher path.

    Builds the GNILC weights with the **CMB+noise** nuisance covariance, propagates the
    foreground estimate through the NILC CMB weights, and noise-debiases (Carones Eq. 3.7):

        T_res(ℓ) = [ Cℓ(v·β_tot) − Cℓ(v·β_noise) ] / f_sky / B_c²

    beam-deconvolved to the common resolution (so it is the beam-free form
    :class:`augr.signal.SignalModel` expects as ``residual_template_cl``).

    Parameters
    ----------
    total_qu, cmb_qu, noise_qu
        Total / CMB-only / noise-only per-band Q/U map sets, shape ``(n_band, 2, npix)``.
        The nuisance covariance uses ``cmb_qu + noise_qu``.
    beam_fwhm_arcmin, lmax, nside, needlet_peaks, localization_fwhm_arcmin,
    localization_min_modes, m_bias, ridge,
    selection, smooth_cutoff, smooth_width, deproject_cmb, n_iter, beam_band_limit,
    common_fwhm_arcmin
        As in :func:`build_gnilc` (``localization_fwhm_arcmin`` finite → per-pixel GNILC).
    f_sky
        Sky fraction (1/f_sky correction on the spectra).
    return_result
        If True, also return the :class:`GNILCResult` (for diagnostics / the oracle
        comparison ``result.nilc_clean_alm(fg_qu)``).

    Returns
    -------
    ``(ells, cl_res)`` (and the :class:`GNILCResult` if ``return_result``).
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
