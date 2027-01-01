"""nilc.py: differentiable empirical needlet ILC for B-mode component separation.

A blind needlet internal linear combination (NILC) on the :mod:`augr.sht` primitives. The
weights come from the data covariance, with no foreground model, and the cleaned spectra are
differentiable in the input maps (hence the per-band noise) and in the band beams.

1. Common resolution: each band's B alm (spin-2 ``map2alm``) times ``B_c/B_ν``, with ``B_c``
   the finest band's beam by default. Deconvolving a coarse beam raises that band's white
   noise power by ``(B_c/B_ν)²``, so the ILC gives it little weight in fine needlet bands.
2. Needlets: cosine windows ``h_j(ℓ)`` with ``Σ_j h_j² = 1`` give maps ``β_{j,b}``.
3. Weights: ``w_j = C_j⁻¹ a / (aᵀ C_j⁻¹ a)``, with ``C_j`` the empirical cross-band covariance
   (sky average, or Gaussian-localized per pixel) and ``a = 1``, the CMB SED in thermodynamic
   units. ``aᵀ w_j = 1`` holds exactly, so the CMB is preserved.
4. Recomposition: ``cleaned = Σ_j h_j · map2alm(Σ_b w_{j,b} β_{j,b})``, at resolution ``B_c``.

:meth:`NILCResult.project` applies the same weights to other map sets (foreground-only,
noise-only, CMB-only).

Conventions: full-sky transforms; alm in healpy triangular packing; maps ``(n_band, 2, npix)``
Q/U (HEALPix-internal sign) in μK_CMB; beams from :func:`augr.instrument.beam_bl`.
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
    jht_runs_compiled_on_cpu,
    map2alm,
    synthesis,
    synthesis_pol,
)

# ---------------------------------------------------------------------------
# per-band transform dispatch
# ---------------------------------------------------------------------------


def _vmap_transforms() -> bool:
    """Whether to batch the per-band transforms with ``vmap``: jht on a GPU, or as plain JAX.

    Otherwise they are looped. ``vmap`` would serialize ducc's callbacks, and jht's compiled CPU
    kernels are faster for one map at a time.
    """
    return get_sht_backend() == "jht" and not jht_runs_compiled_on_cpu()


def _map_transforms(fn, *xs):
    """Apply ``fn`` along the leading axis of ``xs``, vmapped or looped (:func:`_vmap_transforms`).

    The two forms agree bitwise on ducc and to rounding on jht.
    """
    if _vmap_transforms():
        return jax.vmap(fn)(*xs)
    outs = [fn(*(x[i] for x in xs)) for i in range(xs[0].shape[0])]
    return jax.tree.map(lambda *o: jnp.stack(o), *outs)


# ---------------------------------------------------------------------------
# cosine needlet bands
# ---------------------------------------------------------------------------


def cosine_needlet_bands(lmax: int, peaks) -> np.ndarray:
    """Cosine-needlet windows ``h_j(ℓ)``, shape ``(J, lmax+1)`` (numpy).

    ``peaks`` holds ``J`` increasing peak multipoles. Each window rises from the previous
    peak and falls to the next one as a cosine; the first is 1 below ``peaks[0]`` and the
    last is 1 above ``peaks[-1]``. ``Σ_j h_j(ℓ)² = 1`` on ``[0, lmax]``, so decomposition
    followed by recomposition is exact.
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
    # NumPy on purpose: under jit a jnp array would be a tracer, and
    # `_needlet_channel_mask` needs concrete windows.
    return np.asarray(h)


def default_needlet_peaks(lmax: int, n_bands: int = 6) -> list[int]:
    """Geometrically spaced needlet peaks from ``ℓ = 8`` to ``lmax``: ``n_bands`` of them, or
    fewer where peaks round to the same multipole.
    """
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
    """Per-band Q/U → B alm at a common resolution.

    Each band's B alm is multiplied by ``B_c/B_ν``: ``B_ν`` is the generalized Gaussian
    :func:`augr.instrument.beam_bl` with FWHM ``beam_fwhm_arcmin`` and shape ``beam_shape_p``
    (``None`` → Gaussian), and ``B_c`` is Gaussian with FWHM ``common_fwhm_arcmin`` (default:
    the smallest band FWHM). Differentiable in the FWHMs and shapes.

    Returns ``(b_alm, common_fwhm_arcmin)``, with ``b_alm`` of shape ``(n_band, Nlm)``.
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
    """E and B alms at a common resolution: :func:`common_resolution_b_alm` for both fields.

    Returns ``(e_alm, b_alm, common_fwhm_arcmin)``, each alm of shape ``(n_band, Nlm)``.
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
    """Common-resolution alms ``(n_band, Nlm)`` → needlet maps, shape ``(J, n_band, npix)``.

    ``batch`` runs the ``J * n_band`` transforms through ``lax.map`` in chunks of that size.
    Chunking lowers the peak memory modestly and the chunk size hardly matters, so keep it
    coarse. Memory grows as ``npix`` with or without it.
    """
    # vmap over windows: almxfl gathers `fl[ell]`, so a 2-D fl would be indexed along J.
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
    """Weight and recompose needlet maps into one cleaned alm, shape ``(Nlm,)``.

    ``cleaned = Σ_j h_j · map2alm(Σ_b w_{j,b} β_{j,b})``, with ``weights`` of shape
    ``(J, n_band)`` (constant over the sky) or ``(J, n_band, npix)`` (localized).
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

    Returns ``(C̃, d)``, with ``C̃`` of unit diagonal and ``d = diag(D)``, shape ``(..., n)``.
    In CMB units the diagonal of a wide band set spans ~10 decades; solving for ``C̃`` removes
    that range from the condition number and leaves ``C⁻¹ a = D⁻¹ C̃⁻¹ (D⁻¹ a)`` unchanged.
    A zero diagonal maps to ``d = 1`` so that the row stays finite.
    """
    diag = jnp.diagonal(cov, axis1=-2, axis2=-1)
    d = jnp.sqrt(jnp.where(diag > 0, diag, 1.0))
    return cov / (d[..., :, None] * d[..., None, :]), d


def _ilc_weights_from_cov(cov: jax.Array) -> jax.Array:
    """ILC weights ``w = C⁻¹ a / (aᵀ C⁻¹ a)`` with ``a = 1``, by a prewhitened solve.

    ``cov`` is ``(..., n_band, n_band)``; returns ``(..., n_band)`` with ``Σ_b w_b = 1``.
    No ridge is added; apply :func:`_ridge` first if one is wanted.
    """
    n_band = cov.shape[-1]
    a = jnp.ones((*cov.shape[:-2], n_band))
    ct, d = _whiten(cov)
    # Explicit rhs column: a batched solve would read an (npix, n_band) rhs as a matrix.
    cinv_a = jnp.linalg.solve(ct, (a / d)[..., None])[..., 0] / d
    return cinv_a / jnp.sum(a * cinv_a, axis=-1, keepdims=True)


def _ridge(cov: jax.Array, ridge: float) -> jax.Array:
    """Add the relative ridge ``ridge · diag(diag C)`` to a covariance, for invertibility.

    Each channel is regularized by a fraction of its own variance. A ridge scaled by the mean
    of the diagonal would be set by the highest-frequency channels and swamp the CMB channels.
    """
    n_band = cov.shape[-1]
    diag = jnp.diagonal(cov, axis1=-2, axis2=-1)  # (..., n_band)
    eye = jnp.broadcast_to(jnp.eye(n_band), cov.shape)
    return cov + ridge * diag[..., :, None] * eye


def _ilc_weights_masked(cov: jax.Array, m: jax.Array, ridge: float) -> jax.Array:
    """ILC weights over the active channels of a band, shape ``(..., n_band)``.

    ``m`` is a ``(..., n_band)`` float 0/1 mask. Equals the solve over the active block alone,
    ``w_A = (C_AA + ridge·diag(C_AA))⁻¹ 1 / norm``, with weight 0 elsewhere. The system keeps
    the full ``n_band`` shape so that the mask can be traced: the whitened matrix becomes
    ``(m⊗m)·C̃ + diag(1−m)``, which decouples the inactive rows.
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
    """Smooth a real map ``x (npix,)`` with a Gaussian of FWHM ``fwhm_arcmin`` (via spin-0 alm)."""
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
    """Which channels enter each needlet band, shape ``(J, n_band)``, float 0/1.

    Channel ``ν`` enters band ``j`` when ``B_ν(ℓ_hi) / B_c(ℓ_hi) >= threshold`` at the band's
    upper edge ``ℓ_hi``, which caps the deconvolution factor ``B_c/B_ν`` at ``1/threshold``. With
    Gaussian beams and the default common beam, the finest channel enters every band.

    The mask is exact at any beam but wrapped in ``stop_gradient``: derivatives hold the channel
    membership fixed. It is ``jnp``, so the beams may be traced.
    """
    nb = np.asarray(needlet_bands)
    n_j = nb.shape[0]
    # Upper support edge per band, from the static windows.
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
    """Spatially constant weights per needlet band, shape ``(J, n_band)``.

    The covariance is ``C_j = β_j β_jᵀ / npix``, or ``(β_j w) β_jᵀ / Σw`` with a per-pixel
    ``cov_weight`` ``w (npix,)``. Channels with ``active[j] = 0`` get weight exactly 0
    (:func:`_ilc_weights_masked`).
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
#: Largest localization patch (60 deg); a band that needs more gets global weights.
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

    ``1 / (g ⋆ ρ²)(0)``, with ``g`` the normalized Gaussian patch and ``ρ`` the angular
    correlation function of the needlet coefficients. For a patch much wider than the needlet
    this tends to ``σ²/2`` of the modes of the whole sky (``fwhm_arcmin=None``): half the
    patch's effective area, because the cleaned pixel sits at the peak of the patch weight.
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
    large-scale bands need large patches. ``min_modes`` enlarges each band's patch from
    ``fwhm_arcmin`` until it holds that many; a band that would need more than 60 deg is not
    localized. With ``min_modes=None`` every band uses ``fwhm_arcmin``, and a warning names the
    bands predicted to lose more than 10%. Returns ``None`` when ``fwhm_arcmin`` is ``None``.

    Localized weights minimize the local variance: in clean regions they trade lower noise for
    more foreground residual than global weights, so compare total errors.
    """
    if fwhm_arcmin is None:
        if min_modes is not None:
            raise ValueError("localization_min_modes needs localization_fwhm_arcmin.")
        return None
    fwhm = float(fwhm_arcmin)
    # The patches are static settings: evaluate them eagerly even inside a trace.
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
    """Per-pixel weights from a Gaussian-localized covariance, shape ``(J, n_band, npix)``.

    ``C_j(p)_{bb'} = smooth(β_{j,b}·β_{j,b'})`` with a Gaussian of FWHM
    ``localization_fwhm_arcmin``: one value, or one per needlet band with ``None`` for global
    weights (:func:`band_localization`). All ``n_band²`` products are smoothed, so the shapes do
    not depend on the active channels and the beams may be traced.
    """
    n_j, n_band, npix = beta.shape
    fwhms = _per_band(localization_fwhm_arcmin, n_j)

    ws = []
    for j in range(n_j):
        if fwhms[j] is None:
            w = _global_weights(beta[j : j + 1], ridge, active[j : j + 1])[0]
            ws.append(jnp.broadcast_to(w[:, None], (n_band, npix)))
            continue

        def smooth(x, fwhm=fwhms[j]):
            return _gaussian_smooth_map(x, fwhm, lmax=lmax, nside=nside, n_iter=n_iter)

        bj = beta[j]  # (n_band, npix)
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
    """Output of :func:`nilc_clean` and :func:`augr.cmilc.cmilc_clean`.

    Attributes
    ----------
    cleaned_b_alm
        Cleaned B-mode alm at the common resolution, shape ``(Nlm,)``.
    weights
        ILC weights: ``(J, n_band)`` (global) or ``(J, n_band, npix)`` (localized).
    needlet_bands
        Cosine-needlet windows, shape ``(J, lmax+1)``.
    beam_fwhm_arcmin, common_fwhm_arcmin
        Per-band input beam FWHMs and the common-resolution FWHM [arcmin].
    lmax, nside, n_iter
        Transform configuration, reused by the projections.
    cleaned_e_alm, weights_e
        Cleaned E-mode alm and its weights, from an independent E-mode ILC. ``None`` unless
        the cleaner ran with ``clean_e=True``.
    beam_shape_p
        Per-band beam shape exponents (``None`` → Gaussian).
    needlet_batch
        ``batch`` of :func:`needlet_beta` used by the projections.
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
        """Apply the stored weights to Q/U maps ``(n_band, 2, npix)`` → cleaned B alm.

        The maps must have the same band beams as the cleaned data. Foreground-only, noise-only
        and CMB-only inputs give the residual, the post-NILC noise and the signal transfer.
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
        """E-mode version of :meth:`project`: stored E weights → cleaned E alm.

        Raises ``ValueError`` unless the cleaner ran with ``clean_e=True``.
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
        """Cleaned Q/U map ``(2, npix)`` at the common resolution ``B_c``.

        The map is beam-convolved: an estimator acting on it must multiply its signal ``C_ℓ``
        priors by ``B_c²``. Raises ``ValueError`` unless the cleaner ran with ``clean_e=True``.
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
        Per-band beam FWHM [arcmin], length ``n_band``; may be traced.
    beam_shape_p
        Per-band beam shape exponent (:func:`augr.instrument.beam_bl`); ``None`` → Gaussian.
    lmax, nside
        Transform band limit and HEALPix resolution.
    needlet_peaks
        Peak multipoles of the cosine needlets (default :func:`default_needlet_peaks`).
    localization_fwhm_arcmin
        ``None`` (default) → one weight per channel and needlet band over the whole sky;
        a finite FWHM → per-pixel weights from a Gaussian-localized covariance.
    localization_min_modes
        Smallest number of independent needlet modes a localization patch may hold
        (:func:`band_localization`): each band's patch is enlarged until it does, and a band
        needing more than 60 deg gets global weights. ``None`` (default) uses
        ``localization_fwhm_arcmin`` in every band, with a warning where that is too small.
    common_fwhm_arcmin
        Gaussian FWHM all bands are brought to (default: the smallest band FWHM).
    n_iter
        ``map2alm`` Jacobi iterations.
    ridge
        Covariance regularization, as a fraction of each channel's own variance. It matters
        only when a needlet band's empirical covariance is rank-deficient.
    beam_band_limit
        A channel enters a needlet band only where ``B_ν/B_c >= beam_band_limit`` at the
        band's upper edge, capping the deconvolution factor at ``1/beam_band_limit``.
    clean_e
        Also run an independent ILC on the E modes, which :meth:`NILCResult.cleaned_qu` and
        :meth:`NILCResult.project_e` need. Roughly doubles the cost.
    needlet_batch
        Chunk size of the needlet transforms (:func:`needlet_beta`); ``None`` → no chunking.
    cov_weight
        Optional per-pixel weight ``(npix,)`` on the covariance the weights are fitted to
        (``None`` → every pixel equally). Pass the analysis mask to fit the weights on the
        analysed sky; they still apply everywhere. Global weights only: raises
        ``NotImplementedError`` when ``localization_fwhm_arcmin`` is set.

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
