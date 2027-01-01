"""noise_sims.py: anisotropic noise maps for map-based component separation.

* :func:`noise_maps`: white noise, independent per pixel; needs no SHT.
* :func:`correlated_noise_maps`: ``N_ℓ = w_inv · (1 + (ℓ_knee/ℓ)^α)``, the
  :func:`augr.instrument.noise_nl` convention, drawn in harmonic space up to ``lmax``.

The per-pixel variance is ``(w_inv / Ω_pix) · hit_weight(p)²``, with ``Ω_pix = 4π / N_pix`` and
the mean of ``hit_weight²`` over surveyed pixels (hits > 0) equal to 1. So ``w_inv`` [μK²·sr]
is the noise power averaged over the surveyed sky, and the best pixels are deeper.
Unsurveyed pixels get zero noise and must be masked in any spectrum estimate.

Both draws are differentiable in the noise parameters at a fixed ``key`` and hit map (common
random numbers). The noise is not beam-deconvolved; the cleaner does that.

With non-uniform hits and 1/f, ``N_ℓ`` is approximate: multiplying a correlated field by the
hit envelope convolves its spectrum. It is exact for uniform hits. Q and U are independent
and isotropic, so scan-synchronous structure and cross-linking are not modelled.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .sht import _m_zero_mask, alm_size, almxfl, synthesis


def hit_weight(hit_map: jax.Array) -> jax.Array:
    """Per-pixel noise-amplitude weight from a hit map, ``mean_surveyed(w²) = 1``.

    ``w(p) = sqrt[ (1/H(p)) / mean_surveyed(1/H) ]`` where ``H > 0``, else 0. Independent of the
    normalization of ``H``.

    Parameters
    ----------
    hit_map
        Relative exposure or hit count per pixel, shape ``(npix,)``, non-negative.

    Returns
    -------
    Dimensionless weight, shape ``(npix,)``.
    """
    H = jnp.asarray(hit_map)
    surveyed = H > 0
    inv = jnp.where(surveyed, 1.0 / jnp.where(surveyed, H, 1.0), 0.0)
    n_surveyed = jnp.sum(surveyed)
    mean_inv = jnp.sum(inv) / n_surveyed
    return jnp.where(surveyed, jnp.sqrt(inv / mean_inv), 0.0)


def noise_map(hit_map: jax.Array, w_inv: jax.Array, key: jax.Array) -> jax.Array:
    """Single-channel anisotropic white-noise map [μK], differentiable in ``w_inv``.

    Parameters
    ----------
    hit_map
        Relative exposure per pixel, shape ``(npix,)``.
    w_inv
        White-noise power [μK²·sr] (scalar), e.g. from
        :func:`augr.instrument.white_noise_power`.
    key
        JAX PRNG key.

    Returns
    -------
    Noise map [μK], shape ``(npix,)``; 0 on unsurveyed pixels.
    """
    H = jnp.asarray(hit_map)
    npix = H.shape[-1]
    omega_pix = 4.0 * jnp.pi / npix
    z = jax.random.normal(key, (npix,), dtype=H.dtype)
    return jnp.sqrt(w_inv / omega_pix) * hit_weight(H) * z


def noise_maps(hit_map: jax.Array, w_inv: jax.Array, key: jax.Array) -> jax.Array:
    """Per-band anisotropic white-noise maps [μK], differentiable in ``w_inv``.

    Parameters
    ----------
    hit_map
        Relative exposure per pixel, shared by all bands, shape ``(npix,)``.
    w_inv
        Per-band white-noise power [μK²·sr], shape ``(n_band,)``.
    key
        JAX PRNG key, split into one independent key per band.

    Returns
    -------
    Noise maps [μK], shape ``(n_band, npix)``; 0 on unsurveyed pixels.
    """
    H = jnp.asarray(hit_map)
    w_inv = jnp.atleast_1d(jnp.asarray(w_inv))
    n_band = w_inv.shape[0]
    npix = H.shape[-1]
    omega_pix = 4.0 * jnp.pi / npix
    keys = jax.random.split(key, n_band)
    z = jax.vmap(lambda k: jax.random.normal(k, (npix,), dtype=H.dtype))(keys)
    return jnp.sqrt(w_inv[:, None] / omega_pix) * hit_weight(H)[None, :] * z


# ---------------------------------------------------------------------------
# correlated (white + 1/f) anisotropic noise, drawn in harmonic space
# ---------------------------------------------------------------------------


def one_over_f_factor(ells: jax.Array, knee_ell: jax.Array, alpha_knee: jax.Array) -> jax.Array:
    """1/f factor ``(ℓ_knee/ℓ)^α``, the same as in :func:`augr.instrument.noise_nl`.

    0 where ``knee_ell <= 0`` or ``ℓ = 0``, so ``N_ℓ = w_inv · (1 + factor)`` is white there.
    """
    return jnp.where(
        (knee_ell > 0) & (ells > 0),
        (knee_ell / jnp.maximum(ells, 1.0)) ** alpha_knee,
        0.0,
    )


def _unit_white_alm(key: jax.Array, lmax: int) -> jax.Array:
    """Unit-power Gaussian alm (``⟨C_ℓ⟩ = 1``), healpy triangular packing, shape ``(Nlm,)``.

    ``a_{ℓ0}`` is real ``N(0, 1)`` and ``a_{ℓ,m>0} = (x + iy)/√2`` with ``x, y ~ N(0, 1)``, as in
    ``healpy.synalm``.
    """
    nlm = alm_size(int(lmax))
    is_m0 = jnp.asarray(_m_zero_mask(int(lmax)))
    key_re, key_im = jax.random.split(key)
    re = jax.random.normal(key_re, (nlm,))
    im = jax.random.normal(key_im, (nlm,))
    return jnp.where(is_m0, re.astype(jnp.complex128), (re + 1j * im) / jnp.sqrt(2.0))


def correlated_noise_maps(
    hit_map: jax.Array,
    w_inv: jax.Array,
    knee_ell: jax.Array,
    alpha_knee: jax.Array,
    key: jax.Array,
    *,
    lmax: int,
    nside: int,
) -> jax.Array:
    """Per-band anisotropic noise maps with a 1/f tilt [μK].

    Drawn as ``hit_weight(H) · synthesis(sqrt(N_ℓ) · ξ)``, with ``ξ`` a unit-power Gaussian alm and
    ``N_ℓ = w_inv · (1 + (ℓ_knee/ℓ)^α)``. Differentiable in ``w_inv``, ``knee_ell`` and
    ``alpha_knee``. At ``knee_ell = 0`` the angular spectrum is that of :func:`noise_maps` up to
    ``lmax``, but the pixel realization differs.

    Parameters
    ----------
    hit_map
        Relative exposure per pixel, shared by all bands, shape ``(npix,)``.
    w_inv
        Per-band polarization white-noise power [μK²·sr], shape ``(n_band,)``.
    knee_ell, alpha_knee
        Per-band 1/f knee multipole and slope; scalars broadcast to all bands.
        ``knee_ell = 0`` disables the 1/f term for that band.
    key
        JAX PRNG key, split into one independent key per band.
    lmax
        Band limit of the draw (see :func:`augr.sht.band_limit`).
    nside
        HEALPix resolution; must satisfy ``12·nside² == hit_map.shape[-1]``.

    Returns
    -------
    Noise maps [μK], shape ``(n_band, npix)``; 0 on unsurveyed pixels.
    """
    H = jnp.asarray(hit_map)
    w_inv = jnp.atleast_1d(jnp.asarray(w_inv))
    n_band = w_inv.shape[0]
    knee_ell = jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(knee_ell, dtype=float)), (n_band,))
    alpha_knee = jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(alpha_knee, dtype=float)), (n_band,))

    ells = jnp.arange(int(lmax) + 1, dtype=float)
    hw = hit_weight(H)
    keys = jax.random.split(key, n_band)

    out = []
    for b in range(n_band):
        nl = w_inv[b] * (1.0 + one_over_f_factor(ells, knee_ell[b], alpha_knee[b]))
        xi = _unit_white_alm(keys[b], int(lmax))
        alm = almxfl(xi, jnp.sqrt(nl), int(lmax))
        n_corr = synthesis(alm[None, :], 0, int(lmax), int(nside))[0]
        out.append(hw * n_corr)
    return jnp.stack(out, axis=0)
