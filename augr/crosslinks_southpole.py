"""crosslinks_southpole.py - h_k for South Pole / BICEP-Keck scan strategy.

At lat = -90 deg the year-averaged crosslink coefficient

    h_k = <exp(-i k alpha)>_hits,

with alpha the polarization angle on the sky, reduces to a weighted sum
over the telescope deck angles. It does not depend on RA. For a single
detector, declination and focal-plane offset change only its phase, so
|h_k| is set by the deck schedule. Derivation:
``scripts/southpole_derivation/01_geometry.md``.

Same spin formalism as ``augr.crosslinks`` (L2 satellites). Deck angle
increases clockwise as seen on the projected boresight (the BICEP/Keck
chi2alpha convention).
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from augr._chi2alpha import chi2alpha

__all__ = [
    "BA_DECK_ANGLES_8",
    "h_k_boresight",
    "h_k_map_southpole",
    "h_k_offaxis",
    "southpole_field_mask",
]


# BICEP Array CMB schedule: 8 equally used deck angles, 45 deg apart. The sum
# over evenly spaced decks vanishes unless k is a multiple of 8, so h_k = 0 for
# k = 1..7, which covers the contaminating spin moments of Wallis 2017.
BA_DECK_ANGLES_8 = (23.0, 68.0, 113.0, 158.0, 203.0, 248.0, 293.0, 338.0)


def h_k_boresight(
    deck_deg: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    chi_deg: float = 0.0,
    k: int = 2,
) -> jnp.ndarray:
    """Year-averaged h_k at the boresight for a discrete deck distribution.

    h_k = sum_d w_d exp(-i k alpha_d),  alpha_d = -90 + chi + deck_d [deg].

    JAX-differentiable in ``deck_deg``, ``weights``, and ``chi_deg``.

    Args:
        deck_deg: 1-D array of deck angles in degrees.
        weights: integration-time weights, same shape as ``deck_deg``;
            normalized internally. Default uniform.
        chi_deg: detector polarization angle in degrees; a global phase on
            h_k.
        k: spin order (positive integer; 1, 2, 4 enter Wallis 2017
            Eqs. 20-22).

    Returns:
        ``jnp.complex128`` scalar h_k.

    Raises:
        ValueError: if ``k`` is not a positive integer.
    """
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    deck = jnp.asarray(deck_deg, dtype=jnp.float64)
    if weights is None:
        w = jnp.ones_like(deck) / deck.size
    else:
        w = jnp.asarray(weights, dtype=jnp.float64)
        w = w / w.sum()

    alpha_rad = jnp.deg2rad(-90.0 + chi_deg + deck)
    return jnp.sum(w * jnp.exp(-1j * k * alpha_rad)).astype(jnp.complex128)


def _validate_k(k: int) -> None:
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def h_k_offaxis(
    dec_deg: jnp.ndarray,
    deck_deg: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    r_deg: float = 0.0,
    theta_fp_deg: float = 0.0,
    chi_deg: float = 0.0,
    k: int = 2,
) -> jnp.ndarray:
    """Year-averaged h_k for an off-axis detector at one or more declinations.

    h_k(dec) = sum_d w_d exp(-i k alpha(dec, deck_d, r, theta_fp, chi)), with
    alpha from ``augr._chi2alpha.chi2alpha``.

    JAX-differentiable in all array and angle arguments for ``r_deg`` > 0. At
    ``r_deg`` = 0 use ``h_k_boresight`` for gradients: the off-axis branch is
    singular there.

    Args:
        dec_deg: declination(s) in degrees, scalar or array.
        deck_deg: 1-D array of deck angles in degrees.
        weights: integration-time weights, same shape as ``deck_deg``;
            normalized internally. Default uniform.
        r_deg: angular distance of the detector from the boresight (deg).
        theta_fp_deg: focal-plane bearing of the detector (deg).
        chi_deg: detector polarization angle (deg).
        k: spin order (positive integer).

    Returns:
        ``jnp.complex128`` array of shape ``dec_deg.shape``.
    """
    _validate_k(k)

    dec = jnp.asarray(dec_deg, dtype=jnp.float64)
    deck = jnp.asarray(deck_deg, dtype=jnp.float64)
    if weights is None:
        w = jnp.ones_like(deck) / deck.size
    else:
        w = jnp.asarray(weights, dtype=jnp.float64)
        w = w / w.sum()

    # dec (..., 1) against deck (n_deck,) -> alpha (..., n_deck).
    dec_b = dec[..., None]
    deck_b = jnp.broadcast_to(deck, dec_b.shape[:-1] + deck.shape)
    alpha_deg = chi2alpha(
        ra=jnp.zeros_like(dec_b),  # alpha does not depend on ra
        dec=dec_b,
        r=r_deg,
        theta=theta_fp_deg,
        chi=chi_deg,
        thetaref=deck_b,
    )
    alpha_rad = jnp.deg2rad(alpha_deg)
    integrand = jnp.exp(-1j * k * alpha_rad)
    return jnp.sum(w * integrand, axis=-1).astype(jnp.complex128)


def h_k_map_southpole(
    ra_grid_deg: jnp.ndarray,
    dec_grid_deg: jnp.ndarray,
    deck_deg: jnp.ndarray,
    weights: jnp.ndarray | None = None,
    r_deg: float = 0.0,
    theta_fp_deg: float = 0.0,
    chi_deg: float = 0.0,
    k: int = 2,
) -> jnp.ndarray:
    """2-D flat-sky h_k map for a single detector, constant along RA.

    Args:
        ra_grid_deg: 1-D array of RA pixel centers (deg).
        dec_grid_deg: 1-D array of Dec pixel centers (deg).
        deck_deg, weights, r_deg, theta_fp_deg, chi_deg, k: see
            ``h_k_offaxis``.

    Returns:
        ``jnp.complex128`` array of shape ``(n_ra, n_dec)``.
    """
    ra = jnp.asarray(ra_grid_deg, dtype=jnp.float64)
    h_k_dec = h_k_offaxis(
        dec_grid_deg, deck_deg, weights=weights,
        r_deg=r_deg, theta_fp_deg=theta_fp_deg, chi_deg=chi_deg, k=k,
    )  # shape (n_dec,)
    return jnp.broadcast_to(h_k_dec[None, :], (ra.shape[0], *h_k_dec.shape)).astype(jnp.complex128)


def southpole_field_mask(
    ra_grid_deg: jnp.ndarray,
    dec_grid_deg: jnp.ndarray,
    ra_min: float = -60.0,
    ra_max: float = 60.0,
    dec_min: float = -73.0,
    dec_max: float = -38.0,
) -> jnp.ndarray:
    """Boolean field mask, shape ``(n_ra, n_dec)``, True inside the bounds [deg].

    Defaults are the BICEP CMB field. Bounds are inclusive and RA is not
    wrapped, so ``ra_grid_deg`` must use the same branch as the bounds.
    """
    ra = jnp.asarray(ra_grid_deg, dtype=jnp.float64)
    dec = jnp.asarray(dec_grid_deg, dtype=jnp.float64)
    ra_in = (ra >= ra_min) & (ra <= ra_max)
    dec_in = (dec >= dec_min) & (dec <= dec_max)
    return ra_in[:, None] & dec_in[None, :]
