"""Polarization angle on the sky in the BICEP/Keck ``chi2alpha`` convention.

JAX implementation of the BICEP/Keck ``chi2alpha`` routine. alpha does not
depend on ``ra``. For a detector at the boresight (r = 0) it reduces to

    alpha = -90 + chi + thetaref

(derivation in ``scripts/southpole_derivation/01_geometry.md``).
"""
from __future__ import annotations

import jax.numpy as jnp

__all__ = ["chi2alpha"]


def _reckon(lat1: jnp.ndarray, lon1: jnp.ndarray, dist: jnp.ndarray,
            bearing: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Great-circle destination from a starting point. All inputs in radians."""
    sin_lat1, cos_lat1 = jnp.sin(lat1), jnp.cos(lat1)
    sin_d, cos_d = jnp.sin(dist), jnp.cos(dist)
    sin_b, cos_b = jnp.sin(bearing), jnp.cos(bearing)
    sin_lat2 = sin_lat1 * cos_d + cos_lat1 * sin_d * cos_b
    lat2 = jnp.arcsin(jnp.clip(sin_lat2, -1.0, 1.0))
    lon2 = lon1 + jnp.arctan2(sin_b * sin_d * cos_lat1,
                              cos_d - sin_lat1 * sin_lat2)
    return lat2, lon2


def _azimuth(lat1: jnp.ndarray, lon1: jnp.ndarray,
             lat2: jnp.ndarray, lon2: jnp.ndarray) -> jnp.ndarray:
    """Great-circle initial bearing from point 1 to point 2 (radians)."""
    dlon = lon2 - lon1
    cos_lat2 = jnp.cos(lat2)
    return jnp.arctan2(
        jnp.sin(dlon) * cos_lat2,
        jnp.cos(lat1) * jnp.sin(lat2)
        - jnp.sin(lat1) * cos_lat2 * jnp.cos(dlon),
    )


def chi2alpha(
    ra: jnp.ndarray,
    dec: jnp.ndarray,
    r: jnp.ndarray,
    theta: jnp.ndarray,
    chi: jnp.ndarray,
    thetaref: jnp.ndarray,
) -> jnp.ndarray:
    """Polarization angle on sky, in degrees, wrapped to ``[-180, 180)``.

    All inputs in degrees; they broadcast to a common shape. The r = 0 limit
    is a separate branch because the off-axis bearing is undefined there; for
    the same reason gradients in ``dec``, ``r``, and ``theta`` need r > 0.

    Args:
        ra, dec: boresight pointing.
        r: angular distance of the detector from the boresight.
        theta: bearing of the detector within the focal plane.
        chi: polarization-sensitive direction relative to ``thetaref``.
        thetaref: reference direction for ``chi``. The deck angle enters
            here: a deck rotation of Delta adds Delta for all detectors.
            Positive is clockwise on the projected boresight.
    """
    ra_r = jnp.deg2rad(ra)
    dec_r = jnp.deg2rad(dec)
    r_r = jnp.deg2rad(r)
    bearing_r = jnp.deg2rad(theta - 90.0)

    dec_bol_r, ra_bol_r = _reckon(dec_r, ra_r, r_r, bearing_r)
    az_deg = jnp.rad2deg(_azimuth(dec_bol_r, ra_bol_r, dec_r, ra_r))

    alpha_off = az_deg - 180.0 + chi
    alpha_zero = -90.0 + theta + chi
    alpha = jnp.where(r == 0.0, alpha_zero, alpha_off)

    alpha = alpha + thetaref - theta

    return (alpha + 180.0) % 360.0 - 180.0
