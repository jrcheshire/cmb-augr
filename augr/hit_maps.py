"""hit_maps.py - HEALPix hit-map generator for L2 scan strategies.

Lifts the year-averaged scan depth of ``augr.crosslinks.yearavg_depth_1d``
onto a HEALPix grid in galactic, ecliptic, or celestial coordinates, for
component-separation simulators (e.g. BROOM) that scale pixel noise by
1 / sqrt(N_hit).
"""

from __future__ import annotations

import healpy as hp
import jax.numpy as jnp
import numpy as np

from augr.crosslinks import yearavg_depth_1d

__all__ = ["l2_hit_map", "mean_pixel_rescale_factor"]


_ALLOWED_COORDS = ("G", "E", "C")


def l2_hit_map(
    nside: int,
    spin_angle_deg: float = 50.0,
    precession_angle_deg: float = 45.0,
    coord: str = "G",
) -> np.ndarray:
    """HEALPix hit map for an L2-spinning satellite.

    Year-averaged ergodic scan depth, a function of ecliptic colatitude only
    (:func:`augr.crosslinks.yearavg_depth_1d`). Averaging over the year
    smooths the sharp Deep Field ring at theta_ecl ~ |beta - alpha| (Maris et
    al. 2006, Sec. 2) into a broader peak. One map describes the boresight;
    feedhorn offsets, which shift the ring by ~1 deg, are not modelled.

    Example (alpha, beta): (50, 45) LiteBIRD-like; (85, 7.5) Planck-like.

    Args:
        nside: HEALPix nside (power of 2).
        spin_angle_deg: alpha, boresight-to-spin-axis angle (deg).
        precession_angle_deg: beta, spin-axis-to-antisun angle (deg).
        coord: Output coordinate frame. "G" (galactic), "E" (ecliptic),
               or "C" (celestial / equatorial J2000).

    Returns:
        Float64 array of length 12 * nside**2 (RING ordering): relative
        integration time in arbitrary units, 0 where unsurveyed. See
        :func:`mean_pixel_rescale_factor` for the normalization.
    """
    if coord not in _ALLOWED_COORDS:
        raise ValueError(
            f"coord={coord!r} not in {_ALLOWED_COORDS}"
        )

    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))

    if coord == "E":
        theta_ecl = theta
    else:
        rot = hp.Rotator(coord=[coord, "E"])
        theta_ecl, _ = rot(theta, phi)

    return np.array(yearavg_depth_1d(
        jnp.asarray(theta_ecl),
        spin_angle_deg=spin_angle_deg,
        precession_angle_deg=precession_angle_deg,
    ))


def mean_pixel_rescale_factor(hits: np.ndarray) -> float:
    """Factor relating best-pixel depth to sky-average depth, in noise amplitude.

    BROOM normalizes a hit map to max = 1 and gives pixel p the noise variance
    sigma^2 / h_norm(p), so its ``depth_P`` describes the best pixel. Divide
    ``depth_P`` by this factor when the instrument spec quotes a sky-average
    depth (as the LiteBIRD PTEP sensitivities do): the mean noise variance
    over surveyed pixels then matches the spec.

    Args:
        hits: HEALPix hit map (any normalization). Unsurveyed pixels must be
              exactly zero; they are excluded from the average.

    Returns:
        sqrt(max(H) * mean_surveyed(1/H)), >= 1. About 2 for the default scan
        (alpha=50, beta=45); it depends on nside through max(H).

    Raises:
        ValueError: if all pixels are unsurveyed (hits == 0).
    """
    h = np.asarray(hits, dtype=float)
    surveyed = h > 0
    if not np.any(surveyed):
        raise ValueError("hits has no surveyed pixels (all zero)")
    h_max = float(h[surveyed].max())
    mean_inv = float(np.mean(h_max / h[surveyed]))
    return float(np.sqrt(mean_inv))
