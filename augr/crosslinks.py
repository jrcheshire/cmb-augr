"""crosslinks.py - Year-averaged spin coefficients h_k(n_hat) for L2 scans.

h_k = <exp(-i k psi)> over the hits in a pixel, with psi the angle of the
scan direction from north. h_1, h_2, h_4 set the B-mode bias from
differential pointing, gain, and ellipticity (Wallis et al. 2017,
arXiv:1604.02290, Eqs. 20-22). Propagation to the bias is not implemented.

For an L2 satellite (anti-sun direction circling the ecliptic yearly, spin
axis precessing around it at ``precession_angle_deg``, boresight around the
spin axis at ``spin_angle_deg``), h_k depends only on ecliptic colatitude:

    h_k(theta_ecl) = (i)^k * <cos(k A)>_w
    w(theta_S) = sin(theta_S) / sqrt(D_prec * D_spin)
    cos A = (cos(theta_S) - cos(theta_ecl) cos(spin)) / (sin(theta_ecl) sin(spin))
    D_prec = sin(prec)^2 - cos(theta_S)^2
    D_spin = (sin(theta_S) sin(spin))^2 - (cos(theta_ecl) - cos(theta_S) cos(spin))^2

theta_S is the spin-axis colatitude and A the angle at the boresight in the
spherical triangle (ecliptic pole, spin axis, boresight). D_prec vanishes at
the precession turning points and D_spin where the spin circle is tangent
to the target parallel; these 1/sqrt singularities are integrable. The
substitution u = cos(theta_S) = u_m + u_a cos(s) absorbs them, so a uniform
grid in s converges with O(100) points and stays differentiable.
Derivation: scripts/falcons_validation/derivation_and_lit_search.md.

This is the ergodic limit, valid when the year, precession, and spin
frequencies are incommensurate. Commensurate choices deviate by a few
percent in the bulk and up to ~30% near the ecliptic poles. Agrees with
Falcons.jl (https://github.com/yusuke-takase/Falcons.jl) to 0.008 absolute
in the bulk for k in {1, 2, 4} at precession 45 deg, spin 50 deg.

Conventions:

* Angles follow Wallis 2017: spin = boresight-to-spin-axis half-angle,
  precession = spin-axis-to-antisun half-angle. Takase 2025 / Falcons.jl
  name them the other way around (alpha = precession, beta = spin).
* The phase (+i)^k matches the sign of psi in Falcons.jl. Take the complex
  conjugate for psi measured east of north; |h_k|^2 is unaffected.
* Maps are for the boresight; focal-plane offsets and a rotating half-wave
  plate are not modelled.
"""

from __future__ import annotations

import healpy as hp
import jax.numpy as jnp
import numpy as np

__all__ = ["h_k_map", "pack_cos_sin", "yearavg_depth_1d", "yearavg_h_k_1d"]


_ALLOWED_COORDS = ("G", "E", "C")
_DEFAULT_N_QUAD = 200


def _yearavg_quadrature_kernel(
    theta_ecl: jnp.ndarray,
    spin_rad: jnp.ndarray,
    prec_rad: jnp.ndarray,
    n_quad: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Chebyshev-substituted quadrature pieces for year-averaged scan integrals.

    Shared by ``yearavg_h_k_1d`` and ``yearavg_depth_1d``. Integrates over
    ``u = cos(theta_S)`` in [u_min, u_max], the precession band intersected
    with the spherical-triangle bound, using u = u_m + u_a cos(s) and
    midpoints in s (see the module docstring for the weight).

    Args:
        theta_ecl: Ecliptic colatitude(s) in radians; jnp array.
        spin_rad:  Boresight-to-spin-axis half-angle in radians.
        prec_rad:  Spin-axis-to-antisun half-angle in radians.
        n_quad:    Number of quadrature points.

    Returns:
        u_a: ``(...,)`` half-width of the u range, (u_max - u_min) / 2.
        sin_s: ``(n_quad,)`` sin(s) factors from du = -u_a sin(s) ds.
        safe_sqrt: ``(..., n_quad)`` sqrt(D_prec * D_spin), with the product
            floored at 1e-300.
        cos_A: ``(..., n_quad)`` cosine of the triangle angle at the
            boresight, clipped to [-1, 1].
        valid: ``(...,)`` bool, True where u_max > u_min (surveyed).
    """
    cos_te = jnp.cos(theta_ecl)
    sin_te = jnp.sin(theta_ecl)
    cos_b = jnp.cos(spin_rad)
    sin_b = jnp.sin(spin_rad)
    sin_a = jnp.sin(prec_rad)

    # Support endpoints in u = cos(theta_S):
    #   precession bound: theta_S in [pi/2 - prec, pi/2 + prec] -> u in [-sin_a, +sin_a]
    #   triangle bound:   |theta_ecl - spin| <= theta_S <= theta_ecl + spin
    #                     -> u in [cos(theta_ecl + spin), cos|theta_ecl - spin|]
    u_alpha_lo = -sin_a
    u_alpha_hi = sin_a
    u_beta_lo = jnp.cos(theta_ecl + spin_rad)
    u_beta_hi = jnp.cos(jnp.abs(theta_ecl - spin_rad))
    u_min = jnp.maximum(u_alpha_lo, u_beta_lo)
    u_max = jnp.minimum(u_alpha_hi, u_beta_hi)

    u_m = 0.5 * (u_min + u_max)
    u_a = 0.5 * (u_max - u_min)

    s = (jnp.arange(n_quad, dtype=jnp.float64) + 0.5) * jnp.pi / n_quad
    sin_s = jnp.sin(s)

    u = u_m[..., None] + u_a[..., None] * jnp.cos(s)
    sin_ts_sq = jnp.maximum(1.0 - u * u, 0.0)

    cos_te_b = cos_te[..., None]
    sin_te_b = sin_te[..., None]

    D_prec = sin_a * sin_a - u * u
    D_spin = sin_ts_sq * sin_b * sin_b - (cos_te_b - u * cos_b) ** 2

    # The clip absorbs rounding at the support edges, where |cos A| = 1.
    cos_A = (u - cos_te_b * cos_b) / (sin_te_b * sin_b)
    cos_A = jnp.clip(cos_A, -1.0, 1.0)

    safe_sqrt = jnp.sqrt(jnp.maximum(D_prec * D_spin, 1e-300))
    valid = u_max > u_min
    return u_a, sin_s, safe_sqrt, cos_A, valid


def yearavg_h_k_1d(
    theta_ecl: jnp.ndarray,
    spin_angle_deg: float = 50.0,
    precession_angle_deg: float = 45.0,
    k: int = 2,
    n_quad: int = _DEFAULT_N_QUAD,
) -> jnp.ndarray:
    """Year-averaged ergodic h_k at the given ecliptic colatitudes.

    JAX-differentiable in ``theta_ecl``, ``spin_angle_deg``, and
    ``precession_angle_deg``.

    Args:
        theta_ecl: Ecliptic colatitude(s) in radians. Scalar or array.
        spin_angle_deg: Boresight-to-spin-axis half-angle (Wallis
            convention; beta in Takase / Falcons.jl).
        precession_angle_deg: Spin-axis-to-antisun half-angle (Wallis
            convention; alpha in Takase / Falcons.jl).
        k: Spin order (positive integer; typically 1, 2, or 4).
        n_quad: Number of quadrature points. 200 converges to ~1e-4
            absolute on standard configs; raise for extreme angles.

    Returns:
        ``jnp.complex128`` array, same shape as ``theta_ecl``; ``NaN + 0j``
        where the scan never reaches.

    Raises:
        ValueError: if ``k`` is not a positive integer.
    """
    if not isinstance(k, (int, np.integer)) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")

    spin_rad = jnp.radians(spin_angle_deg)
    prec_rad = jnp.radians(precession_angle_deg)
    theta_ecl = jnp.asarray(theta_ecl, dtype=jnp.float64)

    _, sin_s, safe_sqrt, cos_A, valid = _yearavg_quadrature_kernel(
        theta_ecl, spin_rad, prec_rad, n_quad,
    )

    # The constant factors u_a and ds cancel in the ratio.
    den_int = sin_s / safe_sqrt
    num_int = jnp.cos(k * jnp.arccos(cos_A)) * den_int

    avg_cos_kA = jnp.sum(num_int, axis=-1) / jnp.sum(den_int, axis=-1)
    h_k = ((1j) ** k) * avg_cos_kA

    h_k = jnp.where(valid, h_k, jnp.nan + 0j)
    return h_k.astype(jnp.complex128)


def yearavg_depth_1d(
    theta_ecl: jnp.ndarray,
    spin_angle_deg: float = 50.0,
    precession_angle_deg: float = 45.0,
    n_quad: int = _DEFAULT_N_QUAD,
) -> jnp.ndarray:
    """Year-averaged ergodic scan depth at the given ecliptic colatitudes.

    Time per solid angle in arbitrary units: the integral of the weight w in
    the module docstring. JAX-differentiable in ``theta_ecl``,
    ``spin_angle_deg``, and ``precession_angle_deg``.

    Args:
        theta_ecl: Ecliptic *colatitude(s)* in radians,
            ``pi/2 - radians(ecl_lat_deg)``.
        spin_angle_deg: Boresight-to-spin-axis half-angle (Wallis
            convention; beta in Takase / Falcons.jl).
        precession_angle_deg: Spin-axis-to-antisun half-angle.
        n_quad: Number of quadrature points. 200 converges to ~1e-4
            relative on standard configs.

    Returns:
        ``jnp.float64`` array, same shape as ``theta_ecl``; 0 where the scan
        never reaches (``yearavg_h_k_1d`` returns NaN there).
    """
    spin_rad = jnp.radians(spin_angle_deg)
    prec_rad = jnp.radians(precession_angle_deg)
    theta_ecl = jnp.asarray(theta_ecl, dtype=jnp.float64)

    u_a, sin_s, safe_sqrt, _, valid = _yearavg_quadrature_kernel(
        theta_ecl, spin_rad, prec_rad, n_quad,
    )

    # The constant step pi/n_quad is dropped; the result is relative.
    den_int = sin_s / safe_sqrt
    density = u_a * jnp.sum(den_int, axis=-1)
    return jnp.where(valid, density, 0.0).astype(jnp.float64)


def h_k_map(
    nside: int,
    spin_angle_deg: float = 50.0,
    precession_angle_deg: float = 45.0,
    k: int = 2,
    coord: str = "G",
    n_quad: int = _DEFAULT_N_QUAD,
) -> jnp.ndarray:
    """HEALPix complex map of year-averaged h_k for an L2 scan.

    Companion to ``augr.hit_maps.l2_hit_map``, with the same angle
    convention and coordinate frames.

    Args:
        nside: HEALPix nside (power of 2).
        spin_angle_deg: Boresight-to-spin-axis half-angle (Wallis
            convention, opposite naming to Takase / Falcons.jl).
        precession_angle_deg: Spin-axis-to-antisun half-angle.
        k: Spin order (positive integer; standard set is 1, 2, 4).
        coord: Output coordinate frame. "G" (galactic), "E" (ecliptic), or
            "C" (celestial / J2000).
        n_quad: Number of quadrature points.

    Returns:
        ``jnp.complex128`` map of length ``12 * nside**2`` (RING ordering);
        ``NaN + 0j`` at unobserved pixels.
    """
    if coord not in _ALLOWED_COORDS:
        raise ValueError(f"coord={coord!r} not in {_ALLOWED_COORDS}")

    npix = hp.nside2npix(nside)
    theta, phi = hp.pix2ang(nside, np.arange(npix))

    if coord == "E":
        theta_ecl = theta
    else:
        rot = hp.Rotator(coord=[coord, "E"])
        theta_ecl, _ = rot(theta, phi)

    return yearavg_h_k_1d(
        jnp.asarray(theta_ecl),
        spin_angle_deg=spin_angle_deg,
        precession_angle_deg=precession_angle_deg,
        k=k,
        n_quad=n_quad,
    )


def pack_cos_sin(
    cos_map: np.ndarray | jnp.ndarray,
    sin_map: np.ndarray | jnp.ndarray,
) -> jnp.ndarray:
    """Combine real maps into h_k = <cos(k psi)> - i <sin(k psi)>.

    Converts the real pair of Takase 2025 (Sec. 4.2 / App. A.2) to the
    complex convention of ``h_k_map``.

    Args:
        cos_map: HEALPix map of <cos(k psi)> per pixel.
        sin_map: HEALPix map of <sin(k psi)> per pixel, same shape.

    Returns:
        ``jnp.complex128`` HEALPix map of h_k.

    Raises:
        ValueError: if ``cos_map`` and ``sin_map`` shapes differ.
    """
    cm = jnp.asarray(cos_map)
    sm = jnp.asarray(sin_map)
    if cm.shape != sm.shape:
        raise ValueError(
            f"cos_map shape {cm.shape} != sin_map shape {sm.shape}"
        )
    return (cm - 1j * sm).astype(jnp.complex128)
