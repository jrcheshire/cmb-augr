"""bandpass.py — Per-band instrument bandpass representation.

A ``Bandpass`` is a frequency grid plus response weights. The same object
feeds the simulated foreground sky (``pysm3.Sky.get_emission`` weights, in
``compsep_sims``) and the color-corrected SEDs that cMILC deprojects
(``units.color_correct``), so the two agree.

``weights`` is the raw response; the Rayleigh-Jeans power normalization is
applied by PySM and by ``units.color_correct``.

Band averages are differentiable in the band center for every constructor
that takes one, and in the fractional bandwidth for ``smooth_tophat``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

# Default quadrature sizes. PySM evaluates a full map at every top-hat grid point.
# NET grid in telescope.py keeps its own (denser) n_quad=512 — unrelated path.
N_QUAD_TOPHAT = 16
N_QUAD_SMOOTH = 64

# Relative half-extent of the smooth_tophat grid (xi in [1-W, 1+W]). Fixed, so the
# band edges move through the weights and frac_bw gradients stay smooth.
SMOOTH_GRID_HALF_WIDTH = 0.5


@dataclass(frozen=True)
class Bandpass:
    """A per-band frequency response.

    Attributes:
        nu_ghz: Frequency grid [GHz], shape ``(n_quad,)``. A single point is
            the monochromatic (delta-function) limit.
        weights: Response on ``nu_ghz``, shape ``(n_quad,)``, unnormalized.
        nu_center_ghz: Nominal band center [GHz] (scalar; may be a JAX tracer).
    """

    nu_ghz: jax.Array
    weights: jax.Array
    nu_center_ghz: jax.Array | float

    @property
    def is_monochromatic(self) -> bool:
        """True for a single-point (delta-function) grid."""
        return self.nu_ghz.shape[0] == 1

    @classmethod
    def monochromatic(cls, nu_center_ghz: jax.Array | float) -> Bandpass:
        """Delta-function bandpass at ``nu_center_ghz`` [GHz]."""
        nu = jnp.atleast_1d(jnp.asarray(nu_center_ghz, dtype=float))
        return cls(nu_ghz=nu, weights=jnp.ones_like(nu), nu_center_ghz=nu_center_ghz)

    @classmethod
    def tophat(
        cls,
        nu_center_ghz: jax.Array | float,
        fractional_bandwidth: float,
        n_quad: int = N_QUAD_TOPHAT,
    ) -> Bandpass:
        """Uniform top-hat over ``[nu_c(1 - f/2), nu_c(1 + f/2)]``.

        Same band edges as ``telescope.photon_noise_net``.
        ``fractional_bandwidth <= 0`` returns the monochromatic limit; it must be
        a Python float. Differentiable in ``nu_center_ghz``.
        """
        if fractional_bandwidth <= 0.0:
            return cls.monochromatic(nu_center_ghz)
        half = 0.5 * fractional_bandwidth
        xi = jnp.linspace(1.0 - half, 1.0 + half, n_quad)
        nu = jnp.asarray(nu_center_ghz, dtype=float) * xi
        return cls(nu_ghz=nu, weights=jnp.ones(n_quad), nu_center_ghz=nu_center_ghz)

    @classmethod
    def smooth_tophat(
        cls,
        nu_center_ghz: jax.Array | float,
        fractional_bandwidth: jax.Array | float,
        *,
        edge_softness: float = 0.05,
        n_quad: int = N_QUAD_SMOOTH,
        grid_half_width: float = SMOOTH_GRID_HALF_WIDTH,
    ) -> Bandpass:
        """Smooth-edged top-hat, differentiable in center and bandwidth.

        The relative grid ``xi = linspace(1 - W, 1 + W, n_quad)``, with
        ``W = grid_half_width``, is static and ``nu = nu_center * xi``. The band
        edges enter only through sigmoid weights of width
        ``edge_softness * fractional_bandwidth``, so no grid point crosses a hard
        cutoff. ``W`` must exceed ``fractional_bandwidth / 2`` by a few edge
        widths.
        """
        xi = jnp.linspace(1.0 - grid_half_width, 1.0 + grid_half_width, n_quad)
        half = 0.5 * fractional_bandwidth
        s = edge_softness * fractional_bandwidth
        weights = jax.nn.sigmoid((xi - (1.0 - half)) / s) * jax.nn.sigmoid(((1.0 + half) - xi) / s)
        nu = jnp.asarray(nu_center_ghz, dtype=float) * xi
        return cls(nu_ghz=nu, weights=weights, nu_center_ghz=nu_center_ghz)

    @classmethod
    def from_profile(
        cls,
        nu_ghz: jax.Array,
        weights: jax.Array,
        nu_center_ghz: jax.Array | float | None = None,
    ) -> Bandpass:
        """Measured or asymmetric profile on a grid in GHz.

        ``nu_center_ghz`` defaults to the weighted mean over grid points.
        """
        nu = jnp.asarray(nu_ghz, dtype=float)
        w = jnp.asarray(weights, dtype=float)
        if nu_center_ghz is None:
            nu_center_ghz = jnp.sum(nu * w) / jnp.sum(w)
        return cls(nu_ghz=nu, weights=w, nu_center_ghz=nu_center_ghz)
