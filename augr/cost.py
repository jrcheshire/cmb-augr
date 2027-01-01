"""Differentiable convex cost model and budget penalty for design optimization.

More detectors, a lower NET and a finer beam always lower sigma(r), so an unconstrained
design descent runs to the boundary. A cost with a budget gives it an interior optimum.

Usage:
    cost = CostModel()
    c = cost.total_cost(aperture_m=1.5, n_det_total=12000.0, mission_years=5.0)
    pen = budget_penalty(c, budget=1000.0, weight=1e-3)
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from augr.telescope import beam_fwhm_arcmin


@dataclass(frozen=True)
class CostModel:
    """Convex cost model [$M]: ``base + a_aperture * D**p_aperture + b_detector * N + c_year * T``.

    ``D`` is the aperture [m], ``N`` the total detector count and ``T`` the mission duration
    [yr]. Jointly convex in the three for ``p_aperture >= 1`` and non-negative coefficients.

    The defaults are illustrative placeholders that total about $1B at 1.4 m, 12000
    detectors and 5 yr. Replace them with a real cost relation before reading anything into
    an optimal design.
    """

    a_aperture: float = 204.0  # $M per m**p_aperture
    p_aperture: float = 2.0  # >= 1 for convexity
    b_detector: float = 2.92e-2  # $M per detector
    c_year: float = 50.0  # $M per year
    base: float = 0.0  # fixed bus / integration cost [$M]

    def total_cost(self, aperture_m, n_det_total, mission_years):
        """Total mission cost [$M]; differentiable in all arguments."""
        aperture_m = jnp.asarray(aperture_m)
        n_det_total = jnp.asarray(n_det_total)
        mission_years = jnp.asarray(mission_years)
        return (
            self.base
            + self.a_aperture * aperture_m**self.p_aperture
            + self.b_detector * n_det_total
            + self.c_year * mission_years
        )


def budget_penalty(cost, budget, weight: float = 1.0):
    """One-sided soft budget penalty ``weight * max(cost - budget, 0)**2``.

    Zero below the budget, with a continuous first derivative at it. Add it to an objective
    that is minimized.

    Args:
        cost:   Realized cost [$M].
        budget: Budget cap [$M].
        weight: Stiffness, in objective units per ($M)^2.

    Returns:
        Scalar penalty in the units of the objective.
    """
    over = jnp.maximum(jnp.asarray(cost) - budget, 0.0)
    return weight * over**2


def total_error_r(sigma_r, delta_r, *, bias_w: float = 1.0):
    """Total error on r, ``sqrt(sigma_r^2 + bias_w * delta_r^2)``.

    Increases with both the statistical error and the size of the bias. A penalty on the ratio
    ``|delta_r| / sigma_r`` does not: a design could satisfy it by enlarging sigma(r).

    Args:
        sigma_r:  Marginalized sigma(r).
        delta_r:  Bias on r; only its square enters.
        bias_w:   Dimensionless weight of the bias; 1 is the standard quadrature sum.

    Returns:
        Total 1-sigma error on r, in the units of ``sigma_r``.
    """
    sigma = jnp.asarray(sigma_r)
    dr = jnp.asarray(delta_r)
    return jnp.sqrt(sigma**2 + bias_w * dr**2)


def aperture_from_fwhm(fwhm_arcmin, nu_ghz: float, illumination_factor: float = 1.22):
    """Aperture diameter [m] implied by a diffraction-limited beam FWHM.

    The inverse of :func:`augr.telescope.beam_fwhm_arcmin`; differentiable in
    ``fwhm_arcmin``.

    Args:
        fwhm_arcmin: Beam FWHM [arcmin] (scalar or array).
        nu_ghz:      Band frequency [GHz].
        illumination_factor: Multiplier on lambda/D (1.22 for an Airy disk); must equal the
                     one that set the FWHM.

    Returns:
        Aperture diameter [m], same shape as ``fwhm_arcmin``.
    """
    k = beam_fwhm_arcmin(nu_ghz, 1.0, illumination_factor)  # FWHM at D = 1 m
    return k / jnp.asarray(fwhm_arcmin)
