"""``jax.vmap`` wrappers for one-parameter sweeps of sigma(r).

``sigma_r_over_*`` map one positional argument of :func:`augr.optimize.sigma_r_from_channels`
(``n_det``, ``net``, ``beam``, ``eta``) or :func:`augr.optimize.sigma_r_from_design`
(``aperture``, ``f_number``, ``fp_diameter``, ``area_fractions``) along its leading axis; the
other positional arguments are held fixed. :func:`vmap_channels` and :func:`vmap_design`
build the same callables with keyword arguments bound.

Keyword arguments must be bound through those two functions. ``jax.vmap`` maps every keyword
argument given at call time along its leading axis, so a scalar raises and an array is swept
together with the chosen parameter.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax

from augr.optimize import sigma_r_from_channels, sigma_r_from_design

# Required positional arguments of sigma_r_from_channels (through ctx) and
# sigma_r_from_design (through freqs_per_group).
_N_POS_CHANNELS = 5
_N_POS_DESIGN = 6

_CHANNEL_AXES: dict[str, int] = {"n_det": 0, "net": 1, "beam": 2, "eta": 3}
_DESIGN_AXES: dict[str, int] = {
    "aperture_m": 0,
    "f_number": 1,
    "fp_diameter_m": 2,
    "area_fractions": 3,
}


def _in_axes(n_args: int, swept_idx: int) -> tuple:
    axes: list[int | None] = [None] * n_args
    axes[swept_idx] = 0
    return tuple(axes)


def vmap_channels(axis: str, **bound_kwargs) -> Callable:
    """``jax.vmap`` of :func:`sigma_r_from_channels` over one positional argument.

    Parameters
    ----------
    axis
        One of ``"n_det"``, ``"net"``, ``"beam"``, ``"eta"``.
    **bound_kwargs
        Keyword arguments of :func:`sigma_r_from_channels` held fixed over the sweep.

    Examples
    --------
    >>> f = vmap_channels("n_det", f_sky=0.6)
    >>> result = f(n_det_grid, net, beam, eta, ctx)
    """
    if axis not in _CHANNEL_AXES:
        raise ValueError(
            f"axis must be one of {sorted(_CHANNEL_AXES)}; got {axis!r}"
        )
    fn = partial(sigma_r_from_channels, **bound_kwargs) if bound_kwargs else sigma_r_from_channels
    return jax.vmap(
        fn,
        in_axes=_in_axes(_N_POS_CHANNELS, _CHANNEL_AXES[axis]),
    )


def vmap_design(axis: str, **bound_kwargs) -> Callable:
    """``jax.vmap`` of :func:`sigma_r_from_design` over one positional argument.

    Parameters
    ----------
    axis
        One of ``"aperture_m"``, ``"f_number"``, ``"fp_diameter_m"``,
        ``"area_fractions"``.
    **bound_kwargs
        Keyword arguments of :func:`sigma_r_from_design` held fixed over the sweep.

    Examples
    --------
    >>> f = vmap_design("aperture_m", net_override=net, eta_total=eta)
    >>> sigmas = f(jnp.linspace(1.0, 5.0, 9), f_num, fp_diam, area_frac,
    ...            ctx, freqs_per_group)
    """
    if axis not in _DESIGN_AXES:
        raise ValueError(
            f"axis must be one of {sorted(_DESIGN_AXES)}; got {axis!r}"
        )
    fn = partial(sigma_r_from_design, **bound_kwargs) if bound_kwargs else sigma_r_from_design
    return jax.vmap(
        fn,
        in_axes=_in_axes(_N_POS_DESIGN, _DESIGN_AXES[axis]),
    )


sigma_r_over_n_det = vmap_channels("n_det")
sigma_r_over_net = vmap_channels("net")
sigma_r_over_beam = vmap_channels("beam")
sigma_r_over_eta = vmap_channels("eta")

sigma_r_over_aperture = vmap_design("aperture_m")
sigma_r_over_f_number = vmap_design("f_number")
sigma_r_over_fp_diameter = vmap_design("fp_diameter_m")
sigma_r_over_area_fractions = vmap_design("area_fractions")
