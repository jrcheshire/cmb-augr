"""Standardized design vector ``z`` for a horn-packed focal plane.

:class:`PackingDesignSpec` maps a flat ``z`` to the design dict consumed by
:func:`augr.eig.physical_design_objective`, with ``z = 0`` at the fiducial design:

- area fractions: softmax over per-group logits with one reference group held fixed, so
  they sum to 1 and ``n_groups - 1`` are free;
- f-number: a sigmoid into ``[f_min, f_max]``, smooth but with vanishing gradient at the
  limits;
- aperture and mission duration: ``xi = xi_fid * exp(z)``, always positive.

The focal-plane diameter (total area) is fixed. ``n_dim`` and ``knob_labels`` match the
interface of :class:`augr.active_subspace.DesignSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np


def _sigmoid(x):
    return 0.5 * (jnp.tanh(0.5 * x) + 1.0)


@dataclass(frozen=True)
class PackingDesignSpec:
    """Fiducial horn-packing design and the map from ``z`` to the design dict.

    Attributes:
        freqs_per_group: Per-group frequency tuples [GHz] (1 or 2 bands each), e.g.
            ``((20.,), (35.,), (80., 115.), (160., 225.), (315., 440.), (615.,))``.
        frac_fid:        Fiducial focal-plane area fractions, ``(n_groups,)``, summing to 1.
        aperture_fid:    Fiducial aperture [m].
        f_number_fid:    Fiducial focal ratio, strictly inside ``f_bounds``.
        years_fid:       Fiducial mission duration [yr].
        fp_diameter_m:   Fixed usable focal-plane diameter [m].
        f_bounds:        ``(f_min, f_max)``.
        ref_group:       Index of the group whose logit is held fixed.
        eta_total:       Total efficiency, for the caller to pass to the objective.
    """

    freqs_per_group: tuple[tuple[float, ...], ...]
    frac_fid: np.ndarray
    aperture_fid: float
    f_number_fid: float
    years_fid: float
    fp_diameter_m: float
    f_bounds: tuple[float, float] = (1.4, 3.0)
    ref_group: int = 0
    eta_total: float = 0.5

    def __post_init__(self):
        f = np.asarray(self.frac_fid, dtype=float)
        if f.ndim != 1 or f.size != len(self.freqs_per_group):
            raise ValueError("frac_fid must be 1-D with one entry per pixel group.")
        if not np.isclose(f.sum(), 1.0):
            raise ValueError(f"frac_fid must sum to 1, got {f.sum():.6f}.")
        f_lo, f_hi = self.f_bounds
        if not (f_lo < self.f_number_fid < f_hi):
            raise ValueError(
                f"f_number_fid {self.f_number_fid} must lie strictly inside {self.f_bounds}."
            )
        if not (0 <= self.ref_group < f.size):
            raise ValueError(
                f"ref_group {self.ref_group} out of range for {f.size} groups."
            )
        object.__setattr__(self, "frac_fid", f)

    @property
    def n_groups(self) -> int:
        """Number of pixel groups."""
        return len(self.freqs_per_group)

    @property
    def n_dim(self) -> int:
        """Length of ``z``: free allocation logits, aperture, f-number, mission years."""
        return (self.n_groups - 1) + 3

    @property
    def free_groups(self) -> tuple[int, ...]:
        """Indices of the groups whose allocation logit is free."""
        return tuple(g for g in range(self.n_groups) if g != self.ref_group)

    @property
    def knob_labels(self) -> tuple[str, ...]:
        """One label per component of ``z``, in order."""
        def _lab(g: int) -> str:
            return "+".join(f"{f:.0f}" for f in self.freqs_per_group[g])

        alloc = tuple(f"alloc@{_lab(g)}" for g in self.free_groups)
        return (*alloc, "aperture", "f_number", "mission_years")

    @property
    def _f_z0(self) -> float:
        """Offset that puts ``f_number_fid`` at ``z_f = 0`` (inverse sigmoid)."""
        f_lo, f_hi = self.f_bounds
        u = (self.f_number_fid - f_lo) / (f_hi - f_lo)
        return float(np.log(u / (1.0 - u)))

    def design_pytree(self, z) -> dict:
        """``z`` -> ``{aperture_m, f_number, area_fractions, mission_years}``; differentiable.

        ``z`` layout: ``[free allocation logits (n_groups - 1), log aperture, z_f,
        log mission_years]``.
        """
        z = jnp.asarray(z)
        n_alloc = self.n_groups - 1
        z_alloc = z[:n_alloc]
        z_ap, z_f, z_yr = z[n_alloc], z[n_alloc + 1], z[n_alloc + 2]

        # softmax(log p) = p when sum(p) = 1, so z = 0 gives frac_fid.
        logits = jnp.log(jnp.asarray(self.frac_fid))
        logits = logits.at[jnp.asarray(self.free_groups)].add(z_alloc)
        fracs = jax.nn.softmax(logits)

        f_lo, f_hi = self.f_bounds
        f_number = f_lo + (f_hi - f_lo) * _sigmoid(z_f + self._f_z0)
        aperture = self.aperture_fid * jnp.exp(z_ap)
        years = self.years_fid * jnp.exp(z_yr)
        return {
            "aperture_m": aperture,
            "f_number": f_number,
            "area_fractions": fracs,
            "mission_years": years,
        }

    @property
    def freqs_flat(self) -> tuple[float, ...]:
        """Channel frequencies [GHz] in flattened-group order (that of ``design_to_channels``)."""
        return tuple(float(f) for grp in self.freqs_per_group for f in grp)
