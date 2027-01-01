"""Grouped focal-plane allocation -> per-band beams and white noise.

A differentiable map from per-group logits to the ``(beams, w_inv)`` consumed by
:mod:`augr.compsep_sims`, at fixed aperture and fixed focal-plane budget. Channels are
partitioned into frequency groups; the detector ratios within a group are frozen at the
reference instrument's, and only the group totals vary:

    n_det_b(logits) = n_det_baseline_b · softmax(logits)_g(b) / φ_g(b)

where ``φ_g`` is the group's baseline fraction of the conserved budget, so
``logits = log φ`` returns the reference instrument. The budget is set by ``constraint``:

- ``"area"``: total focal-plane area. A pixel's area scales as ``1/ν²`` (feedhorn
  diameter ∝ λ), so ``φ_g ∝ Σ_{b∈g} n_det_b/ν_b²``.
- ``"detectors"``: total detector count, ``φ_g ∝ Σ_{b∈g} n_det_b``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .instrument import Instrument, white_noise_power_continuous
from .telescope import beam_fwhm_arcmin

_CONSTRAINTS = ("area", "detectors")


def _group_index_for_freqs(
    freqs_ghz: tuple[float, ...],
    groups: tuple[tuple[float, ...], ...],
    *,
    atol: float = 1e-6,
) -> np.ndarray:
    """Group index of each channel, matching frequencies [GHz] by value to ``atol``.

    Raises ``ValueError`` unless every channel is in exactly one group and no group is empty.
    """
    gidx = np.full(len(freqs_ghz), -1, dtype=np.int64)
    for ci, nu in enumerate(freqs_ghz):
        hits = [gi for gi, gfreqs in enumerate(groups) if any(abs(nu - f) < atol for f in gfreqs)]
        if len(hits) == 0:
            raise ValueError(f"channel frequency {nu} GHz is not in any group.")
        if len(hits) > 1:
            raise ValueError(f"channel frequency {nu} GHz matches multiple groups {hits}.")
        gidx[ci] = hits[0]
    empty = [gi for gi in range(len(groups)) if not np.any(gidx == gi)]
    if empty:
        raise ValueError(f"groups {empty} matched no instrument channels.")
    return gidx


@dataclass(frozen=True)
class GroupedAllocation:
    """Logit-independent pieces of a grouped focal-plane allocation.

    Attributes
    ----------
    freqs_ghz
        Channel center frequencies [GHz], length ``n_chan``.
    group_index
        Group index ``0..n_groups-1`` per channel, shape ``(n_chan,)``.
    n_det_baseline
        Reference per-channel detector counts, shape ``(n_chan,)``.
    net, eta
        Per-channel NET [μK√s] and total efficiency, shape ``(n_chan,)``.
    knee_ell, alpha_knee
        Per-channel 1/f knee multipole and slope, shape ``(n_chan,)``, from the reference
        channels. :func:`band_params` does not return them: pass them to
        :func:`augr.compsep_sims.assemble_band_maps` to include 1/f noise.
    group_fraction_baseline
        Baseline group fraction ``φ_g`` of the conserved budget, shape ``(n_groups,)``.
    baseline_logits
        ``log φ_g``; as ``group_logits`` it recovers the reference instrument.
    mission_years, f_sky
        Integration time [years] and the sky fraction it covers.
    constraint
        ``"area"`` or ``"detectors"`` (which budget is conserved).
    """

    freqs_ghz: tuple[float, ...]
    group_index: jnp.ndarray
    n_det_baseline: jnp.ndarray
    net: jnp.ndarray
    eta: jnp.ndarray
    knee_ell: jnp.ndarray
    alpha_knee: jnp.ndarray
    group_fraction_baseline: jnp.ndarray
    baseline_logits: jnp.ndarray
    mission_years: float
    f_sky: float
    constraint: str

    @property
    def n_groups(self) -> int:
        """Number of frequency groups."""
        return int(self.group_fraction_baseline.shape[0])

    @property
    def n_chan(self) -> int:
        """Number of channels."""
        return len(self.freqs_ghz)

    def n_det(self, group_logits: jax.Array) -> jax.Array:
        """Per-channel detector counts for a length-``n_groups`` logit vector; differentiable."""
        frac = jax.nn.softmax(group_logits)
        multiplier = frac / self.group_fraction_baseline  # per group
        return self.n_det_baseline * multiplier[self.group_index]


def grouped_allocation(
    instrument: Instrument,
    groups: tuple[tuple[float, ...], ...],
    *,
    constraint: str = "area",
) -> GroupedAllocation:
    """Build a :class:`GroupedAllocation` from a reference instrument and grouping.

    Parameters
    ----------
    instrument
        Reference design (e.g. ``config.pico_like()``).
    groups
        Frequency groups as a sequence of GHz tuples, matched to channel frequencies by
        value. Every channel must fall in exactly one group.
    constraint
        Conserved budget: ``"area"`` (band weight ``n_det/ν²``) or ``"detectors"`` (band
        weight ``n_det``).
    """
    if constraint not in _CONSTRAINTS:
        raise ValueError(f"constraint must be one of {_CONSTRAINTS}, got {constraint!r}.")

    freqs = tuple(float(ch.nu_ghz) for ch in instrument.channels)
    gidx = _group_index_for_freqs(freqs, tuple(tuple(g) for g in groups))

    n_det_base = jnp.array([float(ch.n_detectors) for ch in instrument.channels])
    net = jnp.array([float(ch.net_per_detector) for ch in instrument.channels])
    eta = jnp.array([float(ch.efficiency.total) for ch in instrument.channels])
    knee_ell = jnp.array([float(ch.knee_ell) for ch in instrument.channels])
    alpha_knee = jnp.array([float(ch.alpha_knee) for ch in instrument.channels])
    nu = jnp.array(freqs)

    # Area ∝ n_det · cell_area ∝ n_det/ν².
    band_weight = n_det_base / nu**2 if constraint == "area" else n_det_base

    n_groups = len(groups)
    gidx_j = jnp.asarray(gidx)
    group_weight = jnp.zeros(n_groups).at[gidx_j].add(band_weight)
    group_fraction = group_weight / jnp.sum(group_weight)

    return GroupedAllocation(
        freqs_ghz=freqs,
        group_index=gidx_j,
        n_det_baseline=n_det_base,
        net=net,
        eta=eta,
        knee_ell=knee_ell,
        alpha_knee=alpha_knee,
        group_fraction_baseline=group_fraction,
        baseline_logits=jnp.log(group_fraction),
        mission_years=float(instrument.mission_duration_years),
        f_sky=float(instrument.f_sky),
        constraint=constraint,
    )


def band_params(
    alloc: GroupedAllocation,
    group_logits: jax.Array,
    aperture_m,
    *,
    illumination_factor: float = 1.22,
) -> tuple[tuple[float, ...], jax.Array, jax.Array]:
    """Allocation logits and aperture -> ``(freqs_ghz, beams_arcmin, w_inv)``.

    Differentiable in ``group_logits`` and ``aperture_m``.

    Parameters
    ----------
    alloc
        Allocation from :func:`grouped_allocation`.
    group_logits
        Length-``n_groups`` logit vector.
    aperture_m
        Primary mirror diameter [m]; sets every band's beam.
    illumination_factor
        ``FWHM = factor · λ/D`` (1.22 for the Airy disk).

    Returns
    -------
    Frequencies [GHz] as a static tuple, and beam FWHM [arcmin] and polarization
    white-noise power ``w_inv`` [μK²·sr] (no beam) as arrays of shape ``(n_chan,)``.
    """
    n_det = alloc.n_det(group_logits)
    beams = jnp.stack(
        [beam_fwhm_arcmin(nu, aperture_m, illumination_factor) for nu in alloc.freqs_ghz]
    )
    w_inv = white_noise_power_continuous(
        alloc.net, n_det, alloc.eta, alloc.mission_years, alloc.f_sky
    )
    return alloc.freqs_ghz, beams, w_inv
