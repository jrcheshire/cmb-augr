"""Conversions between the flat data vector and per-bin matrices.

The binned cross-spectrum vector has length ``n_data = n_spec * n_bins``, spectrum slowest and bin
fastest. Spectra follow ``SignalModel.freq_pairs``, the row-major upper triangle ``i <= j``. The
Hamimeche-Lewis likelihood needs symmetric ``(n_field, n_field)`` matrices per bin. Both
conversions use the explicit pair list, so another spectrum order needs only a
:class:`SpectrumLayout` that carries it.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class SpectrumLayout:
    """Layout of a binned cross-spectrum data vector; frozen and hashable, so usable as static.

    Attributes
    ----------
    pair_idx
        Field pair ``(i, j)``, ``i <= j``, of each spectrum in data-vector order.
    n_field
        Number of fields ``M``; all ``M (M + 1) / 2`` pairs must be present.
    n_bins
        Number of bandpower bins.
    """

    pair_idx: tuple[tuple[int, int], ...]
    n_field: int
    n_bins: int

    def __post_init__(self) -> None:
        m = self.n_field
        expected = m * (m + 1) // 2
        if self.n_spec != expected:
            raise ValueError(
                f"n_spec = {self.n_spec} inconsistent with n_field = {m}: "
                f"expected M*(M+1)/2 = {expected} unique cross-spectra."
            )
        for i, j in self.pair_idx:
            if not (0 <= i <= j < m):
                raise ValueError(
                    f"pair {(i, j)} out of range or not canonical (need 0 <= i <= j < {m})."
                )

    @property
    def n_spec(self) -> int:
        """Number of cross-spectra."""
        return len(self.pair_idx)

    @property
    def n_data(self) -> int:
        """Length of the flat data vector, ``n_spec * n_bins``."""
        return self.n_spec * self.n_bins

    @classmethod
    def from_freq_pairs(cls, freq_pairs: list[tuple[int, int]], n_bins: int) -> SpectrumLayout:
        """Build from ``SignalModel.freq_pairs``; ``n_field`` is the largest channel index + 1."""
        pairs = tuple((int(i), int(j)) for i, j in freq_pairs)
        if not pairs:
            raise ValueError("freq_pairs is empty.")
        n_field = max(max(i, j) for i, j in pairs) + 1
        return cls(pair_idx=pairs, n_field=n_field, n_bins=int(n_bins))


def spectra_to_matrices(vec: jax.Array, layout: SpectrumLayout) -> jax.Array:
    """Flat vector ``(n_data,)`` to symmetric matrices ``(n_field, n_field, n_bins)``."""
    cl2d = vec.reshape(layout.n_spec, layout.n_bins)
    m, n_bins = layout.n_field, layout.n_bins
    c = jnp.zeros((m, m, n_bins), dtype=vec.dtype)
    for s, (i, j) in enumerate(layout.pair_idx):
        c = c.at[i, j].set(cl2d[s])
        if i != j:
            c = c.at[j, i].set(cl2d[s])
    return c


def matrices_to_spectra(mats: jax.Array, layout: SpectrumLayout) -> jax.Array:
    """Matrices ``(n_field, n_field, n_bins)`` to the flat vector ``(n_data,)``.

    Inverse of :func:`spectra_to_matrices`; reads only the ``(i, j)`` entries in ``pair_idx``.
    """
    rows = [mats[i, j] for (i, j) in layout.pair_idx]
    return jnp.stack(rows, axis=0).reshape(-1)
