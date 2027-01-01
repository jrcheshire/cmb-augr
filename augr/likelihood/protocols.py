"""Protocols of the likelihood layer and the :class:`BinnedSpectra` carrier.

The Protocols are structural: any object with the right methods qualifies. Traced state is held in
``eqx.Module`` classes, whose arrays are differentiable pytree leaves; static configuration stays
in frozen dataclasses.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import equinox as eqx
import jax

from augr.likelihood.ordering import SpectrumLayout, spectra_to_matrices


class BinnedSpectra(eqx.Module):
    """Binned cross-spectra with the layout needed to interpret them.

    ``cl`` is the flat ``(n_data,)`` vector, spectrum slowest and bin fastest, and is the traced
    leaf. ``layout`` is static.
    """

    cl: jax.Array
    layout: SpectrumLayout = eqx.field(static=True)

    def as_vector(self) -> jax.Array:
        """Flat data vector ``(n_data,)``."""
        return self.cl

    def as_bin_matrices(self) -> jax.Array:
        """Per-bin symmetric matrices ``(n_field, n_field, n_bins)``."""
        return spectra_to_matrices(self.cl, self.layout)


@runtime_checkable
class SpectrumModel(Protocol):
    """Forward model: full constrained parameter vector to predicted :class:`BinnedSpectra`."""

    @property
    def parameter_names(self) -> list[str]: ...

    def predict(self, params: jax.Array) -> BinnedSpectra: ...


@runtime_checkable
class Likelihood(Protocol):
    """Predicted :class:`BinnedSpectra` to scalar log-likelihood.

    Implementations hold the data and covariance; only the prediction varies per call.
    """

    def log_prob(self, prediction: BinnedSpectra) -> jax.Array: ...


@runtime_checkable
class Prior(Protocol):
    """Constrained free-parameter vector ``(n_free,)`` to scalar log-prior density."""

    def log_prob(self, free_params: jax.Array) -> jax.Array: ...


class SignalSpectrumModel:
    """Wrap a ``SignalModel`` as a :class:`SpectrumModel`.

    Needs only ``freq_pairs``, ``n_bins``, ``parameter_names`` and ``data_vector(params)``.
    """

    def __init__(self, signal_model) -> None:
        self._signal = signal_model
        self._layout = SpectrumLayout.from_freq_pairs(signal_model.freq_pairs, signal_model.n_bins)

    @property
    def parameter_names(self) -> list[str]:
        """Names and order of the full parameter vector."""
        return self._signal.parameter_names

    @property
    def layout(self) -> SpectrumLayout:
        """The :class:`SpectrumLayout` of the predictions."""
        return self._layout

    def predict(self, params: jax.Array) -> BinnedSpectra:
        """Binned spectra at the full parameter vector ``params``."""
        return BinnedSpectra(cl=self._signal.data_vector(params), layout=self._layout)
