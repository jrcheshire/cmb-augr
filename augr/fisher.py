"""fisher.py -- Fisher matrix, parameter constraints and parameter bias.

    F_{αβ} = Σ_b  J_bᵀ Σ_b⁻¹ J_b  +  P,    P_{αα} = 1/σ_prior,α²

J_b is the Jacobian of bin b, Σ_b its (n_spec, n_spec) Knox covariance and P
the diagonal Gaussian prior. Marginalized constraint σ_α = √(F⁻¹)_{αα},
conditional constraint 1/√(F_{αα}). Fixed parameters are dropped from F before
inversion.

Two solvers:

- Synthetic bins (independent): Σ_b is the Gaussian 4-point function of the
  channel covariance M_b, Σ_b[(ij),(kl)] = (M_ik M_jl + M_il M_jk)/ν_b, so
  cond(Σ_b) = cond(M_b)², about 1e28 at ℓ = 2 for 21 PICO-like channels.
  Σ_b is therefore never formed; ``_fisher_from_M_blocks`` uses the identity

      J_bᵀ Σ_b⁻¹ J_b = (ν_b/2) Tr[M_b⁻¹ ∂_αM_b M_b⁻¹ ∂_βM_b]

- Measured bandpower windows or an external covariance (coupled bins): a
  prewhitened solve of the full (n_data, n_data) system (``_fisher_from_full``).
"""

from __future__ import annotations

import math
import warnings

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np

from augr.covariance import (
    bandpower_covariance_full_from_noise,
    bandpower_M_blocks,
    bandpower_M_blocks_from_noise,
    bin_mode_counts,
)
from augr.instrument import ARCMIN_TO_RAD, Instrument, white_noise_power
from augr.signal import SignalModel, flatten_params


@jax.jit
def _fisher_from_blocks(J_blocks: jnp.ndarray,
                        cov_blocks: jnp.ndarray) -> jnp.ndarray:
    """F = Σ_b J_bᵀ Σ_b⁻¹ J_b from per-bin Knox covariance blocks.

    Use ``_fisher_from_M_blocks`` whenever M_b is available: with many
    channels cond(Σ_b) = cond(M_b)² exceeds fp64 and F from this solve can come
    out indefinite.

    Each block is whitened by sqrt(diag(Σ_b)) before the solve. The whitening
    cancels algebraically, but without it gradients through the solve are
    dominated by roundoff.

    Args:
        J_blocks:   (n_bins, n_spec, n_free) -- Jacobian reshaped per bin.
        cov_blocks: (n_bins, n_spec, n_spec) -- per-bin Knox covariance.

    Returns:
        (n_free, n_free) Fisher matrix, without priors.
    """
    def _one_bin(carry, inputs):
        J_b, cov_b = inputs
        d = jnp.sqrt(jnp.diag(cov_b))
        inv_d = 1.0 / d
        cov_w = cov_b * (inv_d[:, None] * inv_d[None, :])
        J_w = J_b * inv_d[:, None]
        SinvJ_w = jnp.linalg.solve(cov_w, J_w)
        return carry + J_w.T @ SinvJ_w, None

    n_free = J_blocks.shape[2]
    F, _ = jax.lax.scan(_one_bin, jnp.zeros((n_free, n_free)),
                         (J_blocks, cov_blocks))
    return 0.5 * (F + F.T)


def spectra_to_channel_matrix(x: jnp.ndarray, freq_pairs, n_chan: int) -> jnp.ndarray:
    """Scatter per-spectrum values onto symmetric channel matrices.

    ``x[..., s]`` for ``s`` indexing ``freq_pairs`` (``(i, j)``, ``i <= j``)
    becomes ``X[..., i, j] = X[..., j, i] = x[..., s]``; shape
    ``x.shape[:-1] + (n_chan, n_chan)``.
    """
    i = np.array([p[0] for p in freq_pairs])
    j = np.array([p[1] for p in freq_pairs])
    out = jnp.zeros((*x.shape[:-1], n_chan, n_chan), dtype=x.dtype)
    out = out.at[..., i, j].set(x)
    return out.at[..., j, i].set(x)


def _whitened_sandwich(M_b: jnp.ndarray, X: jnp.ndarray) -> jnp.ndarray:
    """``L^-1 X_k L^-T`` for each symmetric ``X_k``, flattened to (n_k, n_chan²).

    ``L`` is the Cholesky factor of ``M_b`` whitened by ``sqrt(diag(M_b))``
    (the trace below is invariant under that congruence). Then
    ``Tr[M⁻¹ X_a M⁻¹ X_c] = <A_a, A_c>`` for the returned rows ``A``.
    """
    s = 1.0 / jnp.sqrt(jnp.diag(M_b))
    S = s[:, None] * s[None, :]
    L = jnp.linalg.cholesky(M_b * S)

    def one(Xk):
        Y = jax.scipy.linalg.solve_triangular(L, Xk * S, lower=True)
        return jax.scipy.linalg.solve_triangular(L, Y.T, lower=True).ravel()

    return jax.vmap(one)(X)


@jax.jit
def _fisher_from_M_blocks(dM_blocks: jnp.ndarray,
                          M_blocks: jnp.ndarray,
                          nu: jnp.ndarray) -> jnp.ndarray:
    """Per-bin Knox Fisher from the channel covariance, F = Σ_b (ν_b/2) Tr[M⁻¹∂_aM M⁻¹∂_cM].

    Equal to Σ_b J_bᵀ Σ_b⁻¹ J_b with Σ_b the Knox covariance of the unique
    cross-spectra (``covariance._knox_blocks``), but conditioned as cond(M_b)
    and positive semi-definite by construction (a Gram matrix). Differentiable. Matches a
    50-digit evaluation to 1e-5 at ℓ = 2 for 21 PICO-like channels.

    Args:
        dM_blocks: (n_bins, n_free, n_chan, n_chan) -- ∂M_b/∂θ_a, symmetric
                   (``spectra_to_channel_matrix`` of the Jacobian blocks).
        M_blocks:  (n_bins, n_chan, n_chan) -- M_b = S_b + N_b.
        nu:        (n_bins,) -- modes per bin, f_sky × Σ(2ℓ+1).

    Returns:
        (n_free, n_free) Fisher matrix, without priors.
    """
    def one_bin(carry, inputs):
        dM, M_b, nu_b = inputs
        A = _whitened_sandwich(M_b, dM)
        return carry + 0.5 * nu_b * (A @ A.T), None

    n_free = dM_blocks.shape[1]
    F, _ = jax.lax.scan(one_bin, jnp.zeros((n_free, n_free)),
                        (dM_blocks, M_blocks, nu))
    return 0.5 * (F + F.T)


@jax.jit
def _jt_cinv_d_from_M_blocks(dM_blocks: jnp.ndarray,
                             dD_blocks: jnp.ndarray,
                             M_blocks: jnp.ndarray,
                             nu: jnp.ndarray) -> jnp.ndarray:
    """``u = Σ_b J_bᵀ Σ_b⁻¹ ΔD_b`` via ``(ν_b/2) Tr[M⁻¹ ∂_aM M⁻¹ ΔM]``.

    Args:
        dM_blocks: (n_bins, n_free, n_chan, n_chan) -- as in ``_fisher_from_M_blocks``.
        dD_blocks: (n_bins, n_chan, n_chan) -- the residual ΔD_b scattered
                   onto the channel matrix (``spectra_to_channel_matrix``).
        M_blocks, nu: as in ``_fisher_from_M_blocks``.

    Returns:
        (n_free,) -- the bias right-hand side, same conditioning as the Fisher.
    """
    def one_bin(carry, inputs):
        dM, dD, M_b, nu_b = inputs
        A = _whitened_sandwich(M_b, jnp.concatenate([dM, dD[None]], axis=0))
        return carry + 0.5 * nu_b * (A[:-1] @ A[-1]), None

    u, _ = jax.lax.scan(one_bin, jnp.zeros(dM_blocks.shape[1]),
                        (dM_blocks, dD_blocks, M_blocks, nu))
    return u


@jax.jit
def _fisher_from_full(J: jnp.ndarray,
                      cov: jnp.ndarray) -> jnp.ndarray:
    """F = Jᵀ C⁻¹ J for a full (n_data, n_data) covariance (coupled bins).

    The covariance is whitened by sqrt(diag(C)) before the solve, for
    conditioning only.
    """
    d = jnp.sqrt(jnp.diag(cov))
    inv_d = 1.0 / d
    cov_w = cov * (inv_d[:, None] * inv_d[None, :])
    J_w = J * inv_d[:, None]
    F = J_w.T @ jnp.linalg.solve(cov_w, J_w)
    return 0.5 * (F + F.T)


@jax.jit
def _cinv_d_blocks(cov_blocks: jnp.ndarray,
                   dd_blocks: jnp.ndarray) -> jnp.ndarray:
    """Per-bin Σ_b⁻¹ ΔD_b, whitened by sqrt(diag(Σ_b)) before the solve.

    Same conditioning limit as ``_fisher_from_blocks``; use
    ``_jt_cinv_d_from_M_blocks`` whenever M_b is available.

    Args:
        cov_blocks: (n_bins, n_spec, n_spec) -- per-bin Knox covariance.
        dd_blocks:  (n_bins, n_spec)         -- per-bin ΔD residual.

    Returns:
        (n_bins, n_spec) -- per-bin Σ_b⁻¹ ΔD_b.
    """
    def _one_bin(carry, inputs):
        cov_b, dd_b = inputs
        d = jnp.sqrt(jnp.diag(cov_b))
        inv_d = 1.0 / d
        cov_w = cov_b * (inv_d[:, None] * inv_d[None, :])
        dd_w = dd_b * inv_d
        v_w = jnp.linalg.solve(cov_w, dd_w)
        v = v_w * inv_d
        return carry, v

    _, v_blocks = jax.lax.scan(_one_bin, None, (cov_blocks, dd_blocks))
    return v_blocks


@jax.jit
def _cinv_d_full(cov: jnp.ndarray, dd: jnp.ndarray) -> jnp.ndarray:
    """C⁻¹ ΔD for a full covariance, whitened by sqrt(diag(C)) before the solve.

    Args:
        cov: (n_data, n_data) -- full covariance.
        dd:  (n_data,)        -- ΔD residual.

    Returns:
        (n_data,) -- C⁻¹ ΔD.
    """
    d = jnp.sqrt(jnp.diag(cov))
    inv_d = 1.0 / d
    cov_w = cov * (inv_d[:, None] * inv_d[None, :])
    dd_w = dd * inv_d
    return jnp.linalg.solve(cov_w, dd_w) * inv_d


class FisherForecast:
    """Fisher information matrix and parameter constraints.

    Args:
        signal_model:   SignalModel defining the data vector and Jacobian.
        instrument:     Instrument specification (noise and f_sky for the covariance).
        fiducial_params: Fiducial values; must cover signal_model.parameter_names.
        priors:         Parameter name -> 1σ Gaussian prior width; adds 1/σ² to
                        the diagonal of F. Names that are fixed or not in the
                        model are ignored.
        fixed_params:   Names held fixed and excluded from the Fisher matrix.
        external_noise_bb: Optional noise N_ℓ^BB [μK²], shape (n_channels, n_ells)
                        on signal_model.ells, replacing the analytic per-channel
                        noise. Must be beam-deconvolved: the signal side uses raw
                        C_ℓ, so beam-convolved noise makes σ too small wherever
                        B_ℓ² < 1 (see instrument.deconvolve_noise_bb). Required
                        for instruments with requires_external_noise=True and for
                        signal models with a measured bandpower window.
        external_covariance: Optional (n_data, n_data) bandpower covariance,
                        n_data = n_spec × n_bins in data-vector order (e.g. from
                        covariance.mc_bandpower_covariance). Replaces the Knox
                        covariance and lifts the external-noise requirements.
                        Mutually exclusive with external_noise_bb.
    """

    def __init__(self,
                 signal_model: SignalModel,
                 instrument: Instrument,
                 fiducial_params: dict[str, float],
                 priors: dict[str, float] | None = None,
                 fixed_params: list[str] | None = None,
                 external_noise_bb: jnp.ndarray | None = None,
                 external_covariance: jnp.ndarray | None = None):
        self._signal = signal_model
        self._instrument = instrument
        self._fiducial = dict(fiducial_params)
        self._priors = priors or {}
        self._fixed = set(fixed_params or [])

        self._external_covariance = None
        if external_covariance is not None:
            if external_noise_bb is not None:
                raise ValueError(
                    "Pass either external_noise_bb or external_covariance, not "
                    "both: external_covariance already specifies the full "
                    "bandpower covariance.")
            ext_cov = jnp.asarray(external_covariance)
            n_data = len(signal_model.freq_pairs) * signal_model.n_bins
            if ext_cov.shape != (n_data, n_data):
                raise ValueError(
                    f"external_covariance has shape {ext_cov.shape}; expected "
                    f"({n_data}, {n_data}) = (n_spec × n_bins)² to match the "
                    f"flattened data vector.")
            self._external_covariance = ext_cov

        if external_noise_bb is not None:
            external_noise_bb = jnp.asarray(external_noise_bb)
            n_chan = len(instrument.channels)
            n_ells = len(signal_model.ells)
            if external_noise_bb.shape != (n_chan, n_ells):
                raise ValueError(
                    f"external_noise_bb has shape {external_noise_bb.shape}; "
                    f"expected ({n_chan}, {n_ells}) to match the instrument "
                    f"channel count and the SignalModel ell grid.")
        elif self._external_covariance is not None:
            # The covariance is complete: no noise model needed.
            pass
        elif getattr(instrument, "requires_external_noise", False):
            # Channel NET and beam are placeholders here; analytic noise would be meaningless.
            raise ValueError(
                "This instrument was constructed with "
                "requires_external_noise=True (e.g. cleaned_map_instrument); "
                "its Channel noise parameters are placeholders. Pass the "
                "post-component-separation noise spectrum via "
                "FisherForecast(external_noise_bb=...).")
        elif signal_model.has_measured_bpwf:
            # A measured window comes from a real analysis, whose noise must be supplied
            # beam-deconvolved to match the unbeamed signal in M = S + N.
            raise ValueError(
                "signal_model was constructed with a measured BPWF "
                "(has_measured_bpwf=True); BPWFs released by analysis "
                "pipelines have the beam baked in, so the noise spectrum "
                "that pairs with them must be beam-deconvolved. Pass it "
                "via FisherForecast(external_noise_bb=...). Use "
                "augr.instrument.deconvolve_noise_bb if your noise array "
                "is still beam-convolved.")
        self._external_noise_bb = external_noise_bb

        self._all_names = signal_model.parameter_names
        self._free_names = [n for n in self._all_names
                            if n not in self._fixed]
        self._free_idx = jnp.array(
            [self._all_names.index(n) for n in self._free_names])

        self._fisher_matrix: jnp.ndarray | None = None
        self._fisher_inverse: jnp.ndarray | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def free_parameter_names(self) -> list[str]:
        """Names of the varied parameters, in Fisher-matrix order."""
        return list(self._free_names)

    @property
    def n_free(self) -> int:
        """Number of varied parameters."""
        return len(self._free_names)

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------

    def compute(self) -> jnp.ndarray:
        """Compute and cache the Fisher matrix, priors included.

        Returns:
            Fisher matrix of shape (n_free, n_free).
        """
        params = flatten_params(self._fiducial, self._all_names)

        # (n_spec * n_bins, n_all_params)
        J_full = self._signal.jacobian(params)

        J = J_full[:, self._free_idx]   # (n_spec * n_bins, n_free)

        # Coupled bins need the full (n_data, n_data) solve; synthetic bins are independent.
        if self._external_covariance is not None:
            F = _fisher_from_full(J, self._external_covariance)
        elif self._signal.has_measured_bpwf:
            # __init__ guarantees external_noise_bb in this mode.
            cov_full = bandpower_covariance_full_from_noise(
                self._signal, self._external_noise_bb,
                self._instrument.f_sky, params)
            F = _fisher_from_full(J, cov_full)
        else:
            M_blocks, nu = self._per_bin_M(params)
            F = _fisher_from_M_blocks(self._dM_blocks(J), M_blocks, nu)

        for name, sigma_prior in self._priors.items():
            if name in self._fixed:
                continue
            if name in self._free_names:
                idx = self._free_names.index(name)
                F = F.at[idx, idx].add(1.0 / sigma_prior**2)

        self._fisher_matrix = F
        self._fisher_inverse = None
        return F

    def _per_bin_M(self, params: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """``(M_blocks, nu)`` for the per-bin path: (n_bins, n_chan, n_chan), (n_bins,).

        External noise, when supplied, replaces the analytic per-channel N_ℓ;
        f_sky always comes from the Instrument.
        """
        if self._external_noise_bb is not None:
            M_blocks = bandpower_M_blocks_from_noise(
                self._signal, self._external_noise_bb, params)
        else:
            M_blocks = bandpower_M_blocks(self._signal, self._instrument, params)
        nu = self._instrument.f_sky * jnp.asarray(bin_mode_counts(self._signal))
        return M_blocks, nu

    def _to_bin_channel(self, x: jnp.ndarray) -> jnp.ndarray:
        """(n_spec * n_bins, ...) data-ordered array -> (n_bins, ..., n_chan, n_chan)."""
        n_spec, n_bins = self._signal.n_spectra, self._signal.n_bins
        # Data ordering is (spec, bin): data[s * n_bins + b].
        xb = jnp.moveaxis(x.reshape((n_spec, n_bins, *x.shape[1:])), 0, -1)
        return spectra_to_channel_matrix(xb, self._signal.freq_pairs,
                                         len(self._signal.frequencies))

    def _dM_blocks(self, J: jnp.ndarray) -> jnp.ndarray:
        """Free-parameter Jacobian (n_data, n_free) -> ∂M_b/∂θ, (n_bins, n_free, n_chan, n_chan)."""
        return self._to_bin_channel(J)

    @property
    def fisher_matrix(self) -> jnp.ndarray:
        """Fisher matrix including priors, (n_free, n_free); computed on first access."""
        if self._fisher_matrix is None:
            self.compute()
        return self._fisher_matrix

    @property
    def inverse(self) -> jnp.ndarray:
        """Inverse Fisher matrix (marginalized parameter covariance), (n_free, n_free)."""
        if self._fisher_inverse is None:
            self._fisher_inverse = jnp.linalg.inv(self.fisher_matrix)
        return self._fisher_inverse

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------

    def sigma(self, param: str = "r") -> float:
        """Marginalized 1-sigma constraint: sqrt((F^-1)_{aa})."""
        idx = self._free_names.index(param)
        return float(jnp.sqrt(self.inverse[idx, idx]))

    def min_correlation_eigenvalue(self) -> float:
        """Smallest eigenvalue of F normalized to unit diagonal (F_ij / √(F_ii F_jj)).

        A Fisher matrix is positive semi-definite, so a negative value signals a
        failed covariance solve.
        """
        F = np.asarray(self.fisher_matrix)
        d = np.sqrt(np.abs(np.diag(F)))
        d[d == 0] = 1.0
        return float(np.linalg.eigvalsh(F / np.outer(d, d))[0])

    def sigma_conditional(self, param: str = "r") -> float:
        """Conditional 1-sigma constraint: 1/sqrt(F_{aa})."""
        idx = self._free_names.index(param)
        return float(1.0 / jnp.sqrt(self.fisher_matrix[idx, idx]))

    def marginalized_2d(self, param_i: str, param_j: str) -> dict:
        """Marginalized 2D covariance and error-ellipse parameters.

        Returns:
            Dict with ``cov_2d`` (2, 2), ``sigma_i``, ``sigma_j``, the correlation
            ``rho``, and ``angle_deg``, the major-axis angle from the param_i axis.
        """
        idx_i = self._free_names.index(param_i)
        idx_j = self._free_names.index(param_j)

        F_inv = self.inverse
        cov_2d = jnp.array([
            [F_inv[idx_i, idx_i], F_inv[idx_i, idx_j]],
            [F_inv[idx_j, idx_i], F_inv[idx_j, idx_j]],
        ])

        sigma_i = float(jnp.sqrt(cov_2d[0, 0]))
        sigma_j = float(jnp.sqrt(cov_2d[1, 1]))
        rho = float(cov_2d[0, 1] / (sigma_i * sigma_j))

        diff = float(cov_2d[0, 0] - cov_2d[1, 1])
        angle = 0.5 * float(jnp.arctan2(2.0 * cov_2d[0, 1], diff))

        return {
            "cov_2d": cov_2d,
            "sigma_i": sigma_i,
            "sigma_j": sigma_j,
            "rho": rho,
            "angle_deg": float(jnp.degrees(angle)),
        }

    # ------------------------------------------------------------------
    # Parameter bias from truth-vs-fit data-vector mismatch
    # ------------------------------------------------------------------

    def parameter_bias(self,
                       delta_data_vector: jnp.ndarray
                       ) -> dict[str, float]:
        """Linear parameter bias from a truth-vs-fit data-vector mismatch.

        For ΔD = D_truth − D_fit(θ_fid) the maximum-posterior estimate shifts by

            Δθ = (F + Λ)⁻¹ Jᵀ C⁻¹ ΔD,    Λ = diag(1/σ_prior²)

        (Amara & Refregier 2008, arXiv:0710.5171; Stompor et al. 2016,
        arXiv:1609.03807). Positive Δr means the fit lies above the fiducial r.
        Valid for |Δθ| up to a few σ_θ; beyond that use
        :meth:`parameter_bias_iterative`.

        Args:
            delta_data_vector: ΔD in ``SignalModel.data_vector`` order, shape
                ``(n_spectra * n_bins,)``.

        Returns:
            Dict mapping each free parameter to its bias.
        """
        dd = jnp.asarray(delta_data_vector)
        n_data = self._signal.n_data
        if dd.shape != (n_data,):
            raise ValueError(
                f"delta_data_vector has shape {dd.shape}; expected "
                f"({n_data},) matching SignalModel.data_vector output "
                f"(n_spectra={self._signal.n_spectra}, "
                f"n_bins={self._signal.n_bins}).")

        if self._fisher_matrix is None:
            self.compute()

        params = flatten_params(self._fiducial, self._all_names)
        J_full = self._signal.jacobian(params)          # (n_data, n_all)
        J_free = J_full[:, self._free_idx]              # (n_data, n_free)

        if self._external_covariance is not None:
            cinv_dd = _cinv_d_full(self._external_covariance, dd)  # (n_data,)
            u = J_free.T @ cinv_dd                        # (n_free,)
        elif self._signal.has_measured_bpwf:
            cov_full = bandpower_covariance_full_from_noise(
                self._signal, self._external_noise_bb,
                self._instrument.f_sky, params)
            cinv_dd = _cinv_d_full(cov_full, dd)         # (n_data,)
            u = J_free.T @ cinv_dd                        # (n_free,)
        else:
            M_blocks, nu = self._per_bin_M(params)
            u = _jt_cinv_d_from_M_blocks(            # Σ_b J_bᵀ Σ_b⁻¹ ΔD_b
                self._dM_blocks(J_free), self._to_bin_channel(dd), M_blocks, nu)

        delta_theta = self.inverse @ u                   # (n_free,)
        return {name: float(delta_theta[i])
                for i, name in enumerate(self._free_names)}

    def _truth_delta_d(self,
                        signal_truth: SignalModel,
                        fiducial_truth: dict[str, float]
                        ) -> jnp.ndarray:
        """Check that the two models share a data-vector layout; return D_truth − D_fit(θ_fid)."""
        fit_sig = self._signal

        if signal_truth.frequencies != fit_sig.frequencies:
            raise ValueError(
                "bias_from_truth_model: signal_truth.frequencies "
                f"{signal_truth.frequencies} do not match the fit "
                f"signal_model.frequencies {fit_sig.frequencies}. Build "
                "both SignalModels on the same Instrument.")
        if signal_truth.ells.shape != fit_sig.ells.shape or not bool(
                jnp.all(signal_truth.ells == fit_sig.ells)):
            raise ValueError(
                "bias_from_truth_model: signal_truth.ells does not "
                "match the fit signal_model.ells. Use the same "
                "ell_min / ell_max for both models.")
        if signal_truth.n_bins != fit_sig.n_bins or not bool(jnp.all(
                signal_truth.bin_centers == fit_sig.bin_centers)):
            raise ValueError(
                "bias_from_truth_model: signal_truth bin_centers do "
                "not match the fit signal_model bin_centers. Use the "
                "same delta_ell / bandpower window for both models.")

        truth_params = flatten_params(fiducial_truth,
                                       signal_truth.parameter_names)
        d_truth = signal_truth.data_vector(truth_params)

        fit_params = flatten_params(self._fiducial, self._all_names)
        d_fit = fit_sig.data_vector(fit_params)

        return d_truth - d_fit

    def bias_from_truth_model(self,
                              signal_truth: SignalModel,
                              fiducial_truth: dict[str, float]
                              ) -> dict[str, float]:
        """Linear bias from a truth ``SignalModel``.

        Applies :meth:`parameter_bias` to ΔD = D_truth − D_fit(θ_fid).

        Args:
            signal_truth: Truth model with the same frequencies, ℓ grid and
                binning as the fit model; its parameters may differ (e.g. moment
                foregrounds fitted with a Gaussian model).
            fiducial_truth: Truth parameter values; must cover
                ``signal_truth.parameter_names``.

        Returns:
            Dict mapping each free parameter of the fit model to its bias.

        Raises:
            ValueError: if the frequencies, ℓ grids or bin centers differ.
        """
        return self.parameter_bias(
            self._truth_delta_d(signal_truth, fiducial_truth))

    def parameter_bias_iterative(
        self,
        delta_data_vector: jnp.ndarray,
        *,
        max_iter: int = 20,
        tol: float = 1e-4,
        return_diagnostics: bool = False,
    ) -> dict[str, float] | tuple[dict[str, float], dict]:
        """Gauss-Newton version of :meth:`parameter_bias`, for |Δθ| ≳ a few σ_θ.

        Starting from θ₀ = θ_fid, with D_truth = D_fit(θ_fid) + ΔD:

            r_k     = D_truth − D_fit(θ_k)
            F_k     = J(θ_k)ᵀ C⁻¹ J(θ_k)
            δθ_k    = (F_k + Λ)⁻¹ [J(θ_k)ᵀ C⁻¹ r_k − Λ (θ_k − θ_fid)]
            θ_{k+1} = θ_k + δθ_k

        C is held at θ_fid, as in :meth:`sigma`, and priors are centered on
        θ_fid. The first step equals the linear result. Steps are undamped.

        Args:
            delta_data_vector: ΔD in ``SignalModel.data_vector`` order, shape
                ``(n_spectra * n_bins,)``.
            max_iter: Maximum number of iterations.
            tol: Converged when ``max_i |δθ_i / σ_i| < tol``, with σ_i the
                fiducial marginalized 1σ.
            return_diagnostics: Also return a dict with ``converged`` (bool),
                ``n_iter`` (int) and ``step_history`` (``max_i |δθ_i / σ_i|``
                per iteration).

        Returns:
            Dict mapping each free parameter to its bias, or
            ``(biases, diagnostics)``.

        Warns:
            UserWarning: if ``max_iter`` is reached or a step is non-finite; the
                last finite iterate is returned. Usually the fit model cannot
                describe the truth near this fiducial.
        """
        dd = jnp.asarray(delta_data_vector)
        n_data = self._signal.n_data
        if dd.shape != (n_data,):
            raise ValueError(
                f"delta_data_vector has shape {dd.shape}; expected "
                f"({n_data},) matching SignalModel.data_vector output "
                f"(n_spectra={self._signal.n_spectra}, "
                f"n_bins={self._signal.n_bins}).")

        if self._fisher_matrix is None:
            self.compute()

        n_free = self.n_free
        if n_free == 0:
            biases: dict[str, float] = {}
            if return_diagnostics:
                return biases, {"converged": True, "n_iter": 0,
                                 "step_history": []}
            return biases

        # D_truth = D_fit(θ_fid) + ΔD, fixed across the loop.
        params_fid_full = flatten_params(self._fiducial, self._all_names)
        d_fid = self._signal.data_vector(params_fid_full)
        d_obs = d_fid + dd

        # Prior precision, Λ_ii = 1/σ_prior,i².
        lam = jnp.zeros(n_free)
        for name, sigma_p in self._priors.items():
            if name in self._fixed or name not in self._free_names:
                continue
            idx = self._free_names.index(name)
            lam = lam.at[idx].set(1.0 / sigma_p ** 2)
        Lam_diag = jnp.diag(lam)

        sigma_fid = jnp.sqrt(jnp.diag(self.inverse))   # (n_free,)

        # Covariance held at fiducial; build once.
        use_full = self._signal.has_measured_bpwf or self._external_covariance is not None
        if use_full:
            cov_full = (
                self._external_covariance
                if self._external_covariance is not None
                else bandpower_covariance_full_from_noise(
                    self._signal, self._external_noise_bb,
                    self._instrument.f_sky, params_fid_full)
            )
            M_blocks = nu = None
        else:
            M_blocks, nu = self._per_bin_M(params_fid_full)
            cov_full = None

        # delta_free is the cumulative Δθ on the free parameters.
        delta_free = jnp.zeros(n_free)
        converged = False
        step_history: list[float] = []

        for _ in range(max_iter):
            delta_full = jnp.zeros_like(params_fid_full).at[
                self._free_idx].set(delta_free)
            theta_k = params_fid_full + delta_full

            d_fit_k = self._signal.data_vector(theta_k)
            r_k = d_obs - d_fit_k

            J_full_k = self._signal.jacobian(theta_k)
            J_free_k = J_full_k[:, self._free_idx]

            if use_full:
                cinv_r = _cinv_d_full(cov_full, r_k)
                u = J_free_k.T @ cinv_r
                F_k = _fisher_from_full(J_free_k, cov_full)
            else:
                dM_k = self._dM_blocks(J_free_k)
                u = _jt_cinv_d_from_M_blocks(
                    dM_k, self._to_bin_channel(r_k), M_blocks, nu)
                F_k = _fisher_from_M_blocks(dM_k, M_blocks, nu)

            # (F_k + Λ) δθ = Jᵀ C⁻¹ r_k − Λ·(θ_k − θ_fid)
            step = jnp.linalg.solve(F_k + Lam_diag, u - lam * delta_free)

            # An undamped step can leave the region where the model is finite;
            # keep the last finite iterate.
            if not bool(jnp.all(jnp.isfinite(step))):
                warnings.warn(
                    "parameter_bias_iterative produced a non-finite "
                    f"step at iteration {len(step_history) + 1}; "
                    "aborting. The truth data vector is likely outside "
                    "the convergence basin of undamped Gauss-Newton at "
                    "this fiducial -- try a smaller ΔD, a richer fit "
                    "model, or implement step damping.",
                    stacklevel=2,
                )
                break

            delta_free = delta_free + step
            rel_step = float(jnp.max(jnp.abs(step) / sigma_fid))
            step_history.append(rel_step)
            if rel_step < tol:
                converged = True
                break

        if not converged and step_history:
            warnings.warn(
                f"parameter_bias_iterative did not converge in "
                f"{len(step_history)} iterations (last max |δθ/σ| = "
                f"{step_history[-1]:.3e}, tol = {tol}). The returned "
                "biases are the latest iterate; inspect step_history "
                "for divergence diagnostics.",
                stacklevel=2,
            )

        biases = {name: float(delta_free[i])
                  for i, name in enumerate(self._free_names)}
        if return_diagnostics:
            return biases, {"converged": converged,
                             "n_iter": len(step_history),
                             "step_history": step_history}
        return biases

    def bias_from_truth_model_iterative(
        self,
        signal_truth: SignalModel,
        fiducial_truth: dict[str, float],
        **kwargs,
    ) -> dict[str, float] | tuple[dict[str, float], dict]:
        """Iterative analogue of :meth:`bias_from_truth_model`.

        ``kwargs`` are passed to :meth:`parameter_bias_iterative`.
        """
        return self.parameter_bias_iterative(
            self._truth_delta_d(signal_truth, fiducial_truth), **kwargs)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self, name: str = "") -> str:
        """Human-readable summary of the inputs and, once computed, the results.

        Lists channels, efficiencies, foreground model, fiducials, priors, ℓ
        binning and mode counts, then σ for every free parameter. Warns when a
        bin has fewer than 10 modes (the Gaussian likelihood is a poor
        approximation), when cond(F) > 1e14, and when F is indefinite.
        """
        lines: list[str] = []
        sep = "-" * 70

        if name:
            lines.append(f"{'=' * 70}")
            lines.append(f"  {name}")
            lines.append(f"{'=' * 70}")
        else:
            lines.append(sep)

        inst = self._instrument
        sig = self._signal

        fg_name = type(sig.foreground_model).__name__
        lines.append(f"Foreground model:  {fg_name}")
        lines.append(f"Mission:           {inst.mission_duration_years:.1f} yr, "
                      f"f_sky = {inst.f_sky:.2f}")

        # Efficiency of the first channel only
        eff = inst.channels[0].efficiency
        lines.append(f"Efficiency:        yield={eff.detector_yield:.2f}, "
                      f"obs_eff={eff.observing_efficiency:.2f}, "
                      f"data_cuts={eff.data_cut_fraction:.2f}, "
                      f"CR_dead={eff.cosmic_ray_deadtime:.2f}, "
                      f"pol_eff={eff.polarization_efficiency:.2f} "
                      f"(total={eff.total:.3f})")

        # ell-binning and Knox mode count per bin
        lines.append(f"ell range:         {sig.ells[0]:.0f} - {sig.ells[-1]:.0f}")
        lines.append(f"Bandpower bins:    {sig.n_bins}")
        lines.append(f"Cross-spectra:     {len(sig.freq_pairs)} "
                      f"({len(inst.channels)} channels)")

        # Below ~10 modes per bin the Gaussian likelihood is narrower than a
        # Hamimeche-Lewis or Wishart one. Synthetic bins: ν_b = f_sky Σ_{ℓ in b}(2ℓ+1).
        # Measured windows: f_sky (Σ_ℓ W_b)² / Σ_ℓ [W_b² / (2ℓ+1)], as in the covariance.
        if sig.has_measured_bpwf:
            ells_arr = np.asarray(sig.ells)
            # Per-spectrum windows are represented by the first pair, as in bin_centers.
            W_arr = np.asarray(sig.bin_matrix_per_spectrum[0])
            nu_b = inst.f_sky * (W_arr.sum(axis=1) ** 2
                                 / (W_arr ** 2 / (2.0 * ells_arr + 1.0)).sum(axis=1))
            mode_label = ("Knox modes/bin (BPWF, per-spec, first-pair):"
                          if sig.is_per_spectrum_bpwf
                          else "Knox modes/bin (BPWF):")
        else:
            nu_b = np.array([
                inst.f_sky * (hi - lo + 1) * (lo + hi + 1)
                for lo, hi in sig.bin_edges
            ])
            mode_label = "Knox modes/bin:   "
        nu_b_min = float(nu_b.min())
        nu_b_med = float(np.median(nu_b))

        def _fmt_nu(x: float) -> str:
            # Scientific notation below 1 (small f_sky), where .1f would print 0.0.
            if abs(x) >= 1.0:
                return f"{x:.1f}"
            return f"{x:.2e}"

        lines.append(f"{mode_label} min={_fmt_nu(nu_b_min)}, "
                     f"median={_fmt_nu(nu_b_med)}"
                     + (" -- WARNING: low-ell bins have < 10 modes; "
                        "Gaussian-likelihood approximation breaks down, "
                        "Fisher will be narrower than Hamimeche-Lewis / "
                        "Wishart posteriors"
                        if nu_b_min < 10 else ""))

        # Channel table
        lines.append("")
        lines.append("  Band     N_det    NET_det    FWHM    Map depth   "
                      "knee_ell  alpha")
        lines.append("  [GHz]             [uK√s]    [']     [uK-']      "
                      "                ")
        for ch in inst.channels:
            w_inv = white_noise_power(ch, inst.mission_duration_years,
                                       inst.f_sky)
            depth = math.sqrt(float(w_inv)) / float(ARCMIN_TO_RAD)
            lines.append(
                f"  {ch.nu_ghz:6.1f}  {ch.n_detectors:6d}  "
                f"{ch.net_per_detector:8.1f}  {ch.beam_fwhm_arcmin:6.1f}  "
                f"{depth:9.2f}   {ch.knee_ell:6.1f}  {ch.alpha_knee:.1f}")
        n_det_total = sum(ch.n_detectors for ch in inst.channels)
        lines.append(f"  {'Total':>6s}  {n_det_total:6d}")

        # Fiducial parameters
        lines.append("")
        lines.append("Fiducial parameters:")
        for name_p in self._all_names:
            val = self._fiducial[name_p]
            status = ""
            if name_p in self._fixed:
                status = "  [FIXED]"
            elif name_p in self._priors:
                status = f"  [prior σ={self._priors[name_p]:.4g}]"
            else:
                status = "  [free, no prior]"
            lines.append(f"  {name_p:20s} = {val:12.4g}{status}")

        # Results
        if self._fisher_matrix is not None:
            lines.append("")
            lines.append("Results:")
            lines.append(f"  Free parameters:  {self.n_free}")

            # Above ~1e14 the sigmas may be dominated by numerical noise.
            try:
                cond_F = float(jnp.linalg.cond(self._fisher_matrix))
                cond_line = f"  cond(F):          {cond_F:.2e}"
                if cond_F > 1e14:
                    cond_line += ("  -- WARNING: near-degenerate "
                                  "parameters; sigmas may be dominated "
                                  "by numerical noise")
                lines.append(cond_line)
            except Exception:
                pass

            # cond(F) does not flag an indefinite F.
            min_eig = self.min_correlation_eigenvalue()
            eig_line = f"  min eig(corr F):  {min_eig:+.2e}"
            if min_eig < 0:
                eig_line += ("  -- WARNING: F is indefinite; marginalized "
                             "sigmas are not meaningful")
            lines.append(eig_line)

            for p in self._free_names:
                try:
                    s = self.sigma(p)
                    sc = self.sigma_conditional(p)
                    lines.append(f"  σ({p:15s}) = {s:.4e}  "
                                  f"(conditional: {sc:.4e})")
                except Exception:
                    lines.append(f"  σ({p:15s}) = [error]")

        lines.append(sep)
        return "\n".join(lines)
