"""signal.py — Total signal model and JAX-autodiff Jacobian.

Combines CMB and foreground BB spectra into a data vector μ(θ) of binned
bandpowers over all unique frequency cross-spectra, with ∂μ/∂θ from
jax.jacfwd.

Data vector ordering:
    [(ν₁×ν₁, b₁), ..., (ν₁×ν₁, bN), (ν₁×ν₂, b₁), ..., (νM×νM, bN)]

where (νᵢ×νⱼ) runs over unique pairs with i ≤ j, and bₖ over bandpower bins.

Parameter vector ordering:
    [r, A_lens, <foreground parameters in model order>]   standard
    [r, <foreground parameters in model order>]           delensed

In delensed mode a precomputed residual lensing BB spectrum (see
delensing.py) replaces A_lens times the lensing template.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np

from augr.foregrounds import (
    CompositeForegroundModel,
    ForegroundModel,
    ResidualTemplateForegroundModel,
)
from augr.instrument import Instrument
from augr.spectra import CMBSpectra

# -----------------------------------------------------------------------
# Binning helpers (executed once at init, not during JAX tracing)
# -----------------------------------------------------------------------

def _make_bin_edges(ell_min: int,
                    ell_max: int,
                    ell_per_bin_below: int,
                    delta_ell: int,
                    ell_bins: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Inclusive (lo, hi) multipole pairs of the synthetic bins.

    With ``ell_bins``, bin i covers ell_bins[i] to ell_bins[i+1] - 1, so the
    last edge is exclusive. Otherwise: per-ℓ bins for
    [ell_min, ell_per_bin_below), then bins of width delta_ell up to and
    including ell_max (the last may be narrower).
    """
    if ell_bins is not None:
        edges = np.asarray(ell_bins, dtype=int)
        return [(int(edges[i]), int(edges[i + 1] - 1))
                for i in range(len(edges) - 1)]

    bins = []
    for ell in range(ell_min, min(ell_per_bin_below, ell_max + 1)):
        bins.append((ell, ell))
    lo = max(ell_per_bin_below, ell_min)
    while lo <= ell_max:
        hi = min(lo + delta_ell - 1, ell_max)
        bins.append((lo, hi))
        lo = hi + 1
    return bins


def _build_bin_matrix(ells: np.ndarray,
                      bin_edges: list[tuple[int, int]],
                      window: str) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Binning weight matrix W (rows sum to 1) and bin centers.

    Args:
        ells:      1-D integer array of all multipoles in the grid.
        bin_edges: List of (lo, hi) pairs from _make_bin_edges.
        window:    'tophat' or 'gaussian' (σ = half the bin width, cut at the
                   bin edges).

    Returns:
        (W, bin_centers), shapes (n_bins, n_ells) and (n_bins,).
    """
    n_ells = len(ells)
    n_bins = len(bin_edges)
    W = np.zeros((n_bins, n_ells))
    centers = np.zeros(n_bins)

    for b, (lo, hi) in enumerate(bin_edges):
        center = (lo + hi) / 2.0
        centers[b] = center
        mask = (ells >= lo) & (ells <= hi)

        if window == "tophat":
            W[b, mask] = 1.0
        elif window == "gaussian":
            sigma = max((hi - lo) / 2.0, 0.5)
            W[b, mask] = np.exp(-(ells[mask] - center) ** 2
                                / (2.0 * sigma ** 2))
        else:
            raise ValueError(f"Unknown window type: {window!r}. "
                             f"Use 'tophat' or 'gaussian'.")

        row_sum = W[b].sum()
        if row_sum > 0:
            W[b] /= row_sum

    return jnp.array(W), jnp.array(centers)


def _bandpower_window_to_bin_matrix(
        bpwf: np.ndarray,
        bpwf_ells: np.ndarray,
        target_ells: np.ndarray,
        ell_min: int,
        ell_max: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Interpolate a measured window onto the target ℓ grid; compute bin centers.

    Rows are not renormalized: <C_b> = Σ_ℓ W_b(ℓ) C_ℓ must keep the
    calibration of the pipeline that released the window.

    Args:
        bpwf:        (n_bins, n_ells_in) array of W_b(ell) values.
        bpwf_ells:   (n_ells_in,) multipoles, strictly increasing and
                     covering [ell_min, ell_max].
        target_ells: (n_ells_target,) ell grid of the SignalModel.
        ell_min, ell_max: SignalModel ell range, for the coverage check.

    Returns:
        (W, centers), shapes (n_bins, n_ells_target) and (n_bins,), with
        ``centers[b] = Σ_ℓ ℓ W_b(ℓ) / Σ_ℓ W_b(ℓ)``, or the |W_b| peak if the
        weights sum to zero.
    """
    bpwf = np.asarray(bpwf, dtype=float)
    bpwf_ells = np.asarray(bpwf_ells, dtype=float)
    target_ells = np.asarray(target_ells, dtype=float)
    if bpwf.ndim != 2:
        raise ValueError(
            f"bandpower_window must be 2-D (n_bins, n_ells); "
            f"got shape {bpwf.shape}.")
    if bpwf.shape[1] != bpwf_ells.shape[0]:
        raise ValueError(
            f"bandpower_window has {bpwf.shape[1]} ell columns but "
            f"bandpower_window_ells has length {bpwf_ells.shape[0]}.")
    if bpwf_ells.shape[0] < 2:
        raise ValueError(
            "bandpower_window_ells must have length >= 2 for "
            f"interpolation; got length {bpwf_ells.shape[0]}.")
    if not np.all(np.isfinite(bpwf)):
        raise ValueError("bandpower_window contains non-finite values.")
    if not np.all(np.isfinite(bpwf_ells)):
        raise ValueError("bandpower_window_ells contains non-finite values.")
    if not np.all(np.diff(bpwf_ells) > 0):
        raise ValueError(
            "bandpower_window_ells must be strictly increasing.")
    lo, hi = float(bpwf_ells[0]), float(bpwf_ells[-1])
    # Zero-extrapolating at low ℓ or in the high-ℓ tail would silently drop signal.
    if lo > ell_min or hi < ell_max:
        raise ValueError(
            f"bandpower_window_ells range [{lo:g}, {hi:g}] must cover "
            f"the SignalModel ell range [{ell_min}, {ell_max}].")

    n_bins = bpwf.shape[0]
    n_ells_target = target_ells.shape[0]
    W_out = np.zeros((n_bins, n_ells_target))
    for b in range(n_bins):
        W_out[b] = np.interp(target_ells, bpwf_ells, bpwf[b],
                             left=0.0, right=0.0)

    centers = np.zeros(n_bins)
    for b in range(n_bins):
        wsum = W_out[b].sum()
        if abs(wsum) < 1e-15:
            # No weight inside [ell_min, ell_max]: use the |W| peak to keep the center finite.
            centers[b] = float(target_ells[int(np.argmax(np.abs(W_out[b])))])
        else:
            centers[b] = float((target_ells * W_out[b]).sum() / wsum)

    return jnp.array(W_out), jnp.array(centers)


def _pack_per_spectrum_bpwfs(
        bpwf_by_pair: dict[tuple[int, int], np.ndarray],
        bpwf_ells: np.ndarray,
        target_ells: np.ndarray,
        ell_min: int,
        ell_max: int,
        freq_pairs: list[tuple[int, int]]) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pack a dict of measured windows into an (n_pairs, n_bins, n_ells) tensor.

    Args:
        bpwf_by_pair: ``{(i_ch, j_ch): W}`` with each W of shape
                      ``(n_bins, n_ells_in)``, in either channel order.
                      Must hold exactly the pairs in ``freq_pairs``.
        bpwf_ells:    ℓ grid shared by every window.
        target_ells:  SignalModel ℓ grid.
        ell_min, ell_max: SignalModel ell range.
        freq_pairs:   (i ≤ j) pairs setting the order of the leading axis.

    Returns:
        ``(W_3d, centers)``, shapes ``(n_pairs, n_bins, n_ells_target)`` and
        ``(n_bins,)``; the centers are those of ``freq_pairs[0]``.
    """
    if not isinstance(bpwf_by_pair, dict):
        raise TypeError(
            f"bandpower_window must be a dict for per-spectrum mode; "
            f"got {type(bpwf_by_pair).__name__}.")
    if len(bpwf_by_pair) == 0:
        raise ValueError("bandpower_window dict is empty.")

    canonical: dict[tuple[int, int], np.ndarray] = {}
    for key, W in bpwf_by_pair.items():
        if not (isinstance(key, tuple) and len(key) == 2
                and all(isinstance(k, (int, np.integer)) for k in key)):
            raise ValueError(
                f"bandpower_window keys must be 2-tuples of channel "
                f"indices; got {key!r}.")
        ck = (int(min(key)), int(max(key)))
        if ck in canonical:
            raise ValueError(
                f"bandpower_window has duplicate entry for pair {ck} "
                f"(after canonicalising {key} to (min, max)).")
        canonical[ck] = np.asarray(W)

    expected = set(tuple(sorted(p)) for p in freq_pairs)
    missing = expected - set(canonical.keys())
    extra = set(canonical.keys()) - expected
    if missing:
        raise ValueError(
            f"bandpower_window is missing entries for cross-spectra "
            f"{sorted(missing)}. Every pair in SignalModel.freq_pairs "
            f"must have a BPWF in per-spectrum mode.")
    if extra:
        raise ValueError(
            f"bandpower_window has entries for unknown cross-spectra "
            f"{sorted(extra)}. Channel indices must be in "
            f"[0, n_channels).")

    rows: list[jnp.ndarray] = []
    centers_first: jnp.ndarray | None = None
    n_bins_ref: int | None = None
    for pair in freq_pairs:
        ck = tuple(sorted(pair))
        W_block, centers_block = _bandpower_window_to_bin_matrix(
            canonical[ck], bpwf_ells, target_ells, ell_min, ell_max)
        if n_bins_ref is None:
            n_bins_ref = int(W_block.shape[0])
            centers_first = centers_block
        elif int(W_block.shape[0]) != n_bins_ref:
            raise ValueError(
                f"bandpower_window entries have inconsistent n_bins: "
                f"pair {sorted(freq_pairs[0])} has {n_bins_ref} bins, "
                f"pair {ck} has {W_block.shape[0]}. Per-spectrum BPWFs "
                f"must share a common bandpower binning.")
        rows.append(W_block)

    W_3d = jnp.stack(rows, axis=0)
    return W_3d, centers_first


# -----------------------------------------------------------------------
# Parameter flatten / unflatten
# -----------------------------------------------------------------------

def flatten_params(params_dict: dict[str, float],
                   names: list[str]) -> jnp.ndarray:
    """Flat JAX array of ``params_dict`` values in the order of ``names`` (KeyError if missing)."""
    return jnp.array([params_dict[n] for n in names])


def unflatten_params(params_array: jnp.ndarray,
                     names: list[str]) -> dict[str, float]:
    """Convert a flat JAX array back to a parameter dict."""
    return {n: float(params_array[i]) for i, n in enumerate(names)}


# -----------------------------------------------------------------------
# Signal model
# -----------------------------------------------------------------------

class SignalModel:
    """Total signal model: CMB + foregrounds → binned bandpower data vector.

    Spectra are C_ℓ in μK² (CMB thermodynamic), without beams.

    Args:
        instrument:        Instrument specification (defines the channels).
        foreground_model:  Any object satisfying the ForegroundModel Protocol.
        cmb_spectra:       CMBSpectra instance with loaded templates.
        ell_bins:          Optional bin edges, the last one exclusive; replaces
                           delta_ell and ell_per_bin_below. Keep the bins
                           inside [ell_min, ell_max].
        ell_min:           Minimum multipole.
        ell_max:           Maximum multipole (inclusive).
        delta_ell:         Bin width for uniform bins above ell_per_bin_below.
        ell_per_bin_below: Per-ℓ bins for ℓ < this value.
        window:            Bin window function: 'tophat' or 'gaussian'.
        use_jit:           JIT-compile the Jacobian.
        delensed_bb:       Optional residual lensing BB spectrum; removes
                           A_lens from the parameters.
        delensed_bb_ells:  Multipoles of delensed_bb; must span
                           [ell_min, ell_max].
        residual_template_cl, residual_template_ells: Deprecated; use a
                           ResidualTemplateForegroundModel as foreground_model.
        bandpower_window:  Optional measured bandpower window function, which
                           replaces all synthetic binning options. Either a
                           ``(n_bins, n_ells)`` array shared by all
                           cross-spectra, or a dict ``{(i_ch, j_ch): W}`` with
                           one such array for every pair in ``freq_pairs``
                           (either channel order). Rows are not renormalized.
                           Overlapping windows couple bins, so covariances use
                           the full (n_data, n_data) form.
        bandpower_window_ells: 1-D multipoles of ``bandpower_window``, shared
                           by all windows; must span [ell_min, ell_max].
    """

    def __init__(self,
                 instrument: Instrument,
                 foreground_model: ForegroundModel,
                 cmb_spectra: CMBSpectra,
                 ell_bins: np.ndarray | None = None,
                 ell_min: int = 2,
                 ell_max: int = 300,
                 delta_ell: int = 35,
                 ell_per_bin_below: int = 30,
                 window: str = "tophat",
                 use_jit: bool = True,
                 delensed_bb: jnp.ndarray | None = None,
                 delensed_bb_ells: jnp.ndarray | None = None,
                 residual_template_cl: jnp.ndarray | None = None,
                 residual_template_ells: jnp.ndarray | None = None,
                 bandpower_window: (
                     np.ndarray | jnp.ndarray
                     | dict[tuple[int, int], np.ndarray] | None) = None,
                 bandpower_window_ells: (
                     np.ndarray | jnp.ndarray | None) = None):
        self._instrument = instrument
        self._cmb = cmb_spectra

        # Deprecated keyword: convert to an equivalent foreground model.
        if residual_template_cl is not None:
            warnings.warn(
                "SignalModel(residual_template_cl=..., "
                "residual_template_ells=...) is deprecated; pass a "
                "ResidualTemplateForegroundModel as foreground_model instead "
                "(or CompositeForegroundModel([fg_model, "
                "ResidualTemplateForegroundModel(...)]) to keep another "
                "foreground model). The residual template now lives in the "
                "foreground models.",
                DeprecationWarning,
                stacklevel=2,
            )
            if residual_template_ells is None:
                raise ValueError(
                    "residual_template_cl requires residual_template_ells.")
            residual_model = ResidualTemplateForegroundModel(
                residual_template_cl, residual_template_ells)
            if foreground_model.parameter_names:
                foreground_model = CompositeForegroundModel(
                    [foreground_model, residual_model])
            else:
                foreground_model = residual_model
        self._fg_model = foreground_model

        self._delensed = delensed_bb is not None

        # Foreground-parameter block of the flat parameter vector.
        n_fg = len(foreground_model.parameter_names)
        self._fg_start = 1 if self._delensed else 2
        self._fg_end = self._fg_start + n_fg

        if self._delensed:
            base_names = ["r", *list(foreground_model.parameter_names)]
        else:
            base_names = ["r", "A_lens", *list(foreground_model.parameter_names)]

        self._param_names = base_names

        n_chan = len(instrument.channels)
        self._freq_pairs: list[tuple[int, int]] = [
            (i, j)
            for i in range(n_chan)
            for j in range(i, n_chan)
        ]
        # Plain Python floats, so JAX does not trace them.
        self._freqs: tuple[float, ...] = tuple(
            ch.nu_ghz for ch in instrument.channels
        )

        ells_np = np.arange(ell_min, ell_max + 1, dtype=float)
        self._ells = jnp.array(ells_np)

        # The input must cover [ell_min, ell_max]: extrapolating with zeros would
        # silently remove residual lensing power.
        if self._delensed:
            if delensed_bb_ells is None:
                raise ValueError(
                    "delensed_bb requires delensed_bb_ells.")
            ells_in = jnp.asarray(delensed_bb_ells, dtype=float)
            cl_in = jnp.asarray(delensed_bb, dtype=float)
            if cl_in.shape != ells_in.shape:
                raise ValueError(
                    f"delensed_bb shape {cl_in.shape} must match "
                    f"delensed_bb_ells shape {ells_in.shape}.")
            if cl_in.shape[0] < 2:
                raise ValueError(
                    "delensed_bb and delensed_bb_ells must have length >= 2 "
                    f"for interpolation; got length {cl_in.shape[0]}.")
            lo, hi = float(ells_in[0]), float(ells_in[-1])
            if lo > ell_min or hi < ell_max:
                raise ValueError(
                    f"delensed_bb_ells range [{lo:g}, {hi:g}] must cover the "
                    f"SignalModel ell range [{ell_min}, {ell_max}]; "
                    "supply a wider delensed_bb grid or narrow ell_min/"
                    "ell_max.")
            self._delensed_bb = jnp.interp(self._ells, ells_in, cl_in)
        else:
            self._delensed_bb = None

        # Every mode fills _bin_matrix_3d, (n_pairs, n_bins, n_ells); _bin_matrix is
        # the shared 2-D form where one exists.
        if (bandpower_window is None) != (bandpower_window_ells is None):
            raise ValueError(
                "bandpower_window and bandpower_window_ells must be "
                "supplied together.")
        self._has_measured_bpwf = bandpower_window is not None
        self._is_per_spectrum_bpwf = isinstance(bandpower_window, dict)

        n_pairs = len(self._freq_pairs)
        if self._is_per_spectrum_bpwf:
            self._bin_matrix_3d, self._bin_centers = (
                _pack_per_spectrum_bpwfs(
                    bandpower_window,
                    np.asarray(bandpower_window_ells),
                    ells_np, ell_min, ell_max,
                    self._freq_pairs))
            self._bin_matrix = None
            self._bin_edges = None
        elif self._has_measured_bpwf:
            self._bin_matrix, self._bin_centers = (
                _bandpower_window_to_bin_matrix(
                    np.asarray(bandpower_window),
                    np.asarray(bandpower_window_ells),
                    ells_np, ell_min, ell_max))
            self._bin_matrix_3d = jnp.broadcast_to(
                self._bin_matrix,
                (n_pairs, *self._bin_matrix.shape))
            self._bin_edges = None
        else:
            bin_edges = _make_bin_edges(ell_min, ell_max,
                                        ell_per_bin_below, delta_ell,
                                        ell_bins)
            self._bin_matrix, self._bin_centers = _build_bin_matrix(
                ells_np, bin_edges, window)
            self._bin_matrix_3d = jnp.broadcast_to(
                self._bin_matrix,
                (n_pairs, *self._bin_matrix.shape))
            self._bin_edges = bin_edges

        _jacfwd = jax.jacfwd(self.data_vector)
        self._jacobian_fn = jax.jit(_jacfwd) if use_jit else _jacfwd

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def parameter_names(self) -> list[str]:
        """All model parameters, in parameter-vector order."""
        return list(self._param_names)

    @property
    def n_params(self) -> int:
        """Length of the parameter vector."""
        return len(self._param_names)

    @property
    def n_bins(self) -> int:
        """Number of bandpower bins."""
        return len(self._bin_centers)

    @property
    def n_spectra(self) -> int:
        """Number of unique cross-frequency spectra (i ≤ j)."""
        return len(self._freq_pairs)

    @property
    def n_data(self) -> int:
        """Total length of the data vector: n_spectra × n_bins."""
        return self.n_spectra * self.n_bins

    @property
    def freq_pairs(self) -> list[tuple[int, int]]:
        """List of (i, j) channel index pairs with i ≤ j."""
        return list(self._freq_pairs)

    @property
    def bin_centers(self) -> jnp.ndarray:
        """1-D array of bin center multipoles."""
        return self._bin_centers

    @property
    def ells(self) -> jnp.ndarray:
        """Full ℓ grid used for spectrum evaluation."""
        return self._ells

    @property
    def bin_matrix(self) -> jnp.ndarray:
        """Shared binning matrix W, shape (n_bins, n_ells); bandpowers are W @ C_ℓ.

        Raises ValueError with per-spectrum windows; use
        ``bin_matrix_per_spectrum`` or ``bandpower_window_for(i, j)`` there.
        """
        if self._is_per_spectrum_bpwf:
            raise ValueError(
                "bin_matrix is not defined in per-spectrum BPWF mode "
                "(W differs per cross-spectrum). Use "
                "signal_model.bin_matrix_per_spectrum for the full "
                "(n_pairs, n_bins, n_ells) tensor, or "
                "signal_model.bandpower_window_for(i_ch, j_ch) for a "
                "single pair.")
        return self._bin_matrix

    @property
    def bin_matrix_per_spectrum(self) -> jnp.ndarray:
        """Binning matrices per cross-spectrum, shape (n_pairs, n_bins, n_ells).

        Defined in every binning mode, ordered as ``freq_pairs``.
        """
        return self._bin_matrix_3d

    def bandpower_window_for(self, i_ch: int,
                             j_ch: int) -> jnp.ndarray:
        """Binning matrix of cross-spectrum (i_ch, j_ch), shape (n_bins, n_ells).

        Defined in every binning mode; the channel order does not matter.
        """
        a, b = sorted((int(i_ch), int(j_ch)))
        try:
            s = self._freq_pairs.index((a, b))
        except ValueError as exc:
            raise ValueError(
                f"({i_ch}, {j_ch}) is not a valid cross-spectrum for "
                f"this instrument; valid pairs are {self._freq_pairs}."
            ) from exc
        return self._bin_matrix_3d[s]

    @property
    def bin_edges(self) -> list[tuple[int, int]] | None:
        """Inclusive (lo, hi) multipole pairs of the bins.

        ``None`` with a measured bandpower window; use ``bin_centers`` or the
        window itself there.
        """
        return self._bin_edges

    @property
    def has_measured_bpwf(self) -> bool:
        """True if a measured bandpower window was supplied.

        Its bins may overlap, so the covariance is not block-diagonal in bins.
        """
        return self._has_measured_bpwf

    @property
    def is_per_spectrum_bpwf(self) -> bool:
        """True if one window per cross-spectrum (a dict) was supplied."""
        return self._is_per_spectrum_bpwf

    @property
    def frequencies(self) -> tuple[float, ...]:
        """Channel frequencies in GHz, indexed by the channel indices of ``freq_pairs``."""
        return self._freqs

    @property
    def foreground_model(self) -> ForegroundModel:
        """The ForegroundModel used to build the data vector."""
        return self._fg_model

    # ------------------------------------------------------------------
    # Data vector and Jacobian
    # ------------------------------------------------------------------

    def data_vector(self, params: jnp.ndarray) -> jnp.ndarray:
        """Model bandpower data vector μ(θ).

        Args:
            params: Flat JAX array of length n_params, ordered as
                    ``parameter_names``: [r, (A_lens), <foreground params>].

        Returns:
            Flat JAX array of length n_data = n_spectra × n_bins [μK²].
            Ordering: spectra vary slowest, bins vary fastest.
        """
        r = params[0]
        if self._delensed:
            cl_cmb = (r * self._cmb.cl_tensor_r1(self._ells)
                      + self._delensed_bb)
        else:
            A_lens = params[1]
            cl_cmb = self._cmb.cl_bb(self._ells, r, A_lens)

        fg_params = params[self._fg_start:self._fg_end]

        bandpowers = []
        for s, (i_ch, j_ch) in enumerate(self._freq_pairs):
            nu_i = self._freqs[i_ch]
            nu_j = self._freqs[j_ch]
            cl_fg = self._fg_model.cl_bb(nu_i, nu_j, self._ells, fg_params)
            cl_total = cl_cmb + cl_fg
            if self._is_per_spectrum_bpwf:
                bp = self._bin_matrix_3d[s] @ cl_total    # (n_bins,)
            else:
                bp = self._bin_matrix @ cl_total
            bandpowers.append(bp)

        return jnp.concatenate(bandpowers)

    def jacobian(self, params: jnp.ndarray) -> jnp.ndarray:
        """∂μ/∂θ by forward-mode automatic differentiation.

        Args:
            params: Flat JAX array of length n_params.

        Returns:
            Jacobian array of shape (n_data, n_params).
        """
        return self._jacobian_fn(params)

    # ------------------------------------------------------------------
    # Unbinned spectrum (used by covariance.py)
    # ------------------------------------------------------------------

    def cmb_bb_unbinned(self, params: jnp.ndarray,
                        delensed_bb_override: jnp.ndarray | None = None
                        ) -> jnp.ndarray:
        """CMB BB spectrum [μK²] on the ``ells`` grid.

        ``delensed_bb_override`` (on ``ells``) replaces the residual lensing
        spectrum given at construction, so a design-dependent residual can be
        traced without rebuilding the model. The residual is additive, so it
        changes the covariance but not the Jacobian. Raises ValueError if the
        model is not in delensed mode.
        """
        r = params[0]
        if self._delensed:
            delensed = (self._delensed_bb if delensed_bb_override is None
                        else delensed_bb_override)
            return r * self._cmb.cl_tensor_r1(self._ells) + delensed
        if delensed_bb_override is not None:
            raise ValueError(
                "delensed_bb_override was supplied but this SignalModel is "
                "not in delensed mode (it carries an A_lens parameter). "
                "Build the model with delensed_bb=... to use the override.")
        A_lens = params[1]
        return self._cmb.cl_bb(self._ells, r, A_lens)

    def fg_params_from(self, params: jnp.ndarray) -> jnp.ndarray:
        """Foreground block of the full parameter vector, as ``foreground_model.cl_bb`` takes it."""
        return params[self._fg_start:self._fg_end]

    # ------------------------------------------------------------------
    # Convenience: indexing into the data vector
    # ------------------------------------------------------------------

    def spectrum_slice(self, i_ch: int, j_ch: int) -> slice:
        """Slice of the data vector holding cross-spectrum (i_ch, j_ch), in either order."""
        try:
            idx = self._freq_pairs.index((i_ch, j_ch))
        except ValueError:
            idx = self._freq_pairs.index((j_ch, i_ch))
        return slice(idx * self.n_bins, (idx + 1) * self.n_bins)
