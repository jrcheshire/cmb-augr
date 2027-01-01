"""covariance.py — Bandpower covariance matrix via the Knox formula.

For cross-spectra (i,j) and (k,l) in bandpower bin b:

    Cov(Ĉ_b^{ij}, Ĉ_b^{kl}) = [M_b^{ik} M_b^{jl} + M_b^{il} M_b^{jk}] / ν_b

where M = S + N (signal + noise), and ν_b = f_sky × Σ_{ℓ in b} (2ℓ+1).

Synthetic bins are uncorrelated, so the covariance is returned as per-bin
(n_spec × n_spec) blocks. Measured bandpower windows overlap and couple bins;
they need the full (n_data × n_data) matrix (``bandpower_covariance_full``).

The covariance is evaluated at the fiducial model and held fixed: the Fisher
term from its parameter derivatives is not included.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from augr.instrument import Instrument, noise_nl
from augr.signal import SignalModel


def _nu_b(bin_edges: list[tuple[int, int]], f_sky: float) -> jnp.ndarray:
    """Effective number of modes per bin: ν_b = f_sky × Σ_{ℓ in b} (2ℓ+1).

    For a bin [lo, hi]: Σ(2ℓ+1) = (hi-lo+1)(lo+hi+1)  [arithmetic series].
    """
    nu = np.array([
        f_sky * (hi - lo + 1) * (lo + hi + 1)
        for lo, hi in bin_edges
    ])
    return jnp.array(nu)


def _build_M_signal_unbinned(signal_model: SignalModel,
                              fiducial_params: jnp.ndarray,
                              delensed_bb_override: jnp.ndarray | None = None
                              ) -> jnp.ndarray:
    """Signal-only M(ℓ) = C_ℓ^CMB + C_ℓ^{FG, ij}, shape (n_chan, n_chan, n_ells).

    A residual template (ResidualTemplateForegroundModel) is part of C_ℓ^FG.
    """
    n_chan = len(signal_model.frequencies)
    ells = signal_model.ells
    freqs = signal_model.frequencies
    fg_model = signal_model.foreground_model

    cl_cmb = signal_model.cmb_bb_unbinned(
        fiducial_params, delensed_bb_override=delensed_bb_override)
    fg_params = signal_model.fg_params_from(fiducial_params)

    M = jnp.zeros((n_chan, n_chan, ells.shape[0]))
    for i in range(n_chan):
        for j in range(i, n_chan):
            cl_fg = fg_model.cl_bb(freqs[i], freqs[j], ells, fg_params)
            cl_total = cl_cmb + cl_fg
            M = M.at[i, j, :].set(cl_total)
            if i != j:
                M = M.at[j, i, :].set(cl_total)
    return M


def _build_M_signal(signal_model: SignalModel,
                    fiducial_params: jnp.ndarray,
                    delensed_bb_override: jnp.ndarray | None = None
                    ) -> jnp.ndarray:
    """Binned signal-only M, shape (n_chan, n_chan, n_bins).

    ``delensed_bb_override`` is passed to ``SignalModel.cmb_bb_unbinned``.
    """
    M_ell = _build_M_signal_unbinned(
        signal_model, fiducial_params,
        delensed_bb_override=delensed_bb_override)
    W = signal_model.bin_matrix           # (n_bins, n_ells)
    return jnp.einsum('be,ije->ijb', W, M_ell)


def _knox_blocks(M: jnp.ndarray,
                 signal_model: SignalModel,
                 f_sky: float) -> jnp.ndarray:
    """Knox covariance blocks from binned M = S + N, shape (n_bins, n_spec, n_spec).

    Cov_b[s1=(i,j), s2=(k,l)] = (M_ik M_jl + M_il M_jk) / ν_b.
    """
    nu = _nu_b(signal_model.bin_edges, f_sky)
    pairs = signal_model.freq_pairs
    i_arr = jnp.array([p[0] for p in pairs])
    j_arr = jnp.array([p[1] for p in pairs])
    M_ik = M[i_arr[:, None], i_arr[None, :], :]
    M_jl = M[j_arr[:, None], j_arr[None, :], :]
    M_il = M[i_arr[:, None], j_arr[None, :], :]
    M_jk = M[j_arr[:, None], i_arr[None, :], :]
    cov_blocks = (M_ik * M_jl + M_il * M_jk) / nu[None, None, :]
    return cov_blocks.transpose(2, 0, 1)


def _build_M(signal_model: SignalModel,
             instrument: Instrument,
             fiducial_params: jnp.ndarray) -> jnp.ndarray:
    """Binned M = S + N at the fiducial, shape (n_chan, n_chan, n_bins); N is diagonal."""
    M = _build_M_signal(signal_model, fiducial_params)
    W = signal_model.bin_matrix
    ells = signal_model.ells
    for i, ch in enumerate(instrument.channels):
        nl_i = noise_nl(ch, ells,
                        instrument.mission_duration_years, instrument.f_sky)
        M = M.at[i, i, :].add(W @ nl_i)
    return M


def _build_M_unbinned(signal_model: SignalModel,
                      instrument: Instrument,
                      fiducial_params: jnp.ndarray) -> jnp.ndarray:
    """M(ℓ) = S(ℓ) + N(ℓ) at the fiducial, shape (n_chan, n_chan, n_ells)."""
    M = _build_M_signal_unbinned(signal_model, fiducial_params)
    ells = signal_model.ells
    for i, ch in enumerate(instrument.channels):
        nl_i = noise_nl(ch, ells,
                        instrument.mission_duration_years, instrument.f_sky)
        M = M.at[i, i, :].add(nl_i)
    return M


def _knox_full(M_ell: jnp.ndarray,
               signal_model: SignalModel,
               f_sky: float) -> jnp.ndarray:
    """Full bandpower covariance from per-ℓ M = S + N, for overlapping bins.

        Cov[(ij,b), (kl,b')] = Σ_ℓ W_b(ℓ) W_{b'}(ℓ)
                             × [M_ik(ℓ) M_jl(ℓ) + M_il(ℓ) M_jk(ℓ)]
                             / [(2ℓ+1) f_sky]

    Shape ``(n_data, n_data)`` in ``SignalModel.data_vector`` order (bin varies
    fastest). With per-spectrum windows, W_b and W_{b'} are those of the (ij)
    and (kl) spectra. Equals ``_knox_blocks`` exactly for single-ℓ bins, and
    approximately for top-hats across which M(ℓ) and 2ℓ+1 vary little.
    """
    ells = signal_model.ells
    pairs = signal_model.freq_pairs
    n_spec = len(pairs)
    n_bins = signal_model.n_bins
    i_arr = jnp.array([p[0] for p in pairs])
    j_arr = jnp.array([p[1] for p in pairs])

    M_ik = M_ell[i_arr[:, None], i_arr[None, :], :]
    M_jl = M_ell[j_arr[:, None], j_arr[None, :], :]
    M_il = M_ell[i_arr[:, None], j_arr[None, :], :]
    M_jk = M_ell[j_arr[:, None], i_arr[None, :], :]
    knox_per_ell = (M_ik * M_jl + M_il * M_jk) \
                   / ((2.0 * ells + 1.0) * f_sky)
    # (n_spec, n_spec, n_ells)

    if signal_model.is_per_spectrum_bpwf:
        W3 = signal_model.bin_matrix_per_spectrum
        cov_4d = jnp.einsum('sbe,Sce,sSe->sbSc', W3, W3, knox_per_ell)
    else:
        # Shared window: kept as a rank-2 contraction.
        W = signal_model.bin_matrix
        cov_4d = jnp.einsum('be,ce,sSe->sbSc', W, W, knox_per_ell)
    return cov_4d.reshape(n_spec * n_bins, n_spec * n_bins)


def bandpower_covariance(signal_model: SignalModel,
                         instrument: Instrument,
                         fiducial_params: jnp.ndarray) -> jnp.ndarray:
    """Knox bandpower covariance matrix, for any binning.

    Args:
        signal_model:    Defines binning, freq pairs, and signal model.
        instrument:      Provides noise parameters.
        fiducial_params: Flat parameter array (same order as
                         signal_model.parameter_names) at which to
                         evaluate M = S + N.

    Returns:
        Covariance of shape (n_data, n_data), n_data = n_spectra × n_bins, in
        data-vector order. Bins are uncorrelated for synthetic binning and
        coupled for measured bandpower windows.
    """
    if signal_model.has_measured_bpwf:
        return bandpower_covariance_full(signal_model, instrument,
                                         fiducial_params)

    n_bins = signal_model.n_bins
    n_spec = len(signal_model.freq_pairs)

    blocks = bandpower_covariance_blocks(signal_model, instrument,
                                         fiducial_params)
    # (n_bins, n_spec, n_spec) -> (n_spec, n_bins, n_spec, n_bins), diagonal in bins.
    eye_b = jnp.eye(n_bins)
    cov_4d = blocks.transpose(1, 0, 2)[:, :, :, None] \
             * eye_b[None, :, None, :]
    return cov_4d.reshape(n_spec * n_bins, n_spec * n_bins)


def bandpower_covariance_full(signal_model: SignalModel,
                               instrument: Instrument,
                               fiducial_params: jnp.ndarray
                               ) -> jnp.ndarray:
    """Full (n_data, n_data) covariance with bin-bin coupling, analytic noise.

    For overlapping or measured bandpower windows; see ``_knox_full`` for the
    formula and its agreement with the per-bin blocks.
    """
    M_ell = _build_M_unbinned(signal_model, instrument, fiducial_params)
    return _knox_full(M_ell, signal_model, instrument.f_sky)


def bandpower_covariance_full_from_noise(
    signal_model: SignalModel,
    noise_nls: jnp.ndarray,
    f_sky: float,
    fiducial_params: jnp.ndarray,
) -> jnp.ndarray:
    """``bandpower_covariance_full`` from a (n_chan, n_ells) noise array.

    The noise must be beam-deconvolved (see
    ``bandpower_covariance_blocks_from_noise``).
    """
    M_ell = _build_M_signal_unbinned(signal_model, fiducial_params)
    n_chan = noise_nls.shape[0]
    for i in range(n_chan):
        M_ell = M_ell.at[i, i, :].add(noise_nls[i])
    return _knox_full(M_ell, signal_model, f_sky)


def bandpower_covariance_blocks(signal_model: SignalModel,
                                instrument: Instrument,
                                fiducial_params: jnp.ndarray,
                                ) -> jnp.ndarray:
    """Per-bin Knox covariance blocks, shape (n_bins, n_spec, n_spec).

    cond(block) = cond(M_b)², which exceeds fp64 for many-channel instruments;
    use ``bandpower_M_blocks`` for Fisher matrices.

    Raises:
        NotImplementedError: for measured bandpower windows, which couple bins.
            Use ``bandpower_covariance``.
    """
    if signal_model.has_measured_bpwf:
        raise NotImplementedError(
            "bandpower_covariance_blocks does not support measured BPWFs: "
            "overlapping bins couple through Σ_ℓ W_b(ℓ) W_{b'}(ℓ) / (2ℓ+1) "
            "and the per-bin block-diagonal Knox approximation breaks. "
            "Use bandpower_covariance_full or bandpower_covariance "
            "(which dispatches automatically).")
    M = _build_M(signal_model, instrument, fiducial_params)
    return _knox_blocks(M, signal_model, instrument.f_sky)


def bandpower_covariance_blocks_from_noise(
    signal_model: SignalModel,
    noise_nls: jnp.ndarray,
    f_sky: float,
    fiducial_params: jnp.ndarray,
    delensed_bb_override: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Per-bin Knox covariance from pre-computed noise arrays (traceable).

    Args:
        signal_model:    Defines binning, freq pairs, and signal model.
        noise_nls:       Noise N_ℓ [μK²] per channel, shape (n_chan, n_ells) on
                         signal_model.ells. Must be beam-deconvolved: the signal
                         has no B_ℓ² factor, so beam-convolved noise makes the
                         Fisher over-optimistic wherever B_ℓ² < 1. NILC outputs
                         are beam-deconvolved; raw anafast auto-spectra are not
                         (convert with ``instrument.deconvolve_noise_bb``).
        f_sky:           Sky fraction (for effective mode count).
        fiducial_params: Flat parameter array at which to evaluate the
                         signal part of M = S + N.
        delensed_bb_override: Residual lensing BB on signal_model.ells; see
                         ``SignalModel.cmb_bb_unbinned``.

    Returns:
        Per-bin covariance blocks, shape (n_bins, n_spec, n_spec).

    Raises:
        NotImplementedError: for measured bandpower windows. Use
            ``bandpower_covariance_full_from_noise``.
    """
    if signal_model.has_measured_bpwf:
        raise NotImplementedError(
            "bandpower_covariance_blocks_from_noise does not support "
            "measured BPWFs: bins couple through "
            "Σ_ℓ W_b(ℓ) W_{b'}(ℓ) / (2ℓ+1) and the per-bin block-diagonal "
            "Knox approximation breaks. Use "
            "bandpower_covariance_full_from_noise instead.")
    M = _build_M_from_noise(signal_model, noise_nls, fiducial_params,
                            delensed_bb_override=delensed_bb_override)
    return _knox_blocks(M, signal_model, f_sky)


def _build_M_from_noise(signal_model: SignalModel,
                        noise_nls: jnp.ndarray,
                        fiducial_params: jnp.ndarray,
                        delensed_bb_override: jnp.ndarray | None = None
                        ) -> jnp.ndarray:
    """Binned M = S + N from a (n_chan, n_ells) noise array, shape (n_chan, n_chan, n_bins)."""
    M = _build_M_signal(signal_model, fiducial_params,
                        delensed_bb_override=delensed_bb_override)
    W = signal_model.bin_matrix
    n_chan = noise_nls.shape[0]
    for i in range(n_chan):
        M = M.at[i, i, :].add(W @ noise_nls[i])
    return M


def bin_mode_counts(signal_model: SignalModel) -> np.ndarray:
    """Full-sky mode count Σ_{ℓ in b}(2ℓ+1) per bin; ν_b = f_sky × this.

    Returned as a static numpy array, so the product stays traceable in f_sky.
    """
    return np.array([(hi - lo + 1) * (lo + hi + 1)
                     for lo, hi in signal_model.bin_edges], dtype=float)


def bandpower_M_blocks(signal_model: SignalModel,
                       instrument: Instrument,
                       fiducial_params: jnp.ndarray) -> jnp.ndarray:
    """Per-bin channel covariance M_b = S_b + N_b, shape (n_bins, n_chan, n_chan).

    The input to ``fisher._fisher_from_M_blocks``, which needs only cond(M_b);
    the Knox block of the cross-spectra has cond(M_b)². Raises
    NotImplementedError for measured bandpower windows.
    """
    if signal_model.has_measured_bpwf:
        raise NotImplementedError(
            "bandpower_M_blocks requires synthetic (non-overlapping) bins; "
            "measured BPWFs couple bins. Use bandpower_covariance_full.")
    return _build_M(signal_model, instrument, fiducial_params).transpose(2, 0, 1)


def bandpower_M_blocks_from_noise(signal_model: SignalModel,
                                  noise_nls: jnp.ndarray,
                                  fiducial_params: jnp.ndarray,
                                  delensed_bb_override: jnp.ndarray | None = None
                                  ) -> jnp.ndarray:
    """``bandpower_M_blocks`` from a (n_chan, n_ells) noise array (traceable).

    The noise must be beam-deconvolved (see
    ``bandpower_covariance_blocks_from_noise``).
    """
    if signal_model.has_measured_bpwf:
        raise NotImplementedError(
            "bandpower_M_blocks_from_noise requires synthetic (non-overlapping) "
            "bins; measured BPWFs couple bins. Use "
            "bandpower_covariance_full_from_noise.")
    return _build_M_from_noise(
        signal_model, noise_nls, fiducial_params,
        delensed_bb_override=delensed_bb_override).transpose(2, 0, 1)


def knox_sigma_from_measured_spectrum(
    measured_cl: jnp.ndarray,
    bin_edges: list[tuple[int, int]],
    f_sky: float,
    *,
    partner_cl: jnp.ndarray | None = None,
    cross_cl: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Per-bin Knox standard deviation of one BB spectrum from its measured power.

    For a (cross-)spectrum between maps ``k`` and ``p`` in bin ``b``,

        Var(Ĉ_b) = [M_kk(b) M_pp(b) + M_kp(b)²] / ν_b,
        ν_b = f_sky × Σ_{ℓ in b} (2ℓ+1),

    where ``M_xy`` is the total measured bandpower (signal + residual + noise).

    Args:
        measured_cl:  ``(n_bins,)`` measured auto-power ``M_kk`` of map ``k``.
        bin_edges:    list of inclusive integer ``(lo, hi)`` ℓ-ranges.
        f_sky:        effective sky fraction, including any apodization mode
                      loss (e.g. ``w2²/w4``).
        partner_cl:   ``(n_bins,)`` partner auto-power ``M_pp``. Defaults to
                      ``measured_cl``.
        cross_cl:     ``(n_bins,)`` measured cross-power ``M_kp``. Defaults to
                      ``measured_cl`` (fully correlated maps).

    Returns:
        ``(n_bins,)`` standard deviation, in the units of ``measured_cl``;
        ``M_b sqrt(2/ν_b)`` with the defaults.
    """
    m_kk = jnp.asarray(measured_cl)
    m_pp = m_kk if partner_cl is None else jnp.asarray(partner_cl)
    m_kp = m_kk if cross_cl is None else jnp.asarray(cross_cl)
    nu = _nu_b(bin_edges, f_sky)
    var = (m_kk * m_pp + m_kp**2) / nu
    return jnp.sqrt(var)


def mc_bandpower_covariance(bandpowers: jnp.ndarray, *, hartlap: bool = True) -> jnp.ndarray:
    """Monte-Carlo sample covariance of binned bandpowers across sims.

    For cut-sky estimators whose covariance (including E→B leakage variance) is
    estimated from simulations. Pass the result to
    :class:`~augr.fisher.FisherForecast` as ``external_covariance=``.

    Args:
        bandpowers:
            ``(n_sims, n_data)`` debiased per-sim bandpowers, with ``n_data``
            the data-vector length ``n_spec × n_bins``.
        hartlap:
            Divide the sample covariance by the Hartlap factor
            ``h = (n_sims − n_data − 2) / (n_sims − 1)`` (Hartlap+ 2007,
            arXiv:astro-ph/0608064), so that its inverse is an unbiased
            precision matrix.

    Returns:
        ``(n_data, n_data)`` covariance.

    Raises:
        ValueError: if ``bandpowers`` is not 2-D, or if ``hartlap`` and
            ``n_sims ≤ n_data + 2`` (the factor is not positive).
    """
    x = jnp.asarray(bandpowers)
    if x.ndim != 2:
        raise ValueError(f"bandpowers must be 2-D (n_sims, n_data); got shape {x.shape}")
    n_sims, n_data = x.shape
    resid = x - jnp.mean(x, axis=0, keepdims=True)
    cov = (resid.T @ resid) / (n_sims - 1)
    if hartlap:
        if n_sims <= n_data + 2:
            raise ValueError(
                f"Hartlap correction needs n_sims > n_data + 2; got n_sims={n_sims}, "
                f"n_data={n_data}. Use more sims, fewer bins, or hartlap=False.")
        h = (n_sims - n_data - 2) / (n_sims - 1)
        cov = cov / h
    return cov
