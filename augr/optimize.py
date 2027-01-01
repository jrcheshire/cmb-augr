"""Differentiable sigma(r) for gradient-based instrument optimization.

Instrument parameters enter the Fisher matrix only through the noise covariance; the
Jacobian depends on the foreground and cosmological parameters and the channel
frequencies. It is computed once (:func:`make_optimization_context`), and only the
noise -> covariance -> Fisher path is traced.

- :func:`sigma_r_from_channels`: detector counts, NETs, beams and efficiencies.
- :func:`sigma_r_from_design`: aperture, f-number, focal-plane diameter, area fractions.
- :func:`sigma_r_from_external_cov`: a given bandpower covariance.

Usage:
    ctx = make_optimization_context(instrument, fg_model, cmb, fiducial,
                                    priors, fixed_params)
    grad_fn = jax.grad(sigma_r_from_channels, argnums=0)
    d_sigma_d_ndet = grad_fn(ctx.n_det, ctx.net, ctx.beam, ctx.eta,
                             ctx, mission_years=5.0, f_sky=0.7)
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from augr.covariance import bandpower_M_blocks_from_noise, bin_mode_counts
from augr.delensing import AUTO_N_L_SAMPLE, LensingSpectra, delens_residual_bb
from augr.fisher import (
    _fisher_from_blocks,
    _fisher_from_full,
    _fisher_from_M_blocks,
    spectra_to_channel_matrix,
)
from augr.instrument import (
    Instrument,
    beam_bl,
    noise_nl_continuous,
    white_noise_power_continuous,
)
from augr.signal import SignalModel, flatten_params
from augr.telescope import (
    ThermalSpec,
    beam_fwhm_arcmin,
    count_pixels_continuous,
    horn_diameter,
    photon_noise_net_jax,
)

# Alias of fisher._fisher_from_blocks.
_fisher_from_blocks_solve = _fisher_from_blocks


def _combined_white_nl_bb(n_det: jnp.ndarray,
                          net: jnp.ndarray,
                          beam: jnp.ndarray,
                          eta: jnp.ndarray,
                          ells: jnp.ndarray,
                          mission_years: float,
                          f_sky: float) -> jnp.ndarray:
    """Inverse-variance-combined white polarization noise N_l^BB [uK^2 sr] on ``ells``.

    1/f is left out: the QE reconstruction is dominated by the E/B lensing peak
    (l ~ 500-2000), where it is negligible. ``net`` / ``beam`` / ``eta`` may be scalars,
    broadcast across the channels of ``n_det``.

    Accumulate the inverse weight as ``b_l**2 / w_inv``, never as ``1 / (w_inv / b_l**2)``:
    for a wide beam the latter overflows to ``inf``, and the backward pass then evaluates
    ``0 * inf`` = NaN.
    """
    n_chan = n_det.shape[0]
    net, beam, eta = (jnp.broadcast_to(jnp.asarray(x, dtype=float), (n_chan,))
                      for x in (net, beam, eta))
    inv = jnp.zeros_like(ells, dtype=float)
    for i in range(n_chan):
        w_inv_i = white_noise_power_continuous(
            net[i], n_det[i], eta[i], mission_years, f_sky)
        inv = inv + beam_bl(ells, beam[i]) ** 2 / w_inv_i
    return 1.0 / inv


def _delens_from_combined_bb(spectra: LensingSpectra,
                             nl_bb: jnp.ndarray,
                             ls: jnp.ndarray,
                             l_max_qe: int,
                             n_iter: int,
                             remat: bool = True,
                             fullsky: bool = True,
                             n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
                             l_batch: int = 1) -> jnp.ndarray:
    """Residual lensing BB on ``ls`` from the combined polarization noise alone.

    ``nl_bb`` is on ``spectra.ells``; the other noise spectra follow from it as
    ``nl_ee = nl_bb`` and ``nl_tt = nl_bb / 2``. Differentiable in ``nl_bb``.
    """
    return delens_residual_bb(
        spectra, nl_bb / 2.0, nl_bb, nl_bb,
        ls=ls, L_max=l_max_qe, l_max_qe=l_max_qe, n_iter=n_iter,
        remat=remat, fullsky=fullsky, n_L_sample=n_L_sample,
        l_batch=l_batch)


@dataclass(frozen=True)
class DelensCoupling:
    """Design-dependent residual lensing BB from an iterative-QE solve.

    Build with :meth:`build` at a reference design and call :meth:`residual` per design.
    Every evaluation is a full solve, exact at every design; for a first-order
    approximation see ``make_optimization_context(delens='linearized')``.

    The solver settings (``remat``, ``fullsky``, ``n_L_sample``, ``l_batch``) must enter
    both :meth:`build` and :meth:`residual`, so that the residual at the reference design
    reproduces ``cl_bb_res0`` and both solves are checkpointed.
    """

    spectra: LensingSpectra
    ls: jnp.ndarray            # ell grid of the residual
    ells: jnp.ndarray          # noise grid (spectra.ells)
    l_max_qe: int
    n_iter: int
    nl_bb0: jnp.ndarray        # reference combined white nl_bb (on ells)
    cl_bb_res0: jnp.ndarray    # reference residual (on ls)
    remat: bool = True         # gradient-checkpoint the QE scans
    fullsky: bool = True       # full-sky Wigner-3j QE (JAX backend); False = flat-sky
    n_L_sample: int | str | None = AUTO_N_L_SAMPLE  # full-sky N_0 L grid; None = every L
    l_batch: int = 1           # full-sky only: L values vmapped per map step

    @classmethod
    def build(
        cls,
        *,
        lensing_spectra: LensingSpectra,
        n_det,
        net,
        beam,
        eta,
        mission_years: float,
        f_sky: float,
        l_max_qe: int = 1000,
        n_iter: int = 5,
        ls: jnp.ndarray | None = None,
        remat: bool = True,
        fullsky: bool = True,
        n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
        l_batch: int = 1,
    ) -> DelensCoupling:
        """Solve the delensing once at a reference design.

        Args:
            lensing_spectra: LensingSpectra for the QE.
            n_det, net, beam, eta: Per-channel arrays of the reference design, as returned by
                :func:`design_to_channels` (NET [μK√s], beam FWHM [arcmin]).
            mission_years, f_sky: Integration time [years] and the sky fraction it covers.
            l_max_qe:   Maximum QE multipole (also the maximum reconstructed L).
            n_iter:     Delensing iterations.
            ls:         Multipoles of the residual (default 2..300).
            remat:      Gradient-checkpoint the QE scans: same values, and the memory
                of the backward pass stays bounded at large ``l_max_qe``.
            fullsky:    True: full-sky Wigner-3j QE. False: flat-sky Gauss-Legendre QE.
            n_L_sample: Full-sky N_0 L grid: ``"auto"`` =
                :func:`augr.delensing.default_n_L_sample`, ``None`` = every L.
            l_batch:    Full-sky only; L values vmapped per map step.

        Pass the resulting :attr:`cl_bb_res0` (on :attr:`ls`) to the forecast's
        ``SignalModel`` as ``delensed_bb``, so that the model matches the simulations at the
        reference design.
        """
        ells = lensing_spectra.ells
        ls_arr = jnp.arange(2, 301, dtype=float) if ls is None else jnp.asarray(ls)
        nl_bb0 = _combined_white_nl_bb(
            jnp.asarray(n_det), jnp.asarray(net), jnp.asarray(beam), jnp.asarray(eta),
            ells, mission_years, f_sky)
        cl_res0 = _delens_from_combined_bb(
            lensing_spectra, nl_bb0, ls_arr, l_max_qe, n_iter, remat,
            fullsky=fullsky, n_L_sample=n_L_sample, l_batch=l_batch)
        return cls(
            spectra=lensing_spectra,
            ls=ls_arr,
            ells=ells,
            l_max_qe=int(l_max_qe),
            n_iter=int(n_iter),
            nl_bb0=nl_bb0,
            cl_bb_res0=cl_res0,
            remat=bool(remat),
            fullsky=bool(fullsky),
            n_L_sample=(n_L_sample if n_L_sample is None or isinstance(n_L_sample, str)
                        else int(n_L_sample)),
            l_batch=int(l_batch),
        )

    def residual(self, n_det, net, beam, eta, mission_years, f_sky):
        """Residual lensing ``C_ell^BB`` on :attr:`ls` for this design (arguments as :meth:`build`).

        Differentiable in the design arguments; equals :attr:`cl_bb_res0` at the reference.
        """
        nl_bb = _combined_white_nl_bb(
            jnp.asarray(n_det), jnp.asarray(net), jnp.asarray(beam), jnp.asarray(eta),
            self.ells, mission_years, f_sky)
        return _delens_from_combined_bb(
            self.spectra, nl_bb, self.ls, self.l_max_qe, self.n_iter,
            self.remat, fullsky=self.fullsky, n_L_sample=self.n_L_sample,
            l_batch=self.l_batch)


@dataclass(frozen=True)
class OptimizationContext:
    """Quantities that stay fixed during instrument optimization.

    Built by :func:`make_optimization_context`.

    Attributes:
        signal_model: SignalModel (defines frequencies and binning).
        J_blocks:     Jacobian reshaped to (n_bins, n_spec, n_free).
        J:            Full Jacobian (n_data, n_free), n_data = n_spec * n_bins, for the
                      dense solve in :func:`sigma_r_from_external_cov`.
        fiducial_params: Flat parameter array for signal evaluation.
        prior_diag:   1/sigma^2 for each free parameter (0 = no prior).
        r_idx:        Index of 'r' in the free parameter list.
        ells:         Multipole grid from the signal model.
        n_det:        Initial detector counts, shape (n_chan,).
        net:          Initial NETs per detector [μK√s], shape (n_chan,).
        beam:         Initial beam FWHM [arcmin], shape (n_chan,).
        eta:          Initial total efficiency per channel, shape (n_chan,).
        freqs:        Channel frequencies [GHz], tuple of floats.
        delens_*:     Delensing settings and reference solve; unused when
                      ``delens_mode`` is None.
    """

    signal_model: SignalModel
    J_blocks: jnp.ndarray
    J: jnp.ndarray
    fiducial_params: jnp.ndarray
    prior_diag: jnp.ndarray
    r_idx: int
    ells: jnp.ndarray
    n_det: jnp.ndarray
    net: jnp.ndarray
    beam: jnp.ndarray
    eta: jnp.ndarray
    freqs: tuple[float, ...]

    # Design-dependent delensing; see make_optimization_context(delens=...).
    delens_mode: str | None = None            # None | 'recompute' | 'linearized'
    lensing_spectra: LensingSpectra | None = None
    delens_ls: jnp.ndarray | None = None      # ell grid of cl_bb_res
    delens_ells: jnp.ndarray | None = None    # noise grid for delensing (spectra.ells)
    delens_l_max_qe: int = 1000
    delens_n_iter: int = 5
    delens_cl_bb_res0: jnp.ndarray | None = None  # reference residual (on delens_ls)
    delens_nl_bb0: jnp.ndarray | None = None      # reference combined nl_bb (on delens_ells)
    delens_jac: jnp.ndarray | None = None         # d(cl_bb_res)/d(nl_bb), linearized mode
    delens_remat: bool = True                     # gradient-checkpoint the QE scans
    delens_fullsky: bool = True                   # full-sky Wigner-3j QE (JAX); False = flat-sky
    delens_n_L_sample: int | str | None = AUTO_N_L_SAMPLE  # full-sky N_0 L grid; None = every L
    delens_l_batch: int = 1                       # full-sky only: L values vmapped per map step


def make_optimization_context(
    instrument: Instrument,
    foreground_model,
    cmb_spectra,
    fiducial_params: dict[str, float],
    priors: dict[str, float] | None = None,
    fixed_params: list[str] | None = None,
    *,
    delens: str | None = None,
    lensing_spectra: LensingSpectra | None = None,
    delens_l_max_qe: int = 1000,
    delens_n_iter: int = 5,
    delens_ls: jnp.ndarray | None = None,
    delens_remat: bool = True,
    delens_fullsky: bool = True,
    delens_n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
    delens_l_batch: int = 1,
    depth_f_sky: float | None = None,
    **signal_kwargs,
) -> OptimizationContext:
    """One-time setup for differentiable sigma(r) optimization.

    Builds the SignalModel, its Jacobian, the prior diagonal and the initial channel
    arrays.

    Args:
        instrument:      Reference instrument (defines frequencies, structure).
        foreground_model: ForegroundModel (Gaussian or Moment).
        cmb_spectra:     CMBSpectra instance.
        fiducial_params: Dict of fiducial parameter values.
        priors:          Dict mapping param name -> prior sigma. Names that are not free
                         parameters are ignored.
        fixed_params:    List of params to hold fixed.
        delens:          Design-dependent delensing: None (off), 'recompute' (a QE solve
                         per evaluation, exact) or 'linearized' (d(cl_bb_res)/d(nl_bb)
                         computed once by reverse mode, O(n_ls) solves, then applied
                         linearly). Requires ``lensing_spectra`` and sets ``delensed_bb``.
        lensing_spectra: LensingSpectra for the QE delensing (delens only).
        delens_ls:       ell grid for the residual (default 2..300; must span the
                         SignalModel [ell_min, ell_max]).
        delens_l_max_qe, delens_n_iter, delens_remat, delens_fullsky,
            delens_n_L_sample, delens_l_batch: Solver settings, static; see
                         :meth:`DelensCoupling.build`.
        depth_f_sky:     Sky fraction the integration time covers in the reference
                         delensing noise (delens only; default ``instrument.f_sky``). Pass
                         the value given to :func:`sigma_r_from_channels`, so that the
                         reference matches the per-evaluation noise.
        **signal_kwargs: Passed to SignalModel (ell_min, ell_max, delta_ell,
                         ell_per_bin_below, delensed_bb, etc.)

    Returns:
        OptimizationContext.
    """
    priors = priors or {}
    fixed_params = fixed_params or []

    # Reference channel parameters, also the reference point for delensing.
    channels = instrument.channels
    n_det = jnp.array([float(ch.n_detectors) for ch in channels])
    net = jnp.array([ch.net_per_detector for ch in channels])
    beam = jnp.array([ch.beam_fwhm_arcmin for ch in channels])
    eta = jnp.array([ch.efficiency.total for ch in channels])
    freqs = tuple(ch.nu_ghz for ch in channels)

    # Reference delensing solve. It puts the SignalModel in delensed mode (A_lens
    # drops out; the residual does not depend on r, so the Jacobian is fixed) and is
    # the linearization point.
    if delens not in (None, "recompute", "linearized"):
        raise ValueError(
            f"delens must be None, 'recompute', or 'linearized'; got {delens!r}")
    delens_ls_arr = delens_nl_bb0 = delens_cl_bb_res0 = delens_jac = None
    delens_ells_arr = None
    if delens is not None:
        if lensing_spectra is None:
            raise ValueError(
                "delens requires lensing_spectra=load_lensing_spectra(...).")
        if "delensed_bb" in signal_kwargs:
            raise ValueError(
                "delens=... owns delensed_bb; do not also pass it in "
                "signal_kwargs.")
        delens_ells_arr = lensing_spectra.ells
        delens_ls_arr = (jnp.arange(2, 301, dtype=float)
                         if delens_ls is None else delens_ls)
        delens_nl_bb0 = _combined_white_nl_bb(
            n_det, net, beam, eta, delens_ells_arr,
            instrument.mission_duration_years,
            instrument.f_sky if depth_f_sky is None else depth_f_sky)
        delens_cl_bb_res0 = _delens_from_combined_bb(
            lensing_spectra, delens_nl_bb0, delens_ls_arr,
            delens_l_max_qe, delens_n_iter, delens_remat,
            fullsky=delens_fullsky, n_L_sample=delens_n_L_sample,
            l_batch=delens_l_batch)
        if delens == "linearized":
            # d(cl_bb_res)/d(nl_bb) at the reference; O(n_ls) solves.
            delens_jac = jax.jacrev(
                lambda nlbb: _delens_from_combined_bb(
                    lensing_spectra, nlbb, delens_ls_arr,
                    delens_l_max_qe, delens_n_iter,
                    delens_remat, fullsky=delens_fullsky,
                    n_L_sample=delens_n_L_sample,
                    l_batch=delens_l_batch))(delens_nl_bb0)
        signal_kwargs = dict(signal_kwargs)
        signal_kwargs["delensed_bb"] = delens_cl_bb_res0
        signal_kwargs["delensed_bb_ells"] = delens_ls_arr

    sig = SignalModel(instrument, foreground_model, cmb_spectra, **signal_kwargs)

    # Parameter bookkeeping
    all_names = sig.parameter_names
    free_names = [n for n in all_names if n not in set(fixed_params)]
    free_idx = jnp.array([all_names.index(n) for n in free_names])

    params = flatten_params(fiducial_params, all_names)

    J_full = sig.jacobian(params)  # (n_data, n_all_params)
    J = J_full[:, free_idx]  # (n_data, n_free)

    n_spec = len(sig.freq_pairs)
    n_bins = sig.n_bins
    J_blocks = J.reshape(n_spec, n_bins, -1).transpose(1, 0, 2)

    # Prior diagonal: 1/sigma^2 for each free param, 0 if no prior
    prior_diag = jnp.zeros(len(free_names))
    for name, sigma_prior in priors.items():
        if name in free_names:
            idx = free_names.index(name)
            prior_diag = prior_diag.at[idx].set(1.0 / sigma_prior**2)

    r_idx = free_names.index("r")

    return OptimizationContext(
        signal_model=sig,
        J_blocks=J_blocks,
        J=J,
        fiducial_params=params,
        prior_diag=prior_diag,
        r_idx=r_idx,
        ells=sig.ells,
        n_det=n_det,
        net=net,
        beam=beam,
        eta=eta,
        freqs=freqs,
        delens_mode=delens,
        lensing_spectra=lensing_spectra,
        delens_ls=delens_ls_arr,
        delens_ells=delens_ells_arr,
        delens_l_max_qe=delens_l_max_qe,
        delens_remat=delens_remat,
        delens_fullsky=delens_fullsky,
        delens_n_L_sample=delens_n_L_sample,
        delens_l_batch=delens_l_batch,
        delens_n_iter=delens_n_iter,
        delens_cl_bb_res0=delens_cl_bb_res0,
        delens_nl_bb0=delens_nl_bb0,
        delens_jac=delens_jac,
    )


def sigma_r_from_channels(
    n_det: jnp.ndarray,
    net: jnp.ndarray,
    beam_fwhm: jnp.ndarray,
    eta_total: jnp.ndarray,
    ctx: OptimizationContext,
    mission_years: float = 5.0,
    f_sky: float = 0.7,
    knee_ell: jnp.ndarray | float = 0.0,
    alpha_knee: jnp.ndarray | float = 1.0,
    depth_f_sky: float | None = None,
) -> jnp.ndarray:
    """Differentiable marginalized sigma(r) from channel-level instrument parameters.

    The four positional arrays are differentiable; channel frequencies are fixed by
    ``ctx``. Shares ``fisher._fisher_from_M_blocks`` with ``FisherForecast.sigma``, and the
    two agree to fp64 precision.

    Args:
        n_det:       Detector counts per channel (continuous), shape (n_chan,).
        net:         NET per detector [μK√s], shape (n_chan,).
        beam_fwhm:   Beam FWHM [arcmin], shape (n_chan,).
        eta_total:   Total efficiency per channel, shape (n_chan,).
        ctx:         OptimizationContext.
        mission_years: Mission duration [years].
        f_sky:       Sky fraction of the analysis (Knox mode count).
        knee_ell:    1/f knee multipole (scalar or per-channel; 0 = white).
        alpha_knee:  1/f spectral index (scalar or per-channel).
        depth_f_sky: Sky fraction the integration time covers, for map depth and
                     delensing noise (default ``f_sky``). A full-sky survey analysed on a
                     mask takes ``1.0`` here and the mask's fraction in ``f_sky``.

    Returns:
        Scalar sigma(r).
    """
    ells = ctx.ells
    n_chan = n_det.shape[0]
    f_depth = f_sky if depth_f_sky is None else depth_f_sky

    knee_arr = jnp.broadcast_to(jnp.asarray(knee_ell), (n_chan,))
    alpha_arr = jnp.broadcast_to(jnp.asarray(alpha_knee), (n_chan,))

    # (n_chan, n_ells)
    noise_nls = jnp.stack(
        [
            noise_nl_continuous(
                net[i],
                n_det[i],
                beam_fwhm[i],
                eta_total[i],
                ells,
                mission_years,
                f_depth,
                knee_arr[i],
                alpha_arr[i],
            )
            for i in range(n_chan)
        ]
    )

    # Residual lensing BB of this design, which replaces delensed_bb in the covariance.
    delensed_override = None
    if ctx.delens_mode is not None:
        nl_bb_del = _combined_white_nl_bb(
            n_det, net, beam_fwhm, eta_total, ctx.delens_ells,
            mission_years, f_depth)
        if ctx.delens_mode == "recompute":
            cl_res = _delens_from_combined_bb(
                ctx.lensing_spectra, nl_bb_del, ctx.delens_ls,
                ctx.delens_l_max_qe, ctx.delens_n_iter, ctx.delens_remat,
                fullsky=ctx.delens_fullsky, n_L_sample=ctx.delens_n_L_sample,
                l_batch=ctx.delens_l_batch)
        else:  # 'linearized': cl_bb_res0 + J (nl_bb - nl_bb0)
            cl_res = ctx.delens_cl_bb_res0 + ctx.delens_jac @ (
                nl_bb_del - ctx.delens_nl_bb0)
        delensed_override = jnp.interp(ells, ctx.delens_ls, cl_res)

    # Per-bin channel covariance M_b = S_b + N_b: (n_bins, n_chan, n_chan)
    M_blocks = bandpower_M_blocks_from_noise(
        ctx.signal_model, noise_nls, ctx.fiducial_params,
        delensed_bb_override=delensed_override,
    )
    nu = f_sky * jnp.asarray(bin_mode_counts(ctx.signal_model))

    # Fisher matrix Σ_b J_bᵀ Σ_b⁻¹ J_b, evaluated in channel space.
    dM_blocks = spectra_to_channel_matrix(
        ctx.J_blocks.transpose(0, 2, 1), ctx.signal_model.freq_pairs, n_chan)
    F = _fisher_from_M_blocks(dM_blocks, M_blocks, nu)

    F = F + jnp.diag(ctx.prior_diag)

    F_inv = jnp.linalg.inv(F)
    return jnp.sqrt(F_inv[ctx.r_idx, ctx.r_idx])


def sigma_r_from_external_cov(
    external_covariance: jnp.ndarray,
    ctx: OptimizationContext,
) -> jnp.ndarray:
    """Differentiable sigma(r) from a full bandpower covariance.

    ``F = J^T C^-1 J`` plus the prior diagonal, inverted for ``sqrt((F^-1)_rr)``: the
    traceable equivalent of ``FisherForecast(external_covariance=...).sigma("r")``.

    Args:
        external_covariance: ``(n_data, n_data)`` bandpower covariance,
            ``n_data = n_spec x n_bins`` (``n_bins`` for a single cleaned map), on the
            binning of ``ctx.signal_model``, e.g. ``mc_cutsky_bandpowers(...).covariance``.
        ctx: OptimizationContext built on the cleaned-map ``SignalModel``.

    Returns:
        Scalar sigma(r).
    """
    F = _fisher_from_full(ctx.J, jnp.asarray(external_covariance))
    F = F + jnp.diag(ctx.prior_diag)
    F_inv = jnp.linalg.inv(F)
    return jnp.sqrt(F_inv[ctx.r_idx, ctx.r_idx])


def design_to_channels(
    aperture_m,
    f_number,
    fp_diameter_m,
    area_fractions,
    freqs_per_group: tuple[tuple[float, ...], ...],
    *,
    net_override=None,
    illumination_factor: float = 1.22,
    packing_efficiency: float = 0.80,
    extra_loading=None,
    thermal: ThermalSpec | None = None,
    fractional_bandwidth: float = 0.25,
):
    """Differentiable telescope design -> per-channel ``(n_det, net, beam)``.

    - Horn diameter ``d = 2 F lambda`` at the lowest band of each pixel group (Griffin 2002).
    - Pixel count (continuous) from the hex cell area and the group's share
      ``area_fractions[g] * pi (fp_diameter / 2)^2`` of the focal plane.
    - Bands of a dichroic group share the horn: ``n_det = 2 * n_pixels`` (dual-pol) in each.
    - NET from photon noise (:func:`augr.telescope.photon_noise_net_jax`).
    - Beam FWHM from the single aperture (:func:`augr.telescope.beam_fwhm_arcmin`).

    Args:
        aperture_m:      Primary mirror diameter [m].
        f_number:        Focal ratio f/D.
        fp_diameter_m:   Usable focal plane diameter [m].
        area_fractions:  Focal-plane area allocation per group, shape ``(n_groups,)``.
        freqs_per_group: Static per-group frequency tuples [GHz], e.g.
                         ``((20.,), (35.,), (80., 115.), ...)``.
        net_override:    Per-channel NETs [μK√s] that replace the photon-noise NET, shape
                         ``(n_chan,)`` in flattened-group order. ``extra_loading``,
                         ``thermal`` and ``fractional_bandwidth`` are then unused.
        illumination_factor: FWHM = factor x lambda/D (1.22 for Airy).
        packing_efficiency:  Fraction of ideal hex packing achieved.
        extra_loading:   Traceable ``n_extra(nu_hz) -> occupation`` added to every band's
                         loading, e.g. ``config.galactic_extra_loading()``.
        thermal:         :class:`augr.telescope.ThermalSpec` (temperature, emissivity,
                         ``eta_optical``, ``extra_stages``); default ``ThermalSpec()``
                         (4 K, 1%, eta 0.35).
        fractional_bandwidth: Delta nu / nu of every band's top-hat in the NET integral.

    Returns:
        ``(n_det, net, beam)`` with NET in [μK√s] and beam FWHM in [arcmin], each
        ``(n_chan,)`` in flattened ``freqs_per_group`` order.
    """
    th = ThermalSpec() if thermal is None else thermal
    a_fp = jnp.pi * (fp_diameter_m / 2.0) ** 2
    n_det_list, beam_list, net_list = [], [], []
    chan_idx = 0
    for g, freqs in enumerate(freqs_per_group):
        nu_low = min(freqs)  # static (Python float)
        d_horn = horn_diameter(nu_low, f_number)
        a_cell = (jnp.sqrt(3.0) / 2.0) * d_horn**2  # hex cell area
        a_alloc = area_fractions[g] * a_fp
        n_pixels = count_pixels_continuous(a_alloc, a_cell, packing_efficiency)
        n_det_group = 2.0 * n_pixels  # dual-pol; dichroic bands share the horn
        for nu in freqs:
            n_det_list.append(n_det_group)
            beam_list.append(beam_fwhm_arcmin(nu, aperture_m, illumination_factor))
            if net_override is not None:
                net_list.append(net_override[chan_idx])
            else:
                net_list.append(photon_noise_net_jax(
                    nu,
                    fractional_bandwidth=fractional_bandwidth,
                    T_telescope=th.T_telescope_K,
                    emissivity=th.emissivity,
                    eta_optical=th.eta_optical,
                    extra_loading=extra_loading,
                    extra_stages=th.extra_stages,
                ))
            chan_idx += 1
    return jnp.stack(n_det_list), jnp.stack(net_list), jnp.stack(beam_list)


def sigma_r_from_design(
    aperture_m: jnp.ndarray,
    f_number: jnp.ndarray,
    fp_diameter_m: jnp.ndarray,
    area_fractions: jnp.ndarray,
    ctx: OptimizationContext,
    freqs_per_group: tuple[tuple[float, ...], ...],
    mission_years: float = 5.0,
    f_sky: float = 0.7,
    net_override: jnp.ndarray | None = None,
    illumination_factor: float = 1.22,
    packing_efficiency: float = 0.80,
    eta_total: jnp.ndarray | float = 0.50,
    knee_ell: jnp.ndarray | float = 0.0,
    alpha_knee: jnp.ndarray | float = 1.0,
    extra_loading=None,
    thermal: ThermalSpec | None = None,
    fractional_bandwidth: float = 0.25,
    depth_f_sky: float | None = None,
) -> jnp.ndarray:
    """Differentiable marginalized sigma(r) from telescope design parameters.

    :func:`design_to_channels` followed by :func:`sigma_r_from_channels`.

    Args:
        aperture_m:      Primary mirror diameter [m].
        f_number:        Focal ratio f/D.
        fp_diameter_m:   Usable focal plane diameter [m].
        area_fractions:  Focal plane area allocation per group, shape (n_groups,).
        ctx:             OptimizationContext, with channels in flattened
                         ``freqs_per_group`` order.
        freqs_per_group: Channel frequencies per pixel group [GHz],
                         e.g. ((30., 40.), (85., 150.), (220., 340.)).
        eta_total:       Total efficiency (scalar or per-channel).
        mission_years, f_sky, knee_ell, alpha_knee, depth_f_sky: See
                         :func:`sigma_r_from_channels`.
        net_override, illumination_factor, packing_efficiency, extra_loading, thermal,
            fractional_bandwidth: See :func:`design_to_channels`.

    Returns:
        Scalar sigma(r).
    """
    n_det_arr, net_arr, beam_arr = design_to_channels(
        aperture_m,
        f_number,
        fp_diameter_m,
        area_fractions,
        freqs_per_group,
        net_override=net_override,
        illumination_factor=illumination_factor,
        packing_efficiency=packing_efficiency,
        extra_loading=extra_loading,
        thermal=thermal,
        fractional_bandwidth=fractional_bandwidth,
    )

    eta_arr = (
        jnp.full(n_det_arr.shape, eta_total) if jnp.ndim(eta_total) == 0 else eta_total
    )

    return sigma_r_from_channels(
        n_det_arr,
        net_arr,
        beam_arr,
        eta_arr,
        ctx,
        mission_years,
        f_sky,
        knee_ell,
        alpha_knee,
        depth_f_sky,
    )
