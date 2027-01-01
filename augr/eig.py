"""Expected-information-gain (EIG) objectives for cost-constrained design.

The Gaussian utilities are scalars of one posterior Fisher matrix,
``F_post = J^T Sigma^-1 J + diag(prior)``, differentiable in the covariance ``Sigma``:

- r-marginal EIG, ``log(sigma_prior_r / sigma_post(r))``: has the same optimal design as
  minimizing sigma(r).
- D-optimal EIG, ``0.5 * logdet(F_post)``: joint information on r and the nuisances.

The Hamimeche-Lewis EIG (:func:`hl_eig_from_external_cov`) is the r-marginal
``E_{d ~ p(d)} [ KL( P_HL(r | d) || prior(r) ) ]``, by nested Monte Carlo over the analytic
likelihood, with ``(A_lens, A_res)`` marginalized. It is value-only: the likelihood inverts
the covariance on the host, so ``jax.grad`` through it fails. The HL ``log_prob`` has no
``logdet`` term, so the estimate is exact only in the limit of many modes.

:func:`design_objective` and :func:`physical_design_objective` run the map-based forward and
add a soft budget penalty (:mod:`augr.cost`). See ``docs/optimization.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from augr.cleaning import Cleaner
from augr.cost import CostModel, aperture_from_fwhm, budget_penalty, total_error_r
from augr.fisher import _fisher_from_full
from augr.optimize import DelensCoupling, OptimizationContext, design_to_channels
from augr.optimize_mapbased import w_inv_from_noise_design
from augr.spectrum_stages import CutskyMCContext, mc_cutsky_cov_traced

_OBJECTIVES = ("marginal_eig_r", "d_optimal", "sigma_r", "hl_eig")


def posterior_fisher_from_external_cov(cov, ctx: OptimizationContext):
    """Posterior Fisher ``F = J^T cov^-1 J + diag(1/sigma_prior^2)``, ``(n_free, n_free)``.

    Differentiable in ``cov`` ``(n_data, n_data)``; ``ctx`` supplies ``J`` and the priors.
    """
    F = _fisher_from_full(ctx.J, jnp.asarray(cov))
    return F + jnp.diag(ctx.prior_diag)


def marginal_eig_r_from_external_cov(
    cov, ctx: OptimizationContext, *, sigma_prior_r: float = 1.0
):
    """r-marginal Gaussian EIG ``log(sigma_prior_r / sigma_post(r))`` [nats].

    Differentiable in ``cov``. ``sigma_prior_r`` is an additive offset only: it is not
    added to the Fisher matrix and does not move the optimal design.
    """
    F = posterior_fisher_from_external_cov(cov, ctx)
    sigma_r = jnp.sqrt(jnp.linalg.inv(F)[ctx.r_idx, ctx.r_idx])
    return jnp.log(sigma_prior_r) - jnp.log(sigma_r)


def delta_r_from_residual(cov, residual_bandpower, ctx: OptimizationContext):
    """Linear bias on r from an unmodelled residual, ``[F^-1 J^T C^-1 Delta D]_r``.

    The traceable form of :meth:`augr.fisher.FisherForecast.parameter_bias`, with the same
    sign: a positive residual shape along ``J_r`` gives a positive bias (Stompor+ 2016,
    arXiv:1609.03807; Amara & Refregier 2008, arXiv:0710.5171).

    Args:
        cov: ``(n_data, n_data)`` bandpower covariance.
        residual_bandpower: ``Delta D``, shape ``(n_data,)``: the part of the data that the
            fit does not describe, e.g. ``CutskyMCTraced.fg_residual_bandpower``.
        ctx: The fit. If it carries an ``A_res`` amplitude whose template matches the
            residual's shape, the fit absorbs the residual and the bias is smaller.

    Returns:
        Scalar bias on r, differentiable in ``cov`` and ``residual_bandpower``.
    """
    F = posterior_fisher_from_external_cov(cov, ctx)
    d = jnp.asarray(residual_bandpower)
    rhs = ctx.J.T @ jnp.linalg.solve(jnp.asarray(cov), d)
    return jnp.linalg.solve(F, rhs)[ctx.r_idx]


def sigma_r_from_posterior_fisher(cov, ctx: OptimizationContext):
    """Marginalized ``sigma(r)`` from :func:`posterior_fisher_from_external_cov`."""
    F = posterior_fisher_from_external_cov(cov, ctx)
    return jnp.sqrt(jnp.linalg.inv(F)[ctx.r_idx, ctx.r_idx])


def gaussian_eig_from_external_cov(
    cov, ctx: OptimizationContext, *, prior_fisher_logdet=None
):
    """D-optimal Gaussian EIG ``0.5 * logdet(F_post)`` [nats], over all free parameters.

    With ``prior_fisher_logdet`` the result is ``0.5 * (logdet F_post - logdet F_prior)``.
    Without it (required when some parameter has no prior, where ``logdet F_prior`` is
    undefined) the value carries a design-independent offset.
    """
    F = posterior_fisher_from_external_cov(cov, ctx)
    _sign, logdet = jnp.linalg.slogdet(F)
    eig = 0.5 * logdet
    if prior_fisher_logdet is not None:
        eig = eig - 0.5 * prior_fisher_logdet
    return eig


def _trapezoid_log_weights(grid: np.ndarray) -> np.ndarray:
    """Log of the trapezoid quadrature weights for a 1-D ``grid`` (numpy)."""
    diffs = np.diff(grid)
    w = np.empty_like(grid, dtype=float)
    w[0] = diffs[0] / 2.0
    w[-1] = diffs[-1] / 2.0
    w[1:-1] = (diffs[:-1] + diffs[1:]) / 2.0
    return np.log(w)


@dataclass(frozen=True)
class HLEIGContext:
    """Design-independent grid and linear basis for the HL-EIG estimator.

    Built once by :meth:`build` and reused for every design; the design enters
    :func:`hl_eig_from_external_cov` through the covariance and mean bandpower.
    """

    signal_model: object
    fid_vec: jax.Array  # (n_data,) fiducial param vector, parameter_names order
    layout: object  # SpectrumLayout
    nuis: object  # augr.sbc.NuisanceGrid
    pred_flat: jax.Array  # (n_grid * n_al * n_ar, n_bins) linear prediction grid
    base: jax.Array  # (n_bins,) data_vector(r=0, A_lens=0, A_res=0)
    t_r: jax.Array  # (n_bins,) d data_vector / d r
    t_l: jax.Array  # (n_bins,) d data_vector / d A_lens
    t_res: jax.Array  # (n_bins,) d data_vector / d A_res
    r_grid: np.ndarray  # (n_grid,)
    logprior_r: jax.Array  # (n_grid,) Gaussian r log-prior (unnormalized)
    log_w: jax.Array  # (n_grid,) trapezoid log quadrature weights
    sigma_prior_r: float
    r_fid: float
    floated: frozenset
    prior_sig: dict

    @property
    def n_grid(self) -> int:
        """Number of r grid points."""
        return int(self.r_grid.size)

    @classmethod
    def build(
        cls,
        *,
        template_ells,
        template_cl,
        f_sky: float,
        r_fid: float = 0.0,
        floated=frozenset({"A_lens", "A_res"}),
        prior_sig=None,
        sigma_prior_r: float = 1.0,
        n_grid: int = 400,
        n_sigma_grid: float = 6.0,
        n_nuis_grid: int = 41,
        n_sigma_nuis: float = 5.0,
        ell_min: int = 2,
        ell_max: int = 180,
        delta_ell: int = 5,
        ell_per_bin_below: int = 30,
    ) -> HLEIGContext:
        """Build the signal model, the r and nuisance grids, and the prediction grid.

        Args:
            template_ells, template_cl: Residual-foreground template C_ell^BB for ``A_res``.
            f_sky:          Sky fraction of the analysis.
            r_fid:          Fiducial r, the centre of the prior and the grid.
            floated:        Marginalized nuisances, a subset of ``{"A_lens", "A_res"}``; the
                            others stay at 1.
            prior_sig:      Nuisance prior widths (default ``{"A_lens": 0.25, "A_res": 0.3}``).
            sigma_prior_r:  Gaussian r-prior 1 sigma. Use at most ~5x the expected sigma(r): a
                            wider prior leaves the posterior between grid points and draws
                            skies with negative total power, where HL is undefined. Compare
                            designs at one common value.
            n_grid, n_sigma_grid: r grid, ``r_fid +/- n_sigma_grid * sigma_prior_r``.
            n_nuis_grid, n_sigma_nuis: Nuisance grids, ``+/- n_sigma_nuis`` prior widths.
            ell_min, ell_max, delta_ell, ell_per_bin_below: Binning; must match the covariance.

        The nuisance grid spacing must be well below the nuisance posterior width, or the EIG
        is biased; a nuisance much better measured than its prior needs a large
        ``n_nuis_grid``. Confirm by doubling it. :func:`hl_eig_from_external_cov` checks both
        grids.
        """
        from augr import sbc
        from augr.likelihood.from_cutsky import build_cutsky_signal_model
        from augr.likelihood.ordering import SpectrumLayout
        from augr.signal import flatten_params

        if prior_sig is None:
            prior_sig = {"A_lens": 0.25, "A_res": 0.3}
        floated = frozenset(floated)

        signal_model = build_cutsky_signal_model(
            template_ells,
            template_cl,
            f_sky,
            ell_min=ell_min,
            ell_max=ell_max,
            delta_ell=delta_ell,
            ell_per_bin_below=ell_per_bin_below,
        )[0]
        names = list(signal_model.parameter_names)
        fid_vec = flatten_params({"r": r_fid, "A_lens": 1.0, "A_res": 1.0}, names)
        layout = SpectrumLayout.from_freq_pairs(
            signal_model.freq_pairs, signal_model.n_bins
        )
        base, t_r, t_l, t_res = (
            jnp.asarray(x) for x in sbc.linear_basis(signal_model, names)
        )

        nuis = sbc.NuisanceGrid.build(
            floated=floated,
            prior_sig=prior_sig,
            n_nuis_grid=n_nuis_grid,
            n_sigma_nuis=n_sigma_nuis,
        )
        r_grid = np.linspace(
            r_fid - n_sigma_grid * sigma_prior_r,
            r_fid + n_sigma_grid * sigma_prior_r,
            n_grid,
        )
        pred_flat = sbc.build_pred_grid(
            np.asarray(base),
            np.asarray(t_r),
            np.asarray(t_l),
            np.asarray(t_res),
            r_grid=r_grid,
            al_axis=nuis.al_axis,
            ares_axis=nuis.ares_axis,
        )
        logprior_r = jnp.asarray(-0.5 * ((r_grid - r_fid) / sigma_prior_r) ** 2)
        log_w = jnp.asarray(_trapezoid_log_weights(r_grid))
        return cls(
            signal_model=signal_model,
            fid_vec=fid_vec,
            layout=layout,
            nuis=nuis,
            pred_flat=pred_flat,
            base=base,
            t_r=t_r,
            t_l=t_l,
            t_res=t_res,
            r_grid=r_grid,
            logprior_r=logprior_r,
            log_w=log_w,
            sigma_prior_r=float(sigma_prior_r),
            r_fid=float(r_fid),
            floated=floated,
            prior_sig=dict(prior_sig),
        )


@dataclass(frozen=True)
class HLEIGResult:
    """HL EIG, the Gaussian EIG of the same draws, their MC standard errors, and grid checks.

    A large ``edge_frac`` means the r grid is too narrow.
    """

    eig_hl: float
    stderr_hl: float
    eig_gauss: float
    stderr_gauss: float
    edge_frac: (
        float  # mean posterior mass at the two end points of the r grid
    )
    grid: EIGGridCheck


# Limits of EIGGridCheck. EIG error on a linear-Gaussian case with a known answer: 2e-4 nats
# at r spacing 1.5 sigma, 0.04 at 3; at nuisance spacing 2 conditional sigma, 0.01 (Gaussian) /
# 0.03 (HL), and 0.07 / 0.18 at 4.
_MAX_R_SPACING = 1.0
_MAX_NUIS_SPACING = 2.0
_MAX_NEGATIVE_FRAC = 0.05


@dataclass(frozen=True)
class EIGGridCheck:
    """Whether an :class:`HLEIGContext`'s grids and r prior suit a given covariance.

    r_spacing : r-grid spacing / marginal posterior sigma(r) (linear-Gaussian).
    nuis_spacing : largest nuisance-grid spacing / conditional posterior sigma.
    negative_frac : fraction of prior draws whose model bandpower is <= 0 in some bin.
    """

    r_spacing: float
    nuis_spacing: float
    negative_frac: float

    def problems(self) -> list[str]:
        """What to change, one sentence per limit exceeded (empty: usable)."""
        out = []
        if self.r_spacing > _MAX_R_SPACING:
            out.append(
                f"the r-grid spacing is {self.r_spacing:.3g}x the posterior sigma(r) (limit "
                f"{_MAX_R_SPACING:g}): reduce sigma_prior_r (at most ~5x sigma(r)), or raise n_grid"
            )
        if self.nuis_spacing > _MAX_NUIS_SPACING:
            out.append(
                f"the nuisance-grid spacing is {self.nuis_spacing:.3g}x the conditional "
                f"posterior sigma (limit {_MAX_NUIS_SPACING:g}): raise n_nuis_grid"
            )
        if self.negative_frac > _MAX_NEGATIVE_FRAC:
            out.append(
                f"{self.negative_frac:.0%} of the prior draws have a negative model bandpower "
                f"(limit {_MAX_NEGATIVE_FRAC:.0%}): reduce sigma_prior_r"
            )
        return out


def _check_eig_grid(cov, ctx: HLEIGContext, mean_draws) -> EIGGridCheck:
    """:class:`EIGGridCheck` at ``cov`` for the prior draws ``mean_draws`` ``(n, n_bins)``."""
    cols, prec, steps = [np.asarray(ctx.t_r)], [ctx.sigma_prior_r**-2], []
    for name, t, axis in (
        ("A_lens", ctx.t_l, ctx.nuis.al_axis), ("A_res", ctx.t_res, ctx.nuis.ares_axis)
    ):
        if name in ctx.floated:
            cols.append(np.asarray(t))
            prec.append(ctx.prior_sig[name] ** -2)
            steps.append(float(np.diff(np.asarray(axis)).max()))
    j = np.stack(cols, axis=1)
    fisher = j.T @ np.linalg.solve(np.asarray(cov), j) + np.diag(prec)
    sigma_r = np.sqrt(np.linalg.inv(fisher)[0, 0])
    conditional = 1.0 / np.sqrt(np.diag(fisher)[1:])
    return EIGGridCheck(
        r_spacing=float((ctx.r_grid[1] - ctx.r_grid[0]) / sigma_r),
        nuis_spacing=float(np.max(np.asarray(steps) / conditional, initial=0.0)),
        negative_frac=float(np.mean(np.any(np.asarray(mean_draws) <= 0.0, axis=1))),
    )


def _grid_eig(marg_col, logprior_r, log_w):
    """``E_n[ KL(P(r|d_n) || prior(r)) ]`` from per-draw grid log-likelihoods.

    Args:
        marg_col: ``(n_outer, n_grid)`` nuisance-marginalized ``log p(d_n | r_i)``.
        logprior_r, log_w: ``(n_grid,)`` r log-prior and log quadrature weights.

    Returns:
        ``(eig_mean, eig_stderr, kl_per_draw)``.
    """
    la = marg_col + logprior_r[None, :]  # log unnormalized r-posterior per draw
    log_z_post = logsumexp(la + log_w[None, :], axis=1)  # (n_outer,)
    log_p = la - log_z_post[:, None]
    log_z_prior = logsumexp(logprior_r + log_w)
    log_q = logprior_r - log_z_prior  # (n_grid,) normalized log-prior
    # p log p -> 0 where the likelihood rejects r (log_p = -inf).
    allowed = jnp.isfinite(log_p)
    log_ratio = jnp.where(allowed, log_p, 0.0) - log_q[None, :]
    kl = jnp.sum(jnp.where(allowed, jnp.exp(log_w[None, :] + log_p) * log_ratio, 0.0), axis=1)
    return jnp.mean(kl), jnp.std(kl) / jnp.sqrt(kl.shape[0]), kl


def hl_eig_from_external_cov(
    cov,
    mean_bandpower,
    ctx: HLEIGContext,
    *,
    key,
    n_outer: int = 256,
    return_diagnostics: bool = False,
    check: bool = True,
):
    """r-marginal HL EIG ``E_d[ KL(P_HL(r|d) || prior_r) ]`` [nats]: nested MC and quadrature.

    Draws ``d = mean(theta) + chol(cov) z`` with ``theta ~ prior``, marginalizes the
    nuisances on the grid for each draw, and averages the KL divergence of the r posterior
    from the r prior. Value-only: ``cov`` must be concrete.

    Args:
        cov: ``(n_bins, n_bins)`` bandpower covariance.
        mean_bandpower: ``(n_bins,)`` mean total bandpower at the fiducial parameters.
        ctx: From :meth:`HLEIGContext.build`.
        key: PRNG key; use the same key across designs for paired comparisons.
        n_outer: Number of data draws.
        return_diagnostics: Return an :class:`HLEIGResult` with the Gaussian EIG of the same
            draws, in place of the scalar HL EIG.
        check: Raise ``ValueError`` when the grids are too coarse for ``cov`` or the r prior
            reaches negative bandpowers (:class:`EIGGridCheck`); the result would then
            describe the grid. ``False`` computes it anyway, for convergence studies.
    """
    from augr import sbc
    from augr.likelihood.gaussian import GaussianLikelihood
    from augr.likelihood.hl import HLLikelihood

    cov = jnp.asarray(cov)
    mean_bp = jnp.asarray(mean_bandpower)
    sm = ctx.signal_model
    n_b = mean_bp - sm.data_vector(ctx.fid_vec)

    hl0 = HLLikelihood.from_external(sm, ctx.fid_vec, mean_bp, cov)
    gauss0 = GaussianLikelihood.from_external(sm, ctx.fid_vec, cov)
    core = sbc.make_marginal_logpost(
        gauss0=gauss0,
        hl0=hl0,
        noise_floor=n_b,
        layout=ctx.layout,
        pred_flat=ctx.pred_flat,
        logprior_grid=ctx.nuis.logprior_grid,
        n_grid=ctx.n_grid,
        n_al=ctx.nuis.n_al,
        n_ar=ctx.nuis.n_ar,
    )

    # The model is linear, so mean(theta) = mean_bandpower + dr t_r + d_al t_l + d_ar t_res,
    # with the offsets from the fiducial drawn from the prior.
    k_r, k_al, k_ar, k_z = jax.random.split(key, 4)
    n_bins = mean_bp.shape[0]
    dr = ctx.sigma_prior_r * jax.random.normal(k_r, (n_outer,))
    d_al = (
        ctx.prior_sig["A_lens"] * jax.random.normal(k_al, (n_outer,))
        if "A_lens" in ctx.floated
        else jnp.zeros((n_outer,))
    )
    d_ar = (
        ctx.prior_sig["A_res"] * jax.random.normal(k_ar, (n_outer,))
        if "A_res" in ctx.floated
        else jnp.zeros((n_outer,))
    )
    mean_n = (
        mean_bp[None, :]
        + dr[:, None] * ctx.t_r[None, :]
        + d_al[:, None] * ctx.t_l[None, :]
        + d_ar[:, None] * ctx.t_res[None, :]
    )
    grid = _check_eig_grid(cov, ctx, mean_n)
    if check and (problems := grid.problems()):
        raise ValueError("HL-EIG grid unsuitable for this covariance: " + "; ".join(problems))
    chol = jnp.linalg.cholesky(cov)
    z = jax.random.normal(k_z, (n_outer, n_bins))
    draws = mean_n + z @ chol.T

    # lax.map, not vmap: vmap would hold the (n_grid * n_al * n_ar) grid for every draw at once.
    marg = jax.lax.map(core, draws)  # (n_outer, n_grid, 2): columns [Gaussian, HL]
    eig_hl, se_hl, _ = _grid_eig(marg[:, :, 1], ctx.logprior_r, ctx.log_w)
    if not return_diagnostics:
        return eig_hl

    eig_g, se_g, _ = _grid_eig(marg[:, :, 0], ctx.logprior_r, ctx.log_w)
    la = marg[:, :, 1] + ctx.logprior_r[None, :]
    log_p = la - logsumexp(la + ctx.log_w[None, :], axis=1)[:, None]
    p_mass = jnp.exp(ctx.log_w[None, :] + log_p)
    edge_frac = float(jnp.mean(p_mass[:, 0] + p_mass[:, -1]))
    return HLEIGResult(
        eig_hl=float(eig_hl),
        stderr_hl=float(se_hl),
        eig_gauss=float(eig_g),
        stderr_gauss=float(se_g),
        edge_frac=edge_frac,
        grid=grid,
    )


def _utility(
    cov,
    ctx,
    objective,
    sigma_prior_r,
    *,
    mean_bandpower=None,
    hl_eig_ctx=None,
    eig_key=None,
    n_outer: int = 256,
):
    """EIG utility (to be MAXIMIZED) for the named ``objective``."""
    if objective == "marginal_eig_r":
        return marginal_eig_r_from_external_cov(cov, ctx, sigma_prior_r=sigma_prior_r)
    if objective == "d_optimal":
        return gaussian_eig_from_external_cov(cov, ctx)
    if objective == "sigma_r":
        F = posterior_fisher_from_external_cov(cov, ctx)
        return -jnp.sqrt(jnp.linalg.inv(F)[ctx.r_idx, ctx.r_idx])
    if objective == "hl_eig":
        if hl_eig_ctx is None or mean_bandpower is None or eig_key is None:
            raise ValueError(
                "objective='hl_eig' requires hl_eig_ctx, mean_bandpower, and eig_key "
                "(value-only; design gradient unsupported -- see the augr.eig docstring)."
            )
        return hl_eig_from_external_cov(
            cov, mean_bandpower, hl_eig_ctx, key=eig_key, n_outer=n_outer
        )
    raise ValueError(f"unknown objective {objective!r}; expected one of {_OBJECTIVES}.")


def design_cost(n_det, beam_fwhm, mission_years, *, cost_model: CostModel, freqs_ghz):
    """Mission cost [$M] from the design knobs; differentiable.

    The aperture is the one whose diffraction limit gives the highest-frequency band's FWHM
    (:func:`augr.cost.aperture_from_fwhm`, illumination factor 1.22). The other bands'
    beams do not enter.
    """
    freqs = tuple(float(f) for f in freqs_ghz)
    i_tight = int(np.argmax(freqs))  # static: freqs are concrete
    aperture = aperture_from_fwhm(beam_fwhm[i_tight], freqs[i_tight])
    n_det_total = jnp.sum(jnp.asarray(n_det))
    return cost_model.total_cost(aperture, n_det_total, mission_years)


def design_objective(
    n_det,
    net,
    eta_total,
    mission_years,
    beam_fwhm,
    beam_p,
    mask=None,
    *,
    mc_ctx: CutskyMCContext,
    opt_ctx: OptimizationContext,
    cleaner: Cleaner,
    cost_model: CostModel,
    budget: float,
    freqs_ghz,
    penalty_weight: float = 1.0,
    objective: str = "marginal_eig_r",
    sigma_prior_r: float = 1.0,
    hl_eig_ctx: HLEIGContext | None = None,
    eig_key=None,
    n_outer: int = 256,
    delens: DelensCoupling | None = None,
    bias_w: float | None = None,
    remat: bool = True,
    sim_batch: int = 1,
    depth_f_sky: float | None = None,
    bias_residual: str = "fg",
):
    """Cost-constrained design objective to minimize: ``-utility + budget_penalty``.

    Runs the cut-sky Monte-Carlo component separation
    (:func:`augr.spectrum_stages.mc_cutsky_cov_traced`) for the design and evaluates the
    utility on its covariance. Under the Gaussian objectives it is differentiable in all
    seven positional arguments; ``"hl_eig"`` is value-only.

    Args:
        n_det, net, eta_total: Per-band detector counts, NET [μK√s], total efficiency.
        mission_years: Mission duration [years].
        beam_fwhm, beam_p: Per-band beam FWHM [arcmin] and shape exponent (1 = Gaussian).
        mask: Per-pixel weight map from a differentiable family
            (:func:`augr.masking.smooth_gal_cut_mask`, :func:`augr.masking.level_set_mask`).
            Requires ``mc_ctx`` built with ``estimator="master"``. ``None``: the mask of
            ``mc_ctx``.
        mc_ctx, opt_ctx, cleaner: As in
            :func:`augr.optimize_mapbased.sigma_r_from_noise_design`.
        cost_model, budget, penalty_weight: See :func:`augr.cost.budget_penalty`; budget
            in [$M].
        freqs_ghz: Band frequencies [GHz], static.
        objective: ``"marginal_eig_r"``, ``"d_optimal"``, ``"sigma_r"`` or ``"hl_eig"``.
        sigma_prior_r: Offset of the r-marginal EIG.
        hl_eig_ctx, eig_key, n_outer: For ``"hl_eig"``; the first two are then required.
        delens: :class:`augr.optimize.DelensCoupling` that rescales the simulated lensing B
            to this design's residual. ``None`` keeps full lensing (``A_lens = 1``), which
            gives aperture no credit for delensing. Requires ``mc_ctx`` built with
            ``split_lensing=True``; build the signal model of ``opt_ctx`` on
            ``delens.cl_bb_res0``.
        bias_w: Weight of the squared r-bias in the error,
            ``sqrt(sigma(r)^2 + bias_w * Delta r^2)`` (:func:`augr.cost.total_error_r`).
            The utility is then the r-marginal EIG of that error whatever ``objective`` is.
            ``None``: no bias term, and the objective can favor a design with a small
            sigma(r) and a large bias. Requires ``mc_ctx`` with foregrounds.
        remat, sim_batch: Passed to ``mc_cutsky_cov_traced``.
        depth_f_sky: Sky fraction the integration time covers, for map depth and delensing
            noise. ``None``: the mean of ``mask`` (or ``mc_ctx.f_sky``), which assumes the
            survey covers only the analysis mask, so a larger mask is also shallower. A
            full-sky survey analysed on a mask takes 1.0. Build ``delens`` at the same
            value.
        bias_residual: The unmodelled residual behind ``Delta r``:

            - ``"fg"``: foregrounds through the cleaner's weights.
            - ``"unmodelled"`` (MASTER only): plus the chance-correlation terms of the blind
              ILC. These are negative, so they partly cancel the foreground residual.
            - ``"separate"`` (MASTER only): both, added in quadrature without cancellation,
              ``sqrt(sigma^2 + bias_w * (Delta r_fg^2 + Delta r_chance^2))``.

    ``Delta r`` is the bias of the fit in ``opt_ctx``. If that fit floats ``A_res`` with a
    template built from the same Monte-Carlo residual, the amplitude absorbs the residual
    exactly and the bias is zero for every design. Take the template from one frozen design
    or from another sky model.
    """
    if bias_residual not in ("fg", "unmodelled", "separate"):
        raise ValueError(
            f"bias_residual must be 'fg', 'unmodelled' or 'separate', got {bias_residual!r}")
    if depth_f_sky is not None:
        f_sky_noise = depth_f_sky
    elif mask is None:
        f_sky_noise = mc_ctx.f_sky
    else:
        f_sky_noise = jnp.mean(jnp.asarray(mask))
    w_inv = w_inv_from_noise_design(n_det, net, eta_total, mission_years, f_sky_noise)
    cl_bb_res = cl_bb_res_ells = None
    if delens is not None:
        # The QE uses the per-channel noise of the design, not that of the cleaned map.
        cl_bb_res = delens.residual(
            n_det, net, beam_fwhm, eta_total, mission_years, f_sky_noise
        )
        cl_bb_res_ells = delens.ls
    if bias_w is not None and mc_ctx.harmonic_skies.fg_eb_alm is None:
        raise ValueError(
            "bias_w= needs a foreground ensemble: build mc_ctx with a fg_model "
            "(d10s5 is the nominal truth model). With no foregrounds there is no "
            "residual, so the wall would be identically zero and silently vacuous."
        )
    traced = mc_cutsky_cov_traced(
        w_inv,
        mc_ctx,
        cleaner,
        beam_fwhm=beam_fwhm,
        beam_p=beam_p,
        mask=mask,
        cl_bb_res=cl_bb_res,
        cl_bb_res_ells=cl_bb_res_ells,
        fg_residual=bias_w is not None,
        remat=remat,
        sim_batch=sim_batch,
        **({} if bias_residual == "fg" else {"residual": "unmodelled"}),
    )
    util = _utility(
        traced.covariance,
        opt_ctx,
        objective,
        sigma_prior_r,
        mean_bandpower=traced.mean_bandpower,
        hl_eig_ctx=hl_eig_ctx,
        eig_key=eig_key,
        n_outer=n_outer,
    )
    cost = design_cost(
        n_det, beam_fwhm, mission_years, cost_model=cost_model, freqs_ghz=freqs_ghz
    )
    if bias_w is not None:
        # The r-marginal EIG with sigma(r) replaced by the total error.
        sigma_r = sigma_r_from_posterior_fisher(traced.covariance, opt_ctx)
        if bias_residual == "separate":
            dr_fg = delta_r_from_residual(
                traced.covariance, traced.fg_residual_bandpower, opt_ctx)
            dr_chance = delta_r_from_residual(
                traced.covariance, traced.chance_bandpower, opt_ctx)
            # Nested: sqrt(dr_fg^2 + dr_chance^2) has an undefined gradient at zero bias.
            total = total_error_r(
                total_error_r(sigma_r, dr_fg, bias_w=bias_w), dr_chance, bias_w=bias_w)
        else:
            delta_d = (traced.fg_residual_bandpower if bias_residual == "fg"
                       else traced.unmodelled_bandpower)
            total = total_error_r(sigma_r, delta_r_from_residual(
                traced.covariance, delta_d, opt_ctx), bias_w=bias_w)
        util = jnp.log(sigma_prior_r) - jnp.log(total)
    return -util + budget_penalty(cost, budget, penalty_weight)


def physical_design_objective(
    design,
    *,
    freqs_per_group,
    fp_diameter_m,
    mc_ctx: CutskyMCContext,
    opt_ctx: OptimizationContext,
    cleaner: Cleaner,
    cost_model: CostModel,
    budget: float,
    eta_total=0.5,
    beam_p=None,
    illumination_factor: float = 1.22,
    packing_efficiency: float = 0.80,
    net_override=None,
    penalty_weight: float = 1.0,
    objective: str = "marginal_eig_r",
    sigma_prior_r: float = 1.0,
    hl_eig_ctx: HLEIGContext | None = None,
    eig_key=None,
    n_outer: int = 256,
    galactic_loading: bool = True,
    delens: DelensCoupling | None = None,
    bias_w: float | None = None,
    remat: bool = True,
    sim_batch: int = 1,
    thermal=None,
    fractional_bandwidth: float = 0.25,
    depth_f_sky: float | None = None,
    bias_residual: str = "fg",
):
    """:func:`design_objective` from the physical horn-packing design.

    Derives ``(n_det, net, beam)`` with :func:`augr.optimize.design_to_channels` and
    forwards to :func:`design_objective`, which documents the arguments not listed here.

    Args:
        design: ``{aperture_m, f_number, area_fractions, mission_years}``, as returned by
            :meth:`augr.design_packing.PackingDesignSpec.design_pytree`.
        freqs_per_group: Per-group frequency tuples [GHz], static.
        fp_diameter_m: Usable focal-plane diameter [m].
        eta_total: Total efficiency (scalar or per-channel).
        beam_p: Per-channel beam shape exponent (default 1, Gaussian).
        illumination_factor, packing_efficiency, net_override, thermal,
            fractional_bandwidth: See :func:`augr.optimize.design_to_channels`.
        galactic_loading: Add the Galactic dust and synchrotron optical loading
            (``config.GALACTIC_LOADING``) to the photon-noise NETs. Unused with
            ``net_override``.

    Returns:
        ``-utility + budget_penalty``, differentiable in ``design`` for the Gaussian
        objectives.
    """
    extra_loading = None
    if galactic_loading and net_override is None:
        from augr.config import galactic_extra_loading

        extra_loading = galactic_extra_loading()
    n_det, net, beam = design_to_channels(
        design["aperture_m"],
        design["f_number"],
        fp_diameter_m,
        design["area_fractions"],
        freqs_per_group,
        net_override=net_override,
        illumination_factor=illumination_factor,
        packing_efficiency=packing_efficiency,
        extra_loading=extra_loading,
        thermal=thermal,
        fractional_bandwidth=fractional_bandwidth,
    )
    freqs_flat = tuple(float(f) for grp in freqs_per_group for f in grp)
    n_chan = len(freqs_flat)
    if beam_p is None:
        beam_p = jnp.ones(n_chan)
    eta_arr = (
        jnp.full((n_chan,), eta_total)
        if jnp.ndim(eta_total) == 0
        else jnp.asarray(eta_total)
    )
    return design_objective(
        n_det,
        net,
        eta_arr,
        design["mission_years"],
        beam,
        beam_p,
        mc_ctx=mc_ctx,
        opt_ctx=opt_ctx,
        cleaner=cleaner,
        cost_model=cost_model,
        budget=budget,
        freqs_ghz=freqs_flat,
        penalty_weight=penalty_weight,
        objective=objective,
        sigma_prior_r=sigma_prior_r,
        hl_eig_ctx=hl_eig_ctx,
        eig_key=eig_key,
        n_outer=n_outer,
        delens=delens,
        bias_w=bias_w,
        remat=remat,
        sim_batch=sim_batch,
        depth_f_sky=depth_f_sky,
        bias_residual=bias_residual,
    )
