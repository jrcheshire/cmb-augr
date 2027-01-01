"""foregrounds.py — Foreground models for CMB BB power spectrum forecasting.

Defines the ``ForegroundModel`` Protocol, the parametric Gaussian and
moment-expansion models, and the null / residual-template / composite
models for post-component-separation forecasts.

Implementations must be JAX-traceable: no Python control flow on
parameter values, array operations via jnp. Parameters are a flat array
ordered as ``parameter_names``.
"""

from __future__ import annotations

from typing import ClassVar, Protocol, runtime_checkable

import jax.numpy as jnp

from augr.units import (
    dust_sed,
    dust_sed_deriv_beta,
    dust_sed_deriv_T,
    sync_sed,
    sync_sed_curved,
    sync_sed_deriv_beta,
    sync_sed_deriv_c,
)

# -----------------------------------------------------------------------
# Protocol
# -----------------------------------------------------------------------

@runtime_checkable
class ForegroundModel(Protocol):
    """Structural type for foreground models; no inheritance required."""

    @property
    def parameter_names(self) -> list[str]:
        """Ordered foreground parameter names matching the flat array."""
        ...

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        """Foreground C_ℓ^BB for frequency pair (ν_i, ν_j).

        Args:
            nu_i:   First frequency [GHz].
            nu_j:   Second frequency [GHz].
            ells:   1-D array of multipoles.
            params: Flat JAX array of parameter values (same order as
                    parameter_names).

        Returns:
            C_ℓ array of shape (n_ells,) in μK² (CMB thermodynamic).
        """
        ...


# -----------------------------------------------------------------------
# Null model (post-component-separation use)
# -----------------------------------------------------------------------

class NullForegroundModel:
    """No foregrounds: empty parameter list and zero BB spectrum.

    For forecasts on a map already cleaned by component separation.
    """

    _PARAM_NAMES: ClassVar[list[str]] = []

    @property
    def parameter_names(self) -> list[str]:
        return []

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(ells, dtype=jnp.float64)


# -----------------------------------------------------------------------
# Residual-template model (post-component-separation use)
# -----------------------------------------------------------------------

def _warn_if_bandpowers(cl, ells, *, gap: float = 1.5, ratio: float = 10.0
                        ) -> None:
    """Warn when a template looks like bandpowers passed as an ℓ-grid function.

    Linear interpolation between bandpower centres is badly wrong where
    neighbouring bandpowers differ by a large factor. Warns only if adjacent
    positive samples are more than ``gap`` apart in ℓ and differ by more than
    ``ratio``, so smooth spectra on coarse grids and noisy templates on unit
    grids pass.
    """
    import warnings

    import numpy as np

    ls = np.asarray(ells, dtype=float)
    c = np.asarray(cl, dtype=float)
    if ls.size < 2:
        return
    gaps = np.diff(ls)
    lo, hi = c[:-1], c[1:]
    both_pos = (lo > 0) & (hi > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        jump = np.where(both_pos, np.maximum(lo, hi) / np.minimum(lo, hi), 1.0)
    bad = (gaps > gap) & (jump > ratio)
    if not np.any(bad):
        return
    k = int(np.argmax(np.where(bad, jump, 0.0)))
    warnings.warn(
        f"template_cl looks like BANDPOWERS, not a function on an ell grid: "
        f"it changes by {jump[k]:.3g}x between ell={ls[k]:g} and "
        f"ell={ls[k + 1]:g}. This class INTERPOLATES between the samples it is "
        f"given, so a step that large across a gap that wide will be modelled "
        f"badly (an 11x overshoot was measured in exactly this situation). If "
        f"these are bandpowers, use "
        f"ResidualTemplateForegroundModel.from_bandpowers(cl_b, bin_lo, "
        f"bin_hi, ells) instead.",
        UserWarning,
        stacklevel=3,
    )


class ResidualTemplateForegroundModel:
    """Post-component-separation residual foreground with one amplitude::

        C_ℓ^{res}(ν_i, ν_j) = A_res · T_res(ℓ)   for ν_i == ν_j (auto only)
                            = 0                    for ν_i != ν_j

    The residual lives in the single cleaned map, so it is added to
    equal-frequency blocks only. It enters both the data vector and the Knox
    covariance. Using ``NullForegroundModel`` for the fit gives the bias from
    leaving the residual unmodelled; this model marginalizes over it
    (Carones 2025, arXiv:2510.20785).

    For a binned template (one value per bandpower), use
    :meth:`from_bandpowers`; passing bin centres here interpolates between
    them and misreads a steep spectrum across wide bins.

    Outside ``template_ells`` the end values are held constant. Extrapolating
    to zero would remove the residual at the reionization bump, which usually
    lies below the first bandpower centre.

    Args:
        template_cl:   Residual BB template ``C_ℓ`` [μK², CMB thermodynamic], 1-D.
        template_ells: Multipoles for ``template_cl``, same shape, ascending.

    Raises:
        ValueError: If the inputs are not 1-D, differ in shape, or have
            fewer than 2 samples.
    """

    _PARAM_NAMES: ClassVar[list[str]] = ["A_res"]

    def __init__(self, template_cl, template_ells):
        cl = jnp.asarray(template_cl, dtype=jnp.float64)
        ells = jnp.asarray(template_ells, dtype=jnp.float64)
        if cl.ndim != 1 or ells.ndim != 1:
            raise ValueError(
                "template_cl and template_ells must be 1-D; got shapes "
                f"{cl.shape} and {ells.shape}.")
        if cl.shape != ells.shape:
            raise ValueError(
                f"template_cl shape {cl.shape} must match template_ells "
                f"shape {ells.shape}.")
        if cl.shape[0] < 2:
            raise ValueError(
                "template_cl and template_ells must have length >= 2 for "
                f"interpolation; got length {cl.shape[0]}.")
        _warn_if_bandpowers(cl, ells)
        self._template_cl = cl
        self._template_ells = ells

    @classmethod
    def from_bandpowers(cls, template_cl, bin_lo, bin_hi, ells):
        """Build from a binned template, e.g. a component-separation MC residual.

        Un-bins with :func:`augr.bandpower_windows.unbin_bandpower_template`.

        Args:
            template_cl: Bandpower values, shape ``(n_bins,)``.
            bin_lo:      First multipole of each bin, inclusive.
            bin_hi:      Last multipole of each bin, inclusive.
            ells:        Target ℓ grid, ascending.
        """
        from augr.bandpower_windows import unbin_bandpower_template
        return cls(unbin_bandpower_template(template_cl, bin_lo, bin_hi, ells),
                   ells)

    @property
    def parameter_names(self) -> list[str]:
        return list(self._PARAM_NAMES)

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        # Channel frequencies are static Python floats, so this branches at trace time.
        if nu_i != nu_j:
            return jnp.zeros_like(ells, dtype=jnp.float64)
        template = jnp.interp(ells, self._template_ells, self._template_cl)
        return params[0] * template


# -----------------------------------------------------------------------
# Composite model (sum of several foreground models)
# -----------------------------------------------------------------------

class CompositeForegroundModel:
    """Sum of several foreground models sharing one flat parameter vector.

    ``parameter_names`` is the concatenation of the components' names in the
    given order. Typical use: a :class:`ResidualTemplateForegroundModel` on
    top of a parametric model.

    Args:
        models: Ordered sequence of ForegroundModel-compatible objects.

    Raises:
        ValueError: If two components share a parameter name.
    """

    def __init__(self, models):
        self._models = list(models)
        names: list[str] = []
        sizes: list[int] = []
        for m in self._models:
            mn = list(m.parameter_names)
            names.extend(mn)
            sizes.append(len(mn))
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(
                "CompositeForegroundModel component parameter names "
                f"collide: {dupes}.")
        self._names = names
        self._sizes = sizes

    @property
    def parameter_names(self) -> list[str]:
        return list(self._names)

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        total = jnp.zeros_like(ells, dtype=jnp.float64)
        start = 0
        for m, n in zip(self._models, self._sizes, strict=True):
            total = total + m.cl_bb(nu_i, nu_j, ells, params[start:start + n])
            start += n
        return total


# -----------------------------------------------------------------------
# Gaussian parametric model (BK15)
# -----------------------------------------------------------------------

# Reference multipole for amplitude parameters
ELL_REF = 80.0


class GaussianForegroundModel:
    """Parametric dust + synchrotron + dust-sync correlation model.

    The BICEP/Keck BK15 foreground model (arXiv:1810.05216, PRL 121, 221301;
    Buza 2019 thesis, Secs. 3.3 and 7.1.3).

    Amplitudes are D_ℓ = ℓ(ℓ+1)C_ℓ/2π bandpowers; the returned spectra are
    C_ℓ in CMB thermodynamic μK². With P_ℓ = 2π/[ℓ(ℓ+1)]:

        C_ℓ^dust(ν_i,ν_j) = A_d f_d(ν_i) f_d(ν_j) (ℓ/80)^α_d P_ℓ
                             × exp(-Δ_dust |ln(ν_i/ν_j)|)

        C_ℓ^sync(ν_i,ν_j) = A_s f_s(ν_i) f_s(ν_j) (ℓ/80)^α_s P_ℓ

        C_ℓ^{d×s}(ν_i,ν_j) = ε × [√(D_ii × S_jj) + √(D_jj × S_ii)] / 2

    where D_ii and S_jj are the single-frequency dust and synchrotron
    auto-spectra. Δ_dust = 0 means perfect correlation between frequencies.

    Parameters (9 total):
        A_dust      Dust amplitude at 353 GHz, ℓ=80 [μK²]
        beta_dust   Dust spectral index (~1.6)
        alpha_dust  Dust ℓ-dependence power law (~-0.58)
        T_dust      Dust temperature [K] (~19.6, often fixed)
        A_sync      Synchrotron amplitude at 23 GHz, ℓ=80 [μK²]
        beta_sync   Synchrotron spectral index in RJ (~-3.1)
        alpha_sync  Synchrotron ℓ-dependence power law (~-0.6)
        epsilon     Dust-synchrotron correlation coefficient [-1, 1]
        Delta_dust  Dust frequency decorrelation strength (≥0)
    """

    _PARAM_NAMES: ClassVar[list[str]] = [
        "A_dust", "beta_dust", "alpha_dust", "T_dust",
        "A_sync", "beta_sync", "alpha_sync",
        "epsilon", "Delta_dust",
    ]

    @property
    def parameter_names(self) -> list[str]:
        return list(self._PARAM_NAMES)

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        """Total foreground C_ℓ^BB = dust + sync + dust×sync cross.

        Args:
            nu_i:   First frequency [GHz].
            nu_j:   Second frequency [GHz].
            ells:   1-D array of multipoles (> 0).
            params: Flat array [A_d, β_d, α_d, T_d, A_s, β_s, α_s, ε, Δ_d].

        Returns:
            C_ℓ^BB array, shape (n_ells,), in μK².
        """
        A_d = params[0]
        beta_d = params[1]
        alpha_d = params[2]
        T_d = params[3]
        A_s = params[4]
        beta_s = params[5]
        alpha_s = params[6]
        epsilon = params[7]
        Delta_d = params[8]

        ell_ratio = ells / ELL_REF

        # Amplitudes are D_ell = ell(ell+1)C_ell/(2pi) bandpowers; convert to C_ell.
        dl_to_cl = 2.0 * jnp.pi / (ells * (ells + 1.0))

        # --- Dust ---
        fd_i = dust_sed(nu_i, beta_d, T_d)
        fd_j = dust_sed(nu_j, beta_d, T_d)
        dust_ij = A_d * fd_i * fd_j * ell_ratio ** alpha_d * dl_to_cl
        decor = jnp.exp(-Delta_d * jnp.abs(jnp.log(nu_i / nu_j)))
        dust_ij = dust_ij * decor

        # --- Synchrotron ---
        fs_i = sync_sed(nu_i, beta_s)
        fs_j = sync_sed(nu_j, beta_s)
        sync_ij = A_s * fs_i * fs_j * ell_ratio ** alpha_s * dl_to_cl

        # --- Dust-sync cross-correlation (symmetrized) ---
        # The cross term uses single-frequency auto-spectra, which have no decorrelation.
        dust_ii = A_d * fd_i * fd_i * ell_ratio ** alpha_d * dl_to_cl
        dust_jj = A_d * fd_j * fd_j * ell_ratio ** alpha_d * dl_to_cl
        sync_ii = A_s * fs_i * fs_i * ell_ratio ** alpha_s * dl_to_cl
        sync_jj = A_s * fs_j * fs_j * ell_ratio ** alpha_s * dl_to_cl

        cross = epsilon * (jnp.sqrt(dust_ii * sync_jj)
                           + jnp.sqrt(dust_jj * sync_ii)) / 2.0

        return dust_ij + sync_ij + cross


# -----------------------------------------------------------------------
# Moment expansion helpers
# -----------------------------------------------------------------------

def _dust_moment_factor(nu_i: float, nu_j: float, T_d: float,
                        om_beta: float, om_T: float,
                        om_betaT: float) -> float:
    """Moment correction factor for the dust cross-frequency spectrum.

    1 + Σ_ab g_a(ν_i) g_b(ν_j) ω_ab, with g the SED log-derivatives and ω the
    (co)variances of the spectral parameters across the sky.
    """
    gb_i = dust_sed_deriv_beta(nu_i)
    gb_j = dust_sed_deriv_beta(nu_j)
    gT_i = dust_sed_deriv_T(nu_i, T_d)
    gT_j = dust_sed_deriv_T(nu_j, T_d)
    return (1.0
            + gb_i * gb_j * om_beta
            + gT_i * gT_j * om_T
            + (gb_i * gT_j + gT_i * gb_j) * om_betaT)


def _sync_moment_factor(nu_i: float, nu_j: float,
                        om_beta: float, om_c: float,
                        om_betac: float) -> float:
    """Moment correction factor for synchrotron cross-frequency spectrum."""
    gb_i = sync_sed_deriv_beta(nu_i)
    gb_j = sync_sed_deriv_beta(nu_j)
    gc_i = sync_sed_deriv_c(nu_i)
    gc_j = sync_sed_deriv_c(nu_j)
    return (1.0
            + gb_i * gb_j * om_beta
            + gc_i * gc_j * om_c
            + (gb_i * gc_j + gc_i * gb_j) * om_betac)


# -----------------------------------------------------------------------
# Moment expansion model
# -----------------------------------------------------------------------

class MomentExpansionModel:
    """Foreground model with moment expansion for spatially varying SEDs.

    Extends :class:`GaussianForegroundModel`, and reduces to it exactly when
    parameters 9-16 are zero, with:

    1. Second-order moments ω of the spectral parameters across the sky
       (Chluba et al. 2017, arXiv:1701.00274; Azzoni et al. 2021), which
       produce frequency decorrelation.
    2. Synchrotron curvature c_s (PanEx s7 model):
       S_ν ∝ (ν/ν_ref)^{β_s + c_s ln(ν/ν_ref)}
    3. Synchrotron frequency decorrelation Δ_sync, analogous to Δ_dust.

    The cross-frequency dust BB spectrum is:

        C_ℓ^dust(ν_i,ν_j) = A_d f_d(ν_i) f_d(ν_j) (ℓ/80)^α_d [2π/ℓ(ℓ+1)]
            × exp(-Δ_d |ln(ν_i/ν_j)|)
            × {1 + g_β(ν_i) g_β(ν_j) ω_{d,β}
                 + g_T(ν_i) g_T(ν_j) ω_{d,T}
                 + [g_β(ν_i) g_T(ν_j) + g_T(ν_i) g_β(ν_j)] ω_{d,βT}}

    where g_β(ν) = ∂ ln f_d/∂β_d = ln(ν/ν_ref) and g_T(ν) = ∂ ln f_d/∂T_d.
    Synchrotron has the same form with (β_s, c_s).

    Parameters (17 total):
        [0-8]   Same as GaussianForegroundModel
        c_sync          Synchrotron spectral curvature
        Delta_sync      Synchrotron frequency decorrelation
        omega_d_beta    Dust Var(β_d)
        omega_d_T       Dust Var(T_d) [K²]
        omega_d_betaT   Dust Cov(β_d, T_d) [K]
        omega_s_beta    Sync Var(β_s)
        omega_s_c       Sync Var(c_s)
        omega_s_betac   Sync Cov(β_s, c_s)
    """

    _PARAM_NAMES: ClassVar[list[str]] = [
        "A_dust", "beta_dust", "alpha_dust", "T_dust",
        "A_sync", "beta_sync", "alpha_sync",
        "epsilon", "Delta_dust",
        # --- beyond GaussianForegroundModel ---
        "c_sync", "Delta_sync",
        "omega_d_beta", "omega_d_T", "omega_d_betaT",
        "omega_s_beta", "omega_s_c", "omega_s_betac",
    ]

    @property
    def parameter_names(self) -> list[str]:
        return list(self._PARAM_NAMES)

    def cl_bb(self,
              nu_i: float,
              nu_j: float,
              ells: jnp.ndarray,
              params: jnp.ndarray) -> jnp.ndarray:
        """Total foreground C_ℓ^BB with moment expansion corrections.

        Args:
            nu_i:   First frequency [GHz].
            nu_j:   Second frequency [GHz].
            ells:   1-D array of multipoles (> 0).
            params: Flat array of 17 values, ordered as ``parameter_names``.

        Returns:
            C_ℓ^BB array, shape (n_ells,), in μK².
        """
        A_d       = params[0]
        beta_d    = params[1]
        alpha_d   = params[2]
        T_d       = params[3]
        A_s       = params[4]
        beta_s    = params[5]
        alpha_s   = params[6]
        epsilon   = params[7]
        Delta_d   = params[8]
        c_s       = params[9]
        Delta_s   = params[10]
        om_d_b    = params[11]
        om_d_T    = params[12]
        om_d_bT   = params[13]
        om_s_b    = params[14]
        om_s_c    = params[15]
        om_s_bc   = params[16]

        ell_ratio = ells / ELL_REF
        dl_to_cl = 2.0 * jnp.pi / (ells * (ells + 1.0))

        # --- Dust (moment-corrected) ---
        fd_i = dust_sed(nu_i, beta_d, T_d)
        fd_j = dust_sed(nu_j, beta_d, T_d)
        decor_d = jnp.exp(-Delta_d * jnp.abs(jnp.log(nu_i / nu_j)))
        moment_d = _dust_moment_factor(nu_i, nu_j, T_d, om_d_b, om_d_T, om_d_bT)
        dust_ij = (A_d * fd_i * fd_j * ell_ratio ** alpha_d
                   * dl_to_cl * decor_d * moment_d)

        # --- Synchrotron (curved SED + moment-corrected) ---
        fs_i = sync_sed_curved(nu_i, beta_s, c_s)
        fs_j = sync_sed_curved(nu_j, beta_s, c_s)
        decor_s = jnp.exp(-Delta_s * jnp.abs(jnp.log(nu_i / nu_j)))
        moment_s = _sync_moment_factor(nu_i, nu_j, om_s_b, om_s_c, om_s_bc)
        sync_ij = (A_s * fs_i * fs_j * ell_ratio ** alpha_s
                   * dl_to_cl * decor_s * moment_s)

        # --- Dust-sync cross-correlation (symmetrized) ---
        # Single-frequency auto-spectra: no decorrelation, but the moment
        # corrections still apply.
        moment_d_ii = _dust_moment_factor(nu_i, nu_i, T_d, om_d_b, om_d_T, om_d_bT)
        moment_d_jj = _dust_moment_factor(nu_j, nu_j, T_d, om_d_b, om_d_T, om_d_bT)
        moment_s_ii = _sync_moment_factor(nu_i, nu_i, om_s_b, om_s_c, om_s_bc)
        moment_s_jj = _sync_moment_factor(nu_j, nu_j, om_s_b, om_s_c, om_s_bc)

        dust_ii = A_d * fd_i ** 2 * ell_ratio ** alpha_d * dl_to_cl * moment_d_ii
        dust_jj = A_d * fd_j ** 2 * ell_ratio ** alpha_d * dl_to_cl * moment_d_jj
        sync_ii = A_s * fs_i ** 2 * ell_ratio ** alpha_s * dl_to_cl * moment_s_ii
        sync_jj = A_s * fs_j ** 2 * ell_ratio ** alpha_s * dl_to_cl * moment_s_jj

        cross = epsilon * (jnp.sqrt(dust_ii * sync_jj)
                           + jnp.sqrt(dust_jj * sync_ii)) / 2.0

        return dust_ij + sync_ij + cross
