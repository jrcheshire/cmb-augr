"""
units.py — Physical constants and unit conversions for CMB forecasting.

All functions are JAX-traceable (jnp operations only, no Python control flow
on traced values). Frequencies in GHz, temperatures in K, spectra in μK².

Unit convention: CMB thermodynamic temperature units throughout.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import jax.numpy as jnp

if TYPE_CHECKING:
    from augr.bandpass import Bandpass

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------

T_CMB = 2.7255          # K, Fixsen 2009
H_PLANCK = 6.62607015e-34  # J·s
K_BOLTZMANN = 1.380649e-23  # J/K
C_LIGHT = 2.99792458e8     # m/s

# Reference frequencies for foreground SEDs
NU_DUST_REF_GHZ = 353.0   # GHz
NU_SYNC_REF_GHZ = 23.0    # GHz

# ---------------------------------------------------------------------------
# Core unit conversion
# ---------------------------------------------------------------------------

def x_factor(nu_ghz: float) -> float:
    """Dimensionless frequency: x = hν / kT_CMB."""
    nu_hz = nu_ghz * 1e9
    return H_PLANCK * nu_hz / (K_BOLTZMANN * T_CMB)


def rj_to_cmb(nu_ghz: float) -> float:
    """ΔT_RJ / ΔT_CMB = x² eˣ / (eˣ - 1)², with x = hν/kT_CMB.

    Multiplying a *thermodynamic* temperature by this gives the RJ
    temperature; to convert RJ to CMB units multiply by ``cmb_to_rj``. Less
    than 1 at all frequencies (~0.577 at 150 GHz). Foreground SEDs use the
    ratio rj_to_cmb(ν_ref) / rj_to_cmb(ν) to go from RJ to CMB units.
    """
    x = x_factor(nu_ghz)
    ex = jnp.exp(x)
    return x**2 * ex / (ex - 1.0)**2


def cmb_to_rj(nu_ghz: float) -> float:
    """ΔT_CMB / ΔT_RJ = 1 / rj_to_cmb; multiplies an RJ temperature to give CMB units."""
    return 1.0 / rj_to_cmb(nu_ghz)


def occupation_from_intensity(nu_hz: float, I_nu: float) -> float:
    """Photon occupation number from total specific intensity.

    n(ν) = I_ν · c² / (2 h ν³)

    I_ν sums both polarizations and fills a single spatial mode (AΩ = λ²).
    Inverse of B_ν(T) = 2hν³/c² · n_BE, so a blackbody returns
    1/(exp(hν/kT) − 1), the convention of the ``extra_loading`` hook in
    ``telescope.photon_noise_net``.

    Args:
        nu_hz: Frequency [Hz], not GHz.
        I_nu:  Total specific intensity [W m⁻² sr⁻¹ Hz⁻¹].

    Returns:
        Dimensionless photon occupation number (per polarization, per mode).
    """
    return I_nu * C_LIGHT**2 / (2.0 * H_PLANCK * nu_hz**3)


# ---------------------------------------------------------------------------
# Foreground spectral energy distributions (SEDs)
# Normalized to 1 at their respective reference frequencies.
# All returned values are dimensionless frequency scalings in CMB thermo units.
# ---------------------------------------------------------------------------

def dust_sed(nu_ghz: float, beta_d: float, T_d: float,
             nu_ref_ghz: float = NU_DUST_REF_GHZ) -> float:
    """Modified blackbody dust SED in CMB thermodynamic units.

    f_d(ν) = (ν/ν_ref)^(β_d+1) × [exp(hν_ref/kT_d) - 1] / [exp(hν/kT_d) - 1]
             × rj_to_cmb(ν_ref) / rj_to_cmb(ν)

    Normalized so f_d(ν_ref) = 1. Default ν_ref = 353 GHz.

    Args:
        nu_ghz:     Frequency [GHz]
        beta_d:     Dust spectral index (fiducial ~1.6)
        T_d:        Dust temperature [K] (fiducial ~19.6 K)
        nu_ref_ghz: Reference frequency [GHz]

    Returns:
        Dimensionless SED scaling in CMB thermodynamic units.
    """
    nu_hz = nu_ghz * 1e9
    nu_ref_hz = nu_ref_ghz * 1e9

    mbb_ratio = (nu_ghz / nu_ref_ghz) ** (beta_d + 1.0)
    planck_ratio = (jnp.exp(H_PLANCK * nu_ref_hz / (K_BOLTZMANN * T_d)) - 1.0) / \
                   (jnp.exp(H_PLANCK * nu_hz   / (K_BOLTZMANN * T_d)) - 1.0)

    unit_ratio = rj_to_cmb(nu_ref_ghz) / rj_to_cmb(nu_ghz)

    return mbb_ratio * planck_ratio * unit_ratio


def sync_sed(nu_ghz: float, beta_s: float,
             nu_ref_ghz: float = NU_SYNC_REF_GHZ) -> float:
    """Power-law synchrotron SED in CMB thermodynamic units.

    f_s(ν) = (ν/ν_ref)^β_s × rj_to_cmb(ν_ref) / rj_to_cmb(ν)

    Normalized so f_s(ν_ref) = 1. Default ν_ref = 23 GHz.

    Args:
        nu_ghz:     Frequency [GHz]
        beta_s:     Synchrotron spectral index in RJ units (fiducial ~-3.1)
        nu_ref_ghz: Reference frequency [GHz]

    Returns:
        Dimensionless SED scaling in CMB thermodynamic units.
    """
    power_law = (nu_ghz / nu_ref_ghz) ** beta_s
    unit_ratio = rj_to_cmb(nu_ref_ghz) / rj_to_cmb(nu_ghz)
    return power_law * unit_ratio


def sync_sed_curved(nu_ghz: float, beta_s: float, c_s: float,
                    nu_ref_ghz: float = NU_SYNC_REF_GHZ) -> float:
    """Curved power-law synchrotron SED in CMB thermodynamic units.

    f_s(ν) = (ν/ν_ref)^{β_s + c_s ln(ν/ν_ref)} × rj_to_cmb(ν_ref) / rj_to_cmb(ν)

    PanEx Eq. (2) with ν_c = ν_ref. Equals sync_sed() when c_s = 0.

    Args:
        nu_ghz:     Frequency [GHz]
        beta_s:     Synchrotron spectral index in RJ units (fiducial ~-3.1)
        c_s:        Spectral curvature (ARCADE: ~-0.052)
        nu_ref_ghz: Reference frequency [GHz]
    """
    ln_ratio = jnp.log(nu_ghz / nu_ref_ghz)
    power_law = jnp.exp((beta_s + c_s * ln_ratio) * ln_ratio)
    unit_ratio = rj_to_cmb(nu_ref_ghz) / rj_to_cmb(nu_ghz)
    return power_law * unit_ratio


# ---------------------------------------------------------------------------
# SED log-derivatives for moment expansion
# (Chluba et al. 2017, arXiv:1701.00274)
# ---------------------------------------------------------------------------

def dust_sed_deriv_beta(nu_ghz: float,
                        nu_ref_ghz: float = NU_DUST_REF_GHZ) -> float:
    """∂ ln f_dust / ∂ β_d = ln(ν / ν_ref)."""
    return jnp.log(nu_ghz / nu_ref_ghz)


def dust_sed_deriv_T(nu_ghz: float, T_d: float,
                     nu_ref_ghz: float = NU_DUST_REF_GHZ) -> float:
    """∂ ln f_dust / ∂ T_d.

    = [x eˣ/(eˣ-1) − x_ref e^{x_ref}/(e^{x_ref}-1)] / T_d

    where x = hν/(kT_d). Vanishes at ν = ν_ref.
    """
    nu_hz = nu_ghz * 1e9
    nu_ref_hz = nu_ref_ghz * 1e9
    x = H_PLANCK * nu_hz / (K_BOLTZMANN * T_d)
    x_ref = H_PLANCK * nu_ref_hz / (K_BOLTZMANN * T_d)
    term_nu = x * jnp.exp(x) / (jnp.exp(x) - 1.0)
    term_ref = x_ref * jnp.exp(x_ref) / (jnp.exp(x_ref) - 1.0)
    return (term_nu - term_ref) / T_d


def sync_sed_deriv_beta(nu_ghz: float,
                        nu_ref_ghz: float = NU_SYNC_REF_GHZ) -> float:
    """∂ ln f_sync / ∂ β_s = ln(ν / ν_ref), with or without curvature."""
    return jnp.log(nu_ghz / nu_ref_ghz)


def sync_sed_deriv_c(nu_ghz: float,
                     nu_ref_ghz: float = NU_SYNC_REF_GHZ) -> float:
    """∂ ln f_sync / ∂ c_s = [ln(ν / ν_ref)]², for the curved SED."""
    ln_ratio = jnp.log(nu_ghz / nu_ref_ghz)
    return ln_ratio ** 2


# ---------------------------------------------------------------------------
# Bandpass color correction
# ---------------------------------------------------------------------------

def color_correct(sed_fn: Callable[..., jnp.ndarray], bandpass: Bandpass,
                  **sed_kwargs) -> jnp.ndarray:
    """Band-average a CMB-thermodynamic SED over an instrument bandpass.

        f_band = ∫ f(ν) g(ν) dν / ∫ g(ν) dν,    g(ν) = w(ν) · ν² · rj_to_cmb(ν)

    This is the weighting PySM applies to a bandpass-integrated sky: PySM
    averages RJ emission f·rj_to_cmb with weights w·ν² (RJ brightness to
    Jy/sr) and converts to μK_CMB by ∫w·ν² / ∫w·ν²·rj_to_cmb. The factor is
    ``rj_to_cmb``, not ``cmb_to_rj``.

    Args:
        sed_fn:   μK_CMB SED ``f(nu_ghz, **sed_kwargs)``, e.g. ``dust_sed``,
                  ``sync_sed``, or a moment SED f·∂ln f.
        bandpass: Band response. A single-point bandpass returns
                  ``sed_fn(nu_center)`` exactly.

    Returns:
        Effective SED value for the band; differentiable in the band center
        and, for ``Bandpass.smooth_tophat``, the fractional bandwidth.
    """
    if bandpass.is_monochromatic:
        return sed_fn(bandpass.nu_center_ghz, **sed_kwargs)
    nu = bandpass.nu_ghz
    g = bandpass.weights * nu**2 * rj_to_cmb(nu)
    f = sed_fn(nu, **sed_kwargs)
    return jnp.trapezoid(f * g, nu) / jnp.trapezoid(g, nu)
