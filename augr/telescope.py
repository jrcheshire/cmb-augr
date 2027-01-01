"""telescope.py — Physical telescope model for deriving instrument parameters.

Derives detector counts, beam sizes, and photon-noise-limited NETs from
aperture, focal plane geometry, and thermal loading, and packages them as
an ``Instrument``. Pixels are feedhorn-coupled, single-band or dichroic;
the horn diameter is set by the lowest frequency in each pixel group and
focal plane area is split among groups by user-specified fractions.

References:
    - Feedhorn coupling: Griffin et al. 2002 (single-moded horns, d ~ 2Fλ)
    - Photon NEP: Zmuidzinas 2003 (Appl. Opt. 42, 4989), Richards 1994
    - Hex packing: Conway & Sloane, "Sphere Packings" (π/2√3 ≈ 0.9069)
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from augr.instrument import (
    IDEALIZED_EFFICIENCY,
    L2_EFFICIENCY,
    Channel,
    Instrument,
    ScalarEfficiency,
)
from augr.units import C_LIGHT, H_PLANCK, K_BOLTZMANN, T_CMB

_RAD_TO_ARCMIN = 180.0 * 60.0 / math.pi


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BandSpec:
    """Specification for a single frequency band.

    Attributes:
        nu_ghz: Band center frequency [GHz].
        fractional_bandwidth: Δν/ν (default 0.25, typical for feedhorns).
        extra_loading: Optional callable ``n_extra(nu_hz) -> occupation``
            giving sky-side loading beyond the CMB (atmosphere, Galactic
            emission) as a photon occupation number. It is added to
            ``n_cmb`` and so multiplied by ``eta_optical``. Must accept an
            array of frequencies in Hz, and be ``jnp``-traceable for use
            with ``photon_noise_net_jax``.
    """
    nu_ghz: float
    fractional_bandwidth: float = 0.25
    extra_loading: Callable[[np.ndarray], np.ndarray] | None = None


@dataclass(frozen=True)
class PixelGroup:
    """One or two bands sharing a feedhorn.

    The horn diameter is set by the lowest frequency in the group. Each horn
    yields 2 detectors per band (two orthogonal polarizations).

    Attributes:
        bands: Tuple of 1 or 2 BandSpec objects, low frequency first.
        area_fraction: Fraction of total focal plane area allocated to this
            group. All fractions across groups must sum to 1.
    """
    bands: tuple[BandSpec, ...]
    area_fraction: float

    def __post_init__(self) -> None:
        if not 1 <= len(self.bands) <= 2:
            raise ValueError(
                f"PixelGroup supports 1 or 2 bands, got {len(self.bands)}"
            )
        if len(self.bands) == 2 and self.bands[0].nu_ghz >= self.bands[1].nu_ghz:
            raise ValueError(
                "Dichroic pair must have bands[0].nu_ghz < bands[1].nu_ghz"
            )


@dataclass(frozen=True)
class FocalPlaneSpec:
    """Telescope optics and focal plane geometry.

    Attributes:
        aperture_m: Primary mirror diameter [m].
        f_number: Focal ratio f/D (typically 1.5–2.5).
        fp_diameter_m: Usable focal plane diameter [m].
        illumination_factor: FWHM = factor × λ/D. Default 1.22 (Airy).
        packing_efficiency: Usable fraction of the ideal hex-packed area
            after mechanical margins, wiring, and edge effects. Default 0.80.
    """
    aperture_m: float
    f_number: float
    fp_diameter_m: float
    illumination_factor: float = 1.22
    packing_efficiency: float = 0.80


@dataclass(frozen=True)
class ThermalSpec:
    """Thermal loading model for photon noise calculation.

    The telescope contributes ε × n_BE(T_tel) to each detector's photon
    occupation, plus ε_i × n_BE(T_i) for every entry of ``extra_stages``.

    Attributes:
        T_telescope_K: Telescope physical temperature [K].
        emissivity: Effective emissivity of warm optics (dimensionless).
        eta_optical: End-to-end optical efficiency from sky to detector.
        extra_stages: Additional ``(T_K, emissivity)`` graybody terms, e.g.
            a cooled secondary or aperture-stop spillover. Default ``()``.
    """
    T_telescope_K: float = 4.0
    emissivity: float = 0.01
    eta_optical: float = 0.35
    extra_stages: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class TelescopeDesign:
    """Complete telescope design; input to ``to_instrument()``.

    Attributes:
        focal_plane: Optics and focal plane geometry.
        thermal: Thermal loading parameters.
        pixel_groups: Tuple of PixelGroup objects defining the band layout
            and focal plane area allocation.
        mission_duration_years: Total mission duration [years].
        f_sky: Sky fraction observed.
        efficiency: ScalarEfficiency applied to all channels.
        knee_ell: 1/f knee multipole (0 = white noise only).
        alpha_knee: 1/f spectral index in ell-space.
    """
    focal_plane: FocalPlaneSpec
    thermal: ThermalSpec
    pixel_groups: tuple[PixelGroup, ...]
    mission_duration_years: float = 5.0
    f_sky: float = 0.7
    efficiency: ScalarEfficiency = L2_EFFICIENCY
    knee_ell: float = 0.0
    alpha_knee: float = 1.0


# ---------------------------------------------------------------------------
# Geometry functions
# ---------------------------------------------------------------------------

def beam_fwhm_arcmin(nu_ghz: float, aperture_m: float,
                     illumination_factor: float = 1.22) -> float:
    """Diffraction-limited beam FWHM = illumination_factor × λ/D [arcmin].

    Args:
        nu_ghz: Frequency [GHz].
        aperture_m: Aperture diameter [m].
        illumination_factor: Multiplier on λ/D (1.22 for Airy disk).
    """
    wavelength_m = C_LIGHT / (nu_ghz * 1e9)
    fwhm_rad = illumination_factor * wavelength_m / aperture_m
    return fwhm_rad * _RAD_TO_ARCMIN


def horn_diameter(nu_ghz: float, f_number: float) -> float:
    """Feedhorn aperture diameter for single-mode coupling, d = 2Fλ [m].

    Args:
        nu_ghz: Frequency [GHz].
        f_number: Telescope focal ratio F = f/D.
    """
    wavelength_m = C_LIGHT / (nu_ghz * 1e9)
    return 2.0 * f_number * wavelength_m


def hex_cell_area(diameter: float) -> float:
    """Area of one hexagonal cell, (√3/2) × d², in a close-packed array [m²].

    Args:
        diameter: Circle (horn) diameter [m].
    """
    return (math.sqrt(3) / 2.0) * diameter ** 2


def count_pixels(fp_area: float, cell_area: float,
                 packing_efficiency: float) -> int:
    """Number of pixels that fit: floor(packing_efficiency × fp_area / cell_area).

    Args:
        fp_area: Allocated focal plane area [m²].
        cell_area: Hex cell area per pixel [m²].
        packing_efficiency: Fraction of ideal packing achieved.

    Raises:
        ValueError: If ``cell_area`` is not positive.
    """
    if cell_area <= 0:
        raise ValueError(f"cell_area must be positive, got {cell_area}")
    n = packing_efficiency * fp_area / cell_area
    return max(0, math.floor(n))


def count_pixels_continuous(fp_area: jnp.ndarray, cell_area: jnp.ndarray,
                            packing_efficiency: float) -> jnp.ndarray:
    """Real-valued ``count_pixels`` (no floor), differentiable in both areas."""
    return jnp.maximum(0.0, packing_efficiency * fp_area / cell_area)


def photon_noise_net_jax(
    nu_ghz: jnp.ndarray,
    fractional_bandwidth: float = 0.25,
    T_cmb: float = T_CMB,
    T_telescope: float = 4.0,
    emissivity: float = 0.01,
    eta_optical: float = 0.35,
    n_quad: int = 512,
    extra_loading: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    extra_stages: tuple[tuple[float, float], ...] = (),
) -> jnp.ndarray:
    """JAX-traceable ``photon_noise_net`` [μK√s]; same physics and arguments.

    Differentiable in the thermal and optical parameters, including the
    ``extra_stages`` temperatures and emissivities. ``extra_loading`` must be
    jnp-traceable. ``n_quad`` is static.
    """
    nu_center_hz = nu_ghz * 1e9
    delta_nu_hz = fractional_bandwidth * nu_center_hz
    nu_lo = nu_center_hz - delta_nu_hz / 2.0
    nu_hi = nu_center_hz + delta_nu_hz / 2.0
    nu = jnp.linspace(nu_lo, nu_hi, n_quad)

    h = H_PLANCK
    k = K_BOLTZMANN

    x_cmb = h * nu / (k * T_cmb)
    n_cmb = 1.0 / (jnp.exp(x_cmb) - 1.0)

    x_tel = h * nu / (k * T_telescope)
    n_tel = 1.0 / (jnp.exp(x_tel) - 1.0)

    # eta_optical multiplies everything in front of the warm optics.
    sky_occ = n_cmb if extra_loading is None else n_cmb + extra_loading(nu)
    n_total = eta_optical * sky_occ + emissivity * n_tel
    for T_stage, eps_stage in extra_stages:
        n_total = n_total + eps_stage / jnp.expm1(h * nu / (k * T_stage))

    integrand_nep2 = 2.0 * h**2 * nu**2 * n_total * (1.0 + n_total)
    nep_squared = 2.0 * jnp.trapezoid(integrand_nep2, nu)

    ex_cmb = jnp.exp(x_cmb)
    dndt_cmb = (h * nu / (k * T_cmb**2)) * ex_cmb / (ex_cmb - 1.0)**2
    integrand_dpdt = 2.0 * h * nu * dndt_cmb * eta_optical
    dpdt = jnp.trapezoid(integrand_dpdt, nu)

    net_K = jnp.sqrt(nep_squared) / jnp.abs(dpdt)
    return net_K * 1e6


# ---------------------------------------------------------------------------
# Photon noise calculation
# ---------------------------------------------------------------------------

def photon_noise_net(
    nu_ghz: float,
    fractional_bandwidth: float = 0.25,
    T_cmb: float = T_CMB,
    T_telescope: float = 4.0,
    emissivity: float = 0.01,
    eta_optical: float = 0.35,
    n_quad: int = 512,
    extra_loading: Callable[[np.ndarray], np.ndarray] | None = None,
    extra_stages: tuple[tuple[float, float], ...] = (),
) -> float:
    """Photon-noise-limited single-detector temperature NET [μK√s].

    For a single-moded detector (AΩ = λ²) with full Bose-Einstein
    statistics (shot noise + wave bunching):

        NEP² = 2 ∫ 2h²ν² n(1+n) dν
        n    = eta_optical × (n_cmb + n_extra) + Σ_i ε_i n_BE(T_i)
        NET  = NEP / |dP/dT_CMB|,   dP/dT = ∫ 2hν (dn_cmb/dT) eta_optical dν

    The sum over i runs over the telescope and ``extra_stages``. The result
    is the single-polarization *temperature* NET in CMB thermodynamic units
    expected by ``Channel.net_per_detector``; ``white_noise_power`` applies
    the √2 for polarization.

    Loading from the sky beyond the CMB is zero unless given through
    ``extra_loading``. Galactic dust matters at ν ≳ 600 GHz or low Galactic
    latitude (see ``augr.loading``); ground-based and balloon instruments
    need a per-band atmospheric term.

    Args:
        nu_ghz: Band center frequency [GHz].
        fractional_bandwidth: Δν/ν (default 0.25).
        T_cmb: CMB temperature [K].
        T_telescope: Telescope temperature [K].
        emissivity: Effective telescope emissivity.
        eta_optical: End-to-end optical efficiency (sky to detector).
        n_quad: Number of quadrature points across the band.
        extra_loading: Optional callable ``n_extra(nu_hz) -> occupation``,
            evaluated on the band grid in Hz.
        extra_stages: Additional telescope-side graybody terms
            ``((T_K, emissivity), ...)``, not multiplied by ``eta_optical``.

    Returns:
        NET in μK√s.
    """
    nu_center_hz = nu_ghz * 1e9
    delta_nu_hz = fractional_bandwidth * nu_center_hz
    nu_lo = nu_center_hz - delta_nu_hz / 2.0
    nu_hi = nu_center_hz + delta_nu_hz / 2.0
    nu = np.linspace(nu_lo, nu_hi, n_quad)

    h = H_PLANCK
    k = K_BOLTZMANN

    x_cmb = h * nu / (k * T_cmb)
    n_cmb = 1.0 / (np.exp(x_cmb) - 1.0)

    x_tel = h * nu / (k * T_telescope)
    n_tel = 1.0 / (np.exp(x_tel) - 1.0)

    # eta_optical multiplies everything in front of the warm optics.
    sky_occ = n_cmb if extra_loading is None else n_cmb + extra_loading(nu)
    n_total = eta_optical * sky_occ + emissivity * n_tel
    for T_stage, eps_stage in extra_stages:
        n_total = n_total + eps_stage / np.expm1(h * nu / (k * T_stage))

    # AΩ = (c/ν)² reduces the usual ν⁴ to ν². The integrals count both
    # polarizations and NEP/|dP/dT| omits the 1/√2 from K/√Hz to K√s; the two
    # factors cancel, leaving the single-polarization NET in K√s.
    integrand_nep2 = 2.0 * h**2 * nu**2 * n_total * (1.0 + n_total)
    nep_squared = 2.0 * np.trapezoid(integrand_nep2, nu)

    # dn_BE/dT = (hν/kT²) eˣ / (eˣ - 1)²
    ex_cmb = np.exp(x_cmb)
    dndt_cmb = (h * nu / (k * T_cmb**2)) * ex_cmb / (ex_cmb - 1.0)**2
    integrand_dpdt = 2.0 * h * nu * dndt_cmb * eta_optical
    dpdt = np.trapezoid(integrand_dpdt, nu)

    net_K = np.sqrt(nep_squared) / abs(dpdt)

    return float(net_K * 1e6)


# ---------------------------------------------------------------------------
# Instrument builder
# ---------------------------------------------------------------------------

def to_instrument(design: TelescopeDesign) -> Instrument:
    """Convert a TelescopeDesign into an Instrument with one Channel per band.

    Beams come from diffraction, detector counts from focal plane packing,
    and NETs from photon noise. Channels are sorted by frequency.

    Raises:
        ValueError: If area fractions do not sum to 1 within 0.01.
    """
    fp = design.focal_plane
    th = design.thermal

    total_frac = sum(pg.area_fraction for pg in design.pixel_groups)
    if abs(total_frac - 1.0) > 0.01:
        raise ValueError(
            f"Area fractions must sum to 1.0, got {total_frac:.4f}"
        )

    a_fp = math.pi * (fp.fp_diameter_m / 2.0) ** 2

    channels = []
    for pg in design.pixel_groups:
        nu_low = min(b.nu_ghz for b in pg.bands)
        d_horn = horn_diameter(nu_low, fp.f_number)
        a_cell = hex_cell_area(d_horn)
        a_alloc = pg.area_fraction * a_fp
        n_pixels = count_pixels(a_alloc, a_cell, fp.packing_efficiency)
        # Two polarizations per horn, counted per band.
        n_det = 2 * n_pixels

        for band in pg.bands:
            fwhm = beam_fwhm_arcmin(
                band.nu_ghz, fp.aperture_m, fp.illumination_factor
            )
            net = photon_noise_net(
                nu_ghz=band.nu_ghz,
                fractional_bandwidth=band.fractional_bandwidth,
                T_cmb=T_CMB,
                T_telescope=th.T_telescope_K,
                emissivity=th.emissivity,
                eta_optical=th.eta_optical,
                extra_loading=band.extra_loading,
                extra_stages=th.extra_stages,
            )
            channels.append(Channel(
                nu_ghz=band.nu_ghz,
                n_detectors=n_det,
                net_per_detector=net,
                beam_fwhm_arcmin=fwhm,
                efficiency=design.efficiency,
                knee_ell=design.knee_ell,
                alpha_knee=design.alpha_knee,
                fractional_bandwidth=band.fractional_bandwidth,
            ))

    channels.sort(key=lambda ch: ch.nu_ghz)

    return Instrument(
        channels=tuple(channels),
        mission_duration_years=design.mission_duration_years,
        f_sky=design.f_sky,
    )


# ---------------------------------------------------------------------------
# Convenience factories
# ---------------------------------------------------------------------------

def _galactic_extra_loading():
    """Default Galactic ``extra_loading``, without a module-level ``config`` import."""
    from augr.config import galactic_extra_loading

    return galactic_extra_loading()


def probe_design(aperture_m: float = 1.5,
                 galactic_loading: bool = True) -> TelescopeDesign:
    """Probe-class space mission design.

    f/2 optics, 0.4 m focal plane, 6 bands in 3 dichroic pairs with equal
    area: (30, 40), (85, 150), (220, 340) GHz. 5-year L2 mission,
    f_sky = 0.7.

    Args:
        aperture_m: Primary mirror diameter [m]. Only the beam FWHM (∝ λ/D)
            depends on it; horn size, detector count and NET do not.
        galactic_loading: Add Galactic dust + synchrotron optical loading
            (``config.GALACTIC_LOADING``) to every band's NET.
    """
    extra = _galactic_extra_loading() if galactic_loading else None
    pixel_groups = (
        PixelGroup(
            bands=(BandSpec(30.0, extra_loading=extra),
                   BandSpec(40.0, extra_loading=extra)),
            area_fraction=1.0 / 3.0,
        ),
        PixelGroup(
            bands=(BandSpec(85.0, extra_loading=extra),
                   BandSpec(150.0, extra_loading=extra)),
            area_fraction=1.0 / 3.0,
        ),
        PixelGroup(
            bands=(BandSpec(220.0, extra_loading=extra),
                   BandSpec(340.0, extra_loading=extra)),
            area_fraction=1.0 / 3.0,
        ),
    )
    return TelescopeDesign(
        focal_plane=FocalPlaneSpec(
            aperture_m=aperture_m, f_number=2.0, fp_diameter_m=0.4,
        ),
        thermal=ThermalSpec(),
        pixel_groups=pixel_groups,
    )


def flagship_design(galactic_loading: bool = True) -> TelescopeDesign:
    """Flagship-class space mission design.

    3.0 m aperture, f/2 optics, 0.6 m focal plane, 8 bands in 4 dichroic
    pairs with equal area: (30, 40), (85, 150), (220, 280), (340, 500) GHz.
    5-year L2 mission, f_sky = 0.7.

    Args:
        galactic_loading: Add Galactic dust + synchrotron optical loading
            (``config.GALACTIC_LOADING``) to every band's NET.
    """
    extra = _galactic_extra_loading() if galactic_loading else None
    pixel_groups = (
        PixelGroup(
            bands=(BandSpec(30.0, extra_loading=extra),
                   BandSpec(40.0, extra_loading=extra)),
            area_fraction=0.25,
        ),
        PixelGroup(
            bands=(BandSpec(85.0, extra_loading=extra),
                   BandSpec(150.0, extra_loading=extra)),
            area_fraction=0.25,
        ),
        PixelGroup(
            bands=(BandSpec(220.0, extra_loading=extra),
                   BandSpec(280.0, extra_loading=extra)),
            area_fraction=0.25,
        ),
        PixelGroup(
            bands=(BandSpec(340.0, extra_loading=extra),
                   BandSpec(500.0, extra_loading=extra)),
            area_fraction=0.25,
        ),
    )
    return TelescopeDesign(
        focal_plane=FocalPlaneSpec(
            aperture_m=3.0, f_number=2.0, fp_diameter_m=0.6,
        ),
        thermal=ThermalSpec(),
        pixel_groups=pixel_groups,
    )


# ---------------------------------------------------------------------------
# Idealized designs: PICO-like optics with feedhorn-coupled detectors
#
# f/1.42 (PICO's open Dragone), 95% observing efficiency (PICO Sec. 2.10),
# PICO's focal plane area (~2900 cm², Fig. 3.3), and eta_optical = 0.50
# (optimistic for feedhorns). The 2Fλ horn pitch gives ~4x fewer pixels per
# unit area than PICO's ~Fλ sinuous pixels at the same f/#.
# ---------------------------------------------------------------------------

_IDEALIZED_THERMAL = ThermalSpec(
    T_telescope_K=4.5,     # PICO secondary reflector temperature
    emissivity=0.01,
    eta_optical=0.50,      # optimistic for feedhorns
)

# Equal-area circle for PICO's 78 cm × 47 cm elliptical focal plane (≈ 2880 cm²).
_PICO_FP_EQUIV_DIAMETER = 0.605  # m


def probe_idealized() -> TelescopeDesign:
    """Probe-class, feedhorn-coupled, with PICO-like optics and efficiency.

    1.5 m aperture, f/1.42, PICO-sized focal plane, eta_optical = 0.50, 95%
    observing efficiency, no Galactic loading. 12 bands in 6 dichroic pairs
    spanning 30-400 GHz; area split 15% low-freq, 50% CMB, 35% high-freq.
    """
    pixel_groups = (
        PixelGroup(
            bands=(BandSpec(30.0), BandSpec(40.0)),
            area_fraction=0.075,
        ),
        PixelGroup(
            bands=(BandSpec(55.0), BandSpec(75.0)),
            area_fraction=0.075,
        ),
        PixelGroup(
            bands=(BandSpec(95.0), BandSpec(130.0)),
            area_fraction=0.25,
        ),
        PixelGroup(
            bands=(BandSpec(155.0), BandSpec(195.0)),
            area_fraction=0.25,
        ),
        PixelGroup(
            bands=(BandSpec(235.0), BandSpec(290.0)),
            area_fraction=0.175,
        ),
        PixelGroup(
            bands=(BandSpec(340.0), BandSpec(400.0)),
            area_fraction=0.175,
        ),
    )
    return TelescopeDesign(
        focal_plane=FocalPlaneSpec(
            aperture_m=1.5, f_number=1.42, fp_diameter_m=_PICO_FP_EQUIV_DIAMETER,
        ),
        thermal=_IDEALIZED_THERMAL,
        pixel_groups=pixel_groups,
        efficiency=IDEALIZED_EFFICIENCY,
    )


def flagship_idealized() -> TelescopeDesign:
    """Flagship-class, feedhorn-coupled, with PICO-like optics and efficiency.

    3.0 m aperture, f/1.42, 0.8 m focal plane, eta_optical = 0.50, 95%
    observing efficiency, no Galactic loading. 16 bands in 8 dichroic pairs
    spanning 25-550 GHz; area split 10% low-freq, 50% CMB, 40% high-freq.
    """
    pixel_groups = (
        PixelGroup(
            bands=(BandSpec(25.0), BandSpec(35.0)),
            area_fraction=0.05,
        ),
        PixelGroup(
            bands=(BandSpec(45.0), BandSpec(60.0)),
            area_fraction=0.05,
        ),
        PixelGroup(
            bands=(BandSpec(75.0), BandSpec(100.0)),
            area_fraction=0.50 / 3,
        ),
        PixelGroup(
            bands=(BandSpec(120.0), BandSpec(150.0)),
            area_fraction=0.50 / 3,
        ),
        PixelGroup(
            bands=(BandSpec(175.0), BandSpec(210.0)),
            area_fraction=0.50 / 3,
        ),
        PixelGroup(
            bands=(BandSpec(250.0), BandSpec(300.0)),
            area_fraction=0.40 / 3,
        ),
        PixelGroup(
            bands=(BandSpec(340.0), BandSpec(400.0)),
            area_fraction=0.40 / 3,
        ),
        PixelGroup(
            bands=(BandSpec(450.0), BandSpec(550.0)),
            area_fraction=0.40 / 3,
        ),
    )
    return TelescopeDesign(
        focal_plane=FocalPlaneSpec(
            aperture_m=3.0, f_number=1.42, fp_diameter_m=0.8,
        ),
        thermal=_IDEALIZED_THERMAL,
        pixel_groups=pixel_groups,
        efficiency=IDEALIZED_EFFICIENCY,
    )
