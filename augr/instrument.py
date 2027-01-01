"""instrument.py — Instrument specification and noise power spectra.

Frozen dataclasses (Channel, Instrument) and the noise spectrum

    N_ℓ = w⁻¹ / B_ℓ² × [1 + (ℓ_knee/ℓ)^α_knee]

where the white noise level w⁻¹ [μK² sr] follows from the NET per
detector, detector count, mission duration, sky fraction, and efficiency
factors. The 1/f term is per channel. Noise functions are pure and
JIT-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from augr.bandpass import Bandpass

# -----------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------

SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
ARCMIN_TO_RAD = jnp.pi / (180.0 * 60.0)


# -----------------------------------------------------------------------
# Dataclasses
# -----------------------------------------------------------------------

@dataclass(frozen=True)
class ScalarEfficiency:
    """Multiplicative factors in [0, 1] that reduce detector-seconds.

    Field defaults equal ``L2_EFFICIENCY`` (η_total = 0.599).

    Attributes:
        detector_yield:         Fraction of optically-coupled detectors that work.
        observing_efficiency:   Science observing time / total mission time.
        data_cut_fraction:      Fraction of timestream data passing quality cuts.
        cosmic_ray_deadtime:    Live fraction, 1 - deadtime, from cosmic ray
                                glitch recovery (~0.95-0.98 at L2).
        polarization_efficiency: HWP or polarization modulator efficiency.
    """
    detector_yield: float = 0.85
    observing_efficiency: float = 0.85
    data_cut_fraction: float = 0.90
    cosmic_ray_deadtime: float = 0.97
    polarization_efficiency: float = 0.95

    @property
    def total(self) -> float:
        """Product of all efficiency factors."""
        return (self.detector_yield
                * self.observing_efficiency
                * self.data_cut_fraction
                * self.cosmic_ray_deadtime
                * self.polarization_efficiency)


# -----------------------------------------------------------------------
# Platform-specific efficiency presets
# -----------------------------------------------------------------------

# L2 space mission baseline. η_total = 0.599.
L2_EFFICIENCY = ScalarEfficiency(
    detector_yield=0.85,
    observing_efficiency=0.85,
    data_cut_fraction=0.90,
    cosmic_ray_deadtime=0.97,   # ~3% deadtime
    polarization_efficiency=0.95,
)

# Ground-based: weather and scan turnarounds limit the observing efficiency.
# η_total = 0.144.
GROUND_EFFICIENCY = ScalarEfficiency(
    detector_yield=0.80,
    observing_efficiency=0.25,   # weather, turnarounds, calibration
    data_cut_fraction=0.80,      # weather/quality cuts
    cosmic_ray_deadtime=1.00,    # not applicable on the ground
    polarization_efficiency=0.90,
)

# PICO's own accounting (arXiv:1902.10541 Table 3.2): its array NETs include every
# loss except 90% detector operability and 95% survey efficiency. Used by
# ``config.pico_like`` to reproduce the published depths; optimistic for a new design.
# η_total = 0.855.
PICO_EFFICIENCY = ScalarEfficiency(
    detector_yield=0.90,
    observing_efficiency=0.95,
    data_cut_fraction=1.0,
    cosmic_ray_deadtime=1.0,
    polarization_efficiency=1.0,
)

# L2 baseline with PICO's observing efficiency. η_total = 0.670.
IDEALIZED_EFFICIENCY = ScalarEfficiency(
    detector_yield=0.85,
    observing_efficiency=0.95,
    data_cut_fraction=0.90,
    cosmic_ray_deadtime=0.97,
    polarization_efficiency=0.95,
)


@dataclass(frozen=True)
class Channel:
    """A single frequency channel of the instrument.

    Attributes:
        nu_ghz:            Band center frequency [GHz].
        n_detectors:       Number of polarization-sensitive detectors
                           (2 × the number of pairs when pair-differencing).
        net_per_detector:  Single-detector *temperature* NET [μK√s] in CMB
                           thermodynamic units. ``white_noise_power`` applies
                           the √2 for polarization.
        beam_fwhm_arcmin:  Beam full width at half maximum [arcmin].
        knee_ell:          1/f knee multipole; 0 for white noise only.
        alpha_knee:        1/f index: excess noise is (ℓ_knee/ℓ)^alpha_knee.
        efficiency:        Scalar efficiency factors for this channel.
        fractional_bandwidth: Δν/ν. 0 (default) treats the band as
                           monochromatic; a positive value makes
                           ``channel_bandpass`` return a top-hat for
                           component separation. Unused by the analytic
                           Fisher path.
        bandpass:          Explicit ``Bandpass`` profile; overrides
                           ``fractional_bandwidth`` when set.
    """
    nu_ghz: float
    n_detectors: int
    net_per_detector: float
    beam_fwhm_arcmin: float
    knee_ell: float = 0.0
    alpha_knee: float = 1.0
    efficiency: ScalarEfficiency = L2_EFFICIENCY
    fractional_bandwidth: float = 0.0
    bandpass: Bandpass | None = None


def channel_bandpass(channel: Channel) -> Bandpass | None:
    """Effective bandpass of a channel.

    The explicit ``channel.bandpass`` if set, else a top-hat if
    ``channel.fractional_bandwidth`` > 0, else ``None`` (monochromatic).
    """
    if channel.bandpass is not None:
        return channel.bandpass
    if channel.fractional_bandwidth > 0.0:
        return Bandpass.tophat(channel.nu_ghz, channel.fractional_bandwidth)
    return None


def bandpasses_from_instrument(
    instrument: Instrument,
) -> tuple[Bandpass | None, ...] | None:
    """Tuple of ``channel_bandpass(ch)``, or ``None`` if all are monochromatic.

    Pass the result to a cMILC cleaner so its color-corrected SEDs match the
    bandpass-integrated sky simulated for the same instrument.
    """
    bps = tuple(channel_bandpass(ch) for ch in instrument.channels)
    return None if all(b is None for b in bps) else bps


@dataclass(frozen=True)
class Instrument:
    """Full instrument specification.

    Attributes:
        channels:               Tuple of Channel objects (immutable).
        mission_duration_years: Total mission lifetime [years].
        f_sky:                  Observed sky fraction (0 < f_sky ≤ 1).
        requires_external_noise: True when the Channel noise parameters are
                                placeholders (e.g. ``cleaned_map_instrument``).
                                ``FisherForecast`` then raises unless given
                                ``external_noise_bb``.
    """
    channels: tuple[Channel, ...]
    mission_duration_years: float = 5.0
    f_sky: float = 0.7
    requires_external_noise: bool = False


# -----------------------------------------------------------------------
# Noise computation — pure functions
# -----------------------------------------------------------------------

def white_noise_power(channel: Channel,
                      mission_years: float,
                      f_sky: float) -> float:
    """White noise power w⁻¹ for a single channel in polarization [μK² sr].

    w⁻¹ = (NET_det × √2)² × 4π f_sky / (N_det × η_total × t_obs)

    The √2 converts temperature NET to polarization: each detector measures
    one linear polarization, and both Q and U are needed. The observing time
    is spread over ``f_sky``. The beam is not deconvolved.
    """
    t_obs = mission_years * SECONDS_PER_YEAR
    eta = channel.efficiency.total
    net_pol_sq = (channel.net_per_detector * jnp.sqrt(2.0)) ** 2
    omega_survey = 4.0 * jnp.pi * f_sky
    return net_pol_sq * omega_survey / (channel.n_detectors * eta * t_obs)


def beam_bl(ells: jnp.ndarray, fwhm_arcmin: float, p: float = 1.0) -> jnp.ndarray:
    """Generalized-Gaussian beam transfer function B_ℓ.

    B_ℓ = exp(-(x)^p),  x = ℓ(ℓ+1) σ_beam² / 2,  σ_beam = FWHM / √(8 ln 2)

    ``p = 1`` is a Gaussian beam; ``p < 1`` raises the high-ℓ wings and
    ``p > 1`` sharpens the roll-off. Differentiable in ``fwhm_arcmin`` and
    ``p``.

    Args:
        ells:          1-D array of multipole values.
        fwhm_arcmin:   Beam FWHM [arcmin].
        p:             Shape exponent (default 1.0 → Gaussian).

    Returns:
        B_ℓ array of same shape as ells.
    """
    sigma_beam = fwhm_arcmin * ARCMIN_TO_RAD / jnp.sqrt(8.0 * jnp.log(2.0))
    x = ells * (ells + 1.0) * sigma_beam**2 / 2.0
    # Double `where`: ∂(x^p)/∂p = x^p ln x is NaN at x = 0 (ℓ = 0) and would
    # poison jax.grad although B_0 = 1 is well defined.
    x_safe = jnp.where(x > 0.0, x, 1.0)
    return jnp.exp(-jnp.where(x > 0.0, x_safe**p, 0.0))


def deconvolve_noise_bb(noise_convolved: jnp.ndarray,
                        ells: jnp.ndarray,
                        beam_fwhm_arcmin: float) -> jnp.ndarray:
    """Deconvolve a Gaussian beam from a noise auto-spectrum: N_ℓ / B_ℓ².

    ``FisherForecast(external_noise_bb=...)`` and
    ``bandpower_covariance_blocks_from_noise`` require beam-deconvolved
    noise. Use this on spectra of beam-smoothed maps; NILC / GNILC outputs
    are usually deconvolved already.

    1/B_ℓ² = exp(ℓ(ℓ+1) σ_beam²) reaches ~1e5 at ℓ σ_beam ≈ 3.4 (ℓ ≈ 900 for
    a 30' beam) and overflows float64 at ℓ σ_beam ≈ 27, so restrict the ℓ
    range before calling.

    Args:
        noise_convolved: Beam-convolved noise spectrum, shape (n_ells,) or
                         (n_chan, n_ells).
        ells:            Multipoles, shape (n_ells,).
        beam_fwhm_arcmin: Beam FWHM [arcmin].

    Returns:
        Beam-deconvolved noise, same shape as noise_convolved.
    """
    bl2 = beam_bl(ells, beam_fwhm_arcmin) ** 2
    return noise_convolved / bl2


def noise_nl(channel: Channel,
             ells: jnp.ndarray,
             mission_years: float,
             f_sky: float) -> jnp.ndarray:
    """Beam-deconvolved noise spectrum N_ℓ^BB for a single channel [μK²].

    N_ℓ = w⁻¹ / B_ℓ² × [1 + (ℓ_knee/ℓ)^α_knee]

    Args:
        channel:       Channel specification; ``knee_ell = 0`` gives white noise.
        ells:          1-D array of multipoles (should be > 0).
        mission_years: Mission duration [years].
        f_sky:         Observed sky fraction.
    """
    w_inv = white_noise_power(channel, mission_years, f_sky)
    bl = beam_bl(ells, channel.beam_fwhm_arcmin)
    # Guards against 0/0 at ℓ_knee = 0 or ℓ = 0.
    one_over_f = jnp.where(
        (channel.knee_ell > 0) & (ells > 0),
        (channel.knee_ell / jnp.maximum(ells, 1.0)) ** channel.alpha_knee,
        0.0,
    )
    return w_inv / bl**2 * (1.0 + one_over_f)


def noise_nl_temperature(channel: Channel,
                         ells: jnp.ndarray,
                         mission_years: float,
                         f_sky: float) -> jnp.ndarray:
    """Noise spectrum N_ℓ^TT [μK²]: ``noise_nl`` without the √2, i.e. N_ℓ^BB / 2."""
    return noise_nl(channel, ells, mission_years, f_sky) / 2.0


# -----------------------------------------------------------------------
# Functional noise interface (for differentiable optimization)
# -----------------------------------------------------------------------

def white_noise_power_continuous(
    net_per_detector: jnp.ndarray,
    n_detectors: jnp.ndarray,
    eta_total: jnp.ndarray,
    mission_years: float,
    f_sky: float,
) -> jnp.ndarray:
    """``white_noise_power`` [μK² sr] from raw scalars, all of them traceable."""
    t_obs = mission_years * SECONDS_PER_YEAR
    net_pol_sq = (net_per_detector * jnp.sqrt(2.0)) ** 2
    omega_survey = 4.0 * jnp.pi * f_sky
    return net_pol_sq * omega_survey / (n_detectors * eta_total * t_obs)


def noise_nl_continuous(
    net_per_detector: jnp.ndarray,
    n_detectors: jnp.ndarray,
    beam_fwhm_arcmin: jnp.ndarray,
    eta_total: jnp.ndarray,
    ells: jnp.ndarray,
    mission_years: float,
    f_sky: float,
    knee_ell: jnp.ndarray = 0.0,
    alpha_knee: jnp.ndarray = 1.0,
) -> jnp.ndarray:
    """``noise_nl`` [μK²] from raw scalars, all of them traceable."""
    w_inv = white_noise_power_continuous(
        net_per_detector, n_detectors, eta_total, mission_years, f_sky)
    bl = beam_bl(ells, beam_fwhm_arcmin)
    one_over_f = jnp.where(
        (knee_ell > 0) & (ells > 0),
        (knee_ell / jnp.maximum(ells, 1.0)) ** alpha_knee,
        0.0,
    )
    return w_inv / bl**2 * (1.0 + one_over_f)


def combined_noise_nl(instrument: Instrument,
                      ells: jnp.ndarray,
                      spectrum: str = "BB") -> jnp.ndarray:
    """Inverse-variance combined noise, 1/N_ℓ = Σ_i 1/N_ℓ^i.

    Args:
        instrument: Instrument specification.
        ells:       1-D array of multipoles.
        spectrum:   "BB" (or "EE") for polarization, "TT" for temperature.

    Returns:
        Combined N_ℓ array of same shape as ells [μK²].
    """
    noise_fn = noise_nl_temperature if spectrum == "TT" else noise_nl
    inv_nl_sum = jnp.zeros_like(ells, dtype=float)
    for ch in instrument.channels:
        nl_ch = noise_fn(ch, ells, instrument.mission_duration_years,
                         instrument.f_sky)
        inv_nl_sum = inv_nl_sum + 1.0 / nl_ch
    return 1.0 / inv_nl_sum


def noise_nl_matrix(instrument: Instrument,
                    ells: jnp.ndarray) -> jnp.ndarray:
    """Noise matrix N_ℓ^{ij}, shape (n_channels, n_channels, n_ells) [μK²].

    Diagonal in channel: noise is uncorrelated between channels.

    Args:
        instrument: Full instrument specification.
        ells:       1-D array of multipoles.
    """
    n_chan = len(instrument.channels)
    n_ell = len(ells)
    nl = jnp.zeros((n_chan, n_chan, n_ell))
    for i, ch in enumerate(instrument.channels):
        nl_i = noise_nl(ch, ells, instrument.mission_duration_years,
                        instrument.f_sky)
        nl = nl.at[i, i, :].set(nl_i)
    return nl
