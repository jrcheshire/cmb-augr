"""config.py — Fiducial parameters, priors, and instrument presets.

Fiducial foreground parameters match the BK15 maximum-likelihood values
(Buza 2019 thesis, Sec. 6.3.2; BICEP2/Keck Array 2018, arXiv:1810.05216).

The presets here are ``Channel`` tables taken from published sensitivities,
plus the ``simple_probe`` test fixture and the ``cleaned_map_instrument``
placeholder. To derive NETs and detector counts from optics, use
``augr.telescope`` (``probe_design``, ``flagship_design``, ``to_instrument``).

References:
    PICO: Hanany et al. 2019, arXiv:1902.10541 (mission study report)
    LiteBIRD: LiteBIRD Collaboration 2023, PTEP 2023, 042F01;
          arXiv:2202.02773
    Planck 2015 polarization: Planck Collaboration 2016, A&A 594, A10;
          arXiv:1502.01588
    Simons Observatory: SO Collaboration 2019, JCAP 02, 056;
          arXiv:1808.07445
    CMB-S4: Abazajian et al. (CMB-S4 Collaboration) 2022, arXiv:2203.08024
"""

from __future__ import annotations

import math
from dataclasses import replace

from augr.instrument import (
    GROUND_EFFICIENCY,
    L2_EFFICIENCY,
    PICO_EFFICIENCY,
    Channel,
    Instrument,
    ScalarEfficiency,
)

# ---------------------------------------------------------------------------
# Foreground fiducial parameters
# ---------------------------------------------------------------------------

# Entries absent from SignalModel.parameter_names are ignored: A_res without a
# ResidualTemplateForegroundModel, A_lens in delensed mode.
FIDUCIAL_BK15: dict[str, float] = {
    "r":           0.0,    # tensor-to-scalar ratio (target: r = 0)
    "A_lens":      1.0,    # lensing amplitude (1 = no delensing)
    "A_dust":      4.7,    # dust power at 353 GHz, ℓ=80 [μK²]
    "beta_dust":   1.6,    # dust spectral index
    "alpha_dust": -0.58,   # dust ℓ-dependence power law
    "T_dust":     19.6,    # dust temperature [K] (usually fixed)
    "A_sync":      1.5,    # sync power at 23 GHz, ℓ=80 [μK²]
    "beta_sync":  -3.1,    # synchrotron spectral index (RJ)
    "alpha_sync": -0.6,    # sync ℓ-dependence power law
    "epsilon":     0.0,    # dust–sync correlation ([-1, 1])
    "Delta_dust":  0.0,    # dust frequency decorrelation strength
    "A_res":       1.0,    # residual-template amplitude (post-CompSep mode only)
}

# ---------------------------------------------------------------------------
# Default priors
# ---------------------------------------------------------------------------

DEFAULT_PRIORS: dict[str, float] = {
    "beta_dust":  0.11,   # Planck Collab 2016 (A&A 594, A10; arXiv:1502.01588)
    "beta_sync":  0.3,    # WMAP/Planck synchrotron index uncertainty
}

# Parameters held fixed by default (removed from the Fisher matrix)
DEFAULT_FIXED: list[str] = ["T_dust"]


# ---------------------------------------------------------------------------
# Galactic optical-loading normalizations (photon-noise NET)
# ---------------------------------------------------------------------------
#
# Total-intensity (Stokes I) Galactic brightness for the ``extra_loading`` term of
# ``augr.telescope.photon_noise_net``. Separate from the polarized ``A_dust`` /
# ``A_sync`` above, which set the C_ell foreground model and are ~10-20x smaller.
#
# Means over the Planck HFI GAL070 mask (f_sky = 0.7005):
#   - dust: Planck GNILC dust model (opacity, temperature, spectral index)
#   - sync: Planck 2015 Commander synchrotron amplitude at 408 MHz [uK_RJ]
# Regenerate with scripts/calibrate_galactic_loading.py.
GALACTIC_LOADING: dict[str, float] = {
    "tau_353":         3.6314e-06,  # GNILC Opacity, GAL070 mean
    "beta_d":          1.6199,      # GNILC Spectral-Index, GAL070 mean
    "T_d":             19.436,      # GNILC Temperature [K], GAL070 mean
    "T_sync_ref_K":    15.334,      # Commander I_ML [K_RJ], GAL070 mean @ 408 MHz
    "beta_s":         -3.1,         # RJ index (= FIDUCIAL_BK15 beta_sync)
    "sync_nu_ref_ghz": 0.408,       # Commander NU_REF = 408 MHz
}


def galactic_extra_loading():
    """Galactic dust + synchrotron ``extra_loading`` built from ``GALACTIC_LOADING``.

    Returns a jnp-traceable ``n_extra(nu_hz) -> occupation`` for
    ``BandSpec.extra_loading``.
    """
    from augr.loading import make_galactic_extra_loading

    return make_galactic_extra_loading(**GALACTIC_LOADING)


# ---------------------------------------------------------------------------
# Post-component-separation priors
# ---------------------------------------------------------------------------
#
# For use with a ResidualTemplateForegroundModel. With a parametric foreground
# model underneath, merge: {**DEFAULT_PRIORS, **DEFAULT_PRIORS_POST_COMPSEP}.

DEFAULT_PRIORS_POST_COMPSEP: dict[str, float] = {
    "A_res":      0.3,    # residual-template amplitude, conservative Gaussian.
                          # Carones 2025 (arXiv:2510.20785) uses a flat prior;
                          # drop A_res to reproduce it.
}


# ---------------------------------------------------------------------------
# Moment expansion model fiducials (extends BK15 with new parameters)
# ---------------------------------------------------------------------------

FIDUCIAL_MOMENT: dict[str, float] = {
    **FIDUCIAL_BK15,
    "c_sync":         0.0,    # synchrotron spectral curvature (ARCADE: ~-0.052)
    "Delta_sync":     0.0,    # synchrotron frequency decorrelation
    "omega_d_beta":   0.0,    # dust β_d moment ∝ Var(β_d)
    "omega_d_T":      0.0,    # dust T_d moment ∝ Var(T_d)
    "omega_d_betaT":  0.0,    # dust β_d–T_d cross moment
    "omega_s_beta":   0.0,    # sync β_s moment ∝ Var(β_s)
    "omega_s_c":      0.0,    # sync c_s moment ∝ Var(c_s)
    "omega_s_betac":  0.0,    # sync β_s–c_s cross moment
}

DEFAULT_PRIORS_MOMENT: dict[str, float] = {
    "beta_dust":  0.11,
    "beta_sync":  0.3,
}

DEFAULT_FIXED_MOMENT: list[str] = ["T_dust"]


# ---------------------------------------------------------------------------
# Instrument presets
# ---------------------------------------------------------------------------

def simple_probe() -> Instrument:
    """Small 6-band space instrument for demos and tests.

    Fixed, loosely PICO-like NETs, beams, and detector counts at 30-500 GHz;
    5-year mission, f_sky = 0.7. For a physics-derived design use
    ``to_instrument(probe_design())`` from ``augr.telescope``.
    """
    eff = L2_EFFICIENCY
    channels = (
        Channel(nu_ghz=30.0,  n_detectors=12,  net_per_detector=114.0, beam_fwhm_arcmin=38.4, efficiency=eff),
        Channel(nu_ghz=90.0,  n_detectors=48,  net_per_detector=52.0,  beam_fwhm_arcmin=12.8, efficiency=eff),
        Channel(nu_ghz=150.0, n_detectors=96,  net_per_detector=43.0,  beam_fwhm_arcmin=7.7,  efficiency=eff),
        Channel(nu_ghz=220.0, n_detectors=96,  net_per_detector=65.0,  beam_fwhm_arcmin=5.3,  efficiency=eff),
        Channel(nu_ghz=340.0, n_detectors=48,  net_per_detector=199.0, beam_fwhm_arcmin=3.4,  efficiency=eff),
        Channel(nu_ghz=500.0, n_detectors=12,  net_per_detector=930.0, beam_fwhm_arcmin=2.3,  efficiency=eff),
    )
    return Instrument(channels=channels, mission_duration_years=5.0, f_sky=0.7)


_PICO_REFERENCE_APERTURE_M = 1.4


def pico_like(aperture_m: float = _PICO_REFERENCE_APERTURE_M) -> Instrument:
    """PICO-like probe-class instrument (arXiv:1902.10541, Table 3.2).

    21 bands from 21 to 799 GHz, 12,996 TES bolometers, 5-year L2 mission,
    f_sky = 0.7. Reproduces PICO's published CBE polarization map depths per
    band to ≤4% and in the inverse-variance aggregate (0.605 vs 0.612
    µK·arcmin).

    ``net_per_detector`` is set so that each band gives the table's CBE
    *array* NET under ``PICO_EFFICIENCY`` (90% operability × 95% survey
    efficiency; 25 and 30 GHz lose a further 4 h/day to Ka-band telecom).
    The table's per-bolometer NETs are not used: at 186-321 and 555-799 GHz
    they imply array NETs 1.2-1.4× worse than the printed ones, which are
    what combine to the published depth.

    Args:
        aperture_m: Primary mirror diameter [m]. Beams scale as 1.4/D from
            the published values; NET and detector counts are held fixed.
    """
    beam_scale = _PICO_REFERENCE_APERTURE_M / aperture_m
    # arXiv:1902.10541 Table 3.2:
    # (nu_c [GHz], FWHM [arcmin], CBE bolo NET [uK_CMB sqrt(s)], N_bolo,
    #  CBE array NET [uK_CMB sqrt(s)]).  N_bolo = tiles x pixels/tile x 2 pols.
    _bands = [
        ( 21.0, 38.4,   112.0,  120,  12.0),
        ( 25.0, 32.0,   103.0,  200,   8.4),
        ( 30.0, 28.3,    59.4,  120,   5.7),
        ( 36.0, 23.6,    54.4,  200,   4.0),
        ( 43.0, 22.2,    41.7,  120,   4.0),
        ( 52.0, 18.4,    38.4,  200,   2.8),
        ( 62.0, 12.8,    69.2,  732,   2.7),
        ( 75.0, 10.7,    65.4, 1020,   2.1),
        ( 90.0,  9.5,    37.7,  732,   1.4),
        (108.0,  7.9,    36.2, 1020,   1.1),
        (129.0,  7.4,    27.8,  732,   1.1),
        (155.0,  6.2,    27.5, 1020,   0.9),
        (186.0,  4.3,    70.8,  960,   2.0),
        (223.0,  3.6,    84.2,  900,   2.3),
        (268.0,  3.2,    54.8,  960,   1.5),
        (321.0,  2.6,    77.6,  900,   2.1),
        (385.0,  2.5,    69.1,  960,   2.3),
        (462.0,  2.1,   133.0,  900,   4.5),
        (555.0,  1.5,   658.0,  440,  23.0),
        (666.0,  1.3,  2210.0,  400,  89.0),
        (799.0,  1.1, 10400.0,  360, 526.0),
    ]
    telecom_duty = 20.0 / 24.0
    channels = []
    for nu, fwhm, _bolo_net, n_bolo, array_net in _bands:
        eff = PICO_EFFICIENCY
        if nu in (25.0, 30.0):
            eff = replace(eff, observing_efficiency=eff.observing_efficiency * telecom_duty)
        # per-bolometer NET such that array NET = NET / sqrt(yield * N_bolo)
        net = array_net * math.sqrt(PICO_EFFICIENCY.detector_yield * n_bolo)
        channels.append(
            Channel(nu_ghz=nu, n_detectors=n_bolo, net_per_detector=net,
                    beam_fwhm_arcmin=fwhm * beam_scale, efficiency=eff)
        )
    return Instrument(channels=tuple(channels), mission_duration_years=5.0, f_sky=0.7)


def litebird_like() -> Instrument:
    """LiteBIRD PTEP baseline (LiteBIRD Collaboration 2023, PTEP 2023,
    042F01; arXiv:2202.02773).

    15 bands from 40 to 402 GHz across three telescopes (LFT 40-140 GHz,
    MFT 100-195 GHz, HFT 195-402 GHz); 4508 detectors; 3-year L2 mission;
    f_sky = 0.7.

    Bands observed by two sub-arrays (LFT+MFT, MFT+HFT, or two LFT pixel
    sizes) appear as two Channels at the same frequency, 22 in total, so
    each keeps its own beam and the Fisher matrix combines them optimally
    per ℓ. NETs and FWHMs are the PTEP channel-specification table values.

    Efficiencies follow PTEP Eq. 32 (the 0.95 margin is
    ``data_cut_fraction``), except ``polarization_efficiency`` = 0.90, where
    Eq. 32 assumes 1.0 and folds HWP losses into NET_det.
    """
    eff = ScalarEfficiency(
        detector_yield=0.80,
        observing_efficiency=0.85,
        data_cut_fraction=0.95,
        cosmic_ray_deadtime=0.95,
        polarization_efficiency=0.90,
    )
    # (nu_ghz, n_det, NET_det [μK√s], FWHM [arcmin])
    _bands = [
        # --- LFT only, single-pixel bands ---
        ( 40.0,   48, 114.63, 70.5),   # LFT
        ( 50.0,   24,  72.48, 58.5),   # LFT
        ( 60.0,   48,  65.28, 51.1),   # LFT
        # --- LFT mixed-pixel bands (16mm + 32mm sub-arrays) ---
        ( 68.0,  144, 105.64, 41.6),   # LFT 16mm
        ( 68.0,   24,  68.81, 47.1),   # LFT 32mm
        ( 78.0,  144,  82.51, 36.9),   # LFT 16mm
        ( 78.0,   48,  58.61, 43.8),   # LFT 32mm
        ( 89.0,  144,  65.18, 33.0),   # LFT 16mm
        ( 89.0,   24,  62.33, 41.5),   # LFT 32mm
        # --- LFT + MFT overlaps ---
        (100.0,  144,  54.88, 30.2),   # LFT
        (100.0,  366,  71.70, 37.8),   # MFT
        (119.0,  144,  40.78, 26.3),   # LFT
        (119.0,  488,  55.65, 33.6),   # MFT
        (140.0,  144,  38.44, 23.7),   # LFT
        (140.0,  366,  54.00, 30.8),   # MFT
        # --- MFT only ---
        (166.0,  488,  54.37, 28.9),
        # --- MFT + HFT overlap ---
        (195.0,  366,  59.61, 28.0),   # MFT
        (195.0,  254,  73.96, 28.6),   # HFT
        # --- HFT only ---
        (235.0,  254,  76.06, 24.7),
        (280.0,  254,  97.26, 22.5),
        (337.0,  254, 154.64, 20.9),
        (402.0,  338, 385.69, 17.9),
    ]
    channels = tuple(
        Channel(nu_ghz=nu, n_detectors=nd, net_per_detector=net,
                beam_fwhm_arcmin=fwhm, efficiency=eff)
        for nu, nd, net, fwhm in _bands
    )
    return Instrument(channels=channels, mission_duration_years=3.0, f_sky=0.7)


def cleaned_map_instrument(f_sky: float,
                           mission_years: float = 3.0,
                           nu_ghz: float = 150.0) -> Instrument:
    """Single-channel placeholder Instrument for post-component-separation use.

    Represents a cleaned CMB map (e.g. NILC output). Only ``f_sky`` enters
    the Fisher matrix, through the Knox mode count (2ℓ+1) Δℓ f_sky. NET,
    detector count, and beam are dummies: pass the real beam-deconvolved
    noise as ``FisherForecast(external_noise_bb=...)``, which is required
    because ``requires_external_noise`` is set. Pair with
    ``NullForegroundModel`` or ``ResidualTemplateForegroundModel``.

    Args:
        f_sky:         Effective sky fraction.
        mission_years: Dummy; must be > 0.
        nu_ghz:        Dummy band centre; any positive value.
    """
    dummy_channel = Channel(
        nu_ghz=nu_ghz,
        n_detectors=1,
        net_per_detector=1.0,   # placeholder; overridden by external noise
        beam_fwhm_arcmin=1.0,   # placeholder; spectra are beam-deconvolved
        efficiency=L2_EFFICIENCY,
    )
    return Instrument(
        channels=(dummy_channel,),
        mission_duration_years=mission_years,
        f_sky=f_sky,
        requires_external_noise=True,
    )


def so_like() -> Instrument:
    """SO LAT-like ground-based wide survey (SO Collaboration 2019,
    JCAP 02, 056; arXiv:1808.07445, baseline).

    6 bands from 27-280 GHz, ~21k TES bolometers, 5-year survey, f_sky = 0.4.
    NETs are tuned to the baseline LAT depths of Table 1, which are for
    temperature: 71/36/8/10/22/54 μK-arcmin at 27/39/93/145/225/280 GHz, to 2%.
    Polarization depths are √2 higher. This is the large telescope's wide
    survey, not the small telescopes' deep one that targets r.

    Atmospheric 1/f noise is not included (``knee_ell`` = 0), so forecasts
    are optimistic at ℓ ≲ 30; use ``ell_min`` ≈ 30.
    """
    eff = GROUND_EFFICIENCY
    # (nu_ghz, n_det, NET [μK√s], FWHM [arcmin])
    # FWHM from Table 1.
    _bands = [
        ( 27.0,   36,  269.0, 7.4),
        ( 39.0,   36,  134.0, 5.1),
        ( 93.0, 7600,  431.0, 2.2),
        (145.0, 9800,  612.0, 1.4),
        (225.0, 2500,  680.0, 1.0),
        (280.0, 1000, 1056.0, 0.9),
    ]
    channels = tuple(
        Channel(nu_ghz=nu, n_detectors=nd, net_per_detector=net,
                beam_fwhm_arcmin=fwhm, efficiency=eff)
        for nu, nd, net, fwhm in _bands
    )
    return Instrument(channels=channels, mission_duration_years=5.0, f_sky=0.4)


def cmbs4_like() -> Instrument:
    """CMB-S4-like ground-based wide survey (Abazajian et al. 2022,
    arXiv:2203.08024).

    7 bands from 30-270 GHz, ~343k TES bolometers, 7-year survey,
    f_sky = 0.4. NETs are tuned so the polarization depths from
    ``white_noise_power`` are ~50/30/3.5/3.0/1.7/5.0/10 μK-arcmin at
    30/40/85/95/150/220/270 GHz. The deep delensing patch is not modelled.

    Atmospheric 1/f noise is not included (``knee_ell`` = 0), so forecasts
    are optimistic at ℓ ≲ 30; use ``ell_min`` ≈ 30.
    """
    eff = GROUND_EFFICIENCY
    # (nu_ghz, n_det, NET [μK√s], FWHM [arcmin])
    # FWHM scaled as 1.5' × (150/ν) for a ~6 m aperture.
    _bands = [
        ( 30.0,    200,  370.0, 7.4),
        ( 40.0,    280,  260.0, 5.6),
        ( 85.0,  50000,  405.0, 2.6),
        ( 95.0,  68000,  405.0, 2.3),
        (150.0, 150000,  340.0, 1.5),
        (220.0,  50000,  580.0, 1.0),
        (270.0,  25000,  820.0, 0.8),
    ]
    channels = tuple(
        Channel(nu_ghz=nu, n_detectors=nd, net_per_detector=net,
                beam_fwhm_arcmin=fwhm, efficiency=eff)
        for nu, nd, net, fwhm in _bands
    )
    return Instrument(channels=channels, mission_duration_years=7.0, f_sky=0.4)
