"""Tests for config.py."""

import numpy as np
import pytest

from augr.config import (
    DEFAULT_FIXED,
    DEFAULT_PRIORS,
    DEFAULT_PRIORS_POST_COMPSEP,
    FIDUCIAL_BK15,
    cleaned_map_instrument,
    litebird_like,
    pico_like,
    simple_probe,
    so_like,
)
from augr.foregrounds import GaussianForegroundModel
from augr.instrument import white_noise_power


def test_fiducial_has_all_params():
    """FIDUCIAL_BK15 has exactly r, A_lens, A_res and the Gaussian model parameters."""
    fg_names = GaussianForegroundModel().parameter_names
    expected = {"r", "A_lens", "A_res"} | set(fg_names)
    assert set(FIDUCIAL_BK15.keys()) == expected


def test_fiducial_r_zero():
    assert FIDUCIAL_BK15["r"] == 0.0


def test_fiducial_a_res_unity():
    """A_res = 1 at fiducial (template is the truth)."""
    assert FIDUCIAL_BK15["A_res"] == 1.0


def test_default_priors_keys():
    """DEFAULT_PRIORS covers the spectral indices; A_res is in the post-compsep set."""
    assert "beta_dust" in DEFAULT_PRIORS
    assert "beta_sync" in DEFAULT_PRIORS
    assert "A_res" not in DEFAULT_PRIORS


def test_default_priors_post_compsep():
    """The post-component-separation priors contain only A_res."""
    assert DEFAULT_PRIORS_POST_COMPSEP == {"A_res": 0.3}


def test_default_fixed():
    assert "T_dust" in DEFAULT_FIXED


def test_simple_probe_returns_instrument():
    inst = simple_probe()
    assert len(inst.channels) == 6
    assert inst.mission_duration_years == 5.0


def test_simple_probe_freqs_ordered():
    inst = simple_probe()
    freqs = [ch.nu_ghz for ch in inst.channels]
    assert freqs == sorted(freqs)


def test_pico_like_returns_instrument():
    inst = pico_like()
    assert len(inst.channels) == 21
    assert inst.mission_duration_years == 5.0


# arXiv:1902.10541 Table 1.2, CBE polarization map depth [uK_CMB arcmin] per band.
PICO_CBE_DEPTH_UK_ARCMIN = {
    21.0: 16.9, 25.0: 13.0, 30.0: 8.7, 36.0: 5.6, 43.0: 5.6, 52.0: 4.0, 62.0: 3.8,
    75.0: 3.0, 90.0: 2.0, 108.0: 1.6, 129.0: 1.5, 155.0: 1.3, 186.0: 2.8, 223.0: 3.2,
    268.0: 2.2, 321.0: 3.0, 385.0: 3.2, 462.0: 6.4, 555.0: 32.4, 666.0: 125.0, 799.0: 740.0,
}
PICO_CBE_AGGREGATE_UK_ARCMIN = 0.61  # Table 1.1 / 3.2 "Total"


def test_pico_like_reproduces_published_cbe_depths():
    """The preset's NET, bolometer count and efficiency give PICO's published CBE
    full-sky map depths: 5% per band, 2% for the inverse-variance aggregate.

    Measured: worst bands 268 GHz at 0.960 and 129 GHz at 1.032 (Table 3.2 prints
    array NETs to 2 significant figures), aggregate 0.605 against 0.612.
    """
    inst = pico_like()
    arcmin_per_rad = 180.0 * 60.0 / np.pi
    inv_var = 0.0
    inv_var_pub = 0.0
    for ch in inst.channels:
        w_inv = float(white_noise_power(ch, inst.mission_duration_years, 1.0))  # full sky
        depth = np.sqrt(w_inv) * arcmin_per_rad
        pub = PICO_CBE_DEPTH_UK_ARCMIN[ch.nu_ghz]
        assert abs(depth / pub - 1.0) < 0.05, (ch.nu_ghz, depth, pub)
        inv_var += depth**-2
        inv_var_pub += pub**-2
    aggregate = inv_var**-0.5
    assert abs(aggregate / PICO_CBE_AGGREGATE_UK_ARCMIN - 1.0) < 0.02, aggregate
    assert abs(inv_var_pub**-0.5 / PICO_CBE_AGGREGATE_UK_ARCMIN - 1.0) < 0.01  # the table itself
    assert sum(ch.n_detectors for ch in inst.channels) == 12996


def test_pico_like_aperture_scales_beams_only():
    ref, big = pico_like(), pico_like(aperture_m=2.8)
    for a, b in zip(ref.channels, big.channels, strict=True):
        assert b.beam_fwhm_arcmin == pytest.approx(a.beam_fwhm_arcmin / 2.0)
        assert b.net_per_detector == a.net_per_detector and b.n_detectors == a.n_detectors


def test_pico_frequency_range():
    """PICO covers 21–799 GHz."""
    inst = pico_like()
    freqs = [ch.nu_ghz for ch in inst.channels]
    assert min(freqs) <= 21.0
    assert max(freqs) >= 799.0


def test_litebird_like_returns_instrument():
    """LiteBIRD PTEP Table 3: 15 frequencies from 40 to 402 GHz in 22 sub-array
    channels (mixed LFT pixels at 68/78/89 GHz, LFT+MFT at 100/119/140, MFT+HFT
    at 195), 4508 detectors."""
    inst = litebird_like()
    assert len(inst.channels) == 22
    freqs = sorted({ch.nu_ghz for ch in inst.channels})
    assert len(freqs) == 15
    assert freqs[0] == 40.0
    assert freqs[-1] == 402.0
    assert sum(ch.n_detectors for ch in inst.channels) == 4508


def test_all_channels_positive_net():
    """Every preset channel has positive NET, detector count and beam."""
    for factory in [simple_probe, pico_like, litebird_like]:
        inst = factory()
        for ch in inst.channels:
            assert ch.net_per_detector > 0
            assert ch.n_detectors > 0
            assert ch.beam_fwhm_arcmin > 0


def test_so_like_reproduces_the_published_temperature_depths():
    """Temperature depths of SO's baseline LAT survey (arXiv:1808.07445, Table 1), to 3%.

    The table's caption gives temperature noise; polarization is sqrt(2) higher. Measured
    within 2.1%, the largest at 27 GHz.
    """
    table = {27: 71.0, 39: 36.0, 93: 8.0, 145: 10.0, 225: 22.0, 280: 54.0}
    inst = so_like()
    for ch in inst.channels:
        w_pol = float(white_noise_power(ch, inst.mission_duration_years, inst.f_sky))
        depth_t = np.sqrt(w_pol / 2.0) * 180.0 * 60.0 / np.pi
        np.testing.assert_allclose(depth_t, table[round(ch.nu_ghz)], rtol=0.03)


# ---------------------------------------------------------------------------
# cleaned_map_instrument
# ---------------------------------------------------------------------------

def test_cleaned_map_instrument_single_channel():
    """The placeholder instrument for a cleaned map has one dummy channel."""
    inst = cleaned_map_instrument(f_sky=0.6)
    assert len(inst.channels) == 1
    assert inst.f_sky == 0.6


def test_cleaned_map_instrument_fsky_propagates():
    """f_sky is passed through to the Instrument."""
    for fs in [0.4, 0.6, 1.0]:
        assert cleaned_map_instrument(f_sky=fs).f_sky == fs


def test_cleaned_map_instrument_channel_fields_valid():
    """The dummy channel's fields are all positive."""
    inst = cleaned_map_instrument(f_sky=0.6)
    ch = inst.channels[0]
    assert ch.n_detectors > 0
    assert ch.net_per_detector > 0
    assert ch.beam_fwhm_arcmin > 0
    assert ch.nu_ghz > 0
