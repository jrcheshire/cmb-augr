"""Tests for ``augr.crosslinks_southpole``."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr._chi2alpha import chi2alpha
from augr.crosslinks_southpole import (
    BA_DECK_ANGLES_8,
    h_k_boresight,
    h_k_map_southpole,
    h_k_offaxis,
    southpole_field_mask,
)

# -----------------------------------------------------------------------------
# Helpers: time-domain Monte Carlo of h_k
# -----------------------------------------------------------------------------


def _parallactic_deviation_deg(ha_deg, dec_deg, lat_deg):
    """Deviation of the parallactic angle eta from 180 deg, in [-180, 180).

    tan(eta) = sin(HA) cos(lat) / (sin(lat) cos(dec) - cos(lat) sin(dec) cos(HA)).
    Zero at lat = -90 deg, where the celestial pole is at the zenith; at
    lat = -90 deg + eps it is eps * sin(HA) / cos(dec) to leading order.
    """
    ha = np.deg2rad(ha_deg)
    dec = np.deg2rad(dec_deg)
    lat = np.deg2rad(lat_deg)
    num = np.sin(ha) * np.cos(lat)
    den = np.sin(lat) * np.cos(dec) - np.cos(lat) * np.sin(dec) * np.cos(ha)
    eta = np.rad2deg(np.arctan2(num, den))
    return ((eta - 180.0 + 180.0) % 360.0) - 180.0


def _hk_mc_time_domain(
    dec_deg, deck_distribution, deck_weights, ha_window_deg,
    r_deg, theta_fp_deg, chi_deg, lat_deg, k, n_samples, rng,
):
    """Empirical h_k at one pixel from n_samples random (HA, deck) pairs.

    Angles in degrees. For lat_deg != -90 the parallactic deviation is added to
    each polarization angle."""
    ha = rng.uniform(ha_window_deg[0], ha_window_deg[1], size=n_samples)
    deck_idx = rng.choice(len(deck_distribution), p=deck_weights, size=n_samples)
    decks = np.asarray(deck_distribution)[deck_idx]
    alphas = np.array([
        float(chi2alpha(0.0, dec_deg, r_deg, theta_fp_deg, chi_deg, float(d)))
        for d in decks
    ])
    if lat_deg != -90.0:
        alphas = alphas + _parallactic_deviation_deg(ha, dec_deg, lat_deg)
    return np.mean(np.exp(-1j * k * np.deg2rad(alphas)))


# =============================================================================
# Boresight
# =============================================================================


# -- single deck: closed form match --------------------------------------------

@pytest.mark.parametrize("deck", [0.0, 45.0, 113.0, -68.0, 200.0])
@pytest.mark.parametrize("chi", [0.0, 11.0, -45.0])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_single_deck_closed_form(deck, chi, k):
    """Single-deck h_k = exp(-i k alpha) with alpha = -90 + chi + deck (deg)."""
    decks = jnp.array([deck])
    actual = complex(h_k_boresight(decks, chi_deg=chi, k=k))
    alpha_rad = np.deg2rad(-90.0 + chi + deck)
    expected = np.exp(-1j * k * alpha_rad)
    assert np.isclose(actual, expected, atol=1e-12)


# -- consistency with chi2alpha ------------------------------------------------

def test_consistency_with_chi2alpha_r0():
    """h_k_boresight uses the same alpha as chi2alpha at r=0."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    chi = 17.0
    k = 2

    alpha_per_deck = jnp.array([
        float(chi2alpha(0.0, -55.0, 0.0, 0.0, chi, float(d))) for d in decks
    ])
    expected = complex(np.mean(np.exp(-1j * k * np.deg2rad(np.asarray(alpha_per_deck)))))

    actual = complex(h_k_boresight(decks, chi_deg=chi, k=k))
    assert np.isclose(actual, expected, atol=1e-12)


# -- symmetry: 4 evenly spaced decks kill k = 1, 2, 3 --------------------------

@pytest.mark.parametrize("k,expected_zero", [(1, True), (2, True), (3, True), (4, False)])
def test_uniform_4deck_symmetry(k, expected_zero):
    """Equal-weight decks at {0, 90, 180, 270} null h_1..h_3 and give |h_4| = 1
    (the four 4*alpha values coincide mod 2 pi)."""
    decks = jnp.array([0.0, 90.0, 180.0, 270.0])
    h = complex(h_k_boresight(decks, chi_deg=0.0, k=k))
    if expected_zero:
        assert abs(h) < 1e-12, f"k={k}: expected ~0, got {h}"
    else:
        assert np.isclose(abs(h), 1.0, atol=1e-12), f"k={k}: expected |h|=1, got {abs(h)}"


# -- Schwarz inequality --------------------------------------------------------

@pytest.mark.parametrize("k", [1, 2, 4])
def test_modulus_bounded_by_one(k):
    """|h_k| <= 1 for random deck angles and weights."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(2, 12))
        decks = jnp.asarray(rng.uniform(-180, 180, size=n))
        weights = jnp.asarray(rng.uniform(0.1, 5.0, size=n))
        h = complex(h_k_boresight(decks, weights=weights, k=k))
        assert abs(h) <= 1.0 + 1e-12, f"|h|={abs(h)} > 1"


# -- chi acts as a pure phase --------------------------------------------------

@pytest.mark.parametrize("chi", [0.0, 17.0, -45.0, 90.0])
def test_chi_is_pure_phase(chi):
    """chi leaves |h_k| unchanged and shifts its phase by -k chi."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    h0 = complex(h_k_boresight(decks, chi_deg=0.0, k=2))
    hc = complex(h_k_boresight(decks, chi_deg=chi, k=2))
    assert np.isclose(abs(h0), abs(hc), atol=1e-12)
    if abs(h0) > 1e-12:
        dphi_deg = (np.angle(hc, deg=True) - np.angle(h0, deg=True)) % 360.0
        expected = (-2.0 * chi) % 360.0
        assert np.isclose(dphi_deg, expected, atol=1e-9)


# -- weights normalisation -----------------------------------------------------

def test_weights_normalisation():
    """Unnormalised weights give the same result as normalised ones."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    raw_weights = jnp.array([2.0, 3.0, 5.0, 7.0])
    norm_weights = raw_weights / raw_weights.sum()
    h_raw = complex(h_k_boresight(decks, weights=raw_weights, k=2))
    h_norm = complex(h_k_boresight(decks, weights=norm_weights, k=2))
    assert np.isclose(h_raw, h_norm, atol=1e-12)


# -- direct MC ----------------------------------------------------------------

def test_against_direct_mc():
    """Closed form matches the average of exp(-i k alpha) over 200k deck draws.

    The MC error is at most 1/sqrt(N) ~ 2e-3; gate 5e-3.
    """
    decks = np.array([68.0, 113.0, 248.0, 293.0])
    weights_raw = np.array([2.0, 3.0, 5.0, 7.0])
    weights = weights_raw / weights_raw.sum()
    chi = 11.0
    k = 2

    rng = np.random.default_rng(0)
    n = 200_000
    sampled_decks = rng.choice(decks, size=n, p=weights)
    alpha_rad = np.deg2rad(-90.0 + chi + sampled_decks)
    h_mc = np.mean(np.exp(-1j * k * alpha_rad))

    h_closed = complex(h_k_boresight(jnp.asarray(decks),
                                     weights=jnp.asarray(weights),
                                     chi_deg=chi, k=k))

    assert abs(h_mc - h_closed) < 5e-3, (
        f"closed form {h_closed} vs MC {h_mc}: |diff|={abs(h_mc - h_closed):.3e}"
    )


# -- JAX differentiability ----------------------------------------------------

def test_grad_through_weights():
    """jax.grad of |h_k|^2 with respect to the weights is finite."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])

    def loss(weights):
        h = h_k_boresight(decks, weights=weights, chi_deg=0.0, k=2)
        return jnp.real(h * jnp.conj(h))

    g = jax.grad(loss)(jnp.array([2.0, 3.0, 5.0, 7.0]))
    assert g.shape == (4,)
    assert jnp.all(jnp.isfinite(g))


def test_grad_through_decks():
    """jax.grad of |h_k|^2 with respect to the deck angles is finite."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])

    def loss(d):
        h = h_k_boresight(d, chi_deg=0.0, k=4)
        return jnp.real(h * jnp.conj(h))

    g = jax.grad(loss)(decks)
    assert g.shape == (4,)
    assert jnp.all(jnp.isfinite(g))


# -- input validation ----------------------------------------------------------

def test_k_must_be_positive_integer():
    decks = jnp.array([0.0, 90.0])
    with pytest.raises(ValueError):
        h_k_boresight(decks, k=0)
    with pytest.raises(ValueError):
        h_k_boresight(decks, k=-1)
    with pytest.raises(ValueError):
        h_k_boresight(decks, k=1.5)


# =============================================================================
# Off-axis and 2-D map
# =============================================================================

# -- r=0 reduces to boresight -------------------------------------------------

@pytest.mark.parametrize("dec", [-90.0, -73.0, -55.0, -38.0])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_offaxis_r0_matches_boresight(dec, k):
    """h_k_offaxis(r=0) == h_k_boresight at any declination."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    chi = 11.0
    h_off = complex(h_k_offaxis(dec, decks, chi_deg=chi, r_deg=0.0, k=k))
    h_bs = complex(h_k_boresight(decks, chi_deg=chi, k=k))
    assert np.isclose(h_off, h_bs, atol=1e-12)


# -- consistency with chi2alpha applied per-deck -------------------------------

def test_offaxis_consistency_with_chi2alpha():
    """h_k_offaxis matches the average over a per-deck chi2alpha loop."""
    dec = -55.0
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    chi = 17.0
    r = 2.0
    theta_fp = 45.0
    k = 2

    alphas = jnp.array([
        float(chi2alpha(0.0, dec, r, theta_fp, chi, float(d))) for d in decks
    ])
    expected = complex(np.mean(np.exp(-1j * k * np.deg2rad(np.asarray(alphas)))))

    actual = complex(h_k_offaxis(dec, decks, r_deg=r, theta_fp_deg=theta_fp,
                                 chi_deg=chi, k=k))
    assert np.isclose(actual, expected, atol=1e-12)


# -- vectorization over dec ---------------------------------------------------

def test_offaxis_vectorized_over_dec():
    """An array of declinations matches scalar calls."""
    decs = jnp.linspace(-73.0, -38.0, 8)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    out = h_k_offaxis(decs, decks, r_deg=2.0, theta_fp_deg=45.0,
                      chi_deg=11.0, k=2)
    assert out.shape == (8,)
    for i, dec in enumerate(decs):
        expected = complex(h_k_offaxis(float(dec), decks, r_deg=2.0,
                                       theta_fp_deg=45.0, chi_deg=11.0, k=2))
        assert np.isclose(complex(out[i]), expected, atol=1e-12)


# -- continuity in r at r=0 ----------------------------------------------------

def test_offaxis_continuous_at_r0():
    """At small r, h_k_offaxis approaches the r=0 (boresight) value."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    h_0 = complex(h_k_offaxis(-55.0, decks, r_deg=0.0, theta_fp_deg=45.0))
    h_eps = complex(h_k_offaxis(-55.0, decks, r_deg=1e-5, theta_fp_deg=45.0))
    assert np.isclose(h_0, h_eps, atol=1e-6)


# -- 2-D map: RA-invariance ---------------------------------------------------

def test_map_ra_invariance():
    """The map, shape (n_ra, n_dec), does not depend on RA."""
    ra_grid = jnp.linspace(-60.0, 60.0, 12)
    dec_grid = jnp.linspace(-73.0, -38.0, 8)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    m = h_k_map_southpole(ra_grid, dec_grid, decks, r_deg=2.0,
                          theta_fp_deg=45.0, chi_deg=11.0, k=2)
    assert m.shape == (12, 8)
    for i in range(m.shape[0]):
        assert np.allclose(m[i, :], m[0, :], atol=1e-15)


def test_map_dec_dependence_at_boresight_is_flat():
    """At r=0 the map is constant in Dec as well as RA."""
    ra_grid = jnp.linspace(-60.0, 60.0, 6)
    dec_grid = jnp.linspace(-73.0, -38.0, 6)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    m = h_k_map_southpole(ra_grid, dec_grid, decks, r_deg=0.0)
    assert np.allclose(m, m[0, 0], atol=1e-15)


def test_map_phase_varies_with_dec_offaxis():
    """At r > 0 the complex h_k varies along Dec; only its phase does
    (see test_offaxis_amplitude_invariance)."""
    ra_grid = jnp.linspace(-60.0, 60.0, 6)
    dec_grid = jnp.linspace(-73.0, -38.0, 6)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    m = h_k_map_southpole(ra_grid, dec_grid, decks, r_deg=2.0,
                          theta_fp_deg=45.0, chi_deg=11.0, k=2)
    assert not np.allclose(m[0, 0], m[0, -1], atol=1e-6)


# =============================================================================
# BICEP Array 8-deck preset and latitude offset
# =============================================================================


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7])
def test_ba_8deck_preset_nulls_h_k(k):
    """The BICEP Array 8-deck cycle (45 deg steps) nulls h_k for k = 1..7.

    sum_{n=0..7} exp(-i k * 45 deg * n) vanishes unless k is a multiple of 8.
    This covers the h_1, h_2, h_4 that source B-mode bias in Wallis et al. 2017
    (arXiv:1604.02290)."""
    decks = jnp.asarray(BA_DECK_ANGLES_8)
    h = complex(h_k_boresight(decks, chi_deg=11.0, k=k))
    assert abs(h) < 1e-12, f"k={k}: |h|={abs(h):.3e}, expected ~0"


def test_ba_8deck_preset_nonzero_at_h8():
    """At k=8 all 8*alpha values coincide mod 2 pi, so |h_8| = 1."""
    decks = jnp.asarray(BA_DECK_ANGLES_8)
    h = complex(h_k_boresight(decks, chi_deg=0.0, k=8))
    assert np.isclose(abs(h), 1.0, atol=1e-12)


# -- time-domain MC at lat = -90 deg matches closed form -----------------------

@pytest.mark.slow
def test_mc_matches_closed_form_at_lat_minus_90():
    """At lat = -90 deg the time-domain MC matches the off-axis closed form.

    Sampling noise is 1/sqrt(N) ~ 2e-3; gate 5e-3. k=8 because the closed form
    is zero for k = 1..7.
    """
    rng = np.random.default_rng(0)
    decks = list(BA_DECK_ANGLES_8)
    weights = [1.0 / len(decks)] * len(decks)
    n = 200_000

    h_mc = _hk_mc_time_domain(
        dec_deg=-55.0, deck_distribution=decks, deck_weights=weights,
        ha_window_deg=(-60.0, 60.0), r_deg=2.0, theta_fp_deg=45.0,
        chi_deg=11.0, lat_deg=-90.0, k=8, n_samples=n, rng=rng,
    )
    h_closed = complex(h_k_offaxis(
        -55.0, jnp.asarray(decks), r_deg=2.0, theta_fp_deg=45.0,
        chi_deg=11.0, k=8,
    ))
    assert abs(h_mc - h_closed) < 5e-3, f"diff={abs(h_mc - h_closed):.3e}"


# -- lat = -89.99 deg deviation is bounded by O(eps^2) -------------------------

@pytest.mark.slow
def test_lat_offset_correction_is_negligible():
    """h_8 at lat = -89.99 deg (eps ~ 1.7e-4 rad) matches lat = -90 deg to 1e-4.

    A symmetric HA window averages the leading eps*sin(HA) correction to zero,
    leaving O(eps^2). Both runs share their random samples, so the difference
    is the latitude correction alone.
    """
    rng = np.random.default_rng(0)
    decks = list(BA_DECK_ANGLES_8)
    weights = [1.0 / len(decks)] * len(decks)
    n = 200_000

    h_polar = _hk_mc_time_domain(
        -55.0, decks, weights, (-60.0, 60.0),
        r_deg=2.0, theta_fp_deg=45.0, chi_deg=11.0,
        lat_deg=-90.0, k=8, n_samples=n, rng=rng,
    )
    rng2 = np.random.default_rng(0)  # same HA and deck samples
    h_mapo = _hk_mc_time_domain(
        -55.0, decks, weights, (-60.0, 60.0),
        r_deg=2.0, theta_fp_deg=45.0, chi_deg=11.0,
        lat_deg=-89.99, k=8, n_samples=n, rng=rng2,
    )
    diff = abs(h_polar - h_mapo)
    assert diff < 1e-4, (
        f"|h(-89.99) - h(-90)| = {diff:.3e}, expected << 1e-3 (MC noise)"
    )


# -- parallactic deviation helper ----------------------------------------------

def test_parallactic_deviation_zero_at_lat_minus_90():
    """At lat = -90 deg the deviation is 0 at every HA and dec."""
    has = np.array([-60.0, -10.0, 0.0, 17.0, 60.0])
    decs = np.array([-73.0, -55.0, -38.0])
    for ha in has:
        for dec in decs:
            d = _parallactic_deviation_deg(ha, dec, -90.0)
            assert abs(d) < 1e-10, f"ha={ha} dec={dec}: deviation={d}"


def test_parallactic_deviation_scales_with_eps():
    """At small eps the magnitude is |eps * sin(HA) / cos(dec)| (rtol 1e-2).

    The sign follows the polarization-angle convention and does not affect |h_k|.
    """
    ha = 30.0
    dec = -55.0
    eps_deg = 0.01  # lat = -89.99
    d = _parallactic_deviation_deg(ha, dec, -90.0 + eps_deg)
    expected_mag = abs(np.rad2deg(np.deg2rad(eps_deg) *
                                  np.sin(np.deg2rad(ha)) / np.cos(np.deg2rad(dec))))
    assert np.isclose(abs(d), expected_mag, rtol=1e-2), \
        f"got |d|={abs(d)}, expected ~{expected_mag}"


def test_offaxis_amplitude_invariance():
    """|h_k|^2 is invariant under (r, theta_fp, dec) for a single detector.

    The off-axis correction shifts alpha by the same amount at every deck angle
    (the azimuth in chi2alpha does not depend on thetaref), so h_k changes by a
    pure phase."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    chi = 11.0
    h_bs = complex(h_k_boresight(decks, chi_deg=chi, k=2))
    amp2_bs = abs(h_bs) ** 2

    for dec in (-73.0, -55.0, -38.0):
        for r in (0.5, 2.0, 5.0):
            for theta_fp in (0.0, 45.0, 137.0):
                h = complex(h_k_offaxis(dec, decks, r_deg=r,
                                        theta_fp_deg=theta_fp, chi_deg=chi, k=2))
                assert np.isclose(abs(h) ** 2, amp2_bs, atol=1e-12), (
                    f"dec={dec} r={r} theta_fp={theta_fp}: "
                    f"|h|^2={abs(h)**2}, expected {amp2_bs}"
                )


# -- field mask shape and bounds ----------------------------------------------

def test_field_mask_shape_and_defaults():
    ra = jnp.linspace(-90.0, 90.0, 19)  # 10 deg spacing
    dec = jnp.linspace(-90.0, 0.0, 10)  # 10 deg spacing
    mask = southpole_field_mask(ra, dec)
    assert mask.shape == (19, 10)
    assert bool(mask[9, 4])  # (ra, dec) = (0, -50): inside the default field
    assert not bool(mask[17, 4])  # (80, -50): outside in RA
    assert not bool(mask[9, 0])  # (0, -90): outside in Dec


def test_field_mask_custom_bounds():
    ra = jnp.array([-30.0, 0.0, 30.0])
    dec = jnp.array([-60.0, -50.0, -40.0])
    mask = southpole_field_mask(ra, dec,
                                ra_min=-20.0, ra_max=20.0,
                                dec_min=-55.0, dec_max=-45.0)
    expected = np.array([
        [False, False, False],   # ra=-30
        [False, True,  False],   # ra=0
        [False, False, False],   # ra=30
    ])
    assert np.array_equal(np.asarray(mask), expected)


# -- JAX differentiability through the off-axis path --------------------------

def test_grad_offaxis_through_r():
    """jax.grad of |h_k|^2 with respect to r is finite at r = 2 deg."""
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])

    def loss(r):
        h = h_k_offaxis(-55.0, decks, r_deg=r, theta_fp_deg=45.0,
                        chi_deg=0.0, k=2)
        return jnp.real(h * jnp.conj(h))

    g = jax.grad(loss)(jnp.float64(2.0))
    assert jnp.isfinite(g)


def test_grad_map_through_chi():
    """jax.grad through h_k_map_southpole with respect to chi_deg is finite."""
    ra = jnp.linspace(-60.0, 60.0, 6)
    dec = jnp.linspace(-73.0, -38.0, 6)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])

    def loss(chi):
        m = h_k_map_southpole(ra, dec, decks, r_deg=2.0, theta_fp_deg=45.0,
                              chi_deg=chi, k=2)
        return jnp.real(jnp.sum(m * jnp.conj(m)))

    g = jax.grad(loss)(jnp.float64(11.0))
    assert jnp.isfinite(g)


# -- |h_k| <= 1 in the map -----------------------------------------------------

def test_map_modulus_bounded():
    ra = jnp.linspace(-60.0, 60.0, 6)
    dec = jnp.linspace(-73.0, -38.0, 6)
    decks = jnp.array([68.0, 113.0, 248.0, 293.0])
    for k in (1, 2, 4):
        m = h_k_map_southpole(ra, dec, decks, r_deg=2.0, theta_fp_deg=45.0,
                              chi_deg=11.0, k=k)
        assert np.all(np.abs(m) <= 1.0 + 1e-12)
