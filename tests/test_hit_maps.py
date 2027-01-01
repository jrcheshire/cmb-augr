"""Tests for augr.hit_maps, the L2 HEALPix hit-map generator."""

from __future__ import annotations

import unittest

import healpy as hp
import jax.numpy as jnp
import numpy as np

from augr.crosslinks import yearavg_depth_1d
from augr.hit_maps import l2_hit_map, mean_pixel_rescale_factor
from augr.sky_patches import (
    _infer_lat_boundaries,
    default_3patch_model,
    patch_noise_weights,
)


class TestL2HitMap(unittest.TestCase):

    def test_ecliptic_frame_identity(self):
        """coord='E' map equals yearavg_depth_1d at each pixel's colatitude (1e-12)."""
        nside = 32
        m = l2_hit_map(nside=nside, coord="E")

        npix = hp.nside2npix(nside)
        theta, _ = hp.pix2ang(nside, np.arange(npix))
        expected = np.array(yearavg_depth_1d(jnp.asarray(theta)))

        np.testing.assert_allclose(m, expected, rtol=0, atol=1e-12)

    def test_pole_deeper_than_bulk(self):
        """Mean depth at ecliptic latitude 80-85 exceeds that at 30-45 deg.

        The depth peaks near theta_ecl = |prec - spin| = 5 deg.
        """
        nside = 128
        m = l2_hit_map(nside=nside, coord="E")

        npix = hp.nside2npix(nside)
        theta, _ = hp.pix2ang(nside, np.arange(npix))
        ecl_lat_deg = 90.0 - np.degrees(theta)

        pole_band = (ecl_lat_deg >= 80.0) & (ecl_lat_deg <= 85.0)
        mid_band = (ecl_lat_deg >= 30.0) & (ecl_lat_deg <= 45.0)
        self.assertGreater(pole_band.sum(), 100)
        self.assertGreater(mid_band.sum(), 100)
        self.assertGreater(m[pole_band].mean(), m[mid_band].mean())

    def test_galactic_bands_match_patch_weights(self):
        """Galactic-band averages of the map agree with patch_noise_weights to 5%.

        The map rotates with hp.Rotator and patch_noise_weights with its own
        analytic rotation. The 5% covers their different averaging: HEALPix pixel
        area against uniform sampling in b.
        """
        nside = 64
        m = l2_hit_map(nside=nside, coord="G")

        patches = default_3patch_model(include_scan=False).patches
        boundaries = _infer_lat_boundaries(patches)

        npix = hp.nside2npix(nside)
        theta, _ = hp.pix2ang(nside, np.arange(npix))
        abs_b = np.abs(90.0 - np.degrees(theta))

        raw_weights = []
        for (b_lo, b_hi) in boundaries:
            mask = (abs_b >= b_lo) & (abs_b < b_hi)
            self.assertGreater(mask.sum(), 100)
            raw_weights.append(float(m[mask].mean()))

        # patch_noise_weights normalization: sum(f_sky_p * w_p) = sum(f_sky_p).
        f_sky_total = sum(p.f_sky for p in patches)
        weighted = sum(p.f_sky * w for p, w in zip(patches, raw_weights, strict=False))
        scale = f_sky_total / weighted
        map_weights = tuple(w * scale for w in raw_weights)

        ref_weights = patch_noise_weights(patches)

        for mw, rw in zip(map_weights, ref_weights, strict=False):
            np.testing.assert_allclose(mw, rw, rtol=0.05)

    def test_coord_invalid_raises(self):
        with self.assertRaises(ValueError):
            l2_hit_map(nside=16, coord="X")

    def test_unsurveyed_polar_caps(self):
        """Ecliptic latitudes the boresight never reaches are exactly 0.

        With spin=30, prec=20 the scan covers |ecl_lat| <= 50 deg.
        """
        m = l2_hit_map(nside=32, spin_angle_deg=30.0,
                       precession_angle_deg=20.0, coord="E")
        npix = hp.nside2npix(32)
        theta, _ = hp.pix2ang(32, np.arange(npix))
        ecl_lat_deg = 90.0 - np.degrees(theta)
        polar_mask = np.abs(ecl_lat_deg) > 60.0
        self.assertGreater(polar_mask.sum(), 10)
        self.assertTrue(np.all(m[polar_mask] == 0.0))


class TestMeanPixelRescaleFactor(unittest.TestCase):

    def test_uniform_returns_one(self):
        """A constant hit map gives 1."""
        self.assertAlmostEqual(
            mean_pixel_rescale_factor(np.full(1000, 7.3)), 1.0
        )

    def test_l2_factor_greater_than_one(self):
        """The default L2 hit map is non-uniform, so its factor exceeds 1."""
        m = l2_hit_map(nside=32, coord="E")
        k = mean_pixel_rescale_factor(m)
        self.assertGreater(k, 1.0)

    def test_ignores_unsurveyed_pixels(self):
        """Zero pixels are excluded from the surveyed-sky average."""
        hits = np.concatenate([np.ones(500), np.zeros(500)])
        self.assertAlmostEqual(mean_pixel_rescale_factor(hits), 1.0)

    def test_all_zero_raises(self):
        with self.assertRaises(ValueError):
            mean_pixel_rescale_factor(np.zeros(100))


if __name__ == "__main__":
    unittest.main()
