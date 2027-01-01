"""sky_patches.py — Sky patch definitions and per-patch noise weights.

Divides the sky into galactic-latitude bands, each with its own foreground
amplitude scaling and scan-strategy noise depth.

Amplitude scalings are relative to the BK15 fiducial (BICEP field at
|b| ~ 60°, f_sky ~ 0.01), for which A_dust_scale = 1, and follow the
Planck 353 GHz BB power at lower latitudes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from augr.crosslinks import yearavg_depth_1d

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SkyPatch:
    """One region of sky with uniform properties for Fisher forecasting.

    Attributes:
        name:           Label (e.g., "clean", "moderate").
        f_sky:          Sky fraction of this patch.
        A_dust_scale:   Multiplier on fiducial A_dust (BK15 reference).
        A_sync_scale:   Multiplier on fiducial A_sync.
        noise_weight:   Integration time density relative to uniform scanning
                        (>1 is deeper).
                        Normalization: Σ(f_sky_p × noise_weight_p) = f_sky_total.
    """
    name: str
    f_sky: float
    A_dust_scale: float
    A_sync_scale: float
    noise_weight: float = 1.0


@dataclass(frozen=True)
class SkyModel:
    """Collection of sky patches covering the observed sky."""
    patches: tuple[SkyPatch, ...]
    description: str = ""

    @property
    def total_f_sky(self) -> float:
        """Sum of the patch sky fractions."""
        return sum(p.f_sky for p in self.patches)

    def validate(self) -> None:
        """Raise ValueError on invalid f_sky, amplitude scales, or noise weights.

        Σ(f_sky × noise_weight) must equal the total f_sky to 1%.
        """
        total = self.total_f_sky
        if total <= 0.0 or total > 1.0:
            raise ValueError(f"total f_sky = {total}, must be in (0, 1]")
        for p in self.patches:
            if p.f_sky <= 0:
                raise ValueError(f"patch '{p.name}' has f_sky <= 0")
            if p.A_dust_scale < 0 or p.A_sync_scale < 0:
                raise ValueError(f"patch '{p.name}' has negative amplitude scale")
            if p.noise_weight <= 0:
                raise ValueError(f"patch '{p.name}' has noise_weight <= 0")
        # Check noise weight normalization
        weighted_sum = sum(p.f_sky * p.noise_weight for p in self.patches)
        if abs(weighted_sum - total) > 0.01 * total:
            raise ValueError(
                f"Σ(f_sky × noise_weight) = {weighted_sum:.4f}, "
                f"expected {total:.4f} (tolerance 1%)")


# ---------------------------------------------------------------------------
# L2 scan strategy model
# ---------------------------------------------------------------------------

# Angle between the galactic and ecliptic poles.
_ECLIPTIC_GALACTIC_TILT_DEG = 60.19


def _galactic_to_ecliptic_lat(gal_lat_deg: float) -> np.ndarray:
    """Ecliptic latitudes [deg] at 360 points around the ring at ``gal_lat_deg``.

    The zero point of galactic longitude is arbitrary; use only for ring
    averages.
    """
    b = np.radians(gal_lat_deg)
    tilt = np.radians(_ECLIPTIC_GALACTIC_TILT_DEG)
    gal_lon = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    # sin(beta_ecl) = sin(b) cos(tilt) - cos(b) sin(tilt) sin(l - l_offset)
    sin_ecl_lat = (np.sin(b) * np.cos(tilt)
                   - np.cos(b) * np.sin(tilt) * np.sin(gal_lon))
    ecl_lat_deg = np.degrees(np.arcsin(np.clip(sin_ecl_lat, -1, 1)))
    return ecl_lat_deg


def patch_noise_weights(patches: tuple[SkyPatch, ...],
                        spin_angle_deg: float = 50.0,
                        precession_angle_deg: float = 45.0,
                        n_lat_samples: int = 100,
                        ) -> tuple[float, ...]:
    """Per-patch noise weights from the L2 scan strategy.

    Averages :func:`augr.crosslinks.yearavg_depth_1d` over each patch.
    Patches must be galactic-latitude bands symmetric in the two hemispheres,
    contiguous from the pole, and ordered cleanest (highest |b|) first. For
    other footprints, set ``SkyPatch.noise_weight`` directly.

    Args:
        patches:              Patches in order of decreasing |b|.
        spin_angle_deg:       Boresight-to-spin-axis angle [deg].
        precession_angle_deg: Spin-axis-to-antisun angle [deg].
        n_lat_samples:        Galactic latitudes sampled per patch.

    Returns:
        Weights normalized to Σ(f_sky_p × w_p) = Σ f_sky_p.
    """
    lat_boundaries = _infer_lat_boundaries(patches)

    raw_weights = []
    for (b_lo, b_hi) in lat_boundaries:
        b_samples = np.linspace(b_lo, b_hi, n_lat_samples)
        depths = []
        for b in b_samples:
            ecl_lats = _galactic_to_ecliptic_lat(b)
            theta_ecl = jnp.deg2rad(90.0 - ecl_lats)
            d = np.array(yearavg_depth_1d(
                theta_ecl, spin_angle_deg, precession_angle_deg,
            ))
            ecl_lats_s = _galactic_to_ecliptic_lat(-b)
            theta_ecl_s = jnp.deg2rad(90.0 - ecl_lats_s)
            d_s = np.array(yearavg_depth_1d(
                theta_ecl_s, spin_angle_deg, precession_angle_deg,
            ))
            depths.append(0.5 * (float(np.mean(d)) + float(np.mean(d_s))))
        raw_weights.append(float(np.mean(depths)))

    f_sky_total = sum(p.f_sky for p in patches)
    weighted = sum(p.f_sky * w for p, w in zip(patches, raw_weights, strict=False))
    if weighted <= 0:
        return tuple(1.0 for _ in patches)
    scale = f_sky_total / weighted
    return tuple(w * scale for w in raw_weights)


def _infer_lat_boundaries(patches: tuple[SkyPatch, ...],
                          ) -> list[tuple[float, float]]:
    """(|b|_lo, |b|_hi) [deg] per patch from f_sky = sin(b_hi) - sin(b_lo).

    Assumes patches ordered from the pole down, symmetric in hemisphere.
    """
    boundaries = []
    b_hi = 90.0
    for p in patches:
        sin_hi = math.sin(math.radians(b_hi))
        sin_lo = sin_hi - p.f_sky
        sin_lo = max(sin_lo, 0.0)
        b_lo = math.degrees(math.asin(sin_lo))
        boundaries.append((b_lo, b_hi))
        b_hi = b_lo
    return boundaries


# ---------------------------------------------------------------------------
# Default sky models
# ---------------------------------------------------------------------------

def single_patch_model(f_sky: float = 0.7) -> SkyModel:
    """One patch with unit amplitude scales and noise weight."""
    return SkyModel(
        patches=(SkyPatch("full", f_sky, 1.0, 1.0, 1.0),),
        description=f"Single patch, f_sky={f_sky}",
    )


def default_3patch_model(include_scan: bool = True) -> SkyModel:
    """Three-patch model: clean / moderate / dusty.

    Galactic-latitude bands with boundaries |b| ≈ 62°, 43°, 29° (total
    f_sky = 0.52) and dust scalings from Planck 353 GHz BB measurements.
    ``include_scan=False`` keeps uniform noise weights.
    """
    patches_no_scan = (
        SkyPatch("clean",    f_sky=0.12, A_dust_scale=1.0,  A_sync_scale=1.0),
        SkyPatch("moderate", f_sky=0.20, A_dust_scale=5.0,  A_sync_scale=2.0),
        SkyPatch("dusty",    f_sky=0.20, A_dust_scale=25.0, A_sync_scale=3.0),
    )
    if include_scan:
        weights = patch_noise_weights(patches_no_scan)
        patches = tuple(
            SkyPatch(p.name, p.f_sky, p.A_dust_scale, p.A_sync_scale, w)
            for p, w in zip(patches_no_scan, weights, strict=False)
        )
    else:
        patches = patches_no_scan
    model = SkyModel(patches, "3-patch galactic latitude model")
    model.validate()
    return model


def default_4patch_model(include_scan: bool = True) -> SkyModel:
    """Four-patch model with finer slicing of the clean sky (f_sky = 0.52).

    Dust amplitude scalings approximate Planck Intermediate Results XXX
    (Planck Collaboration 2016, A&A 586, A133; arXiv:1409.5738), Table 1.
    ``include_scan=False`` keeps uniform noise weights.
    """
    patches_no_scan = (
        SkyPatch("cleanest", f_sky=0.07, A_dust_scale=0.5,  A_sync_scale=0.8),
        SkyPatch("clean",    f_sky=0.08, A_dust_scale=1.5,  A_sync_scale=1.0),
        SkyPatch("moderate", f_sky=0.17, A_dust_scale=5.0,  A_sync_scale=2.0),
        SkyPatch("dusty",    f_sky=0.20, A_dust_scale=20.0, A_sync_scale=3.0),
    )
    if include_scan:
        weights = patch_noise_weights(patches_no_scan)
        patches = tuple(
            SkyPatch(p.name, p.f_sky, p.A_dust_scale, p.A_sync_scale, w)
            for p, w in zip(patches_no_scan, weights, strict=False)
        )
    else:
        patches = patches_no_scan
    model = SkyModel(patches, "4-patch galactic latitude model")
    model.validate()
    return model
