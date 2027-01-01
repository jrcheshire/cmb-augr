"""Calibrate the Galactic dust + synchrotron optical-loading normalizations.

Averages Planck component-separated maps over the region allowed by a Galactic mask and
prints the constants held in ``augr.config.GALACTIC_LOADING``, which
``augr.loading.make_galactic_extra_loading`` uses. The inputs are total-intensity
brightness, distinct from the polarized C_ell foreground amplitudes:

- Dust: Planck GNILC dust model tau_353 (at 353 GHz, dimensionless), T_d [K] and beta_d,
  nside 2048, RING.
- Synchrotron: Planck 2015 Commander amplitude I_ML [uK_RJ] at 408 MHz, nside 256, NESTED;
  extrapolated to the band with ``--sync-beta``.
- Region: Planck HFI Galactic-plane mask, column ``--gal-col`` (default 3 = GAL070,
  f_sky 0.70), nside 2048, NESTED.

The maps do not ship with augr. Download them from the Planck Legacy Archive under the
default file names listed below and run from that directory, or pass their paths.

Usage:
    pixi run python scripts/calibrate_galactic_loading.py
    pixi run python scripts/calibrate_galactic_loading.py \\
        --tau maps/COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits \\
        --tdust maps/COM_CompMap_Dust-GNILC-Model-Temperature_2048_R2.01.fits \\
        --beta maps/COM_CompMap_Dust-GNILC-Model-Spectral-Index_2048_R2.01.fits \\
        --sync maps/COM_CompMap_Synchrotron-commander_0256_R2.00.fits \\
        --mask maps/HFI_Mask_GalPlane-apo0_2048_R2.00.fits
"""

from __future__ import annotations

import argparse

import healpy as hp
import numpy as np
from astropy.io import fits

# Default file names. Download URL:
#   https://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID=<filename>
DEF_TAU = "COM_CompMap_Dust-GNILC-Model-Opacity_2048_R2.01.fits"
DEF_SYNC = "COM_CompMap_Synchrotron-commander_0256_R2.00.fits"
DEF_MASK = "HFI_Mask_GalPlane-apo0_2048_R2.00.fits"
DEF_TDUST = "COM_CompMap_Dust-GNILC-Model-Temperature_2048_R2.01.fits"
DEF_BETA = "COM_CompMap_Dust-GNILC-Model-Spectral-Index_2048_R2.01.fits"

BAD = -1.6375e30  # Planck BAD_DATA sentinel


def _read_field(path: str, candidates: tuple[str, ...], nest_out: bool):
    """Read the first column named in ``candidates`` (else column 0), as NESTED if ``nest_out``.

    Prints the column used.
    """
    names = [c.name.upper() for c in fits.open(path)[1].columns]
    field = 0
    resolved = names[0]
    for cand in candidates:
        if cand.upper() in names:
            field = names.index(cand.upper())
            resolved = cand.upper()
            break
    m = hp.read_map(path, field=field, nest=nest_out)
    print(f"  {path.split('/')[-1]}: field '{resolved}' (cols={names})")
    return np.asarray(m)


def _region_mean(vals: np.ndarray, mask: np.ndarray) -> float:
    """Mean over pixels with mask > 0, dropping BAD_DATA and non-finite values."""
    keep = (mask > 0) & np.isfinite(vals) & (vals > BAD * 0.5)
    return float(np.mean(vals[keep]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tau", default=DEF_TAU)
    p.add_argument("--tdust", default=DEF_TDUST)
    p.add_argument("--beta", default=DEF_BETA)
    p.add_argument("--sync", default=DEF_SYNC)
    p.add_argument("--mask", default=DEF_MASK)
    p.add_argument(
        "--gal-col", type=int, default=3, help="Mask column index; 3 = GAL070 (f_sky 0.70)."
    )
    p.add_argument("--sync-beta", type=float, default=-3.1)
    args = p.parse_args()

    print("Reading maps (field resolution shown for provenance):")
    # GNILC dust products, RING.
    tau = _read_field(args.tau, ("TAU353",), nest_out=False)
    tdust = _read_field(args.tdust, ("TEMP", "TEMPERATURE"), nest_out=False)
    beta = _read_field(args.beta, ("BETA", "SPECTRAL-INDEX"), nest_out=False)
    nside_dust = hp.npix2nside(tau.size)

    # GAL mask (NESTED) -> RING to match the dust maps.
    mask_nest = hp.read_map(args.mask, field=args.gal_col, nest=True)
    mask_ring = hp.reorder(mask_nest, n2r=True)
    if hp.npix2nside(mask_ring.size) != nside_dust:
        mask_ring = hp.ud_grade(mask_ring, nside_dust, order_in="RING", order_out="RING")
    mask_ring = (mask_ring > 0.5).astype(float)
    fsky = float(np.mean(mask_ring))

    # Commander synchrotron I_ML [µK_RJ], read as RING; mask degraded to its nside.
    sync_uK = _read_field(args.sync, ("I_ML", "I_MEAN"), nest_out=False)
    nside_sync = hp.npix2nside(sync_uK.size)
    mask_sync = hp.ud_grade(mask_ring, nside_sync, order_in="RING", order_out="RING")
    mask_sync = (mask_sync > 0.5).astype(float)

    tau_353 = _region_mean(tau, mask_ring)
    dust_beta = _region_mean(beta, mask_ring)
    dust_T = _region_mean(tdust, mask_ring)
    sync_T_ref_K = _region_mean(sync_uK, mask_sync) * 1e-6  # µK -> K

    # Cross-checks.
    print(f"\nRegion: GAL{args.gal_col}-col, f_sky = {fsky:.4f}")
    print(
        f"  tau_353  full-sky mean/median = "
        f"{np.mean(tau[np.isfinite(tau)]):.3e} / "
        f"{np.median(tau[np.isfinite(tau)]):.3e}"
    )
    print(f"  tau_353  GAL070 mean          = {tau_353:.3e}")
    print("  (Planck Int. XLVIII 2016 high-lat diffuse τ_353 ~ 1e-6..1e-5)")

    print("\n# --- paste into augr/config.py: GALACTIC_LOADING ---")
    print(f'    "tau_353":         {tau_353:.4e},  # GNILC Opacity, GAL070 mean')
    print(f'    "beta_d":          {dust_beta:.4f},  # GNILC Spectral-Index, GAL070 mean')
    print(f'    "T_d":             {dust_T:.3f},  # GNILC Temperature [K], GAL070 mean')
    print(f'    "T_sync_ref_K":    {sync_T_ref_K:.3f},  # Commander I_ML [K_RJ], GAL070 mean')
    print(f'    "beta_s":          {args.sync_beta},  # RJ index (FIDUCIAL_BK15 beta_sync)')
    print('    "sync_nu_ref_ghz": 0.408,  # Commander NU_REF = 408 MHz')


if __name__ == "__main__":
    main()
