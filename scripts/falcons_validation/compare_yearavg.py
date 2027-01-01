#!/usr/bin/env python
"""Compare the year-averaged closed form of h_k(theta_ecl) with Falcons.jl.

The anti-sun moves along the ecliptic, the spin axis precesses around it at opening
alpha_F, and the boresight is at beta_F from the spin axis (Falcons.jl naming). Averaged
over a year the map is symmetric about the ecliptic pole, and :func:`yearavg_h_k` gives h_k
at colatitude theta_ecl as an integral over the spin-axis colatitude theta_S. This is an
independent scipy implementation of the formula in augr.crosslinks; see
derivation_and_lit_search.md.

Averages the Falcons.jl maps in 90 colatitude bins and tests max |h_Falcons - h_closed| < 0.02
for k = 1, 2, 4 at the LiteBIRD scan; exits with status 1 if it fails. Reads
h{k}_litebird_nside128.fits and hitmap_litebird_nside128.fits from validate_hk.jl and writes
compare_yearavg_1D.png, all in data/falcons_validation/. No options.

Usage:
    pixi run python scripts/falcons_validation/compare_yearavg.py
"""
from __future__ import annotations

import warnings
from pathlib import Path

import healpy as hp
import matplotlib
import numpy as np
from astropy.io import fits
from scipy.integrate import quad

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt

NSIDE = 128
ALPHA_F = np.radians(45.0)  # precession opening
BETA_F  = np.radians(50.0)  # spin opening
DATADIR = Path(__file__).parent.parent.parent / "data" / "falcons_validation"


def yearavg_h_k(theta_ecl: float, k: int) -> complex:
    """Year-averaged h_k at colatitude theta_ecl [rad], by adaptive quadrature over theta_S.

        h_k      = i^k <cos(k A)>_w
        cos A    = (cos theta_S - cos theta_ecl cos beta_F) / (sin theta_ecl sin beta_F)
        w        = sin theta_S / sqrt(D_alpha D_beta)
        D_alpha  = sin^2(alpha_F) - cos^2(theta_S)                    [precession density]
        D_beta   = (sin theta_S sin beta_F)^2
                   - (cos theta_ecl - cos theta_S cos beta_F)^2       [spin-circle density]

    A is the angle at the boresight of the triangle (ecliptic pole, spin axis, boresight).
    The support is where both D are positive and the triangle closes; NaN if it is empty.
    Both D vanish linearly at its ends, which leaves integrable 1/sqrt singularities that
    scipy.quad handles and a uniform trapezoid rule does not (errors up to ~10%).
    """
    # Support in theta_S: precession band intersected with the triangle inequality.
    theta_S_lo_prec = 0.5 * np.pi - ALPHA_F
    theta_S_hi_prec = 0.5 * np.pi + ALPHA_F
    theta_S_lo_tri = max(0.0, abs(theta_ecl - BETA_F))
    theta_S_hi_tri = min(np.pi, theta_ecl + BETA_F)
    lo = max(theta_S_lo_prec, theta_S_lo_tri)
    hi = min(theta_S_hi_prec, theta_S_hi_tri)
    if hi <= lo + 1e-9:
        return np.nan + 0j

    cos_te = np.cos(theta_ecl)
    sin_te = np.sin(theta_ecl)
    cos_b = np.cos(BETA_F)
    sin_b = np.sin(BETA_F)
    sin_a = np.sin(ALPHA_F)

    def w(ts):
        cos_ts = np.cos(ts)
        sin_ts = np.sin(ts)
        Da = sin_a * sin_a - cos_ts * cos_ts
        Db = (sin_ts * sin_b) ** 2 - (cos_te - cos_ts * cos_b) ** 2
        if Da <= 0 or Db <= 0:
            return 0.0
        return sin_ts / np.sqrt(Da * Db)

    def integrand(ts):
        cos_ts = np.cos(ts)
        Da = sin_a * sin_a - cos_ts * cos_ts
        Db = (np.sin(ts) * sin_b) ** 2 - (cos_te - cos_ts * cos_b) ** 2
        if Da <= 0 or Db <= 0:
            return 0.0
        C = (cos_ts - cos_te * cos_b) / (sin_te * sin_b)
        C = max(-1.0, min(1.0, C))
        return np.sin(ts) / np.sqrt(Da * Db) * np.cos(k * np.arccos(C))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # IntegrationWarning at the end-point singularities
        norm, _ = quad(w, lo, hi, limit=400)
        num, _ = quad(integrand, lo, hi, limit=400)
    if norm == 0:
        return np.nan + 0j
    avg = num / norm
    # i^k matches the Falcons.jl sign of psi, the conjugate of an east-of-north angle.
    return ((1j) ** k) * avg


def main():
    hits = fits.getdata(str(DATADIR / f"hitmap_litebird_nside{NSIDE}.fits"))
    theta_ecl_pix, _ = hp.pix2ang(NSIDE, np.arange(len(hits)))

    edges = np.linspace(0, np.pi, 91)
    mids = 0.5 * (edges[:-1] + edges[1:])

    print(f"Evaluating year-averaged integral at {len(mids)} colatitudes...")
    pred = {k: np.array([yearavg_h_k(t, k) for t in mids]) for k in (1, 2, 4)}

    # Falcons.jl maps averaged in colatitude bins
    falcons_re = {}
    falcons_im = {}
    for k in (1, 2, 4):
        with fits.open(DATADIR / f"h{k}_litebird_nside{NSIDE}.fits") as h:
            hk = h[0].data + 1j * h[1].data
        falcons_re[k] = np.array([
            np.mean(hk.real[(theta_ecl_pix >= lo) & (theta_ecl_pix < hi)])
            for lo, hi in itertools.pairwise(edges)
        ])
        falcons_im[k] = np.array([
            np.mean(hk.imag[(theta_ecl_pix >= lo) & (theta_ecl_pix < hi)])
            for lo, hi in itertools.pairwise(edges)
        ])

    print(f"\n{'k':>3} {'N(finite)':>10} {'max|Δh|':>10} {'RMS|Δh|':>10}")
    pass_threshold = 0.02
    pass_overall = True
    for k in (1, 2, 4):
        valid = np.isfinite(pred[k])
        falcons_complex = falcons_re[k] + 1j * falcons_im[k]
        diff = np.abs(falcons_complex[valid] - pred[k][valid])
        rms = np.sqrt(np.mean(diff ** 2))
        mxe = np.max(diff)
        flag = "PASS" if mxe < pass_threshold else "FAIL"
        pass_overall &= (mxe < pass_threshold)
        print(f"{k:>3} {valid.sum():>10} {mxe:>10.4f} {rms:>10.4f}  [{flag}]")
    print(f"\nOverall: {'PASS' if pass_overall else 'FAIL'} (threshold {pass_threshold} on |Δh|)")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for col, k in enumerate((1, 2, 4)):
        ax_re = axes[0, col]
        ax_re.plot(np.degrees(mids), falcons_re[k], "o-", ms=3, color="C0",
                   label="Falcons Re(h_k)")
        ax_re.plot(np.degrees(mids), pred[k].real, "k--", lw=1.4,
                   label="closed-form Re")
        ax_re.axhline(0, color="k", lw=0.4)
        ax_re.set_xlabel(r"ecliptic colatitude $\theta_\mathrm{ecl}$ [deg]")
        ax_re.set_ylabel(rf"Re($h_{k}$)")
        ax_re.set_title(f"k={k}: Re part")
        ax_re.legend(fontsize=9)
        ax_re.grid(alpha=0.3)
        ax_re.set_xlim(0, 180)

        ax_im = axes[1, col]
        ax_im.plot(np.degrees(mids), falcons_im[k], "o-", ms=3, color="C3",
                   label="Falcons Im(h_k)")
        ax_im.plot(np.degrees(mids), pred[k].imag, "k--", lw=1.4,
                   label="closed-form Im")
        ax_im.axhline(0, color="k", lw=0.4)
        ax_im.set_xlabel(r"ecliptic colatitude $\theta_\mathrm{ecl}$ [deg]")
        ax_im.set_ylabel(rf"Im($h_{k}$)")
        ax_im.set_title(f"k={k}: Im part")
        ax_im.legend(fontsize=9)
        ax_im.grid(alpha=0.3)
        ax_im.set_xlim(0, 180)
    fig.suptitle(
        f"Year-averaged 1D closed form vs Falcons (LiteBIRD: $\\alpha_F$={np.degrees(ALPHA_F):.0f}°, $\\beta_F$={np.degrees(BETA_F):.0f}°, 1 yr)",
        fontsize=11,
    )
    outpath = DATADIR / "compare_yearavg_1D.png"
    fig.savefig(outpath, dpi=110)
    plt.close(fig)
    print(f"\nWrote {outpath}")
    return 0 if pass_overall else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
