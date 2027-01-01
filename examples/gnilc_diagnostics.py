"""gnilc_diagnostics.py - data-driven GNILC residual template vs the true foreground residual.

Cleans one multi-band sim with NILC and builds the foreground-residual template two ways: the
oracle (the true foreground maps through the NILC weights) and GNILC
(:func:`augr.gnilc.gnilc_residual_template`, which never sees the true foregrounds). Prints
their ratio per ell band, and sigma(r) (no template, ``A_res`` flat, ``A_res`` Gaussian) and
the foreground bias Delta r with each. ``--m-bias`` is the offset added to the AIC foreground
dimension: 1 follows Carones 2025 (arXiv:2510.20785); 0 under-selects the foreground subspace
and the template loses its shape. Needs the ``compsep`` extra.

Usage:
    pixi run python examples/gnilc_diagnostics.py --fg-model d1s1 --nside 64
    pixi run python examples/gnilc_diagnostics.py --fg-model d10s5 --m-bias 0
"""

from __future__ import annotations

import argparse
import dataclasses

import jax.numpy as jnp
import numpy as np

from augr.cleaning import nilc_cleaner
from augr.gnilc import alm2cl, gnilc_residual_template
from augr.instrument import beam_bl
from augr.nilc_forecast import nilc_forecast
from augr.pipeline import ForecastConfig, clean_sky

# Illustrative wide-band space-mission configuration.
FREQS = (30.0, 44.0, 95.0, 150.0, 280.0, 353.0)
BEAMS = (72.0, 52.0, 28.0, 20.0, 12.0, 10.0)  # arcmin
W_INV = jnp.array([2.0e-4, 1.2e-4, 5.0e-5, 5.0e-5, 1.5e-4, 4.0e-4])  # μK²·sr per band


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--fg-model", default="d1s1", choices=["d1s1", "d10s5", "d10s6"])
    p.add_argument("--nside", type=int, default=64)
    p.add_argument("--lmax", type=int, default=128)
    p.add_argument("--r-in", type=float, default=0.0)
    p.add_argument("--ell-max", type=int, default=100)
    p.add_argument("--m-bias", type=int, default=1, help="GNILC AIC offset (Carones uses 1)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    # NILC clean and its spectra (noise, oracle foreground residual).
    cfg = ForecastConfig(
        freqs_ghz=FREQS,
        beam_fwhm_arcmin=BEAMS,
        w_inv=W_INV,
        cleaner=nilc_cleaner(),
        nside=args.nside,
        lmax=args.lmax,
        fg_model=args.fg_model,
        r_in=args.r_in,
        seed=args.seed,
        f_sky=1.0,
        r_fid=args.r_in,
        ell_min=2,
        ell_max=args.ell_max,
        delta_ell=10,
        ell_per_bin_below=30,
    )
    cleaned = clean_sky(cfg)
    res, spec = cleaned.cleaner_result, cleaned.spectra

    # GNILC residual template on the same ell grid and beam.
    ells_g, cl_g, gres = gnilc_residual_template(
        cleaned.total_qu,
        cleaned.cmb_qu,
        cleaned.noise_qu,
        BEAMS,
        lmax=args.lmax,
        nside=args.nside,
        m_bias=args.m_bias,
        return_result=True,
    )
    spec_gnilc = dataclasses.replace(spec, cl_residual_fg=np.asarray(cl_g))

    fc_kw = dict(
        f_sky=1.0,
        r_fid=args.r_in,
        ell_min=2,
        ell_max=args.ell_max,
        delta_ell=10,
        ell_per_bin_below=30,
    )
    out_oracle = nilc_forecast(spec, **fc_kw)
    out_gnilc = nilc_forecast(spec_gnilc, **fc_kw)

    # Template shape agreement vs the oracle (amplitude is absorbed by A_res).
    ell = np.asarray(ells_g)
    bl2 = np.maximum(np.asarray(beam_bl(ell.astype(float), res.common_fwhm_arcmin)) ** 2, 1e-8)
    oracle = np.asarray(alm2cl(gres.nilc_clean_alm(cleaned.fg_qu), args.lmax)) / bl2
    gnilc = np.asarray(cl_g)

    print("=" * 66)
    print(
        f"  GNILC diagnostics  fg={args.fg_model}  nside={args.nside}  "
        f"lmax={args.lmax}  m_bias={args.m_bias}"
    )
    print("=" * 66)
    print(f"  GNILC m per needlet band:   {tuple(int(x) for x in gres.m_per_band)}")
    print("  template/oracle ratio by ℓ-band [GNILC ÷ oracle]:")
    for lo, hi in [(4, 10), (10, 20), (20, 40), (40, 70), (70, 110)]:
        b = (ell >= lo) & (ell < hi)
        print(f"      ℓ {lo:3d}-{hi:3d}:  {gnilc[b].mean() / oracle[b].mean():6.3f}")
    print("  " + "-" * 62)
    print(f"  {'metric':<26}{'oracle':>16}{'GNILC':>16}")
    for key, label in [
        ("sigma_r_baseline", "σ(r) baseline"),
        ("sigma_r_flat", "σ(r) A_res flat"),
        ("sigma_r_gauss", "σ(r) A_res Gaussian"),
        ("delta_r", "Δr (debias-OFF)"),
    ]:
        print(f"  {label:<26}{out_oracle[key]:>16.3e}{out_gnilc[key]:>16.3e}")
    print("=" * 66)


if __name__ == "__main__":
    main()
