"""A tour of the analytic forecast: presets, delensing, multipoles, sky patches, gradients.

    pixi run python examples/quickstart.py                # about a minute, prints only
    pixi run python examples/quickstart.py --plot qs.png  # also saves a figure

Needs only the base install.
"""

from __future__ import annotations

import argparse

import jax
import jax.numpy as jnp
import numpy as np

from augr.config import (
    DEFAULT_FIXED,
    DEFAULT_PRIORS,
    FIDUCIAL_BK15,
    cmbs4_like,
    litebird_like,
    pico_like,
    simple_probe,
    so_like,
)
from augr.delensing import iterate_delensing, load_lensing_spectra
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.instrument import combined_noise_nl
from augr.multipatch import MultiPatchFisher
from augr.optimize import make_optimization_context, sigma_r_from_channels
from augr.signal import SignalModel
from augr.sky_patches import default_3patch_model
from augr.spectra import CMBSpectra
from augr.telescope import probe_design, to_instrument

CMB = CMBSpectra()
FG = GaussianForegroundModel()


def sigma_r(inst, a_lens=1.0, **signal_kwargs):
    """Marginalized sigma(r) with BK15 foregrounds and the default priors."""
    signal = SignalModel(inst, FG, CMB, **signal_kwargs)
    return FisherForecast(signal, inst, {**FIDUCIAL_BK15, "A_lens": a_lens},
                          priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED).sigma("r")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--plot", default=None, help="Save a figure of noise and sigma(r) here.")
    args = p.parse_args()

    # Presets. Ground-based instruments cannot use the lowest multipoles.
    presets = {
        "probe design": (to_instrument(probe_design()), 2),
        "PICO-like": (pico_like(), 2),
        "LiteBIRD-like": (litebird_like(), 2),
        "SO-like": (so_like(), 30),
        "CMB-S4-like": (cmbs4_like(), 30),
    }
    a_lens = (1.0, 0.5, 0.27, 0.1)
    print("sigma(r) against the remaining lensing power A_lens")
    print(f"  {'':15s}" + "".join(f"{a:>10.2f}" for a in a_lens))
    table = {}
    for name, (inst, ell_min) in presets.items():
        table[name] = [sigma_r(inst, a, ell_min=ell_min) for a in a_lens]
        print(f"  {name:15s}" + "".join(f"{s:10.1e}" for s in table[name]))

    probe = presets["probe design"][0]
    print("\nProbe design, A_lens = 0.27, by lowest multipole")
    for ell_min in (2, 10, 30):
        print(f"  ell >= {ell_min:<3d} sigma(r) = {sigma_r(probe, 0.27, ell_min=ell_min):.1e}")

    # The delensing the instrument can achieve with its own data.
    spectra = load_lensing_spectra()
    nl_pol = combined_noise_nl(probe, spectra.ells, "BB")
    nl_tt = combined_noise_nl(probe, spectra.ells, "TT")
    res = iterate_delensing(spectra, nl_tt, nl_pol, nl_pol, l_max_qe=500, L_max=500, n_iter=3)
    signal = SignalModel(probe, FG, CMB, delensed_bb=res.cl_bb_res, delensed_bb_ells=res.ls)
    fiducial = {k: v for k, v in FIDUCIAL_BK15.items() if k != "A_lens"}
    ff = FisherForecast(signal, probe, fiducial, priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)
    print("\nProbe design, delensed with its own maps up to l = 500 (not converged; use 3000)")
    print(f"  A_lens = {res.A_lens_eff:.2f}, sigma(r) = {ff.sigma('r'):.1e}")

    mp = MultiPatchFisher(simple_probe(), FG, CMB, default_3patch_model(), dict(FIDUCIAL_BK15),
                          priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)
    print("\nSmall probe, adding sky patches from clean to dusty")
    for step in mp.sigma_vs_fsky_curve():
        print(f"  f_sky = {step['f_sky']:.2f}  sigma(r) = {step['sigma_r']:.1e}")

    # Which band gains most from more detectors?
    ctx = make_optimization_context(probe, FG, CMB, dict(FIDUCIAL_BK15),
                                    priors=DEFAULT_PRIORS, fixed_params=DEFAULT_FIXED)
    log_grad = jax.grad(lambda x: jnp.log(
        sigma_r_from_channels(ctx.n_det * jnp.exp(x), ctx.net, ctx.beam, ctx.eta, ctx)))
    gains = np.asarray(log_grad(jnp.zeros(ctx.n_det.size)))
    print("\nChange of sigma(r) for 1% more detectors in one band")
    for nu, g in zip(ctx.freqs, gains, strict=True):
        print(f"  {nu:5.0f} GHz  {g:+.3f}%")

    if args.plot:
        import matplotlib.pyplot as plt

        ells = jnp.arange(2, 301, dtype=float)
        to_dl = np.asarray(ells * (ells + 1) / (2 * np.pi))
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
        for name, (inst, _) in presets.items():
            ax0.loglog(ells, to_dl * np.asarray(combined_noise_nl(inst, ells, "BB")), label=name)
            ax1.loglog(a_lens, table[name], "o-", label=name)
        ax0.loglog(ells, to_dl * np.asarray(CMB.cl_lensing(ells)), "k--", label="lensing")
        ax0.loglog(ells, to_dl * 1e-3 * np.asarray(CMB.cl_tensor_r1(ells)), "k:", label="r = 0.001")
        ax0.set(xlabel=r"$\ell$", ylabel=r"$D_\ell^{BB}$ [$\mu$K$^2$]")
        ax1.set(xlabel=r"$A_\mathrm{lens}$", ylabel=r"$\sigma(r)$")
        ax0.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)


if __name__ == "__main__":
    main()
