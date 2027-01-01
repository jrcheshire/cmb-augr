#!/usr/bin/env python3
"""Generate the CMB template spectra in augr/data/ with CAMB.

  camb_lens_nobb.dat      lensed ΛCDM BB, no tensors (ℓ≤500)
  camb_r1_nobb.dat        unlensed tensor BB for r=1, nt=0 (ℓ≤500)
  camb_unlensed_cls.dat   unlensed scalar TT, EE, BB, TE (ℓ≤5000)
  camb_lensed_cls.dat     lensed scalar TT, EE, BB, TE (ℓ≤5000)
  camb_clpp.dat           lensing potential C_L^{φφ} (L≤5000)

Columns: ell, then C_ell [μK²]; C_L^{φφ} is dimensionless. All spectra are C_ell, not D_ell.
Cosmology: Planck 2018 best fit (TT,TE,EE+lowE+lensing): H0=67.4, ombh2=0.0224,
omch2=0.120, tau=0.054, As=2.1e-9, ns=0.965. Overwrites the packaged files. Needs the
``camb`` extra.

Usage:
    pixi run python scripts/generate_camb_templates.py
"""

import os

import camb
import numpy as np

OUTDIR = os.path.join(os.path.dirname(__file__), os.pardir, "augr", "data")
ELL_MAX = 500
ELL_MAX_DELENSING = 5000


def generate_templates(outdir: str = OUTDIR, ell_max: int = ELL_MAX) -> None:
    """Write the lensed ΛCDM BB and r=1 tensor BB templates."""
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)

    # -------------------------------------------------------------------
    # Lensed ΛCDM BB (no tensors)
    # -------------------------------------------------------------------
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.4, ombh2=0.0224, omch2=0.120, tau=0.054)
    pars.InitPower.set_params(As=2.1e-9, ns=0.965, r=0)
    pars.WantTensors = False
    # Lensed BB at l <= 500 is sourced by E and phi modes far above 500, so a small
    # set_for_lmax biases it low by 8-10% at l <= 300.
    pars.set_for_lmax(ELL_MAX_DELENSING, lens_potential_accuracy=2)
    pars.Want_CMB_lensing = True

    results = camb.get_results(pars)
    # raw_cl=True returns C_ell, shape (lmax+1, 4): TT, EE, BB, TE
    powers = results.get_lensed_scalar_cls(lmax=ell_max, CMB_unit='muK', raw_cl=True)
    ells = np.arange(powers.shape[0])
    cl_lens_bb = powers[:, 2]

    outfile = os.path.join(outdir, "camb_lens_nobb.dat")
    np.savetxt(outfile,
               np.column_stack([ells, cl_lens_bb]),
               header="ell  C_ell_BB [muK^2]  lensed LCDM, no tensors (r=0), Planck2018 cosmology",
               fmt=["%.0f", "%.6e"])
    print(f"Wrote {outfile}")
    print(f"  lensing BB peak: {cl_lens_bb[50:150].max():.3e} muK^2 at ell~{ells[50 + cl_lens_bb[50:150].argmax()]}")

    # -------------------------------------------------------------------
    # Tensor BB for r=1 (unlensed)
    # -------------------------------------------------------------------
    pars2 = camb.CAMBparams()
    pars2.set_cosmology(H0=67.4, ombh2=0.0224, omch2=0.120, tau=0.054)
    pars2.InitPower.set_params(As=2.1e-9, ns=0.965, r=1.0, nt=0)
    pars2.WantTensors = True
    pars2.set_for_lmax(ell_max, lens_potential_accuracy=0)

    results2 = camb.get_results(pars2)
    # shape (lmax+1, 4): TT, EE, BB, TE
    powers2 = results2.get_tensor_cls(lmax=ell_max, CMB_unit='muK', raw_cl=True)
    ells2 = np.arange(powers2.shape[0])
    cl_tensor_bb = powers2[:, 2]

    outfile2 = os.path.join(outdir, "camb_r1_nobb.dat")
    np.savetxt(outfile2,
               np.column_stack([ells2, cl_tensor_bb]),
               header="ell  C_ell_BB [muK^2]  tensor r=1 unlensed, Planck2018 cosmology",
               fmt=["%.0f", "%.6e"])
    print(f"Wrote {outfile2}")
    print(f"  reionization bump: {cl_tensor_bb[2:15].max():.3e} muK^2 at ell~{ells2[2 + cl_tensor_bb[2:15].argmax()]}")
    print(f"  recombination peak: {cl_tensor_bb[60:120].max():.3e} muK^2 at ell~{ells2[60 + cl_tensor_bb[60:120].argmax()]}")


def generate_delensing_templates(outdir: str = OUTDIR,
                                  ell_max: int = ELL_MAX_DELENSING) -> None:
    """Write the unlensed, lensed and φφ spectra used by QE delensing."""
    outdir = os.path.abspath(outdir)
    os.makedirs(outdir, exist_ok=True)

    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.4, ombh2=0.0224, omch2=0.120, tau=0.054)
    pars.InitPower.set_params(As=2.1e-9, ns=0.965, r=0)
    pars.WantTensors = False
    pars.set_for_lmax(ell_max, lens_potential_accuracy=2)
    pars.Want_CMB_lensing = True

    results = camb.get_results(pars)

    # -------------------------------------------------------------------
    # Unlensed scalar C_ell: TT, EE, BB, TE
    # -------------------------------------------------------------------
    # shape (lmax+1, 4): TT, EE, BB, TE
    unlensed = results.get_unlensed_scalar_cls(
        lmax=ell_max, CMB_unit='muK', raw_cl=True
    )
    ells = np.arange(unlensed.shape[0])

    outfile = os.path.join(outdir, "camb_unlensed_cls.dat")
    np.savetxt(outfile,
               np.column_stack([ells, unlensed]),
               header="ell  C_TT  C_EE  C_BB  C_TE [muK^2]  unlensed scalars, Planck2018",
               fmt=["%.0f"] + ["%.6e"] * 4)
    print(f"Wrote {outfile}  (ell_max={ell_max})")

    # -------------------------------------------------------------------
    # Lensed scalar C_ell: TT, EE, BB, TE
    # -------------------------------------------------------------------
    lensed = results.get_lensed_scalar_cls(
        lmax=ell_max, CMB_unit='muK', raw_cl=True
    )

    outfile = os.path.join(outdir, "camb_lensed_cls.dat")
    np.savetxt(outfile,
               np.column_stack([ells, lensed]),
               header="ell  C_TT  C_EE  C_BB  C_TE [muK^2]  lensed scalars, Planck2018",
               fmt=["%.0f"] + ["%.6e"] * 4)
    print(f"Wrote {outfile}  (ell_max={ell_max})")
    print(f"  lensing BB peak: {lensed[50:150, 2].max():.3e} muK^2")

    # -------------------------------------------------------------------
    # Lensing potential C_L^{φφ}  (dimensionless)
    # -------------------------------------------------------------------
    # shape (lmax+1, 3): φφ, φT, φE; raw_cl=True returns C_L
    cl_phi = results.get_lens_potential_cls(lmax=ell_max, raw_cl=True)
    cl_phiphi = cl_phi[:, 0]

    outfile = os.path.join(outdir, "camb_clpp.dat")
    np.savetxt(outfile,
               np.column_stack([ells, cl_phiphi]),
               header="L  C_L^{phiphi} [dimensionless]  Planck2018 cosmology",
               fmt=["%.0f", "%.6e"])
    print(f"Wrote {outfile}  (L_max={ell_max})")
    print(f"  C_L^phiphi at L=100: {cl_phiphi[100]:.3e}")


if __name__ == "__main__":
    generate_templates()
    generate_delensing_templates()
