"""run_plancklens.py - reference lensing-reconstruction noise N_0 from plancklens.

Computes N_0(L) [C_L^{phi phi}, dimensionless] with plancklens for the TT, TE, EE, EB and TB
estimators, the joint polarization estimator and the joint minimum-variance estimator, on
the noise spectra of an augr instrument, and writes them with their inputs to an NPZ.
compare.py reads it; ``tests/test_delensing.py`` reads the two copies in ``data/``:

  n0_reference_litebird.npz   ``litebird_like``, maps used up to l = 3000
  n0_reference_pico_l1000.npz ``pico_like``, maps used up to l = 1000, spectra stored up to
                              2000. The noise is still low at l = 1000, so this one shows
                              whether augr leaves out the modes above the limit.

Conventions are those of ``augr.delensing`` (Hu & Okamoto 2002): unlensed C_ell in the QE
response, lensed C_ell + noise in the filter, and no TE term in the filter.

augr and plancklens (GitHub only) must import in the same environment; see README.md.

Usage:
    python scripts/n0_validation/run_plancklens.py
    python scripts/n0_validation/run_plancklens.py --instrument pico_like --lmax-ivf 1000 \\
        --lmax-spectra 2000 --n-L 40 --out scripts/n0_validation/n0_reference_pico_l1000.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------
# Inputs from augr
# ---------------------------------------------------------------------


def build_inputs(lmax: int, instrument: str = "litebird_like"):
    """Spectra on ell = 0..lmax: noise of ``augr.config.<instrument>()`` and augr's CMB templates.

    ``nl_*`` are beam-deconvolved noise; CMB spectra and noise are C_ell [uK^2], ``cl_pp`` is
    dimensionless.
    """
    from augr import config
    from augr.delensing import load_lensing_spectra
    from augr.instrument import combined_noise_nl

    inst = getattr(config, instrument)()
    spec = load_lensing_spectra()

    ell_max = min(int(spec.ell_max), lmax)
    ells = np.arange(ell_max + 1, dtype=float)

    nl_tt = np.asarray(combined_noise_nl(inst, ells, "TT"))
    nl_ee = np.asarray(combined_noise_nl(inst, ells, "EE"))
    nl_bb = np.asarray(combined_noise_nl(inst, ells, "BB"))

    return {
        "ells": ells,
        "nl_tt": nl_tt,
        "nl_ee": nl_ee,
        "nl_bb": nl_bb,
        "cl_tt_unl": np.asarray(spec.cl_tt_unl[: ell_max + 1]),
        "cl_ee_unl": np.asarray(spec.cl_ee_unl[: ell_max + 1]),
        "cl_bb_unl": np.asarray(spec.cl_bb_unl[: ell_max + 1]),
        "cl_te_unl": np.asarray(spec.cl_te_unl[: ell_max + 1]),
        "cl_tt_len": np.asarray(spec.cl_tt_len[: ell_max + 1]),
        "cl_ee_len": np.asarray(spec.cl_ee_len[: ell_max + 1]),
        "cl_bb_len": np.asarray(spec.cl_bb_len[: ell_max + 1]),
        "cl_te_len": np.asarray(spec.cl_te_len[: ell_max + 1]),
        "cl_pp": np.asarray(spec.cl_pp[: ell_max + 1]),
    }


# ---------------------------------------------------------------------
# plancklens N_0
# ---------------------------------------------------------------------


def plancklens_n0(inputs: dict, Ls: np.ndarray, lmax_ivf: int, l_min: int = 2) -> dict:
    """N_0 at ``Ls`` from plancklens, in C_L^{phi phi} units, as ``{"n0_tt": ..., ...}``.

    Follows plancklens's ``n0s.py``, with the multi-channel noise spectra in place of scalar
    map depths:

      fal         filter F_xx = 1 / (C_xx^len + N_xx), with F_TE = 0
      dat_delcls  data covariance, C^len + N
      cls_ivfs    spectra of the filtered maps, fal . dat_delcls . fal
      cls_w       unlensed C_ell, for the QE weights and the fiducial response
      N_0         n_gg / r_gg^2, variance over squared response
    """
    try:
        from plancklens import nhl, qresp, utils
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise SystemExit(
            "plancklens not importable. plancklens is GitHub-only:\n"
            "    pip install 'git+https://github.com/carronj/plancklens.git'\n"
            "See scripts/n0_validation/README.md for the full env recipe."
        ) from exc

    n_ells = lmax_ivf + 1

    # Diagonal filter, as in augr.delensing. plancklens's usual joint T-E inversion gives a
    # smaller TT N_0 (by 2-3x near the acoustic peaks) and would not be comparable.
    def _safe_inv(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0, 1.0 / np.where(x > 0, x, 1.0), 0.0)

    fal = {
        "tt": _safe_inv((inputs["cl_tt_len"] + inputs["nl_tt"])[:n_ells]),
        "ee": _safe_inv((inputs["cl_ee_len"] + inputs["nl_ee"])[:n_ells]),
        "bb": _safe_inv((inputs["cl_bb_len"] + inputs["nl_bb"])[:n_ells]),
        "te": np.zeros(n_ells),  # diagonal filter
    }

    dat_delcls = {
        "tt": (inputs["cl_tt_len"] + inputs["nl_tt"])[:n_ells].copy(),
        "ee": (inputs["cl_ee_len"] + inputs["nl_ee"])[:n_ells].copy(),
        "bb": (inputs["cl_bb_len"] + inputs["nl_bb"])[:n_ells].copy(),
        "te": inputs["cl_te_len"][:n_ells].copy(),
    }

    # Zero everything below l_min, as plancklens's get_N0 does. The noise is finite at l = 0, 1
    # while the signal is zero, so the filter is huge there and those modes would dominate the
    # response at low L. augr starts its l1 sum at l_min.
    if l_min > 0:
        for s in fal:
            fal[s][:l_min] = 0.0
        for s in dat_delcls:
            dat_delcls[s][:l_min] = 0.0

    cls_ivfs = utils.cls_dot([fal, dat_delcls, fal], ret_dict=True)

    # Unlensed weights, as in augr. plancklens's own recipe uses lensed spectra, which changes
    # the TT N_0 by 5-10%.
    cls_w = {
        "tt": inputs["cl_tt_unl"][:n_ells].copy(),
        "ee": inputs["cl_ee_unl"][:n_ells].copy(),
        "bb": inputs["cl_bb_unl"][:n_ells].copy(),
        "te": inputs["cl_te_unl"][:n_ells].copy(),
    }
    if l_min > 0:
        for s in cls_w:
            cls_w[s][:l_min] = 0.0

    lmax_qlm = int(Ls.max())
    Ls_idx = Ls.astype(int)

    # The symmetrized keys 'p_te', 'p_eb', 'p_tb' (both orderings of the two fields) are the
    # counterparts of augr's compute_n0_te / _eb / _tb. The one-sided 'ptb' has zero gradient
    # variance (n_gg) with this diagonal filter.
    # 'p_p' and 'p' are joint estimators; augr combines its estimators with the diagonal
    # 1 / sum(1/N_0), Hu & Okamoto 2002 Eq. 22.
    keys = {
        "tt": "ptt",
        "ee": "pee",
        "eb": "p_eb",
        "te": "p_te",
        "tb": "p_tb",
        "pp": "p_p",  # joint polarization
        "mv": "p",  # joint minimum variance
    }

    def _safe_div_squared(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
        """num / denom**2, zero where denom is zero."""
        denom2 = denom**2
        return np.where(denom2 > 0, num / np.where(denom2 > 0, denom2, 1.0), 0.0)

    out: dict[str, np.ndarray] = {}
    for short, qe_key in keys.items():
        # Variance; get_nhl returns (GG, CC, GC, CG).
        n_gg, _n_cc = nhl.get_nhl(
            qe_key,
            qe_key,
            cls_w,
            cls_ivfs,
            lmax_ivf,
            lmax_ivf,
            lmax_out=lmax_qlm,
        )[:2]
        # Response at the fiducial spectra.
        r_gg, _r_cc = qresp.get_response(
            qe_key,
            lmax_ivf,
            "p",
            cls_w,
            cls_w,
            fal,
            lmax_qlm=lmax_qlm,
        )[:2]
        n0_phi = _safe_div_squared(np.asarray(n_gg), np.asarray(r_gg))
        out[f"n0_{short}"] = n0_phi[Ls_idx]

    return out


# ---------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).parent / "n0_reference_litebird.npz"),
        help="Output NPZ path (default: n0_reference_litebird.npz next to this script).",
    )
    parser.add_argument(
        "--lmax-ivf",
        type=int,
        default=3000,
        help="Maximum ell in the QE filter sum; matches augr.delensing default (3000).",
    )
    parser.add_argument(
        "--instrument",
        choices=["litebird_like", "pico_like"],
        default="litebird_like",
        help="Instrument in augr.config whose noise is used.",
    )
    parser.add_argument(
        "--lmax-spectra",
        type=int,
        default=None,
        help="Maximum ell of the stored spectra (default: lmax-ivf). plancklens uses them "
        "only up to lmax-ivf.",
    )
    parser.add_argument(
        "--n-L",
        type=int,
        default=120,
        help="Number of L sample points (log-uniform between 2 and lmax_ivf).",
    )
    parser.add_argument(
        "--l-min",
        type=int,
        default=2,
        help="Lower limit on the QE l1 sum. Below this, fal/cls are zeroed "
        "(matches plancklens/n0s.py:137 and augr.compute_n0_*'s "
        "l_min). Default 2.",
    )
    args = parser.parse_args()

    print(f"Building inputs from augr.config.{args.instrument}() ...", flush=True)
    inputs = build_inputs(max(args.lmax_ivf, args.lmax_spectra or 0), args.instrument)

    Ls = np.unique(
        np.concatenate(
            [
                np.arange(2, 21),  # dense at low L
                np.geomspace(20, args.lmax_ivf, args.n_L).astype(int),
            ]
        ).clip(2, args.lmax_ivf)
    ).astype(int)

    print(
        f"Computing plancklens N_0 at {Ls.size} L values "
        f"(lmax_ivf={args.lmax_ivf}, l_min={args.l_min}) ...",
        flush=True,
    )
    n0_dict = plancklens_n0(inputs, Ls, args.lmax_ivf, l_min=args.l_min)

    payload = {
        "Ls": Ls,
        **inputs,
        **n0_dict,
        "_metadata": np.array(
            [
                f"plancklens version: {_plancklens_version()}",
                f"augr config: {args.instrument}()",
                f"lmax_ivf: {args.lmax_ivf}",
                f"l_min: {args.l_min}",
                "convention: response uses UNLENSED C_l (cls_w, matches augr), filter uses lensed+noise; output in C_L^pp units; fal[:l_min]=0 applied (matches plancklens/n0s.py:137)",
            ],
            dtype=object,
        ),
    }
    np.savez_compressed(args.out, **payload)
    print(f"Wrote {args.out}", flush=True)


def _plancklens_version() -> str:
    try:
        import importlib.metadata as md

        import plancklens  # noqa: F401

        return md.version("plancklens")
    except Exception:  # pragma: no cover
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
