"""controlled_input_test.py - N_0^TT against a closed form, for a constant spectrum.

Sets C_TT(l) = C0, zero noise, equal lensed and unlensed spectra, and every other spectrum to
zero. The TT response and weight are then, with l2 = L - l1,

    f = C0 (L.l1) + C0 (L.l2) = C0 L^2,    F = f / (2 C0^2),    f F = L^4 / 2

and the sum over l1 with measure l1 dphi / (2 pi)^2 gives, on the flat sky,

    N_0^TT(L) = 4 pi / (L^4 S),    S = sum_{l=lmin}^{lmax} l.

On the full sky L.l_i becomes [L(L+1) + l_i(l_i+1) - l_j(l_j+1)] / 2; the two sum to L(L+1),
and Wigner-3j orthogonality gives

    N_0^TT(L) ~ 8 pi / [L^2 (L+1)^2 S'],    S' = (lmax+1)^2 - lmin^2

up to corrections of order L / lmax. The flat / full ratio is then (L+1)^2 / L^2 for large
lmax, which is geometry. This tests the response, the factor 2 in the TT filter, the
integration measure and the phi quadrature. EE, EB and TB have no such closed form, because
their spin-2 factor depends on phi.

Exits with status 1 if the flat-sky result departs from the closed form by more than
``--rtol``. ``--fullsky`` and ``--plancklens`` print those comparisons too; plancklens needs
the environment described in README.md.

Usage:
    pixi run python scripts/n0_validation/controlled_input_test.py
    pixi run python scripts/n0_validation/controlled_input_test.py --fullsky --l-max 1000
    python scripts/n0_validation/controlled_input_test.py --fullsky --plancklens
"""

from __future__ import annotations

import argparse
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from augr.delensing import LensingSpectra, compute_n0_tt  # noqa: E402


def make_constant_spectra(C0: float, ell_max: int) -> LensingSpectra:
    """LensingSpectra with C_TT = C0 on l = 0..ell_max and zero elsewhere.

    ``ell_max`` must cover every l2 = |L - l1|: spectra are read as zero beyond it.
    """
    ells = jnp.arange(ell_max + 1, dtype=float)
    cl_const = jnp.full(ell_max + 1, float(C0))
    zero = jnp.zeros(ell_max + 1)
    return LensingSpectra(
        ells=ells,
        cl_tt_unl=cl_const,
        cl_ee_unl=zero,
        cl_bb_unl=zero,
        cl_te_unl=zero,
        cl_tt_len=cl_const,
        cl_ee_len=zero,
        cl_bb_len=zero,
        cl_te_len=zero,
        cl_pp=zero,
    )


def analytic_n0_tt_flatsky(L: np.ndarray, l_min: int, l_max: int) -> np.ndarray:
    """Flat-sky closed form, N_0(L) = 4 pi / (L^4 S), S = sum_{l=l_min}^{l_max} l."""
    S = 0.5 * (l_max * (l_max + 1) - l_min * (l_min - 1))
    L = np.asarray(L, dtype=float)
    return 4.0 * np.pi / (L**4 * S)


def analytic_n0_tt_fullsky(L: np.ndarray, l_min: int, l_max: int) -> np.ndarray:
    """Full-sky closed form, N_0(L) ~ 8 pi / [L^2 (L+1)^2 S'], S' = (l_max+1)^2 - l_min^2.

    Accurate to O(L / l_max): the Wigner-3j orthogonality it uses needs an unbounded l2 sum.
    """
    Sp = (l_max + 1) ** 2 - l_min ** 2
    L = np.asarray(L, dtype=float)
    return 8.0 * np.pi / (L ** 2 * (L + 1) ** 2 * Sp)


def plancklens_n0_tt_constant(C0: float, l_min: int, l_max: int,
                              Ls: np.ndarray) -> np.ndarray:
    """plancklens N_0^TT for the constant spectrum, in the conventions of run_plancklens.py.

    The spectrum and filter are nonzero on ``[l_min, l_max]`` only, so that the sums cover the
    same range as in augr.
    """
    from plancklens import nhl, qresp

    lmax_ivf = int(l_max)
    n = lmax_ivf + 1

    cl_const = np.zeros(n)
    cl_const[l_min:l_max + 1] = C0
    fal_const = np.zeros(n)
    fal_const[l_min:l_max + 1] = 1.0 / C0

    fal = {"tt": fal_const,
           "ee": np.zeros(n),
           "bb": np.zeros(n),
           "te": np.zeros(n)}
    # cls_ivfs = fal . dat . fal = 1/C0 on [l_min, l_max].
    cls_ivfs = {"tt": fal_const.copy(),
                "ee": np.zeros(n),
                "bb": np.zeros(n),
                "te": np.zeros(n)}
    cls_w = {"tt": cl_const.copy(),
             "ee": np.zeros(n),
             "bb": np.zeros(n),
             "te": np.zeros(n)}

    lmax_qlm = int(np.max(Ls))
    n_gg, _ = nhl.get_nhl(
        "ptt", "ptt", cls_w, cls_ivfs,
        lmax_ivf, lmax_ivf, lmax_out=lmax_qlm,
    )[:2]
    r_gg, _ = qresp.get_response(
        "ptt", lmax_ivf, "p", cls_w, cls_w, fal,
        lmax_qlm=lmax_qlm,
    )[:2]
    n_gg = np.asarray(n_gg)
    r_gg = np.asarray(r_gg)
    n0 = np.where(r_gg ** 2 > 0, n_gg / np.where(r_gg ** 2 > 0, r_gg ** 2, 1.0), 0.0)
    Ls_idx = np.asarray(Ls).astype(int)
    return n0[Ls_idx]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--C0", type=float, default=1.0,
                        help="Constant TT power level. Cancels in the ratio; "
                             "vary only as a sanity check.")
    parser.add_argument("--l-min", type=int, default=2,
                        help="Lower limit of the QE l1 sum (passed to compute_n0_tt).")
    parser.add_argument("--l-max", type=int, default=2000,
                        help="Upper limit of the QE l1 sum.")
    parser.add_argument("--n-phi", type=int, default=128,
                        help="GL nodes for the phi integral.")
    parser.add_argument("--rtol", type=float, default=1e-4,
                        help="Pass tolerance on the augr flat / analytic ratio.")
    parser.add_argument("--Ls", type=int, nargs="+",
                        default=[2, 5, 10, 30, 100, 300, 600],
                        help="L values at which to evaluate N_0^TT.")
    parser.add_argument("--fullsky", action="store_true",
                        help="Also run augr's full-sky compute_n0_tt path "
                             "and compare against the full-sky closed form.")
    parser.add_argument("--plancklens", action="store_true",
                        help="Also call plancklens (nhl + qresp) with the "
                             "same controlled input. Requires plancklens "
                             "(not in the augr pixi env; use the n0val "
                             "conda env).")
    args = parser.parse_args()

    # |l2| = |L - l1| reaches l_max + L; keep the spectrum constant up to there.
    pad_max = args.l_max + max(args.Ls) + 8
    spec = make_constant_spectra(args.C0, pad_max)

    Ls = jnp.array(args.Ls, dtype=float)
    nl_tt = jnp.zeros_like(spec.cl_tt_unl)

    n0_flat = np.asarray(compute_n0_tt(
        Ls, spec, nl_tt,
        l_min=args.l_min, l_max=args.l_max, n_phi=args.n_phi,
    ))
    Ls_np = np.asarray(args.Ls)
    n0_flat_ana = analytic_n0_tt_flatsky(Ls_np, args.l_min, args.l_max)
    n0_full_ana = analytic_n0_tt_fullsky(Ls_np, args.l_min, args.l_max)

    print(f"Controlled-input TT test: C_TT = {args.C0}, nl = 0, "
          f"l_min = {args.l_min}, l_max = {args.l_max}, n_phi = {args.n_phi}")
    Sflat = 0.5 * (args.l_max * (args.l_max + 1) - args.l_min * (args.l_min - 1))
    Sfull = (args.l_max + 1) ** 2 - args.l_min ** 2
    print(f"S_flat = {Sflat:.6e},  S_full = {Sfull:.6e}")
    print()

    rows = [n0_flat, n0_flat_ana, n0_flat / n0_flat_ana]
    headers = ["augr flat", "flat ana", "flat ratio"]

    n0_full = None
    if args.fullsky:
        n0_full = np.asarray(compute_n0_tt(
            Ls, spec, nl_tt,
            l_min=args.l_min, l_max=args.l_max, fullsky=True,
        ))
        rows += [n0_full, n0_full_ana, n0_full / n0_full_ana]
        headers += ["augr full", "full ana", "full ratio"]

    n0_pl = None
    if args.plancklens:
        n0_pl = plancklens_n0_tt_constant(args.C0, args.l_min, args.l_max, Ls_np)
        rows += [n0_pl, n0_pl / n0_full_ana, n0_pl / n0_flat_ana]
        headers += ["plancklens", "pl/full ana", "pl/flat ana"]

    width = 14
    head_line = f"{'L':>5}  " + "  ".join(f"{h:>{width}}" for h in headers)
    print(head_line)
    for i, L_ in enumerate(Ls_np):
        cells = [f"{r[i]:{width}.6e}" if isinstance(r[i], (float, np.floating))
                 else f"{r[i]:{width}}"
                 for r in rows]
        print(f"{int(L_):>5d}  " + "  ".join(cells))

    print()
    max_flat_err = float(np.max(np.abs(n0_flat / n0_flat_ana - 1.0)))
    print(f"flat:       max |ratio - 1| = {max_flat_err:.3e}  "
          f"(tolerance: {args.rtol:.0e})")
    if n0_full is not None:
        max_full_err = float(np.max(np.abs(n0_full / n0_full_ana - 1.0)))
        print(f"full-sky:   max |ratio - 1| = {max_full_err:.3e}  "
              "(boundary effects ~ L/l_max expected)")
    if n0_pl is not None:
        rel_full = n0_pl / n0_full_ana - 1.0
        max_pl_full = float(np.max(np.abs(rel_full)))
        print(f"plancklens: max |pl/full_ana - 1| = {max_pl_full:.3e}")
        if max_pl_full > 0.05:
            print()
            print("INTERESTING: plancklens disagrees with the constant-C closed form")
            print("by more than 5%. Either (a) the closed-form approximation breaks")
            print("(check L/l_max), or (b) plancklens uses a different convention")
            print("under our calling pattern. Inspect L = ", Ls_np.tolist())

    if max_flat_err > args.rtol:
        print("FAIL: augr flat-sky TT does NOT match the closed form.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
