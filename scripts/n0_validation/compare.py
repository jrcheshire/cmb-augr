"""compare.py - compare augr's full-sky N_0 with the plancklens reference.

Reads the NPZ written by run_plancklens.py, runs ``augr.delensing.compute_n0_*`` with
``fullsky=True`` on the spectra stored in it, prints the relative error per L band and
writes figures/n0_ratios.png.

  TT, EE, EB, TB  same estimator in both codes; agree to <1e-3 at L = 10-2000.
  TE              run with ``te_filter='strict_diagonal'`` to match the zero TE filter of the
                  reference. Agrees to <6e-2 at L = 10-1800: the variance of plancklens's
                  symmetric 'p_te' has a cross term that augr's response leaves out. The
                  relative error is larger near the zero crossing of C_TE at l ~ 1850.
  PP, MV          diagnostic only: plancklens combines the estimators jointly, augr with the
                  diagonal Hu & Okamoto 2002 Eq. 22, which is never below the joint result.

Flat-sky N_0 differs from the full-sky reference by (L+1)^2 / L^2 at low L and is checked by
controlled_input_test.py. TE is discussed in derivation.md.

Usage:
    pixi run python scripts/n0_validation/compare.py
    pixi run python scripts/n0_validation/compare.py --ref data/n0_reference_litebird.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Estimators in the reference NPZ.
PERESTIMATOR_KEYS = ("tt", "ee", "eb", "tb", "te")  # compared one to one
DIAGNOSTIC_KEYS = ("pp", "mv")                       # joint vs diagonal combination
REF_ESTIMATORS = PERESTIMATOR_KEYS + DIAGNOSTIC_KEYS

L_BANDS = (
    ("low",  2,    9),
    ("bulk", 10,   2000),
    ("high", 2001, 3000),
)


def load_reference(path: Path) -> dict:
    """The reference NPZ as a dict."""
    npz = np.load(path, allow_pickle=True)
    out = {k: npz[k] for k in npz.files}
    return out


def compute_augr_n0(ref: dict) -> dict:
    """augr full-sky N_0 on the reference spectra, keyed like ``REF_ESTIMATORS``.

    ``pp`` is the diagonal combination of EE and EB, ``mv`` that of all five estimators.
    """
    import jax.numpy as jnp

    from augr.delensing import (
        LensingSpectra,
        compute_n0_eb,
        compute_n0_ee,
        compute_n0_mv,
        compute_n0_tb,
        compute_n0_te,
        compute_n0_tt,
    )

    spectra = LensingSpectra(
        ells=jnp.asarray(ref["ells"]),
        cl_tt_unl=jnp.asarray(ref["cl_tt_unl"]),
        cl_ee_unl=jnp.asarray(ref["cl_ee_unl"]),
        cl_bb_unl=jnp.asarray(ref["cl_bb_unl"]),
        cl_te_unl=jnp.asarray(ref["cl_te_unl"]),
        cl_tt_len=jnp.asarray(ref["cl_tt_len"]),
        cl_ee_len=jnp.asarray(ref["cl_ee_len"]),
        cl_bb_len=jnp.asarray(ref["cl_bb_len"]),
        cl_te_len=jnp.asarray(ref["cl_te_len"]),
        cl_pp=jnp.asarray(ref["cl_pp"]),
    )
    nl_tt = jnp.asarray(ref["nl_tt"])
    nl_ee = jnp.asarray(ref["nl_ee"])
    nl_bb = jnp.asarray(ref["nl_bb"])
    Ls = jnp.asarray(ref["Ls"], dtype=float)

    n0_tt = np.asarray(compute_n0_tt(Ls, spectra, nl_tt, fullsky=True))
    n0_ee = np.asarray(compute_n0_ee(Ls, spectra, nl_ee, fullsky=True))
    n0_eb = np.asarray(compute_n0_eb(Ls, spectra, nl_ee, nl_bb, fullsky=True))
    n0_tb = np.asarray(compute_n0_tb(Ls, spectra, nl_tt, nl_bb, fullsky=True))
    # Matches the reference filter; the default 'ho02_exact' includes C_TE.
    n0_te = np.asarray(compute_n0_te(Ls, spectra, nl_tt, nl_ee,
                                     fullsky=True,
                                     te_filter='strict_diagonal'))
    n0_mv = np.asarray(compute_n0_mv(Ls, spectra, nl_tt, nl_ee, nl_bb,
                                     fullsky=True))

    n0_pp = 1.0 / (1.0 / n0_ee + 1.0 / n0_eb)  # diagonal MV(EE, EB)

    return {"tt": n0_tt, "ee": n0_ee, "eb": n0_eb, "tb": n0_tb, "te": n0_te,
            "pp": n0_pp, "mv": n0_mv}


def relative_error(augr: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """|augr - ref| / |ref|; NaN where undefined."""
    finite = np.isfinite(augr) & np.isfinite(ref) & (ref != 0)
    out = np.full_like(augr, np.nan, dtype=float)
    out[finite] = np.abs(augr[finite] - ref[finite]) / np.abs(ref[finite])
    return out


def report_band(rel_err: np.ndarray, Ls: np.ndarray) -> None:
    """Print the maximum and median relative error per L band."""
    for label, lo, hi in L_BANDS:
        mask = (Ls >= lo) & (Ls <= hi)
        if not mask.any():
            continue
        sub = rel_err[mask]
        sub = sub[np.isfinite(sub)]
        if sub.size == 0:
            print(f"        {label:5s} L in [{lo}, {hi}]: no finite values")
            continue
        print(f"        {label:5s} L in [{lo:>4}, {hi:>4}]: "
              f"max_rel_err = {sub.max():.4e}  median = {np.median(sub):.4e}  "
              f"n = {sub.size}")


def plot_ratios(ref: dict, augr_full: dict, out_dir: Path) -> None:
    """Plot augr / plancklens against L for every estimator."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    Ls = ref["Ls"]
    n_keys = len(REF_ESTIMATORS)
    fig, axes = plt.subplots(1, n_keys, figsize=(3.0 * n_keys + 1, 4),
                             sharex=True)
    for ax, est in zip(axes, REF_ESTIMATORS, strict=True):
        ratio_full = augr_full[est] / ref[f"n0_{est}"]
        ax.semilogx(Ls, ratio_full, label="augr full-sky / plancklens",
                    color="C1")
        ax.axhline(1.0, color="k", linewidth=0.5, alpha=0.3)
        ax.set_title(f"N_0^{est.upper()}")
        ax.set_xlabel("L")
        ax.set_ylabel("ratio")
        # Axis limits follow the expected agreement of each estimator.
        if est in ("tt", "ee", "eb", "tb"):
            ax.set_ylim(0.99, 1.01)
        elif est == "te":
            ax.set_ylim(0.7, 1.3)
        else:
            ax.set_ylim(0.0, 5.0)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out_path = out_dir / "n0_ratios.png"
    fig.savefig(out_path, dpi=120)
    print(f"Wrote {out_path}")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--ref",
        default=str(Path(__file__).parent / "n0_reference_litebird.npz"),
        help="plancklens reference NPZ produced by run_plancklens.py.",
    )
    args = parser.parse_args()

    ref_path = Path(args.ref)
    if not ref_path.exists():
        print(f"Reference NPZ not found at {ref_path}. "
              "Run run_plancklens.py first.", file=sys.stderr)
        return 1

    print(f"Loading reference: {ref_path}")
    ref = load_reference(ref_path)
    Ls = ref["Ls"]

    print(f"Running augr full-sky N_0 at {Ls.size} L values "
          "(this can take ~10 minutes) ...", flush=True)
    augr_full = compute_augr_n0(ref)

    print("\n=== max relative error per L band (augr full-sky / plancklens) ===")
    for est in REF_ESTIMATORS:
        ref_arr = ref[f"n0_{est}"]
        print(f"\n  {est.upper()}:")
        report_band(relative_error(augr_full[est], ref_arr), Ls)

    print()
    print("Notes:")
    print("  - TT/EE/EB/TB are apples-to-apples; expect <1e-3 in bulk-L.")
    print("  - TE is apples-to-apples (with te_filter='strict_diagonal' to")
    print("    match plancklens 'fal[te]=0'), but locked at the looser")
    print("    6e-2 gate in (10, 1800) because the OkaHu single-projection")
    print("    form does not capture the cross-Wick contraction in")
    print("    plancklens's symmetric 'p_te' = pte+pet variance. See")
    print("    derivation.md 'TE structural residual'.")
    print("  - PP/MV: augr uses the diagonal HO02 Eq.22 MV;")
    print("    plancklens 'p_p'/'p' include inter-estimator cross-corrs")
    print("    (joint GMV). Diagonal MV is strictly >= joint GMV; the")
    print("    ratio is bounded > 1 wherever multiple estimators")
    print("    contribute significantly. Diagnostic only.")

    plot_ratios(ref, augr_full,
                out_dir=Path(__file__).parent / "figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
