"""bandpower_windows.py — Load measured bandpower window functions.

A bandpower window function is a (n_bins, n_ells) matrix W such that an
analysis pipeline's bandpowers have expectation

    <C_b> = Σ_ℓ W_b(ℓ) C_ℓ,

with C_ℓ the beam-free sky spectrum. It encodes mask mode coupling, transfer
function and beam. Pass it to ``SignalModel(bandpower_window=...)`` to
reproduce the binning of a real analysis.

``load_bandpower_window`` reads one window shared by all cross-spectra;
``load_bandpower_window_set`` reads one window per cross-spectrum.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def unbin_bandpower_template(template_cl,
                             bin_lo,
                             bin_hi,
                             ells) -> np.ndarray:
    """Un-bin a binned spectrum onto an ℓ grid, piecewise-constant.

    Use this before handing bandpowers to a consumer that interpolates
    (``ResidualTemplateForegroundModel``, ``forecast_from_spectra``).
    Interpolating a steep spectrum between bin centers is badly wrong next to a
    wide bin: for a dust-like residual binned as [2, 29] then Δℓ = 20, the second
    bin comes out an order of magnitude too high. The piecewise-constant form
    returns the original bandpowers when re-binned with a top-hat.

    Multipoles beyond the first or last bin take that bin's value; those in a gap
    between bins take the preceding bin's.

    Args:
        template_cl: Bandpower values, shape ``(n_bins,)``.
        bin_lo:      First multipole of each bin, inclusive, shape ``(n_bins,)``.
        bin_hi:      Last multipole of each bin, inclusive, shape ``(n_bins,)``.
                     Bins must not overlap.
        ells:        Target ℓ grid.

    Returns:
        ``template_cl`` on ``ells``, shape ``ells.shape``.

    Example:
        >>> cl_ell = unbin_bandpower_template(cl_b, lo, hi, np.arange(lmax + 1))
        >>> model = ResidualTemplateForegroundModel(cl_ell, np.arange(lmax + 1))

        or equivalently ``ResidualTemplateForegroundModel.from_bandpowers``.
    """
    cl = np.asarray(template_cl, dtype=float)
    lo = np.asarray(bin_lo)
    hi = np.asarray(bin_hi)
    grid = np.asarray(ells, dtype=float)
    if cl.ndim != 1:
        raise ValueError(f"template_cl must be 1-D; got shape {cl.shape}.")
    if lo.shape != cl.shape or hi.shape != cl.shape:
        raise ValueError(
            f"bin_lo {lo.shape} and bin_hi {hi.shape} must match "
            f"template_cl {cl.shape}.")
    if np.any(hi < lo):
        raise ValueError("every bin_hi must be >= its bin_lo.")

    order = np.argsort(lo)
    lo_s, hi_s, cl_s = lo[order], hi[order], cl[order]
    idx = np.clip(np.searchsorted(lo_s, grid, side="right") - 1, 0, len(cl_s) - 1)
    out = cl_s[idx]
    out = np.where(grid < lo_s[0], cl_s[0], out)
    out = np.where(grid > hi_s[-1], cl_s[-1], out)
    return out


def load_bandpower_window(path: str | Path
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Load a measured bandpower window from disk.

    Formats, by file extension:

    - ``.npy``: 2-D array, shape ``(n_ells, 1 + n_bins)``: column 0 is ℓ,
      columns 1..n_bins are W_b(ℓ).
    - ``.npz``: arrays ``ells``, shape ``(n_ells,)``, and ``window``, shape
      ``(n_bins, n_ells)``.
    - ``.csv`` (comma-delimited), ``.dat``, ``.txt`` (whitespace-delimited):
      table with the ``.npy`` layout; ``#`` starts a comment.

    Args:
        path: Path to the window file.

    Returns:
        ``(ells, W)``, shapes ``(n_ells,)`` and ``(n_bins, n_ells)``, for
        ``SignalModel(bandpower_window=W, bandpower_window_ells=ells)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: For unsupported extensions or malformed contents.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"BPWF file not found: {path}")
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path)
        ells, W = _split_table(arr, path)
    elif suffix == ".npz":
        with np.load(path) as data:
            keys = list(data.keys())
            if "ells" not in keys or "window" not in keys:
                raise ValueError(
                    f"{path}: .npz BPWF must contain 'ells' and 'window' "
                    f"arrays; got keys {keys}.")
            ells = np.asarray(data["ells"], dtype=float)
            W = np.asarray(data["window"], dtype=float)
        if W.ndim != 2:
            raise ValueError(
                f"{path}: 'window' must be 2-D (n_bins, n_ells); "
                f"got shape {W.shape}.")
        if ells.ndim != 1:
            raise ValueError(
                f"{path}: 'ells' must be 1-D (n_ells,); "
                f"got shape {ells.shape}.")
        if W.shape[1] != ells.shape[0]:
            raise ValueError(
                f"{path}: 'window' has {W.shape[1]} ell columns but "
                f"'ells' has length {ells.shape[0]}.")
    elif suffix in (".csv", ".dat", ".txt"):
        delimiter = "," if suffix == ".csv" else None
        arr = np.loadtxt(path, comments="#", delimiter=delimiter)
        ells, W = _split_table(arr, path)
    else:
        raise ValueError(
            f"{path}: unsupported BPWF extension {suffix!r}. "
            f"Supported: .npy, .npz, .csv, .dat, .txt.")

    return ells, W


def _split_table(arr: np.ndarray,
                 path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a (n_ells, 1 + n_bins) table into ``(ells, W)``."""
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(
            f"{path}: BPWF table must be 2-D with shape "
            f"(n_ells, 1 + n_bins); got shape {arr.shape}.")
    ells = arr[:, 0]
    W = arr[:, 1:].T
    return ells, W


# -----------------------------------------------------------------------
# Per-spectrum loader
# -----------------------------------------------------------------------

# File stem bpwf_{i}_{j}: channel indices, in either order.
_BPWF_FILENAME = re.compile(r"^bpwf_(\d+)_(\d+)$")
_BPWF_EXTENSIONS = (".npy", ".npz", ".csv", ".dat", ".txt")


def load_bandpower_window_set(spec: str | Path) -> tuple[
        np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Load one bandpower window per cross-spectrum.

    ``spec`` is one of:

    - a directory, or a glob such as ``run/bpwf_*.npy``, of files named
      ``bpwf_{i}_{j}.{ext}`` with i, j channel indices in either order, each
      readable by ``load_bandpower_window``;
    - a single ``.npz`` with arrays ``ells``, shape ``(n_ells,)``, ``window``,
      shape ``(n_pairs, n_bins, n_ells)``, and integer ``freq_pairs``, shape
      ``(n_pairs, 2)``.

    Args:
        spec: Directory path, glob, or path to a single ``.npz``.

    Returns:
        ``(ells, by_pair)`` with ``by_pair = {(i_ch, j_ch): W}``, i ≤ j, each W
        of shape ``(n_bins, n_ells)``, for
        ``SignalModel(bandpower_window=by_pair, bandpower_window_ells=ells)``.

    Raises:
        FileNotFoundError: If no matching file is found.
        ValueError: For malformed contents, ell grids that differ between
            files, or duplicate pairs.
    """
    spec = Path(spec)

    if spec.is_file() and spec.suffix.lower() == ".npz":
        return _load_set_from_npz(spec)

    if spec.is_dir():
        candidates = [
            p for p in sorted(spec.iterdir())
            if p.is_file() and p.suffix.lower() in _BPWF_EXTENSIONS
            and _BPWF_FILENAME.match(p.stem)
        ]
    else:
        parent = spec.parent if spec.parent != Path("") else Path(".")
        if not parent.exists():
            raise FileNotFoundError(
                f"BPWF directory / glob parent not found: {parent}")
        candidates = [
            p for p in sorted(parent.glob(spec.name))
            if p.is_file() and p.suffix.lower() in _BPWF_EXTENSIONS
            and _BPWF_FILENAME.match(p.stem)
        ]

    if not candidates:
        raise FileNotFoundError(
            f"{spec}: no BPWF files matching 'bpwf_<i>_<j>.<ext>' found "
            f"(supported extensions: {', '.join(_BPWF_EXTENSIONS)}).")

    by_pair: dict[tuple[int, int], np.ndarray] = {}
    ells_ref: np.ndarray | None = None
    ref_path: Path | None = None
    for path in candidates:
        m = _BPWF_FILENAME.match(path.stem)
        assert m is not None  # filtered above
        i, j = int(m.group(1)), int(m.group(2))
        canonical = (min(i, j), max(i, j))
        if canonical in by_pair:
            raise ValueError(
                f"Duplicate BPWF for pair {canonical} in {spec}: "
                f"{path.name} collides with an earlier file (likely a "
                f"`bpwf_i_j` and `bpwf_j_i` pair pointing at the same "
                f"cross-spectrum).")
        ells_p, W_p = load_bandpower_window(path)
        if ells_ref is None:
            ells_ref = np.asarray(ells_p, dtype=float)
            ref_path = path
        else:
            if ells_p.shape != ells_ref.shape or not np.allclose(
                    ells_p, ells_ref):
                raise ValueError(
                    f"BPWF ell grids disagree across files: {path.name} "
                    f"vs {ref_path.name if ref_path else '?'}. "
                    f"Per-spectrum BPWFs must share a common ell grid; "
                    f"pre-interpolate before loading.")
        by_pair[canonical] = W_p

    return ells_ref, by_pair  # type: ignore[return-value]


def _load_set_from_npz(path: Path) -> tuple[
        np.ndarray, dict[tuple[int, int], np.ndarray]]:
    """Unpack a 3-D BPWF tensor + freq_pairs index from a single .npz."""
    with np.load(path) as data:
        keys = list(data.keys())
        for required in ("ells", "window", "freq_pairs"):
            if required not in keys:
                raise ValueError(
                    f"{path}: per-spectrum tensor .npz must contain "
                    f"'ells', 'window', and 'freq_pairs' arrays; got "
                    f"keys {keys}.")
        ells = np.asarray(data["ells"], dtype=float)
        window = np.asarray(data["window"], dtype=float)
        freq_pairs = np.asarray(data["freq_pairs"], dtype=int)

    if ells.ndim != 1:
        raise ValueError(
            f"{path}: 'ells' must be 1-D (n_ells,); "
            f"got shape {ells.shape}.")
    if window.ndim != 3:
        raise ValueError(
            f"{path}: 'window' must be 3-D "
            f"(n_pairs, n_bins, n_ells); got shape {window.shape}.")
    if window.shape[2] != ells.shape[0]:
        raise ValueError(
            f"{path}: 'window' has {window.shape[2]} ell columns but "
            f"'ells' has length {ells.shape[0]}.")
    if freq_pairs.ndim != 2 or freq_pairs.shape[1] != 2:
        raise ValueError(
            f"{path}: 'freq_pairs' must have shape (n_pairs, 2); "
            f"got {freq_pairs.shape}.")
    if freq_pairs.shape[0] != window.shape[0]:
        raise ValueError(
            f"{path}: 'freq_pairs' length {freq_pairs.shape[0]} does "
            f"not match 'window' leading axis {window.shape[0]}.")

    by_pair: dict[tuple[int, int], np.ndarray] = {}
    for s, (i, j) in enumerate(freq_pairs.tolist()):
        canonical = (min(int(i), int(j)), max(int(i), int(j)))
        if canonical in by_pair:
            raise ValueError(
                f"{path}: 'freq_pairs' has duplicate entry for "
                f"canonicalised pair {canonical} at index {s}.")
        by_pair[canonical] = window[s]
    return ells, by_pair
