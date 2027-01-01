"""MASTER pseudo-C_l BB bandpowers on an apodized mask, with NaMaster.

Gives unbiased, mode-decoupled BB bandpowers of a map that is already component-separated, and the
bandpower window that :class:`augr.signal.SignalModel` takes as ``bandpower_window=``::

    B alm  --synthesis_pol(0, 0, b)-->       Q/U
           --NmtField(mask_apo, spin=2)-->   coupled pseudo-C_l
           --NmtWorkspace.decouple_cell-->   C_b^BB

NaMaster is C code and not differentiable. For gradients use :mod:`augr.pseudo_cl_jax` (MASTER) or
:mod:`augr.masking` (Wiener filter on a sharp mask). To use the results in a forecast, pass the
window with a Monte-Carlo covariance (:func:`augr.covariance.mc_bandpower_covariance`) to
``FisherForecast(external_covariance=...)``.

Conventions
-----------
* **Masks are apodized**, Galactic-frame and RING. Without a prior, the taper is what suppresses
  the ambiguous E/B boundary modes, and ``purify_b`` needs a smooth mask. Load masks with
  :func:`augr.masking.load_mask`, which converts to float before degrading.
* **Modes are counted with** ``w2^2 / w4`` (:attr:`MaskMoments.f_sky_eff`), which equals the mean
  ``<w>`` only for a binary mask. :func:`augr.masking.f_sky_of` returns the mean.
* **Pure-B is off by default.** A B-only map has no E to leak, and purification is numerically
  fragile on a nearly binary mask. Turn it on for maps that contain E.

See ``docs/cut_sky.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "MaskMoments",
    "MasterBB",
    "apodize_mask",
    "mask_moments",
    "master_bin_edges",
]


def _require_pymaster():
    """Import pymaster, or raise an ``ImportError`` that says how to install it."""
    try:
        import pymaster

        return pymaster
    except ImportError as exc:  # pragma: no cover - exercised only without pymaster
        raise ImportError(
            "augr.pseudo_cl requires NaMaster (conda package 'namaster', import "
            "name 'pymaster'). It is deliberately NOT a pip extra: the PyPI "
            "'pymaster' builds from source against gsl/fftw/cfitsio. It ships in "
            "the pixi 'host' feature only -- the linux-aarch64 'gpu' and 'cpu' "
            "environments exclude it on purpose. Install with:\n"
            "    pixi add namaster"
        ) from exc


# ---------------------------------------------------------------------------
# mask preparation
# ---------------------------------------------------------------------------


def apodize_mask(mask, aposize_deg: float = 2.0, apotype: str = "C2") -> np.ndarray:
    """Taper a HEALPix mask with NaMaster ``mask_apodization``.

    ``aposize_deg`` is the taper width in degrees; 0 or less returns the mask unchanged as float64.
    ``apotype`` is ``"C1"``, ``"C2"`` or ``"Smooth"``. The taper starts from the pixels that are
    exactly zero, so a mask with fractional boundary pixels (from ``ud_grade``) tapers from the
    outer edge of that fringe.
    """
    m = np.asarray(mask, dtype=np.float64)
    if float(aposize_deg) <= 0.0:
        return m
    nmt = _require_pymaster()
    return np.asarray(nmt.mask_apodization(m, float(aposize_deg), apotype=str(apotype)))


@dataclass(frozen=True)
class MaskMoments:
    """Full-sphere mask moments ``w_i = <w^i>``."""

    w1: float
    w2: float
    w4: float

    @property
    def f_sky_eff(self) -> float:
        """``w2^2 / w4``, the sky fraction for a Knox mode count (``w1`` if binary)."""
        return float(self.w2**2 / self.w4)


def mask_moments(mask) -> MaskMoments:
    """Compute :class:`MaskMoments` of a HEALPix mask; does not need NaMaster."""
    w = np.asarray(mask, dtype=np.float64)
    return MaskMoments(
        w1=float(np.mean(w)), w2=float(np.mean(w**2)), w4=float(np.mean(w**4))
    )


def master_bin_edges(
    ell_min: int = 2,
    ell_max: int = 256,
    delta_ell: int = 20,
    low_bin_hi: int = 29,
) -> list[tuple[int, int]]:
    """Inclusive ``(lo, hi)`` bins: ``[ell_min, low_bin_hi]``, then uniform ``delta_ell``.

    The wide first bin collects the reionization bump, where single multipoles on a cut sky have few
    modes. ``low_bin_hi < ell_min`` gives uniform bins throughout. The last bin is cut at
    ``ell_max``. :func:`augr.covariance.mc_bandpower_covariance` needs ``n_sims > n_bins + 2``, so
    widen ``delta_ell`` when simulations are scarce.
    """
    ell_min, ell_max = int(ell_min), int(ell_max)
    delta_ell, low_bin_hi = int(delta_ell), int(low_bin_hi)
    if ell_max < ell_min:
        raise ValueError(f"ell_max ({ell_max}) must be >= ell_min ({ell_min}).")
    if delta_ell < 1:
        raise ValueError(f"delta_ell must be >= 1, got {delta_ell}.")

    edges: list[tuple[int, int]] = []
    lo = ell_min
    if low_bin_hi >= ell_min:
        edges.append((ell_min, min(low_bin_hi, ell_max)))
        lo = min(low_bin_hi, ell_max) + 1
    while lo <= ell_max:
        edges.append((lo, min(lo + delta_ell - 1, ell_max)))
        lo += delta_ell
    return edges


# ---------------------------------------------------------------------------
# the estimator
# ---------------------------------------------------------------------------


class MasterBB:
    """MASTER BB estimator for a fixed mask, binning and ``purify_b``.

    Holds an ``NmtWorkspace`` (a C handle), so it is neither hashable nor picklable: in a process
    pool, call :meth:`build` in each worker. ``purify_b`` changes the coupling matrix, so comparing
    the two settings takes two instances.

    Build once and reuse across realizations::

        master = MasterBB.build(apodize_mask(mask), bin_edges=master_bin_edges(),
                                nside=128, lmax=256)
        cl_bb = master.bb(qu)

    For several spectra of the same maps, build each :meth:`field` once and cross them with
    :meth:`decouple`.
    """

    def __init__(self, *, mask, bin_edges, nside, lmax, purify_b, lmax_mask, _bins, _wsp):
        self._mask = mask
        self._bin_edges = bin_edges
        self._nside = nside
        self._lmax = lmax
        self._purify_b = purify_b
        self._lmax_mask = lmax_mask
        self._bins = _bins
        self._wsp = _wsp
        self._moments = mask_moments(mask)
        self._window: np.ndarray | None = None

    # -- construction --------------------------------------------------------

    @classmethod
    def build(
        cls,
        mask,
        *,
        bin_edges: list[tuple[int, int]],
        nside: int,
        lmax: int,
        purify_b: bool = False,
        lmax_mask: int | None = None,
    ) -> MasterBB:
        """Build the workspace for a HEALPix ``mask`` and inclusive ``(lo, hi)`` ``bin_edges``.

        ``lmax_mask`` limits the mask power spectrum in the coupling matrix. ``None`` uses the
        NaMaster default ``3 nside - 1``, or ``lmax`` with ``purify_b=True``, where NaMaster
        requires them to match. To compare purified and unpurified estimates, pass
        ``lmax_mask=lmax`` to both.

        Raises ``ValueError`` if the mask is not at ``nside``, or if ``bin_edges`` is empty or runs
        past ``lmax``.
        """
        nmt = _require_pymaster()
        m = np.asarray(mask, dtype=np.float64)
        nside, lmax = int(nside), int(lmax)
        purify_b = bool(purify_b)

        import healpy as hp

        if hp.get_nside(m) != nside:
            raise ValueError(
                f"mask nside ({hp.get_nside(m)}) != requested nside ({nside}); "
                "ud_grade it first (augr.masking.load_mask(..., nside=...))."
            )
        if not bin_edges:
            raise ValueError("bin_edges is empty.")
        if max(hi for _, hi in bin_edges) > lmax:
            raise ValueError(
                f"bin_edges reach ell={max(hi for _, hi in bin_edges)} > lmax={lmax}."
            )

        if lmax_mask is None and purify_b:
            lmax_mask = lmax
        lmax_mask = None if lmax_mask is None else int(lmax_mask)

        # NmtBin.from_edges would infer lmax from the last edge, and from_fields rejects bins
        # whose lmax differs from the field's.
        bpws = np.full(lmax + 1, -1, dtype=int)
        for ib, (lo, hi) in enumerate(bin_edges):
            bpws[int(lo) : int(hi) + 1] = ib
        bins = nmt.NmtBin(
            bpws=bpws,
            ells=np.arange(lmax + 1),
            weights=np.ones(lmax + 1),
            lmax=lmax,
        )

        # The workspace depends only on the mask, so a zero field is enough.
        npix = hp.nside2npix(nside)
        zero = np.zeros((2, npix))
        fld = cls._make_field(nmt, m, zero, lmax, purify_b, lmax_mask)
        wsp = nmt.NmtWorkspace.from_fields(fld, fld, bins)

        return cls(
            mask=m,
            bin_edges=[(int(lo), int(hi)) for lo, hi in bin_edges],
            nside=nside,
            lmax=lmax,
            purify_b=purify_b,
            lmax_mask=lmax_mask,
            _bins=bins,
            _wsp=wsp,
        )

    @staticmethod
    def _make_field(nmt, mask, qu, lmax, purify_b, lmax_mask):
        # lmax must be explicit: the default, 3*nside-1, does not match the bins.
        kw = dict(spin=2, purify_b=purify_b, lmax=int(lmax))
        if lmax_mask is not None:
            kw["lmax_mask"] = int(lmax_mask)
        return nmt.NmtField(mask, [np.asarray(qu[0]), np.asarray(qu[1])], **kw)

    # -- read-only surface ---------------------------------------------------

    @property
    def mask(self) -> np.ndarray:
        """The mask, as float64."""
        return self._mask

    @property
    def bin_edges(self) -> list[tuple[int, int]]:
        """Inclusive ``(lo, hi)`` bin edges."""
        return list(self._bin_edges)

    @property
    def bin_centers(self) -> np.ndarray:
        """Mean multipole of each bin with uniform weights, from NaMaster."""
        return np.asarray(self._bins.get_effective_ells())

    @property
    def n_bins(self) -> int:
        return len(self._bin_edges)

    @property
    def nside(self) -> int:
        return self._nside

    @property
    def lmax(self) -> int:
        return self._lmax

    @property
    def purify_b(self) -> bool:
        return self._purify_b

    @property
    def lmax_mask(self) -> int | None:
        return self._lmax_mask

    @property
    def moments(self) -> MaskMoments:
        """The :class:`MaskMoments` of the mask."""
        return self._moments

    @property
    def f_sky_eff(self) -> float:
        """``w2^2 / w4`` of the mask; use it as the Knox ``f_sky``."""
        return self._moments.f_sky_eff

    @property
    def window_ells(self) -> np.ndarray:
        """Multipoles of :attr:`window`, ``0 .. lmax``."""
        return np.arange(self._lmax + 1)

    @property
    def window(self) -> np.ndarray:
        """BB-to-BB bandpower window ``(n_bins, lmax+1)``.

        Pass it with :attr:`window_ells` to :class:`augr.signal.SignalModel` as ``bandpower_window``
        and ``bandpower_window_ells``; neither side renormalizes the rows.
        """
        if self._window is None:
            # (n_cl_out, n_bins, n_cl_in, n_ells); spin-2 auto ordering is
            # EE, EB, BE, BB, so BB<-BB is [3, :, 3, :].
            w4d = np.asarray(self._wsp.get_bandpower_windows())
            if w4d.ndim != 4 or w4d.shape[0] != 4 or w4d.shape[2] != 4:
                raise RuntimeError(
                    "unexpected get_bandpower_windows() shape "
                    f"{w4d.shape}; expected (4, n_bins, 4, n_ells) for spin-2."
                )
            w = np.ascontiguousarray(w4d[3, :, 3, :], dtype=np.float64)
            if w.shape != (self.n_bins, self._lmax + 1):
                raise RuntimeError(
                    f"BPWF shape {w.shape} != (n_bins, lmax+1) = "
                    f"{(self.n_bins, self._lmax + 1)}."
                )
            self._window = w
        return self._window

    def save_window(self, path) -> None:
        """Write a ``.npz`` readable by :func:`augr.bandpower_windows.load_bandpower_window`."""
        np.savez(str(path), ells=self.window_ells, window=self.window)

    # -- estimation ----------------------------------------------------------

    def field(self, qu):
        """Build an ``NmtField`` (opaque handle) from a ``(2, npix)`` Q/U map."""
        nmt = _require_pymaster()
        qu = np.asarray(qu, dtype=np.float64)
        if qu.shape[0] != 2:
            raise ValueError(f"qu must be (2, npix), got {qu.shape}.")
        return self._make_field(
            nmt, self._mask, qu, self._lmax, self._purify_b, self._lmax_mask
        )

    def field_from_b_alm(self, b_alm):
        """Build an ``NmtField`` from a B-only alm (Q/U with E = T = 0)."""
        import jax.numpy as jnp

        from .sht import synthesis_pol

        b = jnp.asarray(b_alm)
        _t, q, u = synthesis_pol(
            jnp.zeros_like(b), jnp.zeros_like(b), b, lmax=self._lmax, nside=self._nside
        )
        return self.field(np.stack([np.asarray(q), np.asarray(u)], axis=0))

    def decouple(self, field_a, field_b=None) -> np.ndarray:
        """Mode-decoupled ``C_b^BB`` ``(n_bins,)`` of two fields (default: auto)."""
        nmt = _require_pymaster()
        other = field_a if field_b is None else field_b
        coupled = nmt.compute_coupled_cell(field_a, other)
        return np.asarray(self._wsp.decouple_cell(coupled)[3])

    def bb(self, qu) -> np.ndarray:
        """``C_b^BB`` ``(n_bins,)`` of a ``(2, npix)`` Q/U map."""
        return self.decouple(self.field(qu))

    def bb_from_b_alm(self, b_alm) -> np.ndarray:
        """``C_b^BB`` ``(n_bins,)`` of a B-only alm."""
        return self.decouple(self.field_from_b_alm(b_alm))
