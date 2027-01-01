"""MASTER pseudo-C_l BB bandpowers in JAX, differentiable in the mask.

The same estimator as :mod:`augr.pseudo_cl`, without NaMaster, so the mask can be a design
parameter::

    mask --map2alm(spin=0)--> W_l --Wigner 3j sum--> M+, M- --bin, 2x2 solve--> C_b^BB

For a spin-2 field the mask coupling is block diagonal in {EE, BB} and {EB, BE}:

    <C~_EE> = M+ C_EE + M- C_BB
    <C~_BB> = M- C_EE + M+ C_BB

so BB needs both matrices and both pseudo-spectra. They are (Hivon et al. 2002; Brown, Castro &
Taylor 2005)

    M+-(l1,l2) = (2 l2 + 1)/(4 pi)
                 * sum_l3 (2 l3 + 1) W_l3 [3j(l1,l2,l3; 2,-2,0)]^2
                 * [1 +- (-1)^(l1+l2+l3)] / 2

The l3 sum runs to ``2 lmax``, the largest multipole that couples, with ``W_l`` zero above
``lmax_mask``. There is no pixel window, and a beam enters only through ``beam_bl``.
See ``docs/cut_sky.md``.
"""

from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .sht import alm2cl, map2alm, synthesis_pol
from .wigner_jax import spin2_body

__all__ = [
    "DecoupleOperators",
    "MasterBBJax",
    "bandpower_windows_bb",
    "bin_matrices",
    "coupling_matrices",
    "decouple_bb",
    "decouple_operators",
    "mask_power_spectrum",
    "pseudo_cl_eb",
]


def _parity(x: jnp.ndarray) -> jnp.ndarray:
    """``(-1)^x`` for integer-valued float input."""
    return jnp.where(jnp.mod(jnp.round(x), 2.0) == 0.0, 1.0, -1.0)


def mask_power_spectrum(mask, *, nside: int, lmax_mask: int,
                        n_iter: int = 3) -> jnp.ndarray:
    """Power spectrum ``W_l`` of the mask, ``(lmax_mask + 1,)``, differentiable in ``mask``.

    Keep ``n_iter = 3``, the Jacobi iteration count of NaMaster's ``NmtField``; without iterations
    the error is ~2e-3.

    At ``lmax_mask`` above ``1.5 nside`` the jht backend warns that it is past its validated band
    limit. For a smooth cut in latitude it agrees with ducc there to round-off. Check again for
    masks with structure near the pixel scale, such as point-source holes.
    """
    m = jnp.asarray(mask)[None, :]
    alm = map2alm(m, spin=0, lmax=int(lmax_mask), nside=int(nside),
                  n_iter=int(n_iter))
    return alm2cl(alm[0], int(lmax_mask))


def coupling_matrices(w_ell, *, lmax: int, beam_bl=None,
                      remat: bool = True) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Parity-split spin-2 coupling matrices ``(M+, M-)``, each ``(lmax+1, lmax+1)``.

    Indexed ``[l1, l2]``. Rows and columns below l = 2 are zero, as in NaMaster. Linear in
    ``w_ell``.

    Parameters
    ----------
    w_ell
        Mask power spectrum from :func:`mask_power_spectrum`; zero-padded or cut to ``2 lmax``.
    lmax
        Largest multipole (static).
    beam_bl
        Beam transfer ``B_l`` of the analysed map on ``[0, lmax]``, applied as ``B_l2^2`` to the
        columns so that the bandpowers are beam-free. Omitting it for a beamed map biases them low.
    remat
        Checkpoint the body of the l2 loop (static). Without it, reverse mode stores
        ``8 (lmax+1)^2 (2 lmax+1)`` bytes (58 GB at lmax 1536). Costs one extra Wigner evaluation
        in the backward pass; values are identical and gradients agree to round-off.
    """
    lmax = int(lmax)
    l3_max = 2 * lmax

    w_ell = jnp.asarray(w_ell)
    w = jnp.zeros(l3_max + 1, dtype=w_ell.dtype)
    n_take = min(int(w_ell.shape[0]), l3_max + 1)
    w = w.at[:n_take].set(w_ell[:n_take])

    l1 = jnp.arange(lmax + 1, dtype=float)
    l3 = jnp.arange(l3_max + 1, dtype=float)
    pre3 = (2.0 * l3 + 1.0) * w
    pre3_signed = pre3 * _parity(l3)

    # Traced inputs are arguments, not closed over, so that the body can be sharded.
    def body(l2, pre_tot, pre_sgn):
        # 3j(l1[i], l2, l3[j]; 2, -2, 0); l3 is the mask multipole.
        w3j_sq = spin2_body(l2, l1, 2, -2, 0, 0, l3_max) ** 2
        # (-1)^(l1+l2+l3) = (-1)^(l1+l2) (-1)^l3, so two l3 sums give both parities.
        s_tot = w3j_sq @ pre_tot
        s_sgn = (w3j_sq @ pre_sgn) * _parity(l1 + l2)
        pref = (2.0 * l2 + 1.0) / (4.0 * jnp.pi)
        return 0.5 * pref * (s_tot + s_sgn), 0.5 * pref * (s_tot - s_sgn)

    step = jax.checkpoint(body, prevent_cse=False) if remat else body

    # Stacked as [l2, l1]; transposed to [l1, l2]. One Wigner table is live at a time.
    m_plus, m_minus = lax.map(
        lambda l2: step(l2, pre3, pre3_signed), jnp.arange(lmax + 1, dtype=float)
    )
    m_plus, m_minus = m_plus.T, m_minus.T
    if beam_bl is not None:
        b2 = jnp.asarray(beam_bl)[: lmax + 1] ** 2
        m_plus = m_plus * b2[None, :]
        m_minus = m_minus * b2[None, :]
    return m_plus, m_minus


# ---------------------------------------------------------------------------
# Binning and the 2x2 decoupling
# ---------------------------------------------------------------------------


class DecoupleOperators(NamedTuple):
    """Binned coupling operators of the {EE, BB} block.

    With ``P = B_w M+ B_s^T`` and ``Q = B_w M- B_s^T``, the sum ``s = P + Q`` and difference
    ``d = P - Q`` diagonalize the 2x2 block system:

        [P Q]^-1   [A C]              A = (s^-1 + d^-1)/2
        [Q P]    = [C A]      with    C = (s^-1 - d^-1)/2

    so decoupling takes two linear solves and no explicit inverse.
    """

    s: jnp.ndarray          # (n_bins, n_bins)
    d: jnp.ndarray          # (n_bins, n_bins)
    bin_weight: jnp.ndarray  # (n_bins, lmax+1)
    g_plus: jnp.ndarray     # B_w (M+ + M-),  (n_bins, lmax+1)
    g_minus: jnp.ndarray    # B_w (M+ - M-),  (n_bins, lmax+1)


def bin_matrices(bin_edges, lmax: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Binning and unbinning matrices ``(B_w, B_s)``, each ``(n_bins, lmax+1)``.

    ``B_w`` averages uniformly over each inclusive ``(lo, hi)`` bin. ``B_s`` is its 0/1 support,
    which unbins as piecewise constant (as :func:`augr.bandpower_windows.unbin_bandpower_template`
    does). Raises ``ValueError`` if a bin runs past ``lmax``.
    """
    lmax = int(lmax)
    edges = [(int(lo), int(hi)) for lo, hi in bin_edges]
    b_w = np.zeros((len(edges), lmax + 1))
    b_s = np.zeros((len(edges), lmax + 1))
    for i, (lo, hi) in enumerate(edges):
        if hi > lmax:
            raise ValueError(f"bin ({lo}, {hi}) runs past lmax={lmax}.")
        b_w[i, lo:hi + 1] = 1.0 / (hi - lo + 1)
        b_s[i, lo:hi + 1] = 1.0
    return jnp.asarray(b_w), jnp.asarray(b_s)


def decouple_operators(m_plus, m_minus, bin_weight, bin_select) -> DecoupleOperators:
    """Build :class:`DecoupleOperators` from the coupling matrices and :func:`bin_matrices`."""
    g_plus = bin_weight @ (m_plus + m_minus)
    g_minus = bin_weight @ (m_plus - m_minus)
    return DecoupleOperators(
        s=g_plus @ bin_select.T,
        d=g_minus @ bin_select.T,
        bin_weight=bin_weight,
        g_plus=g_plus,
        g_minus=g_minus,
    )


def bandpower_windows_bb(ops: DecoupleOperators) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Bandpower windows ``(W_BB<-BB, W_BB<-EE)``, each ``(n_bins, lmax+1)``.

    The expected bandpower is ``W_BB<-BB @ C_l^BB + W_BB<-EE @ C_l^EE``. Inside a wide bin the
    decoupling leaves some EE, so the second term matters whenever the map contains E.
    """
    x = jnp.linalg.solve(ops.s, ops.g_plus)
    y = jnp.linalg.solve(ops.d, ops.g_minus)
    return 0.5 * (x + y), 0.5 * (x - y)


def decouple_bb(ops: DecoupleOperators, ctilde_ee, ctilde_bb) -> jnp.ndarray:
    """Decoupled ``C_b^BB`` ``(n_bins,)`` from the pseudo-spectra ``(lmax+1,)``.

    Both EE and BB are required: solving with the BB block alone is biased.
    """
    u = ops.bin_weight @ (jnp.asarray(ctilde_ee) + jnp.asarray(ctilde_bb))
    v = ops.bin_weight @ (jnp.asarray(ctilde_bb) - jnp.asarray(ctilde_ee))
    return 0.5 * (jnp.linalg.solve(ops.s, u) + jnp.linalg.solve(ops.d, v))


def pseudo_cl_eb(mask, qu, *, nside: int, lmax: int,
                 n_iter: int = 3) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Pseudo-spectra ``(C~_EE, C~_BB)``, each ``(lmax+1,)``, of ``mask * (Q, U)``.

    ``mask`` is ``(npix,)`` and ``qu`` is ``(2, npix)``.
    """
    masked = jnp.asarray(mask)[None, :] * jnp.asarray(qu)
    eb = map2alm(masked, spin=2, lmax=int(lmax), nside=int(nside),
                 n_iter=int(n_iter))
    return alm2cl(eb[0], int(lmax)), alm2cl(eb[1], int(lmax))


# ---------------------------------------------------------------------------
# The estimator object
# ---------------------------------------------------------------------------


class MasterBBJax(eqx.Module):
    """MASTER BB estimator whose mask can be traced.

    Has the :meth:`bb`, :meth:`bb_from_b_alm`, :attr:`window` and bin properties of
    :class:`augr.pseudo_cl.MasterBB`, and adds :attr:`window_ee`. It is a pytree, so unlike
    ``MasterBB`` it can be pickled and passed through JAX transformations. ``mask`` is a
    differentiable leaf; the bins, ``nside``, ``lmax``, ``lmax_mask`` and ``n_iter`` are static.

    There is no ``purify_b``: omitting it adds variance but no bias.
    """

    mask: jax.Array
    _ops: DecoupleOperators
    _window: jax.Array
    _window_ee: jax.Array
    _bin_edges: tuple = eqx.field(static=True)
    _nside: int = eqx.field(static=True)
    _lmax: int = eqx.field(static=True)
    _lmax_mask: int = eqx.field(static=True)
    _n_iter: int = eqx.field(static=True)

    @classmethod
    def build(cls, mask, *, bin_edges, nside: int, lmax: int,
              lmax_mask: int | None = None, n_iter: int = 3,
              beam_bl=None, remat: bool = True) -> MasterBBJax:
        """Compute ``W_l``, the coupling matrices and both windows for ``mask`` ``(npix,)``.

        ``bin_edges`` are inclusive ``(lo, hi)`` pairs. ``lmax_mask`` defaults to ``3 nside - 1``.
        ``beam_bl`` must be the beam transfer of the maps passed to :meth:`bb`; omitting it for a
        beamed map biases the bandpowers low. ``beam_bl`` and ``remat`` go to
        :func:`coupling_matrices`, and ``n_iter`` to :func:`mask_power_spectrum`.
        """
        nside, lmax = int(nside), int(lmax)
        lmax_mask = 3 * nside - 1 if lmax_mask is None else int(lmax_mask)
        edges = tuple((int(lo), int(hi)) for lo, hi in bin_edges)
        if not edges:
            raise ValueError("bin_edges is empty.")
        mask = jnp.asarray(mask)
        w_ell = mask_power_spectrum(mask, nside=nside, lmax_mask=lmax_mask,
                                    n_iter=n_iter)
        m_plus, m_minus = coupling_matrices(w_ell, lmax=lmax, beam_bl=beam_bl,
                                            remat=remat)
        b_w, b_s = bin_matrices(edges, lmax)
        ops = decouple_operators(m_plus, m_minus, b_w, b_s)
        window, window_ee = bandpower_windows_bb(ops)
        return cls(mask=mask, _ops=ops, _window=window, _window_ee=window_ee,
                   _bin_edges=edges, _nside=nside, _lmax=lmax,
                   _lmax_mask=lmax_mask, _n_iter=int(n_iter))

    # --- geometry -------------------------------------------------------
    @property
    def bin_edges(self) -> list[tuple[int, int]]:
        """Inclusive ``(lo, hi)`` bin edges."""
        return [tuple(e) for e in self._bin_edges]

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
    def lmax_mask(self) -> int:
        return self._lmax_mask

    @property
    def window_ells(self) -> np.ndarray:
        """Multipoles of the windows, ``0 .. lmax``."""
        return np.arange(self._lmax + 1)

    @property
    def window(self) -> jax.Array:
        """``W_BB<-BB``, ``(n_bins, lmax+1)``."""
        return self._window

    @property
    def window_ee(self) -> jax.Array:
        """``W_BB<-EE``, ``(n_bins, lmax+1)``; see :func:`bandpower_windows_bb`."""
        return self._window_ee

    @property
    def bin_centers(self) -> jax.Array:
        """Mean multipole of each bin with uniform weights, as ``NmtBin.get_effective_ells()``.

        This is the bin midpoint. It differs slightly from the centroid of :attr:`window`.
        """
        ell = jnp.arange(self._lmax + 1, dtype=float)
        b_w = self._ops.bin_weight
        return (b_w @ ell) / jnp.sum(b_w, axis=1)

    # --- mask moments ---------------------------------------------------
    @property
    def f_sky_eff(self) -> jax.Array:
        """``<w^2>^2 / <w^4>``, the sky fraction to use for a Knox mode count; differentiable."""
        w2 = jnp.mean(self.mask ** 2)
        w4 = jnp.mean(self.mask ** 4)
        return w2 ** 2 / w4

    # --- estimation -----------------------------------------------------
    def decouple(self, ctilde_ee, ctilde_bb) -> jax.Array:
        """``C_b^BB`` from the two pseudo-spectra; see :func:`decouple_bb`."""
        return decouple_bb(self._ops, ctilde_ee, ctilde_bb)

    def bb(self, qu) -> jax.Array:
        """Decoupled ``C_b^BB`` ``(n_bins,)`` of a ``(2, npix)`` Q/U map."""
        c_ee, c_bb = pseudo_cl_eb(self.mask, qu, nside=self._nside,
                                  lmax=self._lmax, n_iter=self._n_iter)
        return self.decouple(c_ee, c_bb)

    def bb_from_b_alm(self, b_alm) -> jax.Array:
        """Decoupled ``C_b^BB`` ``(n_bins,)`` of a B-only alm."""
        b_alm = jnp.asarray(b_alm)
        zero = jnp.zeros_like(b_alm)
        _t, q, u = synthesis_pol(zero, zero, b_alm, lmax=self._lmax,
                                 nside=self._nside)
        return self.bb(jnp.stack([q, u], axis=0))

    # --- diagnostics ----------------------------------------------------
    def summary(self) -> dict:
        """Condition numbers of the two decoupling solves, ``f_sky_eff`` and warnings (host only).

        Conditioning degrades when narrow bins meet a small sky fraction. Bins with ``delta_l >= 5``
        are well conditioned down to ``f_sky`` ~ 0.05 (measured at nside 32); single-l bins are not.
        """
        cond_s = float(jnp.linalg.cond(self._ops.s))
        cond_d = float(jnp.linalg.cond(self._ops.d))
        warnings = []
        if max(cond_s, cond_d) > 1e3:
            warnings.append(
                f"WARNING: decoupling is ill-conditioned (cond(s)={cond_s:.3e}, "
                f"cond(d)={cond_d:.3e}). Widen the bins before narrowing the mask."
            )
        return {"cond_s": cond_s, "cond_d": cond_d, "n_bins": self.n_bins,
                "f_sky_eff": float(self.f_sky_eff), "warnings": warnings}
