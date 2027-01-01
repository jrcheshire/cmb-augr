"""Closed-form Wigner-3j tables by lookup (Kiddier & Gratton 2026, arXiv:2602.15605).

  - ``(j1 j2 j3; 0 0 0)``, Eq. 10-12: the squared symbol is
    ``g(p1) g(p2) g(p3) / (g(p) (J+1))`` with ``g(p) = (2p)! / (2^{2p} (p!)^2)``,
    ``J = j1+j2+j3``, ``p = J/2`` and ``p_i`` the halved triangle combinations.
  - ``(j1 j2 j3; 0 -2 2)``, from two ``(0 0 0)`` symbols. Even ``J`` is their Eq. 15 /
    B14-B16. Odd ``J`` is not in the paper's final form; it follows from B1, B8 and
    B18 and reduces to one shifted ``(0 0 0)`` symbol.

Functions are elementwise and take an array namespace ``xp`` (``numpy`` or
``jax.numpy``). Tables are indexed ``[l1, l2]`` for the symbol
``(l1, j2, l2; m1, m2, m3)``, signed, and zero where the triangle or a ``|m| <= j``
constraint fails. Some radicands are exactly zero on valid triangle edges, so the
``where`` guards substitute the argument before ``sqrt`` to keep gradients finite.
"""

from __future__ import annotations

import functools

import numpy as np

__all__ = [
    "canonical_slots",
    "g_table",
    "j000",
    "j000_table",
    "p_max_for",
    "spin2_canonical",
    "spin2_table",
]


@functools.lru_cache(maxsize=8)
def g_table(p_max: int) -> np.ndarray:
    """``g(p) = C(2p, p) / 4^p`` for ``p = 0 .. p_max``, correctly rounded.

    Exact integer recurrence ``C(2p,p) = C(2p-2,p-1) * 2(2p-1) / p`` and one big-int
    division per entry. A ``gammaln`` table is only good to 4e-11 at p ~ 9000.
    """
    p_max = int(p_max)
    if p_max < 0:
        raise ValueError(f"p_max must be >= 0, got {p_max}")
    out = np.empty(p_max + 1)
    out[0] = 1.0
    c = 1  # C(0, 0)
    for p in range(1, p_max + 1):
        c = c * 2 * (2 * p - 1) // p        # exact division
        out[p] = c / (1 << (2 * p))         # int / int is correctly rounded
    return out


def p_max_for(l1_max: int, l2_max: int) -> int:
    """``g_table`` size covering every valid cell of a ``(l1, j2, l2)`` table.

    The triangle gives ``j2 <= l1 + l2``, so ``J/2 <= l1_max + l2_max``; the spin-2
    branches read one entry further. Independent of ``j2``, which may be traced.
    """
    return int(l1_max) + int(l2_max) + 1


def canonical_slots(m1: int, m2: int, m3: int) -> tuple[tuple[int, int, int], bool]:
    """Map ``(m1, m2, m3)`` onto the canonical ``(0, -2, 2)`` ordering.

    Returns ``((slot0, slot_minus, slot_plus), odd_permutation)``: the indices of the
    slots carrying ``m = 0``, ``-2`` and ``+2``, and whether that column permutation is
    odd, in which case the symbol picks up ``(-1)^J`` (Edmonds 3.7.4-3.7.5). Raises
    ``ValueError`` for any other ``m``.
    """
    ms = (int(m1), int(m2), int(m3))
    if sorted(ms) != [-2, 0, 2]:
        raise ValueError(
            f"closed-form spin-2 tables need (m1, m2, m3) to be a permutation "
            f"of (0, -2, 2); got {ms}")
    perm = (ms.index(0), ms.index(-2), ms.index(2))
    inversions = sum(1 for a in range(3) for b in range(a + 1, 3) if perm[a] > perm[b])
    return perm, bool(inversions % 2)


# -----------------------------------------------------------------------
# Elementwise helpers
# -----------------------------------------------------------------------

def _int(x, xp):
    return xp.round(x).astype(xp.int64)


def _parity_sign(x, xp):
    """``(-1)^x`` for integer-valued ``x``, as +-1.0."""
    return xp.where(_int(x, xp) % 2 == 0, 1.0, -1.0)


def _safe_sqrt(arg, ok, xp):
    """``sqrt(arg)`` where ``ok``, else 0; the argument is substituted before the sqrt."""
    return xp.where(ok, xp.sqrt(xp.where(ok, arg, 1.0)), 0.0)


def _safe_div(num, den, ok, xp):
    """``num / den`` where ``ok``, else 0; the denominator is substituted first."""
    return xp.where(ok, num / xp.where(ok, den, 1.0), 0.0)


def _gather(g, idx, xp):
    """``g[idx]`` with an out-of-range index clipped (the caller masks those cells)."""
    n = g.shape[0] - 1
    return xp.take(g, xp.clip(_int(idx, xp), 0, n), mode="clip")


def _triangle(j1, j2, j3, xp):
    return ((j3 >= xp.abs(j1 - j2)) & (j3 <= j1 + j2)
            & (j1 >= 0) & (j2 >= 0) & (j3 >= 0))


def j000(j1, j2, j3, g, *, xp):
    """Signed ``(j1 j2 j3; 0 0 0)``, elementwise with broadcasting.

    ``(-1)^p sqrt(g(p1) g(p2) g(p3) / (g(p) (J+1)))`` (Kiddier & Gratton Eq. 10, sign
    from Edmonds); zero off the triangle or for odd ``J``. ``g`` is :func:`g_table` sized
    by :func:`p_max_for`.
    """
    J = j1 + j2 + j3
    ok = _triangle(j1, j2, j3, xp) & (_int(J, xp) % 2 == 0)
    p = xp.floor(J / 2.0)
    p1 = xp.floor((-j1 + j2 + j3) / 2.0)
    p2 = xp.floor((j1 - j2 + j3) / 2.0)
    p3 = xp.floor((j1 + j2 - j3) / 2.0)
    sq = (_gather(g, p1, xp) * _gather(g, p2, xp) * _gather(g, p3, xp)
          / (_gather(g, p, xp) * (xp.abs(J) + 1.0)))
    return _parity_sign(p, xp) * _safe_sqrt(sq, ok, xp)


def spin2_canonical(j1, j2, j3, g, *, xp):
    """Signed ``S(j1, j2, j3) = (j1 j2 j3; 0 -2 2)``, elementwise with broadcasting.

    Even ``J`` (Kiddier & Gratton Eq. 15, B14-B16)::

        S = [alpha X + beta Y] / eta,   X = (j1 j2 j3; 000),  Y = (j1 j2 j3+2; 000)

    Odd ``J`` (from their B1, B8, B18)::

        S = -(Lambda Z / eta) sqrt((j3+2) / (j2 (j3+1)))
            * [ 1/sqrt(j2+1) + sqrt(j2+1) (1 - (J+3)(J_mpp+2) / (2 (j2+1)(j3+2))) ]
        Z = (j1 j2 j3+1; 000),  Lambda = sqrt((J+2)(J_mpp+1)(J_pmp+1) J_ppm)

    with ``lambda = sqrt(j2(j2+1)(j3+1)(j3+2))``, ``eta = sqrt((j2-1)(j2+2)(j3-1)j3)``
    and ``J_mpp = -j1+j2+j3`` etc. Zero for ``j2 < 2``, ``j3 < 2`` or off the triangle.
    """
    J = j1 + j2 + j3
    Jmpp = -j1 + j2 + j3
    Jpmp = j1 - j2 + j3
    Jppm = j1 + j2 - j3
    ok = _triangle(j1, j2, j3, xp) & (j2 >= 2) & (j3 >= 2)
    odd = _int(J, xp) % 2 == 1

    lam = _safe_sqrt(j2 * (j2 + 1.0) * (j3 + 1.0) * (j3 + 2.0), ok, xp)
    inv_eta = _safe_div(1.0, _safe_sqrt((j2 - 1.0) * (j2 + 2.0) * (j3 - 1.0) * j3, ok, xp),
                        ok, xp)

    # --- even J ---
    X = j000(j1, j2, j3, g, xp=xp)
    Y = j000(j1, j2, j3 + 2.0, g, xp=xp)
    alpha = lam + _safe_div(2.0 * lam, j2, ok, xp) * (
        1.0 - _safe_div((J + 2.0) * (Jmpp + 1.0), 2.0 * (j2 + 1.0) * (j3 + 1.0), ok, xp))
    beta_arg = ((J + 2.0) * (Jmpp + 1.0) * (Jpmp + 1.0) * Jppm
                * (J + 3.0) * (Jmpp + 2.0) * (Jpmp + 2.0) * (Jppm - 1.0))
    beta = _safe_div(_safe_sqrt(beta_arg, ok & (beta_arg > 0), xp), 2.0 * lam, ok, xp)
    s_even = inv_eta * (alpha * X + beta * Y)

    # --- odd J ---
    Z = j000(j1, j2, j3 + 1.0, g, xp=xp)
    lam_arg = (J + 2.0) * (Jmpp + 1.0) * (Jpmp + 1.0) * Jppm
    Lam = _safe_sqrt(lam_arg, ok & (lam_arg > 0), xp)
    root_j2p1 = _safe_sqrt(j2 + 1.0, ok, xp)
    bracket = (_safe_div(1.0, root_j2p1, ok, xp)
               + root_j2p1 * (1.0 - _safe_div((J + 3.0) * (Jmpp + 2.0),
                                                2.0 * (j2 + 1.0) * (j3 + 2.0), ok, xp)))
    root = _safe_sqrt(_safe_div(j3 + 2.0, j2 * (j3 + 1.0), ok, xp), ok, xp)
    s_odd = -Lam * Z * inv_eta * root * bracket

    return xp.where(ok, xp.where(odd, s_odd, s_even), 0.0)


def j000_table(L, l1, l2_min: int, l2_max: int, g, *, xp):
    """``w[i, j] = (l1[i], l2_grid[j], L; 0 0 0)``, l2 in [l2_min, l2_max]; ``L`` may be traced."""
    l1c = xp.asarray(l1, dtype=float)[:, None]
    l2c = xp.arange(l2_min, l2_max + 1, dtype=float)[None, :]
    return j000(l1c, l2c, L, g, xp=xp)


def spin2_table(j2, l1, m1: int, m2: int, m3: int, l2_min: int, l2_max: int, g, *, xp):
    """``w[i, j] = (l1[i], j2, l2_grid[j]; m1, m2, m3)``; ``j2`` may be traced.

    ``(m1, m2, m3)`` must be a permutation of ``(0, -2, 2)``; see :func:`canonical_slots`.
    """
    (slot0, slot_m, slot_p), odd_perm = canonical_slots(m1, m2, m3)
    l1c = xp.asarray(l1, dtype=float)[:, None]
    l2c = xp.arange(l2_min, l2_max + 1, dtype=float)[None, :]
    slots = (l1c, j2, l2c)
    s = spin2_canonical(slots[slot0], slots[slot_m], slots[slot_p], g, xp=xp)
    if odd_perm:
        s = s * _parity_sign(l1c + j2 + l2c, xp)
    return s
