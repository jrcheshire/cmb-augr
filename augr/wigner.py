"""Wigner 3j symbols for full-sky CMB lensing coupling (numpy).

  - (l1 l2 L; 0 0 0): ``wigner3j_000_vectorized`` (lookup table from
    ``augr.wigner_closed``) and ``wigner3j_000`` (one symbol, log-gamma Racah
    formula).
  - General (j1 j2 j; m1 m2 m3): Schulten-Gordon three-term recursion, for one
    (j1, j2) pair (``wigner3j_recurse``) or for an array of l1 at fixed j2
    (``wigner3j_vectorized``).

The spin-2 lensing coupling uses m1=-2, m2=0: (l_E, L, l_B; -2, 0, 2), which equals
the (l_B, l_E, L; 2, -2, 0) of Smith et al. (2012) by cyclic symmetry.

References: Schulten & Gordon 1975, J. Math. Phys. 16, 1961; Luscombe & Luban 1998,
Phys. Rev. E 57, 7274 (stability); Edmonds 1957, Angular Momentum in Quantum
Mechanics (Racah formula).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from augr.wigner_closed import g_table, j000_table, p_max_for

# -----------------------------------------------------------------------
# (l1 l2 L; 0 0 0)
# -----------------------------------------------------------------------

def wigner3j_000(l1: int, l2: int, L: int) -> float:
    """(l1 l2 L; 0 0 0) from the Racah formula (Edmonds, p. 125), via log-gamma.

    (j1 j2 j3; 0 0 0) = (-1)^g * g! / [(g-j1)!(g-j2)!(g-j3)!]
                          * sqrt[(2g-2j1)!(2g-2j2)!(2g-2j3)! / (2g+1)!]
    with g = (j1+j2+j3)/2. Zero when j1+j2+j3 is odd or the triangle condition fails.
    """
    s_sum = l1 + l2 + L
    if s_sum % 2 != 0:
        return 0.0
    if abs(l1 - l2) > L or l1 + l2 < L:
        return 0.0

    g = s_sum // 2
    a = g - l1
    b = g - l2
    c = g - L

    log_w = (gammaln(g + 1)
             - gammaln(a + 1) - gammaln(b + 1) - gammaln(c + 1)
             + 0.5 * (gammaln(2 * a + 1) + gammaln(2 * b + 1)
                      + gammaln(2 * c + 1) - gammaln(2 * g + 2)))
    sign = (-1) ** g
    return sign * np.exp(log_w)


def wigner3j_000_vectorized(L: int, l1_arr: np.ndarray,
                            l2_min: int = 0,
                            l2_max: int | None = None
                            ) -> tuple[np.ndarray, np.ndarray]:
    """(l1, l2, L; 0 0 0) for all l1 and a range of l2.

    Returns (l2_grid, w3j) with w3j[i, j] = (l1_arr[i], l2_grid[j], L; 0 0 0), zero where
    the triangle fails or l1+l2+L is odd. ``l2_max`` defaults to max(l1) + L. The symbol
    is fully permutation-symmetric, so the slot order does not matter.
    """
    l1 = np.asarray(l1_arr, dtype=int)
    if l2_max is None:
        l2_max = int(np.max(l1)) + L
    l2_grid = np.arange(l2_min, l2_max + 1, dtype=int)
    if len(l1) == 0 or len(l2_grid) == 0:
        return l2_grid, np.zeros((len(l1), len(l2_grid)))
    g = g_table(p_max_for(int(np.max(l1)), l2_max))
    w = j000_table(float(L), l1.astype(float), l2_min, l2_max, g, xp=np)
    return l2_grid, w


# -----------------------------------------------------------------------
# Schulten-Gordon recursion coefficients
# -----------------------------------------------------------------------

def _sg_a(j, j1, j2, m3):
    """Scalar recursion coefficient a(j); see :func:`_sg_b`."""
    j_f = float(j)
    if j_f == 0:
        return 0.0
    arg = ((j_f**2 - (j1 - j2)**2)
           * ((j1 + j2 + 1)**2 - j_f**2)
           * (j_f**2 - m3**2))
    return np.sqrt(max(arg, 0.0)) / j_f


def _sg_b(j, j1, j2, m1, m2, m3):
    """Scalar recursion coefficient b(j), Schulten & Gordon (1975) Eq. 5.

    Normalized so that a(j) f(j-1) + b(j) f(j) + a(j+1) f(j+1) = 0:

        b(j) = (2j+1) [(m2 - m1) - m3 X / (j(j+1))],  X = j1(j1+1) - j2(j2+1)

    The sign of the m3 term only matters for m3 != 0. Returns 0 at j = 0.
    """
    j_f = float(j)
    denom = j_f * (j_f + 1.0)
    if abs(denom) < 1e-30:
        return 0.0
    return ((2.0 * j_f + 1.0)
            * (-m3 * (j1 * (j1 + 1) - j2 * (j2 + 1))
               - (m1 - m2) * j_f * (j_f + 1.0))
            / denom)


def _sg_a_vec(j, j1_arr, j2, m3):
    """a(j) over an array of j1; j and j2 are scalars."""
    j_f = float(j)
    j2_f = float(j2)
    if j_f == 0:
        return np.zeros_like(j1_arr)
    arg = ((j_f**2 - (j1_arr - j2_f)**2)
           * ((j1_arr + j2_f + 1)**2 - j_f**2)
           * (j_f**2 - m3**2))
    return np.sqrt(np.maximum(arg, 0.0)) / j_f


def _sg_b_vec(j, j1_arr, j2, m1, m2, m3):
    """b(j) over an array of j1; j and j2 are scalars. See :func:`_sg_b`."""
    j_f = float(j)
    j2_f = float(j2)
    denom = j_f * (j_f + 1.0)
    if abs(denom) < 1e-30:
        return np.zeros_like(j1_arr)
    return ((2.0 * j_f + 1.0)
            * (-m3 * (j1_arr * (j1_arr + 1) - j2_f * (j2_f + 1))
               - (m1 - m2) * j_f * (j_f + 1.0))
            / denom)


def wigner3j_recurse(j1: int, j2: int, m1: int, m2: int) -> tuple[np.ndarray, np.ndarray]:
    """(j1, j2, j; m1, m2, m3) for all valid j, with m3 = -(m1+m2).

    Bidirectional Schulten-Gordon recursion matched at the midpoint, normalized by
    sum_j (2j+1) w^2 = 1, with the sign fixed at j_max.

    Returns:
        (j_array, w3j_array), both of shape (n_j,); empty if |m1| > j1 or |m2| > j2.
    """
    m3 = -(m1 + m2)
    # The symbol vanishes for |m_i| > j_i; the recursion does not enforce it.
    if abs(m1) > j1 or abs(m2) > j2:
        return np.array([], dtype=int), np.array([], dtype=float)
    j_min = max(abs(j1 - j2), abs(m3))
    j_max = j1 + j2
    n = j_max - j_min + 1

    if n <= 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    j_vals = np.arange(j_min, j_max + 1)

    if n == 1:
        w = np.array([1.0 / np.sqrt(2.0 * j_min + 1.0)])
        if (-1) ** (j1 - j2 - m3) < 0:
            w = -w
        return j_vals, w

    # Each sweep is stable near its starting end and unstable far from it.

    # Backward recursion
    w_back = np.zeros(n)
    w_back[-1] = 1.0
    j = j_max
    a_j = _sg_a(j, j1, j2, m3)
    b_j = _sg_b(j, j1, j2, m1, m2, m3)
    if abs(a_j) > 1e-30 and n >= 2:
        w_back[-2] = -b_j / a_j
    for idx in range(n - 3, -1, -1):
        j = j_vals[idx + 1]
        a_j = _sg_a(j, j1, j2, m3)
        b_j = _sg_b(j, j1, j2, m1, m2, m3)
        a_jp1 = _sg_a(j + 1, j1, j2, m3)
        if abs(a_j) > 1e-30:
            w_back[idx] = -(b_j * w_back[idx + 1] + a_jp1 * w_back[idx + 2]) / a_j

    # Forward recursion
    w_fwd = np.zeros(n)
    w_fwd[0] = 1.0
    if n >= 2:
        j = j_min
        b_j = _sg_b(j, j1, j2, m1, m2, m3)
        a_jp1 = _sg_a(j + 1, j1, j2, m3)
        if abs(a_jp1) > 1e-30:
            w_fwd[1] = -b_j / a_jp1
    for idx in range(2, n):
        j = j_vals[idx - 1]
        a_j = _sg_a(j, j1, j2, m3)
        b_j = _sg_b(j, j1, j2, m1, m2, m3)
        a_jp1 = _sg_a(j + 1, j1, j2, m3)
        if abs(a_jp1) > 1e-30:
            w_fwd[idx] = -(a_j * w_fwd[idx - 2] + b_j * w_fwd[idx - 1]) / a_jp1

    # --- Match forward and backward via median ratio ---
    # In the middle of the j range both sweeps are proportional to the true 3j; the
    # median rejects points where one has picked up the growing solution.
    ratios = []
    for k in range(max(1, n // 4), min(n - 1, 3 * n // 4)):
        if abs(w_back[k]) > 1e-30 and abs(w_fwd[k]) > 1e-30:
            ratios.append(w_back[k] / w_fwd[k])

    if len(ratios) >= 3:
        scale = float(np.median(ratios))
        mid = n // 2
        w = np.empty(n)
        w[:mid] = w_fwd[:mid] * scale
        w[mid:] = w_back[mid:]
    elif len(ratios) > 0:
        scale = ratios[0]
        mid = n // 2
        w = np.empty(n)
        w[:mid] = w_fwd[:mid] * scale
        w[mid:] = w_back[mid:]
    else:
        w = w_back.copy()

    # --- Normalize: sum_j (2j+1)*w^2 = 1 ---
    norm_sq = np.sum((2.0 * j_vals + 1.0) * w**2)
    if norm_sq > 0:
        w /= np.sqrt(norm_sq)

    # --- Fix sign: w(j_max) has sign (-1)^{j1-j2-m3} ---
    target_sign = (-1) ** (j1 - j2 - m3)
    if w[-1] * target_sign < 0:
        w = -w

    return j_vals, w


def wigner3j_vectorized(j2: int, l1_array: np.ndarray,
                        m1: int = 2, m2: int = -2,
                        l2_min_global: int = 0,
                        l2_max_global: int | None = None
                        ) -> tuple[np.ndarray, np.ndarray]:
    """(l1, j2, l2; m1, m2, m3) for all l1 and valid l2, with m3 = -(m1+m2).

    Backward Schulten-Gordon recursion on l2 (the third slot), run on all l1 at once.
    The result is normalized over the l2 grid, so the grid must cover every row's full
    triangle ``[max(|l1-j2|, |m3|), l1+j2]``: build on a covering grid and slice.

    The closed form ``augr.wigner_closed.spin2_table(xp=np)`` gives the same spin-2
    table but is slower in numpy.

    Args:
        j2:        Second angular momentum, carrying m2.
        l1_array:  First angular momenta, carrying m1, shape (n_l1,).
        m1, m2:    Magnetic quantum numbers.
        l2_min_global: Minimum l2 in the output grid (raised to |m3| if smaller).
        l2_max_global: Maximum l2 in the output grid. Default: max(l1) + j2.

    Returns:
        l2_grid: int array, shape (n_l2,).
        w3j:     shape (n_l1, n_l2); w3j[i, j] = (l1_array[i], j2, l2_grid[j]; m1, m2, m3),
                 zero off the triangle or where |m| exceeds its angular momentum.

    Raises:
        ValueError: if the l2 grid truncates any row's triangle.
    """
    m3 = -(m1 + m2)
    l1 = np.asarray(l1_array, dtype=float)
    n_l1 = len(l1)
    j2_f = float(j2)

    l2_min = max(l2_min_global, abs(m3))
    l2_max = int(np.max(l1)) + j2 if l2_max_global is None else l2_max_global
    n_l2 = l2_max - l2_min + 1

    if n_l2 <= 0 or abs(m2) > j2:
        return (np.arange(l2_min, l2_max + 1, dtype=int),
                np.zeros((n_l1, max(n_l2, 0))))

    # The recursion is seeded at l2 = l1 + j2 and normalized over the grid, so a
    # truncated triangle gives a wrong row, not a clipped one.
    rows = l1[np.abs(m1) <= l1]
    if rows.size:
        need_lo = int(np.min(np.maximum(np.abs(rows - j2_f), abs(m3))))
        need_hi = int(np.max(rows) + j2)
        if l2_min > need_lo or l2_max < need_hi:
            raise ValueError(
                f"wigner3j_vectorized: l2 grid [{l2_min}, {l2_max}] truncates "
                f"the recursion triangle [{need_lo}, {need_hi}] for some row; "
                "the SG normalization would silently return wrong rows. Build "
                "the table on a covering grid and slice, or use the closed form "
                "(augr.wigner_closed.spin2_table).")

    l2_grid = np.arange(l2_min, l2_max + 1, dtype=float)

    # Per-row triangle, plus |m1| <= l1, which the recursion does not enforce.
    l2_lo = np.maximum(np.abs(l1 - j2_f), abs(m3))
    l2_hi = l1 + j2_f
    m1_ok = (np.abs(m1) <= l1)

    mask = ((l2_grid[None, :] >= l2_lo[:, None])
            & (l2_grid[None, :] <= l2_hi[:, None])
            & m1_ok[:, None])

    # --- Backward recursion ---
    # a(j)*w(j-1) + b(j)*w(j) + a(j+1)*w(j+1) = 0 with j = l2.

    w = np.zeros((n_l1, n_l2))
    jmax_idx = np.clip((l2_hi - l2_min).astype(int), 0, n_l2 - 1)

    # Seed at each row's j_max; rows with |m1| > l1 stay zero.
    seed_rows = np.where(m1_ok)[0]
    w[seed_rows, jmax_idx[seed_rows]] = 1.0

    # First backward step: w(j_max-1) = -b(j_max)/a(j_max).
    jmax_m1_idx = np.clip(jmax_idx - 1, 0, n_l2 - 1)
    for i in range(n_l1):
        if not m1_ok[i]:
            continue
        jm = int(l2_hi[i])
        a_val = _sg_a(jm, l1[i], j2_f, m3)
        b_val = _sg_b(jm, l1[i], j2_f, m1, m2, m3)
        if abs(a_val) > 1e-30 and jmax_idx[i] > 0:
            w[i, jmax_m1_idx[i]] = -b_val / a_val

    # General backward sweep
    for idx in range(n_l2 - 3, -1, -1):
        j = l2_grid[idx + 1]
        active = (l2_grid[idx] <= l2_hi - 2) & mask[:, idx]

        if not np.any(active):
            continue

        a_j = _sg_a_vec(j, l1, j2_f, m3)
        b_j = _sg_b_vec(j, l1, j2_f, m1, m2, m3)
        a_jp1 = _sg_a_vec(j + 1.0, l1, j2_f, m3)

        safe_a = np.where(np.abs(a_j) > 1e-30, a_j, 1.0)
        new_val = -(b_j * w[:, idx + 1] + a_jp1 * w[:, idx + 2]) / safe_a
        new_val = np.where(np.abs(a_j) > 1e-30, new_val, 0.0)

        w[:, idx] = np.where(active, new_val, w[:, idx])

    # --- Normalize: sum_j (2j+1)*w^2 = 1 ---
    wt = 2.0 * l2_grid + 1.0
    norm_sq = np.sum(wt[None, :] * w**2, axis=1)
    safe_norm = np.where(norm_sq > 1e-30, np.sqrt(norm_sq), 1.0)
    w /= safe_norm[:, None]

    # --- Fix sign: w at j_max has sign (-1)^{l1-j2-m3} ---
    target_sign = (-1.0) ** (l1 - j2 - m3)
    current_val = w[np.arange(n_l1), jmax_idx]
    needs_flip = (current_val * target_sign) < 0
    w[needs_flip] = -w[needs_flip]

    return l2_grid.astype(int), w
