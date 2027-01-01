"""JAX Wigner-3j tables for differentiable full-sky delensing.

  - ``spin0_body``: (l1 l2 L; 0 0 0).
  - ``spin2_body``: (l1, j2, l2; m1, m2, m3). Permutations of ``(0, -2, 2)`` use the
    closed form of ``augr.wigner_closed`` (Kiddier & Gratton 2026, arXiv:2602.15605);
    other m fall back to the Schulten-Gordon recursion, with the conventions of
    ``augr.wigner``.

The l2 grid bounds are Python ints (they set array shapes); ``L`` / ``j2`` may be
traced, as in ``lax.map``. ``l1_max`` sizes the lookup table and is needed only for a
traced ``l1`` that exceeds ``l2_max`` (see :func:`_concrete_l1_max`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.scipy.special import gammaln

from augr.wigner_closed import (
    canonical_slots,
    g_table,
    j000_table,
    p_max_for,
    spin2_table,
)

_TINY = 1e-30


def _parity_sign(x: jnp.ndarray) -> jnp.ndarray:
    """(-1)^x for integer-valued x, as +-1.0."""
    return jnp.where(jnp.round(x).astype(jnp.int64) % 2 == 0, 1.0, -1.0)


# -----------------------------------------------------------------------
# (l1 l2 L; 0 0 0)
# -----------------------------------------------------------------------

def _concrete_l1_max(l1, l1_max: int | None, l2_max: int) -> int:
    """``max(l1)`` as a Python int, for sizing the ``g`` table.

    Under ``jax.jit`` even a constant ``jnp.arange`` is a tracer; the bound then falls
    back to ``l2_max``, which is sufficient when ``max(l1) <= l2_max``. Pass ``l1_max``
    for a traced ``l1`` on a grid truncated below ``max(l1)``.
    """
    if l1_max is not None:
        return int(l1_max)
    try:
        return int(np.max(np.asarray(l1)))
    except (jax.errors.TracerArrayConversionError,
            jax.errors.ConcretizationTypeError):
        return int(l2_max)


def spin0_body(L_f, l1, l2_min: int, l2_max: int, *,
               l1_max: int | None = None) -> jnp.ndarray:
    """(l1 l2 L; 0 0 0) table for one L, which may be traced.

    Args:
        L_f: Scalar L (concrete or traced).
        l1:  jnp array, shape (n_l1,).
        l2_min, l2_max: Static ints, inclusive.
        l1_max: See :func:`_concrete_l1_max`.

    Returns:
        w, shape (n_l1, l2_max - l2_min + 1).
    """
    g = jnp.asarray(g_table(p_max_for(_concrete_l1_max(l1, l1_max, l2_max), l2_max)))
    return j000_table(L_f, l1, l2_min, l2_max, g, xp=jnp)


def _spin0_body_gammaln(L_f, l1, l2_min: int, l2_max: int) -> jnp.ndarray:
    """``spin0_body`` from the log-gamma Racah formula; reference for the tests."""
    l2_grid = jnp.arange(l2_min, l2_max + 1, dtype=float)   # (n_l2,)
    l1c = l1[:, None]
    l2c = l2_grid[None, :]
    ssum = l1c + l2c + L_f            # (n_l1, n_l2)

    tri = (jnp.abs(l1c - l2c) <= L_f) & (l1c + l2c >= L_f)
    parity = (jnp.round(ssum).astype(jnp.int64) % 2) == 0
    valid = tri & parity

    s = jnp.floor(ssum / 2.0)
    # Clamp so gammaln stays finite on invalid entries, which are masked below.
    a = jnp.maximum(s - l1c, 0.0)
    b = jnp.maximum(s - l2c, 0.0)
    c = jnp.maximum(s - L_f, 0.0)
    s_safe = jnp.maximum(s, 0.0)

    log_w = (gammaln(s_safe + 1.0)
             - gammaln(a + 1.0) - gammaln(b + 1.0) - gammaln(c + 1.0)
             + 0.5 * (gammaln(2.0 * a + 1.0) + gammaln(2.0 * b + 1.0)
                      + gammaln(2.0 * c + 1.0) - gammaln(2.0 * s_safe + 2.0)))
    sign = _parity_sign(s_safe)
    return jnp.where(valid, sign * jnp.exp(log_w), 0.0)


def wigner3j_000_vectorized_jax(L: int, l1_arr,
                                l2_min: int = 0,
                                l2_max: int | None = None,
                                *, l1_max: int | None = None
                                ) -> tuple[np.ndarray, jnp.ndarray]:
    """JAX counterpart of :func:`augr.wigner.wigner3j_000_vectorized`, for concrete ``L``.

    Returns (l2_grid, w3j) with w3j[i, j] = (l1_arr[i], l2_grid[j], L; 0 0 0).
    Use :func:`spin0_body` for a traced ``L``.
    """
    l1 = jnp.asarray(l1_arr, dtype=float)
    if l2_max is None:
        l2_max = int(np.max(np.asarray(l1_arr))) + int(L)
    l2_grid = jnp.arange(l2_min, l2_max + 1, dtype=float)
    w = spin0_body(float(L), l1, l2_min, l2_max, l1_max=l1_max)
    return l2_grid.astype(int), w


# -----------------------------------------------------------------------
# Schulten-Gordon recursion coefficients
# -----------------------------------------------------------------------

def _sg_a_jax(j, j1, j2, m3):
    """a(j) recursion coefficient, elementwise; see ``augr.wigner._sg_b``."""
    arg = ((j ** 2 - (j1 - j2) ** 2)
           * ((j1 + j2 + 1.0) ** 2 - j ** 2)
           * (j ** 2 - m3 ** 2))
    # Double-where: sqrt(maximum(arg, 0)) has a NaN gradient (inf * 0) for arg <= 0,
    # so the argument is substituted before the sqrt.
    ok = (arg > 0.0) & (j != 0.0)
    safe_arg = jnp.where(ok, arg, 1.0)
    safe_j = jnp.where(j == 0.0, 1.0, j)
    return jnp.where(ok, jnp.sqrt(safe_arg) / safe_j, 0.0)


def _sg_b_jax(j, j1, j2, m1, m2, m3):
    """b(j) recursion coefficient, elementwise; see ``augr.wigner._sg_b``."""
    denom = j * (j + 1.0)
    safe_denom = jnp.where(jnp.abs(denom) < _TINY, 1.0, denom)
    b = ((2.0 * j + 1.0)
         * (-m3 * (j1 * (j1 + 1.0) - j2 * (j2 + 1.0))
            - (m1 - m2) * j * (j + 1.0))
         / safe_denom)
    return jnp.where(jnp.abs(denom) < _TINY, 0.0, b)


# -----------------------------------------------------------------------
# (l1, j2, l2; m1, m2, m3) tables
# -----------------------------------------------------------------------

def spin2_body(j2, l1, m1: int, m2: int, m3: int,
               l2_min: int, l2_max: int, *,
               l1_max: int | None = None) -> jnp.ndarray:
    """Table ``(l1[i], j2, l2[j]; m1, m2, m3)`` for one j2, which may be traced.

    Permutations of ``(0, -2, 2)`` use the closed form, which is independent of the l2
    grid extent. Other m use :func:`_spin2_body_sg`, whose grid must cover every row's
    full triangle; this is not checked.

    Args:
        j2: Scalar (concrete or traced).
        l1: jnp array, shape (n_l1,).
        m1, m2, m3, l2_min, l2_max: Static ints, with m3 = -(m1+m2).
        l1_max: See :func:`_concrete_l1_max`.

    Returns:
        w, shape (n_l1, l2_max - l2_min + 1), signed; zero off the triangle and where
        |m| exceeds its angular momentum.
    """
    try:
        canonical_slots(m1, m2, m3)
    except ValueError:
        return _spin2_body_sg(j2, l1, m1, m2, m3, l2_min, l2_max)
    g = jnp.asarray(g_table(p_max_for(_concrete_l1_max(l1, l1_max, l2_max), l2_max)))
    w = spin2_table(j2, l1, m1, m2, m3, l2_min, l2_max, g, xp=jnp)
    return jnp.where(jnp.abs(m2) <= j2, w, 0.0)


def _spin2_body_sg(j2, l1, m1: int, m2: int, m3: int,
                   l2_min: int, l2_max: int) -> jnp.ndarray:
    """:func:`spin2_body` by Schulten-Gordon recursion, for general (m1, m2, m3).

    Backward sweep over l2 as a ``lax.scan``, normalized by sum_j (2j+1) w^2 = 1 over
    the supplied grid (which must cover the full triangle), sign-fixed at ``j_max``.
    """
    n_l1 = l1.shape[0]
    n_l2 = l2_max - l2_min + 1
    l2_grid = jnp.arange(l2_min, l2_max + 1, dtype=float)   # (n_l2,)
    rows = jnp.arange(n_l1)

    l2_hi = l1 + j2
    m1_ok = jnp.abs(m1) <= l1
    mask = ((l2_grid[None, :] >= jnp.maximum(jnp.abs(l1 - j2), abs(m3))[:, None])
            & (l2_grid[None, :] <= l2_hi[:, None])
            & m1_ok[:, None])                              # (n_l1, n_l2)

    jmax_idx = jnp.clip((l2_hi - l2_min).astype(int), 0, n_l2 - 1)

    # --- Seeds: the first backward step (at jmax-1), then the unit seed at j_max,
    #     in that order so the unit seed wins when jmax_idx == 0. ---
    a_jmax = _sg_a_jax(l2_hi, l1, j2, m3)
    b_jmax = _sg_b_jax(l2_hi, l1, j2, m1, m2, m3)
    safe_a_jmax = jnp.where(jnp.abs(a_jmax) > _TINY, a_jmax, 1.0)
    first = jnp.where((jnp.abs(a_jmax) > _TINY) & m1_ok,
                      -b_jmax / safe_a_jmax, 0.0)
    jmax_m1_idx = jnp.clip(jmax_idx - 1, 0, n_l2 - 1)

    w_seed = jnp.zeros((n_l1, n_l2))
    w_seed = w_seed.at[rows, jmax_m1_idx].set(first)
    w_seed = w_seed.at[rows, jmax_idx].set(jnp.where(m1_ok, 1.0, 0.0))

    # --- Backward scan over idx = n_l2-3 .. 0, carrying (w_{idx+1}, w_{idx+2}). ---
    if n_l2 >= 3:
        idxs = jnp.arange(n_l2 - 3, -1, -1)
        j_step = l2_grid[idxs + 1]
        l2_at = l2_grid[idxs]
        mask_cols = mask[:, idxs].T                        # (n_steps, n_l1)
        wseed_cols = w_seed[:, idxs].T                     # (n_steps, n_l1)

        def body(carry, x):
            w1, w2 = carry
            j, l2i, mcol, wscol = x
            a_j = _sg_a_jax(j, l1, j2, m3)
            b_j = _sg_b_jax(j, l1, j2, m1, m2, m3)
            a_jp1 = _sg_a_jax(j + 1.0, l1, j2, m3)
            safe_a = jnp.where(jnp.abs(a_j) > _TINY, a_j, 1.0)
            rec = -(b_j * w1 + a_jp1 * w2) / safe_a
            rec = jnp.where(jnp.abs(a_j) > _TINY, rec, 0.0)
            active = (l2i <= (l2_hi - 2.0)) & mcol
            w_idx = jnp.where(active, rec, wscol)
            return (w_idx, w1), w_idx

        init = (w_seed[:, n_l2 - 2], w_seed[:, n_l2 - 1])
        _, w_cols = lax.scan(body, init, (j_step, l2_at, mask_cols, wseed_cols))
        w_low = w_cols[::-1].T          # ascending idx, (n_l1, n_l2-2)
        w_full = jnp.concatenate([w_low, w_seed[:, n_l2 - 2:n_l2]], axis=1)
    else:
        w_full = w_seed

    # --- Normalize: sum_j (2j+1) w^2 = 1 per row. ---
    wt = 2.0 * l2_grid + 1.0
    norm_sq = jnp.sum(wt[None, :] * w_full ** 2, axis=1)
    # A single where: its gradient is NaN for all-zero rows (|m1| > l1), which is
    # harmless because j2 and l1 are multipole indices. A table that depends on a
    # differentiated parameter would need the double-where of _sg_a_jax here.
    safe_norm = jnp.where(norm_sq > _TINY, jnp.sqrt(norm_sq), 1.0)
    w_full = w_full / safe_norm[:, None]

    # --- Sign fix: w at j_max has sign (-1)^{l1-j2-m3}. ---
    target_sign = _parity_sign(l1 - j2 - m3)
    current_val = w_full[rows, jmax_idx]
    needs_flip = (current_val * target_sign) < 0
    w_full = jnp.where(needs_flip[:, None], -w_full, w_full)

    # The symbol vanishes for |m2| > j2, which the recursion does not enforce.
    return jnp.where(jnp.abs(m2) <= j2, w_full, 0.0)


def wigner3j_vectorized_jax(j2: int, l1_array,
                            m1: int = 2, m2: int = -2,
                            l2_min_global: int = 0,
                            l2_max_global: int | None = None,
                            *, l1_max: int | None = None
                            ) -> tuple[np.ndarray, jnp.ndarray]:
    """JAX counterpart of :func:`augr.wigner.wigner3j_vectorized`, for concrete ``j2``.

    Returns (l2_grid, w3j) with w3j[i, j] = (l1_array[i], j2, l2_grid[j]; m1, m2, m3).
    Use :func:`spin2_body` for a traced ``j2``; its grid rules apply here.
    """
    m3 = -(m1 + m2)
    l1 = jnp.asarray(l1_array, dtype=float)
    n_l1 = l1.shape[0]

    l2_min = max(l2_min_global, abs(m3))
    l2_max = (int(np.max(np.asarray(l1_array))) + int(j2)
              if l2_max_global is None else l2_max_global)
    n_l2 = l2_max - l2_min + 1

    if n_l2 <= 0 or abs(m2) > j2:
        return (np.arange(l2_min, l2_max + 1, dtype=int),
                jnp.zeros((n_l1, max(n_l2, 0))))

    w_full = spin2_body(float(j2), l1, m1, m2, m3, l2_min, l2_max, l1_max=l1_max)
    l2_grid = jnp.arange(l2_min, l2_max + 1, dtype=float)
    return l2_grid.astype(int), w_full
