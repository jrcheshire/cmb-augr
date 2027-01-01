"""Gate for the public geometry-agnostic GNILC core (augr.gnilc, no [compsep] extra).

The core — ``gnilc_fg_estimator`` / ``aic_dimension`` / ``matsqrt_pair`` — consumes only
channel-space covariance matrices, so unlike test_gnilc.py this file is NOT gated on
ducc0: it locks that other-geometry consumers (flat-sky patch pipelines) can import and
drive the core without the SHT stack installed.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from augr.gnilc import (
    AIC_CUTOFF,
    _smooth_projector,
    _top_projector,
    aic_dimension,
    gnilc_fg_estimator,
    matsqrt_pair,
)


def _fg_covariances(seed: int, n: int = 5, k: int = 2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    cov_n = a @ a.T + n * np.eye(n)  # random PD nuisance (CMB+noise)
    fdirs = rng.normal(size=(n, k))
    cov_t = cov_n + fdirs @ np.diag([200.0, 80.0]) @ fdirs.T  # + k strong FG modes
    return jnp.asarray(cov_t), jnp.asarray(cov_n), fdirs


def test_public_estimator_recovers_fg_dim_and_projects() -> None:
    """AIC recovers the injected FG dimension; W is the C_n^{1/2}-projector onto it."""
    cov_t, cov_n, fdirs = _fg_covariances(0)
    w, m = gnilc_fg_estimator(cov_t, cov_n, m_bias=0)
    w = np.asarray(w)
    assert int(m) == fdirs.shape[1]
    np.testing.assert_allclose(w @ w, w, atol=1e-8)  # idempotent (oblique projector)
    f = fdirs[:, 0]
    np.testing.assert_allclose(w @ f, f, rtol=1e-6, atol=1e-8)


def test_public_estimator_batches_over_leading_dim() -> None:
    cov_t0, cov_n0, _ = _fg_covariances(0)
    cov_t1, cov_n1, _ = _fg_covariances(3)
    w_b, m_b = gnilc_fg_estimator(
        jnp.stack([cov_t0, cov_t1]), jnp.stack([cov_n0, cov_n1]), m_bias=0
    )
    w0, m0 = gnilc_fg_estimator(cov_t0, cov_n0, m_bias=0)
    assert w_b.shape == (2, 5, 5) and m_b.shape == (2,)
    np.testing.assert_allclose(np.asarray(w_b[0]), np.asarray(w0), atol=1e-12)
    assert int(m_b[0]) == int(m0)


def test_aic_dimension_counts_super_unity_eigenvalues() -> None:
    """Nuisance eigenvalues sit at 1 (zero AIC cost); strong FG modes are counted."""
    lam_desc = jnp.asarray([50.0, 20.0, 1.0, 1.0, 1.0])
    assert int(aic_dimension(lam_desc)) == 2


def test_aic_dimension_ignores_sub_unity_eigenvalues() -> None:
    """λ < 1 = nuisance over-modeled in that direction (e.g. a regularization floor
    against a rank-deficient noiseless total): no foreground content — must not be
    penalized into the subspace via −ln λ (pre-clamp this saturated m = n and W
    degenerated to the identity)."""
    lam_desc = jnp.asarray([50.0, 20.0, 1.0, 1e-8, 1e-12])
    assert int(aic_dimension(lam_desc)) == 2


def test_estimator_rank_deficient_total_does_not_saturate() -> None:
    """k FG modes + rank-1 nuisance + floor, total rank < n: m stays k, W != I."""
    rng = np.random.default_rng(5)
    n, k = 4, 2
    ones = np.ones((n, 1))
    cov_n = 10.0 * (ones @ ones.T) + 1e-5 * np.eye(n)  # rank-1 CMB + tiny floor
    fdirs = rng.normal(size=(n, k))
    cov_t = 10.0 * (ones @ ones.T) + fdirs @ np.diag([200.0, 80.0]) @ fdirs.T  # rank 3 of 4
    w, m = gnilc_fg_estimator(jnp.asarray(cov_t), jnp.asarray(cov_n), m_bias=0)
    assert int(m) == k
    assert not np.allclose(np.asarray(w), np.eye(n), atol=1e-3)


def test_matsqrt_pair_roundtrip() -> None:
    rng = np.random.default_rng(7)
    a = rng.normal(size=(4, 4))
    cov = jnp.asarray(a @ a.T + 4 * np.eye(4))
    half, ihalf = matsqrt_pair(cov)
    np.testing.assert_allclose(np.asarray(half @ half), np.asarray(cov), atol=1e-10)
    np.testing.assert_allclose(np.asarray(half @ ihalf), np.eye(4), atol=1e-10)


# --- mode selection and exact derivatives ------------------------------------


def _with_eigenvalues(lam, seed=0):
    """Symmetric matrix with the given eigenvalues and a random eigenbasis."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(lam), len(lam))))
    return (q * np.asarray(lam)) @ q.T


def _jvp_vs_fd(f, mat, h=1e-5, seed=1):
    """(exact, central FD) derivative of ``f`` at ``mat`` along a random symmetric direction."""
    d = np.random.default_rng(seed).normal(size=mat.shape)
    d = jnp.asarray(d + d.T)
    mat = jnp.asarray(mat)
    exact = jax.jvp(f, (mat,), (d,))[1]
    return np.asarray(exact), np.asarray((f(mat + h * d) - f(mat - h * d)) / (2 * h))


def test_aic_is_a_fixed_eigenvalue_cutoff():
    lam = np.sort(np.exp(np.random.default_rng(0).normal(1.0, 1.5, size=(5000, 8))))[:, ::-1]
    m = np.asarray(aic_dimension(jnp.asarray(lam)))
    assert np.array_equal(m, (lam > AIC_CUTOFF).sum(axis=1))
    assert AIC_CUTOFF - np.log(AIC_CUTOFF) - 1.0 == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("lam", [(0.5, 1.0, 2.0, 7.0), (1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 3.0, 3.0)])
def test_matsqrt_pair_derivative(lam):
    """Exact, including at repeated eigenvalues, where differentiating eigh gives NaN."""
    for k in (0, 1):
        exact, fd = _jvp_vs_fd(lambda c, k=k: matsqrt_pair(c)[k], _with_eigenvalues(lam))
        np.testing.assert_allclose(exact, fd, atol=1e-8)


@pytest.mark.parametrize(
    "lam", [(0.9, 1.1, 1.3, 9.0), (1.0, 1.0, 1.0, 1.0), (1.2, 1.2, 1.2 + 1e-7, 40.0)]
)
def test_smooth_projector_derivative(lam):
    """Exact for separated, repeated and nearly repeated eigenvalues at the cutoff."""
    exact, fd = _jvp_vs_fd(lambda m: _smooth_projector(m, 1.2, 0.1), _with_eigenvalues(lam))
    np.testing.assert_allclose(exact, fd, atol=1e-6)


def test_smooth_projector_tends_to_the_hard_one():
    mat = jnp.asarray(_with_eigenvalues((0.9, 1.0, 1.6, 9.0)))
    hard = _top_projector(mat, jnp.asarray(2))
    np.testing.assert_allclose(_smooth_projector(mat, 1.2, 0.005), hard, atol=1e-12)


def test_top_projector_derivative_ignores_gaps_within_a_subspace():
    """Repeated eigenvalues on either side of the cut do not enter the derivative."""
    exact, fd = _jvp_vs_fd(
        lambda m: _top_projector(m, jnp.asarray(2)), _with_eigenvalues((1.0, 1.0, 5.0, 5.0))
    )
    np.testing.assert_allclose(exact, fd, atol=1e-8)


def test_smooth_estimator_batches_and_rejects_bad_selection():
    cov_n = np.stack([_with_eigenvalues((0.5, 1.0, 1.5, 2.0), s) for s in range(3)])
    v = np.random.default_rng(3).normal(size=(3, 4, 1))
    cov_t = cov_n + 20.0 * v @ v.swapaxes(-1, -2)
    w, m = gnilc_fg_estimator(jnp.asarray(cov_t), jnp.asarray(cov_n), selection="smooth")
    for i in range(3):
        wi, mi = gnilc_fg_estimator(
            jnp.asarray(cov_t[i]), jnp.asarray(cov_n[i]), selection="smooth"
        )
        np.testing.assert_allclose(w[i], wi, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(m[i], mi, rtol=1e-10)
    with pytest.raises(ValueError, match="selection must be"):
        gnilc_fg_estimator(jnp.asarray(cov_t), jnp.asarray(cov_n), selection="soft")
