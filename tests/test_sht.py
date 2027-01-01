"""Tests of augr.sht: synthesis and analysis against healpy, the adjoint identity, the
``custom_vjp`` gradients against finite differences, jht against ducc, and the memory of
jht gradients. The module needs ducc0 and jht.
"""

from __future__ import annotations

import os
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ducc0")

import healpy as hp

import augr.sht as sht_mod
from augr.sht import (
    _ell_index,
    _ell_of_alm,
    _m_of_alm,
    _resolve_nthreads,
    adjoint_synthesis,
    alm_size,
    almxfl,
    band_limit,
    check_band_limit,
    get_sht_backend,
    map2alm,
    set_sht_backend,
    sht_backend,
    synthesis,
    synthesis_pol,
)

NSIDE = 16
LMAX = 2 * NSIDE
NLM = alm_size(LMAX)
NPIX = 12 * NSIDE * NSIDE


def _random_alm(seed: int, ncomp: int = 1) -> np.ndarray:
    """Random complex alm with imag(m=0)=0 (physical real-sky alms)."""
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((ncomp, NLM)) + 1j * rng.standard_normal((ncomp, NLM))).astype(
        np.complex128
    )
    m0 = _m_of_alm(LMAX) == 0
    a[:, m0] = a[:, m0].real
    return a


# --- forward synthesis vs healpy -------------------------------------------


def test_synthesis_spin0_matches_healpy() -> None:
    alm = _random_alm(seed=0, ncomp=1)
    out = np.asarray(synthesis(alm, 0, LMAX, NSIDE))[0]
    ref = hp.alm2map(alm[0].copy(), NSIDE, lmax=LMAX)
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("lmax", [0, 1, 2, 7, LMAX, 97])
def test_ell_index_matches_healpy(lmax: int) -> None:
    ref = hp.Alm.getlm(lmax)[0]
    np.testing.assert_array_equal(np.asarray(_ell_index(lmax)), ref)
    np.testing.assert_array_equal(_ell_of_alm(lmax), ref)


def test_almxfl_matches_healpy_and_folds_no_window_table() -> None:
    """almxfl equals healpy.almxfl eagerly and under jit/vmap over NumPy windows, and the
    compiled graph holds no (n_windows, Nlm) constant: the in-trace ℓ index keeps XLA from
    folding ``window[ell]`` into a table."""
    rng = np.random.default_rng(11)
    alm = _random_alm(seed=12)[0]
    windows = rng.standard_normal((3, LMAX + 1))  # NumPy, as nilc.needlet_bands returns
    ref = np.stack([hp.almxfl(alm.copy(), w) for w in windows])
    np.testing.assert_allclose(np.asarray(almxfl(alm, windows[0], LMAX)), ref[0], rtol=1e-15, atol=0)

    fn = jax.jit(lambda a: jax.vmap(lambda w: almxfl(a, w, LMAX))(windows))
    np.testing.assert_allclose(np.asarray(fn(jnp.asarray(alm))), ref, rtol=1e-15, atol=0)
    import re

    hlo = fn.lower(jnp.asarray(alm)).compile().as_text().replace(" ", "")
    assert not re.search(rf"\[3,{NLM}\](\{{[^}}]*\}})?constant\(", hlo)


def test_synthesis_pol_matches_healpy() -> None:
    aT = _random_alm(seed=1)[0]
    aE = _random_alm(seed=2)[0]
    aB = _random_alm(seed=3)[0]
    T, Q, U = (np.asarray(x) for x in synthesis_pol(aT, aE, aB, lmax=LMAX, nside=NSIDE))
    T_ref, Q_ref, U_ref = hp.alm2map([aT.copy(), aE.copy(), aB.copy()], NSIDE, lmax=LMAX, pol=True)
    np.testing.assert_allclose(T, T_ref, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(U, U_ref, rtol=1e-8, atol=1e-9)


# --- adjoint identity (raw kernels, no AD) ---------------------------------


def test_adjoint_synthesis_is_math_adjoint() -> None:
    """<Y a, m>_pix == <a, Yᵀ m>_alm with triangular inner product (m>0 doubled)."""
    alm = _random_alm(seed=4, ncomp=1)
    rng = np.random.default_rng(5)
    m = rng.standard_normal((1, NPIX)).astype(np.float64)

    lhs = float(np.sum(np.asarray(synthesis(alm, 0, LMAX, NSIDE)) * m))

    adj = np.asarray(adjoint_synthesis(m, 0, LMAX, NSIDE))
    m_is0 = _m_of_alm(LMAX) == 0
    w = np.where(m_is0, 1.0, 2.0)
    rhs = float(np.sum(w * np.real(np.conj(alm[0]) * adj[0])))

    np.testing.assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-10)


# --- custom_vjp gradient vs finite difference ------------------------------


def test_synthesis_vjp_matches_fd() -> None:
    """jax.grad through synthesis equals the central difference, which is exact because
    loss(t) is quadratic in t. Checks the 2·conj VJP convention at m>0."""
    alm0 = _random_alm(seed=6, ncomp=1)
    da = _random_alm(seed=7, ncomp=1)

    def loss_jax(t):
        m = synthesis(alm0 + t * da, 0, LMAX, NSIDE)
        return (m**2).sum()

    g = float(jax.grad(loss_jax)(0.0))
    eps = 1e-3
    fd = float((loss_jax(eps) - loss_jax(-eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


def test_synthesis_jit_clean() -> None:
    """synthesis under jit equals the eager result to 1e-12."""
    alm = _random_alm(seed=8, ncomp=1)
    out_eager = np.asarray(synthesis(alm, 0, LMAX, NSIDE))
    out_jit = np.asarray(jax.jit(lambda a: synthesis(a, 0, LMAX, NSIDE))(alm))
    np.testing.assert_allclose(out_jit, out_eager, rtol=1e-12, atol=1e-13)


# --- map2alm (Jacobi-iteration analysis) -----------------------------------


def _physical_alm(seed: int, ncomp: int, min_ell: int) -> np.ndarray:
    """Random alm with imag(m=0)=0 and modes below ``min_ell`` zeroed.

    Spin-s transforms ignore alm with ℓ < s, so a round trip cannot recover them.
    """
    a = _random_alm(seed, ncomp=ncomp)
    a[:, _ell_of_alm(LMAX) < min_ell] = 0.0
    return a


def test_map2alm_spin0_matches_healpy() -> None:
    """map2alm(n_iter=3) reproduces healpy.map2alm(iter=3, use_weights=False) to 1e-10."""
    alm = _physical_alm(seed=10, ncomp=1, min_ell=0)
    m = synthesis(alm, 0, LMAX, NSIDE)
    rec = np.asarray(map2alm(m, 0, LMAX, NSIDE, n_iter=3))[0]
    ref = hp.map2alm(np.asarray(m)[0].copy(), lmax=LMAX, iter=3, use_weights=False)
    np.testing.assert_allclose(rec, ref, rtol=1e-10, atol=1e-12)


def test_map2alm_recovers_bandlimited_spin0() -> None:
    """map2alm inverts synthesis on a band-limited map."""
    alm = _physical_alm(seed=11, ncomp=1, min_ell=0)
    m = synthesis(alm, 0, LMAX, NSIDE)
    rec = np.asarray(map2alm(m, 0, LMAX, NSIDE, n_iter=5))
    # measured 8e-7
    relerr = np.max(np.abs(rec - alm)) / np.max(np.abs(alm))
    assert relerr < 5e-6


def test_map2alm_recovers_bandlimited_spin2() -> None:
    """Spin-2 round-trip recovers E/B for a physical (ℓ>=2) band-limited field."""
    alm = _physical_alm(seed=12, ncomp=2, min_ell=2)
    qu = synthesis(alm, 2, LMAX, NSIDE)
    rec = np.asarray(map2alm(qu, 2, LMAX, NSIDE, n_iter=5))
    # measured 4e-7
    relerr = np.max(np.abs(rec - alm)) / np.max(np.abs(alm))
    assert relerr < 5e-6


def test_map2alm_vjp_matches_fd() -> None:
    """jax.grad through the iterative map2alm matches finite differences."""
    m0 = np.asarray(synthesis(_physical_alm(seed=13, ncomp=1, min_ell=0), 0, LMAX, NSIDE))
    dm = np.asarray(synthesis(_physical_alm(seed=14, ncomp=1, min_ell=0), 0, LMAX, NSIDE))

    def loss(t):
        alm = map2alm(jnp.asarray(m0) + t * jnp.asarray(dm), 0, LMAX, NSIDE, n_iter=3)
        return (jnp.abs(alm) ** 2).sum()

    g = float(jax.grad(loss)(0.0))
    eps = 1e-3
    fd = float((loss(eps) - loss(-eps)) / (2 * eps))
    np.testing.assert_allclose(g, fd, rtol=1e-6, atol=1e-8)


# --- band-limit ↔ nside coupling -------------------------------------------


def test_band_limit_default_is_conservative() -> None:
    """band_limit returns factor·nside, with factor = 2 by default."""
    assert band_limit(128) == 256
    assert band_limit(256) == 512
    assert band_limit(128, factor=3.0) == 384


def test_check_band_limit_warns_past_grid_limit() -> None:
    """check_band_limit warns only above the HEALPix grid limit 3·nside − 1."""
    import warnings as _w

    nside = 128
    with _w.catch_warnings():
        _w.simplefilter("error")
        check_band_limit(band_limit(nside), nside)
        check_band_limit(3 * nside - 1, nside)
    with pytest.warns(UserWarning, match="grid limit"):
        check_band_limit(3 * nside, nside)


# --- ducc thread-count resolution ------------------------------------------


def test_resolve_nthreads_env_and_explicit(monkeypatch) -> None:
    """Explicit nthreads>0 wins; nthreads=0 falls back to AUGR_SHT_NTHREADS (default 0)."""
    monkeypatch.delenv("AUGR_SHT_NTHREADS", raising=False)
    assert _resolve_nthreads(0) == 0  # ducc: all threads
    assert _resolve_nthreads(4) == 4
    monkeypatch.setenv("AUGR_SHT_NTHREADS", "8")
    assert _resolve_nthreads(0) == 8
    assert _resolve_nthreads(2) == 2


def test_synthesis_result_invariant_to_thread_count(monkeypatch) -> None:
    """AUGR_SHT_NTHREADS changes only the ducc thread count, not the result."""
    alm = _random_alm(seed=20, ncomp=1)
    monkeypatch.delenv("AUGR_SHT_NTHREADS", raising=False)
    out0 = np.asarray(synthesis(alm, 0, LMAX, NSIDE))
    monkeypatch.setenv("AUGR_SHT_NTHREADS", "1")
    out1 = np.asarray(synthesis(alm, 0, LMAX, NSIDE))
    np.testing.assert_allclose(out0, out1, rtol=1e-12, atol=1e-13)


# --- backend switch: jht vs ducc parity ------------------------------------

jht = pytest.importorskip("jht")

# jht is validated for lmax <= 1.5*nside, so the parity config sits at that limit.
_NS_P = 64
_LMAX_P = 96
_NLM_P = alm_size(_LMAX_P)


def _random_alm_p(seed: int, ncomp: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((ncomp, _NLM_P)) + 1j * rng.standard_normal((ncomp, _NLM_P))).astype(
        np.complex128
    )
    m0 = _m_of_alm(_LMAX_P) == 0
    a[:, m0] = a[:, m0].real
    return a


class TestBackendSelector:
    @pytest.mark.skipif("AUGR_SHT_BACKEND" in os.environ, reason="backend set by the environment")
    def test_default_is_jht_and_needs_no_ducc(self) -> None:
        """Transforms run on jht by default, with ducc0 not installed."""
        assert get_sht_backend() == "jht"
        alm = jnp.zeros((1, alm_size(16)), dtype=complex).at[0, 0].set(1.0)
        with mock.patch.dict("sys.modules", {"ducc0": None}):
            m = synthesis(alm, 0, 16, 16)
            with pytest.raises(ImportError, match="ducc0"), sht_backend("ducc"):
                pass
        assert get_sht_backend() == "jht"
        np.testing.assert_allclose(np.asarray(m), 1.0 / np.sqrt(4.0 * np.pi), rtol=1e-13)

    def test_plain_jax_jht_is_not_compiled(self) -> None:
        before = jht.get_backend()
        try:
            jht.set_backend("jax")
            assert not sht_mod.jht_runs_compiled_on_cpu()
        finally:
            jht.set_backend(before)

    def test_context_manager_restores(self) -> None:
        start = get_sht_backend()
        other = "jht" if start == "ducc" else "ducc"
        with sht_backend(other):
            assert get_sht_backend() == other
        assert get_sht_backend() == start

    def test_invalid_backend_raises_and_leaves_state(self) -> None:
        start = get_sht_backend()
        with pytest.raises(ValueError, match="unknown SHT backend"):
            set_sht_backend("s2fft")
        assert get_sht_backend() == start


class TestBackendParity:
    """The jht backend matches ducc in values, gradients and conventions (alm packing,
    spin-2 (E,B)->(Q,U) sign, normalization)."""

    @staticmethod
    def _both(fn):
        with sht_backend("ducc"):
            d = np.asarray(fn())
        with sht_backend("jht"):
            j = np.asarray(fn())
        return d, j

    def test_synthesis_spin0(self) -> None:
        alm = jnp.asarray(_random_alm_p(seed=0, ncomp=1))
        d, j = self._both(lambda: synthesis(alm, 0, _LMAX_P, _NS_P))
        np.testing.assert_allclose(j, d, rtol=1e-10, atol=1e-12)

    def test_synthesis_spin2(self) -> None:
        alm = jnp.asarray(_random_alm_p(seed=1, ncomp=2))
        d, j = self._both(lambda: synthesis(alm, 2, _LMAX_P, _NS_P))
        # Measured 4e-12 absolute on maps of magnitude ~50; the relative error is large
        # only at pixels near zero, which atol covers.
        np.testing.assert_allclose(j, d, rtol=1e-7, atol=1e-9)

    def test_adjoint_spin0(self) -> None:
        m = jnp.asarray(np.random.default_rng(5).standard_normal((1, 12 * _NS_P**2)))
        d, j = self._both(lambda: adjoint_synthesis(m, 0, _LMAX_P, _NS_P))
        np.testing.assert_allclose(j, d, rtol=1e-10, atol=1e-12)

    def test_adjoint_spin2(self) -> None:
        m = jnp.asarray(np.random.default_rng(6).standard_normal((2, 12 * _NS_P**2)))
        d, j = self._both(lambda: adjoint_synthesis(m, 2, _LMAX_P, _NS_P))
        np.testing.assert_allclose(j, d, rtol=1e-10, atol=1e-12)

    def test_map2alm_inherits_backend(self) -> None:
        """map2alm, which composes synthesis and its adjoint, follows the selected backend;
        the two agree to 1e-10."""
        alm = jnp.asarray(_random_alm_p(seed=2, ncomp=2))

        def _recover(backend):
            with sht_backend(backend):
                mp = synthesis(alm, 2, _LMAX_P, _NS_P)
                return np.asarray(map2alm(mp, 2, _LMAX_P, _NS_P, n_iter=3))

        np.testing.assert_allclose(_recover("jht"), _recover("ducc"), rtol=1e-10, atol=1e-12)

    def test_grad_parity_through_real_roundtrip(self) -> None:
        """The gradient through map->alm->map on a real map matches between backends."""
        m = jnp.asarray(np.random.default_rng(8).standard_normal((2, 12 * _NS_P**2)))

        def scalar(x, backend):
            with sht_backend(backend):
                alm = map2alm(x, 2, _LMAX_P, _NS_P, n_iter=3)
                return jnp.sum(synthesis(alm, 2, _LMAX_P, _NS_P) ** 2)

        g_d = jax.grad(lambda x: scalar(x, "ducc"))(m)
        g_j = jax.grad(lambda x: scalar(x, "jht"))(m)
        np.testing.assert_allclose(np.asarray(g_j), np.asarray(g_d), rtol=1e-7, atol=1e-9)


    def test_grad_parity_free_complex_alm(self) -> None:
        """The gradient in a free complex alm agrees on every component, and its imaginary
        part at m=0 is zero on both backends.

        The input must have real m=0: jht's spin-2 synthesis uses Im(alm[m=0]) and ducc
        ignores it, so the forwards differ otherwise."""
        a = jnp.asarray(_random_alm_p(seed=9, ncomp=2))

        def scalar(x, backend):
            with sht_backend(backend):
                mp = synthesis(x, 2, _LMAX_P, _NS_P)
                return jnp.sum(mp**2) + jnp.sum(adjoint_synthesis(mp, 2, _LMAX_P, _NS_P).real)

        g_d = np.asarray(jax.grad(lambda x: scalar(x, "ducc"))(a))
        g_j = np.asarray(jax.grad(lambda x: scalar(x, "jht"))(a))
        np.testing.assert_allclose(g_j, g_d, rtol=1e-7, atol=1e-9)
        m0 = _m_of_alm(_LMAX_P) == 0
        assert np.all(g_j[:, m0].imag == 0.0) and np.all(g_d[:, m0].imag == 0.0)


# --- jht memory: no (lmax+1, lmax+1, 2 nside) table in the gradient graph --------
#
# jht's Legendre recursion is a lax.scan over l. Two mechanisms would retain one complex
# (lmax+1, lmax+1, 2*nside) table per transform (memory ~ nside^3):
#   1. reverse-mode AD through the scan stores each iteration's residuals; augr's
#      custom_vjp avoids it;
#   2. under grad of a lax.scan over sims, JAX partial-evaluates the body and hoists the
#      recursion, which depends only on the grid, out of the loop as a stacked table; a
#      save-nothing checkpoint per kernel (sht._opaque) avoids it. jaxht >= 0.3.0 also
#      checkpoints its kernels, so the second test does not isolate augr's checkpoint.

_NS_G, _LMAX_G, _NSIM_G = 16, 24, 4


def _table_count(fn, *args) -> int:
    """Distinct HLO values shaped (lmax+1, lmax+1, 2 nside) in the compiled graph."""
    import re

    pat = re.compile(rf"(c128|f64)\[{_LMAX_G + 1},{_LMAX_G + 1},{2 * _NS_G}\]")
    txt = jax.jit(fn).lower(*args).compile().as_text()
    names = set()
    for line in txt.splitlines():
        if pat.search(line):
            m = re.match(r"\s*%?([A-Za-z_0-9.-]+) =", line)
            if m:
                names.add(m.group(1))
    return len(names)


def _alms_g(n: int) -> jnp.ndarray:
    rng = np.random.default_rng(3)
    nlm = alm_size(_LMAX_G)
    return jnp.asarray(rng.standard_normal((n, 2, nlm)) + 1j * rng.standard_normal((n, 2, nlm)))


def test_jht_grad_through_synthesis_keeps_no_recursion_tape() -> None:
    """Mechanism 1: the gradient in the alm stores no per-l recursion table."""
    with sht_backend("jht"):
        loss = lambda a: jnp.sum(synthesis(a, 2, _LMAX_G, _NS_G) ** 2)  # noqa: E731
        assert _table_count(lambda a: jax.grad(loss)(a), _alms_g(1)[0]) == 0


def test_jht_synthesis_in_sim_scan_hoists_no_recursion_table() -> None:
    """Mechanism 2: the gradient through lax.map over sims hoists no stacked recursion.

    The parameter enters after the transform, as for a per-sim sky that does not depend on
    the design; that is the case JAX would hoist."""
    with sht_backend("jht"):

        def loss(s, A):
            return jnp.sum(
                jax.lax.map(lambda a: jnp.sum((synthesis(a, 2, _LMAX_G, _NS_G) * s) ** 2), A)
            )

        assert _table_count(lambda s, A: jax.grad(loss)(s, A), 1.0, _alms_g(_NSIM_G)) == 0
