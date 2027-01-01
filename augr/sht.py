"""sht.py: differentiable HEALPix spherical-harmonic transforms, on ducc0 or jht.

Spin-0 (T) and spin-2 (E/B ↔ Q/U) transforms on the RING grid, traceable and reverse-mode
differentiable: :func:`synthesis`, :func:`adjoint_synthesis`, :func:`map2alm`,
:func:`synthesis_pol`. Alm are in healpy triangular packing. Q/U have the HEALPix-internal
sign; negate U for IAU.

Backends
--------
The default is jht on a GPU or TPU, and on a CPU where its compiled kernels are installed; ducc
otherwise. The choice is made at import. Override it with the ``AUGR_SHT_BACKEND`` environment variable, :func:`set_sht_backend` or the
:func:`sht_backend` context manager.

* ``ducc`` (``ducc0``, the ``[compsep]`` extra): a host callback (``jax.pure_callback``), so the
  transform always runs on the CPU. Accurate up to ``lmax ≈ 3·nside − 1``.
* ``jht`` (``jaxht``, the ``[masking]`` extra): JAX primitives with compiled kernels for CPU and
  GPU. Without the kernels it runs as plain JAX, which is slow on a CPU. Agrees with ducc to
  fp64 on synthesis and adjoint. Validated for ``lmax <= 1.5·nside``; jht warns above that.

``compiled.memory_analysis()`` does not see ducc's working memory, which is allocated inside the
callback. Size GPU memory on the jht backend.

Derivatives
-----------
Each transform's VJP is one call to its transpose, with no stored residuals. For a real sky in
triangular packing the JAX cotangents need two corrections: the backends return the Hermitian
adjoint ``Yᴴ``, hence a ``conj``, and ``m > 0`` modes stand for ``±m``, hence a factor 2:

    VJP of synthesis:          adjoint_synthesis(cot), then  m=0: Re(·),  m>0: 2·conj(·)
    VJP of adjoint_synthesis:  synthesis of cot with         m=0: Re(·),  m>0: conj(·)/2

``adjoint_synthesis`` has no quadrature weights: it equals ``(N_pix/4π) · map2alm(n_iter=0)``.
Use :func:`map2alm` for analysis.
"""

from __future__ import annotations

import contextvars
import os
import warnings
from contextlib import contextmanager
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# backend imports (ducc0: [compsep] extra; jht: [masking] extra)
# ---------------------------------------------------------------------------


def _require_ducc():
    """Return ducc0, or raise an ``ImportError`` that names the extra."""
    try:
        import ducc0
        import ducc0.healpix
        import ducc0.sht.experimental

        return ducc0
    except ImportError as exc:  # pragma: no cover - exercised only without ducc0
        raise ImportError(
            "augr.sht requires the 'ducc0' package, which ships with the "
            "component-separation extra. Install it with:\n"
            "    pip install 'cmb-augr[compsep]'"
        ) from exc


def _require_jht():
    """Return jht, or raise an ``ImportError`` that names the extra."""
    try:
        import jht

        return jht
    except ImportError as exc:  # pragma: no cover - exercised only without jht
        raise ImportError(
            "augr.sht jht backend requires 'jht' (PyPI distribution 'jaxht'). "
            "Install it with:\n"
            "    pip install 'cmb-augr[masking]'"
        ) from exc


# ---------------------------------------------------------------------------
# backend selection
# ---------------------------------------------------------------------------

_VALID_BACKENDS = ("ducc", "jht")


def jht_runs_compiled_on_cpu() -> bool:
    """True if JAX's default device is a CPU and jht uses its compiled kernels there."""
    try:
        import jht
        from jht import _native

        return (
            jax.default_backend() == "cpu"
            and jht.get_backend() != "jax"
            and bool(_native.available())
        )
    except Exception:  # jht missing, or too old to have compiled kernels
        return False


def _default_backend() -> str:
    """``"jht"`` on a GPU or TPU, or with jht's compiled CPU kernels; else ``"ducc"``."""
    try:
        on_cpu = jax.default_backend() == "cpu"
    except Exception:  # pragma: no cover - never fail import on a device probe
        return "ducc"
    return "jht" if not on_cpu or jht_runs_compiled_on_cpu() else "ducc"


_BACKEND = os.environ.get("AUGR_SHT_BACKEND", _default_backend()).lower()
if _BACKEND not in _VALID_BACKENDS:  # pragma: no cover - guards a typo'd env var
    raise ValueError(
        f"AUGR_SHT_BACKEND={_BACKEND!r} is not a valid SHT backend; "
        f"expected one of {_VALID_BACKENDS}."
    )


def get_sht_backend() -> str:
    """Return the active SHT backend (``"ducc"`` or ``"jht"``)."""
    return _BACKEND


def set_sht_backend(name: str) -> None:
    """Set the active SHT backend process-wide (``"ducc"`` or ``"jht"``).

    The backend is read when a function is traced: a function that is already compiled keeps
    the one it was traced with.
    """
    global _BACKEND
    name = name.lower()
    if name not in _VALID_BACKENDS:
        raise ValueError(
            f"unknown SHT backend {name!r}; expected one of {_VALID_BACKENDS}."
        )
    _BACKEND = name


@contextmanager
def sht_backend(name: str):
    """Context manager: temporarily switch the SHT backend, then restore it."""
    prev = get_sht_backend()
    set_sht_backend(name)
    try:
        yield
    finally:
        set_sht_backend(prev)


# ---------------------------------------------------------------------------
# stored Legendre tables for the jht backend (scoped)
# ---------------------------------------------------------------------------
# jht can read its Legendre / Wigner-d values from precomputed tables, which skips the
# l-recursion in every transform. The tables are large (~2.4 GB each at nside 512 /
# lmax 768), so they must enter a jitted program as an argument: a closed-over array is
# compiled in as a constant. Pass them in and open :func:`legendre_tables` inside it.

_TABLES: contextvars.ContextVar[dict | None] = contextvars.ContextVar("augr_sht_tables", default=None)


def build_legendre_tables(nside: int, lmax: int, spins=(0, 2)) -> tuple:
    """Build ``jht.legendre_tables`` for each spin in ``spins`` (eagerly; device arrays).

    ``jht.legendre_tables_nbytes`` gives the size beforehand.
    """
    jht = _require_jht()
    return tuple(jht.legendre_tables(int(nside), int(lmax), int(s)) for s in spins)


@contextmanager
def legendre_tables(tables):
    """Use stored jht tables in the jht-backend transforms traced inside the block.

    ``tables`` is an iterable of ``jht.LegendreTables``, or ``None``. Open the block inside the
    jitted function, with the tables passed to that function as an argument: concrete tables
    found while tracing raise, because they would be compiled in as constants. Transforms at an
    ``(nside, lmax, spin)`` with no table run the recursion. ducc ignores the tables.
    """
    mapping = dict(_TABLES.get() or {})
    for t in tables or ():
        mapping[(t.nside, t.lmax, t.spin)] = t
    token = _TABLES.set(mapping)
    try:
        yield
    finally:
        _TABLES.reset(token)


def tables_for(nside: int, lmax: int, spin: int):
    """The scoped ``jht.LegendreTables`` for ``(nside, lmax, spin)``, or ``None``."""
    return (_TABLES.get() or {}).get((int(nside), int(lmax), int(spin)))


def _under_jit() -> bool:
    """True while staging a jaxpr (``jit``, ``lax.scan`` / ``map`` bodies)."""
    from jax._src import core as _core

    f = getattr(_core, "unsafe_am_i_under_a_jit", None) or getattr(
        _core, "unsafe_am_i_under_a_jit_DO_NOT_USE", None
    )
    return bool(f()) if f is not None else False


def _traced_tables_for(nside: int, lmax: int, spin: int):
    """:func:`tables_for`, refusing concrete tables while a jaxpr is being staged.

    The check has to sit outside the ``custom_vjp``, which lifts its arguments to tracers and so
    hides a concrete table from jht's own check.
    """
    from jax._src.core import Tracer

    t = tables_for(nside, lmax, spin)
    if t is not None and _under_jit() and not all(isinstance(a, Tracer) for a in t.lam):
        raise ValueError(
            "concrete Legendre tables inside a jit / lax.scan trace would be compiled in as "
            "constants; pass them into the jitted function as an argument and open "
            "sht.legendre_tables inside it"
        )
    return t


def scoped_tables() -> tuple:
    """Every ``jht.LegendreTables`` currently scoped by :func:`legendre_tables`.

    Under ``shard_map`` the tables must enter the mapped body as an argument; the body then
    opens :func:`legendre_tables` with them again.
    """
    return tuple((_TABLES.get() or {}).values())


# ---------------------------------------------------------------------------
# alm storage helpers (healpy triangular packing, m-major)
# ---------------------------------------------------------------------------


def alm_size(lmax: int, mmax: int | None = None) -> int:
    """Number of complex alm coefficients in triangular storage."""
    if mmax is None:
        mmax = lmax
    return mmax * (2 * lmax + 1 - mmax) // 2 + lmax + 1


@lru_cache(maxsize=64)
def _ell_of_alm(lmax: int) -> np.ndarray:
    """alm-index → ℓ for healpy triangular packing (m outer, ℓ inner)."""
    ell = np.empty(alm_size(lmax), dtype=np.int64)
    idx = 0
    for m in range(lmax + 1):
        for ell_value in range(m, lmax + 1):
            ell[idx] = ell_value
            idx += 1
    return ell


@lru_cache(maxsize=64)
def _m_of_alm(lmax: int) -> np.ndarray:
    """alm-index → m for healpy triangular packing."""
    m_arr = np.empty(alm_size(lmax), dtype=np.int64)
    idx = 0
    for m in range(lmax + 1):
        for _ in range(m, lmax + 1):
            m_arr[idx] = m
            idx += 1
    return m_arr


@lru_cache(maxsize=64)
def _m_zero_mask(lmax: int) -> np.ndarray:
    """Boolean mask of shape (nlm,): True iff the alm index has m == 0."""
    return _m_of_alm(lmax) == 0


def _ell_index(lmax: int) -> jax.Array:
    """alm-index → ℓ (healpy packing), built in-trace behind ``optimization_barrier``.

    ``ℓ = i − m(2·lmax+1−m)/2``, with ``m`` found by ``searchsorted`` on the block starts. Built
    from ``arange`` because XLA would fold a static window gathered by a constant index into one
    ``(…, Nlm)`` constant per use.
    """
    lmax = int(lmax)
    m = jnp.arange(lmax + 1)
    offsets = m * (2 * lmax + 1 - m) // 2
    idx = jnp.arange(alm_size(lmax))
    m_of_idx = jnp.searchsorted(offsets + m, idx, side="right") - 1
    return jax.lax.optimization_barrier(idx - offsets[m_of_idx])


def almxfl(alm: jax.Array, fl: jax.Array, lmax: int) -> jax.Array:
    """Multiply ``alm[(ℓ,m)]`` by ``fl[ℓ]``, as ``healpy.almxfl``; differentiable in both.

    ``fl`` has length ``lmax + 1`` and may be NumPy or jnp, also under ``jax.jit``.
    """
    return alm * jnp.asarray(fl)[_ell_index(lmax)]



def alm2cl(alm: jax.Array, lmax: int) -> jax.Array:
    """Angular power spectrum of one alm ``(Nlm,)``, shape ``(lmax+1,)``; differentiable.

    ``C_ℓ = [|a_{ℓ0}|² + 2 Σ_{m>0} |a_{ℓm}|²] / (2ℓ+1)``.
    """
    ell = jnp.asarray(_ell_of_alm(int(lmax)))
    is_m0 = jnp.asarray(_m_zero_mask(int(lmax)))
    power = jnp.where(is_m0, jnp.abs(alm) ** 2, 2.0 * jnp.abs(alm) ** 2)
    cl = jnp.zeros(int(lmax) + 1, dtype=power.dtype).at[ell].add(power)
    return cl / (2.0 * jnp.arange(int(lmax) + 1) + 1.0)

# ---------------------------------------------------------------------------
# band-limit ↔ nside coupling (HEALPix grid policy)
# ---------------------------------------------------------------------------

# HEALPix has no exact quadrature: analysis degrades as lmax approaches 3·nside − 1.
_CONSERVATIVE_LMAX_FACTOR = 2.0
_HARD_LMAX_FACTOR = 3.0


def band_limit(nside: int, factor: float = _CONSERVATIVE_LMAX_FACTOR) -> int:
    """Recommended band limit ``lmax = int(factor · nside)``.

    The default factor 2 keeps every mode well inside the accurate range; the grid limit is
    ``3·nside − 1``.
    """
    return int(factor * int(nside))


def check_band_limit(lmax: int, nside: int, *, stacklevel: int = 2) -> None:
    """Warn if ``lmax`` exceeds the HEALPix grid limit ``3·nside − 1``, past which transforms are
    unreliable at any iteration count.
    """
    hard = int(_HARD_LMAX_FACTOR * int(nside)) - 1
    if int(lmax) > hard:
        warnings.warn(
            f"lmax={int(lmax)} exceeds the HEALPix grid limit 3·nside−1={hard} "
            f"at nside={int(nside)}; spherical-harmonic transforms are unreliable "
            f"there. Use augr.sht.band_limit(nside) for a conservative lmax "
            f"(default 2·nside).",
            stacklevel=stacklevel + 1,
        )


# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------


def _real_dtype_for(complex_dtype) -> jnp.dtype:
    if complex_dtype == jnp.complex128:
        return jnp.dtype(jnp.float64)
    if complex_dtype == jnp.complex64:
        return jnp.dtype(jnp.float32)
    raise TypeError(f"alm dtype {complex_dtype} must be complex64 or complex128.")


def _complex_dtype_for(real_dtype) -> jnp.dtype:
    if real_dtype == jnp.float64:
        return jnp.dtype(jnp.complex128)
    if real_dtype == jnp.float32:
        return jnp.dtype(jnp.complex64)
    raise TypeError(f"map dtype {real_dtype} must be float32 or float64.")


# ---------------------------------------------------------------------------
# numpy kernels (run inside jax.pure_callback)
# ---------------------------------------------------------------------------


def _resolve_nthreads(nthreads: int) -> int:
    """ducc thread count: ``nthreads`` if positive, else the ``AUGR_SHT_NTHREADS`` environment
    variable, else 0 (all hardware threads).

    Set the variable to ``cpu_count // n_workers`` in a process pool, to avoid oversubscription.
    """
    if int(nthreads) > 0:
        return int(nthreads)
    return int(os.environ.get("AUGR_SHT_NTHREADS", "0"))


@lru_cache(maxsize=8)
def _sht_info(nside: int) -> dict:
    """HEALPix RING-scheme ring geometry for ducc0, cached per nside."""
    ducc0 = _require_ducc()
    return ducc0.healpix.Healpix_Base(int(nside), "RING").sht_info()


def _synthesis_np(
    alm: np.ndarray, *, spin: int, lmax: int, nside: int, nthreads: int
) -> np.ndarray:
    import ducc0.sht.experimental as ducc_sht

    return ducc_sht.synthesis(
        alm=np.asarray(alm),
        spin=int(spin),
        lmax=int(lmax),
        nthreads=_resolve_nthreads(nthreads),
        **_sht_info(nside),
    )


def _adjoint_synthesis_np(
    m: np.ndarray, *, spin: int, lmax: int, nside: int, nthreads: int
) -> np.ndarray:
    import ducc0.sht.experimental as ducc_sht

    # ducc0 may write into the input map; copy to keep the JAX side clean.
    return ducc_sht.adjoint_synthesis(
        map=np.array(m, copy=True),
        spin=int(spin),
        lmax=int(lmax),
        nthreads=_resolve_nthreads(nthreads),
        **_sht_info(nside),
    )


# ---------------------------------------------------------------------------
# raw pure_callback wrappers (no AD; the differentiable API wraps these)
# ---------------------------------------------------------------------------


def _synthesis_raw(alm: jax.Array, spin: int, lmax: int, nside: int, nthreads: int) -> jax.Array:
    npix = 12 * int(nside) ** 2
    nmaps = 1 if int(spin) == 0 else 2
    out = jax.ShapeDtypeStruct((nmaps, npix), _real_dtype_for(alm.dtype))
    return jax.pure_callback(
        partial(_synthesis_np, spin=spin, lmax=lmax, nside=nside, nthreads=nthreads),
        out,
        alm,
        vmap_method="sequential",
    )


def _adjoint_synthesis_raw(
    m: jax.Array, spin: int, lmax: int, nside: int, nthreads: int
) -> jax.Array:
    nlm = alm_size(int(lmax))
    ncomp = 1 if int(spin) == 0 else 2
    out = jax.ShapeDtypeStruct((ncomp, nlm), _complex_dtype_for(m.dtype))
    return jax.pure_callback(
        partial(_adjoint_synthesis_np, spin=spin, lmax=lmax, nside=nside, nthreads=nthreads),
        out,
        m,
        vmap_method="sequential",
    )


# ---------------------------------------------------------------------------
# JAX-convention VJP corrections (triangular real-sky packing)
# ---------------------------------------------------------------------------


def _jax_convention_vjp_synth(raw: jax.Array, lmax: int) -> jax.Array:
    """Turn the raw adjoint of a map cotangent into the JAX VJP of synthesis.

    m=0 → real part (jht's spin-2 adjoint leaves ~1e-16 relative imaginary parts there);
    m>0 → ``2·conj(·)``. See the module docstring.
    """
    is_m0 = jnp.asarray(_m_zero_mask(int(lmax)))
    real_at_m0 = raw.real.astype(raw.dtype)
    return jnp.where(is_m0[None, :], real_at_m0, 2.0 * jnp.conj(raw))


def _jax_convention_vjp_adjsynth(alm_cot: jax.Array, lmax: int) -> jax.Array:
    """Prepare an alm cotangent so that its synthesis is the JAX VJP of adjoint_synthesis.

    m=0 → real part; m>0 → ``conj(·)/2``.
    """
    is_m0 = jnp.asarray(_m_zero_mask(int(lmax)))
    real_at_m0 = alm_cot.real.astype(alm_cot.dtype)
    return jnp.where(is_m0[None, :], real_at_m0, jnp.conj(alm_cot) / 2.0)


# ---------------------------------------------------------------------------
# public differentiable API
# ---------------------------------------------------------------------------


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _synthesis_ducc(alm: jax.Array, spin: int, lmax: int, nside: int, nthreads: int = 0) -> jax.Array:
    """ducc0 synthesis ``alm → map``; arrays as in :func:`synthesis`."""
    return _synthesis_raw(alm, spin, lmax, nside, nthreads)


def _synthesis_fwd(alm, spin, lmax, nside, nthreads):
    return _synthesis_raw(alm, spin, lmax, nside, nthreads), None


def _synthesis_bwd(spin, lmax, nside, nthreads, _res, map_cot):
    raw = _adjoint_synthesis_raw(map_cot, spin, lmax, nside, nthreads)
    return (_jax_convention_vjp_synth(raw, lmax),)


_synthesis_ducc.defvjp(_synthesis_fwd, _synthesis_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(1, 2, 3, 4))
def _adjoint_synthesis_ducc(
    m: jax.Array, spin: int, lmax: int, nside: int, nthreads: int = 0
) -> jax.Array:
    """ducc0 adjoint synthesis; arrays as in :func:`adjoint_synthesis`."""
    return _adjoint_synthesis_raw(m, spin, lmax, nside, nthreads)


def _adjoint_synthesis_fwd(m, spin, lmax, nside, nthreads):
    return _adjoint_synthesis_raw(m, spin, lmax, nside, nthreads), None


def _adjoint_synthesis_bwd(spin, lmax, nside, nthreads, _res, alm_cot):
    modified = _jax_convention_vjp_adjsynth(alm_cot, lmax)
    return (_synthesis_raw(modified, spin, lmax, nside, nthreads),)


_adjoint_synthesis_ducc.defvjp(_adjoint_synthesis_fwd, _adjoint_synthesis_bwd)


# ---------------------------------------------------------------------------
# jht backend (native-JAX; custom_vjp so the backward is one adjoint transform)
# ---------------------------------------------------------------------------
# Native reverse mode through jht's Legendre recursion stores one complex
# ``(lmax+1, lmax+1, 2·nside)`` table per transform (memory grows as nside^3). The
# custom_vjp replaces it by one call to the transpose kernel.


def _opaque(fn):
    """Make a jht kernel opaque to partial evaluation (``jax.checkpoint``, save nothing).

    Under ``grad`` of a ``lax.scan`` over simulations, JAX hoists whatever depends only on loop
    constants out of the loop. That includes jht's Legendre recursion, stored as one
    ``(lmax+1, lmax+1, 2·nside)`` table per transform. The checkpoint keeps the kernel one unit.
    jaxht >= 0.3.0 also does this itself.
    """
    return jax.checkpoint(fn, policy=jax.checkpoint_policies.nothing_saveable)


def _tables_kw(tables) -> dict:
    return {} if tables is None else {"tables": tables}


def _synthesis_jht_raw(alm: jax.Array, spin: int, lmax: int, nside: int, tables=None) -> jax.Array:
    jht = _require_jht()
    if int(spin) == 0:
        f = _opaque(
            lambda a, t: jht.synthesis(a, nside=int(nside), lmax=int(lmax), spin=0, **_tables_kw(t))
        )
        return f(alm[0], tables)[None, :]
    f = _opaque(
        lambda a, t: jht.synthesis(
            a, nside=int(nside), lmax=int(lmax), spin=int(spin), **_tables_kw(t)
        )
    )
    return f(alm, tables)


def _adjoint_synthesis_jht_raw(
    m: jax.Array, spin: int, lmax: int, nside: int, tables=None
) -> jax.Array:
    jht = _require_jht()
    if int(spin) == 0:
        f = _opaque(
            lambda x, t: jht.adjoint_synthesis(
                x, nside=int(nside), lmax=int(lmax), spin=0, **_tables_kw(t)
            )
        )
        return f(m[0], tables)[None, :]
    f = _opaque(
        lambda x, t: jht.adjoint_synthesis(
            x, nside=int(nside), lmax=int(lmax), spin=int(spin), **_tables_kw(t)
        )
    )
    return f(m, tables)


# ``tables`` is not in nondiff_argnums so that it can be traced; its cotangent is ``None``.
@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _synthesis_jht(alm: jax.Array, tables, spin: int, lmax: int, nside: int) -> jax.Array:
    """jht synthesis ``alm → map``; arrays as in :func:`synthesis`.

    ``tables`` are stored jht tables (:func:`legendre_tables`) or ``None``; the VJP reuses them.
    """
    return _synthesis_jht_raw(alm, spin, lmax, nside, tables)


def _synthesis_jht_fwd(alm, tables, spin, lmax, nside):
    return _synthesis_jht_raw(alm, spin, lmax, nside, tables), tables


def _synthesis_jht_bwd(spin, lmax, nside, tables, map_cot):
    raw = _adjoint_synthesis_jht_raw(map_cot, spin, lmax, nside, tables)
    return (_jax_convention_vjp_synth(raw, lmax), None)


_synthesis_jht.defvjp(_synthesis_jht_fwd, _synthesis_jht_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _adjoint_synthesis_jht(m: jax.Array, tables, spin: int, lmax: int, nside: int) -> jax.Array:
    """jht adjoint synthesis; arrays as in :func:`adjoint_synthesis`, ``tables`` as in
    :func:`_synthesis_jht`.
    """
    return _adjoint_synthesis_jht_raw(m, spin, lmax, nside, tables)


def _adjoint_synthesis_jht_fwd(m, tables, spin, lmax, nside):
    return _adjoint_synthesis_jht_raw(m, spin, lmax, nside, tables), tables


def _adjoint_synthesis_jht_bwd(spin, lmax, nside, tables, alm_cot):
    modified = _jax_convention_vjp_adjsynth(alm_cot, lmax)
    return (_synthesis_jht_raw(modified, spin, lmax, nside, tables), None)


_adjoint_synthesis_jht.defvjp(_adjoint_synthesis_jht_fwd, _adjoint_synthesis_jht_bwd)


# ---------------------------------------------------------------------------
# public dispatchers (route to the active backend)
# ---------------------------------------------------------------------------


def synthesis(alm: jax.Array, spin: int, lmax: int, nside: int, nthreads: int = 0) -> jax.Array:
    """HEALPix synthesis ``alm → map``, reverse-mode differentiable.

    Parameters
    ----------
    alm
        Complex alm, shape ``(ncomp, Nlm)`` with ``Nlm = alm_size(lmax)``.
        ``ncomp=1`` for ``spin=0``; ``ncomp=2`` (E-like, B-like) for ``spin>0``.
    spin, lmax, nside
        Spin of the transform; max multipole; HEALPix RING nside. Static.
    nthreads
        ducc thread count; 0 → ``AUGR_SHT_NTHREADS`` or all hardware threads. Ignored by jht.

    Returns
    -------
    Real map, shape ``(nmaps, Npix)`` with ``nmaps=1`` (spin 0) or ``2`` (spin>0).
    """
    if _BACKEND == "jht":
        return _synthesis_jht(alm, _traced_tables_for(nside, lmax, spin), spin, lmax, nside)
    return _synthesis_ducc(alm, spin, lmax, nside, nthreads)


def adjoint_synthesis(
    m: jax.Array, spin: int, lmax: int, nside: int, nthreads: int = 0
) -> jax.Array:
    """Adjoint ``Yᴴ m`` of HEALPix synthesis, differentiable. No quadrature weights, unlike
    :func:`map2alm`.

    Parameters
    ----------
    m
        Real map, shape ``(nmaps, Npix)`` (``nmaps=1`` spin 0, ``2`` spin>0).
    spin, lmax, nside, nthreads
        As in :func:`synthesis`.

    Returns
    -------
    Complex alm, shape ``(ncomp, Nlm)``.
    """
    if _BACKEND == "jht":
        return _adjoint_synthesis_jht(m, _traced_tables_for(nside, lmax, spin), spin, lmax, nside)
    return _adjoint_synthesis_ducc(m, spin, lmax, nside, nthreads)


# ---------------------------------------------------------------------------
# quadrature analysis (map -> alm) via Jacobi iteration
# ---------------------------------------------------------------------------


def map2alm(
    m: jax.Array,
    spin: int,
    lmax: int,
    nside: int,
    n_iter: int = 3,
    nthreads: int = 0,
) -> jax.Array:
    """HEALPix analysis ``map → alm``, differentiable.

    HEALPix has no exact quadrature, so the alm are refined by Jacobi iteration with uniform
    pixel weights, the scheme of healpy's ``iter`` argument:

        ``a⁰ = (4π/N_pix)·Yᴴ m``  then  ``aᵏ⁺¹ = aᵏ + (4π/N_pix)·Yᴴ(m − Y aᵏ)``.

    For a band-limited map with ``lmax ≲ 2·nside`` a few iterations recover the input alm.

    Parameters
    ----------
    m
        Real map, shape ``(nmaps, Npix)`` (``nmaps=1`` spin 0, ``2`` spin>0).
    spin, lmax, nside, nthreads
        As in :func:`synthesis`.
    n_iter
        Number of refinements (default 3, as in healpy); 0 gives ``a⁰``.

    Returns
    -------
    Complex alm, shape ``(ncomp, Nlm)`` (``ncomp=1`` spin 0, ``2`` spin>0).
    """
    npix = 12 * int(nside) ** 2
    scale = 4.0 * jnp.pi / npix
    alm = scale * adjoint_synthesis(m, spin, lmax, nside, nthreads)
    for _ in range(int(n_iter)):
        residual = m - synthesis(alm, spin, lmax, nside, nthreads)
        alm = alm + scale * adjoint_synthesis(residual, spin, lmax, nside, nthreads)
    return alm


# ---------------------------------------------------------------------------
# polarization convenience wrappers
# ---------------------------------------------------------------------------


def synthesis_pol(
    alm_T: jax.Array,
    alm_E: jax.Array,
    alm_B: jax.Array,
    *,
    lmax: int,
    nside: int,
    nthreads: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """T/E/B alms ``(Nlm,)`` → ``(T, Q, U)`` maps ``(Npix,)`` (HEALPix-internal Q/U)."""
    T_map = synthesis(alm_T[None, :], 0, lmax, nside, nthreads)[0]
    QU = synthesis(jnp.stack([alm_E, alm_B], axis=0), 2, lmax, nside, nthreads)
    return T_map, QU[0], QU[1]
