"""Shared pytest configuration: test sharding, the network guard, and jht kernel selection.

The fast suite (``pytest -m 'not slow'``) must never touch the network: a cold-cache
PySM / astropy template download blocks in a C-level socket wait that
``--timeout-method=thread`` cannot interrupt. Tests that download (build a PySM ``Sky``)
are marked ``slow``. For every other test an autouse fixture disables astropy internet
access and points astropy at an empty cache, so an accidental download raises at once, on
a machine with cached templates too.
"""

from __future__ import annotations

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--shard", default=None, metavar="I/N",
        help="run every N-th selected test, starting at the I-th (1-based); CI splits on this",
    )


@pytest.hookimpl(trylast=True)  # after -m / -k deselection, so shards stay balanced
def pytest_collection_modifyitems(config, items):
    """Keep this shard's tests. The N shards partition the selected tests exactly."""
    spec = config.getoption("--shard")
    if spec is None:
        return
    try:
        i, n = (int(v) for v in spec.split("/"))
    except ValueError:
        raise pytest.UsageError(f"--shard must look like 2/3, got {spec!r}") from None
    if not 1 <= i <= n:
        raise pytest.UsageError(f"--shard needs 1 <= I <= N, got {spec!r}")
    kept = items[i - 1 :: n]
    chosen = set(kept)
    config.hook.pytest_deselected(items=[t for t in items if t not in chosen])
    items[:] = kept


@pytest.fixture(autouse=True)
def _no_network_in_fast_gate(request, tmp_path_factory):
    """No astropy downloads and an empty astropy cache for non-``slow`` tests."""
    if request.node.get_closest_marker("slow") is not None:
        yield
        return
    try:
        from astropy.config import set_temp_cache
        from astropy.utils.data import conf
    except ImportError:  # pragma: no cover - astropy always present via healpy
        yield
        return
    prev = conf.allow_internet
    conf.allow_internet = False
    try:
        with set_temp_cache(tmp_path_factory.getbasetemp()):
            yield
    finally:
        conf.allow_internet = prev


@pytest.fixture
def jht_jax_kernels():
    """Run the test on jht's JAX kernels (``jht.set_backend("jax")``), then restore.

    Stored Legendre tables (``sht.legendre_tables``) are read only by the JAX kernels;
    jht's native CPU / CUDA kernels recompute the recursion and ignore them. jht reads
    the backend when a transform is traced and JAX caches traces per function, so the
    caches are cleared on both switches.
    """
    jht = pytest.importorskip("jht")
    if not hasattr(jht, "set_backend"):  # jht before native kernels: JAX only
        yield
        return
    import jax

    prev = jht.get_backend()
    jht.set_backend("jax")
    jax.clear_caches()
    try:
        yield
    finally:
        jht.set_backend(prev)
        jax.clear_caches()
