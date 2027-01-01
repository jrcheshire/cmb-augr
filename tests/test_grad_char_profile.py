"""Tests of ``scripts/mapbased_grad_characterization.py``.

The ``--mode profile`` parser splits device time into time inside kernels and time between
them. Real traces need a GPU, so it is tested on synthetic traces with known durations and
gaps. Also tested: importing without optax, the absence of an iterative solve in the MASTER
forward, and the likelihood ell range.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mapbased_grad_characterization.py"


@pytest.fixture(scope="module")
def gc_mod():
    """The script loaded as a module."""
    spec = importlib.util.spec_from_file_location("_gc_profile", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_trace(tmp_path: Path, events) -> Path:
    """Write ``events`` where ``jax.profiler.trace`` would have put them."""
    d = tmp_path / "plugins" / "profile" / "2026_01_01_00_00_00"
    d.mkdir(parents=True)
    path = d / "host.trace.json.gz"
    with gzip.open(path, "wt") as fh:
        json.dump({"traceEvents": events}, fh)
    return path


def _meta(pid, name, tid=None, tname=None):
    out = [{"ph": "M", "pid": pid, "name": "process_name", "args": {"name": name}}]
    if tid is not None:
        out.append(
            {"ph": "M", "pid": pid, "tid": tid, "name": "thread_name", "args": {"name": tname}}
        )
    return out


# Three kernels: 10 us, then a 5 us gap, 5 us, then a 10 us gap, 20 us.
# kernel = 35 us, gap = 15 us, span = 50 us, gap fraction = 0.30.
_KERNELS = [
    {"ph": "X", "pid": 1, "tid": 7, "name": "fusion.1", "ts": 0.0, "dur": 10.0},
    {"ph": "X", "pid": 1, "tid": 7, "name": "fusion.2", "ts": 15.0, "dur": 5.0},
    {"ph": "X", "pid": 1, "tid": 7, "name": "fusion.1", "ts": 30.0, "dur": 20.0},
]


def test_gap_histogram_recovers_known_kernels_and_gaps(gc_mod, tmp_path):
    """Durations, gaps, span and the gap fraction come back exactly."""
    events = [
        *_meta(1, "/device:GPU:0", 7, "XLA Ops"),
        *_meta(2, "/host:CPU", 3, "tf_XLAEigen/3"),
        *_KERNELS,
        # Decoys: a module-level span on the same device and a host-side op.
        {"ph": "X", "pid": 1, "tid": 8, "name": "jit_loss", "ts": 0.0, "dur": 50.0},
        {"ph": "X", "pid": 2, "tid": 3, "name": "eigen_matmul", "ts": 0.0, "dur": 40.0},
    ]
    _write_trace(tmp_path, events)

    h = gc_mod._kernel_gap_histogram(str(tmp_path))

    assert h is not None
    assert h["stream"] == "XLA Ops"
    assert h["n_kernels"] == 3
    assert h["kernel_us"] == pytest.approx(35.0)
    assert h["gap_us"] == pytest.approx(15.0)
    assert h["span_us"] == pytest.approx(50.0)
    assert h["gap_fraction"] == pytest.approx(0.30)
    assert h["gap_median_us"] == pytest.approx(7.5)
    assert h["kernel_median_us"] == pytest.approx(10.0)
    # Per-op totals aggregate repeats of the same kernel name.
    assert dict(h["top_ops"])["fusion.1"] == pytest.approx(30.0)
    assert np.allclose(np.sort(h["gaps"]), [5.0, 10.0])


def test_gap_histogram_needs_a_device_stream(gc_mod, tmp_path):
    """A host-only trace (a CPU run) returns None."""
    events = [
        *_meta(2, "/host:CPU", 3, "tf_XLAEigen/3"),
        {"ph": "X", "pid": 2, "tid": 3, "name": "eigen_matmul", "ts": 0.0, "dur": 40.0},
    ]
    _write_trace(tmp_path, events)
    assert gc_mod._kernel_gap_histogram(str(tmp_path)) is None


def test_gap_histogram_falls_back_when_the_thread_is_renamed(gc_mod, tmp_path):
    """If the profiler names the kernel thread something other than "XLA Ops", the parser
    falls back to it and reports the stream it used."""
    events = [
        *_meta(1, "/device:GPU:0", 7, "XLA Kernels"),
        *_meta(1, "/device:GPU:0", 8, "XLA Modules"),
        *_KERNELS,
        {"ph": "X", "pid": 1, "tid": 8, "name": "jit_loss", "ts": 0.0, "dur": 50.0},
    ]
    _write_trace(tmp_path, events)

    h = gc_mod._kernel_gap_histogram(str(tmp_path))

    assert h is not None
    assert h["stream"] == "fallback: XLA Kernels"
    assert h["n_kernels"] == 3
    assert h["gap_fraction"] == pytest.approx(0.30)


def test_gap_histogram_is_absent_without_a_trace(gc_mod, tmp_path):
    """A directory without a trace file returns None."""
    assert gc_mod._kernel_gap_histogram(str(tmp_path)) is None


def test_script_imports_without_optax():
    """The script imports without optax, which the ``gpu`` environment lacks; only the Adam
    path needs it."""

    class _NoOptax:
        def find_spec(self, name, path=None, target=None):
            if name == "optax" or name.startswith("optax."):
                raise ImportError("No module named 'optax' (simulated slim gpu env)")
            return None

    blocker = _NoOptax()
    saved = sys.modules.pop("optax", None)
    sys.meta_path.insert(0, blocker)
    try:
        spec = importlib.util.spec_from_file_location("_gc_no_optax", _SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert callable(mod.run_profile)
        # Anti-vacuity: the block is effective, so the Adam path raises.
        with pytest.raises(ImportError, match="optax"):
            mod._descent_adam(None, None, None, None, None, None, None)
    finally:
        sys.meta_path.remove(blocker)
        if saved is not None:
            sys.modules["optax"] = saved


def test_master_forward_has_no_while_loop():
    """The MASTER forward has no iterative solve, so ``sim_batch > 1`` carries no straggler
    cost: under ``vmap`` a ``while_loop`` runs until its slowest member converges."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy

    spec = importlib.util.spec_from_file_location("_gc_master", _SCRIPT)
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)

    def census(jaxpr, out=None):
        out = Counter() if out is None else out
        for eqn in jaxpr.eqns:
            out[eqn.primitive.name] += 1
            for v in eqn.params.values():
                sub = getattr(v, "jaxpr", None)
                if sub is not None:
                    census(getattr(sub, "jaxpr", sub), out)
                elif type(v).__name__ == "Jaxpr":
                    census(v, out)
        return out

    pieces = gc._static_pieces(16, 24)
    # At lmax=24 every bin is per-ell (ell_per_bin_below=30): 23 bins, Hartlap floor 25.
    ctx = gc._mc_ctx(pieces, 0, 28)
    assert ctx.estimator == "master"
    value_fn, _ = gc._make_objectives(pieces, float(sum(gc.N_DET)))
    counts = census(jax.make_jaxpr(value_fn)(jnp.zeros(len(gc.FREQS)), ctx).jaxpr)

    assert counts["while"] == 0, f"MASTER forward grew a while_loop: {counts['while']}"
    # Anti-vacuity: the walk did visit the graph.
    assert counts["scan"] >= 1
    assert sum(counts.values()) > 100


def test_likelihood_range_is_decoupled_from_the_map_lmax():
    """The bin matrix and the MASTER edges end at ``ell_max_like`` while cleaning runs to the
    map ``lmax``, so the bin count, and the minimum n_sims, do not grow with resolution.
    The default (300) is capped at ``lmax``."""
    pytest.importorskip("jax")

    spec = importlib.util.spec_from_file_location("_gc_like", _SCRIPT)
    gc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gc)

    # Default: per-ell bins over ell 2..24.
    full = gc._static_pieces(16, 24)
    assert full["bm"].shape == (23, 23)
    assert full["lmax"] == 24

    # Cut: per-ell bins over ell 2..12.
    cut = gc._static_pieces(16, 24, ell_max_like=12)
    assert cut["bm"].shape == (11, 11)
    assert cut["true_b"].shape == (11,)
    assert cut["lmax"] == 24
    assert cut["opt_ctx"].signal_model.bin_matrix.shape == (11, 11)

    ctx = gc._mc_ctx(cut, 0, 14)  # above the cut's Hartlap floor (13), below the full one (25)
    assert ctx.lmax == 24
    assert ctx.master_bin_edges[0] == (2, 2)
    assert ctx.master_bin_edges[-1] == (12, 12)
    assert len(ctx.master_bin_edges) == 11
