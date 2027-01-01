"""bench_wigner_closed.py - time the closed-form Wigner-3j tables against the SG recursion.

"SG" is the Schulten-Gordon recursion. Each row is the median of ``--repeat`` warm calls:

  1. per-L tables, spin-2 and spin-0;
  2. full-sky N_0 estimators and the lensing kernel, on the sampled L grid (``--dense``: every L);
  3. ``iterate_delensing(fullsky=True)``; ``--numpy`` adds the numpy backend;
  4. MASTER coupling matrices (``pseudo_cl_jax.coupling_matrices``);
  5. ``DelensCoupling`` build and design gradient, flat-sky and full-sky.

``eff`` is process CPU time over wall time. It counts thread-pool spinning and work
replicated over devices, so compare configurations by wall time. ``--sweep`` times a grid of
(l_batch, devices), one child process each, because both are fixed when JAX is imported or
traced; ``n->n_pad`` shows the L grid after padding to a multiple of l_batch * devices.

Rules for adding a benchmark:

  * Pass the swept quantity as a traced argument: a value closed over by ``jax.jit`` is
    constant-folded, and the call then times a memory copy.
  * Build a new function object per variant and call ``jax.clear_caches()`` in between:
    ``jax.jit`` caches by function object, so a monkeypatched re-run reuses the first executable.
  * Check that the patched implementation was called while tracing (:func:`wigner_impl`).

Usage:
    pixi run python scripts/bench_wigner_closed.py --l-max 1500 --repeat 3 --skip 3 5
    pixi run python scripts/bench_wigner_closed.py --sweep --l-max 1500 3000
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np

from augr.config import pico_like
from augr.delensing import default_n_L_sample, iterate_delensing, load_lensing_spectra
from augr.instrument import combined_noise_nl

# Parsed CLI, set in ``main`` and read by the timing helpers.
ARGS = argparse.Namespace(l_batch=1, closed_only=False, agree_tol=1e-9)

# name -> flat value array, saved by ``--values-out`` and compared through ``--baseline-values``.
_VALUES: dict[str, np.ndarray] = {}
_BASELINE: dict[str, np.ndarray] = {}


def _bn_pair(text):
    """CLI \"B,N\" -> (l_batch, devices)."""
    b, n = text.split(",")
    return int(b), int(n)


def _print(*a):
    print(*a, flush=True)


def _result(key, row, **extra):
    """Print a machine-readable row for the sweep parent."""
    payload = dict(key=key, wall=row.wall, eff=row.eff, **extra)
    print("#RESULT " + json.dumps(payload), flush=True)


def _peak_rss_gb():
    """Peak RSS of this process [GB]. Each child reports its own, because RUSAGE_CHILDREN is
    a maximum over all children.
    """
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6   # bytes vs KB


def _flat(value):
    leaves = [np.asarray(x, dtype=float).ravel() for x in jax.tree.leaves(value)]
    return np.concatenate(leaves) if leaves else np.zeros(0)


def _agree_with_baseline(name, value):
    """Largest relative departure from the baseline value; nan if there is none."""
    got = _flat(value)
    _VALUES[name] = got
    want = _BASELINE.get(name)
    if want is None or want.shape != got.shape:
        return float("nan")
    finite = np.isfinite(got) & np.isfinite(want)
    scale = np.maximum(np.abs(got[finite]), np.abs(want[finite]))
    rel = np.abs(got[finite] - want[finite]) / np.where(scale > 0, scale, 1.0)
    return float(rel.max()) if rel.size else 0.0


def _agree_tag(worst):
    if not np.isfinite(worst):
        return "agree    n/a"
    flag = "  MISMATCH" if worst > ARGS.agree_tol else ""
    return f"agree {worst:.0e}{flag}"


def _pad_note(n, l_batch, n_dev):
    """``n -> n_pad`` for an L grid of length n under (l_batch, devices)."""
    m = l_batch * n_dev
    n_pad = -(-n // m) * m
    return f"{n}->{n_pad}"


def _now():
    return datetime.now().strftime("%H:%M:%S")


def _threads():
    try:
        import psutil
        return psutil.Process().num_threads()
    except Exception:
        return -1


class Row:
    """Wall / CPU / eff for one timed callable (median over repeats)."""

    def __init__(self, wall, cpu):
        self.wall, self.cpu = wall, cpu

    @property
    def eff(self):
        return self.cpu / self.wall if self.wall > 0 else float("nan")

    def __format__(self, spec):
        unit = "ms" if self.wall < 1 else "s"
        w = self.wall * (1e3 if unit == "ms" else 1)
        return f"{w:8.2f} {unit} (eff {self.eff:5.1f})"


def _time(fn, repeat):
    """Warm up once, then the median wall and CPU time over ``repeat`` calls.

    Returns ``(Row, value)`` so that callers can compare the variants' values.
    """
    value = jax.block_until_ready(fn())
    walls, cpus = [], []
    for _ in range(repeat):
        c0, w0 = time.process_time(), time.perf_counter()
        value = jax.block_until_ready(fn())
        cpus.append(time.process_time() - c0)
        walls.append(time.perf_counter() - w0)
    i = int(np.argsort(walls)[len(walls) // 2])
    return Row(walls[i], cpus[i]), value


def _check_agree(name, a, b, rtol=1e-6):
    """Largest relative difference between two variants; raises above ``rtol``."""
    a = jax.tree.leaves(a)
    b = jax.tree.leaves(b)
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        if not np.array_equal(np.isfinite(x), np.isfinite(y)):
            raise RuntimeError(f"{name}: SG and closed form differ in finite pattern")
        scale = np.maximum(np.abs(x[finite]), np.abs(y[finite]))
        rel = np.abs(x[finite] - y[finite]) / np.where(scale > 0, scale, 1.0)
        worst = max(worst, float(rel.max()) if rel.size else 0.0)
    if worst > rtol:
        raise RuntimeError(f"{name}: SG vs closed form disagree, worst rel {worst:.2e} > {rtol:.0e}")
    return worst


# ---------------------------------------------------------------------------
# Wigner implementation switch, verified live
# ---------------------------------------------------------------------------

_SG_EXTENDED = [0]   # how many SG calls had their l2 grid extended to cover the triangle


def _sg_covering(j2, l1, m1, m2, m3, l2_min, l2_max):
    """Schulten-Gordon spin-2 table on an l2 grid that may stop below the triangle limit.

    The recursion starts at ``l2 = l1 + j2`` and is normalized over the grid it is given, so
    it is wrong on a grid that ends below ``max(l1) + j2``. Such a grid (TE, TT) is extended
    by ``l_max`` and the result sliced back; others are passed through, leaving their timing
    unchanged. Assumes ``l1 = arange(2, l_max + 1)``, as in every caller: then
    ``l_max = len(l1) + 1``, a truncated grid has ``l2_max <= l_max``, and ``j2 <= l_max``.
    """
    from augr import wigner_jax as wj
    l_max = int(l1.shape[0]) + 1
    if l2_max <= l_max:
        _SG_EXTENDED[0] += 1
        w = wj._spin2_body_sg(j2, l1, m1, m2, m3, l2_min, l2_max + l_max)
        return w[:, : l2_max - l2_min + 1]
    return wj._spin2_body_sg(j2, l1, m1, m2, m3, l2_min, l2_max)


@contextmanager
def wigner_impl(name: str):
    """Route every Wigner call of the full-sky code through ``name`` ('closed' | 'sg').

    Yields a one-element call counter. Compile inside the block and check
    ``calls[0] > 0``: zero means the patch did not reach the traced code.
    """
    import augr.delensing_fullsky_jax as dj
    import augr.pseudo_cl_jax as pj
    from augr import wigner_jax as wj
    if name == "closed":
        s2, s0 = wj.spin2_body, wj.spin0_body
    elif name == "sg":
        s2, s0 = _sg_covering, wj._spin0_body_gammaln
    else:
        raise ValueError(name)
    calls = [0]

    def w2(*a, **k):
        calls[0] += 1
        return s2(*a, **k)

    def w0(*a, **k):
        calls[0] += 1
        return s0(*a, **k)

    jax.clear_caches()
    with mock.patch.object(dj, "spin2_body", w2), \
         mock.patch.object(dj, "spin0_body", w0), \
         mock.patch.object(pj, "spin2_body", w2):
        yield calls
    jax.clear_caches()


def _timed_variant(make_fn, impl, repeat):
    """Time the new callable built by ``make_fn()`` under implementation ``impl``."""
    with wigner_impl(impl) as calls:
        row, value = _time(make_fn(), repeat)
        if calls[0] == 0:
            raise RuntimeError(
                f"Wigner implementation {impl!r} was never invoked during tracing; "
                "the row would be measuring the wrong variant")
    return row, value


def _pair(name, make_fn, repeat, *, pad=""):
    """Time SG then closed form and check that their values agree.

    Under ``--closed-only`` only the closed form runs, checked against ``--baseline-values``.
    """
    if ARGS.closed_only:
        t_new, v_new = _timed_variant(make_fn, "closed", repeat)
        worst = _agree_with_baseline(name, v_new)
        _print(f"    {name:7s} {t_new:>26}  {pad:>10}  {_agree_tag(worst)}   [{_now()}]")
        _result(name, t_new, pad=pad, agree=worst)
        return None, t_new
    _SG_EXTENDED[0] = 0
    t_sg, v_sg = _timed_variant(make_fn, "sg", repeat)
    ext = "  (SG grid extended)" if _SG_EXTENDED[0] else ""
    t_new, v_new = _timed_variant(make_fn, "closed", repeat)
    worst = _check_agree(name, v_sg, v_new)
    _agree_with_baseline(name, v_new)
    _print(f"    {name:7s} {t_sg:>26} -> {t_new:>26}   ({t_sg.wall / t_new.wall:4.1f}x)"
           f"  agree {worst:.0e}{ext}   [{_now()}]")
    _result(name, t_new, pad=pad, agree=worst, sg_wall=t_sg.wall)
    return t_sg, t_new


# ---------------------------------------------------------------------------
# [1] per-L tables
# ---------------------------------------------------------------------------

def bench_tables(l_max, repeat):
    """[1] One-L spin-2 and spin-0 tables, recursion / gammaln vs closed form."""
    from augr.wigner_jax import _spin0_body_gammaln, _spin2_body_sg, spin0_body, spin2_body
    l1 = jnp.arange(2, l_max + 1, dtype=float)
    l2_min, l2_max = 2, l_max + l_max // 2
    L = jnp.asarray(float(l_max // 5))          # passed as a traced argument
    _print(f"\n[1] per-L tables, l1=2..{l_max}, l2={l2_min}..{l2_max}, L={int(L)}")
    rows = [
        ("spin2 SG scan     ", lambda: jax.jit(lambda L: _spin2_body_sg(L, l1, -2, 0, 2, l2_min, l2_max))),
        ("spin2 closed form ", lambda: jax.jit(lambda L: spin2_body(L, l1, -2, 0, 2, l2_min, l2_max))),
        ("spin0 gammaln     ", lambda: jax.jit(lambda L: _spin0_body_gammaln(L, l1, l2_min, l2_max))),
        ("spin0 g-table     ", lambda: jax.jit(lambda L: spin0_body(L, l1, l2_min, l2_max))),
    ]
    for name, make in rows:
        jax.clear_caches()
        f = make()
        row, _ = _time(lambda f=f: f(L), repeat)
        _print(f"    {name} {row:>26}")


# ---------------------------------------------------------------------------
# [2] full estimators
# ---------------------------------------------------------------------------

def bench_estimators(l_max, repeat, spec, nl, n_L_sample):
    """[2] Full-sky N_0 estimators and the lensing kernel."""
    import augr.delensing_fullsky_jax as dj
    from augr.delensing import _fullsky_L_samples
    nl_tt, nl_ee, nl_bb = nl
    Ls = np.arange(2, l_max + 1, dtype=float)
    ls = np.arange(2, 301, dtype=float)
    kw = dict(n_L_sample=n_L_sample, l_batch=ARGS.l_batch)
    grid = "exact every-L grid" if n_L_sample is None else f"sampled grid, n_L_sample={n_L_sample}"
    pad = _pad_note(len(_fullsky_L_samples(Ls, n_L_sample)), ARGS.l_batch, _devices())
    fns = {
        "N0 TT": lambda: dj.compute_n0_tt_fullsky_jax(Ls, spec, nl_tt, 2, l_max, **kw),
        "N0 EE": lambda: dj.compute_n0_ee_fullsky_jax(Ls, spec, nl_ee, 2, l_max, **kw),
        "N0 TE": lambda: dj.compute_n0_te_fullsky_jax(Ls, spec, nl_tt, nl_ee, 2, l_max, **kw),
        "N0 EB": lambda: dj.compute_n0_eb_fullsky_jax(Ls, spec, nl_ee, nl_bb, 2, l_max, **kw),
        "N0 TB": lambda: dj.compute_n0_tb_fullsky_jax(Ls, spec, nl_tt, nl_bb, 2, l_max, **kw),
        "kernel": lambda: dj.lensing_kernel_fullsky_jax(ls, Ls, spec, 2, l_max,
                                                       l_batch=ARGS.l_batch),
    }
    if ARGS.closed_only:
        fns = {k: v for k, v in fns.items() if k in ARGS.rows}
    _print(f"\n[2] full-sky estimators, l_max_qe={l_max}, {grid}, "
           f"l_batch={ARGS.l_batch} devices={_devices()} n_pad {pad}")
    for name, f in fns.items():
        # A new lambda per variant, so that jax.jit traces it again.
        _pair(f"[2]{name}@{l_max}", lambda f=f: jax.jit(lambda: f()), repeat, pad=pad)


# ---------------------------------------------------------------------------
# [3] iterate_delensing end to end
# ---------------------------------------------------------------------------

def bench_iterate(l_max, spec, nl, n_L_sample, *, dense, numpy_backend):
    """[3] ``iterate_delensing(fullsky=True, n_iter=2)`` end to end."""
    nl_tt, nl_ee, nl_bb = nl
    kw = dict(L_max=l_max, l_max_qe=l_max, n_iter=2, fullsky=True)
    _print(f"\n[3] iterate_delensing(fullsky=True, n_iter=2, l_max_qe={l_max})")

    def run(backend, n_L):
        return lambda: iterate_delensing(spec, nl_tt, nl_ee, nl_bb, backend=backend,
                                         n_L_sample=n_L, l_batch=ARGS.l_batch,
                                         **kw).cl_bb_res

    if ARGS.closed_only:
        t, v = _timed_variant(lambda: run("jax", n_L_sample), "closed", 1)
        worst = _agree_with_baseline("[3]iterate", v)
        _print(f"    jax, n_L_sample={n_L_sample:<4d} l_batch={ARGS.l_batch:<4d}"
               f"{t:>26}  {_agree_tag(worst)}   [{_now()}]")
        _result("[3]iterate", t, agree=worst)
        return

    # Eager lax.map re-traces on every call, so each row times a single call.
    t, v_sg = _timed_variant(lambda: run("jax", n_L_sample), "sg", 1)
    _print(f"    jax, n_L_sample={n_L_sample:<4d} SG tables (pre-#48)   {t:>26}   [{_now()}]")
    t, v_new = _timed_variant(lambda: run("jax", n_L_sample), "closed", 1)
    worst = _check_agree("iterate_delensing", v_sg, v_new)
    _agree_with_baseline("[3]iterate", v_new)
    _print(f"    jax, n_L_sample={n_L_sample:<4d} closed form           {t:>26}"
           f"  agree {worst:.0e}   [{_now()}]")
    # Gives the sweep table its (1, 1) row for [3]; closed-only children return above.
    _result("[3]iterate", t, agree=worst, sg_wall=None)
    if dense:
        t, _ = _timed_variant(lambda: run("jax", None), "closed", 1)
        _print(f"    jax, exact every-L grid, closed form      {t:>26}   [{_now()}]")
    if numpy_backend:
        workers = os.environ.get("AUGR_DELENS_WORKERS", "cpu_count")
        t, v_np = _time(run("numpy", n_L_sample), 1)
        worst = _check_agree("numpy vs jax", v_np, v_new)
        _print(f"    numpy, n_L_sample={n_L_sample:<4d} (ProcessPool {workers} workers) {t:>26}"
               f"  agree {worst:.0e}   [{_now()}]")


# ---------------------------------------------------------------------------
# [4] MASTER coupling matrices
# ---------------------------------------------------------------------------

def bench_master(repeat):
    """[4] MASTER coupling matrices of an equatorial-cut mask."""
    import healpy as hp

    from augr.pseudo_cl_jax import coupling_matrices, mask_power_spectrum
    _print("\n[4] pseudo_cl_jax.coupling_matrices (MASTER M+, M-): SG -> closed")
    for nside, lmax in ((128, 192), (256, 512)):
        theta = hp.pix2ang(nside, np.arange(hp.nside2npix(nside)))[0]
        mask = jnp.asarray((np.abs(np.cos(theta)) > 0.3).astype(float))
        w_ell = mask_power_spectrum(mask, nside=nside, lmax_mask=2 * lmax)
        def make(w=w_ell, lmax=lmax):
            f = jax.jit(lambda w: coupling_matrices(w, lmax=lmax))
            return lambda: f(w)
        _pair(f"[4]lmax={lmax}", make, repeat)


# ---------------------------------------------------------------------------
# [5] DelensCoupling build + design gradient
# ---------------------------------------------------------------------------

def bench_coupling(spec, n_L_sample, l_max_qes):
    """[5] ``DelensCoupling.build``, then the gradient of the summed residual BB."""
    from augr.delensing import _fullsky_L_samples
    from augr.optimize import DelensCoupling
    d = dict(n_det=jnp.asarray((200.0, 400.0, 200.0)), net=jnp.asarray((60.0, 50.0, 80.0)),
             beam=jnp.asarray((40.0, 30.0, 20.0)), eta=jnp.asarray((0.5, 0.5, 0.5)),
             mission_years=4.0, f_sky=0.6)
    _print("\n[5] DelensCoupling (3-band design): build + jit'd design gradient"
           f"  l_batch={ARGS.l_batch} devices={_devices()}")
    # Flat-sky ignores l_batch and devices, so closed-only children skip it.
    arms = [(True, n_L_sample)] if ARGS.closed_only else [(False, None), (True, n_L_sample)]
    for l_max_qe in l_max_qes:
        for fullsky, nL in arms:
            lb = ARGS.l_batch if fullsky else 1
            jax.clear_caches()
            c0, w0 = time.process_time(), time.perf_counter()
            c = DelensCoupling.build(lensing_spectra=spec, l_max_qe=l_max_qe, n_iter=2,
                                     fullsky=fullsky, n_L_sample=nL, l_batch=lb, **d)
            jax.block_until_ready(c.cl_bb_res0)
            tb = Row(time.perf_counter() - w0, time.process_time() - c0)

            def total(s, c=c):
                return jnp.sum(c.residual(d["n_det"], d["net"], d["beam"] * jnp.exp(s),
                                          d["eta"], d["mission_years"], d["f_sky"]))
            g = jax.jit(jax.grad(total))
            tg, gval = _time(lambda g=g: g(jnp.asarray(0.0)), 1)
            tag = f"full-sky n_L={nL}" if fullsky else "flat-sky"
            pad = (_pad_note(len(_fullsky_L_samples(np.arange(2, l_max_qe + 1), nL)),
                             lb, _devices()) if fullsky else "-")
            worst = _agree_with_baseline(f"[5]grad@{l_max_qe}:{tag}", gval)
            _print(f"    l_max_qe={l_max_qe}  {tag:18s} build {tb:>26}   grad {tg:>26}"
                   f"  {pad:>10}  {_agree_tag(worst)}   [{_now()}]")
            _result(f"[5]grad@{l_max_qe}:{tag}", tg, pad=pad, agree=worst,
                    build_wall=tb.wall)


# ---------------------------------------------------------------------------

def _env_banner():
    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    env = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "XLA_FLAGS", "JAX_NUM_CPU_DEVICES",
                                          "AUGR_DELENS_WORKERS", "SLURM_CPUS_PER_TASK")}
    _print(f"{platform.node()}  {_now()}  python {sys.version.split()[0]}  jax {jax.__version__}")
    _print(f"cpu_count {os.cpu_count()}  schedulable {aff}  jax devices {jax.device_count()}  "
           f"os threads at start {_threads()}")
    _print("env " + "  ".join(f"{k}={v}" for k, v in env.items() if v is not None))
    import augr.delensing_fullsky_jax as dj
    _print(f"l_batch {ARGS.l_batch}  _shard_devices() {dj._shard_devices()}  "
           f"{dj._NO_SHARD_ENV}={os.environ.get(dj._NO_SHARD_ENV, '')!r}")
    _print("columns: wall (eff = process CPU time / wall, i.e. cores kept busy). "
           "eff over-counts at devices > 1: wall decides.")


def _devices():
    """Devices the per-L map shards over in this process."""
    import augr.delensing_fullsky_jax as dj
    return dj._shard_devices()


# (l_batch, devices) pairs.
_SWEEP_GRID = [(1, 1), (4, 1), (16, 1), (1, 4), (1, 16), (4, 4), (16, 16)]


def _child_cmd(args, l_batch, devices, l_maxes, *, values_out=None, baseline=None):
    cmd = [sys.executable, os.path.abspath(__file__),
           "--l-max", *[str(x) for x in l_maxes],
           "--repeat", str(args.repeat),
           "--l-batch", str(l_batch),
           "--rows", *args.rows,
           "--agree-tol", repr(args.agree_tol),
           "--no-lmax-cap",
           # [1] and [4] do not use the per-L map.
           "--skip", *sorted({"1", "4"} | set(args.skip))]
    if devices > 1:
        cmd += ["--devices", str(devices)]
    if values_out:
        cmd += ["--values-out", values_out]
    else:
        cmd += ["--closed-only"]
    if baseline:
        cmd += ["--baseline-values", baseline]
    return cmd


def _sweep(args):
    """Run the (l_batch, devices) grid, one child process per pair, and print the table."""
    grid = args.sweep_grid or _SWEEP_GRID
    baseline = os.path.abspath(args.sweep_baseline)
    rows = []
    _print(f"\n=== sweep {grid} at l_max {args.l_max}; baseline values -> {baseline}")
    for l_batch, devices in grid:
        # A grid padded to 256 L values does about twice the work, so it runs at l_max <= 1500.
        l_maxes = args.l_max
        if l_batch * devices >= 256:
            l_maxes = [lm for lm in args.l_max if lm <= 1500]
            if not l_maxes:
                _print(f"\n--- skip (B={l_batch}, N={devices}): no l_max <= 1500 "
                       "in this run, and padding would dominate above it")
                continue
        first = (l_batch, devices) == (1, 1)
        cmd = _child_cmd(args, l_batch, devices, l_maxes,
                         values_out=baseline if first else None,
                         baseline=None if first else baseline)
        _print(f"\n--- child B={l_batch} N={devices} l_max {l_maxes}: "
               f"{' '.join(cmd[1:])}   [{_now()}]")
        env = dict(os.environ)
        env.pop("AUGR_DELENS_NO_SHARD", None)
        proc = subprocess.run(cmd, text=True, capture_output=True, env=env)
        mine, peak = [], float("nan")
        for line in proc.stdout.splitlines():
            if line.startswith("#RESULT "):
                r = json.loads(line[len("#RESULT "):])
                if r["key"] == "peak_rss":
                    peak = r["peak_rss_gb"]
                    continue
                r.update(l_batch=l_batch, devices=devices)
                mine.append(r)
            else:
                _print("    | " + line)
        for r in mine:
            r["peak_rss_gb"] = peak
        rows.extend(mine)
        if proc.returncode != 0:
            _print(f"    FAILED rc={proc.returncode}")
            _print("    stderr: " + proc.stderr[-2000:])
    _print("\n=== sweep table (wall seconds; eff over-counts at N>1, so wall decides)")
    _print("    agree: (1,1) rows are SG vs closed form; every other row is that "
           "row's value vs the (1,1) baseline")
    _print(f"    {'key':28s} {'B':>3s} {'N':>3s} {'n->n_pad':>12s} "
           f"{'wall':>10s} {'eff':>7s} {'peakRSS':>9s} {'agree':>10s}")
    for r in rows:
        _print(f"    {r['key']:28s} {r['l_batch']:3d} {r['devices']:3d} "
               f"{r.get('pad', '-'):>12s} {r['wall']:10.3f} {r['eff']:7.1f} "
               f"{r.get('peak_rss_gb', float('nan')):8.2f}G "
               f"{r.get('agree', float('nan')):10.1e}")
    _print(f"\nsweep done {_now()}")


def _relaunch_with_devices(args):
    """Re-run this script with JAX_NUM_CPU_DEVICES set; JAX reads it only at import."""
    env = dict(os.environ)
    env["JAX_NUM_CPU_DEVICES"] = str(args.devices)
    if args.no_shard:
        env["AUGR_DELENS_NO_SHARD"] = "1"
    env["_AUGR_BENCH_CHILD"] = "1"
    cmd = [sys.executable, os.path.abspath(__file__), *sys.argv[1:]]
    return subprocess.run(cmd, env=env).returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l-max", type=int, nargs="+", default=[1500, 3000])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--n-L-sample", type=int, default=None,
                    help="sampled grid for [2]/[3]/[5]; default = the production default at each l_max")
    ap.add_argument("--dense", action="store_true",
                    help="[2]: run on the exact every-L grid instead of the sampled one; "
                         "[3]: add the exact-grid row. Serial SG rows, ~13x the sweeps.")
    ap.add_argument("--numpy", action="store_true", help="[3]: add the numpy ProcessPool backend row")
    ap.add_argument("--skip", nargs="*", default=[], choices=["1", "2", "3", "4", "5"])
    ap.add_argument("--l-batch", type=int, default=1,
                    help="L values vmapped into each step of the full-sky per-L map")
    ap.add_argument("--devices", type=int, default=1,
                    help="CPU devices to shard the L grid over; re-execs self with "
                         "JAX_NUM_CPU_DEVICES (JAX reads it once, at import)")
    ap.add_argument("--no-shard", action="store_true",
                    help="with --devices: set AUGR_DELENS_NO_SHARD=1 in the child "
                         "(the opt-out control -- same device count, no shard_map)")
    ap.add_argument("--closed-only", action="store_true",
                    help="skip the Schulten-Gordon variants and check values against "
                         "--baseline-values instead (SG under a vmap batch is not a "
                         "quantity anyone runs)")
    ap.add_argument("--rows", nargs="*", default=["N0 TT", "N0 EB", "kernel"],
                    help="[2] rows to keep under --closed-only")
    ap.add_argument("--values-out", help="write this run's values as the sweep baseline")
    ap.add_argument("--baseline-values", help="npz of (1,1) values to check against")
    ap.add_argument("--agree-tol", type=float, default=4e-13,
                    help="flag a row MISMATCH above this relative departure from the "
                         "baseline; default = the measured l_batch gradient gate")
    ap.add_argument("--no-lmax-cap", action="store_true",
                    help="[5]: keep the full l_max list instead of capping at 1600, so "
                         "the 3000 gradient row exists")
    ap.add_argument("--sweep", action="store_true",
                    help="run the (l_batch, devices) grid, one child process each")
    ap.add_argument("--sweep-grid", type=_bn_pair, nargs="*", default=None,
                    help='pairs like "1,1 4,2"; default is the full grid')
    ap.add_argument("--sweep-baseline", default="bench_sweep_baseline.npz")
    args = ap.parse_args()

    global ARGS
    ARGS = args
    if args.sweep:
        return _sweep(args)
    if args.devices > 1 and not os.environ.get("_AUGR_BENCH_CHILD"):
        return sys.exit(_relaunch_with_devices(args))
    if args.devices > 1:
        if jax.device_count() != args.devices:
            raise RuntimeError(f"sharding not engaged: jax.device_count() "
                               f"{jax.device_count()} != --devices {args.devices}")
        want = 1 if args.no_shard else args.devices
        if _devices() != want:
            raise RuntimeError(f"sharding not engaged: _shard_devices() {_devices()} "
                               f"!= {want}")
    if args.baseline_values:
        _BASELINE.update(dict(np.load(args.baseline_values)))

    _env_banner()
    spec = load_lensing_spectra()
    inst = pico_like()
    nl = tuple(combined_noise_nl(inst, spec.ells, s) for s in ("TT", "EE", "BB"))

    def n_L_for(l_max):
        return args.n_L_sample if args.n_L_sample is not None else default_n_L_sample(l_max)

    for l_max in args.l_max:
        if "1" not in args.skip:
            bench_tables(l_max, args.repeat)
        if "2" not in args.skip:
            bench_estimators(l_max, args.repeat, spec, nl, None if args.dense else n_L_for(l_max))
    if "3" not in args.skip:
        l_max = min(args.l_max)
        bench_iterate(l_max, spec, nl, n_L_for(l_max), dense=args.dense, numpy_backend=args.numpy)
    if "4" not in args.skip:
        bench_master(args.repeat)
    if "5" not in args.skip:
        cap = (lambda lm: lm) if args.no_lmax_cap else (lambda lm: min(lm, 1600))
        bench_coupling(spec, n_L_for(min(args.l_max)),
                       sorted({cap(lm) for lm in args.l_max} | {800}))
    if args.values_out:
        np.savez(args.values_out, **_VALUES)
        _print(f"\nbaseline values -> {args.values_out} ({len(_VALUES)} keys)")
    _print(f"peak RSS {_peak_rss_gb():.2f} GB")
    print("#RESULT " + json.dumps(dict(key="peak_rss", wall=float("nan"),
                                       eff=float("nan"),
                                       peak_rss_gb=_peak_rss_gb())), flush=True)
    _print(f"\ndone {_now()}")


if __name__ == "__main__":
    main()
