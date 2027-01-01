"""Process-pool helpers.

:func:`process_pool` is a spawn-context ``multiprocessing.Pool`` that limits BLAS threads and
sets ``AUGR_DELENS_WORKERS`` for its workers; :func:`parallel_map` and
:func:`parallel_imap_unordered` map a function over it, or serially for one worker.

For traced JAX code use ``jax.vmap`` (see :mod:`augr.sweep`). The per-L Wigner pool of
:mod:`augr.delensing` is separate and is sized by ``AUGR_DELENS_WORKERS``.
"""

from __future__ import annotations

import multiprocessing
import os
import signal
import subprocess
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from multiprocessing.pool import Pool

_BLAS_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def cpu_count() -> int:
    """``os.cpu_count()``, or 1 when it is unknown."""
    return os.cpu_count() or 1


def workers_for_outer(n_outer: int) -> int:
    """Inner workers per process, ``max(1, cpu_count() // n_outer)``, under ``n_outer`` processes.

    ``n_outer <= 0`` returns ``cpu_count()``.
    """
    if n_outer <= 0:
        return cpu_count()
    return max(1, cpu_count() // n_outer)


def resolve_delens_workers(n_outer: int) -> int:
    """Default ``AUGR_DELENS_WORKERS`` for a pool of size ``n_outer``.

    Same as :func:`workers_for_outer`.
    """
    return workers_for_outer(n_outer)


def pin_blas_env() -> dict[str, str | None]:
    """Set ``OMP_`` / ``MKL_`` / ``OPENBLAS_NUM_THREADS`` to 1 in this process's environment.

    Variables that are already set keep their value. Spawned children inherit the
    environment. Returns the prior values (``None`` where unset), for a caller that wants to
    restore them.
    """
    prior: dict[str, str | None] = {}
    for var in _BLAS_ENV_VARS:
        prior[var] = os.environ.get(var)
        os.environ.setdefault(var, "1")
    return prior


@contextmanager
def process_pool(
    n_workers: int,
    *,
    pin_blas: bool = True,
    delens_workers: int | None = None,
    maxtasksperchild: int | None = None,
) -> Iterator[Pool | None]:
    """Context manager for a spawn-context :class:`multiprocessing.pool.Pool`.

    Yields ``None`` when ``n_workers <= 1``; the caller then loops serially.

    Parameters
    ----------
    n_workers
        Number of pool workers.
    pin_blas
        Call :func:`pin_blas_env` before creating the pool. The setting stays in the parent's
        environment after exit.
    delens_workers
        ``AUGR_DELENS_WORKERS`` for the workers. ``None`` keeps the parent's value if set, else
        uses ``resolve_delens_workers(n_workers)``. The parent's value is restored on exit.
        ``JHT_NATIVE_THREADS`` is treated the same way, so that the workers' jht transforms
        together use ``cpu_count()`` threads.
    maxtasksperchild
        Tasks a worker completes before it is replaced by a fresh process; bounds memory that
        accumulates across tasks, at the cost of repeated imports. ``None`` never replaces
        workers. A worker killed mid-task (e.g. out of memory) loses its task and ``map``
        waits forever; see ``result_timeout`` in :func:`parallel_imap_unordered`.

    Notes
    -----
    Worker functions must be picklable: defined at module level, and not reliant on globals
    set at run time in the parent.

    The pool is closed and joined on normal exit, terminated and joined on an exception. If
    the parent is killed outright, its workers can survive; see :func:`kill_orphan_workers`.
    """
    if n_workers <= 1:
        yield None
        return

    if pin_blas:
        pin_blas_env()

    prior_delens = os.environ.get("AUGR_DELENS_WORKERS")
    if delens_workers is None:
        if prior_delens is None:
            os.environ["AUGR_DELENS_WORKERS"] = str(resolve_delens_workers(n_workers))
    else:
        os.environ["AUGR_DELENS_WORKERS"] = str(int(delens_workers))

    prior_jht = os.environ.get("JHT_NATIVE_THREADS")
    if prior_jht is None:
        os.environ["JHT_NATIVE_THREADS"] = str(workers_for_outer(n_workers))

    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(n_workers, maxtasksperchild=maxtasksperchild)
    try:
        yield pool
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    else:
        pool.close()
        pool.join()
    finally:
        if prior_jht is None:
            os.environ.pop("JHT_NATIVE_THREADS", None)
        if prior_delens is None:
            os.environ.pop("AUGR_DELENS_WORKERS", None)
        else:
            os.environ["AUGR_DELENS_WORKERS"] = prior_delens


def parallel_map(
    fn: Callable,
    args: Sequence,
    *,
    workers: int = 1,
    chunksize: int = 1,
    pin_blas: bool = True,
    delens_workers: int | None = None,
    maxtasksperchild: int | None = None,
) -> list:
    """``[fn(a) for a in args]``, in input order, on :func:`process_pool` when ``workers > 1``.

    ``chunksize`` is that of ``Pool.map``; the other arguments are those of
    :func:`process_pool`.
    """
    with process_pool(
        workers,
        pin_blas=pin_blas,
        delens_workers=delens_workers,
        maxtasksperchild=maxtasksperchild,
    ) as pool:
        if pool is None:
            return [fn(a) for a in args]
        return list(pool.map(fn, args, chunksize=chunksize))


def parallel_imap_unordered(
    fn: Callable,
    args: Sequence,
    *,
    workers: int = 1,
    chunksize: int = 1,
    pin_blas: bool = True,
    delens_workers: int | None = None,
    maxtasksperchild: int | None = None,
    result_timeout: float | None = None,
) -> Iterator:
    """Yield ``fn(a)`` for each ``a`` in ``args`` as the results complete.

    Lets the caller save or report partial progress. With ``workers > 1`` the results come in
    completion order, so ``fn`` should return enough to identify its input; serially they come
    in input order.

    Parameters
    ----------
    fn, args, workers, pin_blas, delens_workers, maxtasksperchild
        As for :func:`parallel_map` / :func:`process_pool`.
    chunksize
        Must be 1 when ``workers > 1``.
    result_timeout
        Maximum wait [s] for the next result; ``None`` waits forever. On expiry the pool is
        terminated and :class:`multiprocessing.TimeoutError` is raised. This is the only
        protection against a worker killed by the operating system, whose result never
        arrives. Set it well above the longest single task.
    """
    if workers > 1 and chunksize != 1:
        raise ValueError(f"chunksize must be 1 with workers > 1, got {chunksize}")
    with process_pool(
        workers,
        pin_blas=pin_blas,
        delens_workers=delens_workers,
        maxtasksperchild=maxtasksperchild,
    ) as pool:
        if pool is None:
            for a in args:
                yield fn(a)
            return
        # A TimeoutError from next() leaves the `with` block, which terminates the pool.
        it = pool.imap_unordered(fn, args, chunksize)
        while True:
            try:
                yield it.next(result_timeout)
            except StopIteration:
                return


def kill_orphan_workers(name_filter: str = "spawn_main") -> int:
    """SIGKILL every process whose command line matches ``name_filter``, except this one.

    For cleaning up spawn workers left behind by a parent that was killed outright. It does
    not check that a process is an orphan: the default pattern also matches the live workers
    of this and any other Python program of the user, so run it only when none are active.

    Parameters
    ----------
    name_filter
        ``pgrep -f`` pattern. ``"spawn_main"`` matches ``multiprocessing`` spawn workers. Do
        not match ``multiprocessing.resource_tracker`` while a program is using
        multiprocessing.

    Returns
    -------
    int
        Number of processes killed; 0 where ``pgrep`` is not available (POSIX only).
    """
    try:
        out = subprocess.run(
            ["pgrep", "-f", name_filter],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return 0
    if out.returncode != 0 or not out.stdout.strip():
        return 0
    n_killed = 0
    for pid_str in out.stdout.strip().split("\n"):
        try:
            pid = int(pid_str)
        except ValueError:
            continue
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGKILL)
            n_killed += 1
        except (ProcessLookupError, PermissionError):
            pass
    return n_killed
