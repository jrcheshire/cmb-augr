"""Active subspaces over instrument design parameters (Constantine 2015).

For an objective ``f(z)`` such as sigma(r), the active subspace is the dominant eigenspace
of ``C = E_z[ grad f grad f^T ]`` over a sample of designs. A gap in its eigenvalues marks
the effective dimension; the leading eigenvectors are the parameter combinations that
change ``f`` most.

Design parameters differ in units and scale, so ``C`` is formed in a dimensionless
coordinate, by default ``z = log(xi / xi_fid)`` (:class:`DesignSpec`). When ``f`` is a
Monte-Carlo estimate, gradient noise enters ``C`` quadratically and raises every
eigenvalue; :func:`collect_gradients` averages over independent ensembles first. Measure
the scatter with ``scripts/mapbased_grad_characterization.py``.

Order of use: :class:`DesignSpec`, :func:`augr.design_opt.build_design_objectives` on the
loss in ``z``, :func:`sample_designs`, :func:`collect_gradients`, :func:`active_subspace`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class DesignSpec:
    """Fiducial design and the map between a flat ``z`` and the objective's design pytree.

    ``mode`` is ``"log"`` (``z = log(xi / xi_fid)``, which keeps designs positive) or
    ``"affine"`` (``z = (xi - xi_fid) / scale``, which requires ``scale``). Build with
    :meth:`from_pytree`.
    """

    xi_fid_flat: np.ndarray  # (D,) fiducial design, raw units
    knob_labels: tuple[str, ...]
    unravel: Callable[[np.ndarray], Any]  # flat (D,) -> design pytree
    mode: str = "log"
    scale: np.ndarray | None = None  # (D,) per-knob step for affine mode

    @property
    def n_dim(self) -> int:
        """Number of design parameters ``D``."""
        return int(self.xi_fid_flat.size)

    def standardize(self, xi_flat) -> np.ndarray:
        """Raw design ``(D,)`` -> standardized ``z`` (numpy)."""
        xi = np.asarray(xi_flat)
        if self.mode == "log":
            return np.log(xi / self.xi_fid_flat)
        return (xi - self.xi_fid_flat) / self.scale

    def unstandardize(self, z):
        """Standardized ``z`` -> raw design ``(D,)``; traceable."""
        if self.mode == "log":
            return self.xi_fid_flat * jnp.exp(z)
        return self.xi_fid_flat + self.scale * z

    def design_pytree(self, z) -> Any:
        """Standardized ``z`` -> the design pytree the objective consumes; traceable."""
        return self.unravel(self.unstandardize(z))

    @classmethod
    def from_pytree(cls, fiducial_pytree, knob_labels, *, mode="log", scale=None) -> DesignSpec:
        """Build from a fiducial design pytree.

        ``knob_labels`` and ``scale`` (affine mode) follow the flattening order of
        ``jax.flatten_util.ravel_pytree``. Raises ``ValueError`` if the number of labels differs
        from the number of flattened parameters.
        """
        from jax.flatten_util import ravel_pytree

        flat, unravel = ravel_pytree(fiducial_pytree)
        xi_fid = np.asarray(flat, dtype=float)
        if len(knob_labels) != xi_fid.size:
            raise ValueError(f"{len(knob_labels)} labels for {xi_fid.size} flattened knobs.")
        sc = None if scale is None else np.asarray(scale, dtype=float)
        return cls(
            xi_fid_flat=xi_fid,
            knob_labels=tuple(knob_labels),
            unravel=unravel,
            mode=mode,
            scale=sc,
        )


def sample_designs(
    n_designs: int,
    n_dim: int,
    *,
    sigma=0.15,
    method: str = "lhs",
    seed: int = 0,
    n_sigma_lhs: float = 2.0,
) -> np.ndarray:
    """``(n_designs, n_dim)`` standardized design points around the fiducial ``z = 0``.

    ``method="lhs"`` fills ``[-n_sigma_lhs * sigma, +n_sigma_lhs * sigma]^D`` with a Latin
    hypercube; ``method="gaussian"`` draws ``z ~ N(0, sigma^2 I)``. ``sigma`` is a scalar or a
    ``(D,)`` vector in units of ``z`` (natural-log units in log mode: 0.15 is about 15%).
    """
    rng = np.random.default_rng(seed)
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n_dim,))
    if method == "gaussian":
        return rng.standard_normal((n_designs, n_dim)) * sig[None, :]
    if method == "lhs":
        from scipy.stats import qmc

        u = qmc.LatinHypercube(d=n_dim, seed=rng).random(n_designs)  # (M, D) in [0,1]
        return (2.0 * u - 1.0) * (n_sigma_lhs * sig)[None, :]
    raise ValueError(f"unknown method {method!r}; expected 'gaussian' or 'lhs'.")


@dataclass(frozen=True)
class GradientSample:
    """Objective values and ``z``-space gradients at the sampled designs."""

    z: np.ndarray  # (M, D) standardized design points
    values: np.ndarray  # (M,) objective value (CRN-averaged)
    grads: np.ndarray  # (M, D) gradient in z-space (CRN-averaged)
    crn_spread: np.ndarray  # (M, D) per-component std across CRN redraws (0 if n_crn == 1)


def collect_gradients(
    vg_fn: Callable[[Any, Any], tuple[Any, Any]],
    z_samples: np.ndarray,
    make_ctx: Callable[[int], Any],
    *,
    n_crn: int = 3,
    crn_seed0: int = 0,
    on_sample: Callable[[int, float, np.ndarray], None] | None = None,
) -> GradientSample:
    """Objective gradients at each design, averaged over ``n_crn`` simulation ensembles.

    Args:
        vg_fn:     ``(z, ctx) -> (value, grad)``, with ``grad`` a flat ``(D,)`` array; from
            :func:`augr.design_opt.build_design_objectives`.
        z_samples: ``(M, D)`` design points.
        make_ctx:  Index -> ensemble. Called with ``crn_seed0 + i * n_crn + j``, unique to each
            (design, redraw) pair, and must return an independent ensemble for each index.
        n_crn:     Ensembles per design; 1 for a noise-free objective.
        crn_seed0: First index.
        on_sample: Optional ``callback(i, value, grad)`` after each design.
    """
    z_samples = np.asarray(z_samples)
    m, d = z_samples.shape
    values = np.empty(m)
    grads = np.empty((m, d))
    spread = np.zeros((m, d))
    for i in range(m):
        gs, vs = [], []
        for j in range(n_crn):
            ctx = make_ctx(crn_seed0 + i * n_crn + j)
            v, g = vg_fn(z_samples[i], ctx)
            vs.append(float(v))
            gs.append(np.asarray(g, dtype=float))
        g_stack = np.stack(gs, axis=0)  # (n_crn, D)
        grads[i] = g_stack.mean(axis=0)
        values[i] = float(np.mean(vs))
        if n_crn > 1:
            spread[i] = g_stack.std(axis=0)
        if on_sample is not None:
            on_sample(i, values[i], grads[i])
    return GradientSample(z=z_samples, values=values, grads=grads, crn_spread=spread)


@dataclass(frozen=True)
class ActiveSubspace:
    """Gradient covariance ``C``, its eigendecomposition and normalized eigenvalues."""

    C: np.ndarray  # (D, D) symmetric PSD gradient covariance
    eigenvalues: np.ndarray  # (D,) descending
    eigenvectors: np.ndarray  # (D, D) columns = active directions (W[:, 0] = direction 1)
    energy: np.ndarray  # (D,) eigenvalues / sum(eigenvalues)

    @property
    def cumulative_energy(self) -> np.ndarray:
        """Cumulative sum of ``energy``, shape ``(D,)``."""
        return np.cumsum(self.energy)

    def n_active(self, threshold: float = 0.95) -> int:
        """Smallest dimension whose cumulative energy reaches ``threshold``."""
        return int(np.searchsorted(self.cumulative_energy, threshold) + 1)


def active_subspace(grads: np.ndarray, *, weights: np.ndarray | None = None) -> ActiveSubspace:
    """Eigendecomposition (descending) of ``C = sum_i w_i g_i g_i^T / sum_i w_i``.

    ``grads`` is ``(M, D)``; ``weights`` is ``(M,)``, default uniform. Raises ``ValueError`` on
    non-finite gradients.
    """
    g = np.asarray(grads)
    if not np.all(np.isfinite(g)):
        rows = np.where(~np.all(np.isfinite(g), axis=1))[0]
        raise ValueError(
            f"non-finite gradients in {rows.size} of {g.shape[0]} samples "
            f"(e.g. rows {rows[:8].tolist()}). eigh reports these only as the "
            "opaque 'Eigenvalues did not converge', so they are rejected here."
        )
    m = g.shape[0]
    w = np.ones(m) / m if weights is None else np.asarray(weights) / np.sum(weights)
    c = (g * w[:, None]).T @ g  # (D, D)
    c = 0.5 * (c + c.T)
    vals, vecs = np.linalg.eigh(c)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vals = np.clip(vals, 0.0, None)  # C is PSD; negatives are round-off
    total = np.sum(vals)
    energy = vals / total if total > 0 else np.zeros_like(vals)
    return ActiveSubspace(C=c, eigenvalues=vals, eigenvectors=vecs, energy=energy)


def activity_scores(subspace: ActiveSubspace, n_active: int = 1) -> np.ndarray:
    """Per-parameter activity ``a_k = sum_{j < n_active} lambda_j W[k, j]^2``, summing to 1.

    Shape ``(D,)``, in the order of ``DesignSpec.knob_labels`` (Constantine & Diaz 2017).
    """
    lam = subspace.eigenvalues[:n_active]
    w = subspace.eigenvectors[:, :n_active]
    a = (w**2) @ lam  # (D,)
    s = np.sum(a)
    return a / s if s > 0 else a


def bootstrap_eiguncertainty(
    grads: np.ndarray, *, n_boot: int = 500, n_active: int = 3, seed: int = 0
) -> dict:
    """Bootstrap spread of the eigenvalues and of the leading subspace over the ``M`` designs.

    Returns a dict with the full-sample ``eigenvalues``, their bootstrap percentiles
    ``eig_p16`` / ``eig_p50`` / ``eig_p84``, each ``(D,)``, and the median and 84th percentile of
    the subspace distance ``||W_k W_k^T - W_k^boot W_k^boot^T||_2`` for ``k = n_active``.
    """
    g = np.asarray(grads)
    m, d = g.shape
    rng = np.random.default_rng(seed)
    full = active_subspace(g)
    w_full = full.eigenvectors[:, :n_active]
    p_full = w_full @ w_full.T

    boot_vals = np.empty((n_boot, d))
    sub_dist = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        sub = active_subspace(g[idx])
        boot_vals[b] = sub.eigenvalues
        w_b = sub.eigenvectors[:, :n_active]
        sub_dist[b] = np.linalg.norm(p_full - w_b @ w_b.T, ord=2)
    pct = np.percentile(boot_vals, [16, 50, 84], axis=0)
    return {
        "eigenvalues": full.eigenvalues,
        "eig_p16": pct[0],
        "eig_p50": pct[1],
        "eig_p84": pct[2],
        "subspace_distance_p50": float(np.percentile(sub_dist, 50)),
        "subspace_distance_p84": float(np.percentile(sub_dist, 84)),
        "n_active": n_active,
    }


def subspace_alignment(u: np.ndarray, v: np.ndarray) -> float:
    """``|cos|`` of the angle between two vectors, whatever their signs and norms."""
    u = np.asarray(u).ravel()
    v = np.asarray(v).ravel()
    return float(abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
