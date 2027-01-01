"""NUTS sampling of an augr log-posterior, with convergence diagnostics.

Samples the unconstrained posterior from :func:`augr.likelihood.posterior.make_log_posterior`.
:func:`constrain` maps the draws back to parameters and :func:`marginal_sigma` gives a width.

Start every chain off the fiducial, where the multi-field Hamimeche-Lewis gradient is NaN (see
:mod:`augr.likelihood.hl`). :func:`draw_fisher_inits` draws starts from the Fisher Gaussian, which
respects the parameter correlations; adding 1 sigma to every parameter at once would land far in
the tail. Quote a sampled width only if :func:`converged` passes.

Requires ``blackjax`` (the ``[sampling]`` extra), imported inside the functions that use it.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def draw_fisher_init(
    fiducial_free: jax.Array,
    fisher_cov: jax.Array,
    transform,
    key: jax.Array,
    scale: float = 1.0,
) -> jax.Array:
    """One unconstrained start drawn from ``N(fiducial_free, scale^2 fisher_cov)``.

    ``fiducial_free`` ``(n_free,)`` and ``fisher_cov`` ``(n_free, n_free)`` are in constrained
    space, ordered as ``Posterior.free_names``. ``transform.inverse`` floors the bounded parameters,
    so a negative amplitude draw still gives a finite start.
    """
    chol = jnp.linalg.cholesky(fisher_cov)
    z = jax.random.normal(key, (fiducial_free.shape[0],))
    x_init = fiducial_free + scale * (chol @ z)
    return transform.inverse(x_init)


def draw_fisher_inits(
    fiducial_free: jax.Array,
    fisher_cov: jax.Array,
    transform,
    key: jax.Array,
    n_chains: int,
    *,
    scale: float = 1.0,
) -> jax.Array:
    """``n_chains`` independent draws of :func:`draw_fisher_init`; returns ``(n_chains, n_free)``.

    Keep ``scale`` near 1 for foreground posteriors. Independent 1-sigma draws are dispersed enough
    for :func:`chain_rhat`, while at ``scale=2`` chains can start in the tail of the spectral-index
    degeneracy and never move.
    """
    chol = jnp.linalg.cholesky(fisher_cov)
    z = jax.random.normal(key, (n_chains, fiducial_free.shape[0]))
    x_init = fiducial_free[None, :] + scale * (z @ chol.T)  # row i = fiducial + scale·chol·z_i
    return jax.vmap(transform.inverse)(x_init)


def run_nuts(
    log_prob,
    init_position: jax.Array,
    key: jax.Array,
    *,
    num_warmup: int = 1000,
    num_samples: int = 2000,
    target_acceptance_rate: float = 0.8,
):
    """Window-adapted NUTS over ``log_prob`` from one start ``(n_free,)``.

    Returns ``(positions, info)``: unconstrained draws ``(num_samples, n_free)`` and the per-sample
    blackjax ``NUTSInfo``.
    """
    import blackjax

    key, warmup_key, sample_key = jax.random.split(key, 3)
    warmup = blackjax.window_adaptation(
        blackjax.nuts, log_prob, target_acceptance_rate=target_acceptance_rate
    )
    (state, parameters), _ = warmup.run(warmup_key, init_position, num_steps=num_warmup)
    step = blackjax.nuts(log_prob, **parameters).step

    @jax.jit
    def one_step(carry, rng):
        carry, info = step(rng, carry)
        return carry, (carry.position, info)

    keys = jax.random.split(sample_key, num_samples)
    _, (positions, info) = jax.lax.scan(one_step, state, keys)
    return positions, info


def run_nuts_chains(
    log_prob,
    init_positions: jax.Array,
    key: jax.Array,
    *,
    num_warmup: int = 1000,
    num_samples: int = 2000,
    target_acceptance_rate: float = 0.8,
):
    """Run independent NUTS chains, each with its own warmup.

    ``init_positions`` is ``(n_chains, n_free)`` (see :func:`draw_fisher_inits`). Returns
    ``(positions, info)``: unconstrained draws ``(n_chains, num_samples, n_free)`` and the blackjax
    ``NUTSInfo`` with leading axes ``(n_chains, num_samples)``.

    Check the result with :func:`converged`. A chain occasionally freezes in the spectral-index
    degeneracy; use another seed, or priors on the weakly constrained parameters, and do not drop
    the chain.

    The chains run in a Python loop: under ``jax.vmap`` each step would wait for the longest
    trajectory.
    """
    if init_positions.ndim != 2:
        raise ValueError(
            f"init_positions must be 2-D (n_chains, n_free); got shape {init_positions.shape}"
        )
    n_chains = init_positions.shape[0]
    keys = jax.random.split(key, n_chains)

    positions_list = []
    info_list = []
    for c in range(n_chains):
        positions_c, info_c = run_nuts(
            log_prob,
            init_positions[c],
            keys[c],
            num_warmup=num_warmup,
            num_samples=num_samples,
            target_acceptance_rate=target_acceptance_rate,
        )
        positions_list.append(positions_c)
        info_list.append(info_c)

    positions = jnp.stack(positions_list, axis=0)
    info = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves, axis=0), *info_list)
    return positions, info


def constrain(positions: jax.Array, transform) -> jax.Array:
    """Map unconstrained draws ``(..., n_free)`` to constrained parameters, same shape."""
    flat = positions.reshape(-1, positions.shape[-1])
    return jax.vmap(transform.forward)(flat).reshape(positions.shape)


def marginal_sigma(constrained: jax.Array, free_names, name: str) -> float:
    """Posterior standard deviation of parameter ``name``, pooled over the leading axes.

    ``constrained`` is ``(..., n_free)``, the output of :func:`constrain`.
    """
    flat = constrained.reshape(-1, constrained.shape[-1])
    return float(jnp.std(flat[:, list(free_names).index(name)]))


# ---------------------------------------------------------------------------
# Convergence diagnostics
# ---------------------------------------------------------------------------


def chain_rhat(positions: jax.Array) -> jax.Array:
    """Gelman-Rubin R-hat per parameter, ``(n_free,)``.

    ``positions`` is ``(n_chains, num_samples, n_free)``, with at least 2 chains from dispersed
    starts. Values above 1.01 (Vehtari+ 2021) flag non-convergence.
    """
    import blackjax.diagnostics as bjd

    return bjd.potential_scale_reduction(positions, chain_axis=0, sample_axis=1)


def chain_ess(positions: jax.Array) -> jax.Array:
    """Cross-chain effective sample size per parameter, ``(n_free,)``.

    ``positions`` is ``(n_chains, num_samples, n_free)``.
    """
    import blackjax.diagnostics as bjd

    return bjd.effective_sample_size(positions, chain_axis=0, sample_axis=1)


def chain_e_bfmi(energy: jax.Array) -> jax.Array:
    """Energy Bayesian fraction of missing information per chain, ``(n_chains,)``.

    ``Var(Delta E) / Var(E)`` along the sample axis of ``info.energy`` ``(n_chains, num_samples)``
    (Betancourt 2016, arXiv:1604.00695). Below ~0.3 a chain explores the energy distribution poorly
    and mixes slowly, even without divergences.
    """
    e = jnp.asarray(energy)
    return jnp.var(jnp.diff(e, axis=-1), axis=-1, ddof=1) / jnp.var(e, axis=-1, ddof=1)


def diagnostics_summary(positions: jax.Array, info, free_names) -> dict:
    """Collect the diagnostics of a :func:`run_nuts_chains` result in a plain dict.

    Keys: ``r_hat`` and ``ess`` (dicts by parameter), ``e_bfmi`` (list by chain), ``n_divergent``
    (total), ``n_chains``, ``n_samples`` (per chain), ``n_total``, ``r_hat_max``, ``e_bfmi_min``.
    """
    rhat = chain_rhat(positions)
    ess = chain_ess(positions)
    ebfmi = chain_e_bfmi(info.energy)
    names = list(free_names)
    n_chains, n_samples = positions.shape[0], positions.shape[1]
    return {
        "r_hat": {n: float(rhat[i]) for i, n in enumerate(names)},
        "ess": {n: float(ess[i]) for i, n in enumerate(names)},
        "e_bfmi": [float(x) for x in ebfmi],
        "n_divergent": int(jnp.sum(info.is_divergent)),
        "n_chains": int(n_chains),
        "n_samples": int(n_samples),
        "n_total": int(n_chains * n_samples),
        "r_hat_max": float(jnp.max(rhat)),
        "e_bfmi_min": float(jnp.min(ebfmi)),
    }


def converged(
    diag: dict,
    *,
    param: str | None = "r",
    rhat_threshold: float = 1.01,
    e_bfmi_threshold: float = 0.3,
    max_divergent_fraction: float = 0.01,
) -> bool:
    """True if a :func:`diagnostics_summary` dict passes every convergence check.

    * R-hat of ``param`` is below ``rhat_threshold``. ``param=None`` tests the worst parameter;
    weakly
      constrained foreground parameters often fail it unless they have priors.
    * E-BFMI of every chain is above ``e_bfmi_threshold``. A frozen chain has NaN and fails.
    * Divergences are below ``max_divergent_fraction`` of all transitions.
    """
    rhat = diag["r_hat_max"] if param is None else diag["r_hat"][param]
    return bool(
        rhat < rhat_threshold
        and diag["e_bfmi_min"] > e_bfmi_threshold
        and diag["n_divergent"] < max_divergent_fraction * diag["n_total"]
    )
