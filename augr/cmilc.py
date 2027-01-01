"""cmilc.py: constrained-moment needlet ILC (cMILC) for B-mode component separation.

cMILC (Remazeilles, Rotti & Chluba 2021, arXiv:2006.08628) adds constraints to the blind
NILC of :mod:`augr.nilc` that null chosen foreground SEDs:

    minimize  wᵀ C w     subject to   Aᵀ w = e ,
    A = [a_cmb | f_dust | f_sync | ∂_β f_dust | ∂_β f_sync | ∂_T f_dust | ...] ,
    e = [1, 0, 0, ...]ᵀ ,
    w = C⁻¹ A (Aᵀ C⁻¹ A)⁻¹ e .

The CMB is preserved and every listed SED is nulled; ``A = a_cmb`` (ones) gives back NILC.
The derivative columns are the first-order moments (Chluba+ 2017, arXiv:1701.00274) of
spectral parameters that vary over the sky. Each constraint costs one degree of freedom, and
so adds noise. cMILC is not blind: it needs the band-centre frequencies and fiducial pivots.

The pipeline and the result type are those of :func:`augr.nilc.nilc_clean`, but the beams must
be concrete: the solve gathers the active channels of each needlet band. A band with fewer
active channels ``n_act`` than constraints ``k`` uses the leading ``min(k, n_act)`` columns of
``A``, so order ``moments`` by importance: the last ones drop first, and the CMB always stays.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import units
from .bandpass import Bandpass
from .config import FIDUCIAL_BK15
from .nilc import (
    NILCResult,
    _gaussian_smooth_map,
    _needlet_channel_mask,
    _per_band,
    _ridge,
    _whiten,
    band_localization,
    combine_needlets,
    common_resolution_b_alm,
    common_resolution_eb,
    cosine_needlet_bands,
    default_needlet_peaks,
    needlet_beta,
)
from .sht import check_band_limit

# cMILC08: zeroth-order dust + sync and the three leading first-order moments. The best
# trade-off for PICO in Remazeilles+ 2021, Table 1.
CMILC08_MOMENTS: tuple[str, ...] = ("f_dust", "f_sync", "dbeta_dust", "dbeta_sync", "dT_dust")

# cMILC06: zeroth-order dust + sync and the dust β moment.
CMILC06_MOMENTS: tuple[str, ...] = ("f_dust", "f_sync", "dbeta_dust")


# ---------------------------------------------------------------------------
# moment SED mixing matrix
# ---------------------------------------------------------------------------


def _moment_columns(
    nu: jax.Array,
    fiducial: Mapping[str, float],
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> dict[str, jax.Array]:
    """Foreground SED columns at ``nu`` [GHz], in CMB thermodynamic units, each ``(n_band,)``.

    Keys: ``f_dust`` (modified blackbody), ``f_sync`` (power law), and the derivatives
    ``dbeta_dust``, ``dbeta_sync``, ``dT_dust``, each the SED times its :mod:`augr.units`
    log-derivative. The weights do not depend on the normalization of a column.

    With ``bandpasses`` (one per band, ``None`` = monochromatic) each column is the band average
    of the whole product ``f·∂ln f`` (:func:`augr.units.color_correct`), which is the SED a
    bandpass-integrated sky has.
    """
    bd = float(fiducial["beta_dust"])
    td = float(fiducial["T_dust"])
    bs = float(fiducial["beta_sync"])
    if bandpasses is None:
        f_dust = units.dust_sed(nu, bd, td)
        f_sync = units.sync_sed(nu, bs)
        return {
            "f_dust": f_dust,
            "f_sync": f_sync,
            "dbeta_dust": f_dust * units.dust_sed_deriv_beta(nu),  # ∂_β f_dust = f_dust·ln(ν/ν_d)
            "dbeta_sync": f_sync * units.sync_sed_deriv_beta(nu),  # ∂_β f_sync = f_sync·ln(ν/ν_s)
            "dT_dust": f_dust * units.dust_sed_deriv_T(nu, td),  # ∂_T f_dust
        }

    sed_fns = {
        "f_dust": lambda v: units.dust_sed(v, bd, td),
        "f_sync": lambda v: units.sync_sed(v, bs),
        "dbeta_dust": lambda v: units.dust_sed(v, bd, td) * units.dust_sed_deriv_beta(v),
        "dbeta_sync": lambda v: units.sync_sed(v, bs) * units.sync_sed_deriv_beta(v),
        "dT_dust": lambda v: units.dust_sed(v, bd, td) * units.dust_sed_deriv_T(v, td),
    }
    band_bps = [
        bp if bp is not None else Bandpass.monochromatic(nu[i])
        for i, bp in enumerate(bandpasses)
    ]
    return {
        key: jnp.stack([units.color_correct(fn, bp) for bp in band_bps])
        for key, fn in sed_fns.items()
    }


def moment_sed_vectors(
    freqs: Sequence[float],
    *,
    fiducial: Mapping[str, float] = FIDUCIAL_BK15,
    moments: Sequence[str] = CMILC08_MOMENTS,
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> jax.Array:
    """Constrained-ILC mixing matrix ``A``, shape ``(n_band, 1 + len(moments))``.

    Column 0 is the CMB (ones, in CMB thermodynamic units); the others are the SEDs named in
    ``moments``, in order (keys in :func:`_moment_columns`).

    Parameters
    ----------
    freqs
        Band-centre frequencies [GHz], length ``n_band``.
    fiducial
        Spectral pivots ``beta_dust``, ``T_dust`` [K], ``beta_sync`` (concrete floats).
    moments
        SED keys to deproject.
    bandpasses
        Optional per-band ``Bandpass`` (``None`` = monochromatic) to band-average the SEDs.

    Differentiable in ``freqs`` and in the bandpass parameters; use ``Bandpass.smooth_tophat``
    for band-centre and bandwidth gradients. Raises ``ValueError`` on an unknown key or a
    length mismatch.
    """
    nu = jnp.asarray(freqs, dtype=float)
    if bandpasses is not None and len(bandpasses) != nu.shape[0]:
        raise ValueError(
            f"bandpasses (len {len(bandpasses)}) must match freqs (len {nu.shape[0]})."
        )
    cols = _moment_columns(nu, fiducial, bandpasses)
    unknown = [m for m in moments if m not in cols]
    if unknown:
        raise ValueError(f"unknown moment key(s) {unknown}; available: {sorted(cols)}")
    columns = [jnp.ones_like(nu)] + [cols[m] for m in moments]
    return jnp.stack(columns, axis=1)


# ---------------------------------------------------------------------------
# constrained-ILC weights
# ---------------------------------------------------------------------------


def _cilc_weights_from_cov(cov: jax.Array, A: jax.Array, e: jax.Array) -> jax.Array:
    """Constrained-ILC weights ``w = C⁻¹ A (Aᵀ C⁻¹ A)⁻¹ e``.

    ``cov`` is ``(..., n, n)``, ``A`` is ``(n, k)``, ``e`` is ``(k,)``; returns ``(..., n)`` with
    ``Aᵀ w = e``. Solved prewhitened (:func:`augr.nilc._whiten`): with ``C = D C̃ D`` and
    ``Ã = D⁻¹ A``, ``w = D⁻¹ C̃⁻¹ Ã (Ãᵀ C̃⁻¹ Ã)⁻¹ e``.
    """
    n, k = A.shape
    batch = cov.shape[:-2]
    ct, d = _whiten(cov)
    a_b = jnp.broadcast_to(A, (*batch, n, k)) / d[..., :, None]  # Ã = D⁻¹ A
    cia = jnp.linalg.solve(ct, a_b)  # (..., n, k) = C̃⁻¹ Ã
    atcia = jnp.einsum("...nk,...nl->...kl", a_b, cia)  # (..., k, k) = Ãᵀ C̃⁻¹ Ã
    e_b = jnp.broadcast_to(e, (*batch, k))
    x = jnp.linalg.solve(atcia, e_b[..., None])[..., 0]  # (..., k) = (Ãᵀ C̃⁻¹ Ã)⁻¹ e
    return jnp.einsum("...nk,...k->...n", cia, x) / d  # (..., n)


def _retained_k(k_full: int, n_act: int) -> int:
    """Leading columns of ``A`` kept with ``n_act`` active channels; at least 1 (the CMB)."""
    return max(1, min(k_full, n_act))


def _global_cilc_weights(beta, A, e, ridge, active, cov_weight=None):
    """Spatially constant cMILC weights per needlet band.

    The covariance and ``cov_weight`` are as in :func:`augr.nilc._global_weights`; the solve runs
    over the active channels only. Returns ``(weights (J, n_band), retained columns per band)``.
    """
    n_j, n_band, npix = beta.shape
    k_full = A.shape[1]
    ws = []
    cols = []
    for j in range(n_j):
        idx = np.nonzero(active[j])[0]
        k = _retained_k(k_full, len(idx))
        a_j = A[jnp.asarray(idx)][:, :k]
        e_j = e[:k]
        bj = beta[j][idx]  # (n_act, npix)
        if cov_weight is None:
            cov = (bj @ bj.T) / npix
        else:
            cov = ((bj * cov_weight) @ bj.T) / jnp.sum(cov_weight)
        w_act = _cilc_weights_from_cov(_ridge(cov, ridge), a_j, e_j)  # (n_act,)
        ws.append(jnp.zeros(n_band).at[jnp.asarray(idx)].set(w_act))
        cols.append(k)
    return jnp.stack(ws, axis=0), tuple(cols)


def _localized_cilc_weights(
    beta, A, e, localization_fwhm_arcmin, *, lmax, nside, n_iter, ridge, active
):
    """Per-pixel cMILC weights from a Gaussian-localized covariance.

    ``localization_fwhm_arcmin`` is as in :func:`augr.nilc._localized_weights`. Returns
    ``(weights (J, n_band, npix), retained columns per band)``.
    """
    n_j, n_band, _npix = beta.shape
    k_full = A.shape[1]
    fwhms = _per_band(localization_fwhm_arcmin, n_j)
    ws = []
    cols = []
    for j in range(n_j):
        if fwhms[j] is None:
            w, k = _global_cilc_weights(beta[j : j + 1], A, e, ridge, active[j : j + 1])
            ws.append(jnp.broadcast_to(w[0][:, None], (n_band, _npix)))
            cols.extend(k)
            continue
        idx = np.nonzero(active[j])[0]
        n_act = len(idx)
        k = _retained_k(k_full, n_act)
        a_j = A[jnp.asarray(idx)][:, :k]
        e_j = e[:k]
        bj = beta[j][idx]  # (n_act, npix)
        rows = [
            jnp.stack(
                [
                    _gaussian_smooth_map(
                        bj[i] * bj[m],
                        fwhms[j],
                        lmax=lmax,
                        nside=nside,
                        n_iter=n_iter,
                    )
                    for m in range(n_act)
                ],
                axis=0,
            )
            for i in range(n_act)
        ]
        cov = jnp.moveaxis(jnp.stack(rows, axis=0), 2, 0)  # (npix, n_act, n_act)
        w_act = _cilc_weights_from_cov(_ridge(cov, ridge), a_j, e_j)  # (npix, n_act)
        w = jnp.zeros((n_band, _npix)).at[jnp.asarray(idx)].set(w_act.T)
        ws.append(w)
        cols.append(k)
    return jnp.stack(ws, axis=0), tuple(cols)


# ---------------------------------------------------------------------------
# top-level driver
# ---------------------------------------------------------------------------


def cmilc_clean(
    band_qu,
    beam_fwhm_arcmin,
    freqs,
    *,
    lmax,
    nside,
    moments=CMILC08_MOMENTS,
    fiducial=FIDUCIAL_BK15,
    bandpasses=None,
    needlet_peaks=None,
    localization_fwhm_arcmin=None,
    localization_min_modes=None,
    common_fwhm_arcmin=None,
    n_iter=3,
    ridge=1e-10,
    beam_band_limit=0.1,
    clean_e=False,
    beam_shape_p=None,
    return_diagnostics=False,
    cov_weight=None,
):
    """Constrained-moment needlet ILC on per-band Q/U maps → :class:`augr.nilc.NILCResult`.

    Parameters
    ----------
    band_qu, lmax, nside, needlet_peaks, localization_fwhm_arcmin, localization_min_modes,
    common_fwhm_arcmin, n_iter, ridge, beam_band_limit, cov_weight
        As in :func:`augr.nilc.nilc_clean`.
    beam_fwhm_arcmin, beam_shape_p
        As in :func:`augr.nilc.nilc_clean`, but concrete (not traced).
    freqs
        Band-centre frequencies [GHz], length ``n_band``; concrete.
    moments
        Ordered SED keys to deproject (:func:`_moment_columns`), default :data:`CMILC08_MOMENTS`.
    fiducial
        Spectral pivots of the SEDs (default ``FIDUCIAL_BK15``).
    bandpasses
        Optional per-band ``Bandpass`` (``None`` = monochromatic). Pass the ones the sky was
        integrated over, so that the nulled SEDs match it.
    clean_e
        Also run an independent constrained solve on the E modes, with the same ``A``; needed by
        :meth:`augr.nilc.NILCResult.cleaned_qu`.
    return_diagnostics
        Also return a dict with ``mixing_matrix``, ``moments``, ``n_constraints`` and
        ``retained_columns_per_band``.

    Returns
    -------
    :class:`augr.nilc.NILCResult`, or ``(NILCResult, dict)`` if ``return_diagnostics``.
    """
    if cov_weight is not None and localization_fwhm_arcmin is not None:
        raise NotImplementedError(
            "cov_weight is implemented for global weights only; localized weights would "
            "need smooth(w * beta beta^T) / smooth(w), which is not validated."
        )
    check_band_limit(lmax, nside)
    # The active-channel gather needs concrete beams.
    beams = tuple(float(b) for b in beam_fwhm_arcmin)
    ps = None if beam_shape_p is None else tuple(float(p) for p in beam_shape_p)
    freqs = tuple(float(f) for f in freqs)
    if len(freqs) != len(beams):
        raise ValueError(
            f"freqs (len {len(freqs)}) and beam_fwhm_arcmin (len {len(beams)}) must both be n_band."
        )
    if bandpasses is not None and len(bandpasses) != len(freqs):
        raise ValueError(
            f"bandpasses (len {len(bandpasses)}) must match freqs (len {len(freqs)})."
        )
    if needlet_peaks is None:
        needlet_peaks = default_needlet_peaks(lmax)
    needlet_bands = cosine_needlet_bands(lmax, needlet_peaks)

    if clean_e:
        e_alm, b_alm, common_fwhm = common_resolution_eb(
            band_qu,
            beams,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            common_fwhm_arcmin=common_fwhm_arcmin,
            beam_shape_p=ps,
        )
    else:
        e_alm = None
        b_alm, common_fwhm = common_resolution_b_alm(
            band_qu,
            beams,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            common_fwhm_arcmin=common_fwhm_arcmin,
            beam_shape_p=ps,
        )
    # The mask sets array shapes, so it must be concrete. `common_fwhm` is jnp and becomes a
    # tracer under a surrounding trace; rebuild it from the floats and evaluate eagerly.
    with jax.ensure_compile_time_eval():
        active = np.asarray(_needlet_channel_mask(
            needlet_bands, beams,
            min(beams) if common_fwhm_arcmin is None else float(common_fwhm_arcmin),
            lmax, beam_band_limit, beam_shape_p=ps,
        ))

    A = moment_sed_vectors(
        freqs, fiducial=fiducial, moments=moments, bandpasses=bandpasses
    )  # (n_band, 1 + n_moments)
    e = jnp.zeros(A.shape[1]).at[0].set(1.0)

    patches = band_localization(
        needlet_bands, localization_fwhm_arcmin, localization_min_modes, len(beams)
    )

    def _cilc_weights(beta_field):
        if patches is None:
            return _global_cilc_weights(beta_field, A, e, ridge, active, cov_weight)
        return _localized_cilc_weights(
            beta_field,
            A,
            e,
            patches,
            lmax=lmax,
            nside=nside,
            n_iter=n_iter,
            ridge=ridge,
            active=active,
        )

    beta = needlet_beta(b_alm, needlet_bands, lmax=lmax, nside=nside)
    weights, cols = _cilc_weights(beta)
    cleaned = combine_needlets(weights, beta, needlet_bands, lmax=lmax, nside=nside, n_iter=n_iter)

    cleaned_e = None
    weights_e = None
    if clean_e:
        beta_e = needlet_beta(e_alm, needlet_bands, lmax=lmax, nside=nside)
        weights_e, _cols_e = _cilc_weights(beta_e)
        cleaned_e = combine_needlets(
            weights_e, beta_e, needlet_bands, lmax=lmax, nside=nside, n_iter=n_iter
        )

    result = NILCResult(
        cleaned_b_alm=cleaned,
        weights=weights,
        needlet_bands=needlet_bands,
        beam_fwhm_arcmin=beams,
        common_fwhm_arcmin=common_fwhm,
        lmax=int(lmax),
        nside=int(nside),
        n_iter=int(n_iter),
        cleaned_e_alm=cleaned_e,
        weights_e=weights_e,
        beam_shape_p=ps,
    )
    if return_diagnostics:
        info = {
            "mixing_matrix": A,
            "moments": tuple(moments),
            "n_constraints": int(A.shape[1]),
            "retained_columns_per_band": cols,
        }
        return result, info
    return result
