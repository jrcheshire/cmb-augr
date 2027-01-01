"""masking.py — cut-sky B-mode bandpowers from a masked Wiener filter (needs ``jaxht``).

    Q/U map  --jht.wiener(spin=2, prior=(C_EE, C_BB), N⁻¹)-->  E/B alm
             --jht.bandpower-->  raw C_ℓ^{BB}  --bin_spectrum-->  C_b^{rec}

The filter suppresses B power and leaks E into B, so the raw bandpowers are debiased:
``C_b^{true} = (C_b^{rec} − leak_b) / F_b`` (:func:`debias_bandpower`), with the transfer
``F_b`` from B-only maps and the additive leakage ``leak_b`` from E-only maps. This assumes a
fixed linear filter, so every solve must converge: check ``return_info=True``.

``F_b`` is exact only for the spectrum shape it is calibrated on, because a sharp mask couples
multipoles. For a spectrum of another shape (the tensor in ``∂/∂r``) use the exact window:
:func:`wiener_normal_matrix` → :func:`wiener_bb_response` → :func:`debiased_window`.

Conventions
-----------
* **Priors at r = 0**: lensed EE and lensing BB (``delensing.load_lensing_spectra``), held
  fixed so the filter does not depend on r.
* **Maps** are in the Galactic frame, RING ordering, HEALPix-internal Q/U, μK.
* **Masks are sharp.** The prior controls the E/B-ambiguous modes, so a taper only loses sky.
  :mod:`augr.pseudo_cl` has no prior and does need an apodized mask.
* **Beams**: the priors describe the data, so they carry the map's beam. ``F_b`` absorbs it.

See ``docs/cut_sky.md``.
"""

from __future__ import annotations

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import sht


def _require_jht():
    """Import jht, or raise an ImportError naming the ``[masking]`` extra."""
    try:
        import jht

        return jht
    except ImportError as exc:  # pragma: no cover - exercised only without jht
        raise ImportError(
            "augr.masking requires 'jht' (PyPI distribution 'jaxht'), which "
            "ships with the masking extra. Install it with:\n"
            "    pip install 'cmb-augr[masking]'\n"
            "or, in the development env:\n"
            "    pixi add --pypi 'jaxht>=0.4.0'"
        ) from exc


# ---------------------------------------------------------------------------
# masks
# ---------------------------------------------------------------------------


def gal_cut_mask(nside: int, b_cut_deg: float) -> jax.Array:
    """Sharp Galactic ``|b| >= b_cut_deg`` binary mask (1 = observed), RING.

    For Galactic-frame maps. ``b_cut_deg = 0`` is full sky. Not differentiable; see
    :func:`smooth_gal_cut_mask`.
    """
    import healpy as hp

    npix = hp.nside2npix(int(nside))
    theta = hp.pix2ang(int(nside), np.arange(npix))[0]  # colatitude [rad]
    lat_deg = 90.0 - np.degrees(theta)
    mask = (np.abs(lat_deg) >= float(b_cut_deg)).astype(np.float64)
    return jnp.asarray(mask)


def galactic_mask(nside: int, f_sky: float) -> jax.Array:
    """Sharp ``|b|``-cut binary mask with sky fraction ``f_sky``, up to pixelization.

    ``f_sky = 1 − sin(b_cut)``, so ``b_cut = arcsin(1 − f_sky)``.
    """
    b_cut_deg = float(np.degrees(np.arcsin(np.clip(1.0 - float(f_sky), -1.0, 1.0))))
    return gal_cut_mask(nside, b_cut_deg)


def _pixel_abs_lat_deg(nside: int) -> np.ndarray:
    """``|b|`` of each RING pixel centre [deg]."""
    import healpy as hp

    npix = hp.nside2npix(int(nside))
    theta = hp.pix2ang(int(nside), np.arange(npix))[0]
    return np.abs(90.0 - np.degrees(theta))


def smooth_gal_cut_mask(nside: int, b_cut_deg, width_deg) -> jax.Array:
    """Smooth ``|b|`` cut ``sigmoid((|b_p| − b_cut) / width)``, angles in degrees.

    Differentiable in ``b_cut_deg`` and ``width_deg``. The width is the apodization a MASTER
    estimator needs: keep it at about one pixel or more, since a narrower edge puts mask power
    above the band limit of a truncated mask transform.
    """
    lat = jnp.asarray(_pixel_abs_lat_deg(nside))
    return jax.nn.sigmoid((lat - jnp.asarray(b_cut_deg)) / jnp.asarray(width_deg))


def admission_rank(masks, *, check: bool = True) -> jax.Array:
    """Number of masks in a nested family ``(n_masks, npix)`` that admit each pixel, ``(npix,)``.

    ``A(p) = Σ_k M_k(p)``. For a nested family (e.g. the Planck ``HFI_Mask_GalPlane`` fields)
    each mask is a level set of ``A``, which :func:`level_set_mask` thresholds smoothly.
    ``check=True`` raises ``ValueError`` if the masks are not nested; the level sets of ``A``
    are then not the input masks.
    """
    m = jnp.asarray(masks)
    if m.ndim != 2:
        raise ValueError(f"masks must be (n_masks, npix), got shape {m.shape}.")
    if check:
        binary = np.asarray(m) > 0.5
        order = np.argsort(binary.sum(axis=1))
        for a, b in itertools.pairwise(order):
            if not np.all(binary[b][binary[a]]):
                raise ValueError(
                    f"masks are not nested: mask {a} admits pixels that mask {b} "
                    "cuts, so the summed rank field has no level-set meaning. "
                    "Pass check=False only if you know why that is acceptable."
                )
    return jnp.sum(m, axis=0)


def level_set_mask(rank, t, width: float = 0.15) -> jax.Array:
    """Smooth threshold of an admission-rank field: ``sigmoid((A − t) / width)``.

    Differentiable in ``t``, the sky-coverage coordinate; ``f_sky`` decreases monotonically
    with ``t``. At ``t = k − 0.5`` and small ``width`` this is the nested mask ``A >= k``.
    At integer ``t`` the pixels of rank ``t`` get weight 0.5.
    """
    return jax.nn.sigmoid((jnp.asarray(rank) - jnp.asarray(t)) / float(width))


def load_mask(path: str, *, nside: int | None = None, field: int = 0) -> jax.Array:
    """Load a HEALPix mask FITS as RING, optionally ``ud_grade``-d to ``nside``."""
    import healpy as hp

    m = np.asarray(hp.read_map(path, field=field), dtype=np.float64)
    if nside is not None and hp.get_nside(m) != int(nside):
        m = hp.ud_grade(m, int(nside))
    return jnp.asarray(m)


def f_sky_of(mask: jax.Array) -> float:
    """Mean mask weight ``⟨w⟩``.

    This is the mode-counting sky fraction for a binary mask only. An apodized mask needs
    ``w2²/w4`` (:class:`augr.pseudo_cl.MaskMoments`).
    """
    return float(jnp.mean(jnp.asarray(mask)))


# ---------------------------------------------------------------------------
# per-pixel inverse-noise
# ---------------------------------------------------------------------------


def inv_noise_map(
    hit_map: jax.Array, var_pix_ref: float, *, mask: jax.Array | None = None
) -> jax.Array:
    """Per-pixel inverse noise variance ``N⁻¹`` [μK⁻²] for the Wiener filter, ``(npix,)``.

    ``N⁻¹(p) = H(p) / (var_pix_ref · max(H))``, and 0 where ``H = 0`` or ``mask <= 0``. The
    filter has no separate mask argument, so the mask must be folded in here.

    Parameters
    ----------
    hit_map
        Relative exposure ``(npix,)``, any positive scaling.
    var_pix_ref
        Polarization noise variance per pixel [μK²] at the maximum-exposure pixel.
    mask
        Optional ``(npix,)`` mask. Only its sign is used: positive weights count as 1.
    """
    h = jnp.asarray(hit_map)
    hmax = jnp.max(h)
    inv = jnp.where(h > 0, h / (float(var_pix_ref) * hmax), 0.0)
    if mask is not None:
        inv = inv * (jnp.asarray(mask) > 0)
    return inv


def var_pix_ref_from_noise(
    noise_qu: jax.Array, hit_map: jax.Array, mask: jax.Array
) -> float:
    """``var_pix_ref`` [μK²] for :func:`inv_noise_map` from a noise-only Q/U realization.

    Averages ``(Q² + U²)/2 · H(p)/max(H)`` over observed pixels, which gives the variance at
    the maximum-exposure pixel.

    Parameters
    ----------
    noise_qu
        Noise-only Q/U maps ``(2, npix)`` [μK].
    hit_map
        Relative exposure ``(npix,)``, the one passed to :func:`inv_noise_map`.
    mask
        ``(npix,)``; pixels with ``mask <= 0`` or zero hits are excluded.
    """
    h = jnp.asarray(hit_map)
    obs = (jnp.asarray(mask) > 0) & (h > 0)
    p = (noise_qu[0] ** 2 + noise_qu[1] ** 2) * (h / jnp.max(h))
    return float(jnp.mean(p[obs]) / 2.0)


# ---------------------------------------------------------------------------
# masked-Wiener B-mode estimator
# ---------------------------------------------------------------------------


def wiener_preconditioner(
    inv_noise: jax.Array,
    cl_ee_prior: jax.Array,
    cl_bb_prior: jax.Array,
    *,
    nside: int,
    lmax: int,
    ell_split: int | None = 32,
):
    """``jht.WienerPreconditioner`` for :func:`masked_wiener_eb_alm` at fixed ``N⁻¹`` and priors.

    ℓ-diagonal ``1 + C_ℓ n̄``, with the exact operator block on ``ℓ <= ell_split`` (``None`` =
    diagonal only). It changes the iteration count, not the solution. Build it eagerly, once
    per ``(inv_noise, prior)``: the block costs ``2((ell_split+1)² − 4)`` operator applications.
    """
    jht = _require_jht()
    return jht.wiener_preconditioner(
        (jnp.asarray(cl_ee_prior), jnp.asarray(cl_bb_prior)),
        int(nside),
        int(lmax),
        spin=2,
        inv_noise=jnp.asarray(inv_noise),
        ell_split=ell_split,
    )


def masked_wiener_eb_alm(
    qu_map: jax.Array,
    inv_noise: jax.Array,
    cl_ee_prior: jax.Array,
    cl_bb_prior: jax.Array,
    *,
    nside: int,
    lmax: int,
    max_iter: int = 1000,
    tol: float = 1e-8,
    precond=None,
    return_info: bool = False,
):
    """Wiener-filtered E/B alm ``(2, n_alm)`` of a masked Q/U map ``(2, npix)``.

    Solves ``(SᵀN⁻¹S + C⁻¹) a = SᵀN⁻¹ m`` by conjugate gradients on the prior-whitened system.

    Parameters
    ----------
    qu_map
        Q/U map ``(2, npix)`` [μK].
    inv_noise
        :func:`inv_noise_map` ``(npix,)`` [μK⁻²], mask folded in.
    cl_ee_prior, cl_bb_prior
        Signal priors ``(lmax+1,)`` [μK²], with the map's beam applied.
    max_iter, tol
        Iteration budget and relative-residual tolerance.
    precond
        :func:`wiener_preconditioner` built for the same ``inv_noise`` and priors.
    return_info
        Also return ``jht.SolveInfo(n_iter, rel_residual)``. ``rel_residual > tol`` means the
        solve stopped unconverged at ``max_iter``; nothing else reports that.
    """
    jht = _require_jht()
    cl_ee = jnp.asarray(cl_ee_prior)
    cl_bb = jnp.asarray(cl_bb_prior)
    return jht.wiener(
        jnp.asarray(qu_map),
        (cl_ee, cl_bb),
        int(nside),
        int(lmax),
        spin=2,
        inv_noise=jnp.asarray(inv_noise),
        max_iter=max_iter,
        tol=tol,
        precond=precond,
        return_info=return_info,
    )


def masked_wiener_bb(
    qu_map: jax.Array,
    inv_noise: jax.Array,
    cl_ee_prior: jax.Array,
    cl_bb_prior: jax.Array,
    *,
    nside: int,
    lmax: int,
    max_iter: int = 1000,
    tol: float = 1e-8,
    precond=None,
    return_info: bool = False,
):
    """Raw per-ℓ ``C_ℓ^{BB}`` ``(lmax+1,)`` of the Wiener-filtered map, before any debias.

    Suppressed by the filter and contaminated by E→B leakage: bin it and apply
    :func:`debias_bandpower`. Arguments as in :func:`masked_wiener_eb_alm`; ``return_info``
    gives ``(cl, SolveInfo)``. Differentiable in the map and the noise level.
    """
    jht = _require_jht()
    out = masked_wiener_eb_alm(
        qu_map,
        inv_noise,
        cl_ee_prior,
        cl_bb_prior,
        nside=nside,
        lmax=lmax,
        max_iter=max_iter,
        tol=tol,
        precond=precond,
        return_info=return_info,
    )
    eb_alm, info = out if return_info else (out, None)
    cl_bb = jht.bandpower(eb_alm, int(lmax), spin=2)[1]  # C_BB channel
    return (cl_bb, info) if return_info else cl_bb


def bin_spectrum(cl: jax.Array, bin_matrix: jax.Array, ell_min: int) -> jax.Array:
    """Bin a per-ℓ spectrum (indexed from ℓ = 0) → ``(n_bins,)``.

    ``bin_matrix`` is ``(n_bins, n_ells)`` with columns starting at ``ell_min``, as in
    ``SignalModel.bin_matrix``.
    """
    bm = jnp.asarray(bin_matrix)
    n_ells = bm.shape[1]
    seg = jnp.asarray(cl)[int(ell_min) : int(ell_min) + n_ells]
    return bm @ seg


# ---------------------------------------------------------------------------
# debias: multiplicative transfer (B-only) + additive E→B leakage (E-only)
# ---------------------------------------------------------------------------


def transfer_function(rec_binned_b_only: jax.Array, true_binned_bb: jax.Array) -> jax.Array:
    """Transfer ``F_b = ⟨C_b^{rec}⟩ / C_b^{true}`` from B-only maps.

    ``rec_binned_b_only`` is ``(n_sims, n_bins)``, averaged here, or an averaged ``(n_bins,)``.
    ``true_binned_bb`` is the input BB in the same bins.
    """
    rec = jnp.asarray(rec_binned_b_only)
    mean_rec = jnp.mean(rec, axis=0) if rec.ndim == 2 else rec
    return mean_rec / jnp.asarray(true_binned_bb)


def leakage_template(rec_binned_e_only: jax.Array) -> jax.Array:
    """Additive E→B leakage ``⟨C_b^{BB,leak}⟩`` from E-only maps, ``(n_bins,)``.

    ``rec_binned_e_only`` is ``(n_sims, n_bins)``, averaged here, or ``(n_bins,)``.
    """
    rec = jnp.asarray(rec_binned_e_only)
    return jnp.mean(rec, axis=0) if rec.ndim == 2 else rec


def debias_bandpower(rec_binned: jax.Array, transfer: jax.Array, leakage: jax.Array) -> jax.Array:
    """Debiased binned BB, ``(C_b^{rec} − leakage_b) / F_b``."""
    return (jnp.asarray(rec_binned) - jnp.asarray(leakage)) / jnp.asarray(transfer)


# ---------------------------------------------------------------------------
# exact bandpower window: the filter's dense B→B response
# ---------------------------------------------------------------------------


def _dof_ell(lmax: int) -> np.ndarray:
    """Multipole of each spin-2 real DOF in jht's ``[E, B]`` layout, ``(n_dof,)``."""
    import healpy as hp

    jht = _require_jht()
    ell, m = hp.Alm.getlm(int(lmax))
    unit = np.where(m > 0, 1.0 + 1.0j, 1.0 + 0.0j)

    def to_real(v):
        return np.asarray(jht.alm_to_real(jnp.asarray(np.stack([v, v])), int(lmax), spin=2))

    return np.rint(to_real(ell * unit) / to_real(unit)).astype(int)


def _symmetrize_inplace(a: np.ndarray, block: int = 2048) -> None:
    """``a <- (a + aᵀ)/2`` block by block, without a full-size temporary."""
    n = a.shape[0]
    for i in range(0, n, block):
        ii = slice(i, i + block)
        a[ii, ii] = 0.5 * (a[ii, ii] + a[ii, ii].T)
        for j in range(i + block, n, block):
            jj = slice(j, j + block)
            u = 0.5 * (a[ii, jj] + a[jj, ii].T)
            a[ii, jj] = u
            a[jj, ii] = u.T


def _normal_apply(x, w, nside: int, lmax: int):
    """``A x = T Sᵀ diag(w) S T⁻¹ x`` on one real-DOF vector; ``w`` is ``(1, npix)``."""
    jht = _require_jht()
    a = jht.real_to_alm(x, lmax, spin=2)
    t = {} if (tab := sht.tables_for(nside, lmax, 2)) is None else {"tables": tab}
    mp = w * jht.synthesis(a, nside, lmax, spin=2, **t)
    return jht.alm_to_real(jht.adjoint_synthesis(mp, nside, lmax, spin=2, **t), lmax, spin=2)


def _prior_pw(cl_ee_prior, cl_bb_prior, ell: np.ndarray, lmax: int) -> np.ndarray:
    """Per-DOF ``√C_prior`` in the ``[E, B]`` layout; 0 where the prior is not positive."""
    n_e = ell.size // 2
    cl_ee = np.clip(np.asarray(cl_ee_prior, dtype=np.float64)[: lmax + 1], 0.0, None)
    cl_bb = np.clip(np.asarray(cl_bb_prior, dtype=np.float64)[: lmax + 1], 0.0, None)
    return np.sqrt(np.concatenate([cl_ee[ell[:n_e]], cl_bb[ell[n_e:]]]))


def wiener_normal_matrix(
    inv_noise: jax.Array, *, nside: int, lmax: int, batch: int = 64, verbose: bool = False
) -> np.ndarray:
    """Dense spin-2 normal matrix ``A = T Sᵀ diag(N⁻¹) S T⁻¹`` of the masked-Wiener solve.

    ``(n_dof, n_dof)`` float64 in jht's real-DOF basis (``[E, B]``, ℓ < 2 dropped; ``n_dof =
    jht.n_dof(lmax, 2)``). Costs ``n_dof`` operator applications and ``8 n_dof²`` bytes, which
    grows as ``lmax⁴``: 44 GB at lmax 192. ``A`` is linear in ``inv_noise``, so one matrix at
    unit noise serves every ``var_pix_ref`` of the same mask and hit map.

    ``batch`` unit vectors are applied at a time; ``verbose`` prints progress.
    """
    import time
    jht = _require_jht()
    nside, lmax, batch = int(nside), int(lmax), int(batch)
    n = int(jht.n_dof(lmax, 2))
    w = jnp.asarray(inv_noise)[None, :]

    @jax.jit
    def rows(start):
        idx = start + jnp.arange(batch)
        units = (idx[:, None] == jnp.arange(n)[None, :]).astype(jnp.float64)
        return jax.vmap(lambda x: _normal_apply(x, w, nside, lmax))(units)

    out = np.empty((n, n))
    starts = range(0, n, batch)
    every = max(1, len(starts) // 20)
    t0 = time.perf_counter()
    for i, s in enumerate(starts):
        out[s : s + batch] = np.asarray(rows(s))[: n - s]  # A e_j is row j (A = Aᵀ)
        if verbose and (i + 1) % every == 0:
            done = min(s + batch, n)
            dt = time.perf_counter() - t0
            print(f"wiener_normal_matrix: {done}/{n} columns, {dt / done * 1e3:.1f} ms/column, "
                  f"ETA {dt / done * (n - done) / 60:.1f} min", flush=True)
    _symmetrize_inplace(out)
    return out


def _whitened_cholesky(
    normal, cl_ee_prior, cl_bb_prior, *, lmax, scale, overwrite, block, clean, stage=None
):
    """Host LAPACK Cholesky of ``M + I``, ``M = P (scale·A) P``: ``(chol, pw, ell)``.

    ``chol`` is the Fortran-ordered lower factor (``clean=False`` leaves the input's values
    above the diagonal), ``pw`` the per-DOF ``√C_prior``, ``ell`` the per-DOF multipole.
    ``overwrite=True`` factors ``normal`` in place (C-contiguous float64 only).
    """
    from scipy.linalg import lapack

    lmax = int(lmax)
    ell = _dof_ell(lmax)
    n = ell.size
    if np.shape(normal) != (n, n):
        raise ValueError(f"normal must be ({n}, {n}) for lmax={lmax}, got {np.shape(normal)}")
    pw = _prior_pw(cl_ee_prior, cl_bb_prior, ell, lmax)

    if overwrite:
        m = normal
        if not (isinstance(m, np.ndarray) and m.dtype == np.float64 and m.flags.c_contiguous):
            raise ValueError("overwrite=True needs a C-contiguous float64 ndarray")
    else:
        m = np.array(normal, dtype=np.float64, order="C")
    for s in range(0, n, block):
        m[s : s + block] *= (float(scale) * pw[s : s + block, None]) * pw[None, :]
    m.flat[:: n + 1] += 1.0

    # m is symmetric and C-ordered, so m.T is the same matrix in Fortran order: LAPACK
    # factors it in place.
    if stage is not None:
        stage("M + I")
    chol, info = lapack.dpotrf(m.T, lower=1, overwrite_a=1, clean=int(clean))
    if stage is not None:
        stage("dpotrf")
    if info != 0:
        raise np.linalg.LinAlgError(f"dpotrf failed (info={info}): M + I is not positive definite")
    return chol, pw, ell


def wiener_bb_response(
    normal: np.ndarray,
    cl_ee_prior: jax.Array,
    cl_bb_prior: jax.Array,
    *,
    lmax: int,
    scale: float = 1.0,
    overwrite: bool = False,
    block: int = 2048,
    verbose: bool = False,
) -> np.ndarray:
    """Exact B→B response ``K`` ``(lmax+1, lmax+1)`` of the converged masked-Wiener estimator.

    ``E[Ĉ_ℓ'^BB] = Σ_ℓ K[ℓ', ℓ] C_ℓ^BB`` for a noise-free B-only map with (beamed) spectrum
    ``C^BB``, where ``Ĉ^BB`` is :func:`masked_wiener_bb` with the same ``N⁻¹`` and priors.

    With ``M = P (scale·A) P`` and ``P = diag(√C_prior)`` the map-to-alm operator is
    ``P [I − (M+I)⁻¹] P⁻¹``. Its BB block needs only ``[(M+I)⁻¹]_BB = (L_BB L_BBᵀ)⁻¹`` from
    the Cholesky factor of ``M + I``, since B is the trailing half.

    Parameters
    ----------
    normal
        :func:`wiener_normal_matrix`.
    cl_ee_prior, cl_bb_prior
        The filter's beamed priors. The B prior must be positive on ℓ = 2..lmax.
    scale
        Multiplies ``normal`` (``N⁻¹ → scale·N⁻¹``).
    overwrite
        Factor ``normal`` in place, which saves a copy of ``8 n_dof²`` bytes; ``normal`` must
        be a C-contiguous float64 ndarray.
    verbose
        Print the time of each stage.

    NumPy/LAPACK, not traced: about ``n_dof³/3`` flops.
    """
    import time

    from scipy.linalg import lapack

    t0 = time.perf_counter()

    def stage(name):
        if verbose:
            print(f"wiener_bb_response: {name} done at {time.perf_counter() - t0:.0f} s", flush=True)

    lmax = int(lmax)
    cl_bb = np.asarray(cl_bb_prior, dtype=np.float64)[: lmax + 1]
    if np.any(cl_bb[2:] <= 0.0):
        raise ValueError("cl_bb_prior must be positive on ell = 2..lmax (the response divides by it)")
    chol, _pw, ell = _whitened_cholesky(
        normal, cl_ee_prior, cl_bb, lmax=lmax, scale=scale, overwrite=overwrite, block=block,
        clean=False, stage=stage,
    )
    n_e = ell.size // 2
    inv_bb, info = lapack.dpotri(chol[n_e:, n_e:], lower=1, overwrite_c=1)
    stage("dpotri")
    if info != 0:
        raise np.linalg.LinAlgError(f"dpotri failed (info={info})")

    # S[ℓ', ℓ] = Σ_{d'∈ℓ', d∈ℓ} G²_{d'd}, G = I − inv_bb, from the lower triangle only:
    # S = T + Tᵀ − D, T the d' >= d part, D the diagonal (counted in both).
    ell_b = ell[n_e:]
    n_b = ell_b.size
    hot = np.zeros((n_b, lmax + 1))
    hot[np.arange(n_b), ell_b] = 1.0
    t = np.zeros((lmax + 1, lmax + 1))
    for s in range(0, n_b, block):
        e = min(s + block, n_b)
        g = -np.tril(inv_bb[s:e, :e], k=s)
        g[np.arange(e - s), np.arange(s, e)] += 1.0
        t += hot[s:e].T @ ((g * g) @ hot[:e])
    d = np.zeros(lmax + 1)
    np.add.at(d, ell_b, (1.0 - np.diagonal(inv_bb)) ** 2)
    s_sum = t + t.T - np.diag(d)
    stage("accumulate")

    ells = np.arange(lmax + 1)
    ok = ells >= 2
    ratio = np.zeros((lmax + 1, lmax + 1))
    ratio[np.ix_(ok, ok)] = cl_bb[ok][:, None] / cl_bb[ok][None, :]
    return s_sum * ratio / (2.0 * ells + 1.0)[:, None]


def debiased_window(
    K: np.ndarray,
    bin_matrix: jax.Array,
    ell_min: int,
    *,
    common_fwhm_arcmin: float,
    transfer: jax.Array,
) -> tuple[np.ndarray, np.ndarray]:
    """Bandpower window of the debiased Wiener bandpowers: ``(W, ells)``.

    ``W[b, ℓ] = Σ_ℓ' bin_matrix[b, ℓ'] K[ℓ', ℓ] B_c,ℓ² / F_b``, so ``E[debiased_b] = W @ C``
    for a beam-free B spectrum ``C`` on ``ells = ell_min..lmax``. ``W`` extends past the last
    bin because higher multipoles leak in. ``K`` is :func:`wiener_bb_response`, ``B_c`` the
    Gaussian beam of ``common_fwhm_arcmin``, and ``transfer`` the same ``F_b`` that debiased
    the data. Use as ``SignalModel(bandpower_window=W, bandpower_window_ells=ells)`` with
    ``ell_max = lmax``.
    """
    from .instrument import beam_bl

    k = np.asarray(K)
    lmax = k.shape[0] - 1
    bm = np.asarray(bin_matrix)
    n_ells = bm.shape[1]
    ells = np.arange(int(ell_min), lmax + 1)
    bl2 = np.asarray(beam_bl(jnp.asarray(ells, dtype=float), float(common_fwhm_arcmin))) ** 2
    rows = bm @ k[int(ell_min) : int(ell_min) + n_ells, int(ell_min) :]
    return rows * bl2[None, :] / np.asarray(transfer)[:, None], ells


def analytic_transfer(
    K: np.ndarray,
    bin_matrix: jax.Array,
    ell_min: int,
    *,
    common_fwhm_arcmin: float,
    true_cl_bb: jax.Array,
) -> np.ndarray:
    """Noise-free transfer ``F_b = bin(K B_c² C) / bin(C)``, a check of ``K`` against the MC.

    ``true_cl_bb`` is the beam-free input B spectrum on ℓ = 0..lmax. The debias itself uses
    the MC :func:`transfer_function`.
    """
    from .instrument import beam_bl

    k = np.asarray(K)
    lmax = k.shape[0] - 1
    cl = np.asarray(true_cl_bb, dtype=np.float64)[: lmax + 1]
    bl2 = np.asarray(beam_bl(jnp.arange(lmax + 1, dtype=float), float(common_fwhm_arcmin))) ** 2
    rec = k @ (bl2 * cl)
    num = np.asarray(bin_spectrum(rec, bin_matrix, ell_min))
    return num / np.asarray(bin_spectrum(cl, bin_matrix, ell_min))


# ---------------------------------------------------------------------------
# dense direct solve: one Cholesky per filter in place of a CG per map
# ---------------------------------------------------------------------------


class WienerFactor(eqx.Module):
    """Cholesky factor of the prior-whitened masked-Wiener system, from :func:`wiener_factor`.

    ``chol_t`` is the transpose ``Lᵀ`` (upper triangular, row-major) of the lower factor of
    ``M + I = L Lᵀ``, with ``M = P (A / var_pix_ref) P``, ``A`` the unit-noise
    :func:`wiener_normal_matrix` and ``P = diag(pw)``, ``pw = √C_prior`` per DOF.

    Pass it to a jitted function as an argument: a closed-over array is compiled into the
    executable as a constant.
    """

    chol_t: jax.Array
    pw: jax.Array
    var_pix_ref: float = eqx.field(static=True)
    lmax: int = eqx.field(static=True)


def wiener_factor(
    normal,
    cl_ee_prior,
    cl_bb_prior,
    *,
    lmax: int,
    var_pix_ref: float,
    on_device: bool = False,
    overwrite: bool = False,
    block: int = 2048,
) -> WienerFactor:
    """Factor the masked-Wiener system once, for :func:`masked_wiener_eb_alm_dense`.

    Costs ``n_dof³/3`` flops and ``8 n_dof²`` bytes per copy of ``A``. Memory grows as
    ``lmax⁴`` (44 GB at lmax 192), so this serves low-ℓ filters.

    Parameters
    ----------
    normal
        :func:`wiener_normal_matrix` at **unit** noise, ``inv_noise_map(hits, 1.0, mask=...)``.
    cl_ee_prior, cl_bb_prior
        The same beamed priors as the CG path.
    var_pix_ref
        Noise level [μK²]; the filter is that of ``inv_noise_map(hits, var_pix_ref, mask=...)``.
    on_device
        ``False`` factors with host LAPACK and copies the factor to the default JAX device.
        ``True`` factors on the device, with 2-3 copies of ``A`` in device memory. Do not use
        it at large ``n_dof``: with JAX 0.10.1 on a GB200 the GPU Cholesky factor is wrong at
        ``n_dof`` = 74,490 (lmax 192), though exact at 47,000.
    overwrite
        Host route only: factor ``normal`` in place (C-contiguous float64 ndarray).

    The host threads follow ``OPENBLAS_NUM_THREADS``, which falls back to ``OMP_NUM_THREADS``;
    set it explicitly where a batch system pins the latter to 1.
    """
    lmax = int(lmax)
    scale = 1.0 / float(var_pix_ref)
    if not on_device:
        chol, pw, _ell = _whitened_cholesky(
            normal, cl_ee_prior, cl_bb_prior, lmax=lmax, scale=scale, overwrite=overwrite,
            block=block, clean=True,
        )
        # chol is the Fortran-ordered L, so chol.T is C-ordered Lᵀ: no copy on the host.
        chol_t = jnp.asarray(chol.T)
        del chol
        return WienerFactor(chol_t, jnp.asarray(pw), var_pix_ref=float(var_pix_ref), lmax=lmax)

    ell = _dof_ell(lmax)
    n = ell.size
    if np.shape(normal) != (n, n):
        raise ValueError(f"normal must be ({n}, {n}) for lmax={lmax}, got {np.shape(normal)}")
    pw = jnp.asarray(_prior_pw(cl_ee_prior, cl_bb_prior, ell, lmax))
    idx = jnp.arange(n)

    def whiten(a, pw):
        return (a * (scale * pw[:, None]) * pw[None, :]).at[idx, idx].add(1.0)

    m = jax.jit(whiten, donate_argnums=0)(jnp.array(normal, dtype=jnp.float64), pw)
    # Transposed inside the jit, where it costs no extra buffer.
    chol_t = jax.jit(lambda m: jnp.linalg.cholesky(m).T, donate_argnums=0)(m)
    if not bool(jnp.all(jnp.isfinite(jnp.diagonal(chol_t)))):
        raise np.linalg.LinAlgError("device Cholesky failed: M + I is not positive definite")
    return WienerFactor(chol_t, pw, var_pix_ref=float(var_pix_ref), lmax=lmax)


def _solve_block(n: int) -> int:
    """Block size of :func:`_blocked_sweeps`: ``n // 32``, held within [64, 1024]."""
    return min(max(n // 32, 64), 1024)


def _dense_solve(factor: WienerFactor, b: jax.Array) -> jax.Array:
    """``(M + I)⁻¹`` applied to each row of ``b`` ``(n_rhs, n_dof)``, without copying the factor.

    The system is symmetric, so derivatives in ``b`` are the same solve. The factor is held
    fixed.
    """
    u = jax.lax.stop_gradient(factor.chol_t)
    return jax.lax.custom_linear_solve(
        lambda x: (x @ u.T) @ u, b, lambda _, r: _blocked_sweeps(u, r), symmetric=True
    )


def _blocked_sweeps(u: jax.Array, b: jax.Array) -> jax.Array:
    """Solve ``Uᵀ U y = b`` for each row of ``b``, ``U`` upper triangular, row-major.

    Copies one block row of ``U`` at a time. A single triangular solve on ``U`` can copy all of
    it, since LAPACK and cuBLAS take column-major input. Two details keep XLA from copying
    ``U`` here: the barriers make each block wait for the previous one (otherwise every block
    row is loaded up front), and the diagonal blocks are passed as lower-triangular transposes
    (otherwise ``U`` is converted to column-major inside a loop).
    """
    from jax.scipy.linalg import solve_triangular

    barrier = jax.lax.optimization_barrier
    n = u.shape[0]
    nb = _solve_block(n)
    spans = [(i, min(i + nb, n)) for i in range(0, n, nb)]

    rem, zs = b, []
    for i, j in spans:
        u, rem = barrier((u, rem))
        z = solve_triangular(u[i:j, i:j].T, rem[:, : j - i].T, lower=True).T
        zs.append(z)
        rem = rem[:, j - i :] - z @ u[i:j, j:]

    y = b[:, :0]
    for (i, j), z in zip(reversed(spans), reversed(zs), strict=True):
        u, y = barrier((u, y))
        r = z - y @ u[i:j, j:].T
        yk = solve_triangular(u[i:j, i:j].T, r.T, lower=True, trans="T").T
        y = jnp.concatenate([yk, y], axis=1)
    return y


def masked_wiener_eb_alm_dense(
    qu_maps: jax.Array,
    inv_noise: jax.Array,
    factor: WienerFactor,
    *,
    nside: int,
    lmax: int,
    return_info: bool = False,
):
    """Wiener-filtered E/B alm of a stack of Q/U maps, by a direct solve with ``factor``.

    Solves the system of :func:`masked_wiener_eb_alm` for all maps at once. Differentiable in
    the maps; the factor is held fixed.

    Parameters
    ----------
    qu_maps
        ``(n, 2, npix)`` → ``(n, 2, n_alm)``, or one ``(2, npix)`` map → ``(2, n_alm)``.
    inv_noise
        The filter the factor encodes, ``inv_noise_map(hits, factor.var_pix_ref, mask=...)``.
    factor
        :func:`wiener_factor` at the same ``lmax``.
    return_info
        Also return ``jht.SolveInfo`` with ``n_iter`` 0 and the relative residual
        ``‖(M + I) y − P b‖ / ‖P b‖`` per map, evaluated with the matrix-free operator of
        ``inv_noise``. A factor built for another mask, hit map or ``var_pix_ref`` gives an
        O(1) residual.
    """
    jht = _require_jht()
    nside, lmax = int(nside), int(lmax)
    if lmax != factor.lmax:
        raise ValueError(f"factor was built at lmax={factor.lmax}, not {lmax}")
    qu = jnp.asarray(qu_maps)
    single = qu.ndim == 2
    legs = qu[None] if single else qu
    w = jnp.asarray(inv_noise)[None, :]
    pw = factor.pw

    t = {} if (tab := sht.tables_for(nside, lmax, 2)) is None else {"tables": tab}

    def rhs(m):
        return pw * jht.alm_to_real(
            jht.adjoint_synthesis(w * m, nside, lmax, spin=2, **t), lmax, spin=2
        )

    b = jax.vmap(rhs)(legs)
    y = _dense_solve(factor, b)
    alm = jax.vmap(lambda v: jht.real_to_alm(pw * v, lmax, spin=2))(y)
    alm = alm[0] if single else alm
    if not return_info:
        return alm
    r = jax.vmap(lambda v: pw * _normal_apply(pw * v, w, nside, lmax) + v)(y) - b
    bn = jnp.linalg.norm(b, axis=1)
    rel = jnp.linalg.norm(r, axis=1) / jnp.where(bn > 0, bn, 1.0)
    rel = rel[0] if single else rel
    info = jht.SolveInfo(n_iter=jnp.zeros_like(rel, dtype=jnp.int32), rel_residual=rel)
    return alm, info


def masked_wiener_bb_dense(
    qu_maps: jax.Array,
    inv_noise: jax.Array,
    factor: WienerFactor,
    *,
    nside: int,
    lmax: int,
    return_info: bool = False,
):
    """Raw per-ℓ ``C_ℓ^{BB}`` via :func:`masked_wiener_eb_alm_dense`, before any debias.

    ``(n, lmax+1)`` for a ``(n, 2, npix)`` stack, ``(lmax+1,)`` for one map. The direct-solve
    counterpart of :func:`masked_wiener_bb`.
    """
    jht = _require_jht()
    out = masked_wiener_eb_alm_dense(
        qu_maps, inv_noise, factor, nside=nside, lmax=lmax, return_info=return_info
    )
    eb_alm, info = out if return_info else (out, None)

    def bb(a):
        return jht.bandpower(a, int(lmax), spin=2)[1]

    cl = bb(eb_alm) if eb_alm.ndim == 2 else jax.vmap(bb)(eb_alm)
    return (cl, info) if return_info else cl


def normal_matrix_mismatch(normal, inv_noise: jax.Array, *, nside: int, lmax: int,
                           seed: int = 0) -> float:
    """``‖A v − op(v)‖ / ‖op(v)‖`` for one random ``v``: does ``normal`` describe ``inv_noise``?

    ``op`` is the matrix-free normal operator of ``inv_noise``. A matrix built for another
    mask, hit map or noise scale gives O(1).
    """
    nside, lmax = int(nside), int(lmax)
    n = np.shape(normal)[0]
    v = np.random.default_rng(seed).standard_normal(n)
    av = np.asarray(normal @ v) if isinstance(normal, np.ndarray) else np.asarray(
        jnp.asarray(normal) @ jnp.asarray(v))
    ov = np.asarray(_normal_apply(jnp.asarray(v), jnp.asarray(inv_noise)[None, :], nside, lmax))
    return float(np.linalg.norm(av - ov) / np.linalg.norm(ov))
