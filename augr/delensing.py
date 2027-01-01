"""Self-consistent quadratic-estimator (QE) delensing for Fisher forecasting.

Computes the reconstruction noise N_0 of the five QE estimators (TT, TE, TB, EE,
EB) and their minimum-variance (MV) combination, the residual lensing BB after
delensing, and the iteration that updates both. CMB spectra are C_ell in μK²;
φφ is dimensionless; arrays are indexed by integer ell from 0.

  - Flat-sky: Gauss-Legendre quadrature over the azimuthal angle with the Hu &
    Okamoto (2002) Table 1 weights. ~1% from CAMB for ℓ > 5.
  - Full-sky: Wigner-3j coupling, Smith et al. (2012) Eq. 6-7. Correct at low ℓ;
    the first-order gradient expansion limits lensed BB to ~2% at ℓ ~ 50.

References: Hu & Okamoto (2002), astro-ph/0111606; Okamoto & Hu (2003),
astro-ph/0301031; Smith et al. (2012), arXiv:1010.0048; Trendafilova, Hotinli &
Meyers (2024), JCAP 06, 017, arXiv:2312.02954 (CLASS_delens).
"""

from __future__ import annotations

import atexit
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from augr.parallel import cpu_count as _cpu_count

# ---------------------------------------------------------------------------
# Per-L parallelism of the numpy full-sky N_0 and lensing-kernel drivers.
# The loop over L runs on a lazily created, reused ProcessPoolExecutor (processes,
# because the Wigner recursion is a Python loop that holds the GIL). Workers must be
# module-level functions bound with functools.partial, so that spawn can pickle them.
# AUGR_DELENS_WORKERS sets the worker count; set it to 1 under an outer
# multiprocessing caller to avoid oversubscription.
# ---------------------------------------------------------------------------
_PER_L_WORKERS = int(os.environ.get("AUGR_DELENS_WORKERS",
                                     str(_cpu_count())))

_PER_L_POOL: ProcessPoolExecutor | None = None
_force_serial: bool = False  # set by compute_n0_mv(max_workers=1)


def _get_per_L_pool() -> ProcessPoolExecutor | None:
    """Return the module-level lazy ProcessPoolExecutor (None if disabled)."""
    if _PER_L_WORKERS <= 1 or _force_serial:
        return None
    global _PER_L_POOL
    if _PER_L_POOL is None:
        _PER_L_POOL = ProcessPoolExecutor(
            max_workers=_PER_L_WORKERS,
            mp_context=mp.get_context("spawn"),
        )
    return _PER_L_POOL


@atexit.register
def _shutdown_per_L_pool() -> None:
    if _PER_L_POOL is not None:
        _PER_L_POOL.shutdown(wait=False, cancel_futures=True)


def _per_L_map(per_L_fn, L_samples):
    """Return ``[per_L_fn(L) for L in L_samples]``, on the process pool when enabled.

    ``per_L_fn`` must be picklable: a ``functools.partial`` of a module-level
    function, with numpy (not jnp) array arguments to keep serialisation cheap.
    """
    pool = _get_per_L_pool()
    if pool is None or len(L_samples) <= 1:
        return [per_L_fn(L) for L in L_samples]
    return list(pool.map(per_L_fn, L_samples))

# Data file locations
_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_UNLENSED_FILE = os.path.join(_DATA_DIR, "camb_unlensed_cls.dat")
DEFAULT_LENSED_FILE = os.path.join(_DATA_DIR, "camb_lensed_cls.dat")
DEFAULT_CLPP_FILE = os.path.join(_DATA_DIR, "camb_clpp.dat")


@dataclass(frozen=True)
class LensingSpectra:
    """CMB and lensing-potential spectra needed for QE delensing.

    Every array has shape (ell_max + 1,) and is indexed by multipole from ell=0;
    the ell=0,1 entries are zero. CMB spectra are C_ell in μK²; φφ is dimensionless.

    Attributes:
        ells:       Multipoles [0, ..., ell_max].
        cl_tt_unl, cl_ee_unl, cl_bb_unl, cl_te_unl:  Unlensed C_ell [μK²]
            (BB is zero for scalar-only spectra).
        cl_tt_len, cl_ee_len, cl_bb_len, cl_te_len:  Lensed C_ell [μK²].
        cl_pp:      Lensing potential C_L^{φφ} [dimensionless].
    """
    ells: jnp.ndarray
    cl_tt_unl: jnp.ndarray
    cl_ee_unl: jnp.ndarray
    cl_bb_unl: jnp.ndarray
    cl_te_unl: jnp.ndarray
    cl_tt_len: jnp.ndarray
    cl_ee_len: jnp.ndarray
    cl_bb_len: jnp.ndarray
    cl_te_len: jnp.ndarray
    cl_pp: jnp.ndarray

    @property
    def ell_max(self) -> int:
        return int(self.ells[-1])


def load_lensing_spectra(
    unlensed_file: str = DEFAULT_UNLENSED_FILE,
    lensed_file: str = DEFAULT_LENSED_FILE,
    clpp_file: str = DEFAULT_CLPP_FILE,
) -> LensingSpectra:
    """Load CMB and lensing potential spectra from CAMB output files.

    Columns are (ell, TT, EE, BB, TE) for the CMB files and (L, C_L^{φφ}) for the
    φφ file, all C_ell (not D_ell), one row per integer multipole starting at
    ell=0. The result is cut to the smallest ell_max of the three files.
    """
    unl = np.loadtxt(unlensed_file, comments="#")
    lns = np.loadtxt(lensed_file, comments="#")
    cpp = np.loadtxt(clpp_file, comments="#")

    ell_max = min(int(unl[-1, 0]), int(lns[-1, 0]), int(cpp[-1, 0]))

    unl = unl[:ell_max + 1]
    lns = lns[:ell_max + 1]
    cpp = cpp[:ell_max + 1]

    ells = jnp.arange(ell_max + 1, dtype=float)

    return LensingSpectra(
        ells=ells,
        cl_tt_unl=jnp.array(unl[:, 1]),
        cl_ee_unl=jnp.array(unl[:, 2]),
        cl_bb_unl=jnp.array(unl[:, 3]),
        cl_te_unl=jnp.array(unl[:, 4]),
        cl_tt_len=jnp.array(lns[:, 1]),
        cl_ee_len=jnp.array(lns[:, 2]),
        cl_bb_len=jnp.array(lns[:, 3]),
        cl_te_len=jnp.array(lns[:, 4]),
        cl_pp=jnp.array(cpp[:, 1]),
    )


# -----------------------------------------------------------------------
# Quadrature and geometry helpers
# -----------------------------------------------------------------------

def _gl_nodes(n_phi: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Gauss-Legendre nodes and weights on [0, 2π] for the azimuthal integral.

    Returns (phi_nodes, phi_weights), each of shape (n_phi,); the weights sum to 2π.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_phi)
    phi = jnp.array((nodes + 1.0) * jnp.pi)
    w = jnp.array(weights * jnp.pi)
    return phi, w


def _triangle_geometry(L: jnp.ndarray, l1: float,
                       phi: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Flat-sky geometry of the triangle l₂ = L - l₁.

    L lies along the x-axis, so l₁ = l₁ (cos φ, sin φ) and
    l₂ = (L - l₁ cos φ, -l₁ sin φ).

    Args:
        L:   Reconstruction multipoles, shape (n_L,).
        l1:  Scalar magnitude |l₁|.
        phi: Angle between l₁ and L, shape (n_phi,).

    Returns:
        (l2, cos2phi12, sin2phi12), each of shape (n_L, n_phi): |l₂| and the cosine
        and sine of 2(φ_{l₁} - φ_{l₂}), the spin-2 coupling factors.
    """
    L_ = L[:, None]
    phi_ = phi[None, :]

    l2x = L_ - l1 * jnp.cos(phi_)
    l2y = -l1 * jnp.sin(phi_)
    l2 = jnp.sqrt(l2x**2 + l2y**2)

    phi_l1 = phi_
    phi_l2 = jnp.arctan2(l2y, l2x)
    dphi = phi_l1 - phi_l2
    cos2phi12 = jnp.cos(2.0 * dphi)
    sin2phi12 = jnp.sin(2.0 * dphi)

    return l2, cos2phi12, sin2phi12


def _interp_at(cl: jnp.ndarray, l_vals: jnp.ndarray) -> jnp.ndarray:
    """Linearly interpolate ``cl`` (indexed by integer ell) at ``l_vals``.

    Values outside [0, len(cl)-1] are zero.
    """
    ells = jnp.arange(len(cl), dtype=float)
    return jnp.interp(l_vals, ells, cl, left=0.0, right=0.0)


def _qe_domain(l2, denom, l_min, l_max):
    """Mask of (l1, φ) cells the QE integral may use: ``l_min <= l2 <= l_max``.

    The cut on ``l2 = L - l1`` is geometric, as for ``l1``. ``denom > 0`` is only a
    divide-by-zero guard; it must not define the domain, because below ``l_min`` the
    templates vanish while the noise does not, and a noise-dependent boundary adds a
    spurious term to ``jax.grad``.
    """
    return (l2 >= l_min) & (l2 <= l_max) & (denom > 0)


#: Valid ``te_filter`` choices; see ``compute_n0_te``.
_TE_FILTERS = ('ho02_exact', 'ho02_diag_approx', 'strict_diagonal')


def _scan(body, init, xs, *, remat: bool):
    """``lax.scan`` over ``body``, gradient-checkpointed when ``remat``.

    Each step builds ``(n_L, n_phi)`` intermediates that reverse mode would retain for
    every step, a tape growing as ``l_max_qe**2 * n_phi``. ``remat=True`` recomputes
    them on the backward pass: same forward values, gradients equal to 1-2 ulp, about
    twice the gradient runtime.

    ``prevent_cse=False`` because ``scan`` already prevents CSE from undoing the remat.
    No ``policy=``: the bodies have no ``dot_general``, and saving any one intermediate
    restores the quadratic term.
    """
    if remat:
        body = jax.checkpoint(body, prevent_cse=False)
    return lax.scan(body, init, xs)


# -----------------------------------------------------------------------
# QE reconstruction noise N_0
# -----------------------------------------------------------------------

def compute_n0_eb(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_ee: jnp.ndarray,
                  nl_bb: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  *,
                  remat: bool = True,
                  n_L_sample: int | None = None) -> jnp.ndarray:
    """N_0^{EB}(L): QE reconstruction noise of the EB estimator.

    Hu & Okamoto (2002) Eq. 11 with Table 1 weights:

        f_EB = C_{l₁}^{EE,unl} × (L·l₁) × sin(2φ_{l₁,l₂})
        F_EB = f_EB / (C_{l₁}^{EE,tot} × C_{l₂}^{BB,tot})

    The response uses unlensed spectra; the filter uses total (lensed + noise) ones.
    The arguments below are common to the other ``compute_n0_*`` functions.

    Args:
        Ls:      Reconstruction multipoles L, shape (n_L,).
        spectra: LensingSpectra.
        nl_ee, nl_bb:  Noise spectra [μK²], beam-deconvolved, indexed by ell, with
                 the same length as spectra.ells.
        l_min, l_max:  Multipole range of l₁ and l₂, for both maps.
        n_phi:   Azimuthal quadrature nodes (flat-sky only).
        fullsky: Use the numpy full-sky Wigner-3j drivers.
        remat:   Gradient checkpointing, see :func:`_scan` (flat-sky only).
        n_L_sample: L grid of the full-sky path, see :func:`_fullsky_L_samples`.

    Returns:
        N_0^{φφ}(L), shape (n_L,); ``inf`` where the estimator has no response.
    """
    if fullsky:
        return _compute_n0_eb_fullsky(Ls, spectra, nl_ee, nl_bb, l_min, l_max,
                                      n_L_sample=n_L_sample)
    phi, w_phi = _gl_nodes(n_phi)

    cl_ee_tot = spectra.cl_ee_len + nl_ee
    cl_bb_tot = spectra.cl_bb_len + nl_bb
    cl_ee_unl = spectra.cl_ee_unl

    l1_vals = jnp.arange(l_min, l_max + 1, dtype=float)

    def scan_fn(integral_acc, l1):
        l2, _cos2phi12, sin2phi12 = _triangle_geometry(Ls, l1, phi)

        Ldotl1 = Ls[:, None] * l1 * jnp.cos(phi[None, :])  # (n_L, n_phi)
        f_eb = _interp_at(cl_ee_unl, l1) * Ldotl1 * sin2phi12

        denom = _interp_at(cl_ee_tot, l1) * _interp_at(cl_bb_tot, l2)
        ok = _qe_domain(l2, denom, l_min, l_max)
        F_eb = jnp.where(ok, f_eb / jnp.where(ok, denom, 1.0), 0.0)

        # d²l₁/(2π)² = l₁ dl₁ dφ / (2π)², with dl₁ = 1
        integrand_phi = f_eb * F_eb * w_phi[None, :]  # (n_L, n_phi)
        integral_l1 = jnp.sum(integrand_phi, axis=1)  # (n_L,)
        contribution = integral_l1 * l1 / (2.0 * jnp.pi)**2
        return integral_acc + contribution, None

    total_integral, _ = _scan(scan_fn, jnp.zeros_like(Ls), l1_vals, remat=remat)

    # HO02 Eq. 11 gives A(L) = L²/∫ for the deflection d = ∇φ. C_L^{dd} = L² C_L^{φφ},
    # so N_0^{φφ} = A/L² = 1/∫.
    return jnp.where(total_integral > 0, 1.0 / total_integral, jnp.inf)


def compute_n0_tb(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_tt: jnp.ndarray,
                  nl_bb: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  *,
                  remat: bool = True,
                  n_L_sample: int | None = None) -> jnp.ndarray:
    """N_0^{TB}(L): QE reconstruction noise of the TB estimator.

        f_TB = C_{l₁}^{TE,unl} × (L·l₁) × sin(2φ_{l₁,l₂})
        F_TB = f_TB / (C_{l₁}^{TT,tot} × C_{l₂}^{BB,tot})

    Arguments as in :func:`compute_n0_eb`.
    """
    if fullsky:
        return _compute_n0_tb_fullsky(Ls, spectra, nl_tt, nl_bb, l_min, l_max,
                                      n_L_sample=n_L_sample)
    phi, w_phi = _gl_nodes(n_phi)
    cl_tt_tot = spectra.cl_tt_len + nl_tt
    cl_bb_tot = spectra.cl_bb_len + nl_bb
    cl_te_unl = spectra.cl_te_unl
    l1_vals = jnp.arange(l_min, l_max + 1, dtype=float)

    def scan_fn(acc, l1):
        l2, _cos2phi12, sin2phi12 = _triangle_geometry(Ls, l1, phi)
        Ldotl1 = Ls[:, None] * l1 * jnp.cos(phi[None, :])
        f = _interp_at(cl_te_unl, l1) * Ldotl1 * sin2phi12
        denom = _interp_at(cl_tt_tot, l1) * _interp_at(cl_bb_tot, l2)
        ok = _qe_domain(l2, denom, l_min, l_max)
        F = jnp.where(ok, f / jnp.where(ok, denom, 1.0), 0.0)
        contrib = jnp.sum(f * F * w_phi[None, :], axis=1) * l1 / (2 * jnp.pi)**2
        return acc + contrib, None

    total, _ = _scan(scan_fn, jnp.zeros_like(Ls), l1_vals, remat=remat)
    return jnp.where(total > 0, 1.0 / total, jnp.inf)


def compute_n0_tt(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_tt: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  *,
                  remat: bool = True,
                  n_L_sample: int | None = None) -> jnp.ndarray:
    """N_0^{TT}(L): QE reconstruction noise of the TT estimator.

        f_TT = C_{l₁}^{TT,unl} (L·l₁) + C_{l₂}^{TT,unl} (L·l₂)
        F_TT = f_TT / (2 × C_{l₁}^{TT,tot} × C_{l₂}^{TT,tot})

    The factor of 2 is for two legs of the same field. Arguments as in
    :func:`compute_n0_eb`.
    """
    if fullsky:
        return _compute_n0_tt_fullsky(Ls, spectra, nl_tt, l_min, l_max,
                                      n_L_sample=n_L_sample)
    phi, w_phi = _gl_nodes(n_phi)
    cl_tt_tot = spectra.cl_tt_len + nl_tt
    cl_tt_unl = spectra.cl_tt_unl
    l1_vals = jnp.arange(l_min, l_max + 1, dtype=float)

    def scan_fn(acc, l1):
        l2, _cos2phi12, _sin2phi12 = _triangle_geometry(Ls, l1, phi)
        Ldotl1 = Ls[:, None] * l1 * jnp.cos(phi[None, :])
        Ldotl2 = Ls[:, None] * (Ls[:, None] - l1 * jnp.cos(phi[None, :]))

        f = (_interp_at(cl_tt_unl, l1) * Ldotl1
             + _interp_at(cl_tt_unl, l2) * Ldotl2)
        denom = 2.0 * _interp_at(cl_tt_tot, l1) * _interp_at(cl_tt_tot, l2)
        ok = _qe_domain(l2, denom, l_min, l_max)
        F = jnp.where(ok, f / jnp.where(ok, denom, 1.0), 0.0)
        contrib = jnp.sum(f * F * w_phi[None, :], axis=1) * l1 / (2 * jnp.pi)**2
        return acc + contrib, None

    total, _ = _scan(scan_fn, jnp.zeros_like(Ls), l1_vals, remat=remat)
    return jnp.where(total > 0, 1.0 / total, jnp.inf)


def compute_n0_ee(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_ee: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  *,
                  remat: bool = True,
                  n_L_sample: int | None = None) -> jnp.ndarray:
    """N_0^{EE}(L): QE reconstruction noise of the EE estimator.

        f_EE = [C_{l₁}^{EE,unl} (L·l₁) + C_{l₂}^{EE,unl} (L·l₂)] cos(2φ_{l₁,l₂})
        F_EE = f_EE / (2 × C_{l₁}^{EE,tot} × C_{l₂}^{EE,tot})

    Arguments as in :func:`compute_n0_eb`.
    """
    if fullsky:
        return _compute_n0_ee_fullsky(Ls, spectra, nl_ee, l_min, l_max,
                                      n_L_sample=n_L_sample)
    phi, w_phi = _gl_nodes(n_phi)
    cl_ee_tot = spectra.cl_ee_len + nl_ee
    cl_ee_unl = spectra.cl_ee_unl
    l1_vals = jnp.arange(l_min, l_max + 1, dtype=float)

    def scan_fn(acc, l1):
        l2, cos2phi12, _sin2phi12 = _triangle_geometry(Ls, l1, phi)
        Ldotl1 = Ls[:, None] * l1 * jnp.cos(phi[None, :])
        Ldotl2 = Ls[:, None] * (Ls[:, None] - l1 * jnp.cos(phi[None, :]))

        f = (_interp_at(cl_ee_unl, l1) * Ldotl1
             + _interp_at(cl_ee_unl, l2) * Ldotl2) * cos2phi12
        denom = 2.0 * _interp_at(cl_ee_tot, l1) * _interp_at(cl_ee_tot, l2)
        ok = _qe_domain(l2, denom, l_min, l_max)
        F = jnp.where(ok, f / jnp.where(ok, denom, 1.0), 0.0)
        contrib = jnp.sum(f * F * w_phi[None, :], axis=1) * l1 / (2 * jnp.pi)**2
        return acc + contrib, None

    total, _ = _scan(scan_fn, jnp.zeros_like(Ls), l1_vals, remat=remat)
    return jnp.where(total > 0, 1.0 / total, jnp.inf)


def compute_n0_te(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_tt: jnp.ndarray,
                  nl_ee: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  te_filter: str = 'ho02_exact',
                  *,
                  remat: bool = True,
                  n_L_sample: int | None = None) -> jnp.ndarray:
    """N_0^{TE}(L): QE reconstruction noise of the TE estimator.

    Hu & Okamoto (2002) Table 1 with alpha = ThetaE, T at l1 and E at l2::

        f_TE(l1, l2) = C_TE(l1) (L.l1) cos(2phi) + C_TE(l2) (L.l2)

    The T-E total spectrum is non-zero, so the filter is the general HO02 Eq. 13,
    a 2x2 covariance inversion at each (l1, l2). Other arguments as in
    :func:`compute_n0_eb`.

    Parameters
    ----------
    te_filter : {'ho02_exact', 'ho02_diag_approx', 'strict_diagonal'}
        Filter, for the flat-sky and full-sky paths alike.

        ``'ho02_exact'`` (default) is HO02 Eq. 13::

            F = [C_EE(l1) C_TT(l2) f(l1,l2) - C_TE(l1) C_TE(l2) f(l2,l1)]
                / [C_TT(l1) C_EE(l2) C_EE(l1) C_TT(l2) - (C_TE(l1) C_TE(l2))**2]

        The numerator's first factor is transposed relative to the denominator's
        leading term. The denominator is non-negative by Cauchy-Schwarz.

        ``'ho02_diag_approx'`` divides f by ``C_TT(l1) C_EE(l2) + C_TE(l1) C_TE(l2)``,
        which is not positive-definite, so 1/N_0 can be negative and need not converge
        with ``n_phi``. For comparison only.

        ``'strict_diagonal'`` divides f by ``C_TT(l1) C_EE(l2)``, which is positive;
        it matches the weights of plancklens with ``fal['te']=0``.
    """
    if te_filter not in _TE_FILTERS:
        raise ValueError(
            f"te_filter must be one of {_TE_FILTERS}, got {te_filter!r}")
    if fullsky:
        return _compute_n0_te_fullsky(Ls, spectra, nl_tt, nl_ee, l_min, l_max,
                                      te_filter=te_filter, n_L_sample=n_L_sample)
    phi, w_phi = _gl_nodes(n_phi)
    cl_tt_tot = spectra.cl_tt_len + nl_tt
    cl_ee_tot = spectra.cl_ee_len + nl_ee
    cl_te_tot = spectra.cl_te_len  # T and E noise are uncorrelated
    cl_te_unl = spectra.cl_te_unl
    l1_vals = jnp.arange(l_min, l_max + 1, dtype=float)

    def scan_fn(acc, l1):
        l2, cos2phi12, _sin2phi12 = _triangle_geometry(Ls, l1, phi)
        Ldotl1 = Ls[:, None] * l1 * jnp.cos(phi[None, :])
        Ldotl2 = Ls[:, None] * (Ls[:, None] - l1 * jnp.cos(phi[None, :]))

        te1u = _interp_at(cl_te_unl, l1)
        te2u = _interp_at(cl_te_unl, l2)
        f = te1u * Ldotl1 * cos2phi12 + te2u * Ldotl2

        tt1 = _interp_at(cl_tt_tot, l1)
        ee2 = _interp_at(cl_ee_tot, l2)

        if te_filter == 'ho02_exact':
            # f(l2, l1); cos(2phi) is even under the exchange.
            f_swap = te2u * Ldotl2 * cos2phi12 + te1u * Ldotl1
            ee1 = _interp_at(cl_ee_tot, l1)
            tt2 = _interp_at(cl_tt_tot, l2)
            te1 = _interp_at(cl_te_tot, l1)
            te2 = _interp_at(cl_te_tot, l2)
            num = ee1 * tt2 * f - te1 * te2 * f_swap
            denom = tt1 * ee2 * ee1 * tt2 - (te1 * te2) ** 2
            ok = _qe_domain(l2, denom, l_min, l_max)
            F = jnp.where(ok, num / jnp.where(ok, denom, 1.0), 0.0)
        elif te_filter == 'ho02_diag_approx':
            te1 = _interp_at(cl_te_tot, l1)
            te2 = _interp_at(cl_te_tot, l2)
            denom = tt1 * ee2 + te1 * te2
            ok = (_qe_domain(l2, jnp.abs(denom), l_min, l_max))
            F = jnp.where(ok, f / jnp.where(ok, denom, 1.0), 0.0)
        else:  # 'strict_diagonal'
            denom = tt1 * ee2
            ok = _qe_domain(l2, denom, l_min, l_max)
            F = jnp.where(ok, f / jnp.where(ok, denom, 1.0), 0.0)

        contrib = jnp.sum(f * F * w_phi[None, :], axis=1) * l1 / (2 * jnp.pi)**2
        return acc + contrib, None

    total, _ = _scan(scan_fn, jnp.zeros_like(Ls), l1_vals, remat=remat)
    # `total` can be negative only under 'ho02_diag_approx'.
    return jnp.where(total > 0, 1.0 / total, jnp.inf)

def compute_n0_mv(Ls: jnp.ndarray,
                  spectra: LensingSpectra,
                  nl_tt: jnp.ndarray,
                  nl_ee: jnp.ndarray,
                  nl_bb: jnp.ndarray,
                  l_min: int = 2,
                  l_max: int = 3000,
                  n_phi: int = 128,
                  fullsky: bool = False,
                  *,
                  max_workers: int | None = None,
                  backend: str = "numpy",
                  remat: bool = True,
                  n_L_sample: int | None = None,
                  l_batch: int = 1) -> jnp.ndarray:
    """Minimum-variance combination of the five QE estimators.

    1/N_0^{MV}(L) = Σ_α 1/N_0^α(L)    (HO02 Eq. 22, diagonal approximation)

    Correlations between estimators are ignored. Parity-even {TT, TE, EE} and
    parity-odd {EB, TB} are uncorrelated; within each group the correlations are a
    percent-level correction, negligible where EB dominates.

    Args (the rest as in :func:`compute_n0_eb`):
        backend:     Full-sky only. 'numpy' runs each estimator's L loop on the process
                     pool; 'jax' is jit- and grad-traceable. Flat-sky is always jnp.
        max_workers: 1 disables the process pool for this call (``AUGR_DELENS_WORKERS=1``
                     does so process-wide). Any other value has no effect.
        remat:       Gradient checkpointing, for the flat-sky and full-sky JAX paths.
        l_batch:     Full-sky JAX backend only; see :func:`augr.delensing_fullsky_jax._map`.
    """
    if fullsky and backend == "jax":
        from augr.delensing_fullsky_jax import compute_n0_mv_fullsky_jax
        return compute_n0_mv_fullsky_jax(
            Ls, spectra, nl_tt, nl_ee, nl_bb, l_min, l_max,
            n_L_sample=n_L_sample, l_batch=l_batch, remat=remat)
    if backend not in ("numpy", "jax"):
        raise ValueError(f"backend must be 'numpy' or 'jax'; got {backend!r}")

    global _force_serial
    if max_workers == 1:
        prev_force = _force_serial
        _force_serial = True
        try:
            return _compute_n0_mv_body(
                Ls, spectra, nl_tt, nl_ee, nl_bb,
                l_min, l_max, n_phi, fullsky, remat, n_L_sample)
        finally:
            _force_serial = prev_force
    return _compute_n0_mv_body(
        Ls, spectra, nl_tt, nl_ee, nl_bb,
        l_min, l_max, n_phi, fullsky, remat, n_L_sample)


def _compute_n0_mv_body(Ls, spectra, nl_tt, nl_ee, nl_bb,
                         l_min, l_max, n_phi, fullsky, remat=True,
                         n_L_sample=None):
    kw = dict(fullsky=fullsky, remat=remat, n_L_sample=n_L_sample)
    n0_tt = compute_n0_tt(Ls, spectra, nl_tt, l_min, l_max, n_phi, **kw)
    n0_ee = compute_n0_ee(Ls, spectra, nl_ee, l_min, l_max, n_phi, **kw)
    n0_te = compute_n0_te(Ls, spectra, nl_tt, nl_ee, l_min, l_max, n_phi, **kw)
    n0_eb = compute_n0_eb(Ls, spectra, nl_ee, nl_bb, l_min, l_max, n_phi, **kw)
    n0_tb = compute_n0_tb(Ls, spectra, nl_tt, nl_bb, l_min, l_max, n_phi, **kw)

    inv_n0_mv = (1.0 / n0_tt + 1.0 / n0_ee + 1.0 / n0_te
                 + 1.0 / n0_eb + 1.0 / n0_tb)
    return 1.0 / inv_n0_mv


# -----------------------------------------------------------------------
# Full-sky N_0 via Wigner 3j coupling (numpy; per-L workers run on the pool)
# -----------------------------------------------------------------------


def _per_L_eb(L_in, *, l_E_arr, l_E_weight, cl_bb_tot, l_min, l_max):
    """1/N_0^{EB}(L) at one L (scalar)."""
    from augr.wigner import wigner3j_vectorized
    L = int(L_in)

    l_B_grid, w3j = wigner3j_vectorized(L, l_E_arr, m1=-2, m2=0)

    l_E_ll = l_E_arr * (l_E_arr + 1)
    l_B_ll = l_B_grid * (l_B_grid + 1)
    L_LL = L * (L + 1)
    geom = -l_B_ll[None, :] + l_E_ll[:, None] + L_LL

    prefactor = np.sqrt((2 * l_E_arr + 1)[:, None]
                        * (2 * l_B_grid + 1)[None, :]
                        * (2 * L + 1) / (16.0 * np.pi))

    parity_sum = (l_E_arr.astype(int)[:, None]
                  + l_B_grid.astype(int)[None, :] + L)
    odd_mask = (parity_sum % 2 == 1).astype(float)

    f_eb_sq = (prefactor * w3j * geom) ** 2 * odd_mask
    inv_bb = _fullsky_inv_spectrum(cl_bb_tot, l_B_grid, l_min, l_max)

    l_B_sum = f_eb_sq @ inv_bb
    return np.sum(l_E_weight * l_B_sum) / (2 * L + 1)


def _compute_n0_eb_fullsky(Ls: jnp.ndarray,
                           spectra: LensingSpectra,
                           nl_ee: jnp.ndarray,
                           nl_bb: jnp.ndarray,
                           l_min: int = 2,
                           l_max: int = 3000,
                           n_L_sample: int | None = None) -> jnp.ndarray:
    """Full-sky N_0^{EB}(L), Smith et al. (2012) Eq. 6-7.

    [N_0(L)]^{-1} = 1/(2L+1) × sum_{l_E, l_B, odd}
        [C_{l_E}^{EE,unl}]^2 × |f^{EB}(l_B, l_E, L)|^2
        / (C_{l_E}^{EE,tot} × C_{l_B}^{BB,tot})

    with l_E and l_B in [l_min, l_max] and the parity-odd coupling (l_E+l_B+L odd)

    |f^{EB}|^2 = [-l_B(l_B+1)+l_E(l_E+1)+L(L+1)]^2
                 × (2l_B+1)(2l_E+1)(2L+1)/(16π)
                 × (l_B, l_E, L; 2, -2, 0)^2

    and (l_B, l_E, L; 2, -2, 0) = (l_E, L, l_B; -2, 0, 2) by cyclic symmetry.
    """
    cl_ee_tot = np.asarray(spectra.cl_ee_len + nl_ee)
    cl_bb_tot = np.asarray(spectra.cl_bb_len + nl_bb)
    cl_ee_unl = np.asarray(spectra.cl_ee_unl)

    Ls_np = np.asarray(Ls)
    l_E_arr = np.arange(l_min, l_max + 1, dtype=float)

    L_samples = _fullsky_L_samples(Ls_np, n_L_sample)

    ee_unl_sq = cl_ee_unl[l_min:l_max + 1] ** 2
    ee_tot = cl_ee_tot[l_min:l_max + 1]
    safe_ee_tot = np.where(ee_tot > 0, ee_tot, 1.0)
    l_E_weight = np.where(ee_tot > 0, ee_unl_sq / safe_ee_tot, 0.0)

    n0_inv_samples = np.array(_per_L_map(
        partial(_per_L_eb, l_E_arr=l_E_arr, l_E_weight=l_E_weight,
                cl_bb_tot=cl_bb_tot, l_min=l_min, l_max=l_max),
        L_samples))

    log_n0_inv = np.log(np.maximum(n0_inv_samples, 1e-300))
    n0_inv_interp = np.exp(np.interp(Ls_np, L_samples.astype(float),
                                     log_n0_inv))

    n0_inv_jax = jnp.array(n0_inv_interp)
    return jnp.where(n0_inv_jax > 0, 1.0 / n0_inv_jax, jnp.inf)


#: Sentinel: resolve ``n_L_sample`` to :func:`default_n_L_sample` at the L_max in use.
AUTO_N_L_SAMPLE = "auto"


def default_n_L_sample(L_max: int) -> int:
    """Number of log-spaced L samples used by ``n_L_sample="auto"``.

    100 at L_max=1000, 108 at 1500, 125 at 3000, 132 at 4000: the log-L interpolation
    error is set by the number of points per e-fold of L. Keeps ``A_lens_eff`` and its
    noise derivative within 4.5e-4 (relative) of the every-L result for PICO-like and
    LiteBIRD-like noise at l_max_qe 1000 and 1500
    (``scripts/n0_validation/l_sampling_convergence.py``).
    """
    return max(100, round(_N_L_PER_EFOLD * math.log(max(int(L_max), 21) / 20.0)))


_N_L_PER_EFOLD = 25.0


def _fullsky_L_samples(Ls_np: np.ndarray,
                       n_L_sample: int | str | None = None) -> np.ndarray:
    """Integer L grid on which the full-sky N_0 is evaluated.

    ``N_0^{-1}`` is log-interpolated from this grid onto the requested ``Ls``.

    ``n_L_sample=None``: the requested ``Ls`` are included, so the result is exact
    there. The log-spaced fill must not be capped by ``len(Ls_np)``: with sparse ``Ls``
    that gives 10-20% interpolation error between them.

    ``n_L_sample=n`` (int >= 2): every L below 20, where N_0 changes fastest, plus
    ``n`` log-spaced samples from 20 to ``max(Ls)``.

    ``n_L_sample="auto"`` (:data:`AUTO_N_L_SAMPLE`): ``n`` from
    :func:`default_n_L_sample`.
    """
    L_min = max(2, int(Ls_np.min()))
    L_max = int(Ls_np.max())
    if isinstance(n_L_sample, str):
        if n_L_sample != AUTO_N_L_SAMPLE:
            raise ValueError(f"n_L_sample must be an int, None or 'auto'; got {n_L_sample!r}")
        n_L_sample = default_n_L_sample(L_max)
    if n_L_sample is None:
        n_sample = max(50, L_max // 20)
        return np.unique(np.concatenate([
            np.arange(L_min, min(20, L_max + 1)),
            np.geomspace(max(20, L_min), L_max, n_sample).astype(int),
            np.asarray(Ls_np, dtype=int),
        ]).clip(L_min, L_max).astype(int))
    n = int(n_L_sample)
    if n < 2:
        raise ValueError(f"n_L_sample must be >= 2 (or None); got {n_L_sample!r}")
    return np.unique(np.concatenate([
        np.arange(L_min, min(20, L_max + 1)),
        np.rint(np.geomspace(max(20, L_min), L_max, n)).astype(int),
        np.array([L_min, L_max]),
    ]).clip(L_min, L_max).astype(int))


def _fullsky_spin2_coupling(L: int, l_E_arr: np.ndarray):
    """Full-sky spin-2 lensing coupling |f|^2 at fixed L, Smith et al. (2012) Eq. 6-7.

    Args:
        L:        Lensing multipole.
        l_E_arr:  Row multipoles (the E or T leg for EB/TB), shape (n_E,).

    Returns (l_B_grid, f_odd_sq, f_even_sq):
        l_B_grid:  Column multipoles, shape (n_B,).
        f_odd_sq, f_even_sq:  |f|^2 at (l_E[i], l_B[j], L), shape (n_E, n_B), non-zero
            only for l_E+l_B+L odd (EB, TB) and even (EE) respectively.
    """
    from augr.wigner import wigner3j_vectorized

    # Cyclic: (l_B, l_E, L; 2,-2,0) = (l_E, L, l_B; -2, 0, 2)
    l_B_grid, w3j = wigner3j_vectorized(L, l_E_arr, m1=-2, m2=0)

    l_E_ll = l_E_arr * (l_E_arr + 1)
    l_B_ll = l_B_grid * (l_B_grid + 1)
    L_LL = L * (L + 1)

    geom = -l_B_ll[None, :] + l_E_ll[:, None] + L_LL

    pf = np.sqrt((2 * l_E_arr + 1)[:, None]
                 * (2 * l_B_grid + 1)[None, :]
                 * (2 * L + 1) / (16.0 * np.pi))

    parity_sum = (l_E_arr.astype(int)[:, None]
                  + l_B_grid.astype(int)[None, :] + L)
    odd_mask = (parity_sum % 2 == 1).astype(float)

    coupling_sq = (pf * w3j * geom) ** 2
    f_odd_sq = coupling_sq * odd_mask
    f_even_sq = coupling_sq * (1.0 - odd_mask)

    return l_B_grid, f_odd_sq, f_even_sq


def _fullsky_inv_spectrum(cl_tot: np.ndarray, l2_grid: np.ndarray,
                          l_min: int, l_max: int) -> np.ndarray:
    """1/C_l at the multipoles ``l2_grid``; 0 where C_l <= 0 or outside [l_min, l_max].

    This is what cuts the second map of an estimator: the Wigner recursion needs each
    row's full triangle, so ``l2_grid`` extends beyond the range used.
    """
    l2_int = l2_grid.astype(int)
    valid = (l2_int >= l_min) & (l2_int <= l_max) & (l2_int < len(cl_tot))
    inv_cl = np.zeros(len(l2_grid))
    inv_cl[valid] = np.where(cl_tot[l2_int[valid]] > 0,
                             1.0 / cl_tot[l2_int[valid]], 0.0)
    return inv_cl


def _per_L_tb(L_in, *, l_E_arr, l1_weight, cl_bb_tot, l_min, l_max):
    """1/N_0^{TB}(L) at one L (scalar)."""
    L = int(L_in)
    l_B_grid, f_odd_sq, _ = _fullsky_spin2_coupling(L, l_E_arr)
    inv_bb = _fullsky_inv_spectrum(cl_bb_tot, l_B_grid, l_min, l_max)
    l2_sum = f_odd_sq @ inv_bb
    return np.sum(l1_weight * l2_sum) / (2 * L + 1)


def _compute_n0_tb_fullsky(Ls, spectra, nl_tt, nl_bb, l_min, l_max,
                           n_L_sample=None):
    """Full-sky N_0^{TB}: the EB coupling with C_TE^2 / C_TT weights."""
    cl_tt_tot = np.asarray(spectra.cl_tt_len + nl_tt)
    cl_bb_tot = np.asarray(spectra.cl_bb_len + nl_bb)
    cl_te_unl = np.asarray(spectra.cl_te_unl)

    Ls_np = np.asarray(Ls)
    l_E_arr = np.arange(l_min, l_max + 1, dtype=float)
    L_samples = _fullsky_L_samples(Ls_np, n_L_sample)

    te_unl_sq = cl_te_unl[l_min:l_max + 1] ** 2
    tt_tot = cl_tt_tot[l_min:l_max + 1]
    safe_tt = np.where(tt_tot > 0, tt_tot, 1.0)
    l1_weight = np.where(tt_tot > 0, te_unl_sq / safe_tt, 0.0)

    n0_inv_samples = np.array(_per_L_map(
        partial(_per_L_tb, l_E_arr=l_E_arr, l1_weight=l1_weight,
                cl_bb_tot=cl_bb_tot, l_min=l_min, l_max=l_max),
        L_samples))

    log_n0_inv = np.log(np.maximum(n0_inv_samples, 1e-300))
    n0_inv_interp = np.exp(np.interp(Ls_np, L_samples.astype(float), log_n0_inv))
    n0_inv_jax = jnp.array(n0_inv_interp)
    return jnp.where(n0_inv_jax > 0, 1.0 / n0_inv_jax, jnp.inf)


def _per_L_tt(L_in, *, l1_arr, l1_ll1, tt_l1, inv_tt_l1, cl_tt_unl,
              cl_tt_tot, l_min, l_max):
    """1/N_0^{TT}(L) at one L (scalar)."""
    from augr.wigner import wigner3j_000_vectorized
    L = int(L_in)
    L_LL = L * (L + 1)

    l2_grid, w000 = wigner3j_000_vectorized(L, l1_arr, l2_min=l_min,
                                             l2_max=l_max)
    l2_ll2 = l2_grid * (l2_grid + 1)

    alpha1 = (L_LL + l1_ll1[:, None] - l2_ll2[None, :]) / 2.0
    alpha2 = (L_LL + l2_ll2[None, :] - l1_ll1[:, None]) / 2.0

    pf = np.sqrt((2*l1_arr+1)[:, None] * (2*l2_grid+1)[None, :] *
                 (2*L+1) / (4.0 * np.pi))

    tt_l2 = np.zeros(len(l2_grid))
    valid = (l2_grid >= 0) & (l2_grid < len(cl_tt_unl))
    tt_l2[valid] = cl_tt_unl[l2_grid[valid]]

    f_sq = (tt_l1[:, None] * alpha1 + tt_l2[None, :] * alpha2) ** 2 \
           * pf**2 * w000**2

    inv_tt_l2 = _fullsky_inv_spectrum(cl_tt_tot, l2_grid, l_min, l_max)
    integrand = f_sq * inv_tt_l1[:, None] * inv_tt_l2[None, :] / 2.0
    return np.sum(integrand) / (2 * L + 1)


def _compute_n0_tt_fullsky(Ls, spectra, nl_tt, l_min, l_max, n_L_sample=None):
    """Full-sky N_0^{TT}, with the (l1 l2 L; 0 0 0) coupling."""
    cl_tt_tot = np.asarray(spectra.cl_tt_len + nl_tt)
    cl_tt_unl = np.asarray(spectra.cl_tt_unl)

    Ls_np = np.asarray(Ls)
    l1_arr = np.arange(l_min, l_max + 1, dtype=int)
    L_samples = _fullsky_L_samples(Ls_np, n_L_sample)

    l1_ll1 = l1_arr * (l1_arr + 1)
    tt_l1 = cl_tt_unl[l1_arr]
    inv_tt_l1 = np.where(cl_tt_tot[l1_arr] > 0,
                         1.0 / cl_tt_tot[l1_arr], 0.0)

    n0_inv_samples = np.array(_per_L_map(
        partial(_per_L_tt, l1_arr=l1_arr, l1_ll1=l1_ll1, tt_l1=tt_l1,
                inv_tt_l1=inv_tt_l1, cl_tt_unl=cl_tt_unl,
                cl_tt_tot=cl_tt_tot, l_min=l_min, l_max=l_max),
        L_samples))

    log_n0_inv = np.log(np.maximum(n0_inv_samples, 1e-300))
    n0_inv_interp = np.exp(np.interp(Ls_np, L_samples.astype(float), log_n0_inv))
    n0_inv_jax = jnp.array(n0_inv_interp)
    return jnp.where(n0_inv_jax > 0, 1.0 / n0_inv_jax, jnp.inf)


def _per_L_ee(L_in, *, l1_arr, l1_ll1, ee_l1, inv_ee_l1, cl_ee_unl,
              cl_ee_tot, l_min, l_max):
    """1/N_0^{EE}(L) at one L (scalar)."""
    from augr.wigner import wigner3j_vectorized
    L = int(L_in)
    L_LL = L * (L + 1)

    l2_grid, w3j = wigner3j_vectorized(L, l1_arr, m1=-2, m2=0)
    l2_ll2 = l2_grid * (l2_grid + 1)

    alpha1 = L_LL + l1_ll1[:, None] - l2_ll2[None, :]
    alpha2 = L_LL + l2_ll2[None, :] - l1_ll1[:, None]

    pf = np.sqrt((2 * l1_arr + 1)[:, None]
                 * (2 * l2_grid + 1)[None, :]
                 * (2 * L + 1) / (16.0 * np.pi))

    parity_sum = (l1_arr.astype(int)[:, None]
                  + l2_grid.astype(int)[None, :] + L)
    even_mask = (parity_sum % 2 == 0).astype(float)

    l2_int = l2_grid.astype(int)
    valid = (l2_int >= l_min) & (l2_int < len(cl_ee_unl))
    ee_at_l2 = np.zeros(len(l2_grid))
    ee_at_l2[valid] = cl_ee_unl[l2_int[valid]]

    f_sq = (ee_l1[:, None] * alpha1 + ee_at_l2[None, :] * alpha2) ** 2 \
           * pf**2 * w3j**2 * even_mask

    inv_ee_l2 = _fullsky_inv_spectrum(cl_ee_tot, l2_grid, l_min, l_max)
    integrand = f_sq * inv_ee_l1[:, None] * inv_ee_l2[None, :] / 2.0
    return np.sum(integrand) / (2 * L + 1)


def _compute_n0_ee_fullsky(Ls, spectra, nl_ee, l_min, l_max, n_L_sample=None):
    """Full-sky N_0^{EE} with parity-even spin-2 coupling.

    Okamoto & Hu (2003) Eq. 14 and Table I (EE row)::

        f^EE(l1, l2, L) = C_EE(l1) _2F_{l2 L l1} + C_EE(l2) _2F_{l1 L l2}

        _2F_{l_j L l_i} = [L(L+1) + l_i(l_i+1) - l_j(l_j+1)]
                        × sqrt[(2L+1)(2 l_i + 1)(2 l_j + 1)/(16π)]
                        × (l_j L l_i; +2 0 -2)

    The bracket is the same for all spins; only the 3j m-values change. Derivation in
    ``scripts/n0_validation/derivation.md``.
    """
    cl_ee_tot = np.asarray(spectra.cl_ee_len + nl_ee)
    cl_ee_unl = np.asarray(spectra.cl_ee_unl)

    Ls_np = np.asarray(Ls)
    l1_arr = np.arange(l_min, l_max + 1, dtype=float)
    L_samples = _fullsky_L_samples(Ls_np, n_L_sample)

    l1_ll1 = l1_arr * (l1_arr + 1)
    ee_l1 = cl_ee_unl[l_min:l_max + 1]
    ee_tot_l1 = cl_ee_tot[l_min:l_max + 1]
    safe_ee = np.where(ee_tot_l1 > 0, ee_tot_l1, 1.0)
    inv_ee_l1 = np.where(ee_tot_l1 > 0, 1.0 / safe_ee, 0.0)

    n0_inv_samples = np.array(_per_L_map(
        partial(_per_L_ee, l1_arr=l1_arr, l1_ll1=l1_ll1, ee_l1=ee_l1,
                inv_ee_l1=inv_ee_l1, cl_ee_unl=cl_ee_unl,
                cl_ee_tot=cl_ee_tot, l_min=l_min, l_max=l_max),
        L_samples))

    log_n0_inv = np.log(np.maximum(n0_inv_samples, 1e-300))
    n0_inv_interp = np.exp(np.interp(Ls_np, L_samples.astype(float), log_n0_inv))
    n0_inv_jax = jnp.array(n0_inv_interp)
    return jnp.where(n0_inv_jax > 0, 1.0 / n0_inv_jax, jnp.inf)


def _per_L_te(L_in, *, l1_arr, l1_ll1, te_l1, tt_l1, te_tot_l1, ee_l1,
              cl_te_unl, cl_te_tot, cl_ee_tot, cl_tt_tot, l_min, l_max,
              te_filter):
    """1/N_0^{TE}(L) at one L (scalar), with spin-mixed coupling."""
    from augr.wigner import wigner3j_000_vectorized, wigner3j_vectorized
    L = int(L_in)
    L_LL = L * (L + 1)

    l2_grid, w000 = wigner3j_000_vectorized(
        L, l1_arr, l2_min=l_min, l2_max=l_max,
    )
    # The recursion is normalized over the grid it is given, so build the table on
    # every row's full triangle [|l1-L|, l1+L], then slice out [l_min, l_max].
    l2_full, w2F_full = wigner3j_vectorized(
        L, l1_arr, m1=-2, m2=0,
        l2_min_global=0, l2_max_global=int(np.max(l1_arr)) + L,
    )
    sel = (l2_full >= l_min) & (l2_full <= l_max)
    l2_grid_2, w2F = l2_full[sel], w2F_full[:, sel]
    assert l2_grid.shape == l2_grid_2.shape and np.array_equal(
        l2_grid, l2_grid_2
    ), "w000 and w2F l2 grids disagree"
    l2_ll2 = l2_grid * (l2_grid + 1)

    alpha1 = (L_LL + l1_ll1[:, None] - l2_ll2[None, :]) / 2.0
    alpha2 = (L_LL + l2_ll2[None, :] - l1_ll1[:, None]) / 2.0

    pf = np.sqrt((2*l1_arr+1)[:, None] * (2*l2_grid+1)[None, :] *
                 (2*L+1) / (4.0 * np.pi))

    te_l2 = np.zeros(len(l2_grid))
    valid = (l2_grid >= 0) & (l2_grid < len(cl_te_unl))
    te_l2[valid] = cl_te_unl[l2_grid[valid]]

    parity_sum = (l1_arr.astype(int)[:, None]
                  + l2_grid.astype(int)[None, :] + L)
    even_mask = (parity_sum % 2 == 0).astype(float)

    # Spin-2 leg on l1, spin-0 leg on l2 (Okamoto & Hu Table I).
    f_2 = te_l1[:, None] * alpha1 * pf * w2F * even_mask
    f_0 = te_l2[None, :] * alpha2 * pf * w000
    f_total = f_2 + f_0

    ee_l2 = np.zeros(len(l2_grid))
    ee_l2[valid] = cl_ee_tot[l2_grid[valid]]

    if te_filter == 'ho02_exact':
        # f(l2, l1). (l2 L l1; -2 0 2) == (l1 L l2; -2 0 2), because the
        # column-exchange and m-sign-flip factors (-1)^(l1+L+l2) cancel, so
        # only alpha and C^TE swap legs.
        f_swap = (te_l2[None, :] * alpha2 * pf * w2F * even_mask
                  + te_l1[:, None] * alpha1 * pf * w000)
        tt_l2 = np.zeros(len(l2_grid))
        tt_l2[valid] = cl_tt_tot[l2_grid[valid]]
        te_tot_l2 = np.zeros(len(l2_grid))
        te_tot_l2[valid] = cl_te_tot[l2_grid[valid]]
        cross = te_tot_l1[:, None] * te_tot_l2[None, :]
        num = (ee_l1[:, None] * tt_l2[None, :] * f_total - cross * f_swap)
        denom = (tt_l1[:, None] * ee_l2[None, :]
                 * ee_l1[:, None] * tt_l2[None, :] - cross ** 2)
        weight = np.where(denom > 0, num / np.where(denom > 0, denom, 1.0), 0.0)
        return np.sum(f_total * weight) / (2 * L + 1)

    if te_filter == 'ho02_diag_approx':
        te_tot_l2 = np.zeros(len(l2_grid))
        te_tot_l2[valid] = cl_te_tot[l2_grid[valid]]
        denom = (tt_l1[:, None] * ee_l2[None, :]
                 + te_tot_l1[:, None] * te_tot_l2[None, :])
        safe_denom = np.where(np.abs(denom) > 0, denom, 1.0)
        inv_denom = np.where(np.abs(denom) > 0, 1.0 / safe_denom, 0.0)
    else:  # 'strict_diagonal'
        denom = tt_l1[:, None] * ee_l2[None, :]
        safe_denom = np.where(denom > 0, denom, 1.0)
        inv_denom = np.where(denom > 0, 1.0 / safe_denom, 0.0)

    return np.sum(f_total ** 2 * inv_denom) / (2 * L + 1)

def _compute_n0_te_fullsky(Ls, spectra, nl_tt, nl_ee, l_min, l_max,
                           te_filter='ho02_exact', n_L_sample=None):
    """Full-sky N_0^{TE} with the spin-mixed coupling of Okamoto & Hu (2003) Table I::

        f^TE(l1, l2, L) = C^TE(l1) * _2F_{l2 L l1} * eps_TE
                        + C^TE(l2) * _0F_{l1 L l2}

    _2F uses the 3j (l1, L, l2; -2, 0, 2) and _0F uses (0, 0, 0). eps_TE (Eq. 22)
    selects l1+l2+L even; the spin-0 3j already vanishes for odd sums. Both legs use
    the spin-0 form of bracket and prefactor (bracket/2, sqrt[.../(4π)]), whose product
    equals the spin-2 form's.

    This is a single-projection response. The symmetric plancklens ``'p_te'``
    (``g_pte + g_pet``) has an extra ``2 Cov(pte, pet)`` variance term, so the two
    differ by ~5% at mid L with matched (``'strict_diagonal'``) filters. N_0^{-1} is
    interpolated through its absolute value. ``te_filter`` as in :func:`compute_n0_te`.
    """
    if te_filter not in _TE_FILTERS:
        raise ValueError(
            f"te_filter must be one of {_TE_FILTERS}, got {te_filter!r}")

    cl_tt_tot = np.asarray(spectra.cl_tt_len + nl_tt)
    cl_ee_tot = np.asarray(spectra.cl_ee_len + nl_ee)
    cl_te_tot = np.asarray(spectra.cl_te_len)
    cl_te_unl = np.asarray(spectra.cl_te_unl)

    Ls_np = np.asarray(Ls)
    l1_arr = np.arange(l_min, l_max + 1, dtype=int)
    L_samples = _fullsky_L_samples(Ls_np, n_L_sample)

    l1_ll1 = l1_arr * (l1_arr + 1)
    te_l1 = cl_te_unl[l1_arr]
    tt_l1 = cl_tt_tot[l1_arr]
    te_tot_l1 = cl_te_tot[l1_arr]
    ee_l1 = cl_ee_tot[l1_arr]

    n0_inv_samples = np.array(_per_L_map(
        partial(_per_L_te, l1_arr=l1_arr, l1_ll1=l1_ll1, te_l1=te_l1,
                tt_l1=tt_l1, te_tot_l1=te_tot_l1, ee_l1=ee_l1,
                cl_te_unl=cl_te_unl, cl_te_tot=cl_te_tot,
                cl_ee_tot=cl_ee_tot, cl_tt_tot=cl_tt_tot,
                l_min=l_min, l_max=l_max, te_filter=te_filter),
        L_samples))

    log_n0_inv = np.log(np.maximum(np.abs(n0_inv_samples), 1e-300))
    n0_inv_interp = np.exp(np.interp(Ls_np, L_samples.astype(float), log_n0_inv))
    n0_inv_jax = jnp.array(n0_inv_interp)
    return jnp.where(n0_inv_jax > 0, 1.0 / n0_inv_jax, jnp.inf)


def _per_L_lensing_kernel(L_in, *, l_E_arr, l_E_ll, ee, ls_np, n_l):
    """Column K(:, L) of the lensing kernel at one L, shape (n_l,)."""
    from augr.wigner import wigner3j_vectorized
    L = int(L_in)
    K_col = np.zeros(n_l)
    if L < 2:
        return K_col

    l_B_grid, w3j = wigner3j_vectorized(L, l_E_arr, m1=-2, m2=0)

    l_B_ll = l_B_grid * (l_B_grid + 1)
    L_LL = L * (L + 1)
    geom = -l_B_ll[None, :] + l_E_ll[:, None] + L_LL

    pf = np.sqrt((2 * l_E_arr + 1)[:, None]
                 * (2 * l_B_grid + 1)[None, :]
                 * (2 * L + 1) / (16.0 * np.pi))

    parity_sum = (l_E_arr.astype(int)[:, None]
                  + l_B_grid.astype(int)[None, :] + L)
    odd_mask = (parity_sum % 2 == 1).astype(float)

    f_eb_sq = (pf * w3j * geom) ** 2 * odd_mask

    l_B_map = {int(v): j for j, v in enumerate(l_B_grid)}
    for i_l in range(n_l):
        j = l_B_map.get(int(ls_np[i_l]))
        if j is not None:
            K_col[i_l] = np.sum(ee * f_eb_sq[:, j]) / (2 * ls_np[i_l] + 1)
    return K_col


def _lensing_kernel_fullsky(ls: jnp.ndarray, Ls: jnp.ndarray,
                            spectra: LensingSpectra,
                            l_min: int = 2,
                            l_max: int = 3000,
                            *,
                            w_ee: jnp.ndarray | None = None) -> jnp.ndarray:
    """Full-sky lensing kernel K(l, L), Smith et al. (2012) Eq. 6-7; shape (n_l, n_L).

    K(l_B, L) = 1/(2l_B+1) × Σ_{l_E, odd} C_{l_E}^{EE,unl} [× W_EE(l_E)]
                × |f^{EB}(l_B, l_E, L)|^2

    with ``l_min <= l_E <= l_max`` and the coupling of :func:`_compute_n0_eb_fullsky`.
    Evaluated on a log-spaced L grid and log-interpolated onto ``Ls``.
    """
    cl_ee_unl = np.asarray(spectra.cl_ee_unl)
    if w_ee is not None:
        cl_ee_unl = cl_ee_unl * np.asarray(w_ee)
    ls_np = np.asarray(ls, dtype=float)
    Ls_np = np.asarray(Ls, dtype=float)
    n_l = len(ls_np)
    n_L = len(Ls_np)

    l_E_arr = np.arange(l_min, l_max + 1, dtype=float)

    L_min_int = max(2, int(Ls_np.min()))
    L_max_int = int(Ls_np.max())
    n_L_sample = min(n_L, max(50, L_max_int // 20))
    L_samples = np.unique(np.concatenate([
        np.arange(L_min_int, min(20, L_max_int + 1)),
        np.geomspace(max(20, L_min_int), L_max_int, n_L_sample).astype(int),
    ]).clip(L_min_int, L_max_int).astype(int))

    l_E_int = l_E_arr.astype(int)
    valid_E = (l_E_int >= l_min) & (l_E_int < len(cl_ee_unl))
    ee = np.zeros(len(l_E_arr))
    ee[valid_E] = cl_ee_unl[l_E_int[valid_E]]
    l_E_ll = l_E_arr * (l_E_arr + 1)

    K_columns = _per_L_map(
        partial(_per_L_lensing_kernel, l_E_arr=l_E_arr, l_E_ll=l_E_ll,
                ee=ee, ls_np=ls_np, n_l=n_l),
        L_samples)
    K_samples = np.stack(K_columns, axis=1)  # (n_l, n_L_sample)

    K = np.zeros((n_l, n_L))
    L_samp_f = L_samples.astype(float)
    for i_l in range(n_l):
        log_K = np.log(np.maximum(K_samples[i_l, :], 1e-300))
        K[i_l, :] = np.exp(np.interp(Ls_np, L_samp_f, log_K))

    return jnp.array(K)


# -----------------------------------------------------------------------
# Lensing kernel and residual BB
# -----------------------------------------------------------------------

def lensing_kernel(ls: jnp.ndarray, Ls: jnp.ndarray,
                   spectra: LensingSpectra,
                   l_min: int = 2,
                   l_max: int = 3000,
                   n_phi: int = 128,
                   fullsky: bool = False,
                   *,
                   w_ee: jnp.ndarray | None = None,
                   remat: bool = True) -> jnp.ndarray:
    """Lensing kernel K(l, L) such that C_l^{BB,lens} = Σ_L K(l,L) C_L^{φφ}.

    First order in the gradient expansion. Flat-sky:

      K(l, L) = L/(2π)² ∫dψ C_{|l-L|}^{EE,unl} [L·(l-L)]² sin²(2φ_{l-L})

    Full-sky: see :func:`_lensing_kernel_fullsky` (~1% from CAMB at ℓ ≤ 20, worse at
    higher ℓ).

    Args:
        ls:      BB multipoles, shape (n_l,).
        Ls:      Lensing multipoles, shape (n_L,); consecutive integers for the sum
                 above to hold.
        spectra: LensingSpectra.
        l_min, l_max:  E-mode multipole range (full-sky only; the flat-sky integral
                 uses every E mode in ``spectra``).
        n_phi:   Quadrature nodes (flat-sky only).
        fullsky: Use the numpy Wigner-3j coupling.
        w_ee:    Optional factor W_EE(ℓ_E) multiplying C_EE(ℓ_E), on the grid of
                 spectra.cl_ee_unl; used by :func:`residual_cl_bb`.
        remat:   Gradient checkpointing, see :func:`_scan` (flat-sky only).

    Returns:
        K, shape (n_l, n_L).
    """
    if fullsky:
        return _lensing_kernel_fullsky(ls, Ls, spectra, l_min, l_max,
                                        w_ee=w_ee)

    phi, w_phi = _gl_nodes(n_phi)
    cl_ee_unl = spectra.cl_ee_unl
    cl_ee_weighted = cl_ee_unl if w_ee is None else cl_ee_unl * w_ee

    # Geometry: l along the x-axis, L = L(cos ψ, sin ψ), so
    #   L·(l-L) = lL cos ψ - L²
    #   φ_{l-L} = atan2(-L sin ψ, l - L cos ψ)

    def compute_K_column(L_val):
        """K(l, L_val) for all l, shape (n_l,)."""
        ls_ = ls[:, None]       # (n_l, 1)
        psi = phi[None, :]      # (1, n_phi)

        lmL_x = ls_ - L_val * jnp.cos(psi)    # (n_l, n_phi)
        lmL_y = -L_val * jnp.sin(psi)          # (1, n_phi) broadcasts
        lmL_mag = jnp.sqrt(lmL_x**2 + lmL_y**2)

        LdotlmL = L_val * (ls_ * jnp.cos(psi) - L_val)

        phi_lmL = jnp.arctan2(lmL_y, lmL_x)
        sin2phi = jnp.sin(2.0 * phi_lmL)

        cl_ee_at_lmL = _interp_at(cl_ee_weighted, lmL_mag)

        integrand = cl_ee_at_lmL * LdotlmL**2 * sin2phi**2

        K_col = jnp.sum(integrand * w_phi[None, :], axis=1) * L_val / (2 * jnp.pi)**2
        return K_col

    def scan_K(_, L_val):
        return None, compute_K_column(L_val)

    _, K_columns = _scan(scan_K, None, Ls, remat=remat)
    return K_columns.T


def residual_cl_bb(ls: jnp.ndarray, Ls: jnp.ndarray,
                   spectra: LensingSpectra,
                   n0_mv: jnp.ndarray,
                   l_min: int = 2,
                   l_max: int = 3000,
                   n_phi: int = 128,
                   fullsky: bool = False,
                   *,
                   nl_ee: jnp.ndarray | None = None,
                   backend: str = "numpy",
                   remat: bool = True,
                   l_batch: int = 1) -> jnp.ndarray:
    """Residual lensing BB after QE delensing (Smith et al. 2012, Eq. 12).

    The lensed BB minus the power of the delensing template:

        C_l^{BB,res} = C_l^{BB,len} - K_WEE @ [C_φφ W_φφ]
        W_φφ(L) = C_φφ / (C_φφ + N_0),   W_EE(ℓ) = C_EE / (C_EE + N_EE)

    where K_WEE is :func:`lensing_kernel` with the factor W_EE(ℓ_E). The lensed BB is
    ``spectra.cl_bb_len``, not ``K @ C_φφ``: B power sourced above the kernel's ℓ_E and
    L ranges cannot be removed but is still present. As N_0 -> inf the residual is
    exactly the lensed BB.

    Args:
        ls:      BB multipoles, shape (n_l,).
        Ls:      Lensing multipoles, shape (n_L,).
        spectra: LensingSpectra.
        n0_mv:   MV reconstruction noise N_0(L), shape (n_L,).
        l_min, l_max, n_phi, remat: passed to :func:`lensing_kernel`.
        nl_ee:   EE noise [μK²] on the grid of spectra.cl_ee_unl. None sets W_EE = 1,
                 which is optimistic unless C_EE >> N_EE at the lensing peak.
        backend, l_batch: as in :func:`compute_n0_mv`.

    Returns:
        C_l^{BB,res} [μK²], shape (n_l,).
    """
    if fullsky and backend == "jax":
        from augr.delensing_fullsky_jax import residual_cl_bb_fullsky_jax
        return residual_cl_bb_fullsky_jax(
            ls, Ls, spectra, n0_mv, l_min, l_max, nl_ee=nl_ee,
            l_batch=l_batch, remat=remat)
    if backend not in ("numpy", "jax"):
        raise ValueError(f"backend must be 'numpy' or 'jax'; got {backend!r}")

    cl_pp_at_L = _interp_at(spectra.cl_pp, Ls)
    w_pp = cl_pp_at_L / (cl_pp_at_L + n0_mv)
    cl_bb_len = _interp_at(spectra.cl_bb_len, jnp.asarray(ls, dtype=float))

    w_ee = None
    if nl_ee is not None:
        cl_ee = spectra.cl_ee_unl
        w_ee = cl_ee / (cl_ee + jnp.asarray(nl_ee))
    K_tmpl = lensing_kernel(ls, Ls, spectra, l_min, l_max, n_phi,
                            fullsky=fullsky, w_ee=w_ee, remat=remat)
    return cl_bb_len - K_tmpl @ (cl_pp_at_L * w_pp)


# -----------------------------------------------------------------------
# Iterative delensing
# -----------------------------------------------------------------------

@dataclass(frozen=True)
class DelensedSpectra:
    """Output of the iterative delensing procedure.

    Attributes:
        ls:         BB multipoles of the residual, shape (n_l,).
        cl_bb_res:  Residual lensing BB [μK²], shape (n_l,).
        n0_mv:      MV reconstruction noise at the final iteration, shape (n_L,).
        Ls:         Lensing multipoles, shape (n_L,).
        n_iter:     Number of iterations performed.
        A_lens_eff: sum(cl_bb_res) / sum(cl_bb_lens) over ls (unweighted).
    """
    ls: jnp.ndarray
    cl_bb_res: jnp.ndarray
    n0_mv: jnp.ndarray
    Ls: jnp.ndarray
    n_iter: int
    A_lens_eff: float


#: Number of log-spaced BB multipoles on which the iteration solves the residual.
_N_FILTER_LS = 80


def _filter_ls(l_max_b: int) -> np.ndarray:
    """Integer multipoles 2..l_max_b on which the iteration solves its residual BB."""
    return np.unique(np.round(np.geomspace(2, int(l_max_b), _N_FILTER_LS))).astype(float)


def _delens_core(spectra: LensingSpectra,
                 nl_tt: jnp.ndarray,
                 nl_ee: jnp.ndarray,
                 nl_bb: jnp.ndarray,
                 ls: jnp.ndarray,
                 Ls: jnp.ndarray,
                 *,
                 n_iter: int,
                 l_min_qe: int,
                 l_max_qe: int,
                 n_phi: int,
                 fullsky: bool,
                 backend: str = "numpy",
                 remat: bool = True,
                 n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
                 l_batch: int = 1
                 ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Iterative delensing in jnp, with no host-side casts or I/O.

    Jit- and grad-traceable in the noise spectra for flat-sky and for full-sky with
    ``backend="jax"``; full-sky with ``backend="numpy"`` runs eagerly only. ``spectra``
    is a compile-time constant: close over it when jitting. ``Ls`` must be concrete.

    The BB in the EB/TB filters is delensed at every multipole the filters use, up to
    l_max_qe, on the grid of :func:`_filter_ls`. ``ls`` only sets where the final residual
    is returned. Most of the EB reconstruction noise comes from lensing B at ell of several
    hundred and above, so the filters must not be limited to ``ls``.

    Returns:
        (cl_bb_res, n0_mv, A_lens_eff, a_lens_history): at ls, at Ls, a scalar, and the
        A_lens_eff of each iteration, shape (n_iter,). History entries before the last
        use the residual interpolated to ls.
    """
    cl_bb_lens_at_ls = _interp_at(spectra.cl_bb_len, ls)

    # BB in the EB/TB filter denominators; starts at the full lensed BB.
    cl_bb_current = spectra.cl_bb_len
    cl_bb_res = jnp.zeros_like(ls)
    n0 = jnp.zeros_like(Ls)
    a_lens_hist = []
    filter_ls = _filter_ls(min(int(l_max_qe), len(spectra.cl_bb_len) - 1))
    cl_bb_lens_at_filter_ls = _interp_at(spectra.cl_bb_len, jnp.asarray(filter_ls))

    for iteration in range(n_iter):
        last = iteration == n_iter - 1
        # The estimators add spectra.cl_bb_len to the noise they are given; this
        # effective noise makes their total cl_bb_current + nl_bb.
        nl_bb_eff = cl_bb_current - spectra.cl_bb_len + nl_bb

        n0 = compute_n0_mv(Ls, spectra, nl_tt, nl_ee, nl_bb_eff,
                           l_min_qe, l_max_qe, n_phi, fullsky=fullsky,
                           backend=backend, remat=remat,
                           n_L_sample=n_L_sample, l_batch=l_batch)

        # For the next iteration's filters, or at the requested ls after the last.
        res = residual_cl_bb(ls if last else filter_ls, Ls, spectra, n0,
                             l_min_qe, l_max_qe, n_phi,
                             fullsky=fullsky, nl_ee=nl_ee,
                             backend=backend, remat=remat,
                             l_batch=l_batch)
        if last:
            cl_bb_res = res
            a_lens_hist.append(jnp.sum(res) / jnp.sum(cl_bb_lens_at_ls))
            break

        # Residual / lensed is smooth in ell, so interpolate the ratio.
        ratio = res / cl_bb_lens_at_filter_ls
        cl_bb_current = jnp.interp(spectra.ells, filter_ls, ratio) * spectra.cl_bb_len
        a_lens_hist.append(jnp.sum(jnp.interp(ls, filter_ls, ratio) * cl_bb_lens_at_ls)
                           / jnp.sum(cl_bb_lens_at_ls))

    A_lens_eff = jnp.sum(cl_bb_res) / jnp.sum(cl_bb_lens_at_ls)
    return cl_bb_res, n0, A_lens_eff, jnp.stack(a_lens_hist)


def delens_residual_bb(spectra: LensingSpectra,
                       nl_tt: jnp.ndarray,
                       nl_ee: jnp.ndarray,
                       nl_bb: jnp.ndarray,
                       ls: jnp.ndarray | None = None,
                       L_max: int = 3000,
                       l_min_qe: int = 2,
                       l_max_qe: int = 3000,
                       n_phi: int = 128,
                       n_iter: int = 5,
                       *,
                       remat: bool = True,
                       n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
                       l_batch: int = 1,
                       fullsky: bool = True) -> jnp.ndarray:
    """Residual lensing BB from iterative QE delensing, differentiable in the noise.

    jax.jit- and jax.grad-traceable in (nl_tt, nl_ee, nl_bb). Every other argument is a
    compile-time constant: close over it, or keep it a Python value. Returns
    C_l^{BB,res} [μK²] at ``ls`` (default 2..300).

    Arguments as in :func:`iterate_delensing`, with these differences: the full-sky path
    always uses the JAX backend, and ``fullsky`` defaults to True. Full-sky is exact at
    low L and its L loop parallelises; the flat-sky scan over l1 is serial.

    ``remat=True`` keeps reverse-mode memory small; without it the tape grows as
    ``l_max_qe**2 * n_phi`` (~90 GB at l_max_qe=1000, flat-sky). See :func:`_scan`.
    """
    if ls is None:
        ls = jnp.arange(2, 301, dtype=float)
    # numpy, so that Ls stays concrete under jit: it sizes the full-sky L grid.
    Ls = np.arange(2, L_max + 1, dtype=float)
    cl_bb_res, _n0, _a, _hist = _delens_core(
        spectra, nl_tt, nl_ee, nl_bb, ls, Ls,
        n_iter=n_iter, l_min_qe=l_min_qe, l_max_qe=l_max_qe,
        n_phi=n_phi, fullsky=fullsky, backend="jax", remat=remat,
        n_L_sample=n_L_sample, l_batch=l_batch)
    return cl_bb_res


def iterate_delensing(spectra: LensingSpectra,
                      nl_tt: jnp.ndarray,
                      nl_ee: jnp.ndarray,
                      nl_bb: jnp.ndarray,
                      ls: jnp.ndarray | None = None,
                      L_max: int = 3000,
                      l_min_qe: int = 2,
                      l_max_qe: int = 3000,
                      n_phi: int = 128,
                      n_iter: int = 5,
                      verbose: bool = False,
                      fullsky: bool = False,
                      backend: str = "numpy",
                      remat: bool = True,
                      n_L_sample: int | str | None = AUTO_N_L_SAMPLE,
                      l_batch: int = 1) -> DelensedSpectra:
    """Iterative QE delensing: self-consistent residual lensing BB.

    Lensing B modes act as noise for the EB reconstruction (Smith et al. 2012 Sec. 3.1),
    so each round's residual BB replaces the lensed BB in the next round's filters, as
    in CLASS_delens (Trendafilova, Hotinli & Meyers 2024):
      1. Start from C_l^{BB,tot} = C_l^{BB,lensed} + N_l^{BB}.
      2. Compute the MV N_0(L) with the current C_l^{BB,tot} in the EB/TB filters.
      3. Compute C_l^{BB,res} (:func:`residual_cl_bb`, with W_EE).
      4. Set C_l^{BB,tot} = C_l^{BB,res} + N_l^{BB} and repeat from 2.

    Responses always use unlensed spectra; only the filter denominators change.

    Args:
        spectra:    LensingSpectra.
        nl_tt, nl_ee, nl_bb:  Combined noise spectra [μK²], beam-deconvolved, indexed
                    by ell, with the same length as spectra.ells.
        ls:         BB multipoles for output (default: 2..300). The filters are
                    delensed at every multipole they use, whatever ``ls`` is.
        L_max:      Maximum lensing multipole for reconstruction.
        l_min_qe, l_max_qe:  Multipole range of the maps used in the reconstruction.
        n_phi:      Quadrature nodes (flat-sky only).
        n_iter:     Number of iterations (3-5 typically sufficient).
        verbose:    Print A_lens_eff at each iteration.
        fullsky:    Use full-sky Wigner 3j coupling.
        backend:    Full-sky only. 'numpy' (default) uses the process-pool drivers;
                    'jax' the jit- and grad-traceable ones in
                    ``augr.delensing_fullsky_jax``. Flat-sky is always jnp.
        remat:      Gradient checkpointing, for the flat-sky and full-sky JAX paths.
                    Python bool, read at trace time.
        n_L_sample: Full-sky only. ``"auto"`` (default) evaluates N_0 at every L < 20
                    plus :func:`default_n_L_sample` log-spaced samples and
                    log-interpolates ``N_0^{-1}``; an int sets that count; ``None``
                    evaluates every L.
        l_batch:    Full-sky JAX backend only. L values vmapped into each step of the
                    L loop; Python int. See :func:`augr.delensing_fullsky_jax._map`.

    Returns:
        DelensedSpectra with residual BB, final N_0, and effective A_lens.
    """
    if ls is None:
        ls = jnp.arange(2, 301, dtype=float)

    # numpy, so that Ls stays concrete under jit: it sizes the full-sky L grid.
    Ls = np.arange(2, L_max + 1, dtype=float)

    cl_bb_res, n0, A_lens_eff, a_lens_hist = _delens_core(
        spectra, nl_tt, nl_ee, nl_bb, ls, Ls,
        n_iter=n_iter, l_min_qe=l_min_qe, l_max_qe=l_max_qe,
        n_phi=n_phi, fullsky=fullsky, backend=backend, remat=remat,
        n_L_sample=n_L_sample, l_batch=l_batch)

    if verbose:
        for i in range(n_iter):
            print(f"  Iteration {i + 1}: "
                  f"A_lens_eff = {float(a_lens_hist[i]):.4f}")

    return DelensedSpectra(
        ls=ls,
        cl_bb_res=cl_bb_res,
        n0_mv=n0,
        Ls=Ls,
        n_iter=n_iter,
        A_lens_eff=float(A_lens_eff),
    )
