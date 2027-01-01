"""cleaning.py: the component-separation cleaner interface.

A :class:`Cleaner` turns per-band Q/U maps into a :class:`CleanerResult`: a cleaned B-mode alm
plus a ``project`` method that applies the same weights to other map sets (foreground-only,
noise-only, CMB-only). :func:`nilc_cleaner` and :func:`cmilc_cleaner` build interchangeable
cleaners from :mod:`augr.nilc` and :mod:`augr.cmilc`.

With ``clean_e=True`` the result also carries cleaned E modes: ``cleaned_e_alm``,
``weights_e``, ``project_e`` and ``cleaned_qu()``, the Q/U map that
:func:`augr.masking.masked_wiener_bb` takes. These are optional and not in the protocol.

GNILC (:mod:`augr.gnilc`) is not a cleaner: it takes a second, CMB+noise map set and returns a
foreground-residual template.
"""

from __future__ import annotations

import functools
from typing import Protocol, runtime_checkable

import jax

from .cmilc import CMILC08_MOMENTS, cmilc_clean
from .config import FIDUCIAL_BK15
from .nilc import nilc_clean

# ---------------------------------------------------------------------------
# Protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class CleanerResult(Protocol):
    """Structural type of a cleaner's output; :class:`augr.nilc.NILCResult` satisfies it.

    Attributes
    ----------
    cleaned_b_alm
        Cleaned B-mode alm at the common resolution, shape ``(Nlm,)``.
    lmax, nside, n_iter
        Transform configuration, reused by ``project``.
    beam_fwhm_arcmin
        Per-band input beam FWHMs [arcmin], length ``n_band``.
    common_fwhm_arcmin
        FWHM of the Gaussian common beam still in ``cleaned_b_alm`` [arcmin].
    """

    cleaned_b_alm: jax.Array
    lmax: int
    nside: int
    n_iter: int
    beam_fwhm_arcmin: tuple[float, ...]
    common_fwhm_arcmin: float

    def project(self, passive_band_qu: jax.Array) -> jax.Array:
        """Apply the stored weights to another map set → its cleaned B alm."""
        ...


@runtime_checkable
class Cleaner(Protocol):
    """Structural type of a component-separation cleaner: per-band Q/U → :class:`CleanerResult`.

    The factories bind the cleaner-specific settings; the call takes the data, the beams, the
    transform band limit and the optional covariance weight.
    """

    def __call__(
        self,
        band_qu: jax.Array,
        beam_fwhm_arcmin,
        beam_shape_p=None,
        *,
        lmax: int,
        nside: int,
        cov_weight=None,
    ) -> CleanerResult:
        """Clean per-band Q/U maps ``(n_band, 2, npix)`` [μK_CMB].

        ``beam_shape_p`` is the optional per-band beam shape exponent (``None`` → Gaussian).
        ``cov_weight`` is an optional per-pixel weight ``(npix,)`` on the covariance the weights
        are fitted to (``None`` → every pixel). It is a call argument so that a traced mask does
        not become a compile-time constant of the cleaner.
        """
        ...


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def nilc_cleaner(
    *,
    needlet_peaks=None,
    localization_fwhm_arcmin: float | None = None,
    localization_min_modes: float | None = None,
    common_fwhm_arcmin: float | None = None,
    n_iter: int = 3,
    ridge: float = 1e-10,
    beam_band_limit: float = 0.1,
    clean_e: bool = False,
    needlet_batch: int | None = None,
) -> Cleaner:
    """A blind-NILC :class:`Cleaner`; the arguments are those of :func:`augr.nilc.nilc_clean`.

    Returns a ``functools.partial`` of ``nilc_clean``, which is picklable, so it also works with
    ``mc_cutsky_bandpowers(workers > 1)``.
    """
    return functools.partial(
        nilc_clean,
        needlet_peaks=needlet_peaks,
        needlet_batch=needlet_batch,
        localization_fwhm_arcmin=localization_fwhm_arcmin,
        localization_min_modes=localization_min_modes,
        common_fwhm_arcmin=common_fwhm_arcmin,
        n_iter=n_iter,
        ridge=ridge,
        beam_band_limit=beam_band_limit,
        clean_e=clean_e,
    )


def cmilc_cleaner(
    freqs,
    *,
    moments: tuple[str, ...] = CMILC08_MOMENTS,
    fiducial=FIDUCIAL_BK15,
    bandpasses=None,
    needlet_peaks=None,
    localization_fwhm_arcmin: float | None = None,
    localization_min_modes: float | None = None,
    common_fwhm_arcmin: float | None = None,
    n_iter: int = 3,
    ridge: float = 1e-10,
    beam_band_limit: float = 0.1,
    clean_e: bool = False,
) -> Cleaner:
    """A cMILC :class:`Cleaner`; the arguments are those of :func:`augr.cmilc.cmilc_clean`.

    ``freqs`` are the band-centre frequencies [GHz], bound here together with ``moments``. The
    call needs concrete (not traced) beams. Returns a closure, which cannot be pickled: use it
    with ``workers=1``.
    """

    def _cleaner(band_qu, beam_fwhm_arcmin, beam_shape_p=None, *, lmax, nside, cov_weight=None):
        return cmilc_clean(
            band_qu,
            beam_fwhm_arcmin,
            freqs,
            beam_shape_p=beam_shape_p,
            lmax=lmax,
            nside=nside,
            moments=moments,
            fiducial=fiducial,
            bandpasses=bandpasses,
            needlet_peaks=needlet_peaks,
            localization_fwhm_arcmin=localization_fwhm_arcmin,
            localization_min_modes=localization_min_modes,
            common_fwhm_arcmin=common_fwhm_arcmin,
            n_iter=n_iter,
            ridge=ridge,
            beam_band_limit=beam_band_limit,
            clean_e=clean_e,
            cov_weight=cov_weight,
        )

    return _cleaner
