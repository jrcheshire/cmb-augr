"""compsep_sims.py: per-band sky and noise simulations for map-based component separation.

:func:`harmonic_sky` draws the CMB and analyzes the PySM foregrounds once; it does not depend
on the beams. :func:`beam_harmonic_sky` applies the band beams, and :func:`assemble_band_maps`
adds noise. The last two are differentiable, in the beams and in the per-band noise power
``w_inv``. Seeds and keys are explicit, so the same sky and noise draws can be reused across
designs (common random numbers).

Conventions
-----------
* Units are μK_CMB; PySM emission is converted from μK_RJ.
* Q/U have the HEALPix-internal sign; negate U for IAU.
* The CMB is a Gaussian realization of ``C_ℓ^{BB}(r) = r·C_ℓ^{tensor} + C_ℓ^{lensing}``. E modes are
  drawn only when ``cl_ee`` is given, and independently of B: no lensing non-Gaussianity and no
  TE, EB or Eφ correlation.
* Each band is smoothed by ``instrument.beam_bl`` applied equally to E and B.

Foregrounds need ``pysm3`` (the ``[compsep]`` extra); maps need an SHT backend (:mod:`augr.sht`).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from . import units
from .bandpass import Bandpass
from .instrument import beam_bl
from .noise_sims import correlated_noise_maps, noise_maps
from .sht import alm_size, almxfl, check_band_limit, synthesis
from .spectra import CMBSpectra

# PySM preset combinations (PySM 3.4, arXiv:2502.20452).
#   d1, d10  one modified blackbody, β and T varying over the sky (d10: GNILC templates)
#   d11      d10 with small scales drawn per seed (d10 is one fixed draw)
#   d12      six-layer dust (SED mixing along the line of sight)
#   s1, s5   power-law synchrotron, index varying over the sky
#   s6       s5 with small scales drawn per seed (s5 is one fixed draw)
#   s7       s5 with spectral curvature
#   a2       two spinning-dust components, 2% polarized along the dust angles
#   co3      CO 1-0, 2-1, 3-2 lines, 0.1% polarized, with high-latitude clouds;
#            needs a finite bandpass in every band (see _emission_iqu_bandpass)
_FG_PRESETS: dict[str, tuple[str, ...]] = {
    "d1s1": ("d1", "s1"),
    "d10s5": ("d10", "s5"),
    "d10s6": ("d10", "s6"),
    "d10": ("d10",),
    "s6": ("s6",),
    "d11s6": ("d11", "s6"),
    "d12s7": ("d12", "s7"),
    "d1s1a2co3": ("d1", "s1", "a2", "co3"),
    "d12s7a2co3": ("d12", "s7", "a2", "co3"),
    "d10s5a2": ("d10", "s5", "a2"),
    "d12s7a2": ("d12", "s7", "a2"),
}


def _require_pysm():
    """Return ``(pysm3, pysm3.units)``, or raise an ``ImportError`` that names the extra."""
    try:
        import pysm3
        import pysm3.units as u

        return pysm3, u
    except ImportError as exc:  # pragma: no cover - exercised only without pysm3
        raise ImportError(
            "augr.compsep_sims foreground generation requires 'pysm3', which "
            "ships with the component-separation extra. Install it with:\n"
            "    pip install 'cmb-augr[compsep]'"
        ) from exc


# ---------------------------------------------------------------------------
# noise-free sky
# ---------------------------------------------------------------------------


class BandSky(eqx.Module):
    """Beam-smoothed, noise-free per-band sky maps [μK_CMB].

    Attributes
    ----------
    freqs_ghz
        Band centre frequencies [GHz], length ``n_band``.
    beam_fwhm_arcmin
        Per-band beam FWHM [arcmin], length ``n_band``. Metadata; the maps are already beamed.
    nside, lmax
        HEALPix resolution and band limit.
    r_in
        Tensor-to-scalar ratio of the CMB realization.
    cmb_qu
        Beamed CMB Q/U, shape ``(n_band, 2, npix)``.
    fg_qu
        Beamed foreground Q/U, shape ``(n_band, 2, npix)``; zero without a foreground model.
    """

    freqs_ghz: tuple[float, ...] = eqx.field(static=True)
    beam_fwhm_arcmin: tuple[float, ...] = eqx.field(static=True)
    nside: int = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    r_in: float = eqx.field(static=True)
    cmb_qu: jax.Array
    fg_qu: jax.Array

    @property
    def n_band(self) -> int:
        return len(self.freqs_ghz)

    @property
    def npix(self) -> int:
        return 12 * self.nside**2


class HarmonicSky(eqx.Module):
    """Unbeamed sky in harmonic space: CMB alm and per-band foreground E/B alm [μK_CMB].

    Independent of the band beams, so one instance serves a whole aperture sweep through
    :func:`beam_harmonic_sky`. All alm are in healpy packing, with ``n_alm = alm_size(lmax)``.

    Attributes
    ----------
    freqs_ghz
        Band centre frequencies [GHz], length ``n_band``.
    nside, lmax
        HEALPix resolution and band limit.
    r_in
        Tensor-to-scalar ratio of the CMB realization.
    cmb_b_alm
        CMB B-mode alm, shape ``(n_alm,)``.
    fg_eb_alm
        Per-band foreground E/B alm, shape ``(n_band, 2, n_alm)``, or ``None`` for a CMB-only sky.
    cmb_e_alm
        CMB E-mode alm, shape ``(n_alm,)``, or ``None`` for a B-only CMB. Needed for E→B leakage
        on a cut sky.
    cmb_b_lens_alm
        Lensing part of ``cmb_b_alm``, shape ``(n_alm,)``, or ``None`` if the realization was not
        split. The tensor part is the difference. :func:`beam_harmonic_sky` can rescale it.
    fg_comp_eb_alm
        Foregrounds split by PySM component, shape ``(n_comp, n_band, 2, n_alm)``
        (:func:`fg_eb_alm_components`), or ``None``. Must sum to ``fg_eb_alm``.
    """

    freqs_ghz: tuple[float, ...] = eqx.field(static=True)
    nside: int = eqx.field(static=True)
    lmax: int = eqx.field(static=True)
    r_in: float = eqx.field(static=True)
    cmb_b_alm: jax.Array
    fg_eb_alm: jax.Array | None
    cmb_e_alm: jax.Array | None = None
    cmb_b_lens_alm: jax.Array | None = None
    fg_comp_eb_alm: jax.Array | None = None

    @property
    def n_band(self) -> int:
        return len(self.freqs_ghz)


# First entry of the key that seeds each kind of random draw.
_STREAM_CMB_B, _STREAM_CMB_E, _STREAM_CMB_B_TENSOR, _STREAM_FG = range(4)


def _stream_seed(stream: int, *key: int) -> int:
    """32-bit seed for one random draw, independent between streams and between keys.

    Nearby simulation numbers would otherwise share draws (E of one sim with B of the next).
    """
    words = [int(stream), *(int(k) & 0xFFFFFFFF for k in key)]
    return int(np.random.SeedSequence(words).generate_state(1)[0])


def cmb_b_alm(spectra: CMBSpectra, r_in: float, lmax: int, *, seed: int = 0) -> jax.Array:
    """Gaussian CMB B-mode alm from ``C_ℓ^{BB}(r_in)``, shape ``(alm_size(lmax),)`` [μK].

    Independent of :func:`cmb_e_alm` at every ``seed``. Reseeds numpy's global RNG.
    """
    import healpy as hp

    ells = np.arange(lmax + 1)
    cl_bb = np.asarray(spectra.cl_bb(jnp.asarray(ells, dtype=float), float(r_in)))
    cl_bb = np.clip(cl_bb, 0.0, None)  # guard tiny negative interpolation undershoot
    np.random.seed(_stream_seed(_STREAM_CMB_B, seed))  # noqa: NPY002 - synalm uses the global RNG
    b_alm = hp.synalm(cl_bb, lmax=lmax, new=True)
    return jnp.asarray(b_alm)


def cmb_b_alm_split(
    spectra: CMBSpectra, r_in: float, lmax: int, *, seed: int = 0
) -> tuple[jax.Array, jax.Array]:
    """CMB B alm as independent ``(lensing, tensor)`` parts, each ``(alm_size(lmax),)`` [μK].

    The sum has the statistics of :func:`cmb_b_alm`. The lensing part uses the random numbers of
    ``cmb_b_alm`` and the tensor part its own, so the sum equals ``cmb_b_alm`` at the same seed
    only for ``r_in = 0``. Reseeds numpy's global RNG.
    """
    import healpy as hp

    ells = np.arange(lmax + 1)
    cl_lens = np.asarray(spectra.cl_lensing(jnp.asarray(ells, dtype=float)))
    cl_tens = float(r_in) * np.asarray(
        spectra.cl_tensor_r1(jnp.asarray(ells, dtype=float))
    )
    # guard tiny negative interpolation undershoot
    cl_lens = np.clip(cl_lens, 0.0, None)
    cl_tens = np.clip(cl_tens, 0.0, None)

    np.random.seed(_stream_seed(_STREAM_CMB_B, seed))  # noqa: NPY002 - synalm uses the global RNG
    b_lens = hp.synalm(cl_lens, lmax=lmax, new=True)
    np.random.seed(_stream_seed(_STREAM_CMB_B_TENSOR, seed))  # noqa: NPY002 - as above
    b_tens = hp.synalm(cl_tens, lmax=lmax, new=True)
    return jnp.asarray(b_lens), jnp.asarray(b_tens)


def cmb_e_alm(cl_ee: jax.Array, lmax: int, *, seed: int = 0) -> jax.Array:
    """Gaussian CMB E-mode alm from ``cl_ee`` [μK²] on ``ℓ = 0..lmax``, shape ``(alm_size(lmax),)``.

    For E→B leakage use the lensed spectrum, ``augr.delensing.load_lensing_spectra().cl_ee_len``.
    Independent of :func:`cmb_b_alm` at every ``seed``. Reseeds numpy's global RNG.
    """
    import healpy as hp

    cl = np.clip(np.asarray(cl_ee)[: lmax + 1], 0.0, None)
    np.random.seed(_stream_seed(_STREAM_CMB_E, seed))  # noqa: NPY002 - synalm uses the global RNG
    e_alm = hp.synalm(cl, lmax=lmax, new=True)
    return jnp.asarray(e_alm)


def _beam_qu_from_eb(
    alm_e: jax.Array, alm_b: jax.Array, fwhm_arcmin: float, lmax: int, nside: int, p: float = 1.0
) -> jax.Array:
    """E/B alm → beam-smoothed Q/U map, shape ``(2, npix)``.

    The beam is ``beam_bl(ℓ, fwhm_arcmin, p)`` (``p = 1`` → Gaussian), differentiable in both.
    """
    bl = beam_bl(jnp.arange(lmax + 1, dtype=float), fwhm_arcmin, p)
    e_beamed = almxfl(jnp.asarray(alm_e), bl, lmax)
    b_beamed = almxfl(jnp.asarray(alm_b), bl, lmax)
    return synthesis(jnp.stack([e_beamed, b_beamed], axis=0), 2, lmax, nside)


def cmb_eb_qu(
    alm_e: jax.Array, alm_b: jax.Array, fwhm_arcmin: float, lmax: int, nside: int, p: float = 1.0
) -> jax.Array:
    """One E/B alm pair, one beam → Q/U map ``(2, npix)``.

    A zero ``alm_b`` gives an E-only sky (E→B leakage), a zero ``alm_e`` a B-only sky (transfer
    function).
    """
    return _beam_qu_from_eb(alm_e, alm_b, fwhm_arcmin, lmax, nside, p)


def cmb_band_qu(
    b_alm: jax.Array,
    beam_fwhm_arcmin: tuple[float, ...],
    lmax: int,
    nside: int,
    *,
    e_alm: jax.Array | None = None,
    beam_shape_p=None,
) -> jax.Array:
    """CMB B alm (and optional ``e_alm``), beamed per band → Q/U ``(n_band, 2, npix)``.

    ``beam_shape_p`` is the per-band beam shape exponent (``None`` → Gaussian).
    """
    alm_e = jnp.zeros_like(b_alm) if e_alm is None else jnp.asarray(e_alm)
    n_band = len(beam_fwhm_arcmin)
    ps = [1.0] * n_band if beam_shape_p is None else beam_shape_p
    return jnp.stack(
        [
            _beam_qu_from_eb(alm_e, b_alm, fw, lmax, nside, p)
            for fw, p in zip(beam_fwhm_arcmin, ps, strict=True)
        ],
        axis=0,
    )


def _seeded_component_config(fg_model: str, fg_seed: int) -> dict:
    """PySM ``component_config`` for ``fg_model``, with explicit seeds for stochastic components.

    PySM ``*Realization`` classes seed themselves from entropy when ``seeds`` is unset, which
    would draw a different sky on every call. Fixed-template components take no seed and do
    not depend on ``fg_seed``.
    """
    from pysm3.sky import PRESET_MODELS

    config: dict[str, dict] = {}
    for k, preset in enumerate(_FG_PRESETS[fg_model]):
        cfg = copy.deepcopy(PRESET_MODELS[preset])
        if "Realization" in cfg.get("class", ""):
            cfg["seeds"] = _component_seeds(fg_seed, k)
        config[preset] = cfg
    return config


def _component_seeds(fg_seed: int, k: int) -> list[int]:
    """Seeds of the ``k``-th component of a preset at ``fg_seed``.

    One per quantity drawn, distinct between components and skies.
    ``ModifiedBlackBodyRealization`` reads all three; ``PowerLawRealization`` reads the first two.
    """
    return [_stream_seed(_STREAM_FG, fg_seed, k, j) for j in range(3)]


# Attributes a PySM *Realization component sets from ``draw_realization``, in the
# order it returns them (pysm3 3.4: dust_realization.py / power_law_realization.py).
_REALIZATION_FIELDS: dict[str, tuple[str, ...]] = {
    "ModifiedBlackBodyRealization": ("I_ref", "Q_ref", "U_ref", "mbb_index", "mbb_temperature"),
    "PowerLawRealization": ("I_ref", "Q_ref", "U_ref", "pl_index"),
}


def _is_line_component(comp) -> bool:
    """True for PySM line emission (``COLines``): delta lines, no monochromatic value."""
    from pysm3.models import COLines

    return isinstance(comp, COLines)


def _emission_iqu_mono(sky, nu_ghz: float, u) -> np.ndarray:
    """Monochromatic PySM emission at ``nu_ghz`` → ``(3, npix)`` μK_CMB.

    Raises ``ValueError`` for a sky with line emission: ``COLines`` emits only at exactly the
    line frequency, so a band-centre evaluation would silently drop it.
    """
    if any(_is_line_component(c) for c in sky.components):
        raise ValueError(
            "this sky has line emission (PySM COLines), which has no monochromatic "
            "value; integrate it over a finite Bandpass."
        )
    emission = sky.get_emission(nu_ghz * u.GHz)
    emission = emission.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(nu_ghz * u.GHz))
    return np.asarray(emission.value, dtype=np.float64)


def _trapz_weights(x: np.ndarray) -> np.ndarray:
    """Per-sample weights ``t`` such that ``np.trapezoid(y, x) == sum(t * y)``."""
    x = np.asarray(x, dtype=np.float64)
    tw = np.empty_like(x)
    tw[0] = 0.5 * (x[1] - x[0])
    tw[-1] = 0.5 * (x[-1] - x[-2])
    if x.size > 2:
        tw[1:-1] = 0.5 * (x[2:] - x[:-2])
    return tw


def _emission_iqu_bandpass(sky, bp: Bandpass, u) -> np.ndarray:
    """Bandpass-integrated PySM emission over ``bp`` → ``(3, npix)`` μK_CMB.

        map_band = ∫ map(ν) g(ν) dν / ∫ g(ν) dν ,   g(ν) = w(ν)·ν²·rj_to_cmb(ν) ,

    by the trapezoidal rule on the bandpass grid. This is the kernel of
    :func:`augr.units.color_correct`, so the sky matches the SEDs that cMILC deprojects. PySM's
    own integrator is not used: in PySM 3.4.2 it calls ``np.trapz``, which numpy 2 removed.

    A line (PySM ``COLines``) is a delta in ν that the grid would miss. Each line inside the grid
    enters as its μK_RJ template times ``w(ν_l)·ν_l²`` (``w·ν²`` interpolated linearly), over the
    same ``∫ g dν``, as in PySM's own weighting.
    """
    nu = np.asarray(bp.nu_ghz, dtype=np.float64)
    w = np.asarray(bp.weights, dtype=np.float64)
    g = w * nu**2 * np.asarray(units.rj_to_cmb(nu), dtype=np.float64)
    coef = _trapz_weights(nu) * g
    lines = [c for c in sky.components if _is_line_component(c)]
    acc = None
    if len(lines) < len(sky.components):
        if lines:
            pysm3, _ = _require_pysm()
            cont = [c for c in sky.components if not _is_line_component(c)]
            sky = pysm3.Sky(nside=sky.nside, component_objects=cont)
        for nu_i, c_i in zip(nu, coef, strict=True):
            m = _emission_iqu_mono(sky, float(nu_i), u)
            acc = c_i * m if acc is None else acc + c_i * m
    for comp in lines:
        for nu_l in (comp.line_frequency[k].to_value(u.GHz) for k in comp.lines):
            if not nu[0] <= nu_l <= nu[-1]:
                continue
            # A single-frequency request at nu_l returns exactly that line, unit weight.
            m = np.asarray(comp.get_emission(nu_l * u.GHz).to_value(u.uK_RJ), dtype=np.float64)
            m = np.interp(nu_l, nu, w * nu**2) * m
            acc = m if acc is None else acc + m
    if acc is None:  # only lines, none inside the grid
        acc = np.zeros((3, 12 * int(sky.nside) ** 2))
    return acc / coef.sum()


def pysm_fg_iqu(
    freqs_ghz: tuple[float, ...],
    fg_model: str,
    nside: int,
    *,
    fg_seed: int = 0,
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> np.ndarray:
    """PySM foreground I/Q/U per band, without beam, shape ``(n_band, 3, npix)`` [μK_CMB].

    Parameters
    ----------
    freqs_ghz
        Band centre frequencies [GHz].
    fg_model
        Key of ``_FG_PRESETS``, e.g. ``"d10s5"``.
    nside
        HEALPix resolution.
    fg_seed
        Seed of the stochastic components; fixed-template components ignore it.
    bandpasses
        Optional per-band ``Bandpass`` to integrate over; ``None`` (or a ``None`` entry) →
        emission at the band centre. Models with CO lines need a finite bandpass in every band.
    """
    if fg_model not in _FG_PRESETS:
        raise ValueError(f"unknown fg_model {fg_model!r}; expected one of {sorted(_FG_PRESETS)}")
    if bandpasses is not None and len(bandpasses) != len(freqs_ghz):
        raise ValueError(
            f"bandpasses (len {len(bandpasses)}) must match freqs_ghz (len {len(freqs_ghz)})."
        )
    pysm3, u = _require_pysm()
    sky = pysm3.Sky(nside=int(nside), component_config=_seeded_component_config(fg_model, fg_seed))
    npix = 12 * int(nside) ** 2
    out = np.empty((len(freqs_ghz), 3, npix), dtype=np.float64)
    for i, nu in enumerate(freqs_ghz):
        bp = None if bandpasses is None else bandpasses[i]
        if bp is None or bp.is_monochromatic:
            out[i] = _emission_iqu_mono(sky, nu, u)
        else:
            out[i] = _emission_iqu_bandpass(sky, bp, u)
    return out


def _fg_eb_alm(
    freqs_ghz: tuple[float, ...],
    fg_model: str,
    lmax: int,
    nside: int,
    *,
    fg_seed: int = 0,
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> jax.Array:
    """PySM foregrounds analyzed per band, without beam → E/B alm ``(n_band, 2, n_alm)``.

    Arguments as in :func:`pysm_fg_iqu`. Uses ``healpy.map2alm``, so it is not differentiable.
    """
    import healpy as hp

    iqu = pysm_fg_iqu(freqs_ghz, fg_model, nside, fg_seed=fg_seed, bandpasses=bandpasses)
    eb = []
    for i in range(len(freqs_ghz)):
        _alm_t, alm_e, alm_b = hp.map2alm(iqu[i], lmax=lmax, pol=True)
        eb.append(jnp.stack([jnp.asarray(alm_e), jnp.asarray(alm_b)], axis=0))
    return jnp.stack(eb, axis=0)


def fg_model_is_static(fg_model: str) -> bool:
    """True if no PySM component of ``fg_model`` depends on the seed. Requires pysm3.

    One foreground sky then serves a whole simulation ensemble.
    """
    if fg_model not in _FG_PRESETS:
        raise ValueError(f"unknown fg_model {fg_model!r}; expected one of {sorted(_FG_PRESETS)}")
    _require_pysm()
    from pysm3.sky import PRESET_MODELS

    return not any(
        "Realization" in PRESET_MODELS[p].get("class", "") for p in _FG_PRESETS[fg_model]
    )


def static_fg_eb_alm(
    freqs_ghz: tuple[float, ...],
    fg_model: str,
    lmax: int,
    nside: int,
    *,
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> jax.Array:
    """The foreground E/B alm ``(n_band, 2, n_alm)`` of a seed-independent preset.

    Arguments as in :func:`pysm_fg_iqu`. Raises ``ValueError`` for a stochastic preset.
    """
    if not fg_model_is_static(fg_model):
        raise ValueError(
            f"fg_model {fg_model!r} has a stochastic (*Realization) component, so its "
            "foreground differs per sim and cannot be generated once."
        )
    return _fg_eb_alm(tuple(freqs_ghz), fg_model, lmax, nside, fg_seed=0, bandpasses=bandpasses)


def fg_eb_alm_components(
    freqs_ghz: tuple[float, ...],
    fg_model: str,
    lmax: int,
    nside: int,
    *,
    fg_seeds: Sequence[int],
    bandpasses: Sequence[Bandpass | None] | None = None,
) -> np.ndarray:
    """Foreground E/B alm per component, ``(n_seeds, n_comp, n_band, 2, n_alm)`` (numpy).

    Components are in ``_FG_PRESETS`` order (dust, then synchrotron, ...). Their sum equals
    ``_fg_eb_alm(..., fg_seed=s)`` to round-off, because each keeps the seeds it has inside the
    combined preset. Other arguments as in :func:`pysm_fg_iqu`.

    Each component is constructed once and redrawn per seed, which avoids re-reading its
    templates. The result stays in host memory because it grows as ``n_seeds · lmax²``.
    """
    import healpy as hp

    if fg_model not in _FG_PRESETS:
        raise ValueError(f"unknown fg_model {fg_model!r}; expected one of {sorted(_FG_PRESETS)}")
    if bandpasses is not None and len(bandpasses) != len(freqs_ghz):
        raise ValueError(
            f"bandpasses (len {len(bandpasses)}) must match freqs_ghz (len {len(freqs_ghz)})."
        )
    fg_seeds = [int(s) for s in fg_seeds]
    if not fg_seeds:
        raise ValueError("fg_seeds is empty.")
    pysm3, u = _require_pysm()
    presets = _FG_PRESETS[fg_model]
    config = _seeded_component_config(fg_model, fg_seeds[0])
    n_alm = alm_size(int(lmax))
    out = np.empty(
        (len(fg_seeds), len(presets), len(freqs_ghz), 2, n_alm), dtype=np.complex128
    )

    def analyze(sky) -> np.ndarray:
        eb = np.empty((len(freqs_ghz), 2, n_alm), dtype=np.complex128)
        for i, nu in enumerate(freqs_ghz):
            bp = None if bandpasses is None else bandpasses[i]
            if bp is None or bp.is_monochromatic:
                iqu = _emission_iqu_mono(sky, nu, u)
            else:
                iqu = _emission_iqu_bandpass(sky, bp, u)
            _alm_t, eb[i, 0], eb[i, 1] = hp.map2alm(iqu, lmax=lmax, pol=True)
        return eb

    for k, preset in enumerate(presets):
        cls = config[preset].get("class", "")
        sky = pysm3.Sky(nside=int(nside), component_config={preset: config[preset]})
        if "Realization" not in cls:
            out[:, k] = analyze(sky)[None]
            continue
        if cls not in _REALIZATION_FIELDS:
            raise NotImplementedError(f"no redraw recipe for PySM class {cls!r}")
        comp = sky.components[0]
        for j, seed in enumerate(fg_seeds):
            if j > 0:
                drawn = comp.draw_realization(
                    config[preset].get("synalm_lmax"), _component_seeds(seed, k)
                )
                for name, value in zip(_REALIZATION_FIELDS[cls], drawn, strict=True):
                    setattr(comp, name, value)
            out[j, k] = analyze(sky)
    return out


def _beam_fg_eb(
    fg_eb_alm: jax.Array,
    beam_fwhm_arcmin: tuple[float, ...],
    lmax: int,
    nside: int,
    beam_shape_p=None,
) -> jax.Array:
    """Beam per-band foreground E/B alm → ``(n_band, 2, npix)`` Q/U."""
    n_band = len(beam_fwhm_arcmin)
    ps = [1.0] * n_band if beam_shape_p is None else beam_shape_p
    return jnp.stack(
        [
            _beam_qu_from_eb(fg_eb_alm[i, 0], fg_eb_alm[i, 1], fw, lmax, nside, p)
            for i, (fw, p) in enumerate(zip(beam_fwhm_arcmin, ps, strict=True))
        ],
        axis=0,
    )


def fg_band_qu(
    freqs_ghz: tuple[float, ...],
    beam_fwhm_arcmin: tuple[float, ...],
    fg_model: str,
    lmax: int,
    nside: int,
    *,
    fg_seed: int = 0,
    bandpasses: Sequence[Bandpass | None] | None = None,
    beam_shape_p=None,
) -> jax.Array:
    """PySM foregrounds, analyzed and beamed per band → ``(n_band, 2, npix)`` Q/U [μK_CMB]."""
    fg_eb = _fg_eb_alm(freqs_ghz, fg_model, lmax, nside, fg_seed=fg_seed, bandpasses=bandpasses)
    return _beam_fg_eb(fg_eb, beam_fwhm_arcmin, lmax, nside, beam_shape_p=beam_shape_p)


def harmonic_sky(
    freqs_ghz: tuple[float, ...],
    *,
    spectra: CMBSpectra,
    r_in: float,
    nside: int,
    lmax: int,
    fg_model: str | None = "d1s1",
    cmb_seed: int = 0,
    fg_seed: int | None = None,
    cl_ee: jax.Array | None = None,
    bandpasses: Sequence[Bandpass | None] | None = None,
    split_lensing: bool = False,
) -> HarmonicSky:
    """Draw the CMB and analyze the foregrounds: the beam-independent part of a simulation.

    Skies with different ``cmb_seed`` are independent, as are the E, lensing B, tensor B (with
    ``split_lensing``) and foreground draws of one sky.

    Parameters
    ----------
    freqs_ghz, spectra, r_in, nside, lmax, fg_model, cmb_seed, fg_seed, bandpasses
        As in :func:`generate_band_sky`.
    cl_ee
        Optional EE spectrum on ``ℓ = 0..lmax`` [μK²], see :func:`cmb_e_alm`.
        ``None`` → B-only CMB.
    split_lensing
        Draw lensing and tensor B separately (:func:`cmb_b_alm_split`) and keep the lensing part,
        so that :func:`beam_harmonic_sky` can rescale it.
    """
    check_band_limit(lmax, nside)
    if fg_seed is None:
        fg_seed = cmb_seed

    if split_lensing:
        b_lens_alm, b_tens_alm = cmb_b_alm_split(spectra, r_in, lmax, seed=cmb_seed)
        b_alm = b_lens_alm + b_tens_alm
    else:
        b_lens_alm = None
        b_alm = cmb_b_alm(spectra, r_in, lmax, seed=cmb_seed)
    e_alm = None if cl_ee is None else cmb_e_alm(cl_ee, lmax, seed=cmb_seed)
    fg_eb = (
        None
        if fg_model is None
        else _fg_eb_alm(
            freqs_ghz, fg_model, lmax, nside, fg_seed=fg_seed, bandpasses=bandpasses
        )
    )

    return HarmonicSky(
        freqs_ghz=tuple(float(f) for f in freqs_ghz),
        nside=int(nside),
        lmax=int(lmax),
        r_in=float(r_in),
        cmb_b_alm=b_alm,
        fg_eb_alm=fg_eb,
        cmb_e_alm=e_alm,
        cmb_b_lens_alm=b_lens_alm,
    )


def beam_harmonic_sky(
    hsky: HarmonicSky,
    beam_fwhm_arcmin: tuple[float, ...],
    beam_shape_p=None,
    *,
    beam_fwhm_ref: tuple[float, ...] | None = None,
    lens_scale: jax.Array | None = None,
) -> BandSky:
    """Apply the band beams to a :class:`HarmonicSky` → :class:`BandSky`.

    Parameters
    ----------
    beam_fwhm_arcmin, beam_shape_p
        Per-band FWHM [arcmin] and shape exponent (``None`` → Gaussian). Differentiable.
    beam_fwhm_ref
        Concrete FWHMs for the static ``BandSky.beam_fwhm_arcmin`` field. Required when
        ``beam_fwhm_arcmin`` is traced.
    lens_scale
        Optional factor on the lensing B alm, on ``ℓ = 0..lmax``; may be traced. Pass
        ``sqrt(C_ℓ^{BB,res} / C_ℓ^{BB,lens})`` for delensed maps. Raises ``ValueError`` unless the
        sky was built with ``split_lensing=True``.
    """
    if len(beam_fwhm_arcmin) != hsky.n_band:
        raise ValueError(
            f"beam_fwhm_arcmin has {len(beam_fwhm_arcmin)} entries but the harmonic "
            f"sky has {hsky.n_band} bands."
        )
    b_alm = hsky.cmb_b_alm
    if lens_scale is not None:
        if hsky.cmb_b_lens_alm is None:
            raise ValueError(
                "lens_scale= needs a lensing/tensor-split realization; build the sky "
                "with harmonic_sky(split_lensing=True). Scaling the total B alm "
                "instead would rescale the tensor signal (r) along with the lensing."
            )
        # b = b_tensor + s * b_lensing, with b_tensor = b_total - b_lensing.
        scaled_lens = almxfl(
            jnp.asarray(hsky.cmb_b_lens_alm), jnp.asarray(lens_scale), hsky.lmax
        )
        b_alm = b_alm - hsky.cmb_b_lens_alm + scaled_lens
    cmb_qu = cmb_band_qu(
        b_alm,
        beam_fwhm_arcmin,
        hsky.lmax,
        hsky.nside,
        e_alm=hsky.cmb_e_alm,
        beam_shape_p=beam_shape_p,
    )
    if hsky.fg_eb_alm is None:
        fg_qu = jnp.zeros_like(cmb_qu)
    else:
        fg_qu = _beam_fg_eb(
            hsky.fg_eb_alm, beam_fwhm_arcmin, hsky.lmax, hsky.nside, beam_shape_p=beam_shape_p
        )
    ref = beam_fwhm_arcmin if beam_fwhm_ref is None else beam_fwhm_ref
    return BandSky(
        freqs_ghz=hsky.freqs_ghz,
        beam_fwhm_arcmin=tuple(float(f) for f in ref),
        nside=hsky.nside,
        lmax=hsky.lmax,
        r_in=hsky.r_in,
        cmb_qu=cmb_qu,
        fg_qu=fg_qu,
    )


def generate_band_sky(
    freqs_ghz: tuple[float, ...],
    beam_fwhm_arcmin: tuple[float, ...],
    *,
    spectra: CMBSpectra,
    r_in: float,
    nside: int,
    lmax: int,
    fg_model: str | None = "d1s1",
    cmb_seed: int = 0,
    fg_seed: int | None = None,
    cl_ee: jax.Array | None = None,
    bandpasses: Sequence[Bandpass | None] | None = None,
    beam_shape_p=None,
) -> BandSky:
    """Beamed CMB + foreground sky for all bands: :func:`harmonic_sky`, then the beams.

    For several beam sets on one sky, call :func:`harmonic_sky` once and
    :func:`beam_harmonic_sky` per set.

    Parameters
    ----------
    freqs_ghz, beam_fwhm_arcmin
        Per-band centre frequencies [GHz] and beam FWHM [arcmin], same length.
    spectra
        CMB BB template provider.
    r_in
        Tensor-to-scalar ratio of the CMB realization.
    nside, lmax
        HEALPix resolution and band limit.
    fg_model
        PySM preset key of ``_FG_PRESETS``, or ``None`` for a CMB-only sky.
    cmb_seed
        Seed of the CMB B realization.
    fg_seed
        Seed of the stochastic foreground components. Defaults to ``cmb_seed``; the
        foregrounds are independent of the CMB either way.
    cl_ee
        Optional EE spectrum, to draw CMB E modes as well (:func:`harmonic_sky`).
    bandpasses
        Optional per-band ``Bandpass`` (:func:`pysm_fg_iqu`).
    beam_shape_p
        Optional per-band beam shape exponent (``None`` → Gaussian).
    """
    if len(freqs_ghz) != len(beam_fwhm_arcmin):
        raise ValueError("freqs_ghz and beam_fwhm_arcmin must have the same length.")
    hsky = harmonic_sky(
        freqs_ghz,
        spectra=spectra,
        r_in=r_in,
        nside=nside,
        lmax=lmax,
        fg_model=fg_model,
        cmb_seed=cmb_seed,
        fg_seed=fg_seed,
        cl_ee=cl_ee,
        bandpasses=bandpasses,
    )
    return beam_harmonic_sky(hsky, beam_fwhm_arcmin, beam_shape_p)


# ---------------------------------------------------------------------------
# sky + noise
# ---------------------------------------------------------------------------


def assemble_band_maps(
    band_sky: BandSky,
    w_inv: jax.Array,
    hit_map: jax.Array,
    *,
    noise_key: jax.Array,
    knee_ell: jax.Array | None = None,
    alpha_knee: jax.Array = 1.0,
) -> jax.Array:
    """Per-band total Q/U maps = beamed sky + anisotropic noise [μK_CMB].

    Differentiable in ``w_inv``, ``knee_ell`` and ``alpha_knee`` at fixed ``hit_map`` and
    ``noise_key``. Q and U get independent noise of power ``w_inv`` each, which gives
    ``N_ℓ^{BB} = w_inv``.

    Parameters
    ----------
    band_sky
        Beamed sky from :func:`beam_harmonic_sky` or :func:`generate_band_sky`.
    w_inv
        Per-band polarization white-noise power [μK²·sr], shape ``(n_band,)``, e.g. from
        :func:`augr.instrument.white_noise_power`.
    hit_map
        Relative exposure per pixel, shared by all bands, shape ``(npix,)``.
    noise_key
        JAX PRNG key.
    knee_ell, alpha_knee
        Per-band 1/f knee multipole and slope; scalars broadcast. ``knee_ell=None`` gives white
        noise drawn in pixel space; otherwise
        :func:`augr.noise_sims.correlated_noise_maps` is used.

    Returns
    -------
    Total maps, shape ``(n_band, 2, npix)`` (axis 1 = Q, U).
    """
    key_q, key_u = jax.random.split(noise_key)
    if knee_ell is None:
        noise_q = noise_maps(hit_map, w_inv, key_q)  # (n_band, npix)
        noise_u = noise_maps(hit_map, w_inv, key_u)
    else:
        noise_q = correlated_noise_maps(
            hit_map, w_inv, knee_ell, alpha_knee, key_q,
            lmax=band_sky.lmax, nside=band_sky.nside,
        )
        noise_u = correlated_noise_maps(
            hit_map, w_inv, knee_ell, alpha_knee, key_u,
            lmax=band_sky.lmax, nside=band_sky.nside,
        )
    noise_qu = jnp.stack([noise_q, noise_u], axis=1)  # (n_band, 2, npix)
    return band_sky.cmb_qu + band_sky.fg_qu + noise_qu
