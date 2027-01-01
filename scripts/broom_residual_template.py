"""Run NILC + GNILC in BROOM and write binned noise and residual-template BB spectra.

Per simulation: get_input_data, component_separation (NILC on B, GNILC on Q/U),
estimate_residuals (GNILC foreground maps through the NILC weights), then masked anafast
spectra. The spectra are averaged over simulations and the template is noise-debiased
with Carones 2025 (arXiv:2510.20785) Eq. 3.7:

    C_ell^{f,res} = <C_ell^{f_tilde,res}> - <C_ell^{n_tilde}>

BROOM itself is described in Carones et al. 2026 (arXiv:2604.14088).

Outputs in data/broom_outputs/; ``tag`` encodes experiment, foregrounds, method, mask,
noise options and nsims. The .npy files are (n_bins, 2) arrays of (ell_center, C_ell^BB)
in uK_CMB^2; the .npz files hold ``ells`` and ``cl_persim`` (nsims, n_bins).

    {tag}_nl_bb.npy, {tag}_nl_bb_persim.npz      post-NILC noise
    {tag}_tres_bb.npy, {tag}_tres_bb_persim.npz  debiased residual template
    {tag}_fgds_bb.npy                            true foreground residual (diagnostic)

Simulations and BROOM products are cached in scripts/_broom_scratch/. Needs the ``broom``
extra and PySM. scripts/validate_carones.py reads the outputs.

Usage:
    pixi run python scripts/broom_residual_template.py --nsims 50 --workers 4
    pixi run python scripts/broom_residual_template.py --fg-model d10s5 --mask GAL40
    pixi run python scripts/broom_residual_template.py --hits-prefix data/hit_maps/litebird_ptep_l2
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import broom
import healpy as hp
import numpy as np
import yaml
from broom import (
    Configs,
    _compute_spectra,
    component_separation,
    estimate_residuals,
    get_input_data,
)
from broom.routines import _format_nsim

from augr.config import pico_like
from augr.hit_maps import mean_pixel_rescale_factor
from augr.instrument import white_noise_power
from augr.parallel import process_pool

_ARCMIN_PER_RAD = 10800.0 / math.pi

# ---------------------------------------------------------------------------
# Fixed configuration. main() overwrites FOREGROUND_MODELS, FG_TAG and EXPERIMENT.
# ---------------------------------------------------------------------------

NSIDE = 64
LMAX = 180
FWHM_OUT = 30.0
FOREGROUND_MODELS = ("d1", "s1")
EXPERIMENT = "LiteBIRD_PTEP"
MASK_TYPE_DEFAULT = "GAL60"

# Foreground combinations of Carones 2025 Sec. 3.1: d1s1, and the more complex d10s5 (GNILC
# single modified blackbody with spatially varying beta and T; S-PASS-rescaled synchrotron).
_FG_MODEL_MAP: dict[str, tuple[str, str]] = {
    "d1s1": ("d1", "s1"),
    "d10s5": ("d10", "s5"),
}

NEEDLET_CONFIG = [
    {"needlet_windows": "mexican"},
    {"width": 1.3},
    {"merging_needlets": [0, 14, 17, 19, 40]},
]
NEEDLET_WIDTH = NEEDLET_CONFIG[1]["width"]
NEEDLET_BANDS = NEEDLET_CONFIG[2]["merging_needlets"]

ILC_BIAS_NILC = 0.001
ILC_BIAS_GNILC = 0.01

FG_TAG = "".join(FOREGROUND_MODELS)

BROOM_ROOT = Path(broom.__file__).parent

HERE = Path(__file__).resolve().parent
SCRATCH = HERE / "_broom_scratch"
OUTPUTS_DIR = HERE.parent / "data" / "broom_outputs"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def _needlet_merge_tag() -> str:
    """BROOM's needlet-band tag, e.g. 'j0j13_j14j16_j17j18_j19j39'."""
    bands = NEEDLET_BANDS
    return "_".join(
        f"j{lo}j{hi - 1}" for lo, hi in itertools.pairwise(bands)
    )


def _nilc_path() -> str:
    merge = _needlet_merge_tag()
    return (f"ilc_needlet_bias{ILC_BIAS_NILC}/mexican_B{NEEDLET_WIDTH}_{merge}"
            f"/cmb_reconstruction")


def _gnilc_root_dir() -> Path:
    """The single gilc_* output directory; exists only after GNILC has run.

    BROOM appends hyperparameter tags (e.g. '_m+1_nls1-2-3') to the directory name.
    """
    base = SCRATCH / "outputs" / EXPERIMENT / FG_TAG
    candidates = sorted(p for p in base.iterdir() if p.is_dir()
                        and p.name.startswith("gilc_"))
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one gilc_* directory under {base}, "
            f"found {[p.name for p in candidates]}")
    return candidates[0]


def _gnilc_path() -> str:
    merge = _needlet_merge_tag()
    return f"{_gnilc_root_dir().name}/mexican_B{NEEDLET_WIDTH}_{merge}"


def _fgres_template_subpath() -> str:
    """Residual template from the GNILC total output (foreground + noise)."""
    merge = _needlet_merge_tag()
    return (f"fgres_templates/{_gnilc_root_dir().name}_"
            f"mexican_B{NEEDLET_WIDTH}_{merge}")


def _fgres_template_noise_subpath() -> str:
    """Noise-only residual template, the term subtracted in Eq. 3.7."""
    merge = _needlet_merge_tag()
    return (f"fgres_templates_noise/{_gnilc_root_dir().name}_"
            f"mexican_B{NEEDLET_WIDTH}_{merge}")


def _output_tag(mask_type: str, nsims: int, hits_prefix: str | None = None,
                knee_config: str | None = None,
                cov_noise_debias_factor: float = 0.0) -> str:
    """Filename tag encoding experiment, foregrounds, method, mask, noise options and nsims.

    `_l2` marks hit maps, `_1f` a knee config and `_debX` a non-zero covariance-noise debias.
    """
    parts = [EXPERIMENT.lower(), FG_TAG, "nilc", mask_type.lower()]
    if hits_prefix is not None:
        parts.append("l2")
    if knee_config is not None:
        parts.append("1f")
    if cov_noise_debias_factor > 0.0:
        parts.append(f"deb{cov_noise_debias_factor:g}")
    parts.append(f"{nsims:03d}sims")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Instrument override assembly (hit maps + 1/f noise)
# ---------------------------------------------------------------------------

def _experiment_channel_tags(experiment: str) -> list[str]:
    """Channel tags of a BROOM experiment, in channel order.

    Read from a throwaway Configs so that they match BROOM's own tags, including the
    `aGHz`/`bGHz` suffixes for repeated frequencies.
    """
    cfg = Configs(config={
        "experiment": experiment,
        "experiments_file": str(BROOM_ROOT / "utils" / "experiments.yaml"),
        "nside": NSIDE, "nside_in": NSIDE,
        "lmax": LMAX, "lmax_in": LMAX,
        "foreground_models": ["d1"], "data_type": "alms",
        "units": "uK_CMB", "coordinates": "G", "nsims": 1,
        "generate_input_data": False, "generate_input_cmb": False,
        "generate_input_foregrounds": False, "generate_input_noise": False,
        "bandpass_integrate": False,
    })
    return list(cfg.instrument.channels_tags)


def _load_knee_config(path: Path, channel_tags: list[str]) -> tuple[list[float], list[float]]:
    """Per-channel (ell_knee, alpha_knee) lists from JSON, in channel order.

    JSON schema: {channel_tag: {"ell_knee": float, "alpha_knee": float}}. Raises ValueError
    unless every channel is present. BROOM applies N_ell *= 1 + (ell / ell_knee)^alpha_knee,
    so alpha_knee < 0 rises at low ell.
    """
    raw = json.loads(Path(path).read_text())
    missing = [t for t in channel_tags if t not in raw]
    if missing:
        shown = ", ".join(missing[:3])
        extra = " ..." if len(missing) > 3 else ""
        raise ValueError(
            f"knee-config {path} missing entries for channels: "
            f"[{shown}{extra}]. Provide ell_knee/alpha_knee for every "
            "channel, or drop --knee-config entirely for white noise."
        )
    ell_knee = [float(raw[t]["ell_knee"]) for t in channel_tags]
    alpha_knee = [float(raw[t]["alpha_knee"]) for t in channel_tags]
    return ell_knee, alpha_knee


def _build_instrument_override(
    experiment: str,
    hits_prefix: str | None = None,
    knee_config_path: str | None = None,
) -> tuple[dict, list[str]] | tuple[None, list[str]]:
    """(instrument_dict, channel_tags) for `config["instrument"]` with hit maps and/or 1/f.

    The dict is None when neither option is set, and the experiment YAML is used as is.
    BROOM ignores these keys at the top level of the config when `experiment` is set.

    `depth_I` and `depth_P` are divided by `augr.hit_maps.mean_pixel_rescale_factor(hits)`
    because BROOM normalizes hit maps to max = 1: the YAML depth then describes the mean
    surveyed pixel, with the ecliptic poles deeper and the equator shallower.
    """
    yaml_path = BROOM_ROOT / "utils" / "experiments.yaml"
    with open(yaml_path) as f:
        yaml_data = yaml.safe_load(f)
    if experiment not in yaml_data:
        raise ValueError(f"experiment {experiment!r} not in {yaml_path}")
    inst = dict(yaml_data[experiment])

    tags = _experiment_channel_tags(experiment)

    if hits_prefix is None and knee_config_path is None:
        return None, tags

    if hits_prefix is not None:
        # One rescale factor for all channels: valid because make_hit_maps.py writes the same
        # map for every channel. Per-channel maps would need a factor per channel.
        first_fits = Path(f"{hits_prefix}_{tags[0]}.fits")
        if not first_fits.exists():
            raise FileNotFoundError(
                f"hit map not found: {first_fits}. "
                "Generate first via scripts/make_hit_maps.py."
            )
        hits = hp.read_map(str(first_fits))
        k = mean_pixel_rescale_factor(hits)
        print(f"  hit-map rescale factor k = {k:.4f} "
              f"(depth_I/P divided by k for sky-average normalization)")
        inst["depth_I"] = [float(d) / k for d in inst["depth_I"]]
        inst["depth_P"] = [float(d) / k for d in inst["depth_P"]]
        inst["path_hits_maps"] = hits_prefix

    if knee_config_path is not None:
        ell_knee, alpha_knee = _load_knee_config(Path(knee_config_path), tags)
        inst["ell_knee"] = ell_knee
        inst["alpha_knee"] = alpha_knee

    return inst, tags


def _experiment_name_for_aperture(aperture_m: float) -> str:
    """Cache and output name for an aperture [m], in cm: 1.4 -> 'pico_ap0140'."""
    return f"pico_ap{round(aperture_m * 100):04d}"


def _build_pico_like_instrument(
    aperture_m: float,
    hits_prefix: str | None = None,
) -> tuple[dict, list[str]]:
    """BROOM instrument dict and channel tags from `pico_like(aperture_m)`.

    21 PICO bands with the beams scaled by 1.4 / aperture_m. Depths are

        depth_P [uK arcmin] = sqrt(w_inv [uK^2 sr]) * 10800/pi,  depth_I = depth_P / sqrt(2)

    where `white_noise_power` already includes the polarization sqrt(2). `hits_prefix` is
    handled as in `_build_instrument_override`; write its maps with
    `scripts/make_hit_maps.py --pico-like`.
    """
    inst = pico_like(aperture_m=aperture_m)
    n_chan = len(inst.channels)
    depth_P = []
    depth_I = []
    for ch in inst.channels:
        w_inv = float(white_noise_power(
            ch, inst.mission_duration_years, inst.f_sky))
        d_p = math.sqrt(w_inv) * _ARCMIN_PER_RAD
        depth_P.append(d_p)
        depth_I.append(d_p / math.sqrt(2.0))
    instrument_dict = {
        "frequency": [float(ch.nu_ghz) for ch in inst.channels],
        "depth_I": depth_I,
        "depth_P": depth_P,
        "fwhm": [float(ch.beam_fwhm_arcmin) for ch in inst.channels],
        "bandwidth": [0.25] * n_chan,
        "beams": "gaussian",
        "path_beams": "",
    }
    # BROOM's tag for unique frequencies.
    tags = [f"{nu}GHz" for nu in instrument_dict["frequency"]]

    if hits_prefix is not None:
        # One rescale factor for all channels; see _build_instrument_override.
        first_fits = Path(f"{hits_prefix}_{tags[0]}.fits")
        if not first_fits.exists():
            raise FileNotFoundError(
                f"hit map not found: {first_fits}. Generate first via "
                "`python scripts/make_hit_maps.py --pico-like "
                f"--prefix {hits_prefix}`."
            )
        hits = hp.read_map(str(first_fits))
        k = mean_pixel_rescale_factor(hits)
        print(f"  hit-map rescale factor k = {k:.4f} "
              "(depth_I/P divided by k for sky-average normalization)")
        instrument_dict["depth_I"] = [d / k for d in depth_I]
        instrument_dict["depth_P"] = [d / k for d in depth_P]
        instrument_dict["path_hits_maps"] = hits_prefix

    return instrument_dict, tags


# ---------------------------------------------------------------------------
# BROOM config assembly
# ---------------------------------------------------------------------------

def _input_cache_tag(has_hits: bool, has_knee: bool) -> str:
    """Suffix of the cached noise and total alms: "alms", or "l2" / "1f" / "l2_1f".

    The covariance-noise debias is left out because it changes the weights, not the sims.
    """
    parts = []
    if has_hits:
        parts.append("l2")
    if has_knee:
        parts.append("1f")
    return "_".join(parts) if parts else "alms"


def _base_config(nsims: int, mask_type: str,
                 instrument_override: dict | None = None,
                 input_cache_tag: str = "alms",
                 cov_noise_debias_factor: float = 0.0) -> dict:
    """BROOM config dict; main() and _run_one_sim attach the residual and spectra blocks."""
    sims = SCRATCH / "inputs" / EXPERIMENT
    cfg = {
        # General
        "lmin": 2,
        "lmin_in": 2,
        "nside": NSIDE,
        "nside_in": NSIDE,
        "lmax": LMAX,
        "lmax_in": LMAX,
        "data_type": "alms",
        "verbose": True,
        "nsim_start": 0,
        "nsims": nsims,
        "foreground_models": list(FOREGROUND_MODELS),
        "experiments_file": str(BROOM_ROOT / "utils/experiments.yaml"),
        "experiment": EXPERIMENT,
        "units": "uK_CMB",
        "coordinates": "G",

        # Input sims
        "generate_input_foregrounds": True,
        "return_fgd_components": False,
        "bandpass_integrate": False,
        "generate_input_noise": True,
        "seed_noise": None,
        "data_splits": False,
        "only_splits": False,
        "generate_input_cmb": True,
        "seed_cmb": None,
        "cls_cmb_path": str(BROOM_ROOT / "utils/Cls_Planck2018_lensed_r0.fits"),
        "cls_cmb_new_ordered": True,
        "generate_input_data": True,
        "save_inputs": True,
        "pixel_window_in": False,
        "data_path": str(sims / "total" / FG_TAG
                         / f"total_{input_cache_tag}_ns{NSIDE}_lmax{LMAX}"),
        "fgds_path": str(
            sims / "foregrounds" / FG_TAG
            / f"foregrounds_alms_ns{NSIDE}_lmax{LMAX}"
        ),
        "cmb_path": str(sims / "cmb" / f"cmb_alms_ns{NSIDE}_lmax{LMAX}"),
        "noise_path": str(sims / "noise"
                          / f"noise_{input_cache_tag}_ns{NSIDE}_lmax{LMAX}"),

        # Common compsep
        "fwhm_out": FWHM_OUT,
        "bring_to_common_resolution": True,
        "pixel_window_out": False,
        "mask_observations": None,
        "mask_covariance": None,
        "leakage_correction": None,
        "save_compsep_products": True,
        "return_compsep_products": False,
        "path_outputs": str(SCRATCH / "outputs" / EXPERIMENT / FG_TAG) + "/",
        "field_in": "TEB",
        "field_out": "B",

        # Spectra
        "delta_ell": 5,
        "ell_min_bpws": None,
        "spectra_comp": "anafast",
        "return_Dell": False,
        "field_cls_out": ["BB"],
        "return_spectra": False,
        "save_spectra": True,
        "save_mask": False,

        # compsep_residuals and compute_spectra need the GNILC path, known only after it has run.
        "compsep": _compsep_blocks(cov_noise_debias_factor),
        "compsep_residuals": [],
        "compute_spectra": [],
    }
    if instrument_override is not None:
        cfg["instrument"] = instrument_override
    return cfg


def _compsep_blocks(debias_factor: float = 0.0) -> list[dict]:
    """Compsep blocks: NILC on scalar B, and GNILC on Q/U for the foreground maps.

    GNILC hyperparameters follow Carones 2025 Sec. 3.2: m(n_hat) + 1 modes and full CMB
    deprojection, except in the lowest needlet band. `debias_factor` is applied to every
    needlet band as `cov_noise_debias`, for both methods.
    """
    n_bands = len(NEEDLET_BANDS) - 1
    assert n_bands == 4, (
        f"NEEDLET_BANDS implies {n_bands} bands, but `depro_cmb` and "
        f"`m_bias` below are hardcoded for 4; update both or make them "
        f"derive from NEEDLET_BANDS."
    )
    debias_list = [debias_factor] * n_bands
    return [
        {
            "method": "ilc",
            "domain": "needlet",
            "needlet_config": NEEDLET_CONFIG,
            "ilc_bias": ILC_BIAS_NILC,
            "reduce_ilc_bias": False,
            "b_squared": False,
            "adapt_nside": True,
            "save_needlets": True,
            "save_weights": True,
            "cov_noise_debias": debias_list,
            "load_noise_covariance": False,
            "component_out": "cmb",
            "minimize_variance": False,
        },
        {
            "method": "gilc",
            "domain": "needlet",
            "needlet_config": NEEDLET_CONFIG,
            "ilc_bias": ILC_BIAS_GNILC,
            "reduce_ilc_bias": False,
            "b_squared": False,
            "adapt_nside": True,
            "save_needlets": True,
            "nuisance": ["noise", "cmb"],
            "load_nuisance_covariance": False,
            "depro_cmb": [None, 0.0, 0.0, 0.0],
            "m_bias": [0, 1, 1, 1],
            "cov_noise_debias": debias_list,
            "load_noise_covariance": False,
        },
    ]


def _compsep_residuals_block() -> list[dict]:
    return [
        {
            "gilc_path": _gnilc_path(),
            "gilc_components": ["output_total", "noise_residuals"],
            "compsep_path": _nilc_path(),
            "field_in": "B",
            "adapt_nside": True,
        },
    ]


def _spectra_block(mask_type: str) -> list[dict]:
    return [
        {
            "path_method": _nilc_path(),
            "components_for_cls": [
                "output_total",
                "noise_residuals",
                "fgds_residuals",
                "output_cmb",
                _fgres_template_subpath(),
                _fgres_template_noise_subpath(),
            ],
            "mask_type": mask_type,
            "mask_path": "",
            "field_out": "B",
            "apodize_mask": None,
            "apodize_scale": 0.0,
            "smooth_tracer": 3.0,
            "fsky": 0.6 if mask_type == "GAL60" else 0.4,
            "nmt_purify_B": False,
            "nmt_purify_E": False,
        },
    ]


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def _run_one_sim(args: tuple) -> None:
    """Pool worker: one sim through get_input_data, component_separation, estimate_residuals.

    Builds its own Configs, because estimate_residuals writes `nsim_weights` into
    `config.compsep_residuals[0]`. The module globals used for paths are passed in `args`:
    a spawned worker re-imports the module and does not see the values main() set.
    """
    nsim_idx, config_dict, experiment, fg_tag, fg_models = args
    global EXPERIMENT, FG_TAG, FOREGROUND_MODELS
    EXPERIMENT = experiment
    FG_TAG = fg_tag
    FOREGROUND_MODELS = fg_models

    cfg = Configs(config=config_dict)
    tag = _format_nsim(nsim_idx)
    print(f"\n=== sim {tag} ===")
    print(f"[{tag}] get_input_data")
    data = get_input_data(cfg, nsim=tag)
    print(f"[{tag}] component_separation (NILC + GNILC)")
    component_separation(cfg, data, nsim=tag)
    cfg.compsep_residuals = _compsep_residuals_block()
    print(f"[{tag}] estimate_residuals")
    estimate_residuals(cfg, nsim=tag)


def run_all_sims(config_dict: dict, n_workers: int = 1) -> Configs:
    """Run every sim of `config_dict`, serially or in `n_workers` processes.

    Returns a Configs for the spectra step. :func:`augr.parallel.process_pool` pins BLAS to
    one thread per worker.
    """
    nsims = config_dict["nsims"]
    nsim_start = config_dict.get("nsim_start", 0)

    if n_workers <= 1 or nsims <= 1:
        cfg = Configs(config=config_dict)
        for nsim in range(nsim_start, nsim_start + nsims):
            tag = _format_nsim(nsim)
            print(f"\n=== sim {tag} ===")
            print(f"[{tag}] get_input_data")
            data = get_input_data(cfg, nsim=tag)
            print(f"[{tag}] component_separation (NILC + GNILC)")
            component_separation(cfg, data, nsim=tag)
            # Rebuilt every iteration: estimate_residuals writes nsim_weights into it, which
            # would otherwise carry over to the next sim.
            cfg.compsep_residuals = _compsep_residuals_block()
            print(f"[{tag}] estimate_residuals")
            estimate_residuals(cfg, nsim=tag)
        return cfg

    n_workers = min(n_workers, nsims)
    print(f"Parallelizing {nsims} sims across {n_workers} workers "
          "(BLAS pinned to 1 thread/worker)")
    args_list = [
        (i, config_dict, EXPERIMENT, FG_TAG, FOREGROUND_MODELS)
        for i in range(nsim_start, nsim_start + nsims)
    ]

    with process_pool(n_workers) as pool:
        pool.map(_run_one_sim, args_list)

    return Configs(config=config_dict)


def compute_all_spectra(config: Configs) -> None:
    """Masked spectra of every component and sim."""
    print("\n=== compute_spectra across MC ===")
    _compute_spectra(config)


# ---------------------------------------------------------------------------
# Spectrum loading
# ---------------------------------------------------------------------------

def _spectrum_file(component_subpath: str, component_label: str,
                   nsim: int, mask_type: str) -> Path:
    """Path of one BB spectrum written by BROOM."""
    tag = _format_nsim(nsim)
    base = (SCRATCH / "outputs" / EXPERIMENT / FG_TAG / _nilc_path()
            / "spectra" / mask_type / component_subpath)
    return (base / f"Cls_BB_{component_label}_{FWHM_OUT}acm_ns{NSIDE}"
                   f"_lmax{LMAX}_{tag}.fits")


def load_mc_spectra(component_subpath: str, component_label: str,
                    nsims: int, mask_type: str) -> np.ndarray:
    """Per-realization BB spectra, shape (nsims, n_bins)."""
    arrs = []
    for nsim in range(nsims):
        path = _spectrum_file(component_subpath, component_label, nsim,
                              mask_type)
        arrs.append(np.asarray(hp.read_cl(str(path))))
    return np.stack(arrs)


def _bandpower_ell_centres(n_bins: int, bin_width: int = 5,
                           lmin: int = 2) -> np.ndarray:
    """Centres of BROOM's uniform bins of `bin_width` multipoles starting at `lmin`."""
    ell_lo = np.arange(n_bins) * bin_width + lmin
    return ell_lo + (bin_width - 1) / 2.0


# ---------------------------------------------------------------------------
# Output artifacts
# ---------------------------------------------------------------------------

def _save_product(out_path: Path, ell_centres: np.ndarray,
                  cl_bb: np.ndarray) -> None:
    """Write a (n_bins, 2) array of (ell_center, C_ell^BB) as .npy."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stacked = np.column_stack([ell_centres, cl_bb])
    np.save(out_path, stacked)
    print(f"  wrote {out_path}  shape={stacked.shape}")


def _save_persim(out_path: Path, ell_centres: np.ndarray,
                 cl_persim: np.ndarray) -> None:
    """Write per-sim BB spectra (nsims, n_bins) as .npz with `ells` and `cl_persim`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, ells=ell_centres, cl_persim=cl_persim)
    print(f"  wrote {out_path}  shape=ells{ell_centres.shape} "
          f"cl_persim{cl_persim.shape}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--nsims", type=int, default=20,
                   help="Number of simulations (Carones 2025 uses 100; "
                        "default: 20)")
    p.add_argument("--mask", type=str, default=MASK_TYPE_DEFAULT,
                   choices=["GAL40", "GAL60", "GAL70", "GAL80"],
                   help="Planck galactic mask to use for spectra "
                        "(default: GAL60)")
    p.add_argument("--skip-compsep", action="store_true",
                   help="Skip sim generation + NILC/GNILC runs; reuse "
                        "existing products on disk (spectra will still "
                        "be recomputed).")
    p.add_argument("--hits-prefix", type=str, default=None,
                   help="If set, BROOM consumes per-channel hit map "
                        "FITS at <prefix>_<channel_tag>.fits and "
                        "per-channel depth_I/depth_P are rescaled for "
                        "sky-average-matched normalization. Generate "
                        "the hit maps first via scripts/make_hit_maps.py.")
    p.add_argument("--knee-config", type=str, default=None,
                   help="Path to a JSON file mapping channel_tag -> "
                        "{ell_knee, alpha_knee} for per-channel 1/f "
                        "noise. Must cover every channel. Example "
                        "value: ell_knee=30, alpha_knee=-2 gives the "
                        "standard knee shape rising at low ell.")
    p.add_argument("--cov-noise-debias", type=float, default=0.0,
                   help="Factor in [0, 1] for NILC+GNILC noise-covariance "
                        "debias; broadcast to all needlet bands. 0.0 "
                        "(default) = no debias. Non-zero is useful for "
                        "checking whether debias helps under anisotropic / "
                        "1/f noise where the noise covariance is no longer "
                        "a simple diagonal.")
    p.add_argument("--fg-model", type=str, default="d1s1",
                   choices=sorted(_FG_MODEL_MAP),
                   help="PySM foreground model combination. d1s1 is the "
                        "Carones-baseline simple case; d10s5 is the more "
                        "complex case (3D MKD dust + S-PASS-rescaled sync) "
                        "for foreground-complexity sanity checks. Default: "
                        "d1s1 (matches existing tags).")
    p.add_argument("--aperture-m", type=float, default=None,
                   help="If set, swap the LiteBIRD_PTEP experiment for a "
                        "pico_like()-derived instrument with this primary "
                        "aperture [m] (21 PICO bands, FWHM scaled by 1.4/D, "
                        "NET and n_det held fixed). BROOM consumes the "
                        "instrument via the config['instrument'] dict-override "
                        "path. Output / sim-cache paths and the output "
                        "filename tag use 'pico_apXXXX' (cm-precision) for "
                        "path discrimination. Compatible with --hits-prefix; "
                        "incompatible with --knee-config for now.")
    p.add_argument("--workers", type=int, default=1,
                   help="Number of parallel workers for the per-sim Phase 1 "
                        "loop (get_input_data + compsep + estimate_residuals). "
                        "Each worker has its own BROOM Configs (no shared "
                        "compsep_residuals state) and BLAS threads are "
                        "pinned to 1 per worker to avoid oversubscribing the "
                        "host CPU. Default: 1 (serial). Use 4-8 for nsims "
                        ">= 10 on a 16-core host.")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)

    # The path helpers read these module globals.
    global FOREGROUND_MODELS, FG_TAG, EXPERIMENT
    FOREGROUND_MODELS = _FG_MODEL_MAP[args.fg_model]
    FG_TAG = args.fg_model
    print(f"Foreground model: {args.fg_model} -> {FOREGROUND_MODELS}")

    if args.aperture_m is not None:
        if args.knee_config is not None:
            raise SystemExit(
                "--aperture-m is incompatible with --knee-config (the "
                "knee path consults BROOM's experiment YAML for tags, "
                "which is bypassed in aperture mode). Drop --knee-config "
                "or use the LiteBIRD_PTEP path."
            )
        EXPERIMENT = _experiment_name_for_aperture(args.aperture_m)
        instrument_override, _ = _build_pico_like_instrument(
            args.aperture_m, hits_prefix=args.hits_prefix)
        print(f"Aperture: {args.aperture_m:.2f} m -> experiment "
              f"{EXPERIMENT!r}, {len(instrument_override['frequency'])} "
              f"channels (pico_like, beams scaled by 1.4/D)")
    else:
        instrument_override, _ = _build_instrument_override(
            EXPERIMENT,
            hits_prefix=args.hits_prefix,
            knee_config_path=args.knee_config,
        )
    if args.hits_prefix:
        print(f"Anisotropic noise: hit maps at {args.hits_prefix}_<tag>.fits")
    if args.knee_config:
        print(f"1/f noise: per-channel knee config from {args.knee_config}")

    cache_tag = _input_cache_tag(
        has_hits=args.hits_prefix is not None,
        has_knee=args.knee_config is not None,
    )
    config_dict = _base_config(
        nsims=args.nsims, mask_type=args.mask,
        instrument_override=instrument_override,
        input_cache_tag=cache_tag,
        cov_noise_debias_factor=args.cov_noise_debias,
    )

    if not args.skip_compsep:
        print(f"Phase 1: NILC + GNILC + estimate_residuals, nsims={args.nsims}")
        config = run_all_sims(config_dict, n_workers=args.workers)
    else:
        config = Configs(config=config_dict)

    print("\nResolving GNILC path and attaching spectra block ...")
    config.compute_spectra = _spectra_block(args.mask)

    print("\nPhase 2: compute spectra across MC")
    compute_all_spectra(config)

    print("\nPhase 3: MC-average + Eq. 3.7 debiasing")
    tres_raw = load_mc_spectra(
        _fgres_template_subpath(), "fgres_templates", args.nsims, args.mask)
    tres_noise = load_mc_spectra(
        _fgres_template_noise_subpath(), "fgres_templates_noise",
        args.nsims, args.mask)
    nl_post = load_mc_spectra(
        "noise_residuals", "noise_residuals", args.nsims, args.mask)
    fgds_res = load_mc_spectra(
        "fgds_residuals", "fgds_residuals", args.nsims, args.mask)

    tres_mean = tres_raw.mean(0) - tres_noise.mean(0)
    nl_mean = nl_post.mean(0)
    fgds_mean = fgds_res.mean(0)

    # Subtract the MC-mean noise from each sim: subtracting sim i's own noise spectrum would
    # change the statistics of the per-sim template.
    tres_persim = tres_raw - tres_noise.mean(0)[None, :]
    nl_persim = nl_post

    n_bins = tres_mean.shape[-1]
    ell_centres = _bandpower_ell_centres(n_bins)

    print("\nPhase 4: write output artifacts")
    tag = _output_tag(args.mask, args.nsims,
                      hits_prefix=args.hits_prefix,
                      knee_config=args.knee_config,
                      cov_noise_debias_factor=args.cov_noise_debias)
    _save_product(OUTPUTS_DIR / f"{tag}_nl_bb.npy", ell_centres, nl_mean)
    _save_product(OUTPUTS_DIR / f"{tag}_tres_bb.npy", ell_centres, tres_mean)
    _save_product(OUTPUTS_DIR / f"{tag}_fgds_bb.npy", ell_centres, fgds_mean)
    _save_persim(OUTPUTS_DIR / f"{tag}_nl_bb_persim.npz",
                 ell_centres, nl_persim)
    _save_persim(OUTPUTS_DIR / f"{tag}_tres_bb_persim.npz",
                 ell_centres, tres_persim)

    print("\nDone.")


if __name__ == "__main__":
    main()
