"""multipatch.py — Multi-patch Fisher forecasting with parameter sharing.

Runs a single-patch Fisher forecast on each sky region, with its own
foreground amplitudes and noise depth, and combines them. All patches
constrain the global parameters (r, spectral indices); each patch alone
constrains its foreground amplitudes:

    [ F_gg   F_g1   F_g2  ... ]     F_gg = Σ_p F_p[global,global]
    [ F_1g   F_11    0    ... ]     F_gk = F_k[global, per_patch_k]
    [ F_2g    0     F_22  ... ]     F_kk = F_k[per_patch_k, per_patch_k]
"""

from __future__ import annotations

import math
from itertools import combinations

import jax.numpy as jnp

from augr.fisher import FisherForecast
from augr.instrument import Channel, Instrument
from augr.signal import SignalModel
from augr.sky_patches import SkyModel, SkyPatch

# ---------------------------------------------------------------------------
# Parameter sharing
# ---------------------------------------------------------------------------

# Per-patch foreground parameters: only the amplitudes, which scale with the
# emission in each region. SED shapes, decorrelation strengths and c_sync are
# global. So are the moments omega_*, which are central moments of the spectral
# parameters over the sky with no amplitude factor (Chluba+ 2017,
# arXiv:1701.00274, Eq. 8).
_AMPLITUDE_PARAMS = {"A_dust", "A_sync"}


def _is_per_patch(name: str) -> bool:
    """True if the parameter has an independent value in each patch."""
    return name in _AMPLITUDE_PARAMS


# ---------------------------------------------------------------------------
# Per-patch instrument construction
# ---------------------------------------------------------------------------

def instrument_for_patch(base_instrument: Instrument,
                         patch: SkyPatch,
                         total_f_sky: float,
                         ) -> Instrument:
    """Instrument for one patch, with the patch's noise depth and mode count.

    Sets f_sky = f_sky_p (Knox mode count) and scales each channel's NET,

        NET_eff = NET × sqrt(f_sky_total / (f_sky_p × noise_weight_p)),

    so that w_inv_p = w_inv(f_sky_total) / noise_weight_p. Channel bandpass
    fields and ``requires_external_noise`` are not copied.
    """
    scale = math.sqrt(total_f_sky / (patch.f_sky * patch.noise_weight))

    new_channels = tuple(
        Channel(
            nu_ghz=ch.nu_ghz,
            n_detectors=ch.n_detectors,
            net_per_detector=ch.net_per_detector * scale,
            beam_fwhm_arcmin=ch.beam_fwhm_arcmin,
            knee_ell=ch.knee_ell,
            alpha_knee=ch.alpha_knee,
            efficiency=ch.efficiency,
        )
        for ch in base_instrument.channels
    )
    return Instrument(
        channels=new_channels,
        mission_duration_years=base_instrument.mission_duration_years,
        f_sky=patch.f_sky,
    )


# ---------------------------------------------------------------------------
# Per-patch fiducial parameters
# ---------------------------------------------------------------------------

def fiducial_for_patch(base_fiducial: dict[str, float],
                       patch: SkyPatch,
                       ) -> dict[str, float]:
    """Scale A_dust by ``A_dust_scale`` and A_sync by ``A_sync_scale``.

    All other parameters are the same in every patch.
    """
    fid = dict(base_fiducial)
    if "A_dust" in fid:
        fid["A_dust"] *= patch.A_dust_scale
    if "A_sync" in fid:
        fid["A_sync"] *= patch.A_sync_scale
    return fid


# ---------------------------------------------------------------------------
# Multi-patch Fisher
# ---------------------------------------------------------------------------

class MultiPatchFisher:
    """Multi-patch Fisher forecast with parameter sharing.

    Global parameters are shared; ``A_dust`` and ``A_sync`` are free in each
    patch and named ``{parameter}_{patch.name}`` in the combined matrix.

    Priors are applied inside each patch's Fisher matrix before summing, so a
    prior on a global parameter is counted once per patch.

    Args:
        base_instrument:  Instrument for the full survey; its noise is
                          spread over the sky model's total f_sky.
        foreground_model: ForegroundModel instance.
        cmb_spectra:      CMBSpectra instance.
        sky_model:        SkyModel defining the patches.
        base_fiducial:    Fiducial parameter dict at unit amplitude scale.
        priors:           Parameter name -> 1σ Gaussian prior width.
        fixed_params:     Parameters held fixed in every patch.
        signal_kwargs:    Extra kwargs for SignalModel (ell_min, etc).
    """

    def __init__(self,
                 base_instrument: Instrument,
                 foreground_model,
                 cmb_spectra,
                 sky_model: SkyModel,
                 base_fiducial: dict[str, float],
                 priors: dict[str, float] | None = None,
                 fixed_params: list[str] | None = None,
                 signal_kwargs: dict | None = None):
        sky_model.validate()
        self._base_instrument = base_instrument
        self._fg_model = foreground_model
        self._cmb = cmb_spectra
        self._sky_model = sky_model
        self._base_fiducial = dict(base_fiducial)
        self._priors = priors or {}
        self._fixed = set(fixed_params or [])
        self._signal_kwargs = signal_kwargs or {}

        # Take the parameter list from a SignalModel: delensed mode drops A_lens,
        # residual-template mode adds A_res (global: one template for all patches).
        probe_signal = SignalModel(base_instrument, foreground_model,
                                   cmb_spectra, **self._signal_kwargs)
        all_names = list(probe_signal.parameter_names)
        self._all_names = all_names
        self._global_free = [n for n in all_names
                             if n not in self._fixed and not _is_per_patch(n)]
        self._per_patch_free = [n for n in all_names
                                if n not in self._fixed and _is_per_patch(n)]
        self._n_global = len(self._global_free)
        self._n_per_patch = len(self._per_patch_free)
        self._n_patches = len(sky_model.patches)
        self._n_total = self._n_global + self._n_patches * self._n_per_patch

        self._combined_names: list[str] = list(self._global_free)
        for _p_idx, patch in enumerate(sky_model.patches):
            for name in self._per_patch_free:
                self._combined_names.append(f"{name}_{patch.name}")

        # Filled by compute()
        self._patch_fishers: list[FisherForecast] = []
        self._combined_fisher: jnp.ndarray | None = None
        self._combined_inverse: jnp.ndarray | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_patches(self) -> int:
        """Number of sky patches."""
        return self._n_patches

    @property
    def n_total_params(self) -> int:
        """Free parameters: n_global + n_patches × n_per_patch."""
        return self._n_total

    @property
    def combined_parameter_names(self) -> list[str]:
        """Row order of the combined matrix: globals, then each patch's amplitudes."""
        return list(self._combined_names)

    @property
    def patches(self) -> tuple[SkyPatch, ...]:
        """Patches of the sky model, in order."""
        return self._sky_model.patches

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------

    def _patch_idx_map(self, p_idx: int,
                       free_names: list[str]) -> list[int]:
        """Map a patch's free parameters to combined-matrix indices."""
        combined_idx = []
        for name in free_names:
            if name in self._global_free:
                combined_idx.append(self._global_free.index(name))
            elif name in self._per_patch_free:
                local = self._per_patch_free.index(name)
                combined_idx.append(
                    self._n_global + p_idx * self._n_per_patch + local)
            else:
                raise ValueError(
                    f"Parameter '{name}' not in global or per-patch lists")
        return combined_idx

    def _build_patch_fisher(self, patch: SkyPatch) -> FisherForecast:
        """Build and compute a FisherForecast for one patch."""
        total_fsky = self._sky_model.total_f_sky
        inst_p = instrument_for_patch(
            self._base_instrument, patch, total_fsky)
        fid_p = fiducial_for_patch(self._base_fiducial, patch)
        sig_p = SignalModel(inst_p, self._fg_model, self._cmb,
                            **self._signal_kwargs)
        ff_p = FisherForecast(sig_p, inst_p, fid_p,
                              priors=self._priors,
                              fixed_params=list(self._fixed))
        ff_p.compute()
        return ff_p

    def compute(self) -> jnp.ndarray:
        """Combined Fisher matrix, shape (n_total, n_total)."""
        self._patch_fishers = []
        F_combined = jnp.zeros((self._n_total, self._n_total))

        for p_idx in range(self._n_patches):
            patch = self._sky_model.patches[p_idx]
            ff_p = self._build_patch_fisher(patch)
            self._patch_fishers.append(ff_p)
            F_p = ff_p.fisher_matrix
            free_names_p = ff_p.free_parameter_names

            combined_idx = self._patch_idx_map(p_idx, free_names_p)

            for i_local in range(len(combined_idx)):
                for j_local in range(len(combined_idx)):
                    F_combined = F_combined.at[
                        combined_idx[i_local], combined_idx[j_local]
                    ].add(F_p[i_local, j_local])

        self._combined_fisher = F_combined
        self._combined_inverse = None
        return F_combined

    @property
    def fisher_matrix(self) -> jnp.ndarray:
        """Combined Fisher matrix, computed on first access."""
        if self._combined_fisher is None:
            self.compute()
        return self._combined_fisher

    @property
    def inverse(self) -> jnp.ndarray:
        """Inverse of the combined Fisher matrix (parameter covariance)."""
        if self._combined_inverse is None:
            self._combined_inverse = jnp.linalg.inv(self.fisher_matrix)
        return self._combined_inverse

    # ------------------------------------------------------------------
    # Constraints
    # ------------------------------------------------------------------

    def sigma(self, param: str = "r") -> float:
        """Marginalized 1-sigma constraint on a combined-matrix parameter."""
        if param not in self._combined_names:
            raise ValueError(f"Parameter '{param}' not in combined names. "
                             f"Available: {self._combined_names}")
        idx = self._combined_names.index(param)
        return float(jnp.sqrt(self.inverse[idx, idx]))

    def sigma_conditional(self, param: str = "r") -> float:
        """1-sigma constraint with all other parameters held fixed."""
        idx = self._combined_names.index(param)
        return float(1.0 / jnp.sqrt(self.fisher_matrix[idx, idx]))

    # ------------------------------------------------------------------
    # Optimal f_sky analysis
    # ------------------------------------------------------------------

    def sigma_vs_fsky_curve(self) -> list[dict]:
        """sigma(r) as patches are added in ``sky_model`` order (cleanest first).

        Returns a list of dicts, one per step, with keys:
            f_sky:        cumulative sky fraction
            sigma_r:      marginalized sigma(r) from the patches so far
            patches:      names of the included patches
            patch_sigmas: sigma(r) of each included patch alone
        """
        if not self._patch_fishers:
            self.compute()

        results = []
        for n_include in range(1, self._n_patches + 1):
            included = list(range(n_include))
            sr = self._sigma_for_subset(included)
            patch_names = [self._sky_model.patches[i].name
                           for i in included]
            f_sky_cum = sum(self._sky_model.patches[i].f_sky
                           for i in included)
            patch_srs = []
            for i in included:
                try:
                    patch_srs.append(self._patch_fishers[i].sigma("r"))
                except Exception:
                    patch_srs.append(float("nan"))
            results.append({
                "f_sky": f_sky_cum,
                "sigma_r": sr,
                "patches": patch_names,
                "patch_sigmas": patch_srs,
            })
        return results

    def optimal_subset(self) -> dict:
        """Patch combination minimizing sigma(r), over all 2^N - 1 subsets.

        Returns dict with:
            best_sigma_r:  minimum sigma(r)
            best_patches:  list of patch names in optimal set
            best_f_sky:    total f_sky of optimal set
            all_subsets:   list of (patch_names, f_sky, sigma_r) for each
        """
        if not self._patch_fishers:
            self.compute()

        all_subsets = []
        best_sr = float("inf")
        best_patches = []
        best_fsky = 0.0

        for size in range(1, self._n_patches + 1):
            for subset in combinations(range(self._n_patches), size):
                included = list(subset)
                sr = self._sigma_for_subset(included)
                names = [self._sky_model.patches[i].name for i in included]
                fsky = sum(self._sky_model.patches[i].f_sky for i in included)
                all_subsets.append((names, fsky, sr))
                if sr < best_sr:
                    best_sr = sr
                    best_patches = names
                    best_fsky = fsky

        return {
            "best_sigma_r": best_sr,
            "best_patches": best_patches,
            "best_f_sky": best_fsky,
            "all_subsets": all_subsets,
        }

    def _sigma_for_subset(self, included: list[int]) -> float:
        """sigma(r) using only the given patch indices; NaN if inversion fails."""
        n_inc = len(included)
        n_sub = self._n_global + n_inc * self._n_per_patch
        F_sub = jnp.zeros((n_sub, n_sub))

        for sub_idx, p_idx in enumerate(included):
            ff_p = self._patch_fishers[p_idx]
            F_p = ff_p.fisher_matrix
            free_names_p = ff_p.free_parameter_names

            # sub_idx, not p_idx: block position within the subset matrix.
            idx_map = self._patch_idx_map(sub_idx, free_names_p)

            for i_local in range(len(idx_map)):
                for j_local in range(len(idx_map)):
                    F_sub = F_sub.at[
                        idx_map[i_local], idx_map[j_local]
                    ].add(F_p[i_local, j_local])

        try:
            F_inv = jnp.linalg.inv(F_sub)
            r_idx = self._global_free.index("r")
            return float(jnp.sqrt(F_inv[r_idx, r_idx]))
        except Exception:
            return float("nan")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self, name: str = "") -> str:
        """Human-readable summary of multi-patch forecast."""
        lines: list[str] = []
        sep = "-" * 70

        if name:
            lines.append(f"{'=' * 70}")
            lines.append(f"  {name}")
            lines.append(f"{'=' * 70}")
        else:
            lines.append(sep)

        lines.append(f"Sky model:  {self._sky_model.description}  "
                      f"({self._n_patches} patches, "
                      f"f_sky_total = {self._sky_model.total_f_sky:.3f})")
        lines.append(f"Global params:    {self._n_global}")
        lines.append(f"Per-patch params: {self._n_per_patch} × "
                      f"{self._n_patches} patches")
        lines.append(f"Total free:       {self._n_total}")

        lines.append("")
        lines.append("  Patch          f_sky   A_dust×  A_sync×  "
                      "noise_wt  σ(r) [single]")
        for i, patch in enumerate(self._sky_model.patches):
            sr_p = "—"
            if self._patch_fishers:
                try:
                    sr_p = f"{self._patch_fishers[i].sigma('r'):.2e}"
                except Exception:
                    sr_p = "error"
            lines.append(
                f"  {patch.name:12s}  {patch.f_sky:.3f}   "
                f"{patch.A_dust_scale:6.1f}   {patch.A_sync_scale:5.1f}   "
                f"{patch.noise_weight:7.3f}   {sr_p}")

        if self._combined_fisher is not None:
            lines.append("")
            lines.append("Combined results:")
            try:
                sr = self.sigma("r")
                lines.append(f"  σ(r) = {sr:.4e}")
            except Exception:
                lines.append("  σ(r) = [error]")

        lines.append(sep)
        return "\n".join(lines)
