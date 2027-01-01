#!/usr/bin/env python3
"""BICEP/Keck sigma(r) against time, 2013-2019, compared with published values.

Accumulates Keck Array (95/150/220 GHz) and BICEP3 (95 GHz) map depths by season, forecasts
sigma(r) on a 400 deg^2 field at ell 20-330, prints a table and plots depth and sigma(r)
against time, after Figure 7.9 of Buza's thesis (2019):

  raw             BK bands only, no foregrounds, A_lens = 1 fixed (lensing in the variance);
  FG marginalized BK, Planck and WMAP bands, BK15 priors, A_lens free.

Writes plots/validate_bk.png. No options.

Usage:
    pixi run python scripts/validate_bk.py
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from augr.config import FIDUCIAL_BK15
from augr.fisher import FisherForecast
from augr.foregrounds import GaussianForegroundModel
from augr.instrument import Channel, Instrument, ScalarEfficiency
from augr.signal import SignalModel
from augr.spectra import CMBSpectra

# ---------------------------------------------------------------------------
# Survey parameters
# ---------------------------------------------------------------------------

F_SKY = 400.0 / (4 * np.pi * (180 / np.pi) ** 2)
T_REF_YR = 1.0
T_REF_S = T_REF_YR * 365.25 * 86400.0
OMEGA_SKY_ARCMIN2 = F_SKY * 4 * np.pi * (180.0 * 60.0 / np.pi) ** 2

EFF_UNITY = ScalarEfficiency(1.0, 1.0, 1.0, 1.0, 1.0)

# Keck Array: BK15 depth [uK arcmin], effective detector count and beam FWHM [arcmin] by GHz
BK15_DEPTH = {95: 5.2, 150: 2.9, 220: 26.0}
BK15_NEFF  = {95: 2048, 150: 8704, 220: 1024}
BEAM_KA    = {95: 43.0, 150: 30.0, 220: 21.0}

# BICEP3: 95 GHz, beam FWHM [arcmin], depth after 3 seasons (BK18, arXiv:2110.00483)
B3_DEPTH_3YR = 2.8
B3_BEAM = 24.0

# Planck/WMAP, {GHz: (full-sky depth [uK arcmin], beam FWHM [arcmin])}. The depths are
# multiplied by a penalty for reobservation through the BICEP/Keck pipeline.
REOBS_DEPTH_PENALTY = 2.5

PLANCK_BANDS = {
    30: (195.0, 32.29), 44: (260.0, 27.0), 70: (200.0, 13.25),
    100: (118.0, 9.66), 143: (70.0, 7.27), 217: (105.0, 4.99),
    353: (439.0, 4.94),
}
WMAP_BANDS = {23: (1435.0, 52.8), 33: (1472.0, 39.6)}


def depth_from_neff(freq, n_eff):
    """Map depth [uK arcmin] after accumulating ``n_eff`` effective detectors."""
    return BK15_DEPTH[freq] * np.sqrt(BK15_NEFF[freq] / n_eff)


def net_from_depth(depth, n_det):
    """Per-detector NET [uK sqrt(s)] that gives ``depth`` [uK arcmin] with ``n_det`` in T_REF."""
    return depth * np.sqrt(n_det * T_REF_S / (2.0 * OMEGA_SKY_ARCMIN2))


# ---------------------------------------------------------------------------
# BK observation history
# ---------------------------------------------------------------------------

# Baseline: BICEP2 3-year, 5.2 uK arcmin at 150 GHz. Keck seasons from 2012 are added to it.
BASELINE = {150: int(BK15_NEFF[150] * (BK15_DEPTH[150] / 5.2)**2)}  # 2707

# Effective detectors per receiver-year, from the BK15 totals:
#   150 GHz: 428 (14 Keck receiver-years + 2707 for BICEP2 = 8704)
#   95 GHz:  512 (4 receiver-years = 2048)
#   220 GHz: 512 (2 receiver-years = 1024)
NEFF_PER_RY = {95: 512, 150: 428, 220: 512}

# Keck Array seasons: n_eff added = receivers x NEFF_PER_RY
KECK_SEASONS = {
    2013: {150: 5*428 + 5*428},   # KA2012(5rx) + KA2013(5rx) folded together
    2014: {95: 2*512, 150: 3*428},               # 2×95, 3×150
    2015: {95: 2*512, 150: 1*428, 220: 2*512},   # 2×95, 1×150, 2×220
    2016: {150: 1*428, 220: 4*512},               # 1×150, 4×220
    2017: {220: 4*512},                           # 4×220
    2018: {220: 4*512},                           # 4×220
}

# BICEP3 seasons of 95 GHz data
B3_SEASONS = {2016: 1.0, 2017: 1.0, 2018: 1.0}

# ---------------------------------------------------------------------------
# Fiducials and priors
# ---------------------------------------------------------------------------

# Raw curve: no foregrounds, A_lens fixed at 1
FIDUCIAL_NO_FG = dict(FIDUCIAL_BK15)
FIDUCIAL_NO_FG["A_dust"] = 1e-6
FIDUCIAL_NO_FG["A_sync"] = 1e-6
FIDUCIAL_NO_FG["epsilon"] = 0.0
FIDUCIAL_NO_FG["A_lens"] = 1.0
FIXED_ALL = [*list(GaussianForegroundModel().parameter_names), "A_lens"]

# Foreground-marginalized curve: BK15 priors, 1 sigma (arXiv:1810.05216)
GRAY_PRIORS = {
    "beta_dust":  0.11,
    "beta_sync":  0.3,
    "alpha_dust": 0.29,
    "alpha_sync": 0.29,
    "epsilon":    0.58,
}
GRAY_FIXED = ["T_dust", "Delta_dust"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cumul_at(t):
    """(keck_neff_dict, bicep3_years) accumulated by time t [decimal year]."""
    year = int(t)
    frac = t - year
    keck_acc = dict(BASELINE)
    b3_years = 0.0
    for y in range(2013, year):
        for freq, n in KECK_SEASONS.get(y, {}).items():
            keck_acc[freq] = keck_acc.get(freq, 0.0) + n
        b3_years += B3_SEASONS.get(y, 0.0)
    if frac > 0:
        for freq, n in KECK_SEASONS.get(year, {}).items():
            keck_acc[freq] = keck_acc.get(freq, 0.0) + n * frac
        b3_years += B3_SEASONS.get(year, 0.0) * frac
    return keck_acc, b3_years


def build_external_channels():
    """Planck and WMAP channels on the BICEP/Keck field."""
    channels = []
    for freq, (depth_fs, beam) in {**PLANCK_BANDS, **WMAP_BANDS}.items():
        depth = depth_fs * REOBS_DEPTH_PENALTY
        n_det = 1000
        net = net_from_depth(depth, n_det)
        channels.append(Channel(
            nu_ghz=float(freq), n_detectors=n_det,
            net_per_detector=net, beam_fwhm_arcmin=beam,
            efficiency=EFF_UNITY,
        ))
    return channels


def build_bk_channels(keck_acc, b3_years):
    """Keck and BICEP3 channels for accumulated Keck n_eff and BICEP3 years."""
    channels = []
    for freq in sorted(keck_acc.keys()):
        n_tot = keck_acc[freq]
        if n_tot <= 0:
            continue
        depth = depth_from_neff(freq, n_tot)
        net = net_from_depth(depth, n_tot)
        channels.append(Channel(
            nu_ghz=float(freq), n_detectors=n_tot,
            net_per_detector=net, beam_fwhm_arcmin=BEAM_KA[freq],
            efficiency=EFF_UNITY,
        ))
    # BICEP3 is a separate channel: its beam differs from Keck 95 GHz.
    if b3_years > 0:
        b3_depth = B3_DEPTH_3YR * np.sqrt(3.0 / b3_years)
        b3_ndet = 1000.0
        b3_net = net_from_depth(b3_depth, b3_ndet)
        channels.append(Channel(
            nu_ghz=94.0,  # 95 GHz; offset so the frequency is distinct from Keck's
            n_detectors=b3_ndet,
            net_per_detector=b3_net, beam_fwhm_arcmin=B3_BEAM,
            efficiency=EFF_UNITY,
        ))
    return channels


EXT_CHANNELS = build_external_channels()


def compute_sigmas(bk_channels):
    """(raw, foreground-marginalized) sigma(r) for a list of BK channels."""
    # Raw: BK only, no foregrounds, A_lens fixed
    inst_bk = Instrument(channels=tuple(bk_channels),
                         mission_duration_years=T_REF_YR, f_sky=F_SKY)
    signal_bk = SignalModel(
        inst_bk, GaussianForegroundModel(), CMBSpectra(),
        ell_min=20, ell_max=330, delta_ell=35, ell_per_bin_below=30,
    )
    f_raw = FisherForecast(signal_bk, inst_bk, FIDUCIAL_NO_FG,
                           priors=GRAY_PRIORS, fixed_params=FIXED_ALL)
    sr_raw = float(f_raw.sigma("r"))

    # Foreground-marginalized: BK + external bands, A_lens free
    all_channels = bk_channels + EXT_CHANNELS
    inst = Instrument(channels=tuple(all_channels),
                      mission_duration_years=T_REF_YR, f_sky=F_SKY)
    signal = SignalModel(
        inst, GaussianForegroundModel(), CMBSpectra(),
        ell_min=20, ell_max=330, delta_ell=35, ell_per_bin_below=30,
    )
    if len(bk_channels) >= 1:
        f_gray = FisherForecast(signal, inst, FIDUCIAL_BK15,
                                priors=GRAY_PRIORS, fixed_params=GRAY_FIXED)
        sr_gray = float(f_gray.sigma("r"))
    else:
        sr_gray = np.nan

    return sr_raw, sr_gray


# ---------------------------------------------------------------------------
# Time grid, 2013 to 2019 (end of the 2018 season)
# ---------------------------------------------------------------------------

t_grid = np.linspace(2013.0, 2019.0, 37)

raw_vals   = []
gray_vals  = []
depths_k95 = []
depths_b3  = []
depths_150 = []
depths_220 = []

for t in t_grid:
    keck_acc, b3_years = cumul_at(t)
    bk_ch = build_bk_channels(keck_acc, b3_years)
    sr_raw, sr_gray = compute_sigmas(bk_ch)
    raw_vals.append(sr_raw)
    gray_vals.append(sr_gray if np.isfinite(sr_gray) else np.nan)

    n95 = keck_acc.get(95, 0.0)
    depths_k95.append(depth_from_neff(95, n95) if n95 > 0 else np.nan)
    depths_b3.append(B3_DEPTH_3YR * np.sqrt(3.0 / b3_years) if b3_years > 0 else np.nan)
    n150 = keck_acc.get(150, 0.0)
    depths_150.append(depth_from_neff(150, n150) if n150 > 0 else np.nan)
    n220 = keck_acc.get(220, 0.0)
    depths_220.append(depth_from_neff(220, n220) if n220 > 0 else np.nan)

raw_vals   = np.array(raw_vals)
gray_vals  = np.array(gray_vals)
depths_k95 = np.array(depths_k95)
depths_b3  = np.array(depths_b3)
depths_150 = np.array(depths_150)
depths_220 = np.array(depths_220)

print(f"{'t':>7}  {'dK95':>6} {'dB3':>6} {'d150':>6} {'d220':>6}  "
      f"{'σ_raw':>8} {'σ_gray':>8}")
print("-" * 65)
for i, t in enumerate(t_grid):
    dk95 = f"{depths_k95[i]:.1f}" if np.isfinite(depths_k95[i]) else "  -  "
    db3  = f"{depths_b3[i]:.1f}" if np.isfinite(depths_b3[i]) else "  -  "
    d150 = f"{depths_150[i]:.1f}" if np.isfinite(depths_150[i]) else "  -  "
    d220 = f"{depths_220[i]:.1f}" if np.isfinite(depths_220[i]) else "  -  "
    sgray = f"{gray_vals[i]:.5f}" if np.isfinite(gray_vals[i]) else "    nan"
    mark = ""
    if abs(t - 2014.0) < 0.01:
        mark = " ← BKP"
    elif abs(t - 2015.0) < 0.01:
        mark = " ← BK14"
    elif abs(t - 2016.0) < 0.01:
        mark = " ← BK15"
    elif abs(t - 2019.0) < 0.01:
        mark = " ← BK18"
    print(f"{t:7.3f}  {dk95:>6} {db3:>6} {d150:>6} {d220:>6}  "
          f"{raw_vals[i]:8.5f} {sgray:>8}{mark}")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

fig, (ax_depth, ax_sr) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                       gridspec_kw={"height_ratios": [1, 1.2]})

# --- Top panel: map depths ---
m150 = np.isfinite(depths_150)
ax_depth.semilogy(t_grid[m150], depths_150[m150], "o-", color="C0", ms=4, lw=1.5,
                  label="150 GHz (Keck)")
mk95 = np.isfinite(depths_k95)
if mk95.any():
    ax_depth.semilogy(t_grid[mk95], depths_k95[mk95], "s-", color="C1", ms=4, lw=1.5,
                      label="95 GHz (Keck)")
mb3 = np.isfinite(depths_b3)
if mb3.any():
    ax_depth.semilogy(t_grid[mb3], depths_b3[mb3], "D-", color="C3", ms=4, lw=1.5,
                      label="95 GHz (BICEP3)")
m220 = np.isfinite(depths_220)
if m220.any():
    ax_depth.semilogy(t_grid[m220], depths_220[m220], "^-", color="C2", ms=4, lw=1.5,
                      label="220 GHz (Keck)")

ax_depth.set_ylabel("Map depth [μK-arcmin]", fontsize=11)
ax_depth.set_title("BICEP/Keck σ(r) time evolution\n"
                   f"(Knox formula, ext. reobs. penalty {REOBS_DEPTH_PENALTY:.1f}×)",
                   fontsize=10)
ax_depth.legend(fontsize=7.5, loc="lower left", ncol=2)
ax_depth.grid(True, alpha=0.3, which="both")
ax_depth.set_ylim(1, 100)

# --- Bottom panel: σ(r) ---
ax_sr.semilogy(t_grid, raw_vals, color="red", linestyle="--", linewidth=1.8,
               label=r"Raw sensitivity (no FG, $A_{\rm lens}=1$ fixed)")

mask = np.isfinite(gray_vals)
ax_sr.semilogy(t_grid[mask], gray_vals[mask], color="gray", linestyle="-", linewidth=1.8,
               label="With FG marg. (BK + ext, priors)")

# Published values (cf. Buza 2019 thesis, Fig. 7.9)
pub_raw_t = [2014.0, 2015.0, 2016.0]
pub_raw_sr = [0.007, 0.005, 0.004]
ax_sr.plot(pub_raw_t, pub_raw_sr, 'rx', ms=10, mew=2.0, zorder=5,
           label="Published raw targets")

pub_gray_t = [2015.0, 2016.0]
pub_gray_sr = [0.024, 0.020]
ax_sr.plot(pub_gray_t, pub_gray_sr, 'kx', ms=10, mew=2.0, zorder=5,
           label="Published gray targets")

# BK18 (arXiv:2110.00483)
ax_sr.plot([2019.0], [0.009], 'kx', ms=10, mew=2.0, zorder=5)
ax_sr.annotate("BK18 published\nσ(r)=0.009",
               xy=(2019.0, 0.009), xytext=(2017.8, 0.025),
               fontsize=7.5, ha="center",
               arrowprops=dict(arrowstyle="->", color="k", lw=0.8))

# Epoch markers
for t_ep in [2014.0, 2015.0, 2016.0, 2019.0]:
    ax_sr.axvline(t_ep, color="k", linestyle=":", linewidth=0.5, alpha=0.3)

ax_sr.set_xlabel("Time (year)", fontsize=11)
ax_sr.set_ylabel(r"$\sigma(r)$", fontsize=12)
ax_sr.set_xlim(2013.0, 2019.5)
ax_sr.set_ylim(5e-4, 5e-2)
ax_sr.set_xticks([2013, 2014, 2015, 2016, 2017, 2018, 2019])
ax_sr.set_xticklabels(["2013\n(base)", "2014\n(BKP)", "2015\n(BK14)",
                        "2016\n(BK15)", "2017", "2018", "2019\n(BK18)"],
                       fontsize=8)
ax_sr.legend(fontsize=7.5, loc="lower left")
ax_sr.grid(True, alpha=0.3, which="both")

plt.tight_layout()
PLOT_DIR = Path(__file__).resolve().parent.parent / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
outpath = PLOT_DIR / "validate_bk.png"
plt.savefig(outpath, dpi=150, bbox_inches="tight")
print(f"\nSaved: {outpath}")
