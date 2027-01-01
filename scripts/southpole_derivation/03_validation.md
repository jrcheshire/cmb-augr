# 3. Deck schedules and checks

## Schedules

`n` equally spaced deck angles cancel every `k` that is not a multiple of `n`. `03_validation.py` plots `|h_k|²` for four
schedules (`03_validation.png`):

| deck angles | cancels | leaves |
|---|---|---|
| one | nothing | all k |
| 0°, 180° | odd k | even k |
| 68°, 113°, 248°, 293° | 1, 3, 4, 5, 7, 9 | 2, 6 and 10 (0.5), 8 (1) |
| 23° + 45° n, eight angles | 1 to 7 | 8 (1) |

The last is BICEP Array's: one deck angle per two-day schedule, all eight in 16 days (`BA_DECK_ANGLES_8`). It cancels
everything that couples differential pointing (k = 1, 3), gain (k = 2) and ellipticity (k = 4) into B modes (Wallis et
al. 2017, arXiv:1604.02290).

## Monte Carlo

`test_mc_matches_closed_form_at_lat_minus_90` draws 200,000 random hour angles and deck angles and recovers the formula
within the sampling noise, about 5e-3.

## The telescopes are not exactly at the pole

At latitude −90° + ε the parallactic angle is no longer constant:

    tan η = sin(HA) cos(lat) / [sin(lat) cos(dec) − cos(lat) sin(dec) cos(HA)]

which deviates from 180° by about `ε sin(HA)/cos(dec)`. For ε = 0.01° that is below 0.04° over the field. Averaged
over hour angle the first-order term vanishes, and

    ⟨exp(i u sin HA)⟩ = J₀(u) ≈ 1 − u²/4,   u = k ε / cos(dec)

so `h_k` changes by at most about 1e-6 for k = 4. The functions therefore take no latitude. Checked by
`test_lat_offset_correction_is_negligible`.
