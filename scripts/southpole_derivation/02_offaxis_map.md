# 2. Detectors away from the boresight

A detector at distance `r` and angle `θ_fp` in the focal plane points at a slightly different place on the sky. Its
polarization angle is found by locating that place and taking the bearing `az` from there back to the boresight:

    α = az(dec, r, θ_fp) − 180° + χ + θ_ref − θ

`az` depends on declination but not on right ascension. The deck angle enters through `θ_ref` alone.

## The correction is a phase

Since `az` does not depend on the deck angle, the off-axis term shifts α by the same amount for every deck angle and comes
out of the sum:

    h_k(off-axis) = exp(−i k · shift) · h_k(boresight)

For a single detector at the pole:

- `|h_k|` is set by the deck schedule alone. It is the same at every declination, right ascension and focal-plane position.
- The phase of `h_k` carries the geometry and changes smoothly with declination.

`02_offaxis_map.py` plots both for r = 0 to 4° and the four deck angles 68°, 113°, 248°, 293°. The amplitudes coincide at
`|h_2|² = 0.5`. At r = 2° the phase varies by about 5° over the field.

That schedule cancels odd k, through pairs 180° apart, and k = 4, through pairs 45° apart. It does not cancel k = 2, which
couples to differential gain.

An average over many detectors does vary with declination, because their phases differ. Evaluate `h_k_offaxis` for each
detector and sum.

## Functions

`h_k_offaxis` gives one detector at any set of declinations, `h_k_map_southpole` a map, and `southpole_field_mask` a
rectangular field. Derivatives in `dec_deg`, `r_deg` and `theta_fp_deg` are defined for r > 0.
