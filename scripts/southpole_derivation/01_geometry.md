# 1. Geometry at the South Pole

At latitude −90° the polarization angle of a detector on the sky changes only when the telescope rotates about its
boresight. This is why `augr.crosslinks_southpole` needs a sum over deck angles and no integral.

## Two facts

**Altitude is minus declination.** From `sin(alt) = sin(lat) sin(δ) + cos(lat) cos(δ) cos(HA)` with lat = −90°,
`alt = −δ`. Sources move along circles of constant altitude. A scan at fixed elevation covers a strip of fixed
declination, and the hour angle sets only the azimuth.

**The parallactic angle is constant.** It is the angle at a pixel between the directions to the zenith and to the north
celestial pole. At the South Pole the zenith is the south celestial pole, so both directions lie along the pixel's
meridian and the angle is 180°, at every pixel and every time.

## Consequence

For the boresight,

    α = const + deck

where the constant holds the detector's polarization angle χ and the zero points. The average over observations becomes
a weighted sum over the deck angles `d` of the schedule:

    h_k = ⟨exp(−i k α)⟩ = exp(−i k · const) · Σ_d w_d exp(−i k d)

This is `h_k_boresight`. Detectors away from the boresight are treated in [02_offaxis_map.md](02_offaxis_map.md).
The telescopes stand at −89.99°, and [03_validation.md](03_validation.md) shows that the difference is negligible.

`01_geometry_diagram.py` draws `01_pole_sky.png`: the sky from the pole with circles of constant declination, a BICEP-like
field, and one pointing with its deck rotation.
