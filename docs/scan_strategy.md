# Scan strategy

Year-averaged hit maps and crosslinking for a satellite at L2, and crosslinking at the South Pole. All
closed-form, and differentiable in the angles except for the HEALPix hit map.

## Geometry

The boresight circles the spin axis at `spin_angle_deg` (default 50°), and the spin axis precesses about the
anti-Sun direction at `precession_angle_deg` (default 45°). **Takase and Falcons.jl use α and β the other way
round.**

## Hit maps

```python
from augr.hit_maps import l2_hit_map, mean_pixel_rescale_factor

hits = l2_hit_map(64, spin_angle_deg=50.0, precession_angle_deg=45.0, coord="G")
factor = mean_pixel_rescale_factor(hits)
```

`hits` is the relative exposure in RING order, in Galactic (`"G"`), ecliptic (`"E"`) or equatorial (`"C"`)
coordinates. It goes into the simulations as `hit_map=`, where `w_inv` stays the average noise power of the
surveyed sky. Codes that quote the noise of the best pixel instead, such as BROOM, need the map depth divided
by `factor`. `scripts/make_hit_maps.py` writes one file per channel.

The map is the long-term average of an ergodic scan about a fixed anti-Sun point in ecliptic latitude. It has
no narrow rings where scan circles pile up and no offsets between detectors. Where the two angles differ,
colatitudes below their difference receive no hits; do not use it for strongly unequal angles.

## Crosslinking

The spin coefficients `h_k = ⟨exp(−ikψ)⟩`, averaged over the crossing angles ψ of a pixel, set how
differential gain (k = 2), pointing (k = 1, 3) and ellipticity (k = 4) leak temperature into polarization
(Wallis+ 2017, arXiv:1604.02290).

```python
import jax.numpy as jnp
from augr.crosslinks import h_k_map, yearavg_h_k_1d

h2 = h_k_map(64, spin_angle_deg=50.0, precession_angle_deg=45.0, k=2)
profile = yearavg_h_k_1d(jnp.deg2rad(jnp.linspace(5.0, 175.0, 50)), k=2)   # ecliptic colatitude
```

The phase of ψ follows Falcons.jl; take the complex conjugate for angles measured from north through east.
The formula assumes that spin and precession periods are not in a simple ratio. Turning `h_k` into a bias on
r is not implemented. For sidelobes on an uneven foreground sky the `h_k` description does not hold at all
(Leloup+ 2024, arXiv:2312.09001).

Derivation: `scripts/falcons_validation/derivation_and_lit_search.md`.

## South Pole

At the pole the crossing angle changes only when the telescope rotates about its boresight, so `h_k` is a sum
over deck angles:

```python
from augr.crosslinks_southpole import BA_DECK_ANGLES_8, h_k_boresight, h_k_offaxis

h2 = h_k_boresight(jnp.array(BA_DECK_ANGLES_8), k=2)
h2_det = h_k_offaxis(jnp.array([-57.5]), jnp.array(BA_DECK_ANGLES_8), r_deg=10.0, theta_fp_deg=30.0, k=2)
```

- The eight-angle BICEP Array schedule cancels every k from 1 to 7.
- For one detector the magnitude depends on the deck angles alone. Its position in the focal plane changes
  only the phase.

A worked derivation with figures is in `scripts/southpole_derivation/`.
