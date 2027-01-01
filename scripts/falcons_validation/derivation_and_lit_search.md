# Year-averaged spin coefficients $h_k(\theta_{\text{ecl}})$ under L2 scan

The formula implemented in `augr.crosslinks`, its comparison with Falcons.jl, and earlier work. To reproduce the
comparison, see [README.md](README.md). Angles here follow Falcons.jl: $\alpha_F$ is augr's `precession_angle_deg` and
$\beta_F$ its `spin_angle_deg`.

## Problem

For a CMB satellite in an L2-class orbit:

- Anti-sun direction rotates around the ecliptic at 1 rev/yr.
- Spin axis precesses around antisun at half-angle $\alpha_F$ (Falcons/Takase
  convention; LiteBIRD: $\alpha_F = 45^\circ$, Planck: $7.5^\circ$).
- Boresight scans around spin axis at half-angle $\beta_F$ (LiteBIRD:
  $\beta_F = 50^\circ$, Planck: $85^\circ$).
- Period hierarchy $T_\text{year} \gg T_\text{prec} \gg T_\text{spin}$.

The per-pixel "cross-link factor" / "spin coefficient" is
$h_k(\hat n) = \langle e^{-ik\psi} \rangle$, averaged over the time samples
landing in pixel $\hat n$, where $\psi$ is the scan-direction-vs-north angle
(Wallis et al. 2017 spin formalism). After year-averaging, the SO(2)
symmetry around the ecliptic pole reduces $h_k$ to a 1-D function
$h_k(\theta_\text{ecl})$.

The downstream use of $h_k$ is in differential-systematic propagation:
Wallis 2017 Eqs. 20-22 give the B-mode bias from differential gain /
pointing / ellipticity in terms of $h_1, h_2, h_4$.

## Closed form

$$
h_k(\theta_\text{ecl}) = (i)^k \cdot \frac{\int_{\theta_S^-}^{\theta_S^+}\!d\theta_S\;
w(\theta_S, \theta_\text{ecl})\,\cos(k A(\theta_S, \theta_\text{ecl}))}
{\int_{\theta_S^-}^{\theta_S^+}\!d\theta_S\;w(\theta_S, \theta_\text{ecl})}
$$

where $\theta_S$ is the **spin-axis ecliptic colatitude** (varies through
$[\pi/2 - \alpha_F, \pi/2 + \alpha_F]$ during precession), $A$ is the
**spherical-triangle vertex angle at the boresight** in the triangle
(ecliptic pole $P$, spin axis $S$, boresight $B$):

$$
\cos A = \frac{\cos\theta_S - \cos\theta_\text{ecl}\,\cos\beta_F}
              {\sin\theta_\text{ecl}\,\sin\beta_F}
$$

and the weight is the precession-Jacobian × spin-Jacobian product:

$$
w(\theta_S, \theta_\text{ecl}) = \frac{\sin\theta_S}{\sqrt{D_\alpha\, D_\beta}}
$$

with

$$
D_\alpha = \sin^2\!\alpha_F - \cos^2\!\theta_S
\quad\text{(precession turning-point Jacobian)}
$$

$$
D_\beta = (\sin\theta_S \sin\beta_F)^2 - (\cos\theta_\text{ecl} - \cos\theta_S\cos\beta_F)^2
\quad\text{(spin-tangent Jacobian)}
$$

Support: $D_\alpha > 0$ AND $D_\beta > 0$ AND spherical-triangle inequality
on $(\theta_S, \theta_\text{ecl}, \beta_F)$.

### Derivation outline

1. Parametrize phase space by $(\phi_y, \phi_p, \phi_s) \in T^3$ (year,
   precession, spin azimuths), uniform under year-long ergodic averaging.
2. SO(2) symmetry around ecliptic pole: $\phi_y$ marginalizes trivially;
   answer depends only on $(\theta_S, \xi)$ where $\xi$ is spin angle in
   the local frame at $S$.
3. Change of variables $(\phi_p, \phi_s) \to (\theta_S, \xi)$ has Jacobian
   $\sin\theta_S / \sqrt{D_\alpha}$ (precession turning-point density).
4. Constraint $\theta_b = \theta_\text{ecl}$ projects $\xi$ onto two
   crossings $\xi_\pm$ per spin, contributing
   $1/|\partial\theta_b/\partial\xi| = \sin\theta_b/\sqrt{D_\beta}$
   (spin-circle tangency density).
5. Combine: conditional density of $\theta_S$ given $\theta_b = \theta_\text{ecl}$
   is $\propto w(\theta_S, \theta_\text{ecl})$.
6. At each $\theta_S$, the two crossings have $\psi_+, \psi_- = \pi - \psi_+$
   (mirror symmetry across the meridian to ecliptic pole), so
   $e^{-ik\psi_+} + e^{-ik\psi_-} = 2 e^{-ik\pi/2} \cos(k\psi_+)$. With
   $\sin\psi_+ = \cos A$, $\cos\psi_+ = \sin\xi_+ \sin\theta_S/\sin\theta_b$,
   the per-spin contribution reduces to $2 e^{-ik\pi/2} \cos(kA)$.
   Average over $\theta_S$ with weight $w$ gives the closed form. The
   $(i)^k$ vs $(-i)^k$ phase choice depends on the $\psi$ sign convention;
   Falcons.jl matches $(i)^k$.

### Singularities

Both $D_\alpha = 0$ and $D_\beta = 0$ are integrable $1/\sqrt{\text{boundary
distance}}$ singularities corresponding to physical tangencies (precession
turning points; spin-circle tangent to the target parallel of constant
$\theta_\text{ecl}$). They contribute finite values to the integral but
must be handled explicitly: a trapezoid rule on 20,000 linearly spaced points
is 10-50% wrong in $\langle\cos kA\rangle$. augr uses a
Chebyshev substitution
$\cos\theta_S = \tfrac{1}{2}(c_- + c_+) + \tfrac{1}{2}(c_+ - c_-)\cos s$, which
absorbs both singularities, after which a uniform trapezoid rule in $s$
converges and can be differentiated.

## Validation

### LiteBIRD-standard config

$\alpha_F = 45^\circ$, $\beta_F = 50^\circ$, $T_\text{prec} = 192.348$ min,
$T_\text{spin} = 20$ min, 1 yr at 1 Hz, $N_\text{side} = 128$.

Criterion: $|h_k^\text{Falcons} - h_k^\text{closed-form}| < 0.02$
across the observed sky for $k \in \{1, 2, 4\}$.

| $\theta_\text{ecl}$ | $k=1$ | $k=2$ | $k=4$ |
|:---:|:---:|:---:|:---:|
| 33° | 0.0010 | 0.0012 | 0.0021 |
| 60° | 0.0006 | 0.0013 | 0.0002 |
| 90° | 0.0023 | 0.0005 | 0.0014 |
| 135° | 0.0009 | 0.0010 | 0.0012 |

Max in bulk ($\theta \in [10^\circ, 170^\circ]$): **0.0078** (at
$\theta = 170^\circ$, $k=4$ — next to the pole, where the finite pixels of
the simulation matter).

Cross-checked at the integrand level: $\langle\cos kA\rangle$ from the
closed form and from a direct Monte Carlo (`mc_truth.py`) of
$(\phi_p, \phi_s)$ on $T^2$ agrees to RMS $\le 0.003$.

### Planck-extreme config

$\alpha_F = 7.5^\circ$, $\beta_F = 85^\circ$ (very different geometry:
nearly-equatorial spin axis, near-orthogonal scan circle). Falcons preset
defaults: $T_\text{prec} = 6$ months, $T_\text{spin} = 1$ min.

The simulation covers 3 years. Differences in absolute value:

| $\theta_\text{ecl}$ | $k=1$ | $k=2$ | $k=4$ |
|:---:|:---:|:---:|:---:|
| 10° | 0.20 | 0.31 | 0.10 |
| 30° | 0.012 | 0.007 | 0.025 |
| 50° | 0.0003 | 0.0001 | 0.0002 |
| 70° | 0.006 | 0.001 | 0.003 |
| 90° | 0.004 | 0.001 | 0.002 |
| 130° | 0.004 | 0.001 | 0.002 |
| 150° | 0.013 | 0.015 | 0.048 |
| 170° | 0.13 | 0.17 | 0.26 |

Between 50° and 130° the two agree to 0.006. Near the poles they differ by up to 0.31, because this simulated scan is
not ergodic: its precession period is half a year to within 0.07% and its spin period a whole number of minutes, so the
orbit nearly closes on itself. The simulated $h_2$ also varies with ecliptic longitude, which a true long-term average
cannot. Poles are the most sensitive because only a narrow range of $\theta_S$ reaches them.

The closed form is the **ergodic limit**. It describes a mission whose periods are not in simple ratios. For a scan with
commensurate periods, simulate the pointing.

## Earlier work

We know of no earlier closed form for the year-averaged $h_k$, in a search that was not exhaustive. Published treatments
define or compute it from pointing samples:

- Wallis et al. 2017 (arXiv:1604.02290) define $h_k$ as a sum over the samples in a pixel
  (Eq. 16) and give the resulting B-mode bias (Eqs. 20-22).
- McCallum et al. 2021 (arXiv:2008.00011) use the same definition and predict power spectra from simulated $h_k$.
- Takase et al. 2024 (arXiv:2408.03040) add the phase of a half-wave plate, computed with Falcons.jl.
- Work on asymmetric beams (Hanson et al. 2010, arXiv:1003.0198; FEBeCoP, arXiv:1005.1929; QuickPol, arXiv:1608.08833)
  takes the same statistics from maps or pointing data.
