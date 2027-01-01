# Full-sky reconstruction noise

The formulas behind `augr.delensing.compute_n0_*` on the full sky, and why the TE estimator differs from plancklens.

## General form

For a pair of fields `X, Y` the minimum-variance estimator of Okamoto & Hu 2003 has noise

    1 / N_0(L) = 1/(2L+1) · Σ_{l₁ l₂} |f^XY(l₁, l₂, L)|² × filter(l₁, l₂)

The response `f` is built from unlensed spectra and the geometric factor

    ₛF_{l₁ L l₂} = [L(L+1) + l₂(l₂+1) − l₁(l₁+1)] · sqrt[(2L+1)(2l₁+1)(2l₂+1)/(16π)] · (l₁ L l₂; s 0 −s)

with `s = 0` for temperature and `s = 2` for polarization (their Eq. 14 and Table I). In the table, the `F` that multiplies
`C(l₂)` is `ₛF_{l₁ L l₂}` and the one that multiplies `C(l₁)` is `ₛF_{l₂ L l₁}`. TT and EE carry a factor 1/2 in the filter.

| estimator | response | parity of l₁ + l₂ + L |
|---|---|---|
| TT | `C^TT(l₁) ₀F + C^TT(l₂) ₀F` | even |
| EE | `C^EE(l₁) ₂F + C^EE(l₂) ₂F` | even |
| TE | `C^TE(l₁) ₂F + C^TE(l₂) ₀F` | even |
| TB | `C^TE(l₁) ₂F` | odd |
| EB | `C^EE(l₁) ₂F − C^BB(l₂) ₂F` | odd |

The unlensed `C^BB` is zero. In TE the spin-2 factor does not vanish for odd `l₁ + l₂ + L`, so the code applies the
parity explicitly, and the two terms are added before squaring: their cross term matters at low L.

`(l₁ l₂ L; 0 0 0)` and `(l₁ l₂ L; 0 ∓2 ±2)` come from closed forms or from the recursion of Schulten & Gordon (1975,
Eq. 5). In the recursion the term in m₃ enters with a minus sign. It vanishes for m₃ = 0, so only tests with m₃ ≠ 0
can catch an error there (`tests/test_wigner.py`).

## Agreement with plancklens

TT, EE, EB and TB agree to about 1e-6 for L = 10 to 2000, and to 1e-4 above, where both codes truncate the sums. The
tests require 1e-3.

## TE

augr and plancklens define the TE estimator differently:

- **Filter.** augr's default, `te_filter="ho02_exact"`, is the minimum-variance filter of Hu & Okamoto 2002, Eq. 13,
  which contains the TE spectrum. plancklens leaves it out, as does augr's `"strict_diagonal"`.
- **Symmetrization.** plancklens's `p_te` is the sum of the estimators with T and E exchanged. Its variance contains
  their covariance, which the single form in augr does not.

With the default filter augr's noise is 0 to 2.35% below plancklens's for L = 10 to 1800, as a minimum-variance filter's
must be. With `"strict_diagonal"` the difference reaches 5.4% and has both signs. Near L = 1850 the TE spectrum crosses
zero, the response nearly vanishes, and relative differences grow to 10-20%; the test stops at L = 1800.

The consequence is small. TE carries 1 to 2% of the combined weight at the noise of a satellite, so even 5% in TE
changes the combined noise by less than 0.1%.

## References

- Hu & Okamoto 2002, arXiv:astro-ph/0111606
- Okamoto & Hu 2003, arXiv:astro-ph/0301031
- Schulten & Gordon 1975, J. Math. Phys. 16, 1961
