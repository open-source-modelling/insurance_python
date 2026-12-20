# Calibrating alpha

Before the [Smith-Wilson algorithm](smith_wilson.md) can be used, its convergence speed alpha must be chosen,
mainly so that the extrapolated curve has the desired long-term behaviour. This page uses the bisection method to
find the alpha that EIOPA would choose. It is based on the
[EIOPA technical documentation](https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation)
and the [bisection method](https://en.wikipedia.org/wiki/Bisection_method).

## Problem

The convergence gap g(alpha) is the distance, at the convergence point, between the forward rate of the
extrapolated curve and the ultimate forward rate, both continuously compounded (paragraph 160). The convergence
point is max(LLP + 40, 60) years, where LLP is the last liquid point, the longest observed maturity. EIOPA uses
the lowest alpha, and at least 0.05, for which the gap is within a tolerance tau of 1 basis point (paragraphs 123
and 161).

## Solution

The problem becomes finding the root of g(alpha) - tau, which the bisection method solves.

- [`alpha_gap`][insurance_python.alpha_gap] returns g(alpha) - tau. Zero or below means that alpha meets the
  tolerance.
- [`calibrate_alpha`][insurance_python.calibrate_alpha] searches an interval for the lowest alpha that meets the
  tolerance. If the lower bound already meets it, the lower bound is returned. If no alpha in the interval meets it,
  a `ValueError` is raised, and if the bisection does not converge within the maximum number of steps, a
  `RuntimeError`.

The search interval defaults to `alpha_min=0.05`, EIOPA's lower bound, and `alpha_max=0.5`. The tolerance `tau`
defaults to 1 basis point. All the settings are keyword arguments, for example
`calibrate_alpha(maturities, rates, ufr=0.04, alpha_max=0.8, tau=0.00005)`.

## Example

```python
import numpy as np
from insurance_python import alpha_gap, calibrate_alpha

maturities = np.array([1, 2, 4, 5, 6, 7])
rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
ufr = 0.04

# Gap minus tau for alpha = 0.15: a negative value means alpha = 0.15 meets the tolerance.
# tau defaults to 0.0001, the tolerance of 1 basis point used by EIOPA
print(f"alpha_gap for alpha = 0.15: {alpha_gap(maturities, rates, ufr=ufr, alpha=0.15):.6e}")

# The lowest alpha in [0.05, 0.5] that meets the tolerance (the default search interval)
print(f"Optimal alpha: {calibrate_alpha(maturities, rates, ufr=ufr):.6f}")
```

```text
alpha_gap for alpha = 0.15: -8.544212e-05
Optimal alpha: 0.115498
```

The last digits can differ slightly between computers. Here the convergence point is max(7 + 40, 60) = 60 years.
For alpha = 0.15 the gap is 0.0001 - 0.0000854 = 0.0000146, so the forward rate at 60 years is 0.15 basis points
from the ufr, well within 1 basis point. The gap gets smaller as alpha grows, so every alpha from 0.1155 upwards
meets the tolerance and every smaller one does not.

| alpha  | Gap at 60 years | `alpha_gap` (gap - tau) | Meets the 1 bp tolerance? |
|--------|-----------------|-------------------------|---------------------------|
| 0.05   | 61.7 bp         | +0.0061                 | No                        |
| 0.10   | 2.4 bp          | +0.00014                | No                        |
| 0.1155 | 1.0 bp          | 0                       | Yes: the optimal alpha    |
| 0.15   | 0.15 bp         | -0.0000854              | Yes                       |

## API

[`alpha_gap`][insurance_python.alpha_gap] and [`calibrate_alpha`][insurance_python.calibrate_alpha] in
[Yield curves](../api/yield_curves.md).
