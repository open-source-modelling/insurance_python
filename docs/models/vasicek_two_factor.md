# Vasicek two-factor model

A two-factor Vasicek model of the nominal interest rate, which adds inflation to the simulation of rates. It has
two sources of randomness, two correlated Brownian motions.

## Problem

A model of the nominal rate should consider both the real rate and inflation. They are correlated, so one
multi-factor model fits better than two independent ones, and there is a large body of literature showing that
both are mean-reverting.

## Solution

The simplest joint model lets the real rate and inflation each follow a
[Vasicek model](https://en.wikipedia.org/wiki/Vasicek_model), driven by a two-dimensional correlated Brownian
motion. [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor] simulates both with their
exact joint transition distribution, so the rates on the time grid have the correct distribution whatever the size
of `dt`. The nominal rate is the real rate plus inflation.

## Parameters

Each process has its own parameters, named with the suffixes `_real` (the real rate) and `_inflation`. All
parameters are keyword-only and have no default values.

| Parameters | Meaning | Allowed values |
|------------|---------|----------------|
| `r0_real`, `r0_inflation` | starting values | any finite number, also negative |
| `a_real`, `a_inflation` | speeds of mean reversion | non-negative; 0 means no mean reversion |
| `b_real`, `b_inflation` | long-term means | any finite number, also negative |
| `sigma_real`, `sigma_inflation` | absolute volatilities, in units of the rate | non-negative |
| `rho` | correlation of the two Brownian motions | between -1 and 1 |
| `T`, `dt` | end of the simulation and time step, in years | positive, and `T` a multiple of `dt` |
| `rng` | source of random numbers (optional) | see [Random numbers](../api/index.md#random-numbers) |
| `n_paths` | number of paths, simulated at once (optional) | None (one path) or a positive integer; see [Many paths](../api/index.md#many-paths) |

Other values, NaN or infinity raise a `ValueError` that names the parameter.
[`ZeroCouponBond.price`][insurance_python.ZeroCouponBond.price] takes the same parameters except `n_paths`, plus
`n_scenarios`.

[`ZeroCouponBond`][insurance_python.ZeroCouponBond] prices a bond paying 1 at maturity by Monte Carlo: it
discounts with the simulated nominal rate in each scenario and averages. It simulates all scenarios in one call
with `n_paths`, so 2,000 scenarios of 10 years with `dt = 0.01` take about 0.2 seconds. The maturity is set when the bond is
created and must be a multiple of `dt` and at most `T`. The integral of the rate uses the trapezoidal rule on
the `dt` grid, so a coarse `dt` biases the price slightly (about 0.4% for a 5-year bond with `dt = 0.5`).

## Example

A real rate of 1.4% and inflation of 6% today, reverting with speeds 0.8 and 1 to 1% and 1.5%, with volatilities
of 5 and 4 percentage points a year and correlation 0.6, simulated for 25 years in half-year steps. The bond
matures in 1 year.

```python
from insurance_python import ZeroCouponBond, simulate_vasicek_two_factor

params = dict(
    r0_real=0.014, r0_inflation=0.06,      # starting real rate and inflation
    a_real=0.8, a_inflation=1.0,           # mean reversion speeds
    b_real=0.01, b_inflation=0.015,        # long-term means
    sigma_real=0.05, sigma_inflation=0.04, # volatilities
    rho=0.6,                               # correlation
    T=25,                                  # years
    dt=0.5,                                # half-year steps
)

simulation = simulate_vasicek_two_factor(**params, rng=1)
print(simulation.head())

bond = ZeroCouponBond(1)
print(round(bond.price(**params, n_scenarios=1000, rng=1), 4))
```

```text
      Real Interest Rate  Nominal Interest Rate
Time                                           
0.0             0.014000               0.074000
0.5             0.022818               0.084558
1.0             0.028285               0.052641
1.5             0.048814               0.089731
2.0             0.020267               0.054202
0.9445
```

The script [`examples/vasicek_two_factor/main.py`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/vasicek_two_factor)
simulates the rates with other parameters, plots them and prices a 1-year bond.

## API

[`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor] in [Short rates](../api/short_rates.md),
[`BrownianMotion`][insurance_python.BrownianMotion] in [Simulation](../api/simulation.md) and
[`ZeroCouponBond`][insurance_python.ZeroCouponBond] in [Pricing](../api/pricing.md).
