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

[`ZeroCouponBond`][insurance_python.ZeroCouponBond] prices a bond paying 1 at maturity by Monte Carlo: it
discounts with the simulated nominal rate in each scenario and averages. The maturity is set when the bond is
created and must be a multiple of `dt` and at most `T`. The integral of the rate uses the trapezoidal rule on
the `dt` grid, so a coarse `dt` biases the price slightly (about 0.4% for a 5-year bond with `dt = 0.5`).

## Example

A real rate of 1.4% and inflation of 6% today, reverting with speeds 0.8 and 1 to 1% and 1.5%, with volatilities
of 5 and 4 percentage points a year and correlation 0.6, simulated for 25 years in half-year steps. The bond
matures in 1 year.

```python
from insurance_python import ZeroCouponBond, simulate_vasicek_two_factor

r0 = [0.014, 0.06]    # starting real rate and inflation
a = [0.8, 1]          # mean reversion speeds
b = [0.01, 0.015]     # long-term means
sigma = [0.05, 0.04]  # volatilities
rho = 0.6             # correlation
T = 25                # years
dt = 0.5              # half-year steps

simulation = simulate_vasicek_two_factor(r0, a, b, sigma, rho, T, dt, rng=1)
print(simulation.head())

bond = ZeroCouponBond(1)
print(round(bond.price(r0, a, b, sigma, rho, T, dt, n_scenarios=1000, rng=1), 4))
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
