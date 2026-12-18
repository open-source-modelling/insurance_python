# Vasicek one-factor model

The Vasicek model simulates a mean-reverting short rate or credit spread. It assumes that the rate follows an
Ornstein-Uhlenbeck process, which over time drifts towards a long-term mean.

## Problem

There are many models for simulating rates and spreads, and their limitations decide which one fits a task. There
are good economic arguments for mean reversion, and a simple model is a good place to start.

## Solution

The [Vasicek one-factor model](https://en.wikipedia.org/wiki/Vasicek_model) describes the rate with one source of
uncertainty, a [Brownian motion](https://en.wikipedia.org/wiki/Brownian_motion):

$$
dr_t = a(b - r_t)\,dt + \sigma\,dW_t
$$

where `a` is the speed of mean reversion, `b` the long-term mean and `sigma` the absolute volatility.
[`simulate_vasicek_one_factor`][insurance_python.simulate_vasicek_one_factor] simulates it with its exact
transition distribution, so the result does not depend on the size of the time step. Because the noise is normal,
the rate can become negative, which may be undesirable for some uses.

## Parameters

All parameters are keyword-only and have no default values.

| Parameter | Meaning | Allowed values |
|-----------|---------|----------------|
| `r0` | starting rate | any finite number, also negative |
| `a` | speed of mean reversion: a gap to `b` shrinks like $e^{-at}$ | non-negative; `a = 0` is a Brownian motion without mean reversion, $r_t = r_0 + \sigma W_t$ |
| `b` | long-term mean | any finite number, also negative |
| `sigma` | absolute volatility, in units of the rate: 0.01 is about 1 percentage point a year | non-negative; 0 gives the deterministic path $b + (r_0 - b)e^{-at}$ |
| `T`, `dt` | end of the simulation and time step, in years | positive, and `T` a multiple of `dt` |
| `rng` | source of random numbers (optional) | see [Random numbers](../api/index.md#random-numbers) |
| `n_paths` | number of paths, simulated at once (optional) | None (one path) or a positive integer; see [Many paths](../api/index.md#many-paths) |

Other values, NaN or infinity raise a `ValueError` that names the parameter. The names and checks are the same as in
the other simulators; see [Model parameters](../api/index.md#model-parameters).

## Example

A rate of 10% today reverts to 10% with speed 1 and a volatility of 2 percentage points a year, simulated for 10
years in half-year steps:

```python
from insurance_python import simulate_vasicek_one_factor

path = simulate_vasicek_one_factor(
    r0=0.1,      # starting rate
    a=1.0,       # speed of mean reversion
    b=0.1,       # long-term mean
    sigma=0.02,  # volatility, about 2 percentage points a year
    T=10,        # years
    dt=0.5,      # half-year steps
    rng=1,
)
print(path.head())
```

```text
      Interest Rate
Time               
0.0        0.100000
0.5        0.103886
1.0        0.111595
1.5        0.110748
2.0        0.091867
```

## Many paths

`n_paths` simulates many paths in one call. Starting at 1%, the rate at time $t$ is normal with mean
$b + (r_0 - b)e^{-at}$ and standard deviation $\sigma\sqrt{(1 - e^{-2at}) / (2a)}$; 10,000 paths reproduce both:

```python
import numpy as np
from insurance_python import simulate_vasicek_one_factor

r0, a, b, sigma = 0.01, 0.5, 0.04, 0.01
paths = simulate_vasicek_one_factor(r0=r0, a=a, b=b, sigma=sigma, T=10, dt=0.25, rng=1, n_paths=10000)
rates = paths["Interest Rate"]        # one row per time, one column per path
print(rates.shape)

t = np.array([1.0, 5.0, 10.0])
simulated = rates.loc[t]
exact_mean = b + (r0 - b) * np.exp(-a * t)
exact_sd = sigma * np.sqrt((1 - np.exp(-2 * a * t)) / (2 * a))
print(np.column_stack([simulated.mean(axis=1), exact_mean, simulated.std(axis=1), exact_sd]).round(4))
```

```text
(41, 10000)
[[0.0218 0.0218 0.008  0.008 ]
 [0.0375 0.0375 0.0098 0.01  ]
 [0.0397 0.0398 0.01   0.01  ]]
```

The columns are the simulated and exact means and the simulated and exact standard deviations at 1, 5 and 10 years.

The script [`examples/vasicek_one_factor/maximum_likelihood_validation.py`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/vasicek_one_factor)
simulates a long path and checks that maximum likelihood estimation recovers the parameters.

## API

[`simulate_vasicek_one_factor`][insurance_python.simulate_vasicek_one_factor] in [Short rates](../api/short_rates.md).
