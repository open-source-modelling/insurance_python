# Dothan one-factor model

The Dothan model is a simple model of the short rate, which follows a geometric Brownian motion.

## Problem

There are many models for simulating interest rates, and their limitations decide which one fits a task. A good
practice is to start with simple models, and the Dothan model is one of them.

## Solution

The [Dothan one-factor model](https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty)
describes the short rate with one source of uncertainty, a [Brownian motion](https://en.wikipedia.org/wiki/Brownian_motion):

$$
dr_t = \mu\,r_t\,dt + \sigma\,r_t\,dW_t
$$

a [geometric Brownian motion](https://en.wikipedia.org/wiki/Geometric_Brownian_motion), like the stock price in the
[Black-Scholes model](black_scholes.md), where `mu` is the drift rate and `sigma` the relative volatility.
[`simulate_dothan_one_factor`][insurance_python.simulate_dothan_one_factor] simulates it with the exact lognormal
transition, so the simulated rates are always positive. The expected rate is $r_0 e^{\mu t}$.

## Parameters

All parameters are keyword-only and have no default values.

| Parameter | Meaning | Allowed values |
|-----------|---------|----------------|
| `r0` | starting rate | positive: every simulated rate is a multiple of it |
| `mu` | drift rate; negative makes the expected rate fall | any finite number |
| `sigma` | relative volatility: 0.2 is about 20% of the rate a year | non-negative; 0 gives $r_0 e^{\mu t}$ |
| `T`, `dt` | end of the simulation and time step, in years | positive, and `T` a multiple of `dt` |
| `rng` | source of random numbers (optional) | see [Random numbers](../api/index.md#random-numbers) |
| `n_paths` | number of paths, simulated at once (optional) | None (one path) or a positive integer; see [Many paths](../api/index.md#many-paths) |

Other values, NaN or infinity raise a `ValueError` that names the parameter.

Before version 1.1.0 the drift was written $-a$ with `a` described as the market price of risk. `mu = -a` gives the
same paths: `a = 1.0` then is `mu = -1.0` now.

## Example

```python
from insurance_python import simulate_dothan_one_factor

path = simulate_dothan_one_factor(
    r0=0.1,     # starting rate
    mu=-1.0,    # drift rate: the expected rate falls like exp(-t)
    sigma=0.2,  # relative volatility
    T=10,       # years
    dt=0.5,     # half-year steps
    rng=1,
)
print(path.head())
```

```text
      Interest Rate
Time               
0.0        0.100000
0.5        0.063057
1.0        0.042531
1.5        0.026762
2.0        0.013365
```

## API

[`simulate_dothan_one_factor`][insurance_python.simulate_dothan_one_factor] in [Short rates](../api/short_rates.md).
