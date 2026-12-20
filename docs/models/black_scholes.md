# Black-Scholes model

The Black-Scholes model is one of the oldest models of stock prices.

## Problem

Modelling the stock market is a well-researched field, with many models that each have advantages and drawbacks.

## Solution

One of the oldest and simplest is the [Black-Scholes-Merton model](https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model),
in which the price follows a geometric Brownian motion:

$$
dS_t = \mu\,S_t\,dt + \sigma\,S_t\,dW_t
$$

[`simulate_black_scholes`][insurance_python.simulate_black_scholes] simulates a path of the price exactly.

## Parameters

All parameters are keyword-only and have no default values.

| Parameter | Meaning | Allowed values |
|-----------|---------|----------------|
| `S0` | price today | positive |
| `mu` | drift rate, for example the risk-free rate under the risk-neutral measure | any finite number |
| `sigma` | volatility of the returns | non-negative; 0 gives $S_0 e^{\mu t}$ |
| `T`, `dt` | end of the simulation and time step, in years | positive, and `T` a multiple of `dt` |
| `rng` | source of random numbers (optional) | see [Random numbers](../api/index.md#random-numbers) |
| `n_paths` | number of paths, simulated at once (optional) | None (one path) or a positive integer; see [Many paths](../api/index.md#many-paths) |

Other values, NaN or infinity raise a `ValueError` that names the parameter.

## Example

A stock worth 100 today, with drift 5% and volatility 30%, simulated for 10 years in half-year steps:

```python
from insurance_python import simulate_black_scholes

S0 = 100     # price today
mu = 0.05    # drift
sigma = 0.3  # volatility
T = 10       # years
dt = 0.5     # half-year steps

print(simulate_black_scholes(S0=S0, mu=mu, sigma=sigma, T=T, dt=dt, rng=1).head())
```

```text
           Price
Time
0.0   100.000000
0.5   107.875703
1.0   128.736952
1.5   138.430374
2.0   105.259222
```

## Risk-neutral test

Economic scenario generators are often checked with a martingale test: under the risk-neutral measure, with the
drift equal to the risk-free rate, the discounted expected price equals today's price. `n_paths` simulates all
scenarios in one call.

```python
import numpy as np
from insurance_python import simulate_black_scholes

S0, mu, sigma, T, dt = 100, 0.05, 0.3, 10, 0.5
n_scenarios = 20000

paths = simulate_black_scholes(S0=S0, mu=mu, sigma=sigma, T=T, dt=dt, rng=1, n_paths=n_scenarios)
final_prices = paths["Price"].iloc[-1]  # the price at T in each scenario
print(round(final_prices.mean() / np.exp(mu * T), 1))  # discounted mean, close to S0 = 100
```

```text
98.6
```

The result approaches 100 as the number of scenarios grows; with 20,000 scenarios its standard error is about 0.9.

## API

[`simulate_black_scholes`][insurance_python.simulate_black_scholes] in [Simulation](../api/simulation.md).
