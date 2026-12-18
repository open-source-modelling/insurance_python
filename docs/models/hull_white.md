# Hull-White one-factor model

## Problem

Simulating the evolution of interest rates is a common task, for example to value derivatives or manage risk.
It is usually done with a term structure model of the forward rates or of the short rate.

## Solution

The [Hull-White model](https://en.wikipedia.org/wiki/Hull%E2%80%93White_model) is a popular choice. It extends the
Vasicek model so that it reproduces today's term structure exactly, which gives arbitrage-free curves consistent
with the market. It does this by letting the parameter theta, constant in the Vasicek model, vary in time:

$$
dr_t = (\theta(t) - a\,r_t)\,dt + \sigma\,dW_t
$$

$\theta(t)$ is set by today's forward curve (its level and slope) and by `a` and `sigma`.
[`simulate_hull_white_one_factor`][insurance_python.simulate_hull_white_one_factor] simulates the short rate as
$r(t) = x(t) + \alpha(t)$, where $dx = -a\,x\,dt + \sigma\,dW$ starts at $x(0) = 0$ and is sampled exactly at
the requested times, and

$$
\alpha(t) = f(0,t) + \frac{\sigma^2}{2a^2}\left(1 - e^{-at}\right)^2
$$

(Brigo and Mercurio, Interest Rate Models, section 3.3).

## Parameters

| Parameter | Meaning | Allowed values |
|-----------|---------|----------------|
| `t` | times in years from today at which the rate is simulated, first argument | non-negative, strictly increasing |
| `f` | today's instantaneous forward rates $f(0, t)$ at those times, second argument | finite numbers, one per time |
| `a` | speed of mean reversion, keyword-only | positive; `a = 0` is a different model (Ho-Lee) |
| `sigma` | absolute volatility, in units of the rate, keyword-only | non-negative; 0 gives the forward curve |
| `rng` | source of random numbers (optional) | see [Random numbers](../api/index.md#random-numbers) |
| `n_paths` | number of paths, simulated at once (optional) | None (one path) or a positive integer; see [Many paths](../api/index.md#many-paths) |

`a` and `sigma` have no default values. Other values, NaN or infinity raise a `ValueError` that names the parameter.

Today's short rate is not an input: in the Hull-White model it equals the instantaneous forward rate for maturity 0,
$f(0,0)$, which is the first element of `f` when the times start at 0. Any other starting value would make the
model miss today's term structure.

## Example

A flat forward curve of 3%, volatility of 1 percentage point a year and `a = 0.04`, simulated for 10 years in
annual steps. The simulated rates then grow a bank account that starts at 1.

```python
import numpy as np
from insurance_python import simulate_hull_white_one_factor

time = np.arange(0, 11)       # today and the next 10 years
forwards = np.full(11, 0.03)  # flat forward curve of 3%, so today's short rate is 3%
sigma = 0.01                  # absolute volatility, about 1 percentage point a year
a = 0.04                      # speed of mean reversion

out = simulate_hull_white_one_factor(time, forwards, a=a, sigma=sigma, rng=1)

# A bank account that starts at 1 and earns the simulated short rate (the rate at the start of each year)
bank_account = np.insert(np.exp(np.cumsum(out["Interest Rate"].values[:-1] * np.diff(time))), 0, 1)
print(bank_account.round(4))
```

```text
[1.     1.0305 1.0705 1.1155 1.1473 1.1911 1.242  1.2883 1.3442 1.4077
 1.4784]
```

## API

[`simulate_hull_white_one_factor`][insurance_python.simulate_hull_white_one_factor] in [Short rates](../api/short_rates.md).
