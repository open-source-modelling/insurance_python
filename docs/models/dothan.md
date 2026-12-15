# Dothan one-factor model

The Dothan model is a simple model of the short rate, which follows a geometric Brownian motion.

## Problem

There are many models for simulating interest rates, and their limitations decide which one fits a task. A good
practice is to start with simple models, and the Dothan model is one of them.

## Solution

The [Dothan one-factor model](https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty)
describes the short rate with one source of uncertainty, a [Brownian motion](https://en.wikipedia.org/wiki/Brownian_motion):

$$
dr_t = -a\,r_t\,dt + \sigma\,r_t\,dW_t
$$

a [geometric Brownian motion](https://en.wikipedia.org/wiki/Geometric_Brownian_motion), where `a` is the market
price of risk and `sigma` the volatility. [`simulate_dothan_one_factor`][insurance_python.simulate_dothan_one_factor]
simulates it with the exact lognormal transition, so the simulated rates are always positive.

## Example

```python
from insurance_python import simulate_dothan_one_factor

r0 = 0.1     # starting rate
a = 1.0      # market price of risk
sigma = 0.2  # volatility
T = 10       # years
dt = 0.5     # half-year steps

print(simulate_dothan_one_factor(r0, a, sigma, T, dt, rng=1).head())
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
