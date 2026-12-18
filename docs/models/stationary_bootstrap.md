# Stationary bootstrap

A block resampling method for weakly dependent stationary time series, from the 1994 paper by
[Politis and Romano](https://www.jstor.org/stable/2290993), with the automatic choice of its block length by
[Politis and White (2004)](http://public.econ.duke.edu/~ap172/Politis_White_2004.pdf).

## Problem

Bootstrapping is a powerful and easy way to generate scenarios or empirical distributions without a parametric
model. In its simplest form, however, it assumes that observations are independent, which is often not the case.
Interest rates over business cycles are one example: the cycles make the series weakly dependent over time. Block
resampling keeps this dependence.

## Solution

The stationary bootstrap resamples blocks of random length instead of a fixed length. The user sets only the mean
block length `m`, so shorter and longer blocks also appear. The algorithm picks a random starting point and, at
each step, either extends the block by one observation or, with probability `1 / m`, starts a new block at a
new random point. See [`stationary_bootstrap`][insurance_python.stationary_bootstrap].

Choosing `m` by hand is time-consuming and subjective.
[`optimal_block_length`][insurance_python.optimal_block_length] estimates it from the data with the method of
Politis and White (2004), based on spectral estimation with the flat-top lag windows of Politis and Romano (1995).

- The series needs at least 12 elements; shorter series raise a `ValueError`.
- The result is a positive real number of at most ceil(min(3 sqrt(n), n / 3)), where n is the length of the series.
  It does not need to be an integer. For weakly dependent data it can be below 1; the stationary bootstrap treats
  such values like 1, a new block at every step (the ordinary bootstrap).

## Example

Resample a series of 12 observations with a mean block length estimated from the data:

```python
import numpy as np
from insurance_python import optimal_block_length, stationary_bootstrap

data = np.array([0.4, 0.2, 0.1, 0.4, 0.3, 0.1, 0.3, 0.4, 0.2, 0.5, 0.1, 0.2])

m = optimal_block_length(data)  # mean block length estimated from the data
print(m)

sample = stationary_bootstrap(data, m, 12, rng=1)
print(sample)
```

```text
4.0
[0.3 0.3 0.4 0.2 0.5 0.1 0.2 0.4 0.1 0.2 0.4 0.2]
```

`data` can also be a list, a tuple, a pandas Series or a single-column DataFrame; the result is a NumPy array.

The notebook [`examples/stationary_bootstrap/Stationary Bootstrap Italian Swap Example.ipynb`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/stationary_bootstrap)
applies both functions to Italian swap rates.

## References

- Dimitris N. Politis and Joseph P. Romano (1994), The Stationary Bootstrap, Journal of the American Statistical
  Association, 89:428, 1303-1313.
- Dimitris N. Politis and Halbert White (2004), Automatic Block-Length Selection for the Dependent Bootstrap,
  Econometric Reviews, 23:1, 53-70.

## API

[`stationary_bootstrap`][insurance_python.stationary_bootstrap] and
[`optimal_block_length`][insurance_python.optimal_block_length] in [Resampling](../api/resampling.md).
