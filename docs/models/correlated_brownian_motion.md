# Correlated Brownian motion

Samples increments of a multi-dimensional Brownian motion with given means and variance-covariance matrix.

## Problem

Multi-factor models often need correlated sources of noise. A common choice is a multi-dimensional Brownian motion.

## Solution

The algorithm uses two properties of Brownian motion:

- its increments are normally distributed, and
- if $z$ holds the increments of n independent standard Brownian motions, $Y = \mu + L z$ is distributed as
  $N(\mu, E)$, where $\mu$ is the vector of means and $L$ the square root of the variance-covariance
  matrix $E$.

[`correlated_brownian_motion`][insurance_python.correlated_brownian_motion] calculates $L$ with the Cholesky
decomposition. It returns one row per sample and one column per Brownian motion.

## Example

Two Brownian motions with means 1 and 0, variances 1.5 and 2 and covariance 0.8 (a correlation of
0.8 / sqrt(1.5 x 2), about 0.46), with 480 samples:

```python
import numpy as np
from insurance_python import correlated_brownian_motion

mu = [1, 0]
E = np.array([[1.5, 0.8], [0.8, 2]])  # variances 1.5 and 2, covariance 0.8
out = correlated_brownian_motion(mu, E, 480, rng=1)

print(out[:3])                  # the first 3 of the 480 samples
print(np.cov(out.T).round(2))   # sample covariance, which approaches E as the sample grows
```

```text
[[ 1.42325247  1.25631152]
 [ 1.40470111 -1.41874321]
 [ 2.10882995  1.15127514]]
[[1.4  0.67]
 [0.67 1.91]]
```

## API

[`correlated_brownian_motion`][insurance_python.correlated_brownian_motion] in [Simulation](../api/simulation.md).
