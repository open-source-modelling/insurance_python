# Nelson-Siegel-Svensson

The Nelson-Siegel-Svensson model fits a smooth yield curve to observed rates.

## Problem

Bond yields are usually observed for only a few maturities, while rates are needed for many more.

## Solution

A common solution is to fit a function to the observed rates and use it to interpolate and extrapolate. The
Nelson-Siegel-Svensson model extends the 4-parameter Nelson-Siegel model to 6 parameters, which lets it fit more of
the curve shapes seen in practice. It gives a smooth, well-behaved forward curve, and its parameters are easy to
interpret: `beta0` is the long-term rate and `beta0 + beta1` the instantaneous short rate.

The rate at maturity $t$ is

$$
r(t) = \beta_0 + \beta_1 \frac{1-e^{-t/\lambda_0}}{t/\lambda_0}
     + \beta_2 \left(\frac{1-e^{-t/\lambda_0}}{t/\lambda_0} - e^{-t/\lambda_0}\right)
     + \beta_3 \left(\frac{1-e^{-t/\lambda_1}}{t/\lambda_1} - e^{-t/\lambda_1}\right)
$$

with the shape parameters `lambda0` and `lambda1` positive. At $t = 0$ the formula is taken as its limit,
$r(0) = \beta_0 + \beta_1$.

[`nss_fit`][insurance_python.nss_fit] finds the parameters with the Nelder-Mead simplex algorithm of SciPy
(Gao and Han, Implementing the Nelder-Mead simplex algorithm with adaptive parameters, Computational Optimization
and Applications 51:1, 2012, pp. 259-277), minimising [`nss_loss`][insurance_python.nss_loss].
[`nss_curve`][insurance_python.nss_curve] then calculates the rates at any maturity.

## Example

Government bonds maturing in 1, 2, 5, 10 and 25 years have yields of 0.39%, 0.61%, 1.66%, 2.58% and 3.32%. The
yields are needed for 1, 2, 5, 10, 25, 30 and 31 years.

```python
import numpy as np
from insurance_python import nss_curve, nss_fit

TimeVec = np.array([1, 2, 5, 10, 25])
YieldVec = np.array([0.0039, 0.0061, 0.0166, 0.0258, 0.0332])

# Initial guess for beta0, beta1, beta2, beta3, lambda0 and lambda1, then the observed data
params = nss_fit(0.1, 0.1, 0.1, 0.1, 1, 1, TimeVec, YieldVec)

TimeResultVec = np.array([1, 2, 5, 10, 25, 30, 31])
print(nss_curve(TimeResultVec, *params).round(4))
```

```text
[0.0039 0.0061 0.0166 0.0258 0.0332 0.0342 0.0343]
```

The script [`examples/nelson_siegel_svensson/main.py`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/nelson_siegel_svensson)
runs the same example.

## References

Bank for International Settlements, [Zero-coupon yield curves: technical documentation](https://www.bis.org/publ/bppdf/bispap25l.pdf), BIS Papers No 25, 2005.

## API

[`nss_curve`][insurance_python.nss_curve], [`nss_fit`][insurance_python.nss_fit] and
[`nss_loss`][insurance_python.nss_loss] in [Yield curves](../api/yield_curves.md).
