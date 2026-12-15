# Smith-Wilson

The Smith-Wilson algorithm interpolates and extrapolates interest rate curves. EIOPA uses it to derive the
risk-free rates for Solvency II. This implementation follows Section 7 of the
[technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure](https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation)
(EIOPA-BoS-22-409, September 2022), and its names follow that document.

## Problem

Market expectations of future rates are read from fixed income instruments, such as government or corporate
bonds, that mature in the future. In practice the maturities that are observable (and liquid) rarely cover all
the maturities that are needed.

## Solution

The algorithm takes the available market information, two parameters for the long-term behaviour of the curve,
and the maturities at which rates are needed.

- **Market information:** the rates of zero-coupon bonds and their maturities.
- **Ultimate forward rate** `ufr`: the rate to which the forward curve converges as the maturity grows.
- **Convergence speed** `alpha`: how fast the curve converges to the ufr after the last liquid point (the
  longest observed maturity). [Calibrating alpha](calibrate_alpha.md) shows how to choose it.
- **Target maturities**: the maturities at which rates are needed. They must be non-negative; at maturity 0 the
  algorithm returns the limit of the rates as the maturity goes to 0.

The calculation has two steps:

1. [`sw_calibrate`][insurance_python.sw_calibrate] calibrates the kernel functions to the market data and
   returns a calibration vector `b`.
2. [`sw_extrapolate`][insurance_python.sw_extrapolate] uses `b` to calculate the rates at the target
   maturities.

[`wilson_kernel`][insurance_python.wilson_kernel] is the Wilson function that both steps use. The
implementation assumes that the observed rates are zero-coupon rates.

## Example

Six zero-coupon bonds mature in 1, 2, 4, 5, 6 and 7 years, with rates of 1%, 2%, 3%, 3.2%, 3.5% and 4%. The
rates are needed for maturities from 1 to 10, 15 and 20 years, with alpha = 0.15 and an ultimate forward rate
of 4%.

```python
import numpy as np
from insurance_python import sw_calibrate, sw_extrapolate

r_Obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])  # observed zero-coupon rates
M_Obs = np.array([1, 2, 4, 5, 6, 7])                       # their maturities
ufr = 0.04                                                 # ultimate forward rate
alpha = 0.15                                               # convergence speed
M_Target = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20])

b = sw_calibrate(r_Obs, M_Obs, ufr, alpha)
r_Target = sw_extrapolate(M_Target, M_Obs, b, ufr, alpha)
print(r_Target.round(4))
```

```text
[0.01   0.02   0.0264 0.03   0.032  0.035  0.04   0.044  0.0467 0.0485
 0.0514 0.0507]
```

The script [`examples/smith_wilson/main.py`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/smith_wilson)
reproduces an example from EIOPA's Excel tool (Smith-Wilson Risk-Free Interest Rate Extrapolation Tool
27102015.xlsb): rates for maturities 1 to 20 years, extrapolated to 65 years. The folder also has the Excel file.

## Notes

To extrapolate the curve it is enough to know alpha, the ufr, the maturities used for calibration and the vector
`Q b`. EIOPA publishes its monthly risk-free rates in this form; see the
[EIOPA risk-free rate pages](https://www.eiopa.europa.eu/tools-and-data/) and the notebook at
<https://github.com/open-source-modelling/EIOPA_Smith_Wilson_test>.

## API

[`wilson_kernel`][insurance_python.wilson_kernel], [`sw_calibrate`][insurance_python.sw_calibrate] and
[`sw_extrapolate`][insurance_python.sw_extrapolate] in [Yield curves](../api/yield_curves.md).
