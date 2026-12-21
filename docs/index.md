# Actuarial models in Python

`insurance_python` is a collection of models that actuaries and risk managers can use to speed up their work:
yield curve interpolation and extrapolation, short rate and stock price simulation, block bootstrap resampling and
time series analysis. It is maintained by [Open-Source Modelling](https://github.com/open-source-modelling).

```bash
pip install insurance-python
```

The package is published on [PyPI](https://pypi.org/project/insurance-python/).

```python
import numpy as np
from insurance_python import sw_curve

maturities = np.array([1, 2, 3, 5, 10])
rates = np.array([0.01, 0.012, 0.015, 0.018, 0.021])
curve = sw_curve(maturities, rates, np.arange(1, 61), ufr=0.036)  # alpha is calibrated as EIOPA does
```

See [Getting started](getting-started.md) for installation options and the [changelog](changelog.md) for what is new.

## Models

| Model | Description | Source |
|-------|-------------|--------|
| [Smith-Wilson](models/smith_wilson.md) | Interpolation and extrapolation of interest rates. | [EIOPA technical documentation](https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation) |
| [Calibrating alpha](models/calibrate_alpha.md) | Calibration of the Smith-Wilson convergence speed alpha. | [EIOPA technical documentation](https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation) |
| [Nelson-Siegel-Svensson](models/nelson_siegel_svensson.md) | Parametric model of the yield curve. | [BIS paper](https://www.bis.org/publ/bppdf/bispap25l.pdf) |
| [Vasicek one-factor](models/vasicek_one_factor.md) | Mean-reverting model of a short rate. | [Wikipedia](https://en.wikipedia.org/wiki/Vasicek_model) |
| [Vasicek two-factor](models/vasicek_two_factor.md) | Real rate and inflation together, and zero-coupon bond pricing. | [Wikipedia](https://en.wikipedia.org/wiki/Vasicek_model) |
| [Hull-White one-factor](models/hull_white.md) | Short rate model that fits today's term structure. | [Wikipedia](https://en.wikipedia.org/wiki/Hull%E2%80%93White_model) |
| [Dothan one-factor](models/dothan.md) | Lognormal model of the short rate. | [Quant Stack Exchange](https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty) |
| [Black-Scholes](models/black_scholes.md) | Simulation of stock prices. | [Wikipedia](https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model) |
| [Correlated Brownian motion](models/correlated_brownian_motion.md) | Increments of a multi-dimensional correlated Brownian motion. | [Wikipedia](https://en.wikipedia.org/wiki/Brownian_motion) |
| [Stationary bootstrap](models/stationary_bootstrap.md) | Block resampling of dependent time series, with automatic block length. | [Politis and Romano (1994)](https://www.jstor.org/stable/2290993), [Politis and White (2004)](http://public.econ.duke.edu/~ap172/Politis_White_2004.pdf) |
| [Singular spectrum analysis](models/singular_spectrum_analysis.md) | Non-parametric decomposition and forecasting of time series. | [Casalini (2025)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5136637) |

The [API reference](api/index.md) documents every function and class, generated from the docstrings.

New suggestions for algorithms are welcome. If you would like to publish an algorithm you implemented, or help with
the project, contact us at <gregor@osmodelling.com>.
