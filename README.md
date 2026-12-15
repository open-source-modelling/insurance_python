<div align="center">
  <a href="https://github.com/open-source-modelling" target="_blank">
    <picture>
      <img src="https://raw.githubusercontent.com/open-source-modelling/insurance_python/main/images/OSM_logo.jpeg" width=280 alt="Logo"/>
    </picture>
  </a>
</div>

<h1 align="center" style="border-botom: none">
  <b>
    🐍 Actuarial models in Python 🐍     
  </b>
</h1>

</br>

<p align="center">
  Collection of useful models that actuaries can use to speed up their tasks. 
</p>

<p align="center">
  <a href="https://github.com/open-source-modelling/insurance_python/actions/workflows/tests.yml"><img src="https://github.com/open-source-modelling/insurance_python/actions/workflows/tests.yml/badge.svg" alt="Tests"/></a>
</p>


## Algorithms available

| Algorithm                | Source                              | Description                                                                   |
| -------------------------| ----------------------------------- | ----------------------------------------------------------------------------- |
| [Smith_Wilson]           | [Technical-documentation]           | Interpolation and extrapolation of missing interest rates.                    |
| [Stationary_boot_calib]  | [Whitepaper-2004]                   | Automatic calibration of the stationary bootstrap algorithm.                  |
| [Stationary_bootstrap]   | [Politis-Romano-1994]               | Resampling procedure for weakly dependent stationary observations.            |
| [Calibration_of_alpha]   | [Technical-documentation]           | Calibration of the Smith & Wilson's alpha parameter.                          |
| [Correlated Brownian]    | [Wiki Brownian motion]              | Simple function to generate correlated Brownian motion in multiple dimensions.|
| [Nel_Si_Svensson]        | [BIS whitepaper]                    | Nelson-Siegel-Svensson model for approximating the yield curve.               |
| [Black_Scholes]          | [Wiki Black&Scholes]                | Black&Scholes model for simulating stock prices.                              |
| [Vasicek one factor]     | [Wiki Vasicek]                      | Vasicek model for modelling the evolution of interest rates.                  |
| [Vasicek two factor]     | [Wiki Vasicek]                      | Vasicek model for modelling the evolution of a pair of interest rates.        |
| [1F Hull White]          | [Wiki Hull White]                   | One factor Hull White model of short rates.                                   |
| [Dothan one factor]      | [Quant Exchange]                    | One factor Dothan model of short rates.                                       |
| [Singular Spectrum analysis]      | [Paper SSA]                | Non-parametric technique used for time series analysis and forecasting.       |


[Singular Spectrum analysis]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/singular_spectrum_analysis.md
[Paper SSA]:https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5136637
[Quant Exchange]:https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty
[Dothan one factor]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/dothan.md
[Wiki Hull White]:https://en.wikipedia.org/wiki/Hull%E2%80%93White_model
[1F Hull White]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/hull_white.md
[Smith_Wilson]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/smith_wilson.md
[Technical-documentation]: https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
[Stationary_boot_calib]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/stationary_bootstrap.md
[Whitepaper-2004]: http://public.econ.duke.edu/~ap172/Politis_White_2004.pdf
[Stationary_bootstrap]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/stationary_bootstrap.md
[Politis-Romano-1994]: https://www.jstor.org/stable/2290993
[Calibration_of_alpha]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/calibrate_alpha.md
[Correlated Brownian]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/correlated_brownian_motion.md
[Wiki Brownian motion]: https://en.wikipedia.org/wiki/Brownian_motion
[Nel_Si_Svensson]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/nelson_siegel_svensson.md
[BIS whitepaper]: https://www.bis.org/publ/bppdf/bispap25l.pdf
[Black_Scholes]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/black_scholes.md
[Wiki Black&Scholes]: https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model
[Vasicek one factor]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/vasicek_one_factor.md
[Wiki Vasicek]: https://en.wikipedia.org/wiki/Vasicek_model
[Vasicek two factor]: https://github.com/open-source-modelling/insurance_python/blob/main/docs/models/vasicek_two_factor.md

## Getting started

The models are an installable Python package, `insurance_python`. Install it from the root of the repository with `pip install -e ".[plot]"` (the `plot` extra adds matplotlib and seaborn, which only the plotting functions of singular spectrum analysis need), then import it:

```python
import numpy as np
from insurance_python import sw_calibrate, sw_extrapolate

maturities = np.array([1, 2, 3, 5, 10])
rates = np.array([0.01, 0.012, 0.015, 0.018, 0.021])
b = sw_calibrate(rates, maturities, ufr=0.036, alpha=0.15)
curve = sw_extrapolate(np.arange(1, 61), maturities, b, ufr=0.036, alpha=0.15)
```

## Documentation

Each algorithm in the table above links to its page in the [docs](https://github.com/open-source-modelling/insurance_python/tree/main/docs) folder, which explains the method and has a worked example. The [API reference](https://github.com/open-source-modelling/insurance_python/blob/main/docs/api/index.md) is generated from the docstrings in the code. To read the documentation as a website, install the `docs` extra and start a local server from the root of the repository:

```bash
pip install -e ".[docs]"
mkdocs serve
```

The functions were renamed to snake_case (for example `SWCalibrate` is now `sw_calibrate`). The old names still work, for example `from insurance_python import SWCalibrate`, but give a `DeprecationWarning`. The [changelog](https://github.com/open-source-modelling/insurance_python/blob/main/CHANGELOG.md) lists every rename.

The [examples](https://github.com/open-source-modelling/insurance_python/tree/main/examples) folder has scripts, notebooks and data that use the package. Run a script from the root of the repository, for example `python examples/smith_wilson/main.py`.

## Development

To run the tests, install the development requirements with `pip install -r requirements-dev.txt` (this installs the package in editable mode with `pytest`) and run `pytest` from the root of the repository. It runs the tests, the examples in the docstrings, and the example scripts and notebooks.

<b> New suggestions for algorithms are welcome. </b>

<b> If anybody is interested in publishing an algorithm they implemented, or help with the project, contact us and we will make it happen. </b>

Queries and suggestions; gregor@osmodelling.com
