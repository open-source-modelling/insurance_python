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
  <a href="https://open-source-modelling.github.io/insurance_python/"><img src="https://github.com/open-source-modelling/insurance_python/actions/workflows/docs.yml/badge.svg" alt="Docs"/></a>
  <a href="https://pypi.org/project/insurance-python/"><img src="https://img.shields.io/pypi/v/insurance-python" alt="PyPI version"/></a>
  <a href="https://pypi.org/project/insurance-python/"><img src="https://img.shields.io/pypi/pyversions/insurance-python" alt="Python versions"/></a>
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


[Singular Spectrum analysis]: https://open-source-modelling.github.io/insurance_python/models/singular_spectrum_analysis/
[Paper SSA]:https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5136637
[Quant Exchange]:https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty
[Dothan one factor]: https://open-source-modelling.github.io/insurance_python/models/dothan/
[Wiki Hull White]:https://en.wikipedia.org/wiki/Hull%E2%80%93White_model
[1F Hull White]: https://open-source-modelling.github.io/insurance_python/models/hull_white/
[Smith_Wilson]: https://open-source-modelling.github.io/insurance_python/models/smith_wilson/
[Technical-documentation]: https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
[Stationary_boot_calib]: https://open-source-modelling.github.io/insurance_python/models/stationary_bootstrap/
[Whitepaper-2004]: http://public.econ.duke.edu/~ap172/Politis_White_2004.pdf
[Stationary_bootstrap]: https://open-source-modelling.github.io/insurance_python/models/stationary_bootstrap/
[Politis-Romano-1994]: https://www.jstor.org/stable/2290993
[Calibration_of_alpha]: https://open-source-modelling.github.io/insurance_python/models/calibrate_alpha/
[Correlated Brownian]: https://open-source-modelling.github.io/insurance_python/models/correlated_brownian_motion/
[Wiki Brownian motion]: https://en.wikipedia.org/wiki/Brownian_motion
[Nel_Si_Svensson]: https://open-source-modelling.github.io/insurance_python/models/nelson_siegel_svensson/
[BIS whitepaper]: https://www.bis.org/publ/bppdf/bispap25l.pdf
[Black_Scholes]: https://open-source-modelling.github.io/insurance_python/models/black_scholes/
[Wiki Black&Scholes]: https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model
[Vasicek one factor]: https://open-source-modelling.github.io/insurance_python/models/vasicek_one_factor/
[Wiki Vasicek]: https://en.wikipedia.org/wiki/Vasicek_model
[Vasicek two factor]: https://open-source-modelling.github.io/insurance_python/models/vasicek_two_factor/

## Getting started

The models are published on [PyPI](https://pypi.org/project/insurance-python/) as `insurance-python` and imported as `insurance_python`. Install the latest release with pip (it needs Python 3.11 or later):

```bash
pip install insurance-python
```

The plotting functions of singular spectrum analysis also need matplotlib and seaborn, which the `plot` extra installs with `pip install "insurance-python[plot]"`. To upgrade an existing installation, run `pip install --upgrade insurance-python`.

The package includes:

- **Yield curves:** Smith-Wilson (with the calibration of alpha) and Nelson-Siegel-Svensson.
- **Short-rate models:** Vasicek one-factor and two-factor, Hull-White one-factor and Dothan one-factor.
- **Simulation:** Black-Scholes and correlated Brownian motion.
- **Resampling:** the stationary bootstrap, with automatic calibration of the block length.
- **Time series:** singular spectrum analysis.

After installing, import it:

```python
import numpy as np
from insurance_python import sw_curve

maturities = np.array([1, 2, 3, 5, 10])
rates = np.array([0.01, 0.012, 0.015, 0.018, 0.021])
curve = sw_curve(maturities, rates, np.arange(1, 61), ufr=0.036)  # alpha is calibrated as EIOPA does
```

## Documentation

The documentation is published at [open-source-modelling.github.io/insurance_python](https://open-source-modelling.github.io/insurance_python/). Each algorithm in the table above links to its page, which explains the method and has a worked example, and the [API reference](https://open-source-modelling.github.io/insurance_python/api/) is generated from the docstrings in the code. The site is built from the [docs](https://github.com/open-source-modelling/insurance_python/tree/main/docs) folder; to build it on your computer, install the `docs` extra and start a local server from the root of the repository:

```bash
pip install -e ".[docs]"
mkdocs serve
```

The functions were renamed to snake_case (for example `SWCalibrate` is now `sw_calibrate`). The old names were removed, so code written for version 1.0.0 needs the new names. The [changelog](https://github.com/open-source-modelling/insurance_python/blob/main/CHANGELOG.md) lists every rename.

The [examples](https://github.com/open-source-modelling/insurance_python/tree/main/examples) folder has scripts, notebooks and data that use the package. Clone the repository, install it with `pip install -e ".[plot]"` and run a script from the root of the repository, for example `python examples/smith_wilson/main.py`.

## Development

To run the tests, install the development requirements with `pip install -r requirements-dev.txt` (this installs the package in editable mode with `pytest`, `ruff` and `mypy`) and run `pytest` from the root of the repository. It runs the tests, the examples in the docstrings, and the example scripts and notebooks. `ruff check .` lints the code and `mypy` checks the type hints.

GitHub Actions runs the same checks on every pull request: the tests on Linux and Windows with Python 3.11 to 3.14 and with the lowest supported versions of NumPy, SciPy and pandas, ruff and mypy, and a build of the package. The documentation site is published from the main branch.

<b> New suggestions for algorithms are welcome. </b>

<b> If anybody is interested in publishing an algorithm they implemented, or help with the project, contact us and we will make it happen. </b>

Queries and suggestions; gregor@osmodelling.com
