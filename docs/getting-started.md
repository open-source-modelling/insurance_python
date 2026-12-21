# Getting started

## Install

```bash
pip install insurance-python
```

The package is published on [PyPI](https://pypi.org/project/insurance-python/) as `insurance-python` and imported
as `insurance_python`. It needs Python 3.11 or later and installs NumPy, SciPy and pandas. The plotting methods of
[singular spectrum analysis](models/singular_spectrum_analysis.md) also need matplotlib and seaborn, which the
`plot` extra installs:

```bash
pip install "insurance-python[plot]"
```

To upgrade to the latest release:

```bash
pip install --upgrade insurance-python
```

To work on the code, clone the [repository](https://github.com/open-source-modelling/insurance_python) and install
it in editable mode with the development tools:

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
mypy
```

`pytest` runs the tests, the examples in the docstrings, and the example scripts and notebooks. `ruff check .`
lints the code and `mypy` checks the type hints. GitHub Actions runs the same checks on every pull request.

## First steps

Every function and class is imported from the top of the package:

```python
import numpy as np
from insurance_python import sw_curve

maturities = np.array([1, 2, 3, 5, 10])
rates = np.array([0.01, 0.012, 0.015, 0.018, 0.021])
curve = sw_curve(maturities, rates, np.arange(1, 61), ufr=0.036)  # alpha is calibrated as EIOPA does
```

Each [model page](index.md#models) explains the method and has a worked example.

## Reproducible simulations

Pass `rng` to make a simulation reproducible without changing NumPy's global random state:

```python
from insurance_python import simulate_vasicek_one_factor

path = simulate_vasicek_one_factor(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=10, dt=0.5, rng=42)
```

`rng` also takes a `numpy.random.Generator`, so that several calls share one stream of random numbers. See
[Random numbers](api/index.md#random-numbers).

For Monte Carlo work, `n_paths` simulates many paths in one call, much faster than one call per path:

```python
paths = simulate_vasicek_one_factor(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=10, dt=0.5, rng=42, n_paths=1000)
rates = paths["Interest Rate"]  # one row per time, one column per path
```

See [Many paths](api/index.md#many-paths).

## Examples

The [examples folder](https://github.com/open-source-modelling/insurance_python/tree/main/examples) of the
repository has scripts, notebooks and data that are not part of the installed package. Run a script from the root
of the repository, for example:

```bash
python examples/smith_wilson/main.py
```

## Coming from version 1.0.0

The functions were renamed to snake_case, for example `SWCalibrate` is now `sw_calibrate`, and the old names were
removed. The Smith-Wilson functions also take the maturities before the rates, and the simulators take their model
parameters by name and have no default values (see [Model parameters](api/index.md#model-parameters)). The
[changelog](changelog.md) lists every rename.

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve
```
