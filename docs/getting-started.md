# Getting started

## Install

```bash
pip install insurance-python
```

The package needs Python 3.11 or later and installs NumPy, SciPy and pandas. The plotting methods of
[singular spectrum analysis](models/singular_spectrum_analysis.md) also need matplotlib and seaborn, which the
`plot` extra installs:

```bash
pip install "insurance-python[plot]"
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
from insurance_python import sw_calibrate, sw_extrapolate

maturities = np.array([1, 2, 3, 5, 10])
rates = np.array([0.01, 0.012, 0.015, 0.018, 0.021])
b = sw_calibrate(rates, maturities, ufr=0.036, alpha=0.15)
curve = sw_extrapolate(np.arange(1, 61), maturities, b, ufr=0.036, alpha=0.15)
```

Each [model page](index.md#models) explains the method and has a worked example.

## Reproducible simulations

Pass `rng` to make a simulation reproducible without changing NumPy's global random state:

```python
from insurance_python import simulate_vasicek_one_factor

path = simulate_vasicek_one_factor(0.1, 1.0, 0.1, 0.02, 10, 0.5, rng=42)
```

`rng` also takes a `numpy.random.Generator`, so that several calls share one stream of random numbers. See
[Random numbers](api/index.md#random-numbers).

## Examples

The [examples folder](https://github.com/open-source-modelling/insurance_python/tree/main/examples) of the
repository has scripts, notebooks and data that are not part of the installed package. Run a script from the root
of the repository, for example:

```bash
python examples/smith_wilson/main.py
```

## Coming from version 1.0.0

The functions were renamed to snake_case, for example `SWCalibrate` is now `sw_calibrate`. The old names still work,
for example `from insurance_python import SWCalibrate`, but give a `DeprecationWarning` when they are called. The
[changelog](changelog.md) lists every rename.

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve
```
