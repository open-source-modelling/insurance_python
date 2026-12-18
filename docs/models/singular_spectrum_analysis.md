# Singular spectrum analysis

A non-parametric, automated algorithm for the analysis and forecasting of time series, based on, among others,
Casalini, [Singular Spectrum Analysis: Back to basics](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5136637)
(February 2025).

## Overview

Singular spectrum analysis (SSA) decomposes a series into a small number of interpretable components, such as a
slowly varying trend, oscillations and structureless noise, with minimal assumptions about the form of the model.
Basic SSA has four steps:

1. Embedding: the series is arranged into a trajectory (Hankel) matrix of lagged copies of itself.
2. Singular value decomposition of the trajectory matrix into eigen-triples.
3. Grouping of the eigen-triples into components such as trend, oscillations and noise.
4. Diagonal averaging (hankelization), which turns each group back into a series.

The [`SSA`][insurance_python.SSA] class runs the first two steps when it is created. Its methods reconstruct the
signal, forecast it with bootstrap confidence intervals, and help choose the number of eigen-triples and lags by
cross-validation. The methods compute without plotting by default; pass `plot=True` to also draw a figure.
No method calls `matplotlib.pyplot.show()`, so a script calls it once at the end, while a notebook shows the
figures by itself. Plotting needs the `plot` extra: `pip install insurance-python[plot]`.

| Method | What it does |
|--------|--------------|
| `reconstruction(r0)` | the signal from the chosen eigen-triples |
| `forecast(r0, M, n_samples)` | the forecast `M` periods ahead, with bootstrap intervals, as an [`SSAForecast`][insurance_python.SSAForecast] |
| `grouping(G)` | the components for a grouping of the eigen-triples |
| `wcorrelation(G)` | the w-correlation of the components, to check that they are separable |
| `plot_singular_values(n_values, kind)` | the singular values and their share of the variance |
| `plot_eigenvectors(G)` | pairs of eigenvectors, to find oscillations |
| `crossval_r0()`, `crossval_lags(r0)` | the number of eigen-triples, or of lags, by cross-validation |
| `backtest(r0, in_sample_share)` | out-of-sample errors of the forecast |
| `bootstrap(r, m)` | bootstrap copies of the series, from which `forecast` draws its intervals |

The attributes `data`, `N`, `mean`, `L`, `H`, `singular_values`, `U` and `V` hold the series and its decomposition.

## Example

A trend plus a 12-month cycle with noise, reconstructed from the 3 leading eigen-triples and forecast 12 periods
ahead:

```python
import numpy as np
from insurance_python import SSA

t = np.arange(120)
x = t / 40 + np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 0.2, t.size)

ssa = SSA(x, 36, rng=1)
trend_and_cycle = ssa.reconstruction(3)        # signal from the 3 leading eigen-triples, shape (120,)
result = ssa.forecast(3, 12, n_samples=200)     # 12 periods ahead, with bootstrap intervals
print(result.forecast.round(2))                 # the forecasts
print(result.lower.round(2))                    # 2.5% bound
print(result.upper.round(2))                    # 97.5% bound
```

```text
[1.99 2.5  2.95 3.21 3.22 2.97 2.55 2.05 1.61 1.34 1.32 1.55]
[1.65 2.17 2.63 2.88 2.84 2.57 2.11 1.57 1.15 0.86 0.86 1.12]
[2.02 2.56 3.   3.29 3.29 3.   2.57 2.02 1.55 1.26 1.25 1.52]
```

`forecast` returns an [`SSAForecast`][insurance_python.SSAForecast] named tuple with the fields `fitted`, `forecast`,
`lower`, `upper` and `samples`.

The series `x` and the groupings `G` can be NumPy arrays, lists or pandas Series; `x` can also be a
single-column DataFrame.

The notebook [`examples/singular_spectrum_analysis/SSA_Example.ipynb`](https://github.com/open-source-modelling/insurance_python/tree/main/examples/singular_spectrum_analysis)
walks through every method, and `SSA_Example.pdf` next to it is a printed copy.

A similar implementation for MATLAB is on [GitHub](https://github.com/NiemandN/SSABASIC) and
[MathWorks File Exchange](https://www.mathworks.com/matlabcentral/fileexchange/180188-singular-spectrum-analysis).
The paper is at <https://ssrn.com/abstract=5136637> (DOI 10.2139/ssrn.5136637).

## API

[`SSA`][insurance_python.SSA] in [Time series](../api/time_series.md).
