# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/).

## [1.1.0] - 2026-12-21

The models are now one installable Python package, `insurance-python`, imported as `insurance_python`, published on
[PyPI](https://pypi.org/project/insurance-python/1.1.0/). Install it with `pip install insurance-python`.

### Added

- `pyproject.toml`, so the package installs with `pip install .` (or `pip install -e ".[plot]"` while developing).
  It needs Python 3.11 or later, NumPy 2.0, SciPy 1.13 and pandas 2.2.2 or later.
- Optional extras: `plot` (matplotlib and seaborn, needed only by the plotting methods of `SSA`), `dev` (tools to
  test, lint, type check and build the package) and `docs` (the documentation site).
- Every name is imported from the top of the package, for example `from insurance_python import sw_calibrate`.
- An `rng` argument on every function that draws random numbers: `simulate_vasicek_one_factor`,
  `simulate_vasicek_two_factor`, `simulate_hull_white_one_factor`, `simulate_dothan_one_factor`,
  `simulate_black_scholes`, `correlated_brownian_motion`, `BrownianMotion.generate_wiener_process`,
  `ZeroCouponBond.price`, `stationary_bootstrap` and `SSA`. It takes an integer seed, a
  `numpy.random.SeedSequence` or a `numpy.random.Generator`, which give reproducible results without touching
  NumPy's global random state. The default, `None`, uses the global random state as before, so `np.random.seed`
  still makes results reproducible. A seed passed as `rng` gives different numbers from the same seed passed to
  `np.random.seed`.
- `sw_curve(maturities, rates, target_maturities, *, ufr, alpha=None)`: the Smith-Wilson rates in one call. Without
  `alpha` it calibrates alpha first with `calibrate_alpha` and its EIOPA defaults.
- `NSSParams`, the named tuple of the six Nelson-Siegel-Svensson parameters that `nss_fit` returns.
- `SSAForecast`, the named tuple that `SSA.forecast` returns.
- A keyword-only `n_paths` argument on every simulator (`simulate_vasicek_one_factor`, `simulate_vasicek_two_factor`,
  `simulate_hull_white_one_factor`, `simulate_dothan_one_factor`, `simulate_black_scholes`) and on
  `BrownianMotion.generate_wiener_process`. It simulates many paths at once with array operations instead of one
  call per path: 2,000 Vasicek paths of 10 years with `dt = 0.01` take about 0.06 seconds instead of about 3.
  The default, `None`, simulates one path and returns the same DataFrame as before. With `n_paths` the columns are
  a MultiIndex of the quantity and the path number (level `"Path"`), so `frame["Interest Rate"]` has one column per
  path. The paths are the same as those of `n_paths` calls for one path that share one Generator.
- `ZeroCouponBond.price` simulates all its scenarios in one call with `n_paths`. The price is the same as before;
  2,000 scenarios of 10 years with `dt = 0.01` take about 0.2 seconds instead of 2.4.
- `simulate_vasicek_two_factor` as a function of its own; it used to be a method of `BrownianMotion`.
- A documentation site, <https://open-source-modelling.github.io/insurance_python/>, built with MkDocs from the
  `docs` folder and the docstrings.
- Docstring examples are run as tests (`pytest --doctest-modules`), and the example scripts and notebooks are
  run by the test suite.
- Continuous integration with GitHub Actions: the tests on Linux and Windows with Python 3.11 to 3.14 and with
  the lowest supported versions of the dependencies, linting with ruff, type checking with mypy, a check of the
  built package, and publishing of the documentation site from the main branch.

### Changed

- The code moved to `src/insurance_python`, grouped by use: `yield_curves`, `short_rates`, `simulation`,
  `pricing`, `resampling` and `time_series`. Duplicate copies of the Smith-Wilson and stationary bootstrap code
  were merged.
- The functions were renamed to snake_case (see the table below). The old names were removed.
- The Smith-Wilson functions all take the maturities first and the rates second, and their settings are
  keyword-only: `sw_calibrate(maturities, rates, *, ufr, alpha)`,
  `sw_extrapolate(target_maturities, maturities, b, *, ufr, alpha)`,
  `alpha_gap(maturities, rates, *, ufr, alpha, tau=1e-4)` and
  `calibrate_alpha(maturities, rates, *, ufr, alpha_min=0.05, alpha_max=0.5, tau=1e-4, tol=1e-10, max_iter=1000)`.
  `SWCalibrate` took the rates first while `Galfa` and `BisectionAlpha` took the maturities first, so a call in
  the wrong order gave a wrong curve without an error.
- Arguments were renamed to snake_case, with one name for one meaning across the package:

  | Function or method | Old argument | New argument |
  |---|---|---|
  | `sw_calibrate`, `alpha_gap`, `calibrate_alpha` | `r`, `r_Obs` / `M`, `M_Obs` | `rates` / `maturities` |
  | `sw_extrapolate` | `M_Target`, `M_Obs` | `target_maturities`, `maturities` |
  | `alpha_gap`, `calibrate_alpha` | `Tau` | `tau` |
  | `calibrate_alpha` | `xStart`, `xEnd`, `Precision`, `maxIter` | `alpha_min`, `alpha_max`, `tol`, `max_iter` |
  | `nss_curve` | `T` | `maturities` |
  | `nss_loss`, `nss_fit` | `TimeVec`, `YieldVec` | `maturities`, `rates` |
  | `ZeroCouponBond.price` | `nScen` | `n_scenarios` |
  | `correlated_brownian_motion` | `sampleSize` | `n_samples` |
  | `SSA` | `L0` | `lags` |
  | `SSA.forecast` | `num_samp` | `n_samples` |
  | `SSA.plotSingularValues` | `num_values` | `n_values` |
  | `SSA.crossval_r0`, `SSA.crossval_L0`, `SSA.backtest` | `qInSample`, `numTest` | `in_sample_share`, `n_tests` |
- The `SSA` methods `grouping`, `wcorrelation`, `forecast`, `crossval_r0` and `crossval_lags` no longer plot by
  default. The `display="on"`/`"off"` argument is replaced by a keyword-only `plot=False`. No method calls
  `plt.show()` any more, which used to stop a script until each window was closed. `plot_singular_values` and
  `plot_eigenvectors` return the figure they draw, and the `display` argument of `plot_singular_values`
  (the kind of plot) is renamed `kind`.
- `nss_fit(maturities, rates, *, start=None)` takes the data first and an optional starting point, instead of six
  starting values before the data. Without `start` it chooses one from the data and tries several shape parameters.
  It returns an `NSSParams` named tuple instead of an array; `nss_curve(maturities, *params)` still works.
- The model parameters of the simulators are named and checked the same way (see "Model parameters" in the API
  reference). They are keyword-only and have no default values any more; defaults such as `sigma=0.2` (20
  percentage points a year) and `T=52` were not sensible for real use. A call in the old positional order now
  raises a `TypeError` instead of giving a different path:
  - `simulate_vasicek_one_factor(*, r0, a, b, sigma, T, dt, rng=None)`: the long-term mean `lam` is now `b`, as in
    the two-factor model. `a = 0` (no mean reversion) is now valid, as it already was in the two-factor model.
  - `simulate_vasicek_two_factor(*, r0_real, r0_inflation, a_real, a_inflation, b_real, b_inflation, sigma_real,
    sigma_inflation, rho, T, dt, rng=None)`: the pairs `r0`, `a`, `b` and `sigma` are split into one parameter per
    process. `ZeroCouponBond.price` takes the same names, plus `n_scenarios`.
  - `simulate_hull_white_one_factor(t, f, *, a, sigma, rng=None)`: the data come first, as in the yield curve
    functions.
  - `simulate_dothan_one_factor(*, r0, mu, sigma, T, dt, rng=None)`: the drift `-a`, with `a` described as the
    market price of risk, is now the drift rate `mu`, as in Black-Scholes: `dr = mu * r * dt + sigma * r * dW`.
    Use `mu = -a` for the same paths.
  - `simulate_black_scholes(*, S0, mu, sigma, T, dt, rng=None)`.

  The checks are shared, so every simulator rejects the same values with the same message, which names the
  parameter and the value (`sigma must be non-negative. Got -0.01`). New checks: `sigma` must be non-negative in
  Hull-White, Dothan and Black-Scholes, `r0` positive in Dothan, `S0` positive in Black-Scholes, the starting
  values and long-term means finite in the two-factor model, and the times and forward rates finite in Hull-White.
- Return formats follow one convention. Simulators return a pandas DataFrame indexed by `"Time"`, and `SSA` returns
  1-dimensional arrays and plain numbers:

  | Function or method | Before | Now |
  |---|---|---|
  | `simulate_black_scholes` | column `"Simulation"`, unnamed index | column `"Price"`, index `"Time"` |
  | `BrownianMotion.generate_wiener_process` | an array, or a list of two arrays with `rho` | a DataFrame indexed by `"Time"` with column `"W"`, or `"W1"` and `"W2"` with `rho` |
  | `SSA.reconstruction` | a (1, N) row vector | shape (N,) |
  | `SSA.forecast` | a tuple `(xM, xCi, xSamp)`: a (1, N + M) row vector, a (2, M) interval with the upper bound first, the samples | an `SSAForecast` named tuple `(fitted, forecast, lower, upper, samples)` with 1-dimensional `fitted` (N,), `forecast`, `lower` and `upper` (M,) |
  | `SSA.crossval_r0`, `SSA.crossval_L0` | a NumPy integer and a 1-element array | an `int` and a `float` |
  | `SSA.backtest` | two-column arrays whose second column was always zero | 1-dimensional arrays |

  Unpacking the two Brownian motions as `W_1, W_2 = generate_wiener_process(...)` now gives the column names; use
  `W["W1"]` and `W["W2"]`.
- `SSA` no longer imports matplotlib and seaborn when the package is imported. They are imported when a plot is
  drawn; if they are missing, the error says to run `pip install insurance-python[plot]`.
- Example scripts, notebooks and data files moved to `examples/<model>/` and are not part of the installed
  package. The explanations from the per-model READMEs moved to the documentation pages in `docs/models/`.
- `stationary_bootstrap`, `optimal_block_length`, `SSA` and the groupings of `SSA.grouping`,
  `SSA.wcorrelation` and `SSA.plot_eigenvectors` accept any one-dimensional array-like: a NumPy array, a list, a
  tuple, a pandas Series, or a single column (a one-column DataFrame or an (N, 1) array). They used to accept only
  a 1-dimensional NumPy array, and `stationary_bootstrap` rejected lists and Series with a `TypeError`. The data
  must be numeric, not empty and free of `NaN` and infinite values; the error message names the argument, for
  example `data must not contain NaN or infinite values`. The data passed in is never modified.
- Docstrings follow the NumPy style.
- `pytest` is no longer a runtime requirement.

### Renamed

The old names were removed; code that uses them needs the new names.

| Old name | New name | Module in `insurance_python` |
|----------|----------|--------|
| `SWHeart` | `wilson_kernel` | `yield_curves.smith_wilson` |
| `SWCalibrate` | `sw_calibrate` | `yield_curves.smith_wilson` |
| `SWExtrapolate` | `sw_extrapolate` | `yield_curves.smith_wilson` |
| `Galfa` | `alpha_gap` | `yield_curves.smith_wilson` |
| `BisectionAlpha` | `calibrate_alpha` | `yield_curves.smith_wilson` |
| `NelsonSiegelSvensson` | `nss_curve` | `yield_curves.nelson_siegel_svensson` |
| `NSSGoodFit` | `nss_loss` | `yield_curves.nelson_siegel_svensson` |
| `NSSMinimize` | `nss_fit` | `yield_curves.nelson_siegel_svensson` |
| `simulate_Vasicek_One_Factor` | `simulate_vasicek_one_factor` | `short_rates.vasicek` |
| `BrownianMotion.simulate_Vasicek_Two_Factor` (method) | `simulate_vasicek_two_factor` (function) | `short_rates.vasicek` |
| `simulate_Hull_White_One_Factor` | `simulate_hull_white_one_factor` | `short_rates.hull_white` |
| `simulate_Dothan_One_Factor` | `simulate_dothan_one_factor` | `short_rates.dothan` |
| `CorBrownian` | `correlated_brownian_motion` | `simulation.brownian` |
| `OptimalLength` | `optimal_block_length` | `resampling.bootstrap` |
| `ssaBasic` | `SSA` | `time_series.ssa` |

`simulate_black_scholes`, `stationary_bootstrap`, `BrownianMotion` and `ZeroCouponBond` keep their names. The
method `BrownianMotion.generate_weiner_process` is now `generate_wiener_process`, and
`ZeroCouponBond.price_Vasicek_Two_Factor` is now `price`.

The public methods and attributes of `SSA` were renamed to snake_case, and its internal checks and helpers now
start with an underscore, so the API reference shows only what users call:

| Old name | New name |
|----------|----------|
| `SSA.plotSingularValues` | `SSA.plot_singular_values` |
| `SSA.scatterplotsEigenvectors` | `SSA.plot_eigenvectors` |
| `SSA.crossval_L0` | `SSA.crossval_lags` |
| `SSA.mX` | `SSA.mean` |
| `SSA.S`, a diagonal matrix | `SSA.singular_values`, a 1-dimensional array (`np.diag(SSA.S)` before) |
| `SSA.x`, the centred series as a (1, N) row vector | `SSA.data`, the input as a 1-dimensional array (the centred series is `data - mean`) |
| `SSA.embedding`, `SSA.hankelization`, `SSA.forecastRecursive` | internal (`_embedding`, `_hankelization`, `_forecast_recursive`) |
| `SSA.mustBeNumericArray`, `validateL0`, `validateR0`, `validateQInSample`, `validateNumVal`, `validateG0`, `mustBePositive`, `noGaps` | internal checks (`_check_numeric`, `_check_lags`, `_check_r0`, `_check_in_sample_share`, `_check_n_values`, `_check_groups`, `_check_positive`, `_check_no_gaps`) |
| `SSA.checkMaxSingularValues` | removed; it returned `[True, L]` or raised, and `L` is an attribute |
| `SSA.generator` | internal (`_generator`) |
| `mlag`, `lam` in `resampling.bootstrap` | internal (`_mlag`, `_lam`), helpers of `optimal_block_length` |

`SSA` keeps ten public methods: `reconstruction`, `forecast`, `grouping`, `wcorrelation`, `bootstrap`,
`plot_singular_values`, `plot_eigenvectors`, `crossval_r0`, `crossval_lags` and `backtest`.

### Where the old files went

| Old file | New module |
|----------|------------|
| `smith_wilson/SWHeart.py`, `SWCalibrate.py`, `SWExtrapolate.py` and their copies in `bisection_alpha/` | `insurance_python.yield_curves.smith_wilson` |
| `bisection_alpha/bisection_alpha.py` | `insurance_python.yield_curves.smith_wilson` |
| `nelson_siegel_svensson/nelsonsiegelsvensson.py` | `insurance_python.yield_curves.nelson_siegel_svensson` |
| `vasicek_one_factor/Vasicek_one_factor.py` | `insurance_python.short_rates.vasicek` |
| `vasicek_two_factor/Vasicek.py` | `insurance_python.short_rates.vasicek` and `insurance_python.simulation.brownian` |
| `vasicek_two_factor/Pricing.py` | `insurance_python.pricing.zero_coupon_bond` |
| `hull_white_one_factor/simulate_Hull_White_One_Factor.py` | `insurance_python.short_rates.hull_white` |
| `dothan_one_factor/Dothan_one_factor.py` | `insurance_python.short_rates.dothan` |
| `black_scholes/simulate_black_scholes.py` | `insurance_python.simulation.black_scholes` |
| `correlated_brownian_motion/CorBM.py` | `insurance_python.simulation.brownian` |
| `stationary_bootstrap/stationary_bootstrap.py` and `stationary_bootstrap_calibration/stationary_bootstrap_calibrate.py` | `insurance_python.resampling.bootstrap` |
| `singular_spectrum_analysis/ssaBasic.py` | `insurance_python.time_series.ssa` |

### Removed

- The per-folder `LICENSE` files; the root `LICENSE` (MIT) covers the whole project.

### Fixed

- `simulate_dothan_one_factor` raises a `ValueError` when `T` or `dt` is not positive. A negative `T` with a
  negative `dt` used to give `NaN` rates, and `dt = 0` a `ZeroDivisionError`.
- `SSA.plot_singular_values` raises a clear error when `n_values` is not an integer from 1 to `L`. Zero or a
  negative number used to fail with an unrelated NumPy error.
- `SSA.grouping`, `SSA.wcorrelation` and `SSA.plot_eigenvectors` raise a `ValueError` for a grouping array
  that is not one-dimensional, instead of an `IndexError`.
- `SSA.grouping`, `SSA.wcorrelation` and `SSA.plot_eigenvectors` accept a grouping that puts every eigen-triple
  in a group of its own (`L + 1` groups), for example the full w-correlation matrix of the elementary components.
  It used to raise `r0 must be at most L`, a limit of the recursive forecast.
- `SSA.crossval_r0` and `SSA.backtest` no longer warn that `lags` was reduced for the in-sample part. The results are
  the same.

## [1.0.0] - 2026-10-20

The collection of standalone model folders, as cited in `CITATION.cff`.
