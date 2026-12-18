# API reference

Everything below is imported from the top of the package, for example `from insurance_python import sw_calibrate`.
The pages are generated from the docstrings in the code.

| Page | Contents |
|------|----------|
| [Yield curves](yield_curves.md) | `sw_curve`, `wilson_kernel`, `sw_calibrate`, `sw_extrapolate`, `alpha_gap`, `calibrate_alpha`, `nss_curve`, `nss_fit`, `nss_loss`, `NSSParams` |
| [Short rates](short_rates.md) | `simulate_vasicek_one_factor`, `simulate_vasicek_two_factor`, `simulate_hull_white_one_factor`, `simulate_dothan_one_factor` |
| [Simulation](simulation.md) | `simulate_black_scholes`, `correlated_brownian_motion`, `BrownianMotion` |
| [Pricing](pricing.md) | `ZeroCouponBond` |
| [Resampling](resampling.md) | `stationary_bootstrap`, `optimal_block_length` |
| [Time series](time_series.md) | `SSA`, `SSAForecast` |

## Random numbers

Every function that draws random numbers takes an `rng` argument:

- an integer seed or a `numpy.random.SeedSequence` creates a new `numpy.random.Generator`, so the result is
  reproducible and NumPy's global random state is not touched;
- a `numpy.random.Generator` is used as it is, so several calls can share one stream of random numbers;
- `None`, the default, uses NumPy's global random state, as before the package existed, so `np.random.seed` still
  makes results reproducible.

## Model parameters

The simulators of [Short rates](short_rates.md) and [Simulation](simulation.md) and
[`ZeroCouponBond.price`][insurance_python.ZeroCouponBond.price] follow the same rules:

- **Keyword-only, no defaults.** Every model parameter is passed by name and must be given, for example
  `simulate_vasicek_one_factor(r0=0.03, a=0.5, b=0.04, sigma=0.01, T=10, dt=0.25)`. A call cannot mix up the order
  of the parameters, and no result depends on a default value that was not chosen for the task. Only
  `simulate_hull_white_one_factor` takes its data, the times and forward rates, by position.
- **One name for one meaning.**

  | Name | Meaning | Allowed values | Used by |
  |------|---------|----------------|---------|
  | `r0`, `S0` | value today | any finite number; positive for Dothan (`r0`) and Black-Scholes (`S0`) | all simulators |
  | `a` | speed of mean reversion | non-negative for Vasicek (0 means no mean reversion), positive for Hull-White | Vasicek, Hull-White |
  | `b` | long-term mean | any finite number | Vasicek |
  | `mu` | drift rate of a geometric Brownian motion | any finite number | Dothan, Black-Scholes |
  | `sigma` | volatility: absolute (in units of the rate) for Vasicek and Hull-White, relative for Dothan and Black-Scholes | non-negative; 0 gives the deterministic path | all simulators |
  | `rho` | correlation of two Brownian motions | between -1 and 1 | two-factor Vasicek, `BrownianMotion` |
  | `T`, `dt` | end of the simulation and time step, in years | positive, and `T` a multiple of `dt` | all simulators except Hull-White |

  The two-factor Vasicek model has one parameter per process, named with the suffixes `_real` and `_inflation`,
  for example `a_real` and `a_inflation`.
- **The same checks.** A value outside the allowed range, NaN or infinity raises a `ValueError` that names the
  parameter and the value, for example `ValueError: sigma must be non-negative. Got -0.01`.

## Old names

The functions were renamed to snake_case. The old names, such as `SWCalibrate` or `ssaBasic`, were removed. The
[changelog](../changelog.md) lists every rename.
