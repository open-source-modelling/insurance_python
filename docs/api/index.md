# API reference

Everything below is imported from the top of the package, for example `from insurance_python import sw_calibrate`.
The pages are generated from the docstrings in the code.

| Page | Contents |
|------|----------|
| [Yield curves](yield_curves.md) | `wilson_kernel`, `sw_calibrate`, `sw_extrapolate`, `alpha_gap`, `calibrate_alpha`, `nss_curve`, `nss_fit`, `nss_loss` |
| [Short rates](short_rates.md) | `simulate_vasicek_one_factor`, `simulate_vasicek_two_factor`, `simulate_hull_white_one_factor`, `simulate_dothan_one_factor` |
| [Simulation](simulation.md) | `simulate_black_scholes`, `correlated_brownian_motion`, `BrownianMotion` |
| [Pricing](pricing.md) | `ZeroCouponBond` |
| [Resampling](resampling.md) | `stationary_bootstrap`, `optimal_block_length` |
| [Time series](time_series.md) | `SSA` |

## Random numbers

Every function that draws random numbers takes an `rng` argument:

- an integer seed or a `numpy.random.SeedSequence` creates a new `numpy.random.Generator`, so the result is
  reproducible and NumPy's global random state is not touched;
- a `numpy.random.Generator` is used as it is, so several calls can share one stream of random numbers;
- `None`, the default, uses NumPy's global random state, as before the package existed, so `np.random.seed` still
  makes results reproducible.

## Old names

The functions were renamed to snake_case. The old names, such as `SWCalibrate` or `ssaBasic`, can still be imported
from `insurance_python` and still work, but give a `DeprecationWarning` and will be removed in a future release. The [changelog](../changelog.md) lists every rename.
