"""Actuarial models in Python."""
from typing import TYPE_CHECKING

__version__ = "1.1.0.dev0"

from .pricing import ZeroCouponBond
from .resampling import optimal_block_length, stationary_bootstrap
from .short_rates import (
    simulate_dothan_one_factor,
    simulate_hull_white_one_factor,
    simulate_vasicek_one_factor,
    simulate_vasicek_two_factor,
)
from .simulation import BrownianMotion, correlated_brownian_motion, simulate_black_scholes
from .time_series import SSA
from .yield_curves import (
    alpha_gap,
    calibrate_alpha,
    nss_curve,
    nss_fit,
    nss_loss,
    sw_calibrate,
    sw_extrapolate,
    wilson_kernel,
)

__all__ = [
    "__version__",
    # yield curves
    "wilson_kernel",
    "sw_calibrate",
    "sw_extrapolate",
    "alpha_gap",
    "calibrate_alpha",
    "nss_curve",
    "nss_fit",
    "nss_loss",
    # short rates
    "simulate_vasicek_one_factor",
    "simulate_vasicek_two_factor",
    "simulate_hull_white_one_factor",
    "simulate_dothan_one_factor",
    # simulation
    "simulate_black_scholes",
    "correlated_brownian_motion",
    "BrownianMotion",
    # pricing
    "ZeroCouponBond",
    # resampling
    "stationary_bootstrap",
    "optimal_block_length",
    # time series
    "SSA",
]

# Names used before the package existed, and the module that defines each one. They can still be imported from
# insurance_python, so that existing code keeps running, but they warn when they are called and will be removed in a
# future release. They are not in __all__ or in the documentation.
_DEPRECATED_NAMES = {
    "SWHeart": "yield_curves.smith_wilson",
    "SWCalibrate": "yield_curves.smith_wilson",
    "SWExtrapolate": "yield_curves.smith_wilson",
    "Galfa": "yield_curves.smith_wilson",
    "BisectionAlpha": "yield_curves.smith_wilson",
    "NelsonSiegelSvensson": "yield_curves.nelson_siegel_svensson",
    "NSSGoodFit": "yield_curves.nelson_siegel_svensson",
    "NSSMinimize": "yield_curves.nelson_siegel_svensson",
    "simulate_Vasicek_One_Factor": "short_rates.vasicek",
    "simulate_Hull_White_One_Factor": "short_rates.hull_white",
    "simulate_Dothan_One_Factor": "short_rates.dothan",
    "CorBrownian": "simulation.brownian",
    "OptimalLength": "resampling.bootstrap",
    "ssaBasic": "time_series.ssa",
}


# Hidden from type checkers, so that they flag the old names (and misspelt ones) instead of accepting any name
if not TYPE_CHECKING:

    def __getattr__(name):
        # Called only for names the package does not define, such as the old names above
        if name in _DEPRECATED_NAMES:
            from importlib import import_module

            return getattr(import_module(f".{_DEPRECATED_NAMES[name]}", __name__), name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")