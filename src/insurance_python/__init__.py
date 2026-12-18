"""Actuarial models in Python."""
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
from .time_series import SSA, SSAForecast
from .yield_curves import (
    NSSParams,
    alpha_gap,
    calibrate_alpha,
    nss_curve,
    nss_fit,
    nss_loss,
    sw_calibrate,
    sw_curve,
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
    "sw_curve",
    "nss_curve",
    "nss_fit",
    "nss_loss",
    "NSSParams",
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
    "SSAForecast",
]
