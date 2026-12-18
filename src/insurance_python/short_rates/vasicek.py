"""Vasicek models of interest rates: one factor, and two factors (real rate and inflation)."""

import numpy as np
import pandas as pd

from .._checks import check_correlation, check_finite, check_non_negative, check_time_grid
from .._paths import check_n_paths, paths_frame, standard_normals
from .._random import RNGLike, as_generator
from ..simulation.brownian import _wiener_paths

__all__ = ["simulate_vasicek_one_factor", "simulate_vasicek_two_factor"]


def _integral_of_exp(k: float, dt: float) -> float:
    """Integral of exp(-k * u) du from 0 to dt, also for k = 0."""
    return float(dt if k == 0 else (1 - np.exp(-k * dt)) / k)


def simulate_vasicek_one_factor(*, r0: float, a: float, b: float, sigma: float, T: float, dt: float, rng: RNGLike = None,
                                n_paths: int | None = None) -> pd.DataFrame:
    """
    Simulate paths of the short rate with the one-factor Vasicek model.

    The rate follows ``dr = a * (b - r) * dt + sigma * dW`` and is simulated with its exact transition
    distribution, so the result does not depend on the size of ``dt``.

    Parameters
    ----------
    r0 : float
        Starting rate. It can be negative.
    a : float
        Speed of mean reversion: how fast paths return towards ``b``. It must be non-negative; ``a = 0`` gives a
        Brownian motion without mean reversion, ``r(t) = r0 + sigma * W(t)``.
    b : float
        Long-term mean level of the rate. It can be negative.
    sigma : float
        Absolute volatility of the rate, in units of the rate: 0.01 means changes of about 1 percentage point a year.
        It must be non-negative; 0 gives the deterministic path.
    T : float
        End of the simulation, in years. It must be positive.
    dt : float
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.
    n_paths : int, optional
        Number of paths. None (the default) simulates one path. An integer simulates that many paths at once, with
        array operations over the paths; see Returns. The paths are the same as those of ``n_paths`` calls without
        ``n_paths`` that share one Generator, so ``n_paths`` changes the speed, not the result.

    All arguments are keyword-only, and every model parameter must be given: there are no default values.

    Returns
    -------
    pandas.DataFrame
        The quantity ``"Interest Rate"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``.
        Without ``n_paths`` there is one column per quantity. With ``n_paths`` the columns are a
        MultiIndex of the quantity and the path number (level ``"Path"``, from 0), so ``frame["Interest Rate"]``
        has one column per path.

    Raises
    ------
    ValueError
        If ``r0`` or ``b`` is NaN or infinite, ``a`` or ``sigma`` is negative, NaN or infinite, ``T`` or ``dt`` is
        not positive, ``T`` is not a multiple of ``dt``, or ``n_paths`` is below 1.
    TypeError
        If ``n_paths`` is not an integer or None.

    References
    ----------
    https://en.wikipedia.org/wiki/Vasicek_model

    Examples
    --------
    A rate of 10% today, mean reversion speed 1 towards 10%, volatility 2 percentage points a year,
    simulated for 10 years in half-year steps:

    >>> from insurance_python import simulate_vasicek_one_factor
    >>> simulate_vasicek_one_factor(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=10, dt=0.5, rng=1).head()
          Interest Rate
    Time
    0.0        0.100000
    0.5        0.103886
    1.0        0.111595
    1.5        0.110748
    2.0        0.091867
    """

    generator = as_generator(rng)
    r0 = check_finite("r0", r0)
    b = check_finite("b", b)
    a = check_non_negative("a", a) # a negative speed makes the rate drift away from b instead of reverting to it
    sigma = check_non_negative("sigma", sigma)
    steps = check_time_grid(T, dt)
    N = steps + 1 # number of end-points of subintervals of length dt between 0 and max modelling time T

    n = check_n_paths(n_paths)

    time, delta_t = np.linspace(0, T, num = N, retstep = True)

    # Exact step: the rate decays towards b by exp(-a*delta_t) and receives normal noise with variance
    # sigma^2 * (1 - exp(-2*a*delta_t)) / (2*a), which is sigma^2 * delta_t when a = 0
    decay = np.exp(-a * delta_t)
    noise_sd = sigma * np.sqrt(_integral_of_exp(2 * a, delta_t))

    Z = standard_normals(generator, n, (N - 1,)) # one row per step, one column per path

    r = np.ones((N, n)) * r0

    for t in range(1,N): # all paths take the step at once
        r[t] = r[t-1] * decay + b * (1 - decay) + noise_sd * Z[t-1]

    return paths_frame(time, {'Interest Rate': r}, n_paths)


def simulate_vasicek_two_factor(*, r0_real: float, r0_inflation: float, a_real: float, a_inflation: float,
                                b_real: float, b_inflation: float, sigma_real: float, sigma_inflation: float,
                                rho: float, T: float, dt: float, rng: RNGLike = None, n_paths: int | None = None) -> pd.DataFrame:
    """
    Simulate the real and nominal short rate with a two-factor Vasicek model.

    The real rate and inflation each follow a Vasicek process, ``dx = a * (b - x) * dt + sigma * dW``, driven by
    Brownian motions with correlation ``rho``. Both are simulated with their exact joint transition distribution.
    The nominal rate is the real rate plus inflation.

    Parameters
    ----------
    r0_real, r0_inflation : float
        Starting values of the real rate and of inflation. They can be negative.
    a_real, a_inflation : float
        Speeds of mean reversion of the two processes. They must be non-negative; 0 gives a Brownian motion without
        mean reversion.
    b_real, b_inflation : float
        Long-term mean levels of the two processes. They can be negative.
    sigma_real, sigma_inflation : float
        Absolute volatilities of the two processes, in units of the rate: 0.01 means changes of about 1 percentage
        point a year. They must be non-negative.
    rho : float
        Correlation of the two Brownian motions, between -1 and 1.
    T : float
        End of the simulation, in years. It must be positive.
    dt : float
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.
    n_paths : int, optional
        Number of paths. None (the default) simulates one path. An integer simulates that many paths at once, with
        array operations over the paths; see Returns. The paths are the same as those of ``n_paths`` calls without
        ``n_paths`` that share one Generator, so ``n_paths`` changes the speed, not the result.

    All arguments are keyword-only, and every model parameter must be given: there are no default values.

    Returns
    -------
    pandas.DataFrame
        The quantities ``"Real Interest Rate"`` and ``"Nominal Interest Rate"``, indexed by ``"Time"`` from 0 to
        ``T`` in steps of ``dt``.
        Without ``n_paths`` there is one column per quantity. With ``n_paths`` the columns are a
        MultiIndex of the quantity and the path number (level ``"Path"``, from 0), so ``frame["Nominal Interest Rate"]``
        has one column per path.

    Raises
    ------
    ValueError
        If a starting value or long-term mean is NaN or infinite, a speed or volatility is negative, NaN or
        infinite, ``rho`` is not between -1 and 1, ``T`` or ``dt`` is not positive, or ``T`` is not a multiple of
        ``dt``, or ``n_paths`` is below 1.
    TypeError
        If ``n_paths`` is not an integer or None.

    Examples
    --------
    >>> from insurance_python import simulate_vasicek_two_factor
    >>> simulate_vasicek_two_factor(r0_real=0.01, r0_inflation=0.02, a_real=1.0, a_inflation=0.5,
    ...                             b_real=0.01, b_inflation=0.02, sigma_real=0.01, sigma_inflation=0.01,
    ...                             rho=0.5, T=2, dt=0.5, rng=1)
          Real Interest Rate  Nominal Interest Rate
    Time
    0.0             0.010000               0.030000
    0.5             0.011943               0.037491
    1.0             0.013036               0.031306
    1.5             0.016931               0.040843
    2.0             0.011185               0.035711
    """
    generator = as_generator(rng)
    r0_e, r0_s = check_finite("r0_real", r0_real), check_finite("r0_inflation", r0_inflation)
    b_e, b_s = check_finite("b_real", b_real), check_finite("b_inflation", b_inflation)
    # a negative speed makes the process drift away from b, a negative volatility flips the sign of its noise
    a_e, a_s = check_non_negative("a_real", a_real), check_non_negative("a_inflation", a_inflation)
    sigma_e, sigma_s = check_non_negative("sigma_real", sigma_real), check_non_negative("sigma_inflation", sigma_inflation)
    rho = check_correlation("rho", rho)
    N = check_time_grid(T, dt) + 1  # number of points on the time grid 0, dt, 2*dt, ..., T

    time, delta_t = np.linspace(0, T, num = N, retstep = True) # time is a series from 0 to T with step dt

    # Exact discretisation of the two Vasicek processes, as in the one factor model. Over a step delta_t each process
    # decays towards its mean by exp(-a*delta_t) and receives normal noise with variance sigma^2 * (1 - exp(-2*a*delta_t)) / (2*a).
    # The noise of the two processes has covariance rho * sigma_e * sigma_s * (1 - exp(-(a_e+a_s)*delta_t)) / (a_e+a_s).
    var_e, var_s = _integral_of_exp(2 * a_e, delta_t), _integral_of_exp(2 * a_s, delta_t) # variance of the noise of each process divided by sigma^2
    rho_noise = rho * _integral_of_exp(a_e + a_s, delta_t) / np.sqrt(var_e * var_s) # correlation of the noise of the two processes, equal to rho if a_e = a_s
    n = check_n_paths(n_paths)
    _, (W_1, W_2) = _wiener_paths(0, T, dt, rho_noise, generator, n) # Sample paths of two Wiener processes (Brownian motions) whose increments have correlation rho_noise

    # The increments of the Brownian motions have variance delta_t; rescaling them gives the exact noise of each process
    noise_e = sigma_e * np.sqrt(var_e / delta_t) * np.diff(W_1, axis=0) # one row per step, one column per path
    noise_s = sigma_s * np.sqrt(var_s / delta_t) * np.diff(W_2, axis=0)

    r_e, s = np.ones((N, n)) * r0_e, np.ones((N, n)) * r0_s

    decay_e, decay_s = np.exp(-a_e * delta_t), np.exp(-a_s * delta_t)

    for t in range(1,N): # all paths take the step at once
        r_e[t] = r_e[t-1] * decay_e + b_e * (1 - decay_e) + noise_e[t-1] # Real interest rate
        s[t] = s[t-1] * decay_s + b_s * (1 - decay_s) + noise_s[t-1] # Inflation rate

    r_s = r_e + s # Nominal interest rate as real interest rate plus inflation

    return paths_frame(time, {'Real Interest Rate': r_e, 'Nominal Interest Rate': r_s}, n_paths)
