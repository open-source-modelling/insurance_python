"""Vasicek models of interest rates: one factor, and two factors (real rate and inflation)."""

from typing import Sequence

import numpy as np
import pandas as pd

from .._random import RNGLike, as_generator
from .._deprecation import deprecated_alias
from ..simulation.brownian import BrownianMotion

__all__ = ["simulate_vasicek_one_factor", "simulate_vasicek_two_factor"]

def simulate_vasicek_one_factor(r0: float = 0.1, a: float = 1.0, lam: float = 0.1, sigma: float = 0.2, T: float = 52, dt: float = 0.1, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate a path of the short rate with the one-factor Vasicek model.

    The rate follows ``dr = a * (lam - r) * dt + sigma * dW`` and is simulated with its exact transition
    distribution, so the result does not depend on the size of ``dt``.

    Parameters
    ----------
    r0 : float, default 0.1
        Starting rate. It can be negative.
    a : float, default 1.0
        Speed of mean reversion: how fast paths return towards ``lam``. It must be positive.
    lam : float, default 0.1
        Long-term mean level of the rate. It can be negative.
    sigma : float, default 0.2
        Absolute volatility of the rate, in units of the rate: 0.01 means changes of about 1 percentage point a year.
        It must be non-negative; 0 gives the deterministic path.
    T : float, default 52
        End of the simulation, in years. It must be positive.
    dt : float, default 0.1
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    pandas.DataFrame
        One column, ``"Interest Rate"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``.

    Raises
    ------
    ValueError
        If ``a``, ``T`` or ``dt`` is not positive, ``sigma`` is negative, ``T`` is not a multiple of ``dt``,
        or an input is NaN or infinite.

    References
    ----------
    https://en.wikipedia.org/wiki/Vasicek_model

    Examples
    --------
    A rate of 10% today, mean reversion speed 1 towards 10%, volatility 2 percentage points a year,
    simulated for 10 years in half-year steps:

    >>> from insurance_python import simulate_vasicek_one_factor
    >>> simulate_vasicek_one_factor(0.1, 1.0, 0.1, 0.02, 10, 0.5, rng=1).head()
          Interest Rate
    Time
    0.0        0.100000
    0.5        0.103886
    1.0        0.111595
    1.5        0.110748
    2.0        0.091867
    """
    
    generator = as_generator(rng)
    if not (np.isfinite(r0) and np.isfinite(lam)):
        raise ValueError("r0 and lam must be finite numbers")
    if not 0 < a < np.inf: # also rejects NaN
        raise ValueError("a must be positive") # a = 0 is a Brownian motion without mean reversion, which needs other formulas
    if not 0 <= sigma < np.inf: # also rejects NaN
        raise ValueError("sigma must be non-negative")
    if not (0 < T < np.inf and 0 < dt < np.inf): # also rejects NaN. A negative T with a negative dt would pass the check below
        raise ValueError("T and dt must be positive numbers")
    steps = int(round(T / dt)) # number of subintervals of length dt. round() because e.g. 0.3 / 0.1 = 2.9999999999999996
    if steps < 1 or not np.isclose(steps * dt, T):
        raise ValueError("T must be a positive multiple of dt")
    N = steps + 1 # number of end-points of subintervals of length dt between 0 and max modelling time T

    time, delta_t = np.linspace(0, T, num = N, retstep = True)

    r = np.ones(N) * r0

    for t in range(1,N):
        r[t] = r[t-1] * np.exp(-a*delta_t)+lam*(1-np.exp(-a*delta_t))+sigma*np.sqrt((1-np.exp(-2*a*delta_t))/(2*a))* generator.normal(loc = 0,scale = 1)

    data = {'Time' : time, 'Interest Rate' : r}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True

    return interest_rate_simulation


def simulate_vasicek_two_factor(r0: Sequence[float] = (0.1, 0.1), a: Sequence[float] = (1.0, 1.0), b: Sequence[float] = (0.1, 0.1), sigma: Sequence[float] = (0.2, 0.2), rho: float = 0.5, T: float = 52, dt: float = 0.1, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate the real and nominal short rate with a two-factor Vasicek model.

    The real rate and inflation each follow a Vasicek process, ``dx = a * (b - x) * dt + sigma * dW``, driven by
    Brownian motions with correlation ``rho``. Both are simulated with their exact joint transition distribution.
    The nominal rate is the real rate plus inflation.

    Parameters
    ----------
    r0 : sequence of 2 floats, default (0.1, 0.1)
        Starting values of the real rate and of inflation.
    a : sequence of 2 floats, default (1.0, 1.0)
        Speeds of mean reversion of the two processes. They must be non-negative.
    b : sequence of 2 floats, default (0.1, 0.1)
        Long-term mean levels of the two processes.
    sigma : sequence of 2 floats, default (0.2, 0.2)
        Absolute volatilities of the two processes. They must be non-negative.
    rho : float, default 0.5
        Correlation of the two Brownian motions, between -1 and 1.
    T : float, default 52
        End of the simulation, in years.
    dt : float, default 0.1
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    pandas.DataFrame
        Columns ``"Real Interest Rate"`` and ``"Nominal Interest Rate"``, indexed by ``"Time"`` from 0 to ``T``
        in steps of ``dt``.

    Raises
    ------
    ValueError
        If ``r0``, ``a``, ``b`` or ``sigma`` does not have 2 elements, ``rho`` is not between -1 and 1, ``dt`` is
        not positive, ``a`` or ``sigma`` is negative, or ``T`` is not a multiple of ``dt``.

    Examples
    --------
    >>> from insurance_python import simulate_vasicek_two_factor
    >>> simulate_vasicek_two_factor([0.01, 0.02], [1.0, 0.5], [0.01, 0.02], [0.01, 0.01], 0.5, 2, 0.5, rng=1)
          Real Interest Rate  Nominal Interest Rate
    Time
    0.0             0.010000               0.030000
    0.5             0.011943               0.037491
    1.0             0.013036               0.031306
    1.5             0.016931               0.040843
    2.0             0.011185               0.035711
    """
    generator = as_generator(rng)
    for name, value in [("r0", r0), ("a", a), ("b", b), ("sigma", sigma)]: # a third element would be ignored without an error
        if np.size(value) != 2:
            raise ValueError(f"{name} must have 2 elements, one for the real rate and one for inflation")
    if rho is None or not -1 <= rho <= 1: # the two processes need a correlation between -1 and 1; this also rejects NaN
        raise ValueError("rho must be a number between -1 and 1")
    if not dt > 0: # checked here because N below divides by dt; this also rejects NaN
        raise ValueError("dt must be positive")
    for name, value in [("a", a), ("sigma", sigma)]: # a negative speed makes the process drift away from b, a negative volatility flips the sign of its noise
        if not np.all(np.asarray(value, dtype = float) >= 0): # also rejects NaN
            raise ValueError(f"{name} must be non-negative")

    N = int(round(T / dt)) + 1  # number of points on the time grid 0, dt, 2*dt, ..., T (generate_wiener_process checks that T is a multiple of dt)

    time, delta_t = np.linspace(0, T, num = N, retstep = True) # time is a series from 0 to T with step dt

    a_e, a_s = a[0], a[1]

    b_e, b_s = b[0], b[1]

    sigma_e, sigma_s = sigma[0], sigma[1]

    # Exact discretisation of the two Vasicek processes, as in the one factor model. Over a step delta_t each process
    # decays towards its mean by exp(-a*delta_t) and receives normal noise with variance sigma^2 * (1 - exp(-2*a*delta_t)) / (2*a).
    # The noise of the two processes has covariance rho * sigma_e * sigma_s * (1 - exp(-(a_e+a_s)*delta_t)) / (a_e+a_s).
    def integral_of_exp(k: float) -> float: # integral of exp(-k*u) du from 0 to delta_t
        return float(delta_t if k == 0 else (1 - np.exp(-k * delta_t)) / k)

    var_e, var_s = integral_of_exp(2 * a_e), integral_of_exp(2 * a_s) # variance of the noise of each process divided by sigma^2
    rho_noise = rho * integral_of_exp(a_e + a_s) / np.sqrt(var_e * var_s) # correlation of the noise of the two processes, equal to rho if a_e = a_s

    wiener_process = BrownianMotion().generate_wiener_process(T, dt, rho_noise, rng=generator) # Sample paths of two Wiener processes (Brownian motions) whose increments have correlation rho_noise

    # The increments of the Brownian motions have variance delta_t; rescaling them gives the exact noise of each process
    noise_e = sigma_e * np.sqrt(var_e / delta_t) * np.diff(wiener_process[0])
    noise_s = sigma_s * np.sqrt(var_s / delta_t) * np.diff(wiener_process[1])

    r_e, s = np.ones(N) * r0[0], np.ones(N) * r0[1]

    decay_e, decay_s = np.exp(-a_e * delta_t), np.exp(-a_s * delta_t)

    for t in range(1,N):
        r_e[t] = r_e[t-1] * decay_e + b_e * (1 - decay_e) + noise_e[t-1] # Real interest rate
        s[t] = s[t-1] * decay_s + b_s * (1 - decay_s) + noise_s[t-1] # Inflation rate

    r_s = r_e + s # Nominal interest rate as real interest rate plus inflation

    data = {'Time' : time, 'Real Interest Rate' : r_e, 'Nominal Interest Rate' : r_s}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True

    return interest_rate_simulation


# Names used before the package existed. They still work but warn; they will be removed in a future release.
simulate_Vasicek_One_Factor = deprecated_alias(simulate_vasicek_one_factor, "simulate_Vasicek_One_Factor")
