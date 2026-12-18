"""One-factor Dothan model of the short rate."""

import numpy as np
import pandas as pd

from .._checks import check_finite, check_non_negative, check_positive, check_time_grid
from .._random import RNGLike, as_generator

__all__ = ["simulate_dothan_one_factor"]

def simulate_dothan_one_factor(*, r0: float, mu: float, sigma: float, T: float, dt: float, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate a path of the short rate with the one-factor Dothan model.

    The rate follows the geometric Brownian motion ``dr = mu * r * dt + sigma * r * dW``, the same dynamics as the
    stock price in [`simulate_black_scholes`][insurance_python.simulate_black_scholes]. It is simulated exactly,
    ``r(t + dt) = r(t) * exp((mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z)`` with Z standard normal, so the
    rate stays positive and its expected value is ``r0 * exp(mu * t)``.

    Parameters
    ----------
    r0 : float
        Starting rate. It must be positive: the rate is a multiple of it.
    mu : float
        Drift rate of the short rate. A negative ``mu`` makes the expected rate fall, a positive one makes it rise.
    sigma : float
        Relative volatility of the rate: 0.2 means changes of about 20% of the rate a year. It must be
        non-negative; 0 gives the deterministic path ``r0 * exp(mu * t)``.
    T : float
        End of the simulation, in years. It must be positive.
    dt : float
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    All arguments are keyword-only, and every model parameter must be given: there are no default values.

    Returns
    -------
    pandas.DataFrame
        One column, ``"Interest Rate"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``.

    Raises
    ------
    ValueError
        If ``r0`` is not positive, ``mu`` is NaN or infinite, ``sigma`` is negative, NaN or infinite, ``T`` or
        ``dt`` is not positive, or ``T`` is not a multiple of ``dt``.

    References
    ----------
    https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty

    Examples
    --------
    >>> from insurance_python import simulate_dothan_one_factor
    >>> simulate_dothan_one_factor(r0=0.1, mu=-1.0, sigma=0.2, T=2, dt=0.5, rng=1)
          Interest Rate
    Time
    0.0        0.100000
    0.5        0.063057
    1.0        0.042531
    1.5        0.026762
    2.0        0.013365
    """
    generator = as_generator(rng)
    r0 = check_positive("r0", r0)
    mu = check_finite("mu", mu)
    sigma = check_non_negative("sigma", sigma)
    steps = check_time_grid(T, dt)
    N = steps + 1 # number of end-points of subintervals of length dt between 0 and max modelling time T

    time, delta_t = np.linspace(0, T, num = N, retstep = True)

    r = np.ones(N) * r0

    for t in range(1,N):
        # Exact step of the geometric Brownian motion: lognormal with mean r[t-1] * exp(mu*delta_t) and
        # variance mean^2 * (exp(sigma^2*delta_t) - 1), so the rate is never negative
        r[t] = r[t-1] * np.exp((mu - 0.5*sigma**2)*delta_t + sigma*np.sqrt(delta_t)*generator.normal(loc = 0,scale = 1))

    data = {'Time' : time, 'Interest Rate' : r}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True

    return interest_rate_simulation
