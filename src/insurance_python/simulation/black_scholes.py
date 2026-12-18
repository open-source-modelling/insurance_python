"""Black-Scholes model of stock prices."""

import numpy as np
import pandas as pd

from .._random import RNGLike, as_generator

__all__ = ["simulate_black_scholes"]

def simulate_black_scholes(S0: float, mu: float, sigma: float, T: float, dt: float, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate a path of a stock price with the Black-Scholes model.

    The price follows the geometric Brownian motion ``dS = mu * S * dt + sigma * S * dW`` and is simulated exactly.

    Parameters
    ----------
    S0 : float
        Price today.
    mu : float
        Drift rate, for example the risk-free rate under the risk-neutral measure.
    sigma : float
        Volatility of the returns.
    T : float
        End of the simulation, in years. It must be positive.
    dt : float
        Time step, in years. ``T`` must be a multiple of ``dt``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    pandas.DataFrame
        One column, ``"Price"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``, like the short-rate
        simulators.

    Raises
    ------
    ValueError
        If ``T`` or ``dt`` is not positive, or ``T`` is not a multiple of ``dt``.

    References
    ----------
    https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model

    Examples
    --------
    A stock worth 100 today, drift 5% and volatility 30%, simulated for 2 years in half-year steps:

    >>> from insurance_python import simulate_black_scholes
    >>> simulate_black_scholes(100, 0.05, 0.3, 2, 0.5, rng=1)
               Price
    Time
    0.0   100.000000
    0.5   107.875703
    1.0   128.736952
    1.5   138.430374
    2.0   105.259222
    """
    generator = as_generator(rng)
    if not (0 < T < np.inf and 0 < dt < np.inf): # also rejects NaN. A negative T with a negative dt would pass the check below
        raise ValueError("T and dt must be positive numbers")

    N = int(round(T / dt))  # number of steps. round() because e.g. 0.3 / 0.1 = 2.9999999999999996
    if N < 1 or not np.isclose(N * dt, T):
        raise ValueError("T must be a positive multiple of dt")
    time = np.linspace(0, T, N + 1)
    
    # Generate random shocks with standard deviation adjusted by sqrt(dt)
    random_shocks = generator.normal(0, 1, N)
    
    # Calculate the increments in a vectorized manner
    increments = (mu - 0.5 * sigma ** 2) * dt + sigma* np.sqrt(dt)* random_shocks
    
    # Compute the cumulative product for the price path
    price_path = S0 * np.exp(np.insert(np.cumsum(increments), 0, 0))
    
    # One column for the simulated path, indexed by time like the short-rate simulators
    return pd.DataFrame({'Price': price_path}, index=pd.Index(time, name='Time'))
