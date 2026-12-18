"""Black-Scholes model of stock prices."""

import numpy as np
import pandas as pd

from .._checks import check_finite, check_non_negative, check_positive, check_time_grid
from .._paths import check_n_paths, paths_frame, standard_normals
from .._random import RNGLike, as_generator

__all__ = ["simulate_black_scholes"]

def simulate_black_scholes(*, S0: float, mu: float, sigma: float, T: float, dt: float, rng: RNGLike = None,
                           n_paths: int | None = None) -> pd.DataFrame:
    """
    Simulate paths of a stock price with the Black-Scholes model.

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
    n_paths : int, optional
        Number of paths. None (the default) simulates one path. An integer simulates that many paths at once, with
        array operations over the paths; see Returns. The paths are the same as those of ``n_paths`` calls without
        ``n_paths`` that share one Generator, so ``n_paths`` changes the speed, not the result.

    Returns
    -------
    pandas.DataFrame
        The quantity ``"Price"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``, like the short-rate
        simulators.
        Without ``n_paths`` there is one column per quantity. With ``n_paths`` the columns are a
        MultiIndex of the quantity and the path number (level ``"Path"``, from 0), so ``frame["Price"]``
        has one column per path.

    Raises
    ------
    ValueError
        If ``S0`` is not positive, ``mu`` is NaN or infinite, ``sigma`` is negative, NaN or infinite, ``T`` or
        ``dt`` is not positive, ``T`` is not a multiple of ``dt``, or ``n_paths`` is below 1.
    TypeError
        If ``n_paths`` is not an integer or None.

    References
    ----------
    https://en.wikipedia.org/wiki/Black%E2%80%93Scholes_model

    Examples
    --------
    A stock worth 100 today, drift 5% and volatility 30%, simulated for 2 years in half-year steps:

    >>> from insurance_python import simulate_black_scholes
    >>> simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5, rng=1)
               Price
    Time
    0.0   100.000000
    0.5   107.875703
    1.0   128.736952
    1.5   138.430374
    2.0   105.259222
    """
    generator = as_generator(rng)
    S0 = check_positive("S0", S0)
    mu = check_finite("mu", mu)
    sigma = check_non_negative("sigma", sigma)
    N = check_time_grid(T, dt)  # number of steps
    time = np.linspace(0, T, N + 1)
    
    # Generate random shocks with standard deviation adjusted by sqrt(dt)
    n = check_n_paths(n_paths)
    random_shocks = standard_normals(generator, n, (N,)) # one row per step, one column per path
    
    # Calculate the increments in a vectorized manner
    increments = (mu - 0.5 * sigma ** 2) * dt + sigma* np.sqrt(dt)* random_shocks
    
    # Compute the cumulative product for the price path
    price_path = S0 * np.exp(np.vstack((np.zeros((1, n)), np.cumsum(increments, axis=0))))
    
    # Indexed by time like the short-rate simulators
    return paths_frame(time, {'Price': price_path}, n_paths)
