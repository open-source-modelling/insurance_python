"""One-factor Dothan model of the short rate."""

import numpy as np
import pandas as pd

from .._random import RNGLike, as_generator
from .._deprecation import deprecated_alias

__all__ = ["simulate_dothan_one_factor"]

def simulate_dothan_one_factor(r0: float = 0.1, a: float = 1.0, sigma: float = 0.2, T: float = 52, dt: float = 0.1, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate a path of the short rate with the one-factor Dothan model.

    The rate follows the geometric Brownian motion ``dr = -a * r * dt + sigma * r * dW``. It is simulated exactly,
    ``r(t + dt) = r(t) * exp((-a - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z)`` with Z standard normal, so the
    rate stays positive.

    Parameters
    ----------
    r0 : float, default 0.1
        Starting rate.
    a : float, default 1.0
        Market price of risk. It enters the dynamics as the drift coefficient ``-a``.
    sigma : float, default 0.2
        Relative volatility of the rate.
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
        One column, ``"Interest Rate"``, indexed by ``"Time"`` from 0 to ``T`` in steps of ``dt``.

    Raises
    ------
    ValueError
        If ``T`` or ``dt`` is not positive, or ``T`` is not a multiple of ``dt``.

    References
    ----------
    https://quant.stackexchange.com/questions/16017/for-the-dothan-model-eqbt-infty

    Examples
    --------
    >>> from insurance_python import simulate_dothan_one_factor
    >>> simulate_dothan_one_factor(0.1, 1.0, 0.2, 2, 0.5, rng=1)
          Interest Rate
    Time
    0.0        0.100000
    0.5        0.063057
    1.0        0.042531
    1.5        0.026762
    2.0        0.013365
    """
    generator = as_generator(rng)
    if not (0 < T < np.inf and 0 < dt < np.inf): # also rejects NaN. A negative T with a negative dt would pass the check below
        raise ValueError("T and dt must be positive numbers")
    steps = int(round(T / dt)) # number of subintervals of length dt. round() because e.g. 0.3 / 0.1 = 2.9999999999999996
    if steps < 1 or not np.isclose(steps * dt, T):
        raise ValueError("T must be a positive multiple of dt")
    N = steps + 1 # number of end-points of subintervals of length dt between 0 and max modelling time T

    time, delta_t = np.linspace(0, T, num = N, retstep = True)

    r = np.ones(N) * r0

    for t in range(1,N):
        # Exact step of the geometric Brownian motion: lognormal with mean r[t-1] * exp(-a*delta_t) and
        # variance mean^2 * (exp(sigma^2*delta_t) - 1), the same moments as before but never negative
        r[t] = r[t-1] * np.exp((-a - 0.5*sigma**2)*delta_t + sigma*np.sqrt(delta_t)*generator.normal(loc = 0,scale = 1))

    data = {'Time' : time, 'Interest Rate' : r}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True

    return interest_rate_simulation


# Names used before the package existed. They still work but warn; they will be removed in a future release.
simulate_Dothan_One_Factor = deprecated_alias(simulate_dothan_one_factor, "simulate_Dothan_One_Factor")
