"""One-factor Hull-White model of the short rate."""

import numpy as np
import numpy.typing as npt
import pandas as pd

from .._checks import check_non_negative, check_positive
from .._random import RNGLike, as_generator

__all__ = ["simulate_hull_white_one_factor"]

def simulate_hull_white_one_factor(t: npt.ArrayLike, f: npt.ArrayLike, *, a: float, sigma: float, rng: RNGLike = None) -> pd.DataFrame:
    """
    Simulate a path of the short rate with the one-factor Hull-White model.

    The model is ``dr = (theta(t) - a * r) * dt + sigma * dW``, where ``theta(t)`` is chosen so that the model
    reproduces today's term structure. The short rate is simulated as ``r(t) = x(t) + alpha(t)``, where
    ``dx = -a * x * dt + sigma * dW`` starts at ``x(0) = 0`` and is simulated exactly, and
    ``alpha(t) = f(0, t) + sigma^2 / (2 * a^2) * (1 - exp(-a * t))^2``. Today's short rate is therefore ``f(0, 0)``.

    Parameters
    ----------
    t : array_like
        Times, in years from today, at which the rate is simulated. They must be non-negative and strictly
        increasing. With ``t[0] = 0`` the first value is today's short rate ``f(0, 0)``.
    f : array_like
        Today's instantaneous forward rates ``f(0, t)`` at the times ``t``.
    a : float
        Speed of mean reversion. It must be positive: deviations from ``alpha(t)`` die out like ``exp(-a * t)``.
        Keyword-only.
    sigma : float
        Absolute volatility of the short rate, in units of the rate: 0.01 means changes of about 1 percentage
        point a year. It must be non-negative; 0 gives the forward curve. Keyword-only.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    pandas.DataFrame
        One column, ``"Interest Rate"``, indexed by ``"Time"`` (the values of ``t``).

    Raises
    ------
    ValueError
        If ``a`` is not positive, ``sigma`` is negative, ``t`` and ``f`` are not non-empty one-dimensional arrays
        of the same length, contain NaN or infinite values, or ``t`` is negative or not strictly increasing.

    References
    ----------
    https://en.wikipedia.org/wiki/Hull%E2%80%93White_model

    Examples
    --------
    Flat forward rates of 3%, volatility 1 percentage point a year and ``a = 0.04``, in annual steps:

    >>> import numpy as np
    >>> from insurance_python import simulate_hull_white_one_factor
    >>> simulate_hull_white_one_factor(np.arange(0, 5), np.full(5, 0.03), a=0.04, sigma=0.01, rng=1)
          Interest Rate
    Time
    0.0        0.030000
    1.0        0.038103
    2.0        0.041163
    3.0        0.028172
    4.0        0.037418
    """

    generator = as_generator(rng)
    a = check_positive("a", a) # a = 0 is a different model (Ho-Lee) that needs other formulas
    sigma = check_non_negative("sigma", sigma)
    t = np.asarray(t, dtype=float)
    f = np.asarray(f, dtype=float)
    if t.ndim != 1 or t.size == 0 or t.shape != f.shape:
        raise ValueError("t and f must be non-empty one-dimensional arrays of the same length")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(f))):
        raise ValueError("t and f must be finite numbers")
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("t must be non-negative and strictly increasing")

    alpha = f + sigma**2/(2*a**2)*(1-np.exp(-a*t))**2 # deterministic shift that makes the model fit today's curve
    x = np.zeros(t.shape[0])
    x_prev, t_prev = 0.0, 0.0 # x starts at 0 today (t = 0)
    for el in range(t.shape[0]):
        deltat = t[el] - t_prev
        mean = x_prev * np.exp(-a*deltat)
        var = sigma**2/(2*a) * (1 - np.exp(-2*a*deltat))
        x[el] = generator.normal(mean, np.sqrt(var))
        x_prev, t_prev = x[el], t[el]
    r = x + alpha

    data = {'Time' : t, 'Interest Rate' : r}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True
    return interest_rate_simulation
