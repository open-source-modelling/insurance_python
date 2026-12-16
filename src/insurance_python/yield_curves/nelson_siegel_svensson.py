"""Nelson-Siegel-Svensson model of the yield curve."""

from typing import Sequence

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from collections.abc import Sequence
from .._deprecation import deprecated_alias

__all__ = ["nss_curve", "nss_loss", "nss_fit"]

def nss_curve(T: npt.ArrayLike, beta0: float, beta1: float, beta2: float, beta3: float, lambda0: float, lambda1: float):
    """
    Nelson-Siegel-Svensson rates at the maturities ``T``.

    Parameters
    ----------
    T : array_like
        Maturities, in years, at which to calculate the rates.
    beta0 : float
        Level factor: the long-term rate.
    beta1 : float
        Slope factor. The rate at maturity 0 is ``beta0 + beta1``.
    beta2 : float
        First curvature factor.
    beta3 : float
        Second curvature factor (the Svensson extension).
    lambda0 : float
        First shape parameter, which sets where the first hump lies. It must be positive.
    lambda1 : float
        Second shape parameter, which sets where the second hump lies. It must be positive.

    Returns
    -------
    numpy.ndarray
        The rates at the maturities ``T``, with the shape of ``T``. At ``T = 0`` the rate is the limit
        ``beta0 + beta1``.

    Notes
    -----
    Implemented by Gregor Fabjan from Qnity Consultants on 11/07/2023.

    References
    ----------
    Bank for International Settlements, Zero-coupon yield curves: technical documentation, BIS Papers No 25, 2005. https://www.bis.org/publ/bppdf/bispap25l.pdf

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import nss_curve
    >>> nss_curve(np.array([0, 1, 5, 10]), 0.04, -0.02, 0.01, 0.005, 2.0, 8.0).round(6)
    array([0.02    , 0.026353, 0.036549, 0.039368])
    """
    T = np.asarray(T, dtype=float)

    def slope_loading(lam:float)-> np.ndarray:
        # (1 - exp(-T/lam)) / (T/lam), which tends to 1 as T tends to 0
        x = T / lam
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x == 0, 1.0, (1 - np.exp(-x)) / x)

    alpha1 = slope_loading(lambda0)
    alpha2 = alpha1 - np.exp(-T/lambda0)
    alpha3 = slope_loading(lambda1) - np.exp(-T/lambda1)

    return beta0 + beta1*alpha1 + beta2*alpha2 + beta3*alpha3

def nss_loss(params: Sequence[float] | np.ndarray, TimeVec: npt.ArrayLike, YieldVec: npt.ArrayLike):
    """
    Sum of squared differences between the Nelson-Siegel-Svensson curve and observed rates.

    This is the objective that [`nss_fit`][insurance_python.nss_fit] minimises.

    Parameters
    ----------
    params : sequence of float
        The six parameters in the order ``(beta0, beta1, beta2, beta3, lambda0, lambda1)``.
    TimeVec : array_like
        The n maturities at which the rates ``YieldVec`` were observed.
    YieldVec : array_like
        The n observed rates.

    Returns
    -------
    float
        The sum of squared differences between the curve and the observed rates.

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import nss_curve, nss_loss
    >>> T = np.array([1, 5, 10])
    >>> params = [0.04, -0.02, 0.01, 0.005, 2.0, 8.0]
    >>> float(nss_loss(params, T, nss_curve(T, *params)))
    0.0
    """

    return float(np.sum((nss_curve(TimeVec, params[0], params[1], params[2], params[3], params[4], params[5])-YieldVec)**2))

def nss_fit(beta0: float, beta1: float, beta2: float, beta3: float, lambda0: float, lambda1: float, TimeVec: npt.ArrayLike, YieldVec: npt.ArrayLike) -> np.ndarray:
    """
    Fit the Nelson-Siegel-Svensson parameters to observed rates.

    Minimises [`nss_loss`][insurance_python.nss_loss] with the Nelder-Mead method of ``scipy.optimize.minimize``,
    starting from the given parameters. The shape parameters ``lambda0`` and ``lambda1`` are kept positive.

    Parameters
    ----------
    beta0 : float
        Starting value of the level factor: the long-term rate.
    beta1 : float
        Starting value of the slope factor. The rate at maturity 0 is ``beta0 + beta1``.
    beta2 : float
        Starting value of the first curvature factor.
    beta3 : float
        Starting value of the second curvature factor (the Svensson extension).
    lambda0 : float
        Starting value of the first shape parameter, which sets where the first hump lies. It must be positive.
    lambda1 : float
        Starting value of the second shape parameter, which sets where the second hump lies. It must be positive.
    TimeVec : array_like
        The n maturities at which the rates ``YieldVec`` were observed.
    YieldVec : array_like
        The n observed rates.

    Returns
    -------
    numpy.ndarray
        The six fitted parameters ``(beta0, beta1, beta2, beta3, lambda0, lambda1)``.

    Raises
    ------
    RuntimeError
        If the optimisation does not converge.

    Notes
    -----
    Implemented by Gregor Fabjan from Qnity Consultants on 11/07/2023.

    References
    ----------
    Bank for International Settlements, Zero-coupon yield curves: technical documentation, BIS Papers No 25, 2005. https://www.bis.org/publ/bppdf/bispap25l.pdf

    https://docs.scipy.org/doc/scipy/reference/optimize.minimize-neldermead.html

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import nss_fit, nss_loss
    >>> T = np.array([1, 2, 3, 5, 7, 10, 20, 30])
    >>> observed = np.array([0.026, 0.029, 0.031, 0.035, 0.037, 0.039, 0.041, 0.041])
    >>> start = [0.03, -0.01, 0.0, 0.0, 1.0, 5.0]
    >>> params = nss_fit(*start, T, observed)
    >>> len(params)
    6
    >>> bool(nss_loss(params, T, observed) < nss_loss(start, T, observed))
    True
    """

    bounds = [(None, None)] * 4 + [(1e-6, None)] * 2 # the shape parameters lambda0 and lambda1 must be positive
    opt_sol = minimize(nss_loss, x0=np.array([beta0, beta1, beta2, beta3, lambda0, lambda1]), args = (TimeVec, YieldVec), method="Nelder-Mead", bounds = bounds)
    if (opt_sol.success):
        return np.asarray(opt_sol.x)
    else:
        raise RuntimeError("The Nelder-Mead optimization did not converge: " + str(opt_sol.message))


# Names used before the package existed. They still work but warn; they will be removed in a future release.
NelsonSiegelSvensson = deprecated_alias(nss_curve, "NelsonSiegelSvensson")
NSSGoodFit = deprecated_alias(nss_loss, "NSSGoodFit")
NSSMinimize = deprecated_alias(nss_fit, "NSSMinimize")
