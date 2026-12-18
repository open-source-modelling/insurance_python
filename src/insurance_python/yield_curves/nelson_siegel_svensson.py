"""Nelson-Siegel-Svensson model of the yield curve."""

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from collections.abc import Sequence
from typing import NamedTuple

__all__ = ["nss_curve", "nss_loss", "nss_fit", "NSSParams"]

def nss_curve(maturities: npt.ArrayLike, beta0: float, beta1: float, beta2: float, beta3: float, lambda0: float, lambda1: float)-> np.ndarray:
    """
    Nelson-Siegel-Svensson rates at ``maturities``.

    Parameters
    ----------
    maturities : array_like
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
        The rates at ``maturities``, with the same shape. At maturity 0 the rate is the limit ``beta0 + beta1``.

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
    maturities = np.asarray(maturities, dtype=float)

    def slope_loading(lam:float)-> np.ndarray:
        # (1 - exp(-t/lam)) / (t/lam), which tends to 1 as the maturity t tends to 0
        x = maturities / lam
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(x == 0, 1.0, (1 - np.exp(-x)) / x)

    alpha1 = slope_loading(lambda0)
    alpha2 = alpha1 - np.exp(-maturities/lambda0)
    alpha3 = slope_loading(lambda1) - np.exp(-maturities/lambda1)

    rates: np.ndarray = beta0 + beta1*alpha1 + beta2*alpha2 + beta3*alpha3 # an array, like maturities
    return rates

def nss_loss(params: Sequence[float] | np.ndarray, maturities: npt.ArrayLike, rates: npt.ArrayLike)-> float:
    """
    Sum of squared differences between the Nelson-Siegel-Svensson curve and observed rates.

    This is the objective that [`nss_fit`][insurance_python.nss_fit] minimises.

    Parameters
    ----------
    params : sequence of float
        The six parameters in the order ``(beta0, beta1, beta2, beta3, lambda0, lambda1)``.
    maturities : array_like
        The n maturities, in years, at which ``rates`` were observed.
    rates : array_like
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

    return float(np.sum((nss_curve(maturities, params[0], params[1], params[2], params[3], params[4], params[5])-rates)**2))

class NSSParams(NamedTuple):
    """
    The six parameters of the Nelson-Siegel-Svensson curve, as [`nss_fit`][insurance_python.nss_fit] returns them.

    A named tuple, so ``params.beta0`` reads one parameter and ``nss_curve(maturities, *params)`` unpacks all six.
    """

    beta0: float
    """Level factor: the long-term rate."""
    beta1: float
    """Slope factor. The rate at maturity 0 is ``beta0 + beta1``."""
    beta2: float
    """First curvature factor."""
    beta3: float
    """Second curvature factor (the Svensson extension)."""
    lambda0: float
    """First shape parameter, which sets where the first hump lies."""
    lambda1: float
    """Second shape parameter, which sets where the second hump lies."""


# Shape parameters (lambda0, lambda1) tried when nss_fit has no starting point. Nelder-Mead finds a local minimum
# near its start, so several starts find a better fit more reliably than one
_DEFAULT_LAMBDAS = [(l0, l1) for l0 in (0.5, 1.0, 2.0, 5.0) for l1 in (2.0, 5.0, 10.0, 20.0) if l1 > l0]


def nss_fit(maturities: npt.ArrayLike, rates: npt.ArrayLike, *, start: Sequence[float] | None = None) -> NSSParams:
    """
    Fit the Nelson-Siegel-Svensson parameters to observed rates.

    Minimises [`nss_loss`][insurance_python.nss_loss] with the Nelder-Mead method of ``scipy.optimize.minimize``.
    The shape parameters ``lambda0`` and ``lambda1`` are kept positive.

    Parameters
    ----------
    maturities : array_like
        The n maturities, in years, at which ``rates`` were observed.
    rates : array_like
        The n observed rates.
    start : sequence of 6 floats, optional
        Starting values ``(beta0, beta1, beta2, beta3, lambda0, lambda1)``, for example an ``NSSParams`` from an
        earlier fit. Keyword-only. If it is not given (None), the fit starts from the data, with ``beta0`` the
        rate at the longest maturity, ``beta1`` the rate at the shortest maturity minus ``beta0`` and the
        curvature factors 0, and is repeated for several pairs of shape parameters (``lambda0`` from 0.5 to 5,
        ``lambda1`` from 2 to 20). The best fit is returned.

    Returns
    -------
    NSSParams
        The six fitted parameters, a named tuple ``(beta0, beta1, beta2, beta3, lambda0, lambda1)``.

    Raises
    ------
    ValueError
        If ``start`` does not have 6 elements.
    RuntimeError
        If the optimisation does not converge (from any of the starting points).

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
    >>> from insurance_python import nss_curve, nss_fit
    >>> maturities = np.array([1, 2, 3, 5, 7, 10, 20, 30])
    >>> rates = np.array([0.026, 0.029, 0.031, 0.035, 0.037, 0.039, 0.041, 0.041])
    >>> params = nss_fit(maturities, rates)
    >>> bool(np.allclose(nss_curve(maturities, *params), rates, atol=1e-3))
    True
    >>> round(params.beta0 + params.beta1, 2)  # the fitted rate at maturity 0
    0.02

    A starting point of your own, for example the result of an earlier fit:

    >>> params = nss_fit(maturities, rates, start=[0.03, -0.01, 0.0, 0.0, 1.0, 5.0])
    """
    maturities = np.ravel(np.asarray(maturities, dtype=float))
    rates = np.ravel(np.asarray(rates, dtype=float))
    if start is None:
        level = rates[np.argmax(maturities)]
        slope = rates[np.argmin(maturities)] - level
        starts = [np.array([level, slope, 0.0, 0.0, l0, l1]) for l0, l1 in _DEFAULT_LAMBDAS]
    else:
        if np.size(start) != 6:
            raise ValueError("start must have 6 elements: beta0, beta1, beta2, beta3, lambda0 and lambda1")
        starts = [np.asarray(start, dtype=float)]

    bounds = [(None, None)] * 4 + [(1e-6, None)] * 2 # the shape parameters lambda0 and lambda1 must be positive
    best = None
    message = ""
    for x0 in starts:
        opt_sol = minimize(nss_loss, x0=x0, args=(maturities, rates), method="Nelder-Mead", bounds=bounds)
        if not opt_sol.success:
            message = str(opt_sol.message)
            continue
        if best is None or opt_sol.fun < best.fun:
            best = opt_sol
    if best is None:
        raise RuntimeError("The Nelder-Mead optimization did not converge: " + message)
    return NSSParams(*(float(v) for v in best.x))
