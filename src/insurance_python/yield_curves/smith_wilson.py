"""Smith-Wilson interpolation and extrapolation of interest rates, and calibration of its alpha parameter.

Based on the EIOPA technical documentation of the risk-free interest rate term structure.
"""

import numpy as np
import numpy.typing as npt
from .._deprecation import deprecated_alias

__all__ = ["wilson_kernel", "sw_calibrate", "sw_extrapolate", "alpha_gap", "calibrate_alpha"]

def wilson_kernel(u: npt.ArrayLike, v: npt.ArrayLike, alpha: float) -> np.ndarray:
    """
    Heart of the Wilson function for two sets of maturities.

    Calculates the matrix H of paragraph 134 of the EIOPA technical documentation, with element ``H[i, j]`` equal to
    ``0.5 * (alpha * (u_i + v_j) + exp(-alpha * (u_i + v_j)) - alpha * |u_i - v_j| - exp(-alpha * |u_i - v_j|))``.

    Parameters
    ----------
    u : numpy.ndarray
        The n_1 maturities of the rows, for example ``np.array([1, 3])``. A column vector is flattened.
    v : numpy.ndarray
        The n_2 maturities of the columns, for example ``np.array([1, 2, 3, 5])``. A column vector is flattened.
    alpha : float
        Convergence speed parameter, for example 0.05.

    Returns
    -------
    numpy.ndarray
        The n_1 x n_2 matrix H.

    References
    ----------
    EIOPA, Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure, EIOPA-BoS-22-409, September 2022. https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import wilson_kernel
    >>> wilson_kernel(np.array([1, 3]), np.array([1, 2]), 0.1).round(6)
    array([[0.009365, 0.01799 ],
           [0.025795, 0.050847]])
    """

    u = np.ravel(u)
    v = np.ravel(v)
    u_Mat = np.tile(u, [v.size, 1]).transpose()
    v_Mat = np.tile(v, [u.size, 1])

    # Return the heart of the Wilson function from paragraph 134
    return np.asarray(0.5 * (alpha * (u_Mat + v_Mat) + np.exp(-alpha * (u_Mat + v_Mat)) - alpha * np.absolute(u_Mat-v_Mat) - np.exp(-alpha * np.absolute(u_Mat-v_Mat))))


def sw_calibrate(r: npt.ArrayLike, M: npt.ArrayLike, ufr: float, alpha: float) -> np.ndarray:
    """
    Calibrate the Smith-Wilson algorithm to observed zero-coupon rates.

    Calculates the calibration vector ``b`` (paragraph 151 of the EIOPA technical documentation) that
    [`sw_extrapolate`][insurance_python.sw_extrapolate] uses to interpolate and extrapolate the curve.

    Parameters
    ----------
    r : numpy.ndarray
        The n observed annually compounded rates of zero-coupon bonds, for example ``np.array([0.0024, 0.0034])``.
    M : numpy.ndarray
        The n maturities, in years, of the bonds with rates ``r``. They must be positive. For example ``np.array([1, 3])``.
    ufr : float
        Ultimate forward rate, annually compounded, for example 0.042.
    alpha : float
        Convergence speed parameter. It must be positive, for example 0.05.

    Returns
    -------
    numpy.ndarray
        The calibration vector ``b``, with n elements.

    Raises
    ------
    ValueError
        If a maturity is zero, negative or NaN, or if ``alpha`` is not positive.

    Notes
    -----
    Column vectors (n x 1 arrays) are also accepted; they are flattened.

    References
    ----------
    EIOPA, Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure, EIOPA-BoS-22-409, September 2022. https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import sw_calibrate, sw_extrapolate
    >>> M_Obs = np.array([1, 2, 4, 5, 6, 7])
    >>> r_Obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> b = sw_calibrate(r_Obs, M_Obs, 0.04, 0.15)
    >>> sw_extrapolate(np.array([1, 3, 10, 20]), M_Obs, b, 0.04, 0.15).round(4)
    array([0.01  , 0.0264, 0.0485, 0.0507])
    """


    r = np.ravel(r)
    M = np.ravel(M)
    # A bond maturing at 0 is priced at 1 whatever its rate, so it carries no information: its row of H is zero and the
    # system below is singular, which used to give a meaningless b of the order of 1e14 instead of an error
    if not np.all(M > 0): # also rejects NaN
        raise ValueError("The observed maturities must be positive")
    # alpha = 0 makes H zero and the system singular; a negative alpha gives a curve that moves away from the ufr
    if not 0 < alpha < np.inf: # also rejects NaN
        raise ValueError("alpha must be a positive number")
    C = np.identity(M.size)
    p = (1+r) **(-M)                  # Transform rates to implied market prices of a ZCB bond
    d = np.exp(-np.log(1+ufr) * M)    # Calculate vector d described in paragraph 140
    Q = np.diag(d) @ C                # Matrix Q described in paragraph 141
    q = C.transpose() @ d             # Vector q described in paragraph 141
    H = wilson_kernel(M, M, alpha)          # Heart of the Wilson function from paragraph 134

    return np.linalg.solve(Q.transpose() @ H @ Q, p-q) # Calibration vector b from paragraph 151, solving the linear system rather than inverting the matrix


def sw_extrapolate(M_Target: np.ndarray, M_Obs: np.ndarray, b: np.ndarray, ufr: float, alpha: float) -> np.ndarray:
    """
    Interpolate and extrapolate zero-coupon rates with the Smith-Wilson algorithm.

    Calculates the rates at the maturities ``M_Target`` from the calibration vector ``b`` that
    [`sw_calibrate`][insurance_python.sw_calibrate] returned for the observed maturities ``M_Obs``
    (paragraph 149 of the EIOPA technical documentation).

    Parameters
    ----------
    M_Target : numpy.ndarray
        The k target maturities, in years. They must be non-negative. For example ``np.array([1, 2, 3, 5])``.
    M_Obs : numpy.ndarray
        The n observed maturities used to calibrate ``b``, for example ``np.array([1, 3])``.
    b : numpy.ndarray
        Calibration vector with n elements, from [`sw_calibrate`][insurance_python.sw_calibrate].
    ufr : float
        Ultimate forward rate, annually compounded, for example 0.042.
    alpha : float
        Convergence speed parameter. It must be positive, for example 0.05.

    Returns
    -------
    numpy.ndarray
        The k annually compounded zero-coupon rates at the maturities ``M_Target``. At maturity 0 the rate is the
        limit of the rates as the maturity goes to 0, ``exp(y(0)) - 1``, where ``y(0)`` is the zero spot intensity
        of paragraph 155.

    Raises
    ------
    ValueError
        If a target maturity is negative or NaN, or if ``alpha`` is not positive.

    Notes
    -----
    Column vectors (n x 1 arrays) are also accepted; they are flattened.

    References
    ----------
    EIOPA, Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure, EIOPA-BoS-22-409, September 2022. https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import sw_calibrate, sw_extrapolate
    >>> M_Obs = np.array([1, 2, 4, 5, 6, 7])
    >>> r_Obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> b = sw_calibrate(r_Obs, M_Obs, 0.04, 0.15)
    >>> sw_extrapolate(np.array([1, 3, 10, 20]), M_Obs, b, 0.04, 0.15).round(4)
    array([0.01  , 0.0264, 0.0485, 0.0507])
    """


    M_Target = np.ravel(M_Target).astype(float)
    M_Obs = np.ravel(M_Obs)
    b = np.ravel(b)
    if not np.all(M_Target >= 0): # also rejects NaN
        raise ValueError("The targeted maturities must be non-negative")
    # alpha = 0 makes H zero and the system singular; a negative alpha gives a curve that moves away from the ufr
    if not 0 < alpha < np.inf: # also rejects NaN
        raise ValueError("alpha must be a positive number")
    C = np.identity(M_Obs.size)
    d = np.exp(-np.log(1+ufr) * M_Obs)   # Calculate vector d described in paragraph 140
    Q = np.diag(d) @ C                   # Matrix Q described in paragraph 141
    H = wilson_kernel(M_Target, M_Obs, alpha)  # Heart of the Wilson function from paragraph 134
    p = np.exp(-np.log(1+ufr)* M_Target) + np.diag(np.exp(-np.log(1+ufr) * M_Target)) @ H @ Q @ b # Discount pricing function for targeted maturities from paragraph 149

    rates = np.empty(M_Target.size)
    positive = M_Target > 0
    rates[positive] = p[positive] ** (-1/ M_Target[positive]) -1 # Convert obtained prices to rates
    # At maturity 0 the rate p(t)^(-1/t) - 1 is undefined: p(0) = 1 and -1/t is infinite. Its limit is exp(y(0)) - 1, where
    # y(0) = ln(1+ufr) - alpha * (1 - exp(-alpha*M_Obs))' Q b is the zero spot intensity from paragraph 155
    y0 = np.log(1+ufr) - alpha * (1 - np.exp(-alpha * M_Obs)) @ Q @ b
    rates[~positive] = np.exp(y0) - 1
    return rates


def alpha_gap(M_Obs: npt.ArrayLike, r_Obs: npt.ArrayLike, ufr: float, alpha: float, Tau: float)->float:
    """
    Convergence gap of the Smith-Wilson curve minus the tolerance ``Tau``.

    The convergence gap g(alpha) is the distance, at the convergence point, between the continuously compounded
    forward rate of the extrapolated curve and the ufr (paragraph 160). The convergence point is
    ``max(U + 40, 60)`` years, where U is the longest observed maturity (paragraphs 122 and 159).
    [`calibrate_alpha`][insurance_python.calibrate_alpha] finds the alpha at which this function is zero.

    Parameters
    ----------
    M_Obs : numpy.ndarray
        The n observed maturities, in years, for example ``np.array([1, 3])``.
    r_Obs : numpy.ndarray
        The n observed annually compounded zero-coupon rates, for example ``np.array([0.0024, 0.0034])``.
    ufr : float
        Ultimate forward rate, for example 0.042.
    alpha : float
        Convergence speed parameter, for example 0.05.
    Tau : float
        Allowed gap between the forward rate at the convergence point and the ufr, for example 0.0001
        (1 basis point, as used by EIOPA).

    Returns
    -------
    float
        g(alpha) - Tau. Zero or below means that alpha meets the tolerance; above zero means it does not.

    Notes
    -----
    Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.

    References
    ----------
    EIOPA, Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure, EIOPA-BoS-22-409, September 2022. https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import alpha_gap
    >>> M_Obs = np.transpose(np.array([1, 2, 4, 5, 6, 7]))
    >>> r_Obs =  np.transpose(np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04]))
    >>> alfa = 0.15
    >>> ufr = 0.04
    >>> Tau = 0.0001
    >>> print(f"{alpha_gap(M_Obs, r_Obs, ufr, alfa, Tau):.6e}")
    -8.544212e-05

    The last digits can differ slightly between computers. The gap is 0.0001 - 0.0000854 = 0.0000146
    (0.15 basis points), so alpha = 0.15 meets the tolerance of 1 basis point.
    """
    
    M_Obs = np.ravel(M_Obs)                       # Accept column vectors as well as 1-dimensional arrays
    r_Obs = np.ravel(r_Obs)
    U = max(M_Obs)                                # Find maximum liquid maturity from input
    T = max(U + 40, 60)                             # Define the convergence point as defined in paragraph 122 and again in 159
    C = np.identity(M_Obs.size)                   # Construct cash flow matrix described in paragraph 139 assuming the input is ZCB bonds with notional value of 1
    d = np.exp(-np.log(1 + ufr) * M_Obs)            # Calculate vector d described in paragraph 140
    Q = np.diag(d) @ C                            # Matrix Q described in paragraph 141
    b = sw_calibrate(r_Obs, M_Obs, ufr, alpha)     # Calculate the calibration vector b using the equation from paragraph 151
    K = (1+alpha * M_Obs @ Q@ b) / (np.sinh(alpha * M_Obs.transpose())@ Q@ b) # Calculate kappa as defined in the paragraph 157
    return float(alpha/np.abs(1 - K*np.exp(alpha*T))-Tau) # Gap g(alpha) at the convergence point from paragraph 160, minus the tolerance Tau

def calibrate_alpha(xStart: float, xEnd: float, M_Obs: npt.ArrayLike, r_Obs: npt.ArrayLike, ufr: float, Tau: float, Precision: float, maxIter: int)->float:
    """
    Find the convergence speed alpha with the bisection method.

    Searches ``[xStart, xEnd]`` for the alpha at which the convergence gap of
    [`alpha_gap`][insurance_python.alpha_gap] equals ``Tau``. EIOPA uses the lowest alpha (at least 0.05) that
    meets the tolerance (paragraphs 123 and 161).

    Parameters
    ----------
    xStart : float
        Lowest allowed alpha, for example 0.05.
    xEnd : float
        Highest allowed alpha, for example 0.8.
    M_Obs : numpy.ndarray
        The n observed maturities, in years, for example ``np.array([1, 3])``.
    r_Obs : numpy.ndarray
        The n observed annually compounded zero-coupon rates, for example ``np.array([0.0024, 0.0034])``.
    ufr : float
        Ultimate forward rate, for example 0.042.
    Tau : float
        Allowed gap between the forward rate at the convergence point and the ufr, for example 0.0001.
    Precision : float
        Precision of the root: the search stops when the interval is narrower than twice this value.
    maxIter : int
        Maximum number of bisection steps, so that the search always ends.

    Returns
    -------
    float
        The calibrated alpha. If the curve is already within ``Tau`` of the ufr at ``xStart``, ``xStart`` is returned.

    Raises
    ------
    ValueError
        If the gap is larger than ``Tau`` for every alpha in ``[xStart, xEnd]``.
    RuntimeError
        If the method does not converge within ``maxIter`` steps.

    Notes
    -----
    Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.

    References
    ----------
    EIOPA, Technical documentation of the methodology to derive EIOPA's risk-free interest rate term structure, EIOPA-BoS-22-409, September 2022. https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation

    https://en.wikipedia.org/wiki/Bisection_method

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import calibrate_alpha
    >>> M_Obs = np.transpose(np.array([1, 2, 4, 5, 6, 7]))
    >>> r_Obs =  np.transpose(np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04]))
    >>> xStart = 0.05
    >>> xEnd = 0.5
    >>> maxIter = 1000
    >>> ufr = 0.04
    >>> Precision = 0.0000000001
    >>> Tau = 0.0001
    >>> print(f"{calibrate_alpha(xStart, xEnd, M_Obs, r_Obs, ufr, Tau, Precision, maxIter):.8f}")
    0.11549789
    """

    yStart = alpha_gap(M_Obs, r_Obs, ufr, xStart, Tau) # Check if the initial point is a solution
    yEnd = alpha_gap(M_Obs, r_Obs, ufr, xEnd, Tau) # Check if the final point is a solution
    if np.abs(yStart) < Precision:
        return xStart # If initial point already satisfies the conditions return start point
    if np.abs(yEnd) < Precision:
        return xEnd # If final point already satisfies the conditions return end point
    if np.sign(yStart) == np.sign(yEnd): # The interval does not bracket a root
        if yStart < 0:
            return xStart # The curve is already within Tau of the ufr at the lowest allowed alpha. EIOPA uses the lowest alpha (at least 0.05) that meets the tolerance (paragraphs 123 and 161)
        raise ValueError("The gap to the ufr is larger than Tau for every alpha in [xStart, xEnd]; increase xEnd")
    iIter = 0
    while iIter <= maxIter:
        xMid = (xEnd+xStart)/2 # calculate mid-point 
        yMid = alpha_gap(M_Obs, r_Obs, ufr, xMid, Tau) # What is the solution at midpoint

        if (yMid == 0 or (xEnd-xStart)/2 < Precision): # Solution found
            return xMid
        else: # Solution not found
            iIter += 1
            if np.sign(yMid) == np.sign(yStart): # If the start point and the middle point have the same sign, then the root must be in the second half of the interval   
                xStart = xMid
            else: # If the start point and the middle point have a different sign than by mean value theorem the interval must contain at least one root
                xEnd = xMid
    raise RuntimeError("Method failed to converge within maxIter iterations")


# Names used before the package existed. They still work but warn; they will be removed in a future release.
SWHeart = deprecated_alias(wilson_kernel, "SWHeart")
SWCalibrate = deprecated_alias(sw_calibrate, "SWCalibrate")
SWExtrapolate = deprecated_alias(sw_extrapolate, "SWExtrapolate")
Galfa = deprecated_alias(alpha_gap, "Galfa")
BisectionAlpha = deprecated_alias(calibrate_alpha, "BisectionAlpha")
