"""Smith-Wilson interpolation and extrapolation of interest rates, and calibration of its alpha parameter.

Based on the EIOPA technical documentation of the risk-free interest rate term structure.
"""

import numpy as np
import numpy.typing as npt

__all__ = ["wilson_kernel", "sw_calibrate", "sw_extrapolate", "alpha_gap", "calibrate_alpha", "sw_curve"]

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


def sw_calibrate(maturities: npt.ArrayLike, rates: npt.ArrayLike, *, ufr: float, alpha: float) -> np.ndarray:
    """
    Calibrate the Smith-Wilson algorithm to observed zero-coupon rates.

    Calculates the calibration vector ``b`` (paragraph 151 of the EIOPA technical documentation) that
    [`sw_extrapolate`][insurance_python.sw_extrapolate] uses to interpolate and extrapolate the curve.

    Parameters
    ----------
    maturities : array_like
        The n maturities, in years, of the observed zero-coupon bonds. They must be positive. For example
        ``np.array([1, 3])``.
    rates : array_like
        The n observed annually compounded zero-coupon rates at ``maturities``, for example
        ``np.array([0.0024, 0.0034])``.
    ufr : float
        Ultimate forward rate, annually compounded, for example 0.042. Keyword-only.
    alpha : float
        Convergence speed parameter. It must be positive, for example 0.05. Keyword-only;
        [`calibrate_alpha`][insurance_python.calibrate_alpha] finds the value EIOPA uses.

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
    >>> maturities = np.array([1, 2, 4, 5, 6, 7])
    >>> rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> b = sw_calibrate(maturities, rates, ufr=0.04, alpha=0.15)
    >>> sw_extrapolate(np.array([1, 3, 10, 20]), maturities, b, ufr=0.04, alpha=0.15).round(4)
    array([0.01  , 0.0264, 0.0485, 0.0507])
    """


    M = np.ravel(maturities)
    r = np.ravel(rates)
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


def sw_extrapolate(target_maturities: npt.ArrayLike, maturities: npt.ArrayLike, b: npt.ArrayLike, *, ufr: float, alpha: float) -> np.ndarray:
    """
    Interpolate and extrapolate zero-coupon rates with the Smith-Wilson algorithm.

    Calculates the rates at ``target_maturities`` from the calibration vector ``b`` that
    [`sw_calibrate`][insurance_python.sw_calibrate] returned for the observed ``maturities``
    (paragraph 149 of the EIOPA technical documentation).

    Parameters
    ----------
    target_maturities : array_like
        The k maturities, in years, at which to calculate the rates. They must be non-negative. For example
        ``np.array([1, 2, 3, 5])``.
    maturities : array_like
        The n observed maturities that were used to calibrate ``b``, for example ``np.array([1, 3])``.
    b : array_like
        Calibration vector with n elements, from [`sw_calibrate`][insurance_python.sw_calibrate].
    ufr : float
        Ultimate forward rate, annually compounded, for example 0.042. Keyword-only, and the same as in the calibration.
    alpha : float
        Convergence speed parameter. It must be positive, for example 0.05. Keyword-only, and the same as in the
        calibration.

    Returns
    -------
    numpy.ndarray
        The k annually compounded zero-coupon rates at ``target_maturities``. At maturity 0 the rate is the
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
    >>> maturities = np.array([1, 2, 4, 5, 6, 7])
    >>> rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> b = sw_calibrate(maturities, rates, ufr=0.04, alpha=0.15)
    >>> sw_extrapolate(np.array([1, 3, 10, 20]), maturities, b, ufr=0.04, alpha=0.15).round(4)
    array([0.01  , 0.0264, 0.0485, 0.0507])
    """


    M_Target = np.ravel(target_maturities).astype(float)
    M_Obs = np.ravel(maturities)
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


def alpha_gap(maturities: npt.ArrayLike, rates: npt.ArrayLike, *, ufr: float, alpha: float, tau: float = 1e-4) -> float:
    """
    Convergence gap of the Smith-Wilson curve minus the tolerance ``tau``.

    The convergence gap g(alpha) is the distance, at the convergence point, between the continuously compounded
    forward rate of the extrapolated curve and the ufr (paragraph 160). The convergence point is
    ``max(U + 40, 60)`` years, where U is the longest observed maturity (paragraphs 122 and 159).
    [`calibrate_alpha`][insurance_python.calibrate_alpha] finds the alpha at which this function is zero.

    Parameters
    ----------
    maturities : array_like
        The n observed maturities, in years, for example ``np.array([1, 3])``.
    rates : array_like
        The n observed annually compounded zero-coupon rates at ``maturities``, for example
        ``np.array([0.0024, 0.0034])``.
    ufr : float
        Ultimate forward rate, for example 0.042. Keyword-only.
    alpha : float
        Convergence speed parameter, for example 0.05. Keyword-only.
    tau : float, default 0.0001
        Allowed gap between the forward rate at the convergence point and the ufr. The default is 1 basis point,
        as used by EIOPA. Keyword-only.

    Returns
    -------
    float
        g(alpha) - tau. Zero or below means that alpha meets the tolerance; above zero means it does not.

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
    >>> maturities = np.array([1, 2, 4, 5, 6, 7])
    >>> rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> print(f"{alpha_gap(maturities, rates, ufr=0.04, alpha=0.15, tau=0.0001):.6e}")
    -8.544212e-05

    The last digits can differ slightly between computers. The gap is 0.0001 - 0.0000854 = 0.0000146
    (0.15 basis points), so alpha = 0.15 meets the tolerance of 1 basis point.
    """
    
    M_Obs = np.ravel(maturities)                  # Accept column vectors as well as 1-dimensional arrays
    r_Obs = np.ravel(rates)
    U = max(M_Obs)                                # Find maximum liquid maturity from input
    T = max(U + 40, 60)                             # Define the convergence point as defined in paragraph 122 and again in 159
    C = np.identity(M_Obs.size)                   # Construct cash flow matrix described in paragraph 139 assuming the input is ZCB bonds with notional value of 1
    d = np.exp(-np.log(1 + ufr) * M_Obs)            # Calculate vector d described in paragraph 140
    Q = np.diag(d) @ C                            # Matrix Q described in paragraph 141
    b = sw_calibrate(M_Obs, r_Obs, ufr=ufr, alpha=alpha) # Calculate the calibration vector b using the equation from paragraph 151
    K = (1+alpha * M_Obs @ Q@ b) / (np.sinh(alpha * M_Obs.transpose())@ Q@ b) # Calculate kappa as defined in the paragraph 157
    return float(alpha/np.abs(1 - K*np.exp(alpha*T))-tau) # Gap g(alpha) at the convergence point from paragraph 160, minus the tolerance tau

def calibrate_alpha(maturities: npt.ArrayLike, rates: npt.ArrayLike, *, ufr: float, alpha_min: float = 0.05, alpha_max: float = 0.5, tau: float = 1e-4, tol: float = 1e-10, max_iter: int = 1000) -> float:
    """
    Find the convergence speed alpha with the bisection method.

    Searches ``[alpha_min, alpha_max]`` for the alpha at which the convergence gap of
    [`alpha_gap`][insurance_python.alpha_gap] equals ``tau``. EIOPA uses the lowest alpha (at least 0.05) that
    meets the tolerance (paragraphs 123 and 161).

    Parameters
    ----------
    maturities : array_like
        The n observed maturities, in years, for example ``np.array([1, 3])``.
    rates : array_like
        The n observed annually compounded zero-coupon rates at ``maturities``, for example
        ``np.array([0.0024, 0.0034])``.
    ufr : float
        Ultimate forward rate, for example 0.042. Keyword-only, like all the arguments below.
    alpha_min : float, default 0.05
        Lowest allowed alpha. The default is EIOPA's lower bound.
    alpha_max : float, default 0.5
        Highest allowed alpha.
    tau : float, default 0.0001
        Allowed gap between the forward rate at the convergence point and the ufr. The default is 1 basis point,
        as used by EIOPA.
    tol : float, default 1e-10
        Precision of the root: the search stops when the interval is narrower than twice this value.
    max_iter : int, default 1000
        Maximum number of bisection steps, so that the search always ends.

    Returns
    -------
    float
        The calibrated alpha. If the curve is already within ``tau`` of the ufr at ``alpha_min``, ``alpha_min`` is
        returned.

    Raises
    ------
    ValueError
        If the gap is larger than ``tau`` for every alpha in ``[alpha_min, alpha_max]``.
    RuntimeError
        If the method does not converge within ``max_iter`` steps.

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
    >>> maturities = np.array([1, 2, 4, 5, 6, 7])
    >>> rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> print(f"{calibrate_alpha(maturities, rates, ufr=0.04):.8f}")
    0.11549789
    """

    yStart = alpha_gap(maturities, rates, ufr=ufr, alpha=alpha_min, tau=tau) # Check if the initial point is a solution
    yEnd = alpha_gap(maturities, rates, ufr=ufr, alpha=alpha_max, tau=tau) # Check if the final point is a solution
    if np.abs(yStart) < tol:
        return alpha_min # If initial point already satisfies the conditions return start point
    if np.abs(yEnd) < tol:
        return alpha_max # If final point already satisfies the conditions return end point
    if np.sign(yStart) == np.sign(yEnd): # The interval does not bracket a root
        if yStart < 0:
            return alpha_min # The curve is already within tau of the ufr at the lowest allowed alpha. EIOPA uses the lowest alpha (at least 0.05) that meets the tolerance (paragraphs 123 and 161)
        raise ValueError("The gap to the ufr is larger than tau for every alpha in [alpha_min, alpha_max]; increase alpha_max")
    iIter = 0
    while iIter <= max_iter:
        alpha_mid = (alpha_max+alpha_min)/2 # calculate mid-point 
        yMid = alpha_gap(maturities, rates, ufr=ufr, alpha=alpha_mid, tau=tau) # What is the solution at midpoint

        if (yMid == 0 or (alpha_max-alpha_min)/2 < tol): # Solution found
            return alpha_mid
        else: # Solution not found
            iIter += 1
            if np.sign(yMid) == np.sign(yStart): # If the start point and the middle point have the same sign, then the root must be in the second half of the interval   
                alpha_min = alpha_mid
            else: # If the start point and the middle point have a different sign than by mean value theorem the interval must contain at least one root
                alpha_max = alpha_mid
    raise RuntimeError("Method failed to converge within max_iter iterations")


def sw_curve(maturities: npt.ArrayLike, rates: npt.ArrayLike, target_maturities: npt.ArrayLike, *, ufr: float, alpha: float | None = None) -> np.ndarray:
    """
    Smith-Wilson zero-coupon rates at ``target_maturities``, from observed rates, in one call.

    Calibrates the curve with [`sw_calibrate`][insurance_python.sw_calibrate] and calculates the rates with
    [`sw_extrapolate`][insurance_python.sw_extrapolate]. Without ``alpha``, it is first calibrated with
    [`calibrate_alpha`][insurance_python.calibrate_alpha] and its EIOPA defaults: the lowest alpha of at least 0.05
    whose forward rate is within 1 basis point of the ufr at the convergence point.

    Parameters
    ----------
    maturities : array_like
        The n observed maturities, in years. They must be positive. For example ``np.array([1, 3])``.
    rates : array_like
        The n observed annually compounded zero-coupon rates at ``maturities``, for example
        ``np.array([0.0024, 0.0034])``.
    target_maturities : array_like
        The k maturities, in years, at which to calculate the rates. They must be non-negative.
    ufr : float
        Ultimate forward rate, annually compounded, for example 0.042. Keyword-only.
    alpha : float, optional
        Convergence speed parameter. Keyword-only. If it is not given (None), it is calibrated with
        ``calibrate_alpha(maturities, rates, ufr=ufr)``. To calibrate it with other settings, call
        [`calibrate_alpha`][insurance_python.calibrate_alpha] and pass its result.

    Returns
    -------
    numpy.ndarray
        The k annually compounded zero-coupon rates at ``target_maturities``.

    Raises
    ------
    ValueError
        If a maturity is not valid, ``alpha`` is not positive, or no alpha in the default search interval meets
        the tolerance.

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import sw_curve
    >>> maturities = np.array([1, 2, 4, 5, 6, 7])
    >>> rates = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
    >>> sw_curve(maturities, rates, np.array([1, 3, 10, 20]), ufr=0.04, alpha=0.15).round(4)
    array([0.01  , 0.0264, 0.0485, 0.0507])

    Without ``alpha``, it is calibrated first (here to 0.1155):

    >>> sw_curve(maturities, rates, np.array([1, 3, 10, 20, 60]), ufr=0.04).round(4)
    array([0.01  , 0.0264, 0.049 , 0.053 , 0.0458])
    """
    if alpha is None:
        alpha = calibrate_alpha(maturities, rates, ufr=ufr)
    b = sw_calibrate(maturities, rates, ufr=ufr, alpha=alpha)
    return sw_extrapolate(target_maturities, maturities, b, ufr=ufr, alpha=alpha)
