"""Smith-Wilson interpolation and extrapolation of interest rates, and calibration of its alpha parameter.

Based on the EIOPA technical documentation of the risk-free interest rate term structure.
"""

import numpy as np

from .._deprecation import deprecated_alias

__all__ = ["wilson_kernel", "sw_calibrate", "sw_extrapolate", "alpha_gap", "calibrate_alpha"]

def wilson_kernel(u: np.ndarray, v: np.ndarray, alpha: float) -> np.ndarray:
    """
    Calculate the heart of the Wilson function.

    Calculates the matrix H (Heart of the Wilson function) for maturities specified by vectors u and v.
    The formula is taken from the EIOPA technical specifications paragraph 134.

    Arguments:
        u: 1-dimensional ndarray of n_1 maturities. Example: u = np.array([1, 3])
        v: 1-dimensional ndarray of n_2 maturities. Example: v = np.array([1, 2, 3, 5])
        alpha: Floating number representing the convergence speed parameter alpha. Example: alpha = 0.05

    Returns:
        n_1 x n_2 ndarray representing the Heart of the Wilson function for selected maturities and parameter alpha.
        H is calculated as described in paragraph 134 of the EIOPA documentation.

    Column vectors (n x 1 ndarrays) are also accepted; they are flattened.

    For more information, see:
    https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
    """

    u = np.ravel(u)
    v = np.ravel(v)
    u_Mat = np.tile(u, [v.size, 1]).transpose()
    v_Mat = np.tile(v, [u.size, 1])

    # Return the heart of the Wilson function from paragraph 134
    return 0.5 * (alpha * (u_Mat + v_Mat) + np.exp(-alpha * (u_Mat + v_Mat)) - alpha * np.absolute(u_Mat-v_Mat) - np.exp(-alpha * np.absolute(u_Mat-v_Mat)))


def sw_calibrate(r: np.ndarray, M: np.ndarray, ufr: float, alpha: float) -> np.ndarray:
    """
    Calculate the calibration vector using the Smith-Wilson algorithm.

    Calculates the calibration vector `b` used for interpolation and extrapolation of rates.

    Arguments:
        r: 1-dimensional ndarray of n rates for which you wish to calibrate the algorithm. Each rate belongs to an observable zero-coupon bond with a known maturity. Example: r = np.array([0.0024, 0.0034])
        M: 1-dimensional ndarray of the n maturities of bonds that have rates provided in the input `r`. They must be positive. Example: M = np.array([1, 3])
        ufr: Floating number representing the ultimate forward rate. Example: ufr = 0.042
        alpha: Floating number representing the convergence speed parameter alpha. Example: alpha = 0.05

    Returns:
        1-dimensional ndarray of n elements representing the calibration vector needed for interpolation and extrapolation. Example: b = np.array([14, -21])

    Raises:
        ValueError if an observed maturity is zero, negative or NaN.

    Column vectors (n x 1 ndarrays) are also accepted; they are flattened.

    For more information, refer to the documentation at:
    https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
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
    Interpolate or extrapolate rates for targeted maturities using the Smith-Wilson algorithm.

    Calculates the rates for maturities specified in `M_Target` using the calibration vector `b` obtained
    from observed bond maturities in `M_Obs`.

    Arguments:
        M_Target: 1-dimensional ndarray of the k targeted bond maturities of interest. They must be non-negative. Example: M_Target = np.array([1, 2, 3, 5])
        M_Obs: 1-dimensional ndarray of the n observed bond maturities used for calibrating the calibration vector `b`. Example: M_Obs = np.array([1, 3])
        b: 1-dimensional ndarray of n elements representing the calibration vector calculated on observed bonds.
        ufr: Floating number representing the ultimate forward rate. Example: ufr = 0.042
        alpha: Floating number representing the convergence speed parameter alpha. Example: alpha = 0.05

    Returns:
        1-dimensional ndarray of k elements representing the targeted rates for zero-coupon bonds. Each rate belongs to a targeted
        zero-coupon bond with a maturity from `M_Target`. Example: r = np.array([0.0024, 0.0029, 0.0034, 0.0039])
        For maturity 0 the rate is the limit of the rates as the maturity goes to 0, exp(y(0)) - 1, where y(0) is the
        zero spot intensity from paragraph 155.

    Raises:
        ValueError if a targeted maturity is negative or NaN.

    Column vectors (n x 1 ndarrays) are also accepted; they are flattened.

    For more information, refer to the documentation at:
    https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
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


def alpha_gap(M_Obs: np.ndarray, r_Obs: np.ndarray, ufr: float, alpha: float, Tau: float)->float:
    """
    Calculates the convergence gap of the Smith-Wilson curve minus the tolerance Tau.

    The convergence gap g(alpha) is the distance at the convergence point between the forward rate of the curve extrapolated
    with the Smith-Wilson algorithm and the ufr, both continuously compounded (paragraph 160). The convergence point is
    max(U + 40, 60) years, where U is the longest observed maturity (paragraphs 122 and 159).
    The function returns g(alpha) - Tau; calibrate_alpha finds the alpha at which it is zero.

    Args:
        M_Obs = 1-dimensional ndarray of n maturities of bonds, that have rates provided in input (r_Obs). Ex. M_Obs = np.array([1, 3])
        r_Obs = 1-dimensional ndarray of n rates, for which you wish to calibrate the algorithm. Each rate belongs to an observable Zero-Coupon Bond with a known maturity. Ex. r_Obs = np.array([0.0024, 0.0034])
        ufr =   1 x 1 floating number, representing the ultimate forward rate. Ex. ufr = 0.042
        alpha = 1 x 1 floating number representing the convergence speed parameter alpha. Ex. alpha = 0.05
        Tau =   1 x 1 floating number representing the allowed gap between the forward rate at the convergence point and the ufr. Ex. Tau = 0.0001 (1 basis point, as used by EIOPA)

    Returns:
        1 x 1 floating number g(alpha) - Tau. A value of zero or below means that alpha meets the tolerance Tau;
        a positive value means that it does not.

    Example of use:
        >>> import numpy as np
        >>> from insurance_python import alpha_gap
        >>> M_Obs = np.transpose(np.array([1, 2, 4, 5, 6, 7]))
        >>> r_Obs =  np.transpose(np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04]))
        >>> alfa = 0.15
        >>> ufr = 0.04
        >>> Tau = 0.0001
        >>> print(f"{alpha_gap(M_Obs, r_Obs, ufr, alfa, Tau):.6e}")
        -8.544212e-05

        The last digits can differ slightly between computers. The gap is 0.0001 - 0.0000854 = 0.0000146 (0.15 basis points),
        so alpha = 0.15 meets the tolerance of 1 basis point.

    For more information see https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation
    
    Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.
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
    return( alpha/np.abs(1 - K*np.exp(alpha*T))-Tau) # Gap g(alpha) at the convergence point from paragraph 160, minus the tolerance Tau

def calibrate_alpha(xStart: float, xEnd: float, M_Obs: np.ndarray, r_Obs: np.ndarray, ufr: float, Tau: float, Precision: float, maxIter: int)->float:
    """
    Bisection root finding algorithm for finding the root of a function. The function here is the allowed difference between the ultimate forward rate and the extrapolated curve using Smith & Wilson.

    Args:
        xStart =    1 x 1 floating number representing the minimum allowed value of the convergence speed parameter alpha. Ex. alpha = 0.05
        xEnd =      1 x 1 floating number representing the maximum allowed value of the convergence speed parameter alpha. Ex. alpha = 0.8
        M_Obs =     1-dimensional ndarray of n maturities of bonds, that have rates provided in input (r). Ex. M_Obs = np.array([1, 3])
        r_Obs =     1-dimensional ndarray of n rates, for which you wish to calibrate the algorithm. Each rate belongs to an observable Zero-Coupon Bond with a known maturity. Ex. r_Obs = np.array([0.0024, 0.0034])
        ufr  =      1 x 1 floating number, representing the ultimate forward rate. Ex. ufr = 0.042
        Tau =       1 x 1 floating number representing the allowed difference between ufr and actual curve. Ex. Tau = 0.00001
        Precision = 1 x 1 floating number representing the precision of the calculation. Higher the precision, more accurate the estimation of the root
        maxIter =   1 x 1 positive integer representing the maximum number of iterations allowed. This is to prevent an infinite loop in case the method does not converge to a solution         
    
    Returns:
        1 x 1 floating number representing the optimal value of the parameter alpha. If the curve is already within Tau
        of the ufr at xStart, xStart is returned.

    Raises:
        ValueError if the gap is larger than Tau for every alpha in [xStart, xEnd].
        RuntimeError if the method does not converge within maxIter iterations.

    Example of use:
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

    For more information see https://www.eiopa.europa.eu/document/download/df541a50-a9e7-458b-86ae-6ad16c2d6a29_en?filename=16-09-2022%20Technical%20documentation and https://en.wikipedia.org/wiki/Bisection_method
     
    Implemented by Gregor Fabjan from Qnity Consultants on 17/12/2021.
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
