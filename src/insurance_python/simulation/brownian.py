"""Brownian motion: correlated multi-dimensional increments and one- or two-dimensional Wiener processes."""

import warnings
from typing import List, Union

import numpy as np

from .._random import as_generator
from .._deprecation import deprecated_alias

__all__ = ["correlated_brownian_motion", "BrownianMotion"]

def correlated_brownian_motion(mu:np.ndarray, E: np.ndarray, sampleSize: int, rng=None) ->np.ndarray:
    """
    Algorithm generates samples of increments from a correlated Brownian motion with a given mean and Variance-Covariance matrix (E). 
    The algorithm uses the fact that if you have n independent brownian motions, the samples given by "mu+ C*Z" are distributed as N(mu,E), where mu is the vector of means and C is the square root of the Variance-Covariance matrix.
    For calculating the square root of the VarCovar matrix, the Cholesky decomposition is implemented.

    Arguments:
        mu: Array with n elements containing the mean of each BM.
        E: n x n numpy array with the Variance-Covariance matrix.
        sampleSize: Integer representing the number of samples.
        rng: None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works.

    Returns:
        sampleSize x n numpy array containing sampled increments for the correlated Brownian motion.
    
    Raises:
        ValueError if E is not a square, symmetric, positive semi-definite matrix of finite numbers, or if mu does not have
        one element per Brownian motion (a single number is used for all of them).

    A singular E (a Brownian motion with zero variance, or perfectly correlated Brownian motions) is accepted.

    Note: 
    The algorithm is not optimized for speed. If this would be useful to you, let us know and we can extend the code.
    
    Example of use:
        import numpy as np
        np.random.seed(1)
        mu = [1, 2]
        VarCovar = np.matrix('1, 0.8; 0.8, 3')
        sampleSize = 5
        out = correlated_brownian_motion(mu, VarCovar, sampleSize)
        > [[ 2.62434536  2.35967826]
          [ 0.47182825 -0.07086308]
          [ 1.86540763 -0.84336473]
          [ 2.74481176  2.22646118]
          [ 1.3190391   1.87214124]]
    """
 
    rng = as_generator(rng)
    def Cholesky(X:np.ndarray, tol: float) ->np.ndarray:
        """
        Cholesky–Banachiewicz algorithm decomposes a Hermitian matrix into a product of a lower triangular matrix and its conjugate transpose.

        Arguments:
            X: n x n ndarray representing a symmetric positive semi-definite matrix that the user wants to decompose.
            tol: pivots up to tol are treated as zero (rounding errors of a singular matrix).

        Returns:
            n x n ndarray lower triangular matrix such that the matrix product between it and its conjugate transpose returns X.
        
        More info on: https://en.wikipedia.org/wiki/Cholesky_decomposition#The_Cholesky.E2.80.93Banachiewicz_and_Cholesky.E2.80.93Crout_algorithms
        """

        L = np.zeros_like(X)
        n = X.shape[0]

        for i in range(0, n):
            for j in range(0, i+1):
                sum = 0
                for k in range(0, j):
                    sum = sum+ L[i, k]*L[j, k]
                if (i==j):
                    d = X[i, i]-sum
                    # A zero pivot (up to rounding) means this Brownian motion is fully explained by the previous ones
                    L[i, j] = np.sqrt(d) if d > tol else 0.0
                elif L[j, j] > 0:
                    L[i, j] = 1.0/L[j, j] * (X[i, j]-sum)
                # else: a zero pivot. X is positive semi-definite (checked below), so X[i, j] - sum is 0 and L[i, j] stays 0
        return L

    # Validate the inputs. The Cholesky loop reads only the lower triangle of E, so an asymmetric E would be used silently
    E = np.asarray(E, dtype=float) # also accepts lists and np.matrix; an integer E would otherwise truncate the square roots
    mu = np.ravel(np.asarray(mu, dtype=float))
    if E.ndim != 2 or E.shape[0] != E.shape[1] or E.shape[0] == 0:
        raise ValueError("E must be a square n x n matrix")
    if not np.all(np.isfinite(E)):
        raise ValueError("E must contain only finite numbers")
    tol = 1e-12 * np.max(np.abs(E)) # rounding tolerance, relative to the size of E
    if not np.allclose(E, E.T, rtol=0, atol=tol):
        raise ValueError("E must be symmetric: E[i, j] must equal E[j, i]. Fill in both triangles of the matrix")
    if np.linalg.eigvalsh(E)[0] < -E.shape[0] * tol:
        raise ValueError("E must be positive semi-definite to be a Variance-Covariance matrix")
    if mu.size not in (1, E.shape[0]):
        raise ValueError(f"mu must have one element per Brownian motion ({E.shape[0]})")

    dim = E.shape[0]                                         # The number of Brownian motions (dimension) is the size of the Var-Covar matrix
    Z = rng.normal(0,1,(sampleSize, dim)) # Generate independent increments of a dim dimensional Brownian motion. np.random.seed() makes them reproducible
    Y = np.zeros((sampleSize, dim))                          # Predefine the final output
    L = Cholesky(E, tol)                                     # Calculate the square root of the Var-Covar matrix

    for iSample in range(sampleSize): # For each sample, calculate mu + L*Z
        Y[iSample] =np.transpose(mu) +  L @ np.transpose(Z[iSample])     
    return Y


class BrownianMotion():

    def __init__(self, x0: float = 0) -> None:

        self.x0 = float(x0)

    def generate_wiener_process(self, T: float = 1, dt: float = 0.001, rho: float = None, rng=None) -> Union[np.ndarray, List[np.ndarray]]:
        # GENERATE_WIENER_PROCESS calculates the sample paths of a one-dimensional Brownian motion or a two-dimensional Brownian motion with a correlation coefficient of rho.
        # The function's output are two sample paths (realisations) of such a process, recorded on increments specified by dt. 
        # W = generate_wiener_process(self, T, dt, rho)
        #
        # Arguments:   
        #   self = reference to the current instance of the class. This class includes the x0 parameter that specifies the starting value of the Brownian motion
        #   T    = float, specifying the maximum modeling time. ex. if T = 2 then modelling time will run from 0 to 2
        #   dt   = float, specifying the length of each subinterval. ex. dt=0.1, then the time grid is 0, 0.1, 0.2, ..., T. T must be a multiple of dt 
        #   rho  = float between -1 and 1, specifying the correlation coefficient of the Brownian motion. ex. rho = 0.4 means that two
        #          Brownian procesess on the same modeling time interval have a correlation coefficient of 0.4. Without rho (None) the output is one Brownian motion
        #          rng  = None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works.
        #
        # Returns:
        #   W = without rho, an ndarray of length N, where N = T/dt + 1 is the number of points on the time grid 0, dt, ..., T.
        #       With rho, a list of two such ndarrays, one for each Brownian motion. Every sample path starts at x0
        #
        # Example:
        # The user wants to generate discrete sample paths of two Brownian motions with a correlation coefficient of 0.4.
        #    The Brownian motions need to start at 0 at time 0 and run for 3 units of time with an increment of 0.5.
        #
        #   import numpy as np
        #   from insurance_python import BrownianMotion
        #   np.random.seed(0)
        #   BrownianMotion(x0 = 0).generate_wiener_process(3, 0.5, 0.4)
        #   [out] = [array([0.        , 1.24737338, 1.93944564, 3.26000856, 3.93182252,
        #           3.85883577, 3.96068996]),
        #           array([0.        , 0.75828086, 2.48737454, 2.38225126, 2.55288616,
        #           2.7897897 , 3.77300833])]
        #
        # For more information see https://en.wikipedia.org/wiki/Brownian_motion

        rng = as_generator(rng)
        if not dt > 0: # also rejects NaN
            raise ValueError("dt must be positive")
        steps = int(round(T / dt)) # number of subintervals of length dt. round() because e.g. 0.3 / 0.1 = 2.9999999999999996
        if steps < 1 or not np.isclose(steps * dt, T):
            raise ValueError("T must be a positive multiple of dt")
        if rho is not None and not -1 <= rho <= 1: # a correlation lies between -1 and 1; this also rejects NaN
            raise ValueError("rho must be a number between -1 and 1")
        # A Brownian motion starts at x0 and adds independent normal increments with variance dt. Each path is the cumulative sum
        # of its increments, with x0 put first so that the sums are added in the same order as a step-by-step loop would add them

        if rho is None: # if rho is empty, generate a one-dimensional Brownian motion

            dW = rng.normal(scale = np.sqrt(dt), size = steps)

            return np.cumsum(np.concatenate(([self.x0], dW)))

        else: # if rho is defined (including rho = 0), the output will be a 2-dimensional Brownian motion

            Z = rng.normal(scale = np.sqrt(dt), size = (steps, 2)) # two independent increments per step
            dW_1 = Z[:, 0]
            dW_2 = rho * Z[:, 0] + np.sqrt(1 - rho**2) * Z[:, 1] # entangle the second with the first to get correlation rho

            W_1 = np.cumsum(np.concatenate(([self.x0], dW_1))) # Generate first BM
            W_2 = np.cumsum(np.concatenate(([self.x0], dW_2))) # Generate second BM

            return [W_1, W_2]

    # Previous name of the method, kept so that existing code keeps working
    generate_weiner_process = generate_wiener_process

    def simulate_Vasicek_Two_Factor(self, *args, **kwargs):
        # Kept so that existing code keeps working; the model now lives in insurance_python.short_rates.vasicek
        warnings.warn(
            "BrownianMotion.simulate_Vasicek_Two_Factor is deprecated and will be removed in a future release; "
            "use insurance_python.simulate_vasicek_two_factor instead",
            DeprecationWarning,
            stacklevel=2,
        )
        from ..short_rates.vasicek import simulate_vasicek_two_factor

        return simulate_vasicek_two_factor(*args, **kwargs)


# Names used before the package existed. They still work but warn; they will be removed in a future release.
CorBrownian = deprecated_alias(correlated_brownian_motion, "CorBrownian")
