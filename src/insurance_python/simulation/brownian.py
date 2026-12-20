"""Brownian motion: correlated multi-dimensional increments and one- or two-dimensional Wiener processes."""

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from .._checks import check_correlation, check_time_grid
from .._paths import check_n_paths, paths_frame, standard_normals
from .._random import RNGLike, as_generator

__all__ = ["correlated_brownian_motion", "BrownianMotion"]

def correlated_brownian_motion(mu: npt.ArrayLike, E: npt.ArrayLike, n_samples: int, rng: RNGLike = None) -> np.ndarray:
    """
    Sample increments of a correlated multi-dimensional Brownian motion.

    If Z holds n independent standard normal samples, ``mu + C @ Z`` is normal with mean ``mu`` and covariance
    ``E = C @ C.T``. The square root C of ``E`` is calculated with the Cholesky decomposition.

    Parameters
    ----------
    mu : array_like
        Mean of each of the n Brownian motions. A single number is used for all of them.
    E : array_like
        The n x n variance-covariance matrix. It must be symmetric and positive semi-definite; a singular
        matrix (a Brownian motion with zero variance, or perfectly correlated ones) is accepted.
    n_samples : int
        Number of samples.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    numpy.ndarray
        An ``n_samples`` x n array of sampled increments.

    Raises
    ------
    ValueError
        If ``E`` is not a square, symmetric, positive semi-definite matrix of finite numbers, or ``mu`` does not
        have one element per Brownian motion.

    References
    ----------
    https://en.wikipedia.org/wiki/Brownian_motion

    https://en.wikipedia.org/wiki/Cholesky_decomposition

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import correlated_brownian_motion
    >>> E = np.array([[1, 0.8], [0.8, 3]])
    >>> correlated_brownian_motion([1, 2], E, 3, rng=1)
    array([[1.34558419, 3.5386611 ],
           [1.33043708, 0.26240154],
           [1.90535587, 3.41001832]])
    """
 
    generator = as_generator(rng)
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
    Z = generator.normal(0,1,(n_samples, dim)) # Generate independent increments of a dim dimensional Brownian motion. np.random.seed() makes them reproducible
    Y = np.zeros((n_samples, dim))                          # Predefine the final output
    L = Cholesky(E, tol)                                     # Calculate the square root of the Var-Covar matrix

    for iSample in range(n_samples): # For each sample, calculate mu + L*Z
        Y[iSample] =np.transpose(mu) +  L @ np.transpose(Z[iSample])     
    return Y


class BrownianMotion:
    """
    Sample paths of a one- or two-dimensional Brownian motion (Wiener process).

    Parameters
    ----------
    x0 : float, default 0
        Starting value of every path.

    Examples
    --------
    >>> from insurance_python import BrownianMotion
    >>> BrownianMotion(x0=0).generate_wiener_process(2, 0.5, rng=0)
                 W
    Time
    0.0   0.000000
    0.5   0.088905
    1.0  -0.004508
    1.5   0.448340
    2.0   0.522515
    """
    def __init__(self, x0: float = 0) -> None:

        self.x0 = float(x0)

    def generate_wiener_process(self, T: float = 1, dt: float = 0.001, rho: float | None = None, rng: RNGLike = None,
                                *, n_paths: int | None = None) -> pd.DataFrame:
        """
        Sample paths of one Brownian motion, or of two correlated Brownian motions.

        Each path starts at ``x0`` and adds independent normal increments with variance ``dt``.

        Parameters
        ----------
        T : float, default 1
            End of the path.
        dt : float, default 0.001
            Time step. ``T`` must be a multiple of ``dt``.
        rho : float, optional
            Correlation of two Brownian motions, between -1 and 1. Without it (None) one Brownian motion is returned.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
            Source of random numbers. An integer seed or a Generator gives reproducible results without changing
            NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
            still makes results reproducible.
        n_paths : int, optional
            Number of paths, keyword-only. None (the default) simulates one path and returns one column per
            Brownian motion. An integer returns that many paths, all computed at once; see Returns. The paths are
            the same as those of ``n_paths`` calls without ``n_paths`` that share one Generator.

        Returns
        -------
        pandas.DataFrame
            The values at the times 0, ``dt``, ..., ``T``, indexed by ``"Time"`` like the other simulators. Without
            ``rho`` the quantity is ``"W"``; with ``rho`` there are two, ``"W1"`` and ``"W2"``, one for each
            Brownian motion. Without ``n_paths`` there is one column per quantity. With ``n_paths`` the columns are
            a MultiIndex of the quantity and the path number (level ``"Path"``, from 0), so ``frame["W"]`` has one
            column per path.

        Raises
        ------
        ValueError
            If ``dt`` is not positive, ``T`` is not a positive multiple of ``dt``, ``rho`` is not between -1 and 1,
            or ``n_paths`` is below 1.
        TypeError
            If ``n_paths`` is not an integer or None.

        References
        ----------
        https://en.wikipedia.org/wiki/Brownian_motion

        Examples
        --------
        Two Brownian motions with correlation 0.4, from time 0 to 2 in steps of 0.5:

        >>> from insurance_python import BrownianMotion
        >>> BrownianMotion(x0=0).generate_wiener_process(2, 0.5, 0.4, rng=0)
                    W1        W2
        Time
        0.0   0.000000  0.000000
        0.5   0.088905 -0.050052
        1.0   0.541752  0.199070
        1.5   0.162976  0.281900
        2.0   1.085044  1.264506

        Three paths of one Brownian motion:

        >>> BrownianMotion(x0=0).generate_wiener_process(2, 0.5, rng=0, n_paths=3)["W"].round(4)
        Path       0       1       2
        Time
        0.0   0.0000  0.0000  0.0000
        0.5   0.0889 -0.3788 -0.4976
        1.0  -0.0045 -0.1231 -1.3924
        1.5   0.4483  0.7990 -1.8331
        2.0   0.5225  1.4687 -1.8039
        """
        generator = as_generator(rng)
        n = check_n_paths(n_paths)
        time, paths = _wiener_paths(self.x0, T, dt, rho, generator, n)
        names = ['W'] if rho is None else ['W1', 'W2']
        return paths_frame(time, dict(zip(names, paths, strict=True)), n_paths)


def _wiener_paths(x0: float, T: float, dt: float, rho: float | None, generator: Any, n_paths: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    The time grid and the paths of one Brownian motion, or of two with correlation ``rho``.

    Each path is an array with one row per time and one column per path. Shared by ``generate_wiener_process`` and
    ``simulate_vasicek_two_factor``.
    """
    steps = check_time_grid(T, dt) # number of subintervals of length dt
    if rho is not None:
        rho = check_correlation("rho", rho)
    time = np.linspace(0, T, steps + 1) # the same time grid as the other simulators
    start = np.full((1, n_paths), float(x0))
    # A Brownian motion starts at x0 and adds independent normal increments with variance dt. Each path is the cumulative sum
    # of its increments, with x0 put first so that the sums are added in the same order as a step-by-step loop would add them

    if rho is None: # if rho is empty, generate a one-dimensional Brownian motion

        dW = np.sqrt(dt) * standard_normals(generator, n_paths, (steps,)) # (steps, n_paths)

        return time, [np.cumsum(np.concatenate((start, dW)), axis=0)]

    # if rho is defined (including rho = 0), the output will be a 2-dimensional Brownian motion
    Z = np.sqrt(dt) * standard_normals(generator, n_paths, (steps, 2)) # two independent increments per step: (steps, 2, n_paths)
    dW_1 = Z[:, 0, :]
    dW_2 = rho * Z[:, 0, :] + np.sqrt(1 - rho**2) * Z[:, 1, :] # entangle the second with the first to get correlation rho

    W_1 = np.cumsum(np.concatenate((start, dW_1)), axis=0) # Generate first BM
    W_2 = np.cumsum(np.concatenate((start, dW_2)), axis=0) # Generate second BM

    return time, [W_1, W_2]
