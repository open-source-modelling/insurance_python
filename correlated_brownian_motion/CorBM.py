import numpy as np 

def CorBrownian(mu:np.ndarray, E: np.ndarray, sampleSize: int) ->np.ndarray:
    """
    Algorithm generates samples of increments from a correlated Brownian motion with a given mean and Variance-Covariance matrix (E). 
    The algorithm uses the fact that if you have n independent brownian motions, the samples given by "mu+ C*Z" are distributed as N(mu,E), where mu is the vector of means and C is the square root of the Variance-Covariance matrix.
    For calculating the square root of the VarCovar matrix, the Cholesky decomposition is implemented.

    Arguments:
        mu: Array with n elements containing the mean of each BM.
        E: n x n numpy array with the Variance-Covariance matrix.
        sampleSize: Integer representing the number of samples.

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
        out = CorBrownian(mu, VarCovar, sampleSize)
        > [[ 2.62434536  2.35967826]
          [ 0.47182825 -0.07086308]
          [ 1.86540763 -0.84336473]
          [ 2.74481176  2.22646118]
          [ 1.3190391   1.87214124]]
    """
 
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
    Z = np.random.normal(0,1,(sampleSize, dim)) # Generate independent increments of a dim dimensional Brownian motion. np.random.seed() makes them reproducible
    Y = np.zeros((sampleSize, dim))                          # Predefine the final output
    L = Cholesky(E, tol)                                     # Calculate the square root of the Var-Covar matrix

    for iSample in range(sampleSize): # For each sample, calculate mu + L*Z
        Y[iSample] =np.transpose(mu) +  L @ np.transpose(Z[iSample])     
    return Y
