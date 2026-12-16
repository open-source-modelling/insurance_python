"""Singular spectrum analysis (SSA) of time series: decomposition, reconstruction and forecasting."""

import importlib
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from .._random import RNGLike, as_generator

__all__ = ["SSA"]

class _OptionalModule:
    """Import a plotting library the first time it is used, so the package works without it."""

    def __init__(self, name:str)->None:
        self._name = name

    def __getattr__(self, attribute:str) -> Any:
        try:
            module = importlib.import_module(self._name)
        except ImportError as error:
            raise ImportError(
                f"Plotting needs {self._name.split('.')[0]}; install it with: pip install insurance-python[plot]"
            ) from error
        return getattr(module, attribute)


plt = _OptionalModule("matplotlib.pyplot")
sns = _OptionalModule("seaborn")

class SSA:
    """
    Basic singular spectrum analysis (SSA) of a time series.

    SSA is a model-free technique that decomposes a series into a small number of interpretable components, such as
    a slowly varying trend, oscillations and noise. Basic SSA has four steps:

    1. Embedding: the centred series is turned into its trajectory (Hankel) matrix, with ``L0 + 1`` rows.
    2. Singular value decomposition of the trajectory matrix. These two steps run when the object is created.
    3. Grouping of the eigen-triples, see [`grouping`][insurance_python.SSA.grouping].
    4. Diagonal averaging back to series, see [`hankelization`][insurance_python.SSA.hankelization].

    [`reconstruction`][insurance_python.SSA.reconstruction] rebuilds the signal from chosen eigen-triples, and
    [`forecast`][insurance_python.SSA.forecast] extends it with the linear recurrent formula, with bootstrap
    confidence intervals. Diagnostics: [`wcorrelation`][insurance_python.SSA.wcorrelation],
    [`plotSingularValues`][insurance_python.SSA.plotSingularValues],
    [`scatterplotsEigenvectors`][insurance_python.SSA.scatterplotsEigenvectors],
    [`crossval_r0`][insurance_python.SSA.crossval_r0], [`crossval_L0`][insurance_python.SSA.crossval_L0] and
    [`backtest`][insurance_python.SSA.backtest].

    The plotting methods need matplotlib and seaborn: ``pip install insurance-python[plot]``.

    Parameters
    ----------
    x : numpy.ndarray
        The time series, a 1-dimensional array or a row or column vector.
    L0 : int or None
        Number of lags (window length minus 1). If it is larger than half the number of observations it is
        reduced to ``N / 2`` with a warning; None sets it to ``N / 2``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers for the residual bootstrap of [`forecast`][insurance_python.SSA.forecast].
        An integer seed or a Generator gives reproducible results without changing NumPy's global random state.
        None (the default) uses NumPy's global random state.

    Attributes
    ----------
    N : int
        Number of observations.
    mX : float
        Mean of the series.
    x : numpy.ndarray
        The centred series, a (1, N) row vector.
    L : int
        Number of lags actually used.
    H : numpy.ndarray
        Trajectory (Hankel) matrix of the centred series.
    U, S, V : numpy.ndarray
        Singular value decomposition of ``H``: ``H = U @ S @ V.T``.

    Raises
    ------
    TypeError
        If ``x`` is not a numeric numpy array, or ``L0`` is not an integer.
    ValueError
        If ``x`` is not a vector, or ``L0`` is below 1.

    References
    ----------
    N. Golyandina, V. Nekrutkin and A. Zhigljavsky (2001), Analysis of Time Series Structure: SSA and Related
    Techniques, Chapman and Hall/CRC.

    https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5136637

    Examples
    --------
    A trend plus a 12-period cycle, reconstructed from 3 eigen-triples and forecast 4 periods ahead:

    >>> import numpy as np
    >>> from insurance_python import SSA
    >>> x = np.sin(np.arange(60) * 2 * np.pi / 12) + np.arange(60) / 30
    >>> ssa = SSA(x, 24, rng=0)
    >>> print(ssa.reconstruction(3)[0, :4].round(4))
    [0.4768 0.9367 1.2629 1.3665]
    >>> xM, xCi, xSamp = ssa.forecast(3, 4, num_samp=50)
    >>> xM.shape, xCi.shape, xSamp.shape
    ((1, 64), (2, 4), (50, 4))
    """

    def __init__(self, x: npt.ArrayLike, L0: int | None, rng: RNGLike = None)-> None:
    
        # Random numbers for the residual bootstrap of forecast (None, an integer seed or a numpy.random.Generator;
        # None uses NumPy's global random state, so np.random.seed still works)
        self.generator = as_generator(rng)
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected input to be a numpy.ndarray, but got {type(x).__name__}")

        self.mustBeNumericArray(x)

        if x.ndim == 1:
            x = x[np.newaxis, :]  # ensure row vector
        elif x.shape[0] > x.shape[1]:
            x = x.T  # transpose to row vector

        self.N = x.size

        self.mX = np.mean(x)
        
        x = x - np.mean(x) 
        
        # L0 has no default value, but L0 = None sets it to N/2, the largest allowed value
        if L0 is None:
            L0 = int(np.floor(self.N/2))
        
        L0 = self.validateL0(L0)
        
        Hx = self.embedding(x,L0)
        
        U, S, V = np.linalg.svd(Hx,full_matrices=False)
        Vt = V.transpose()
        S = np.diag(S)
        self.L = L0
        self.x = x
        self.U = U
        self.S = S
        self.V = Vt
        self.H = Hx 


    def mustBeNumericArray(self, x:np.ndarray)-> bool:
        """
        Check that ``x`` is a numeric numpy vector.

        Raises
        ------
        TypeError
            If ``x`` is not a numeric numpy array.
        ValueError
            If ``x`` is not a 1-dimensional array or a row or column vector.
        """

        if not isinstance(x, np.ndarray) or not np.issubdtype(x.dtype, np.number):
            raise TypeError("Array must be a numeric numpy array vector")

        if x.ndim == 1:
            return True

        if x.ndim != 2:
            raise ValueError("Array must be a numeric numpy array vector")

        [n,m] = x.shape
        if min(n,m)>1 or n == m:
            raise ValueError("Array must be a numeric numpy array vector")

        return True
    
    def validateL0(self, L0: int)->int:
        """
        Check the number of lags ``L0`` and return it as an int.

        A value larger than half the number of observations is reduced to ``N / 2`` with a warning.

        Raises
        ------
        TypeError
            If ``L0`` is not an integer.
        ValueError
            If ``L0`` is below 1.
        """

        # Check if L0 is an integer. Numpy integers, such as the best_L0 returned by crossval_L0, are integers too
        if isinstance(L0, bool) or not isinstance(L0, (int, np.integer)):
            raise TypeError("L0 is not an integer")

        # Make sure L0 is positive
        if L0 < 1:
            raise ValueError("L0 must be at least 1")
        L = int(L0)

        # Check if L0 is less than N/2
        N2 = np.floor(self.N /2)

        if L>N2:
            warnings.warn(f"L0 = {L} is larger than half the number of observations, N/2 = {int(N2)}. Reducing it to {int(N2)}",
                          stacklevel=3) # point at the code that created the SSA object
            L = int(N2)

        return L
                
    def embedding(self, x: np.ndarray, L0: int)-> np.ndarray:
        """
        Trajectory (Hankel) matrix of a series.

        Parameters
        ----------
        x : numpy.ndarray
            The series, a (1, N) row vector.
        L0 : int
            Number of lags.

        Returns
        -------
        numpy.ndarray
            The ``(L0 + 1) x (N - L0)`` matrix whose columns are the overlapping windows of ``x``.
        """

        N = x.shape[1]  # Get length from the second dimension
        
        # Construct the Hankel matrix
        Hx = np.array([x[0, i:N - L0 + i] for i in range(L0 + 1)])
        
        return Hx
    
    def reconstruction(self, r0:npt.ArrayLike)-> np.ndarray:
        """
        Reconstruct the signal from a subset of eigen-triples.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.

        Returns
        -------
        numpy.ndarray
            The reconstructed series, a (1, N) row vector, with the mean added back.
        """
        r = self.validateR0(r0)
        Sr = np.diag(self.S)
        Sr = np.diag(Sr[r].flatten())
        y = self.U[:,r.flatten()] @ Sr @ self.V[:,r.flatten()].transpose()
        y = self.hankelization(y)     
        y = y + self.mX
        return np.asarray(y)
    
    def validateR0(self, r0: npt.ArrayLike)-> np.ndarray:
        """
        Check ``r0`` and turn it into 0-based eigen-triple indices.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.

        Returns
        -------
        numpy.ndarray
            A (1, k) array of 0-based indices.

        Raises
        ------
        ValueError
            If ``r0`` is empty, not integer, negative, or selects more than the first ``L`` eigen-triples.
        """
        if r0 is None:
            raise ValueError("r0 must be a non-empty array or scalar")

        # Convert to numpy array
        r0_arr = np.atleast_1d(np.asarray(r0))

        if r0_arr.size == 0:
            raise ValueError("r0 must be a non-empty array or scalar")

        # Check if integer valued and all non-negative
        if not np.issubdtype(r0_arr.dtype, np.integer) or np.any(r0_arr < 0):
            raise ValueError(f"r0 must be a non-empty, non-negative, integer array or scalar. Got: {r0!r} instead.")

        if np.ndim(r0) == 0: # Scalar: use the first r0 eigen-triples
            if r0_arr[0] < 1:
                raise ValueError("A scalar r0 is the number of eigen-triples and must be at least 1")
            self.checkMaxSingularValues(r0_arr)
            return np.arange(0, int(r0_arr[0]))[np.newaxis,:]

        # Array: 0-based indices of the eigen-triples. The highest allowed index is L - 1, so at most the first L of the
        # L + 1 eigen-triples can be used: the same limit as a scalar r0, and as the MATLAB original (1-based indices up to L).
        # Selecting all L + 1 makes nu2 = 1 in forecastRecursive, and the forecast is made of rounding errors.
        # U always has at least L columns (L <= N/2), so this bound also covers the case where there are only L eigen-triples.
        max_index = self.L - 1
        if np.max(r0_arr) > max_index:
            raise ValueError(f"r0 contains index {int(np.max(r0_arr))}, but the eigen-triples that can be used are numbered 0 to {max_index}")
        return r0_arr.astype(int).reshape(1, -1)
        
    def checkMaxSingularValues(self, r0: int | np.ndarray | None =None)-> list[Any]:
        """
        Check that ``r0`` uses at most ``L`` eigen-triples.

        The recursive forecast needs the last unit vector to lie outside the space spanned by the selected
        eigenvectors, which fails when all ``L + 1`` are selected.

        Returns
        -------
        list
            ``[True, L]``: the check passed, and the largest number of eigen-triples allowed.

        Raises
        ------
        ValueError
            If the largest value in ``r0`` is above ``L``.
        """
        max_singular_values = self.L
        ft = False
        if r0 is None:
            ft = True
            return [ft, max_singular_values]    
        
        if np.max(r0)>self.L:
                raise ValueError(f"r0 must be at most L = {self.L}: the SSA recursive forecast needs the last unit vector e_{self.L + 1} "
                                    f"to lie outside the space spanned by the selected left singular vectors (the eigenvectors), "
                                    f"which fails when all {self.L + 1} are selected. Got {int(np.max(r0))}")
        else:
            ft = True 

        return [ft, max_singular_values]        
    

    def grouping(self, G: np.ndarray, display:str = "on")-> np.ndarray:
        """
        Group eigen-triples into components.

        Eigen-triples with the same number in ``G`` are summed into one component; those with 0 are left out. For
        example ``G = np.array([1, 1, 2, 0, 0, 0, 0, 0])`` sums the first two eigen-triples into component 1 and puts
        the third in component 2.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each of the ``L + 1`` eigen-triples. The numbers must run from 1 without gaps.
        display : {"on", "off"}, default "on"
            "on" plots the components (needs matplotlib).

        Returns
        -------
        numpy.ndarray
            One row per group. The components are those of the centred series: if every eigen-triple belongs to a
            group, ``y.sum(axis=0) + mX`` is the original series.
        """
        G = self.validateG0(G)
        m = int(np.max(G))
        n = self.U.shape[0] + self.V.shape[0] - 1
        y = np.zeros((m, n))
        allPos = np.array(range(0, self.L + 1))
        for ii in range(1, m+1):
            tmp_pos = allPos[G == ii] 
            tmp_d = np.diag(self.S)[np.newaxis,]
            tmp_u = self.U[:, tmp_pos] * tmp_d[0,tmp_pos] # scale each column of U by its singular value
            tmp_y = tmp_u @ self.V[:,tmp_pos].transpose()
            y[ii-1, :] = self.hankelization(tmp_y) # the mean is not added, so that the components add up to the centred series


        if display == 'on':
            plt.figure(figsize=(8, 2 * m))  # Adjust figure size as needed
            
            for ii in range(0, m):
                plt.subplot(m, 1, ii + 1)
                plt.plot(y[ii, :])
                plt.xlim([0, self.N])
                plt.title(f'Component {ii + 1}')
                plt.xlabel('Obs')
                plt.ylabel(f'$x_{{{ii + 1}}}$')     
            plt.tight_layout()
            plt.show()

        return y

    def bootstrap(self, r: npt.ArrayLike, m: int)->np.ndarray:
        """
        Bootstrap copies of the series from the residuals of the reconstructed signal.

        The series is regressed on the signal reconstructed from ``r`` eigen-triples with ordinary least squares, and
        the residuals are resampled with replacement and added to the signal.

        Parameters
        ----------
        r : int or array_like of int
            Eigen-triples used to reconstruct the signal, as ``r0`` in [`reconstruction`][insurance_python.SSA.reconstruction].
        m : int
            Number of bootstrap copies.

        Returns
        -------
        numpy.ndarray
            An (m, N) array, one bootstrap copy per row.
        """
        z = self.reconstruction(r)
        z_len = np.max(z.shape)
        zt = z.transpose()  # Reshape to column vector
        xt = (self.x + self.mX).transpose()  # Reshape to column vector
        
        # Compute residuals using OLS
        beta = np.linalg.lstsq(np.hstack((np.ones((z_len, 1)), zt)), xt, rcond=None)[0]
        
        ols_res = (xt - np.hstack((np.ones((z_len, 1)), zt)) @ beta).flatten()
        # True bootstrapping
        random_indices = self.generator.integers(0, z_len, size=(m, z_len))
        R = ols_res[random_indices]
        Rz = R + np.tile(z, (m, 1))
        return np.asarray(Rz)

    def forecast(self, r0:npt.ArrayLike, M:int, num_samp:int | None=100, display:str="off")-> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """
        Forecast the signal with the recursive SSA algorithm.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.
        M : int
            Number of periods to forecast. With ``M = 0`` there is no forecast: ``xM`` is the reconstructed signal and
            ``xCi`` and ``xSamp`` have no columns.
        num_samp : int or None, default 100
            Number of bootstrap samples for the confidence intervals. None skips the bootstrap.
        display : ('on', 'off'), default "off"
            "on" plots the history, the bootstrap forecasts and the 95% interval (needs matplotlib).

        Returns
        -------
        xM : numpy.ndarray
            A (1, N + M) row vector: the reconstructed signal followed by the M forecasts.
        xCi : numpy.ndarray or None
            A (2, M) array with the 97.5th and 2.5th percentiles of the bootstrap forecasts, or None without bootstrap.
        xSamp : numpy.ndarray or None
            A (num_samp, M) array with the forecast of each bootstrap sample, or None without bootstrap.

        Raises
        ------
        ValueError
            If ``M`` is not a non-negative integer, ``r0`` is not valid, or the selected eigen-triples make the
            forecast unstable.
        """

        if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 0:
            raise ValueError(f"M must be a non-negative integer. Got {M!r}")
        r = self.validateR0(r0) 
        
        P = self.U[:, r.flatten()] 
        
        xM = self.forecastRecursive(self.x, P, M)
        xM = xM + self.mX

        if num_samp is not None:
            xSamp = np.zeros((num_samp, np.max(xM.shape)))
            xR = self.bootstrap(r.flatten(), num_samp)
            xR = xR - self.mX

            for ii in range(0, num_samp):
                tmpZ = self.embedding(xR[ii, :][np.newaxis,:], self.L)
                tmpU, _, _ = np.linalg.svd(tmpZ, full_matrices=False)
                tmpP = tmpU[:, r.flatten()]
                xSamp[ii, :] = self.forecastRecursive(xR[ii, :][np.newaxis,:], tmpP, M)

            xSamp = xSamp[:, xSamp.shape[1] - M:] # the last M columns; xSamp[:, -M:] would keep every column when M = 0
            xCi = np.percentile(xSamp, [97.5, 2.5], axis=0)
            xCi = xCi + self.mX
            xSamp = xSamp + self.mX

            if display == "on":
                # Assuming self.x, self.mX, xSamp, and M are defined
                inSamp = int(np.floor(0.1 * np.max(self.x.shape)))
                Dy = np.arange(1, inSamp + 1)
                Dn = np.arange(inSamp + 1, inSamp + M + 1)
                
                # Historical data
                yHist = np.vstack((Dy, self.x[0, -inSamp:] + self.mX)).T
                
                # Forecast data (mean of samples)
                yFore = np.vstack((Dn, xSamp)).T

                upper = xCi[0, :]  # 97.5%
                lower = xCi[1, :]  # 2.5%
                
                # Fan plot replacement using matplotlib
                plt.figure(figsize=(10, 5))
                plt.plot(yHist[:, 0], yHist[:, 1], 'o-', label='Historical', color='black')

                for i_plot in range(1, num_samp + 1): # column 0 of yFore is time, columns 1..num_samp are samples
                    plt.plot(yFore[:, 0], yFore[:, i_plot], '--', linewidth=0.2)

                plt.plot(yFore[:, 0], yFore[:, 1:].mean(axis=1), 'o-', label='Forecast Mean', color='blue')
                
                plt.fill_between(Dn, lower, upper, color='blue', alpha=0.3, label='95% CI')
                
                plt.title('Forecast with SSA basic')
                plt.xlabel('Time')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
                plt.show()        
            return xM, xCi, xSamp

        return xM, None, None

    def forecastRecursive(self, y: np.ndarray, P: np.ndarray, M: int)-> np.ndarray:
        """
        Forecast a series ``M`` periods ahead with the linear recurrent formula.

        Parameters
        ----------
        y : numpy.ndarray
            The series, a (1, n) row vector.
        P : numpy.ndarray
            Basis vectors (the selected eigenvectors) of the signal space, one per column.
        M : int
            Number of periods to forecast.

        Returns
        -------
        numpy.ndarray
            A (1, n + M) row vector: the projection of ``y`` on the signal space followed by the M forecasts.

        Raises
        ------
        ValueError
            If the selected eigenvectors (almost) contain the last unit vector, which makes the recursion unstable.
        """
        L1 = P[:-1, :].shape[0]
        y_len = y.shape[1]
        Hx = self.embedding(y, L1)
        Xhat = P @ P.T @ Hx  # project H on basis vectors
        Y = self.hankelization(Xhat)  # hankelization

        # apply recursion
        nu2 = np.sum(P[-1, :]**2)
        # The recursion divides by 1 - nu2. When the selected eigenvectors (almost) contain the last unit vector e_(L+1),
        # nu2 is (almost) 1 and the coefficients R are made of rounding errors, so refuse to forecast
        if 1 - nu2 < 1e-8:
            raise ValueError(f"The selected eigen-triples make the recursive forecast unstable: 1 - nu2 = {1 - nu2:.1e}, "
                             f"so their eigenvectors (almost) contain the last unit vector e_{P.shape[0]}. Select fewer eigen-triples "
                             f"or leave out the last ones")
        Pup = P[:-1, :] * P[-1, :]  # NumPy broadcasting handles repmat
        R = 1 / (1 - nu2) * np.sum(Pup, axis=1)[:,np.newaxis]
        yNew = np.zeros((1,y_len + M))
        yNew[0,:y_len] = Y

        for ii in range(0,M):
            yNew[:,y_len + ii] = yNew[:,y_len - L1 + ii:y_len + ii] @ R

        return yNew

    def plotSingularValues(self, num_values: int | None = None, display: str = 'double') -> None:
        """
        Plot the singular values and their cumulative share of the variance.

        Needs matplotlib.

        Parameters
        ----------
        num_values : int, optional
            Number of singular values to plot. The default is ``min(L, 30)``.
        display : {"double", "scree", "cm"}, default "double"
            "scree" plots the singular values, "cm" their cumulative share of the variance, and "double" both.

        Raises
        ------
        TypeError
            If ``num_values`` is not an integer.
        ValueError
            If ``display`` is not one of the options, or ``num_values`` is below 1 or above ``L``.
        """

        if num_values is None:
            num_values = min(self.L, 30)
        
        num_values = self.validateNumVal(num_values)
        
        D = np.diag(self.S)
        Drel = np.cumsum(D**2) / np.sum(D**2) # Variance explained is proportional to the squared singular values

        # make plot
        plt.figure()
        display_lower = display.lower()
        components = np.arange(1, num_values + 1) # number components from 1 in both plots

        if display_lower == 'double':
            # plot singular values
            plt.subplot(2, 1, 1)
            plt.stem(components, D[:num_values])
            plt.title(f'First {num_values} Singular Values')
            plt.xlabel('Component')
            plt.ylabel('singular value')
            # plot relative singular values
            plt.subplot(2, 1, 2)
            plt.bar(components, Drel[:num_values])
            plt.xlabel('Number of components')
            plt.ylabel('share of variance')
            plt.title('Cumulative contribution to variance')
            plt.tight_layout()
        elif display_lower == 'cm':
            plt.bar(components, Drel[:num_values])
            plt.xlabel('Number of components')
            plt.ylabel('share of variance')
            plt.title('Cumulative contribution to variance')
        elif display_lower == 'scree':
            plt.stem(components, D[:num_values])
            plt.title(f'First {num_values} Singular Values')
            plt.xlabel('Component')
            plt.ylabel('singular value')
        else:
            raise ValueError('Available display options are: double, scree, cm')

        plt.show()


    def wcorrelation(self, G:np.ndarray, display:str='on')-> np.ndarray:
        """
        Weighted correlation (w-correlation) matrix of grouped components.

        Small w-correlations mean that the components are well separated.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each eigen-triple, as in [`grouping`][insurance_python.SSA.grouping].
        display : {"on", "off"}, default "on"
            "on" draws a heat map of the absolute values (needs seaborn).

        Returns
        -------
        numpy.ndarray
            The symmetric matrix of w-correlations between the groups.
        """

        # Validate G0
        G = self.validateG0(G)
        
        Y = self.grouping(G, "off")
        n_obs = Y.shape[1]  # nobs: number of observations; nvar: number of variables

        # ---------------- compute weights ---------------
        # w_i = min(i, L, K, N - i + 1) for i = 1..N, where L is the window length and K = N - L + 1
        L = self.L + 1
        K = n_obs - L + 1
        i = np.arange(1, n_obs + 1)
        w = np.minimum(np.minimum(i, n_obs - i + 1), min(L, K))[np.newaxis, :]

        # ------------------------------------------------
        w_mean = (Y @ w.transpose()) / np.sum(w)  # weighted means of Y
        temp = Y - w_mean  # center Y by removing weighted means
        
        temp = temp @ (temp * w).T  # weighted covariance matrix
        temp = 0.5 * (temp + temp.T)  # Must be exactly symmetric
        R = np.diag(temp)
        C = temp / np.sqrt(R * R[:, np.newaxis])  # Matrix of Weighted Correlation Coefficients
        # -------------------------------------------------
        # plot w-correlation matrix
        if display == 'on':
            plt.figure()
            sns.heatmap(np.abs(C))
            plt.title('w-correlation matrix')
            plt.show()

        return np.asarray(C)

    def scatterplotsEigenvectors(self, G: np.ndarray) -> None:
        """
        Plot pairs of eigenvectors to show the periodicity of their component.

        One plot is drawn for each group of ``G`` with exactly two eigen-triples. Needs matplotlib.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each eigen-triple, as in [`grouping`][insurance_python.SSA.grouping].
        """
        self.validateG0(G)
        
        len_g = np.max(G.shape)
        max_group = int(np.max(G))
        all_pos = np.arange(0, len_g)

        # draw figure
        plt.figure()
        for k in range(1, max_group + 1):
            indices = all_pos[G == k]  # Adjust for 0-based indexing
            if np.max(indices.shape) == 2:
                tmp_x = self.V[:, indices]  # Transpose to match MATLAB's column-wise extraction
                plt.subplot(max_group, 1, k)
                # plt.scatter(tmp_x[0, :], tmp_x[1, :], marker=".")
                plt.plot(tmp_x[:, 0], tmp_x[:, 1])
                plt.grid(True)
                plt.title(f'Scatterplot of Group_{k}')
                plt.xlabel(f'V_{indices[0] + 1}')  # Adjust for 1-based indexing
                plt.ylabel(f'V_{indices[1] + 1}')  # Adjust for 1-based indexing
                plt.axis('equal')  # Equal scaling for both axes
            else:
                print(f'Component {k} corresponds to {np.max(indices.shape)} singular vectors; scatter plot not possible.')
        plt.show()

    def crossval_r0(self, qInSample:float = 0.9, numTest:int = 100, display:str = "on")-> tuple[int, np.ndarray]:
        """
        Choose the number of eigen-triples by cross-validation.

        The series is split into an in-sample and an out-of-sample part. For each tested number of eigen-triples the
        in-sample reconstruction error and the out-of-sample forecast error are combined into a weighted total RMSE.

        Parameters
        ----------
        qInSample : float, default 0.9
            Share of the observations in the in-sample part, strictly between 0 and 1.
        numTest : int, default 100
            Number of values tested, spread evenly between 2 and ``L``.
        display : {"on", "off"}, default "on"
            "on" plots the errors (needs matplotlib).

        Returns
        -------
        best_r0 : int
            Number of eigen-triples with the lowest total RMSE.
        best_rmse : numpy.ndarray
            Its total RMSE.
        """

        numInSamp = self.validateQInSample(qInSample)
        X0 = self.x + self.mX

        inX = X0[0, :numInSamp][np.newaxis, :]
        outX = X0[0, numInSamp:][np.newaxis, :]
        # L may be more than half the in-sample length. Reduce it as validateL0 would, but without its warning,
        # which is meant for an L0 that the user chose
        L0 = min(self.L, numInSamp // 2)
        tmpSSA = SSA(inX, L0, rng=self.generator)

        [ft, max_r0] = tmpSSA.checkMaxSingularValues()

        array_test = np.floor(np.linspace(2, max_r0, numTest)).astype(int)[:, np.newaxis]

        inErr = np.zeros((numTest,1))
        outErr = np.zeros((numTest,1))
            
        for ii in range(0, numTest):
            # In-sample reconstruction error
            tmpX = tmpSSA.reconstruction(int(array_test[ii, 0]))
            inErr[ii, 0] = np.sqrt(np.mean((inX - tmpX) ** 2))
        
            # Out-of-sample forecast error
            [tmpX, _, _] = tmpSSA.forecast(int(array_test[ii, 0]), np.max(outX.shape), num_samp=None) # bootstrap intervals are not needed here
            outErr[ii, 0]= np.sqrt(np.mean((outX - tmpX[0, numInSamp:]) ** 2))

        # total error (in-sample + out-sample)
        totErr = (1 - qInSample) * inErr + qInSample * outErr
        best_idx = np.argmin(totErr)
        best_r0 = array_test[best_idx, 0]

        best_rmse = totErr[best_idx]

        if display == "on":
            plt.figure(figsize=(10, 5))
            plt.plot(array_test, np.log(outErr), 'd', label='outError', markersize=7)
            plt.plot(array_test, np.log(inErr), 's', label='inError', markersize=7)
            plt.plot(array_test, np.log(totErr), '-', linewidth=1.5, label='total')
            plt.title(f'Cross-validation of r with L = {tmpSSA.L}') # L of the in-sample model, which may be lower than L0
            plt.xlabel('r (number of eigen-triples)')
            plt.ylabel('log(RMSE)')
            plt.legend(loc='upper right')
            plt.grid(True)
            plt.xlim([array_test[0, 0], array_test[-1, 0]]) # plain numbers: NumPy deprecates turning 1-element arrays into numbers
            plt.tight_layout()
            plt.show()
        
        return best_r0, best_rmse


    def crossval_L0(self, r0:npt.ArrayLike, qInSample: float = 0.9, numTest: int = 100, display: str = "on")-> tuple[int, np.ndarray]:
        """
        Choose the number of lags by cross-validation.

        As [`crossval_r0`][insurance_python.SSA.crossval_r0], but the eigen-triples are fixed and the number of lags
        varies.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.
        qInSample : float, default 0.9
            Share of the observations in the in-sample part, strictly between 0 and 1.
        numTest : int, default 100
            Number of values tested, spread evenly from the smallest number of lags that can use the selected
            eigen-triples (the highest selected 0-based index plus 1) to half the in-sample length.
        display : {"on", "off"}, default "on"
            "on" plots the errors (needs matplotlib).

        Returns
        -------
        best_L0 : int
            Number of lags with the lowest total RMSE.
        best_rmse : numpy.ndarray
            Its total RMSE.
        """

        r0 = self.validateR0(r0)
        numInSamp = self.validateQInSample(qInSample)
        X0 = self.x + self.mX

        inX = X0[0, :numInSamp][np.newaxis, :]
        outX = X0[0,numInSamp:][np.newaxis, :]
        
        max_L0 = int(numInSamp // 2)

        min_L0 = np.max(r0)+1

        array_test = np.floor(np.linspace(min_L0, max_L0, numTest)).astype(int)[:, np.newaxis]

        inErr = np.zeros((numTest,1))
        outErr = np.zeros((numTest,1))

        for ii in range(0, numTest):
            tmpSSA = SSA(inX, int(array_test[ii,0]), rng=self.generator)
        
            # In-sample reconstruction error
            tmpX_in = tmpSSA.reconstruction(r0)
            inErr[ii, 0] = np.sqrt(np.mean((inX - tmpX_in) ** 2)) # reconstruction() already adds the mean back

            # Out-of-sample forecast error
            [tmpX_out, _, _] = tmpSSA.forecast(r0, np.max(outX.shape), num_samp=None) # bootstrap intervals are not needed here
            outErr[ii, 0]= np.sqrt(np.mean((outX - (tmpX_out[0,numInSamp:])) ** 2))

        totErr = (1 - qInSample) * inErr + qInSample * outErr

        best_idx = np.argmin(totErr)
        best_L0 = array_test[best_idx,0]
        best_rmse = totErr[best_idx]

        if display == "on":
            plt.figure(figsize=(10, 5))
            plt.plot(array_test, np.log(outErr), 'd', label='outError', markersize=7)
            plt.plot(array_test, np.log(inErr), 's', label='inError', markersize=7)
            plt.plot(array_test, np.log(totErr), '-', linewidth=1.5, label='total')
            indices = r0.flatten()
            if np.array_equal(indices, np.arange(indices.size)):
                r0_label = f'r0 = {indices.size}'
            else:
                r0_label = f'eigen-triples {indices.tolist()}'
            plt.title(f'Cross-validation of L with {r0_label}')
            plt.xlabel('L')
            plt.ylabel('log(RMSE)')
            plt.legend(loc='upper right')
            plt.grid(True)
            plt.xlim([array_test[0, 0], array_test[-1, 0]]) # plain numbers: NumPy deprecates turning 1-element arrays into numbers
            plt.tight_layout()
            plt.show()

        return best_L0, best_rmse


    def backtest(self, r0:npt.ArrayLike, qInSample:npt.ArrayLike)-> tuple[np.ndarray, np.ndarray]:
        """
        Backtest the SSA forecast.

        For each share in ``qInSample`` the series is split into an in-sample and an out-of-sample part, and the
        forecast of the in-sample part is compared with the out-of-sample data.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.
        qInSample : float or array_like of float
            Shares of the observations in the in-sample part, each strictly between 0 and 1.

        Returns
        -------
        testRMSE : numpy.ndarray
            A (len(qInSample), 2) array of RMSEs. Column 0 is SSA; column 1 is reserved for a residual-correction
            model (such as SARIMA) that is not implemented yet and is filled with zeros.
        xF : numpy.ndarray
            The forecasts for the smallest in-sample share, with one row per out-of-sample period. Column 0 is SSA;
            column 1 is reserved as above.
        """
        # Validate inputs
        r0 = self.validateR0(r0)
        qInSample = np.atleast_1d(np.asarray(qInSample, dtype=float))
        for q in qInSample:
            self.validateQInSample(float(q))

        lenqInSample = np.max(qInSample.shape)
        testRMSE = np.zeros((lenqInSample, 2))
        numObs = self.N
        minInSamp = int(np.floor(min(qInSample) * numObs))
        maxOutSamp = numObs - minInSamp
        xF = np.zeros((maxOutSamp, 2))

        for idx, q in enumerate(qInSample):
            inSampObs = int(np.floor(q * numObs))
            outSampObs = numObs-inSampObs
            inX = self.x[:, :inSampObs] + self.mX
            outX = self.x[:, inSampObs:]
            # L may be more than half the in-sample length. Reduce it as validateL0 would, but without its warning
            mySSA = SSA(inX, min(self.L, inSampObs // 2), rng=self.generator)
            # SSA forecasting
            [xF_SSA, _, _] = mySSA.forecast(r0, outSampObs, num_samp=None) # bootstrap intervals are not needed here
            xF_SSA = xF_SSA[:,inSampObs:]
            testRMSE[idx, 0] = np.sqrt(np.mean((outX + self.mX - xF_SSA) ** 2))
            if outSampObs == maxOutSamp: # keep the forecast of the longest out-of-sample period
                xF[:,0] = xF_SSA.flatten()

        return testRMSE, xF

    def validateQInSample(self, qInSample: float)-> int:
        """
        Check the in-sample share and return the number of in-sample observations.

        Raises
        ------
        ValueError
            If ``qInSample`` is not strictly between 0 and 1, or leaves fewer than 2 in-sample or no out-of-sample
            observations.
        """
        if isinstance(qInSample, bool) or not isinstance(qInSample, (int, float, np.integer, np.floating)) or not 0 < qInSample < 1:
            raise ValueError(f"qInSample must be a number strictly between 0 and 1. Got {qInSample!r}")
        numInSamp = int(np.floor(self.N * qInSample))
        if numInSamp < 2 or numInSamp >= self.N:
            raise ValueError(f"qInSample = {qInSample} leaves {numInSamp} of {self.N} observations in-sample; "
                             f"at least 2 must be in-sample and at least 1 out-of-sample")
        return numInSamp

    def validateNumVal(self, numVal:int)-> int:
        """
        Check that the number of singular values to plot is an integer from 1 to ``L`` and return it as an int.

        Raises
        ------
        TypeError
            If ``numVal`` is not an integer.
        ValueError
            If ``numVal`` is below 1 or above ``L``.
        """
        # NumPy integers are integers too. bool is excluded, because True would quietly mean 1
        if isinstance(numVal, bool) or not isinstance(numVal, (int, np.integer)):
            raise TypeError(f"numVal must be an integer. Got {numVal!r}")

        if numVal < 1:
            raise ValueError(f"numVal must be at least 1. Got {numVal}")

        if numVal > self.L:
            raise ValueError("must be less than or equal to the embedding dimension L")

        return int(numVal)

    def validateG0(self, G0: np.ndarray)-> np.ndarray:
        """
        Check a grouping array ``G0`` and return it.

        Raises
        ------
        TypeError
            If ``G0`` is not a numpy array.
        ValueError
            If ``G0`` is empty, not one-dimensional, negative, has gaps, does not have ``L + 1`` elements, or assigns
            eigen-triples that do not exist to a group.
        """
        if G0 is None:
            raise ValueError("G0 must be a non-empty, positive, numeric array or number")
        if not isinstance(G0, np.ndarray):
            raise TypeError(f"G0 must be a numpy array. Got {type(G0).__name__}")
        # grouping, wcorrelation and scatterplotsEigenvectors index G0 as a 1-dimensional array
        if G0.ndim != 1:
            raise ValueError(f"G0 must be a one-dimensional array. Got an array of shape {G0.shape}")

        # Is G0 non-negative
        if not self.mustBePositive(G0):
            raise ValueError("G0 must be a non-empty, positive, numeric array or number")

        self.checkMaxSingularValues(G0)
        self.noGaps(G0)

        # G0 has L + 1 elements, but there are only U.shape[1] eigen-triples when N - L < L + 1
        if np.any(np.ravel(G0)[self.U.shape[1]:] != 0):
            raise ValueError(f"G0 assigns eigen-triples beyond the {self.U.shape[1]} that exist to a group")

        if np.max(G0.shape) == self.L+1:
            return G0
        else:
            raise ValueError("length(G0) must be equal to the embedding dimension L + 1")


    def mustBePositive(self, value: int | np.ndarray)-> bool:
        """
        Check that an integer, or every element of an array, is non-negative.

        Returns
        -------
        bool
            True if the check passes; False for a negative integer.

        Raises
        ------
        ValueError
            If an array has negative elements.
        TypeError
            If ``value`` is not an integer or a numpy array.
        """
        if isinstance(value, int):
            return value >= 0
        elif isinstance(value, (np.ndarray, np.matrix)):
            if np.any(value < 0): # every element, whatever the shape of the array
                raise ValueError("Input must be all positive")
        else:
            raise TypeError("Input must be an integer or a numpy array of numbers.")
        return True

    def noGaps(self, G0: np.ndarray) -> None:
        """
        Check that the group numbers in ``G0`` run from 1 to their maximum without gaps.

        Raises
        ------
        ValueError
            If a number between 1 and ``max(G0)`` is missing.
        """
        maxValue = np.max(G0)
        requiredNumbers = np.array(range(1,maxValue+1))
        presentNumbers = np.unique(G0)
        for i_number in requiredNumbers:
            if i_number not in presentNumbers:
                raise ValueError("G0 must not have any gaps.")

    def hankelization(self, Y: np.ndarray) -> np.ndarray:
        """
        Diagonal averaging of a matrix into a series.

        Parameters
        ----------
        Y : numpy.ndarray
            A 2-dimensional matrix, such as a (reconstructed) trajectory matrix.

        Returns
        -------
        numpy.ndarray
            A (1, n + m - 1) row vector with the averages of the anti-diagonals of ``Y``.
        """

        n, m = Y.shape
        N = n + m - 1  # number of elements in the array y
        y = np.zeros((1, N))
        Y = np.fliplr(Y)  # flip Y along the vertical axis

        for ii in range(0, N): # CHANGED
            kk = ii - n + 1
            y[0, ii] = np.mean(np.diag(Y, kk))
        
        return np.flip(y)
    
















class ssaBasic(SSA):
    """
    Deprecated name of [`SSA`][insurance_python.SSA]. Use SSA instead.
    """

    def __init__(self, *args:Any, **kwargs:Any)-> None:
        warnings.warn(
            "ssaBasic is deprecated and will be removed in a future release; use SSA instead",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(*args, **kwargs)
