"""Singular spectrum analysis (SSA) of time series: decomposition, reconstruction and forecasting."""

import importlib
import warnings
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from .._random import RNGLike, as_generator

__all__ = ["SSA", "SSAForecast"]


class SSAForecast(NamedTuple):
    """
    Result of [`SSA.forecast`][insurance_python.SSA.forecast].

    Every array is 1-dimensional except ``samples``. The fields can be read by name (``result.forecast``) or the
    result can be unpacked like a tuple.
    """

    fitted: np.ndarray
    """The reconstructed signal at the N observed periods, shape (N,), with the mean added back."""
    forecast: np.ndarray
    """The M forecasts, shape (M,)."""
    lower: np.ndarray | None
    """The 2.5th percentile of the bootstrap forecasts, shape (M,), or None without bootstrap."""
    upper: np.ndarray | None
    """The 97.5th percentile of the bootstrap forecasts, shape (M,), or None without bootstrap."""
    samples: np.ndarray | None
    """The forecast of each bootstrap sample, shape (n_samples, M), or None without bootstrap."""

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

    1. Embedding: the centred series is turned into its trajectory (Hankel) matrix, with ``lags + 1`` rows.
    2. Singular value decomposition of the trajectory matrix. These two steps run when the object is created.
    3. Grouping of the eigen-triples, see [`grouping`][insurance_python.SSA.grouping].
    4. Diagonal averaging (hankelization) of each group back to a series.

    [`reconstruction`][insurance_python.SSA.reconstruction] rebuilds the signal from chosen eigen-triples, and
    [`forecast`][insurance_python.SSA.forecast] extends it with the linear recurrent formula, with bootstrap
    confidence intervals. Diagnostics: [`wcorrelation`][insurance_python.SSA.wcorrelation],
    [`plot_singular_values`][insurance_python.SSA.plot_singular_values],
    [`plot_eigenvectors`][insurance_python.SSA.plot_eigenvectors],
    [`crossval_r0`][insurance_python.SSA.crossval_r0], [`crossval_lags`][insurance_python.SSA.crossval_lags] and
    [`backtest`][insurance_python.SSA.backtest]. [`bootstrap`][insurance_python.SSA.bootstrap] gives the
    bootstrap copies of the series behind the forecast intervals. Methods whose names start with ``_`` are
    internal.

    The methods compute without plotting by default. ``plot=True`` also draws a figure, and
    ``plot_singular_values`` and ``plot_eigenvectors`` return the figure they draw. No method calls
    ``matplotlib.pyplot.show()``: a notebook shows the figures by itself, and a script calls it once at the end.
    Plotting needs matplotlib and seaborn: ``pip install insurance-python[plot]``.

    Parameters
    ----------
    x : numpy.ndarray
        The time series, a 1-dimensional array or a row or column vector.
    lags : int or None
        Number of lags (window length minus 1). If it is larger than half the number of observations it is
        reduced to ``N / 2`` with a warning; None sets it to ``N / 2``.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers for the residual bootstrap of [`forecast`][insurance_python.SSA.forecast].
        An integer seed or a Generator gives reproducible results without changing NumPy's global random state.
        None (the default) uses NumPy's global random state.

    Attributes
    ----------
    data : numpy.ndarray
        The series, a copy of the input as a 1-dimensional array of length N.
    N : int
        Number of observations.
    mean : float
        Mean of the series. The decomposition is of the centred series ``data - mean``.
    L : int
        Number of lags actually used.
    H : numpy.ndarray
        Trajectory (Hankel) matrix of the centred series, with ``L + 1`` rows.
    singular_values : numpy.ndarray
        Singular values of ``H``, largest first, one per eigen-triple.
    U, V : numpy.ndarray
        Left and right singular vectors of ``H``, one column per eigen-triple:
        ``H = U @ np.diag(singular_values) @ V.T``. The columns of ``U`` are the eigenvectors.

    Raises
    ------
    TypeError
        If ``x`` is not a numeric numpy array, or ``lags`` is not an integer.
    ValueError
        If ``x`` is not a vector, or ``lags`` is below 1.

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
    >>> print(ssa.reconstruction(3)[:4].round(4))
    [0.4768 0.9367 1.2629 1.3665]
    >>> result = ssa.forecast(3, 4, n_samples=50)
    >>> result.fitted.shape, result.forecast.shape, result.lower.shape, result.samples.shape
    ((60,), (4,), (4,), (50, 4))
    """

    def __init__(self, x: npt.ArrayLike, lags: int | None, rng: RNGLike = None)-> None:
    
        # Random numbers for the residual bootstrap of forecast (None, an integer seed or a numpy.random.Generator;
        # None uses NumPy's global random state, so np.random.seed still works)
        self._generator = as_generator(rng)
        if not isinstance(x, np.ndarray):
            raise TypeError(f"Expected input to be a numpy.ndarray, but got {type(x).__name__}")

        self._check_numeric(x)

        if x.ndim == 1:
            x = x[np.newaxis, :]  # ensure row vector
        elif x.shape[0] > x.shape[1]:
            x = x.T  # transpose to row vector

        self.N = x.size
        self.data = np.array(x, dtype=float).ravel() # a copy of the input as a 1-dimensional array

        self.mean = np.mean(x)
        
        x = x - np.mean(x) 
        
        # lags has no default value, but lags = None sets it to N/2, the largest allowed value
        if lags is None:
            lags = int(np.floor(self.N/2))
        
        lags = self._check_lags(lags)
        
        Hx = self._embedding(x,lags)
        
        U, S, V = np.linalg.svd(Hx,full_matrices=False)
        Vt = V.transpose()
        self.L = lags
        self._x = x # the centred series as a (1, N) row vector, the form the internal methods work on
        self.U = U
        self.singular_values = S
        self.V = Vt
        self.H = Hx


    def _check_numeric(self, x:np.ndarray)-> bool:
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
    
    def _check_lags(self, lags: int)->int:
        """
        Check the number of lags, ``lags``, and return it as an int.

        A value larger than half the number of observations is reduced to ``N / 2`` with a warning.

        Raises
        ------
        TypeError
            If ``lags`` is not an integer.
        ValueError
            If ``lags`` is below 1.
        """

        # Check if lags is an integer. NumPy integers are integers too
        if isinstance(lags, bool) or not isinstance(lags, (int, np.integer)):
            raise TypeError("lags is not an integer")

        # Make sure lags is positive
        if lags < 1:
            raise ValueError("lags must be at least 1")
        L = int(lags)

        # Check if lags is less than N/2
        N2 = np.floor(self.N /2)

        if L>N2:
            warnings.warn(f"lags = {L} is larger than half the number of observations, N/2 = {int(N2)}. Reducing it to {int(N2)}",
                          stacklevel=3) # point at the code that created the SSA object
            L = int(N2)

        return L
                
    def _embedding(self, x: np.ndarray, lags: int)-> np.ndarray:
        """
        Trajectory (Hankel) matrix of a series.

        Parameters
        ----------
        x : numpy.ndarray
            The series, a (1, N) row vector.
        lags : int
            Number of lags.

        Returns
        -------
        numpy.ndarray
            The ``(lags + 1) x (N - lags)`` matrix whose columns are the overlapping windows of ``x``.
        """

        N = x.shape[1]  # Get length from the second dimension
        
        # Construct the Hankel matrix
        Hx = np.array([x[0, i:N - lags + i] for i in range(lags + 1)])
        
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
            The reconstructed series, shape (N,), with the mean added back.
        """
        r = self._check_r0(r0)
        Sr = self.singular_values
        Sr = np.diag(Sr[r].flatten())
        y = self.U[:,r.flatten()] @ Sr @ self.V[:,r.flatten()].transpose()
        y = self._hankelization(y)     
        y = y + self.mean
        return np.asarray(y).ravel()
    
    def _check_r0(self, r0: npt.ArrayLike)-> np.ndarray:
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
            self._check_max_eigen_triples(r0_arr)
            return np.arange(0, int(r0_arr[0]))[np.newaxis,:]

        # Array: 0-based indices of the eigen-triples. The highest allowed index is L - 1, so at most the first L of the
        # L + 1 eigen-triples can be used: the same limit as a scalar r0, and as the MATLAB original (1-based indices up to L).
        # Selecting all L + 1 makes nu2 = 1 in _forecast_recursive, and the forecast is made of rounding errors.
        # U always has at least L columns (L <= N/2), so this bound also covers the case where there are only L eigen-triples.
        max_index = self.L - 1
        if np.max(r0_arr) > max_index:
            raise ValueError(f"r0 contains index {int(np.max(r0_arr))}, but the eigen-triples that can be used are numbered 0 to {max_index}")
        return r0_arr.astype(int).reshape(1, -1)
        
    def _check_max_eigen_triples(self, r0: np.ndarray) -> None:
        """
        Check that ``r0`` uses at most ``L`` eigen-triples.

        The recursive forecast needs the last unit vector to lie outside the space spanned by the selected
        eigenvectors, which fails when all ``L + 1`` are selected.

        Raises
        ------
        ValueError
            If the largest value in ``r0`` is above ``L``.
        """
        if np.max(r0)>self.L:
            raise ValueError(f"r0 must be at most L = {self.L}: the SSA recursive forecast needs the last unit vector e_{self.L + 1} "
                             f"to lie outside the space spanned by the selected left singular vectors (the eigenvectors), "
                             f"which fails when all {self.L + 1} are selected. Got {int(np.max(r0))}")

    def grouping(self, G: np.ndarray, *, plot: bool = False)-> np.ndarray:
        """
        Group eigen-triples into components.

        Eigen-triples with the same number in ``G`` are summed into one component; those with 0 are left out. For
        example ``G = np.array([1, 1, 2, 0, 0, 0, 0, 0])`` sums the first two eigen-triples into component 1 and puts
        the third in component 2.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each of the ``L + 1`` eigen-triples. The numbers must run from 1 without gaps.
        plot : bool, default False
            True also draws the components in a new figure (needs matplotlib). Keyword-only.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Returns
        -------
        numpy.ndarray
            One row per group. The components are those of the centred series: if every eigen-triple belongs to a
            group, ``y.sum(axis=0) + mean`` is the original series.
        """
        G = self._check_groups(G)
        m = int(np.max(G))
        n = self.U.shape[0] + self.V.shape[0] - 1
        y = np.zeros((m, n))
        allPos = np.array(range(0, self.L + 1))
        for ii in range(1, m+1):
            tmp_pos = allPos[G == ii] 
            tmp_d = self.singular_values[np.newaxis,]
            tmp_u = self.U[:, tmp_pos] * tmp_d[0,tmp_pos] # scale each column of U by its singular value
            tmp_y = tmp_u @ self.V[:,tmp_pos].transpose()
            y[ii-1, :] = self._hankelization(tmp_y) # the mean is not added, so that the components add up to the centred series


        if plot:
            plt.figure(figsize=(8, 2 * m))  # Adjust figure size as needed
            
            for ii in range(0, m):
                plt.subplot(m, 1, ii + 1)
                plt.plot(y[ii, :])
                plt.xlim([0, self.N])
                plt.title(f'Component {ii + 1}')
                plt.xlabel('Obs')
                plt.ylabel(f'$x_{{{ii + 1}}}$')
            plt.tight_layout()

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
        z_len = z.size
        zt = z[:, np.newaxis]  # Reshape to column vector
        xt = (self._x + self.mean).transpose()  # Reshape to column vector
        
        # Compute residuals using OLS
        beta = np.linalg.lstsq(np.hstack((np.ones((z_len, 1)), zt)), xt, rcond=None)[0]
        
        ols_res = (xt - np.hstack((np.ones((z_len, 1)), zt)) @ beta).flatten()
        # True bootstrapping
        random_indices = self._generator.integers(0, z_len, size=(m, z_len))
        R = ols_res[random_indices]
        Rz = R + np.tile(z, (m, 1))
        return np.asarray(Rz)

    def forecast(self, r0:npt.ArrayLike, M:int, n_samples:int | None=100, *, plot: bool = False)-> SSAForecast:
        """
        Forecast the signal with the recursive SSA algorithm.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.
        M : int
            Number of periods to forecast. With ``M = 0`` there is no forecast: ``forecast``, ``lower`` and ``upper``
            are empty and ``samples`` has no columns.
        n_samples : int or None, default 100
            Number of bootstrap samples for the confidence intervals. None skips the bootstrap.
        plot : bool, default False
            True also draws the history, the bootstrap forecasts and the 95% interval in a new figure (needs
            matplotlib and the bootstrap, so ``n_samples`` must not be None). Keyword-only.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Returns
        -------
        SSAForecast
            A named tuple ``(fitted, forecast, lower, upper, samples)``: the reconstructed signal (N,), the M
            forecasts (M,), the 2.5th and 97.5th percentiles of the bootstrap forecasts (M,) and the forecast of each
            bootstrap sample (n_samples, M). Without bootstrap ``lower``, ``upper`` and ``samples`` are None.

        Raises
        ------
        ValueError
            If ``M`` is not a non-negative integer, ``r0`` is not valid, or the selected eigen-triples make the
            forecast unstable.
        """

        if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or M < 0:
            raise ValueError(f"M must be a non-negative integer. Got {M!r}")
        r = self._check_r0(r0) 
        
        P = self.U[:, r.flatten()] 
        
        xM = self._forecast_recursive(self._x, P, M)
        xM = xM + self.mean

        if n_samples is not None:
            xSamp = np.zeros((n_samples, np.max(xM.shape)))
            xR = self.bootstrap(r.flatten(), n_samples)
            xR = xR - self.mean

            for ii in range(0, n_samples):
                tmpZ = self._embedding(xR[ii, :][np.newaxis,:], self.L)
                tmpU, _, _ = np.linalg.svd(tmpZ, full_matrices=False)
                tmpP = tmpU[:, r.flatten()]
                xSamp[ii, :] = self._forecast_recursive(xR[ii, :][np.newaxis,:], tmpP, M)

            xSamp = xSamp[:, xSamp.shape[1] - M:] # the last M columns; xSamp[:, -M:] would keep every column when M = 0
            xCi = np.percentile(xSamp, [97.5, 2.5], axis=0)
            xCi = xCi + self.mean
            xSamp = xSamp + self.mean

            if plot:
                # Assuming self._x, self.mean, xSamp, and M are defined
                inSamp = int(np.floor(0.1 * np.max(self._x.shape)))
                Dy = np.arange(1, inSamp + 1)
                Dn = np.arange(inSamp + 1, inSamp + M + 1)
                
                # Historical data
                yHist = np.vstack((Dy, self._x[0, -inSamp:] + self.mean)).T
                
                # Forecast data (mean of samples)
                yFore = np.vstack((Dn, xSamp)).T

                upper = xCi[0, :]  # 97.5%
                lower = xCi[1, :]  # 2.5%
                
                # Fan plot replacement using matplotlib
                plt.figure(figsize=(10, 5))
                plt.plot(yHist[:, 0], yHist[:, 1], 'o-', label='Historical', color='black')

                for i_plot in range(1, n_samples + 1): # column 0 of yFore is time, columns 1..n_samples are samples
                    plt.plot(yFore[:, 0], yFore[:, i_plot], '--', linewidth=0.2)

                plt.plot(yFore[:, 0], yFore[:, 1:].mean(axis=1), 'o-', label='Forecast Mean', color='blue')
                
                plt.fill_between(Dn, lower, upper, color='blue', alpha=0.3, label='95% CI')
                
                plt.title('Forecast with SSA basic')
                plt.xlabel('Time')
                plt.ylabel('Value')
                plt.legend()
                plt.grid(True)
                plt.tight_layout()
            return SSAForecast(xM[0, :self.N], xM[0, self.N:], xCi[1, :], xCi[0, :], xSamp)

        return SSAForecast(xM[0, :self.N], xM[0, self.N:], None, None, None)

    def _forecast_recursive(self, y: np.ndarray, P: np.ndarray, M: int)-> np.ndarray:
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
        Hx = self._embedding(y, L1)
        Xhat = P @ P.T @ Hx  # project H on basis vectors
        Y = self._hankelization(Xhat)  # hankelization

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

    def plot_singular_values(self, n_values: int | None = None, kind: str = 'double') -> Any:
        """
        Plot the singular values and their cumulative share of the variance.

        Needs matplotlib.

        Parameters
        ----------
        n_values : int, optional
            Number of singular values to plot. The default is ``min(L, 30)``.
        kind : {"double", "scree", "cm"}, default "double"
            "scree" plots the singular values, "cm" their cumulative share of the variance, and "double" both.

        Returns
        -------
        matplotlib.figure.Figure
            The new figure, for example to save it with ``fig.savefig("singular_values.png")``.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Raises
        ------
        TypeError
            If ``n_values`` is not an integer.
        ValueError
            If ``kind`` is not one of the options, or ``n_values`` is below 1 or above ``L``.
        """

        if n_values is None:
            n_values = min(self.L, 30)
        
        n_values = self._check_n_values(n_values)
        
        D = self.singular_values
        Drel = np.cumsum(D**2) / np.sum(D**2) # Variance explained is proportional to the squared singular values

        # make plot
        kind_lower = kind.lower()
        if kind_lower not in ('double', 'scree', 'cm'):
            raise ValueError('Available kinds are: double, scree, cm')
        fig = plt.figure()
        components = np.arange(1, n_values + 1) # number components from 1 in both plots

        if kind_lower == 'double':
            # plot singular values
            plt.subplot(2, 1, 1)
            plt.stem(components, D[:n_values])
            plt.title(f'First {n_values} Singular Values')
            plt.xlabel('Component')
            plt.ylabel('singular value')
            # plot relative singular values
            plt.subplot(2, 1, 2)
            plt.bar(components, Drel[:n_values])
            plt.xlabel('Number of components')
            plt.ylabel('share of variance')
            plt.title('Cumulative contribution to variance')
            plt.tight_layout()
        elif kind_lower == 'cm':
            plt.bar(components, Drel[:n_values])
            plt.xlabel('Number of components')
            plt.ylabel('share of variance')
            plt.title('Cumulative contribution to variance')
        else: # 'scree'
            plt.stem(components, D[:n_values])
            plt.title(f'First {n_values} Singular Values')
            plt.xlabel('Component')
            plt.ylabel('singular value')

        return fig


    def wcorrelation(self, G:np.ndarray, *, plot: bool = False)-> np.ndarray:
        """
        Weighted correlation (w-correlation) matrix of grouped components.

        Small w-correlations mean that the components are well separated.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each eigen-triple, as in [`grouping`][insurance_python.SSA.grouping].
        plot : bool, default False
            True also draws a heat map of the absolute values in a new figure (needs seaborn). Keyword-only.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Returns
        -------
        numpy.ndarray
            The symmetric matrix of w-correlations between the groups.
        """

        # Validate G0
        G = self._check_groups(G)
        
        Y = self.grouping(G)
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
        if plot:
            plt.figure()
            sns.heatmap(np.abs(C))
            plt.title('w-correlation matrix')

        return np.asarray(C)

    def plot_eigenvectors(self, G: np.ndarray) -> Any:
        """
        Plot pairs of eigenvectors to show the periodicity of their component.

        One plot is drawn for each group of ``G`` with exactly two eigen-triples. Needs matplotlib.

        Parameters
        ----------
        G : numpy.ndarray
            Group number of each eigen-triple, as in [`grouping`][insurance_python.SSA.grouping].

        Returns
        -------
        matplotlib.figure.Figure
            The new figure. In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.
        """
        self._check_groups(G)
        
        len_g = np.max(G.shape)
        max_group = int(np.max(G))
        all_pos = np.arange(0, len_g)

        # draw figure
        fig = plt.figure()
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
        return fig

    def crossval_r0(self, in_sample_share:float = 0.9, n_tests:int = 100, *, plot: bool = False)-> tuple[int, float]:
        """
        Choose the number of eigen-triples by cross-validation.

        The series is split into an in-sample and an out-of-sample part. For each tested number of eigen-triples the
        in-sample reconstruction error and the out-of-sample forecast error are combined into a weighted total RMSE.

        Parameters
        ----------
        in_sample_share : float, default 0.9
            Share of the observations in the in-sample part, strictly between 0 and 1.
        n_tests : int, default 100
            Number of values tested, spread evenly between 2 and ``L``.
        plot : bool, default False
            True also draws the errors in a new figure (needs matplotlib). Keyword-only.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Returns
        -------
        best_r0 : int
            Number of eigen-triples with the lowest total RMSE.
        best_rmse : float
            Its total RMSE.
        """

        numInSamp = self._check_in_sample_share(in_sample_share)
        X0 = self._x + self.mean

        inX = X0[0, :numInSamp][np.newaxis, :]
        outX = X0[0, numInSamp:][np.newaxis, :]
        # L may be more than half the in-sample length. Reduce it as _check_lags would, but without its warning,
        # which is meant for the lags that the user chose
        lags = min(self.L, numInSamp // 2)
        tmpSSA = SSA(inX, lags, rng=self._generator)

        max_r0 = tmpSSA.L # the largest number of eigen-triples the recursive forecast can use

        array_test = np.floor(np.linspace(2, max_r0, n_tests)).astype(int)[:, np.newaxis]

        inErr = np.zeros((n_tests,1))
        outErr = np.zeros((n_tests,1))
            
        for ii in range(0, n_tests):
            # In-sample reconstruction error
            tmpX = tmpSSA.reconstruction(int(array_test[ii, 0]))
            inErr[ii, 0] = np.sqrt(np.mean((inX - tmpX) ** 2))
        
            # Out-of-sample forecast error
            tmpF = tmpSSA.forecast(int(array_test[ii, 0]), np.max(outX.shape), n_samples=None).forecast # bootstrap intervals are not needed here
            outErr[ii, 0]= np.sqrt(np.mean((outX - tmpF) ** 2))

        # total error (in-sample + out-sample)
        totErr = (1 - in_sample_share) * inErr + in_sample_share * outErr
        best_idx = np.argmin(totErr)
        best_r0 = int(array_test[best_idx, 0])

        best_rmse = float(totErr[best_idx, 0])

        if plot:
            plt.figure(figsize=(10, 5))
            plt.plot(array_test, np.log(outErr), 'd', label='outError', markersize=7)
            plt.plot(array_test, np.log(inErr), 's', label='inError', markersize=7)
            plt.plot(array_test, np.log(totErr), '-', linewidth=1.5, label='total')
            plt.title(f'Cross-validation of r with L = {tmpSSA.L}') # L of the in-sample model, which may be lower than lags
            plt.xlabel('r (number of eigen-triples)')
            plt.ylabel('log(RMSE)')
            plt.legend(loc='upper right')
            plt.grid(True)
            plt.xlim([array_test[0, 0], array_test[-1, 0]]) # plain numbers: NumPy deprecates turning 1-element arrays into numbers
            plt.tight_layout()

        return best_r0, best_rmse


    def crossval_lags(self, r0:npt.ArrayLike, in_sample_share: float = 0.9, n_tests: int = 100, *, plot: bool = False)-> tuple[int, float]:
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
        in_sample_share : float, default 0.9
            Share of the observations in the in-sample part, strictly between 0 and 1.
        n_tests : int, default 100
            Number of values tested, spread evenly from the smallest number of lags that can use the selected
            eigen-triples (the highest selected 0-based index plus 1) to half the in-sample length.
        plot : bool, default False
            True also draws the errors in a new figure (needs matplotlib). Keyword-only.
            In a script, call ``matplotlib.pyplot.show()`` to open it; a notebook shows it by itself.

        Returns
        -------
        best_lags : int
            Number of lags with the lowest total RMSE.
        best_rmse : float
            Its total RMSE.
        """

        r0 = self._check_r0(r0)
        numInSamp = self._check_in_sample_share(in_sample_share)
        X0 = self._x + self.mean

        inX = X0[0, :numInSamp][np.newaxis, :]
        outX = X0[0,numInSamp:][np.newaxis, :]
        
        max_lags = int(numInSamp // 2)

        min_lags = np.max(r0)+1

        array_test = np.floor(np.linspace(min_lags, max_lags, n_tests)).astype(int)[:, np.newaxis]

        inErr = np.zeros((n_tests,1))
        outErr = np.zeros((n_tests,1))

        for ii in range(0, n_tests):
            tmpSSA = SSA(inX, int(array_test[ii,0]), rng=self._generator)
        
            # In-sample reconstruction error
            tmpX_in = tmpSSA.reconstruction(r0)
            inErr[ii, 0] = np.sqrt(np.mean((inX - tmpX_in) ** 2)) # reconstruction() already adds the mean back

            # Out-of-sample forecast error
            tmpF = tmpSSA.forecast(r0, np.max(outX.shape), n_samples=None).forecast # bootstrap intervals are not needed here
            outErr[ii, 0]= np.sqrt(np.mean((outX - tmpF) ** 2))

        totErr = (1 - in_sample_share) * inErr + in_sample_share * outErr

        best_idx = np.argmin(totErr)
        best_lags = int(array_test[best_idx,0])
        best_rmse = float(totErr[best_idx, 0])

        if plot:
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

        return best_lags, best_rmse


    def backtest(self, r0:npt.ArrayLike, in_sample_share:npt.ArrayLike)-> tuple[np.ndarray, np.ndarray]:
        """
        Backtest the SSA forecast.

        For each share in ``in_sample_share`` the series is split into an in-sample and an out-of-sample part, and the
        forecast of the in-sample part is compared with the out-of-sample data.

        Parameters
        ----------
        r0 : int or array_like of int
            Eigen-triples to use. An integer is the number of leading eigen-triples; an array holds their 0-based
            indices, so ``[0, 1, 4]`` uses the first, second and fifth. An array with one element is an index, not a
            count.
        in_sample_share : float or array_like of float
            Shares of the observations in the in-sample part, each strictly between 0 and 1.

        Returns
        -------
        testRMSE : numpy.ndarray
            The out-of-sample RMSE for each share in ``in_sample_share``, shape (len(in_sample_share),).
        xF : numpy.ndarray
            The forecasts for the smallest in-sample share, one per out-of-sample period.
        """
        # Validate inputs
        r0 = self._check_r0(r0)
        in_sample_share = np.atleast_1d(np.asarray(in_sample_share, dtype=float))
        for q in in_sample_share:
            self._check_in_sample_share(float(q))

        lenqInSample = np.max(in_sample_share.shape)
        testRMSE = np.zeros(lenqInSample)
        numObs = self.N
        minInSamp = int(np.floor(min(in_sample_share) * numObs))
        maxOutSamp = numObs - minInSamp
        xF = np.zeros(maxOutSamp)

        for idx, q in enumerate(in_sample_share):
            inSampObs = int(np.floor(q * numObs))
            outSampObs = numObs-inSampObs
            inX = self._x[:, :inSampObs] + self.mean
            outX = self._x[:, inSampObs:]
            # L may be more than half the in-sample length. Reduce it as _check_lags would, but without its warning
            mySSA = SSA(inX, min(self.L, inSampObs // 2), rng=self._generator)
            # SSA forecasting
            xF_SSA = mySSA.forecast(r0, outSampObs, n_samples=None).forecast # bootstrap intervals are not needed here
            testRMSE[idx] = np.sqrt(np.mean((outX + self.mean - xF_SSA) ** 2))
            if outSampObs == maxOutSamp: # keep the forecast of the longest out-of-sample period
                xF = xF_SSA

        return testRMSE, xF

    def _check_in_sample_share(self, in_sample_share: float)-> int:
        """
        Check the in-sample share and return the number of in-sample observations.

        Raises
        ------
        ValueError
            If ``in_sample_share`` is not strictly between 0 and 1, or leaves fewer than 2 in-sample or no out-of-sample
            observations.
        """
        if isinstance(in_sample_share, bool) or not isinstance(in_sample_share, (int, float, np.integer, np.floating)) or not 0 < in_sample_share < 1:
            raise ValueError(f"in_sample_share must be a number strictly between 0 and 1. Got {in_sample_share!r}")
        numInSamp = int(np.floor(self.N * in_sample_share))
        if numInSamp < 2 or numInSamp >= self.N:
            raise ValueError(f"in_sample_share = {in_sample_share} leaves {numInSamp} of {self.N} observations in-sample; "
                             f"at least 2 must be in-sample and at least 1 out-of-sample")
        return numInSamp

    def _check_n_values(self, n_values:int)-> int:
        """
        Check that the number of singular values to plot is an integer from 1 to ``L`` and return it as an int.

        Raises
        ------
        TypeError
            If ``n_values`` is not an integer.
        ValueError
            If ``n_values`` is below 1 or above ``L``.
        """
        # NumPy integers are integers too. bool is excluded, because True would quietly mean 1
        if isinstance(n_values, bool) or not isinstance(n_values, (int, np.integer)):
            raise TypeError(f"n_values must be an integer. Got {n_values!r}")

        if n_values < 1:
            raise ValueError(f"n_values must be at least 1. Got {n_values}")

        if n_values > self.L:
            raise ValueError("must be less than or equal to the embedding dimension L")

        return int(n_values)

    def _check_groups(self, G0: np.ndarray)-> np.ndarray:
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
        # grouping, wcorrelation and plot_eigenvectors index G0 as a 1-dimensional array
        if G0.ndim != 1:
            raise ValueError(f"G0 must be a one-dimensional array. Got an array of shape {G0.shape}")

        # Is G0 non-negative
        if not self._check_positive(G0):
            raise ValueError("G0 must be a non-empty, positive, numeric array or number")

        self._check_max_eigen_triples(G0)
        self._check_no_gaps(G0)

        # G0 has L + 1 elements, but there are only U.shape[1] eigen-triples when N - L < L + 1
        if np.any(np.ravel(G0)[self.U.shape[1]:] != 0):
            raise ValueError(f"G0 assigns eigen-triples beyond the {self.U.shape[1]} that exist to a group")

        if np.max(G0.shape) == self.L+1:
            return G0
        else:
            raise ValueError("length(G0) must be equal to the embedding dimension L + 1")


    def _check_positive(self, value: int | np.ndarray)-> bool:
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

    def _check_no_gaps(self, G0: np.ndarray) -> None:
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

    def _hankelization(self, Y: np.ndarray) -> np.ndarray:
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
