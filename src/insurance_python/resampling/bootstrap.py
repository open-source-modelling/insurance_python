"""Stationary bootstrap (Politis and Romano, 1994) and automatic choice of its mean block length (Politis and White, 2004)."""

import numpy as np
import numpy.typing as npt

from .._checks import as_series
from .._random import RNGLike, as_generator

__all__ = ["stationary_bootstrap", "optimal_block_length"]

def stationary_bootstrap(data: npt.ArrayLike, m: float, sample_length: int, rng: RNGLike = None)-> np.ndarray:
    """
    Resample a time series with the stationary bootstrap.

    The stationary bootstrap of Politis and Romano (1994) resamples blocks of random length, so the resampled
    series keeps the dependence between neighbouring observations. Block lengths are geometric with mean ``m``:
    after each observation a new block starts with probability ``1 / m``. Blocks wrap around the end of the data.

    Parameters
    ----------
    data : array_like
        The time series: a 1-dimensional numpy array, a list or a pandas Series (its index is not used), or a
        vector or single-column DataFrame.
    m : float
        Mean block length. It must be positive; values below 1 act like 1 (every observation starts a new block).
        [`optimal_block_length`][insurance_python.optimal_block_length] estimates it from the data.
    sample_length : int
        Length of the resampled series. It must be a positive integer.
    rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
        Source of random numbers. An integer seed or a Generator gives reproducible results without changing
        NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
        still makes results reproducible.

    Returns
    -------
    numpy.ndarray
        The resampled series, of length ``sample_length``.

    Raises
    ------
    ValueError
        If ``m`` is not positive, ``sample_length`` is not a positive integer, or ``data`` is empty, not
        one-dimensional, or holds NaN or infinite values.
    TypeError
        If ``data`` holds values that are not numbers.

    Notes
    -----
    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021.

    References
    ----------
    Dimitris N. Politis and Joseph P. Romano (1994), The Stationary Bootstrap, Journal of the American Statistical
    Association, 89:428, 1303-1313, DOI: 10.1080/01621459.1994.10476870

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import stationary_bootstrap
    >>> data = np.array([1,2,3,4,5,6,7,8,9,10])
    >>> m = 4
    >>> sample_length = 12
    >>> stationary_bootstrap(data, m, sample_length, rng=0)
    array([10.,  7.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10.,  8.])
    """

    # Input validation
    generator = as_generator(rng)
    if not m > 0: # also rejects NaN, which would start a new block at every step
        raise ValueError("Block length 'm' must be positive")
    if isinstance(sample_length, bool) or not isinstance(sample_length, (int, np.integer)): # it sizes the output array
        raise ValueError(f"Sample length must be positive and an integer. Got {sample_length!r}")
    if sample_length <= 0:
        raise ValueError("Sample length must be positive")
    data = as_series("data", data) # lists and pandas Series are accepted too
    

    accept = 1/m 
    data_length = data.shape[0]

    sample_index = generator.integers(0, high=data_length, size=1)[0]
    sample = np.zeros((sample_length,))
    for i_sample in range(sample_length):
        if generator.uniform(0,1,1)>=accept:
            sample_index += 1
            if sample_index >= data_length:
                sample_index=0
        else:
            sample_index = generator.integers(0, high=data_length, size=1)[0]

        sample[i_sample] = data[sample_index]
    return sample


def optimal_block_length(data: npt.ArrayLike) -> float:
    """
    Estimate the optimal mean block length of the stationary bootstrap.

    Uses the automatic block-length selection of Politis and White (2004). Unlike Patton's original, it takes a one-dimensional series and returns only the block length for the
    stationary bootstrap.

    Parameters
    ----------
    data : array_like
        The time series, with at least 12 elements: a 1-dimensional numpy array, a list or a pandas Series (its
        index is not used), or a vector or single-column DataFrame.

    Returns
    -------
    float
        The mean block length ``m`` to pass to [`stationary_bootstrap`][insurance_python.stationary_bootstrap].
        It is at most ``ceil(min(3 * sqrt(n), n / 3))`` and can be below 1 for weakly dependent data.

    Raises
    ------
    TypeError
        If ``data`` holds values that are not numbers.
    ValueError
        If ``data`` is not one-dimensional, holds NaN or infinite values, or has fewer than 12 elements. The first
        step estimates each autocorrelation from the ``n - mmax`` observations after the first
        ``mmax = ceil(sqrt(n)) + 5``, and below 12 elements there are fewer than 3 of them.

    Notes
    -----
    Original MATLAB version by James P. LeSage (University of Toledo). This Python implementation is based on
    Andrew J. Patton's MATLAB code, http://public.econ.duke.edu/~ap172/.

    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021.

    References
    ----------
    Dimitris N. Politis and Halbert White (2004), Automatic Block-Length Selection for the Dependent Bootstrap,
    Econometric Reviews, 23:1, 53-70, DOI: 10.1081/ETC-120028836

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_python import optimal_block_length
    >>> data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2])
    >>> float(optimal_block_length(data))
    4.0
    """
    data = as_series("data", data) # lists and pandas Series are accepted too
    n = data.shape[0]
    # The first step estimates each autocorrelation from the n - mmax observations after the first mmax = ceil(sqrt(n)) + 5.
    # Below 12 elements there are fewer than 3, so the autocorrelations are undefined (0 or 1 observations) or always +1 or -1 (2)
    if n < 12:
        raise ValueError("The time series must have at least 12 elements")
    kn = max(5,np.sqrt(np.log10(n)))
    mmax = int(np.ceil(np.sqrt(n))+kn)
    bmax = np.ceil(min(3*np.sqrt(n),n/3))
    c = 2

    temp = _mlag(data, mmax)
    temp = np.delete(temp,range(mmax), 0) # Remove first rows where there are 0`s
    corcoef = np.zeros(mmax)
    # Calculate autocorelation R^hat (s)
    for iCor in range(0, mmax):
       corcoef[iCor] = np.corrcoef(data[mmax:],temp[:,iCor])[0,1] 

    temp2 = np.transpose(_mlag(corcoef,kn))
    temp3 = np.zeros((kn,corcoef.shape[0]+1-kn))
    for iRow in range(kn): # Create a matrix of autocorrelations R^hat (s) each row starts one lag further
        # To do this, take lagged correlations from _mlag() and add to the last place the last kn corcoef (lags mmax-kn+1 to mmax),
        # as in temp(end-KN+1:end) in Patton's code
        temp3[iRow,:] = np.append(temp2[iRow,kn:corcoef.shape[0]],corcoef[len(corcoef)-kn+iRow])

    treshold = abs(temp3) < (c* np.sqrt(np.log10(n)/n)) #Test if coeff bigger than triger. If true, then autocorrelation is "negligable"
    treshold = np.sum(treshold,axis = 0 )

    # The first lag where all insignificant covariants are insignificants
    count = 1 # Counter of how many lags before you get to kn consecutive insignificant lags
    mhat = None # Will contain integer mhat or None if there are no such lags.
    for x in treshold: # if more than one collection is possible, choose the smallest m
        if (x==kn):
            mhat = count
            break    
        count +=1

    if (mhat is None): # NO collection of KN autocorrels were all insignif, so pick largest significant lag
        seccrit = abs(corcoef) >(c* np.sqrt(np.log10(n)/n)) # Negative autocorrelations are significant too
        for iLag in range(seccrit.shape[0]-1,-1,-1): # Find largest lag that is still significant (iLag = 0 is lag 1)
            if (seccrit[iLag]):
                mhat = iLag+1
                break

    if(mhat is None): # If no autocorrelation is significant, then use normal bootstrap 
        M = 0
    elif (2*mhat > mmax): # Make sure that the mhat is not larger than the maximum number
        M = mmax
    else:
        M = 2*mhat

    # Computing the inputs to the function for Bstar
    kk = np.arange(-M, M+1, 1)

    if (M>0): # 
        temp = _mlag(data,M)
        temp = np.delete(temp,range(M),0) # Dropping the first mmax rows, as they're filled with zeros
        temp2 = np.zeros((temp.shape[0],temp.shape[1]+1))
        for iRow in range(len(data)-M):
            temp2[iRow,:] = np.hstack((data[M+iRow],temp[iRow,:]))

        temp2 = np.transpose(temp2)
        temp3 = np.cov(temp2)
        acv = temp3[:,0]

        acv2 = np.zeros((len(acv)-1,2))
        acv2[:,0] = np.transpose(-np.linspace(1,M,M))
        acv2[:,1] = acv[1:len(acv)]

        if acv2.shape[0]>1:
            acv2 =acv2[::-1] 

        acv3 = np.zeros((acv2.shape[0]+acv.shape[0],1))
        Counter = 0
        for iEl in range(acv2.shape[0]):
            acv3[Counter,0] = acv2[iEl,1]
            Counter +=1
        for iEl in range(acv.shape[0]):
            acv3[Counter,0] = acv[iEl]
            Counter +=1

        Ghat = 0
        DSBhat = 0
        LamTemp =_lam(kk/M)

        for iHat in range(acv3.shape[0]):
            Ghat += LamTemp[iHat]* np.absolute(kk[iHat])*acv3[iHat,0]
            DSBhat +=  LamTemp[iHat]*acv3[iHat,0]
        DSBhat = 2* np.square(DSBhat)

        Bstar = np.power(2*np.square(Ghat)/DSBhat,1/3)*np.power(n,1/3)

        if Bstar>bmax:
            Bstar = bmax
    else:
        Bstar = 1.0
    return float(Bstar)


def _mlag(x: np.ndarray,n: int)-> np.ndarray:
    """
    Matrix of lagged copies of a series.

    Parameters
    ----------
    x : numpy.ndarray
        The series, a 1-dimensional array.
    n : int
        Number of lags.

    Returns
    -------
    numpy.ndarray
        A ``len(x)`` x ``n`` array whose k-th column is ``x`` pushed down by k places, with zeros on top.

    Notes
    -----
    Original MATLAB version by James P. LeSage (University of Toledo). This Python implementation is based on
    Andrew J. Patton's MATLAB code, http://public.econ.duke.edu/~ap172/.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([1,2,3,4])
    >>> n = 2
    >>> _mlag(x,n)
    array([[0., 0.],
           [1., 0.],
           [2., 1.],
           [3., 2.]])
    """
    nobs = x.shape[0]
    out = np.zeros((nobs,n))
    for iLag in range(1,n+1):
        for iCol in range(nobs-iLag):
            out[iCol+iLag, iLag-1] = x[iCol]
    return out


def _lam(x: np.ndarray)-> np.ndarray:
    """
    Trapezoidal (flat-top) kernel used by the block length selection.

    The kernel is 1 for ``|x| < 0.5``, falls linearly to 0 between ``|x| = 0.5`` and ``|x| = 1``, and is 0 beyond.

    Parameters
    ----------
    x : numpy.ndarray
        Points at which to evaluate the kernel, a 1-dimensional array.

    Returns
    -------
    numpy.ndarray
        The kernel at the points ``x``.

    Notes
    -----
    Original MATLAB version by James P. LeSage (University of Toledo). This Python implementation is based on
    Andrew J. Patton's MATLAB code, http://public.econ.duke.edu/~ap172/.

    Examples
    --------
    >>> import numpy as np
    >>> x = np.array([0.55])
    >>> _lam(x)
    array([0.9])
    """
    
    nrow = x.shape[0]
    out = np.zeros(nrow)
    for row in range(nrow):
        out[row] = (abs(x[row])>=0) * (abs(x[row])<0.5) + 2 * (1-abs(x[row])) * (abs(x[row])>=0.5) * (abs(x[row])<=1)
    return out
