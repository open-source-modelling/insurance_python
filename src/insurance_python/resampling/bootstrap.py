"""Stationary bootstrap (Politis and Romano, 1994) and automatic choice of its mean block length (Politis and White, 2004)."""

import numpy as np

from .._random import as_generator
from .._deprecation import deprecated_alias

__all__ = ["stationary_bootstrap", "optimal_block_length"]

def stationary_bootstrap(data: np.ndarray, m: float, sample_length: int, rng=None)-> np.ndarray:
    """
    Generate a bootstrapped sample of a time series using the stationary bootstrap method
    (Politis & Romano, 1994). This method resamples data with random-length blocks to 
    preserve temporal dependency.
    
    Args:     
        data (numpy.ndarray): A 1-dimensional array containing the time-series data..
        m (float): The average block length for resampling. Must be positive.
        sample_length (int): The desired length of the bootstrapped sample. Must be a positive integer (a NumPy integer is fine).
        rng (None, int or numpy.random.Generator): None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works.
     
    Returns:     
        np.ndarray: An array of length `sample_length` containing the bootstrapped sample.

    Raises:
        ValueError: If m is not positive (or is NaN).
        ValueError: If sample_length is not a positive integer.
        ValueError: If data is not an numpy array.
        ValueError: If data array is empty.
        ValueError: If `data` is not a 1-dimensional numpy array.
      
    Example of use:
    >>> import numpy as np
    >>> data = np.array([1,2,3,4,5,6,7,8,9,10])
    >>> m = 4
    >>> sample_length = 12
    >>> stationary_bootstrap(data, m, sample_length, rng=0)
    array([10.,  7.,  2.,  3.,  4.,  5.,  6.,  7.,  8.,  9., 10.,  8.])

    Reference:
    Dimitris N. Politis & Joseph P. Romano (1994) The Stationary Bootstrap, Journal of the American Statistical 
        Association, 89:428, 1303-1313, DOI: 10.1080/01621459.1994.10476870    

    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021.
    """

    # Input validation
    rng = as_generator(rng)
    if not m > 0: # also rejects NaN, which would start a new block at every step
        raise ValueError("Block length 'm' must be positive")
    if isinstance(sample_length, bool) or not isinstance(sample_length, (int, np.integer)): # it sizes the output array
        raise ValueError(f"Sample length must be positive and an integer. Got {sample_length!r}")
    if sample_length <= 0:
        raise ValueError("Sample length must be positive")
    if not isinstance(data, np.ndarray):
        raise ValueError("data needs to be as a numpy array")
    if data.size == 0:
        raise ValueError("Data array cannot be empty")
    if data.ndim != 1:
        raise ValueError("data must be a 1-dimensional array")
    

    accept = 1/m 
    data_length = data.shape[0]

    sample_index = rng.integers(0, high=data_length, size=1)[0]
    sample = np.zeros((sample_length,))
    for i_sample in range(sample_length):
        if rng.uniform(0,1,1)>=accept:
            sample_index += 1
            if sample_index >= data_length:
                sample_index=0
        else:
            sample_index = rng.integers(0, high=data_length, size=1)[0]

        sample[i_sample] = data[sample_index]
    return sample


def optimal_block_length(data: np.ndarray) ->float:
    """
    Function calculates the optimal parameter value when using a stationary bootstraping algorithm.
    The method is based on the 2004 paper by Politis & White:
    Dimitris N. Politis & Halbert White (2004) Automatic Block-Length Selection for the Dependent Bootstrap, Econometric Reviews, 
    23:1, 53-70, DOI: 10.1081/ETC-120028836

    The code was modified compared to Patton's implementation in that it takes as input a one dimensional time-series 
    and returns the optimalblock size only for the stationary bootstrap algorithm.
    
    The time series must have at least 12 elements, otherwise a ValueError is raised. The first step estimates each
    autocorrelation from the n - mmax observations after the first mmax = ceil(sqrt(n)) + 5, and below 12 elements
    there are fewer than 3 of them.


    Parameters
    ----------
        data ... ndarray array containing the time-series that we wish to bootstrap.
            Ex. np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2])

    Returns
    -------
       Bstar ... optimal value of the parameter m, the mean block length. It is at most ceil(min(3*sqrt(n), n/3)) and can be below 1
                 for weakly dependent data (stationary_bootstrap treats values below 1 like 1). Ex. 1

    Example of use:
    >>> import numpy as np
    >>> data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2])
    >>> float(optimal_block_length(data))
    4.0

    Original Matlab version written by:
    James P. LeSage, Dept of Economics
    University of Toledo
    2801 W. Bancroft St,
    Toledo, OH 43606
    jpl@jpl.econ.utoledo.edu

    This Python implementation is based on Andrew J. Patton's Matlab code avalible at:
    http://public.econ.duke.edu/~ap172/

    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021.
    """
    
    n = data.shape[0]
    # The first step estimates each autocorrelation from the n - mmax observations after the first mmax = ceil(sqrt(n)) + 5.
    # Below 12 elements there are fewer than 3, so the autocorrelations are undefined (0 or 1 observations) or always +1 or -1 (2)
    if n < 12:
        raise ValueError("The time series must have at least 12 elements")
    kn = max(5,np.sqrt(np.log10(n)))
    mmax = int(np.ceil(np.sqrt(n))+kn)
    bmax = np.ceil(min(3*np.sqrt(n),n/3))
    c = 2

    temp = mlag(data, mmax)
    temp = np.delete(temp,range(mmax), 0) # Remove first rows where there are 0`s
    corcoef = np.zeros(mmax)
    # Calculate autocorelation R^hat (s)
    for iCor in range(0, mmax):
       corcoef[iCor] = np.corrcoef(data[mmax:],temp[:,iCor])[0,1] 

    temp2 = np.transpose(mlag(corcoef,kn))
    temp3 = np.zeros((kn,corcoef.shape[0]+1-kn))
    for iRow in range(kn): # Create a matrix of autocorrelations R^hat (s) each row starts one lag further
        # To do this, take lagged correlations from mlag() and add to the last place the last kn corcoef (lags mmax-kn+1 to mmax),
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
        temp = mlag(data,M)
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
        LamTemp =lam(kk/M)

        for iHat in range(acv3.shape[0]):
            Ghat += LamTemp[iHat]* np.absolute(kk[iHat])*acv3[iHat,0]
            DSBhat +=  LamTemp[iHat]*acv3[iHat,0]
        DSBhat = 2* np.square(DSBhat)

        Bstar = np.power(2*np.square(Ghat)/DSBhat,1/3)*np.power(n,1/3)

        if Bstar>bmax:
            Bstar = bmax
    else:
        Bstar = 1
    return Bstar


def mlag(x: np.ndarray,n)-> np.ndarray:
    """
    Returns a numpy array in which the k-th column is the series x pushed down (lagged) by k places.
    
    Parameters
    ----------
       x ... ndarray array for which the lagged matrix is calculated. np.array([1,2,3,4])
       n ... integer specifying how many lags does the function consider

    Returns
    -------
        xlag... ndarray contining the k-th lagged values in the k-th column of the matrix

    Example of use
    >>> import numpy as np
    >>> x = np.array([1,2,3,4])
    >>> n = 2
    >>> mlag(x,n)
    array([[0., 0.],
           [1., 0.],
           [2., 1.],
           [3., 2.]])

    The function was tested passing a numpy array (ndarray) as input and requires numpy to run.

    Original Matlab version written by:
    James P. LeSage, Dept of Economics
    University of Toledo
    2801 W. Bancroft St,
    Toledo, OH 43606
    jpl@jpl.econ.utoledo.edu

    This Python implementation is based on Andrew J. Patton's Matlab code avalible at:
    http://public.econ.duke.edu/~ap172/
    
    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021
    """
    nobs = x.shape[0]
    out = np.zeros((nobs,n))
    for iLag in range(1,n+1):
        for iCol in range(nobs-iLag):
            out[iCol+iLag, iLag-1] = x[iCol]
    return out


def lam(x: np.ndarray)-> np.ndarray:
    """
    Returns the value at points x of the Trapezoidal function. Trapezoidal funcion maps all numbers bigger than 1 or smaller than -1 to zero.
    Values between -1/2 to 1/2 to 1 and the rest either on the line connecting (-1,0) to (-1/2,1) or (1/2,1) to (1,0).

    Parameters
    ----------
       x ... ndarray array of points on which we wish to apply the trapezoidal mapping. 
           Ex. np.array([-1,0.2,0.3,0.7])

    Returns
    -------
       out ... ndarray of mapped points Ex. array([0. , 1. , 1. , 0.6])

    Example of use:
    >>> import numpy as np
    >>> x = np.array([0.55])
    >>> lam(x)
    array([0.9])

    Original Matlab version written by:
    James P. LeSage, Dept of Economics
    University of Toledo
    2801 W. Bancroft St,
    Toledo, OH 43606
    jpl@jpl.econ.utoledo.edu

    This Python implementation is based on Andrew J. Patton's Matlab code avalible at:
    http://public.econ.duke.edu/~ap172/
    
    Implemented by Gregor Fabjan from Qnity Consultants on 12/11/2021.
    """
    
    nrow = x.shape[0]
    out = np.zeros(nrow)
    for row in range(nrow):
        out[row] = (abs(x[row])>=0) * (abs(x[row])<0.5) + 2 * (1-abs(x[row])) * (abs(x[row])>=0.5) * (abs(x[row])<=1)
    return out


# Names used before the package existed. They still work but warn; they will be removed in a future release.
OptimalLength = deprecated_alias(optimal_block_length, "OptimalLength")
