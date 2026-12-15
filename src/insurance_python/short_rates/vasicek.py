"""Vasicek models of interest rates: one factor, and two factors (real rate and inflation)."""

from typing import Sequence

import numpy as np
import pandas as pd

from .._random import as_generator
from .._deprecation import deprecated_alias
from ..simulation.brownian import BrownianMotion

__all__ = ["simulate_vasicek_one_factor", "simulate_vasicek_two_factor"]

def simulate_vasicek_one_factor(r0: float = 0.1, a: float = 1.0, lam: float = 0.1, sigma: float = 0.2, T: float = 52, dt: float = 0.1, rng=None) -> pd.DataFrame:
    """ Simulates a temporal series of interest rates using the One Factor Vasicek model
     interest_rate_simulation = simulate_vasicek_one_factor(r0, a, lam, sigma, T, dt)
    
     Arguments:
       r0    = float, starting interest rate of the vasicek process. Can be negative.
       a     = float, speed of reversion parameter that characterizes the velocity at which such trajectories will regroup around lam in time. Must be positive.
       lam   = float, long term mean level that all future trajectories will evolve around. Can be negative.
       sigma = float, instantaneous volatility of the rate. It is an absolute volatility in units of the rate: sigma = 0.01 means changes of about 1 percentage point per year. Must be non-negative; sigma = 0 gives the deterministic path.
       T     = float, end modelling time. From 0 to T the time series runs. Must be positive.
       dt    = float, increment of time that the process runs on. Ex. dt = 0.1 then the time series is 0, 0.1, 0.2,... Must be positive, and T must be a multiple of dt.
       rng   = None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works.

     Returns:
       interest_rate_simulation = N x 1 Pandas DataFrame where index is modelling time and values are a realisation of the interest rate

     Raises:
       ValueError if a, T or dt is not positive, sigma is negative, T is not a multiple of dt, or any input is NaN or infinite.

     Example:
       Model the interest rate which is 10% today. The absolute volatility of the rate is 2 percentage points per year (sigma = 0.02). The external analysis points out that the mean reversion parameter is 1 and the long-term interest rate level is 10%. The user is interested in an interest rate projection of the next 10 years in increments of 6 months (0.5 years)

       import pandas as pd
       import numpy as np

       np.random.seed(1)
       simulate_vasicek_one_factor(0.1, 1.0, 0.1, 0.02, 10, 0.5)
       [out] =       Interest Rate
               Time               
               0.0        0.100000
               0.5        0.118264
               1.0        0.104199
               1.5        0.096608
               2.0        0.085878
               2.5        0.101165
               3.0        0.074829
               3.5        0.104351
               4.0        0.094080
               4.5        0.099997
               5.0        0.097194
               5.5        0.114738
               6.0        0.085775
               6.5        0.087747
               7.0        0.088250
               7.5        0.105621
               8.0        0.091042
               8.5        0.092628
               9.0        0.085658
               9.5        0.091776
               10.0       0.101565
     For more information see https://en.wikipedia.org/wiki/Vasicek_model
    """
    
    rng = as_generator(rng)
    if not (np.isfinite(r0) and np.isfinite(lam)):
        raise ValueError("r0 and lam must be finite numbers")
    if not 0 < a < np.inf: # also rejects NaN
        raise ValueError("a must be positive") # a = 0 is a Brownian motion without mean reversion, which needs other formulas
    if not 0 <= sigma < np.inf: # also rejects NaN
        raise ValueError("sigma must be non-negative")
    if not (0 < T < np.inf and 0 < dt < np.inf): # also rejects NaN. A negative T with a negative dt would pass the check below
        raise ValueError("T and dt must be positive numbers")
    steps = int(round(T / dt)) # number of subintervals of length dt. round() because e.g. 0.3 / 0.1 = 2.9999999999999996
    if steps < 1 or not np.isclose(steps * dt, T):
        raise ValueError("T must be a positive multiple of dt")
    N = steps + 1 # number of end-points of subintervals of length dt between 0 and max modelling time T

    time, delta_t = np.linspace(0, T, num = N, retstep = True)

    r = np.ones(N) * r0

    for t in range(1,N):
        r[t] = r[t-1] * np.exp(-a*delta_t)+lam*(1-np.exp(-a*delta_t))+sigma*np.sqrt((1-np.exp(-2*a*delta_t))/(2*a))* rng.normal(loc = 0,scale = 1)

    data = {'Time' : time, 'Interest Rate' : r}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data).set_index('Time') # pandas 3.1 deprecates inplace = True

    return interest_rate_simulation


def simulate_vasicek_two_factor(r0: Sequence[float] = (0.1, 0.1), a: Sequence[float] = (1.0, 1.0), b: Sequence[float] = (0.1, 0.1), sigma: Sequence[float] = (0.2, 0.2), rho: float = 0.5, T: float = 52, dt: float = 0.1, rng=None) -> pd.DataFrame:
    # SIMULATE_VASICEK_TWO_FACTOR calculates a posible sample path of the nominal interest rate by simulating the real rate and inflation. Both are assumed to follow a mean-reverting vasicek process,
    # simulated with its exact transition distribution
    # interest_rate_simulation = simulate_vasicek_two_factor(r0, a, b, sigma, rho, T, dt)
    #
    # Arguments:
        #   r0    = list with 2 floats, starting interest rate of each vasicek process  
    #   a     = list with 2 floats, speed of reversion of each process that characterizes the velocity at which such trajectories will regroup around each b
    #   b     = list with 2 floats, long term mean level of each process. All future trajectories of r will evolve around a mean level b in the long run 
    #   sigma = list with 2 floats, instantaneous volatility, amplitude of randomness of each process
    #   rho  = float between -1 and 1, specifying the correlation coefficient of the Brownian motion. ex. rho = 0.4 means that two
    #             Brownian procesess on the same modeling time interval have a correlation coefficient of 0.4.
    #   T    = float specifying the maximum modeling time. ex. if T = 2 then modelling time will run from 0 to 2
    #   dt   = float specifying the length of each subinterval. ex. dt=0.1, then the time grid is 0, 0.1, 0.2, ..., T. T must be a multiple of dt 
    #   rng  = None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works.
    #
    # Returns:
    #   interest_rate_simulation = pandas dataframe indexed by modelling time with 2 columns: the real interest rate and the nominal interest rate (real rate + inflation)
    #
    # Example:
    #
    #   import numpy as np       
    #   import pandas as pd
    #   simulate_vasicek_two_factor([0.1, 0.2], [1.0, 0.5],[0.1, 0.2], [0.2, 0.2], 0.5, 52,0.1)
    #   [out]  pandas dataframe indexed by time with 2 columns and 521 rows (times 0, 0.1, ..., 52)
    #

    rng = as_generator(rng)
    for name, value in [("r0", r0), ("a", a), ("b", b), ("sigma", sigma)]: # a third element would be ignored without an error
        if np.size(value) != 2:
            raise ValueError(f"{name} must have 2 elements, one for the real rate and one for inflation")
    if rho is None or not -1 <= rho <= 1: # the two processes need a correlation between -1 and 1; this also rejects NaN
        raise ValueError("rho must be a number between -1 and 1")
    if not dt > 0: # checked here because N below divides by dt; this also rejects NaN
        raise ValueError("dt must be positive")
    for name, value in [("a", a), ("sigma", sigma)]: # a negative speed makes the process drift away from b, a negative volatility flips the sign of its noise
        if not np.all(np.asarray(value, dtype = float) >= 0): # also rejects NaN
            raise ValueError(f"{name} must be non-negative")

    N = int(round(T / dt)) + 1  # number of points on the time grid 0, dt, 2*dt, ..., T (generate_wiener_process checks that T is a multiple of dt)

    time, delta_t = np.linspace(0, T, num = N, retstep = True) # time is a series from 0 to T with step dt

    a_e, a_s = a[0], a[1]

    b_e, b_s = b[0], b[1]

    sigma_e, sigma_s = sigma[0], sigma[1]

    # Exact discretisation of the two Vasicek processes, as in the one factor model. Over a step delta_t each process
    # decays towards its mean by exp(-a*delta_t) and receives normal noise with variance sigma^2 * (1 - exp(-2*a*delta_t)) / (2*a).
    # The noise of the two processes has covariance rho * sigma_e * sigma_s * (1 - exp(-(a_e+a_s)*delta_t)) / (a_e+a_s).
    def integral_of_exp(k): # integral of exp(-k*u) du from 0 to delta_t
        return delta_t if k == 0 else (1 - np.exp(-k * delta_t)) / k

    var_e, var_s = integral_of_exp(2 * a_e), integral_of_exp(2 * a_s) # variance of the noise of each process divided by sigma^2
    rho_noise = rho * integral_of_exp(a_e + a_s) / np.sqrt(var_e * var_s) # correlation of the noise of the two processes, equal to rho if a_e = a_s

    wiener_process = BrownianMotion().generate_wiener_process(T, dt, rho_noise, rng=rng) # Sample paths of two Wiener processes (Brownian motions) whose increments have correlation rho_noise

    # The increments of the Brownian motions have variance delta_t; rescaling them gives the exact noise of each process
    noise_e = sigma_e * np.sqrt(var_e / delta_t) * np.diff(wiener_process[0])
    noise_s = sigma_s * np.sqrt(var_s / delta_t) * np.diff(wiener_process[1])

    r_e, s = np.ones(N) * r0[0], np.ones(N) * r0[1]

    decay_e, decay_s = np.exp(-a_e * delta_t), np.exp(-a_s * delta_t)

    for t in range(1,N):
        r_e[t] = r_e[t-1] * decay_e + b_e * (1 - decay_e) + noise_e[t-1] # Real interest rate
        s[t] = s[t-1] * decay_s + b_s * (1 - decay_s) + noise_s[t-1] # Inflation rate

    r_s = r_e + s # Nominal interest rate as real interest rate plus inflation

    data = {'Time' : time, 'Real Interest Rate' : r_e, 'Nominal Interest Rate' : r_s}

    interest_rate_simulation = pd.DataFrame.from_dict(data = data)
    interest_rate_simulation.set_index('Time', inplace = True)

    return interest_rate_simulation


# Names used before the package existed. They still work but warn; they will be removed in a future release.
simulate_Vasicek_One_Factor = deprecated_alias(simulate_vasicek_one_factor, "simulate_Vasicek_One_Factor")
