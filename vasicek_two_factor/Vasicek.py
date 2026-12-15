import numpy as np
import pandas as pd
from typing import List, Sequence, Union

class BrownianMotion():

    def __init__(self, x0: float = 0) -> None:

        self.x0 = float(x0)

    def generate_wiener_process(self, T: float = 1, dt: float = 0.001, rho: float = None) -> Union[np.ndarray, List[np.ndarray]]:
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
        #   from Vasicek import BrownianMotion
        #   np.random.seed(0)
        #   BrownianMotion(x0 = 0).generate_wiener_process(3, 0.5, 0.4)
        #   [out] = [array([0.        , 1.24737338, 1.93944564, 3.26000856, 3.93182252,
        #           3.85883577, 3.96068996]),
        #           array([0.        , 0.75828086, 2.48737454, 2.38225126, 2.55288616,
        #           2.7897897 , 3.77300833])]
        #
        # For more information see https://en.wikipedia.org/wiki/Brownian_motion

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

            dW = np.random.normal(scale = np.sqrt(dt), size = steps)

            return np.cumsum(np.concatenate(([self.x0], dW)))

        else: # if rho is defined (including rho = 0), the output will be a 2-dimensional Brownian motion

            Z = np.random.normal(scale = np.sqrt(dt), size = (steps, 2)) # two independent increments per step
            dW_1 = Z[:, 0]
            dW_2 = rho * Z[:, 0] + np.sqrt(1 - rho**2) * Z[:, 1] # entangle the second with the first to get correlation rho

            W_1 = np.cumsum(np.concatenate(([self.x0], dW_1))) # Generate first BM
            W_2 = np.cumsum(np.concatenate(([self.x0], dW_2))) # Generate second BM

            return [W_1, W_2]

    # Previous name of the method, kept so that existing code keeps working
    generate_weiner_process = generate_wiener_process

    def simulate_Vasicek_Two_Factor(self, r0: Sequence[float] = (0.1, 0.1), a: Sequence[float] = (1.0, 1.0), b: Sequence[float] = (0.1, 0.1), sigma: Sequence[float] = (0.2, 0.2), rho: float = 0.5, T: float = 52, dt: float = 0.1) -> pd.DataFrame:
        # SIMULATE_VASICEK_TWO_FACTOR calculates a posible sample path of the nominal interest rate by simulating the real rate and inflation. Both are assumed to follow a mean-reverting vasicek process,
        # simulated with its exact transition distribution
        # interest_rate_simulation = simulate_Vasicek_Two_Factor(self, r0, a, b, sigma, rho, T, dt)
        #
        # Arguments:
        #   self  = reference to the current instance of the class. This class includes the x0 parameter that specifies the starting value of the Brownian motion
        #   r0    = list with 2 floats, starting interest rate of each vasicek process  
        #   a     = list with 2 floats, speed of reversion of each process that characterizes the velocity at which such trajectories will regroup around each b
        #   b     = list with 2 floats, long term mean level of each process. All future trajectories of r will evolve around a mean level b in the long run 
        #   sigma = list with 2 floats, instantaneous volatility, amplitude of randomness of each process
        #   rho  = float between -1 and 1, specifying the correlation coefficient of the Brownian motion. ex. rho = 0.4 means that two
        #             Brownian procesess on the same modeling time interval have a correlation coefficient of 0.4.
        #   T    = float specifying the maximum modeling time. ex. if T = 2 then modelling time will run from 0 to 2
        #   dt   = float specifying the length of each subinterval. ex. dt=0.1, then the time grid is 0, 0.1, 0.2, ..., T. T must be a multiple of dt 
        #
        # Returns:
        #   interest_rate_simulation = pandas dataframe indexed by modelling time with 2 columns: the real interest rate and the nominal interest rate (real rate + inflation)
        #
        # Example:
        #
        #   import numpy as np       
        #   import pandas as pd
        #   BrownianMotion().simulate_Vasicek_Two_Factor([0.1, 0.2], [1.0, 0.5],[0.1, 0.2], [0.2, 0.2], 0.5, 52,0.1)
        #   [out]  pandas dataframe indexed by time with 2 columns and 521 rows (times 0, 0.1, ..., 52)
        #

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

        wiener_process = self.generate_wiener_process(T, dt, rho_noise) # Sample paths of two Wiener processes (Brownian motions) whose increments have correlation rho_noise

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
