"""Monte Carlo price of a zero-coupon bond under the two-factor Vasicek model."""

import numpy as np

from .._random import as_generator
from ..short_rates.vasicek import simulate_vasicek_two_factor

__all__ = ["ZeroCouponBond"]

class ZeroCouponBond():

    def __init__(self,
                 maturity):

        if not maturity > 0: # also rejects NaN
            raise ValueError("The maturity of the bond must be positive")
        self._T = maturity

    def price(self, r0, a, b, sigma, rho, T, dt, nScen, rng=None):
        # PRICE calculates the price of a zero cupon bond paying 1 at its maturity (self._T) using Monte Carlo simulation
        # of the nominal short rate and numeric integration: price = mean over scenarios of exp(-integral of r from 0 to maturity)
        # price(self, r0, a, b, sigma, rho, T, dt, nScen)
        #
        # Arguments:
        #   self  = reference to the current instance of the class.
        #   r0    = list with 2 floats, starting interest rate of each vasicek process
        #   a     = list with 2 floats, speed of reversion of each process that characterizes the velocity at which such trajectories will regroup around each b
        #   b     = list with 2 floats, long term mean level of each process. All future trajectories of r will evolve around a mean level b in the long run
        #   sigma = list with 2 floats, instantaneous volatility, amplitude of randomness of each process
        #   rho   = float, specifying the correlation coefficient of the Brownian motion. ex. rho = 0.4 means that two
        #             Brownian procesess on the same modeling time interval have a correlation coefficient of 0.4.
        #   T     = float specifying the maximum modeling time of the simulation. Must be at least the maturity of the bond.
        #   dt    = float specifying the length of each subinterval. ex. dt=0.1, then the time grid is 0, 0.1, 0.2, ..., T.
        #             T and the maturity of the bond must be multiples of dt.
        #   nScen = positive integer, number of simulated scenarios of which the mean is the price estimation
        #   rng   = None, an integer seed or a numpy.random.Generator. An integer or a Generator gives reproducible results without changing NumPy's global random state; None (the default) uses NumPy's global random state, so np.random.seed still works. All scenarios are drawn from one stream of random numbers.
        #
        # Returns:
        #   The price of the zero cupon bond, which is also stored in the property _price
        #
        # The integral of the rate uses the trapezoidal rule on the dt grid, so a coarse dt biases the price slightly
        # (about 0.4% for a 5-year bond with dt = 0.5). Use a smaller dt when the price needs to be accurate.
        #
        # Example:
        #   zero_coupon_bond = ZeroCouponBond(1)
        #   zero_coupon_bond.price([0.014, 0.06], [0.8, 1], [0.01, 0.015], [0.05, 0.04], 0.6, 1, 0.1, 1000)

        rng = as_generator(rng)
        if isinstance(nScen, bool) or not isinstance(nScen, (int, np.integer)): # the number of scenarios sizes an array
            raise TypeError("nScen must be an integer")
        if nScen < 1: # the mean of no scenarios would be NaN, returned with only a NumPy warning
            raise ValueError("nScen must be at least 1")
        if not dt > 0: # checked here because the number of steps to maturity divides by dt; this also rejects NaN
            raise ValueError("dt must be positive")
        if T < self._T and not np.isclose(T, self._T):
            raise ValueError("The simulation horizon T must be at least the maturity of the bond")
        steps_to_maturity = int(round(self._T / dt))
        if not np.isclose(steps_to_maturity * dt, self._T):
            raise ValueError("The maturity of the bond must be a multiple of dt")

        discount_factors = np.zeros(nScen)
        for i in range(nScen):
            simulation = simulate_vasicek_two_factor(r0, a, b, sigma, rho, T, dt, rng=rng)
            # The bond pays a nominal amount, so it is discounted with the nominal rate up to its maturity
            nominal_rate = simulation['Nominal Interest Rate'].values[:steps_to_maturity + 1]
            time = simulation.index.values[:steps_to_maturity + 1]
            discount_factors[i] = np.exp(-np.trapezoid(nominal_rate, time))
        self._price = np.mean(discount_factors)
        return self._price

    # Previous name of the method, kept so that existing code keeps working
    price_Vasicek_Two_Factor = price
