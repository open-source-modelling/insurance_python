"""Monte Carlo price of a zero-coupon bond under the two-factor Vasicek model."""

import numpy as np
from collections.abc import Sequence 

from .._random import RNGLike, as_generator
from ..short_rates.vasicek import simulate_vasicek_two_factor

__all__ = ["ZeroCouponBond"]

class ZeroCouponBond:
    """
    Zero-coupon bond paying 1 at maturity, priced by Monte Carlo under the two-factor Vasicek model.

    Parameters
    ----------
    maturity : float
        Maturity of the bond, in years. It must be positive.

    Raises
    ------
    ValueError
        If ``maturity`` is not positive.

    Examples
    --------
    >>> from insurance_python import ZeroCouponBond
    >>> bond = ZeroCouponBond(1)
    >>> price = bond.price([0.01, 0.02], [1.0, 0.5], [0.01, 0.02], [0.01, 0.01], 0.5, 1, 0.1, 1000, rng=1)
    >>> round(float(price), 4)
    0.971
    """
    def __init__(self, maturity:float)->None:

        if not maturity > 0: # also rejects NaN
            raise ValueError("The maturity of the bond must be positive")
        self._T = maturity

    def price(self, r0: Sequence[float], a: Sequence[float], b: Sequence[float], sigma: Sequence[float], rho: float, T: float, dt: float, nScen: int, rng: RNGLike = None) -> float:
        """
        Monte Carlo price of the bond.

        Simulates the nominal short rate with
        [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor] and averages
        ``exp(-integral of r from 0 to maturity)`` over the scenarios.

        Parameters
        ----------
        r0, a, b, sigma, rho, T, dt
            Parameters of [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor].
            ``T`` must be at least the maturity of the bond, and the maturity must be a multiple of ``dt``.
        nScen : int
            Number of scenarios. It must be at least 1.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
            Source of random numbers. An integer seed or a Generator gives reproducible results without changing
            NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
            still makes results reproducible.
            All scenarios are drawn from one stream of random numbers.

        Returns
        -------
        float
            The estimated price, which is also stored in the attribute ``_price``.

        Raises
        ------
        TypeError
            If ``nScen`` is not an integer.
        ValueError
            If ``nScen`` is below 1, ``dt`` is not positive, ``T`` is shorter than the maturity, or the maturity is
            not a multiple of ``dt``.

        Notes
        -----
        The integral of the rate uses the trapezoidal rule on the ``dt`` grid, so a coarse ``dt`` biases the price
        slightly (about 0.4% for a 5-year bond with ``dt = 0.5``). Use a smaller ``dt`` when the price needs to be
        accurate.
        """
        
        generator = as_generator(rng)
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
            simulation = simulate_vasicek_two_factor(r0, a, b, sigma, rho, T, dt, rng=generator)
            # The bond pays a nominal amount, so it is discounted with the nominal rate up to its maturity
            nominal_rate = simulation['Nominal Interest Rate'].to_numpy()[:steps_to_maturity + 1]
            time = simulation.index.to_numpy()[:steps_to_maturity + 1]
            discount_factors[i] = np.exp(-np.trapezoid(nominal_rate, time))
        self._price = float(np.mean(discount_factors))
        return self._price

    # Previous name of the method, kept so that existing code keeps working
    price_Vasicek_Two_Factor = price
