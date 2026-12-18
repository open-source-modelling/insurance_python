"""Monte Carlo price of a zero-coupon bond under the two-factor Vasicek model."""

import numpy as np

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
    >>> price = bond.price(r0_real=0.01, r0_inflation=0.02, a_real=1.0, a_inflation=0.5, b_real=0.01, b_inflation=0.02,
    ...                    sigma_real=0.01, sigma_inflation=0.01, rho=0.5, T=1, dt=0.1, n_scenarios=1000, rng=1)
    >>> round(float(price), 4)
    0.971
    """
    def __init__(self, maturity:float)->None:

        if not maturity > 0: # also rejects NaN
            raise ValueError("The maturity of the bond must be positive")
        self._T = maturity

    def price(self, *, r0_real: float, r0_inflation: float, a_real: float, a_inflation: float,
              b_real: float, b_inflation: float, sigma_real: float, sigma_inflation: float,
              rho: float, T: float, dt: float, n_scenarios: int, rng: RNGLike = None) -> float:
        """
        Monte Carlo price of the bond.

        Simulates the nominal short rate with
        [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor] and averages
        ``exp(-integral of r from 0 to maturity)`` over the scenarios.

        Parameters
        ----------
        r0_real, r0_inflation, a_real, a_inflation, b_real, b_inflation, sigma_real, sigma_inflation, rho, T, dt
            Parameters of [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor], with the
            same names and checks. ``T`` must be at least the maturity of the bond, and the maturity must be a
            multiple of ``dt``.
        n_scenarios : int
            Number of scenarios. It must be at least 1.
        rng : None, int, numpy.random.SeedSequence or numpy.random.Generator, optional
            Source of random numbers. An integer seed or a Generator gives reproducible results without changing
            NumPy's global random state. None (the default) uses NumPy's global random state, so ``np.random.seed``
            still makes results reproducible.
            All scenarios are drawn from one stream of random numbers and simulated in one call with ``n_paths``;
            they are the same as one call per scenario that shares the Generator.

        All arguments are keyword-only.

        Returns
        -------
        float
            The estimated price, which is also stored in the attribute ``_price``.

        Raises
        ------
        TypeError
            If ``n_scenarios`` is not an integer.
        ValueError
            If ``n_scenarios`` is below 1, ``dt`` is not positive, ``T`` is shorter than the maturity, the maturity is
            not a multiple of ``dt``, or a model parameter is not valid for
            [`simulate_vasicek_two_factor`][insurance_python.simulate_vasicek_two_factor].

        Notes
        -----
        The integral of the rate uses the trapezoidal rule on the ``dt`` grid, so a coarse ``dt`` biases the price
        slightly (about 0.4% for a 5-year bond with ``dt = 0.5``). Use a smaller ``dt`` when the price needs to be
        accurate.
        """
        
        generator = as_generator(rng)
        if isinstance(n_scenarios, bool) or not isinstance(n_scenarios, (int, np.integer)): # the number of scenarios sizes an array
            raise TypeError("n_scenarios must be an integer")
        if n_scenarios < 1: # the mean of no scenarios would be NaN, returned with only a NumPy warning
            raise ValueError("n_scenarios must be at least 1")
        if not dt > 0: # checked here because the number of steps to maturity divides by dt; this also rejects NaN
            raise ValueError("dt must be positive")
        if T < self._T and not np.isclose(T, self._T):
            raise ValueError("The simulation horizon T must be at least the maturity of the bond")
        steps_to_maturity = int(round(self._T / dt))
        if not np.isclose(steps_to_maturity * dt, self._T):
            raise ValueError("The maturity of the bond must be a multiple of dt")

        # All scenarios are simulated at once. They are the same as one call per scenario with a shared Generator
        simulation = simulate_vasicek_two_factor(r0_real=r0_real, r0_inflation=r0_inflation, a_real=a_real,
                                                 a_inflation=a_inflation, b_real=b_real, b_inflation=b_inflation,
                                                 sigma_real=sigma_real, sigma_inflation=sigma_inflation,
                                                 rho=rho, T=T, dt=dt, rng=generator, n_paths=int(n_scenarios))
        # The bond pays a nominal amount, so it is discounted with the nominal rate up to its maturity.
        # One row per scenario, so that each integral sums its terms in the same order as for a single path
        nominal_rate = np.ascontiguousarray(simulation['Nominal Interest Rate'].to_numpy()[:steps_to_maturity + 1].T)
        time = simulation.index.to_numpy()[:steps_to_maturity + 1]
        discount_factors = np.exp(-np.trapezoid(nominal_rate, time, axis=1))
        self._price = float(np.mean(discount_factors))
        return self._price
