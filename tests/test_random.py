"""The rng argument of the functions that draw random numbers."""

import numpy as np
import pytest

import insurance_python as ip

# Each entry draws random numbers through the function and returns them as an array
CALLS = {
    "simulate_black_scholes": lambda rng: ip.simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5, rng=rng).values,
    "correlated_brownian_motion": lambda rng: ip.correlated_brownian_motion([1, 2], np.array([[1, 0.8], [0.8, 3]]), 5, rng=rng),
    "BrownianMotion.generate_wiener_process": lambda rng: ip.BrownianMotion().generate_wiener_process(1, 0.1, 0.4, rng=rng).values,
    "simulate_vasicek_one_factor": lambda rng: ip.simulate_vasicek_one_factor(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=2, dt=0.5, rng=rng).values,
    "simulate_vasicek_two_factor": lambda rng: ip.simulate_vasicek_two_factor(r0_real=0.1, r0_inflation=0.1, a_real=1.0, a_inflation=1.0, b_real=0.1, b_inflation=0.1, sigma_real=0.2, sigma_inflation=0.2, rho=0.5, T=2, dt=0.5, rng=rng).values,
    "simulate_hull_white_one_factor": lambda rng: ip.simulate_hull_white_one_factor(np.array([0.0, 1.0, 2.0]), np.array([0.025, 0.03, 0.035]), a=0.1, sigma=0.01, rng=rng).values,
    "simulate_dothan_one_factor": lambda rng: ip.simulate_dothan_one_factor(r0=0.1, mu=-1.0, sigma=0.2, T=2, dt=0.5, rng=rng).values,
    "stationary_bootstrap": lambda rng: ip.stationary_bootstrap(np.arange(10.0), 3.0, 20, rng=rng),
    "ZeroCouponBond.price": lambda rng: np.array([ip.ZeroCouponBond(1).price(r0_real=0.01, r0_inflation=0.02, a_real=1.0, a_inflation=1.0, b_real=0.01, b_inflation=0.02, sigma_real=0.05, sigma_inflation=0.04, rho=0.5, T=1, dt=0.1, n_scenarios=5, rng=rng)]),
    "SSA.forecast": lambda rng: ip.SSA(np.sin(np.arange(60) / 3) + np.arange(60) / 30, 12, rng=rng).forecast(2, 3, n_samples=10).samples,
}


@pytest.mark.parametrize("name", CALLS)
def test_same_seed_gives_same_result(name):
    call = CALLS[name]
    np.testing.assert_array_equal(call(42), call(42))
    np.testing.assert_array_equal(call(42), call(np.random.default_rng(42)))


@pytest.mark.parametrize("name", CALLS)
def test_different_seeds_give_different_results(name):
    call = CALLS[name]
    assert not np.array_equal(call(1), call(2))


@pytest.mark.parametrize("name", CALLS)
def test_seed_does_not_change_the_global_random_state(name):
    np.random.seed(0)
    expected = np.random.random()
    np.random.seed(0)
    CALLS[name](42)
    assert np.random.random() == expected


@pytest.mark.parametrize("name", CALLS)
def test_a_generator_is_shared_between_calls(name):
    rng = np.random.default_rng(0)
    first, second = CALLS[name](rng), CALLS[name](rng)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("name", CALLS)
def test_without_rng_np_random_seed_still_works(name):
    call = CALLS[name]
    np.random.seed(5)
    a = call(None)
    np.random.seed(5)
    b = call(None)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("rng", [1.5, "1", True, np.random.RandomState(0)])
def test_invalid_rng_raises(rng):
    with pytest.raises(TypeError, match="rng must be"):
        ip.simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5, rng=rng)
