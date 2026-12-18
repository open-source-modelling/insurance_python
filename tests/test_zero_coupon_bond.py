import numpy as np
import pytest
from insurance_python import ZeroCouponBond

# Parameters of the two-factor Vasicek model without noise: the nominal rate stays at b_real + b_inflation = 0.03
PARAMS = dict(r0_real=0.01, r0_inflation=0.02, a_real=1.0, a_inflation=1.0, b_real=0.01, b_inflation=0.02, sigma_real=0.0, sigma_inflation=0.0, rho=0.5)

# Without noise and starting at the long-term means, the nominal rate is constant at b[0] + b[1],
# so the bond price is exp(-(b[0] + b[1]) * maturity). The old code integrated with a step of 1 instead of dt,
# over the whole simulation horizon instead of up to maturity, and used the real rate
def test_zero_coupon_bond_price_with_constant_rates():
    b = [0.01, 0.02]
    bond = ZeroCouponBond(2)
    price = bond.price(**{**PARAMS, "r0_real": b[0], "r0_inflation": b[1], "b_real": b[0], "b_inflation": b[1]}, T=5, dt=0.1, n_scenarios=3)
    assert price == pytest.approx(np.exp(-(b[0] + b[1]) * 2))
    assert bond._price == price

def test_zero_coupon_bond_maturity_checks():
    with pytest.raises(ValueError, match="at least the maturity"):
        ZeroCouponBond(2).price(**PARAMS, T=1, dt=0.1, n_scenarios=1)
    with pytest.raises(ValueError, match="multiple of dt"):
        ZeroCouponBond(1.25).price(**PARAMS, T=2, dt=0.5, n_scenarios=1)

# No scenarios used to give a NaN price with only a NumPy warning
@pytest.mark.parametrize("n_scenarios", [0, -5])
def test_zero_coupon_bond_needs_at_least_one_scenario(n_scenarios):
    with pytest.raises(ValueError, match="at least 1"):
        ZeroCouponBond(1).price(**PARAMS, T=1, dt=0.1, n_scenarios=n_scenarios)

@pytest.mark.parametrize("n_scenarios", [2.5, 10.0, None, True, "10"])
def test_zero_coupon_bond_number_of_scenarios_must_be_an_integer(n_scenarios):
    with pytest.raises(TypeError, match="n_scenarios must be an integer"):
        ZeroCouponBond(1).price(**PARAMS, T=1, dt=0.1, n_scenarios=n_scenarios)

# NumPy integers are valid numbers of scenarios
def test_zero_coupon_bond_accepts_numpy_integer_scenarios():
    price = ZeroCouponBond(1).price(**PARAMS, T=1, dt=0.1, n_scenarios=np.int64(2))
    assert price == pytest.approx(np.exp(-0.03))

# A negative maturity used to return a price, from a path sliced from the end
@pytest.mark.parametrize("maturity", [0, -1, np.nan])
def test_non_positive_maturity_raises(maturity):
    with pytest.raises(ValueError, match="maturity of the bond must be positive"):
        ZeroCouponBond(maturity)

# price takes the parameters of simulate_vasicek_two_factor by the same names, keyword-only. The old pairs,
# such as a = [1.0, 1.0], now raise an error
def test_price_takes_the_two_factor_names():
    assert ZeroCouponBond(1).price(**PARAMS, T=1, dt=0.1, n_scenarios=1) == pytest.approx(np.exp(-0.03))
    with pytest.raises(TypeError):
        ZeroCouponBond(1).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, 0.1, 1)

# Invalid model parameters are caught by the checks of simulate_vasicek_two_factor
def test_invalid_model_parameter_raises():
    with pytest.raises(ValueError, match="sigma_real must be non-negative"):
        ZeroCouponBond(1).price(**{**PARAMS, "sigma_real": -0.01}, T=1, dt=0.1, n_scenarios=1)

# price simulates all scenarios in one call with n_paths. The scenarios are the same as one call per scenario with a
# shared Generator, so the price is the same as the mean of those discount factors
def test_price_matches_one_simulation_per_scenario():
    from insurance_python import simulate_vasicek_two_factor
    params = {**PARAMS, "sigma_real": 0.01, "sigma_inflation": 0.02}
    price = ZeroCouponBond(2).price(**params, T=3, dt=0.5, n_scenarios=20, rng=np.random.default_rng(4))
    generator = np.random.default_rng(4)
    discount_factors = []
    for _ in range(20):
        path = simulate_vasicek_two_factor(**params, T=3, dt=0.5, rng=generator)["Nominal Interest Rate"].iloc[:5]
        discount_factors.append(np.exp(-np.trapezoid(path.to_numpy(), path.index.to_numpy())))
    assert price == pytest.approx(np.mean(discount_factors), rel=1e-14)
