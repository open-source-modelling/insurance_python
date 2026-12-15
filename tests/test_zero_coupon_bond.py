import numpy as np
import pytest
from insurance_python import ZeroCouponBond

# Without noise and starting at the long-term means, the nominal rate is constant at b[0] + b[1],
# so the bond price is exp(-(b[0] + b[1]) * maturity). The old code integrated with a step of 1 instead of dt,
# over the whole simulation horizon instead of up to maturity, and used the real rate
def test_zero_coupon_bond_price_with_constant_rates():
    b = [0.01, 0.02]
    bond = ZeroCouponBond(2)
    price = bond.price(b, [1.0, 1.0], b, [0.0, 0.0], 0.5, 5, 0.1, 3)
    assert price == pytest.approx(np.exp(-(b[0] + b[1]) * 2))
    assert bond._price == price
    assert bond.price_Vasicek_Two_Factor(b, [1.0, 1.0], b, [0.0, 0.0], 0.5, 5, 0.1, 3) == pytest.approx(price)

def test_zero_coupon_bond_maturity_checks():
    with pytest.raises(ValueError, match="at least the maturity"):
        ZeroCouponBond(2).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, 0.1, 1)
    with pytest.raises(ValueError, match="multiple of dt"):
        ZeroCouponBond(1.25).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 2, 0.5, 1)

# No scenarios used to give a NaN price with only a NumPy warning
@pytest.mark.parametrize("nScen", [0, -5])
def test_zero_coupon_bond_needs_at_least_one_scenario(nScen):
    with pytest.raises(ValueError, match="at least 1"):
        ZeroCouponBond(1).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, 0.1, nScen)

@pytest.mark.parametrize("nScen", [2.5, 10.0, None, True, "10"])
def test_zero_coupon_bond_number_of_scenarios_must_be_an_integer(nScen):
    with pytest.raises(TypeError, match="nScen must be an integer"):
        ZeroCouponBond(1).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, 0.1, nScen)

# NumPy integers are valid numbers of scenarios
def test_zero_coupon_bond_accepts_numpy_integer_scenarios():
    price = ZeroCouponBond(1).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, 0.1, np.int64(2))
    assert price == pytest.approx(np.exp(-0.03))

# A negative maturity used to return a price, from a path sliced from the end
@pytest.mark.parametrize("maturity", [0, -1, np.nan])
def test_non_positive_maturity_raises(maturity):
    with pytest.raises(ValueError, match="maturity of the bond must be positive"):
        ZeroCouponBond(maturity)
