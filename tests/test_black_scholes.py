import numpy as np
import pytest
from insurance_python import simulate_black_scholes


# 0.3 / 0.1 = 2.9999999999999996 in floating point, which int() used to truncate to 2 steps
def test_time_grid_when_T_over_dt_is_not_exact_in_floating_point():
    out = simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=0.3, dt=0.1)
    assert np.allclose(out.index.values, [0, 0.1, 0.2, 0.3])

def test_T_not_multiple_of_dt_raises():
    with pytest.raises(ValueError, match="multiple of dt"):
        simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=10, dt=0.3)

# Log returns over a step dt have variance sigma^2 * dt
def test_log_return_variance():
    rng = np.random.default_rng(0)
    sigma, dt = 0.3, 0.01
    out = simulate_black_scholes(S0=100, mu=0.05, sigma=sigma, T=200, dt=dt, rng=rng)
    log_returns = np.diff(np.log(out["Price"].values))
    assert np.var(log_returns) == pytest.approx(sigma**2 * dt, rel=0.05)

# The result used to have a column "Simulation" and an unnamed index. It now matches the short-rate simulators:
# a column named after the quantity and an index named "Time"
def test_result_has_price_column_and_time_index():
    out = simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5, rng=1)
    assert list(out.columns) == ["Price"]
    assert out.index.name == "Time"
    assert np.allclose(out.index.values, [0, 0.5, 1, 1.5, 2])
    assert out["Price"].iloc[0] == 100

# The parameters used to be positional. They are now keyword-only, as in the other simulators
def test_parameters_are_keyword_only():
    with pytest.raises(TypeError):
        simulate_black_scholes(100, 0.05, 0.3, 2, 0.5)

# A zero or negative price, a negative volatility or a NaN drift used to be accepted
@pytest.mark.parametrize("argument, value, message", [("S0", 0.0, "S0 must be positive"), ("S0", -100, "S0 must be positive"),
                                                       ("sigma", -0.3, "sigma must be non-negative"), ("mu", np.nan, "mu must be a finite number")])
def test_invalid_parameters_raise(argument, value, message):
    params = dict(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5)
    params[argument] = value
    with pytest.raises(ValueError, match=message):
        simulate_black_scholes(**params)

# Without noise the price grows at the rate mu
def test_deterministic_path():
    out = simulate_black_scholes(S0=100, mu=0.05, sigma=0.0, T=2, dt=0.5)
    assert np.allclose(out["Price"].values, 100 * np.exp(0.05 * out.index.values))
