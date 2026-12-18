import numpy as np
import pytest
from insurance_python import BrownianMotion, ZeroCouponBond, simulate_vasicek_two_factor

# rho = 0 means two uncorrelated Brownian motions, not a one-dimensional one
def test_zero_correlation_gives_two_paths():
    rng = np.random.default_rng(0)
    W = BrownianMotion().generate_wiener_process(T=1, dt=0.01, rho=0.0, rng=rng)
    assert list(W.columns) == ["W1", "W2"]
    out = simulate_vasicek_two_factor(rho=0.0, rng=rng)
    assert out.shape[1] == 2

# The time index used to have T/dt points with a step slightly larger than dt (0.10019 for T = 52, dt = 0.1)
def test_time_grid_has_step_dt():
    rng = np.random.default_rng(0)
    out = simulate_vasicek_two_factor(T=52, dt=0.1, rng=rng)
    assert out.shape == (521, 2)
    assert np.allclose(np.diff(out.index.values), 0.1)
    assert out.index[-1] == pytest.approx(52)

def test_T_not_multiple_of_dt_raises():
    with pytest.raises(ValueError, match="multiple of dt"):
        simulate_vasicek_two_factor(T=10, dt=0.3)

# A correlation outside [-1, 1] used to give NaN nominal rates (with only a NumPy warning, or none for NaN),
# and rho = None an unrelated TypeError
@pytest.mark.parametrize("rho", [1.5, -2, np.nan, None])
def test_invalid_rho_raises(rho):
    with pytest.raises(ValueError, match="between -1 and 1"):
        simulate_vasicek_two_factor(rho=rho, T=1, dt=0.1)
    if rho is not None: # None is valid here: it asks for one Brownian motion
        with pytest.raises(ValueError, match="between -1 and 1"):
            BrownianMotion().generate_wiener_process(1, 0.1, rho)

# rho = -1 and 1 are valid: the two Brownian motions are perfectly correlated
@pytest.mark.parametrize("rho", [-1, 1])
def test_perfect_correlation_is_valid(rho):
    out = simulate_vasicek_two_factor(rho=rho, T=1, dt=0.1)
    assert np.isfinite(out.values).all()

# Each parameter list needs one value for the real rate and one for inflation. A third value used to be ignored
# without an error, and a single value raised an IndexError
@pytest.mark.parametrize("argument", ["r0", "a", "b", "sigma"])
@pytest.mark.parametrize("value", [[0.1], [0.1, 0.1, 0.1]])
def test_parameter_lists_need_two_elements(argument, value):
    with pytest.raises(ValueError, match=f"{argument} must have 2 elements"):
        simulate_vasicek_two_factor(**{argument: value}, T=1, dt=0.1)

# The rates are simulated with the exact transition, so large time steps do not distort the distribution.
# The Euler scheme used before overstated the long-run variances by 24% and 32% for these parameters.
def test_long_run_moments_with_large_time_step():
    rng = np.random.default_rng(0)
    a, b, sigma, rho, dt = [0.8, 1.0], [0.01, 0.015], [0.05, 0.04], 0.6, 0.5
    out = simulate_vasicek_two_factor(b, a, b, sigma, rho, 50000, dt, rng=rng)
    real = out["Real Interest Rate"].values
    inflation = out["Nominal Interest Rate"].values - real
    assert np.var(real) == pytest.approx(sigma[0]**2 / (2 * a[0]), rel=0.05)
    assert np.var(inflation) == pytest.approx(sigma[1]**2 / (2 * a[1]), rel=0.05)
    assert np.corrcoef(real, inflation)[0, 1] == pytest.approx(2 * rho * np.sqrt(a[0] * a[1]) / (a[0] + a[1]), abs=0.02)

# Without noise each rate follows b + (r0 - b) * exp(-a * t) exactly at the grid times
def test_deterministic_path_matches_exact_solution():
    r0, a, b = [0.05, 0.03], [0.8, 1.0], [0.01, 0.015]
    out = simulate_vasicek_two_factor(r0, a, b, [0.0, 0.0], 0.6, 5, 0.5)
    t = out.index.values
    real = b[0] + (r0[0] - b[0]) * np.exp(-a[0] * t)
    inflation = b[1] + (r0[1] - b[1]) * np.exp(-a[1] * t)
    assert np.allclose(out["Real Interest Rate"].values, real)
    assert np.allclose(out["Nominal Interest Rate"].values, real + inflation)

# dt = 0 used to raise a bare ZeroDivisionError
@pytest.mark.parametrize("dt", [0, -0.1, np.nan])
def test_non_positive_dt_raises(dt):
    with pytest.raises(ValueError, match="dt must be positive"):
        simulate_vasicek_two_factor(T=1, dt=dt)
    with pytest.raises(ValueError, match="dt must be positive"):
        BrownianMotion().generate_wiener_process(1, dt)
    with pytest.raises(ValueError, match="dt must be positive"):
        ZeroCouponBond(1).price([0.01, 0.02], [1.0, 1.0], [0.01, 0.02], [0.0, 0.0], 0.5, 1, dt, 1)

# A negative speed of reversion or volatility used to be accepted without an error
@pytest.mark.parametrize("argument", ["a", "sigma"])
@pytest.mark.parametrize("value", [[-1.0, 1.0], [1.0, np.nan]])
def test_negative_a_or_sigma_raises(argument, value):
    with pytest.raises(ValueError, match=f"{argument} must be non-negative"):
        simulate_vasicek_two_factor(**{argument: value}, T=1, dt=0.1)

# A zero speed of reversion is a valid limit (a Brownian motion with no pull towards b)
def test_zero_a_is_valid():
    out = simulate_vasicek_two_factor(a=[0.0, 0.0], T=1, dt=0.1)
    assert np.isfinite(out.values).all()
