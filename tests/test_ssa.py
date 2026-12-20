import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import warnings
import importlib
from insurance_python import SSA


@pytest.fixture
def series():
    rng = np.random.default_rng(0)
    t = np.arange(120)
    return 5 + 0.05*t + np.sin(2*np.pi*t/12) + 0.2*rng.standard_normal(120)

@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")

# A 1-dimensional array is accepted and treated the same as a row vector
def test_one_dimensional_input(series):
    a = SSA(series, 24)
    b = SSA(series[np.newaxis, :], 24)
    assert np.allclose(a.reconstruction(3), b.reconstruction(3))

# Invalid inputs raise a ValueError with a readable message
def test_invalid_r0_raises_value_error(series):
    s = SSA(series, 24)
    with pytest.raises(ValueError, match="r0 must be at most L = 24"):
        s.reconstruction(99)
    with pytest.raises(ValueError, match="must be less than or equal to the embedding dimension"):
        s._check_n_values(99)

# None, an empty array and a non-integer array are invalid r0 values
@pytest.mark.parametrize("r0", [None, np.array([]), np.array([1.5])])
def test_invalid_r0_values_raise(series, r0):
    with pytest.raises(ValueError, match="r0 must be"):
        SSA(series, 24).reconstruction(r0)

# A scalar r0 is the number of eigen-triples, an array r0 contains 0-based indices (also when it has one element)
def test_r0_scalar_is_count_array_is_indices(series):
    s = SSA(series, 24)
    assert np.allclose(s.reconstruction(np.array([0])), s.reconstruction(1))
    assert np.allclose(s.reconstruction([0, 1, 2]), s.reconstruction(3))
    assert not np.allclose(s.reconstruction(np.array([3])), s.reconstruction(3))
    with pytest.raises(ValueError):
        s.reconstruction(0)

# The w-correlation uses the weights w_i = min(i, L, K, N - i + 1)
def test_wcorrelation_matches_definition(series):
    s = SSA(series, 24)
    G = np.zeros(s.L + 1, dtype=int)
    G[0], G[1:3], G[3] = 1, 2, 3
    C = s.wcorrelation(G)

    Y = s.grouping(G)
    N, Lw = s.N, s.L + 1
    K = N - Lw + 1
    w = np.array([min(i, Lw, K, N - i + 1) for i in range(1, N + 1)])
    def wcor(a, b):
        a = a - np.sum(w*a)/np.sum(w)
        b = b - np.sum(w*b)/np.sum(w)
        return np.sum(w*a*b) / np.sqrt(np.sum(w*a*a) * np.sum(w*b*b))
    expected = np.array([[wcor(Y[i], Y[j]) for j in range(3)] for i in range(3)])
    assert np.allclose(C, expected)

# For a noiseless sinusoid around a non-zero mean both in-sample and out-of-sample errors are ~0.
# Adding the mean twice in crossval_lags used to make the in-sample error equal to the mean.
def test_crossval_L0_does_not_add_mean_twice():
    t = np.arange(120)
    x = 10 + np.sin(2*np.pi*t/12)
    s = SSA(x, 24)
    best_L0, best_rmse = s.crossval_lags(2, 0.9, 5)
    assert best_rmse == pytest.approx(0, abs=1e-6)

# The plotted forecast mean is the mean of the bootstrap samples
def test_fan_chart_mean(series):
    s = SSA(series, 24, rng=1)
    xSamp = s.forecast(3, 12, n_samples=50, plot=True).samples
    line = [ln for ln in plt.gca().get_lines() if ln.get_label() == "Forecast Mean"][0]
    assert np.allclose(line.get_ydata(), xSamp.mean(axis=0))

# The relative contribution to the variance uses the squared singular values
def test_singular_value_contribution_uses_squares(series):
    s = SSA(series, 24)
    s.plot_singular_values(10, "cm")
    heights = np.array([p.get_height() for p in plt.gca().patches])
    d = s.singular_values
    assert np.allclose(heights, (np.cumsum(d**2) / np.sum(d**2))[:10])

# Backtest works for any ordering of the in-sample proportions and returns the forecast of the longest out-of-sample period
@pytest.mark.parametrize("q", [[0.8, 0.9], [0.9, 0.8]])
def test_backtest(series, q):
    s = SSA(series, 24)
    testRMSE, xF = s.backtest(3, np.array(q))
    assert testRMSE.shape == (2,)
    assert xF.shape == (24,)
    inX = series[:96]
    xF_96 = SSA(inX, 24).forecast(3, 24, n_samples=None).forecast
    assert np.allclose(xF, xF_96)

# Plot labels describe what is plotted: the in-sample L actually used, and which eigen-triples were used
def test_crossval_plot_titles(series):
    s = SSA(series, 60) # the 90% in-sample part has 108 observations, so its L is reduced to 54
    s.crossval_r0(0.9, 5, plot=True)
    assert plt.gca().get_title() == "Cross-validation of r with L = 54"
    assert plt.gca().get_xlabel() == "r (number of eigen-triples)"
    s.crossval_lags(3, 0.9, 5, plot=True)
    assert plt.gca().get_title() == "Cross-validation of L with r0 = 3"
    s.crossval_lags(np.array([0, 2]), 0.9, 5, plot=True)
    assert plt.gca().get_title() == "Cross-validation of L with eigen-triples [0, 2]"

# grouping() used to add the mean to every component, so the components did not add up to the series
def test_grouped_components_add_up_to_the_series(series):
    s = SSA(series, 24)
    G = np.array([1, 1, 2, 2] + [3] * (s.L + 1 - 4))
    components = s.grouping(G)
    assert np.allclose(components.sum(axis=0) + s.mean, series)

# When lags = N / 2 there are only L eigen-triples; index L used to raise an IndexError
def test_eigen_triple_index_out_of_range_raises_value_error():
    t = np.arange(120)
    s = SSA(np.sin(t / 5.0) + t / 50, 60)
    assert s.U.shape[1] == 60
    with pytest.raises(ValueError, match="numbered 0 to 59"):
        s.reconstruction(np.array([60]))
    G = np.zeros(s.L + 1, dtype=int)
    G[0], G[60] = 1, 1
    with pytest.raises(ValueError, match="beyond the 60 that exist"):
        s.grouping(G)

# lags = 0 used to be accepted (a window of one observation) and a negative lags silently made positive
@pytest.mark.parametrize("lags", [0, -10])
def test_non_positive_L0_raises(series, lags):
    with pytest.raises(ValueError, match="at least 1"):
        SSA(series, lags)

# A float, text, boolean or array is not an integer lag count
@pytest.mark.parametrize("lags", [24.0, "24", True, np.array([24])])
def test_non_integer_L0_raises(series, lags):
    with pytest.raises(TypeError, match="lags is not an integer"):
        SSA(series, lags)

# NumPy integers used to raise "lags is not an integer", also the best_L0 returned by crossval_lags
def test_numpy_integer_L0(series):
    s = SSA(series, np.int64(24))
    assert s.L == 24
    best_L0, _ = s.crossval_lags(2, 0.9, 5)
    assert SSA(series, best_L0).L == best_L0

# The recurrent forecast divides by 1 - nu2, where nu2 is the sum of the squared last components of the selected
# eigenvectors. With all L + 1 eigen-triples nu2 = 1 (up to rounding), and the forecast used to be made of rounding errors
# without any warning. Like a scalar r0 and the MATLAB original, an array r0 may only use indices 0 to L - 1
def test_forecast_with_all_eigen_triples_raises(series):
    s = SSA(series, 24)
    assert s.U.shape[1] == 25 # L < N / 2, so there are L + 1 eigen-triples
    with pytest.raises(ValueError, match="numbered 0 to 23"):
        s.forecast(np.arange(25), 5, n_samples=None)
    with pytest.raises(ValueError, match="numbered 0 to 23"):
        s.reconstruction(np.arange(25))

# The last eigen-triple (index L) is not allowed on its own either, also when bootstrap intervals are requested
def test_eigen_triple_index_L_raises(series):
    s = SSA(series, 24)
    with pytest.raises(ValueError, match="numbered 0 to 23"):
        s.reconstruction(np.array([24]))
    with pytest.raises(ValueError, match="numbered 0 to 23"):
        s.forecast(np.array([0, 24]), 5, n_samples=10)

# Indices up to L - 1, and a scalar r0 up to L, are still accepted and give a finite forecast
def test_eigen_triple_index_L_minus_1_is_accepted(series):
    s = SSA(series, 24)
    for r0 in [np.array([0, 1, 23]), np.arange(24), 24]:
        result = s.forecast(r0, 5, n_samples=None)
        assert np.all(np.isfinite(result.fitted)) and np.all(np.isfinite(result.forecast))
    assert np.allclose(s.reconstruction(np.arange(24)), s.reconstruction(24))

# _forecast_recursive refuses a basis that (almost) contains the last unit vector e_(L+1): nu2 is then (almost) 1 and the
# forecast coefficients R = sum(pi_i * P_i) / (1 - nu2) are meaningless
@pytest.mark.parametrize("one_minus_nu2", [0.0, 1e-10])
def test_forecast_recursive_rejects_vertical_basis(series, one_minus_nu2):
    s = SSA(series, 24)
    P = np.zeros((s.L + 1, 2))
    P[0, 0] = 1.0
    P[1, 1], P[-1, 1] = np.sqrt(one_minus_nu2), np.sqrt(1 - one_minus_nu2) # orthonormal columns, nu2 = 1 - one_minus_nu2
    with pytest.raises(ValueError, match="unstable"):
        s._forecast_recursive(s._x, P, 3)

# The error message for a scalar r0 above L names the limit, the left singular vectors and the vector e_(L+1)
def test_scalar_r0_above_L_message(series):
    s = SSA(series, 24)
    with pytest.raises(ValueError) as error:
        s.forecast(25, 5, n_samples=None)
    message = str(error.value)
    assert "r0 must be at most L = 24" in message
    assert "e_25" in message
    assert "left singular vectors" in message and "right singular vectors" not in message
    assert message.endswith("Got 25")

# With M = 0 the bootstrap output used to keep every column (xSamp[:, -0:] is the whole array), so the "forecast intervals"
# covered the history. Now there is no forecast: fitted is the reconstruction and the forecast, bounds and samples are empty
def test_forecast_with_zero_steps(series):
    s = SSA(series, 24, rng=0)
    fitted, forecast, lower, upper, samples = s.forecast(3, 0, n_samples=5)
    assert np.allclose(fitted, s.reconstruction(3)) and forecast.shape == (0,)
    assert lower.shape == (0,) and upper.shape == (0,) and samples.shape == (5, 0)
    fitted, forecast, lower, upper, samples = s.forecast(3, 0, n_samples=None)
    assert np.allclose(fitted, s.reconstruction(3)) and lower is None and upper is None and samples is None

# The bootstrap output has M columns, also for M = 1
@pytest.mark.parametrize("M", [1, 7])
def test_forecast_bootstrap_has_M_columns(series, M):
    s = SSA(series, 24, rng=0)
    fitted, forecast, lower, upper, samples = s.forecast(3, M, n_samples=5)
    assert fitted.shape == (series.size,) and forecast.shape == lower.shape == upper.shape == (M,) and samples.shape == (5, M)

# A negative or non-integer M used to fail with unrelated NumPy errors
@pytest.mark.parametrize("M", [-1, 2.5, 3.0, None, True])
def test_forecast_invalid_M_raises(series, M):
    with pytest.raises(ValueError, match="M must be a non-negative integer"):
        SSA(series, 24).forecast(3, M, n_samples=None)

# The warning names N/2 (it used to say L/2) and the values involved
def test_L0_above_half_warning_message(series):
    with pytest.warns(UserWarning, match=r"lags = 70 is larger than half the number of observations, N/2 = 60. Reducing it to 60"):
        assert SSA(series, 70).L == 60

# lags = None sets L to N/2
def test_L0_none_is_half_the_observations(series):
    assert SSA(series, None).L == 60

# in_sample_share = 1 used to give a NaN error (no out-of-sample data) and in_sample_share = 0 an IndexError (no in-sample data)
@pytest.mark.parametrize("q", [0, 1, 0.0, 1.0, -0.1, 1.5, np.nan, True, "0.5", None])
def test_invalid_qInSample_raises(series, q):
    s = SSA(series, 24)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        s.crossval_r0(q, 5)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        s.crossval_lags(3, q, 5)
    if q is not None and not isinstance(q, str):
        with pytest.raises(ValueError, match="strictly between 0 and 1"):
            s.backtest(3, [0.8, q])

# A proportion strictly between 0 and 1 can still leave too few observations on one side
def test_qInSample_leaving_too_few_observations_raises(series):
    s = SSA(series, 24)
    with pytest.raises(ValueError, match="leaves 1 of 120 observations in-sample"):
        s.crossval_r0(0.01, 5)
    with pytest.raises(ValueError, match="leaves 1 of 120 observations in-sample"):
        s.backtest(3, [0.01])

# Valid proportions, also as NumPy numbers, give finite errors
@pytest.mark.parametrize("q", [0.5, np.float64(0.9), 0.99])
def test_valid_qInSample(series, q):
    s = SSA(series, 24)
    _, rmse_r = s.crossval_r0(q, 5)
    _, rmse_L = s.crossval_lags(3, q, 5)
    testRMSE, _ = s.backtest(3, [q])
    assert np.isfinite(rmse_r).all() and np.isfinite(rmse_L).all() and np.isfinite(testRMSE).all()

# A zero or negative number of values used to pass the check and fail later with an unrelated NumPy error
@pytest.mark.parametrize("n_values", [0, -5])
def test_plot_singular_values_needs_at_least_one_value(series, n_values):
    with pytest.raises(ValueError, match="n_values must be at least 1"):
        SSA(series, 24).plot_singular_values(n_values)

@pytest.mark.parametrize("n_values", [2.5, 5.0, "5", True, np.array([5])])
def test_plot_singular_values_needs_an_integer(series, n_values):
    with pytest.raises(TypeError, match="n_values must be an integer"):
        SSA(series, 24).plot_singular_values(n_values)

# Omitting n_values uses the smaller of the embedding dimension and 30
def test_plot_singular_values_uses_default_number(series):
    fig = SSA(series, 24).plot_singular_values(kind="scree")
    assert fig.axes[0].get_title() == "First 24 Singular Values"

# A 2-D grouping array used to pass the checks and fail later with an IndexError
def test_grouping_array_must_be_one_dimensional(series):
    s = SSA(series, 24)
    G = np.zeros((1, s.L + 1), dtype=int)
    G[0, :4] = [1, 1, 2, 2]
    with pytest.raises(ValueError, match="one-dimensional"):
        s.grouping(G)
    with pytest.raises(ValueError, match="one-dimensional"):
        s.wcorrelation(G)
    # A list used to be rejected with a TypeError; it is now accepted like an array
    np.testing.assert_array_equal(s.grouping(list(G[0])), s.grouping(G[0]))

# _check_positive used to test each row with np.all, so it missed a negative entry next to positive ones
def test_must_be_positive_checks_every_element(series):
    s = SSA(series, 24)
    with pytest.raises(ValueError, match="all positive"):
        s._check_positive(np.array([[1, -2, 3]]))
    assert s._check_positive(np.array([[1, 2, 3]]))

# The helper accepts a non-negative integer and rejects unsupported types
def test_check_positive_accepts_integer_and_rejects_unsupported_type(series):
    s = SSA(series, 24)
    assert s._check_positive(0)
    with pytest.raises(TypeError, match="Input must be an integer"):
        s._check_positive("0")

# Each grouping validation error names the invalid input
def test_grouping_validation_errors(series):
    s = SSA(series, 24)

    with pytest.raises(ValueError, match="G0 must be a non-empty"):
        s.grouping(None)

    class BadArray:
        def __array__(self, dtype=None, copy=None):
            raise ValueError("cannot convert")

    with pytest.raises(TypeError, match="G0 must be an array"):
        s.grouping(BadArray())

    G = np.zeros(s.L + 1, dtype=int)
    G[0] = -1
    with pytest.raises(ValueError, match="all positive"):
        s.grouping(G)

    G = np.zeros(s.L + 1, dtype=int)
    G[:4] = [1, 1, 3, 3]
    with pytest.raises(ValueError, match="must not have any gaps"):
        s.grouping(G)

    with pytest.raises(ValueError, match="length\\(G0\\)"):
        s.grouping(np.zeros(s.L, dtype=int))

# Plotting libraries are imported lazily and a missing optional dependency has an actionable error
def test_missing_plotting_dependency_has_install_message(monkeypatch):
    def missing_module(name):
        raise ImportError("missing")

    monkeypatch.setattr(importlib, "import_module", missing_module)
    with pytest.raises(ImportError, match=r"pip install insurance-python\[plot\]"):
        SSA(np.arange(30), 4).plot_singular_values(2)

# crossval_r0 and backtest used to warn that lags was reduced, although the user's lags suits the whole series.
# They now reduce L for the shorter in-sample part themselves, which gives the same results without the warning
def test_crossval_r0_and_backtest_do_not_warn(series):
    s = SSA(series, 60)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s.crossval_r0(0.9, 5)
        _, xF = s.backtest(3, np.array([0.9, 0.8]))
    # The 80% in-sample part has 96 observations, so its L is reduced to 48
    xF_96 = SSA(series[:96], 48).forecast(3, 24, n_samples=None).forecast
    assert np.allclose(xF, xF_96)

# The methods used to draw a plot by default and call plt.show(), which blocks a script until the window is closed.
# Now they compute without plotting by default, and plotting never calls plt.show()
@pytest.fixture
def no_show(monkeypatch):
    def fail():
        raise AssertionError("plt.show() was called")
    monkeypatch.setattr(plt, "show", fail)

def test_no_plot_by_default(series, no_show):
    plt.close("all")
    s = SSA(series, 24, rng=0)
    G = np.zeros(25, dtype=int)
    G[:2], G[2:4] = 1, 2
    s.grouping(G)
    s.wcorrelation(G)
    s.forecast(3, 5, n_samples=10)
    s.crossval_r0(0.9, 5)
    s.crossval_lags(3, 0.9, 5)
    assert plt.get_fignums() == []

def test_plotting_does_not_call_show(series, no_show):
    s = SSA(series, 24, rng=0)
    G = np.zeros(25, dtype=int)
    G[:2], G[2:4] = 1, 2
    s.grouping(G, plot=True)
    s.wcorrelation(G, plot=True)
    s.forecast(3, 5, n_samples=10, plot=True)
    s.crossval_r0(0.9, 5, plot=True)
    s.crossval_lags(3, 0.9, 5, plot=True)
    s.plot_eigenvectors(G)
    s.plot_singular_values(10)
    plt.close("all")

def test_plot_methods_return_the_figure(series):
    s = SSA(series, 24)
    G = np.zeros(25, dtype=int)
    G[:2] = 1
    for draw in (lambda: s.plot_singular_values(10, "scree"), lambda: s.plot_eigenvectors(G)):
        fig = draw()
        assert isinstance(fig, matplotlib.figure.Figure)
        assert plt.gcf() is fig
    plt.close("all")

def test_plot_is_keyword_only(series):
    s = SSA(series, 24)
    with pytest.raises(TypeError):
        s.crossval_r0(0.9, 5, True)

def test_unknown_plot_kind_raises(series):
    with pytest.raises(ValueError, match="Available kinds"):
        SSA(series, 24).plot_singular_values(10, "pie")


# reconstruction used to return a (1, N) row vector. It now returns a 1-dimensional array with one value per observation
def test_reconstruction_is_one_dimensional(series):
    s = SSA(series, 24)
    assert s.reconstruction(3).shape == (series.size,)
    assert s.reconstruction([0, 2]).shape == (series.size,)

# forecast used to return a tuple (xM, xCi, xSamp): a (1, N + M) row vector and a (2, M) interval with the upper
# bound first. It now returns a named tuple with 1-dimensional fitted values, forecasts and bounds
def test_forecast_returns_named_result(series):
    from insurance_python import SSAForecast
    s = SSA(series, 24, rng=0)
    result = s.forecast(3, 12, n_samples=50)
    assert isinstance(result, SSAForecast)
    assert result._fields == ("fitted", "forecast", "lower", "upper", "samples")
    assert result.fitted.shape == (series.size,) and result.forecast.shape == (12,)
    assert result.lower.shape == result.upper.shape == (12,) and result.samples.shape == (50, 12)
    assert np.all(result.lower <= result.upper)
    assert np.allclose(result.lower, np.percentile(result.samples, 2.5, axis=0))
    assert np.allclose(result.upper, np.percentile(result.samples, 97.5, axis=0))
    assert np.allclose(result.fitted, s.reconstruction(3))

# The point forecast does not depend on the bootstrap
def test_forecast_without_bootstrap_matches_with_bootstrap(series):
    with_bootstrap = SSA(series, 24, rng=0).forecast(3, 12, n_samples=20)
    without = SSA(series, 24, rng=0).forecast(3, 12, n_samples=None)
    assert np.allclose(with_bootstrap.forecast, without.forecast)
    assert np.allclose(with_bootstrap.fitted, without.fitted)
    assert without.lower is None and without.upper is None and without.samples is None

# The cross-validations used to return a NumPy integer and a 1-element array. They now return an int and a float
def test_crossval_returns_plain_numbers(series):
    s = SSA(series, 24)
    best_r0, rmse_r = s.crossval_r0(0.9, 5)
    best_L0, rmse_L = s.crossval_lags(3, 0.9, 5)
    assert type(best_r0) is int and type(rmse_r) is float
    assert type(best_L0) is int and type(rmse_L) is float

# backtest used to return two-column arrays whose second column was always zero. It now returns 1-dimensional arrays
def test_backtest_returns_one_dimensional_arrays(series):
    s = SSA(series, 24)
    testRMSE, xF = s.backtest(3, [0.9, 0.8, 0.7])
    assert testRMSE.shape == (3,) and np.all(testRMSE > 0)
    assert xF.shape == (series.size - int(np.floor(0.7 * series.size)),)

# The attributes used to be the centred series x as a (1, N) row vector, its mean mX and the singular values S as a
# diagonal matrix. They are now the input as a 1-dimensional array, its mean and the singular values as a 1-dimensional
# array
def test_public_attributes(series):
    s = SSA(series, 24)
    np.testing.assert_array_equal(s.data, series)
    assert s.data is not series
    assert s.mean == pytest.approx(series.mean())
    assert s.singular_values.ndim == 1 and s.singular_values.size == s.U.shape[1]
    assert np.all(np.diff(s.singular_values) <= 0)
    np.testing.assert_allclose(s.U @ np.diag(s.singular_values) @ s.V.T, s.H, atol=1e-10)
    for old in ["x", "mX", "S", "generator"]:
        assert not hasattr(s, old), old

# A column vector is stored as a 1-dimensional array too
def test_data_of_a_column_vector(series):
    s = SSA(series[:, np.newaxis], 24)
    assert s.data.shape == (series.size,)

# The old camelCase and internal names are gone; the renamed methods work
def test_renamed_methods(series):
    s = SSA(series, 24)
    for old in ["plotSingularValues", "scatterplotsEigenvectors", "crossval_L0", "embedding", "hankelization",
                "forecastRecursive", "checkMaxSingularValues", "validateR0", "validateL0", "validateG0",
                "validateQInSample", "validateNumVal", "mustBePositive", "mustBeNumericArray", "noGaps"]:
        assert not hasattr(s, old), old
    best_lags, rmse = s.crossval_lags(3, 0.9, 5)
    assert SSA(series, best_lags).L == best_lags and rmse > 0

# SSA used to reject anything but a numpy array, for example a pandas Series with "Expected input to be a
# numpy.ndarray". Lists, Series and single-column DataFrames now give the same decomposition as the numpy array
def test_list_and_pandas_input_are_accepted(series):
    import pandas as pd
    expected = SSA(series, 24, rng=0)
    expected_samples = expected.forecast(3, 5, n_samples=10).samples
    as_series = pd.Series(series, index=pd.date_range("2000-01-31", periods=series.size, freq="ME"))
    for x in [list(series), as_series, as_series.to_frame("rate")]:
        s = SSA(x, 24, rng=0)
        np.testing.assert_array_equal(s.data, expected.data)
        np.testing.assert_allclose(s.reconstruction(3), expected.reconstruction(3))
        np.testing.assert_allclose(s.forecast(3, 5, n_samples=10).samples, expected_samples)

# The groupings of grouping, wcorrelation and plot_eigenvectors can be lists or Series too
def test_grouping_accepts_a_series(series):
    import pandas as pd
    s = SSA(series, 24)
    G = np.zeros(25, dtype=int)
    G[:4] = [1, 1, 2, 2]
    np.testing.assert_array_equal(s.wcorrelation(pd.Series(G)), s.wcorrelation(G))
    with pytest.raises(TypeError, match="G0 must hold group numbers"):
        s.grouping(["a"] * 25)

# A matrix, NaN or text that is not a number raise an error that names x
def test_invalid_series_raises(series):
    with pytest.raises(ValueError, match="x must be one-dimensional"):
        SSA(np.ones((10, 12)), 4)
    with pytest.raises(ValueError, match="x must not contain NaN"):
        SSA(np.append(series, np.nan), 24)
    with pytest.raises(TypeError, match="x must hold numbers"):
        SSA(["a"] * 30, 4)

# Every eigen-triple can be in a group of its own: L + 1 groups give the elementary components and the full
# w-correlation matrix. This used to raise "r0 must be at most L", a limit that only applies to the forecast
def test_one_group_per_eigen_triple(series):
    s = SSA(series, 24)
    G = np.arange(1, s.L + 2)
    components = s.grouping(G)
    assert components.shape == (s.L + 1, series.size)
    np.testing.assert_allclose(components.sum(axis=0) + s.mean, series)
    C = s.wcorrelation(G)
    assert C.shape == (s.L + 1, s.L + 1)
    np.testing.assert_allclose(np.diag(C), 1)
    s.plot_eigenvectors(G)
