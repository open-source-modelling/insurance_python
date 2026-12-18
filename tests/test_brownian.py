import numpy as np
import pytest
from insurance_python import BrownianMotion, correlated_brownian_motion


# An integer Variance-Covariance matrix must give the same distribution as the equivalent float matrix
@pytest.mark.parametrize("E", [np.array([[4, 1], [1, 3]]), np.array([[4., 1.], [1., 3.]]), np.matrix('4, 1; 1, 3')])
def test_sample_covariance_matches_input(E):
    rng = np.random.default_rng(0)
    # the tolerances are more than 4 standard errors
    mu = np.array([1, 2])
    Y = correlated_brownian_motion(mu, E, 200000, rng=rng)
    assert Y.shape == (200000, 2)
    assert np.cov(Y.T) == pytest.approx(np.asarray(E, dtype=float), abs=0.06)
    assert Y.mean(axis=0) == pytest.approx(mu, abs=0.02)

# The same seed gives the same samples
def test_seed_makes_samples_reproducible():
    E = np.array([[1.5, 0.8], [0.8, 2.0]])
    rng = np.random.default_rng(1)
    a = correlated_brownian_motion([1, 0], E, 10, rng=rng)
    rng = np.random.default_rng(1)
    b = correlated_brownian_motion([1, 0], E, 10, rng=rng)
    assert np.array_equal(a, b)

# The Cholesky loop reads only the lower triangle. A matrix with only one triangle filled in used to be accepted:
# the upper-triangle version gave uncorrelated samples, the lower-triangle version correlated ones
@pytest.mark.parametrize("E", [[[1, 0.9], [0, 1]], [[1, 0], [0.9, 1]]])
def test_asymmetric_matrix_raises(E):
    with pytest.raises(ValueError, match="must be symmetric"):
        correlated_brownian_motion([0, 0], np.array(E, dtype=float), 10)

# A matrix that is not a Variance-Covariance matrix used to give NaN samples with only a RuntimeWarning
def test_matrix_that_is_not_positive_semi_definite_raises():
    with pytest.raises(ValueError, match="positive semi-definite"):
        correlated_brownian_motion([0, 0], np.array([[1., 2.], [2., 1.]]), 10)

# Singular Variance-Covariance matrices are valid. A zero variance or perfectly correlated Brownian motions used to
# divide by a zero pivot and give NaN samples
@pytest.mark.parametrize("E", [np.array([[0., 0.], [0., 1.]]),
                               np.outer([0.2, 0.3, 0.1], [0.2, 0.3, 0.1]),
                               np.array([[1., 1., 0.3], [1., 1., 0.3], [0.3, 0.3, 2.]]),
                               np.array([[0.09, 0.09], [0.09, 0.09]])])
def test_singular_matrix_gives_the_right_covariance(E):
    rng = np.random.default_rng(0)
    Y = correlated_brownian_motion(np.zeros(len(E)), E, 200000, rng=rng)
    assert np.all(np.isfinite(Y))
    assert np.cov(Y.T) == pytest.approx(E, abs=0.02)

# Lists are accepted like arrays. A list used to raise AttributeError: 'list' object has no attribute 'shape'
def test_list_input_matches_array_input():
    E = [[1.0, 0.5], [0.5, 2.0]]
    rng = np.random.default_rng(2)
    a = correlated_brownian_motion([1, 2], E, 20, rng=rng)
    rng = np.random.default_rng(2)
    b = correlated_brownian_motion(np.array([1, 2]), np.array(E), 20, rng=rng)
    assert np.array_equal(a, b)

@pytest.mark.parametrize("mu", [[0, 0, 0], [0, 0, 0, 0]])
def test_mu_with_wrong_length_raises(mu):
    with pytest.raises(ValueError, match="one element per Brownian motion"):
        correlated_brownian_motion(mu, np.eye(2), 10)

@pytest.mark.parametrize("E", [np.array([1., 2.]), np.ones((2, 3)), np.array([[1., np.nan], [np.nan, 1.]])])
def test_invalid_matrix_shape_or_values_raise(E):
    with pytest.raises(ValueError, match="square|finite"):
        correlated_brownian_motion([0, 0], E, 10)

# The checks do not change the samples for a positive definite matrix: the docstring example still gives these values
# Without rng, NumPy's global random state is used, so np.random.seed reproduces the docstring example
def test_docstring_example_is_unchanged():
    np.random.seed(1)
    out = correlated_brownian_motion([1, 2], np.array([[1, 0.8], [0.8, 3]]), 5)
    assert np.allclose(out, [[2.62434536, 2.35967826], [0.47182825, -0.07086308], [1.86540763, -0.84336473],
                             [2.74481176, 2.22646118], [1.3190391, 1.87214124]])


# ---------------------------------------------------------------------------------------------------------------------
# BrownianMotion: one- and two-dimensional Wiener processes

# Increments of a Brownian motion over a step dt have variance dt
@pytest.mark.parametrize("dt", [0.1, 0.01])
def test_wiener_increment_variance_is_dt(dt):
    rng = np.random.default_rng(0)
    W = BrownianMotion().generate_wiener_process(T=2000*dt, dt=dt, rng=rng)
    assert np.var(np.diff(W["W"])) == pytest.approx(dt, rel=0.1)

# Same for both paths of the two-dimensional process, which should also have correlation rho
def test_correlated_wiener_increments():
    rng = np.random.default_rng(0)
    dt = 0.01
    rho = 0.4
    W = BrownianMotion().generate_wiener_process(T=20000*dt, dt=dt, rho=rho, rng=rng)
    W_1, W_2 = W["W1"], W["W2"]
    dW_1, dW_2 = np.diff(W_1), np.diff(W_2)
    assert np.var(dW_1) == pytest.approx(dt, rel=0.05)
    assert np.var(dW_2) == pytest.approx(dt, rel=0.05)
    assert np.corrcoef(dW_1, dW_2)[0, 1] == pytest.approx(rho, abs=0.03)

# The example in the comments of generate_wiener_process used to call it with x0 as the first argument,
# which is T, and showed paths one point short of the time grid 0, 0.5, ..., 3
def test_generate_wiener_process_documented_example():
    np.random.seed(0)
    W = BrownianMotion(0).generate_wiener_process(3, 0.5, 0.4)
    W_1, W_2 = W["W1"], W["W2"]
    assert np.allclose(W_1, [0., 1.24737338, 1.93944564, 3.26000856, 3.93182252, 3.85883577, 3.96068996])
    assert np.allclose(W_2, [0., 0.75828086, 2.48737454, 2.38225126, 2.55288616, 2.7897897, 3.77300833])

# The paths start at x0, also for x0 different from 0
def test_paths_start_at_x0():
    W = BrownianMotion(x0=0.7).generate_wiener_process(1, 0.1)["W"]
    W2D = BrownianMotion(x0=0.7).generate_wiener_process(1, 0.1, 0.4)
    W_1, W_2 = W2D["W1"], W2D["W2"]
    assert len(W) == 11 and W.iloc[0] == 0.7 and W_1.iloc[0] == 0.7 and W_2.iloc[0] == 0.7

# generate_wiener_process used to return an array without rho and a list of two arrays with rho.
# It now always returns a DataFrame indexed by "Time", like the other simulators
def test_wiener_process_returns_dataframe_indexed_by_time():
    W = BrownianMotion(x0=0.3).generate_wiener_process(2, 0.5, rng=0)
    assert list(W.columns) == ["W"]
    assert W.index.name == "Time"
    assert np.allclose(W.index.values, [0, 0.5, 1, 1.5, 2])
    assert W["W"].iloc[0] == 0.3
    W2 = BrownianMotion(x0=0.3).generate_wiener_process(2, 0.5, 0.4, rng=0)
    assert list(W2.columns) == ["W1", "W2"]
    assert W2.index.name == "Time"
    assert np.allclose(W2.index.values, W.index.values)
    assert (W2.iloc[0] == 0.3).all()

# The values are the same as before the change to a DataFrame
def test_wiener_process_values_are_unchanged():
    W = BrownianMotion(x0=0).generate_wiener_process(2, 0.5, rng=0)
    assert np.allclose(W["W"], [0., 0.08890469, -0.00450755, 0.44833965, 0.52251523])
    W2 = BrownianMotion(x0=0).generate_wiener_process(2, 0.5, 0.4, rng=0)
    assert np.allclose(W2["W1"], [0., 0.08890469, 0.54175189, 0.16297644, 1.08504372])
    assert np.allclose(W2["W2"], [0., -0.05005186, 0.19907007, 0.28190027, 1.26450579])
