import numpy as np
import pytest
from insurance_python import correlated_brownian_motion


# An integer Variance-Covariance matrix must give the same distribution as the equivalent float matrix
@pytest.mark.parametrize("E", [np.array([[4, 1], [1, 3]]), np.array([[4., 1.], [1., 3.]]), np.matrix('4, 1; 1, 3')])
def test_sample_covariance_matches_input(E):
    np.random.seed(0)
    # the tolerances are more than 4 standard errors
    mu = np.array([1, 2])
    Y = correlated_brownian_motion(mu, E, 200000)
    assert Y.shape == (200000, 2)
    assert np.cov(Y.T) == pytest.approx(np.asarray(E, dtype=float), abs=0.06)
    assert Y.mean(axis=0) == pytest.approx(mu, abs=0.02)

# correlated_brownian_motion uses numpy's global random generator, so np.random.seed makes it reproducible
def test_seed_makes_samples_reproducible():
    E = np.array([[1.5, 0.8], [0.8, 2.0]])
    np.random.seed(1)
    a = correlated_brownian_motion([1, 0], E, 10)
    np.random.seed(1)
    b = correlated_brownian_motion([1, 0], E, 10)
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
    np.random.seed(0)
    Y = correlated_brownian_motion(np.zeros(len(E)), E, 200000)
    assert np.all(np.isfinite(Y))
    assert np.cov(Y.T) == pytest.approx(E, abs=0.02)

# Lists are accepted like arrays. A list used to raise AttributeError: 'list' object has no attribute 'shape'
def test_list_input_matches_array_input():
    E = [[1.0, 0.5], [0.5, 2.0]]
    np.random.seed(2)
    a = correlated_brownian_motion([1, 2], E, 20)
    np.random.seed(2)
    b = correlated_brownian_motion(np.array([1, 2]), np.array(E), 20)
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
def test_docstring_example_is_unchanged():
    np.random.seed(1)
    out = correlated_brownian_motion([1, 2], np.array([[1, 0.8], [0.8, 3]]), 5)
    assert np.allclose(out, [[2.62434536, 2.35967826], [0.47182825, -0.07086308], [1.86540763, -0.84336473],
                             [2.74481176, 2.22646118], [1.3190391, 1.87214124]])
