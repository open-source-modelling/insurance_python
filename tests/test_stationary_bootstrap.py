import numpy as np
import pytest
from insurance_python import stationary_bootstrap


# Normal behaviour
def test_normal():
    data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert isinstance(ans, np.ndarray), "Output is not a numpy ndarray."

# Is output same length as sampleLength
def test_correct_length():
    data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert len(ans) == sample_length, "Sample length does not match the specified sample length."

# Is output same length as sampleLength
def test_correct_shape():
    data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert ans.shape == (sample_length,), "Output is not the specified shape."

# Test if the output values are within the input data range
def test_bootstrap_validity_of_values():
    data = np.array([10, 20, 30, 40])
    m = 1.5
    sample_length = 15
    result = stationary_bootstrap(data, m, sample_length)
    assert np.all(np.isin(result, data)), "Output contains values not in the original data."

# One element sampled always
def test_one_element_always_sampled():
    data = np.array([0.4])
    sampleLength = 4
    m = 4
    ans = stationary_bootstrap(data, m, sampleLength)
    assert np.array_equal(ans, np.array([0.4, 0.4, 0.4, 0.4])), "Single element should be repeated in the output."

# Sample of length 1
def test_sample_of_length_one():
    data = np.array([0.5])
    m = 4
    sampleLength = 1
    ans = stationary_bootstrap(data, m, sampleLength)
    assert(ans == np.array([0.5]))

# Test if an error is raised for non-positive block length (m)
def test_invalid_block_length():
    data = np.array([1, 2, 3])
    m = 0  # Invalid block length
    sample_length = 10
    with pytest.raises(ValueError, match="Block length 'm' must be positive"):
        stationary_bootstrap(data, m, sample_length)

# m = NaN used to be accepted and silently started a new block at every step (the ordinary bootstrap)
def test_nan_block_length_raises():
    with pytest.raises(ValueError, match="Block length 'm' must be positive"):
        stationary_bootstrap(np.array([1.0, 2.0, 3.0]), np.nan, 5)

# Test if an error is raised when data array is empty
def test_empty_data_array():
    data = np.array([])
    m = 2.0
    sample_length = 5
    with pytest.raises(ValueError, match="data must not be empty"):
        stationary_bootstrap(data, m, sample_length)

# Test if an error is raised for invalid sample length
def test_invalid_sample_length():
    data = np.array([1, 2, 3])
    m = 1.0
    sample_length = -5  # Invalid sample length
    with pytest.raises(ValueError, match="Sample length must be positive"):
        stationary_bootstrap(data, m, sample_length)

# Average length longer than sample 
def test_average_length_longer_than_sample():
    data = np.array([0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2]) # Original time-series
    m = 20 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert len(ans)== sample_length

# Data in columns
# A column vector used to be rejected; it is now treated as the 1-dimensional series it holds
def test_data_passed_in_column():
    data = np.array([[0.4],[0.2],[0.1],[0.4],[0.3],[0.1],[0.3],[0.4],[0.2],[0.5],[0.1],[0.2]]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    np.testing.assert_array_equal(stationary_bootstrap(data, m, sample_length, rng=0), stationary_bootstrap(data.ravel(), m, sample_length, rng=0))

# Negative data
def test_negative_input_data():
    data = np.array([-0.4,0.2,-0.1,0.4,-0.3,0.1,-0.3,0.4,-0.2,-0.5,0.1,-0.2]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert(len(ans)== sample_length)

# Data not in numpy array: a list used to be rejected, and is now accepted
def test_data_not_numpy():
    data = [0.4,0.2,0.1,0.4,0.3,0.1,0.3,0.4,0.2,0.5,0.1,0.2] # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    np.testing.assert_array_equal(stationary_bootstrap(data, m, sample_length, rng=0), stationary_bootstrap(np.array(data), m, sample_length, rng=0))

# Data contains strings
def test_string_number_input_data():
    data = np.array(["-0.4","0.2","-0.1","0.4","-0.3","0.1","0.3","0.4","0.2","0.5","0.1","0.2"]) # Original time-series
    m = 4 # Average length of the block
    sample_length = 12 # Length of output sample
    ans = stationary_bootstrap(data, m, sample_length)
    assert(len(ans)== sample_length)

## Test calibration

# A float sample length used to fail with an unrelated NumPy TypeError
@pytest.mark.parametrize("sample_length", [5.0, 2.5, True, "5", None])
def test_sample_length_must_be_an_integer(sample_length):
    with pytest.raises(ValueError, match="Sample length must be positive and an integer"):
        stationary_bootstrap(np.array([1., 2., 3.]), 2.0, sample_length)

# NumPy integers, such as the length of another array, are valid sample lengths
def test_numpy_integer_sample_length():
    rng = np.random.default_rng(0)
    sample = stationary_bootstrap(np.array([1., 2., 3.]), 2.0, np.int64(5), rng=rng)
    assert sample.shape == (5,)

# Lists, pandas Series and single-column DataFrames used to be rejected with "data needs to be as a numpy array".
# They now give the same sample as the numpy array of their values; the index of a Series is not used
def test_pandas_input_is_accepted():
    import pandas as pd
    values = np.array([0.4, 0.2, 0.1, 0.4, 0.3, 0.1, 0.3, 0.4, 0.2, 0.5, 0.1, 0.2])
    expected = stationary_bootstrap(values, 4, 12, rng=0)
    series = pd.Series(values, index=pd.date_range("2020-01-31", periods=12, freq="ME"))
    np.testing.assert_array_equal(stationary_bootstrap(series, 4, 12, rng=0), expected)
    np.testing.assert_array_equal(stationary_bootstrap(series.to_frame("rate"), 4, 12, rng=0), expected)
    np.testing.assert_array_equal(stationary_bootstrap(tuple(values), 4, 12, rng=0), expected)

# A matrix, NaN or text that is not a number raise an error that names data
def test_invalid_data_raises():
    with pytest.raises(ValueError, match="data must be one-dimensional"):
        stationary_bootstrap(np.ones((3, 4)), 2, 5)
    with pytest.raises(ValueError, match="data must not contain NaN"):
        stationary_bootstrap([0.1, np.nan, 0.3], 2, 5)
    with pytest.raises(TypeError, match="data must hold numbers"):
        stationary_bootstrap(["a", "b", "c"], 2, 5)

# The input is not changed
def test_data_is_not_modified():
    data = [0.4, 0.2, 0.1]
    stationary_bootstrap(data, 2, 5, rng=0)
    assert data == [0.4, 0.2, 0.1]
