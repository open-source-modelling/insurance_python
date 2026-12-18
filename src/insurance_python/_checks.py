"""Checks of model parameters shared by the simulators, so that they accept and reject the same inputs with the same messages."""

import numpy as np


def check_finite(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise ValueError if it is NaN or infinite."""
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number. Got {value!r}")
    return value


def check_positive(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise ValueError if it is not a finite positive number."""
    value = float(value)
    if not 0 < value < np.inf: # also rejects NaN
        raise ValueError(f"{name} must be positive. Got {value!r}")
    return value


def check_non_negative(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise ValueError if it is not a finite non-negative number."""
    value = float(value)
    if not 0 <= value < np.inf: # also rejects NaN
        raise ValueError(f"{name} must be non-negative. Got {value!r}")
    return value


def check_correlation(name: str, value: float) -> float:
    """Return ``value`` as a float, or raise ValueError if it is not between -1 and 1."""
    if value is None or not -1 <= value <= 1: # also rejects NaN
        raise ValueError(f"{name} must be a number between -1 and 1. Got {value!r}")
    return float(value)


def check_time_grid(T: float, dt: float) -> int:
    """
    Check the end of a simulation and its time step, and return the number of steps.

    ``T`` and ``dt`` must be finite and positive and ``T`` a multiple of ``dt``. Rounding makes for example
    ``T = 0.3, dt = 0.1`` (0.3 / 0.1 = 2.9999999999999996 in floating point) give 3 steps.
    """
    check_positive("T", T)
    check_positive("dt", dt)
    steps = int(round(T / dt))
    if steps < 1 or not np.isclose(steps * dt, T):
        raise ValueError(f"T must be a positive multiple of dt. Got T = {T!r} and dt = {dt!r}")
    return steps


def as_series(name: str, data: object) -> np.ndarray:
    """
    Turn a time series into a 1-dimensional float array, or raise an error that names it.

    Accepts anything NumPy can turn into numbers: a numpy array, a list or tuple, a pandas Series, or a pandas
    DataFrame or 2-dimensional array with one row or one column. The index of a Series is not used. The result is a
    new array, so changing it does not change ``data``.

    Raises
    ------
    TypeError
        If ``data`` holds values that are not numbers, such as text that is not a number or dates.
    ValueError
        If ``data`` is empty, has more than one row and more than one column, or holds NaN or infinite values.
    """
    try:
        values = np.array(data, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must hold numbers: a numpy array, list or pandas Series of numbers. {error}") from None
    if values.ndim == 2 and 1 in values.shape: # a row or column vector, or a DataFrame with one column
        values = values.ravel()
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional: a vector, a list or a pandas Series. Got shape {values.shape}")
    if values.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must not contain NaN or infinite values")
    return values
