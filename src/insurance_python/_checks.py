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
