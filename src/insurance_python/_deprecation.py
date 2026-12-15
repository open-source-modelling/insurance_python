"""Helpers for keeping old function names working while they are phased out."""

import functools
import warnings


def deprecated_alias(func, old_name):
    """Return a wrapper of ``func`` that warns that ``old_name`` is deprecated before calling it."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        warnings.warn(
            f"{old_name} is deprecated and will be removed in a future release; use {func.__name__} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return func(*args, **kwargs)

    wrapper.__name__ = old_name
    wrapper.__qualname__ = old_name
    return wrapper
