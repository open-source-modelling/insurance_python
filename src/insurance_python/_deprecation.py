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
    # A short docstring of its own, so that documentation and doctests show the function only once
    wrapper.__doc__ = f"Deprecated name of :func:`{func.__name__}`. Use {func.__name__} instead."
    return wrapper
