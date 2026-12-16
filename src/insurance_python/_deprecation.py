import functools
import warnings
from collections.abc import Callable
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def deprecated_alias(func: Callable[P, R], old_name: str) -> Callable[P, R]:
    """Return a wrapper of ``func`` that warns that ``old_name`` is deprecated before calling it."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        warnings.warn(
            f"{old_name} is deprecated and will be removed in a future release; use {func.__name__} instead",
            DeprecationWarning,
            stacklevel=2,
        )
        return func(*args, **kwargs)

    wrapper.__name__ = old_name
    wrapper.__qualname__ = old_name
    # A short docstring of its own, so that documentation and doctests show the function only once
    wrapper.__doc__ = f"Deprecated name of `{func.__name__}`. Use {func.__name__} instead."
    return wrapper
