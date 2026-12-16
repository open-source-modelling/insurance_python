"""Random numbers for the simulation functions.

Every function that draws random numbers takes an ``rng`` argument:

* an integer seed or a ``numpy.random.SeedSequence``: a new ``numpy.random.Generator`` is created from it, so the
  result is reproducible and NumPy's global random state is not touched;
* a ``numpy.random.Generator``: it is used as it is, so several calls can share one stream of random numbers;
* ``None`` (the default): NumPy's global random state is used, as before the package existed, so
  ``np.random.seed`` still makes results reproducible.
"""

from typing import Any, TypeAlias

import numpy as np


class _GlobalRandomState:
    """NumPy's global random state (the one np.random.seed sets) with the Generator methods the package uses."""

    # Any: the arguments and results are those of NumPy's functions, whose types depend on how they are called
    def normal(self, loc: Any = 0.0, scale: Any = 1.0, size: Any = None) -> Any:
        return np.random.normal(loc, scale, size)

    def uniform(self, low: Any = 0.0, high: Any = 1.0, size: Any = None) -> Any:
        return np.random.uniform(low, high, size)

    def integers(self, low: Any, high: Any = None, size: Any = None) -> Any:
        return np.random.randint(low, high, size)


_GLOBAL_RANDOM_STATE = _GlobalRandomState()

# What the rng argument of the simulation functions accepts. _GlobalRandomState is what as_generator returns for None,
# so that a function can pass its random numbers on to another one
RNGLike: TypeAlias = int | np.integer | np.random.SeedSequence | np.random.Generator | _GlobalRandomState | None


def as_generator(rng: RNGLike = None) -> np.random.Generator | _GlobalRandomState:
    """Turn the ``rng`` argument of a simulation function into an object that draws random numbers."""
    if rng is None:
        return _GLOBAL_RANDOM_STATE
    if isinstance(rng, (np.random.Generator, _GlobalRandomState)):
        return rng
    if isinstance(rng, (int, np.integer, np.random.SeedSequence)) and not isinstance(rng, bool):
        return np.random.default_rng(rng)
    raise TypeError(
        "rng must be None, an integer seed, a numpy.random.SeedSequence or a numpy.random.Generator, "
        f"not {type(rng).__name__}"
    )
