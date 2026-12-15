"""Random numbers for the simulation functions.

Every function that draws random numbers takes an ``rng`` argument:

* an integer seed or a ``numpy.random.SeedSequence``: a new ``numpy.random.Generator`` is created from it, so the
  result is reproducible and NumPy's global random state is not touched;
* a ``numpy.random.Generator``: it is used as it is, so several calls can share one stream of random numbers;
* ``None`` (the default): NumPy's global random state is used, as before the package existed, so
  ``np.random.seed`` still makes results reproducible.
"""

import numpy as np


class _GlobalRandomState:
    """NumPy's global random state (the one np.random.seed sets) with the Generator methods the package uses."""

    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.random.normal(loc, scale, size)

    def uniform(self, low=0.0, high=1.0, size=None):
        return np.random.uniform(low, high, size)

    def integers(self, low, high=None, size=None):
        return np.random.randint(low, high, size)


_GLOBAL_RANDOM_STATE = _GlobalRandomState()


def as_generator(rng=None):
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
