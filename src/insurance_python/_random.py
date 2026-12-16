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