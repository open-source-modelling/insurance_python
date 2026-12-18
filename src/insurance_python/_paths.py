"""Several simulated paths at once: the ``n_paths`` argument of the simulators and the DataFrame they return."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def check_n_paths(n_paths: int | None) -> int:
    """Return the number of paths to simulate: 1 for None, else ``n_paths`` after checking it is a positive integer."""
    if n_paths is None:
        return 1
    if isinstance(n_paths, bool) or not isinstance(n_paths, (int, np.integer)):
        raise TypeError(f"n_paths must be an integer or None. Got {type(n_paths).__name__}")
    if n_paths < 1:
        raise ValueError(f"n_paths must be at least 1. Got {n_paths}")
    return int(n_paths)


def standard_normals(generator: Any, n_paths: int, shape: tuple[int, ...]) -> np.ndarray:
    """
    Draw standard normal numbers for ``n_paths`` paths, path after path, with the path along the last axis.

    Drawing all numbers of the first path, then all of the second and so on means that ``n_paths`` paths are the
    same as ``n_paths`` calls for one path that share one stream of random numbers, and that one path is the same
    as before ``n_paths`` existed.
    """
    z = generator.normal(size=(n_paths, *shape))
    return np.moveaxis(np.asarray(z, dtype=float), 0, -1)


def paths_frame(time: np.ndarray, columns: Mapping[str, np.ndarray], n_paths: int | None) -> pd.DataFrame:
    """
    Put simulated paths in a DataFrame indexed by ``"Time"``.

    Each value of ``columns`` has one row per time and one column per path. With ``n_paths=None`` there is one path
    and one column per quantity. Otherwise the columns are a MultiIndex of the quantity and the path number, so that
    ``frame["Interest Rate"]`` has one column per path.
    """
    index = pd.Index(time, name="Time")
    if n_paths is None:
        return pd.DataFrame({name: values[:, 0] for name, values in columns.items()}, index=index)
    blocks = {name: pd.DataFrame(values, index=index, columns=pd.RangeIndex(values.shape[1], name="Path"))
              for name, values in columns.items()}
    return pd.concat(blocks, axis=1)
