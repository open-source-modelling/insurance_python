import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"

# Example scripts and notebooks in the repository; they are not part of the installed package
SCRIPTS = [
    "smith_wilson/main.py",
    "nelson_siegel_svensson/main.py",
    "vasicek_one_factor/maximum_likelihood_validation.py",
    "vasicek_two_factor/main.py",
]
NOTEBOOKS = [
    "singular_spectrum_analysis/SSA_Example.ipynb",
    "stationary_bootstrap/Stationary Bootstrap Italian Swap Example.ipynb",
]


def example(name):
    path = EXAMPLES_DIR / name
    if not path.exists():  # for example when the tests run from a source distribution
        pytest.skip(f"examples/{name} is not available")
    return path


@pytest.mark.parametrize("script", SCRIPTS)
def test_example_script_runs(script):
    path = example(script)
    env = dict(os.environ, MPLBACKEND="Agg")  # no plot windows
    result = subprocess.run([sys.executable, str(path)], cwd=path.parent, env=env, capture_output=True, timeout=600)
    assert result.returncode == 0, result.stderr.decode(errors="replace")  # show the error of a failing script


@pytest.mark.parametrize("notebook", NOTEBOOKS)
def test_example_notebook_runs(notebook, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    path = example(notebook)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    nb = nbformat.read(path, as_version=4)
    # Runs a copy in memory; the notebook file is not changed
    nbclient.NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
