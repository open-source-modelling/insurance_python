import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Example scripts in the repository; they are not part of the installed package
EXAMPLES = [
    "smith_wilson/main.py",
    "nelson_siegel_svensson/main.py",
    "vasicek_one_factor/maximum_likelihood_validation.py",
    "vasicek_two_factor/main.py",
]


@pytest.mark.parametrize("script", EXAMPLES)
def test_example_script_runs(script):
    path = ROOT / script
    if not path.exists():  # for example when the tests run from a source distribution
        pytest.skip(f"{script} is not available")
    env = dict(os.environ, MPLBACKEND="Agg")  # no plot windows
    subprocess.run([sys.executable, str(path)], cwd=path.parent, env=env, check=True, capture_output=True, timeout=600)
