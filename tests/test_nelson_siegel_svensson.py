import numpy as np
import pytest
import importlib
from insurance_python import nss_curve, nss_fit

nss_module = importlib.import_module("insurance_python.yield_curves.nelson_siegel_svensson")

TimeVec = np.array([1, 2, 5, 10, 25])
YieldVec = np.array([0.0039, 0.0061, 0.0166, 0.0258, 0.0332])

# Example from the README and main.py
def test_readme_example_fits_the_data():
    params = nss_fit(0.1, 0.1, 0.1, 0.1, 1, 1, TimeVec, YieldVec)
    assert params[4] > 0 and params[5] > 0
    assert np.allclose(nss_curve(TimeVec, *params), YieldVec, atol=1e-6)

# At T = 0 the curve is the limit beta0 + beta1 instead of nan
def test_zero_maturity():
    params = (0.04, -0.03, -0.05, -0.01, 1.3, 5.6)
    out = nss_curve(np.array([0.0, 1e-9]), *params)
    assert np.all(np.isfinite(out))
    assert out[0] == pytest.approx(params[0] + params[1])
    assert out[0] == pytest.approx(out[1])

# nss_fit used to return an empty list, so the caller failed later with an IndexError
def test_raises_when_optimization_fails(monkeypatch):
    class Failed:
        success = False
        message = "Maximum number of function evaluations has been exceeded."
    monkeypatch.setattr(nss_module, "minimize", lambda *args, **kwargs: Failed())
    with pytest.raises(RuntimeError, match="did not converge"):
        nss_fit(0.1, 0.1, 0.1, 0.1, 1, 1, TimeVec, YieldVec)
