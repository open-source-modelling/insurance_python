import numpy as np
import pytest
import importlib
from insurance_python import alpha_gap, calibrate_alpha

M_Obs = np.array([1, 2, 4, 5, 6, 7])
r_Obs = np.array([0.01, 0.02, 0.03, 0.032, 0.035, 0.04])
Tau = 0.0001
Precision = 1e-10

# Example from the README and the docstring
def test_readme_example_finds_the_root():
    alpha = calibrate_alpha(M_Obs, r_Obs, ufr=0.04, alpha_min=0.05, alpha_max=0.5, tau=Tau, tol=Precision, max_iter=1000)
    assert alpha == pytest.approx(0.11549789285636511, abs=1e-9)
    assert alpha_gap(M_Obs, r_Obs, ufr=0.04, alpha=alpha - 1e-6, tau=Tau) > 0 > alpha_gap(M_Obs, r_Obs, ufr=0.04, alpha=alpha + 1e-6, tau=Tau)

def test_column_vectors_give_same_result():
    alpha = calibrate_alpha(M_Obs[:, np.newaxis], r_Obs[:, np.newaxis], ufr=0.04, alpha_min=0.05, alpha_max=0.5, tau=Tau, tol=Precision, max_iter=1000)
    assert alpha == pytest.approx(0.11549789285636511, abs=1e-9)

# If the curve is already within Tau of the ufr at the lowest alpha, the lowest alpha is optimal.
# The old code converged to xEnd instead.
def test_returns_lower_bound_when_already_within_tolerance():
    assert alpha_gap(M_Obs, r_Obs, ufr=0.042, alpha=0.3, tau=Tau) < 0
    assert calibrate_alpha(M_Obs, r_Obs, ufr=0.042, alpha_min=0.3, alpha_max=0.5, tau=Tau, tol=Precision, max_iter=1000) == 0.3

# Exact tolerance matches at either endpoint return that endpoint without searching
@pytest.mark.parametrize(
    ("gap_values", "expected"),
    [((0.0, 1.0), 0.05), ((1.0, 0.0), 0.5)],
)
def test_exact_tolerance_at_endpoint_returns_endpoint(monkeypatch, gap_values, expected):
    smith_wilson = importlib.import_module("insurance_python.yield_curves.smith_wilson")
    gaps = iter(gap_values)
    monkeypatch.setattr(smith_wilson, "alpha_gap", lambda *args, **kwargs: next(gaps))

    assert calibrate_alpha(
        M_Obs,
        r_Obs,
        ufr=0.04,
        alpha_min=0.05,
        alpha_max=0.5,
        tau=Tau,
        tol=Precision,
        max_iter=1000,
    ) == expected

def test_raises_when_no_alpha_in_interval_meets_the_tolerance():
    with pytest.raises(ValueError, match="larger than tau"):
        calibrate_alpha(M_Obs, r_Obs, ufr=0.042, alpha_min=0.05, alpha_max=0.08, tau=Tau, tol=Precision, max_iter=1000)

# The old code printed a message and returned None
def test_raises_when_not_converged():
    with pytest.raises(RuntimeError, match="failed to converge"):
        calibrate_alpha(M_Obs, r_Obs, ufr=0.042, alpha_min=0.05, alpha_max=0.5, tau=Tau, tol=1e-15, max_iter=3)

# The defaults are EIOPA's lower bound 0.05 and tolerance of 1 basis point, with the search interval used above
def test_defaults_give_the_same_alpha():
    assert calibrate_alpha(M_Obs, r_Obs, ufr=0.04) == pytest.approx(0.11549789285636511, abs=1e-9)
    assert alpha_gap(M_Obs, r_Obs, ufr=0.04, alpha=0.15) == alpha_gap(M_Obs, r_Obs, ufr=0.04, alpha=0.15, tau=1e-4)
