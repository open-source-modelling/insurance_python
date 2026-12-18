import importlib
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import insurance_python


def test_version():
    assert isinstance(insurance_python.__version__, str)


def test_everything_in_all_is_importable():
    for name in insurance_python.__all__:
        assert hasattr(insurance_python, name), name


# Names used before the package existed were removed before the first release. Each pair is (module, old name)
OLD_NAMES = [
    ("yield_curves.smith_wilson", "SWHeart"),
    ("yield_curves.smith_wilson", "SWCalibrate"),
    ("yield_curves.smith_wilson", "SWExtrapolate"),
    ("yield_curves.smith_wilson", "Galfa"),
    ("yield_curves.smith_wilson", "BisectionAlpha"),
    ("yield_curves.nelson_siegel_svensson", "NelsonSiegelSvensson"),
    ("yield_curves.nelson_siegel_svensson", "NSSGoodFit"),
    ("yield_curves.nelson_siegel_svensson", "NSSMinimize"),
    ("short_rates.vasicek", "simulate_Vasicek_One_Factor"),
    ("short_rates.hull_white", "simulate_Hull_White_One_Factor"),
    ("short_rates.dothan", "simulate_Dothan_One_Factor"),
    ("simulation.brownian", "CorBrownian"),
    ("resampling.bootstrap", "OptimalLength"),
    ("time_series.ssa", "ssaBasic"),
]


@pytest.mark.parametrize("module, old", OLD_NAMES)
def test_old_names_are_removed(module, old):
    mod = importlib.import_module(f"insurance_python.{module}")
    assert not hasattr(mod, old)
    assert not hasattr(insurance_python, old)


def test_old_method_names_are_removed():
    assert not hasattr(insurance_python.BrownianMotion, "generate_weiner_process")
    assert not hasattr(insurance_python.BrownianMotion, "simulate_Vasicek_Two_Factor")
    assert not hasattr(insurance_python.ZeroCouponBond, "price_Vasicek_Two_Factor")


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        _ = insurance_python.no_such_name


def test_new_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        insurance_python.sw_calibrate(np.array([1, 3]), np.array([0.01, 0.02]), ufr=0.042, alpha=0.1)


def test_import_does_not_need_plotting_libraries():
    # Run in a fresh interpreter where matplotlib and seaborn cannot be imported
    code = (
        "import sys\n"
        "sys.modules['matplotlib'] = None\n"
        "sys.modules['matplotlib.pyplot'] = None\n"
        "sys.modules['seaborn'] = None\n"
        "import insurance_python\n"
        "import numpy as np\n"
        "s = insurance_python.SSA(np.sin(np.arange(100) / 5), 24)\n"
        "try:\n"
        "    s.plotSingularValues()\n"
        "except ImportError as e:\n"
        "    assert 'insurance-python[plot]' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Every simulator returns a DataFrame indexed by "Time" from 0 to T
@pytest.mark.parametrize("simulate", [
    lambda: insurance_python.simulate_black_scholes(100, 0.05, 0.3, 2, 0.5, rng=0),
    lambda: insurance_python.BrownianMotion().generate_wiener_process(2, 0.5, rng=0),
    lambda: insurance_python.BrownianMotion().generate_wiener_process(2, 0.5, 0.4, rng=0),
    lambda: insurance_python.simulate_vasicek_one_factor(0.1, 1.0, 0.1, 0.02, 2, 0.5, rng=0),
    lambda: insurance_python.simulate_vasicek_two_factor(T=2, dt=0.5, rng=0),
    lambda: insurance_python.simulate_dothan_one_factor(0.1, 1.0, 0.2, 2, 0.5, rng=0),
    lambda: insurance_python.simulate_hull_white_one_factor(0.1, 0.01, np.array([0.0, 1.0, 2.0]), np.array([0.025, 0.03, 0.035]), rng=0),
])
def test_simulators_return_dataframe_indexed_by_time(simulate):
    out = simulate()
    assert isinstance(out, pd.DataFrame)
    assert out.index.name == "Time"
    assert out.index[-1] == pytest.approx(2)
