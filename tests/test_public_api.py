import importlib
import subprocess
import sys
import warnings

import numpy as np
import pytest

import insurance_python


def test_version():
    assert isinstance(insurance_python.__version__, str)


def test_everything_in_all_is_importable():
    for name in insurance_python.__all__:
        assert hasattr(insurance_python, name), name


# Old names keep working for now, but warn. Each pair is (module, old name, new name).
OLD_NAMES = [
    ("yield_curves.smith_wilson", "SWHeart", "wilson_kernel"),
    ("yield_curves.smith_wilson", "SWCalibrate", "sw_calibrate"),
    ("yield_curves.smith_wilson", "SWExtrapolate", "sw_extrapolate"),
    ("yield_curves.smith_wilson", "Galfa", "alpha_gap"),
    ("yield_curves.smith_wilson", "BisectionAlpha", "calibrate_alpha"),
    ("yield_curves.nelson_siegel_svensson", "NelsonSiegelSvensson", "nss_curve"),
    ("yield_curves.nelson_siegel_svensson", "NSSGoodFit", "nss_loss"),
    ("yield_curves.nelson_siegel_svensson", "NSSMinimize", "nss_fit"),
    ("short_rates.vasicek", "simulate_Vasicek_One_Factor", "simulate_vasicek_one_factor"),
    ("short_rates.hull_white", "simulate_Hull_White_One_Factor", "simulate_hull_white_one_factor"),
    ("short_rates.dothan", "simulate_Dothan_One_Factor", "simulate_dothan_one_factor"),
    ("simulation.brownian", "CorBrownian", "correlated_brownian_motion"),
    ("resampling.bootstrap", "OptimalLength", "optimal_block_length"),
]


@pytest.mark.parametrize("module, old, new", OLD_NAMES)
def test_old_names_are_deprecated_aliases(module, old, new):
    mod = importlib.import_module(f"insurance_python.{module}")
    alias = getattr(mod, old)
    assert alias.__wrapped__ is getattr(mod, new)
    assert alias.__name__ == old


@pytest.mark.parametrize("module, old, new", OLD_NAMES)
def test_old_names_can_be_imported_from_the_package(module, old, new):
    mod = importlib.import_module(f"insurance_python.{module}")
    assert getattr(insurance_python, old) is getattr(mod, old)


def test_old_names_are_not_in_all():
    assert not set(insurance_python._DEPRECATED_NAMES) & set(insurance_python.__all__)


def test_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        _ = insurance_python.no_such_name


def test_old_name_warns_and_gives_the_same_result():
    from insurance_python.yield_curves.smith_wilson import SWCalibrate

    r, m = np.array([0.01, 0.02]), np.array([1, 3])
    with pytest.warns(DeprecationWarning, match="use sw_calibrate"):
        old = SWCalibrate(r, m, 0.042, 0.1)
    np.testing.assert_array_equal(old, insurance_python.sw_calibrate(r, m, 0.042, 0.1))


def test_old_ssa_class_name_warns():
    from insurance_python import ssaBasic

    with pytest.warns(DeprecationWarning, match="use SSA"):
        s = ssaBasic(np.sin(np.arange(100) / 5), 24)
    assert isinstance(s, insurance_python.SSA)


def test_old_vasicek_two_factor_method_warns_and_gives_the_same_result():
    rng = np.random.default_rng(0)
    with pytest.warns(DeprecationWarning, match="simulate_vasicek_two_factor"):
        old = insurance_python.BrownianMotion().simulate_Vasicek_Two_Factor(T=1, dt=0.1, rng=rng)
    rng = np.random.default_rng(0)
    new = insurance_python.simulate_vasicek_two_factor(T=1, dt=0.1, rng=rng)
    assert old.equals(new)


def test_new_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        insurance_python.sw_calibrate(np.array([0.01, 0.02]), np.array([1, 3]), 0.042, 0.1)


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
