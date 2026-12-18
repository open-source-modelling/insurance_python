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
        "    s.plot_singular_values()\n"
        "except ImportError as e:\n"
        "    assert 'insurance-python[plot]' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('expected ImportError')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Every simulator returns a DataFrame indexed by "Time" from 0 to T
@pytest.mark.parametrize("simulate", [
    lambda: insurance_python.simulate_black_scholes(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5, rng=0),
    lambda: insurance_python.BrownianMotion().generate_wiener_process(2, 0.5, rng=0),
    lambda: insurance_python.BrownianMotion().generate_wiener_process(2, 0.5, 0.4, rng=0),
    lambda: insurance_python.simulate_vasicek_one_factor(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=2, dt=0.5, rng=0),
    lambda: insurance_python.simulate_vasicek_two_factor(r0_real=0.1, r0_inflation=0.1, a_real=1.0, a_inflation=1.0, b_real=0.1, b_inflation=0.1, sigma_real=0.2, sigma_inflation=0.2, rho=0.5, T=2, dt=0.5, rng=0),
    lambda: insurance_python.simulate_dothan_one_factor(r0=0.1, mu=-1.0, sigma=0.2, T=2, dt=0.5, rng=0),
    lambda: insurance_python.simulate_hull_white_one_factor(np.array([0.0, 1.0, 2.0]), np.array([0.025, 0.03, 0.035]), a=0.1, sigma=0.01, rng=0),
])
def test_simulators_return_dataframe_indexed_by_time(simulate):
    out = simulate()
    assert isinstance(out, pd.DataFrame)
    assert out.index.name == "Time"
    assert out.index[-1] == pytest.approx(2)


# Every simulator takes its model parameters by name, has no default values for them, and names the parameter and
# its value in the error for a value that is not allowed
SIMULATORS = {
    "simulate_vasicek_one_factor": dict(r0=0.1, a=1.0, b=0.1, sigma=0.02, T=2, dt=0.5),
    "simulate_vasicek_two_factor": dict(r0_real=0.01, r0_inflation=0.02, a_real=1.0, a_inflation=0.5, b_real=0.01,
                                        b_inflation=0.02, sigma_real=0.01, sigma_inflation=0.01, rho=0.5, T=2, dt=0.5),
    "simulate_dothan_one_factor": dict(r0=0.1, mu=-1.0, sigma=0.2, T=2, dt=0.5),
    "simulate_black_scholes": dict(S0=100, mu=0.05, sigma=0.3, T=2, dt=0.5),
}

@pytest.mark.parametrize("name", SIMULATORS)
def test_simulator_parameters_are_keyword_only_and_required(name):
    simulate, params = getattr(insurance_python, name), SIMULATORS[name]
    assert isinstance(simulate(**params, rng=0), pd.DataFrame)
    with pytest.raises(TypeError):
        simulate(*params.values())
    for missing in params:
        with pytest.raises(TypeError, match=missing):
            simulate(**{k: v for k, v in params.items() if k != missing})

@pytest.mark.parametrize("name", SIMULATORS)
def test_simulators_check_the_time_grid_the_same_way(name):
    simulate, params = getattr(insurance_python, name), SIMULATORS[name]
    with pytest.raises(ValueError, match=r"dt must be positive\. Got 0"):
        simulate(**{**params, "dt": 0})
    with pytest.raises(ValueError, match=r"T must be positive\. Got -1"):
        simulate(**{**params, "T": -1})
    with pytest.raises(ValueError, match="T must be a positive multiple of dt"):
        simulate(**{**params, "T": 1.25})


# n_paths simulates many paths at once. Each simulator is called with n_paths and without it
PATH_SIMULATORS = {
    "simulate_vasicek_one_factor": (lambda **kw: insurance_python.simulate_vasicek_one_factor(**SIMULATORS["simulate_vasicek_one_factor"], **kw), ["Interest Rate"]),
    "simulate_vasicek_two_factor": (lambda **kw: insurance_python.simulate_vasicek_two_factor(**SIMULATORS["simulate_vasicek_two_factor"], **kw), ["Real Interest Rate", "Nominal Interest Rate"]),
    "simulate_dothan_one_factor": (lambda **kw: insurance_python.simulate_dothan_one_factor(**SIMULATORS["simulate_dothan_one_factor"], **kw), ["Interest Rate"]),
    "simulate_black_scholes": (lambda **kw: insurance_python.simulate_black_scholes(**SIMULATORS["simulate_black_scholes"], **kw), ["Price"]),
    "simulate_hull_white_one_factor": (lambda **kw: insurance_python.simulate_hull_white_one_factor(np.array([0.0, 0.5, 1.0, 2.0]), np.array([0.02, 0.025, 0.03, 0.035]), a=0.1, sigma=0.01, **kw), ["Interest Rate"]),
    "BrownianMotion.generate_wiener_process": (lambda **kw: insurance_python.BrownianMotion(0.5).generate_wiener_process(2, 0.5, **kw), ["W"]),
    "BrownianMotion.generate_wiener_process with rho": (lambda **kw: insurance_python.BrownianMotion(0.5).generate_wiener_process(2, 0.5, 0.4, **kw), ["W1", "W2"]),
}

# n paths are exactly the paths of n calls for one path that share one Generator, so n_paths changes the speed,
# not the numbers
@pytest.mark.parametrize("name", PATH_SIMULATORS)
def test_n_paths_equals_repeated_calls_with_one_generator(name):
    simulate, quantities = PATH_SIMULATORS[name]
    many = simulate(rng=np.random.default_rng(7), n_paths=5)
    generator = np.random.default_rng(7)
    one_by_one = [simulate(rng=generator) for _ in range(5)]
    for quantity in quantities:
        for path in range(5):
            np.testing.assert_array_equal(many[quantity][path].to_numpy(), one_by_one[path][quantity].to_numpy())

# Without n_paths the result is unchanged: one column per quantity. With n_paths, also 1, the columns are a
# MultiIndex of the quantity and the path number
@pytest.mark.parametrize("name", PATH_SIMULATORS)
def test_n_paths_result_layout(name):
    simulate, quantities = PATH_SIMULATORS[name]
    single = simulate(rng=0)
    assert list(single.columns) == quantities
    many = simulate(rng=0, n_paths=3)
    assert many.columns.names == [None, "Path"]
    assert list(many.columns) == [(q, p) for q in quantities for p in range(3)]
    assert many.index.equals(single.index) and many.index.name == "Time"
    for quantity in quantities:
        assert list(many[quantity].columns) == [0, 1, 2]
        np.testing.assert_array_equal(many[quantity][0].to_numpy(), single[quantity].to_numpy())
    one = simulate(rng=0, n_paths=1)
    assert list(one.columns) == [(q, 0) for q in quantities]

# The global random state (rng=None) gives the same paths with n_paths as with repeated calls too
def test_n_paths_with_the_global_random_state():
    simulate, _ = PATH_SIMULATORS["simulate_vasicek_one_factor"]
    np.random.seed(3)
    many = simulate(n_paths=4)
    np.random.seed(3)
    one_by_one = [simulate() for _ in range(4)]
    for path in range(4):
        np.testing.assert_array_equal(many["Interest Rate"][path].to_numpy(), one_by_one[path]["Interest Rate"].to_numpy())

@pytest.mark.parametrize("name", PATH_SIMULATORS)
@pytest.mark.parametrize("n_paths, error", [(0, ValueError), (-2, ValueError), (2.0, TypeError), (True, TypeError), ("3", TypeError)])
def test_invalid_n_paths_raises(name, n_paths, error):
    simulate, _ = PATH_SIMULATORS[name]
    with pytest.raises(error, match="n_paths"):
        simulate(rng=0, n_paths=n_paths)

# NumPy integers are valid numbers of paths
def test_n_paths_accepts_numpy_integers():
    simulate, _ = PATH_SIMULATORS["simulate_black_scholes"]
    assert simulate(rng=0, n_paths=np.int64(2))["Price"].shape == (5, 2)


# SSA used to show its internal checks as public methods. A new public method must be added here on purpose
def test_ssa_public_methods():
    public = sorted(name for name in dir(insurance_python.SSA) if not name.startswith("_"))
    assert public == ["backtest", "bootstrap", "crossval_lags", "crossval_r0", "forecast", "grouping",
                      "plot_eigenvectors", "plot_singular_values", "reconstruction", "wcorrelation"]

# The helpers of optimal_block_length are internal
def test_bootstrap_helpers_are_internal():
    from insurance_python.resampling import bootstrap
    assert not hasattr(bootstrap, "mlag") and not hasattr(bootstrap, "lam")
    assert callable(bootstrap._mlag) and callable(bootstrap._lam)
