"""Electric heater: non-physical properties and float64 overflow are ValueErrors naming the input.

* ``k = -0.05`` gave negative entropy generation, ``D = 0`` a ``ZeroDivisionError`` and
  ``epsilon_hs = -0.1`` an ``OverflowError``; negative density or specific heat and a room
  emissivity of 1.5 returned a success.
* ``dt = 1e308`` returned a history whose time was ``inf``.
"""

import math
import re

import pytest

from enex_analysis.components import ElectricHeater


@pytest.mark.parametrize("step", [1e308, 1.5e308])
def test_a_time_step_whose_timestamp_overflows_is_rejected_before_the_history_grows(step):
    """``dt = 1e308`` returned ``time[-1] = inf`` as a success: the second timestamp, ``2 * dt``, overflows."""
    heater = ElectricHeater()
    heater.dt = step
    with pytest.raises(ValueError, match="dt"):
        heater.system_update()
    assert heater.time
    assert all(math.isfinite(t) for t in heater.time)
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)}


@pytest.mark.parametrize("name", ["T0", "T_mr", "E_heater"])
def test_a_heater_input_that_overflows_the_balance_is_a_value_error(name):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, 1e300)
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()


# --- properties ---------------------------------------------------------------------

_POSITIVE: dict[str, list[float]] = {
    "c": [-500, -1e-9, 0],
    "rho": [-7800, 0],
    "k": [-1, -0.05, 0],
    "D": [-0.005, 0],
    "H": [-0.8, 0],
    "W": [-1.0, 0],
}
_EMISSIVITY: dict[str, list[float]] = {"epsilon_hs": [-0.1, -1e-12, 1.0000001, 1.5], "epsilon_rs": [-0.1, 1.5, 2]}
INVALID_PROPERTIES = [
    (name, value) for table in (_POSITIVE, _EMISSIVITY) for name, values in table.items() for value in values
]


@pytest.mark.parametrize(("name", "value"), INVALID_PROPERTIES, ids=str)
def test_a_non_physical_heater_property_is_rejected_naming_it(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    with pytest.raises(ValueError, match=f"ElectricHeater.{name}"):
        heater.system_update()
    assert not hasattr(heater, "time")  # rejected before anything was derived or marched


@pytest.mark.parametrize(
    ("name", "value"),
    [("epsilon_hs", 0.0), ("epsilon_hs", 1.0), ("epsilon_rs", 0.0), ("epsilon_rs", 1.0)],
)
def test_emissivities_at_the_ends_of_the_interval_are_accepted(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    heater.system_update()
    assert heater.S_g_hs >= 0.0
    assert heater.S_g_hb >= 0.0


def test_a_dimension_too_small_for_its_conductance_is_a_value_error():
    """``D = 5e-324`` is positive, but ``D / 2`` underflows to 0 and ``k / (D / 2)`` divided by zero."""
    heater = ElectricHeater()
    heater.dt = 3600
    heater.D = 5e-324
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()


# --- derived quantities ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inputs", "derived", "named"),
    [
        ({"k": 1e308}, "K_cond = k/(D/2)", ("k=1e+308", "D=0.005")),
        ({"c": 1e308}, "C = c*rho", ("c=1e+308", "rho=7800.0")),
        ({"dt": 5e-324}, "C*V/dt", ("dt=5e-324", "c=500.0")),
        ({"c": 1e-200, "rho": 1e-200}, "C = c*rho", ("c=1e-200", "rho=1e-200")),
        (
            {"dt": 1.56e-304, "k": 1.5625e305},
            "C*V/dt + A*K_cond = inf",
            ("c=500.0", "rho=7800.0", "H=0.8", "W=1.0", "D=0.005", "dt=1.56e-304", "k=1.5625e+305"),
        ),
    ],
    ids=["k", "c", "dt", "c*rho underflow", "sum"],
)
def test_a_derived_quantity_that_overflows_is_a_value_error_naming_the_inputs(inputs, derived, named):
    """Float products and quotients overflow to inf without raising: Brent's method received NaN and said only
    "The function value at x=287.15 is NaN", with a timestamp in the history and no sample."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match="ElectricHeater") as raised:
        heater.system_update()
    message = str(raised.value)
    assert derived in message
    assert all(item in message for item in named), message
    assert "NaN" not in message
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {0}


@pytest.mark.parametrize(
    ("inputs", "term", "product", "named"),
    [
        (
            {"dt": 1e-302},
            "the storage term C*V/dt * T_hb",
            "1.56e+306 W/K * 293.15 K = inf",
            ("c=500.0", "rho=7800.0", "H=0.8", "W=1.0", "D=0.005", "dt=1e-302"),
        ),
        (
            {"k": 1e303},
            "the conduction term A*K_cond * T_hs",
            "6.4e+305 W/K * 287.15 K = inf",
            ("H=0.8", "W=1.0", "k=1e+303", "D=0.005"),
        ),
        (
            {"k": 1e230, "E_heater": 1e300},
            "the conduction term A*K_cond * T_hs",
            "6.4e+232 W/K * ",
            ("H=0.8", "W=1.0", "k=1e+230", "D=0.005"),
        ),
    ],
    ids=["storage", "conduction", "conduction at a widened bracket"],
)
def test_a_term_whose_coefficient_times_a_temperature_overflows_is_named_before_the_root(inputs, term, product, named):
    """Each coefficient is finite (``C*V/dt = 1.56e306`` W/K at ``dt = 1e-302`` s, ``A*K_cond = 6.4e305`` W/K at
    ``k = 1e303`` W/mK) and passes the derived-quantity check, but its product with an absolute temperature is
    not: Brent's method said only "The function value at x=1.2387504179959832e+79 is NaN".  The third case
    overflows only after the surface bracket has been widened for 1e300 W."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match=re.escape(f"{term} = {product}")) as raised:
        heater.system_update()
    message = str(raised.value)
    assert "overflows float64 in step 1, from the initial state T_init = 20.0 °C = 293.15 K" in message
    assert all(item in message for item in named), message
    assert "NaN" not in message
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {0}


# --- the convection correlation's range ------------------------------------------------


@pytest.mark.parametrize("step", [86400.0, 1e7])
def test_a_step_that_leaves_the_correlation_range_is_a_value_error_naming_the_step(step):
    """With ``epsilon_hs = 0`` and the surface starting at room air, the lagged coefficient of the first step is 0
    and nothing leaves the surface: one long step carried it far beyond the air property range, and a complex
    Nusselt number escaped from TMHP as ``TypeError: float() argument must be ... not 'complex'``."""
    heater = ElectricHeater()
    heater.epsilon_hs = 0.0
    heater.dt = step
    if step == 86400.0:
        heater.c, heater.D = 50.0, 0.0005
    with pytest.raises(ValueError, match=r"natural-convection correlation failed .* step 1 of dt = ") as raised:
        heater.system_update()
    assert "shorter dt" in str(raised.value)
    assert "plate height H = 0.8 m" in str(raised.value)
    # The failing coefficient belongs to the next step: the completed first sample is kept whole.
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {1}


def test_zero_emissivity_still_solves_with_a_lagged_coefficient_and_a_shorter_step():
    heater = ElectricHeater()
    heater.epsilon_hs = 0.0
    heater.c, heater.D, heater.dt = 50.0, 0.0005, 3600.0
    heater.system_update()
    assert heater.Q_rad_hs == heater.Q_rad_rs == 0.0
    assert heater.Q_conv == pytest.approx(heater.E_heater, rel=1e-5)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0, -5e-324])
def test_a_coefficient_that_is_not_finite_and_non_negative_is_a_value_error_naming_the_step(value, monkeypatch):
    """The correlation's value is checked as well as its exceptions: a NaN coefficient would reach Brent's method,
    and a finite negative one would make convection heat the surface from cooler air."""
    import enex_analysis.components.electric_heater as module

    calls = []

    def correlation(t_s, t_air, height):
        calls.append(t_s)
        return value if len(calls) == 3 else 3.0

    monkeypatch.setattr(module, "calc_h_vertical_plate", correlation)
    heater = ElectricHeater()
    with pytest.raises(
        ValueError, match=rf"correlation failed .* step 2 of dt = 10.0 s.*coefficient {re.escape(repr(value))} W/m2K"
    ):
        heater.system_update()
    assert len(heater.time) == 2


@pytest.mark.parametrize(
    ("inputs", "initial"),
    [
        ({"T_init": 1e6}, "T_init = 1000000.0 °C = 1000273.15 K, plate height H = 0.8 m"),
        ({"H": 1e150}, "T_init = 20.0 °C = 293.15 K, plate height H = 1e+150 m"),
    ],
    ids=["T_init", "H"],
)
def test_a_correlation_failure_at_the_initial_state_is_not_reported_as_a_step(inputs, initial):
    """The coefficient of ``T_init`` is evaluated before any step.  Its failure said only "T_init = 1000273.15 K"
    (no step, no ``dt``, no ``H``; ``H = 1e150`` m showed ordinary temperatures only).  It must not read as a step
    that carried the surface out of range, with the advice to shorten ``dt``."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match="natural-convection correlation failed at the initial state") as raised:
        heater.system_update()
    message = str(raised.value)
    assert "(step 0, before any step of dt = 10.0 s)" in message
    assert initial in message
    assert "no time step is involved yet" in message
    assert "shorter dt" not in message
    assert "reached by step" not in message
    assert heater.time == []


def test_a_step_that_fails_midway_leaves_no_partial_sample(monkeypatch):
    """The timestamp was appended before the step was solved: a failure inside the step left one more time than
    samples.  Every history now grows only when the step is complete."""
    import enex_analysis.components.electric_heater as module

    solve = module.brentq
    calls = []

    def failing_on_the_third_step(*args, **kwargs):
        calls.append(None)
        if len(calls) == 3:
            raise OverflowError("simulated")
        return solve(*args, **kwargs)

    monkeypatch.setattr(module, "brentq", failing_on_the_third_step)
    heater = ElectricHeater()
    with pytest.raises(ValueError, match="simulated"):
        heater.system_update()
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {2}
