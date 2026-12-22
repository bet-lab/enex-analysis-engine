"""The exergy of heat at ``T`` is ``Q (T - T0)/T_K`` with the dead-state offset formed from the Celsius values.

The exhaust and combustor-to-tank exergy of the gas boilers, the tank loss
exergy of the storage-tank engine and the collector loss exergy used
``Q (1 - T0_K/T_K)`` from rounded kelvin values. The subtraction cancels the
leading digits where ``T`` is near ``T0``: at ``T0 = 20`` °C an offset of
1.4e-14 K gave 0 and 1e-9 K a coefficient 1.85e-5 too small, and at
``T0 = 1e20`` °C an offset of 16,384 K was 32 % off. In ordinary runs the
relative error was up to 9.4e-13 (tank water 0.05 K from the dead state).

Each check compares the reported exergy with the exact value computed from the
values in the same result (or the inputs), so it does not depend on how a
platform rounds anything upstream.
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from test_tank_solar_pv import BASE, DAY, DAY_DRAWS, daylight

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import SolarThermalCollector

KELVIN = Fraction(273.15)  # the float the models add, exactly
REL = 4 * 2.0**-53  # three roundings and the float 273.15 of the kelvin value
NEAR = 2.0**-46  # 1.4e-14 K: below the spacing of a kelvin value near 293 K (5.7e-14 K)


def exact(Q: float, T: float, T0: float) -> Fraction:
    """``Q (T - T0)/(T + 273.15)`` in rational arithmetic, all temperatures in °C."""
    return Fraction(Q) * (Fraction(T) - Fraction(T0)) / (Fraction(T) + KELVIN)


def assert_heat_exergy(X, Q, T, T0) -> None:
    """Every ``X`` is within ``REL`` of the exact exergy of ``Q`` at ``T`` (relative; 0 exactly when exact is 0)."""
    worst = 0.0
    for x, q, t, t0 in zip(*(np.asarray(v, dtype=float) for v in (X, Q, T, T0)), strict=True):
        e = exact(q, t, t0)
        if e == 0:
            assert x == 0.0
            continue
        worst = max(worst, float(abs(Fraction(x) - e) / abs(e)))
    assert worst <= REL


# ------------------------------------------------------------------ the function itself


@pytest.mark.parametrize("T0", [20, np.uint8(20), 20.0], ids=["int", "uint8", "float"])
def test_integer_temperatures_are_promoted_before_the_offset(T0):
    """Unsigned temperatures 10 °C below and above a dead state of 20 °C: the offsets are -10 K and +10 K,
    not 246 K (the uint8 difference wrapping around), and a Series keeps its index."""
    T = pd.Series(np.array([10, 30], dtype=np.uint8), index=[7, 8])
    X = dc.heat_exergy(100.0, T, T0)
    assert list(X.index) == [7, 8]
    assert_heat_exergy(X, [100.0, 100.0], [10.0, 30.0], [20.0, 20.0])
    assert X.iloc[0] < 0 < X.iloc[1]


@pytest.mark.parametrize(
    "T, T0",
    [
        (pd.Series([10.0, 30.0], dtype=object), 20.0),
        (pd.Series([10.0, 30.0]), pd.Series([20.0, 20.0], dtype=object)),
        (np.array([Fraction(10), Fraction(30)], dtype=object), Fraction(20)),
    ],
    ids=["object-temperature", "object-dead-state", "fractions"],
)
def test_object_temperatures_are_read_as_floats(T, T0):
    """Numbers held in an ``object`` Series or array give the result of the same floats."""
    X = dc.heat_exergy(100.0, T, T0)
    assert np.asarray(X, dtype=float).tolist() == [dc.heat_exergy(100.0, 10.0, 20.0), dc.heat_exergy(100.0, 30.0, 20.0)]


@pytest.mark.parametrize("T", [Fraction(10), Decimal(10), np.float32(10.0)], ids=repr)
def test_a_scalar_temperature_of_any_real_type_gives_a_python_float(T):
    """``float()`` reads the temperature, so a ``Decimal`` (which does not add a float) works too."""
    expected = dc.heat_exergy(100.0, 10.0, 20.0)
    exergy = dc.heat_exergy(100.0, T, Decimal(20))
    assert type(exergy) is float
    assert exergy == expected


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_narrow_float_temperature_keeps_its_value_in_the_kelvin_value(dtype):
    """10 °C in float16, 100 W, dead state 20 °C: the kelvin value was rounded to float16 (283.25 K) and the
    exergy was -3.53045 W instead of -3.53170 W."""
    X = dc.heat_exergy(100.0, pd.Series([10.0], dtype=dtype), 20.0)
    assert X.tolist() == [dc.heat_exergy(100.0, 10.0, 20.0)]


def test_a_float32_temperature_just_above_absolute_zero_has_a_positive_kelvin_value():
    """``np.float32(-273.15)`` is 6.1e-6 K above absolute zero; in float32 its kelvin value was 0 and the
    exergy -inf."""
    T = float(np.float32(-273.15))
    X = dc.heat_exergy(100.0, np.float32(-273.15), 20.0)
    assert X == 100.0 * ((T - 20.0) / (T + 273.15))
    assert math.isfinite(X) and X < 0


@pytest.mark.parametrize(
    "Q",
    [
        np.float16(100),
        np.float32(100),
        *(np.array([100.0], dtype=t) for t in ("float16", "float32")),
        *(pd.Series([100.0], index=[7], dtype=t) for t in ("float16", "float32")),
    ],
    ids=["float16", "float32", "float16-array", "float32-array", "float16-series", "float32-series"],
)
@pytest.mark.parametrize("T", [20.000001, 10.0], ids=["1e-6 K above", "10 K below"])
def test_a_narrow_float_heat_keeps_the_float64_value(Q, T):
    """100 W in float16, 1e-6 K above the dead state of 20 °C: the product of the heat and the Carnot factor
    (3.4e-9) was rounded to float16 and gave 0 W instead of 3.4e-7 W."""
    exergy = dc.heat_exergy(Q, T, 20.0)
    expected = dc.heat_exergy(100.0, T, 20.0)
    if np.ndim(Q) == 0:
        assert type(exergy) is float and exergy == expected
    else:
        assert type(exergy) is type(Q) and exergy.dtype == np.float64 and exergy.tolist() == [expected]
    if isinstance(Q, pd.Series):
        assert exergy.index.tolist() == [7]


@pytest.mark.parametrize("Q, T", [(-45.6, 10.0), (45.6, 10.0), (-45.6, 30.0), (45.6, 30.0)], ids=repr)
def test_the_sign_is_that_of_the_heat_times_the_offset(Q, T):
    """A tank colder than its surroundings at 20 °C gains heat (a negative loss) and its loss exergy is positive."""
    X = dc.heat_exergy(Q, T, 20.0)
    assert np.sign(X) == np.sign(Q * (T - 20.0))
    assert_heat_exergy([X], [Q], [T], [20.0])


# ------------------------------------------------------------ gas boiler (tankless)


@pytest.mark.parametrize(
    "T0, T_exh", [(20.0, 20.0 + NEAR), (20.0, 20.0 + 1e-9), (-15.0, 70.0), (40.0, 200.0)], ids=repr
)
def test_gas_boiler_exhaust_exergy(T0, T_exh):
    """Near the dead state the old form gave 0 (1.4e-14 K) or a coefficient 1.85e-5 too small (1e-9 K)."""
    r = GasBoiler(T_exh=T_exh).analyze_steady(T0, 10000.0)
    assert r["Q_exh [W]"] > 0
    assert_heat_exergy([r["X_exh [W]"]], [r["Q_exh [W]"]], [T_exh], [T0])


def test_gas_boiler_exhaust_beyond_the_float_range_is_infinite_like_its_fuel():
    """A heat target whose fuel exceeds the float range: fuel, exhaust heat and exhaust exergy are all infinite."""
    r = GasBoiler().analyze_steady(20.0, 1.7e308)
    assert all(math.isinf(r[k]) and r[k] > 0 for k in ("E_NG [W]", "Q_exh [W]", "X_exh [W]"))


# ------------------------------------------------------------- gas boiler with tank


@pytest.mark.parametrize("T0", [20.0, 1e15], ids=repr)
def test_gas_boiler_tank_snapshot_near_the_dead_state(T0):
    """Exhaust and tank 1.4e-14 K (at 1e15 °C: 0.125 K, a few spacings) above the dead state."""
    offset = NEAR if T0 == 20.0 else 0.125
    model = GasBoilerTank(T_exh=T0 + offset)
    row = model.analyze_steady(T0 + offset, T0, 1000.0)
    assert row["Q_comb_w [W]"] > 0 and row["Q_exh [W]"] > 0
    assert_heat_exergy([row["X_exh [W]"]], [row["Q_exh [W]"]], [T0 + offset], [T0])
    assert_heat_exergy([row["X_comb_w [W]"]], [row["Q_comb_w [W]"]], [T0 + offset], [T0])


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("T0", [-15.0, 0.0, 20.0, 40.0])
def test_gas_boiler_tank_day(T0):
    """One day with three draws: every row's burner exergy terms are exact to a few roundings."""
    df = GasBoilerTank(dV_mix_w_out_max=1e-4).analyze_dynamic(86400, 600, 55.0, DAY_DRAWS, np.full(144, T0))
    assert (df["Q_comb_w [W]"] > 0).any()
    assert_heat_exergy(df["X_exh [W]"], df["Q_exh [W]"], df["T_exh [°C]"], df["T0 [°C]"])
    assert_heat_exergy(df["X_comb_w [W]"], df["Q_comb_w [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])
    assert_heat_exergy(df["X_tank_loss [W]"], df["Q_tank_loss [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])


# ------------------------------------------------------------------ tank heat loss


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("offset", [1e-12, 1e-9, 30.0], ids=repr)
def test_tank_loss_exergy_near_the_dead_state(offset):
    """A tank ``offset`` K above the dead state, heater off, no draw: the loss exergy of the reported loss.

    The solver forms the loss from kelvin values, so an offset below their spacing (5.7e-14 K) reports no loss;
    1e-12 K is about 17 spacings, where the old coefficient was 1 % off."""
    kw = BASE | dict(T_tank_w_lower_bound_C=5.0, T_tank_w_upper_bound_C=95.0, UA_tank=50.0)
    df = ElectricBoiler(**kw).analyze_dynamic(1200, 600, 20.0 + offset, [], [20.0, 20.0])
    assert (df["Q_tank_loss [W]"] > 0).all()
    assert_heat_exergy(df["X_tank_loss [W]"], df["Q_tank_loss [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("T0", [-15.0, 0.0, 20.0, 40.0])
def test_collector_loss_exergy_over_a_day(T0):
    """The collector loss exergy of a clear day, row by row, and the tank loss of the same run."""
    n = 144
    irr = daylight(n, 600)
    model = EB_STC_tank(stc=SolarThermalCollector(), **DAY)
    df = model.analyze_dynamic(86400, 600, 45.0, DAY_DRAWS, np.full(n, T0), I_DN_schedule=irr, I_dH_schedule=0.2 * irr)
    on = df["dV_stc [m3/s]"] > 0
    assert on.any() and (df.loc[~on, "X_l_stc [W]"] == 0).all()
    rows = df[on]
    assert_heat_exergy(rows["X_l_stc [W]"], rows["Q_l_stc [W]"], rows["T_stc [°C]"], rows["T0 [°C]"])
    assert_heat_exergy(df["X_tank_loss [W]"], df["Q_tank_loss [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])


def test_collector_loss_exergy_near_the_dead_state():
    """The collector adapter's exergy from a loss at a collector temperature 1.4e-14 K above the dead state."""
    adapter = dc.make_solar_subsystem(SolarThermalCollector(), "tank_circuit")
    df = pd.DataFrame(
        {
            "T0 [°C]": [20.0],
            "dV_stc [m3/s]": [1e-4],
            "E_stc_pump [W]": [0.0],
            "T_stc [°C]": [20.0 + NEAR],
            "T_stc_w_in [°C]": [20.0],
            "T_stc_w_out [°C]": [20.0],
            "T_stc_pump_w_out [°C]": [20.0],
            "Q_l_stc [W]": [500.0],
            "X_sol_stc [W]": [0.0],
        }
    )
    cols = adapter._exergy(df, df["T0 [°C]"] + 273.15)
    assert_heat_exergy(cols["X_l_stc [W]"], [500.0], [20.0 + NEAR], [20.0])
