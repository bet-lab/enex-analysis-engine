"""Regression contracts for the eighth review of the storage-tank engine (PR #20).

C1 every value a device returns to the host (heat, electricity, inlet override,
the additive exergy terms, schedule breakpoints) is a finite real number, named
before it is used or published; C2 the public entry points (standalone step
solve, its input objects, the thermostat, the step width and period, the
public rechecks, a live collector limit) normalize their numbers like the
models; C3 a coefficient or threshold that decides a branch or divides is
finite and in its physical range; C4 a schedule holding nested arrays, masked
entries, dates or time spans is rejected before conversion, and the steady
snapshots return Python floats; C5 the window index in operating-window
errors.  R replaces the rollback contract: a rejected configuration may leave
numbers it had accepted converted to the Python float of the same value.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_tank_review_fixes import one_step
from test_tank_review_r6 import FULL_DAY, HOUR, _boiler, _inputs
from test_tank_solar_pv import BASE, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, SolarThermalCollector, UVLamp

NUMPY_FLOATS = [np.float16, np.float32]
NOT_FINITE_REAL: list[Any] = [
    np.timedelta64(3000, "ns"),
    True,
    "3000",
    np.complex64(complex(3000.0, np.nan)),
    None,
    math.nan,
    math.inf,
]


# ------------------------------------------------- C1 device callback results


class _Load:
    """A device on the tank whose ``step`` returns ``terms`` (values or callables)."""

    def __init__(self, **terms: Any) -> None:
        self.terms = terms

    def step(self, ctx, ctrl, dt, T):
        return dict(self.terms)


def _run_load(**terms: Any) -> ElectricBoilerRun:
    m = _boiler(subsystems={"load": _Load(**terms)}, heater_capacity=0.0)
    return ElectricBoilerRun(m)


class ElectricBoilerRun:
    """One 600 s step without draw, after a successful run whose pieces must survive the failure."""

    def __init__(self, model) -> None:
        self.model = model

    def __call__(self) -> pd.DataFrame:
        return self.model.analyze_dynamic(600, 600, 45.0, [], [20.0])


@pytest.mark.parametrize("value", NOT_FINITE_REAL, ids=repr)
@pytest.mark.parametrize("term", ["Q_contribution", "E_subsystem"])
@pytest.mark.parametrize("form", ["number", "callable"])
def test_device_heat_and_electricity_must_be_finite_real_numbers(term, value, form):
    """P1: np.timedelta64(3000, 'ns') for both terms added 3,000 W to each ledger and ended at 47.111164
    instead of 44.964218 °C; '3000', a callable returning it and complex64(3000+nanj) did the same, and
    E_subsystem = NaN or inf published E_tot = NaN or inf, all with solver_converged=True."""
    other = "E_subsystem" if term == "Q_contribution" else "Q_contribution"
    given = (lambda T, dV: value) if form == "callable" else value
    run = _run_load(**{term: given, other: 0.0})
    with pytest.raises(ValueError, match=rf"subsystem 'load' returned {term} = .* finite real number"):
        run()
    assert run.model.pieces is None


def test_a_finite_device_heat_is_still_used_as_given():
    """The check changes no value: a constant NumPy heat and electricity are their floats."""
    a = _run_load(Q_contribution=np.float32(250.0), E_subsystem=np.float32(250.0))()
    b = _run_load(Q_contribution=250.0, E_subsystem=250.0)()
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("value", ["300", math.nan, True, np.timedelta64(300, "s"), -1.0], ids=repr)
def test_a_device_inlet_override_must_be_a_finite_temperature(value):
    run = _run_load(T_tank_w_in_override_K=lambda T, dV: value)
    with pytest.raises(ValueError, match=r"subsystem 'load' returned T_tank_w_in_override_K"):
        run()


class _Ledger:
    """A device that buys ``e`` W and declares ``value`` as its additive exergy term ``term``."""

    def __init__(self, e: float, term: str, value: Any) -> None:
        self.e, self.term, self.value = e, term, value

    def step(self, ctx, ctrl, dt, T):
        return {"E_subsystem": self.e}

    def calc_exergy(self, df, T0_K):
        value = self.value(df) if callable(self.value) else self.value
        return dc.SubsystemExergy(columns={}, Xc=0.0, **{self.term: value})


LEDGER_VALUES = [
    pytest.param(math.nan, id="nan"),
    pytest.param(math.inf, id="inf"),
    pytest.param(True, id="bool"),
    pytest.param("1", id="str"),
    pytest.param(np.timedelta64(1, "s"), id="timedelta"),
    pytest.param(lambda df: pd.Series(math.nan, index=df.index), id="nan-series"),
    pytest.param(lambda df: pd.Series(complex(1.0, 0.0), index=df.index), id="complex-series"),
    pytest.param(lambda df: pd.Series(1.0, index=df.index, dtype=object), id="object-series"),
    pytest.param(lambda df: pd.Series([1.0, 2.0]), id="misaligned-series"),
]


@pytest.mark.parametrize("value", LEDGER_VALUES)
@pytest.mark.parametrize("term", ["X_tot_add", "X_in_tank_add", "X_out_tank_add"])
def test_additive_exergy_terms_must_be_finite_real(term, value):
    """P1: a 1 W load with NaN X_tot_add and X_in_tank_add published X_tot and Xc_tank NaN, converged."""
    m = _boiler(subsystems={"meter": _Ledger(1.0, term, value)})
    with pytest.raises(ValueError, match=rf"subsystem 'meter' declares its {term}"):
        one_step(m, T_init=45.0)
    assert m.pieces is None


@pytest.mark.parametrize("term", ["X_tot_add", "X_in_tank_add", "X_out_tank_add"])
def test_additive_exergy_terms_may_be_negative(term):
    """Unlike the destruction Xc, a ledger term is signed (a device may return exergy to the system)."""
    m = _boiler(subsystems={"meter": _Ledger(1.0, term, -0.5)})
    r = one_step(m, T_init=45.0)
    ref = one_step(
        _boiler(subsystems={"meter": _Ledger(1.0, term, lambda df: pd.Series(-0.5, index=df.index))}), T_init=45.0
    )
    assert r["solver_converged [-]"] and math.isfinite(r["X_tot [W]"]) and math.isfinite(r["Xc_tank [W]"])
    assert r["X_tot [W]"] == ref["X_tot [W]"]


class _Breaks:
    """A device without heat whose schedule changes at ``instants``."""

    def __init__(self, instants: list[Any]) -> None:
        self.instants = instants

    def step(self, ctx, ctrl, dt, T):
        return {}

    def breakpoints(self, t0, t1):
        return self.instants


@pytest.mark.parametrize("instant", ["300", True, math.nan, np.timedelta64(300, "s")], ids=repr)
def test_device_breakpoints_must_be_finite_real_instants(instant):
    m = _boiler(subsystems={"clock": _Breaks([instant])})
    with pytest.raises(ValueError, match=r"subsystem 'clock' returned a breakpoint"):
        one_step(m, T_init=45.0, dt=600)


# ------------------------------------------------- C2 public numeric entry points


def _standalone(q: Any, cutoff: Any = None) -> dc.TankStepState:
    """The reviewer's standalone step: 200 L, UA 2, 40 °C, 15 °C bypass and makeup, 20 °C air, 1e-4 m3/s, 1 h."""
    inputs = _inputs(15.0, 15.0, tank=dc.TankProperties(0.2, 0.0, 2.0, 0.05), T_start_K=313.15)
    return dc.solve_tank_step(inputs, q, cutoff)


def _independent_residual(state: dc.TankStepState, q: float) -> float:
    t = float(state.T_end_K) - 273.15
    residual: float = 837200 * (t - 40) - 3600 * (q - 2 * (t - 20) - 418.6 * (t - 15))
    return residual


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_the_standalone_solver_uses_a_numpy_source_as_its_float(dtype):
    """P1: np.float32(3000) returned 28.509628209868 °C with an independent residual of −0.612445 J
    (limit 0.26218 J); np.float16 failed in Brent with NaN.  The Python float gives 28.509628470332 °C."""
    reference = _standalone(3000.0)
    got = _standalone(dtype(3000.0))
    assert got == reference
    assert type(got.Q_source) is float
    assert abs(float(got.T_end_K) - 273.15 - 28.509628470332) <= 1e-9
    assert abs(_independent_residual(got, 3000.0)) <= 1e-6


@pytest.mark.parametrize("value", [True, "3000", None, math.nan, -1.0], ids=repr)
def test_the_standalone_solver_rejects_a_source_that_is_not_a_finite_nonnegative_number(value):
    with pytest.raises(ValueError, match=r"Q_source"):
        _standalone(value)


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_the_standalone_cutoff_is_used_as_its_float(dtype):
    reference = _standalone(3000.0, 300.0)
    assert _standalone(3000.0, dtype(300.0)) == reference
    with pytest.raises(ValueError, match=r"T_cutoff_K"):
        _standalone(3000.0, True)


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
@pytest.mark.parametrize(
    "field", ["T_start_K", "level_start", "dt", "dV_mix_req", "T_sup_K", "T_makeup_K", "T_mix_target_K", "T_amb_K"]
)
def test_step_input_numbers_are_stored_as_floats(field, dtype):
    reference = _inputs(15.0, 20.0)
    value = getattr(reference, field)
    got = _inputs(15.0, 20.0, **{field: dtype(value)})
    assert type(getattr(got, field)) is float and getattr(got, field) == float(dtype(value))
    with pytest.raises(ValueError, match=rf"{field} must be a real number"):
        _inputs(15.0, 20.0, **{field: True})


def test_tank_refill_and_plan_numbers_are_stored_as_floats():
    tank = dc.TankProperties(np.float32(0.2), np.float16(0.0), np.float32(2.0), np.float16(0.05))
    assert all(type(getattr(tank, f)) is float for f in ("V_full", "C_wall", "UA", "level_min"))
    policy = dc.RefillPolicy(True, True, np.float32(1e-4), np.float16(0.25), np.float32(0.75), np.float16(0.05))
    assert all(type(getattr(policy, f)) is float for f in ("dV_refill", "level_lower", "level_upper", "level_min"))
    plan = dc.MakeupPlan("fill", np.float32(1e-4), np.float16(0.75))
    assert type(plan.rate) is float and type(plan.target_level) is float
    for make, name in [
        (lambda: dc.TankProperties(True, 0.0, 2.0, 0.05), "V_full"),
        (lambda: dc.RefillPolicy(True, True, True, 0.2, 0.8), "dV_refill"),
        (lambda: dc.MakeupPlan("fill", "1e-4"), "rate"),
    ]:
        with pytest.raises(ValueError, match=rf"{name} must be a real number"):
            make()


def test_the_public_residual_normalizes_its_numbers():
    inputs = _inputs(15.0, 15.0)
    a = dc.tank_mass_energy_residual(np.float32(310.0), inputs, np.float16(1000.0))
    b = dc.tank_mass_energy_residual(310.0, inputs, 1000.0)
    assert a == b
    with pytest.raises(ValueError, match=r"Q_source must be a real number"):
        dc.tank_mass_energy_residual(310.0, inputs, True)


def test_the_standalone_refill_decisions_compare_floats():
    """A float16 level of 0.3 is 0.300049, above a 0.3 trigger; compared in float16 the trigger rounded to it."""
    band = dc.RefillPolicy(False, False, 1e-4, 0.3, 0.8)
    level = np.float16(0.3)
    assert dc.determine_tank_refill_flow(band, level, False, False) == (dc.MakeupPlan("none"), False)
    assert dc.determine_tank_refill_flow(band, level, False, False) == dc.determine_tank_refill_flow(
        band, float(level), False, False
    )
    narrow = dc.RefillPolicy(False, False, 1e-4, 0.2, 0.30005)
    assert dc.update_refill_state(narrow, level, True) is True
    for call, name in [
        (lambda: dc.determine_tank_refill_flow(band, True, False, False), "level0"),
        (lambda: dc.update_refill_state(narrow, "0.3", True), "level_end"),
    ]:
        with pytest.raises(ValueError, match=rf"{name} must be a real number"):
            call()


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_the_public_makeup_plan_uses_floats(dtype):
    plan = dc.MakeupPlan("fill", 1.0, 1.0)
    got = plan.inflow(0.0, dtype(0.3), 0.2, 600.0)
    assert type(got) is float and got == plan.inflow(0.0, float(dtype(0.3)), 0.2, 600.0)
    cap = dc.MakeupPlan("none").outflow_capacity(dtype(0.3), 0.05, 0.2, 600.0)
    assert type(cap) is float and cap == dc.MakeupPlan("none").outflow_capacity(float(dtype(0.3)), 0.05, 0.2, 600.0)
    with pytest.raises(ValueError, match=r"dt must be a real number"):
        plan.inflow(0.0, 0.3, 0.2, True)


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_the_standalone_thermostat_compares_floats(dtype):
    """P1: determine_heat_source_on_off(50.01, np.float16(50), 60., False, 0., [(0., 24.)]) returned True."""
    args = (50.01, dtype(50.0), 60.0, False, 0.0, [(0.0, 24.0)])
    assert dc.determine_heat_source_on_off(*args) is False
    assert dc.determine_heat_source_on_off(dtype(59.5), 50.0, dtype(60.0), True, 0.0, [(0.0, 24.0)]) is True
    for bad in (True, "50", None):
        with pytest.raises(ValueError, match=r"must be a real number"):
            dc.determine_heat_source_on_off(50.01, bad, 60.0, False, 0.0, [(0.0, 24.0)])
    with pytest.raises(ValueError, match=r"on_schedule\[0\] start hour must be a real number"):
        dc.determine_heat_source_on_off(40.0, 50.0, 60.0, False, 0.0, [(True, 24.0)])


def test_the_standalone_bypass_check_compares_floats():
    """A float16 makeup of 288 K is 14.85 °C, below a 14.9 °C (288.05 K) bypass while the valve can mix."""
    with pytest.raises(ValueError, match=r"several end temperatures"):
        dc.check_makeup_against_bypass(288.05, np.float16(288.0), 313.15)


def _gas_direct() -> GasBoiler:
    return GasBoiler()


def _hosts() -> list[Any]:
    return [pytest.param(lambda: _boiler(), id="electric"), pytest.param(_gas_direct, id="direct-gas")]


def _run_host(m: Any, period: Any, dt: Any) -> pd.DataFrame:
    try:
        n = max(1, round(float(period) / float(dt)))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        n = 1
    if isinstance(m, GasBoiler):
        return m.analyze_dynamic(period, dt, FULL_DAY, [20.0] * n)
    return m.analyze_dynamic(period, dt, 45.0, FULL_DAY, [20.0] * n)


@pytest.mark.parametrize("make", _hosts())
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_a_numpy_step_does_not_shorten_the_period(make, dtype):
    """P1: 7,201 s with dt_s = np.float16(600) ran 12 rows ending at 7,200 s (7201 % float16(600) is 0.0)."""
    m = make()
    with pytest.raises(ValueError, match=r"divisible"):
        _run_host(m, 7201, dtype(600.0))
    with pytest.raises(ValueError, match=r"divisible"):
        _run_host(m, 7201, 600.0)
    assert getattr(m, "dt", None) is None


@pytest.mark.parametrize("make", _hosts())
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_a_numpy_step_runs_a_whole_day_like_its_float(make, dtype):
    """P1: a valid 86,400 s day failed with dt_s = np.float16(600) (the period overflowed float16)."""
    got = _run_host(make(), 86400, dtype(600.0))
    ref = _run_host(make(), 86400, 600.0)
    pd.testing.assert_frame_equal(got, ref, check_exact=True)
    assert len(got) == 144 and float(got["time [s]"].iloc[-1]) == 86400.0 - 600.0


@pytest.mark.parametrize("make", _hosts())
@pytest.mark.parametrize(
    "period, dt, name",
    [(1, True, "dt_s"), (True, 1, "simulation_period_sec"), (600, "600", "dt_s"), (600, math.nan, "dt_s")],
    ids=["bool-step", "bool-period", "str-step", "nan-step"],
)
def test_the_step_and_period_are_checked_before_arithmetic(make, period, dt, name):
    with pytest.raises(ValueError, match=rf"{name}"):
        _run_host(make(), period, dt)


@pytest.mark.parametrize("make", _hosts())
def test_an_integer_grid_keeps_its_integer_step(make):
    """The exact integer handling of integer grids is kept: the stored step is the int given."""
    m = make()
    _run_host(m, 1200, 600)
    assert type(m.dt) is int and m.dt == 600


def test_the_public_temperature_check_agrees_with_the_configuration_check():
    """P2: lower 50.01 and upper np.float16(50) passed validate_temperatures and failed validate_configuration."""
    m = _boiler()
    m.T_tank_w_lower_bound = 50.01
    m.T_tank_w_upper_bound = np.float16(50.0)
    with pytest.raises(ValueError, match=r"must not exceed"):
        m.validate_temperatures()
    with pytest.raises(ValueError, match=r"must not exceed"):
        m.validate_configuration()


@pytest.mark.parametrize("make", [lambda: _boiler(), lambda: GasBoilerTank(T_sup_w=14.9, T_mix_w_out=45.0)])
def test_the_public_makeup_check_compares_floats(make):
    """P2: mains 14.9 °C and T_tank_w_in_K = np.float16(288) (14.85 °C) passed the public check."""
    m = make()
    m.T_sup_w = 14.9
    m.T_tank_w_in_K = np.float16(288.0)
    with pytest.raises(ValueError, match=r"several end temperatures"):
        m.validate_temperatures()


@pytest.mark.parametrize("value", [True, "90", None, math.nan], ids=repr)
def test_a_live_collector_protection_is_checked_at_every_validation(value):
    """A collector protection changed after construction is checked again, by name, at the next validation."""
    loop = dc.SolarCollectorTankLoop(SolarThermalCollector())
    m = _boiler(subsystems={"stc": loop})
    loop.collector.T_stc_boil = value
    with pytest.raises(ValueError, match=r"T_stc_boil must be"):
        m.validate_configuration()


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_a_live_numpy_collector_protection_is_used_as_its_float(dtype):
    """A NumPy value set after construction is run as its float, on the placed copy; the collector keeps it."""
    loop = dc.SolarCollectorTankLoop(SolarThermalCollector())
    m = _boiler(subsystems={"stc": loop})
    loop.collector.T_stc_boil = dtype(90.0)
    one_step(m, T_init=45.0)
    placed = m._subsystems["stc"].placed
    assert type(placed.T_stc_boil) is float and placed.T_stc_boil == 90.0
    assert type(loop.collector.T_stc_boil) is dtype


# ------------------------------------------- C3 gating coefficients and thresholds

COEFFICIENTS = ["A_stc", "eta0_stc", "a1_stc", "a2_stc", "b0_stc"]


@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0], ids=repr)
@pytest.mark.parametrize("coefficient", COEFFICIENTS)
@pytest.mark.parametrize("when", ["construction", "run"])
def test_collector_coefficients_are_finite_and_in_range(coefficient, value, when):
    """P1: a NaN collector coefficient gave a converged row with 0 W heat and 0 W pump (NaN read as no sun).
    TMHP checks the values when the collector is built; the model checks them again when they are changed."""
    collector = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4)
    if when == "construction":
        setattr(collector, coefficient, value)
        with pytest.raises(ValueError, match=rf"{coefficient} must be"):
            EB_STC_tank(stc=collector, **BASE)
        return
    m = EB_STC_tank(stc=collector, **BASE)
    one_step(m, T_init=45.0)
    pieces = m.pieces
    setattr(collector, coefficient, value)
    with pytest.raises(ValueError, match=rf"{coefficient} must be"):
        one_step(m, T_init=45.0)
    assert m.pieces is pieces


def test_a_zero_loss_efficiency_above_one_is_rejected():
    collector = SolarThermalCollector()
    collector.eta0_stc = 1.5
    with pytest.raises(ValueError, match=r"eta0_stc must be"):
        EB_STC_tank(stc=collector, **BASE)


@pytest.mark.parametrize("name, value", [("A_stc_pipe", 2.0), ("alpha_stc", 0.9), ("h_o_stc", 15.0)])
def test_a_former_lumped_parameter_on_the_collector_is_rejected(name, value):
    """The lumped collector parameters are gone: one set on the collector is named, not ignored."""
    collector = SolarThermalCollector()
    setattr(collector, name, value)
    with pytest.raises(ValueError, match=rf"collector {name} is a parameter of the former lumped collector model"):
        EB_STC_tank(stc=collector, **BASE)


def test_a_collector_performance_that_is_not_finite_is_named(monkeypatch):
    """A collector performance that is not finite (TMHP's method, patched for this test) must not read as a
    collector without sun."""
    calc = SolarThermalCollector.calc_performance

    def calc_performance(self: SolarThermalCollector, *args: Any, **kw: Any) -> dict:
        perf: dict = calc(self, *args, **kw)
        perf["Q_sol_stc"] = math.nan
        return perf

    monkeypatch.setattr(SolarThermalCollector, "calc_performance", calc_performance)
    m = EB_STC_tank(stc=SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4), **BASE)
    with pytest.raises(ValueError, match=r"collector performance Q_sol_stc is not finite"):
        one_step(m, T_init=45.0)


@pytest.mark.parametrize("value", [math.nan, math.inf, -1.0, True, "100", None], ids=repr)
def test_the_firing_threshold_is_finite_and_not_negative(value):
    """P1: with Q_comb_load_threshold = NaN a −1,000 W target fired: E_NG −1,111.111 W, a negative flow and
    −984.947 W destruction, converged; a 50 W target fired below the usual 100 W threshold."""
    m = GasBoiler()
    m.Q_comb_load_threshold = value
    for call in (lambda: m.analyze_steady(20.0, -1000.0), lambda: m.analyze_steady(20.0, 50.0)):
        with pytest.raises(ValueError, match=r"Q_comb_load_threshold"):
            call()
    with pytest.raises(ValueError, match=r"Q_comb_load_threshold"):
        m.analyze_dynamic(3600, 3600, FULL_DAY, [20.0])


def test_a_valid_threshold_still_decides_the_steady_state():
    m = GasBoiler()
    assert m.analyze_steady(20.0, -1000.0)["is_on"] is False
    assert m.analyze_steady(20.0, 50.0)["is_on"] is False
    m.Q_comb_load_threshold = np.float32(10.0)
    assert m.analyze_steady(20.0, 50.0)["is_on"] is True
    assert type(m.Q_comb_load_threshold) is float


# ---------------------------------------------------------------- C4 schedules

NESTED = [
    pytest.param([np.array([np.timedelta64(20, "ns")])], id="nested-timedelta"),
    pytest.param([np.array([np.datetime64(20, "ns")])], id="nested-datetime"),
    pytest.param([[20.0]], id="nested-list"),
    pytest.param([np.array([20.0])], id="nested-array"),
    pytest.param([np.array(20.0)], id="zero-dim-array"),
    pytest.param((20.0, (20.0,)), id="nested-tuple-second"),
]


@pytest.mark.parametrize("values", NESTED)
def test_nested_schedule_elements_are_rejected_before_conversion(values):
    """P1: [np.array([np.timedelta64(20, 'ns')])] ran and reported 20 °C: building the object array had
    turned the element into an integer before it was inspected."""
    index = 1 if isinstance(values, tuple) else 0
    with pytest.raises(ValueError, match=rf"T0_schedule\[{index}\] must be a real number"):
        dc.real_array("T0_schedule", values)
    m = _boiler()
    with pytest.raises(ValueError, match=rf"T0_schedule\[{index}\]"):
        m.analyze_dynamic(600 * len(values), 600, 45.0, [], values)


@pytest.mark.parametrize(
    "values, index",
    [
        (np.ma.array([20.0], mask=True), 0),
        (np.ma.array([20.0, 21.0], mask=[False, True]), 1),
        (np.ma.masked_invalid([20.0, 21.0, np.nan]), 2),
    ],
    ids=["all", "second", "invalid"],
)
def test_masked_schedule_entries_are_rejected(values, index):
    """P1: np.ma.array([20.], mask=True) published 20 °C from the hidden payload."""
    with pytest.raises(ValueError, match=rf"T0_schedule\[{index}\] is masked"):
        dc.real_array("T0_schedule", values)


def test_a_masked_array_without_masked_entries_is_its_data():
    got = dc.real_array("T0_schedule", np.ma.array([20.0, 21.0], mask=[False, False]))
    assert got.dtype == np.float64 and got.tolist() == [20.0, 21.0]


def test_ordinary_numeric_schedules_keep_their_values():
    for values in ([20.0, 21], (20, np.float32(21.0)), np.array([20.0, 21.0]), pd.Series([20.0, 21.0])):
        got = dc.real_array("T0_schedule", values)
        assert got.dtype == np.float64 and got.tolist() == [20.0, 21.0]
    assert dc.real_array("T0_schedule", 20.0).tolist() == [20.0]


DATED = [
    pytest.param(np.array([np.datetime64(20, "ns")]), id="datetime64"),
    pytest.param(np.array([np.timedelta64(20, "ns")]), id="timedelta64"),
    pytest.param(pd.Series(pd.to_datetime([20])), id="datetime-series"),
    pytest.param(pd.Series(pd.to_timedelta([20])), id="timedelta-series"),
]


@pytest.mark.parametrize("values", DATED)
@pytest.mark.parametrize(
    "run",
    [
        pytest.param(lambda v: _boiler().analyze_dynamic(60, 60, 45.0, [], v), id="electric"),
        pytest.param(lambda v: GasBoilerTank().analyze_dynamic(60, 60, 45.0, [], v), id="gas-tank"),
        pytest.param(lambda v: GasBoiler().analyze_dynamic(60, 60, FULL_DAY, v), id="direct-gas"),
        pytest.param(
            lambda v: GasBoiler().analyze_dynamic(60, 60, FULL_DAY, [20.0], heater_capacity_schedule=v),
            id="direct-gas-capacity",
        ),
    ],
)
def test_flat_date_and_time_span_schedules_are_rejected(run, values):
    """P2: removing only dtype kind M from the rejection let a flat datetime64[ns] schedule publish 20 °C."""
    with pytest.raises(ValueError, match=r"must hold real numbers, got dtype"):
        run(values)


STEADY_KEYS = ["T_tank_w [°C]", "T0 [°C]"]


@pytest.mark.parametrize(
    "make", [pytest.param(lambda: _boiler(), id="electric"), pytest.param(GasBoilerTank, id="gas-tank")]
)
def test_tank_snapshots_return_python_floats(make):
    """P2: ignoring the tuple from _check_steady_inputs on the electric host returned float16 and float32."""
    r = make().analyze_steady(np.float16(45.0), np.float32(20.0), np.float32(1000.0))
    assert {k: type(r[k]) for k in STEADY_KEYS} == dict.fromkeys(STEADY_KEYS, float)
    assert r["T0 [°C]"] == 20.0 and r["T_tank_w [°C]"] == 45.0
    assert all(type(v) in (float, bool) for v in r.values()), {k: type(v) for k, v in r.items()}


def test_the_direct_boiler_snapshot_returns_python_floats():
    r = GasBoiler().analyze_steady(np.float16(20.0), np.float32(5000.0))
    scalars = {k: v for k, v in r.items() if not isinstance(v, dict)}
    assert type(r["T0 [°C]"]) is float and type(r["Q_comb_load [W]"]) is float
    assert all(type(v) in (float, bool) for v in scalars.values()), {k: type(v) for k, v in scalars.items()}


# ----------------------------------------------------------------- C5 wording


def test_an_operating_window_error_names_the_window():
    """P3: an invalid second start gave only 'on_schedule: start hour must be a real number, got True'."""
    with pytest.raises(ValueError, match=r"on_schedule\[1\] start hour must be a real number, got True"):
        _boiler(on_schedule={"winter": [(0.0, 1.0), (True, 3.0)]})
    with pytest.raises(ValueError, match=r"on_schedule\[1\] hours must be finite"):
        _boiler(on_schedule={"winter": [(0.0, 1.0), (math.nan, 3.0)]})


def test_a_small_jump_within_the_tolerance_is_accepted():
    """The proof's third qualifier: a jump stops the run only when the returned residual exceeds the
    tolerance.  A no-draw, lossless callback switching from +1e-5 to −1e-5 W at the start temperature steps
    over zero and is accepted at about −0.036 J, inside the 0.266 J tolerance."""
    base = _inputs(15.0, 15.0, dV_mix_req=0.0)
    start = base.T_start_K
    jump = replace(base, sub_states={"small": {"Q_contribution": lambda T, dV: 1e-5 if start > T else -1e-5}})
    state = dc.solve_tank_step(jump, 0.0)
    assert abs(state.r_energy + 0.036028) <= 1e-5
    tol = 1e-9 * jump.tank.heat_capacity(1.0) * start + 1e-6
    assert abs(state.r_energy) <= tol and tol == pytest.approx(0.266, abs=1e-3)


# ------------------------------------------- R accepted numbers after a rejection


class _PlainCollector:
    """A duck-typed collector: it has the fields but is no TMHP collector."""

    dV_stc_w = 1e-4
    E_stc_pump = 50.0
    preheat_start_hour = 0.0
    preheat_end_hour = 24.0
    calc_performance = SolarThermalCollector.calc_performance


def test_a_duck_typed_collector_is_rejected():
    """The collector must be TMHP's SolarThermalCollector: its sky model and controller fields are read from it."""
    with pytest.raises(TypeError, match=r"SolarThermalCollector"):
        EB_STC_tank(stc=_PlainCollector(), **BASE)


def test_a_numpy_collector_number_is_converted_on_the_checked_copy_only():
    """The adapter computes with the float of a NumPy number (an ``int`` is kept); the collector is unchanged."""
    collector = SolarThermalCollector(dV_stc_w=np.float32(1e-4), E_stc_pump=50)
    one_step(EB_STC_tank(stc=collector, **BASE), T_init=45.0)
    checked = dc.SolarCollectorTankLoop(collector).checked
    assert type(checked.dV_stc_w) is float and checked.dV_stc_w == float(np.float32(1e-4))
    assert type(checked.E_stc_pump) is int
    assert type(collector.dV_stc_w) is np.float32 and type(collector.E_stc_pump) is int


def test_a_rejected_configuration_keeps_every_value():
    """A rejected configuration may leave a number it had accepted converted to the Python float of the
    same value; no value changes."""
    collector = SolarThermalCollector(dV_stc_w=np.float32(1e-4), E_stc_pump=np.float32(50.0))
    lamp = UVLamp(lamp_watts=np.float32(100.0), period_sec=HOUR, exposure_sec=600.0, num_switching=1)
    lamp.lamp_watts = np.float32(-100.0)
    with pytest.raises(ValueError, match=r"lamp_watts"):
        EB_STC_tank(stc=collector, subsystems={"uv": lamp}, **BASE)
    assert collector.dV_stc_w == float(np.float32(1e-4)) and collector.E_stc_pump == 50.0
    assert type(collector.dV_stc_w) in (np.float32, float) and type(lamp.lamp_watts) is np.float32
    m = _boiler()
    m.heater_capacity = np.float32(2000.0)
    m.UA_tank = -1.0
    with pytest.raises(ValueError, match=r"UA_tank"):
        m.validate_configuration()
    assert m.heater_capacity == 2000.0 and m.UA_tank == -1.0


def test_the_journal_is_gone():
    for name in ("restored_on_failure", "set_restorable", "_STORE_JOURNAL", "_ABSENT"):
        assert not hasattr(dc, name)


# ------------------------------------------- follow-up: gaps found after the fixes


@pytest.mark.parametrize("term", ["X_tot_add", "X_in_tank_add"])
def test_a_nullable_float_ledger_term_publishes_float64(term):
    """Summing the declared Series as given kept the pandas Float64 dtype in X_tot and Xc_tank."""
    frames = [
        _boiler(
            subsystems={"meter": _Ledger(1.0, term, lambda df, d=d: pd.Series(-0.5, index=df.index, dtype=d))}
        ).analyze_dynamic(600, 600, 45.0, FULL_DAY, [20.0])
        for d in ("Float64", "float64")
    ]
    for col in ("X_tot [W]", "Xc_tank [W]"):
        assert frames[0][col].dtype == np.float64, (col, frames[0][col].dtype)
        assert frames[0][col].tolist() == frames[1][col].tolist()


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: dc.real_array("T0_schedule", pd.DataFrame({20.0: [5.0, 6.0]})), id="real_array"),
        pytest.param(
            lambda: (
                _boiler().analyze_dynamic(1200, 600, 45.0, [], pd.DataFrame({20.0: [5.0, 6.0]}))["T0 [°C]"].to_numpy()
            ),
            id="model",
        ),
    ],
)
def test_a_one_column_frame_schedule_is_read_by_its_values(make):
    """A DataFrame was iterated as a Python sequence: its column label 20.0 became the schedule."""
    assert np.asarray(make(), dtype=float).tolist() == [5.0, 6.0]


@pytest.mark.parametrize("values", [{20.0: 5.0}, pd.Series([5.0]).to_dict()], ids=["float-key", "index-key"])
def test_a_mapping_schedule_is_rejected(values):
    """Iterating a mapping yields its keys, which are not a schedule."""
    with pytest.raises(ValueError, match=r"T0_schedule must be a sequence or array of numbers, not a mapping"):
        dc.real_array("T0_schedule", values)


def test_a_battery_given_integer_bounds_publishes_a_float_state():
    """With SOC_min = SOC_init = 0 (ints, kept as given on the device) the state column was int64."""
    m = pv_model(ess=EnergyStorageSystem(SOC_min=0, SOC_init=0, SOC_max=1))
    df = m.analyze_dynamic(3 * HOUR, 600, 45.0, FULL_DAY, [5.0] * 18)
    assert df["SOC_ess [-]"].dtype == np.float64 and (df["SOC_ess [-]"] == 0.0).all()
    assert type(m.ess.SOC_init) is int and type(m.ess.SOC_min) is int


@pytest.mark.parametrize("T", [40.0, 55.0, 70.0], ids=["on", "between", "off"])
def test_the_thermostat_checks_its_hour_and_windows_in_every_state(T):
    """With the tank above the upper bound the hour and windows were never read: True and a text hour passed."""
    for hour, windows in ((True, [(0.0, 24.0)]), ("3", [(0.0, 24.0)]), (3.0, [(True, 24.0)]), (3.0, [(1.0,)])):
        with pytest.raises(ValueError, match=r"hour|on_schedule\[0\]"):
            dc.determine_heat_source_on_off(T, 50.0, 60.0, False, hour, windows)


@pytest.mark.parametrize("dt", [0.0, -600.0, math.nan, math.inf], ids=repr)
def test_the_step_inputs_and_plan_need_a_positive_finite_width(dt):
    """dt = 0 divided by zero in the plan and the standalone solver (an unnamed ZeroDivisionError)."""
    with pytest.raises(ValueError, match=r"dt must be finite and positive"):
        _inputs(35.0, 35.0, dt=dt)
    plan = dc.MakeupPlan("fill", target_level=1.0, rate=1e-3)
    with pytest.raises(ValueError, match=r"dt must be finite and positive"):
        plan.inflow(0.0, 0.5, 0.2, dt)
    with pytest.raises(ValueError, match=r"dt must be finite and positive"):
        plan.outflow_capacity(0.5, 0.1, 0.2, dt)


def _stc() -> EB_STC_tank:
    return EB_STC_tank(stc=SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4), **BASE)


def _note_performance(monkeypatch: pytest.MonkeyPatch, drop: str | None = None) -> None:
    """Make TMHP's collector add metadata and an unread NaN to its performance, or drop a key it must report.

    TMHP's method is patched for one test: the models take TMHP's own class
    only.
    """
    calc = SolarThermalCollector.calc_performance

    def calc_performance(self: SolarThermalCollector, *args: Any, **kw: Any) -> dict:
        perf: dict = calc(self, *args, **kw)
        perf.update(note="catalog 2024", ksi_stc=math.nan)
        if drop:
            del perf[drop]
        return perf

    monkeypatch.setattr(SolarThermalCollector, "calc_performance", calc_performance)


def test_collector_metadata_the_adapter_does_not_read_is_left_alone(monkeypatch):
    """Every performance value was checked, so a text note or an unread NaN stopped a valid run."""
    reference = one_step(_stc(), T_init=45.0)
    _note_performance(monkeypatch)
    assert one_step(_stc(), T_init=45.0).equals(reference)


def test_a_collector_performance_without_a_read_value_is_named(monkeypatch):
    _note_performance(monkeypatch, drop="T_stc_K")
    with pytest.raises(ValueError, match=r"collector performance lacks T_stc_K"):
        one_step(_stc(), T_init=45.0)


HUGE = 10**400


def test_an_integer_beyond_the_float_range_is_a_named_error():
    """10**400 raised an unnamed OverflowError from math.isfinite or float()."""
    with pytest.raises(ValueError, match=r"subsystem 'load' returned Q_contribution"):
        _run_load(Q_contribution=HUGE)()
    with pytest.raises(ValueError, match=r"subsystem 'meter' declares its X_tot_add"):
        one_step(_boiler(subsystems={"meter": _Ledger(1.0, "X_tot_add", HUGE)}), T_init=45.0)
    with pytest.raises(ValueError, match=r"subsystem 'clock' returned a breakpoint"):
        one_step(_boiler(subsystems={"clock": _Breaks([HUGE])}), T_init=45.0, dt=600)
    with pytest.raises(ValueError, match=r"x must be a real number within the float range"):
        dc.real_number("x", HUGE)
    for values in ([20.0, HUGE], np.array([20.0, HUGE], dtype=object)):
        with pytest.raises(ValueError, match=r"T0_schedule\[1\] must be a real number within the float range"):
            dc.real_array("T0_schedule", values)


@pytest.mark.parametrize("instants", [None, 300.0, "300", b"600"], ids=repr)
def test_device_breakpoints_must_be_a_collection_of_instants(instants):
    """None or a bare number raised an unnamed TypeError; a text was read character by character.

    Bytes iterate as integers: ``b"600"`` would be read as instants 54, 48 and
    48 s and accepted, so text and bytes are refused as a whole.
    """
    with pytest.raises(ValueError, match=r"subsystem 'clock' returned breakpoints = .*it must return a collection"):
        one_step(_boiler(subsystems={"clock": _Breaks(instants)}), T_init=45.0, dt=600)


def test_the_first_offending_window_is_named():
    """A NaN first window and a Boolean second window named the second (types were checked for all first)."""
    with pytest.raises(ValueError, match=r"on_schedule\[0\] hours must be finite"):
        _boiler(on_schedule={"winter": [(math.nan, 1.0), (True, 3.0)]})
