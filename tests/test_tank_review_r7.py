"""Regression contracts for the seventh review of the storage-tank engine (PR #20).

W1 a NumPy thermostat bound is used as its Python float: a float16 or float32
lower bound does not switch a source on 0.01 K above it, and a float32 upper
bound ends the cut-off step at the bound; W2 a NumPy rating is used as its
Python float in the control and the solver, and the published step closes an
independent float64 energy balance; W3 setters, schedules and device ratings
check the value as given before any conversion; W4 NumPy time spans are no
real numbers; W5 witnesses for the mutations that survived the seventh review.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest
from tank_checks import RHO_C
from test_tank_review_fixes import one_step
from test_tank_review_r6 import FULL_DAY, HOUR, _boiler, _Declares
from test_tank_solar_pv import BASE, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import (
    EnergyStorageSystem,
    PhotovoltaicSystem,
    SolarThermalCollector,
    UVLamp,
)

NUMPY_FLOATS = [np.float16, np.float32]
SOURCE = {"electric": "E_heater [W]", "gas": "Q_comb_w [W]"}


def _model(kind: str, *, lower: Any = 50.0, upper: Any = 60.0, power: Any = 3000.0, **kw):
    """Electric or gas tank boiler with a 50/60 °C thermostat and a 3 kW source."""
    if kind == "gas":
        return GasBoilerTank(T_tank_w_lower_bound=lower, T_tank_w_upper_bound=upper, burner_capacity=power, **kw)
    return _boiler(T_tank_w_lower_bound_C=lower, T_tank_w_upper_bound_C=upper, heater_capacity=power, **kw)


def _run(model, start: float, dt: int, draw=(), T0: float = 20.0) -> pd.DataFrame:
    return model.analyze_dynamic(dt, dt, start, list(draw), [T0])


def _residual_J(model, row: pd.Series, start_C: float, dt: float, kind: str, T0: float = 20.0) -> float:
    """Energy balance of a published always-full step, from its columns alone, in float64 [J].

    ``C (T_end − T_start) − dt [Q_source − UA (T_end − T0) + ρc dV_out (T_in − T_end)]``: the makeup
    replaces the withdrawal, so the flow terms reduce to the inlet's rise to the end temperature.
    """
    C = model.C_tank_wall + RHO_C * model.V_tank_full
    T = float(row["T_tank_w [°C]"])
    dV = float(row["dV_tank_w_out [m3/s]"])
    flow = RHO_C * dV * (float(row["T_tank_w_in [°C]"]) - T) if dV > 0 else 0.0
    heat = float(row[SOURCE[kind]]) - model.UA_tank * (T - T0) + flow
    residual: float = C * (T - start_C) - dt * heat
    return residual


def _tolerance_J(model, start_C: float) -> float:
    """The engine's acceptance bound ``1e-9 C T_start + 1e-6`` J, recomputed here."""
    tolerance: float = 1e-9 * (model.C_tank_wall + RHO_C * model.V_tank_full) * (start_C + 273.15) + 1e-6
    return tolerance


# --------------------------------------------- W1 NumPy thermostat bounds


@pytest.mark.parametrize("kind", ["electric", "gas"])
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("start", [50.01, 50.000001])
@pytest.mark.parametrize("when", ["construction", "attribute"])
def test_a_numpy_lower_bound_keeps_the_source_off_just_above_it(kind, dtype, start, when):
    """P1: a float16 lower bound 50 switched a 3 kW source on at 50.01 °C (1.8 MJ: electric 52.113993
    instead of 49.967047 °C, gas 54.265121 instead of 49.990556 °C); float32 did so at 50.000001 °C."""
    reference = _run(_model(kind), start, 600)
    if when == "construction":
        m = _model(kind, lower=dtype(50.0))
    else:
        m = _model(kind)
        m.T_tank_w_lower_bound = dtype(50.0)
    got = _run(m, start, 600)
    pd.testing.assert_frame_equal(got, reference, check_exact=True)
    r = got.iloc[0]
    assert r[SOURCE[kind]] == 0.0 and r["T_tank_w [°C]"] < start
    assert type(m.T_tank_w_lower_bound) is float and m.T_tank_w_lower_bound == 50.0
    assert abs(_residual_J(m, r, start, 600, kind)) <= _tolerance_J(m, start)


@pytest.mark.parametrize(
    "kind, source_W", [("electric", 2638.1111111111113), ("gas", 1304.0362658967088)], ids=["electric", "gas"]
)
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
@pytest.mark.parametrize("when", ["construction", "attribute"])
def test_a_numpy_upper_bound_ends_the_cutoff_step_at_the_bound(kind, source_W, dtype, when):
    """P1: from 49 °C for an hour a float32 upper bound 60 raised the cutoff postcondition error
    (333.150019 K against 333.149994 K); the Python float ends at 60 °C with 2,638.111111 W
    (electric) or 1,304.036266 W (gas).  A float16 bound failed the same way."""
    if when == "construction":
        m = _model(kind, upper=dtype(60.0))
    else:
        m = _model(kind)
        m.T_tank_w_upper_bound = dtype(60.0)
    got = _run(m, 49.0, HOUR)
    pd.testing.assert_frame_equal(got, _run(_model(kind), 49.0, HOUR), check_exact=True)
    r = got.iloc[0]
    assert r["T_tank_w [°C]"] == 60.0 and r[SOURCE[kind]] == pytest.approx(source_W, rel=1e-12)
    assert abs(_residual_J(m, r, 49.0, HOUR, kind)) <= _tolerance_J(m, 49.0)


# ------------------------------------------------------- W2 NumPy ratings


@pytest.mark.parametrize("kind", ["electric", "gas"])
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
@pytest.mark.parametrize(
    "case, start, dt, draw",
    [
        ("no-draw", 40.0, 600, ()),
        ("full-draw", 40.0, HOUR, FULL_DAY),
        ("full-draw-2h", 40.0, 2 * HOUR, FULL_DAY),
        ("cutoff", 49.0, HOUR, ()),
    ],
)
@pytest.mark.parametrize("when", ["construction", "attribute"])
def test_a_numpy_capacity_is_used_as_its_float(kind, dtype, case, start, dt, draw, when):
    """P2: np.float32(3000) solved the full-draw hour to 28.50962821 °C with a reported residual of 0 J,
    but the published columns gave −0.612445 J (tolerance 0.26218 J); np.float16(3000) overflowed to
    NaN in Brent.  The source rate is the stored float, so the published step closes in float64."""
    extra = {"dV_mix_w_out_max": 1e-4, "T_sup_w": 15.0} if kind == "gas" else {}
    if when == "construction":
        m = _model(kind, power=dtype(3000.0), **extra)
    else:
        m = _model(kind, **extra)
        if kind == "gas":
            m.burner_capacity = dtype(3000.0)
        else:
            m.heater_capacity = dtype(3000.0)
    got = _run(m, start, dt, draw)
    pd.testing.assert_frame_equal(got, _run(_model(kind, **extra), start, dt, draw), check_exact=True)
    r = got.iloc[0]
    assert r["solver_converged [-]"] and math.isfinite(r["T_tank_w [°C]"])
    assert abs(_residual_J(m, r, start, dt, kind)) <= _tolerance_J(m, start)
    if case != "cutoff":
        assert r[SOURCE[kind]] == 3000.0


def test_the_reviewer_full_draw_hour_closes_in_float64():
    """The P2 witness: 837200 (T − 40) − 3600 [3000 − 2 (T − 20) − 418.6 (T − 15)] from the published T."""
    r = _run(_boiler(heater_capacity=np.float32(3000.0)), 40.0, HOUR, FULL_DAY).iloc[0]
    T = float(r["T_tank_w [°C]"])
    assert abs(T - 28.50962847) <= 1e-8
    residual = 837200 * (T - 40) - 3600 * (3000 - 2 * (T - 20) - 418.6 * (T - 15))
    assert abs(residual) <= 1e-6


@pytest.mark.parametrize(
    "make, attr",
    [
        (lambda: _boiler(), "V_tank_full"),
        (lambda: _boiler(), "UA_tank"),
        (lambda: _boiler(), "dV_mix_w_out_max"),
        (lambda: _boiler(), "T_mix_w_out_K"),
        (lambda: GasBoilerTank(), "eta_comb"),
        (lambda: GasBoilerTank(), "T_exh"),
        (lambda: pv_model(), "eta_inv"),
        (lambda: pv_model(), "T_inv_K"),
    ],
)
def test_every_model_number_is_stored_as_a_python_float(make, attr):
    """A NumPy value of an attribute is checked as given and replaced by its Python float at the next call."""
    m = make()
    value = getattr(m, attr)
    setattr(m, attr, np.float32(value))
    m.validate_configuration()
    assert type(getattr(m, attr)) is float and getattr(m, attr) == float(np.float32(value))


def test_a_rejected_number_leaves_every_attribute_as_it_was():
    m = _boiler()
    m.heater_capacity = np.float32(2000.0)
    m.T_sup_w = "15"
    with pytest.raises(ValueError, match="T_sup_w_C must be a real number"):
        m.validate_configuration()
    assert type(m.heater_capacity) is np.float32 and m.T_sup_w == "15"


def _numpy_model(kind: str, **kw):
    """A model whose thermostat bounds and source are float32, with ``kw`` changed after construction."""
    m = _model(kind, lower=np.float32(50.0), upper=np.float32(60.0), power=np.float32(3000.0))
    for attr in ("T_tank_w_lower_bound", "T_tank_w_upper_bound", "UA_tank"):
        setattr(m, attr, np.float32(getattr(m, attr)))
    for attr, value in kw.items():
        setattr(m, attr, value)
    return m


@pytest.mark.parametrize("kind", ["electric", "gas"])
@pytest.mark.parametrize(
    "change, message",
    [
        ({"T_tank_w_lower_bound": np.float32(65.0)}, "lower"),
        ({"dV_mix_w_out_max": np.float32(-1.0)}, "dV_mix_w_out_max"),
        ({"UA_tank": np.float32(np.nan)}, "UA"),
    ],
    ids=["bounds-reversed", "negative-flow", "nan-UA"],
)
def test_a_range_failure_leaves_every_number_as_it_was(kind, change, message):
    """The numbers are stored as floats before the range checks run; a failing range check put back nothing,
    so the model's NumPy numbers came back as Python floats although the configuration was rejected."""
    m = _numpy_model(kind, **change)
    before = {a: (type(v), v) for a, v in vars(m).items() if isinstance(v, np.floating)}
    with pytest.raises(ValueError, match=message):
        m.validate_configuration()
    after = {a: (type(getattr(m, a)), getattr(m, a)) for a in before}
    assert {a: t for a, (t, _) in after.items()} == {a: t for a, (t, _) in before.items()}
    assert all(type(getattr(m, a)) is not float for a in before)


def test_a_failing_device_leaves_the_devices_checked_before_it_as_they_were():
    """PV numbers are stored before the battery is checked: a battery out of range must not leave the PV
    converted."""
    pv = PhotovoltaicSystem(**{k: np.float32(v) for k, v in PV_NUMBERS.items()})
    ess = EnergyStorageSystem(SOC_min=0.5, SOC_init=np.float32(0.25), SOC_max=0.9)
    with pytest.raises(ValueError, match="SOC_init"):
        EB_PV_ESS(pv=pv, ess=ess, **_kw())
    assert all(type(getattr(pv, k)) is np.float32 for k in PV_NUMBERS)
    assert type(ess.SOC_init) is np.float32


def test_a_failing_lamp_leaves_the_collector_as_it_was():
    """The collector's numbers are stored before the lamp is checked."""
    stc = SolarThermalCollector(
        preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=np.float32(1e-4), E_stc_pump=np.float32(50.0)
    )
    lamp = UVLamp(lamp_watts=np.float32(-100.0), period_sec=HOUR, exposure_sec=600.0, num_switching=1)
    with pytest.raises(ValueError, match="lamp_watts"):
        EB_STC_tank(stc=stc, subsystems={"uv": lamp}, **_kw())
    assert type(stc.dV_stc_w) is np.float32 and type(stc.E_stc_pump) is np.float32
    assert type(lamp.lamp_watts) is np.float32


def test_a_failing_configuration_keeps_a_lamp_adapters_last_accepted_schedule():
    """An adapter given by the user is re-checked at every configuration check and rebuilds its switching
    schedule; when a later device fails, the adapter must keep the schedule of the accepted configuration."""
    lamp = UVLamp(lamp_watts=100.0, period_sec=HOUR, exposure_sec=600.0, num_switching=1)
    adapter = dc.UVLampAdapter(lamp)
    m = EB_STC_tank(stc=SolarThermalCollector(), subsystems={"uv": adapter}, **_kw())
    accepted = adapter._schedule
    lamp.lamp_watts = np.float32(200.0)
    m.subsystems = {"uv": adapter, "bad": UVLamp(lamp_watts=-1.0, period_sec=HOUR, exposure_sec=600.0)}
    with pytest.raises(ValueError, match="lamp_watts"):
        m.validate_configuration()
    assert adapter._schedule is accepted
    assert type(lamp.lamp_watts) is np.float32


def test_an_adapter_built_from_a_bad_lamp_leaves_the_lamp_as_it_was():
    """Outside a model's check (an adapter built directly) nothing is put back: the lamp's numbers must be
    range-checked before any is stored."""
    lamp = UVLamp(lamp_watts=-1.0, period_sec=np.float32(HOUR), exposure_sec=np.float32(600.0), num_switching=1)
    with pytest.raises(ValueError, match="lamp_watts"):
        dc.UVLampAdapter(lamp)
    assert type(lamp.period_sec) is np.float32 and type(lamp.exposure_sec) is np.float32


def test_restored_on_failure_puts_back_changed_attributes_and_removes_created_ones():
    class Owner:
        kept = 1.0

    owner = Owner()
    owner.changed = np.float32(2.0)
    with pytest.raises(RuntimeError), dc.restored_on_failure():
        dc.set_restorable(owner, "changed", 2.0)
        dc.set_restorable(owner, "changed", 3.0)
        dc.set_restorable(owner, "created", 4.0)
        raise RuntimeError
    assert type(owner.changed) is np.float32 and owner.changed == 2.0
    assert not hasattr(owner, "created")
    with dc.restored_on_failure():
        dc.set_restorable(owner, "created", 4.0)
    assert owner.created == 4.0


def test_a_failed_assignment_is_not_recorded_and_the_earlier_ones_are_put_back():
    """Recording before assigning left a journal entry for an attribute a ``__slots__`` object cannot hold;
    undoing it raised, and the earlier change (x = 2) was never put back."""

    class Slotted:
        __slots__ = ("x",)

    owner = Slotted()
    owner.x = 1
    with pytest.raises(AttributeError, match="'Slotted' object has no attribute 'y'") as err, dc.restored_on_failure():
        dc.set_restorable(owner, "x", 2)
        dc.set_restorable(owner, "y", 3)
    assert owner.x == 1
    # the failed assignment left nothing to undo, so no undo failed either
    assert not getattr(err.value, "__notes__", [])


def test_undoing_goes_on_past_an_entry_that_cannot_be_undone():
    class Once:
        """Accepts one assignment of ``p``, then refuses any other."""

        def __init__(self) -> None:
            self._p = 0.0
            self.sets = 0

        @property
        def p(self) -> float:
            return self._p

        @p.setter
        def p(self, value: float) -> None:
            if self.sets:
                raise TypeError("p is frozen")
            self.sets += 1
            self._p = value

    first, frozen = Once(), Once()
    first.x = 1.0  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="rejected") as err, dc.restored_on_failure():
        dc.set_restorable(first, "x", 2.0)
        dc.set_restorable(frozen, "p", 5.0)
        raise ValueError("rejected")
    assert first.x == 1.0  # type: ignore[attr-defined]
    assert frozen.p == 5.0
    notes = getattr(err.value, "__notes__", None)
    if hasattr(err.value, "add_note"):
        assert notes == ["could not put back Once.p: TypeError('p is frozen')"]


def test_outside_a_restoring_block_the_old_value_is_not_read():
    class Unreadable:
        """``p`` can be set but reading it fails until it has been set."""

        def __init__(self) -> None:
            self.reads = 0

        @property
        def p(self) -> float:
            self.reads += 1
            raise RuntimeError("p is not ready")

        @p.setter
        def p(self, value: float) -> None:
            self._p = value

    u = Unreadable()
    dc.set_restorable(u, "p", 3.0)
    assert u._p == 3.0
    assert u.reads == 0


def test_a_direct_boiler_range_failure_leaves_its_numbers_as_they_were():
    g = GasBoiler()
    g.T_sup_w, g.eta_comb = np.float32(10.0), np.float32(1.5)
    with pytest.raises(ValueError, match="eta_comb"):
        g.validate_configuration()
    assert type(g.T_sup_w) is np.float32 and type(g.eta_comb) is np.float32


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_numpy_collector_and_lamp_ratings_are_used_as_their_floats(dtype):
    """The TMHP collector computes its outlet with its own E_stc_pump: the adapter stores the float there."""

    def collector(**kw):
        return SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4, **kw)

    def lamp(watts):
        return UVLamp(lamp_watts=watts, period_sec=HOUR, exposure_sec=600.0, num_switching=1)

    pump, rated = collector(E_stc_pump=dtype(50.0), A_stc_pipe=dtype(2.0)), collector()
    uv = lamp(dtype(100.0))
    m = EB_STC_tank(stc=pump, subsystems={"uv": uv}, **_kw())
    ref = EB_STC_tank(stc=rated, subsystems={"uv": lamp(100.0)}, **_kw())
    pd.testing.assert_series_equal(one_step(m, T_init=45.0), one_step(ref, T_init=45.0), check_exact=True)
    assert type(pump.E_stc_pump) is float and type(pump.A_stc_pipe) is float
    assert type(uv.lamp_watts) is float and type(uv.exposure_sec) is float


PV_NUMBERS = {"A_pv": 5.0, "eta_pv": 0.15, "alp_pv": 0.9, "beta_pv": 0.0045, "eta_ctrl": 0.95}
ESS_NUMBERS = {"C_ess_max": 6.0e4, "eta_ess_chg": 0.9, "eta_ess_dis": 0.9, "SOC_min": 0.1, "SOC_init": 0.5}


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_numpy_pv_and_battery_numbers_are_stored_as_their_floats(dtype):
    """The TMHP PV and battery compute with their own attributes: the model stores each checked number
    back as a Python float, so a NumPy rating gives the result of its float value.  (The capacity is
    60 kJ because float16 holds no value above 65,504.)"""

    def devices(cast):
        return (
            PhotovoltaicSystem(**{k: cast(v) for k, v in PV_NUMBERS.items()}),
            EnergyStorageSystem(**{k: cast(v) for k, v in ESS_NUMBERS.items()}),
        )

    pv, ess = devices(dtype)
    m = EB_PV_ESS(pv=pv, ess=ess, **_kw())
    ref_pv, ref_ess = devices(lambda v: float(dtype(v)))
    ref = EB_PV_ESS(pv=ref_pv, ess=ref_ess, **_kw())
    pd.testing.assert_series_equal(one_step(m, T_init=45.0), one_step(ref, T_init=45.0), check_exact=True)
    assert all(type(getattr(pv, k)) is float for k in PV_NUMBERS)
    assert all(type(getattr(ess, k)) is float for k in ESS_NUMBERS)


def _kw() -> dict:
    return dict(BASE)


# ------------------------------------- W3 values checked before conversion

NON_REAL = [True, np.bool_(True), "310", None, complex(300.0, 0.0), np.timedelta64(300, "s")]


@pytest.mark.parametrize("value", NON_REAL, ids=repr)
@pytest.mark.parametrize(
    "make, attr",
    [
        (lambda: _boiler(), "T_sup_w_K"),
        (lambda: GasBoilerTank(), "T_sup_w_K"),
        (lambda: GasBoilerTank(), "T_mix_w_out_K"),
        (lambda: GasBoilerTank(), "T_tank_w_in_K"),
    ],
)
def test_kelvin_setters_check_the_value_before_converting_it(make, attr, value):
    """P2: T_sup_w_K = True ran with mains −272.15 °C; a string or None leaked an unnamed TypeError."""
    m = make()
    before = (m.T_sup_w, getattr(m, "T_mix_w_out", None), m.T_tank_w_in_K)
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        setattr(m, attr, value)
    assert (m.T_sup_w, getattr(m, "T_mix_w_out", None), m.T_tank_w_in_K) == before


@pytest.mark.parametrize("value", [True, "310"], ids=repr)
@pytest.mark.parametrize(
    "make, attr, name",
    [
        (lambda: _boiler(), "T_tank_w_in_K", "T_tank_w_in_C"),
        (lambda: _boiler(), "T_mix_w_out_K", "T_mix_w_out_C"),
        (lambda: pv_model(), "T_inv_K", "T_inv_K"),
    ],
)
def test_validate_temperatures_checks_the_type_when_called_directly(make, attr, name, value):
    """The public temperature check does not rely on validate_configuration having stored floats first:
    a plain kelvin attribute set to True must not pass as 1 K."""
    m = make()
    setattr(m, attr, value)
    with pytest.raises(ValueError, match=rf"{name} must be a real number"):
        m.validate_temperatures()


def test_kelvin_setters_store_python_floats():
    m, g = _boiler(), GasBoilerTank()
    m.T_sup_w_K = np.float32(290.0)
    g.T_mix_w_out_K = np.float16(320.0)
    g.T_tank_w_in_K = np.float32(285.0)
    assert type(m.T_sup_w) is float and type(g.T_mix_w_out) is float and type(g.T_tank_w_in_K) is float


ELEMENT = r"\[{}\] must be a real number"
WHOLE = r" must hold real numbers"
SCHEDULE_VALUES = [
    ([True], ELEMENT.format(0)),
    ([20.0, True], ELEMENT.format(1)),
    ([20.0, "20"], ELEMENT.format(1)),
    ("20", ELEMENT.format(0)),
    ([20.0, np.timedelta64(2, "ns")], ELEMENT.format(1)),
    (np.array([20.0, None], dtype=object), ELEMENT.format(1)),
    (np.array([True]), WHOLE),
    (np.array([complex(20.0, np.nan)]), WHOLE),
    (np.array([np.timedelta64(2, "s")]), WHOLE),
    (np.array(["20"]), WHOLE),
]


@pytest.mark.parametrize("values, message", SCHEDULE_VALUES, ids=lambda v: repr(v)[:30])
@pytest.mark.parametrize("schedule", ["T0_schedule", "T_sup_w_schedule", "I_DN_schedule", "I_dH_schedule"])
def test_schedules_are_checked_element_by_element_before_the_cast(schedule, values, message):
    """P2: [True] ran as 1 °C, '20' as 20 °C, and complex(20, NaN) published 20 °C (imaginary part dropped)."""
    n = np.asarray(values, dtype=object).size
    kw: dict = {"T0_schedule": [20.0] * n, "I_DN_schedule": [0.0] * n, schedule: values}
    T0 = kw.pop("T0_schedule")
    m = pv_model()
    with pytest.raises(ValueError, match=schedule + message):
        m.analyze_dynamic(n * 600, 600, 45.0, FULL_DAY, T0, **kw)
    assert m.pieces is None


def test_numeric_schedules_of_numpy_and_python_numbers_are_accepted():
    m = _boiler()
    a = m.analyze_dynamic(1200, 600, 45.0, FULL_DAY, [20.0, np.float32(21.0)], T_sup_w_schedule=(15, 15.0))
    b = m.analyze_dynamic(1200, 600, 45.0, FULL_DAY, np.array([20.0, 21.0]), T_sup_w_schedule=np.array([15.0, 15.0]))
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("value", [True, "0.5", None], ids=repr)
def test_draw_fractions_and_hour_windows_are_checked_before_conversion(value):
    with pytest.raises(ValueError, match=r"dhw_usage_schedule\[0\] fraction must be a real number"):
        _boiler().analyze_dynamic(600, 600, 45.0, [("00:00", "24:00", value)], [20.0])
    with pytest.raises(ValueError, match=r"on_schedule: start hour must be a real number"):
        _boiler(on_schedule={"winter": [(value, 24.0)]})


@pytest.mark.parametrize("value", NON_REAL, ids=repr)
@pytest.mark.parametrize("when", ["construction", "run"])
@pytest.mark.parametrize(
    "device, attr",
    [
        ("model", "T_stc_w_max_C"),
        ("collector", "E_stc_pump"),
        ("collector", "dV_stc_w"),
        ("collector", "A_stc_pipe"),
        ("lamp", "lamp_watts"),
        ("lamp", "exposure_sec"),
        ("lamp", "period_sec"),
    ],
)
def test_device_ratings_are_named_when_not_real(device, attr, value, when):
    """P2: T_stc_w_max_C, E_stc_pump and lamp_watts accepted True and '90' and leaked TypeError for None."""
    collector = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4)
    lamp = UVLamp(lamp_watts=100.0, period_sec=HOUR, exposure_sec=600.0, num_switching=1)
    target = {"collector": collector, "lamp": lamp}.get(device)

    def build():
        return EB_STC_tank(stc=collector, subsystems={"uv": lamp}, **_kw())

    if when == "construction":
        if target is None:
            with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
                EB_STC_tank(stc=collector, T_stc_w_max_C=value, **_kw())
            return
        setattr(target, attr, value)
        with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
            build()
        return
    m = build()
    one_step(m, T_init=45.0)
    pieces = m.pieces
    setattr(target if target is not None else m, attr, value)
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        one_step(m, T_init=45.0)
    assert m.pieces is pieces


@pytest.mark.parametrize("attr", ["V_tank_full", "UA_tank", "tank_level_min", "dV_mix_w_out_max", "C_tank_wall"])
@pytest.mark.parametrize("value", [True, "0.2", np.timedelta64(1, "s")], ids=repr)
def test_tank_numbers_are_named_when_not_real(attr, value):
    m = _boiler()
    setattr(m, attr, value)
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        m.analyze_steady(45.0, 20.0, 1000.0)


@pytest.mark.parametrize("value", NON_REAL, ids=repr)
def test_initial_level_is_named_when_not_real(value):
    with pytest.raises(ValueError, match=r"tank_level_init must be a real number"):
        _boiler().analyze_dynamic(600, 600, 45.0, FULL_DAY, [20.0], tank_level_init=value)


# --------------------------------------------- direct GasBoiler, same rule

DIRECT_RUN = (3600, 3600, [("00:00", "24:00", 1.0)], [20.0])


@pytest.mark.parametrize("value", NON_REAL, ids=repr)
@pytest.mark.parametrize("attr", ["eta_comb", "T_serv_w", "T_sup_w", "T_exh", "T_comb_setpoint", "dV_w_serv_m3s"])
def test_direct_boiler_numbers_are_named_when_not_real(attr, value):
    """P2: the direct GasBoiler accepted T_sup_w=True and raised TypeError for '90'."""
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        GasBoiler(**{attr: value})
    model = GasBoiler()
    setattr(model, attr, value)
    for call in (lambda: model.analyze_dynamic(*DIRECT_RUN), lambda: model.analyze_steady(20.0, 5000.0)):
        with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
            call()


@pytest.mark.parametrize("value", [True, "20", np.timedelta64(20, "s")], ids=repr)
def test_direct_boiler_inputs_are_named_when_not_real(value):
    """None is no capacity (unlimited heat); the other non-real values are named."""
    model = GasBoiler()
    with pytest.raises(ValueError, match=r"T0 must be a real number"):
        model.analyze_steady(value, 5000.0)
    with pytest.raises(ValueError, match=r"Q_heat_target must be a real number"):
        model.analyze_steady(20.0, value)
    with pytest.raises(ValueError, match=r"T0_schedule"):
        model.analyze_dynamic(3600, 3600, DIRECT_RUN[2], [value])
    with pytest.raises(ValueError, match=r"heater_capacity_const must be a real number"):
        model.analyze_dynamic(*DIRECT_RUN, heater_capacity_const=value)
    with pytest.raises(ValueError, match=r"heater_capacity_schedule"):
        model.analyze_dynamic(*DIRECT_RUN, heater_capacity_schedule=[value])
    assert not hasattr(model, "time")


@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_direct_boiler_numpy_numbers_are_used_as_their_floats(dtype):
    a = GasBoiler(T_sup_w=dtype(15.0), eta_comb=dtype(0.875))
    b = GasBoiler(T_sup_w=15.0, eta_comb=0.875)
    pd.testing.assert_frame_equal(a.analyze_dynamic(*DIRECT_RUN), b.analyze_dynamic(*DIRECT_RUN), check_exact=True)
    steady_a, steady_b = a.analyze_steady(dtype(20.0), 5000.0), b.analyze_steady(20.0, 5000.0)
    pd.testing.assert_series_equal(pd.Series(steady_a), pd.Series(steady_b), check_exact=True)
    assert type(a.T_sup_w) is float and a.T_sup_w_K == 15.0 + 273.15


# ----------------------------------------------- W4 NumPy time spans


@pytest.mark.parametrize("value", [np.timedelta64(5, "ns"), np.timedelta64(5, "s"), np.datetime64(5, "s")], ids=repr)
def test_numpy_time_spans_and_dates_are_not_real_numbers(value):
    assert not dc.is_real_number(value)
    with pytest.raises(ValueError, match=r"rating must be a real number"):
        dc.real_number("rating", value)


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_a_scalar_time_span_destruction_is_named_and_keeps_the_last_results(unit):
    """P2: Xc = np.timedelta64(5, 'ns') published Xc_sub = 5 W; in seconds it leaked TypeError."""
    meter = _Declares(lambda df: 0.0)
    m = pv_model(subsystems={"meter": meter})
    one_step(m, T_init=45.0)
    pieces = m.pieces
    meter.value = lambda df: np.timedelta64(5, unit)
    with pytest.raises(ValueError, match=r"'meter' declares its destruction Xc as timedelta64"):
        one_step(m, T_init=45.0)
    assert m.pieces is pieces


@pytest.mark.parametrize("unit", ["ns", "s"])
def test_a_time_span_rating_is_named(unit):
    m = _boiler()
    m.heater_capacity = np.timedelta64(3000, unit)
    with pytest.raises(ValueError, match=r"heater_capacity must be a real number"):
        one_step(m, T_init=45.0)


# ------------------------------------------------------ W5 mutation witnesses


@pytest.mark.parametrize(
    "SOC_min, SOC_init",
    [(np.float16(0.5), 0.49995), (np.float32(0.5), 0.499999999)],
    ids=["float16", "float32"],
)
def test_battery_start_below_a_numpy_minimum_is_rejected(SOC_min, SOC_init):
    """Comparing the battery's original NumPy values rounded 0.49995 up to float16 0.5 and accepted it."""
    ess = EnergyStorageSystem(SOC_min=SOC_min, SOC_init=SOC_init, SOC_max=0.9)
    expected = f"ess.SOC_init ({SOC_init}) must lie in [SOC_min, SOC_max] = [0.5, 0.9]"
    with pytest.raises(ValueError, match=re.escape(expected)):
        pv_model(ess=ess)
    assert type(ess.SOC_min) is type(SOC_min)


def test_battery_start_error_reports_the_start_and_the_interval():
    """Printing SOC_max in place of SOC_init survived: the message must carry the actual start."""
    ess = EnergyStorageSystem(SOC_min=0.5, SOC_init=0.25, SOC_max=0.9)
    with pytest.raises(ValueError) as err:
        pv_model(ess=ess)
    assert str(err.value) == "ess.SOC_init (0.25) must lie in [SOC_min, SOC_max] = [0.5, 0.9]"


@pytest.mark.parametrize("kind", ["electric", "gas"])
@pytest.mark.parametrize("dtype", NUMPY_FLOATS, ids=lambda t: t.__name__)
def test_mains_kelvin_is_the_float_of_the_celsius_value(kind, dtype):
    """Reverting the mains getter to cu.C2K gave np.float32(279.63) (279.6300048828125) K for
    np.float32(6.48) °C instead of 279.63000001907346 K; the test read both sides from the same getter.

    The expected value is computed independently, and read before any validation stores the float.  The
    type is checked as well: ``np.float32(279.63) == 279.63000001907346`` is true under NumPy 2, which
    rounds the Python float to float32 for the comparison."""
    x = dtype(6.48)
    m = _model(kind)
    m.T_sup_w = x
    expected = float(x) + 273.15
    assert type(m.T_sup_w_K) is float and m.T_sup_w_K == expected
    m.T_tank_w_in_K = expected
    m.validate_configuration()
    assert type(m.T_sup_w_K) is float and m.T_sup_w_K == m.T_tank_w_in_K == expected
