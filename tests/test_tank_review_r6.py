"""Regression contracts for the sixth review of the storage-tank engine (PR #20).

W1 makeup colder than the valve bypass is rejected while the valve can mix,
at construction, at every run and snapshot, and for a device's inlet
override; W2 with that input excluded the step balance increases in the end
temperature (one root); W3 a cut-off step with the source off agrees with a
fine-step reference within the one-step bound; W4 a declared destruction
Series must hold real numbers; W5 ratings must be real numbers; W6 witnesses
for the mutations that survived the sixth review.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from tank_checks import RHO_C, noon_sun_clock
from test_tank_review_fixes import one_step
from test_tank_solar_pv import BASE, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector, UVLamp

HOUR = 3600
FULL_DAY = [("00:00", "24:00", 1.0)]
COLD = "several end temperatures"


def _boiler(**kw) -> ElectricBoiler:
    return ElectricBoiler(**(BASE | kw))


def _lamp(watts: float) -> UVLamp:
    """A lamp on for the whole hour (one switching window covering the period), ballast in the tank: all heat."""
    return UVLamp(lamp_watts=watts, period_sec=HOUR, exposure_sec=HOUR, num_switching=1, heat_to_water_fraction=1.0)


# ------------------------------------------------ W1 cold makeup is an input error


def test_reviewer_cooling_case_is_rejected():
    """P1-1: bypass 35 °C, makeup 10 °C, 5,641.3 W, 64/65 °C: 32.91 °C was accepted next to a 49.98 °C root."""
    kw = dict(T_sup_w_C=35.0, T_tank_w_in_C=10.0, heater_capacity=5641.3, UA_tank=2.0)
    kw |= dict(T_tank_w_lower_bound_C=64.0, T_tank_w_upper_bound_C=65.0, dV_mix_w_out_max=1e-4)
    with pytest.raises(ValueError, match=r"T_tank_w_in \(10 °C\).*T_sup_w \(35 °C\).*T_mix_w_out 40 °C.*" + COLD):
        _boiler(**kw)


def test_reviewer_zero_power_cutoff_case_is_rejected():
    """P1-2: bypass 39.99 °C, makeup 10 °C, 12 kW, 44/45 °C, 1,500 W lamp: 0 W heater for an hour was accepted."""
    kw = dict(T_sup_w_C=39.99, T_tank_w_in_C=10.0, heater_capacity=12000.0, UA_tank=2.0)
    kw |= dict(T_tank_w_lower_bound_C=44.0, T_tank_w_upper_bound_C=45.0, subsystems={"uv": _lamp(1500.0)})
    with pytest.raises(ValueError, match=r"T_tank_w_in \(10 °C\).*T_sup_w \(39.99 °C\).*" + COLD):
        _boiler(**kw)


@pytest.mark.parametrize(
    "bypass, makeup",
    [(15.0, 15.0), (15.0, 60.0), (40.0, 10.0), (45.0, 10.0)],
    ids=["equal", "warmer", "bypass-at-target", "bypass-above-target"],
)
def test_makeup_at_or_above_the_bypass_or_a_valve_that_cannot_mix_is_accepted(bypass, makeup):
    """The boundary: makeup equal to the bypass runs; a bypass at or above the 40 °C target never mixes."""
    m = _boiler(T_sup_w_C=bypass, T_tank_w_in_C=makeup)
    r = m.analyze_dynamic(HOUR, HOUR, 45.0, FULL_DAY, [20.0]).iloc[0]
    assert r["solver_converged [-]"] and r["T_tank_w_in [°C]"] == pytest.approx(makeup, abs=1e-12)
    assert m.analyze_steady(45.0, 20.0, 1000.0)["T_tank_w_in [°C]"] == pytest.approx(makeup, abs=1e-12)


def test_makeup_just_below_the_bypass_is_rejected():
    with pytest.raises(ValueError, match=COLD):
        _boiler(T_sup_w_C=15.0, T_tank_w_in_C=15.0 - 1e-9)


MODELS = [
    pytest.param(lambda: _boiler(), id="eb"),
    pytest.param(lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE), id="stc-tank"),
    pytest.param(lambda: pv_model(ess=EnergyStorageSystem(SOC_init=0.8)), id="pv"),
    pytest.param(lambda: GasBoilerTank(), id="gas"),
    pytest.param(lambda: SolarAssistedGasBoiler(**noon_sun_clock()), id="solar-gas"),
]


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("change", ["makeup", "bypass"])
def test_cold_makeup_set_after_construction_fails_every_call(make, change):
    """Lowering the makeup, or raising the bypass above an explicit makeup, after construction fails the
    next run and snapshot and leaves the last results."""
    m = make()
    m.analyze_dynamic(120, 60, 45.0, FULL_DAY, [20.0] * 2)
    pieces = m.pieces
    if change == "makeup":
        m.T_tank_w_in_K = m.T_tank_w_in_K - 5.0
    else:  # the gas tank's makeup follows the mains unless set, so pin it first
        m.T_tank_w_in_K = m.T_tank_w_in_K
        m.T_sup_w_K = m.T_tank_w_in_K + 5.0
    with pytest.raises(ValueError, match=COLD):
        m.analyze_dynamic(HOUR, HOUR, 45.0, FULL_DAY, [20.0])
    with pytest.raises(ValueError, match=COLD):
        m.analyze_steady(45.0, 20.0, 1000.0)
    with pytest.raises(ValueError, match=COLD):
        m.validate_configuration()
    assert m.pieces is pieces


@pytest.mark.usefixtures("whole_step_pieces")
def test_a_supply_schedule_sets_the_makeup_to_the_mains():
    """A scheduled mains is both bypass and makeup, so a valid model runs at any scheduled value."""
    m = _boiler()
    df = m.analyze_dynamic(2 * HOUR, HOUR, 45.0, FULL_DAY, [20.0] * 2, T_sup_w_schedule=[5.0, 35.0])
    assert df["T_tank_w_in [°C]"].tolist() == pytest.approx([5.0, 35.0], abs=1e-12)
    assert (df["T_sup_w [°C]"] == df["T_tank_w_in [°C]"]).all()


def _inputs(bypass: float, makeup: float, *, target: float = 40.0, **kw) -> dc.TankStepInputs:
    return dc.TankStepInputs(
        **(
            dict(
                tank=dc.TankProperties(0.2, 0.0, 0.0, 0.05),
                T_start_K=318.15,
                level_start=1.0,
                dt=HOUR,
                plan=dc.MakeupPlan("match_outflow"),
                dV_mix_req=1e-4,
                T_sup_K=bypass + 273.15,
                T_makeup_K=makeup + 273.15,
                T_mix_target_K=target + 273.15,
                T_amb_K=293.15,
                sub_states={},
            )
            | kw
        )
    )


def test_step_inputs_check_the_makeup_themselves():
    """The engine's own entry point (``solve_tank_step`` callers) checks the pair too."""
    with pytest.raises(ValueError, match=r"T_tank_w_in \(10 °C\).*T_sup_w \(35 °C\)"):
        _inputs(35.0, 10.0)
    assert dc.solve_tank_step(_inputs(35.0, 35.0), 0.0).T_end_K > 0
    assert dc.solve_tank_step(_inputs(40.0, 10.0), 0.0).dV_tank_out == 0.0  # the mains meets the target


class _Inlet:
    """A device on the makeup line whose outlet is ``shift`` K from the mains while makeup flows."""

    def __init__(self, shift: float) -> None:
        self.shift = shift

    def step(self, ctx, ctrl, dt, T):
        shift = self.shift
        return dict(T_tank_w_in_override_K=lambda _t, v: T + shift if v > 0 else T)


@pytest.mark.parametrize("shift", [-5.0, -1e-6])
def test_a_device_cooling_the_makeup_below_the_bypass_is_named(shift):
    m = _boiler(subsystems={"chiller": _Inlet(shift)})
    with pytest.raises(ValueError, match=r"T_tank_w_in_override_K of subsystem 'chiller'.*" + COLD):
        one_step(m, T_init=45.0)
    assert m.pieces is None


@pytest.mark.parametrize("shift", [0.0, 5.0])
def test_a_device_inlet_at_or_above_the_bypass_runs(shift):
    m = _boiler(subsystems={"line": _Inlet(shift)})
    r = m.analyze_dynamic(HOUR, HOUR, 50.0, FULL_DAY, [20.0]).iloc[0]
    assert r["T_tank_w_in [°C]"] == pytest.approx(15.0 + shift, abs=1e-9)


def test_a_device_inlet_below_a_bypass_that_cannot_mix_is_not_checked():
    """With the bypass at the target the valve never mixes; the override is evaluated and accepted."""
    inputs = _inputs(40.0, 40.0, sub_states={"line": {"T_tank_w_in_override_K": 283.15}})
    state = dc.tank_mass_energy_residual(318.15, inputs, 0.0)
    assert state.T_in_K == 283.15


# ------------------------------------------- W2 the step balance increases in T


def _record_steps(monkeypatch) -> list:
    """Record the inputs, source and cutoff of every step solve."""
    seen: list = []
    real = dc.solve_tank_step

    def spy(inputs, Q_source, T_cutoff_K=None):
        seen.append((inputs, Q_source))
        return real(inputs, Q_source, T_cutoff_K)

    monkeypatch.setattr(dc, "solve_tank_step", spy)
    return seen


def _random_allowed_run(rng: random.Random) -> tuple[ElectricBoiler, tuple, dict]:
    """A random configuration with makeup at or above the bypass (model of the orchestrator's sweep)."""
    bypass = rng.choice([5.0, 10.0, 20.0, 30.0, 35.0, 39.0, 39.99, 39.9999])
    makeup = bypass + rng.choice([0.0, 0.0, 1e-6, 5.0, 25.0])
    kw: dict[str, Any] = dict(T_sup_w_C=bypass, T_tank_w_in_C=makeup, UA_tank=rng.choice([0.0, 2.0, 20.0]))
    cut = rng.choice([45.0, 60.0, 95.0])
    kw |= dict(T_tank_w_lower_bound_C=cut - 1.0, T_tank_w_upper_bound_C=cut)
    kw |= dict(heater_capacity=rng.choice([0.0, 3000.0, 12000.0]), dV_mix_w_out_max=rng.choice([1e-5, 1e-4, 3e-4]))
    extra = rng.choice(["full", "uv", "band", "psf", "stc"])
    if extra == "uv":
        kw["subsystems"] = {"uv": _lamp(1500.0)}
    elif extra == "band":
        kw |= dict(tank_always_full=False, dV_tank_w_in_refill=5e-5, tank_level_lower_bound=0.5)
    elif extra == "psf":
        kw |= dict(prevent_simultaneous_flow=True, dV_tank_w_in_refill=1e-4)
    elif extra == "stc":
        kw["subsystems"] = {"sun": SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0)}
    dt = rng.choice([60, 600, 3600, 21600])
    run = (3 * dt, dt, rng.uniform(5.0, 90.0), FULL_DAY, [rng.choice([-10.0, 20.0, 40.0])] * 3)
    return _boiler(**kw), run, dict(I_DN_schedule=[800.0] * 3)


def test_step_balance_has_one_root_for_allowed_inputs(monkeypatch):
    """Every step of random allowed runs (full, level band, paused makeup, lamp, collector): the balance at
    the full and at zero source rate increases on a dense temperature grid, so it changes sign once."""
    seen = _record_steps(monkeypatch)
    rng = random.Random(20261218)
    for _ in range(40):
        m, run, kw = _random_allowed_run(rng)
        m.analyze_dynamic(*run, **kw)
    assert len(seen) >= 120
    for inputs, Q in seen:
        target = inputs.T_mix_target_K
        grid = np.unique(
            np.concatenate([np.linspace(255.0, 420.0, 400), target + np.geomspace(1e-9, 30.0, 60), [target]])
        )
        for q in {Q, 0.0}:
            r = np.array([dc.tank_mass_energy_residual(T, inputs, q).r_energy for T in grid])
            assert (np.diff(r) > 0).all(), (inputs, q)
            signs = np.sign(r[r != 0])
            assert (signs[1:] != signs[:-1]).sum() <= 1


def _grid(target_K: float) -> np.ndarray:
    grid: np.ndarray = np.unique(
        np.concatenate([np.linspace(255.0, 420.0, 400), target_K + np.geomspace(1e-9, 30.0, 60)])
    )
    return grid


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "bypass, flow, dt",
    [(10.0, 3e-4, 3600), (15.0, 1e-4, 600), (35.0, 2e-4, 3600), (20.0, 3e-4, 21600), (15.0, 2e-5, 600)],
)
def test_preheat_collector_makeup_heat_does_not_rise_with_tank_temperature(monkeypatch, bypass, flow, dt):
    """The documented override contract holds for the mains preheat collector, which carries the makeup flow:
    on every step the heat its outlet adds above the bypass, rho_c dV_in (T_in - T_sup), does not rise with the
    tank temperature (a warmer tank draws less makeup, which the collector warms less in total, down to the
    bypass above the storage limit), and the balance increases."""
    from enex_analysis.eb_stc_preheat import EB_STC_preheat

    seen = _record_steps(monkeypatch)
    stc = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0)
    m = EB_STC_preheat(**(BASE | dict(stc=stc, T_sup_w_C=bypass, T_tank_w_in_C=bypass, dV_mix_w_out_max=flow)))
    m.analyze_dynamic(3 * dt, dt, 30.0, FULL_DAY, [20.0] * 3, I_DN_schedule=[800.0] * 3, I_dH_schedule=[200.0] * 3)
    steps = [(i, q) for i, q in seen if any(s.get("T_tank_w_in_override_K") is not None for s in i.sub_states.values())]
    assert len(steps) == 3
    for inputs, q in steps:
        states = [dc.tank_mass_energy_residual(T, inputs, q) for T in _grid(inputs.T_mix_target_K)]
        P = np.array([RHO_C * s.dV_tank_in * (s.T_in_K - inputs.T_sup_K) for s in states])
        assert (P >= 0).all() and (np.diff(P) <= 1e-9 * max(1.0, P.max())).all()
        assert P.max() > 0
        assert (np.diff([s.r_energy for s in states]) > 0).all()


def test_makeup_heat_rising_with_tank_temperature_breaks_the_one_root_contract():
    """Outside the documented contract: an override T_sup + 2 max(0, T_tank - T_sup) never lies below the
    bypass, yet its makeup heat grows with the tank temperature and the balance has two roots (10.579358 and
    121.677915 °C).  The solver does not detect this; the contract is documented on :class:`Subsystem`."""

    def inlet(T: float, _dV: float) -> float:
        return 283.15 + 2.0 * max(0.0, T - 283.15)

    inputs = dc.TankStepInputs(
        tank=dc.TankProperties(0.2, 0.0, 100.0, 0.05),
        T_start_K=285.15,
        level_start=1.0,
        dt=3600.0,
        plan=dc.MakeupPlan("match_outflow"),
        dV_mix_req=3e-4,
        T_sup_K=283.15,
        T_makeup_K=283.15,
        T_mix_target_K=313.15,
        T_amb_K=273.15,
        sub_states={"dev": {"Q_contribution": 0.0, "E_subsystem": 0.0, "T_tank_w_in_override_K": inlet}},
    )
    grid = np.linspace(283.15, 473.15, 2001)
    r = np.array([dc.tank_mass_energy_residual(T, inputs, 0.0).r_energy for T in grid])
    crossings = grid[:-1][np.sign(r[1:]) != np.sign(r[:-1])]
    roots = [brentq(lambda T: dc.tank_mass_energy_residual(T, inputs, 0.0).r_energy, a, a + 0.1) for a in crossings]
    assert np.array(roots) - 273.15 == pytest.approx([10.579358, 121.677915], abs=1e-6)


# ----------------------- W3 source-off cutoff against a fine-step reference


def _lamp_run(dt: float) -> tuple[float, float]:
    """12 kW heater, 44/45 °C, makeup = bypass = 10 °C, 0.01 L/s draw, 3 kW lamp, from 43.99 °C (UA = 0)."""
    m = _boiler(
        heater_capacity=12000.0,
        T_sup_w_C=10.0,
        T_tank_w_in_C=10.0,
        T_tank_w_lower_bound_C=44.0,
        T_tank_w_upper_bound_C=45.0,
        dV_mix_w_out_max=1e-5,
        UA_tank=0.0,
        subsystems={"uv": _lamp(3000.0)},
    )
    n = int(HOUR / dt)
    df = m.analyze_dynamic(HOUR, dt, 43.99, FULL_DAY, [20.0] * n)
    return float(df["T_tank_w [°C]"].iloc[-1]), float((df["E_heater [W]"] * dt).sum())


@pytest.mark.usefixtures("whole_step_pieces")
def test_source_off_cutoff_agrees_with_the_fine_step_reference():
    """The lamp passes 45 °C with the heater off, so the one-hour step delivers no heater energy.

    Makeup equals the bypass and the tank stays on the mixing branch, so the draw removes the
    constant ``ρ c D (40 − 10)`` and every run conserves energy exactly: the end temperatures differ by
    the heater energy over ``C``.  In continuous time the heater runs until the bound, delivering
    ``Q C ΔT/(Q + Q_other)``; a backward-Euler step that the thermostat cuts off counts the other
    sources over the whole step first, so it misses between 0 and ``Q_other dt`` of that energy.
    """
    C = RHO_C * 0.2
    other = 3000.0 - RHO_C * 1e-5 * 30.0
    exact = 12000.0 * C * (45.0 - 43.99) / (12000.0 + other)
    T_coarse, E_coarse = _lamp_run(HOUR)
    assert E_coarse == 0.0 and T_coarse >= 45.0
    assert T_coarse == pytest.approx(43.99 + HOUR * other / C, rel=1e-12)
    T_ref, E_ref = _lamp_run(1.0)
    for dt in (HOUR, 600.0, 60.0, 10.0, 1.0):
        T, E = _lamp_run(dt)
        # Each accepted step may leave 1e-9 C T of energy residual: 3,600 steps, ~1.1e-6 K in all.
        assert T - T_ref == pytest.approx((E - E_ref) / C, abs=2e-6)
        assert 0.0 <= exact - E <= other * dt + 1e-6
    assert exact - E_ref == pytest.approx(833.56, abs=0.01)


# ------------------------------------- W4 a declared destruction holds real numbers


class _Declares:
    """A device on the tank without heat that declares the destruction ``value(df)``."""

    def __init__(self, value) -> None:
        self.value = value

    def step(self, ctx, ctrl, dt, T):
        return {}

    def calc_exergy(self, df, T0_K):
        return dc.SubsystemExergy(columns={}, Xc=self.value(df))


@pytest.mark.parametrize(
    "value",
    [
        lambda df: pd.Series(complex(1.0, np.nan), index=df.index),
        lambda df: pd.Series(complex(1.0, 0.0), index=df.index),
        lambda df: pd.Series(pd.Timestamp("2026-01-01"), index=df.index),
        lambda df: pd.Series(pd.Timedelta(1, "s"), index=df.index),
        lambda df: pd.Series(True, index=df.index),
        lambda df: pd.Series(1.0, index=df.index, dtype=object),
        lambda df: pd.Series(1.0, index=df.index, dtype="category"),
    ],
    ids=["complex-nan", "complex", "timestamp", "timedelta", "bool", "object", "category"],
)
def test_declared_destruction_series_must_be_real(value):
    """complex(1, NaN) gave 1 W, a timestamp 1,767,225,600 W and True 1 W."""
    m = pv_model(subsystems={"meter": _Declares(lambda df: df["dt [s]"] * 0.0 + 1.0)})
    one_step(m, T_init=45.0)
    pieces = m.pieces
    m.subsystems = {"meter": _Declares(value)}
    with pytest.raises(ValueError, match=r"'meter' declares its destruction Xc with dtype"):
        one_step(m, T_init=45.0)
    assert m.pieces is pieces


@pytest.mark.parametrize("dtype", ["float32", "int64", "Float64"])
def test_declared_destruction_real_dtypes_are_accepted(dtype):
    m = pv_model(subsystems={"meter": _Declares(lambda df: pd.Series(2, index=df.index, dtype=dtype))})
    assert one_step(m, T_init=45.0)["Xc_sub [W]"] == 2.0


# ----------------------------------------------- W5 ratings are real numbers

RATINGS = [
    ("pv", "eta_ctrl", "0.9"),
    ("pv", "A_pv", "5"),
    ("pv", "eta_ctrl", True),
    ("pv", "beta_pv", None),
    ("pv", "h_o", complex(15.0, 0.0)),
    ("ess", "eta_ess_dis", "0.95"),
    ("ess", "C_ess_max", "10000000"),
    ("ess", "SOC_min", "0.1"),
    ("ess", "SOC_max", np.bool_(True)),
    ("ess", "SOC_init", None),
]


@pytest.mark.parametrize("device, attr, value", RATINGS)
@pytest.mark.parametrize("when", ["construction", "run"])
def test_non_real_pv_and_battery_ratings_are_named(device, attr, value, when):
    """String ratings passed construction and steady validation, then failed the dynamic run with an
    unnamed TypeError; SOC_min='0.1' and SOC_init=None leaked comparison TypeErrors."""
    pv, ess = PhotovoltaicSystem(), EnergyStorageSystem(SOC_init=0.5)
    target = pv if device == "pv" else ess
    match = rf"{device}\.{attr} must be a real number"
    if when == "construction":
        setattr(target, attr, value)
        with pytest.raises(ValueError, match=match):
            EB_PV_ESS(pv=pv, ess=ess, **BASE)
        return
    m = EB_PV_ESS(pv=pv, ess=ess, **BASE)
    setattr(target, attr, value)
    for call in (lambda: m.analyze_steady(45.0, 20.0, 1000.0), lambda: one_step(m, T_init=45.0)):
        with pytest.raises(ValueError, match=match):
            call()
    assert m.pieces is None


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (lambda: pv_model(), "eta_inv", "0.95"),
        (lambda: pv_model(), "T_inv_K", "313.15"),
        (lambda: _boiler(), "heater_capacity", "6000"),
        (lambda: _boiler(), "heater_capacity", True),
        (lambda: GasBoilerTank(), "eta_comb", "0.9"),
        (lambda: GasBoilerTank(), "burner_capacity", None),
    ],
)
def test_non_real_model_ratings_are_named(make, attr, value):
    m = make()
    setattr(m, attr, value)
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        m.analyze_steady(45.0, 20.0, 1000.0)
    with pytest.raises(ValueError, match=rf"{attr} must be a real number"):
        one_step(m, T_init=45.0)


EB_CELSIUS = ["T_sup_w_C", "T_tank_w_in_C", "T_mix_w_out_C", "T_tank_w_lower_bound_C", "T_tank_w_upper_bound_C"]
GAS_CELSIUS = ["T_exh", "T_sup_w", "T_mix_w_out", "T_tank_w_lower_bound", "T_tank_w_upper_bound"]
NON_REAL_CELSIUS = [True, np.bool_(True), "15", None]


@pytest.mark.parametrize("value", NON_REAL_CELSIUS, ids=repr)
@pytest.mark.parametrize("make, name", [(_boiler, n) for n in EB_CELSIUS] + [(GasBoilerTank, n) for n in GAS_CELSIUS])
def test_non_real_celsius_temperatures_are_named_at_construction(make, name, value):
    """A °C temperature is checked before it becomes K: True + 273.15 = 274.15 K passed the K check, and a
    string failed the conversion with an unnamed TypeError (stop review of 6th-review fixes)."""
    with pytest.raises(ValueError, match=rf"{name} must be a real number"):
        make(**{name: value})


@pytest.mark.parametrize("value", [True, "15"], ids=repr)
@pytest.mark.parametrize(
    "make, attr, name",
    [(_boiler, "T_sup_w", "T_sup_w_C"), (_boiler, "T_tank_w_lower_bound", "T_tank_w_lower_bound_C")]
    + [(GasBoilerTank, n, n) for n in GAS_CELSIUS],
)
def test_non_real_celsius_temperatures_changed_after_construction_are_named(make, attr, name, value):
    m = make()
    setattr(m, attr, value)
    with pytest.raises(ValueError, match=rf"{name} must be a real number"):
        m.analyze_steady(45.0, 20.0, 1000.0)
    with pytest.raises(ValueError, match=rf"{name} must be a real number"):
        one_step(m, T_init=45.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int32, float], ids=lambda t: t.__name__)
@pytest.mark.parametrize("celsius", [5.0, 6.48, 15.1, 39.99])
def test_equal_mains_and_makeup_of_any_numeric_type_are_accepted(dtype, celsius):
    """Mains and makeup given as the same °C value are converted the same way: with the makeup through
    ``celsius_K`` and the mains through float32 arithmetic, 6.48 °C float32 rounded the mains above the
    makeup and was rejected as cold makeup (stop review of 026f949)."""
    v = dtype(celsius)
    m = _boiler(T_sup_w_C=v, T_tank_w_in_C=v)
    assert m.T_sup_w_K == m.T_tank_w_in_K
    g = GasBoilerTank(T_sup_w=v)
    g.T_tank_w_in_K = g.T_tank_w_in_K
    g.validate_configuration()
    assert g.T_sup_w_K == g.T_tank_w_in_K


@pytest.mark.parametrize("args", [(True, 20.0, 0.0), (45.0, "20", 0.0), (45.0, 20.0, None)], ids=repr)
def test_non_real_steady_inputs_are_named(args):
    with pytest.raises(ValueError, match=r"(T_tank_w|T0|Q_heat_target) must be a real number"):
        _boiler().analyze_steady(*args)


def test_non_real_initial_tank_temperature_is_named():
    with pytest.raises(ValueError, match=r"T_tank_w_init_C must be a real number"):
        _boiler().analyze_dynamic(HOUR, HOUR, True, FULL_DAY, [20.0])


def test_numpy_ratings_are_accepted():
    pv = PhotovoltaicSystem()
    pv.A_pv, pv.eta_ctrl = np.float32(5.0), np.float64(0.9)
    ess = EnergyStorageSystem(SOC_init=np.float64(0.5))
    ess.C_ess_max = np.int64(10_000_000)
    assert one_step(EB_PV_ESS(pv=pv, ess=ess, **BASE), T_init=45.0)["solver_converged [-]"]


# ------------------------------------------------------ W6 mutation witnesses


@pytest.mark.usefixtures("whole_step_pieces")
def test_every_declared_destruction_is_summed_across_split_steps():
    """Keeping only the last declared destruction gave Xc_sub 20 instead of 30 W (sixth review, P3-5).

    Two meters vary independently over the pieces of a step that the draw splits at 00:02 and 00:08.
    """
    a = _Declares(lambda df: 10.0 * (df["dV_mix_w_out_req [m3/s]"] > 0) + 5.0)
    b = _Declares(lambda df: df["dt [s]"] / 60.0)
    m = pv_model(subsystems={"a": a, "b": b})
    df = m.analyze_dynamic(600, 600, 45.0, [("00:02", "00:08", 1.0)], [20.0], I_DN_schedule=[0.0])
    p = m.pieces
    assert p["dt [s]"].tolist() == [120.0, 360.0, 120.0]
    per_piece = 10.0 * (p["dV_mix_w_out_req [m3/s]"] > 0) + 5.0 + p["dt [s]"] / 60.0
    assert p["Xc_sub [W]"].tolist() == pytest.approx(per_piece.tolist(), rel=1e-15)
    expected = float((per_piece * p["dt [s]"]).sum() / 600.0)
    assert expected == pytest.approx((7.0 * 120 + 21.0 * 360 + 7.0 * 120) / 600)  # 15.4 W
    assert df["Xc_sub [W]"].iloc[0] == pytest.approx(expected, rel=1e-12)
    two = pv_model(subsystems={"a": _Declares(lambda df: df["dt [s]"] * 0.0 + 10.0), "b": _Declares(lambda df: 20.0)})
    assert one_step(two, T_init=45.0)["Xc_sub [W]"] == pytest.approx(30.0, rel=1e-15)


def test_a_battery_may_start_and_stay_at_zero_charge():
    """Rejecting SOC_min = 0 survived the fifth review's suite."""
    ess = EnergyStorageSystem(SOC_init=0.0)
    ess.SOC_min = 0.0
    m = pv_model(ess=ess)
    r = m.analyze_dynamic(HOUR, HOUR, 45.0, FULL_DAY, [20.0], I_DN_schedule=[0.0]).iloc[0]
    assert r["SOC_ess [-]"] == 0.0 and r["E_ess_dis [W]"] == 0.0
    assert r["E_grid_import [W]"] == pytest.approx(r["E_tot [W]"], rel=1e-12)
