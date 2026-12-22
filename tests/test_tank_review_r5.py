"""Regression contracts for the fifth review of the storage-tank engine (PR #20).

V1 the step solve has one root once makeup colder than the valve bypass
is rejected (valve regimes, thermostat cutoff and its postconditions); V2 each subsystem declares its own exergy
destruction; V3 PV and battery ratings and ledger outputs; V4 a failed
direct gas-boiler run publishes nothing; V5 a configured lamp without power
reports a zero column; V6 switching counts and operating windows are checked
on every call; V9 witnesses for the four mutations that survived the fifth
review.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from tank_checks import RHO_C, noon_sun_clock
from test_tank_review_fixes import one_step
from test_tank_solar_pv import BASE, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector, UVLamp

HOUR = 3600
FULL_DAY = [("00:00", "24:00", 1.0)]
D = 1e-4
"""Service flow of the valve cases [m3/s]."""
G = RHO_C * D
"""Capacity rate of the full service flow [W/K]."""


# ------------------------------------------- V1 one root from the start (makeup not below the bypass)


def _valve_boiler(bypass: float, makeup: float, power: float, cut: float = 40.0, UA: float = 0.0, **kw):
    """200 L electric tank, 40 °C target, thermostat ``cut − 1``/``cut`` °C, makeup and bypass set apart."""
    return ElectricBoiler(
        **(
            BASE
            | dict(
                T_sup_w_C=bypass,
                T_tank_w_in_C=makeup,
                heater_capacity=power,
                UA_tank=UA,
                T_tank_w_lower_bound_C=cut - 1.0,
                T_tank_w_upper_bound_C=cut,
                dV_mix_w_out_max=D,
            )
            | kw
        )
    )


def _tank_only_end(T_start: float, makeup: float, power: float, dt: float, C: float = RHO_C * 0.2) -> float:
    """Backward-Euler end temperature [°C] with the valve on the tank alone (closed form, UA = 0)."""
    return float((C * T_start + dt * (power + G * makeup)) / (C + dt * G))


def _residual(t_end: float, *, T_start, bypass, makeup, power, dt, UA=0.0, T_amb=20.0, target=40.0, C=RHO_C * 0.2):
    """Independent backward-Euler energy residual [J] of an always-full tank (°C in, no subsystems)."""
    if bypass >= target:
        alp = 0.0  # the mains alone meets the target
    elif t_end <= target:
        alp = 1.0  # tank water only
    else:
        alp = (target - bypass) / (t_end - bypass)
    return C * (t_end - T_start) - dt * (power + G * alp * (makeup - t_end) - UA * (t_end - T_amb))


def _assert_first_root(r, **case):
    """The accepted end is a root, and the balance keeps the sign of the start until it (first root)."""
    T_s, T_e = case["T_start"], r["T_tank_w [°C]"]
    r_s = _residual(T_s, **case)
    grid = np.linspace(T_s, T_e, 4001)[1:-1]
    signs = np.sign([_residual(float(T), **case) for T in grid if abs(T - T_e) > 1e-7])
    assert (signs == np.sign(r_s)).all(), "the balance changes sign before the accepted end temperature"


COLD_MAKEUP = [(39.99, 10.0, 9000.0, HOUR), (39.99, 10.0, 6000.0, 2 * HOUR), (39.99, 10.0, 9000.0, 2 * HOUR)]
COLD_MAKEUP += [(bypass, 10.0, 9000.0, HOUR) for bypass in (39.0, 35.0, 30.0)]


@pytest.mark.parametrize("bypass, makeup, power, dt", COLD_MAKEUP)
def test_cold_makeup_below_the_bypass_is_rejected(bypass, makeup, power, dt):
    """Fifth-review cases (53.643 °C at 3,600 s, 92.344 and 66.524 °C at 7,200 s): the balance had
    several roots, so the configuration is now an input error instead of a choice between them."""
    with pytest.raises(ValueError, match=r"T_tank_w_in \(10 °C\).*T_sup_w.*several end temperatures"):
        _valve_boiler(bypass, makeup, power)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("gap", [4.3e-8, 1e-7, 1e-9, 0.0])
def test_root_just_below_the_valve_kink_is_reached(gap):
    """A tank-only root ``gap`` K below the target is the root (stop-gate review: 60 °C, 0.180 L,
    10,475 W were reported); makeup at the bypass."""
    T_end = 40.0 - gap
    power = (RHO_C * 0.2 * (T_end - 15.0) + HOUR * G * (T_end - 10.0)) / HOUR
    m = _valve_boiler(10.0, 10.0, power, cut=60.0)
    r = m.analyze_dynamic(HOUR, HOUR, 15.0, FULL_DAY, [20.0]).iloc[0]
    assert r["T_tank_w [°C]"] == pytest.approx(_tank_only_end(15.0, 10.0, power, HOUR), abs=1e-7)
    assert r["dV_tank_w_out [m3/s]"] * HOUR == pytest.approx(0.36, rel=1e-9)
    assert r["E_heater [W]"] == power


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("power, expected", [(6000.0, 22.304472465152994), (9000.0, None)])
def test_two_hour_step_on_the_tank_branch(power, expected):
    """roots.py inputs with makeup at the bypass: the tank-only backward-Euler end."""
    m = _valve_boiler(10.0, 10.0, power)
    r = m.analyze_dynamic(2 * HOUR, 2 * HOUR, 15.0, FULL_DAY, [20.0]).iloc[0]
    end = _tank_only_end(15.0, 10.0, power, 2 * HOUR)
    if expected is not None:
        assert end == pytest.approx(expected, rel=1e-12)
    assert r["T_tank_w [°C]"] == pytest.approx(end, rel=1e-12)
    assert r["dV_tank_w_out [m3/s]"] == D and r["E_heater [W]"] == power


def test_one_minute_steps_withdraw_the_full_hour():
    """60 s steps: 360 L and 28.700 °C, the backward-Euler recursion on the tank branch."""
    m = _valve_boiler(10.0, 10.0, 9000.0)
    df = m.analyze_dynamic(HOUR, 60, 15.0, FULL_DAY, [20.0] * 60)
    end = 15.0
    for _ in range(60):
        end = _tank_only_end(end, 10.0, 9000.0, 60)
    assert df["T_tank_w [°C]"].iloc[-1] == pytest.approx(end, rel=1e-12)
    assert end == pytest.approx(28.700, abs=5e-4)
    assert (df["dV_tank_w_out [m3/s]"] * 60).sum() * 1000 == pytest.approx(360.0, rel=1e-12)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "makeup, bypass", [(10.0, 10.0), (60.0, 39.99), (39.99, 39.99), (60.0, 30.0), (39.99, 10.0), (10.0, 40.0)]
)
@pytest.mark.parametrize("power", [0.0, 3000.0, 9000.0, 20000.0])
@pytest.mark.parametrize("T_start", [15.0, 39.5, 45.0])
@pytest.mark.parametrize("dt", [60, 3600, 7200])
@pytest.mark.parametrize("UA", [0.0, 2.0])
def test_end_temperature_is_the_first_root_from_the_start(makeup, bypass, power, T_start, dt, UA):
    """Makeup at or above the bypass (or a bypass at the target, which never mixes): no sign change
    of the balance before the accepted end.

    The thermostat is 89/90 °C; a step it cuts off ends at 90 °C, reached first by the full heater.
    """
    m = _valve_boiler(bypass, makeup, power, cut=90.0, UA=UA)
    r = m.analyze_dynamic(dt, dt, T_start, FULL_DAY, [20.0]).iloc[0]
    delivered = r["E_heater [W]"]
    assert r["solver_converged [-]"]
    case = dict(T_start=T_start, bypass=bypass, makeup=makeup, power=delivered, dt=dt, UA=UA)
    assert abs(_residual(r["T_tank_w [°C]"], **case)) <= 1e-9 * RHO_C * 0.2 * (T_start + 273.15) + 1e-6
    if delivered == power:
        _assert_first_root(r, **case)
    else:  # a cutoff ends at the bound, which the full heater reaches first
        assert r["T_tank_w [°C]"] == pytest.approx(90.0, abs=1e-6) and 0.0 <= delivered < power
        full = case | dict(power=power)
        _assert_first_root(r, **full)
        assert _residual(90.0, **full) < 0


@pytest.mark.usefixtures("whole_step_pieces")
def test_hot_makeup_above_the_bypass_still_mixes_just_above_the_target():
    """Hot makeup drives the tank through the target by itself (fourth review, finding 6): unchanged."""
    m = _valve_boiler(39.99, 60.0, 0.0, UA=2.0)
    r = m.analyze_dynamic(HOUR, HOUR, 15.0, FULL_DAY, [20.0]).iloc[0]
    assert r["T_tank_w [°C]"] == pytest.approx(40.004296071, abs=1e-9)
    case = dict(T_start=15.0, bypass=39.99, makeup=60.0, power=0.0, dt=HOUR, UA=2.0)
    _assert_first_root(r, **case)


def _step_inputs(T_start, bypass, makeup, dt, **kw):
    """Always-full 200 L tank without wall or loss, 40 °C target, service flow ``D`` (°C in)."""
    return dc.TankStepInputs(
        **(
            dict(
                tank=dc.TankProperties(0.2, 0.0, 0.0, 0.05),
                T_start_K=T_start + 273.15,
                level_start=1.0,
                dt=dt,
                plan=dc.MakeupPlan("match_outflow"),
                dV_mix_req=D,
                T_sup_K=bypass + 273.15,
                T_makeup_K=makeup + 273.15,
                T_mix_target_K=313.15,
                T_amb_K=293.15,
                sub_states={},
            )
            | kw
        )
    )


@pytest.mark.parametrize("bypass", [39.99, 39.0, 35.0, 30.0, 25.0])
@pytest.mark.parametrize("above", [0.0, 5.0])
@pytest.mark.parametrize("T_start", [15.0, 35.0, 39.0])
@pytest.mark.parametrize("cut", [40.0, 41.0, 45.0, 50.0, 60.0])
@pytest.mark.parametrize("power", [3000.0, 9000.0, 20000.0])
@pytest.mark.parametrize("dt", [3600, 7200])
def test_thermostat_cutoff_ends_at_its_bound(bypass, above, T_start, cut, power, dt):
    """roots.py: 817 steps were cut off away from the bound; here makeup at or above the bypass."""
    makeup = bypass + above
    state = dc.solve_tank_step(_step_inputs(T_start, bypass, makeup, dt), power, cut + 273.15)
    case = dict(T_start=T_start, bypass=bypass, makeup=makeup, power=power, dt=dt)
    if state.source_cut_off and state.Q_source == 0.0:
        # Warm makeup passes the bound with the source off: it ends where the makeup takes it.
        off = case | dict(power=0.0)
        assert _residual(cut, **off) <= 0 and state.T_end_K - 273.15 >= cut
        _assert_first_root({"T_tank_w [°C]": state.T_end_K - 273.15}, **off)
    elif state.source_cut_off:
        # The full source reaches the bound: its balance keeps the start's sign up to it.
        assert state.T_end_K - 273.15 == pytest.approx(cut, abs=1e-6)
        assert 0.0 < state.Q_source < power
        _assert_first_root({"T_tank_w [°C]": cut}, **case)
        assert _residual(cut, **case) < 0
    else:
        assert state.Q_source == power and state.T_end_K - 273.15 <= cut + 1e-9
        _assert_first_root({"T_tank_w [°C]": state.T_end_K - 273.15}, **case)


def test_hot_makeup_still_overheats_with_the_source_off():
    """An independent source (60 °C makeup) passes the cutoff on its own: the heater is cut to zero."""
    inputs = _step_inputs(313.0 - 273.15, 10.0, 60.0, HOUR)
    state = dc.solve_tank_step(inputs, 9000.0, 313.15)
    assert state.source_cut_off and state.Q_source == 0.0
    assert state.T_end_K > 313.15


def _fake_solves(monkeypatch, *ends_C):
    """Make the fixed-source solve return states at ``ends_C`` (°C) in turn (not roots: a broken solve)."""
    calls = iter(ends_C)
    real = dc.tank_mass_energy_residual
    monkeypatch.setattr(dc, "_solve_fixed_source", lambda inputs, Q: real(next(calls) + 273.15, inputs, Q))


@pytest.mark.parametrize(
    "power, ends, match",
    [
        (100.0, [53.6], "needs .* not less than the full source"),
        (30000.0, [53.6, 52.0], "reduced source .* not at the bound"),
        (30000.0, [53.6, 30.0], "reduced source .* not at the bound"),
    ],
    ids=["needs-more-than-full", "reduced-misses-bound", "reduced-below-bound"],
)
def test_cutoff_postconditions_reject_a_broken_solve(monkeypatch, power, ends, match):
    """A cut-off step whose solve does not end at the bound is an error, not a result."""
    inputs = _step_inputs(15.0, 10.0, 10.0, HOUR)
    _fake_solves(monkeypatch, *ends)
    with pytest.raises(RuntimeError, match=f"cutoff postcondition.*{match}"):
        dc.solve_tank_step(inputs, power, 313.15)


def test_cutoff_postcondition_rejects_a_source_off_end_below_the_bound(monkeypatch):
    """With the source off the tank must pass the bound (here 60 °C makeup does); a solve ending below fails."""
    inputs = _step_inputs(313.0 - 273.15, 10.0, 60.0, HOUR)
    _fake_solves(monkeypatch, 50.0, 39.0)
    with pytest.raises(RuntimeError, match="cutoff postcondition.*or above the bound"):
        dc.solve_tank_step(inputs, 9000.0, 313.15)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("dt", [3600, 7200])
def test_gas_tank_rejects_cold_makeup_below_the_bypass(dt):
    """GasBoilerTank shares the check: an explicit makeup below a 39.99 °C mains fails at run and snapshot."""
    m = GasBoilerTank(
        T_sup_w=39.99,
        T_mix_w_out=40.0,
        T_tank_w_lower_bound=89.0,
        T_tank_w_upper_bound=90.0,
        burner_capacity=9000.0,
        dV_mix_w_out_max=D,
    )
    m.UA_tank = 0.0
    m.T_tank_w_in_K = 283.15
    with pytest.raises(ValueError, match="several end temperatures"):
        m.analyze_dynamic(dt, dt, 15.0, FULL_DAY, [20.0])
    with pytest.raises(ValueError, match="several end temperatures"):
        m.analyze_steady(45.0, 20.0, 1000.0)
    assert m.pieces is None
    m.T_tank_w_in_K = 39.99 + 273.15
    r = m.analyze_dynamic(dt, dt, 15.0, FULL_DAY, [20.0]).iloc[0]
    delivered = r["Q_comb_w [W]"]
    case = dict(T_start=15.0, bypass=39.99, makeup=39.99, power=delivered, dt=dt, C=RHO_C * m.V_tank_full)
    assert r["solver_converged [-]"] and 0.0 < delivered < 9000.0  # the 100 L tank reaches 90 °C in the step
    assert r["T_tank_w [°C]"] == pytest.approx(90.0, abs=1e-6)
    assert abs(_residual(r["T_tank_w [°C]"], **case)) <= 1e-9 * case["C"] * 288.15 + 1e-6
    _assert_first_root(r, **(case | dict(power=9000.0)))


# -------------------------------------- V2 each subsystem declares its destruction


class _Boost:
    """Five-kelvin in-line electric preheater (fifth review, fifth.py) declaring its own destruction."""

    def step(self, ctx, ctrl, dt, T):
        return dict(T_tank_w_in_override_K=T + 5.0, E_subsystem=lambda _t, v: RHO_C * 5.0 * v)

    def calc_exergy(self, df, T0_K):
        g = RHO_C * df["dV_tank_w_in [m3/s]"]
        t = df["T_sup_w [°C]"] + 273.15
        e = df["E_sub_boost [W]"]
        xc = e + dc.flow_exergy(g, t, T0_K) - dc.flow_exergy(g, t + 5.0, T0_K)
        return dc.SubsystemExergy(columns={"Xc_boost [W]": xc}, Xc=xc, X_tot_add=e)


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize(
    "draw, boundary",
    [(FULL_DAY, 5150.430300067937), ([("00:02", "00:08", 1.0)], 4132.955184188644)],
    ids=["full", "minutes-2-8"],
)
def test_pv_system_total_includes_a_declared_device_destruction(draw, boundary):
    """Xc_sys_tot was 3,125.157 and 3,001.897 W: the booster's destruction was missing."""
    m = pv_model(subsystems={"boost": _Boost()})
    df = m.analyze_dynamic(600, 600, 45.0, draw, [20.0], I_DN_schedule=[0.0])
    r = df.iloc[0]
    assert r["solver_converged [-]"]
    assert not any(r[c + " [W]"] for c in ["E_ess_dis", "E_ess_chg", "E_inv_out", "E_pv_out"])
    # Independent boundary: water in at the mains through both ports, grid import, water out, loss, storage.
    g = RHO_C * (r["dV_tank_w_in [m3/s]"] + r["dV_mix_sup_w_in [m3/s]"])
    T0, Ts = 293.15, 288.15
    incoming = g * ((Ts - T0) - T0 * math.log(Ts / T0))
    value = incoming + r["E_grid_import [W]"] - r["X_tank_loss [W]"] - r["Xst_tank [W]"] - r["X_mix_w_out [W]"]
    assert value == pytest.approx(boundary, rel=1e-9)
    assert r["Xc_sys_tot [W]"] == pytest.approx(value, rel=1e-12)
    assert r["Xc_sub [W]"] == pytest.approx(r["Xc_boost [W]"], rel=1e-12)
    w = m.pieces["dt [s]"] / 600.0
    assert r["Xc_sys_tot [W]"] == pytest.approx((m.pieces["Xc_sys_tot [W]"] * w).sum(), rel=1e-12)


def test_subsystem_exergy_requires_a_destruction():
    with pytest.raises(TypeError, match="Xc"):
        dc.SubsystemExergy(columns={})


class _Declares(_Boost):
    def __init__(self, value):
        self.value = value

    def calc_exergy(self, df, T0_K):
        return dc.SubsystemExergy(columns={}, Xc=self.value(df))


@pytest.mark.parametrize(
    "value, match",
    [
        (lambda df: float("nan"), "finite"),
        (lambda df: df["dt [s]"] * np.nan, "finite"),
        (lambda df: df["dt [s]"].iloc[:0], "index"),
        (lambda df: df["dt [s]"].to_numpy(), "Series"),
        (lambda df: "1.0", "Series"),
        (lambda df: -1e-3, "negative"),
        (lambda df: df["dt [s]"] * 0.0 - 1.0, "negative"),
    ],
    ids=["nan", "nan-series", "short", "array", "text", "negative", "negative-series"],
)
def test_declared_destruction_is_checked_and_names_the_device(value, match):
    m = ElectricBoiler(**BASE, subsystems={"boost": _Declares(value)})
    with pytest.raises(ValueError, match=rf"'boost'.*{match}|{match}.*'boost'"):
        one_step(m)


def test_declared_destruction_within_round_off_is_accepted():
    m = ElectricBoiler(**BASE, subsystems={"boost": _Declares(lambda df: -0.5 * dc.DESTRUCTION_TOL_W)})
    assert one_step(m)["solver_converged [-]"]


class _CollectorWithoutDestruction(dc.SolarCollectorMainsPreheat):
    """A collector whose exergy model leaves out its destruction (replaces the R4 missing-``Xc_stc`` case)."""

    def calc_exergy(self, df, T0_K):
        ex = super().calc_exergy(df, T0_K)
        return dc.SubsystemExergy(columns=ex.columns, X_tot_add=ex.X_tot_add)


def test_exergy_model_without_its_destruction_fails():
    collector = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0)
    m = pv_model(subsystems={"sun": _CollectorWithoutDestruction(collector)})
    with pytest.raises(TypeError, match="Xc"):
        one_step(m)
    assert m.pieces is None


def test_collector_declares_its_destruction():
    collector = SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4)
    m = pv_model(subsystems={"sun": collector})
    df = m.analyze_dynamic(HOUR, HOUR, 45.0, FULL_DAY, [20.0], I_DN_schedule=[800.0])
    assert df["Xc_sub [W]"].iloc[0] == df["Xc_stc [W]"].iloc[0] > 0


# ------------------------------------------------- V3 PV and battery ratings

PV_BAD = [
    ("eta_pv", 1.2),
    ("eta_pv", 0.0),
    ("eta_ctrl", 1.2),
    ("eta_ctrl", 0.0),
    ("eta_ctrl", np.nan),
    ("alp_pv", 1.5),
    ("A_pv", -5.0),
    ("A_pv", 0.0),
    ("A_pv", np.inf),
    ("h_o", 0.0),
    ("beta_pv", np.nan),
    ("T_ref_pv_K", -1.0),
    ("T_ctrl_K", np.nan),
    ("T_ctrl_K", 0.0),
]
ESS_BAD = [
    ("eta_ess_dis", 1.2),
    ("eta_ess_chg", 0.0),
    ("eta_ess_chg", np.nan),
    ("T_ess_K", -300.0),
    ("C_ess_max", np.nan),
    ("C_ess_max", 0.0),
    ("SOC_max", 1.5),
    ("SOC_min", -0.1),
    ("SOC_min", 1.0),
]


@pytest.mark.parametrize("device, attr, value", [("pv", *a) for a in PV_BAD] + [("ess", *a) for a in ESS_BAD])
@pytest.mark.parametrize("when", ["attachment", "run"])
def test_invalid_pv_and_battery_ratings_are_named(device, attr, value, when):
    """eta_ctrl 1.2, eta_ess_dis 1.2 and T_ess_K −300 K gave negative destruction with solver_converged."""
    pv, ess = PhotovoltaicSystem(), EnergyStorageSystem(SOC_init=0.8)
    target = pv if device == "pv" else ess
    if attr == "SOC_min" and value >= 0.8:
        ess.SOC_init = ess.SOC_ess = 1.0
    if when == "attachment":
        setattr(target, attr, value)
        with pytest.raises(ValueError, match=rf"{device}\.{attr}"):
            EB_PV_ESS(pv=pv, ess=ess, **BASE)
        return
    m = EB_PV_ESS(pv=pv, ess=ess, **BASE)
    setattr(target, attr, value)
    with pytest.raises(ValueError, match=rf"{device}\.{attr}"):
        one_step(m, T_init=45.0)


def _bad_pv(monkeypatch: pytest.MonkeyPatch, key: str, value: Any) -> PhotovoltaicSystem:
    """A TMHP PV array whose performance reports ``key`` as ``value`` (TMHP's method, patched for one test).

    The models take TMHP's own class only, so the double patches the class
    method instead of subclassing it.
    """
    calc = PhotovoltaicSystem.calc_performance

    def calc_performance(self: PhotovoltaicSystem, *args: Any, **kw: Any) -> dict:
        return {**calc(self, *args, **kw), key: value}

    monkeypatch.setattr(PhotovoltaicSystem, "calc_performance", calc_performance)
    return PhotovoltaicSystem()


def _bad_ess(monkeypatch, soc, **kwargs):
    """A TMHP battery whose discharge reports the state of charge it holds as ``bad_soc`` (``soc`` at first).

    The models accept TMHP's battery class itself only, so the class's ``discharge`` is patched for the test: it
    reports ``bad_soc`` for a battery holding one (the model's copy shares it) and its own result otherwise.
    """
    discharge = EnergyStorageSystem.discharge

    def reporting(self, E_req_dis, dt, T0_K):
        result = discharge(self, E_req_dis, dt, T0_K)
        return {**result, "SOC_ess": self.bad_soc} if "bad_soc" in vars(self) else result

    monkeypatch.setattr(EnergyStorageSystem, "discharge", reporting)
    ess = EnergyStorageSystem(**kwargs)
    ess.bad_soc = soc
    return ess


@pytest.mark.parametrize(
    "make, name",
    [
        (lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "X_c_ctrl", -1.0), **BASE), "X_c_ctrl"),
        (lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "X_c_pv", float("nan")), **BASE), "X_c_pv"),
        (lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "X_c_pv", -1.0), **BASE), "X_c_pv = -1 W is negative"),
        (lambda mp: pv_model(ess=_bad_ess(mp, float("nan"), SOC_init=0.8)), "SOC_ess"),
        (lambda mp: pv_model(ess=_bad_ess(mp, 1.2, SOC_init=0.8)), "SOC_ess"),
        (lambda mp: pv_model(ess=_bad_ess(mp, 0.05, SOC_init=0.8)), "SOC_ess"),
    ],
    ids=["negative-ctrl", "nan-pv", "negative-pv", "nan-soc", "soc-above-max", "soc-below-min"],
)
def test_invalid_ledger_outputs_are_not_published(make, name, monkeypatch):
    """At night the load discharges the battery; in sun the PV ledger is published."""
    with pytest.raises(ValueError, match=name):
        one_step(make(monkeypatch), T_init=45.0, I_DN=0.0 if name == "SOC_ess" else 800.0)


@pytest.mark.parametrize("I", [0.0, 1e-6, 1e-4, 1.0, 100.0, 800.0, 1200.0])
@pytest.mark.parametrize("soc", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("load", [0.0, 3000.0])
def test_valid_pv_configurations_pass_the_ledger_checks(I, soc, load):
    """Night, near-zero and full sun, battery at both bounds, charging and discharging."""
    m = pv_model(ess=EnergyStorageSystem(SOC_init=soc), heater_capacity=load)
    df = m.analyze_dynamic(2 * HOUR, 600, 45.0, FULL_DAY, [20.0] * 12, I_DN_schedule=[I] * 12, I_dH_schedule=[I] * 12)
    assert np.isfinite(df["Xc_sys_tot [W]"]).all()
    assert (df["X_c_pv [W]"] >= 0.0).all() and (df["X_sol [W]"] >= df["E_pv_out [W]"]).all()


# ------------------------------------------- V4 a failed direct run publishes nothing


def _direct_state(m):
    return (list(m.time), m.dt, list(m.w_use_frac))


@pytest.mark.parametrize(
    "kwargs, error",
    [
        (dict(dhw_usage_schedule=[("00:00", "01:00", -1.0)]), ValueError),
        (dict(dhw_usage_schedule=[("00:00", "00:30", 0.5)], result_save_csv_path="__missing__"), OSError),
    ],
    ids=["bad-fraction", "csv"],
)
def test_failed_direct_gas_run_leaves_the_last_results(kwargs, error, tmp_path):
    """time=[0], dt=3600 next to the old two-element fractions; a failed CSV wrote all three."""
    m = GasBoiler()
    m.analyze_dynamic(120, 60, FULL_DAY, [20.0, 20.0])
    before = _direct_state(m)
    if "result_save_csv_path" in kwargs:
        kwargs = kwargs | dict(result_save_csv_path=str(tmp_path / "missing" / "out.csv"))
    with pytest.raises(error):
        m.analyze_dynamic(3600, 3600, T0_schedule=[20.0], **kwargs)
    assert _direct_state(m) == before


@pytest.mark.parametrize(
    "make",
    [
        lambda: ElectricBoiler(**BASE),
        lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE),
        lambda: EB_STC_preheat(stc=SolarThermalCollector(), **BASE),
        lambda: GasBoilerTank(),
        lambda: SolarAssistedGasBoiler(**noon_sun_clock()),
        lambda: pv_model(ess=EnergyStorageSystem(SOC_init=0.8)),
    ],
    ids=["eb", "stc-tank", "stc-preheat", "gas", "solar-gas", "pv"],
)
def test_failed_csv_write_leaves_every_tank_model_as_it_was(make, tmp_path):
    m = make()
    m.analyze_dynamic(120, 60, 45.0, FULL_DAY, [20.0] * 2)
    pieces, before = m.pieces, (list(m.time), m.dt, list(m.w_use_frac))
    soc = getattr(getattr(m, "ess", None), "SOC_ess", None)
    with pytest.raises(OSError):
        m.analyze_dynamic(
            HOUR, HOUR, 42.0, [], [20.0], I_DN_schedule=[800.0], result_save_csv_path=str(tmp_path / "no" / "x.csv")
        )
    assert m.pieces is pieces and (list(m.time), m.dt, list(m.w_use_frac)) == before
    assert getattr(getattr(m, "ess", None), "SOC_ess", None) == soc


# -------------------------------------------- V5 a lamp without power reports zero


def test_default_lamp_on_the_gas_tank_reports_zero_power():
    r = one_step(GasBoilerTank(uv=UVLamp()))
    assert r["E_uv [W]"] == 0.0 and r["E_sub [W]"] == 0.0


def test_lamp_switched_to_zero_watts_reports_zero_power():
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0)
    m = ElectricBoiler(**BASE, subsystems={"light": lamp})
    assert one_step(m, dt=HOUR)["E_uv [W]"] * HOUR == pytest.approx(6000.0)
    lamp.lamp_watts = 0.0
    r = one_step(m, dt=HOUR)
    assert r["E_uv [W]"] == 0.0 and r["X_uv [W]"] == 0.0


# ------------------------------------------ V6 switching counts and windows


@pytest.mark.parametrize("n", [-1, 1.9, np.inf, np.nan, "2"])
def test_lamp_switching_count_is_a_non_negative_integer(n):
    """−1 switched the lamp off, 1.9 became one switch, infinity leaked OverflowError."""
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0)
    m = ElectricBoiler(**BASE, subsystems={"light": lamp})
    lamp.num_switching = n
    with pytest.raises(ValueError, match="num_switching"):
        one_step(m, dt=HOUR)


@pytest.mark.parametrize("n, energy", [(2, 12000.0), (np.int64(1), 6000.0), (2.0, 12000.0)])
def test_valid_switching_counts_still_run(n, energy):
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0, num_switching=n)
    r = one_step(ElectricBoiler(**BASE, subsystems={"light": lamp}), dt=HOUR)
    assert r["E_uv [W]"] * HOUR == pytest.approx(energy)


@pytest.mark.parametrize(
    "make, field",
    [
        (
            lambda: GasBoilerTank(**noon_sun_clock(), stc=SolarThermalCollector(), stc_schedule=[(np.nan, 1.0)]),
            "stc_schedule",
        ),
        (lambda: GasBoilerTank(on_schedule=[(np.nan, 1.0)]), "on_schedule"),
        (
            lambda: SolarAssistedGasBoiler(
                **noon_sun_clock(), stc=SolarThermalCollector(), preheat_schedule=[(1.0, np.inf)]
            ),
            "stc_schedule",
        ),
        (lambda: ElectricBoiler(**BASE, on_schedule={"winter": [(np.nan, 1.0)]}), "on_schedule"),
    ],
    ids=["stc", "burner", "preheat", "heater"],
)
def test_invalid_operating_windows_fail_at_construction(make, field):
    with pytest.raises(ValueError, match=field):
        make()


@pytest.mark.parametrize("attr", ["stc_schedule", "on_schedule"])
def test_invalid_operating_windows_fail_in_steady_and_dynamic_calls(attr):
    """A NaN start hour passed analyze_steady (15,000 W) and only failed dynamically."""
    m = GasBoilerTank(**noon_sun_clock(), stc=SolarThermalCollector())
    setattr(m, attr, [(np.nan, 1.0)])
    with pytest.raises(ValueError, match=attr):
        m.analyze_steady(55.0, 20.0, 1000.0)
    with pytest.raises(ValueError, match=attr):
        one_step(m)


def test_collector_own_window_is_checked():
    """TMHP checks the window when the collector is built; the model checks it again when it is changed later."""
    collector = SolarThermalCollector()
    collector.preheat_start_hour = np.nan
    with pytest.raises(ValueError, match="preheat_start_hour"):
        GasBoilerTank(**noon_sun_clock(), stc=collector, stc_mode="mains_preheat")


# ------------------------------------------------- V9 mutation witnesses


def test_step_rows_publish_the_average_draw():
    """dynamic_context: publishing the instantaneous draw reported 0 for a 1 min draw in a 10 min step."""
    m = ElectricBoiler(**BASE)
    m.analyze_dynamic(600, 600, 45.0, [("00:02", "00:03", 1.0)], [20.0])
    assert list(m.w_use_frac) == [pytest.approx(0.1, rel=1e-12)]


@pytest.mark.usefixtures("whole_step_pieces")
def test_burner_window_splits_and_closes_the_burner():
    """gas_boiler_tank: ignoring on_schedule fired the burner for the whole unsplit hour."""
    m = GasBoilerTank(on_schedule=[(0.5, 1.0)])
    m.analyze_dynamic(HOUR, HOUR, 45.0, [], [20.0])
    assert m.pieces["dt [s]"].tolist() == [1800.0, 1800.0]
    assert m.pieces["Q_comb_w [W]"].iloc[0] == 0.0
    assert m.pieces["Q_comb_w [W]"].iloc[1] == pytest.approx(4707.616214814565, rel=1e-9)


def test_direct_boiler_does_not_fire_at_its_threshold():
    """gas_boiler: firing at exactly 100 W; the threshold is the largest load that stays off."""
    assert GasBoiler().analyze_steady(20.0, 100.0)["is_on"] is False
    assert GasBoiler().analyze_steady(20.0, 100.0 + 1e-9)["is_on"] is True


def test_solar_gas_boiler_uses_the_constructor_irradiance():
    """solar_assisted_gas_boiler: discarding the constructor schedule absorbed 0 W.

    The absorbed heat is TMHP's ``A · η0 · (K_b·G_b + K_d·G_d)`` for the
    collector's plane at the model's site and start time.
    """
    clock = noon_sun_clock()
    collector = SolarThermalCollector()
    m = SolarAssistedGasBoiler(**clock, stc=collector, preheat_schedule=[(0.0, 1.0)], I_DN_schedule=[800.0])
    here = dataclasses.replace(
        collector,
        latitude=clock["site"].latitude,
        longitude=clock["site"].longitude,
        utc_offset_h=clock["site"].utc_offset_h,
        start_time=clock["start_time"],
    )
    plane = here.plane_irradiance(800.0, 0.0, 0.0, 60.0)
    expected = collector.A_stc * here.absorbed_irradiance(plane)
    assert expected > 0
    assert m.analyze_dynamic(60, 60, 45.0, [], [20.0])["Q_sol_stc [W]"].tolist() == [pytest.approx(expected, rel=1e-12)]
