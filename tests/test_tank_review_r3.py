"""Regression contracts for the third review of the storage-tank engine (PR #20).

T1 inlet overrides, T2 ownership of converted electricity, T3 PV ledger
totals, T4 mixing valve at a hot cold port, T6 split-row ratios, T7 live
configuration, T9 aggregation witnesses.  T5 and the frame-reprocessing
tests of T6 went with the public reprocessing path (fourth review).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tank_checks import RHO_C, energy_residual, noon_sun_clock
from test_tank_review_fixes import one_step, preheat
from test_tank_review_r2 import SPLIT_RUN, _Column, _Exergy, _Rule, preheat_system_residual
from test_tank_solar_pv import BASE, assert_closed, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SubsystemExergy, flow_exergy
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, SolarThermalCollector, UVLamp

HOUR = 3600


# ----------------------------------------------------- T1 inlet overrides


class _InlineHeater:
    """Electric heater on the makeup line raising the mains by 5 K, with its own exergy ledger."""

    def step(self, ctx, ctrl, dt, T_in):
        return {"T_tank_w_in_override_K": T_in + 5.0, "E_subsystem": lambda _T, dV: RHO_C * 5.0 * dV}

    def calc_exergy(self, df, T0_K):
        G = RHO_C * df["dV_tank_w_in [m3/s]"]
        T = df["T_sup_w [°C]"] + 273.15
        E = df["E_sub_boost [W]"]
        Xc = (E + flow_exergy(G, T, T0_K) - flow_exergy(G, T + 5.0, T0_K)).where(E > 0, 0.0)
        return SubsystemExergy(columns={"Xc_boost [W]": Xc}, Xc=Xc, X_tot_add=E)


def _inlet_devices(keys):
    collector = SolarCollectorMainsPreheat(SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0))
    devices = {"stc": collector, "boost": _InlineHeater()}
    return ElectricBoiler(**BASE, subsystems={k: devices[k] for k in keys})


@pytest.mark.parametrize("keys", [("stc", "boost"), ("boost", "stc")])
def test_two_inlet_overrides_in_one_piece_are_rejected(keys):
    """Two devices heating the makeup line both received the mains: 900–1,181 W were silently lost."""
    with pytest.raises(ValueError, match="override the makeup inlet"):
        one_step(_inlet_devices(keys))


@pytest.mark.parametrize("key", ["stc", "boost"])
def test_each_inlet_override_alone_closes_inlet_energy_and_exergy(key):
    """Either device alone bills exactly the heat it adds to the makeup and closes the system ledger."""
    r = one_step(_inlet_devices((key,)))
    G = RHO_C * r["dV_tank_w_in [m3/s]"]
    solar = r.get("Q_sol_stc [W]", 0.0) - r.get("Q_l_stc [W]", 0.0)
    assert r["E_sub [W]"] + solar == pytest.approx(G * (r["T_tank_w_in [°C]"] - 15.0), rel=1e-12, abs=1e-9)
    for col in ["X_sol_stc", "X_l_stc", "Xc_stc", "Xc_boost"]:
        r[col + " [W]"] = r.get(col + " [W]", 0.0)
    assert preheat_system_residual(r) - r["Xc_boost [W]"] == pytest.approx(0.0, abs=1e-9)
    assert r["solver_converged [-]"]


@pytest.mark.usefixtures("whole_step_pieces")
def test_inlet_override_check_runs_per_piece():
    """Overrides in different pieces are fine: only one device heats the makeup at a time."""

    class _Late(_InlineHeater):
        def step(self, ctx, ctrl, dt, T_in):
            out = super().step(ctx, ctrl, dt, T_in)
            return out if ctx.current_time_s >= 1800 else {**out, "T_tank_w_in_override_K": None, "E_subsystem": 0.0}

        def breakpoints(self, t0, t1):
            return [1800.0] if t0 < 1800.0 < t1 else []

    collector = SolarCollectorMainsPreheat(SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=0.5))
    model = ElectricBoiler(**BASE, subsystems={"stc": collector, "boost": _Late()})
    df = model.analyze_dynamic(HOUR, HOUR, 60.0, [("00:00", "01:00", 1.0)], [20.0], I_DN_schedule=[800.0])
    assert df["n_pieces [-]"].iloc[0] == 2
    assert_closed(df, model)


# ------------------------------------- T2 ownership of converted electricity


def _with_lamp(extra):
    lamp = UVLamp(lamp_watts=100.0, exposure_sec=3600.0, period_sec=3600.0, num_switching=1)
    return ElectricBoiler(**BASE, subsystems={"lamp": lamp, "extra": extra})


@pytest.mark.parametrize(
    "extra, match",
    [
        pytest.param(_Column("X_uv [W]"), "derives from 'E_uv", id="result"),
        pytest.param(_Exergy("X_uv [W]", 2.0), "electricity of subsystem 'lamp'", id="exergy"),
        pytest.param(_Rule("E_custom [W]", {"X_uv [W]": "sum"}), "belongs to subsystem 'lamp'", id="rule"),
    ],
)
def test_lamp_exergy_converted_by_the_host_belongs_to_the_lamp(extra, match):
    """X_uv derives from the lamp's E_uv: another device may not replace it (1→100 W, 100→2 W, 100→300 W)."""
    with pytest.raises(ValueError, match=match):
        _with_lamp(extra).analyze_dynamic(*SPLIT_RUN)


@pytest.mark.usefixtures("whole_step_pieces")
def test_lamp_alone_reports_its_electricity_as_exergy():
    df = _with_lamp(_Column("E_custom [W]")).analyze_dynamic(*SPLIT_RUN)
    assert df["n_pieces [-]"].iloc[0] == 3
    assert df["E_uv [W]"].iloc[0] == df["X_uv [W]"].iloc[0] == 100.0


@pytest.mark.parametrize("column", ["X_heater [W]", "X_stc_pump [W]"])
def test_converted_columns_of_the_host_and_of_the_collector_are_owned(column):
    """X_heater belongs to the host; X_stc_pump to the collector, not to a third device."""
    model = EB_STC_tank(
        stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE, subsystems={"x": _Exergy(column, 1.0)}
    )
    with pytest.raises(ValueError, match="reserved|electricity of subsystem 'stc'"):
        one_step(model)


def test_collector_may_report_its_own_converted_pump_exergy():
    """The built-in collector writes X_stc_pump next to the host's conversion of its E_stc_pump."""
    model = EB_STC_tank(stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE)
    r = one_step(model, T_init=40.0)
    assert r["E_stc_pump [W]"] > 0
    assert r["X_stc_pump [W]"] == r["E_stc_pump [W]"]


def test_the_mains_preheat_collector_draws_no_electricity():
    """The mains pressure drives the preheat collector: its pump power and exergy are 0 and E_tot is the heater."""
    model = EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE)
    r = one_step(model, T_init=40.0)
    assert r["stc_active [-]"]
    assert r["E_stc_pump [W]"] == r["X_stc_pump [W]"] == 0.0
    assert r["E_tot [W]"] == r["E_heater [W]"]
    assert r["X_tot [W]"] == r["X_heater [W]"]


def test_subsystem_result_named_like_internal_refill_state_is_kept():
    """The refill hysteresis is run state, not a row entry: a result '_is_refilling' survives."""
    df = ElectricBoiler(**BASE, subsystems={"c": _Column("_is_refilling")}).analyze_dynamic(*SPLIT_RUN)
    assert df["_is_refilling"].iloc[0] == 1.0
    assert "_is_refilling" not in ElectricBoiler(**BASE).analyze_dynamic(*SPLIT_RUN).columns


# ----------------------------------------------------- T3 PV ledger inputs

PV_TERMS = ["X_c_pv [W]", "X_c_ctrl [W]", "X_c_ess [W]", "X_c_inv [W]", "X_sol [W]", "E_grid_import [W]"]


def _pv_run(draws):
    model = pv_model()
    return model, model.analyze_dynamic(HOUR, HOUR, 45.0, draws, [20.0], I_DN_schedule=[500.0])


def test_pv_split_totals_are_the_time_average_of_the_piece_totals():
    """Totals are linear, so the row's sums of averages equal the averages of the pieces' sums."""
    model, df = _pv_run(SPLIT_RUN[3])
    w = model.pieces["dt [s]"] / HOUR
    for col in ["Xc_sys_tot [W]", "X_tot_sys [W]"]:
        assert df[col].iloc[0] == pytest.approx((model.pieces[col] * w).sum(), rel=1e-12)
    terms = ["Xc_tank [W]", "Xc_mix [W]", *PV_TERMS[:4]]
    assert df["Xc_sys_tot [W]"].iloc[0] == pytest.approx(df[terms].sum(axis=1).iloc[0], rel=1e-12)


def test_pv_without_collector_needs_no_collector_destruction():
    _, df = _pv_run(SPLIT_RUN[3])
    assert "Xc_stc [W]" not in df.columns
    assert np.isfinite(df["Xc_sys_tot [W]"]).all()


# ----------------------------------------------- T6 reprocessing pieces

DRAWS = [("00:10", "00:20", 1.0), ("01:00", "01:40", 0.4)]
COLLECTOR = dict(preheat_start_hour=0.0, preheat_end_hour=1.5)
#: The tank loop at a loop flow of its own (the mains-preheat collector carries the makeup flow).
LOOP_COLLECTOR = COLLECTOR | {"dV_stc_w": 3e-4}


def _lamp():
    return UVLamp(lamp_watts=100.0, exposure_sec=600.0, period_sec=3600.0, num_switching=1)


MODELS = {
    "electric": lambda: ElectricBoiler(**BASE, subsystems={"uv": _lamp()}),
    "gas": lambda: GasBoilerTank(uv=_lamp(), dV_mix_w_out_max=1e-4),
    "pv": lambda: pv_model(ess=EnergyStorageSystem(SOC_init=0.55)),
    "loop": lambda: EB_STC_tank(stc=SolarThermalCollector(**LOOP_COLLECTOR), **BASE),
    "preheat": lambda: EB_STC_preheat(stc=SolarThermalCollector(**COLLECTOR), **BASE),
    "solar-gas": lambda: SolarAssistedGasBoiler(
        **noon_sun_clock(), stc=SolarThermalCollector(**COLLECTOR), stc_mode="mains_preheat", dV_mix_w_out_max=1e-4
    ),
}


@pytest.mark.usefixtures("whole_step_pieces")
def test_ratio_of_a_split_row_is_never_an_average_of_piece_ratios():
    """A zero-denominator piece made the averaged ratio NaN; the step ratio is 0.4594."""
    model = ElectricBoiler(**{**BASE, "on_schedule": {"winter": [(0.0, 100.0 / 3600.0)]}})
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["X_ratio_mix_out_gross [-]"].iloc[0] == pytest.approx(0.459408, abs=5e-7)
    assert model.pieces["X_ratio_mix_out_gross [-]"].isna().any()
    assert df["X_ratio_mix_out_gross [-]"].iloc[0] == df["X_mix_w_out [W]"].iloc[0] / df["X_tot [W]"].iloc[0]


@pytest.mark.parametrize("name", list(MODELS))
def test_split_row_ratios_are_recomputed_from_the_row(name):
    """Each model's split-row ratios come from the row's own integrated rates, never piece averages."""
    model = MODELS[name]()
    df = model.analyze_dynamic(2 * HOUR, HOUR, 45.0, DRAWS, [20.0, 20.0], I_DN_schedule=[600.0, 600.0])
    assert (df["n_pieces [-]"] > 1).all()
    pd.testing.assert_frame_equal(model._ratio_columns(df.copy()), df, check_exact=True)


def test_steady_snapshot_still_has_no_stored_exergy():
    """A steady snapshot has no start state, so its stored exergy is zero."""
    model = ElectricBoiler(**BASE)
    snap = model.analyze_steady(50.0, 20.0, 200.0, return_dict=False)
    assert (snap["Xst_tank [W]"] == 0.0).all()


# ------------------------------------------- T4 valve at a hot cold port

TARGET_K = 313.15


@pytest.mark.parametrize("T_cold", [TARGET_K - 1.0, TARGET_K, TARGET_K + 1.0])
def test_valve_fraction_is_continuous_in_the_tank_temperature(T_cold):
    """The hot fraction jumped from 1 to 0 as the tank crossed a mains at the target."""
    T = np.linspace(TARGET_K - 25.0, TARGET_K + 25.0, 200001)
    f = np.array([dc.valve_hot_fraction(t, T_cold, TARGET_K) for t in T])
    assert ((f >= 0) & (f <= 1)).all()
    assert np.abs(np.diff(f)).max() < 2e-3
    if T_cold >= TARGET_K:
        assert (f == 0).all()
    else:
        assert (f[T <= TARGET_K] == 1).all()


@pytest.mark.parametrize("pre", [False, True], ids=["electric", "preheat"])
@pytest.mark.parametrize("T_init", [20.0, 35.0, 39.0, 40.0, 41.0])
def test_mains_at_target_supplies_the_service_alone(pre, T_init):
    """With 40 °C mains a 20 °C tank used to deliver 21.5 °C water (and unmet heat) the mains alone meets."""
    model = preheat(preheat_end_hour=24) if pre else ElectricBoiler(**BASE)
    r = one_step(model, T_init=T_init, dt=120, T_sup=40.0)
    assert r["dV_tank_w_out [m3/s]"] == 0.0
    assert r["dV_mix_sup_w_in [m3/s]"] == r["dV_mix_w_out [m3/s]"] == r["dV_mix_w_out_req [m3/s]"] > 0
    assert r["T_mix_w_out [°C]"] == 40.0
    assert r["Q_mix_w_out_unmet [W]"] == 0.0
    assert_closed(r.to_frame().T.infer_objects(), model)


@pytest.mark.parametrize("dt", [60, 120, 3600])
@pytest.mark.parametrize("T_init", [39.4, 39.5, 39.6])
@pytest.mark.parametrize("T_sup", [39.99, 40.0])
def test_tank_crossing_the_target_has_a_root_at_every_step(dt, T_init, T_sup):
    """dt 120 and 3,600 s stopped with a 63,400 J residual at 313.15 K; the residual check stays."""
    n = HOUR // dt
    model = preheat(preheat_end_hour=24)
    df = model.analyze_dynamic(
        HOUR, dt, T_init, [("00:00", "00:02", 1.0)], [20.0] * n, I_DN_schedule=[800.0] * n, T_sup_w_schedule=[T_sup] * n
    )
    assert df["solver_converged [-]"].all()
    assert_closed(df, model)
    served = (df["dV_mix_w_out [m3/s]"] * df["dt [s]"]).sum()
    assert served == pytest.approx(120.0 * 1e-4, rel=1e-12)


# -------------------------------------------------- T7 live configuration

DIRECT_DRAW = (HOUR, HOUR, [("00:00", "01:00", 1.0)], [20.0])


@pytest.mark.parametrize(
    "T0, Q, match", [(np.nan, 200.0, "T0"), (-273.15, 200.0, "T0"), (20.0, np.nan, "Q_heat"), (20.0, np.inf, "Q_heat")]
)
def test_direct_boiler_steady_rejects_invalid_state(T0, Q, match):
    """NaN dead state or heat target reported converged=True; 0 K raised ZeroDivisionError."""
    with pytest.raises(ValueError, match=match):
        GasBoiler().analyze_steady(T0, Q)


@pytest.mark.parametrize(
    "attr, value",
    [("T_exh", np.nan), ("eta_comb", 1.1), ("eta_comb", np.nan), ("dV_w_serv_m3s", np.nan), ("T_comb_setpoint", 10.0)],
)
def test_direct_boiler_rechecks_configuration_on_every_call(attr, value):
    model = GasBoiler()
    setattr(model, attr, value)
    with pytest.raises(ValueError, match=attr):
        model.analyze_dynamic(*DIRECT_DRAW)
    with pytest.raises(ValueError, match=attr):
        model.analyze_steady(20.0, 5000.0)


def test_direct_boiler_uses_the_current_mains_temperature():
    """T_sup_w 15 → 25 °C kept the stale Kelvin copy: 12,558 W instead of 8,372 W for 0.1 L/s to 45 °C."""
    model = GasBoiler()
    model.T_sup_w = 25.0
    r = model.analyze_dynamic(*DIRECT_DRAW).iloc[0]
    assert r["T_sup_w [°C]"] == 25.0
    assert r["Q_comb_load [W]"] == pytest.approx(RHO_C * 1e-4 * (45.0 - 25.0), rel=1e-12)
    assert r["Q_w_serv_unmet [W]"] == 0.0


def _gas():
    return GasBoilerTank()


def _electric():
    return ElectricBoiler(**BASE)


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (_gas, "burner_capacity", -1000.0),
        (_gas, "burner_capacity", np.nan),
        (_gas, "eta_comb", 1.1),
        (_gas, "eta_comb", np.nan),
        (_gas, "T_sup_w", np.nan),
        (_gas, "T_tank_w_in_K", np.nan),
        (_gas, "dV_mix_w_out_max", np.nan),
        (_electric, "heater_capacity", -1.0),
        (_electric, "heater_capacity", np.nan),
        (_electric, "T_sup_w", np.nan),
        (_electric, "UA_tank", np.nan),
        (lambda: pv_model(), "eta_inv", 1.5),
    ],
)
def test_tank_models_recheck_configuration_on_every_call(make, attr, value):
    """-1,000 W burner gave -1,034 W destruction and converged; NaN mains reached both snapshots."""
    model = make()
    model.analyze_dynamic(*SPLIT_RUN)
    setattr(model, attr, value)
    with pytest.raises(ValueError, match=attr.split("_K")[0]):
        model.analyze_dynamic(*SPLIT_RUN)
    with pytest.raises(ValueError, match=attr.split("_K")[0]):
        model.analyze_steady(55.0, 20.0, 1000.0)


@pytest.mark.parametrize("make", [_gas, _electric])
@pytest.mark.parametrize(
    "args", [(np.nan, 20.0, 200.0), (55.0, np.nan, 200.0), (55.0, -273.15, 200.0), (55.0, 20.0, np.inf)]
)
def test_tank_steady_snapshot_rejects_invalid_state(make, args):
    with pytest.raises(ValueError, match="T_tank_w|T0|Q_heat"):
        make().analyze_steady(*args, return_dict=False)


@pytest.mark.parametrize("make, mains", [(_gas, 10.0), (_electric, 15.0)])
def test_tank_models_use_the_current_mains_temperature(make, mains):
    """The dynamic run used the constructor's Kelvin copy after T_sup_w changed.

    The electric boiler's makeup is its own setting; it is raised with the mains, because makeup
    colder than the bypass is rejected (sixth review, see test_tank_review_r6).
    """
    model = make()
    model.T_sup_w = mains + 5.0
    if make is _electric:
        model.T_tank_w_in_K = mains + 5.0 + 273.15
    r = model.analyze_dynamic(*SPLIT_RUN).iloc[0]
    assert r["T_sup_w [°C]"] == mains + 5.0
    if make is _gas:
        assert r["T_tank_w_in [°C]"] == pytest.approx(mains + 5.0, abs=1e-12)
    assert model.analyze_steady(55.0, 20.0, 1000.0)["T_sup_w [°C]"] == mains + 5.0


def test_idle_streams_keep_their_undefined_temperatures():
    """Validation does not touch the NaN temperature of a stream that does not flow."""
    r = one_step(ElectricBoiler(**BASE), frac=0.0)
    assert np.isnan(r["T_mix_w_out [°C]"])
    assert r["solver_converged [-]"]


# --------------------------------------- T9 aggregation and piece witnesses


@pytest.mark.usefixtures("whole_step_pieces")
def test_unequal_pieces_close_the_row_energy_balance():
    """Flow-weighted outlet temperature needs the piece duration (176,596 J error without it)."""
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(HOUR, HOUR, 55.0, [("00:00", "00:07", 1.0), ("00:07", "00:30", 0.4)], [20.0])
    assert df["n_pieces [-]"].iloc[0] == 3
    widths = model.pieces["dt [s]"].to_numpy()
    out = model.pieces["dV_tank_w_out [m3/s]"].to_numpy()
    assert len(set(widths)) == 3 and (out[:2] > 0).all()
    assert abs(energy_residual(df, model, "E_heater [W]")[0]) < 1e-2
    assert_closed(df, model)


def test_row_residuals_are_the_sum_of_piece_residuals():
    """Solver residuals add up over the pieces (an average hid 62 % of the energy residual)."""
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(HOUR, HOUR, 55.0, [("00:00", "00:07", 1.0), ("00:07", "00:30", 0.4)], [20.0])
    for col in ["r_energy_tank [J]", "r_mass_tank [m3]"]:
        assert df[col].iloc[0] == pytest.approx(model.pieces[col].sum(), rel=1e-12, abs=1e-300)
    assert model.pieces["r_energy_tank [J]"].abs().sum() > 0


def test_breakpoints_within_a_microsecond_are_merged():
    """Cuts 0.5 μs apart are one breakpoint; a 0.5 μs piece is not solved."""

    class _Cuts(_Exergy):
        def breakpoints(self, t0, t1):
            return [t0, t0 + 1e-7, 60.0, 60.0 + 5e-7, 60.0 + 2e-6, t1 - 1e-7, t1]

    model = ElectricBoiler(**BASE, subsystems={"cuts": _Cuts("Xc_cuts [W]", 0.0)})
    model.analyze_dynamic(120, 120, 45.0, [], [20.0])
    np.testing.assert_allclose(model.pieces["dt [s]"], [60.0, 2e-6, 60.0 - 2e-6], rtol=0, atol=1e-9)


@pytest.mark.usefixtures("whole_step_pieces")
def test_level_band_refill_resumes_after_a_draw_within_the_step():
    """The refill hysteresis carries from piece to piece: it pauses for the draw and then reaches 0.9."""
    model = ElectricBoiler(
        **{
            **BASE,
            "heater_capacity": 0.0,
            "UA_tank": 0.0,
            "tank_always_full": False,
            "tank_level_lower_bound": 0.4,
            "tank_level_upper_bound": 0.9,
            "prevent_simultaneous_flow": True,
            "dV_tank_w_in_refill": 1e-4,
        }
    )
    model.analyze_dynamic(1800, 1800, 20.0, [("00:05", "00:06", 1.0)], [20.0], tank_level_init=0.4)
    np.testing.assert_allclose(model.pieces["tank_level [-]"], [0.55, 0.52, 0.9], rtol=1e-12)
    assert model.pieces["dV_tank_w_in [m3/s]"].iloc[1] == 0.0


@pytest.mark.usefixtures("whole_step_pieces")
def test_cutoff_inside_a_step_switches_the_next_piece_off(monkeypatch):
    """Without the thermostat tolerance only the cutoff state keeps the burner off (12,578 W otherwise)."""
    monkeypatch.setattr(dc, "THERMOSTAT_TOL_K", 0.0)
    model = GasBoilerTank(
        **noon_sun_clock(), stc=SolarThermalCollector(preheat_start_hour=0.0), T_sup_w=10.0, dV_mix_w_out_max=1e-4
    )
    model.analyze_dynamic(7200, 7200, 45.0, [("01:00", "02:00", 1.0)], [20.0], I_DN_schedule=[400.0])
    p = model.pieces
    assert len(p) == 2
    assert 65.0 - 1e-9 < p["T_tank_w [°C]"].iloc[0] < 65.0
    assert p["Q_comb_w [W]"].iloc[0] > 0
    assert p["Q_comb_w [W]"].iloc[1] == 0.0


@pytest.mark.usefixtures("whole_step_pieces")
def test_partial_window_collector_outlet_is_flow_weighted():
    """An idle last piece must not make the step's collector outlet NaN: it is the active piece's outlet."""
    model = preheat(preheat_end_hour=0.5)
    r = one_step(model, frac=0.1, dt=HOUR)
    p = model.pieces
    w = p["dV_stc [m3/s]"] * p["dt [s]"]
    assert np.isnan(p["T_stc_w_out [°C]"].iloc[-1])
    for col in ["T_stc_w_in [°C]", "T_stc_w_out [°C]", "T_stc_pump_w_out [°C]", "T_stc [°C]"]:
        assert r[col] == pytest.approx((p[col] * w).sum() / w.sum(), rel=1e-12)
    active = p[w > 0]
    assert len(active) == 1
    assert r["T_stc_w_out [°C]"] == pytest.approx(active["T_stc_w_out [°C]"].iloc[0], rel=1e-12)
    assert r["T_stc_w_out [°C]"] > 15.0


def test_rule_for_another_subsystems_exergy_column_is_rejected():
    """b may not aggregate a's exergy column Xc_aux (summed to 3 W otherwise)."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy("Xc_aux [W]", 1.0), "b": _Rule("x", {"Xc_aux [W]": "sum"})})
    with pytest.raises(ValueError, match="belongs to subsystem 'a'"):
        model.analyze_dynamic(*SPLIT_RUN)
