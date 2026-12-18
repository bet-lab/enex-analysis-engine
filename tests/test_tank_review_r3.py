"""Regression contracts for the third review of the storage-tank engine (PR #20).

T1 inlet overrides, T2 ownership of converted electricity, T3 PV ledger
inputs, T4 mixing valve at a hot cold port, T5 re-post-processing split rows,
T6 reprocessing pieces, T7 live configuration, T9 aggregation witnesses.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from tank_checks import RHO_C, energy_residual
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
        return SubsystemExergy(columns={"Xc_boost [W]": Xc}, X_tot_add=E)


def _inlet_devices(keys):
    collector = SolarCollectorMainsPreheat(
        SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=24.0, dV_stc_w=1e-4)
    )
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


def test_inlet_override_check_runs_per_piece():
    """Overrides in different pieces are fine: only one device heats the makeup at a time."""

    class _Late(_InlineHeater):
        def step(self, ctx, ctrl, dt, T_in):
            out = super().step(ctx, ctrl, dt, T_in)
            return out if ctx.current_time_s >= 1800 else {**out, "T_tank_w_in_override_K": None, "E_subsystem": 0.0}

        def breakpoints(self, t0, t1):
            return [1800.0] if t0 < 1800.0 < t1 else []

    collector = SolarCollectorMainsPreheat(
        SolarThermalCollector(preheat_start_hour=0.0, preheat_end_hour=0.5, dV_stc_w=1e-4)
    )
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


@pytest.mark.parametrize("make", [lambda: EB_STC_tank, lambda: EB_STC_preheat])
def test_collector_may_report_its_own_converted_pump_exergy(make):
    """The built-in collector writes X_stc_pump next to the host's conversion of its E_stc_pump."""
    model = make()(stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE)
    r = one_step(model, T_init=40.0)
    assert r["E_stc_pump [W]"] > 0
    assert r["X_stc_pump [W]"] == r["E_stc_pump [W]"]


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


@pytest.mark.parametrize("draws", [[], SPLIT_RUN[3]], ids=["single", "split"])
@pytest.mark.parametrize("column", PV_TERMS)
def test_pv_postprocess_rejects_a_missing_ledger_term(draws, column):
    """Without X_c_pv the single-row total silently lost 1,646 W; without X_sol it raised KeyError."""
    model, df = _pv_run(draws)
    assert df["n_pieces [-]"].iloc[0] == (1 if not draws else 3)
    with pytest.raises(ValueError, match=re.escape(column)):
        model.postprocess_exergy(df.drop(columns=column))


def test_pv_postprocess_rejects_a_missing_tank_destruction():
    model, df = _pv_run([])
    with pytest.raises(ValueError, match=re.escape("Xc_mix [W]")):
        model._system_totals(df.drop(columns="Xc_mix [W]"))


@pytest.mark.parametrize("draws", [[], SPLIT_RUN[3]], ids=["single", "split"])
def test_pv_nan_term_propagates_to_the_destruction_total(draws):
    """A NaN destruction term gives a NaN total on single and split rows alike."""
    model, df = _pv_run(draws)
    df["X_c_pv [W]"] = np.nan
    assert np.isnan(model.postprocess_exergy(df)["Xc_sys_tot [W]"].iloc[0])


def test_pv_split_totals_are_the_time_average_of_the_piece_totals():
    """Totals are linear, so the row's sums of averages equal the averages of the pieces' sums."""
    model, df = _pv_run(SPLIT_RUN[3])
    w = model.pieces["dt [s]"] / HOUR
    for col in ["Xc_sys_tot [W]", "X_tot_sys [W]"]:
        assert df[col].iloc[0] == pytest.approx((model.pieces[col] * w).sum(), rel=1e-12)
    edited = df.copy()
    edited["X_c_inv [W]"] += 5.0
    assert model.postprocess_exergy(edited)["Xc_sys_tot [W]"].iloc[0] == pytest.approx(
        df["Xc_sys_tot [W]"].iloc[0] + 5.0, rel=1e-12
    )


def test_pv_without_collector_needs_no_collector_destruction():
    model, df = _pv_run(SPLIT_RUN[3])
    assert "Xc_stc [W]" not in df.columns
    pd.testing.assert_frame_equal(model.postprocess_exergy(df), df)


# -------------------------------------- T5 re-post-processing split rows


class _PieceOnly(_Exergy):
    """Exergy model that holds only for single pieces (fully mixed outlet, piece widths)."""

    def calc_exergy(self, df, T0_K):
        if not np.allclose(df["T_tank_w [°C]"], df["T_tank_w_out [°C]"]):
            raise ValueError("expected well-mixed piece T_out=T_end")
        if (df["dt [s]"] > 3000).any():
            raise ValueError("expected piece widths <= 3000")
        return super().calc_exergy(df, T0_K)


def test_postprocess_runs_piece_calculations_on_single_rows_only():
    """Re-post-processing an unchanged split result passed T_end 50.2 vs T_out 41.7 °C and dt 3,600 s."""
    model = ElectricBoiler(**BASE, subsystems={"extra": _PieceOnly("Xc_aux [W]", 1.0)})
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["n_pieces [-]"].tolist() == [3]
    assert model.pieces["dt [s]"].tolist() == [600.0, 600.0, 2400.0]
    pd.testing.assert_frame_equal(model.postprocess_exergy(df), df)


def test_postprocess_keeps_index_and_order_of_a_mixed_frame():
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(4 * HOUR, HOUR, 45.0, [("00:10", "00:20", 1.0), ("02:00", "03:00", 0.5)], [20.0] * 4)
    assert df["n_pieces [-]"].tolist() == [3, 1, 1, 1]
    shuffled = df.iloc[[2, 0, 3, 1]].set_axis(["c", "a", "d", "b"])
    shuffled["X_mix_w_out [W]"] = -1.0
    out = model.postprocess_exergy(shuffled)
    assert out.index.tolist() == ["c", "a", "d", "b"]
    assert out["n_pieces [-]"].tolist() == [1, 3, 1, 1]
    assert out.loc["a", "X_mix_w_out [W]"] == -1.0
    expected = df["X_mix_w_out [W]"].iloc[[2, 3, 1]].to_numpy()
    np.testing.assert_allclose(out.loc[["c", "d", "b"], "X_mix_w_out [W]"], expected, rtol=1e-12)
    assert out.loc["a", "X_eff_sys [-]"] == -1.0 / out.loc["a", "X_tot [W]"]


# ----------------------------------------------- T6 reprocessing pieces

DRAWS = [("00:10", "00:20", 1.0), ("01:00", "01:40", 0.4)]
COLLECTOR = dict(preheat_start_hour=0.0, preheat_end_hour=1.5, dV_stc_w=3e-4)


def _lamp():
    return UVLamp(lamp_watts=100.0, exposure_sec=600.0, period_sec=3600.0, num_switching=1)


MODELS = {
    "electric": lambda: ElectricBoiler(**BASE, subsystems={"uv": _lamp()}),
    "gas": lambda: GasBoilerTank(uv=_lamp(), dV_mix_w_out_max=1e-4),
    "pv": lambda: pv_model(ess=EnergyStorageSystem(SOC_init=0.55)),
    "loop": lambda: EB_STC_tank(stc=SolarThermalCollector(**COLLECTOR), **BASE),
    "preheat": lambda: EB_STC_preheat(stc=SolarThermalCollector(**COLLECTOR), **BASE),
    "solar-gas": lambda: SolarAssistedGasBoiler(
        stc=SolarThermalCollector(**COLLECTOR), stc_mode="mains_preheat", dV_mix_w_out_max=1e-4
    ),
}


@pytest.mark.parametrize("name", list(MODELS))
def test_steps_from_pieces_reproduces_the_run(name):
    """The documented recipe gives the run's rows, ratios included (0.4594 had become NaN)."""
    model = MODELS[name]()
    df = model.analyze_dynamic(2 * HOUR, HOUR, 45.0, DRAWS, [20.0, 20.0], I_DN_schedule=[600.0, 600.0])
    assert (df["n_pieces [-]"] > 1).all()
    pd.testing.assert_frame_equal(model.steps_from_pieces(model.pieces), df, check_exact=True)


def test_ratio_of_a_split_row_is_never_an_average_of_piece_ratios():
    """A zero-denominator piece made the averaged ratio NaN; the step ratio is 0.4594."""
    model = ElectricBoiler(**{**BASE, "on_schedule": {"winter": [(0.0, 100.0 / 3600.0)]}})
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["X_eff_sys [-]"].iloc[0] == pytest.approx(0.459408, abs=5e-7)
    low = dc.aggregate_pieces(model.postprocess_exergy(model.pieces), model._aggregation_rules(), float(HOUR))
    assert np.isnan(low["X_eff_sys [-]"].iloc[0])
    assert model.postprocess_exergy(low)["X_eff_sys [-]"].iloc[0] == df["X_eff_sys [-]"].iloc[0]
    assert model.steps_from_pieces(model.pieces)["X_eff_sys [-]"].iloc[0] == df["X_eff_sys [-]"].iloc[0]


@pytest.mark.parametrize("name", list(MODELS))
def test_low_level_aggregation_leaves_split_ratios_undefined(name):
    """Finite piece ratios are not averaged either: the split row's ratio is NaN until recomputed."""
    model = MODELS[name]()
    df = model.analyze_dynamic(2 * HOUR, HOUR, 45.0, DRAWS, [20.0, 20.0], I_DN_schedule=[600.0, 600.0])
    ratios = [c for c in ["X_eff_sys [-]", "cop_grid [-]", "ex_eff_sys [-]"] if c in df.columns]
    low = dc.aggregate_pieces(model.pieces, model._aggregation_rules(), float(HOUR))
    assert np.isfinite(df[ratios[0]]).all()
    for col in ratios:
        assert low[col].isna().all()
    pd.testing.assert_frame_equal(model.postprocess_exergy(low)[ratios], df[ratios])


START_STATE = ["T_tank_w_start [°C]", "tank_level_start [-]", "dt [s]"]


@pytest.mark.parametrize(
    "dropped", [[c] for c in START_STATE] + [START_STATE[:2], START_STATE], ids=lambda c: "+".join(c)
)
def test_pieces_without_their_start_state_are_rejected(dropped):
    """Pieces lacking T_tank_w_start were taken for a steady snapshot: stored exergy 103.1 W became 0."""
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["Xst_tank [W]"].iloc[0] > 100.0
    pieces = model.pieces.drop(columns=dropped)
    with pytest.raises(ValueError, match=re.escape(repr(dropped[0]))):
        model.steps_from_pieces(pieces)
    with pytest.raises(ValueError, match=re.escape(repr(dropped[0]))):
        model.postprocess_exergy(pieces)
    with pytest.raises(ValueError, match=re.escape(repr(dropped[0]))):
        model.postprocess_exergy(df.drop(columns=dropped))


def test_steps_from_pieces_needs_the_step_column():
    """Without step [-] the pieces cannot be grouped; the error names the column instead of a KeyError."""
    model = ElectricBoiler(**BASE)
    model.analyze_dynamic(*SPLIT_RUN)
    with pytest.raises(ValueError, match=re.escape(repr("step [-]"))):
        model.steps_from_pieces(model.pieces.drop(columns="step [-]"))


def test_steady_snapshot_still_has_no_stored_exergy():
    """Only frames without any dynamic column are steady snapshots."""
    model = ElectricBoiler(**BASE)
    snap = model.analyze_steady(50.0, 20.0, 200.0, return_dict=False)
    assert (model.postprocess_exergy(snap)["Xst_tank [W]"] == 0.0).all()


def test_steps_from_pieces_needs_a_step_width():
    with pytest.raises(ValueError, match="dt_s"):
        ElectricBoiler(**BASE).steps_from_pieces(pd.DataFrame({"step [-]": [0]}))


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
    model = preheat(dV_stc_w=1e-4, preheat_end_hour=24) if pre else ElectricBoiler(**BASE)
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
    model = preheat(dV_stc_w=1e-4, preheat_end_hour=24)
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
        (lambda: pv_model(), "_eta_inv", 1.5),
    ],
)
def test_tank_models_recheck_configuration_on_every_call(make, attr, value):
    """-1,000 W burner gave -1,034 W destruction and converged; NaN mains reached both snapshots."""
    model = make()
    df = model.analyze_dynamic(*SPLIT_RUN)
    setattr(model, attr, value)
    with pytest.raises(ValueError, match=attr.strip("_").split("_K")[0]):
        model.analyze_dynamic(*SPLIT_RUN)
    with pytest.raises(ValueError, match=attr.strip("_").split("_K")[0]):
        model.analyze_steady(55.0, 20.0, 1000.0)
    with pytest.raises(ValueError, match=attr.strip("_").split("_K")[0]):
        model.postprocess_exergy(df)


@pytest.mark.parametrize("make", [_gas, _electric])
@pytest.mark.parametrize(
    "args", [(np.nan, 20.0, 200.0), (55.0, np.nan, 200.0), (55.0, -273.15, 200.0), (55.0, 20.0, np.inf)]
)
def test_tank_steady_snapshot_rejects_invalid_state(make, args):
    with pytest.raises(ValueError, match="T_tank_w|T0|Q_heat"):
        make().analyze_steady(*args, return_dict=False)


@pytest.mark.parametrize("make, mains", [(_gas, 10.0), (_electric, 15.0)])
def test_tank_models_use_the_current_mains_temperature(make, mains):
    """The dynamic run used the constructor's Kelvin copy after T_sup_w changed."""
    model = make()
    model.T_sup_w = mains + 5.0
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


def test_cutoff_inside_a_step_switches_the_next_piece_off(monkeypatch):
    """Without the thermostat tolerance only the cutoff state keeps the burner off (12,578 W otherwise)."""
    monkeypatch.setattr(dc, "THERMOSTAT_TOL_K", 0.0)
    model = GasBoilerTank(stc=SolarThermalCollector(preheat_start_hour=0.0), T_sup_w=15.0, dV_mix_w_out_max=1e-4)
    model.analyze_dynamic(7200, 7200, 45.0, [("01:00", "02:00", 1.0)], [20.0], I_DN_schedule=[120.0])
    p = model.pieces
    assert len(p) == 2
    assert p["T_tank_w [°C]"].iloc[0] < 65.0
    assert p["Q_comb_w [W]"].iloc[0] > 0
    assert p["Q_comb_w [W]"].iloc[1] == 0.0


def test_reprocessing_corrects_single_rows_of_an_edited_mixed_frame():
    """Single rows are recomputed from their states; the split row keeps its integrated value."""
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(2 * HOUR, HOUR, 45.0, SPLIT_RUN[3], [20.0, 20.0])
    df["X_mix_w_out [W]"] = -1.0
    assert model.postprocess_exergy(df)["X_mix_w_out [W]"].tolist() == [-1.0, 0.0]


def test_partial_window_collector_outlet_is_flow_weighted():
    """An idle last piece must not make the step's collector outlet NaN (15.3725 °C)."""
    model = preheat(preheat_end_hour=0.5)
    r = one_step(model, frac=0.1, dt=HOUR)
    p = model.pieces
    w = p["dV_stc [m3/s]"] * p["dt [s]"]
    assert np.isnan(p["T_stc_w_out [°C]"].iloc[-1])
    for col in ["T_stc_w_in [°C]", "T_stc_w_out [°C]", "T_stc_pump_w_out [°C]", "T_stc [°C]"]:
        assert r[col] == pytest.approx((p[col] * w).sum() / w.sum(), rel=1e-12)
    assert r["T_stc_w_out [°C]"] == pytest.approx(15.3725, abs=1e-4)


def test_rule_for_another_subsystems_exergy_column_is_rejected():
    """b may not aggregate a's exergy column Xc_aux (summed to 3 W otherwise)."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy("Xc_aux [W]", 1.0), "b": _Rule("x", {"Xc_aux [W]": "sum"})})
    with pytest.raises(ValueError, match="belongs to subsystem 'a'"):
        model.analyze_dynamic(*SPLIT_RUN)
