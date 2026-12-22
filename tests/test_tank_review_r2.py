"""Regression contracts for the second review of the storage-tank engine (PR #20).

Steps split at schedule breakpoints (S1–S3), UV lamps from both import paths
(S4), reserved result columns (S5), steady snapshots with subsystems
(S6), component temperatures (S7) and the test checker itself (S8).
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest
from tank_checks import RHO_C, flow, noon_sun_clock
from test_tank_review_fixes import _Heater, one_step, preheat
from test_tank_solar_pv import BASE, assert_closed, collector_energy_residual, pv_model

import enex_analysis.tmhp.subsystems
from enex_analysis import dynamic_context
from enex_analysis.dynamic_context import SubsystemExergy
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import SolarThermalCollector, UVLamp

HOUR = 3600


# ------------------------------------------------ S1 collector windows split

STEPS = [60, 300, 600, 900, 1800, 3600, 7200]


def totals(df: pd.DataFrame) -> dict[str, float]:
    """Volumes [L] and energies [J] over the run from step-average columns."""
    dt = df["dt [s]"].to_numpy(dtype=float)
    out = {
        "draw_L": float((flow(df, "dV_mix_w_out_req [m3/s]") * dt).sum() * 1000),
        "served_L": float((flow(df, "dV_mix_w_out [m3/s]") * dt).sum() * 1000),
        "makeup_L": float((flow(df, "dV_tank_w_in [m3/s]") * dt).sum() * 1000),
    }
    for col, key in [
        ("dV_stc [m3/s]", "collector_L"),
        ("E_stc_pump [W]", "pump_J"),
        ("Q_sol_stc [W]", "solar_J"),
        ("E_uv [W]", "uv_J"),
    ]:
        if col in df.columns:
            scale = 1000.0 if col.startswith("dV") else 1.0
            out[key] = float((df[col].to_numpy(dtype=float) * dt).sum() * scale)
    if "stc_duty [-]" in df.columns:
        out["collector_s"] = float((df["stc_duty [-]"].to_numpy(dtype=float) * dt).sum())
    return out


@pytest.mark.parametrize("dt", [60, 900, 1800, 3600])
def test_disjoint_collector_and_draw_windows_run_no_collector(dt):
    """Collector 00:00–00:30 and draw 00:30–01:00 never overlap: no collector water, pump or sun."""
    model = preheat(preheat_end_hour=0.5)
    n = HOUR // dt
    df = model.analyze_dynamic(HOUR, dt, 60.0, [("00:30", "01:00", 1.0)], [20.0] * n, I_DN_schedule=[800.0] * n)
    got = totals(df)
    assert got["collector_L"] == 0.0
    assert got["pump_J"] == 0.0
    assert got["solar_J"] == 0.0
    assert got["draw_L"] == pytest.approx(180.0, rel=1e-12)


@pytest.mark.parametrize("dt", [60, 360, 1800, 3600])
def test_the_preheat_collector_carries_water_only_while_water_is_drawn(dt):
    """A 6-minute draw puts the preheat collector in line for exactly those 6 minutes, whatever the step.

    The collector carries the makeup itself, driven by the mains: its water is
    the makeup water and no pump energy is spent.
    """
    model = preheat(preheat_end_hour=1.0)
    n = HOUR // dt
    df = model.analyze_dynamic(HOUR, dt, 60.0, [("00:00", "00:06", 1.0)], [20.0] * n, I_DN_schedule=[800.0] * n)
    got = totals(df)
    assert got["collector_s"] == pytest.approx(360.0, rel=1e-12)
    assert got["collector_L"] == pytest.approx(got["makeup_L"], rel=1e-12)
    assert got["collector_L"] > 0.0
    assert got["pump_J"] == 0.0


# -------------------------------------- S2 partial window closes the ledger


def preheat_system_residual(r: pd.Series) -> float:
    """System exergy boundary minus reported destruction [W] of a preheat electric boiler row."""
    T0 = r["T0 [°C]"] + 273.15
    Ts = r["T_sup_w [°C]"] + 273.15
    b_sup = RHO_C * ((Ts - T0) - T0 * np.log(Ts / T0))
    boundary = (
        r["X_tot [W]"]
        + r["X_sol_stc [W]"]
        + b_sup * r["dV_tank_w_in [m3/s]"]
        + r["X_mix_sup_w_in [W]"]
        - r["X_mix_w_out [W]"]
        - r["Xst_tank [W]"]
        - r["X_l_stc [W]"]
        - r["X_tank_loss [W]"]
    )
    destruction = r["Xc_stc [W]"] + r["Xc_tank [W]"] + r["Xc_mix [W]"]
    return float(boundary - destruction)


@pytest.mark.parametrize("frac", [0.1, 1.0])
@pytest.mark.parametrize("dt", [600, 1800, 3600])
def test_partial_collector_window_closes_the_system_exergy_ledger(dt, frac):
    """A collector window closing inside the step leaves no unreported mixing destruction."""
    model = preheat(preheat_end_hour=0.5)
    n = HOUR // dt
    df = model.analyze_dynamic(
        HOUR, dt, 60.0, [("00:00", "24:00", frac)], [20.0] * n, I_DN_schedule=[800.0] * n, T_sup_w_schedule=[15.0] * n
    )
    assert df["stc_active [-]"].any()
    for _, r in df.iterrows():
        scale = abs(r["X_tot [W]"]) + abs(r["X_sol_stc [W]"]) + abs(r["X_mix_w_out [W]"]) + 1.0
        assert preheat_system_residual(r) == pytest.approx(0.0, abs=1e-9 * scale)
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-8)
    assert_closed(df, model)


@pytest.mark.usefixtures("whole_step_pieces")
def test_split_step_reports_piece_count_and_flow_weighted_temperatures():
    """A step split at the window edge reports its pieces and an inlet temperature weighted by flow."""
    model = preheat(preheat_end_hour=0.5)
    r = one_step(model, frac=0.5, dt=HOUR)
    assert r["n_pieces [-]"] == 2
    pieces = model.pieces
    assert len(pieces) == 2
    w = pieces["dV_tank_w_in [m3/s]"] * pieces["dt [s]"]
    expected = (w * pieces["T_tank_w_in [°C]"]).sum() / w.sum()
    assert r["T_tank_w_in [°C]"] == pytest.approx(expected, rel=1e-12)
    assert r["T_tank_w [°C]"] == pieces["T_tank_w [°C]"].iloc[-1]
    assert r["T_tank_w_start [°C]"] == pieces["T_tank_w_start [°C]"].iloc[0]
    assert r["Xc_tank [W]"] == pytest.approx((pieces["Xc_tank [W]"] * pieces["dt [s]"]).sum() / HOUR, rel=1e-12)


# --------------------------------------------- S3 delayed refill is per piece


@pytest.mark.parametrize("dt", [60, 1800, 3600, 7200])
def test_delayed_refill_is_not_suppressed_for_whole_steps(dt):
    """Two 1-minute draws no longer block the refill for the rest of a long step."""
    model = ElectricBoiler(
        **{**BASE, "heater_capacity": 0.0, "UA_tank": 0.0},
        prevent_simultaneous_flow=True,
        dV_tank_w_in_refill=1e-4,
    )
    n = 7200 // dt
    df = model.analyze_dynamic(
        7200, dt, 20.0, [("00:30", "00:31", 1.0), ("01:30", "01:31", 1.0)], [20.0] * n, tank_level_init=0.05
    )
    got = totals(df)
    assert got["makeup_L"] == pytest.approx(202.0, rel=1e-9)
    assert got["served_L"] == pytest.approx(12.0, rel=1e-9)
    assert df["tank_level [-]"].iloc[-1] == pytest.approx(1.0, abs=1e-12)
    assert_closed(df, model)


@pytest.mark.parametrize("dt", STEPS)
def test_schedule_volumes_and_energies_do_not_depend_on_step(dt):
    """Draw, served water, makeup, UV, pump and collector water agree for every step width; the sun is the step mean."""

    from enex_analysis.solar_site import SolarClock

    def run(step: int) -> tuple[dict[str, float], float]:
        lamp = UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0, num_switching=1)
        stc = SolarThermalCollector(preheat_start_hour=0.25, preheat_end_hour=1.25)
        model = EB_STC_preheat(
            stc=stc,
            subsystems={"uv": lamp},
            **{**BASE, "heater_capacity": 0.0, "UA_tank": 0.0, "T_mix_w_out_C": 70.0},
        )
        n = 7200 // step
        df = model.analyze_dynamic(
            7200,
            step,
            30.0,
            [("00:10", "00:20", 1.0), ("01:00", "01:35", 0.4)],
            [20.0] * n,
            I_DN_schedule=[800.0] * n,
            T_sup_w_schedule=[15.0] * n,
        )
        # The weather row of a step is an interval mean: every piece of the
        # step absorbs TMHP's plane irradiance over the whole step, here
        # recomputed per step and weighted by the step's in-line time.
        placed = SolarClock.require(BASE["site"], BASE["start_time"], "test").place(stc, "test")
        absorbed = [placed.absorbed_irradiance(placed.plane_irradiance(800.0, 0.0, k * step, step)) for k in range(n)]
        in_line_s = df["stc_duty [-]"].to_numpy(dtype=float) * step
        return totals(df), float(stc.A_stc * np.dot(absorbed, in_line_s))

    (ref, _), (got, solar_J) = run(60), run(dt)
    # A target above the tank keeps the valve fully open, so the makeup equals
    # the draw and every total but the sun is fixed by the schedules alone.
    for key, value in ref.items():
        if key != "solar_J":
            assert got[key] == pytest.approx(value, rel=1e-9, abs=1e-9), key
    assert got["solar_J"] == pytest.approx(solar_J, rel=1e-12)
    # Collector window 00:15–01:15: 5 min of the full draw and 15 min of the
    # 40 % draw, both warmed well below the storage limit, so the collector is
    # in line for 20 min and carries their makeup; no pump energy is spent.
    assert ref["uv_J"] == pytest.approx(12000.0, rel=1e-12)
    assert ref["collector_s"] == pytest.approx(1200.0, rel=1e-12)
    assert ref["pump_J"] == 0.0
    assert ref["collector_L"] == pytest.approx(300 * 0.1 + 900 * 0.04, rel=1e-12)
    assert ref["makeup_L"] == pytest.approx(600 * 0.1 + 2100 * 0.04, rel=1e-12)


def test_unsplit_steps_report_one_piece():
    """Grid-aligned schedules never split a step."""
    model = preheat()
    df = model.analyze_dynamic(1800, 60, 60.0, [("00:10", "00:20", 1.0)], [20.0] * 30, I_DN_schedule=[800.0] * 30)
    assert (df["n_pieces [-]"] == 1).all()
    assert len(model.pieces) == len(df)


# ----------------------------------------------- S4 UV lamp import identity

# The vendored TMHP package is importable as top-level ``tmhp`` only after
# ``enex_analysis`` has put it on the path.
TMHP_UV = importlib.import_module("tmhp.subsystems").UVLamp


@pytest.mark.parametrize(
    "lamp_cls",
    [
        pytest.param(enex_analysis.tmhp.subsystems.UVLamp, id="enex_analysis.tmhp"),
        pytest.param(TMHP_UV, id="tmhp"),
    ],
)
@pytest.mark.parametrize("dt", [60, 300, 3600, 7200])
def test_uv_lamp_from_either_import_path_is_step_averaged(lamp_cls, dt):
    """A lamp from either import path uses 12 kJ over two hours at every step width."""
    lamp = lamp_cls(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0, num_switching=1)
    model = ElectricBoiler(**BASE, subsystems={"uv": lamp})
    assert isinstance(model._subsystems["uv"], dynamic_context.UVLampAdapter)
    df = model.analyze_dynamic(7200, dt, 45.0, [], [20.0] * (7200 // dt))
    assert (df["E_uv [W]"] * df["dt [s]"]).sum() == pytest.approx(12000.0, rel=1e-12)


# ------------------------------------------------- S5 reserved result names


def test_subsystem_name_that_shadows_a_core_column_is_rejected():
    """A subsystem named ``tank`` would overwrite the total ``Q_sub_tank [W]``."""
    with pytest.raises(ValueError, match="reserved"):
        ElectricBoiler(**BASE, subsystems={"tank": _Heater()})


class _Column(_Heater):
    """Custom subsystem reporting one chosen result column."""

    def __init__(self, column: str) -> None:
        self.column = column

    def assemble_results(self, ctx, ctrl, state, T):
        return {self.column: 1.0}


@pytest.mark.parametrize("column", ["T_tank_w [°C]", "E_tot [W]", "E_heater [W]", "Q_sub_tank [W]", "n_pieces [-]"])
def test_subsystem_result_column_that_shadows_a_core_column_is_rejected(column):
    """A subsystem column must not overwrite a column the host reports."""
    model = ElectricBoiler(**BASE, subsystems={"c": _Column(column)})
    with pytest.raises(ValueError, match="reserved|both report"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


class _Exergy(_Heater):
    """Custom subsystem with its own exergy column."""

    def __init__(self, column: str, value: float) -> None:
        self.column, self.value = column, value

    def assemble_results(self, ctx, ctrl, state, T):
        return {}

    def calc_exergy(self, df, T0_K):
        return SubsystemExergy(
            columns={self.column: df["dt [s]"] * 0 + self.value},
            Xc=self.value,
            X_tot_add=10.0,
            X_in_tank_add=10.0 - self.value,
        )


def test_two_subsystems_reporting_one_exergy_column_are_rejected():
    """Two subsystems writing ``Xc_custom [W]`` would keep only the last one."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy("Xc_custom [W]", 1.0), "b": _Exergy("Xc_custom [W]", 2.0)})
    with pytest.raises(ValueError, match="both report"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


@pytest.mark.parametrize("column", ["Xc_tank [W]", "X_tot [W]", "T_tank_w [°C]", "Xst_tank [W]"])
def test_subsystem_exergy_column_that_shadows_a_host_column_is_rejected(column):
    """A subsystem exergy column must not overwrite a host column."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy(column, 1.0)})
    with pytest.raises(ValueError, match="reserved"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


class _Rule(_Column):
    """Custom subsystem reporting one column and an aggregation rule of its choice."""

    def __init__(self, column: str, aggregation: dict) -> None:
        self.column, self.aggregation = column, aggregation


SPLIT_RUN = (HOUR, HOUR, 45.0, [("00:10", "00:20", 1.0)], [20.0])


@pytest.mark.parametrize("rule", [{"dt [s]": "first"}, {"T_tank_w [°C]": "mean"}, {"E_heater [W]": "last"}])
def test_subsystem_aggregation_of_a_host_column_is_rejected(rule):
    """A subsystem may not change how the host's columns are aggregated (dt would become 3,000 s)."""
    model = ElectricBoiler(**BASE, subsystems={"c": _Rule("x [-]", rule)})
    with pytest.raises(ValueError, match="aggregation"):
        model.analyze_dynamic(*SPLIT_RUN)


def test_subsystem_aggregation_of_another_subsystems_column_is_rejected():
    """Subsystem b may not set the rule of the column that subsystem a reports."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Rule("x [-]", {}), "b": _Rule("y [-]", {"x [-]": "first"})})
    with pytest.raises(ValueError, match="aggregation"):
        model.analyze_dynamic(*SPLIT_RUN)


def test_two_subsystem_aggregations_of_one_column_are_rejected():
    model = ElectricBoiler(
        **BASE, subsystems={"a": _Rule("x [-]", {"z [-]": "last"}), "b": _Rule("y [-]", {"z [-]": "first"})}
    )
    with pytest.raises(ValueError, match="aggregation"):
        model.analyze_dynamic(*SPLIT_RUN)


@pytest.mark.usefixtures("whole_step_pieces")
def test_subsystem_aggregation_of_its_own_column_is_used():
    """A subsystem's rule for its own column applies to split steps."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Rule("x [-]", {"x [-]": "sum"})})
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["n_pieces [-]"].iloc[0] == 3
    assert df["x [-]"].iloc[0] == 3.0


def test_subsystem_exergy_column_that_overwrites_another_subsystems_result_is_rejected():
    """b's exergy column must not replace the result column a reported (1 silently became 2)."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Column("X_custom [W]"), "b": _Exergy("X_custom [W]", 2.0)})
    with pytest.raises(ValueError, match="result column"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


def test_subsystem_exergy_column_that_overwrites_its_own_result_is_rejected():
    class _Both(_Exergy):
        def assemble_results(self, ctx, ctrl, state, T):
            return {self.column: 1.0}

    model = ElectricBoiler(**BASE, subsystems={"a": _Both("X_custom [W]", 2.0)})
    with pytest.raises(ValueError, match="result column"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


class _When(_Column):
    """Reports its column only in pieces starting before or after ``t_split``."""

    def __init__(self, column: str, early: bool) -> None:
        self.column, self.early = column, early

    def assemble_results(self, ctx, ctrl, state, T):
        return {self.column: 1.0} if (ctx.current_time_s < 60) == self.early else {}


def test_two_subsystems_reporting_one_column_in_different_steps_are_rejected():
    """A column written by a in step 1 and by b in step 2 would mix two devices in one column."""
    model = ElectricBoiler(**BASE, subsystems={"a": _When("x [-]", True), "b": _When("x [-]", False)})
    with pytest.raises(ValueError, match="both report"):
        model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0])


# ------------------------------------------- S6 steady snapshots with devices


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: GasBoilerTank(**noon_sun_clock(), stc=SolarThermalCollector()), id="gas-collector"),
        pytest.param(lambda: GasBoilerTank(uv=UVLamp(lamp_watts=100.0, exposure_sec=60.0)), id="gas-uv"),
        pytest.param(lambda: EB_STC_preheat(stc=SolarThermalCollector(), **BASE), id="eb-preheat"),
        pytest.param(lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE), id="eb-loop"),
        pytest.param(lambda: pv_model(), id="eb-pv"),
    ],
)
def test_steady_snapshot_with_dynamic_devices_has_no_exergy(make):
    """A steady snapshot has no subsystem or PV state, so it carries no exergy columns (none invented)."""
    model = make()
    df = model.analyze_steady(55.0, 20.0, 1000.0, return_dict=False)
    assert not [c for c in df.columns if c.startswith(("X", "Q_tank_w_out"))]


# ------------------------------------------------ S7 component temperatures


@pytest.mark.parametrize("T_exh", [-273.15, -300.0, np.nan, np.inf])
def test_invalid_exhaust_temperature_is_rejected(T_exh):
    with pytest.raises(ValueError, match="T_exh"):
        GasBoilerTank(T_exh=T_exh)


@pytest.mark.parametrize("T_inv", [-10.0, 0.0, np.nan, np.inf])
def test_invalid_inverter_temperature_is_rejected(T_inv):
    with pytest.raises(ValueError, match="T_inv_K"):
        pv_model(T_inv_K=T_inv)


@pytest.mark.parametrize(
    "kw",
    [
        dict(T_tank_w_upper_bound_C=np.nan),
        dict(T_tank_w_lower_bound_C=np.inf),
        dict(T_tank_w_lower_bound_C=-300.0),
        dict(T_sup_w_C=np.nan),
        dict(T_tank_w_in_C=-280.0),
        dict(T_mix_w_out_C=np.nan),
        dict(T_tank_w_lower_bound_C=70.0, T_tank_w_upper_bound_C=60.0),
    ],
)
def test_invalid_electric_boiler_temperatures_are_rejected(kw):
    with pytest.raises(ValueError, match="T_"):
        ElectricBoiler(**{**BASE, **kw})


@pytest.mark.parametrize(
    "kw",
    [dict(T_tank_w_upper_bound=np.nan), dict(T_sup_w=-274.0), dict(T_mix_w_out=np.inf)],
)
def test_invalid_gas_tank_temperatures_are_rejected(kw):
    with pytest.raises(ValueError, match="T_"):
        GasBoilerTank(**kw)


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (lambda: GasBoilerTank(), "T_exh", -273.15),
        (lambda: pv_model(), "T_inv_K", -10.0),
        (lambda: ElectricBoiler(**BASE), "T_tank_w_upper_bound", np.nan),
    ],
)
def test_temperatures_changed_after_construction_are_rechecked(make, attr, value):
    """A component temperature set after construction is checked again before a run."""
    model = make()
    setattr(model, attr, value)
    with pytest.raises(ValueError, match="T_"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (lambda: GasBoilerTank(), "T_exh", -273.15),
        (lambda: ElectricBoiler(**BASE), "T_tank_w_upper_bound", np.nan),
        (lambda: ElectricBoiler(**BASE), "T_mix_w_out_K", -1.0),
    ],
)
def test_temperatures_changed_after_construction_are_rechecked_in_steady(make, attr, value):
    """The steady snapshot checks component temperatures again, like analyze_dynamic."""
    model = make()
    setattr(model, attr, value)
    with pytest.raises(ValueError, match="T_"):
        model.analyze_steady(55.0, 20.0, 1000.0)


# ------------------------------------- S8 collector guards and test checker


def test_preheat_idle_without_makeup():
    """Without makeup no water passes the collector: it is bypassed and reports no flow."""
    model = preheat()
    r = one_step(model, frac=0.0)
    assert r["dV_tank_w_in [m3/s]"] == 0.0
    assert not r["stc_active [-]"]
    assert r["E_stc_pump [W]"] == 0.0
    assert r["dV_stc [m3/s]"] == 0.0
    r = one_step(model, T_sup=40.0)
    assert r["dV_tank_w_in [m3/s]"] == 0.0
    assert r["E_stc_pump [W]"] == 0.0


def test_preheat_outlet_above_the_protections_bypasses_the_collector():
    """A tiny makeup would leave the collector near its ~130 °C stagnation temperature: the storage limit
    and the boiling protection bypass the collector, and the tank receives the mains."""
    r = one_step(preheat(), frac=0.001)
    assert r["dV_tank_w_in [m3/s]"] > 0
    assert r["stc_limit_hold [-]"] and r["stc_boil_protected [-]"]
    assert not r["stc_active [-]"]
    assert r["E_stc_pump [W]"] == 0.0 and r["dV_stc [m3/s]"] == 0.0
    assert r["T_tank_w_in [°C]"] == 15.0


def test_tank_loop_outlet_above_the_boiling_point_keeps_the_pump_off():
    """The tank-loop collector obeys the same boiling protection; with the lock-out off only boiling acts."""
    collector = SolarThermalCollector(dV_stc_w=1e-6, T_stc_lockout=None)
    r = one_step(EB_STC_tank(stc=collector, **BASE), frac=0.0)
    assert r["stc_boil_protected [-]"] and not r["stc_stagnation_lockout [-]"] and not r["stc_limit_hold [-]"]
    assert not r["stc_active [-]"]
    assert r["E_stc_pump [W]"] == 0.0 and r["Q_sub_tank [W]"] == 0.0


def test_flow_checker_rejects_missing_column():
    """The checker never reads a missing flow as zero."""
    with pytest.raises(KeyError, match="missing"):
        flow(pd.DataFrame(index=[0]), "missing")


def test_flow_checker_keeps_nan():
    """The checker never reads a NaN flow as zero."""
    assert np.isnan(flow(pd.DataFrame({"f": [np.nan, 1.0]}), "f")[0])


# ------------------------------- S9 period-edge breakpoints and split ratios


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("dt", [3600, 18000])
def test_draw_starting_at_midnight_is_split_off_a_step_spanning_midnight(dt):
    """A 00:00–01:00 draw on a 5 h grid: the step 20:00–01:00 is cut at the day edge, not lost."""
    model = ElectricBoiler(**BASE)
    n = 90000 // dt
    df = model.analyze_dynamic(n * dt, dt, 55.0, [("00:00", "01:00", 0.5)], [20.0] * n)
    assert totals(df)["draw_L"] == pytest.approx(2 * 3600 * 0.5 * 0.1, rel=1e-12)
    if dt == 18000:
        assert df["n_pieces [-]"].iloc[-1] == 2


@pytest.mark.usefixtures("whole_step_pieces")
@pytest.mark.parametrize("make", [lambda: ElectricBoiler(**BASE), lambda: GasBoilerTank()], ids=["eb", "gas"])
def test_split_rows_recompute_efficiency_from_their_averaged_columns(make):
    """The ratio of a split row (former X_eff_sys, #17) is the ratio of its averaged rates, not the mean of piece ratios."""
    model = make()
    df = model.analyze_dynamic(4 * HOUR, HOUR, 45.0, [("00:20", "00:50", 1.0), ("02:10", "02:40", 0.7)], [20.0] * 4)
    split = df[df["n_pieces [-]"] > 1]
    assert len(split) == 2
    eb = isinstance(model, ElectricBoiler)
    num = "X_mix_w_out [W]" if eb else "X_comb_w [W]"
    ratio = "X_ratio_mix_out_gross [-]" if eb else "X_ratio_comb_out_gross [-]"
    np.testing.assert_allclose(split[ratio], split[num] / split["X_tot [W]"], rtol=1e-12)
