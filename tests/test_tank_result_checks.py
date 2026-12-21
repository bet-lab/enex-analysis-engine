"""Contracts for numbers the engine reads back or hands out at its edges.

D1 the PV performance and battery charge or discharge results are checked as
returned and used as Python floats by the routing, the DC balance, the state
of charge bounds and the row; D2 the standalone step solve and the thermostat
take only finite temperatures, hours and windows (absolute temperatures also
above 0 K), naming the first bad window; D3 the public helpers
``TankProperties.heat_capacity`` and ``valve_hot_fraction`` compute with the
Python floats of their arguments, and the step solve uses a subclass's
``heat_capacity``; D4 a power, heat, exergy or destruction column (a name
ending in ``[W]``) that a sum or time average carried beyond the float range
rejects the run before anything is published; D5 a masked schedule entry is reported
before a type error of an earlier element.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import pytest
from test_tank_review_r5 import _bad_ess, _bad_pv
from test_tank_review_r6 import FULL_DAY, _boiler, _inputs
from test_tank_solar_pv import BASE, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem

# ------------------------------------------------------- D1 PV and battery results


def _cast_pv(monkeypatch: pytest.MonkeyPatch, cast: Any, **kw: Any) -> PhotovoltaicSystem:
    """A TMHP PV array whose controller output is returned as ``cast`` of the value TMHP computed.

    TMHP's method is patched for one test: the models take TMHP's own class
    only.
    """
    calc = PhotovoltaicSystem.calc_performance

    def calc_performance(self: PhotovoltaicSystem, *args: Any, **kwargs: Any) -> dict:
        out = calc(self, *args, **kwargs)
        return {**out, "E_ctrl_out": cast(out["E_ctrl_out"])}

    monkeypatch.setattr(PhotovoltaicSystem, "calc_performance", calc_performance)
    return PhotovoltaicSystem(**kw)


def _sun_row(monkeypatch: pytest.MonkeyPatch, cast: Any) -> pd.Series:
    # A horizontal array without incidence losses under 1,000 W/m² of diffuse sky
    # sees exactly 1,000 W/m², so it makes 20 m² × 0.15 × 1,000 W/m² = 3,000 W.
    pv = _cast_pv(monkeypatch, cast, A_pv=20.0, eta_pv=0.15, beta_pv=0.0, eta_ctrl=1.0, pv_tilt=0.0, b0_pv=0.0)
    model = EB_PV_ESS(pv=pv, eta_inv=1.0, **(BASE | dict(heater_capacity=3000.5)))
    return model.analyze_dynamic(600, 600, 45.0, [], [20.0], I_DN_schedule=[0.0], I_dH_schedule=[1000.0]).iloc[0]


@pytest.mark.parametrize("cast", [float, np.float16, np.float32], ids=["float", "float16", "float32"])
def test_a_numpy_controller_output_closes_the_dc_bus(cast, monkeypatch):
    """A float16 3,000 W controller output sent 3,000.5 W to the inverter and bought 0 W from the grid."""
    row = _sun_row(monkeypatch, cast)
    assert row["E_ctrl_out [W]"] == 3000.0
    assert row["E_tot [W]"] == 3000.5
    assert row["E_grid_import [W]"] == 0.5
    assert row["E_dc_to_inv [W]"] == 3000.0
    dc_residual = (
        row["E_ctrl_out [W]"] + row["E_ess_dis [W]"] - row["E_ess_chg [W]"] - row["E_dc_to_inv [W]"] - row["E_dump [W]"]
    )
    assert dc_residual == 0.0


def test_a_float16_state_of_charge_below_the_bound_is_rejected(monkeypatch):
    """np.float16(0.5) passed the 0.50005 lower bound at its own precision and was published as 0.5."""
    model = pv_model(ess=_bad_ess(monkeypatch, np.float16(0.5), SOC_init=0.8, SOC_min=0.50005))
    with pytest.raises(ValueError, match=r"SOC_ess = 0\.5 left \[SOC_min, SOC_max\]"):
        model.analyze_dynamic(600, 600, 45.0, [], [20.0], I_DN_schedule=[0.0])


@pytest.mark.parametrize(
    "make, term",
    [
        (lambda mp: pv_model(ess=_bad_ess(mp, True, SOC_init=0.8)), "battery discharge result SOC_ess"),
        (
            lambda mp: pv_model(ess=_bad_ess(mp, np.complex64(complex(0.7, np.nan)), SOC_init=0.8)),
            "battery discharge result SOC_ess",
        ),
        (
            lambda mp: pv_model(ess=_bad_ess(mp, np.timedelta64(1, "ns"), SOC_init=0.8)),
            "battery discharge result SOC_ess",
        ),
        (
            lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "X_c_ctrl", np.complex64(complex(1, np.nan))), **BASE),
            "PV performance result X_c_ctrl",
        ),
        (lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "X_c_ctrl", True), **BASE), "PV performance result X_c_ctrl"),
        (lambda mp: EB_PV_ESS(pv=_bad_pv(mp, "E_ctrl_out", np.nan), **BASE), "PV performance result E_ctrl_out"),
    ],
    ids=["soc-bool", "soc-complex-nan", "soc-timedelta", "ctrl-complex-nan", "ctrl-bool", "ctrl-out-nan"],
)
def test_a_device_result_that_is_no_finite_real_is_named(make, term, monkeypatch):
    """True was published as SOC 1.0 and complex NaN as 0.699999988; a complex destruction made the total NaN."""
    with pytest.raises(ValueError, match=rf"{term} = .* is not a finite real number in the piece starting at 0\.0 s"):
        make(monkeypatch).analyze_dynamic(600, 600, 45.0, [], [20.0], I_DN_schedule=[0.0])


def test_a_missing_result_term_is_named(monkeypatch):
    """A PV performance without ``X_c_ctrl`` (TMHP's method, patched for this test) is named."""
    calc = PhotovoltaicSystem.calc_performance

    def calc_performance(self: PhotovoltaicSystem, *args: Any, **kw: Any) -> dict:
        out: dict = calc(self, *args, **kw)
        del out["X_c_ctrl"]
        return out

    monkeypatch.setattr(PhotovoltaicSystem, "calc_performance", calc_performance)
    with pytest.raises(ValueError, match=r"PV performance result lacks X_c_ctrl in the piece starting at 0\.0 s"):
        EB_PV_ESS(pv=PhotovoltaicSystem(), **BASE).analyze_dynamic(600, 600, 45.0, [], [20.0])


@pytest.mark.parametrize(
    "bad",
    [np.float16(0.5), True, np.complex64(complex(0.7, np.nan))],
    ids=["float16-below-bound", "bool", "complex-nan"],
)
def test_a_rejected_battery_result_keeps_the_last_results_and_state_of_charge(bad, monkeypatch):
    """A failed run leaves the published pieces and the battery's state of charge as they were."""
    ess = _bad_ess(monkeypatch, 0.6, SOC_init=0.8, SOC_min=0.50005)
    model = pv_model(ess=ess)
    model.analyze_dynamic(600, 600, 45.0, [], [20.0], I_DN_schedule=[0.0])
    pieces, soc = model.pieces.copy(), ess.SOC_ess
    ess.bad_soc = bad
    with pytest.raises(ValueError, match="SOC_ess"):
        model.analyze_dynamic(1200, 600, 45.0, FULL_DAY, [20.0, 20.0], I_DN_schedule=[0.0, 0.0])
    pd.testing.assert_frame_equal(model.pieces, pieces, check_exact=True)
    assert ess.SOC_ess == soc


def test_published_pv_and_battery_columns_are_python_floats():
    row = pv_model(ess=EnergyStorageSystem(SOC_init=0.8)).analyze_dynamic(
        600, 600, 45.0, [], [20.0], I_DN_schedule=[0.0]
    )
    assert row["SOC_ess [-]"].dtype == np.float64
    assert row["E_ctrl_out [W]"].dtype == np.float64


# ------------------------------------------- D2 standalone step and thermostat


@pytest.mark.parametrize("name", ["T_mix_target_K", "T_sup_K", "T_makeup_K", "T_amb_K", "T_start_K"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_step_inputs_take_only_finite_absolute_temperatures(name, value):
    """A NaN service target drew the same water and reported 0 W unmet heat; +inf reported +inf."""
    with pytest.raises(ValueError, match=rf"{name} must be finite and above 0 K"):
        replace(_inputs(15.0, 15.0), **{name: value})


def test_a_finite_target_still_reports_the_unmet_heat():
    state = dc.solve_tank_step(_inputs(15.0, 15.0), 0.0)
    assert state.Q_unmet == pytest.approx(5980.0, rel=1e-9)


@pytest.mark.parametrize("value", [math.nan, math.inf, 0.0])
def test_the_residual_takes_only_a_finite_absolute_end_temperature(value):
    with pytest.raises(ValueError, match="T_end_K must be finite and above 0 K"):
        dc.tank_mass_energy_residual(value, _inputs(15.0, 15.0), 0.0)


@pytest.mark.parametrize("name, value", [("Q_source", math.nan), ("Q_source", math.inf), ("alp", math.nan)])
def test_the_residual_takes_only_a_finite_source_and_fraction(name, value):
    kw: dict[str, Any] = {"Q_source": 0.0, name: value}
    with pytest.raises(ValueError, match=rf"{name} must be finite"):
        dc.tank_mass_energy_residual(310.0, _inputs(15.0, 15.0), **kw)


@pytest.mark.parametrize(
    "args, name",
    [
        ((45.0, 50.0, 60.0, False, 1.0, [(0.0, math.inf)]), r"on_schedule\[0\] hours must be finite"),
        ((45.0, 50.0, 60.0, False, 1.0, [(math.nan, 24.0)]), r"on_schedule\[0\] hours must be finite"),
        ((45.0, 50.0, 60.0, False, math.nan, [(0.0, 24.0)]), "hour must be finite"),
        ((45.0, 50.0, 60.0, False, math.inf, [(0.0, 24.0)]), "hour must be finite"),
        ((math.nan, 50.0, 60.0, False, 1.0, [(0.0, 24.0)]), "T_tank_w_C must be finite"),
        ((45.0, math.nan, 60.0, False, 1.0, [(0.0, 24.0)]), "T_lower must be finite"),
        ((45.0, 50.0, math.inf, False, 1.0, [(0.0, 24.0)]), "T_upper must be finite"),
    ],
    ids=["inf-window-end", "nan-window-start", "nan-hour", "inf-hour", "nan-tank", "nan-lower", "inf-upper"],
)
def test_the_thermostat_takes_only_finite_numbers(args, name):
    """(0, inf) heated (True) and a NaN window start or hour turned the source off (False)."""
    with pytest.raises(ValueError, match=name):
        dc.determine_heat_source_on_off(*args)


@pytest.mark.parametrize(
    "windows, message",
    [
        ([(0.0, 24.0), ("x", 1.0), (0.0, math.inf)], r"on_schedule\[1\] start hour must be a real number"),
        ([(0.0, 24.0), (0.0, math.inf), ("x", 1.0)], r"on_schedule\[1\] hours must be finite"),
        ([(math.nan, 1.0), (0.0, 1.0, 2.0)], r"on_schedule\[0\] hours must be finite"),
        ([(0.0, 1.0), (0.0, 1.0, 2.0), (math.nan, 1.0)], r"on_schedule\[1\] must be a \(start hour, end hour\) pair"),
    ],
    ids=["type-before-later-inf", "inf-before-later-type", "nan-before-later-pair", "pair-before-later-nan"],
)
def test_the_first_bad_window_is_named_whatever_is_wrong(windows, message):
    for call in (
        lambda: dc.check_hp_schedule_active(1.0, windows),
        lambda: dc.determine_heat_source_on_off(45.0, 50.0, 60.0, False, 1.0, windows),
        lambda: dc.check_hour_windows("on_schedule", windows),
    ):
        with pytest.raises(ValueError, match=message):
            call()


# ------------------------------------------------------- D3 public helpers


def test_heat_capacity_computes_with_the_python_float_of_the_level():
    """TankProperties(.2, 0, 2, .05).heat_capacity(np.float16(.5)) was inf instead of 418,600 J/K."""
    tank = dc.TankProperties(0.2, 0.0, 2.0, 0.05)
    got = tank.heat_capacity(np.float16(0.5))
    assert type(got) is float
    assert got == tank.heat_capacity(0.5) == 418600.0


@pytest.mark.parametrize("level", [True, "0.5", None, math.nan, math.inf, np.complex64(0.5)])
def test_heat_capacity_rejects_a_level_that_is_no_finite_real(level):
    with pytest.raises(ValueError, match="level must be"):
        dc.TankProperties(0.2, 0.0, 2.0, 0.05).heat_capacity(level)


def test_valve_hot_fraction_computes_with_the_python_floats_of_the_temperatures():
    """valve_hot_fraction(320., np.float16(300.), 300.01) was 0 instead of 0.0005."""
    got = dc.valve_hot_fraction(320.0, np.float16(300.0), 300.01)
    assert type(got) is float
    assert got == dc.valve_hot_fraction(320.0, 300.0, 300.01) == pytest.approx(0.0005, rel=1e-9)


@pytest.mark.parametrize("position", [0, 1, 2])
@pytest.mark.parametrize("value", [True, math.nan, math.inf, 0.0, -1.0])
def test_valve_hot_fraction_rejects_a_temperature_that_is_no_finite_absolute_real(position, value):
    args = [320.0, 300.0, 310.0]
    args[position] = value
    name = ("T_hot_K", "T_cold_K", "T_target_K")[position]
    with pytest.raises(ValueError, match=name):
        dc.valve_hot_fraction(*args)


class _InsulatedTank(dc.TankProperties):
    """A tank whose ``heat_capacity`` adds 100,000 J/K to the default."""

    def heat_capacity(self, level):
        return super().heat_capacity(level) + 100000.0


def test_the_step_solve_stores_energy_with_an_overridden_heat_capacity():
    """200 L, 45 °C, no loss or draw, 3 kW for 3,600 s: the solve read the default heat capacity, not the
    override, and rose 12.900 K instead of 11.524 K, storing 1.29 MJ more than the 10.8 MJ supplied."""
    inputs = replace(_inputs(15.0, 15.0), tank=_InsulatedTank(0.2, 0.0, 0.0, 0.05), dV_mix_req=0.0)
    state = dc.solve_tank_step(inputs, 3000.0)
    stored = inputs.tank.heat_capacity(inputs.level_start) * (state.T_end_K - inputs.T_start_K)
    assert stored == pytest.approx(3000.0 * inputs.dt, abs=1e-3)


# ------------------------------------------------- D4 sums and time averages


class _Meter:
    """A device reporting electricity ``e`` and exergy terms ``x`` (split at 300 s: ``x`` then ``x/2``)."""

    def __init__(self, e: float, x: float, split: bool = False) -> None:
        self.e, self.x, self.split = e, x, split

    def breakpoints(self, t0, t1):
        return [300.0] if self.split else []

    def step(self, *args):
        return {"E_subsystem": self.e}

    def calc_exergy(self, df, T0_K):
        x = pd.Series([self.x, self.x / 2], index=df.index) if self.split else self.x
        return dc.SubsystemExergy(columns={}, Xc=x, X_tot_add=x, X_in_tank_add=x)


@pytest.mark.parametrize(
    "meters, message",
    [
        (
            {"0": _Meter(1e308, 1e308), "1": _Meter(1e308, 1e308)},
            r"'E_sub \[W\]' is inf in the piece starting at 0\.0 s of step 0: a sum of finite terms",
        ),
        (
            {"0": _Meter(1.0, 1e306, split=True)},
            r"'X_tot \[W\]' is inf in step 0: the time average of its finite pieces",
        ),
    ],
    ids=["two-devices-of-1e308-W", "average-of-1e306-and-5e305-W"],
)
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_a_ledger_beyond_the_float_range_is_not_published(meters, message, tmp_path):
    """Both runs published inf in E_tot, X_tot and Xc_tank with solver_converged True."""
    model = _boiler(subsystems={"0": _Meter(1.0, 1.0)})
    model.analyze_dynamic(600, 600, 45.0, [], [20.0])
    pieces, time = model.pieces.copy(), model.time
    model.subsystems = meters
    csv = tmp_path / "steps.csv"
    with pytest.raises(ValueError, match=message):
        model.analyze_dynamic(600, 600, 45.0, [], [20.0], result_save_csv_path=str(csv))
    assert not csv.exists()
    pd.testing.assert_frame_equal(model.pieces, pieces, check_exact=True)
    assert model.time is time


class _OverflowingTotals(ElectricBoiler):
    """A model whose recomputed step total ``E_tot`` of a split row exceeds the float range."""

    def _system_totals(self, df: pd.DataFrame) -> pd.DataFrame:
        df["E_tot [W]"] = df["E_tot [W]"] * 1e308
        return df


@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
def test_a_step_total_beyond_the_float_range_is_not_published(tmp_path):
    """The host's step rows are checked after a split row's totals are recomputed from its aggregates."""
    model = _OverflowingTotals(**(BASE | {"subsystems": {"0": _Meter(1.0, 1.0, split=True)}}))
    csv = tmp_path / "steps.csv"
    with pytest.raises(ValueError, match=re.escape("'E_tot [W]' is inf in step 0: a sum of finite terms")):
        model.analyze_dynamic(600, 600, 45.0, [], [20.0], result_save_csv_path=str(csv))
    assert not csv.exists()


class _Diagnostic:
    """A device reporting one column ``name`` of ``values`` (one per piece, split at 300 s) and no destruction."""

    def __init__(self, name: Any, values: list, dtype: Any = float, rule: str | None = None) -> None:
        self.name, self.values, self.dtype = name, values, dtype
        self.aggregation = {name: rule} if rule else {}

    def breakpoints(self, t0, t1):
        return [300.0]

    def step(self, *args):
        return {}

    def calc_exergy(self, df, T0_K):
        column = pd.Series(self.values, index=df.index, dtype=self.dtype)
        return dc.SubsystemExergy(columns={self.name: column}, Xc=0.0)


@pytest.mark.parametrize(
    "name, values, dtype, rule, shown",
    [
        ("meter[W]", [1e306, 5e305], float, None, "inf"),
        ("meter [W]", [1e306, 5e305], object, "mean", "inf"),
        ("meter [W]", [Fraction(1e306), Fraction(5e305)], object, "mean", "inf"),
        ("meter [W]", [1e306, -1e306], float, None, "nan"),
    ],
    ids=[
        "no-space-before-the-unit",
        "object-column-averaged-by-its-rule",
        "fractions-averaged-by-their-rule",
        "opposite-overflows-give-nan",
    ],
)
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_a_device_column_averaged_beyond_the_float_range_is_not_published(name, values, dtype, rule, shown, tmp_path):
    """Two 300 s pieces: 1e306 W and 5e305 W averaged to inf in each form, and 1e306 W and -1e306 W (mean 0)
    summed ``x·dt`` as ``inf + -inf`` = NaN; each was published in the row and the CSV.  The average reads the
    two ``Fraction`` values with ``float()``; the check read them as missing and let the inf through."""
    model = _boiler(subsystems={"meter": _Diagnostic(name, values, dtype, rule)})
    csv = tmp_path / "steps.csv"
    with pytest.raises(ValueError, match=re.escape(f"'{name}' is {shown} in step 0")):
        model.analyze_dynamic(600, 600, 45.0, [], [20.0], result_save_csv_path=str(csv))
    assert not csv.exists()


@pytest.mark.parametrize(
    "values, dtype, rule",
    [([math.nan, 5.0], float, None), ([None, Fraction(5)], object, "mean"), ([1.0, 2.0], float, "ratio")],
    ids=["missing-piece", "missing-piece-in-an-object-column", "ratio-rule"],
)
def test_a_device_column_that_is_nan_by_its_pieces_or_rule_is_kept(values, dtype, rule):
    """NaN in a piece, or NaN by the ``"ratio"`` rule, is not an overflow and is published as NaN."""
    model = _boiler(subsystems={"meter": _Diagnostic("meter [W]", values, dtype, rule)})
    df = model.analyze_dynamic(600, 600, 45.0, [], [20.0])
    assert df["meter [W]"].isna().all()


class _IntegerDiagnostic:
    """A device whose result column is named by an integer (``assemble_results`` returns a dict)."""

    def breakpoints(self, t0, t1):
        return [300.0]

    def step(self, *args):
        return {}

    def assemble_results(self, ctx, *args):
        return {123: 1.0 if ctx.current_time_s < 300 else 2.0}


def test_a_column_name_that_is_not_text_is_not_a_power_column():
    """A diagnostic named 123 raised AttributeError ('int' object has no attribute 'endswith')."""
    df = _boiler(subsystems={"meter": _IntegerDiagnostic()}).analyze_dynamic(600, 600, 45.0, [], [20.0])
    assert df[123].tolist() == [1.5]


def test_a_split_ledger_within_the_float_range_is_published():
    """The same split device at 1 W keeps its exact average."""
    model = _boiler(subsystems={"0": _Meter(1.0, 1.0, split=True)})
    row = model.analyze_dynamic(600, 600, 45.0, [], [20.0]).iloc[0]
    assert row["X_tot [W]"] == 3000.75


def test_undefined_temperatures_and_efficiencies_stay_nan():
    """Columns outside [W] are not checked: no draw leaves T_mix_w_out and X_eff_sys NaN."""
    model = _boiler()
    df = model.analyze_dynamic(1200, 600, 70.0, [], [20.0, 20.0])
    assert df["T_mix_w_out [°C]"].isna().all()
    assert df["X_eff_sys [-]"].isna().all()


# ----------------------------------------------------- D5 masked schedules


@pytest.mark.parametrize(
    "schedule",
    [
        np.ma.array(["oops", 4], dtype=object, mask=[False, True]),
        np.ma.array([True, False], mask=[False, True]),
    ],
    ids=["text-then-masked", "bool-then-masked"],
)
def test_a_masked_entry_is_reported_before_an_earlier_type_error(schedule):
    with pytest.raises(ValueError, match=r"T0_schedule\[1\] is masked"):
        dc.real_array("T0_schedule", schedule)
