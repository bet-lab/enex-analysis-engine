"""Service-based exergy efficiencies decided in issue #17.

* Dynamic hot-water models: the efficiency is a period value
  (:func:`period_exergy_efficiency`); product = service water minus all mains
  feed, plus every store whose exergy grew; fuel = grid electricity and fuel
  (``X_eff_grid_fuel``, R1) plus natural inputs (``X_eff_sys``, R2), plus every
  store whose exergy fell (SPECO).
* Steady models report the same service-based ratio as ``X_eff``; NaN without
  exergy input, a negative cooling product is kept.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from enex_analysis.components.electric_heater import ElectricHeater
from enex_analysis.dynamic_context import RHO_C_W, SolarCollectorTankLoop
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating
from enex_analysis.exergy_efficiency import PeriodExergyEfficiency, period_exergy_efficiency
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.solar_site import Site
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector

HOUR = 3600
DAY = 24 * HOUR
EB = dict(
    heater_capacity=3000.0,
    V_tank_full=0.2,
    T_sup_w_C=15.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=15.0,
    T_mix_w_out_C=40.0,
    dV_mix_w_out_max=1e-4,
    UA_tank=2.0,
    prevent_simultaneous_flow=False,
)
CLOCK = {"site": Site(37.57, 126.98, 9.0), "start_time": "2026-03-21 00:00"}
DRAWS = [("07:00", "08:00", 1.0), ("12:00", "12:30", 0.5), ("19:00", "21:00", 0.6)]
MODELS = {
    "electric": lambda: ElectricBoiler(**EB),
    "gas": lambda: GasBoilerTank(dV_mix_w_out_max=1e-4),
    "stc-tank": lambda: EB_STC_tank(stc=SolarThermalCollector(), **CLOCK, **EB),
    "stc-preheat": lambda: EB_STC_preheat(stc=SolarThermalCollector(), **CLOCK, **EB),
    "pv-ess": lambda: EB_PV_ESS(pv=PhotovoltaicSystem(), ess=EnergyStorageSystem(SOC_init=0.5), **CLOCK, **EB),
    "solar-gas": lambda: SolarAssistedGasBoiler(
        stc=SolarThermalCollector(), stc_mode="mains_preheat", dV_mix_w_out_max=1e-4, **CLOCK
    ),
}
SOLAR = {"stc-tank", "stc-preheat", "pv-ess", "solar-gas"}


def daylight(n: int, dt: int, peak: float = 700.0) -> np.ndarray:
    """Clear-day irradiance [W/m²], zero outside 06–18 h."""
    hour = (np.arange(n) * dt / HOUR) % 24
    irradiance: np.ndarray = np.where((hour >= 6) & (hour < 18), peak * np.sin(np.pi * (hour - 6) / 12), 0.0)
    return irradiance


def run_days(model, *, T0: float, T_init: float, days: int = 2, dt: int = 1800) -> pd.DataFrame:
    n = days * DAY // dt
    irr = daylight(n, dt)
    return model.analyze_dynamic(
        days * DAY, dt, T_init, DRAWS, np.full(n, T0), I_DN_schedule=irr, I_dH_schedule=0.2 * irr
    )


# --- the period efficiency of every dynamic hot-water model ---------------------------------------


@pytest.mark.parametrize("T_init", [40.0, 65.0])
@pytest.mark.parametrize("T0", [-15.0, 0.0, 20.0])
@pytest.mark.parametrize("name", list(MODELS))
def test_period_efficiency_lies_within_zero_and_one(name, T0, T_init):
    """Counting every exergy input, the exergy balance bounds X_eff_sys by 1; R1 counts less fuel."""
    df = run_days(MODELS[name](), T0=T0, T_init=T_init)
    eff = period_exergy_efficiency(df)
    assert 0.0 < eff.X_eff_sys <= 1.0
    assert eff.X_eff_sys <= eff.X_eff_grid_fuel
    if name in SOLAR:
        assert eff.natural > 0.0
        assert eff.X_eff_sys < eff.X_eff_grid_fuel
    else:
        assert eff.natural == 0.0
        assert eff.X_eff_sys == eff.X_eff_grid_fuel


@pytest.mark.parametrize("name", list(MODELS))
def test_period_terms_are_the_integrals_of_the_rows(name):
    """Product, fuels and store changes are Σ x·dt of the published rate columns; SPECO splits the stores."""
    df = run_days(MODELS[name](), T0=0.0, T_init=65.0, days=1)
    eff = period_exergy_efficiency(df)
    dt = df["dt [s]"].to_numpy()
    integral = lambda col: float(np.sum(df[col].to_numpy() * dt))  # noqa: E731
    assert eff.duration == DAY
    assert eff.product == pytest.approx(integral("X_serv_net [W]"), rel=1e-12)
    assert eff.grid_fuel == pytest.approx(integral("X_grid_fuel [W]"), rel=1e-12)
    assert eff.natural == pytest.approx(integral("X_natural_in [W]"), rel=1e-12, abs=1e-9)
    assert eff.store_change["tank"] == pytest.approx(integral("Xst_tank [W]"), rel=1e-12)
    gain = sum(max(v, 0.0) for v in eff.store_change.values())
    loss = sum(max(-v, 0.0) for v in eff.store_change.values())
    assert eff.store_gain == pytest.approx(gain) and eff.store_depletion == pytest.approx(loss)
    assert eff.X_eff_sys == pytest.approx((eff.product + gain) / (eff.grid_fuel + eff.natural + loss), rel=1e-12)


LOSSES = ("X_tank_loss", "X_exh", "X_l_stc", "X_l_pv", "X_l_ctrl", "X_l_ess", "X_l_inv", "E_dump")
DESTRUCTIONS = ("Xc_tank", "Xc_mix", "Xc_comb", "Xc_stc", "X_c_pv", "X_c_ctrl", "X_c_ess", "X_c_inv")


@pytest.mark.parametrize("name", list(MODELS))
def test_the_system_boundary_closes_in_every_row(name):
    """Grid, fuel and sunlight leave as net service, stored exergy, losses and destruction, none of it negative."""
    df = run_days(MODELS[name](), T0=5.0, T_init=55.0, days=1)
    terms = df[[f"{c} [W]" for c in (*LOSSES, *DESTRUCTIONS) if f"{c} [W]" in df.columns]].fillna(0.0)
    stores = df[[c for c in ("Xst_tank [W]", "Xst_ess [W]") if c in df.columns]]
    supplied = df["X_grid_fuel [W]"] + df["X_natural_in [W]"]
    used = df["X_serv_net [W]"] + stores.sum(axis=1) + terms.sum(axis=1)
    np.testing.assert_allclose(used, supplied, rtol=0.0, atol=1e-9)
    assert terms.to_numpy().min() >= -1e-9


@pytest.mark.parametrize("name", sorted(SOLAR))
def test_sunlight_enters_once(name):
    """The natural input is the sunlight on the collector or the PV array, in the steps and in their pieces."""
    model = MODELS[name]()
    df = run_days(model, T0=5.0, T_init=55.0, days=1)
    column = "X_sol [W]" if name == "pv-ess" else "X_sol_stc [W]"
    for rows in (df, model.pieces):
        assert (rows[column] > 0.0).any()
        np.testing.assert_array_equal(rows["X_natural_in [W]"], rows[column].fillna(0.0))


def test_a_pv_model_with_a_collector_takes_in_the_sunlight_of_both():
    model = EB_PV_ESS(
        pv=PhotovoltaicSystem(),
        ess=EnergyStorageSystem(SOC_init=0.5),
        subsystems={"stc": SolarCollectorTankLoop(SolarThermalCollector())},
        **CLOCK,
        **EB,
    )
    df = run_days(model, T0=5.0, T_init=55.0, days=1)
    assert (df["X_sol_stc [W]"] > 0.0).any()
    np.testing.assert_allclose(df["X_natural_in [W]"], df["X_sol [W]"] + df["X_sol_stc [W]"], rtol=1e-12)


def test_tank_store_change_is_the_inventory_difference():
    """ΔB of the tank over the run is B(end) − B(start) of the fully mixed tank, C·[(T − T0) − T0·ln(T/T0)]."""
    model = ElectricBoiler(**EB)
    df = run_days(model, T0=0.0, T_init=65.0, days=1)
    start, end = df.iloc[0], df.iloc[-1]
    assert start["tank_level_start [-]"] == end["tank_level [-]"] == 1.0
    C = model.C_tank_wall + RHO_C_W * model.V_tank_full
    T0_K = 273.15

    def b(T_C: float) -> float:
        T = T_C + 273.15
        return float(C * ((T - T0_K) - T0_K * math.log(T / T0_K)))

    expected = b(end["T_tank_w [°C]"]) - b(start["T_tank_w_start [°C]"])
    assert period_exergy_efficiency(df).store_change["tank"] == pytest.approx(expected, rel=1e-9)


def test_the_case_of_issue_17_is_an_instantaneous_ratio_not_an_efficiency():
    """1 kW heater, tank at 49 °C, 6 L/min draw, T0 = −15 °C: the former X_eff_sys 2.152 is kept as
    X_ratio_mix_out_gross; the period efficiency of the same minute counts the tank's discharge as fuel."""
    base = {k: v for k, v in EB.items() if k != "UA_tank"}
    model = ElectricBoiler(**{**base, "heater_capacity": 1000.0})
    df = model.analyze_dynamic(60, 60, 49.0, [("00:00", "24:00", 1.0)], [-15.0])
    row = df.iloc[0]
    assert row["X_ratio_mix_out_gross [-]"] == pytest.approx(2.152, abs=5e-4)
    assert "X_eff_sys [-]" not in df.columns
    eff = period_exergy_efficiency(df)
    assert eff.store_change["tank"] < 0.0
    assert eff.store_gain == 0.0 and eff.store_depletion == -eff.store_change["tank"]
    assert 0.0 < eff.X_eff_sys <= 1.0
    assert eff.X_eff_sys == pytest.approx(0.5132, abs=5e-4)


def test_feed_at_the_service_temperature_has_no_product():
    """Mains at the service temperature: the valve passes mains only, so service minus feed is 0."""
    model = ElectricBoiler(**{**EB, "T_sup_w_C": 40.0, "T_tank_w_in_C": 40.0})
    df = model.analyze_dynamic(4 * HOUR, 600, 55.0, [("01:00", "02:00", 1.0)], [0.0] * 24)
    assert (df["X_mix_w_out [W]"] > 0).any()
    np.testing.assert_allclose(df["X_serv_net [W]"], 0.0, atol=1e-9)
    assert period_exergy_efficiency(df).product == pytest.approx(0.0, abs=1e-6)


def test_discharging_tank_without_heating_is_fuelled_by_its_store():
    """Heater off, hot tank drawn: no grid or fuel input, the tank's lost exergy is the only fuel (SPECO)."""
    model = ElectricBoiler(**{**EB, "on_schedule": {"winter": []}})
    df = model.analyze_dynamic(2 * HOUR, 600, 65.0, [("00:00", "02:00", 0.5)], [0.0] * 12)
    assert (df["X_grid_fuel [W]"] == 0.0).all()
    eff = period_exergy_efficiency(df)
    assert eff.grid_fuel == 0.0 and eff.store_change["tank"] < 0.0
    assert eff.X_eff_sys == pytest.approx(eff.product / eff.store_depletion, rel=1e-12)
    assert 0.0 < eff.X_eff_sys <= 1.0
    assert eff.X_eff_grid_fuel == eff.X_eff_sys


def test_preheated_makeup_is_fed_at_the_mains_temperature():
    """With a preheat collector the tank inlet is warmer than the mains; the feed is counted at the mains."""
    model = EB_STC_preheat(stc=SolarThermalCollector(), **CLOCK, **EB)
    df = run_days(model, T0=0.0, T_init=55.0, days=1)
    heated = df["dV_tank_w_in [m3/s]"].gt(0) & df["T_tank_w_in [°C]"].gt(df["T_makeup_w [°C]"] + 0.05)
    assert heated.any()
    np.testing.assert_allclose(df["T_makeup_w [°C]"], 15.0)
    rows = df[heated]
    assert (rows["X_feed_w [W]"] < rows["X_tank_w_in [W]"] + rows["X_mix_sup_w_in [W]"]).all()


def test_battery_store_change_follows_the_state_of_charge():
    """Xst_ess integrates to the battery's stored-energy change (SOC_end − SOC_init)·C_ess_max."""
    ess = EnergyStorageSystem(SOC_init=0.5)
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), ess=ess, **CLOCK, **EB)
    df = run_days(model, T0=10.0, T_init=50.0, days=1)
    eff = period_exergy_efficiency(df)
    expected = (df["SOC_ess [-]"].iloc[-1] - 0.5) * ess.C_ess_max
    assert eff.store_change["ess"] == pytest.approx(expected, rel=1e-9, abs=1e-6)
    np.testing.assert_array_equal(df["X_grid_fuel [W]"], df["E_grid_import [W]"])
    np.testing.assert_allclose(df["X_natural_in [W]"], df["X_sol [W]"])


@pytest.mark.parametrize("dt", [600, HOUR])
def test_a_battery_back_at_its_start_is_no_fuel(dt):
    """A full battery runs the heater and the sun fills it again: nothing came from the grid or a store.

    An hour row holds the whole cycle, so its own battery change is already the rounding error.
    """
    settings = {**EB, "UA_tank": 0.4, "heater_capacity": 1000.0, "on_schedule": {"winter": [(10.0, 10.15)]}}
    model = EB_PV_ESS(
        pv=PhotovoltaicSystem(),
        ess=EnergyStorageSystem(SOC_init=1.0),
        site=CLOCK["site"],
        start_time="2026-06-21 00:00",
        **settings,
    )
    n = HOUR // dt
    sunny = [0.0] * (10 * n) + [600.0] * n
    df = model.analyze_dynamic(11 * HOUR, dt, 45.0, [], [20.0] * (11 * n), I_DN_schedule=sunny)
    pieces = model.pieces
    assert pieces["SOC_ess [-]"].min() < 0.999 and pieces["SOC_ess [-]"].iloc[-1] == 1.0
    for rows in (df.iloc[-n:], pieces[pieces["step [-]"] >= 10 * n]):
        eff = period_exergy_efficiency(rows)
        assert eff.store_change["ess"] == eff.grid_fuel == eff.store_depletion == 0.0
        assert math.isnan(eff.X_eff_grid_fuel)
        assert 0.0 < eff.X_eff_sys <= 1.0


def test_hot_water_in_a_hot_climate_has_a_negative_efficiency():
    """At T0 = 32 °C the 15 °C mains carry more exergy than the 40 °C service they become."""
    df = ElectricBoiler(**EB).analyze_dynamic(600, 600, 49.0, [("00:00", "00:10", 1.0)], [32.0])
    eff = period_exergy_efficiency(df)
    assert eff.product < 0.0 == eff.store_gain
    assert eff.X_eff_sys == eff.X_eff_grid_fuel < 0.0


def test_a_day_slice_has_its_own_efficiency():
    """Any run of consecutive rows is a period; the two days of a two-day run add up to the run."""
    df = run_days(ElectricBoiler(**EB), T0=0.0, T_init=45.0)
    day1, day2 = df.iloc[: len(df) // 2], df.iloc[len(df) // 2 :]
    whole, a, b = (period_exergy_efficiency(x) for x in (df, day1, day2))
    assert whole.product == pytest.approx(a.product + b.product, rel=1e-12)
    assert whole.store_change["tank"] == pytest.approx(a.store_change["tank"] + b.store_change["tank"], rel=1e-9)
    assert 0.0 < a.X_eff_sys <= 1.0 and 0.0 < b.X_eff_sys <= 1.0


# --- the function on its own -----------------------------------------------------------------------


def _frame(**cols) -> pd.DataFrame:
    base = {
        "dt [s]": [10.0, 10.0],
        "X_serv_net [W]": [1.0, 1.0],
        "X_grid_fuel [W]": [4.0, 4.0],
        "X_natural_in [W]": [0.0, 0.0],
    }
    base.update(cols)
    return pd.DataFrame(base)


def test_speco_rule_puts_a_gained_store_in_the_product_and_a_lost_one_in_the_fuel():
    gained = period_exergy_efficiency(_frame(**{"Xst_tank [W]": [1.0, 1.0]}))
    assert gained.X_eff_sys == pytest.approx((20.0 + 20.0) / 80.0)
    lost = period_exergy_efficiency(_frame(**{"Xst_tank [W]": [-1.0, -1.0]}))
    assert lost.X_eff_sys == pytest.approx(20.0 / (80.0 + 20.0))
    both = period_exergy_efficiency(_frame(**{"Xst_tank [W]": [1.0, 1.0], "Xst_ess [W]": [-0.5, -0.5]}))
    assert both.store_change == {"tank": 20.0, "ess": -10.0}
    assert both.X_eff_sys == pytest.approx((20.0 + 20.0) / (80.0 + 10.0))


def test_a_small_change_of_a_store_counts_unless_it_is_rounding():
    small = period_exergy_efficiency(_frame(**{"X_grid_fuel [W]": [0.0, 0.0], "Xst_ess [W]": [-1e-8, -1e-8]}))
    assert small.store_change["ess"] == pytest.approx(-2e-7) and math.isfinite(small.X_eff_grid_fuel)
    back = period_exergy_efficiency(_frame(**{"X_grid_fuel [W]": [0.0, 0.0], "Xst_ess [W]": [-0.3, 0.1 + 0.2]}))
    assert back.store_change["ess"] == 0.0 and math.isnan(back.X_eff_grid_fuel)


@pytest.mark.parametrize(("share", "counts"), [(0.9, False), (1.1, True)])
def test_the_rounding_limit_of_a_store_does_not_depend_on_the_rows(share, counts):
    """Flows that cancel within a row must not move the limit: one 20 s row and its two 10 s rows agree."""
    # |P| = 10 J, F_nat = 80 J and the tank gains 10 J: the limit is 1e-9 of these 100 J.
    change = -share * 1e-7
    pieces = _frame(
        **{
            "X_serv_net [W]": [6.0, -5.0],
            "X_grid_fuel [W]": [0.0, 0.0],
            "X_natural_in [W]": [0.0, 8.0],
            "Xst_tank [W]": [-50.0, 51.0],
            "Xst_ess [W]": [-0.5, 0.5 + change / 10.0],
        }
    )
    row = pieces.mean().to_frame().T.assign(**{"dt [s]": 20.0})
    for rows in (pieces, row):
        eff = period_exergy_efficiency(rows)
        assert eff.store_change["ess"] == (pytest.approx(change, rel=1e-6) if counts else 0.0)
        assert math.isfinite(eff.X_eff_grid_fuel) == counts


def test_natural_input_counts_only_in_x_eff_sys():
    eff = period_exergy_efficiency(_frame(**{"X_natural_in [W]": [4.0, 4.0]}))
    assert eff.X_eff_sys == pytest.approx(20.0 / 160.0)
    assert eff.X_eff_grid_fuel == pytest.approx(20.0 / 80.0)


def test_no_fuel_gives_nan_and_a_negative_product_is_kept():
    none = period_exergy_efficiency(_frame(**{"X_grid_fuel [W]": [0.0, 0.0]}))
    assert math.isnan(none.X_eff_sys) and math.isnan(none.X_eff_grid_fuel)
    negative = period_exergy_efficiency(_frame(**{"X_serv_net [W]": [-1.0, -1.0]}))
    assert negative.X_eff_sys == pytest.approx(-20.0 / 80.0)


def test_nan_in_a_row_is_not_skipped():
    eff = period_exergy_efficiency(_frame(**{"X_serv_net [W]": [1.0, math.nan]}))
    assert math.isnan(eff.X_eff_sys)


def test_invalid_input_is_named():
    with pytest.raises(ValueError, match="at least one result row"):
        period_exergy_efficiency(_frame().iloc[:0])
    with pytest.raises(ValueError, match=r"X_grid_fuel \[W\]"):
        period_exergy_efficiency(_frame().drop(columns="X_grid_fuel [W]"))
    with pytest.raises(ValueError, match="finite and positive"):
        period_exergy_efficiency(_frame(**{"dt [s]": [10.0, 0.0]}))


def test_result_is_a_frozen_record():
    eff = period_exergy_efficiency(_frame())
    assert isinstance(eff, PeriodExergyEfficiency)
    with pytest.raises(AttributeError):
        eff.X_eff_sys = 0.0  # type: ignore[misc]


# --- steady models ---------------------------------------------------------------------------------


def test_gas_boiler_product_subtracts_all_mains_feed():
    r = GasBoiler().analyze_steady(T0=0.0, Q_heat_target=9000.0)
    feed = r["X_w_sup [W]"] + r["X_w_sup_mix [W]"]
    assert r["X_feed_w [W]"] == feed > 0.0
    assert r["X_eff [-]"] == pytest.approx((r["X_w_serv [W]"] - feed) / r["X_NG [W]"], rel=1e-15)
    assert r["X_ratio_serv_gross [-]"] == pytest.approx(r["X_w_serv [W]"] / r["X_NG [W]"], rel=1e-15)
    assert 0.0 < r["X_eff [-]"] < r["X_ratio_serv_gross [-]"] < 1.0


def test_gas_boiler_off_has_no_efficiency():
    r = GasBoiler().analyze_steady(T0=0.0, Q_heat_target=0.0)
    assert r["X_NG [W]"] == 0.0
    assert math.isnan(r["X_eff [-]"]) and math.isnan(r["X_ratio_serv_gross [-]"])


def test_electric_heater_efficiency_is_net_of_room_radiation():
    heater = ElectricHeater()
    heater.system_update()
    assert heater.X_eff == (heater.X_rad_hs + heater.X_conv - heater.X_rad_rs) / heater.X_heater
    assert 0.0 < heater.X_eff < heater.X_ratio_out_gross


def test_cooling_towards_the_dead_state_keeps_its_negative_efficiency():
    """Room air cooled towards T0 loses exergy: the decision of #17 keeps the negative value."""
    cooling = AirSourceHeatPump_cooling()
    cooling.T0 = 20.0
    cooling.T_a_room = 27.0
    cooling.Q_r_int = 3000.0
    cooling.system_update()
    assert cooling.X_out < 0.0
    assert cooling.X_eff == cooling.X_out / cooling.X_in < 0.0


@pytest.mark.parametrize("cls", [AirSourceHeatPump_cooling, AirSourceHeatPump_heating])
def test_heat_pump_off_has_no_efficiency(cls):
    hp = cls()
    hp.Q_r_int = 0.0
    hp.system_update()
    assert hp.X_in == 0.0 and math.isnan(hp.X_eff)
