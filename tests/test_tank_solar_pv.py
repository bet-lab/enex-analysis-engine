"""Electric hybrids (solar thermal, PV + battery) and shared helper functions.

Covers EB_STC_tank and EB_STC_preheat coupling (A7, A8), the EB_PV_ESS
ledger (A9).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tank_checks import (
    RHO_C,
    Array,
    energy_residual,
    flow,
    iso9806_outlet_K,
    mass_residual,
    noon_sun_clock,
    solar_clock,
    valve_residuals,
)

from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SolarCollectorTankLoop, SubsystemExergy
from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector, UVLamp

HOUR = 3600
BASE = dict(
    heater_capacity=3000.0,
    V_tank_full=0.2,
    T_sup_w_C=15.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=15.0,
    T_mix_w_out_C=40.0,
    dV_mix_w_out_max=1e-4,
    UA_tank=2.0,
    **noon_sun_clock(),
)
#: ``BASE`` with the run starting at local midnight, for the daily irradiance profiles.
DAY = BASE | solar_clock()
DAY_DRAWS = [("07:00", "08:00", 1.0), ("12:00", "12:30", 0.5), ("19:00", "21:00", 0.6)]


def daylight(n: int, dt: int, peak: float = 700.0) -> Array:
    """Clear-day irradiance profile [W/m²], zero outside 06–18 h."""
    hour = (np.arange(n) * dt / HOUR) % 24
    return np.where((hour >= 6) & (hour < 18), peak * np.sin(np.pi * (hour - 6) / 12), 0.0)


def run_day(model, dt: int = 1800, T_init: float = 45.0, T0: float = 15.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Run one day with the clear-day irradiance and return frame and irradiance."""
    n = 86400 // dt
    irr = daylight(n, dt)
    df = model.analyze_dynamic(86400, dt, T_init, DAY_DRAWS, np.full(n, T0), I_DN_schedule=irr, I_dH_schedule=0.2 * irr)
    return df, irr


def assert_closed(df: pd.DataFrame, model) -> None:
    """Tank mass, first law and valve balances close on every row."""
    scale = RHO_C * model.V_tank_full * 330.0
    np.testing.assert_allclose(mass_residual(df, model), 0.0, atol=1e-12)
    np.testing.assert_allclose(energy_residual(df, model, "E_heater [W]"), 0.0, atol=1e-8 * scale)
    m_res, e_res = valve_residuals(df)
    np.testing.assert_allclose(m_res, 0.0, atol=1e-15)
    np.testing.assert_allclose(e_res, 0.0, atol=1e-6)


def collector_energy_residual(df: pd.DataFrame) -> Array:
    """Collector first law [W]: absorbed + inlet + pump − outlet − loss, from reported columns."""
    G = RHO_C * flow(df, "dV_stc [m3/s]")
    t_in = df["T_stc_w_in [°C]"].fillna(0.0).to_numpy() + 273.15
    t_out = df["T_stc_pump_w_out [°C]"].fillna(0.0).to_numpy() + 273.15
    return (
        df["Q_sol_stc [W]"].to_numpy()
        + df["E_stc_pump [W]"].to_numpy()
        - df["Q_l_stc [W]"].to_numpy()
        - G * (t_out - t_in)
    )


# ------------------------------------------------------------ A7 tank loop


def test_eb_stc_tank_runs_day_and_night():
    """The tank-loop collector runs with the real collector and no NaN heat at night."""
    model = EB_STC_tank(stc=SolarThermalCollector(), **DAY)
    df, irr = run_day(model)
    assert np.isfinite(df["Q_sub_tank [W]"]).all()
    night = irr == 0
    assert not df.loc[night, "stc_active [-]"].any()
    assert df.loc[~night, "stc_active [-]"].any()
    np.testing.assert_allclose(df.loc[night, "Q_sub_tank [W]"], 0.0)
    active = df["stc_active [-]"].astype(bool)
    assert (df.loc[active, "Q_sub_tank [W]"] > 0).all()
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-6)
    assert df["Xc_stc [W]"].min() >= -1e-6
    np.testing.assert_allclose(df["E_tot [W]"], df["E_heater [W]"] + df["E_stc_pump [W]"])
    boundary = (
        df["X_tot [W]"]
        + df["X_sol_stc [W]"]
        + df["X_tank_w_in [W]"]
        + df["X_mix_sup_w_in [W]"]
        - df["X_mix_w_out [W]"]
        - df["X_tank_loss [W]"]
        - df["Xst_tank [W]"]
        - df["X_l_stc [W]"]
    )
    np.testing.assert_allclose(df[["Xc_tank [W]", "Xc_mix [W]", "Xc_stc [W]"]].sum(axis=1), boundary, atol=1e-6)
    assert_closed(df, model)


# ----------------------------------------------------------- A8 preheat


def test_eb_stc_preheat_uses_actual_makeup_flow():
    """The preheat collector carries the tank makeup at the makeup's own flow, driven by the mains.

    Its outlet is the ISO 9806 balance at that flow (closed form,
    :func:`tank_checks.iso9806_outlet_K`, from the mains inlet, the outdoor
    air and the absorbed irradiance ``Q_sol_stc / A``); the outlet is the tank
    inlet, and no pump power is spent.
    """
    stc = SolarThermalCollector(preheat_start_hour=0.0)
    model = EB_STC_preheat(stc=stc, **BASE)
    n = 4
    df = model.analyze_dynamic(
        n * 60, 60, 60.0, [("00:00", "24:00", 1.0)], np.full(n, 20.0), I_DN_schedule=np.full(n, 800.0)
    )
    assert df["stc_active [-]"].all()
    np.testing.assert_allclose(df["stc_duty [-]"], 1.0)
    np.testing.assert_allclose(df["dV_stc [m3/s]"], df["dV_tank_w_in [m3/s]"], rtol=1e-12)
    np.testing.assert_allclose(df["T_stc_w_in [°C]"], 15.0)
    np.testing.assert_allclose(df["T_tank_w_in [°C]"], df["T_stc_w_out [°C]"], rtol=1e-12)
    np.testing.assert_allclose(df["T_stc_pump_w_out [°C]"], df["T_stc_w_out [°C]"], rtol=1e-12)
    expected = [
        iso9806_outlet_K(stc, q / stc.A_stc, 288.15, 293.15, v) - 273.15
        for q, v in zip(df["Q_sol_stc [W]"], df["dV_tank_w_in [m3/s]"], strict=True)
    ]
    np.testing.assert_allclose(df["T_stc_w_out [°C]"], expected, rtol=0.0, atol=1e-9)
    assert (df["T_stc_w_out [°C]"] > 15.0).all()
    np.testing.assert_allclose(df["E_stc_pump [W]"], 0.0)
    np.testing.assert_allclose(df["E_tot [W]"], df["E_heater [W]"])
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-6)
    assert df["Xc_stc [W]"].min() >= -1e-6
    assert_closed(df, model)


def test_eb_stc_preheat_idle_without_makeup():
    """Without makeup flow the preheat collector is bypassed and the inlet is the mains."""
    model = EB_STC_preheat(stc=SolarThermalCollector(preheat_start_hour=0.0), **BASE)
    df = model.analyze_dynamic(120, 60, 55.0, [], np.full(2, 20.0), I_DN_schedule=np.full(2, 800.0))
    assert not df["stc_active [-]"].any()
    np.testing.assert_allclose(df["E_stc_pump [W]"], 0.0)
    assert_closed(df, model)


def test_eb_stc_preheat_full_day():
    """A full preheat day closes its balances."""
    model = EB_STC_preheat(stc=SolarThermalCollector(), **DAY)
    df, _ = run_day(model)
    assert df["stc_active [-]"].any()
    np.testing.assert_allclose(collector_energy_residual(df), 0.0, atol=1e-6)
    assert_closed(df, model)


# ---------------------------------------------------------------- A9 PV


def pv_model(**kw) -> EB_PV_ESS:
    """PV + battery boiler on the shared base parameters."""
    return EB_PV_ESS(pv=PhotovoltaicSystem(), **{**BASE, **kw})


@pytest.mark.parametrize("soc", [0.2, 0.9])
@pytest.mark.parametrize("collector", [None, SolarCollectorTankLoop, SolarCollectorMainsPreheat])
def test_pv_system_balances_close_from_independent_ledgers(soc, collector):
    """Electricity buses, battery inventory and the system exergy boundary close.

    Each ledger is rebuilt from device columns rather than from the columns
    the model adds up itself: the AC load from heater and UV power, the
    battery inventory from its state of charge, and the system boundary from
    solar input (on the PV array and on a collector attached to the tank),
    grid import, water flows, losses, dump and storage.  The destruction total
    must equal that boundary balance.
    """
    ess = EnergyStorageSystem(SOC_init=soc)
    uv = UVLamp(lamp_watts=100.0, exposure_sec=1800.0, num_switching=1, period_sec=3 * HOUR)
    devices = {"uv": uv} if collector is None else {"uv": uv, "stc": collector(SolarThermalCollector())}
    model = pv_model(ess=ess, subsystems=devices, **solar_clock())
    df, _ = run_day(model, dt=1800, T0=5.0)
    assert df["E_pv_out [W]"].gt(0).any()
    X_sol, X_l, E_pump = df["X_sol [W]"], 0.0, 0.0
    if collector is not None:
        assert df["X_sol_stc [W]"].gt(0).any()
        X_sol, X_l, E_pump = X_sol + df["X_sol_stc [W]"], df["X_l_stc [W]"], df["E_stc_pump [W]"]
    dt = df["dt [s]"].to_numpy()
    load = df["E_heater [W]"] + df["E_uv [W]"] + E_pump
    tol = 1e-9 * np.maximum(load.to_numpy(), 1.0)
    # AC bus: inverter output and grid cover the heater, the lamp and the collector pump.
    np.testing.assert_allclose(df["E_inv_out [W]"] + df["E_grid_import [W]"], load, rtol=1e-12, atol=1e-9)
    assert (df["E_grid_import [W]"] >= 0).all()
    assert ((df["E_grid_import [W]"] == 0) | (df["E_grid_import [W]"] > tol)).all()
    # DC bus: controller output and discharge feed the inverter, charge and dump.
    dc_in = df["E_ctrl_out [W]"] + df["E_ess_dis [W]"]
    dc_out = df["E_dc_to_inv [W]"] + df["E_ess_chg [W]"] + df["E_dump [W]"]
    np.testing.assert_allclose(dc_in, dc_out, rtol=1e-12, atol=1e-9)
    # Battery inventory from the state of charge.
    soc_series = np.r_[soc, df["SOC_ess [-]"].to_numpy()]
    stored = np.diff(soc_series) * ess.C_ess_max / dt
    expected = ess.eta_ess_chg * df["E_ess_chg [W]"] - df["E_ess_dis [W]"] / ess.eta_ess_dis
    np.testing.assert_allclose(stored, expected, rtol=1e-9, atol=1e-6)
    assert df["E_ess_chg [W]"].gt(0).any() or df["E_ess_dis [W]"].gt(0).any()
    # System exergy boundary.
    X_w_in = df["X_tank_w_in [W]"] + df["X_mix_sup_w_in [W]"]
    if collector is SolarCollectorMainsPreheat:
        X_w_in = X_w_in - df["X_stc_w_out [W]"] + df["X_stc_w_in [W]"]  # the collector's inlet is the mains
    inputs = X_sol + df["E_grid_import [W]"] + X_w_in
    outputs = (
        df["X_mix_w_out [W]"]
        + df["X_tank_loss [W]"]
        + X_l
        + df["Xst_tank [W]"]
        + df["X_l_pv [W]"]
        + df["X_l_ctrl [W]"]
        + df["X_l_inv [W]"]
        + df["X_l_ess [W]"]
        + df["E_dump [W]"]
        + stored
    )
    np.testing.assert_allclose(df["Xc_sys_tot [W]"], inputs - outputs, rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(df["X_tot_sys [W]"], X_sol + df["E_grid_import [W]"])


def test_a_natural_input_of_a_custom_device_is_a_system_input():
    """Wind-driven shaft work of 100 W, dissipated in the tank in darkness."""

    class Wind:
        def step(self, *_args):
            return {"Q_contribution": 100.0}

        def calc_exergy(self, *_args):
            return SubsystemExergy(columns={}, Xc=0.0, X_in_tank_add=100.0, X_natural_add=100.0)

    df = pv_model(subsystems={"wind": Wind()}).analyze_dynamic(600, 600, 45.0, [], [20.0])
    row = df.iloc[0]
    assert row["X_sol [W]"] == 0.0 and row["X_natural_in [W]"] == 100.0
    assert row["X_tot_sys [W]"] == row["X_grid_fuel [W]"] + 100.0 == 3100.0


def test_grid_import_is_not_inverter_output():
    """In darkness with an empty battery the heater is fed by the grid, not the inverter."""
    model = pv_model(ess=EnergyStorageSystem(SOC_init=0.1))
    df = model.analyze_dynamic(60, 60, 45.0, [], [20.0], I_DN_schedule=[0.0]).iloc[0]
    assert df["E_heater [W]"] == 3000.0
    assert df["E_inv_out [W]"] == 0.0
    assert df["E_grid_import [W]"] == pytest.approx(3000.0)


def test_default_battery_starts_at_minimum_soc_without_phantom_energy():
    """The default battery starts at its minimum state of charge, and reruns are identical."""
    model = pv_model()
    first = model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0], I_DN_schedule=[0.0, 0.0])
    np.testing.assert_allclose(first["SOC_ess [-]"], EnergyStorageSystem.SOC_min)
    second = model.analyze_dynamic(120, 60, 45.0, [], [20.0, 20.0], I_DN_schedule=[0.0, 0.0])
    pd.testing.assert_frame_equal(first, second)
    with pytest.raises(ValueError, match="SOC"):
        pv_model(ess=EnergyStorageSystem(SOC_init=0.0))
