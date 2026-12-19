"""Physical contracts of the gas boilers (storage and direct supply).

Covers fuel exergy and the mains boundary (A4), subsystem coupling (A5),
multi-day schedules (A6) and solar coupling of the gas tank (A7) of
tank-side schedule and input contracts.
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
    mass_residual,
    noon_sun_clock,
    solar_clock,
    stored_exergy_rate,
    valve_residuals,
)

from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.constants import ex_eff_NG
from enex_analysis.tmhp.subsystems import SolarThermalCollector, UVLamp

HOUR = 3600


def run(model, hours: float, dt: int, schedule, T_init: float = 62.0, T0: float = 10.0, **kw) -> pd.DataFrame:
    """Run a short dynamic simulation at a constant dead state."""
    n = int(hours * HOUR) // dt
    return model.analyze_dynamic(n * dt, dt, T_init, schedule, np.full(n, T0), **kw)


def assert_closed(df: pd.DataFrame, model) -> None:
    """Tank mass, first law and valve balances close on every row."""
    scale = RHO_C * model.V_tank_full * 330.0
    np.testing.assert_allclose(mass_residual(df, model), 0.0, atol=1e-12)
    np.testing.assert_allclose(energy_residual(df, model, "Q_comb_w [W]"), 0.0, atol=1e-8 * scale)
    m_res, e_res = valve_residuals(df)
    np.testing.assert_allclose(m_res, 0.0, atol=1e-15)
    np.testing.assert_allclose(e_res, 0.0, atol=1e-6)


def gas_boundary(df: pd.DataFrame, preheat: bool = False) -> Array:
    """Boundary exergy balance [W]: fuel, electricity, solar and mains in; products, losses, storage out.

    With a mains-preheat collector the mains makeup crosses the boundary at the
    collector inlet; the tank inlet is then an internal (post-pump) stream.
    """
    mains = df["X_tank_w_in [W]"]
    if preheat:
        mains = mains - df["X_stc_pump_w_out [W]"] + df["X_stc_w_in [W]"]
    inputs = df["X_tot [W]"] + df["X_mix_sup_w_in [W]"] + mains
    outputs = df["X_mix_w_out [W]"] + df["X_tank_loss [W]"] + df["Xst_tank [W]"] + df["X_exh [W]"]
    if "Xc_stc [W]" in df.columns:
        inputs = inputs + df["X_sol_stc [W]"]
        outputs = outputs + df["X_l_stc [W]"]
    return (inputs - outputs).to_numpy()


def destruction_total(df: pd.DataFrame) -> Array:
    """Sum of all reported component destructions [W]."""
    cols = [c for c in ("Xc_comb [W]", "Xc_tank [W]", "Xc_mix [W]", "Xc_stc [W]", "Xc_uv [W]") if c in df.columns]
    return df[cols].sum(axis=1).to_numpy()


# ------------------------------------------------------------ A4 fuel exergy


def test_fuel_exergy_keeps_chemical_exergy_factor():
    """Fuel exergy is 0.93 of the fuel energy and is not replaced by the electricity rule."""
    model = GasBoilerTank(dV_mix_w_out_max=1e-4)
    df = run(model, 0.5, 300, [("00:00", "00:30", 1.0)], T_init=55.0)
    on = df["E_NG [W]"] > 0
    assert on.any()
    np.testing.assert_allclose(df.loc[on, "X_NG [W]"], ex_eff_NG * df.loc[on, "E_NG [W]"])
    np.testing.assert_allclose(df["X_tot [W]"], ex_eff_NG * df["E_NG [W]"])


@pytest.mark.parametrize("T0", [-5.0, 10.0, 30.0])
def test_destructions_close_boundary_with_mains_counted_once(T0):
    """Combustor, tank and valve destructions sum to the boundary balance; each is nonnegative."""
    model = GasBoilerTank(dV_mix_w_out_max=1e-4)
    df = run(model, 4, 300, [("00:00", "01:00", 1.0), ("02:00", "02:30", 0.4)], T_init=58.0, T0=T0)
    np.testing.assert_allclose(destruction_total(df), gas_boundary(df), atol=1e-6)
    for col in ("Xc_comb [W]", "Xc_tank [W]", "Xc_mix [W]"):
        assert df[col].min() >= -1e-6, col
    off = df["E_NG [W]"].eq(0.0)
    np.testing.assert_allclose(df.loc[off, "Xc_comb [W]"], 0.0, atol=1e-12)
    np.testing.assert_allclose(df["Xst_tank [W]"], stored_exergy_rate(df, model), rtol=1e-12, atol=1e-9)
    assert_closed(df, model)


def test_gas_rerun_identical_and_flows_consistent():
    """Repeated runs on one instance agree, and the first row has a defined inlet flow."""
    model = GasBoilerTank(dV_mix_w_out_max=1e-4)
    first = run(model, 1, 300, [("00:00", "01:00", 1.0)], T_init=65.0)
    second = run(model, 1, 300, [("00:00", "01:00", 1.0)], T_init=65.0)
    pd.testing.assert_frame_equal(first, second)
    assert first["dV_tank_w_in [m3/s]"].iloc[0] > 0
    assert_closed(first, model)


def test_gas_uv_heat_counted_once():
    """A 100 W lamp heats the gas tank once, by its in-tank share (TMHP default 0.9: 90 W, not 190 W)."""
    uv = UVLamp(lamp_watts=100.0, exposure_sec=3 * HOUR, num_switching=1, period_sec=3 * HOUR)
    model = GasBoilerTank(uv=uv, T_tank_w_lower_bound=0.0, T_tank_w_upper_bound=1.0)
    model.UA_tank = 0.0
    df = run(model, 1, 600, [("00:00", "00:00", 0.0)], T_init=50.0, T0=20.0)
    gain = model.C_tank * (df["T_tank_w [°C]"].iloc[-1] - 50.0) / HOUR
    assert gain == pytest.approx(90.0, rel=1e-9)
    np.testing.assert_allclose(df["Xc_uv [W]"], 10.0)
    np.testing.assert_allclose(df["E_tot [W]"], 100.0)
    np.testing.assert_allclose(destruction_total(df), gas_boundary(df), atol=1e-6)


def test_gas_daily_draw_repeats_every_day():
    """The daily schedule applies on every simulated day of the gas tank."""
    model = GasBoilerTank(dV_mix_w_out_max=1e-4)
    df = run(model, 48, 3600, [("07:00", "08:00", 1.0)])
    vol = flow(df, "dV_mix_w_out [m3/s]").reshape(2, -1).sum(axis=1)
    assert vol[0] > 0
    np.testing.assert_allclose(vol, vol[0], rtol=1e-12)


# --------------------------------------------------------------- A7 solar


def daylight(n: int, dt: int, peak: float = 700.0) -> Array:
    """Clear-day irradiance profile [W/m²], zero outside 06–18 h."""
    hour = (np.arange(n) * dt / HOUR) % 24
    return np.where((hour >= 6) & (hour < 18), peak * np.sin(np.pi * (hour - 6) / 12), 0.0)


@pytest.mark.parametrize("mode", ["tank_circuit", "mains_preheat"])
@pytest.mark.parametrize("cls", [GasBoilerTank, SolarAssistedGasBoiler])
def test_gas_solar_runs_day_and_night(cls, mode):
    """The real collector runs through a whole day with finite heat and closed balances."""
    model = cls(stc=SolarThermalCollector(), stc_mode=mode, dV_mix_w_out_max=1e-4, **solar_clock())
    n = 24
    irr = daylight(n, HOUR)
    df = run(
        model,
        24,
        HOUR,
        [("07:00", "08:00", 1.0), ("12:00", "13:00", 0.5), ("19:00", "21:00", 0.6)],
        T_init=45.0,
        T0=15.0,
        I_DN_schedule=irr,
        I_dH_schedule=0.2 * irr,
    )
    assert np.isfinite(df["Q_sub_tank [W]"]).all()
    assert np.isfinite(df["E_stc_pump [W]"]).all()
    night = irr == 0
    assert not df.loc[night, "stc_active [-]"].any()
    assert df.loc[~night, "stc_active [-]"].any()
    np.testing.assert_allclose(destruction_total(df), gas_boundary(df, mode == "mains_preheat"), atol=1e-6)
    assert df["Xc_stc [W]"].min() >= -1e-6
    assert_closed(df, model)
    np.testing.assert_allclose(df["E_tot [W]"], df["E_NG [W]"] + df["E_stc_pump [W]"])


def test_unsupported_stc_mode_raises():
    """An unknown collector placement is rejected instead of ignored."""
    with pytest.raises(ValueError, match="stc_mode"):
        SolarAssistedGasBoiler(**noon_sun_clock(), stc=SolarThermalCollector(), stc_mode="roof_loop")
    with pytest.raises(ValueError, match="stc_mode"):
        GasBoilerTank(**noon_sun_clock(), stc=SolarThermalCollector(), stc_mode="")
