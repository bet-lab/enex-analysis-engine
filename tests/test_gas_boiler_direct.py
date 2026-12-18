"""Contracts of the direct-supply gas boiler (A6, A11).

The steady snapshot derives its flows from the target heat and closes its
energy, entropy and exergy balances; capacity limits saturate the delivered
heat and report the unmet service demand; the daily schedule repeats.
"""

from __future__ import annotations

import numpy as np
import pytest

from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.tmhp.constants import c_w, rho_w


def balance_residuals(result: dict) -> list[float]:
    """Residual of every component balance in the steady result dictionaries."""
    out = []
    for key in ("energy_balance", "entropy_balance", "exergy_balance"):
        for b in result[key].values():
            total = sum(b["in"].values()) + sum(b.get("gen", {}).values())
            total -= sum(b["out"].values()) + sum(b.get("con", {}).values())
            out.append(total)
    return out


@pytest.mark.parametrize("eta", [0.85, 0.9, 0.95])
def test_gas_boiler_steady_delivers_target_heat(eta):
    """The steady snapshot heats water by the requested load and closes all balances."""
    r = GasBoiler(eta_comb=eta).analyze_steady(T0=20.0, Q_heat_target=9000.0)
    assert r["Q_w_comb_out [W]"] - r["Q_w_sup [W]"] == pytest.approx(9000.0, rel=1e-12)
    assert r["E_NG [W]"] == pytest.approx(9000.0 / eta)
    assert r["dV_w_sup_comb [m3/s]"] > 0
    np.testing.assert_allclose(balance_residuals(r), 0.0, atol=1e-6)
    assert r["S_g_comb [W/K]"] > 0
    assert r["X_c_comb [W]"] == pytest.approx(
        r["X_NG [W]"] - r["X_exh [W]"] - (r["X_w_comb_out [W]"] - r["X_w_sup [W]"])
    )


def test_gas_boiler_capacity_saturates_and_reports_unmet():
    """A capacity below the demand limits the delivered heat and reports the shortfall."""
    full = [("00:00", "24:00", 1.0)]
    model = GasBoiler(dV_w_serv_m3s=1e-4)
    big = model.analyze_dynamic(120, 60, full, [20.0, 20.0], heater_capacity_const=15000.0)
    small = model.analyze_dynamic(120, 60, full, [20.0, 20.0], heater_capacity_const=1000.0)
    assert big["dV_w_serv_unmet [m3/s]"].eq(0.0).all()
    assert small["Q_comb_load [W]"].max() == pytest.approx(1000.0)
    assert small["dV_w_serv_unmet [m3/s]"].min() > 0
    assert small["Q_w_serv_unmet [W]"].min() > 0
    assert small["E_NG [W]"].iloc[0] < big["E_NG [W]"].iloc[0]
    with pytest.raises(ValueError):
        model.analyze_dynamic(
            120, 60, full, [20.0, 20.0], heater_capacity_const=1.0, heater_capacity_schedule=[1.0, 1.0]
        )


def test_gas_boiler_daily_draw_repeats_every_day():
    """The direct boiler's schedule applies on every day."""
    model = GasBoiler(dV_w_serv_m3s=1e-4)
    df = model.analyze_dynamic(2 * 86400, 3600, [("07:00", "08:00", 1.0)], np.full(48, 10.0))
    vol = df["dV_w_serv [m3/s]"].to_numpy().reshape(2, -1).sum(axis=1)
    assert vol[0] > 0
    np.testing.assert_allclose(vol, vol[0])


def test_gas_boiler_rejects_period_not_divisible_by_step():
    """A period that is not a whole number of steps raises instead of truncating."""
    with pytest.raises(ValueError, match="divisible"):
        GasBoiler().analyze_dynamic(90, 60, [("00:00", "24:00", 1.0)], [20.0, 20.0])


def test_gas_boiler_low_setpoint_reports_temperature_shortfall():
    """A setpoint below the service target delivers colder water and reports the missing heat."""
    model = GasBoiler(T_comb_setpoint=40.0, T_serv_w=45.0, T_sup_w=15.0, dV_w_serv_m3s=1e-4)
    df = model.analyze_dynamic(60, 60, [("00:00", "24:00", 1.0)], [20.0])
    row = df.iloc[0]
    assert row["dV_w_serv_unmet [m3/s]"] == 0.0
    assert row["T_serv_w [°C]"] == pytest.approx(40.0)
    expected = c_w * rho_w * 1e-4 * (45.0 - 40.0)
    assert row["Q_w_serv_unmet [W]"] == pytest.approx(expected, rel=1e-12)


def test_gas_boiler_setpoint_not_above_mains_rejected():
    """A boiler that cannot heat above the mains temperature is rejected at construction."""
    with pytest.raises(ValueError, match="T_comb_setpoint"):
        GasBoiler(T_comb_setpoint=15.0, T_sup_w=15.0)
