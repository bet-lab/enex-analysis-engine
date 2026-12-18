"""ASHPB API route functions, called directly (no server) with scratch data."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi", reason="API extra not installed")
pytest.importorskip("pydantic", reason="API extra not installed")

from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from enex_analysis.api.routers import ashpb_router as router_mod  # noqa: E402

DHW_FILE = "Annex_42_DHW_1min_200L.csv"
MILD_FILE = "Seoul_251101_T0.csv"


@pytest.fixture(autouse=True)
def _isolated_config(monkeypatch):
    """Start every test with no data directory, annual file, or cache configured."""
    monkeypatch.delenv("ENEX_DATA_DIR", raising=False)
    monkeypatch.delenv("ENEX_ANNUAL_DATA_PATH", raising=False)
    monkeypatch.setattr(router_mod, "DATA_DIR", None)
    monkeypatch.setattr(router_mod, "ANNUAL_DATA_PATH", None)
    router_mod._ANNUAL_CACHE.clear()


def write_profiles(root: Path, dhw_lph: np.ndarray, temp_c: np.ndarray) -> Path:
    """Write one-day DHW (L/h) and weather (°C) profiles in the files' real layouts."""
    pd.DataFrame({"Jan": dhw_lph}).to_csv(root / DHW_FILE, index=False)
    pd.DataFrame({"지점": 108, "기온(°C)": temp_c}).to_csv(root / MILD_FILE, index=False, encoding="cp949")
    return root


def configure_data(monkeypatch, root: Path) -> None:
    """Point the router at a scratch data directory through the supported variable."""
    monkeypatch.setenv("ENEX_DATA_DIR", str(root))


def annual_frame(n: int, dt_s: float, pulse_row: int | None, power_w: float = 3000.0) -> pd.DataFrame:
    """Build an annual-results table with an optional one-row power pulse."""
    power = np.zeros(n)
    if pulse_row is not None:
        power[pulse_row] = power_w
    return pd.DataFrame(
        {
            "time_h": np.arange(n) * dt_s / 3600.0,
            "T_tank_w [°C]": 50.0,
            "E_tot [W]": power,
            "E_cmp [W]": power,
            "cop_sys [-]": 3.0,
            "hp_is_on": power > 0,
        }
    )


def configure_annual(monkeypatch, tmp_path: Path, frame: pd.DataFrame) -> None:
    """Write ``frame`` as the annual file and point the router at it."""
    path = tmp_path / "annual_results.csv"
    frame.to_csv(path, index=False)
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))


# --------------------------------------------------------------------------- profiles


def test_season_profile_without_configured_data_is_an_explicit_error():
    """No data directory configured: an HTTP 503 naming the variable, not 5 °C and zero draw."""
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    assert caught.value.status_code == 503
    assert "ENEX_DATA_DIR" in caught.value.detail


def test_season_profile_with_missing_file_names_the_file(monkeypatch, tmp_path):
    """A configured directory without the profile files gives a 404 that names the missing file."""
    configure_data(monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    assert caught.value.status_code == 404
    assert DHW_FILE in caught.value.detail


def test_short_profile_is_rejected_instead_of_padded(monkeypatch, tmp_path):
    """A weather file shorter than one day is an error; the last value is not repeated to fill it."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1000, 3.0))
    configure_data(monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    assert caught.value.status_code == 422
    assert "1440" in caught.value.detail


@pytest.mark.parametrize("dt_s", [60, 180, 300, 900])
def test_one_minute_draw_pulse_keeps_its_volume_at_every_step_size(monkeypatch, tmp_path, dt_s):
    """A 360 L/h pulse lasting one minute is 6 L whatever the simulation step."""
    dhw = np.zeros(1440)
    dhw[1] = 360.0
    write_profiles(tmp_path, dhw, np.full(1440, 5.0))
    configure_data(monkeypatch, tmp_path)
    steps = 86400 // dt_s
    _, flow_m3s = router_mod.load_season_data("Mild", steps, dt_s)
    assert flow_m3s.sum() * dt_s * 1000.0 == pytest.approx(6.0, rel=1e-9)


def test_temperature_is_the_mean_over_each_step_not_a_point_sample(monkeypatch, tmp_path):
    """A 5-minute step takes the average of its five one-minute values."""
    write_profiles(tmp_path, np.zeros(1440), np.arange(1440, dtype=float))
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 288, 300)
    assert t0[0] == pytest.approx(2.0)
    assert t0[1] == pytest.approx(7.0)
    assert t0[-1] == pytest.approx(1437.0)


def test_profile_repeats_daily_for_multi_day_runs(monkeypatch, tmp_path):
    """The second day repeats the first on the same grid, including a step that does not divide a day."""
    temp = np.arange(1440, dtype=float)
    write_profiles(tmp_path, np.zeros(1440), temp)
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 6, 28800)
    assert t0[0] == pytest.approx(temp[:480].mean())
    assert t0[3] == pytest.approx(temp[:480].mean())


# ------------------------------------------------------------------------ request


@pytest.mark.parametrize(("hours", "dt_s"), [(1, 700), (2, 7000), (24, 3601)])
def test_duration_not_divisible_by_step_is_rejected(hours, dt_s):
    """The run length must be a whole number of steps."""
    with pytest.raises(ValidationError, match="multiple"):
        router_mod.ASHPBSimulationRequest(simulation_period_hours=hours, dt_s=dt_s)


def test_unknown_season_profile_is_rejected():
    """Only the four documented profile names are accepted."""
    with pytest.raises(ValidationError):
        router_mod.ASHPBSimulationRequest(season_profile="Autumn")


def test_router_object_is_created_once():
    """The module builds one ``APIRouter``; the old duplicate assignment is gone."""
    tree = ast.parse(Path(router_mod.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) == "APIRouter"
    ]
    assert len(calls) == 1


# --------------------------------------------------------------- simulate route


class _FakeBoiler:
    """Stand-in model: constant 1 kW electric input for every step."""

    def __init__(self, hp_capacity: float):
        self.hp_capacity = hp_capacity

    def analyze_dynamic(self, *, simulation_period_sec, dt_s, **_kwargs):
        """Return a table with one row per step and a constant 1000 W draw."""
        n = len(np.arange(0, simulation_period_sec, dt_s))
        return pd.DataFrame({"E_tot [W]": np.full(n, 1000.0), "T_tank_w [°C]": np.full(n, 50.0)})


def test_cumulative_energy_is_labelled_at_the_end_of_each_interval(monkeypatch):
    """Row 0 holds the first 900 s of energy and says so: it is labelled 0.25 h, not 0 h."""
    monkeypatch.setattr(router_mod, "AirSourceHeatPumpBoiler", _FakeBoiler)
    request = router_mod.ASHPBSimulationRequest(simulation_period_hours=1, dt_s=900, dhw_usage_LPM=0.0)
    rows = router_mod.simulate_ashpb(request)["results"]
    assert [r["time_h"] for r in rows] == pytest.approx([0.0, 0.25, 0.5, 0.75])
    assert [r["time_end_h"] for r in rows] == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert [r["cumulative_energy [kWh]"] for r in rows] == pytest.approx([0.25, 0.5, 0.75, 1.0])


def test_constant_profile_runs_the_real_model_end_to_end():
    """Smoke test with the real heat-pump boiler: six 10-minute rows, finite energy."""
    request = router_mod.ASHPBSimulationRequest(
        simulation_period_hours=1, dt_s=600, dhw_usage_LPM=1.2, T_tank_init_C=55.0
    )
    rows = router_mod.simulate_ashpb(request)["results"]
    assert len(rows) == 6
    assert rows[-1]["time_end_h"] == pytest.approx(1.0)
    assert rows[-1]["cumulative_energy [kWh]"] >= rows[0]["cumulative_energy [kWh]"] >= 0.0


# ------------------------------------------------------------------ annual route


def test_annual_route_without_configured_file_is_an_explicit_error():
    """No annual file configured: HTTP 503 naming the variable."""
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    assert caught.value.status_code == 503
    assert "ENEX_ANNUAL_DATA_PATH" in caught.value.detail


def test_annual_route_with_missing_file_is_404(monkeypatch, tmp_path):
    """A configured but absent annual file gives 404."""
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(tmp_path / "absent.csv"))
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    assert caught.value.status_code == 404


@pytest.mark.parametrize("pulse_row", [0, 1, 14, 16, 100])
def test_annual_energy_does_not_depend_on_which_rows_survive_thinning(monkeypatch, tmp_path, pulse_row):
    """A 3 kW one-minute pulse is 0.05 kWh wherever it falls relative to the 15-row thinning."""
    configure_annual(monkeypatch, tmp_path, annual_frame(120, 60.0, pulse_row))
    out = router_mod.get_annual_data()
    assert out["total_energy_kWh"] == pytest.approx(0.05)
    for record in out["results"]:
        row = record["original_idx"]
        expected = 0.05 if pulse_row <= row else 0.0
        assert record["cumulative_energy [kWh]"] == pytest.approx(expected)
        assert record["time_end_h"] == pytest.approx((row + 1) * 60.0 / 3600.0)


def test_annual_block_mean_power_keeps_a_short_pulse_visible(monkeypatch, tmp_path):
    """The block-mean column carries a pulse that the sampled instantaneous power misses."""
    configure_annual(monkeypatch, tmp_path, annual_frame(120, 60.0, 5))
    out = router_mod.get_annual_data()
    first = out["results"][0]
    assert first["E_tot [W]"] == 0.0
    assert first["E_tot_block_mean [W]"] == pytest.approx(3000.0 / 15.0)


def test_annual_energy_uses_the_actual_row_spacing(monkeypatch, tmp_path):
    """Rows 5 minutes apart integrate with 300 s widths, not an assumed 60 s."""
    configure_annual(monkeypatch, tmp_path, annual_frame(60, 300.0, 3))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(3000.0 * 300.0 / 3.6e6)


def test_annual_table_without_time_column_is_rejected(monkeypatch, tmp_path):
    """No ``time_h`` column: 422 instead of an assumed 60 s spacing."""
    configure_annual(monkeypatch, tmp_path, annual_frame(30, 60.0, 1).drop(columns="time_h"))
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    assert caught.value.status_code == 422


def test_cycle_diagram_index_is_range_checked(monkeypatch, tmp_path):
    """An index past the table is a 400 that names the table length."""
    configure_annual(monkeypatch, tmp_path, annual_frame(30, 60.0, None))
    with pytest.raises(HTTPException) as caught:
        router_mod.generate_cycle_diagram(router_mod.CycleDiagramRequest(index=30))
    assert caught.value.status_code == 400
