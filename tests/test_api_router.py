"""ASHPB API route functions, called directly (no server) with scratch data."""

from __future__ import annotations

import ast
import gzip
import os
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
    """Start every test with no data directory or annual file in the environment and an empty cache.

    The module-level overrides are *not* reset here: the package must ship with
    them unset, which ``test_module_ships_without_a_configured_data_path``
    asserts, so a built-in path would fail a test instead of being masked.
    """
    monkeypatch.delenv("ENEX_DATA_DIR", raising=False)
    monkeypatch.delenv("ENEX_ANNUAL_DATA_PATH", raising=False)
    router_mod._ANNUAL_CACHE.clear()
    yield
    router_mod._ANNUAL_CACHE.clear()


def test_module_ships_without_a_configured_data_path():
    """No data directory or annual file is built in; only the environment configures them."""
    assert router_mod.DATA_DIR is None
    assert router_mod.ANNUAL_DATA_PATH is None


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
    assert str(tmp_path) not in caught.value.detail


def unreadable(path: Path) -> bool:
    """Remove every permission bit of ``path`` and report whether reading it now fails (not as root)."""
    path.chmod(0)
    try:
        path.read_bytes()
    except PermissionError:
        return True
    return False


def test_unreadable_profile_file_is_a_422_naming_only_the_file(monkeypatch, tmp_path):
    """A DHW profile that exists but cannot be opened is 422 with its base name, not a 500."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    configure_data(monkeypatch, tmp_path)
    try:
        if not unreadable(tmp_path / DHW_FILE):
            pytest.skip("permission bits do not stop this user from reading")
        with pytest.raises(HTTPException) as caught:
            router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    finally:
        (tmp_path / DHW_FILE).chmod(0o600)
    assert caught.value.status_code == 422
    assert DHW_FILE in caught.value.detail and "PermissionError" in caught.value.detail
    assert str(tmp_path) not in caught.value.detail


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


def per_second_step_means(per_minute: np.ndarray, dt_s: int, n_steps: int) -> np.ndarray:
    """Independent oracle: expand to one value per second, repeat daily, and average each step."""
    per_second: np.ndarray = np.repeat(np.asarray(per_minute, dtype=float), 60)
    covered: np.ndarray = np.resize(per_second, n_steps * dt_s)
    means: np.ndarray = covered.reshape(n_steps, dt_s).mean(axis=1)
    return means


@pytest.mark.parametrize(
    ("dt_s", "n_steps"),
    [(25200, 24), (7000, 36), (90, 1920), (45, 3840), (600, 288)],
    ids=["25200s-7days", "7000s-70h", "90s-2days", "45s-2days", "600s-2days-control"],
)
def test_profile_repeats_daily_on_steps_that_do_not_divide_a_day(monkeypatch, tmp_path, dt_s, n_steps):
    """Steps that straddle midnight (25 200 s, 7 000 s) or split minutes (90 s, 45 s) equal the per-second mean.

    The expected values come from an independent one-second expansion of the
    one-minute profile; 600 s is a control that divides both a minute grid and a day.
    """
    temp = (np.arange(1440) % 97).astype(float)
    dhw_lph = np.zeros(1440)
    dhw_lph[[1, 700, 1439]] = [360.0, 120.0, 60.0]
    write_profiles(tmp_path, dhw_lph, temp)
    configure_data(monkeypatch, tmp_path)
    t0, flow = router_mod.load_season_data("Mild", n_steps, dt_s)
    np.testing.assert_allclose(t0, per_second_step_means(temp, dt_s, n_steps), rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(flow, per_second_step_means(dhw_lph / 3.6e6, dt_s, n_steps), rtol=1e-12, atol=1e-18)
    volume_l = flow.sum() * dt_s * 1000.0
    expected_l = np.resize(np.repeat(dhw_lph / 3600.0, 60), n_steps * dt_s).sum()
    assert volume_l == pytest.approx(expected_l, rel=1e-9)


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"", "EmptyDataError"),
        (b"Jan\nbad\n" + b"0\n" * 1439, "non-numeric"),
        (b"Jan\ninf\n" + b"0\n" * 1439, "non-finite"),
        (b'Jan\n"0\n1\n' + b"0\n" * 1439, "ParserError"),
    ],
    ids=["empty", "text-value", "inf", "unterminated-quote"],
)
def test_unusable_dhw_file_is_a_422_naming_only_the_file(monkeypatch, tmp_path, content, reason):
    """An empty, malformed or non-numeric DHW profile is HTTP 422 with the base name, not a 500 or a path."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    (tmp_path / DHW_FILE).write_bytes(content)
    configure_data(monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    assert caught.value.status_code == 422
    assert DHW_FILE in caught.value.detail and reason in caught.value.detail
    assert str(tmp_path) not in caught.value.detail


def test_weather_file_in_the_wrong_encoding_is_a_422(monkeypatch, tmp_path):
    """Bytes that are not cp949 give 422 naming the weather file."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    (tmp_path / MILD_FILE).write_bytes(b"\xff\xfe\xfa\n" * 1500)
    configure_data(monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild"))
    assert caught.value.status_code == 422
    assert MILD_FILE in caught.value.detail and str(tmp_path) not in caught.value.detail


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
    assert "absent.csv" in caught.value.detail and str(tmp_path) not in caught.value.detail


def annual_route_error(monkeypatch, path: Path) -> HTTPException:
    """Point the router at ``path`` and return the HTTP error of ``/annual-data``."""
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    return caught.value


def test_annual_file_in_inaccessible_directory_is_422(monkeypatch, tmp_path):
    """A directory that denies traversal must not make an existing file look absent."""
    parent = tmp_path / "private"
    parent.mkdir()
    path = parent / "annual_results.csv"
    path.write_text("time_h,E_tot [W]\n0,1000\n1,1000\n")
    try:
        parent.chmod(0)
        try:
            path.stat()
        except PermissionError:
            pass
        else:
            pytest.skip("directory permissions do not stop this user from inspecting the file")
        error = annual_route_error(monkeypatch, path)
    finally:
        parent.chmod(0o700)
    assert error.status_code == 422
    assert path.name in error.detail and "PermissionError" in error.detail
    assert parent.name not in error.detail and str(tmp_path) not in error.detail


def test_annual_file_without_read_permission_is_422(monkeypatch, tmp_path):
    """An annual file that exists but cannot be opened is 422 naming only its base name."""
    path = tmp_path / "annual_results.csv"
    path.write_text("time_h,E_tot [W]\n0,1000\n1,1000\n")
    try:
        if not unreadable(path):
            pytest.skip("permission bits do not stop this user from reading")
        error = annual_route_error(monkeypatch, path)
    finally:
        path.chmod(0o600)
    assert error.status_code == 422
    assert "annual_results.csv" in error.detail and "PermissionError" in error.detail
    assert str(tmp_path) not in error.detail


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"ab", "BadGzipFile"),
        (gzip.compress(b"time_h,E_tot [W]\n0,1000\n1,1000\n" * 50)[:40], "EOFError"),
    ],
    ids=["not-gzip", "truncated-gzip"],
)
def test_corrupt_compressed_annual_file_is_422(monkeypatch, tmp_path, content, reason):
    """A ``.csv.gz`` that is not gzip, or is cut short, is 422 naming the file and the failure."""
    path = tmp_path / "annual_results.csv.gz"
    path.write_bytes(content)
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422
    assert "annual_results.csv.gz" in error.detail and reason in error.detail
    assert str(tmp_path) not in error.detail


@pytest.mark.parametrize(
    ("failing_call", "error", "status"),
    [
        (1, PermissionError(13, "Permission denied"), 422),
        (2, PermissionError(13, "Permission denied"), 422),
        (2, FileNotFoundError(2, "No such file or directory"), 404),
    ],
    ids=["existence-check", "identity-stat", "removed-before-stat"],
)
def test_annual_file_that_cannot_be_examined_is_422(monkeypatch, tmp_path, failing_call, error, status):
    """``stat`` failing in the existence check or in the cache-identity ``stat``: 422, or 404 if the file vanished."""
    path = tmp_path / "annual_results.csv"
    path.write_text("time_h,E_tot [W]\n0,1000\n1,1000\n")
    real_stat = Path.stat
    calls = {"n": 0}

    def failing_stat(self, *args, **kwargs):
        if self.name == path.name:
            calls["n"] += 1
            if calls["n"] >= failing_call:
                raise error
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", failing_stat)
    caught = annual_route_error(monkeypatch, path)
    assert calls["n"] >= failing_call, "the stat that should fail was never reached"
    assert caught.status_code == status
    assert "annual_results.csv" in caught.detail and str(tmp_path) not in caught.detail


def test_annual_file_removed_while_being_read_is_404(monkeypatch, tmp_path):
    """A file that disappears between the existence check and the read is reported as absent."""
    path = tmp_path / "annual_results.csv"
    path.write_text("time_h,E_tot [W]\n0,1000\n1,1000\n")
    real_read_bytes = Path.read_bytes

    def read_after_removal(self):
        """Remove the file just before the router reads it (the file is read once, as bytes)."""
        if self.name == path.name:
            os.unlink(self)
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", read_after_removal)
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 404
    assert "annual_results.csv" in error.detail and str(tmp_path) not in error.detail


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


def test_annual_table_without_power_column_is_rejected(monkeypatch, tmp_path):
    """No ``E_tot [W]`` column: 422 instead of a total energy of 0 kWh."""
    path = tmp_path / "annual_results.csv"
    path.write_text("time_h\n0\n1\n")
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    assert caught.value.status_code == 422
    assert "E_tot [W]" in caught.value.detail


@pytest.mark.parametrize(
    "content",
    [
        "",
        "time_h,E_tot [W]\n0,1000\nfoo,1000\n",
        "time_h,E_tot [W]\n0,inf\n1,1000\n",
        "time_h,E_tot [W]\n0,1000\n1,\n",
        "time_h,E_tot [W]\n0,1000\n1,abc\n",
        "time_h,E_tot [W]\n0,1000\n0,1000\n",
        "time_h,E_tot [W]\n1,1000\n0,1000\n",
        "time_h,E_tot [W]\n0,1000\ninf,1000\n",
        'time_h,E_tot [W]\n0,"1000\n1,0\n',
        "time_h,E_tot [W]\n0,1e307\n1,1e307\n",
        "time_h,E_tot [W]\n0,1000\n1e306,1000\n",
        "time_h,E_tot [W],E_tot [W]\n0,0,1000\n1,0,1000\n",
        "time_h,time_h,E_tot [W]\n0,5,1000\n1,6,1000\n",
        "time_h,E_tot [W]\n0,1,1000\n1,3,1000\n",
        "time_h,E_tot [W]\n0,True\n1,False\n",
        "time_h,E_tot [W]\n0,True\n1,\n",
    ],
    ids=[
        "empty",
        "text-time",
        "inf-power",
        "empty-power",
        "text-power",
        "repeated-time",
        "decreasing",
        "inf-time",
        "quote",
        "energy-overflow",
        "width-overflow",
        "duplicate-power-column",
        "duplicate-time-column",
        "more-fields-than-names",
        "boolean-power",
        "boolean-power-with-gap",
    ],
)
def test_unusable_annual_file_is_a_422_naming_only_the_file(monkeypatch, tmp_path, content):
    """Unreadable or ambiguous CSV, non-numeric, boolean or non-finite values, and non-increasing time are 422.

    Ambiguous means a repeated column name (pandas would rename the second
    copy) or rows with more fields than names (pandas would move the first
    field into the index). Energy that overflows to infinity is also 422.
    """
    path = tmp_path / "annual_results.csv"
    path.write_text(content)
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    with pytest.raises(HTTPException) as caught:
        router_mod.get_annual_data()
    assert caught.value.status_code == 422
    assert str(tmp_path) not in caught.value.detail


def test_annual_block_mean_is_time_weighted_and_repeats_the_last_width(monkeypatch, tmp_path):
    """Times 0, 1, 3 h with 1000, 0, 0 W: 1 kWh in total, block mean 1 kWh / 5 h = 200 W."""
    path = tmp_path / "annual_results.csv"
    path.write_text("time_h,E_tot [W]\n0,1000\n1,0\n3,0\n")
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    out = router_mod.get_annual_data()
    assert out["total_energy_kWh"] == pytest.approx(1.0)
    assert out["results"][0]["E_tot_block_mean [W]"] == pytest.approx(200.0)


def test_annual_summary_uses_row_positions_not_index_labels():
    """A table whose index labels are not 0..n-1 is thinned and integrated by position."""
    frame = pd.DataFrame({"time_h": [0.0, 1.0, 2.0], "E_tot [W]": [1000.0, 2000.0, 0.0]}, index=[7, 3, 5])
    out = router_mod.summarize_annual(frame, step=2)
    assert [r["original_idx"] for r in out["results"]] == [0, 2]
    assert [r["time_end_h"] for r in out["results"]] == pytest.approx([1.0, 3.0])
    assert [r["cumulative_energy [kWh]"] for r in out["results"]] == pytest.approx([1.0, 3.0])
    assert [r["E_tot_block_mean [W]"] for r in out["results"]] == pytest.approx([1500.0, 0.0])
    assert out["total_energy_kWh"] == pytest.approx(3.0)


def test_cycle_diagram_index_is_range_checked(monkeypatch, tmp_path):
    """An index past the table is a 400 that names the table length."""
    configure_annual(monkeypatch, tmp_path, annual_frame(30, 60.0, None))
    with pytest.raises(HTTPException) as caught:
        router_mod.generate_cycle_diagram(router_mod.CycleDiagramRequest(index=30))
    assert caught.value.status_code == 400


# ------------------------------------------------------------------ table layout


def season_error(monkeypatch, tmp_path: Path) -> HTTPException:
    """Run a one-hour ``Mild`` simulation on the profiles in ``tmp_path`` and return its HTTP error."""
    configure_data(monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as caught:
        router_mod.simulate_ashpb(router_mod.ASHPBSimulationRequest(season_profile="Mild", simulation_period_hours=1))
    return caught.value


@pytest.mark.parametrize(
    ("target", "content", "reason"),
    [
        (MILD_FILE, "temp\n" + "10,20\n" * 1440, "fields"),
        (MILD_FILE, "temp,temp\n" + "10,20\n" * 1440, "repeats"),
        (MILD_FILE, "temp\n" + "10,\n" * 1440, "fields"),
        (MILD_FILE, "지점,기온(°C)\n" + "108\n" + "108,5\n" * 1439, "fields"),
        (DHW_FILE, "Jan\n" + "0,1\n" * 1440, "fields"),
        (DHW_FILE, "Jan,Jan\n" + "0,1\n" * 1440, "repeats"),
        (DHW_FILE, "Jan\n" + "0,\n" * 1440, "fields"),
    ],
    ids=[
        "temperature-wider-rows",
        "temperature-repeated-name",
        "temperature-empty-trailing-field",
        "temperature-short-row",
        "dhw-wider-rows",
        "dhw-repeated-name",
        "dhw-empty-trailing-field",
    ],
)
def test_ambiguous_season_profile_is_a_422_naming_only_the_file(monkeypatch, tmp_path, target, content, reason):
    """A profile whose rows do not match its header, or that repeats a column name, is not simulated.

    Before, header ``temp`` over rows ``10,20`` made pandas use the first field
    as the index and the run used 20 °C with HTTP 200; ``temp,temp`` used the
    first column, also with 200.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    encoding = "cp949" if target == MILD_FILE else "utf-8"
    (tmp_path / target).write_bytes(content.encode(encoding))
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert target in error.detail and reason in error.detail
    assert str(tmp_path) not in error.detail


def test_cp949_weather_profile_with_korean_names_is_read(monkeypatch, tmp_path):
    """The real cp949 layout (station and temperature in Korean) passes the layout check and is used."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 7.5))
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.5))


@pytest.mark.parametrize(
    "content",
    [
        "time_h,E_tot [W]\n0,1000,\n1,2000,\n",
        "time_h,E_tot [W]\n0,1000\n1,2000,\n",
        "time_h,E_tot [W]\n0\n1,2000\n",
        "time_h,E_tot [W],\n0,1000\n1,2000\n",
    ],
    ids=["empty-trailing-field-every-row", "empty-trailing-field-one-row", "short-row", "header-wider"],
)
def test_annual_row_width_must_equal_the_header_width(monkeypatch, tmp_path, content):
    """Every record has exactly as many fields as the header, empty trailing ones included (io-guide contract).

    Before, rows ``0,1000,`` and ``1,2000,`` under a two-field header gave 200
    and 3 kWh, because pandas dropped the empty extra field without a warning.
    """
    path = tmp_path / "annual_results.csv"
    path.write_text(content)
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422
    assert "annual_results.csv" in error.detail and "fields" in error.detail
    assert str(tmp_path) not in error.detail


@pytest.mark.parametrize("name", ["annual_results.csv.zst", "annual_results.csv.tar", "annual_results.tar.gz"])
def test_annual_file_in_an_unsupported_compression_is_422(monkeypatch, tmp_path, name):
    """A zstd or tar file is 422 naming the file, not a 500 from a missing optional decoder."""
    path = tmp_path / name
    path.write_bytes(b"not a table")
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422
    assert name in error.detail and "compression" in error.detail
    assert str(tmp_path) not in error.detail


def compressed(kind: str, data: bytes) -> bytes:
    """Return ``data`` compressed as ``kind`` (gz, bz2, xz or zip with one member)."""
    import bz2
    import io
    import lzma
    import zipfile

    if kind == "gz":
        return gzip.compress(data)
    if kind == "bz2":
        return bz2.compress(data)
    if kind == "xz":
        return lzma.compress(data)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("annual_results.csv", data)
    return buffer.getvalue()


@pytest.mark.parametrize("kind", ["gz", "bz2", "xz", "zip"])
def test_annual_file_in_a_supported_compression_is_read(monkeypatch, tmp_path, kind):
    """Compressed annual tables are read like the plain one: 1000 W for 1 h then 0 W is 1 kWh."""
    path = tmp_path / f"annual_results.csv.{kind}"
    path.write_bytes(compressed(kind, b"time_h,E_tot [W]\n0,1000\n1,0\n2,0\n"))
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(1.0)


def test_zip_with_two_members_is_422(monkeypatch, tmp_path):
    """A zip archive must hold exactly one table; which one was meant is not guessed."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("a.csv", "time_h,E_tot [W]\n0,1000\n1,0\n")
        archive.writestr("b.csv", "time_h,E_tot [W]\n0,0\n1,0\n")
    path = tmp_path / "annual_results.zip"
    path.write_bytes(buffer.getvalue())
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422 and "annual_results.zip" in error.detail


def test_annual_file_with_a_utf8_byte_order_mark_is_read(monkeypatch, tmp_path):
    """A UTF-8 byte-order mark does not become part of the first column name."""
    path = tmp_path / "annual_results.csv"
    path.write_bytes(b"\xef\xbb\xbftime_h,E_tot [W]\n0,1000\n1,0\n2,0\n")
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(1.0)


def zip_with_member_flags(method: int, encrypted: bool) -> bytes:
    """Return a one-file zip whose member claims compression ``method`` and, optionally, encryption."""
    import io
    import struct
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("annual_results.csv", "time_h,E_tot [W]\n0,1000\n1,0\n")
    raw = bytearray(buffer.getvalue())
    central = raw.rfind(b"PK\x01\x02")
    for flags, method_at in ((6, 8), (central + 8, central + 10)):
        raw[method_at : method_at + 2] = struct.pack("<H", method)
        if encrypted:
            raw[flags] |= 1
    return bytes(raw)


@pytest.mark.parametrize(
    ("method", "encrypted"),
    [(9, False), (99, False), (0, True)],
    ids=["deflate64", "unknown-method", "encrypted"],
)
def test_zip_member_that_cannot_be_decoded_is_422(monkeypatch, tmp_path, method, encrypted):
    """A zip member in a method the standard library cannot read, or encrypted, is 422, not a 500.

    Before, ``zipfile`` raised ``NotImplementedError`` or ``RuntimeError``, which no handler caught.
    """
    path = tmp_path / "annual_results.zip"
    path.write_bytes(zip_with_member_flags(method, encrypted))
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422
    assert "annual_results.zip" in error.detail and "not supported" in error.detail
    assert str(tmp_path) not in error.detail


@pytest.mark.parametrize("method", ["ZIP_STORED", "ZIP_DEFLATED", "ZIP_BZIP2", "ZIP_LZMA"])
def test_zip_member_in_a_standard_method_is_read(monkeypatch, tmp_path, method):
    """Every method ``zipfile`` decodes on all supported Pythons is accepted: 1000 W for 1 h is 1 kWh."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=getattr(zipfile, method)) as archive:
        archive.writestr("annual_results.csv", "time_h,E_tot [W]\n0,1000\n1,0\n2,0\n")
    path = tmp_path / "annual_results.zip"
    path.write_bytes(buffer.getvalue())
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(1.0)


# ------------------------------------------------------------ control characters


@pytest.mark.parametrize("char", ["\x00", "\x01", "\x08", "\x0b", "\x0c", "\x1b", "\x1f"], ids=repr)
def test_control_character_in_a_table_is_422_not_a_truncated_number(monkeypatch, tmp_path, char):
    """A C0 control character (other than tab, CR, LF) makes the table unusable.

    Before, ``1\\x00000`` in the power column was read by pandas 2.2 as 1 W, and
    the route answered 200 with 2.001 kWh instead of 3 kWh.
    """
    path = tmp_path / "annual_results.csv"
    path.write_bytes(f"time_h,E_tot [W]\n0,1{char}000\n1,2000\n".encode())
    error = annual_route_error(monkeypatch, path)
    assert error.status_code == 422
    assert "annual_results.csv" in error.detail and "control character" in error.detail
    assert str(tmp_path) not in error.detail


def test_tab_inside_a_quoted_cell_is_allowed(monkeypatch, tmp_path):
    """Tab, CR and LF are ordinary text inside a quoted cell."""
    path = tmp_path / "annual_results.csv"
    path.write_bytes(b'time_h,E_tot [W],note\r\n0,1000,"a\tb"\r\n1,2000,"c\r\nd"\r\n')
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(3.0)


# --------------------------------------------------------------- blank lines


@pytest.mark.parametrize("blank", ["  ", "\t", " \t ", ""], ids=["spaces", "tab", "mixed", "empty"])
def test_blank_lines_around_the_table_are_skipped(monkeypatch, tmp_path, blank):
    """Empty lines, or lines of spaces and tabs, before the header and after the last row change nothing."""
    path = tmp_path / "annual_results.csv"
    path.write_text(f"{blank}\ntime_h,E_tot [W]\n0,1000\n1,2000\n{blank}\n{blank}\n")
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(3.0)


@pytest.mark.parametrize("blank", ["  ", "\t", ""], ids=["spaces", "tab", "empty"])
@pytest.mark.parametrize(
    ("rows", "line"),
    [(["{}", "0", "1"], 2), (["0", "{}", "1"], 3), (["0", "{}", "{}", "1", "{}", "2"], 3)],
    ids=["below-header", "between-rows", "first-of-several"],
)
def test_blank_line_between_rows_is_refused_with_its_line(tmp_path, blank, rows, line):
    """A one-column profile has no time of its own: a skipped blank row would move every later value up one minute."""
    path = tmp_path / "Annex_42_DHW_1min_200L.csv"
    path.write_text("\n".join(["Jan", *rows]).format(*[blank] * 3) + "\n")
    with pytest.raises(router_mod.ProfileDataError) as err:
        router_mod._read_table(path)
    assert err.value.status_code == 422
    assert err.value.detail.startswith(f"Annex_42_DHW_1min_200L.csv line {line} is blank")


def test_whitespace_lines_inside_quotes_are_kept(tmp_path):
    """A quoted multi-line cell keeps its whitespace-only line, and a quoted blank cell stays a cell."""
    path = tmp_path / "annual_results.csv"
    path.write_text('time_h,E_tot [W],note\n0,1000,"a\n   \nb"\n1,2000,"  "\n')
    table = router_mod._read_table(path)
    assert table["note"].tolist() == ["a\n   \nb", "  "]
    assert table["E_tot [W]"].tolist() == [1000, 2000]


# ------------------------------------------------- weather column selection


def write_weather(root: Path, header: str, row: str) -> None:
    """Write the Mild weather profile in cp949 with ``header`` and 1440 copies of ``row``."""
    (root / MILD_FILE).write_bytes((header + "\r\n" + (row + "\r\n") * 1440).encode("cp949"))


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("지점,기온(°C)", "108,7.5"),
        ("지점,기온 QC플래그,기온(°C)", "108,0,7.5"),
        ("지점,기온(°C),기온 QC플래그", "108,7.5,0"),
        ("지점명,지점,기온(°C)", "서울,108,7.5"),
        ("지점,지점명,일시,기온(°C),기온 QC플래그", "108,서울,2025-11-01 00:00,7.5,9"),
        ("지점,기온(°C),최고기온(°C)", "108,7.5,9.0"),
    ],
    ids=["code-and-temperature", "qc-first", "qc-last", "name-first", "kma-download", "maximum-beside"],
)
def test_weather_profile_uses_the_temperature_column_and_the_station_code(monkeypatch, tmp_path, header, row):
    """The observation column is exactly ``기온(°C)``, never the QC flag; the station is the exact ``지점`` column.

    Before, ``기온 QC플래그`` came first and 0 (the flag) was used as 0 °C, and
    a ``지점명`` column before ``지점`` was compared with 108, leaving no rows.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_weather(tmp_path, header, row)
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.5))


def test_other_stations_are_left_out_by_the_exact_station_column(monkeypatch, tmp_path):
    """Rows of station 119 are dropped by the ``지점`` column, even with a ``지점명`` column first."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = "".join("서울,108,7.5\r\n수원,119,30.0\r\n" for _ in range(1440))
    (tmp_path / MILD_FILE).write_bytes(("지점명,지점,기온(°C)\r\n" + rows).encode("cp949"))
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.5))


@pytest.mark.parametrize("header", ["지점,기온 QC플래그", "지점,temp_flag"], ids=["korean-flag", "english-flag"])
def test_weather_profile_with_only_a_quality_flag_has_no_temperature(monkeypatch, tmp_path, header):
    """A QC flag alone is not a temperature: 422 naming the expected header, not 0 °C."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_weather(tmp_path, header, "108,0")
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422 and "no column named exactly '기온(°C)'" in error.detail


# ----------------------------------------------------------- compressed profiles


@pytest.mark.parametrize("kind", ["gz", "bz2", "xz", "zip"])
@pytest.mark.parametrize("target", [MILD_FILE, DHW_FILE])
def test_compressed_season_profile_is_found_and_read(monkeypatch, tmp_path, target, kind):
    """A profile stored as ``<name>.gz`` (or ``.bz2``, ``.xz``, ``.zip``) is used like the plain file.

    Before, only the plain ``.csv`` name was looked up, so ``Seoul_251101_T0.csv.gz`` was a 404.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 7.5))
    plain = tmp_path / target
    plain.with_name(f"{target}.{kind}").write_bytes(compressed(kind, plain.read_bytes()))
    plain.unlink()
    configure_data(monkeypatch, tmp_path)
    t0, draw = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.5))
    assert draw == pytest.approx(np.zeros(24))


def test_profile_present_in_two_forms_is_422_naming_both(monkeypatch, tmp_path):
    """``Seoul_251101_T0.csv`` next to ``Seoul_251101_T0.csv.gz``: which one is meant is not guessed."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 7.5))
    plain = tmp_path / MILD_FILE
    plain.with_name(MILD_FILE + ".gz").write_bytes(compressed("gz", plain.read_bytes()))
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert MILD_FILE in error.detail and MILD_FILE + ".gz" in error.detail
    assert str(tmp_path) not in error.detail


def test_absent_profile_is_404_naming_the_plain_name(monkeypatch, tmp_path):
    """With no form of the weather profile present, the 404 names the plain file name."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 7.5))
    (tmp_path / MILD_FILE).unlink()
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 404 and MILD_FILE in error.detail


# ------------------------------------------------------------------ zip folders


def test_zip_whose_only_file_is_inside_a_folder_is_read(monkeypatch, tmp_path):
    """A folder entry does not count as a file: the one table in ``folder/`` is read (1000 W for 1 h is 1 kWh)."""
    import io
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("folder/", b"")
        archive.writestr("folder/nested/연간.csv", "time_h,E_tot [W]\n0,1000\n1,0\n2,0\n")
    path = tmp_path / "annual_results.zip"
    path.write_bytes(buffer.getvalue())
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(1.0)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["annual_results.zip"]


# ------------------------------------------------------- exact temperature header


@pytest.mark.parametrize(
    ("header", "row"),
    [
        ("지점,T0_missing", "108,1"),
        ("지점,attempt", "108,3"),
        ("지점,T0_K", "108,280.65"),
        ("지점,temp [°F]", "108,68"),
        ("지점,temp,temp_missing", "108,7.5,0"),
        ("지점,T0 [°C]", "108,7.5"),
        ("지점,기온", "108,7.5"),
        ("지점,기온(℃)", "108,7.5"),
        ("지점,기온 (°C)", "108,7.5"),
        ("지점,최고기온(°C)", "108,7.5"),
    ],
    ids=[
        "missing-flag",
        "attempt",
        "kelvin",
        "fahrenheit",
        "temp-and-flag",
        "other-celsius-name",
        "no-unit",
        "celsius-sign",
        "spaced",
        "maximum",
    ],
)
def test_weather_profile_without_the_exact_kma_temperature_header_is_422(monkeypatch, tmp_path, header, row):
    """Only the column named exactly ``기온(°C)`` is the outdoor temperature; nothing else is guessed.

    Before, a substring rule took ``T0_missing=1`` and ``attempt=3`` as degrees
    Celsius (HTTP 200), and passed 280.65 K and 68 °F on as Celsius.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_weather(tmp_path, header, row)
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert MILD_FILE in error.detail and "기온(°C)" in error.detail
    assert str(tmp_path) not in error.detail


@pytest.mark.parametrize(
    "header",
    ["지점,기온(°C)", "지점명,지점,일시,기온(°C),기온 QC플래그", "지점,기온 QC플래그,기온(°C),T0_source,최고기온(°C)"],
    ids=["minimal", "kma-download", "extra-columns-ignored"],
)
def test_exact_kma_temperature_header_is_read_and_other_columns_ignored(monkeypatch, tmp_path, header):
    """``기온(°C)`` is read whatever other columns (``지점명``, ``일시``, the QC flag, ...) stand beside it."""
    values = {"지점": "108", "지점명": "서울", "일시": "2025-11-01 00:00", "기온(°C)": "7.5"}
    row = ",".join(values.get(name, "9") for name in header.split(","))
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_weather(tmp_path, header, row)
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.5))


def test_profile_present_only_in_two_compressed_forms_is_422(monkeypatch, tmp_path):
    """``.csv.gz`` next to ``.csv.bz2`` (no plain file) is as ambiguous as a plain file next to one."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 7.5))
    plain = tmp_path / MILD_FILE
    for kind in ("gz", "bz2"):
        plain.with_name(f"{MILD_FILE}.{kind}").write_bytes(compressed(kind, plain.read_bytes()))
    plain.unlink()
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert f"{MILD_FILE}.gz" in error.detail and f"{MILD_FILE}.bz2" in error.detail


# ---------------------------------------------------------------- cycle diagram


def test_cycle_diagram_of_a_valid_row_returns_an_svg(monkeypatch, tmp_path):
    """A row of a valid annual table is drawn: the response holds an SVG document.

    Before, the route passed ``T_tank`` and ``T0`` to the pinned T-h plotting
    function, which does not accept them, so every valid row was a 500.
    """
    configure_annual(monkeypatch, tmp_path, annual_frame(3, 3600.0, 1))
    out = router_mod.generate_cycle_diagram(router_mod.CycleDiagramRequest(index=0))
    assert out["svg"].lstrip().startswith("<?xml") and "<svg" in out["svg"]


@pytest.mark.parametrize(
    "content",
    [
        "time_h\n0\n1\n",
        "time_h,E_tot [W]\n1,2000\n0,1000\n",
        "time_h,E_tot [W]\n0,True\n1,False\n",
        "time_h,E_tot [W]\n0,1e307\n1,1e307\n",
    ],
    ids=["missing-power", "decreasing-time", "boolean-power", "energy-overflows"],
)
def test_cycle_diagram_applies_the_annual_table_checks(monkeypatch, tmp_path, content):
    """A table ``/annual-data`` refuses with 422 is refused by ``/cycle-diagram`` too, with the same message.

    Two rows of 1e307 W one hour apart are finite, but their energy in joules
    is not: before, ``/annual-data`` refused that table while
    ``/cycle-diagram`` drew a row of it (200 and an SVG).
    """
    path = tmp_path / "annual_results.csv"
    path.write_text(content)
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    with pytest.raises(HTTPException) as annual:
        router_mod.get_annual_data()
    with pytest.raises(HTTPException) as cycle:
        router_mod.generate_cycle_diagram(router_mod.CycleDiagramRequest(index=0))
    assert annual.value.status_code == cycle.value.status_code == 422
    assert cycle.value.detail == annual.value.detail


# ----------------------------------------------------- required station column


def write_two_stations(root: Path, station_header: str) -> None:
    """Write the Mild profile in cp949: 1440 rows of station 119 at 27 °C first, then 1440 of station 108 at 7 °C."""
    rows = "119,27\n" * 1440 + "108,7\n" * 1440
    (root / MILD_FILE).write_bytes((f"{station_header},기온(°C)\n" + rows).encode("cp949"))


def test_station_108_rows_are_used_when_another_station_comes_first(monkeypatch, tmp_path):
    """With the exact ``지점`` column, the day of station 108 (7 °C) is used, not the first 1440 rows (27 °C)."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_two_stations(tmp_path, "지점")
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.0))


@pytest.mark.parametrize("station_header", ["지점 ", "지점명", " 지점", "station"], ids=repr)
def test_weather_profile_without_the_exact_station_column_is_422(monkeypatch, tmp_path, station_header):
    """The station column is required and matched exactly: without ``지점`` the file is refused naming it.

    Before, a header ``지점 `` (trailing space) or ``지점명`` skipped the station
    filter, so the first 1440 rows (station 119, 27 °C) were simulated with
    HTTP 200 instead of Seoul's 7 °C.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_two_stations(tmp_path, station_header)
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert MILD_FILE in error.detail and "no column named exactly '지점'" in error.detail
    assert str(tmp_path) not in error.detail


def test_weather_profile_with_fewer_than_a_day_of_station_108_rows_is_422(monkeypatch, tmp_path):
    """Station 108 must have a full day on its own: 1440 rows of another station do not make up for it."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = "119,27\n" * 1440 + "108,7\n" * 1439
    (tmp_path / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422 and "1439 rows" in error.detail


def test_temperature_header_with_a_trailing_space_is_422(monkeypatch, tmp_path):
    """``기온(°C) `` (a trailing space) is not the exact header: 422 naming ``기온(°C)``, no stripping of names."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_weather(tmp_path, "지점,기온(°C) ", "108,7")
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert "no column named exactly '기온(°C)'" in error.detail


# ------------------------------------------- byte-order mark before a quoted name


def test_byte_order_mark_before_a_quoted_header_with_a_comma_is_read(monkeypatch, tmp_path):
    """A UTF-8 BOM followed by ``"label,unit"`` is one quoted field: 1000 W then 2000 W for an hour each is 3 kWh.

    The BOM is removed when the text is decoded (``utf-8-sig``), before the
    layout check splits records; decoded as plain UTF-8 the BOM would sit
    before the opening quote, the comma inside the quotes would count as a
    separator and the table would be refused for its field count.
    """
    path = tmp_path / "annual_results.csv"
    path.write_text('"label,unit",time_h,E_tot [W]\nA,0,1000\nB,1,2000\n', encoding="utf-8-sig")
    monkeypatch.setenv("ENEX_ANNUAL_DATA_PATH", str(path))
    assert router_mod.get_annual_data()["total_energy_kWh"] == pytest.approx(3.0)


# ------------------------------------------------ station code is an exact integer


def post_simulation(body: dict) -> tuple[int, dict]:
    """Send ``POST /api/simulate/ashpb`` through the application's ASGI interface and return status and JSON."""
    import asyncio
    import json

    from enex_analysis.api.fastapi_main import app

    events: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}

    async def send(message: dict) -> None:
        events.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/simulate/ashpb",
        "raw_path": b"/api/simulate/ashpb",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
    }
    asyncio.run(app(scope, receive, send))
    status = next(event["status"] for event in events if event["type"] == "http.response.start")
    payload = b"".join(event.get("body", b"") for event in events if event["type"] == "http.response.body")
    return status, json.loads(payload)


def write_station_rows(root: Path, first_code: str) -> None:
    """Write the Mild profile in cp949: 1440 rows coded ``first_code`` at 27 °C, then 1440 rows of 108 at 7 °C."""
    rows = f"{first_code},27\n" * 1440 + "108,7\n" * 1440
    (root / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))


@pytest.mark.parametrize(
    "code",
    ["108.000000000000001", "108.00000000000001", "108.0", "", "inf", "invalid", " 108", "108 ", "NaN", "１０８"],
    ids=repr,
)
def test_station_code_that_is_not_written_as_digits_is_a_422_through_the_api(monkeypatch, tmp_path, code):
    """Only ASCII digits are a station code: any other ``지점`` cell is refused naming the column and rows.

    Before, the column was parsed as floats, so ``108.000000000000001`` was
    read as 108.0 and its 27 °C day was simulated with HTTP 200 as Seoul's
    (first power 2717.92 W instead of 4337.51 W); an empty cell or ``inf``
    was silently left out.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_station_rows(tmp_path, code)
    configure_data(monkeypatch, tmp_path)
    status, body = post_simulation({"season_profile": "Mild", "simulation_period_hours": 1, "dt_s": 180})
    assert status == 422
    assert f"{MILD_FILE} column '지점'" in body["detail"]
    assert "at row 0, 1, 2, 3, 4 and 1435 more (0-based data rows)" in body["detail"]


def test_one_invalid_station_code_among_valid_ones_is_named_by_its_row(monkeypatch, tmp_path):
    """``invalid`` in one row of an otherwise valid file is a 422 naming that row, not "0 rows of station 108".

    Before, the text turned the whole column into strings, no cell equalled
    the integer 108, and the error said station 108 had 0 rows.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = "119,27\n" * 3 + "invalid,27\n" + "119,27\n" * 1436 + "108,7\n" * 1440
    (tmp_path / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))
    error = season_error(monkeypatch, tmp_path)
    assert error.status_code == 422
    assert "column '지점' holds a value that is not a station number written as digits at row 3 (0-based" in (
        error.detail
    )


def test_valid_station_codes_select_108_through_the_api(monkeypatch, tmp_path):
    """Digit codes 119 then 108 select station 108's 7 °C day; the run succeeds through the API (HTTP 200)."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    write_station_rows(tmp_path, "119")
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.0))
    status, body = post_simulation({"season_profile": "Mild", "simulation_period_hours": 1, "dt_s": 180})
    assert status == 200 and len(body["results"]) == 20


def test_station_code_with_leading_zero_is_the_integer_108(monkeypatch, tmp_path):
    """``0108`` is ASCII digits for 108, compared by its digits after the leading zero, so its rows are station 108's."""
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = "119,27\n" * 1440 + "0108,7\n" * 1440
    (tmp_path / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.0))


@pytest.mark.parametrize(
    "other", ["1" + "0" * 4400, "0" * 5000, "108" + "0" * 4400], ids=["long-1", "long-0", "long-108000"]
)
def test_station_codes_longer_than_int_accepts_are_compared_exactly_through_the_api(monkeypatch, tmp_path, other):
    """Codes of more than 4,300 digits are compared without ``int`` (which refuses them), so no HTTP 500.

    108 written with 4,301 leading zeros is station 108; a long code of
    another station is left out, whatever its digits. Before, ``int`` raised
    ``ValueError`` on such a cell and the API answered 500.
    """
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = f"{other},27\n" * 1440 + ("0" * 4301 + "108,7\n") * 1440
    (tmp_path / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))
    configure_data(monkeypatch, tmp_path)
    t0, _ = router_mod.load_season_data("Mild", 24, 3600)
    assert t0 == pytest.approx(np.full(24, 7.0))
    status, body = post_simulation({"season_profile": "Mild", "simulation_period_hours": 1, "dt_s": 180})
    assert status == 200 and len(body["results"]) == 20


@pytest.mark.parametrize(("digits", "status"), [(131_072, 200), (131_073, 422)], ids=["at-the-limit", "one-over"])
def test_station_code_longer_than_the_csv_field_limit_makes_the_file_unreadable(monkeypatch, tmp_path, digits, status):
    """108 padded with zeros to 131,072 digits is station 108; one more digit is a 422 for the whole file.

    Python's ``csv`` module, which splits the records, accepts a field of at
    most ``csv.field_size_limit()`` (131,072) characters. A longer one is
    the named table-read 422 before the station column is read, not an
    error about the station code and not a 500.
    """
    import csv

    assert csv.field_size_limit() == 131_072
    write_profiles(tmp_path, np.zeros(1440), np.full(1440, 5.0))
    rows = "119,27\n" + "0" * (digits - 3) + "108,7\n" + "108,7\n" * 1440
    (tmp_path / MILD_FILE).write_bytes(("지점,기온(°C)\n" + rows).encode("cp949"))
    configure_data(monkeypatch, tmp_path)
    code, body = post_simulation({"season_profile": "Mild", "simulation_period_hours": 1, "dt_s": 180})
    assert code == status
    if status == 422:
        assert body["detail"] == f"{MILD_FILE} cannot be read as a CSV table (Error)."
    else:
        assert len(body["results"]) == 20
