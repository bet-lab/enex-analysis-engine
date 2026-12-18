"""FastAPI routes for the air-source heat-pump boiler (ASHPB) model.

Data files are configured explicitly:

* ``ENEX_DATA_DIR`` (or the module variable ``DATA_DIR``) holds the one-day,
  one-minute DHW and outdoor-temperature profiles used by the ``Mild``,
  ``Summer`` and ``Winter`` season profiles.
* ``ENEX_ANNUAL_DATA_PATH`` (or ``ANNUAL_DATA_PATH``) is the annual result table
  served by ``/annual-data`` and ``/cycle-diagram``.

Nothing is assumed when a file is absent: the routes answer with an explicit
HTTP error instead of simulating with placeholder weather and zero draw.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

matplotlib.use("Agg")
import dartwork_mpl as dm
import matplotlib.pyplot as plt

from enex_analysis.tmhp.air_source_heat_pump_boiler import AirSourceHeatPumpBoiler
from enex_analysis.tmhp.visualization import plot_ph_diagram, plot_th_diagram

router = APIRouter()

DATA_DIR_ENV = "ENEX_DATA_DIR"
ANNUAL_PATH_ENV = "ENEX_ANNUAL_DATA_PATH"
DATA_DIR: Path | None = None
ANNUAL_DATA_PATH: Path | None = None

DHW_FILE = "Annex_42_DHW_1min_200L.csv"
SEASON_FILES = {"Mild": "Seoul_251101_T0.csv", "Summer": "Seoul_250801_T0.csv", "Winter": "Seoul_250101_T0.csv"}
PROFILE_DT_S = 60
PROFILE_ROWS = 1440
ANNUAL_THIN_STEP = 15

_ANNUAL_CACHE: dict[tuple[str, int, int], pd.DataFrame] = {}


class ProfileDataError(Exception):
    """A required input file is unconfigured, absent or unusable.

    Attributes
    ----------
    status_code:
        HTTP status the routes report: 503 not configured, 404 file missing,
        422 file content unusable.
    detail:
        Human-readable explanation that names the file or variable.
    """

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ASHPBSimulationRequest(BaseModel):
    """Request body of ``/simulate/ashpb``.

    The run length ``simulation_period_hours`` must be a whole number of
    ``dt_s`` steps; otherwise validation fails (HTTP 422 through FastAPI).
    """

    season_profile: Literal["Constant", "Mild", "Summer", "Winter"] = "Constant"
    simulation_period_hours: int = Field(default=24, gt=0)
    dt_s: int = Field(default=180, gt=0)
    T_tank_init_C: float = 45.0
    T0_C: float = 5.0
    dhw_usage_LPM: float = 0.0
    hp_capacity: float = 15000.0

    @model_validator(mode="after")
    def _whole_number_of_steps(self) -> ASHPBSimulationRequest:
        """Require ``simulation_period_hours * 3600`` to be a multiple of ``dt_s``."""
        if (self.simulation_period_hours * 3600) % self.dt_s != 0:
            raise ValueError(
                f"simulation_period_hours * 3600 = {self.simulation_period_hours * 3600} s must be a multiple of "
                f"dt_s = {self.dt_s} s"
            )
        return self


@router.get("/weather-files")
def get_weather_files():
    """Return the accepted ``season_profile`` names."""
    return ["Constant", "Mild", "Summer", "Winter"]


def _data_dir() -> Path:
    """Return the configured profile directory.

    Raises ``ProfileDataError`` (503) when neither ``DATA_DIR`` nor
    ``ENEX_DATA_DIR`` is set.
    """
    if DATA_DIR is not None:
        return Path(DATA_DIR)
    configured = os.environ.get(DATA_DIR_ENV, "").strip()
    if not configured:
        raise ProfileDataError(503, f"Profile data directory is not configured: set {DATA_DIR_ENV}.")
    return Path(configured)


def _require_file(path: Path) -> Path:
    """Return ``path`` or raise ``ProfileDataError`` (404) naming it."""
    if not path.is_file():
        raise ProfileDataError(404, f"Profile file not found: {path.name} (looked in {path.parent}).")
    return path


def _one_day(values: np.ndarray, what: str) -> np.ndarray:
    """Return the first ``PROFILE_ROWS`` one-minute values, or raise ``ProfileDataError`` (422).

    Fewer rows than one day, or any non-finite value, is an error; the series is
    never padded or filled.
    """
    values = np.asarray(values, dtype=float)
    if len(values) < PROFILE_ROWS:
        raise ProfileDataError(422, f"{what} has {len(values)} rows; {PROFILE_ROWS} one-minute rows are required.")
    day = values[:PROFILE_ROWS]
    if not np.isfinite(day).all():
        raise ProfileDataError(422, f"{what} contains missing or non-finite values.")
    return day


def rebin_mean(values_per_period: np.ndarray, period_s: float, dt_s: float, n_steps: int) -> np.ndarray:
    """Average a piecewise-constant series over each step by time overlap.

    Parameters
    ----------
    values_per_period:
        Value held during each consecutive source period of ``period_s``
        seconds. It is repeated cyclically if the run is longer.
    period_s:
        Source period width [s].
    dt_s:
        Step width of the result [s].
    n_steps:
        Number of result steps, covering ``[0, n_steps * dt_s]``.

    Returns
    -------
    numpy.ndarray
        ``n_steps`` values; step ``j`` is the time-weighted mean over
        ``[j*dt_s, (j+1)*dt_s)``. The time integral is conserved exactly, so a
        short pulse is neither dropped nor stretched whatever ``dt_s`` is.
    """
    n_src = len(values_per_period)
    needed = int(np.ceil(n_steps * dt_s / period_s))
    tiled = np.resize(values_per_period, max(needed, n_src))
    cumulative = np.concatenate([[0.0], np.cumsum(tiled) * period_s])
    src_edges = np.arange(len(tiled) + 1) * period_s
    dst_edges = np.arange(n_steps + 1) * dt_s
    return np.diff(np.interp(dst_edges, src_edges, cumulative)) / dt_s


def load_season_data(season: str, tN: int, dt_s: int):
    """Load one season's outdoor temperature and DHW draw on the simulation grid.

    Parameters
    ----------
    season:
        ``"Mild"``, ``"Summer"`` or ``"Winter"``.
    tN, dt_s:
        Number of steps and step width [s].

    Returns
    -------
    (T0 [°C], draw [m³/s])
        Two arrays of length ``tN``, each the time-weighted mean over its
        step, repeating the one-day profile.

    Raises
    ------
    ProfileDataError
        If the data directory is unconfigured (503), a file is absent (404), or
        a file is shorter than one day, lacks a temperature column, or has
        non-finite values (422).
    """
    data_dir = _data_dir()

    df_dhw = pd.read_csv(_require_file(data_dir / DHW_FILE))
    dhw_column = df_dhw["Jan"] if "Jan" in df_dhw.columns else df_dhw.iloc[:, 0]
    dhw_lph = _one_day(dhw_column.to_numpy(), DHW_FILE)  # L/h
    dhw_m3s_1day = dhw_lph / 3600.0 / 1000.0

    weather_name = SEASON_FILES[season]
    t0_df = pd.read_csv(_require_file(data_dir / weather_name), encoding="cp949")
    loc_cols = [c for c in t0_df.columns if "지점" in c]
    if loc_cols:
        t0_df = t0_df[t0_df[loc_cols[0]] == 108]
    temp_cols = [c for c in t0_df.columns if "기온" in c or "temp" in c.lower() or "t0" in c.lower()]
    if not temp_cols:
        raise ProfileDataError(422, f"{weather_name} has no temperature column.")
    t0_1day = _one_day(t0_df[temp_cols[0]].to_numpy(), weather_name)

    return (
        rebin_mean(t0_1day, PROFILE_DT_S, dt_s, tN),
        rebin_mean(dhw_m3s_1day, PROFILE_DT_S, dt_s, tN),
    )


def _cumulative_kwh(power_w: np.ndarray, width_s: np.ndarray) -> np.ndarray:
    """Return the running energy [kWh] at the end of each interval.

    ``power_w[i]`` is held over an interval of ``width_s[i]`` seconds; a NaN
    power contributes nothing.
    """
    return np.cumsum(np.nan_to_num(power_w) * width_s) / 3.6e6


@router.post("/simulate/ashpb")
def simulate_ashpb(req: ASHPBSimulationRequest):
    """Run the dynamic ASHPB model and return per-step results.

    Each row describes the interval ``[time_h, time_end_h)``.
    ``cumulative_energy [kWh]`` is the energy used up to and including that
    interval, i.e. it belongs to ``time_end_h``.

    Raises
    ------
    HTTPException
        With the status of a ``ProfileDataError`` when a season profile cannot
        be loaded; no placeholder data is substituted.
    """
    ashpb = AirSourceHeatPumpBoiler(hp_capacity=req.hp_capacity)

    simulation_period_sec = req.simulation_period_hours * 3600
    tN = simulation_period_sec // req.dt_s

    if req.season_profile == "Constant":
        T0_schedule = np.full(tN, req.T0_C)
        dhw_m3s = (req.dhw_usage_LPM / 60.0) / 1000.0
        dhw_usage_schedule = np.full(tN, dhw_m3s)
    else:
        try:
            T0_schedule, dhw_usage_schedule = load_season_data(req.season_profile, tN, req.dt_s)
        except ProfileDataError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    I_DN_schedule = np.zeros(tN)
    I_dH_schedule = np.zeros(tN)

    df = ashpb.analyze_dynamic(
        simulation_period_sec=simulation_period_sec,
        dt_s=req.dt_s,
        T_tank_w_init_C=req.T_tank_init_C,
        dhw_usage_schedule=dhw_usage_schedule,
        T0_schedule=T0_schedule,
        I_DN_schedule=I_DN_schedule,
        I_dH_schedule=I_dH_schedule,
        result_save_csv_path=None,
    )

    columns_to_keep = ["T_tank_w [°C]", "E_cmp [W]", "E_ou_fan [W]", "cop_sys [-]", "E_tot [W]"]
    cols = [c for c in columns_to_keep if c in df.columns]

    df_out = df[cols].copy()
    df_out["time_h"] = np.arange(len(df_out)) * req.dt_s / 3600.0
    df_out["time_end_h"] = (np.arange(len(df_out)) + 1) * req.dt_s / 3600.0

    if "E_tot [W]" in df_out.columns:
        widths = np.full(len(df_out), float(req.dt_s))
        df_out["cumulative_energy [kWh]"] = _cumulative_kwh(df_out["E_tot [W]"].to_numpy(dtype=float), widths)

    df_out = df_out.replace({np.nan: None})
    return {"results": df_out.to_dict(orient="records")}


def _annual_path() -> Path:
    """Return the configured annual-results path.

    Raises ``ProfileDataError`` (503) when neither ``ANNUAL_DATA_PATH`` nor
    ``ENEX_ANNUAL_DATA_PATH`` is set.
    """
    if ANNUAL_DATA_PATH is not None:
        return Path(ANNUAL_DATA_PATH)
    configured = os.environ.get(ANNUAL_PATH_ENV, "").strip()
    if not configured:
        raise ProfileDataError(503, f"Annual data file is not configured: set {ANNUAL_PATH_ENV}.")
    return Path(configured)


def _load_annual_df() -> pd.DataFrame:
    """Read the annual table, cached per file identity (path, mtime, size).

    Raises ``ProfileDataError`` when the file is unconfigured (503) or absent
    (404).
    """
    path = _require_file(_annual_path())
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _ANNUAL_CACHE:
        _ANNUAL_CACHE.clear()
        _ANNUAL_CACHE[key] = pd.read_csv(path)
    return _ANNUAL_CACHE[key]


def _row_widths_s(df: pd.DataFrame) -> np.ndarray:
    """Return each row's interval width [s] from the ``time_h`` column.

    Row ``i`` spans ``time_h[i]`` to ``time_h[i+1]``; the last row repeats the
    previous width.

    Raises
    ------
    ProfileDataError
        (422) if ``time_h`` is missing, the table has fewer than two rows, or
        the times are not strictly increasing.
    """
    if "time_h" not in df.columns:
        raise ProfileDataError(422, "Annual table has no time_h column; row widths cannot be determined.")
    time_h = df["time_h"].to_numpy(dtype=float)
    if len(time_h) < 2:
        raise ProfileDataError(422, "Annual table needs at least two rows.")
    steps = np.diff(time_h) * 3600.0
    if not (np.isfinite(steps).all() and (steps > 0).all()):
        raise ProfileDataError(422, "Annual table time_h must be finite and strictly increasing.")
    return np.append(steps, steps[-1])


def summarize_annual(df: pd.DataFrame, step: int = ANNUAL_THIN_STEP) -> dict:
    """Thin an annual table for plotting without changing its energy.

    Energy is integrated on the original row grid first; thinning only selects
    rows afterwards. Each kept row carries the cumulative energy at the end of
    its own interval (``time_end_h``), taken from the full-resolution sum.

    Parameters
    ----------
    df:
        Annual results with ``time_h`` and, for energy, ``E_tot [W]``.
    step:
        Keep every ``step``-th row, starting with row 0.

    Returns
    -------
    dict
        ``results``: list of records with ``original_idx``, ``time_end_h``,
        ``cumulative_energy [kWh]`` and ``E_tot_block_mean [W]`` (mean power of
        the ``step`` rows starting at that row, which keeps short pulses
        visible); ``total_energy_kWh``: exact total over all rows.

    Raises
    ------
    ProfileDataError
        See ``_row_widths_s``.
    """
    widths = _row_widths_s(df)
    cols_to_keep = ["time_h", "T_tank_w [°C]", "E_tot [W]", "E_cmp [W]", "cop_sys [-]", "hp_is_on"]
    kept = [c for c in cols_to_keep if c in df.columns]
    out = df[kept].iloc[::step].copy()
    out["original_idx"] = out.index
    out["time_end_h"] = df["time_h"].to_numpy(dtype=float)[out.index.to_numpy()] + widths[out.index.to_numpy()] / 3600.0

    total = 0.0
    if "E_tot [W]" in df.columns:
        power = df["E_tot [W]"].to_numpy(dtype=float)
        cumulative = _cumulative_kwh(power, widths)
        out["cumulative_energy [kWh]"] = cumulative[out.index.to_numpy()]
        out["E_tot_block_mean [W]"] = (
            pd.Series(np.nan_to_num(power)).groupby(np.arange(len(power)) // step).mean().to_numpy()[: len(out)]
        )
        total = float(cumulative[-1])

    out = out.replace({np.nan: None})
    return {"results": out.to_dict(orient="records"), "total_energy_kWh": total}


@router.get("/annual-data", operation_id="get_annual_data")
def get_annual_data():
    """Return the thinned annual table with exact, phase-independent energy.

    See ``summarize_annual``. Raises ``HTTPException`` with the status of a
    ``ProfileDataError`` when the file is unconfigured, absent or unusable.
    """
    try:
        return summarize_annual(_load_annual_df())
    except ProfileDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


class CycleDiagramRequest(BaseModel):
    """Request body of ``/cycle-diagram``: row index in the annual table."""

    index: int


@router.post("/cycle-diagram", operation_id="generate_cycle_diagram")
def generate_cycle_diagram(req: CycleDiagramRequest):
    """Render the P–h and T–h diagrams of one annual-table row as SVG.

    Raises ``HTTPException``: 503/404 for an unconfigured or absent annual
    file, 400 for an index outside the table, 500 if plotting fails.
    """
    try:
        annual = _load_annual_df()
    except ProfileDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    if req.index < 0 or req.index >= len(annual):
        raise HTTPException(status_code=400, detail=f"Index out of bounds (table has {len(annual)} rows)")

    row = annual.iloc[req.index]
    result_dict = row.to_dict()

    refrigerant = "R134a"  # Model default
    T_tank = row.get("T_tank_w [°C]", 50.0)
    T0 = row.get("T_ou_a_in [°C]", 5.0)

    dm.style.use("scientific")
    plt.rcParams["lines.linewidth"] = 0.5

    FIG_W = dm.cm2in(16.0)
    FIG_H = dm.cm2in(6.0)
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(wspace=0.3)

    try:
        plot_ph_diagram(axes[0], result_dict, refrigerant)
        plot_th_diagram(axes[1], result_dict, refrigerant, T_tank=T_tank, T0=T0)
        dm.simple_layout(fig)

        buf = io.BytesIO()
        fig.savefig(buf, format="svg", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        svg_str = buf.read().decode("utf-8")

        return {"svg": svg_str}
    except Exception as e:
        plt.close(fig)
        raise HTTPException(status_code=500, detail=f"Failed to generate diagram: {e}") from e
