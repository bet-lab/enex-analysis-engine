"""FastAPI routes for the air-source heat-pump boiler (ASHPB) model.

Data files are configured explicitly:

* ``ENEX_DATA_DIR`` (or the module variable ``DATA_DIR``) holds the one-day,
  one-minute DHW and outdoor-temperature profiles used by the ``Mild``,
  ``Summer`` and ``Winter`` season profiles. Each is looked up under its
  ``.csv`` name or that name plus ``.gz``, ``.bz2``, ``.xz`` or ``.zip``;
  exactly one of those forms must exist.
* ``ENEX_ANNUAL_DATA_PATH`` (or ``ANNUAL_DATA_PATH``) is the annual result table
  served by ``/annual-data`` and ``/cycle-diagram``. Both require a finite,
  strictly increasing ``time_h`` [h] column and a finite, numeric (not
  boolean) ``E_tot [W]`` column.
* The outdoor temperature of a weather profile is the column named exactly
  ``기온(°C)``; the station is the column named exactly ``지점``, whose
  cells must be station numbers written as ASCII digits (read as text and
  compared with 108 by their digits after any leading zeros, so a code of
  any length the CSV reader accepts is compared exactly; any other cell is
  422 naming the rows).

Every table (profiles and annual) must be unambiguous: each record has exactly
as many fields as the header (empty trailing fields count), no column name
repeats, no column is taken as an index, and no C0 control character other
than tab, CR and LF appears; lines holding only spaces and tabs outside quotes
are skipped. Records are split with Python's ``csv`` module, which accepts a
field of at most ``csv.field_size_limit()`` characters (131,072 by default);
a longer field makes the file unreadable as a CSV table (422). Files may be plain or compressed
as ``.gz``, ``.bz2``, ``.xz`` or a single-file ``.zip``; tar and zstd are
refused.

Nothing is assumed when a file is absent or unusable: the routes answer with an
explicit HTTP error (503 not configured, 404 absent, 422 unreadable, unopenable
or invalid content, naming only the file's base name) instead of simulating
with placeholder weather and zero draw.
"""

from __future__ import annotations

import bz2
import csv
import gzip
import io
import lzma
import os
import re
import warnings
import zipfile
import zlib
from pathlib import Path
from stat import S_ISREG
from typing import Literal, NamedTuple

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
POWER_COLUMN = "E_tot [W]"
# Weather profile columns, matched by exact name; both are required. The station code
# column is STATION_COLUMN (KMA downloads also carry "지점명", the station name), read as
# text: every cell must be ASCII digits, and only the rows whose digits, without leading zeros, spell STATION_ID are
# used; the outdoor temperature is TEMPERATURE_COLUMN, the KMA
# download header of the hourly air temperature in °C. Every other column (지점명, 일시,
# 기온 QC플래그, ...) is ignored.
STATION_COLUMN = "지점"
STATION_ID = 108
TEMPERATURE_COLUMN = "기온(°C)"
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


def _not_found(path: Path) -> ProfileDataError:
    """Return the 404 error for ``path``, naming only its base name."""
    return ProfileDataError(404, f"Profile file not found: {path.name}.")


def _is_file(path: Path) -> bool:
    """Return whether ``path`` is a file, or raise ``ProfileDataError`` (422) if it cannot be examined.

    The message names only the base name; the server's directory is not disclosed.
    """
    # Python 3.14's Path.is_file() returns False even for permission errors.
    try:
        return S_ISREG(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        return False
    except OSError as exc:
        failure = type(exc).__name__
    raise ProfileDataError(422, f"{path.name} cannot be accessed ({failure}).")


def _require_file(path: Path) -> Path:
    """Return ``path``, or raise ``ProfileDataError``: 404 if it is not a file, 422 if it cannot be examined.

    Messages name only the base name; the server's directory is not disclosed.
    """
    if not _is_file(path):
        raise _not_found(path)
    return path


# Stored forms a season profile is looked up in: the plain file, or the same
# name with one of the compression suffixes the table reader supports.
PROFILE_SUFFIXES = ("", ".gz", ".bz2", ".xz", ".zip")


def _profile_file(data_dir: Path, name: str) -> Path:
    """Return the one stored form of the profile ``name`` in ``data_dir``.

    ``name`` and ``name`` plus each suffix of :data:`PROFILE_SUFFIXES` are
    looked up. Raises ``ProfileDataError``: 404 naming ``name`` when none
    exists, 422 naming every form found when more than one exists (which
    one is meant is not guessed), 422 when a form cannot be examined.
    """
    present = [data_dir / (name + suffix) for suffix in PROFILE_SUFFIXES if _is_file(data_dir / (name + suffix))]
    if not present:
        raise _not_found(data_dir / name)
    if len(present) > 1:
        raise ProfileDataError(
            422,
            f"{name} is present in more than one form ({', '.join(path.name for path in present)}); keep exactly one.",
        )
    return present[0]


# Compressions decided by the file name, as pandas would infer them, and read
# with the standard library. Other compressions pandas would try (tar, zstd)
# need archives or optional decoders and are refused with a 422.
_DECOMPRESS = {".gz": gzip.decompress, ".bz2": bz2.decompress, ".xz": lzma.decompress}
_UNSUPPORTED_SUFFIXES = (".tar", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".zst")
# Zip member methods the standard library decodes on every supported Python.
_ZIP_METHODS = frozenset({zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED, zipfile.ZIP_BZIP2, zipfile.ZIP_LZMA})

# C0 control characters other than tab, LF and CR. pandas 2.2 stops reading a
# number at a NUL (``1\x00000`` became 1), and none of them belongs in a CSV
# table, so a table holding one is refused before it is parsed.
_CONTROL_CHARACTER = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# Everything reading, decompressing, decoding or parsing can raise for content
# or access it cannot use: unopenable files (``PermissionError``), corrupt or
# truncated compressed files (``gzip.BadGzipFile`` is an ``OSError``),
# undecodable text, NUL bytes (``csv.Error``) and pandas parse errors.
_READ_FAILURES: tuple[type[BaseException], ...] = (
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
    pd.errors.ParserWarning,
    UnicodeDecodeError,
    ValueError,
    OSError,
    EOFError,
    zlib.error,
    lzma.LZMAError,
    zipfile.BadZipFile,
    csv.Error,
)


class _UnsupportedCompression(Exception):
    """The file asks for a compression (or zip encryption) this router does not read."""


def _unzip_single(data: bytes) -> bytes:
    """Return the only file of a zip archive.

    Raises ``ValueError`` unless there is exactly one file, and
    ``_UnsupportedCompression`` when that file is encrypted or stored with a
    method outside :data:`_ZIP_METHODS` (``zipfile`` would raise
    ``RuntimeError`` or ``NotImplementedError``, which are not read failures).
    """
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        if len(members) != 1:
            raise ValueError("a zip archive must hold exactly one file")
        member = members[0]
        if member.flag_bits & 0x1 or member.compress_type not in _ZIP_METHODS:
            raise _UnsupportedCompression
        return archive.read(member)


def _decoded_text(path: Path, encoding: str) -> str:
    """Return the text of ``path``, decompressed by its suffix and decoded strictly."""
    name = path.name.lower()
    if name.endswith(_UNSUPPORTED_SUFFIXES):
        raise _UnsupportedCompression
    data = path.read_bytes()
    if name.endswith(".zip"):
        data = _unzip_single(data)
    else:
        decompress = _DECOMPRESS.get(Path(name).suffix)
        if decompress is not None:
            data = decompress(data)
    return data.decode(encoding)


def _reject_control_characters(text: str, name: str) -> None:
    """Raise ``ProfileDataError`` (422) if ``text`` holds a C0 control character other than tab, CR or LF.

    The message names the file only; the position and the character are not shown.
    """
    if _CONTROL_CHARACTER.search(text):
        raise ProfileDataError(
            422,
            f"{name} contains a control character (U+0000 to U+001F other than tab, CR and LF); "
            "the table cannot be read safely.",
        )


def _drop_outer_blank_lines(text: str, name: str) -> str:
    """Return ``text`` without the blank lines before its header and after its last row.

    A blank line holds only spaces and tabs outside quoted fields. One between
    the header and the last row raises ``ProfileDataError`` (422) naming its
    line: the rows have no time stamp of their own in a one-minute profile, so
    a row left blank and then skipped would move every later value one row
    earlier.

    Lines are split as the ``csv`` module splits records (CR, LF or CRLF), and
    a line is blank only when it is a whole record by itself, so a quoted cell
    (``"  "``) and the lines of a quoted multi-line field are kept.
    """
    lines = io.StringIO(text, newline="").readlines()
    reader = csv.reader(iter(lines))
    keep = [True] * len(lines)
    header_read = False
    gap: int | None = None  # number of the first blank line below the header
    start = 0
    for _record in reader:
        end = reader.line_num
        if end - start == 1 and lines[start].strip(" \t\r\n") == "":
            keep[start] = False
            if header_read and gap is None:
                gap = end
        elif gap is not None:
            raise ProfileDataError(
                422,
                f"{name} line {gap} is blank but rows follow it; write the missing row or delete the line.",
            )
        else:
            header_read = True
        start = end
    return "".join(line for line, kept in zip(lines, keep, strict=True) if kept)


def _check_layout(text: str, name: str) -> None:
    """Raise ``ProfileDataError`` (422) unless every record has the header's width and no name repeats.

    Records are split with the ``csv`` module (pandas' quoting rules), so empty
    trailing fields count: ``0,1000,`` under a two-field header is three fields.
    Blank lines are removed or refused before this check
    (:func:`_drop_outer_blank_lines`). An empty text passes, so pandas reports
    it as ``EmptyDataError``.
    """
    reader = csv.reader(io.StringIO(text, newline=""))
    header: list[str] | None = None
    for record in reader:
        if not record:
            continue
        if header is None:
            header = record
            repeated = sorted({field for field in header if header.count(field) > 1})
            if repeated:
                raise ProfileDataError(422, f"{name} repeats the column name(s) {repeated}; the table is ambiguous.")
            continue
        if len(record) != len(header):
            raise ProfileDataError(
                422,
                f"{name} line {reader.line_num} has {len(record)} fields but the header has {len(header)}; "
                "the table is ambiguous.",
            )


def _read_table(path: Path, encoding: str = "utf-8-sig", text_columns: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read ``path`` as an unambiguous CSV table, or raise ``ProfileDataError`` naming its base name.

    The file is read once: decompressed by its suffix (none, ``.gz``,
    ``.bz2``, ``.xz``, or a ``.zip`` holding one file) and decoded with
    ``encoding`` (the default also drops a UTF-8 byte-order mark). A C0 control
    character other than tab, CR and LF is refused (see
    :func:`_reject_control_characters`); a blank line between rows is refused,
    one before the header or after the last row is dropped
    (:func:`_drop_outer_blank_lines`). Every record must
    have as many fields as the header, and no column name may repeat (see
    :func:`_check_layout`); the same text is then parsed by pandas with
    ``index_col=False``, so no field is ever moved into the index. The
    columns named in ``text_columns`` are kept as the text written (no number
    parsing, no space stripped; an empty cell is NaN), so a caller can check
    them without the loss of a float conversion.

    A file that disappeared since it was checked is 404. A tar or zstd file,
    an empty file, a malformed or ambiguous table, undecodable text, a file
    that cannot be opened, a corrupt compressed file or any other read failure
    is 422, reported by file name and a fixed reason or exception class only;
    the server's directory is not disclosed. A field longer than the ``csv``
    module's limit (``csv.field_size_limit()``, 131,072 characters by
    default; this module does not raise it) makes the file unreadable as a
    CSV table: 422 ``<name> cannot be read as a CSV table (Error).``, before
    any column is read.
    """
    failure: str | None = None
    try:
        text = _decoded_text(path, encoding)
        _reject_control_characters(text, path.name)
        text = _drop_outer_blank_lines(text, path.name)
        _check_layout(text, path.name)
        with warnings.catch_warnings():
            warnings.simplefilter("error", pd.errors.ParserWarning)
            return pd.read_csv(io.StringIO(text), index_col=False, dtype=dict.fromkeys(text_columns, str))
    except FileNotFoundError:
        failure = None
    except _UnsupportedCompression:
        failure = "compression"
    except _READ_FAILURES as exc:
        failure = type(exc).__name__
    if failure is None:
        raise _not_found(path)
    if failure == "compression":
        raise ProfileDataError(
            422,
            f"{path.name} uses a compression or encryption that is not supported; use plain text, .gz, .bz2, "
            ".xz or an unencrypted single-file .zip (stored, deflate, bzip2 or lzma).",
        )
    raise ProfileDataError(422, f"{path.name} cannot be read as a CSV table ({failure}).")


_STATION_CODE = re.compile(r"[0-9]+")


def _station_codes(cells: pd.Series, name: str) -> np.ndarray:
    """Return the station codes of ``cells`` (the ``지점`` text as written) as digit strings without leading zeros.

    A code is a string of ASCII digits and nothing else. It is not converted to
    a number: leading zeros are removed (``0108`` is ``108``, ``000`` is ``0``)
    and the digits are compared as text, so no digit is lost and a code of any
    length the table reader accepts is compared exactly (``int`` refuses more
    than 4,300 digits). The table reader accepts a field of at most
    ``csv.field_size_limit()`` characters (131,072 by default); a longer one
    makes the whole file a 422 from :func:`_read_table` before this check. Any
    other cell (``108.0``,
    ``108.000000000000001``, empty, ``inf``, ``invalid``, a code with spaces)
    raises ``ProfileDataError`` (422) naming the column and the 0-based data
    rows (at most five, then a count of the rest); no row is dropped or read
    as another station.
    """
    text = [cell if isinstance(cell, str) else None for cell in cells]
    bad = [row for row, cell in enumerate(text) if cell is None or not _STATION_CODE.fullmatch(cell)]
    if bad:
        shown = ", ".join(str(row) for row in bad[:5]) + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
        raise ProfileDataError(
            422,
            f"{name} column '{STATION_COLUMN}' holds a value that is not a station number written as digits at row "
            f"{shown} (0-based data rows); the rows of station {STATION_ID} cannot be selected exactly.",
        )
    return np.array([cell.lstrip("0") or "0" for cell in text if cell is not None], dtype=object)


def _numeric(values, what: str) -> np.ndarray:
    """Return ``values`` as finite floats, or raise ``ProfileDataError`` (422).

    Text that is not a number, an empty cell (NaN), ±inf and booleans
    (``True``/``False``, which pandas would count as 1 and 0) are all errors;
    no value is coerced to zero or dropped.
    """
    series = pd.Series(values)
    mixed_bool = series.dtype == object and series.map(lambda v: isinstance(v, (bool, np.bool_))).any()
    if pd.api.types.is_bool_dtype(series) or mixed_bool:
        raise ProfileDataError(422, f"{what} contains boolean values, not numbers.")
    numbers = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numbers).all():
        raise ProfileDataError(422, f"{what} contains missing, non-numeric or non-finite values.")
    return numbers


def _one_day(values, what: str) -> np.ndarray:
    """Return the first ``PROFILE_ROWS`` one-minute values, or raise ``ProfileDataError`` (422).

    Fewer rows than one day, or any non-numeric or non-finite value, is an
    error; the series is never padded or filled.
    """
    values = pd.Series(values)
    if len(values) < PROFILE_ROWS:
        raise ProfileDataError(422, f"{what} has {len(values)} rows; {PROFILE_ROWS} one-minute rows are required.")
    return _numeric(values.iloc[:PROFILE_ROWS], what)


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
        step, repeating the one-day profile. The temperature is the column
        named exactly :data:`TEMPERATURE_COLUMN` (``기온(°C)``).

    Raises
    ------
    ProfileDataError
        If the data directory is unconfigured (503), a file is absent in every
        stored form of :data:`PROFILE_SUFFIXES` (404), present in more than
        one form (422), or a file cannot be read as an unambiguous CSV table (a record whose
        field count differs from the header's, a repeated column name, an
        unsupported compression), has no column named exactly ``기온(°C)``
        (no other name, unit or spelling is taken for it) or no column named
        exactly ``지점`` (``지점명`` or ``지점 `` with a space is not it), has
        fewer than one day of rows for station 108, or has non-numeric or
        non-finite values (422), or has a ``지점`` cell that is not a station
        number written as ASCII digits (``108.0``, ``108.000000000000001``,
        empty, ``inf``, text or a padded `` 108``; 422 naming the column and up
        to five 0-based rows). Only the rows whose ``지점`` is 108 are used
        (its digits after any leading zeros, read from the text without a
        number conversion); the rows of other stations are always left out.
    """
    data_dir = _data_dir()

    dhw_path = _profile_file(data_dir, DHW_FILE)
    df_dhw = _read_table(dhw_path)
    dhw_column = df_dhw["Jan"] if "Jan" in df_dhw.columns else df_dhw.iloc[:, 0]
    dhw_lph = _one_day(dhw_column, dhw_path.name)  # L/h
    dhw_m3s_1day = dhw_lph / 3600.0 / 1000.0

    weather_path = _profile_file(data_dir, SEASON_FILES[season])
    weather_name = weather_path.name
    t0_df = _read_table(weather_path, encoding="cp949", text_columns=(STATION_COLUMN,))
    if TEMPERATURE_COLUMN not in t0_df.columns:
        raise ProfileDataError(
            422,
            f"{weather_name} has no column named exactly '{TEMPERATURE_COLUMN}' (the KMA download header of the "
            "hourly air temperature in °C); no other column is taken as the outdoor temperature.",
        )
    if STATION_COLUMN not in t0_df.columns:
        raise ProfileDataError(
            422,
            f"{weather_name} has no column named exactly '{STATION_COLUMN}' (the KMA download header of the station "
            f"code); the rows of station {STATION_ID} cannot be selected, and no other column is taken for it.",
        )
    t0_df = t0_df[_station_codes(t0_df[STATION_COLUMN], weather_name) == str(STATION_ID)]
    t0_1day = _one_day(t0_df[TEMPERATURE_COLUMN], weather_name)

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

    Raises ``ProfileDataError`` when the file is unconfigured (503), absent or
    removed while being read (404), or cannot be examined, opened or read as an
    unambiguous CSV table (422).
    """
    path = _require_file(_annual_path())
    failure: str | None = None
    try:
        stat = path.stat()
    except FileNotFoundError:
        failure = "FileNotFoundError"
    except OSError as exc:
        failure = type(exc).__name__
    if failure == "FileNotFoundError":
        raise _not_found(path)
    if failure is not None:
        raise ProfileDataError(422, f"{path.name} cannot be accessed ({failure}).")
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _ANNUAL_CACHE:
        table = _read_table(path)
        _ANNUAL_CACHE.clear()
        _ANNUAL_CACHE[key] = table
    return _ANNUAL_CACHE[key]


def _annual_series(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(time_h, power_w, widths_s)`` of the annual table as validated arrays.

    Row ``i`` spans ``time_h[i]`` to ``time_h[i+1]``; the last row repeats the
    previous width. ``power_w`` is the ``E_tot [W]`` column.

    Raises
    ------
    ProfileDataError
        (422) if ``time_h`` or ``E_tot [W]`` is missing, either holds a
        non-numeric, boolean, missing or non-finite value, the table has fewer
        than two rows, the times are not strictly increasing, or a row width
        in seconds overflows to infinity.
    """
    for column in ("time_h", POWER_COLUMN):
        if column not in df.columns:
            raise ProfileDataError(422, f"Annual table has no {column} column; energy cannot be determined.")
    if len(df) < 2:
        raise ProfileDataError(422, "Annual table needs at least two rows.")
    time_h = _numeric(df["time_h"], "Annual table column time_h")
    power_w = _numeric(df[POWER_COLUMN], f"Annual table column {POWER_COLUMN}")
    with np.errstate(over="ignore"):
        steps = np.diff(time_h) * 3600.0
    if not (steps > 0).all():
        raise ProfileDataError(422, "Annual table time_h must be strictly increasing.")
    if not np.isfinite(steps).all():
        raise ProfileDataError(422, "Annual table time_h steps are too large: a row width overflows.")
    return time_h, power_w, np.append(steps, steps[-1])


class _AnnualEnergy(NamedTuple):
    """The validated arrays of an annual table and its derived energy, as :func:`_annual_energy` returns them."""

    positions: np.ndarray
    end_h: np.ndarray
    cumulative: np.ndarray
    block_mean: np.ndarray


def _annual_energy(df: pd.DataFrame, step: int = ANNUAL_THIN_STEP) -> _AnnualEnergy:
    """Validate an annual table and derive its energy: the one check shared by ``/annual-data`` and ``/cycle-diagram``.

    Runs :func:`_annual_series`, then integrates on the original row grid:
    ``end_h`` (end time of each kept row), ``cumulative`` (running energy in
    kWh at the end of every row) and ``block_mean`` (energy over duration of
    the ``step`` rows starting at each kept row); ``positions`` are the kept
    row positions ``0, step, 2*step, ...``. Pure.

    Raises
    ------
    ProfileDataError
        See ``_annual_series``; also (422) when a derived value (end time,
        cumulative energy, block mean) overflows to infinity, for example two
        rows of 1e307 W one hour apart, whose energy in joules exceeds the
        float range.
    """
    time_h, power, widths = _annual_series(df)
    positions = np.arange(0, len(df), step)
    with np.errstate(over="ignore", invalid="ignore"):
        end_h = time_h[positions] + widths[positions] / 3600.0
        cumulative = _cumulative_kwh(power, widths)
        block_mean = np.add.reduceat(power * widths, positions) / np.add.reduceat(widths, positions)
    if not (np.isfinite(end_h).all() and np.isfinite(cumulative).all() and np.isfinite(block_mean).all()):
        raise ProfileDataError(422, "Annual table values are too large: the derived energy is not finite.")
    return _AnnualEnergy(positions, end_h, cumulative, block_mean)


def summarize_annual(df: pd.DataFrame, step: int = ANNUAL_THIN_STEP) -> dict:
    """Thin an annual table for plotting without changing its energy.

    Energy is integrated on the original row grid first; thinning only selects
    rows afterwards. Each kept row carries the cumulative energy at the end of
    its own interval (``time_end_h``), taken from the full-resolution sum.

    Parameters
    ----------
    df:
        Annual results with ``time_h`` [h] and ``E_tot [W]`` (both required).
        Rows are used by position; the index labels are ignored.
    step:
        Keep every ``step``-th row, starting with row 0.

    Returns
    -------
    dict
        ``results``: list of records with ``original_idx`` (row position in the
        table), ``time_end_h``, ``cumulative_energy [kWh]`` and
        ``E_tot_block_mean [W]`` (time-weighted mean power of the ``step`` rows
        starting at that row, i.e. their energy divided by their duration,
        which keeps short pulses visible); ``total_energy_kWh``: exact total
        over all rows. Missing or non-finite values in the other columns are
        reported as ``null``.

    Raises
    ------
    ProfileDataError
        See :func:`_annual_energy`: the table checks of ``_annual_series``,
        and (422) a derived value (end time, cumulative energy, block mean)
        that overflows to infinity.
    """
    energy = _annual_energy(df, step)
    positions = energy.positions
    cols_to_keep = ["time_h", "T_tank_w [°C]", POWER_COLUMN, "E_cmp [W]", "cop_sys [-]", "hp_is_on"]
    kept = [c for c in cols_to_keep if c in df.columns]
    out = df[kept].iloc[positions].reset_index(drop=True)
    out["original_idx"] = positions
    out["time_end_h"] = energy.end_h
    out["cumulative_energy [kWh]"] = energy.cumulative[positions]
    out["E_tot_block_mean [W]"] = energy.block_mean

    out = out.replace({np.nan: None, np.inf: None, -np.inf: None})
    return {"results": out.to_dict(orient="records"), "total_energy_kWh": float(energy.cumulative[-1])}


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

    The table must pass the same checks as ``/annual-data``, through the one
    shared function :func:`_annual_energy` (the table checks and the
    derived-energy overflow check). The row's refrigerant states (enthalpies,
    temperatures, pressures) are drawn with the T-h and P-h functions of the
    pinned TMHP package; states the row lacks are not drawn.

    Raises ``HTTPException``: 503/404/422 for an unconfigured, absent or
    unusable annual file (the same status and message as ``/annual-data``),
    400 for an index outside the table, 500 if plotting fails.
    """
    try:
        annual = _load_annual_df()
        _annual_energy(annual)
    except ProfileDataError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    if req.index < 0 or req.index >= len(annual):
        raise HTTPException(status_code=400, detail=f"Index out of bounds (table has {len(annual)} rows)")

    row = annual.iloc[req.index]
    result_dict = row.to_dict()

    refrigerant = "R134a"  # Model default

    dm.style.use("scientific")
    plt.rcParams["lines.linewidth"] = 0.5

    FIG_W = 16.0 / 2.54  # 16 cm
    FIG_H = 6.0 / 2.54  # 6 cm
    fig, axes = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
    fig.subplots_adjust(wspace=0.3)

    try:
        plot_ph_diagram(axes[0], result_dict, refrigerant)
        plot_th_diagram(axes[1], result_dict, refrigerant)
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
