"""EnergyPlus weather (EPW) files as the site, clock and weather schedules of the solar models.

:func:`read_epw` reads an EPW file into an :class:`EPWWeather`, which carries
what a model with a solar collector or PV array already takes; it adds no
model parameter::

    from enex_analysis.epw import read_epw

    weather = read_epw("seoul.epw", year=2026).starting_at("2026-06-01")
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), site=weather.site, start_time=weather.start_time, **tank)
    df = model.analyze_dynamic(
        7 * 86400, 3600, 45.0, draws, **weather.schedules(dt_s=3600, simulation_period_sec=7 * 86400)
    )

(``tank`` holds the electric-boiler parameters and ``draws`` the service-water
schedule; ``year=2026`` places a typical year, whose first record may come from
another year, on the calendar of 2026.)

``site``
    a :class:`~enex_analysis.solar_site.Site` from the ``LOCATION`` line:
    latitude (north positive), longitude (east positive, as EPW writes it)
    and the time zone (hours ahead of UTC, the file's local standard time).
``start_time``
    local standard midnight of the first record's day, in the calendar of
    the year rule below.
:meth:`EPWWeather.schedules`
    ``T0_schedule`` [°C], ``I_DN_schedule`` and ``I_dH_schedule`` [W/m²]
    with one value per step of ``dt_s``, the keyword arguments of
    ``analyze_dynamic``.

Time convention
---------------
EPW records are in local standard time (never daylight saving time).  The
record of hour ``N`` of a day covers the interval ``(N-1, N]``: its direct
normal (DNI, field 15) and diffuse horizontal (DHI, field 16) radiation are
the energy received over that hour [Wh/m²], which is the hour's average
irradiance [W/m²], and its dry-bulb temperature (field 7) is the value at
the instant ``N:00``.  Simulation second 0 is ``start_time``, so record
``i`` (counted from 0) covers seconds ``[3600 i, 3600 (i+1))``.  The
schedules give each step the average over the step, which is what the
models take:

* ``dt_s`` (a whole number of seconds) dividing 3600 s: each step holds the irradiance of the hour it
  lies in; ``dt_s`` a whole multiple of 3600 s: each step averages the
  irradiance of its hours.
* The dry-bulb temperature is interpolated linearly between the instants of
  the records, and each step takes the average of that line over the step:
  the value at the step midpoint when ``dt_s`` divides 3600 s, the mean of
  the hours' trapezoids when it is a multiple.  Before the first record's
  instant (the first hour) the line starts from the record before
  ``start_time`` when the file has one (:meth:`EPWWeather.starting_at`), and
  otherwise holds the first record's value.

Any other ``dt_s`` is rejected (``ValueError``).  Only hourly files are read:
a file with more than one record per hour (``DATA PERIODS``) raises
:class:`EPWFormatError`.  The ``minute`` field of an hourly file is not
read.

Year rule (typical years)
-------------------------
A typical meteorological year (TMY) takes each month from a different year
and usually leaves out 29 February, while the models place the sun on a
continuous calendar from ``start_time``.  The records are placed on the
calendar of one year: the first record's year, or ``year`` when the caller
gives it.  Every record must then be the hour that follows its predecessor
in that calendar (month, day and hour; the year fields after the first are
not read).  A record that is not raises :class:`EPWCalendarError`, naming
the record and, for a leap-year mismatch (a file without 29 February whose
first year is a leap year, or the reverse), the ``year`` to give.

Missing values
--------------
EPW marks a missing dry-bulb temperature with 99.9 and a missing DNI or
DHI with 9999, and EnergyPlus reads a value outside the field's range as
missing.  Such a value, a blank field or a field that is not a finite
number raises :class:`EPWMissingValueError` for the first record that has
one: the reader does not fill gaps.  The ranges are the EPW data
dictionary's: dry-bulb above -70 °C and below 70 °C, DNI and DHI at least
0 W/m² and below 9999 W/m².

pvlib's ``pvlib.iotools.read_epw`` is not used: it does not read the records
per hour, turns missing codes into numbers, labels each record with the start
of its hour (an hour early for the temperature), and only overwrites the year
(``coerce_year``) without checking that the records follow each other.
"""

from __future__ import annotations

import calendar
import math
import numbers
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from .dynamic_context import TEMPORAL_TYPES, period_and_step, real_number
from .solar_site import Site, local_midnight

__all__ = ["EPWCalendarError", "EPWFormatError", "EPWMissingValueError", "EPWWeather", "read_epw"]

#: Seconds per EPW record (hourly files only).
HOUR_S: int = 3600

#: Header lines before the data records: LOCATION ... DATA PERIODS (EnergyPlus Auxiliary Programs, EPW format).
HEADER_LINES: int = 8

# Fields of a data record, counted from 0 (EPW data dictionary: N1 year ... N6 dry bulb, N14 direct normal and N15
# diffuse horizontal radiation; the data source flags A1 are the sixth field).
_YEAR, _MONTH, _DAY, _HOUR = 0, 1, 2, 3
_DRY_BULB, _DNI, _DHI = 6, 14, 15

#: ``(field, name, missing code, lower bound, inclusive lower, upper bound)``: a value is valid when it is above
#: the lower bound (or equal, if inclusive) and below the upper bound; the EPW data dictionary's ranges.
_FIELDS: tuple[tuple[int, str, float, float, bool, float], ...] = (
    (_DRY_BULB, "dry-bulb temperature", 99.9, -70.0, False, 70.0),
    (_DNI, "direct normal radiation", 9999.0, 0.0, True, 9999.0),
    (_DHI, "diffuse horizontal radiation", 9999.0, 0.0, True, 9999.0),
)

#: Data columns of :attr:`EPWWeather.data`.
COLUMNS: tuple[str, str, str] = ("T0 [°C]", "I_DN [W/m2]", "I_dH [W/m2]")


class EPWFormatError(ValueError):
    """An EPW file that cannot be read: a malformed header or record, or more than one record per hour."""


class EPWCalendarError(EPWFormatError):
    """An EPW record that is not the hour following its predecessor in the calendar of the run's year."""


class EPWMissingValueError(EPWFormatError):
    """An EPW record whose dry-bulb temperature, DNI or DHI is missing (a missing code, blank or out of range)."""


@dataclass(frozen=True, eq=False)
class EPWWeather:
    """The hourly weather of an EPW file, with its site and the clock of its first record.

    Build it with :func:`read_epw`.  The arrays are read-only; every method
    returns new objects.

    Attributes
    ----------
    site : Site
        Latitude, longitude (east positive) and time zone of the file.
    start_time : pandas.Timestamp
        Local standard midnight (naive) of the first record's day; simulation
        second 0 of a run on these schedules.
    """

    site: Site
    start_time: pd.Timestamp
    _T0: np.ndarray = field(repr=False)
    _I_DN: np.ndarray = field(repr=False)
    _I_dH: np.ndarray = field(repr=False)
    _first: int = field(default=0, repr=False)

    def __repr__(self) -> str:
        """Site, first and last record of this view."""
        end = self.start_time + pd.Timedelta(hours=self.hours)
        return f"EPWWeather(site={self.site!r}, start_time={self.start_time!r}, end={end!r}, hours={self.hours})"

    @property
    def hours(self) -> int:
        """Number of hourly records from ``start_time`` to the end of the file."""
        return len(self._T0) - self._first

    @property
    def data(self) -> pd.DataFrame:
        """The records from ``start_time`` on, one row per hour, as a new DataFrame.

        The index is the end of each record's hour in local standard time
        (naive; the EPW hour ``N`` of a day is ``N:00``, hour 24 midnight of
        the next day).  Columns: ``T0 [°C]`` (dry-bulb temperature at the
        index instant), ``I_DN [W/m2]`` and ``I_dH [W/m2]`` (DNI and DHI,
        averages over the hour ending at the index).
        """
        index = pd.date_range(
            self.start_time + pd.Timedelta(hours=1), periods=self.hours, freq="h", name="time", unit="s"
        )
        values = {
            name: arr[self._first :].copy()
            for name, arr in zip(COLUMNS, (self._T0, self._I_DN, self._I_dH), strict=True)
        }
        return pd.DataFrame(values, index=index)

    def starting_at(self, day: Any) -> EPWWeather:
        """The weather from local standard midnight ``day`` on, with ``start_time = day``.

        ``day`` is read as a model reads ``start_time``
        (:func:`~enex_analysis.solar_site.local_midnight` at the site's
        ``utc_offset_h``): an ISO 8601 string such as ``"2026-06-21"``, a
        ``datetime``, ``date``, :class:`pandas.Timestamp` or
        :class:`numpy.datetime64`, which must be local standard midnight.  The record before ``day``, when there is
        one, starts the temperature line of the first hour.

        Raises
        ------
        ValueError
            If ``day`` is not local standard midnight or lies outside the
            records (before ``start_time`` of the whole file, or at or after
            its last hour).
        """
        midnight = local_midnight(day, self.site.utc_offset_h, "day")
        file_start = self.start_time - pd.Timedelta(hours=self._first)
        offset = (midnight - file_start) // pd.Timedelta(hours=1)
        if not 0 <= offset < len(self._T0):
            last = file_start + pd.Timedelta(hours=len(self._T0))
            raise ValueError(
                f"day = {day!r} lies outside the records, which cover {file_start} to {last} local standard time"
            )
        return EPWWeather(self.site, midnight, self._T0, self._I_DN, self._I_dH, int(offset))

    def schedules(self, dt_s: Any, simulation_period_sec: Any = None) -> dict[str, np.ndarray]:
        """``T0_schedule`` [°C], ``I_DN_schedule`` and ``I_dH_schedule`` [W/m²] with one value per step.

        The keys are the keyword arguments of ``analyze_dynamic``; each array
        holds ``len(np.arange(0, simulation_period_sec, dt_s))`` step averages
        from ``start_time`` on (module docstring: time convention).

        Parameters
        ----------
        dt_s : int or float
            Step width [s]: a whole number of seconds that divides 3600 s or
            is a whole multiple of it.
        simulation_period_sec : int or float, optional
            Length of the run [s], divisible by ``dt_s``; by default every
            record from ``start_time`` on.

        Raises
        ------
        ValueError
            If ``dt_s`` is not a real number, not positive, or not a whole
            number of seconds that divides 3600 s or is a whole multiple of it; if ``simulation_period_sec``
            is not divisible by ``dt_s`` or runs past the last record.
        """
        dt = real_number("dt_s", dt_s)
        if not (math.isfinite(dt) and dt > 0):
            raise ValueError(f"dt_s must be finite and positive, got {dt_s!r}")
        per_hour, k = _steps_per_hour(dt, dt_s)
        available = self.hours * HOUR_S
        if simulation_period_sec is None:
            if available % dt != 0:
                raise ValueError(
                    f"the records from start_time on cover {available} s, which dt_s = {dt_s!r} s does not divide; "
                    "give simulation_period_sec"
                )
            simulation_period_sec = available
        period, dt = period_and_step(simulation_period_sec, dt_s)
        if period > available:
            raise ValueError(
                f"simulation_period_sec = {simulation_period_sec!r} s runs past the last record: the records from "
                f"start_time on cover {available} s"
            )
        n_steps = len(np.arange(0, period, dt, dtype=float))  # the models' own step count
        first, T0, I_DN, I_dH = self._first, self._T0, self._I_DN, self._I_dH
        if k == 1:
            hour: np.ndarray = first + np.arange(n_steps) // per_hour
            I_DN_steps, I_dH_steps = I_DN[hour], I_dH[hour]
            n_hours = -(-n_steps // per_hour)
        else:
            n_hours = n_steps * k
            I_DN_steps = I_DN[first : first + n_hours].reshape(n_steps, k).mean(axis=1)
            I_dH_steps = I_dH[first : first + n_hours].reshape(n_steps, k).mean(axis=1)
        # Temperature line through the record instants 0, 3600, ... s: knot 0 is the record before start_time.
        knots = np.concatenate(([T0[first - 1] if first > 0 else T0[first]], T0[first : first + n_hours]))
        if k == 1:
            mid = (np.arange(n_steps) + 0.5) * dt
            T0_steps = np.interp(mid, np.arange(n_hours + 1) * float(HOUR_S), knots)
        else:
            trapezoids = 0.5 * (knots[:-1] + knots[1:])
            T0_steps = trapezoids.reshape(n_steps, k).mean(axis=1)
        return {
            "T0_schedule": np.array(T0_steps, dtype=float),
            "I_DN_schedule": np.array(I_DN_steps, dtype=float),
            "I_dH_schedule": np.array(I_dH_steps, dtype=float),
        }


def _steps_per_hour(dt: float, dt_s: Any) -> tuple[int, int]:
    """``(steps per hour, hours per step)`` of the step ``dt`` [s]; one of the two is 1.

    ``dt`` must be a whole number of seconds that divides 3600 or is a whole
    multiple of 3600, so the steps meet the hours exactly in the models'
    own floating-point grid (``np.arange(0, period, dt)``, whose period
    check is exact).

    Raises
    ------
    ValueError
        Otherwise (the message names ``dt_s``).
    """
    if dt.is_integer():
        seconds = int(dt)
        if HOUR_S % seconds == 0:
            return HOUR_S // seconds, 1
        if seconds % HOUR_S == 0:
            return 1, seconds // HOUR_S
    raise ValueError(
        f"dt_s = {dt_s!r} s must be a whole number of seconds that divides 3600 s or is a whole multiple of it: "
        "the EPW records are hourly"
    )


def _number(text: str) -> float | None:
    """``text`` as a finite float, else ``None`` (blank, not a number, NaN or infinite)."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _integer(text: str, where: str, name: str) -> int:
    """``text`` as an integer field of a record, else :class:`EPWFormatError` naming ``where`` and ``name``."""
    try:
        return int(text.strip())
    except ValueError:
        raise EPWFormatError(f"{where}: the {name} field is {text!r}, not an integer") from None


def _site(fields: list[str], where: str) -> Site:
    """The :class:`Site` of the LOCATION line's fields (latitude, longitude, time zone: fields 7 to 9)."""
    if len(fields) < 9 or fields[0].strip().upper() != "LOCATION":
        raise EPWFormatError(
            f"{where}: the first line must be 'LOCATION,city,state,country,source,WMO,latitude,longitude,"
            f"time zone,elevation', got {','.join(fields)!r}"
        )
    values = {}
    for name, text in zip(("latitude", "longitude", "time zone"), fields[6:9], strict=True):
        number = _number(text)
        if number is None:
            raise EPWFormatError(f"{where}: the LOCATION {name} is {text!r}, not a finite number")
        values[name] = number
    try:
        return Site(values["latitude"], values["longitude"], values["time zone"])
    except ValueError as err:
        raise EPWFormatError(f"{where}: LOCATION {err}") from err


def _records_per_hour(fields: list[str], where: str) -> int:
    """The records per hour of the DATA PERIODS line's fields."""
    if len(fields) < 3 or fields[0].strip().upper() != "DATA PERIODS":
        raise EPWFormatError(f"{where}: line {HEADER_LINES} must be the DATA PERIODS line, got {','.join(fields)!r}")
    return _integer(fields[2], where, "DATA PERIODS records-per-hour")


def _start(year: int, month: int, day: int, hour: int, where: str) -> datetime:
    """Local midnight of the first record's day in ``year``; the first record must be hour 1."""
    if hour != 1:
        raise EPWCalendarError(
            f"{where}: the first record is hour {hour}; it must be hour 1 (00:00 to 01:00), so that the run starts at "
            "local standard midnight"
        )
    try:
        return datetime(year, month, day)
    except ValueError as err:
        hint = ": pass read_epw(..., year=<a leap year>)" if (month, day) == (2, 29) else ""
        raise EPWCalendarError(
            f"{where}: the first record, {month:02d}-{day:02d}, is no date of {year} ({err}){hint}"
        ) from err
    except OverflowError as err:
        raise EPWCalendarError(f"{where}: the first record, {month}-{day}, is no date ({err})") from err


def _calendar_error(where: str, got: tuple[int, int, int], expected: datetime, year: int) -> EPWCalendarError:
    """The error for a record ``got = (month, day, hour)`` where the calendar from ``year`` continues at ``expected``.

    The leap-year hint is given only where the record and the calendar part
    at 29 February, at the first hour of the day: the record is 1 March
    hour 1 where the calendar has 29 February hour 1, or the record is 29
    February hour 1 where the calendar, in a common year, has 1 March.
    Any other mismatch (a missing, repeated or shifted hour or day) is told
    as such.
    """
    month, day, hour = got
    text = (
        f"{where}: the record is {month:02d}-{day:02d} hour {hour}, but the calendar that starts in {year} continues "
        f"from the previous record with {expected.year}-{expected.month:02d}-{expected.day:02d} hour {expected.hour + 1}"
    )
    first_hour = hour == 1 and expected.hour == 0
    if first_hour and (expected.month, expected.day) == (2, 29) and (month, day) == (3, 1):
        hint = (
            f"{expected.year} is a leap year and the file has no 29 February: pass read_epw(..., year=...) so that "
            "this February falls in a non-leap year"
        )
    elif (
        first_hour
        and (expected.month, expected.day) == (3, 1)
        and (month, day) == (2, 29)
        and not calendar.isleap(expected.year)
    ):
        hint = (
            f"the file has 29 February, which {expected.year} does not: pass read_epw(..., year=...) so that this "
            "February falls in a leap year"
        )
    else:
        hint = "the records must follow each other hour by hour"
    return EPWCalendarError(f"{text}; {hint}")


def read_epw(path: str | os.PathLike[str], *, year: int | None = None) -> EPWWeather:
    """Read an hourly EnergyPlus weather (EPW) file into an :class:`EPWWeather`.

    Parameters
    ----------
    path : str or os.PathLike
        The EPW file (text; only numeric and ASCII fields are read).
    year : int, optional
        Year of the calendar the records are placed on; by default the first
        record's year (module docstring: year rule).

    Raises
    ------
    EPWFormatError
        For a malformed header or record, a LOCATION site out of range
        (as :class:`~enex_analysis.solar_site.Site` checks it), more than one
        record per hour or a file without records.
    EPWCalendarError
        If the first record is not hour 1, or a record is not the hour that
        follows its predecessor in the calendar of the year.
    EPWMissingValueError
        For the first record whose dry-bulb temperature, DNI or DHI is a
        missing code, blank, not a finite number or outside its range.
    ValueError
        If ``year`` is not an integer from 1 to 9999.
    OSError
        If the file cannot be opened or read.
    """
    if year is not None and (
        not isinstance(year, numbers.Integral)
        or isinstance(year, (bool, np.bool_, *TEMPORAL_TYPES))
        or not 1 <= year <= 9999
    ):
        raise ValueError(f"year must be an integer from 1 to 9999, got {year!r}")
    name = os.fspath(path)
    T0: list[float] = []
    I_DN: list[float] = []
    I_dH: list[float] = []
    site: Site | None = None
    start: datetime | None = None
    calendar_year = 0
    with open(name, encoding="latin-1", newline="") as handle:
        for lineno, line in enumerate(handle, start=1):
            where = f"{name}, line {lineno}"
            fields = line.rstrip("\r\n").split(",")
            if lineno == 1:
                site = _site(fields, where)
                continue
            if lineno < HEADER_LINES:
                continue
            if lineno == HEADER_LINES:
                per_hour = _records_per_hour(fields, where)
                if per_hour != 1:
                    raise EPWFormatError(
                        f"{where}: the file has {per_hour} records per hour; only hourly EPW files are read"
                    )
                continue
            if not line.strip():
                continue
            if len(fields) <= _DHI:
                raise EPWFormatError(
                    f"{where}: a data record needs at least {_DHI + 1} fields (to the diffuse horizontal "
                    f"radiation), got {len(fields)}"
                )
            month = _integer(fields[_MONTH], where, "month")
            day = _integer(fields[_DAY], where, "day")
            hour = _integer(fields[_HOUR], where, "hour")
            if start is None:
                calendar_year = year if year is not None else _integer(fields[_YEAR], where, "year")
                if not 1 <= calendar_year <= 9999:
                    raise EPWCalendarError(f"{where}: the first record's year {calendar_year} is not from 1 to 9999")
                start = _start(calendar_year, month, day, hour, where)
            try:
                expected = start + timedelta(hours=len(T0))  # the start of this record's hour
            except OverflowError:
                raise EPWCalendarError(f"{where}: the records run past the end of the year 9999") from None
            if (month, day, hour) != (expected.month, expected.day, expected.hour + 1):
                raise _calendar_error(where, (month, day, hour), expected, calendar_year)
            values = []
            for index, label, missing, low, inclusive, high in _FIELDS:
                text = fields[index].strip()
                value = _number(text)
                if value is None:
                    reason = "blank or not a finite number"
                elif value == missing:
                    reason = f"the EPW missing code {missing:g}"
                elif not ((value >= low if inclusive else value > low) and value < high):
                    reason = "outside the EPW range, which EnergyPlus reads as missing"
                else:
                    values.append(value)
                    continue
                raise EPWMissingValueError(
                    f"{where} ({month:02d}-{day:02d} hour {hour}): the {label} is {text!r}, {reason}; the reader "
                    "does not fill gaps: fill them in the file"
                )
            T0.append(values[0])
            I_DN.append(values[1])
            I_dH.append(values[2])
    if site is None or start is None:
        raise EPWFormatError(f"{name}: the file has no data records after its {HEADER_LINES} header lines")
    arrays = []
    for values in (T0, I_DN, I_dH):
        arr = np.array(values, dtype=float)
        arr.flags.writeable = False
        arrays.append(arr)
    return EPWWeather(site, pd.Timestamp(start), *arrays)
