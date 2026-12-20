"""Site and clock of the models that evaluate a solar collector or a PV array.

The TMHP ``SolarThermalCollector`` and ``PhotovoltaicSystem`` turn the
direct-normal and diffuse-horizontal irradiance schedules (``I_DN_schedule``,
``I_dH_schedule``) into the irradiance on their own plane from the position of
the sun.  The sun position needs the site (latitude, longitude and the time
zone of the run's clock) and the calendar time of simulation second 0.  Every
model of this package that evaluates a collector or a PV array therefore takes
two required inputs:

``site``
    a :class:`Site` (``latitude`` and ``longitude`` in degrees, north and east
    positive, and ``utc_offset_h``, the local standard time offset from UTC in
    hours);
``start_time``
    the local standard time of simulation second 0: a date-time string
    (``"2026-06-01"``), a ``datetime``, :class:`pandas.Timestamp` or
    :class:`numpy.datetime64`; a timezone-aware value is converted to
    ``utc_offset_h``, as TMHP reads it for the day of year.  A string may
    be in any format pandas reads, with a four-digit year and the whole
    date (only ``YYYY`` and ``YYYY-MM`` may leave a part out, read as the
    first: ``2026-06`` is 2026-06-01), a time zone only as ``Z``, ``UTC``
    (or ``GMT``) or a numeric offset, and a resolution of one nanosecond;
    a ``datetime64`` of any unit is read exactly, a multiplied one such as
    ``15m`` included (:func:`calendar_time`).  It must be local standard
    midnight: 00:00:00 exactly at ``utc_offset_h`` (``ValueError``
    otherwise).

There is no default: a model built with a collector or PV array but without
one of them raises :class:`MissingSolarClockError` at construction.  The step
starting at simulation time ``t`` [s] sees the sun of ``start_time + t``; the
devices average the plane irradiance over the step (TMHP
``plane_irradiance`` with the step width).  The model's ``site`` and
``start_time`` replace the device's own ``latitude``, ``longitude``,
``utc_offset_h`` and ``start_time``; a device whose own values were changed
from TMHP's defaults must agree with them (``ValueError`` otherwise), so a
site is never given twice with two values.  Leave the devices at TMHP's
default clock: TMHP reads a device's own ``start_time`` with pandas when the
device is built, so a multiplied ``datetime64`` unit there is TMHP's error,
while the model's ``start_time`` takes any unit.

Schedules that count the hour of day (service-water draws, heat-source and
collector operating windows) count it from simulation second 0, as TMHP does
(``t % 86400``), while the sun is placed from ``start_time``.  Second 0 is
therefore local midnight: a ``start_time`` at another time of day would put
every schedule out of step with the sun, so it is rejected
(:func:`local_midnight`).  A run meant to begin at another hour starts at
midnight and shifts its schedules.  The same rule holds wherever enex takes
a ``start_time`` (the models and
:func:`~enex_analysis.enex_functions.calc_stc_performance`).

A direct-normal irradiance above 1 W/m² in a step in which the sun is below
the horizon at the site contradicts the site or the clock.  TMHP drops that
beam; the model keeps this behaviour and, after a run in which it happened,
warns once per device with the number of steps and the first one
(:class:`BeamBelowHorizonWarning`).
"""

from __future__ import annotations

import copy
import dataclasses
import math
import numbers
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from dateutil import parser as dateutil_parser  # type: ignore[import-untyped]

from .tmhp.weather import start_day_of_year

__all__ = ["BeamBelowHorizonWarning", "MissingSolarClockError", "Site", "SolarClock", "local_midnight"]

#: Device fields the model's site and clock replace.
SITE_FIELDS: tuple[str, ...] = ("latitude", "longitude", "utc_offset_h")

#: TMHP's message for a beam dropped below the horizon (replaced by the run's summary warning).
_TMHP_BEAM_MESSAGE = "direct-normal irradiance given while the sun is below the horizon"

#: Direct-normal irradiance above which a dark step is reported [W/m²] (TMHP's threshold).
BEAM_BELOW_HORIZON_W_M2: float = 1.0


class MissingSolarClockError(TypeError):
    """A model that evaluates a solar collector or PV array was given no ``site`` or no ``start_time``."""


class BeamBelowHorizonWarning(UserWarning):
    """Direct-normal irradiance arrived while the sun was below the horizon at the site; the beam was dropped."""


def _site_number(name: str, value: Any, low: float, high: float) -> float:
    """``value`` as a float in ``[low, high]``, checked as the models check their numbers.

    The type is checked before any conversion
    (:func:`~enex_analysis.dynamic_context.real_number`): ``bool``, strings,
    complex numbers and temporal values (``np.timedelta64``, which NumPy
    registers as an integer, ``np.datetime64``, ``datetime.timedelta``) are
    rejected, and an integer beyond the float range is a ``ValueError``
    naming the field rather than an ``OverflowError``.
    """
    from .dynamic_context import real_number  # imported here: dynamic_context imports this module

    number = real_number(f"site {name}", value)
    if not (math.isfinite(number) and low <= number <= high):
        raise ValueError(f"site {name} must be finite and in [{low:g}, {high:g}], got {value!r}")
    return number


@dataclass(frozen=True)
class Site:
    """Location and time zone of a run.

    Parameters
    ----------
    latitude : float
        Latitude [°], north positive, in [-90, 90].
    longitude : float
        Longitude [°], east positive, in [-180, 180].
    utc_offset_h : float
        Local standard time offset from UTC [h] of the run's clock, in
        [-14, 14] (Korea Standard Time: 9).

    Raises
    ------
    ValueError
        For a value that is not a finite real number in its range (the
        message names it); a duration or date (``np.timedelta64``,
        ``np.datetime64``, ``datetime.timedelta``, ``datetime.datetime``) is
        not a number, and an integer beyond the float range is rejected
        with the same named error.
    """

    latitude: float
    longitude: float
    utc_offset_h: float

    def __post_init__(self) -> None:
        """Check the three values and store them as Python floats."""
        object.__setattr__(self, "latitude", _site_number("latitude", self.latitude, -90.0, 90.0))
        object.__setattr__(self, "longitude", _site_number("longitude", self.longitude, -180.0, 180.0))
        object.__setattr__(self, "utc_offset_h", _site_number("utc_offset_h", self.utc_offset_h, -14.0, 14.0))


#: The resolution pandas holds for each NumPy datetime64 unit: calendar and clock units are read in seconds,
#: finer ones down to nanoseconds as they are, and units below a nanosecond in nanoseconds (exactly or not at all).
_PANDAS_UNIT: dict[str, str] = {
    "Y": "s",
    "M": "s",
    "W": "s",
    "D": "s",
    "h": "s",
    "m": "s",
    "s": "s",
    "ms": "ms",
    "us": "us",
    "ns": "ns",
    "ps": "ns",
    "fs": "ns",
    "as": "ns",
}

#: Digits after a ``.`` or ``,`` that follows a digit: a seconds fraction unless part of a dotted date.
_DIGITS_AFTER_SEPARATOR = re.compile(r"(?<=\d)[.,](\d+)")

#: A dotted date such as ``21.06.2026`` or ``2026.06.21``: three numbers joined by ``.`` (or ``,``).
_DOTTED_DATE = re.compile(r"(?<![\d.,])\d{1,4}[.,]\d{1,2}[.,]\d{1,4}(?![\d.,])")


def _seconds_fractions(text: str) -> list[str]:
    """The digit runs of ``text`` that can be a seconds fraction: every ``.``/``,`` after a digit but a dotted date's.

    pandas keeps nine digits of a seconds fraction and drops the rest
    without an error (``'2026-06-21T00:00:00.000000000001'`` is midnight to
    it), so the digits are read from the text.  The time of day may be
    written ``hh:mm:ss``, ``Thhmmss`` or ``hhmmss`` after a date in any
    form, so the fraction is found by what it is not.
    """
    dates = [m.span() for m in _DOTTED_DATE.finditer(text)]
    return [
        m.group(1)
        for m in _DIGITS_AFTER_SEPARATOR.finditer(text)
        if not any(start <= m.start() < end for start, end in dates)
    ]


#: A word of two or more letters.
_WORD = re.compile(r"(?<![A-Za-z])[A-Za-z]{2,}(?![A-Za-z])")

#: Words of a date-time string that name no time zone (months, weekdays, the meridiem) and the UTC designators.
#: pandas rejects a zone name on its own but drops one beside an offset (``'00:00 KST 20260621 -00:00'`` is midnight
#: UTC to it), so any other word is rejected.
_NO_ZONE_BUT_UTC = frozenset(
    [
        "am",
        "pm",
        "utc",
        "gmt",
        "jan",
        "january",
        "feb",
        "february",
        "mar",
        "march",
        "apr",
        "april",
        "may",
        "jun",
        "june",
        "jul",
        "july",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "oct",
        "october",
        "nov",
        "november",
        "dec",
        "december",
        "mon",
        "monday",
        "tue",
        "tues",
        "tuesday",
        "wed",
        "wednesday",
        "thu",
        "thur",
        "thurs",
        "thursday",
        "fri",
        "friday",
        "sat",
        "saturday",
        "sun",
        "sunday",
    ]
)


class _FourDigitYears(dateutil_parser.parserinfo):
    """dateutil's parser info that refuses a two-digit year.

    pandas takes the century of a two-digit year from today's date
    (``'06/21/26'`` is 2026 only until 2076).
    """

    def convertyear(self, year: int, century_specified: bool = False) -> int:
        if not century_specified and year < 100:
            raise ValueError("a two-digit year")
        return int(super().convertyear(year, century_specified))


#: Two defaults that differ in year, month and day: a string read alike with both gives its whole date.  Both
#: are in leap years and in 31-day months, so any day a text gives (29 February, the 31st) fits either.
_DATE_DEFAULTS = (datetime(2000, 1, 3), datetime(2004, 3, 6))


def _missing_date(text: str, ts: pd.Timestamp) -> str | None:
    """What part of its date ``text`` leaves to today's date when pandas reads it as ``ts``; ``None`` if none.

    pandas reads a string without a year (``'00:00'``, ``'00:00 June'``)
    with today's date filled in, and some with a year but no month or day
    (``'00:00 2026'``) with today's month and day, so the run would start
    on the day the code runs; it takes the century of a two-digit year from
    today's date too.  A date left at its
    month or year is fine only as ISO 8601 writes it, ``YYYY`` or
    ``YYYY-MM`` and nothing else, read as the first (``'2026'`` is
    2026-01-01, ``'2026-06'`` 2026-06-01): the text decides, not the date
    pandas returns,
    which on the first of a month is the first for ``'00:00 June 2026'``
    too.
    dateutil is asked to read ``text`` with two defaults that differ in
    year, month and day, which shows the parts the text leaves out.  A
    string dateutil cannot read is rejected as well, since whether its date
    is whole cannot be told.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            first, second = (dateutil_parser.parse(text, _FourDigitYears(), default=d) for d in _DATE_DEFAULTS)
    except ValueError as err:
        return "a two-digit year" if "a two-digit year" in str(err) else "no date that can be checked to be whole"
    except (OverflowError, TypeError):
        return "no date that can be checked to be whole"
    if first.year != second.year:
        return "no year"
    if (first.month, first.day) != (second.month, second.day) and _reduced_iso_date(text) != ts:
        return "no month or day"
    return None


#: An ISO 8601 calendar date left at its year or month: ``YYYY`` or ``YYYY-MM``, nothing before or after it.
_REDUCED_ISO_DATE = re.compile(r"(\d{4})(?:-(\d{2}))?")


def _reduced_iso_date(text: str) -> pd.Timestamp | None:
    """The first day ``text`` names if it is ``YYYY`` or ``YYYY-MM`` (with a month of 01 to 12), else ``None``.

    pandas reads ``'2026/06'`` and ``'2026-6'`` as June 2026 as well, but
    only these two ISO 8601 forms may leave the day out.
    """
    match = _REDUCED_ISO_DATE.fullmatch(text)
    if match is None or not 1 <= int(match[2] or 1) <= 12:
        return None
    return pd.Timestamp(int(match[1]), int(match[2] or 1), 1)


#: A zone name followed by an offset after the time of day (``03:00 UTC+03:00``, wherever the date stands), which
#: pandas reads with the POSIX sign (``'2026-06-21 03:00 UTC+03:00'`` is UTC−3 to it); ``AM``, ``PM`` and month names
#: are not zone names (``12:00 AM +00:00`` is an offset after the meridiem, ``00:00 Jun-21-2026`` a date).
_NAME_WITH_OFFSET = re.compile(
    r"\d:\d{2}.*?(?<![A-Za-z])(?!(?i:am|pm|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*(?![A-Za-z]))"
    r"[A-Za-z]{2,}\s*[+-]\d"
)

#: A signed time: a sign, an hour, up to a minute and a second (``:`` between them or not) and a fraction, with no
#: more date after it (``-03:00``, ``- 0300``, ``-0:0``, ``-00:00:00.0``; not ``-06`` in ``2026-06-21``).
_SIGNED_TIME = re.compile(r"[+-]\s*\d{1,2}(?::?\d{1,2}){0,2}(?:[.,]\d+)?(?![-/\d])")

#: What may stand between a date and a signed time after it.
_SIGN_GAP = " \t\n,/_"


def _offset_read_as_time(text: str, ts: pd.Timestamp) -> bool:
    """Whether pandas read an offset after a whole date as the time of day of the naive ``ts``.

    pandas does so for a signed time after a date with no time of day
    between them (``'2026-06-21 -03:00'`` and ``'2026-06-21-00:00'`` are
    03:00 and midnight, naive, to it).  Such a sign is found by the text
    before it: a date that gives its year, month and day, with nothing but
    blanks, ``,``, ``/``, ``_`` or a ``T`` after it, that pandas reads as
    the date of ``ts``.  A sign inside a date has no such date before it
    (``'2026 - 06 - 21'``, ``'Jun 21 -2026'``), nor has one after ``YYYY``
    or ``YYYY-MM``, whose first day pandas reads (``-1`` is the day of
    ``'2026-06 -1'``, June 1); an offset after those leaves the day out,
    which :func:`_missing_date` rejects.
    """
    if ts.tzinfo is not None:
        return False
    for sign in re.finditer(r"[+-]", text):
        if _SIGNED_TIME.match(text, sign.start()) is None:
            continue
        before = text[: sign.start()].rstrip(_SIGN_GAP)
        if before[-1:] in ("T", "t") and before[-2:-1].isdigit():
            before = before[:-1].rstrip(_SIGN_GAP)
        if not before or _reduced_iso_date(before) is not None:
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                date = pd.Timestamp(before)
        except (TypeError, ValueError, OverflowError):
            continue
        if date is pd.NaT or date.tzinfo is not None or date != ts.normalize():
            continue
        if _missing_date(before, date) is None:
            return True
    return False


#: Units per second of each resolution a pandas.Timestamp can hold.
_PER_SECOND: dict[str, int] = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


def _held_fraction_ns(ts: pd.Timestamp) -> int:
    """The seconds fraction [ns] the Timestamp ``ts`` holds in its own resolution.

    After a ``,`` pandas keeps microseconds at most and drops the rest
    without an error (``'2026-06-21T00:00:00,000000001'`` is midnight to
    it), so the fraction held is compared with the one written.
    """
    per = _PER_SECOND[ts.unit]
    return int(ts.asm8.astype(np.int64)) % per * (10**9 // per)


def _exact_datetime64(value: np.datetime64, name: str) -> np.datetime64:
    """``value`` in a unit pandas holds, converted exactly (a unit multiplier such as ``15m`` resolved first).

    pandas rejects a multiplied unit (``2026-06-21`` in ``15m``: "units
    containing a multiplier are not supported") and drops what lies below a
    nanosecond (one picosecond after midnight is midnight to it); the value
    is therefore converted by NumPy, and each conversion is checked to give
    back the value it started from, so any unit is read exactly.

    Raises
    ------
    ValueError
        If ``value`` is NaT, has no unit, lies outside the range its unit or
        seconds can hold, or is finer than one nanosecond (the message names
        ``name`` and says why).
    """
    if np.isnat(value):
        raise ValueError(f"{name} must be a calendar time, got {value!r} (NaT, not a time)")
    unit, count = np.datetime_data(value.dtype)
    if unit not in _PANDAS_UNIT:
        raise ValueError(f"{name} must be a calendar time, got {value!r} (a datetime64 without a unit)")
    given = int(value.astype(np.int64)) * count
    target_unit = _PANDAS_UNIT[unit]
    try:
        plain = value.astype(f"datetime64[{unit}]")
        exact = int(plain.astype(np.int64)) == given
        target: np.datetime64 = plain.astype(f"datetime64[{target_unit}]")
        back = int(target.astype(f"datetime64[{unit}]").astype(np.int64))
    except (OverflowError, ValueError) as err:
        raise ValueError(f"{name} = {value!r} lies outside the range numpy.datetime64 can hold") from err
    if not exact:
        raise ValueError(f"{name} = {value!r} lies outside the range numpy.datetime64 can hold in its unit {unit!r}")
    if np.isnat(target) or back != given:
        if target_unit == "ns" and unit != "ns":
            raise ValueError(f"{name} = {value!r} is finer than one nanosecond, the clock's resolution")
        raise ValueError(f"{name} = {value!r} lies outside the range numpy.datetime64 can hold in seconds")
    return target


def _zone_error(name: str, text: str, reason: str) -> ValueError:
    """The error for a ``start_time`` string that names its time zone (``reason`` says why it is not read)."""
    return ValueError(
        f"{name} = {text!r} does not give its time zone as a fixed offset ({reason}); write the time zone as an "
        "ISO 8601 offset such as '+09:00', or as 'Z' or 'UTC', or give a naive local standard time"
    )


def _parse_text(text: str, name: str) -> pd.Timestamp:
    """A date-time string read by :class:`pandas.Timestamp`, checked against the ``start_time`` rule.

    The rule: any format pandas reads, a four-digit year and the whole date
    (only ``YYYY`` and ``YYYY-MM`` may leave a part out), a time zone only
    as ``Z``, ``UTC`` or a numeric offset, and a resolution of 1 ns.
    pandas reads the strings below without an error but not as written, so
    each is rejected here:

    * a zone name followed by an offset, which pandas reads with the POSIX
      sign (``'2026-06-21 03:00 UTC+03:00'`` is UTC−3 to it);
    * a word that is no month, weekday, meridiem or ``UTC``/``GMT`` beside
      an offset, which pandas drops (``'00:00 KST 20260621 -00:00'`` is
      midnight UTC to it); a zone name on its own pandas rejects itself,
      and its error is given the same message;
    * an offset with no time of day before it, which pandas reads as the
      time of day (``'2026-06-21 -00:00'`` is local midnight to it, naive);
    * a nonzero digit past the ninth of the seconds fraction, which pandas
      drops (``'2026-06-21T00:00:00.000000000001'`` is midnight to it);
    * a date without its year, month or day, or with a two-digit year,
      which pandas fills in from today's date (:func:`_missing_date`);
    * a seconds fraction the Timestamp does not hold: after a ``,`` pandas
      keeps microseconds at most (``'2026-06-21T00:00:00,000000001'`` is
      midnight to it).

    Raises
    ------
    ValueError
        For such a string or one pandas cannot read (the message names
        ``name`` and shows the value).
    """
    if _NAME_WITH_OFFSET.search(text):
        raise ValueError(
            f"{name} = {text!r} gives its time zone as a name with an offset, which pandas reads with the POSIX "
            "sign ('UTC+03:00' as UTC-3); write the time zone as an ISO 8601 offset such as '+09:00'"
        )
    fractions = _seconds_fractions(text)
    if any(digits[9:].strip("0") for digits in fractions):
        raise ValueError(f"{name} = {text!r} gives seconds finer than one nanosecond, the clock's resolution")
    unknown = [word for word in _WORD.findall(text) if word.lower() not in _NO_ZONE_BUT_UTC]
    try:
        ts = pd.Timestamp(text)
    except (TypeError, ValueError, OverflowError) as err:
        if "timezone" in str(err):  # a zone name ('KST', 'XYZ'): pandas says why it does not read it
            raise _zone_error(name, text, f"pandas: {str(err).split('. ')[0]}") from err
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {text!r}") from err
    if ts is pd.NaT:  # '', 'NaT', 'nat': pandas reads them as "not a time"
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {text!r}")
    if unknown:
        raise _zone_error(name, text, f"{unknown[0]!r} is no ISO 8601 offset, and pandas reads the string without it")
    if _offset_read_as_time(text, ts):
        raise ValueError(
            f"{name} = {text!r} gives an offset with no time of day before it, which pandas reads as the time of "
            "day; write the time before the offset, such as '2026-06-21 00:00-03:00'"
        )
    missing = _missing_date(text, ts)
    if missing is not None:
        raise ValueError(
            f"{name} = {text!r} gives {missing}, which pandas fills in on its own (from today's date, or as year "
            "1); write the whole date with a four-digit year, such as '2026-06-21 00:00'"
        )
    held = _held_fraction_ns(ts)
    if fractions and held != int(fractions[-1][:9].ljust(9, "0")):  # the last one is the seconds
        raise ValueError(
            f"{name} = {text!r} gives the seconds fraction {fractions[-1]!r}, which pandas does not hold "
            f"exactly (it keeps {held:09d} ns); write it as an ISO 8601 date-time with a '.' "
            "before the fraction"
        )
    return ts


def calendar_time(start_time: Any, name: str = "start_time") -> pd.Timestamp:
    """``start_time`` as a checked :class:`pandas.Timestamp` (the first check of :func:`local_midnight`).

    This is the one place a ``start_time`` is read: the midnight check, the
    comparison of two clocks, the day of year and the devices handed to
    TMHP all use the Timestamp it returns.  A string may be in any format
    pandas reads, with a four-digit year and the whole date (only ``YYYY``
    and ``YYYY-MM`` may leave a part out), a time zone only as ``Z``,
    ``UTC`` or a numeric offset, and a resolution of one nanosecond
    (:func:`_parse_text`); a :class:`numpy.datetime64` of any unit is read
    exactly, a multiplied one such as ``15m`` included
    (:func:`_exact_datetime64`).  Neither the time of day nor the time zone is
    checked here: whether it is local standard midnight depends on the
    site's ``utc_offset_h`` (:func:`local_midnight`).

    Raises
    ------
    ValueError
        If ``start_time`` is a number (Python or NumPy, Boolean and
        :class:`numpy.timedelta64` included: :class:`pandas.Timestamp` would
        read it as nanoseconds after 1970), a datetime64 or string the rules
        above reject, or another value :class:`pandas.Timestamp` cannot read
        as a time (the message names ``name`` and shows the value).
    """
    if isinstance(start_time, (numbers.Number, np.bool_)):
        # pandas reads a number as nanoseconds after 1970: a count is not a calendar time.
        raise ValueError(f"{name} must be a calendar time (e.g. '2026-06-01 00:00'), got {start_time!r}")
    if isinstance(start_time, str):
        ts = _parse_text(start_time, name)
    else:
        value = _exact_datetime64(start_time, name) if isinstance(start_time, np.datetime64) else start_time
        try:
            ts = pd.Timestamp(value)
        except (TypeError, ValueError, OverflowError) as err:
            if isinstance(start_time, np.datetime64):
                raise ValueError(f"{name} = {start_time!r} lies outside the range pandas.Timestamp holds") from err
            raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {start_time!r}") from err
    if ts is pd.NaT:
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {start_time!r}")
    return ts


def local_midnight(start_time: Any, utc_offset_h: float | None, name: str = "start_time") -> pd.Timestamp:
    """``start_time`` as a naive local standard time at ``utc_offset_h``, checked to be midnight.

    A naive ``start_time`` is local standard time already; a timezone-aware
    one is converted to UTC and shifted by ``utc_offset_h``, as TMHP reads it
    for the day of year (``tmhp.weather.start_day_of_year``), so the time
    zone's daylight saving does not move it: 00:00 CEST is 23:00 local
    standard time at ``utc_offset_h = 1``.  ``utc_offset_h = None`` (a model
    given ``start_time`` without ``site``) checks a naive value and rejects an
    aware one, whose local standard time needs the site's offset.

    Why midnight: every schedule of a model counts the hour of day from
    simulation second 0 (``t % 86400``) while the sun is placed from
    ``start_time``; the two agree only when second 0 is local midnight.

    Raises
    ------
    ValueError
        If :func:`calendar_time` rejects ``start_time`` (a number, a
        ``datetime64`` it cannot hold exactly, a string that names its time
        zone or is finer than a nanosecond, or another value that is not a
        calendar time), if it is timezone-aware while ``utc_offset_h`` is
        ``None``, or if its local standard time of day is not exactly
        00:00:00 (the message names ``name`` and shows the value and its
        local time, to the nanosecond).
    """
    return _midnight(calendar_time(start_time, name), start_time, utc_offset_h, name)


def _midnight(ts: pd.Timestamp, start_time: Any, utc_offset_h: float | None, name: str) -> pd.Timestamp:
    """The checked ``ts`` (read from ``start_time``, shown in messages) as :func:`local_midnight` returns it."""
    aware = ts.tzinfo is not None
    try:
        if aware and utc_offset_h is not None:
            ts = ts.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=utc_offset_h)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {start_time!r}") from err
    if aware and utc_offset_h is None:
        raise ValueError(
            f"{name} = {start_time!r} carries a time zone, and its local standard time is read at the site's "
            "utc_offset_h: give the model site= as well, or pass a naive local standard time"
        )
    if ts != ts.normalize():
        at = "local standard time" if utc_offset_h is None else f"at utc_offset_h = {utc_offset_h:g} h"
        raise ValueError(
            f"{name} must be local standard midnight (00:00:00 {at}), got "
            f"{start_time!r}, which is {ts.isoformat().split('T', 1)[1]} local standard time: every schedule (service-water "
            "draws, heat-source and collector operating windows) counts the hour of day from simulation second 0 "
            "as local midnight, while the sun is placed from start_time; start the run at midnight and shift the "
            "schedules instead"
        )
    return ts


def _day_of_year(name: str, start_time: Any, utc_offset_h: float) -> tuple[pd.Timestamp, float]:
    """``(checked Timestamp, fractional day of year)`` of ``start_time`` at ``utc_offset_h`` (TMHP's clock).

    ``start_time`` must be local standard midnight (:func:`local_midnight`),
    so the day of year is a whole number.  TMHP reads the checked
    Timestamp (:func:`calendar_time`), never the value as given.

    Raises
    ------
    ValueError
        If ``start_time`` is not a time :class:`pandas.Timestamp` can read, or
        is not local standard midnight.
    """
    ts = calendar_time(start_time, name)
    _midnight(ts, start_time, utc_offset_h, name)
    try:
        doy = start_day_of_year(ts, utc_offset_h)
    except (TypeError, ValueError, OverflowError) as err:
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {start_time!r}") from err
    if not math.isfinite(doy):
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {start_time!r}")
    return ts, doy


#: Default of :meth:`SolarClock.place`'s ``given_start_time``: show the device's ``start_time`` as stored.
_AS_STORED: Any = object()


@dataclass(frozen=True)
class SolarClock:
    """A checked ``(site, start_time)`` pair; it places the devices of one model.

    Build it with :meth:`require`.  ``start_time`` is the value as given
    (shown in messages), ``timestamp`` the checked
    :class:`pandas.Timestamp` every comparison and every placed device uses
    (:func:`calendar_time`), and ``day_of_year`` TMHP's fractional day of
    year of simulation second 0.
    """

    site: Site
    start_time: Any
    day_of_year: float
    timestamp: pd.Timestamp

    @classmethod
    def require(cls, site: Any, start_time: Any, what: str) -> SolarClock:
        """Check the model's ``site`` and ``start_time`` for ``what`` (the device the model evaluates).

        Raises
        ------
        MissingSolarClockError
            If ``site`` or ``start_time`` is ``None`` (the message names the
            missing input and ``what``).
        TypeError
            If ``site`` is not a :class:`Site`.
        ValueError
            If ``start_time`` is not a calendar time or not local standard
            midnight at the site's ``utc_offset_h`` (:func:`local_midnight`).
        """
        missing = [name for name, value in (("site", site), ("start_time", start_time)) if value is None]
        if missing:
            raise MissingSolarClockError(
                f"{what} needs the model's {' and '.join(missing)}: the sun position is computed from the site "
                "and the calendar time of simulation second 0. Pass site=Site(latitude, longitude, utc_offset_h) "
                "and start_time (e.g. '2026-06-01 00:00') to the model; there is no default."
            )
        if not isinstance(site, Site):
            raise TypeError(f"site must be an enex_analysis.solar_site.Site, got {type(site).__name__}")
        timestamp, day_of_year = _day_of_year("start_time", start_time, site.utc_offset_h)
        return cls(site, start_time, day_of_year, timestamp)

    def place(self, device: Any, name: str, given_start_time: Any = _AS_STORED) -> Any:
        """A copy of the TMHP collector or PV array ``device`` at this site and clock.

        The copy is a shallow copy (a subclass keeps its own attributes) whose
        site is set, whose ``start_time`` is the model's checked
        :attr:`timestamp`, and whose TMHP checks are run again.  The device
        itself is not changed.  The device's own ``start_time`` is read with
        :func:`calendar_time`; ``given_start_time``, when passed, is the value
        the caller gave for it, shown in messages instead (a checked copy
        carries its Timestamp, :func:`~enex_analysis.dynamic_context.check_live_collector`).

        Raises
        ------
        ValueError
            If the device's own ``latitude``, ``longitude`` or ``utc_offset_h``
            is not a real number, or, compared as its Python float (so a NumPy
            ``float16`` value is not compared at its own precision), differs
            from TMHP's default and from the site, or its own
            ``start_time`` is set to another instant (both are read in the
            site's local standard time, so ``'2026-06-20 15:00+00:00'`` and
            ``'2026-06-21 00:00'`` agree at UTC+9; the message names the field
            and ``name``); or for a value TMHP rejects.
        """
        from .dynamic_context import real_number  # imported here: dynamic_context imports this module

        defaults = {f.name: f.default for f in dataclasses.fields(device)}
        for field in SITE_FIELDS:
            given, wanted = getattr(device, field), getattr(self.site, field)
            # Compared as the checked Python float: np.float16(127.0) equals TMHP's default 126.98 at
            # float16 precision, which would let a non-default device site pass unchecked.
            own = real_number(f"{name} {field}", given)
            if own != float(defaults[field]) and own != wanted:
                raise ValueError(
                    f"{name} {field} = {given!r} differs from the model's site.{field} = {wanted!r}; "
                    "give the site once, as the model's site"
                )
        own_start = getattr(device, "start_time", None)
        if own_start is not None:
            shown = own_start if given_start_time is _AS_STORED else given_start_time
            offset = self.site.utc_offset_h
            field = f"{name} start_time"
            # Both read in the site's local standard time (full calendar timestamps, year included).
            own_local = _midnight(calendar_time(own_start, field), shown, offset, field)
            if own_local != _midnight(self.timestamp, self.start_time, offset, "start_time"):
                raise ValueError(
                    f"{name} start_time = {shown!r} differs from the model's start_time = {self.start_time!r}; "
                    "give the clock once, as the model's start_time"
                )
        placed = copy.copy(device)
        for field in SITE_FIELDS:
            setattr(placed, field, getattr(self.site, field))
        placed.start_time = self.timestamp
        placed.__post_init__()
        return placed


class BeamLog:
    """The steps of a run in which a device's beam was dropped below the horizon."""

    def __init__(self, device: str) -> None:
        """Start an empty log for ``device`` (its name in the warning)."""
        self.device = device
        self.times: list[float] = []
        self._last: tuple[tuple, dict] | None = None

    def reset(self) -> None:
        """Forget the previous run."""
        self.times = []
        self._last = None

    def plane(self, placed: Any, I_DN: float, I_dH: float, time_s: float, dt_s: float) -> dict:
        """TMHP ``plane_irradiance`` of the step ``[time_s, time_s + dt_s)``, logging a dropped beam once per step.

        The pieces of a split step ask for the same step: the plane is
        evaluated once and reused (the same ``dict``), so the step is logged
        once, at its start time, when the sun is below the horizon for the
        whole step (TMHP's condition).  TMHP's own per-step warning is
        replaced by the run's summary (:meth:`warn`): it would be shown once
        per process at most, whatever the number of steps and runs.
        """
        key = (id(placed), I_DN, I_dH, time_s, dt_s)
        if self._last is not None and self._last[0] == key:
            return self._last[1]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=_TMHP_BEAM_MESSAGE, category=UserWarning)
            plane: dict = placed.plane_irradiance(I_DN, I_dH, time_s, dt_s)
        if I_DN > BEAM_BELOW_HORIZON_W_M2 and plane["zenith"] >= 90.0:
            self.times.append(float(time_s))
        self._last = (key, plane)
        return plane

    def warn(self, stacklevel: int = 2) -> None:
        """Warn once if the run dropped a beam (:class:`BeamBelowHorizonWarning`)."""
        if not self.times:
            return
        warnings.warn(
            f"{self.device}: direct-normal irradiance above {BEAM_BELOW_HORIZON_W_M2:g} W/m2 arrived while the sun "
            f"was below the horizon in {len(self.times)} step(s), the first starting at {self.times[0]:g} s; "
            "the beam was dropped there. Check the model's site and start_time against the irradiance schedule.",
            BeamBelowHorizonWarning,
            stacklevel=stacklevel + 1,
        )
