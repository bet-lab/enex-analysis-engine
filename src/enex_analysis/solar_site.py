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
    (``"2026-06-01"``), a :class:`datetime.datetime`, :class:`datetime.date`,
    :class:`pandas.Timestamp` or :class:`numpy.datetime64` (any other type is
    a ``ValueError``); a timezone-aware value is converted to
    ``utc_offset_h``, as TMHP reads it for the day of year.  A string is
    read with this module's own grammar, in one of these forms
    (:data:`START_TIME_FORMS`):

    * a date ``YYYY-MM-DD``, ``YYYYMMDD``, ``YYYY/MM/DD``, ``YYYY.MM.DD``,
      ``D.M.YYYY`` (a day and month of one or two digits), ``21 Jun 2026``,
      ``21-Jun-2026`` or ``June 21, 2026`` (a four-digit year; English
      month names, full or three-letter, and an ordinal day such as
      ``21st``; an optional leading weekday, which must fit the date);
      ``YYYY`` or ``YYYY-MM`` alone is the first day;
    * an optional time before or after it, joined by a space or ``, ``: a
      24-hour ``HH:MM[:SS[.f]]`` or ``HHMM[SS[.f]]``, whose fraction ``f``
      has 1 to 9 digits after ``.`` or ``,``, or a 12-hour
      ``h[:MM[:SS]] AM``/``PM``; ``T`` joins only an ISO date
      (``YYYY-MM-DD`` or ``YYYYMMDD``) to a 24-hour time;
    * an optional zone right after the time: ``Z``, ``UTC``, ``GMT`` or a
      signed offset ``±HH:MM``, ``±HHMM`` or ``±HH``.

    Any other string is a ``ValueError`` that lists the forms and names the
    common near misses (a zone name with an offset, a two-digit year, a
    slashed date that is not year first, a space inside a date, a date
    without its year or day, ``YYYY`` or ``YYYY-MM`` with a time or zone,
    a zone without a time), each only where it is sure to hold of the string;
    any other is said to be in none of the forms.  A ``datetime64`` of any
    unit is read exactly, a multiplied one such as ``15m`` included, which
    is held in the finest resolution that keeps it exact (``2262-04-12`` in
    ``1000ns``, beyond the nanosecond range, in microseconds;
    :func:`calendar_time`).  It must
    be local standard midnight: 00:00:00 exactly at ``utc_offset_h``
    (``ValueError`` otherwise).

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
import datetime
import math
import numbers
import re
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .tmhp.weather import start_day_of_year

__all__ = [
    "START_TIME_FORMS",
    "BeamBelowHorizonWarning",
    "MissingSolarClockError",
    "Site",
    "SolarClock",
    "local_midnight",
]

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
        raise ValueError(f"site {name} must be finite and in [{low:g}, {high:g}], got {_shown(value)}")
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

#: Attoseconds in one of each NumPy datetime64 unit of fixed length (years and months are counted on the calendar).
_ATTOSECONDS: dict[str, int] = {
    "W": 7 * 86_400 * 10**18,
    "D": 86_400 * 10**18,
    "h": 3_600 * 10**18,
    "m": 60 * 10**18,
    "s": 10**18,
    "ms": 10**15,
    "us": 10**12,
    "ns": 10**9,
    "ps": 10**6,
    "fs": 10**3,
    "as": 1,
}

#: The resolutions a pandas.Timestamp holds, finest first, with their nanoseconds.
_RESOLUTIONS: dict[str, int] = {"ns": 1, "us": 10**3, "ms": 10**6, "s": 10**9}

#: The int64 count NumPy reserves for NaT.
_NAT_COUNT = -(2**63)

#: Why a value with nanoseconds is rejected outside the nanosecond range (a string's reason and a datetime64's).
_NANOSECOND_RANGE = (
    "gives nanoseconds and lies outside 1677-09-21 to 2262-04-11, the range a nanosecond pandas.Timestamp holds "
    "(a coarser resolution, which reaches further, would drop them)"
)


def _stored(value: np.datetime64) -> tuple[int, str, int]:
    """``(count, unit, multiplier)`` of a ``datetime64`` as NumPy stores it: the int64 count of ``multiplier`` units."""
    unit, multiplier = np.datetime_data(value.dtype)
    return int(np.array(value).view(np.int64)[()]), unit, multiplier


def _days_from_civil(year: int, month: int) -> int:
    """Days from 1970-01-01 to the first of ``month`` in ``year`` (proleptic Gregorian), for any Python integer year."""
    year -= month <= 2
    era, year_of_era = divmod(year, 400)
    day_of_year = (153 * (month + (-3 if month > 2 else 9)) + 2) // 5
    return era * 146_097 + year_of_era * 365 + year_of_era // 4 - year_of_era // 100 + day_of_year - 719_468


def _attoseconds(count: int, unit: str) -> int:
    """The instant ``count`` units of ``unit`` after 1970-01-01 name, in attoseconds, as an exact Python integer."""
    if unit == "Y":
        return _days_from_civil(1970 + count, 1) * _ATTOSECONDS["D"]
    if unit == "M":
        year, month = divmod(count, 12)
        return _days_from_civil(1970 + year, month + 1) * _ATTOSECONDS["D"]
    return count * _ATTOSECONDS[unit]


def _shown(value: Any) -> str:
    """``value`` for an error message, never raising.

    A ``datetime64`` NumPy cannot write safely is shown as it is stored,
    ``np.datetime64(<count>, '<unit>')``: one in a multiplied unit (NumPy
    writes it through its base unit, which can overflow for a valid value,
    ``2026-06-21`` in ``1000ps``), one without a unit (NumPy refuses to
    write it), and one whose instant lies beyond int64 seconds (NumPy wraps
    it, writing a year count of ``2**63 - 1`` as a negative year).  Any
    other value is written by
    :func:`~enex_analysis.tdma._shown`, which describes one it cannot write,
    such as an integer beyond Python's digit limit, instead of raising.  The
    type checks are guarded too: ``isinstance`` on an expired
    :func:`weakref.proxy` raises ``ReferenceError``.
    """
    from .tdma import _shown as written  # imported here: the formatter of every named error of the package

    text: str = written(value)
    try:
        if not isinstance(value, np.datetime64) or np.isnat(value):
            return text
        count, unit, multiplier = _stored(value)
        if unit not in _PANDAS_UNIT:
            return f"np.datetime64({count}) without a unit (dtype {value.dtype})"
        if multiplier == 1 and _NAT_COUNT < _attoseconds(count, unit) // 10**18 < 2**63:
            return text
        return f"np.datetime64({count}, '{'' if multiplier == 1 else multiplier}{unit}')"
    except Exception:
        return text


class _Rejected(Exception):  # noqa: N818 - a rejection, not an error of this module
    """A start_time reader's own named rejection, which :func:`calendar_time` raises as a ``ValueError``.

    Its own class tells the readers' rejections apart from any other
    exception raised inside them, which :func:`calendar_time` wraps in its
    named error instead of passing it on.
    """


def _exact_datetime64(value: np.datetime64, name: str) -> pd.Timestamp:
    """The :class:`pandas.Timestamp` of ``value``, read exactly from its stored count (a multiplier such as ``15m`` included).

    pandas rejects a multiplied unit (``2026-06-21`` in ``15m``: "units
    containing a multiplier are not supported") and drops what lies below a
    nanosecond (one picosecond after midnight is midnight to it).  The
    stored count times the unit multiplier is therefore turned into its
    instant with Python integer arithmetic, years and months on the
    calendar, and never through an int64 of another unit.  The Timestamp is
    built in the resolution pandas holds for the unit itself
    (:data:`_PANDAS_UNIT`) for a plain unit and, for a multiplied one, in
    the finest of nanoseconds, microseconds, milliseconds and seconds that
    holds the instant exactly within int64: ``2262-04-12`` in ``1000ns``,
    beyond the nanosecond range, is read in microseconds.

    Raises
    ------
    _Rejected
        If ``value`` is NaT, has no unit, is finer than one nanosecond, or
        lies outside the range every resolution that holds it exactly can
        reach (the message names ``name`` and says why).
    """
    if np.isnat(value):
        raise _Rejected(f"{name} must be a calendar time, got {_shown(value)} (NaT, not a time)")
    count, unit, multiplier = _stored(value)
    if unit not in _PANDAS_UNIT:
        raise _Rejected(f"{name} must be a calendar time, got {_shown(value)}")
    shown = _shown(value)
    nanoseconds, rest = divmod(_attoseconds(count * multiplier, unit), 10**9)
    if rest:
        raise _Rejected(f"{name} = {shown} is finer than one nanosecond, the clock's resolution")
    resolutions = list(_RESOLUTIONS)
    if multiplier == 1:
        resolutions = resolutions[resolutions.index(_PANDAS_UNIT[unit]) :]
    exact = []
    for resolution in resolutions:
        ticks, rest = divmod(nanoseconds, _RESOLUTIONS[resolution])
        if rest:
            break  # a coarser resolution cannot hold it exactly either
        exact.append(resolution)
        if _NAT_COUNT < ticks < 2**63:
            try:
                return pd.Timestamp(np.array(ticks, dtype=np.int64).view(f"datetime64[{resolution}]")[()])
            except (OverflowError, ValueError):
                continue
    if exact == ["ns"]:
        raise _Rejected(f"{name} = {shown} {_NANOSECOND_RANGE}")
    coarsest = {"ns": "nanoseconds", "us": "microseconds", "ms": "milliseconds", "s": "seconds"}[exact[-1]]
    raise _Rejected(f"{name} = {shown} lies outside the range pandas.Timestamp holds, even in {coarsest}")


#: The ``start_time`` string forms, as the error for any other string lists them.
START_TIME_FORMS = (
    "a date as YYYY-MM-DD, YYYYMMDD, YYYY/MM/DD, YYYY.MM.DD, D.M.YYYY (a day and month of one or two digits), "
    "'21 Jun 2026', '21-Jun-2026' or 'June 21, 2026' (English month names, an optional leading weekday; YYYY or "
    "YYYY-MM alone is the first day), optionally with a time before or after it, joined by a space or ', ': a "
    "24-hour HH:MM[:SS[.f]] or HHMM[SS[.f]], whose fraction f has 1 to 9 digits after '.' or ',', or a 12-hour "
    "h[:MM[:SS]] AM/PM; 'T' joins only an ISO date (YYYY-MM-DD or YYYYMMDD) to a 24-hour time; and a zone right "
    "after the time: Z, UTC, GMT or a signed offset ±HH:MM, ±HHMM or ±HH"
)

_MONTH_NAMES = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_WEEKDAY_NAMES = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

#: English month and weekday names, full or three-letter, lower case: month number, weekday as ``date.weekday()``.
_MONTHS = {key: number for number, full in enumerate(_MONTH_NAMES, 1) for key in (full, full[:3])}
_WEEKDAYS = {key: number for number, full in enumerate(_WEEKDAY_NAMES) for key in (full, full[:3])}


def _names(names: Any) -> str:
    """A case-insensitive alternation of ``names``, longest first, that is not part of a longer word."""
    return "(?i:" + "|".join(sorted(names, key=len, reverse=True)) + r")(?![A-Za-z])"


_MONTH = _names(_MONTHS)
_DAY = r"(?P<d>\d{1,2})(?P<ord>(?i:st|nd|rd|th))?"
_YEAR = r"(?P<y>\d{4})"

#: The date forms; the ISO ones may be joined to the time by ``T``.
_ISO_DATES = [rf"{_YEAR}-(?P<m>\d{{2}})-(?P<d>\d{{2}})", rf"{_YEAR}(?P<m>\d{{2}})(?P<d>\d{{2}})"]
_OTHER_DATES = [
    rf"{_YEAR}/(?P<m>\d{{2}})/(?P<d>\d{{2}})",
    rf"{_YEAR}\.(?P<m>\d{{2}})\.(?P<d>\d{{2}})",
    rf"(?P<d>\d{{1,2}})\.(?P<m>\d{{1,2}})\.{_YEAR}",
    rf"{_DAY} (?P<mon>{_MONTH}) {_YEAR}",
    rf"{_DAY}-(?P<mon>{_MONTH})-{_YEAR}",
    rf"(?P<mon>{_MONTH}) {_DAY},? {_YEAR}",
]
_WEEKDAY = rf"(?:(?P<wd>{_names(_WEEKDAYS)}),? )?"
_TIME = (
    r"(?:(?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:[.,](?P<F>\d+))?)?"
    r"|(?P<H_>\d{2})(?P<M_>\d{2})(?:(?P<S_>\d{2})(?:[.,](?P<F_>\d+))?)?)"
)
_TIME_12 = (
    r"(?P<h>\d{1,2})(?::(?P<hM>\d{2})(?::(?P<hS>\d{2}))?)? ?(?P<ap>(?i:am|pm))"
    r"(?=$|[^A-Za-z]|(?i:z|utc|gmt)(?![A-Za-z]))"  # a word may follow only if it is a zone
)
_ZONE = r"(?: ?(?P<zone>(?i:z|utc|gmt)(?![A-Za-z])|(?P<sign>[+-])(?P<zH>\d{2})(?::?(?P<zM>\d{2}))?(?!\d)))?"
_CLOCK = f"(?:{_TIME}|{_TIME_12}){_ZONE}"


def _forms(date: str, iso: bool) -> list[re.Pattern[str]]:
    """The whole-string patterns of one date form: alone, with a time after it, with a time before it."""
    dated = _WEEKDAY + date
    forms = [dated, rf"{dated}(?: |, ){_CLOCK}", rf"{_CLOCK}(?: |, ){dated}"]
    if iso:
        forms.append(rf"{dated}T{_TIME}{_ZONE}")
    # ASCII only: Unicode case folding would let 'ſ' stand for 's' in a month name, and \d take any script's digits.
    return [re.compile(form, re.ASCII) for form in forms]


_GRAMMAR = [form for date in _ISO_DATES for form in _forms(date, True)]
_GRAMMAR += [form for date in _OTHER_DATES for form in _forms(date, False)]

#: ``YYYY`` or ``YYYY-MM`` alone, read as the first day.
_REDUCED_DATE = re.compile(r"(?P<y>\d{4})(?:-(?P<m>\d{2}))?", re.ASCII)


def _plain(pattern: str) -> str:
    """``pattern`` with its named groups unnamed, so that several can stand in one pattern."""
    return re.sub(r"\(\?P<\w+>", "(?:", pattern)


_ANY_DATE = _plain(_WEEKDAY + "(?:" + "|".join(_ISO_DATES + _OTHER_DATES) + ")")
_ANY_CLOCK = _plain(_CLOCK)
_WORDS = _names([*_MONTHS, *_WEEKDAYS, "am", "pm", "z", "utc", "gmt", "st", "nd", "rd", "th"])
_SHORT_YEAR = r"(?:\d{1,3}|\d{5,})"
_SUFFIX = "(?i:st|nd|rd|th)"
_YEAR_OR_MONTH = r"\d{4}(?:-\d{2})?"
_ANY_WEEKDAY = _plain(_names(_WEEKDAYS))
#: The two separators between the parts of a numeric date, at least one with a space beside it.
_SPACED_PARTS = r"(?:(?: [-/.] ?|[-/.] )\d{1,2} ?[-/.] ?|[-/.]\d{1,2}(?: [-/.] ?|[-/.] ))"
#: A zone with no time before it, as it may be mistyped: a name, or a sign with any digits, colons and fraction
#: marks, then perhaps a weekday; and what may join it to the date before it: 'T' (perhaps with a space), a space or
#: a comma.  The full date and the reduced date (YYYY, YYYY-MM) share both.
_ZONE_TAIL = rf"(?:(?i:z|utc|gmt)(?![A-Za-z])|[+-] ?\d[\d:.,]*)(?:,? {_ANY_WEEKDAY})?"
_ZONE_JOIN = r"(?:T ?| |, ?)"
#: A time of day in which no year can hide: one with a colon, or a 12-hour one (an HHMM time may be a year).
_COLON_CLOCK = _plain(rf"(?:\d{{2}}:\d{{2}}(?::\d{{2}}(?:[.,]\d+)?)?|{_TIME_12}){_ZONE}")
#: Where a word starts: the letter after a 'T' joined to a digit (the ISO separator, no part of the word), or the
#: first letter of a run that is not such a 'T'.
_WORD_START = r"(?:(?<=\d)[Tt]|(?<![A-Za-z])(?!(?<=\d)[Tt]))"

#: Common near misses and the reason each is given, tried in this order when the string is in no form: a pattern
#: of ``"search"`` may stand anywhere in the string, one of ``"full"`` must be the whole of it.  A pattern matches
#: only strings its reason is true of; where it cannot be sure (a lone 'T' is the ISO separator, never a zone name
#: or a stray word; an HHMM time may be the year), the string falls through to "is not in any of the accepted
#: forms", whose advice cannot send the user back to the same input.
_NEAR_MISSES = [
    ("full", "", "is empty"),
    (
        "full",
        rf"(?:{_ANY_CLOCK}(?: |, ))?{_ANY_DATE}{_ZONE_JOIN}?{_ZONE_TAIL}",
        "gives a time zone that does not follow a time of day; write the zone right after the time, such as "
        "'2026-06-21 00:00-03:00'",
    ),
    (
        "search",
        rf"(?<![\w.,:/-])(?:\d{{4}}{_SPACED_PARTS}\d{{1,2}}|\d{{1,2}}{_SPACED_PARTS}\d{{4}}"
        rf"|\d{{1,2}}{_SUFFIX}?(?: - ?| ?- ){_MONTH}(?: - ?| ?- )\d{{4}})(?![\d:])",
        "puts a space beside a separator inside its date; write the date without one, such as '2026-06-21'",
    ),
    (
        "full",
        rf"{_YEAR_OR_MONTH}(?:T ?(?:{_ANY_CLOCK}|{_ZONE_TAIL})?|(?: |, ?){_ANY_CLOCK})"
        rf"|\d{{4}}-\d{{2}}(?!-){_ZONE_JOIN}?{_ZONE_TAIL}",
        "gives YYYY or YYYY-MM with a time or a zone: YYYY and YYYY-MM stand alone only (as the first day), and a "
        "time or zone needs the whole date, such as '2026-06-21 00:00'",
    ),
    (
        "search",
        rf"{_WORD_START}(?!{_plain(_MONTH)}|{_ANY_WEEKDAY}|(?i:am|pm)(?![A-Za-z]))(?:[A-Za-z]{{2,}}|[Zz]) ?[+-]\d",
        "gives a zone name followed by an offset, whose sign is ambiguous (pandas reads 'UTC+03:00' with the "
        "POSIX sign, as UTC-3); write the offset alone, such as '+03:00'",
    ),
    (
        "search",
        rf"(?:(?<=\d)[Tt]|(?<![A-Za-z_/])(?!(?<=\d)[Tt]))(?!{_WORDS}|(?i:am|pm)(?i:z|utc|gmt)(?![A-Za-z]))"
        r"(?:[A-Z]{2,5}|[A-Z][A-Za-z_]+(?:/[A-Z][A-Za-z_]+)+)"
        r"(?![A-Za-z_/])",
        "names a time zone, which is not a fixed offset; write the zone as Z, UTC, GMT or an offset such as '+09:00'",
    ),
    (
        "search",
        rf"(?<![\d.,:])(?:{_SHORT_YEAR}[-/.]\d{{1,2}}[-/.]\d{{1,2}}|\d{{1,2}}[-/.]\d{{1,2}}[-/.]{_SHORT_YEAR})"
        rf"(?![\d.:])|(?<![\d.,:])(?:\d{{1,2}}{_SUFFIX}?[ -]{_MONTH}[ -]|{_MONTH} \d{{1,2}}{_SUFFIX}?,? )"
        rf"{_SHORT_YEAR}(?![\d:/.-]|{_SUFFIX}| \d{{4}}(?!\d))",
        "gives a year that does not have four digits; write the year with four digits",
    ),
    (
        "search",
        r"(?<![\d/])\d{1,2}/\d{1,2}/\d{4}(?![\d/])",
        "gives a slashed date that is not year first, whose day and month order is ambiguous; write YYYY/MM/DD",
    ),
    (
        "search",
        rf"(?<![\d.,:])\d{{1,2}}{_SUFFIX}?(?:-{_MONTH} | {_MONTH}-)\d{{4}}(?!\d)",
        "joins its day, month name and year with both a space and '-'; write '21 Jun 2026' or '21-Jun-2026'",
    ),
    (
        "full",
        _ANY_CLOCK,
        "gives no date; write the whole date with a four-digit year, such as '2026-06-21 00:00'",
    ),
    (
        "full",
        rf"(?:{_COLON_CLOCK}(?: |, ))?{_plain(_WEEKDAY)}(?:\d{{1,2}}{_SUFFIX}?[ -]{_MONTH}"
        rf"|{_MONTH} \d{{1,2}}{_SUFFIX}?|\d{{1,2}}[-./]\d{{1,2}})(?:(?: |, ){_COLON_CLOCK})?",
        "gives no year; write the whole date with a four-digit year, such as '2026-06-21 00:00'",
    ),
    (
        "full",
        rf"(?:{_ANY_CLOCK}(?: |, ))?(?:{_MONTH},? ?\d{{4}}|\d{{4}}(?:[-/. ]?(?:\d{{1,2}}|{_MONTH}))?)"
        rf"(?:(?: |, |T){_ANY_CLOCK})?",
        "gives no day (only YYYY or YYYY-MM alone may leave it out, as the first); write the whole date, such as "
        "'2026-06-21 00:00'",
    ),
    (
        "full",
        rf"{_COLON_CLOCK}(?: |, )(?:{_MONTH}|\d{{1,2}}{_SUFFIX}?)|(?:{_MONTH}|\d{{1,2}}{_SUFFIX}?)(?: |, ){_COLON_CLOCK}",
        "gives no year; write the whole date with a four-digit year, such as '2026-06-21 00:00'",
    ),
    (
        "search",
        rf"(?<![A-Za-z])(?![Tt](?![A-Za-z])|(?<=\d)[Tt]{_WORDS}|{_WORDS}|(?i:am|pm)(?i:z|utc|gmt)(?![A-Za-z]))[A-Za-z]+",
        "gives words that are no part of a date, time or zone",
    ),
]
_NEAR_MISS_PATTERNS = [(mode, re.compile(pattern, re.ASCII), reason) for mode, pattern, reason in _NEAR_MISSES]

_ORDINAL = {1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd", 31: "st"}


def _string_error(name: str, text: str, reason: str) -> _Rejected:
    """The error for the ``start_time`` string ``text``, with ``reason`` and the accepted forms.

    ``text`` is shown by :func:`_shown`: a ``str`` subclass whose ``__repr__``
    raises still gives this error.
    """
    return _Rejected(f"{name} = {_shown(text)} {reason}; a start_time string is {START_TIME_FORMS}")


def _parse_text(text: str, name: str) -> pd.Timestamp:
    """The :class:`pandas.Timestamp` a ``start_time`` string names, read with this module's own grammar.

    The string must be one of :data:`START_TIME_FORMS`, after leading and
    trailing whitespace is dropped and every run of inner whitespace is read
    as one space.  The Timestamp is built from the fields read (year to
    nanosecond, and a :class:`datetime.timezone` for a zone), never by
    pandas or the host's time zone, so it is the same on every host.

    Raises
    ------
    _Rejected
        For any other string (the message names ``name``, shows the value,
        lists the accepted forms and, for a common near miss such as a
        zone name with an offset, a two-digit year or a date left without
        its year, says why), for a date that is not in the calendar, a time
        of day past 23:59:59, an offset of 24 h or more, a seconds fraction
        of more than nine digits, an ordinal suffix that does not fit the
        day, or a weekday that is not that of the date.
    """
    spaced = " ".join(str.__str__(text).split())  # read as an exact str: a subclass's own methods are not called
    reduced = _REDUCED_DATE.fullmatch(spaced)
    found = reduced or next((m for form in _GRAMMAR if (m := form.fullmatch(spaced))), None)
    if found is None:
        reason = next(
            (
                reason
                for mode, pattern, reason in _NEAR_MISS_PATTERNS
                if (pattern.search(spaced) if mode == "search" else pattern.fullmatch(spaced))
            ),
            "is not in any of the accepted forms",
        )
        raise _string_error(name, text, reason)
    field = found.groupdict()
    year = int(field["y"])
    month = _MONTHS[field["mon"].lower()] if field.get("mon") else int(field.get("m") or 1)
    day = int(field.get("d") or 1)
    try:
        date = datetime.date(year, month, day)
    except ValueError:
        raise _string_error(
            name, text, f"gives year {year}, month {month}, day {day}, which is no calendar date"
        ) from None
    suffix = (field.get("ord") or "").lower()
    if suffix and suffix != _ORDINAL.get(day, "th"):
        raise _string_error(name, text, f"gives the day {day} the ordinal suffix {field['ord']!r}")
    weekday = field.get("wd")
    if weekday and _WEEKDAYS[weekday.lower()] != date.weekday():
        raise _string_error(
            name, text, f"names a {weekday!r}, while {date.isoformat()} is a {_WEEKDAY_NAMES[date.weekday()].title()}"
        )
    if field.get("h"):
        hour, minute, second, fraction = int(field["h"]), field["hM"], field["hS"], ""
        if not 1 <= hour <= 12:
            raise _string_error(name, text, f"gives the 12-hour clock hour {hour}, which must be 1 to 12")
        hour = hour % 12 + (12 if field["ap"].lower() == "pm" else 0)
    else:
        hour = int(field.get("H") or field.get("H_") or 0)
        minute, second = field.get("M") or field.get("M_"), field.get("S") or field.get("S_")
        fraction = field.get("F") or field.get("F_") or ""
    minute, second = int(minute or 0), int(second or 0)
    if hour > 23 or minute > 59 or second > 59:
        raise _string_error(name, text, "gives a time of day past 23:59:59")
    if len(fraction) > 9:
        raise _string_error(name, text, "gives a seconds fraction of more than nine digits, finer than one nanosecond")
    nanoseconds = int(fraction.ljust(9, "0")) if fraction else 0
    zone = None
    if field.get("zone"):
        zone = datetime.UTC
        if field["sign"]:
            hours, minutes = int(field["zH"]), int(field["zM"] or 0)
            if hours > 23 or minutes > 59:
                raise _string_error(name, text, "gives an offset of 24 h or more, or past 59 minutes")
            sign = -1 if field["sign"] == "-" else 1
            zone = datetime.timezone(sign * datetime.timedelta(hours=hours, minutes=minutes))
    try:
        return pd.Timestamp(
            year=year,
            month=month,
            day=day,
            hour=hour,
            minute=minute,
            second=second,
            microsecond=nanoseconds // 1000,
            nanosecond=nanoseconds % 1000,
            tz=zone,
        )
    except (OverflowError, ValueError) as err:  # a nanosecond outside 1677-2262, pandas' nanosecond range
        raise _string_error(name, text, _NANOSECOND_RANGE) from err


#: The types :func:`calendar_time` reads, as its error for any other type names them.
_CALENDAR_TYPES = (
    "a calendar time: a str, datetime.datetime, datetime.date, numpy.datetime64 or pandas.Timestamp "
    "(e.g. '2026-06-01 00:00')"
)


def calendar_time(start_time: Any, name: str = "start_time") -> pd.Timestamp:
    """``start_time`` as a checked :class:`pandas.Timestamp` (the first check of :func:`local_midnight`).

    This is the one place a ``start_time`` is read: the midnight check, the
    comparison of two clocks, the day of year and the devices handed to
    TMHP all use the Timestamp it returns.  A string must be in one of
    :data:`START_TIME_FORMS` and is read with this module's own grammar
    (:func:`_parse_text`); a :class:`numpy.datetime64` of any unit is read
    exactly, a multiplied one such as ``15m`` included
    (:func:`_exact_datetime64`); a :class:`datetime.datetime` (a
    :class:`pandas.Timestamp` included) or :class:`datetime.date` is read by
    :class:`pandas.Timestamp`.  Subclasses of these types are read as them:
    the string and datetime64 readers are handed an exact ``str`` or
    ``numpy.datetime64`` copy, so no method of a subclass runs inside them.
    Their own rejections (:class:`_Rejected`) are raised as this
    ``ValueError`` with their message; any other exception raised inside
    them, a ``ValueError`` included, is wrapped in the named error below.
    Any other type, such as a NumPy array (0-d or of objects), a list or a
    :func:`weakref.proxy`, is rejected before pandas sees it.  Neither the
    time of day nor the time zone is checked here: whether it is local
    standard midnight depends on the site's ``utc_offset_h``
    (:func:`local_midnight`).

    Raises
    ------
    ValueError
        If ``start_time`` is a number (Python or NumPy, Boolean and
        :class:`numpy.timedelta64` included: :class:`pandas.Timestamp` would
        read it as nanoseconds after 1970), of any type other than those
        above, a datetime64 or string the rules above reject, or a date
        :class:`pandas.Timestamp` cannot read as a time (the message names
        ``name`` and shows the value).  An exception raised while the value
        is inspected or converted becomes this error, chained from it.
    """
    try:
        number = isinstance(start_time, (numbers.Number, np.bool_))
        text = isinstance(start_time, str)
        stamp = isinstance(start_time, np.datetime64)
        date = isinstance(start_time, datetime.date)  # datetime.datetime and pandas.Timestamp included
    except Exception as err:  # an expired weakref.proxy raises ReferenceError
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}") from err
    if number:
        # pandas reads a number as nanoseconds after 1970: a count is not a calendar time.
        raise ValueError(f"{name} must be a calendar time (e.g. '2026-06-01 00:00'), got {_shown(start_time)}")
    if not (text or stamp or date):
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}")
    try:  # the readers see an exact str or numpy.datetime64 copy: no method of a subclass runs inside them
        exact = str.__str__(start_time) if text else np.array(start_time)[()] if stamp else None
    except Exception as err:
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}") from err
    try:
        if text:
            return _parse_text(exact, name)
        if stamp:
            return _exact_datetime64(exact, name)
        ts = pd.Timestamp(start_time)
    except _Rejected as err:  # a reader's own rejection, raised where and as it chained
        raise ValueError(*err.args).with_traceback(err.__traceback__) from err.__cause__
    except Exception as err:  # anything else raised while the value is read, a ValueError included
        reader = "this module" if text or stamp else "pandas.Timestamp"
        raise ValueError(f"{name} must be a calendar time {reader} can read, got {_shown(start_time)}") from err
    if ts is pd.NaT:
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {_shown(start_time)}")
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
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {_shown(start_time)}") from err
    if aware and utc_offset_h is None:
        raise ValueError(
            f"{name} = {_shown(start_time)} carries a time zone, and its local standard time is read at the site's "
            "utc_offset_h: give the model site= as well, or pass a naive local standard time"
        )
    if (ts.hour, ts.minute, ts.second, ts.microsecond, ts.nanosecond) != (0, 0, 0, 0, 0):
        at = "local standard time" if utc_offset_h is None else f"at utc_offset_h = {utc_offset_h:g} h"
        raise ValueError(
            f"{name} must be local standard midnight (00:00:00 {at}), got {_shown(start_time)}, which is "
            f"{ts.isoformat().split('T', 1)[1]} local standard time: every schedule (service-water draws, heat-source "
            "and collector operating windows) counts the hour of day from simulation second 0 as local midnight, "
            "while the sun is placed from start_time; start the run at midnight and shift the schedules instead"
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
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {_shown(start_time)}") from err
    if not math.isfinite(doy):
        raise ValueError(f"{name} must be a calendar time pandas.Timestamp can read, got {_shown(start_time)}")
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
                    f"{name} {field} = {_shown(given)} differs from the model's site.{field} = {wanted!r}; "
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
                    f"{name} start_time = {_shown(shown)} differs from the model's start_time = "
                    f"{_shown(self.start_time)}; give the clock once, as the model's start_time"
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
