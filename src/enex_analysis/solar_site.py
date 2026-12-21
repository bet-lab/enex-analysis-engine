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

    Any other string is a ``ValueError`` that lists the forms.  It says why
    only where that is certain: a string in a form whose fields do not
    hold (a date not in the calendar; an hour out of 0-23, or 1-12 on a
    12-hour clock, a minute or a second out of 0-59, each named; a
    fraction of more than nine digits; an offset hour out of 0-23 or
    minute out of 0-59; a weekday or ordinal suffix that does not fit the
    date; nanoseconds outside 1677-2262), an empty string, or a whole
    string of one of four shapes built from the forms: a slashed date that
    is not year first (``06/21/2026``, perhaps with a time and zone), a time
    written with colons or AM/PM and no date (``00:00``; digits alone, such
    as ``260621``, may be a date), a date and a zone with no time
    (``2026-06-21 -03:00``; a ``-`` offset right after the date may join a
    time, so it needs a space, ``, `` or ``T`` before it) and a date and
    time whose zone is ``Z``, ``UTC`` or ``GMT`` followed by an offset
    (``2026-06-21 00:00 UTC+09:00``).  Any other string is said to be in
    none of the forms.  A ``datetime64`` of any
    unit is read exactly, a multiplied one such as ``15m`` included, which
    is held in the finest resolution that keeps it exact (``2262-04-12`` in
    ``1000ns``, beyond the nanosecond range, in microseconds;
    :func:`calendar_time`).  It must
    be local standard midnight: 00:00:00 exactly at ``utc_offset_h``
    (``ValueError`` otherwise).

There is no default.  ``EB_STC_tank``, ``EB_STC_preheat`` and ``EB_PV_ESS``
take both as required keywords, so leaving one out there is Python's own
``TypeError`` for a missing argument.  Every model then checks the clock in
this order, at construction and at every run: a ``site`` other than ``None``
whose own type is not :class:`Site` or a subclass of it (a
:func:`weakref.proxy` to a ``Site`` included) is a ``TypeError``; then a
given ``start_time`` that is not a calendar time at local standard
midnight, or a timezone-aware one without ``site`` (its local standard time
needs the site's offset), is a ``ValueError``; only then does a model with a
collector or PV array raise :class:`MissingSolarClockError` (a
``TypeError``) for a ``site`` or ``start_time`` that is ``None`` or not
given.  A model without a collector or PV array accepts ``site=None``.
:func:`~enex_analysis.enex_functions.calc_stc_performance` checks its
collector and numbers first, then reports a missing ``site`` or
``start_time`` before checking either.  The step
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

import contextlib
import copy
import dataclasses
import datetime
import math
import numbers
import re
import types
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

#: TMHP's sky models of the diffuse irradiance on a tilted plane (a device's ``sky_model``).
SKY_MODELS: tuple[str, ...] = ("isotropic", "haydavies", "perez")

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


def _check_site(site: Any) -> None:
    """Raise ``TypeError`` unless ``site``'s own type is :class:`Site` or a subclass of it.

    The type is ``type(site)``, never the class the object reports: a
    :func:`weakref.proxy` to a ``Site``, live or expired, is not a ``Site``,
    and neither is an object whose ``__class__`` claims to be one.  Neither
    check nor message runs the object's code (its ``__class__``, or a
    metaclass ``__name__``).  ``None`` is not a ``Site`` either: callers
    that report a missing site check for ``None`` first.
    """
    if not issubclass(type(site), Site):
        from .tdma import _type_name  # imported here: the type names of every named error of the package

        raise TypeError(f"site must be an enex_analysis.solar_site.Site, got {_type_name(type(site))}")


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
    "gives nanoseconds, and pandas cannot hold it at nanosecond resolution, which reaches only from "
    "1677-09-21 00:12:43.145224193 to 2262-04-11 23:47:16.854775807 (a coarser resolution, which reaches further, "
    "would drop them)"
)
#: Added for a string with a nonzero offset: pandas builds the time as written before it applies the offset.
_OFFSET_NEAR_RANGE = (
    "; with an offset, pandas may also refuse a time written past those ends whose UTC instant is within"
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
    failure: Exception | None = None  # pandas' own range error, if it refused a resolution, kept as the cause
    for resolution in resolutions:
        ticks, rest = divmod(nanoseconds, _RESOLUTIONS[resolution])
        if rest:
            break  # a coarser resolution cannot hold it exactly either
        exact.append(resolution)
        if _NAT_COUNT < ticks < 2**63:
            try:
                return pd.Timestamp(np.array(ticks, dtype=np.int64).view(f"datetime64[{resolution}]")[()])
            except (pd.errors.OutOfBoundsDatetime, OverflowError) as err:  # the count fits int64: only the range
                failure = err
    if exact == ["ns"]:
        raise _Rejected(f"{name} = {shown} {_NANOSECOND_RANGE}") from failure
    coarsest = {"ns": "nanoseconds", "us": "microseconds", "ms": "milliseconds", "s": "seconds"}[exact[-1]]
    raise _Rejected(f"{name} = {shown} lies outside the range pandas.Timestamp holds, even in {coarsest}") from failure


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
_COLON_TIME = r"(?P<H>\d{2}):(?P<M>\d{2})(?::(?P<S>\d{2})(?:[.,](?P<F>\d+))?)?"
_TIME = rf"(?:{_COLON_TIME}|(?P<H_>\d{{2}})(?P<M_>\d{{2}})(?:(?P<S_>\d{{2}})(?:[.,](?P<F_>\d+))?)?)"
_TIME_12 = (
    r"(?P<h>\d{1,2})(?::(?P<hM>\d{2})(?::(?P<hS>\d{2}))?)? ?(?P<ap>(?i:am|pm))"
    r"(?=$|[^A-Za-z]|(?i:z|utc|gmt)(?![A-Za-z]))"  # a word may follow only if it is a zone
)
_ZONE_NAME = r"(?i:z|utc|gmt)(?![A-Za-z])"
_OFFSET = r"(?P<sign>[+-])(?P<zH>\d{2})(?::?(?P<zM>\d{2}))?(?!\d)"
_ZONE = rf"(?: ?(?P<zone>{_ZONE_NAME}|{_OFFSET}))?"
_CLOCK = f"(?:{_TIME}|{_TIME_12}){_ZONE}"


def _arranged(date: str, iso: bool, zone: str = _ZONE, alone: bool = True) -> list[str]:
    """The whole-string arrangements of one date form: alone, with a time after it, with a time before it.

    ``zone`` is what may follow the time.  An ISO date (``iso``) may also be
    joined to a 24-hour time by ``T``.  The grammar is these arrangements
    of the date forms; the common mistakes below are the same arrangements
    with one part put in another's place.
    """
    dated = _WEEKDAY + date
    clock = f"(?:{_TIME}|{_TIME_12}){zone}"
    forms = [dated] if alone else []
    forms += [rf"{dated}(?: |, ){clock}", rf"{clock}(?: |, ){dated}"]
    if iso:
        forms.append(rf"{dated}T{_TIME}{zone}")
    return forms


# ASCII only: Unicode case folding would let 'ſ' stand for 's' in a month name, and \d take any script's digits.
_GRAMMAR = [re.compile(form, re.ASCII) for date in _ISO_DATES for form in _arranged(date, True)]
_GRAMMAR += [re.compile(form, re.ASCII) for date in _OTHER_DATES for form in _arranged(date, False)]

#: ``YYYY`` or ``YYYY-MM`` alone, read as the first day.
_REDUCED_DATE = re.compile(r"(?P<y>\d{4})(?:-(?P<m>\d{2}))?", re.ASCII)


def _plain(pattern: str) -> str:
    """``pattern`` with its named groups unnamed, so that several can stand in one pattern."""
    return re.sub(r"\(\?P<\w+>", "(?:", pattern)


def _whole(forms: list[str]) -> re.Pattern[str]:
    """One pattern that matches a string when one of ``forms`` matches the whole of it."""
    return re.compile("|".join(f"(?:{_plain(form)})" for form in forms), re.ASCII)


#: A slashed date that is not year first: D/M/YYYY or M/D/YYYY.
_SLASHED_DATE = rf"\d{{1,2}}/\d{{1,2}}/{_YEAR}"

#: The reasons given to a string in no form, each for one shape of a common mistake, tried in this order.  Each
#: shape is a whole string of the grammar with one part put in another's place, built from the grammar's own date,
#: time and zone patterns, so the reason is true of every string it matches.  Any other string is "not in any of
#: the accepted forms".
_MISTAKES = [
    (re.compile(""), "is empty"),
    (
        _whole(_arranged(_SLASHED_DATE, False)),
        "gives a slashed date that is not year first, a form read as D/M/YYYY in some places and M/D/YYYY in "
        "others; write YYYY/MM/DD",
    ),
    (
        # a time with colons or AM/PM only: digits alone may be a date ('2026Z' a year with a zone, '260621' YYMMDD)
        _whole([rf"(?:{_COLON_TIME}|{_TIME_12}){_ZONE}"]),
        "gives no date; write the whole date with a four-digit year, such as '2026-06-21 00:00'",
    ),
    (
        _whole(
            # nothing between the date and the zone only before a name or '+': a '-' there may join a time
            [rf"{_WEEKDAY}{date}(?:, | |(?=[A-Za-z+]))(?:{_ZONE_NAME}|{_OFFSET})" for date in _ISO_DATES + _OTHER_DATES]
            + [rf"{_WEEKDAY}{date}T(?:{_ZONE_NAME}|{_OFFSET})" for date in _ISO_DATES]
        ),
        "gives a time zone that does not follow a time of day; write the zone right after the time, such as "
        "'2026-06-21 00:00-03:00'",
    ),
    (
        _whole(
            [form for date in _ISO_DATES for form in _arranged(date, True, rf" ?{_ZONE_NAME} ?{_OFFSET}", False)]
            + [form for date in _OTHER_DATES for form in _arranged(date, False, rf" ?{_ZONE_NAME} ?{_OFFSET}", False)]
        ),
        "gives a zone name followed by an offset, whose sign is ambiguous (pandas reads 'UTC+03:00' with the "
        "POSIX sign, as UTC-3); write the offset alone, such as '+03:00'",
    ),
]

#: The reason given to any other string in no form.
_NOT_IN_A_FORM = "is not in any of the accepted forms"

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
        For any other string (the message names ``name``, shows the value
        and lists the accepted forms).  It says why only when that is
        certain: the string is empty, or has one of the shapes of
        :data:`_MISTAKES` (a slashed date that is not year first, a time
        with colons or AM/PM without a date, a zone without a time, a zone
        name with an offset),
        or it is in a form whose fields do not hold: a date that is not in
        the calendar, an hour, minute or second out of its range (named),
        a seconds fraction of more than nine digits, an offset hour out of
        0-23 or minute out of 0-59, an ordinal suffix that does not fit the day, a weekday that
        is not that of the date, or nanoseconds outside 1677-2262.  Any
        other string is said to be in none of the forms.
    """
    spaced = " ".join(str.__str__(text).split())  # read as an exact str: a subclass's own methods are not called
    reduced = _REDUCED_DATE.fullmatch(spaced)
    found = reduced or next((m for form in _GRAMMAR if (m := form.fullmatch(spaced))), None)
    if found is None:
        reason = next((reason for shape, reason in _MISTAKES if shape.fullmatch(spaced)), _NOT_IN_A_FORM)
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
    twelve = bool(field.get("h"))
    if twelve:
        hour, minute, second, fraction = int(field["h"]), field["hM"], field["hS"], ""
    else:
        hour = int(field.get("H") or field.get("H_") or 0)
        minute, second = field.get("M") or field.get("M_"), field.get("S") or field.get("S_")
        fraction = field.get("F") or field.get("F_") or ""
    minute, second = int(minute or 0), int(second or 0)
    for part, value, low, high in [
        ("12-hour clock hour" if twelve else "hour", hour, 1 if twelve else 0, 12 if twelve else 23),
        ("minute", minute, 0, 59),
        ("second", second, 0, 59),
    ]:
        if not low <= value <= high:
            raise _string_error(name, text, f"gives a time whose {part} {value} is not in {low}–{high}")
    if twelve:
        hour = hour % 12 + (12 if field["ap"].lower() == "pm" else 0)
    if len(fraction) > 9:
        raise _string_error(name, text, "gives a seconds fraction of more than nine digits, finer than one nanosecond")
    nanoseconds = int(fraction.ljust(9, "0")) if fraction else 0
    zone = None
    if field.get("zone"):
        zone = datetime.UTC
        if field["sign"]:
            hours, minutes = int(field["zH"]), int(field["zM"] or 0)
            for part, value, high in [("hour", hours, 23), ("minute", minutes, 59)]:
                if value > high:
                    raise _string_error(name, text, f"gives an offset whose {part} {value} is not in 0–{high}")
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
    except pd.errors.OutOfBoundsDatetime as err:  # outside pandas' nanosecond range, as written or in UTC
        shifted = zone is not None and bool(zone.utcoffset(None))
        raise _string_error(name, text, _NANOSECOND_RANGE + (_OFFSET_NEAR_RANGE if shifted else "")) from err


#: The types :func:`calendar_time` reads, as its error for any other type names them.
_CALENDAR_TYPES = (
    "a calendar time: a str, datetime.datetime, datetime.date, numpy.datetime64 or pandas.Timestamp "
    "(e.g. '2026-06-01 00:00')"
)


def calendar_time(start_time: Any, name: str = "start_time") -> pd.Timestamp:
    """``start_time`` as a checked :class:`pandas.Timestamp` (the first check of :func:`local_midnight`).

    This is the one place a ``start_time`` is read: the midnight check, the
    comparison of two clocks, the day of year and the devices handed to
    TMHP all start from the Timestamp it returns, the last three through
    its local standard midnight (:func:`local_midnight`).  A string must be in one of
    :data:`START_TIME_FORMS` and is read with this module's own grammar
    (:func:`_parse_text`); a :class:`numpy.datetime64` of any unit is read
    exactly, a multiplied one such as ``15m`` included
    (:func:`_exact_datetime64`); a :class:`datetime.datetime` (a
    :class:`pandas.Timestamp` included) or :class:`datetime.date` is read by
    :class:`pandas.Timestamp`.  Subclasses of these types are read as them:
    the string and datetime64 readers are handed an exact ``str`` or
    ``numpy.datetime64`` copy, so no method of a subclass runs inside them.
    The type is the value's concrete type, ``type(start_time)``, never the
    class it reports: a :func:`weakref.proxy` to a date, or a wrapper whose
    ``__class__`` claims to be ``numpy.datetime64``, is no read type, and
    the copy must be exactly a ``str`` or ``numpy.datetime64`` before a
    reader sees it.  The readers' own rejections (:class:`_Rejected`) are
    raised as this ``ValueError`` with their message; any other exception
    raised inside them, a ``ValueError`` included, is wrapped in the named
    error below, chained from it: a reader takes only a range failure for
    its own (pandas' ``OutOfBoundsDatetime``, or an ``OverflowError`` from a
    datetime64 count that fits int64).  Any other type, such as a NumPy array (0-d or of objects), a
    list or a :func:`weakref.proxy`, live or expired, is rejected before
    pandas sees it.  Neither the
    time of day nor the time zone is checked here: whether it is local
    standard midnight depends on the site's ``utc_offset_h``
    (:func:`local_midnight`).

    Raises
    ------
    ValueError
        If ``start_time`` is a number (Python or NumPy, Boolean and
        :class:`numpy.timedelta64` included: a count is no calendar time, and
        :class:`pandas.Timestamp` would read an integer as nanoseconds after
        1970), of any type other than those
        above, a datetime64 or string the rules above reject, or a date
        :class:`pandas.Timestamp` cannot read as a time (the message names
        ``name`` and shows the value).  An exception raised while the value
        is inspected or converted becomes this error, chained from it.
    """
    kind = type(start_time)  # the concrete type: a proxy or wrapper may report another class as its __class__
    try:
        start_time.__class__  # noqa: B018 - an expired weakref.proxy raises ReferenceError here, chained below
        number = issubclass(kind, (numbers.Number, np.bool_))
        text = issubclass(kind, str)
        stamp = issubclass(kind, np.datetime64)
        date = issubclass(kind, datetime.date)  # datetime.datetime and pandas.Timestamp included
    except Exception as err:
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}") from err
    if number:
        # a count is not a calendar time: pandas would read an integer as nanoseconds after 1970.
        raise ValueError(f"{name} must be a calendar time (e.g. '2026-06-01 00:00'), got {_shown(start_time)}")
    if not (text or stamp or date):
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}")
    exact: Any = None
    try:  # the readers see an exact str or numpy.datetime64 copy: no method of a subclass runs inside them
        if text:
            exact = str.__str__(start_time)
        elif stamp:
            exact = np.array(start_time)[()]
    except Exception as err:
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}") from err
    if (text and type(exact) is not str) or (stamp and type(exact) is not np.datetime64):
        raise ValueError(f"{name} must be {_CALENDAR_TYPES}, got {_shown(start_time)}")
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
    standard time at ``utc_offset_h = 1``.  The shift is exact: where pandas
    cannot hold the sum in the value's own unit (``2262-04-11 15:00Z`` in
    nanoseconds is ``2262-04-12 00:00`` at UTC+9, past the nanosecond
    range), it is taken in integer nanoseconds, and such a midnight is
    returned in seconds.  ``utc_offset_h = None`` (a model
    given ``start_time`` without ``site``) checks a naive value and rejects an
    aware one, whose local standard time needs the site's offset.

    Why midnight: every schedule of a model counts the hour of day from
    simulation second 0 (``t % 86400``) while the sun is placed from
    ``start_time``; the two agree only when second 0 is local midnight.

    Raises
    ------
    ValueError
        If :func:`calendar_time` rejects ``start_time`` (a number, a
        ``datetime64`` it cannot hold exactly, a string in none of the forms,
        such as one whose zone is a name other than ``Z``, ``UTC`` or
        ``GMT``, or one in a form whose fields do not hold, such as a
        fraction finer than a nanosecond, or another value that is not a
        calendar time), if it is timezone-aware while ``utc_offset_h`` is
        ``None``, if its local standard time of day is not exactly
        00:00:00 (the message names ``name`` and shows the value and its
        local time, to the nanosecond), or if that midnight falls on a day
        no :class:`pandas.Timestamp` holds.
    """
    return _midnight(calendar_time(start_time, name), start_time, utc_offset_h, name)


def _midnight(ts: pd.Timestamp, start_time: Any, utc_offset_h: float | None, name: str) -> pd.Timestamp:
    """The checked ``ts`` (read from ``start_time``, shown in messages) as :func:`local_midnight` returns it."""
    if ts.tzinfo is None:
        local: pd.Timestamp | None = ts
        time_of_day = _time_of_day(ts)
    elif utc_offset_h is None:
        raise ValueError(
            f"{name} = {_shown(start_time)} carries a time zone, and its local standard time is read at the site's "
            "utc_offset_h: give the model site=, which a model with a collector or PV array needs in any case; a "
            "model without one may take a naive local standard time instead"
        )
    else:
        local, time_of_day = _local_standard(ts, utc_offset_h)
    if time_of_day:
        at = "local standard time" if utc_offset_h is None else f"at utc_offset_h = {utc_offset_h:g} h"
        clock = pd.Timestamp(time_of_day, unit="ns").isoformat().split("T", 1)[1]
        raise ValueError(
            f"{name} must be local standard midnight (00:00:00 {at}), got {_shown(start_time)}, which is "
            f"{clock} local standard time: every schedule (service-water draws, heat-source "
            "and collector operating windows) counts the hour of day from simulation second 0 as local midnight, "
            "while the sun is placed from start_time; start the run at midnight and shift the schedules instead"
        )
    if local is None:
        raise ValueError(
            f"{name} = {_shown(start_time)} is local standard midnight at utc_offset_h = {utc_offset_h:g} h on a "
            "day no pandas.Timestamp holds"
        )
    return local


#: Nanoseconds in one count of each unit a pandas Timestamp or Timedelta is held in.
_UNIT_NS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}

#: Nanoseconds in a day.
_DAY_NS = 86_400 * 10**9


def _time_of_day(ts: pd.Timestamp) -> int:
    """The time of day of ``ts`` in nanoseconds after its midnight, read from its fields (no arithmetic)."""
    return ((ts.hour * 60 + ts.minute) * 60 + ts.second) * 10**9 + ts.microsecond * 1000 + ts.nanosecond


def _local_standard(ts: pd.Timestamp, utc_offset_h: float) -> tuple[pd.Timestamp | None, int]:
    """``(local, time of day [ns])`` of the aware ``ts`` at ``utc_offset_h``; ``local`` is naive.

    pandas adds the offset in the finer unit of the two, where the sum may
    not fit although ``ts`` does: 2262-04-11 15:00Z held in nanoseconds is
    2262-04-12 00:00 at UTC+9, past the nanosecond range.  The sum is then
    taken exactly in integer nanoseconds, and ``local`` is given only at
    local midnight, held in seconds (``None`` at another time of day, or
    for a day no Timestamp holds), so no digit of ``ts`` is dropped.
    """
    utc = ts.tz_convert("UTC").tz_localize(None)
    shift = pd.Timedelta(hours=utc_offset_h)
    try:
        local = utc + shift
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        pass
    else:
        return local, _time_of_day(local)
    count = int(utc.to_datetime64().astype(np.int64)) * _UNIT_NS[utc.unit]
    count += int(shift.to_timedelta64().astype(np.int64)) * _UNIT_NS[shift.unit]
    day, time_of_day = divmod(count, _DAY_NS)
    if time_of_day:
        return None, time_of_day
    try:
        return pd.Timestamp(np.datetime64(day * 86_400, "s")), 0
    except (OverflowError, pd.errors.OutOfBoundsDatetime):
        return None, 0


def plain_sky_model(name: str, value: Any) -> str:
    """The sky model ``value`` of device ``name`` as one of TMHP's names, a plain ``str`` (:data:`SKY_MODELS`).

    TMHP checks a device's ``sky_model`` by equality when it is built and
    reads the object itself at every step, so an object that only compares
    equal to a name would pass its check and could read differently later.
    A ``str``, a subclass too (an enumeration member that is a ``str``), is
    read by its characters (``str.__str__``, never the subclass's own
    methods) and becomes the name itself; any other object is rejected.
    The checked and placed copies carry this name; the device keeps its own
    value.

    Raises
    ------
    ValueError
        If ``value`` is not a ``str`` or its characters are not one of
        TMHP's names (the message names ``name``).
    """
    if issubclass(type(value), str):
        text = str.__str__(value)
        for model in SKY_MODELS:
            if text == model:
                return model
        shown = repr(text)
    else:
        shown = f"a {type(value).__name__}"
    raise ValueError(f"{name} sky_model must be the str 'isotropic', 'haydavies' or 'perez', got {shown}")


def check_device_type(name: str, device: Any, kind: type) -> None:
    """Reject ``device`` unless its own type is the TMHP class ``kind`` itself.

    The models check a solar device's values and place copies of it at the
    model's site and clock (:meth:`SolarClock.place`) as TMHP's own class
    builds it; what a subclass adds (its own initialization, attributes or
    methods) is outside those checks, so a subclass is rejected too.

    Raises
    ------
    TypeError
        If ``type(device)`` is not ``kind``; the message names ``name`` and
        says when the device is an instance of a subclass of ``kind``.
    """
    from .tdma import _type_name  # imported here, as in Site's check: no code of the device or its class runs

    own = type(device)
    if own is kind:
        return
    if issubclass(own, kind):
        raise TypeError(
            f"{name} must be TMHP's {kind.__name__} itself, got an instance of its subclass {_type_name(own)}; the "
            f"models check and place the device as TMHP's own class, so give its values to {kind.__name__}"
        )
    raise TypeError(f"{name} must be a {kind.__name__}, got {_type_name(own)}")


_NOT_FOUND: Any = object()
"""What a lookup in a class's namespace or along its MRO gives for a name no class there holds."""


# Python's own readers of a class's namespace, method resolution order and instance-dictionary offset: what a
# metaclass defines under these names is passed over, so reading them runs no code of the class.
_CLASS_NAMESPACE = type.__dict__["__dict__"]
_CLASS_MRO = type.__dict__["__mro__"]
_CLASS_DICT_OFFSET = type.__dict__["__dictoffset__"]


def _namespace(klass: type) -> dict[str, Any]:
    """The namespace class ``klass`` holds itself, read through ``type``'s own descriptor (not a metaclass's).

    Its entries are taken as they are stored and their keys checked before
    a dictionary is built from them, so looking a name up in it runs no
    code: Python's own lookup of a name in a namespace holding a key that
    is not a plain ``str`` may call that key's ``__eq__`` to compare them.

    Raises
    ------
    TypeError
        If the namespace holds a key that is not a plain ``str`` (a ``str``
        subclass included): what Python's lookup finds there cannot be
        read without running that key's code.
    """
    entries = [*_CLASS_NAMESPACE.__get__(klass).items()]  # the stored pairs: nothing is hashed or compared
    if [key for key, _ in entries if type(key) is not str]:  # a comprehension: no frame of its own
        from .tdma import _type_name  # imported here, as in check_device_type

        raise TypeError(
            f"{_type_name(klass)} holds a class attribute whose name is not a plain str (a str subclass included), so "
            "the attributes found on its objects cannot be read: give an object whose classes have plain attribute "
            "names"
        )
    return dict(entries)


def _mro(cls: type) -> tuple[type, ...]:
    """The method resolution order of class ``cls`` (read through ``type``'s own descriptor, not a metaclass's)."""
    return _CLASS_MRO.__get__(cls)  # type: ignore[no-any-return]


def _first_in_mro(cls: type, attr: str) -> Any:
    """The object the first class along the MRO of ``cls`` holds under ``attr`` (Python's type lookup), else absent."""
    for klass in _mro(cls):
        found = _namespace(klass).get(attr, _NOT_FOUND)
        if found is not _NOT_FOUND:
            return found
    return _NOT_FOUND


def _type_defines(kind: type, attr: str) -> bool:
    """Whether class ``kind`` or a class along its MRO holds ``attr``, as Python decides a descriptor's kind."""
    return any(attr in _namespace(klass) for klass in _mro(kind))


def _is_data_descriptor(value: Any) -> bool:
    """Whether ``value`` is a data descriptor: its type defines ``__set__`` or ``__delete__`` (a ``property``, a
    slot's member descriptor), so it decides an assignment to the attribute over an instance value (and a read of it
    only if it also defines ``__get__``, :func:`_decides_reads`)."""
    kind = type(value)
    return _type_defines(kind, "__set__") or _type_defines(kind, "__delete__")


def _decides_reads(value: Any) -> bool:
    """Whether ``value``, found on a class, decides a read of its name over an instance value, as Python's attribute
    lookup does: a data descriptor (:func:`_is_data_descriptor`) whose type also defines ``__get__`` (a ``property``,
    a slot's member descriptor).  One without ``__get__`` only takes assignments: a read finds the instance
    dictionary's entry of that name first."""
    return _is_data_descriptor(value) and _type_defines(type(value), "__get__")


def _instance_dictionary(obj: Any) -> dict[str, Any]:
    """The instance dictionary of ``obj`` (empty if it has none), read through Python's own ``__dict__`` descriptor.

    That descriptor is the first ``__dict__`` along the MRO that Python
    made for an instance dictionary; a ``__dict__`` a class defines itself
    (a ``property``) is passed over, so no code of ``obj`` runs and what it
    holds cannot be hidden.

    The entries are taken as they are stored and their keys checked before
    a dictionary is built from them, so a key that is not a plain ``str``
    is rejected without its ``__hash__`` or ``__eq__`` running.

    Raises
    ------
    TypeError
        If ``obj`` has an instance dictionary but its class defines
        ``__dict__`` where Python would have put its own, so it cannot be
        read, or if the dictionary holds a key that is not a plain ``str``
        (a ``str`` subclass included).
    """
    from .tdma import _type_name  # imported here, as in check_device_type

    cls = type(obj)
    for klass in _mro(cls):
        found = _namespace(klass).get("__dict__", _NOT_FOUND)
        if type(found) is types.GetSetDescriptorType:
            entries = [*dict.items(found.__get__(obj, cls))]  # the stored pairs: nothing is hashed or compared
            if [key for key, _ in entries if type(key) is not str]:  # a comprehension: no frame of its own
                raise TypeError(
                    f"{_type_name(cls)} holds an instance attribute whose name is not a plain str (a str subclass "
                    "included), so the attributes its objects hold cannot be read: give an object whose attributes "
                    "have plain names"
                )
            return dict(entries)
    if _CLASS_DICT_OFFSET.__get__(cls) == 0:  # no instance dictionary: slots only
        return {}
    raise TypeError(
        f"{_type_name(cls)} defines its own __dict__ over the instance dictionary, so the attributes its objects hold "
        "cannot be read: give the object of a class that keeps Python's __dict__"
    )


def _held_values(obj: Any) -> dict[str, tuple[bool, Any]]:
    """``{attribute: (in a slot, value)}`` of the values attribute lookup on ``obj`` finds in ``obj`` itself.

    Python's order decides, as it does for ``obj`` and its shallow copy:
    the first class along the MRO holding the name decides first.  A
    slot's member descriptor there gives the slot's value (when set), and
    an instance dictionary entry of the same name is never read; another
    data descriptor with a getter (a ``property``, :func:`_decides_reads`)
    gives the class's code, no value of ``obj``; otherwise, also under a
    descriptor that only takes assignments (no ``__get__``), the instance
    dictionary's entry, if any, is found.
    Slots are read through their member descriptors and the dictionary
    through Python's own descriptor (:func:`_instance_dictionary`), so no
    code of ``obj`` or its class runs.
    """
    cls = type(obj)
    state = _instance_dictionary(obj)
    names = set(state)
    for klass in _mro(cls):
        names.update(attr for attr, member in _namespace(klass).items() if type(member) is types.MemberDescriptorType)
    held: dict[str, tuple[bool, Any]] = {}
    for attr in names:
        first = _first_in_mro(cls, attr)
        if type(first) is types.MemberDescriptorType:
            with contextlib.suppress(AttributeError):  # an empty slot: no value, and the dictionary is not read
                held[attr] = (True, first.__get__(obj, cls))
        elif (first is _NOT_FOUND or not _decides_reads(first)) and attr in state:
            held[attr] = (False, state[attr])
    return held


_INSTANCE_FIELD = vars(dataclasses)["_FIELD"]
"""The kind :mod:`dataclasses` gives a field of instances, the fields :func:`dataclasses.fields` selects (a
``ClassVar`` or ``InitVar`` pseudo-field is of another kind)."""


def _instance_field(fields: Any, attr: str) -> Any:
    """The field of instances ``attr`` among the dataclass fields ``fields`` (a ``__dataclass_fields__``), else absent.

    Only a field of instances counts, as :func:`dataclasses.fields` selects
    it: a ``ClassVar`` or ``InitVar`` pseudo-field is absent here.  The
    fields are read from their stored pairs, so a name that is not a plain
    ``str`` is passed over without its code running.
    """
    if type(fields) is not dict:
        return _NOT_FOUND
    for name, found in [*dict.items(fields)]:
        if type(name) is str and name == attr:
            if type(found) is dataclasses.Field and getattr(found, "_field_type", None) is _INSTANCE_FIELD:
                return found
            return _NOT_FOUND
    return _NOT_FOUND


def _dataclass_fields(cls: type) -> Any:
    """The dataclass fields of class ``cls``: what the first class along its MRO holding a ``__dataclass_fields__``
    holds there, as :func:`dataclasses.fields` reads it (so a subclass's declarations decide), else absent."""
    for klass in _mro(cls):
        fields = _namespace(klass).get("__dataclass_fields__", _NOT_FOUND)
        if fields is not _NOT_FOUND:
            return fields
    return _NOT_FOUND


def _field_default(klass: type, attr: str) -> Any:
    """The default the dataclass field of instances ``attr`` that class ``klass`` declares itself gives, else absent
    (:func:`_instance_field`: a ``ClassVar`` or ``InitVar`` pseudo-field gives none, so a method it holds stays a
    method of the class)."""
    found = _instance_field(_namespace(klass).get("__dataclass_fields__", _NOT_FOUND), attr)
    return _NOT_FOUND if found is _NOT_FOUND else found.default


def _class_method(cls: type, attr: str) -> bool:
    """Whether class ``cls`` defines ``attr`` as a method: a callable or a descriptor an instance value can cover.

    Looked up along the MRO in the class namespaces, read through
    ``type``'s own descriptors (:func:`_namespace`, :func:`_mro`), so no
    code of the class or its metaclass runs, and with a dataclass field
    read as the same field without slots (:func:`_unslotted_entry`):
    ``@dataclass(slots=True)`` keeps a field's default only in the field,
    leaving a slot's member descriptor, or nothing when a base class has
    the slot, where the class would otherwise hold the default.  A slot
    that no dataclass field gives a default (a field with none, a
    ``default_factory``, a slot of ``__slots__``) is the instance's own
    value, not a method, and is passed over.  A data descriptor with a
    getter (a ``property``, :func:`_decides_reads`) is not covered by an
    instance value, while one that only takes assignments (no
    ``__get__``) is, as any other class attribute.  An object a class
    holds is followed to the class that first supplied it, the last along
    the whole MRO holding that same object under the name: when that class
    declares it as the default of its own dataclass field of instances
    (not a ``ClassVar``, :func:`_field_default`) and the dataclass fields
    of ``cls`` still declare ``attr`` a field of instances
    (:func:`_dataclass_fields`: a dataclass subclass that declares it a
    ``ClassVar``, with that default or none, makes it a method again), it
    is a value of the device, not a method (also when a subclass repeats
    that default); a field declared without a default, or with an
    inherited method as its default (also past a class that overrides
    that method), holds the method its base class supplied, which stays a
    method.  Both storage forms of a field are so read alike.
    """
    mro = _mro(cls)
    for at, klass in enumerate(mro):
        found = _unslotted_entry(mro, at, attr)
        if found is _NOT_FOUND:
            continue
        if _decides_reads(found):
            return False
        origin = klass
        for later in range(at + 1, len(mro)):
            if _unslotted_entry(mro, later, attr) is found:
                origin = mro[later]
        if _field_default(origin, attr) is found and _instance_field(_dataclass_fields(cls), attr) is not _NOT_FOUND:
            return False
        return callable(found) or _type_defines(type(found), "__get__")
    return False


def _declared_field(klass: type, attr: str) -> Any:
    """The entry ``attr`` of the dataclass fields class ``klass`` holds itself (a field of any kind), else absent."""
    fields = _namespace(klass).get("__dataclass_fields__", _NOT_FOUND)
    if type(fields) is dict:
        for name, found in [*dict.items(fields)]:  # stored pairs: no key code runs
            if type(name) is str and name == attr:
                return found
    return _NOT_FOUND


def _unslotted_entry(mro: tuple[type, ...], at: int, attr: str) -> Any:
    """What class ``mro[at]`` would hold under ``attr`` with its dataclass fields not in slots, else absent.

    What its namespace holds there, other than a slot's member descriptor;
    else, for a class with slots of its own (``__slots__`` in its
    namespace) whose instances keep ``attr`` in a slot (Python's lookup from
    it reaches a slot's member descriptor first: its own or a base
    class's) and that declares ``attr`` itself a dataclass field of
    instances with a default (not a ``default_factory``), that default
    (:func:`_field_default`): ``@dataclass(slots=True)`` leaves a slot, or
    nothing when a base class has the slot, where the class without slots
    holds the default.  Any other class holds what its namespace holds, as
    Python's lookup finds it (also a dataclass whose default was deleted
    from the class, with or without an empty ``__slots__``), and a field a
    class only inherits (the same field a class after it in ``mro`` holds)
    gives nothing, as ``@dataclass`` sets no class attribute for it.
    """
    klass = mro[at]
    namespace = _namespace(klass)
    found = namespace.get(attr, _NOT_FOUND)
    if found is not _NOT_FOUND and type(found) is not types.MemberDescriptorType:
        return found
    if "__slots__" not in namespace:  # no slots of its own: Python's lookup decides, as for any class
        return _NOT_FOUND
    if found is _NOT_FOUND:  # a base class's slot, if Python's lookup reaches one before anything else
        later = [
            entry
            for entry in [_namespace(after).get(attr, _NOT_FOUND) for after in mro[at + 1 :]]
            if entry is not _NOT_FOUND
        ]
        if not later or type(later[0]) is not types.MemberDescriptorType:
            return _NOT_FOUND
    declared = _declared_field(klass, attr)
    if declared is _NOT_FOUND or [later for later in mro[at + 1 :] if _declared_field(later, attr) is declared]:
        return _NOT_FOUND
    default = _field_default(klass, attr)
    return _NOT_FOUND if default is dataclasses.MISSING else default


_OBJECT_GETATTRIBUTE = vars(object)["__getattribute__"]
_OBJECT_DELATTR = vars(object)["__delattr__"]


def _vars_gives_dictionary(cls: type) -> bool:
    """Whether ``vars`` gives the instance dictionary of an object of class ``cls``: the first ``__dict__`` along its
    MRO is Python's own descriptor (not one the class defines, as :func:`_instance_dictionary` passes over) and its
    ``__getattribute__`` is ``object``'s, so reading ``__dict__`` runs no code of the class."""
    return (
        type(_first_in_mro(cls, "__dict__")) is types.GetSetDescriptorType
        and _first_in_mro(cls, "__getattribute__") is _OBJECT_GETATTRIBUTE
    )


def _dictionary_kind(obj: Any) -> type:
    """The class of the instance dictionary ``obj`` holds, read through Python's own ``__dict__`` descriptor (as
    :func:`_instance_dictionary` reads it, so no code of ``obj`` runs): ``dict``, or a subclass given as ``obj.__dict__``,
    whose own ``__delitem__`` decides what ``del vars(obj)[attr]`` does (Python's own deletion of the attribute
    does not call it)."""
    cls = type(obj)
    for klass in _mro(cls):
        found = _namespace(klass).get("__dict__", _NOT_FOUND)
        if type(found) is types.GetSetDescriptorType:
            return type(found.__get__(obj, cls))
    return dict


def reject_own_methods(name: str, device: Any) -> None:
    """Reject ``device`` if a callable it holds itself covers a method of its class.

    The models compute with shallow copies of a solar device or battery
    (``copy.copy``), which share the device's own attributes, its slots
    included.  A callable of its own over a method of the class, such as a
    saved bound method set back (``c.plane_irradiance = c.plane_irradiance``,
    ``ess.discharge = saved``, also in a slot or a dataclass field), would
    make the copy call it on the device given, with that device's clock,
    ratings and state.  A class attribute counts as a method when it is
    callable or a descriptor an instance value covers (a function, a
    ``functools.partialmethod``, ``singledispatchmethod`` or
    ``cached_property``; :func:`_class_method`).  An own value that is not
    callable, such as the value a ``functools.cached_property`` saved, is
    the device's data and stays.  The value checked under a name is the one
    attribute lookup finds (:func:`_held_values`: a slot over an instance
    dictionary entry of the same name), read without running code of the
    device, its class or its metaclass, so neither a ``__dict__`` the class
    defines nor a metaclass's view of the class can hide it.

    Raises
    ------
    TypeError
        Naming ``name`` and the attributes: one in the instance dictionary
        is deleted to use the method again (from the dictionary itself,
        ``del vars(device)[attr]``, when the class's member of that name
        takes assignments and so ``del`` too, or the class defines its own
        ``__delattr__``, which decides what ``del`` does; when the class defines its
        own ``__dict__`` or ``__getattribute__``, ``vars`` may not give that
        dictionary, so the advice is to delete it there or give a device
        built without it, :func:`_vars_gives_dictionary`, and when the
        dictionary is a ``dict`` subclass, whose own ``__delitem__`` decides
        what that ``del`` does, to delete it as that class supports or give a
        device built without it, :func:`_dictionary_kind`), one in a slot
        cannot be (an empty slot still hides the method), so the class must
        lose the slot; also if the instance dictionary or a class namespace
        cannot be read (:func:`_instance_dictionary`, :func:`_namespace`).
    """
    cls = type(device)
    held = _held_values(device)
    over = sorted(
        attr for attr, (slot, value) in held.items() if not slot and callable(value) and _class_method(cls, attr)
    )
    slotted = sorted(
        attr for attr, (slot, value) in held.items() if slot and callable(value) and _class_method(cls, attr)
    )
    problems = []
    if over:
        # A class member that takes assignments (a descriptor with __set__ but no __get__) also takes `del`, and a
        # class's own __delattr__ decides what `del` does.
        if (
            not _is_data_descriptor(_first_in_mro(cls, over[0]))
            and _first_in_mro(cls, "__delattr__") is _OBJECT_DELATTR
        ):
            remove = f"delete it, e.g. del {name}.{over[0]}"
        elif not _vars_gives_dictionary(cls):
            remove = (
                f"delete it from {name}'s instance dictionary (its class defines its own __dict__ or "
                f"__getattribute__, so vars({name}) may not give that dictionary), or give a new {name} built "
                "without it"
            )
        elif (kind := _dictionary_kind(device)) is not dict:
            from .tdma import _type_name  # imported here, as in check_device_type

            remove = (
                f"delete it from {name}'s instance dictionary as that dictionary's class, {_type_name(kind)}, "
                f"supports (its own deletion decides what del vars({name})[{over[0]!r}] does), or give a new {name} "
                "built without it"
            )
        else:
            remove = f"delete it, e.g. del vars({name})[{over[0]!r}]"
        problems.append(
            f"{name} has its own {', '.join(over)} over its class's method (the models compute with a copy, which "
            f"would call it on the {name} given): {remove}"
        )
    if slotted:
        problems.append(
            f"{name} holds {', '.join(slotted)} in a slot over its class's method (the models compute with a copy, "
            f"which would call it on the {name} given): an empty slot still hides the method, so build the {name} "
            "from a class without that slot"
        )
    if problems:
        raise TypeError("; ".join(problems))


#: Default of :meth:`SolarClock.place`'s ``given_start_time``: show the device's ``start_time`` as stored.
_AS_STORED: Any = object()


@dataclass(frozen=True)
class SolarClock:
    """A checked ``(site, start_time)`` pair; it places the devices of one model.

    Build it with :meth:`require`.  ``start_time`` is the value as given
    (shown in messages), ``midnight`` its local standard time at the site's
    ``utc_offset_h`` (:func:`local_midnight`, a naive
    :class:`pandas.Timestamp`), which every comparison and every placed
    device uses, and ``day_of_year`` TMHP's fractional day of year of
    simulation second 0, read from ``midnight``.  TMHP reads a naive time as
    local standard time at the device's ``utc_offset_h`` (the site's, once
    placed), so it never shifts the clock again: a shift pandas could not
    hold at the input's own unit (``local_midnight``) is not redone there.
    """

    site: Site
    start_time: Any
    midnight: pd.Timestamp
    day_of_year: float

    @classmethod
    def require(cls, site: Any, start_time: Any, what: str) -> SolarClock:
        """Check the model's ``site`` and ``start_time`` for ``what`` (the device the model evaluates).

        Raises
        ------
        MissingSolarClockError
            If ``site`` or ``start_time`` is ``None`` (the message names the
            missing input and ``what``), checked first.
        TypeError
            If ``site``'s own type is not :class:`Site` or a subclass of it
            (a :func:`weakref.proxy` to a ``Site`` included).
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
        _check_site(site)
        midnight = local_midnight(start_time, site.utc_offset_h)
        return cls(site, start_time, midnight, start_day_of_year(midnight, site.utc_offset_h))

    def place(self, device: Any, name: str, given_start_time: Any = _AS_STORED) -> Any:
        """A copy of the TMHP collector or PV array ``device`` at this site and clock.

        ``device`` is TMHP's own class (:func:`check_device_type`, which the
        models run first).  The copy is a shallow copy whose site is set,
        whose ``start_time`` is the model's local standard :attr:`midnight`
        (naive, so TMHP reads it at the placed site's ``utc_offset_h``
        without shifting it), whose TMHP checks are run again, and whose
        ``sky_model`` is then the plain name TMHP accepted
        (:func:`plain_sky_model`).  The
        device itself is not changed.  The device's own ``start_time`` is read with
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
            and ``name``); for a value TMHP rejects; or for a sky model
            that is not a ``str`` of TMHP's names (:func:`plain_sky_model`).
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
            if own_local != self.midnight:
                raise ValueError(
                    f"{name} start_time = {_shown(shown)} differs from the model's start_time = "
                    f"{_shown(self.start_time)}; give the clock once, as the model's start_time"
                )
        placed = copy.copy(device)
        for field in SITE_FIELDS:
            setattr(placed, field, getattr(self.site, field))
        placed.start_time = self.midnight
        placed.__post_init__()
        placed.sky_model = plain_sky_model(name, placed.sky_model)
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
