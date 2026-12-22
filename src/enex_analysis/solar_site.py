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
    the local standard time of simulation second 0: an ISO 8601 string
    (``"2026-06-01"``, ``"2026-06-01 00:00"``, ``"2026-06-01T00:00+09:00"``),
    a :class:`datetime.datetime`, :class:`datetime.date`,
    :class:`pandas.Timestamp` or :class:`numpy.datetime64`
    (:func:`calendar_time`).  A string is read to the microsecond; give a
    pandas or NumPy time for finer steps.  A timezone-aware value is converted to
    ``utc_offset_h``, as TMHP reads it for the day of year.  It must be local
    standard midnight: 00:00:00 at ``utc_offset_h`` (``ValueError``
    otherwise).

There is no default.  ``EB_STC_tank``, ``EB_STC_preheat`` and ``EB_PV_ESS``
take both as required keywords, so leaving one out there is Python's own
``TypeError`` for a missing argument.  Every model then checks the clock in
this order, at construction and at every run: a ``site`` that is neither
``None`` nor a :class:`Site` is a ``TypeError``; then a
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
site is never given twice with two values.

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
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .tmhp.weather import start_day_of_year

__all__ = [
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


def _check_site(site: Any) -> None:
    """Raise ``TypeError`` unless ``site`` is a :class:`Site` (callers report a missing one, ``None``, first)."""
    if not isinstance(site, Site):
        raise TypeError(f"site must be an enex_analysis.solar_site.Site, got {type(site).__name__}")


def calendar_time(start_time: Any, name: str = "start_time") -> pd.Timestamp:
    """``start_time`` as a :class:`pandas.Timestamp`: the one place a ``start_time`` is read.

    A string is read as ISO 8601 (:meth:`datetime.datetime.fromisoformat`),
    so no month and day are guessed from their order, and to the microsecond:
    finer digits are dropped before the time of day is checked.  A
    :class:`datetime.date`, :class:`datetime.datetime`,
    :class:`pandas.Timestamp` or :class:`numpy.datetime64` is read by pandas.
    Whether it is local standard midnight is checked by
    :func:`local_midnight`.

    Raises
    ------
    ValueError
        For any other string or type (a number too: a count is no calendar
        time), NaT, or a time pandas cannot hold; the message names ``name``.
    """
    if isinstance(start_time, (str, datetime.date, np.datetime64)):
        try:
            if isinstance(start_time, str):
                ts = pd.Timestamp(datetime.datetime.fromisoformat(start_time.strip()))
            elif isinstance(start_time, np.datetime64) and not np.isnat(start_time):
                # pandas takes no multiple of a unit (15 minutes); the unit itself holds the same instant
                ts = pd.Timestamp(start_time.astype(f"datetime64[{np.datetime_data(start_time.dtype)[0]}]"))
            else:
                ts = pd.Timestamp(start_time)
        except (ValueError, OverflowError) as err:
            raise ValueError(f"{name} must be a calendar time {_CALENDAR_FORMS}, got {start_time!r}") from err
        if ts is not pd.NaT:
            return ts
    raise ValueError(f"{name} must be a calendar time {_CALENDAR_FORMS}, got {start_time!r}")


_CALENDAR_FORMS = (
    "(an ISO 8601 string such as '2026-06-21' or '2026-06-21 00:00', a datetime, a date, a pandas.Timestamp or a "
    "numpy.datetime64)"
)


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
        If :func:`calendar_time` rejects ``start_time``, if it is
        timezone-aware while ``utc_offset_h`` is ``None``, or if its local
        standard time of day is not 00:00:00 (the message names ``name`` and
        shows the value and its local time).
    """
    local = calendar_time(start_time, name)
    if local.tzinfo is not None:
        if utc_offset_h is None:
            raise ValueError(
                f"{name} = {start_time!r} carries a time zone, and its local standard time is read at the site's "
                "utc_offset_h: give the model site=, or a naive local standard time"
            )
        local = local.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=utc_offset_h)
    if local != local.normalize():
        at = "local standard time" if utc_offset_h is None else f"at utc_offset_h = {utc_offset_h:g} h"
        raise ValueError(
            f"{name} must be local standard midnight (00:00:00 {at}), got {start_time!r}, which is "
            f"{str(local).split()[1]} local standard time: every schedule (service-water draws, heat-source "
            "and collector operating windows) counts the hour of day from simulation second 0 as local midnight, "
            "while the sun is placed from start_time; start the run at midnight and shift the schedules instead"
        )
    return local


def check_device_type(name: str, device: Any, kind: type) -> None:
    """Reject ``device`` unless it is an object of the TMHP class ``kind`` itself, with no method of its own.

    The models check a solar device's values and compute with copies of it
    placed at the model's site and clock (:meth:`SolarClock.place`), as
    TMHP's own class builds it; what a subclass adds (its own
    initialization, attributes or methods) is outside those checks, so a
    subclass is rejected too.  So is a device holding a value of its own
    under a name its class defines other than a field, such as a saved bound
    method set back (``ess.discharge = saved``): the copy would hold it too
    and call it on the device given, with that device's clock, ratings and
    state.  A value under a name the class does not define is left alone.

    Raises
    ------
    TypeError
        If ``type(device)`` is not ``kind`` (the message says when it is a
        subclass), or the device holds such a value (the message names it);
        the message names ``name``.
    """
    own = type(device)
    if own is not kind:
        if issubclass(own, kind):
            raise TypeError(
                f"{name} must be TMHP's {kind.__name__} itself, got an instance of its subclass {own.__name__}; the "
                f"models check and place the device as TMHP's own class, so give its values to {kind.__name__}"
            )
        raise TypeError(f"{name} must be a {kind.__name__}, got {own.__name__}")
    fields = {item.name for item in dataclasses.fields(kind)}
    over = sorted(attr for attr in vars(device) if attr not in fields and hasattr(kind, attr))
    if over:
        raise TypeError(
            f"{name} holds {', '.join(over)} itself over what its class {kind.__name__} defines under that name (the "
            f"models compute with a copy, which would use the {name}'s own value): delete it from the {name}'s own "
            f"attributes, or give a new {kind.__name__} built without it"
        )


@dataclass(frozen=True)
class SolarClock:
    """A checked ``(site, start_time)`` pair; it places the devices of one model.

    Build it with :meth:`require`.  ``start_time`` is the value as given
    (shown in messages), ``midnight`` its local standard time at the site's
    ``utc_offset_h`` (:func:`local_midnight`, a naive
    :class:`pandas.Timestamp`), which every comparison and every placed
    device uses, and ``day_of_year`` TMHP's fractional day of year of
    simulation second 0, read from ``midnight``.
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
        _check_site(site)
        midnight = local_midnight(start_time, site.utc_offset_h)
        return cls(site, start_time, midnight, start_day_of_year(midnight, site.utc_offset_h))

    def place(self, device: Any, name: str) -> Any:
        """A copy of the TMHP collector or PV array ``device`` at this site and clock.

        ``device`` is TMHP's own class (:func:`check_device_type`, which the
        models run first) and is not changed.  The copy has its site set, its
        ``start_time`` is the model's local standard :attr:`midnight` (naive,
        so TMHP reads it at the placed site's ``utc_offset_h`` without
        shifting it), and TMHP's checks are run on it again.

        Raises
        ------
        ValueError
            If the device's own ``latitude``, ``longitude`` or ``utc_offset_h``
            is not a real number or differs from TMHP's default and from the
            site; if its own ``start_time`` is set to another instant (both
            read in the site's local standard time, so
            ``'2026-06-20 15:00+00:00'`` and ``'2026-06-21 00:00'`` agree at
            UTC+9); or for a value TMHP rejects.  The message names the field
            and ``name``.
        """
        from .dynamic_context import real_number  # imported here: dynamic_context imports this module

        defaults = {f.name: f.default for f in dataclasses.fields(device)}
        for field in SITE_FIELDS:
            own, wanted = real_number(f"{name} {field}", getattr(device, field)), getattr(self.site, field)
            if own not in (defaults[field], wanted):
                raise ValueError(
                    f"{name} {field} = {own!r} differs from the model's site.{field} = {wanted!r}; "
                    "give the site once, as the model's site"
                )
        if device.start_time is not None:
            own_start = local_midnight(device.start_time, self.site.utc_offset_h, f"{name} start_time")
            if own_start != self.midnight:
                raise ValueError(
                    f"{name} start_time = {device.start_time!r} differs from the model's start_time = "
                    f"{self.start_time!r}; give the clock once, as the model's start_time"
                )
        placed = copy.copy(device)
        for field in SITE_FIELDS:
            setattr(placed, field, getattr(self.site, field))
        placed.start_time = self.midnight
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
