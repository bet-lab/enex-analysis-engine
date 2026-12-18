"""Shared input-quality helpers for the external-data loaders.

The loaders measure how much of a series is missing *before* anything is
filled, bound how far a gap may be bridged, and report which values were
reconstructed so a caller can exclude them.
"""

from __future__ import annotations

import datetime as dt
import functools
import os
import re
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# pandas 2 parses CSV floats with a fast parser that can be one unit in the last place off;
# "round_trip" is exact. pandas 3 parses exactly by default and deprecates the option.
_EXACT_FLOATS: dict[str, str] = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}

MOSTLY_MISSING_THRESHOLD = 0.5
DEFAULT_MAX_GAP_HOURS = 3.0


def cache_token(value: float) -> str:
    """Return a file-name-safe, lossless text form of a number for cache keys.

    Uses ``repr(float(value))``, which round-trips every double: two different
    values never share a token, and ``5`` and ``5.0`` do. Pure function.
    """
    return repr(float(value))


# A measurement time is a full calendar date and a clock time, nothing less:
#   date   YYYY-MM-DD, YYYY/MM/DD or YYYYMMDD (one separator throughout)
#   then   "T" or one space
#   clock  HH:MM, HH:MM:SS or HH:MM:SS.f (one to nine fraction digits)
#   offset optional: Z, +HH:MM or +HHMM (or -)
# Each row is matched and parsed on its own, so rows may differ in fraction
# and offset spelling. Anything else (a clock alone, a date alone, a bare hour,
# month names, zone names) is not completed with today's date or midnight.
_FULL_TIME = re.compile(
    r"(?P<year>\d{4})(?P<sep>[-/]?)(?P<month>\d{2})(?P=sep)(?P<day>\d{2})"
    r"[T ](?P<clock>\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?)"
    r"(?P<offset>Z|[+-]\d{2}:?\d{2})?"
)
TIME_FORMS = "YYYY-MM-DD HH:MM[:SS[.fff]] (also YYYY/MM/DD or YYYYMMDD, T or a space, optional Z or ±HH:MM)"
# The compact form of NIER's ``msr_dt``: exactly twelve digits, YYYYMMDDHHMM. It is
# matched, not parsed with strptime, whose one-digit fields would read
# "2024010101" as 00:01 instead of refusing it.
_COMPACT_TIME = re.compile(r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})(?P<hour>\d{2})(?P<minute>\d{2})")
COMPACT_FORM = "YYYYMMDDHHMM (exactly twelve digits)"


def normalize_day(value, label: str) -> str:
    """Return ``value`` as an ISO calendar day ``YYYY-MM-DD``.

    Accepts anything ``pandas.Timestamp`` parses (``2024-01-01``,
    ``2024/01/01``, ``20240101``, a ``datetime``). The result is safe in a file
    name and is the form both loaders build their request arguments from; the
    services are queried by whole days, so a time of day is dropped. Pure.

    Raises ``ValueError`` naming ``label`` when the value cannot be parsed.
    """
    try:
        stamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        stamp = pd.NaT
    if pd.isna(stamp):
        raise ValueError(f"{label} {value!r} is not a date")
    return stamp.strftime("%Y-%m-%d")


def _iso_text(match: re.Match[str] | None) -> str:
    """Return the ISO 8601 spelling of a matched measurement time, or ``""`` when it did not match."""
    if match is None:
        return ""
    return f"{match['year']}-{match['month']}-{match['day']}T{match['clock']}{match['offset'] or ''}"


def _compact_iso_text(match: re.Match[str] | None) -> str:
    """Return the ISO 8601 spelling of a matched twelve-digit time, or ``""`` when it did not match."""
    if match is None:
        return ""
    return f"{match['year']}-{match['month']}-{match['day']}T{match['hour']}:{match['minute']}"


def _rows_named(positions: np.ndarray) -> str:
    """Return ``"row 1, 4"`` style text for at most five 0-based positions, with a count of the rest."""
    shown = ", ".join(str(i) for i in positions[:5])
    return f"row {shown}" + (f" and {len(positions) - 5} more" if len(positions) > 5 else "")


def _row_text(raw, compact: bool) -> tuple[pd.Series, np.ndarray, str]:
    """Return each row's time as ISO 8601 text, which rows carry a UTC offset, and the accepted forms.

    A value is read as ``str(value).strip()`` and must match a full date and
    time (:data:`_FULL_TIME`, or with ``compact`` :data:`_COMPACT_TIME`) as a
    whole; a missing value or any other text gives ``""``. Pure.
    """
    series = pd.Series(raw, dtype=object).reset_index(drop=True)
    absent = series.isna().to_numpy()
    text = series.where(~absent, "").map(lambda v: str(v).strip())
    if compact:
        iso = text.map(lambda v: _compact_iso_text(_COMPACT_TIME.fullmatch(v)))
        return iso, np.zeros(len(text), dtype=bool), COMPACT_FORM
    matches = text.map(_FULL_TIME.fullmatch)
    has_offset = matches.map(lambda m: m is not None and m["offset"] is not None).to_numpy(dtype=bool)
    return matches.map(_iso_text), has_offset, TIME_FORMS


# The ISO 8601 text :func:`_row_text` produces, split into its parts for the range check.
_ISO_PARTS = re.compile(r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?(Z|[+-]\d{2}:?\d{2})?")
# The nanosecond range of pandas (Timestamp.min and Timestamp.max), as integers since the epoch (UTC).
_NS_LOW = int(pd.Timestamp.min.value)
_NS_HIGH = int(pd.Timestamp.max.value)
_SECOND_NS = 1_000_000_000
_EPOCH_ORDINAL = dt.date(1970, 1, 1).toordinal()
# Far enough inside the range that a UTC offset (less than a day) cannot cross it.
_EDGE_MARGIN_NS = 2 * 86_400 * _SECOND_NS


@functools.lru_cache(maxsize=8)
def _edge_offsets(timezone: str) -> tuple[int, int]:
    """Return the UTC offset (ns) pandas itself applies in ``timezone`` near the low and the high end of its range.

    Read from pandas two days inside each end, so it is the offset pandas
    uses there (pandas 2 with pytz gives Seoul's local mean time as
    +08:28, pandas 3 with zoneinfo as +08:27:52). Assumes no offset change
    in the last two days at either end, true of ``Asia/Seoul``.
    """
    low, high = (
        pd.Timestamp(value, tz="UTC").tz_convert(timezone).utcoffset()
        for value in (_NS_LOW + _EDGE_MARGIN_NS, _NS_HIGH - _EDGE_MARGIN_NS)
    )
    return int(pd.Timedelta(low).value), int(pd.Timedelta(high).value)


def _wall_and_offset(text: str) -> tuple[int, int | None] | None:
    """Return the written wall-clock time (ns since the epoch) and the UTC offset (ns, ``None`` without one).

    Exact Python integers from the matched parts, no pandas conversion.
    ``None`` when ``text`` is not ISO text of :func:`_row_text` or the
    calendar date does not exist (the parser refuses those itself). Pure.
    """
    match = _ISO_PARTS.fullmatch(text)
    if match is None:
        return None
    year, month, day, hour, minute, second, fraction, offset = match.groups()
    try:
        days = dt.date(int(year), int(month), int(day)).toordinal() - _EPOCH_ORDINAL
    except ValueError:
        return None
    seconds = ((days * 24 + int(hour)) * 60 + int(minute)) * 60 + int(second or 0)
    wall = seconds * _SECOND_NS + int((fraction or "").ljust(9, "0"))
    if offset is None:
        return wall, None
    if offset == "Z":
        return wall, 0
    digits = offset[1:].replace(":", "")
    minutes = int(digits[:2]) * 60 + int(digits[2:])
    return wall, (-1 if offset[0] == "-" else 1) * minutes * 60 * _SECOND_NS


def _representable(iso: pd.Series, timezone: str) -> np.ndarray:
    """Return ``True`` for each row whose time pandas can hold exactly, ``False`` for one outside its range.

    A row is representable when the time as written, its UTC instant and its
    wall-clock time in ``timezone`` all lie in the nanosecond range of
    pandas (1677-09-21 00:12:43.145224193 to 2262-04-11 23:47:16.854775807,
    as integers since the epoch). Computed with exact integers from the
    date, clock and offset before any pandas conversion, because pandas 2
    wraps an instant that leaves the range during the UTC conversion (to
    1677) and pandas 3 raises ``OutOfBoundsDatetime`` without a row. Text
    that is not a valid time is left to the parser (``True``). Pure.
    """
    low_offset, high_offset = _edge_offsets(timezone)

    def inside(text: str) -> bool:
        parts = _wall_and_offset(text) if text else None
        if parts is None:
            return True
        wall, offset = parts
        utc = wall - (offset if offset is not None else (low_offset if wall < 0 else high_offset))
        local = utc + (low_offset if utc < 0 else high_offset)
        return all(_NS_LOW <= value <= _NS_HIGH for value in (wall, utc, local))

    result: np.ndarray = np.fromiter((inside(text) for text in iso), dtype=bool, count=len(iso))
    return result


def _nanoseconds(parsed) -> pd.DatetimeIndex:
    """Return parsed times in nanoseconds, with ``NaT`` for a time outside the nanosecond range."""
    index = pd.DatetimeIndex(parsed)
    inside = index.isna() | (
        (index >= pd.Timestamp.min.tz_localize(index.tz)) & (index <= pd.Timestamp.max.tz_localize(index.tz))
    )
    return index.where(inside).as_unit("ns")


def _place_rows(iso: pd.Series, has_offset: np.ndarray, timezone: str):
    """Place each row's ISO 8601 text in time on its own.

    A time with a UTC offset is converted to ``timezone``; a time without one
    is localized as a wall-clock time of ``timezone``. Returns ``(instants,
    unread, naive)``: ``instants`` is a ``timezone``-aware nanosecond
    ``DatetimeIndex`` with ``NaT`` where a row could not be read or placed;
    ``unread`` marks the rows without a readable time; ``naive`` holds the
    wall-clock time of each row without an offset (``NaT`` elsewhere), so the
    local times that cannot be placed can be named. A time outside the
    nanosecond range of pandas, in UTC or in ``timezone``
    (:func:`_representable`), is unread before pandas converts it. Pure.
    """
    iso = iso.where(_representable(iso, timezone), "")
    aware = _nanoseconds(pd.to_datetime(iso.where(has_offset, ""), utc=True, format="ISO8601", errors="coerce"))
    naive = _nanoseconds(pd.to_datetime(iso.where(~has_offset, ""), format="ISO8601", errors="coerce"))
    local = naive.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    instants = pd.DatetimeIndex(pd.Series(local).where(~has_offset, pd.Series(aware.tz_convert(timezone))))
    unread = (iso == "").to_numpy() | np.where(has_offset, aware.isna(), naive.isna())
    return instants.as_unit("ns"), unread, naive


def measurement_instants(raw, timezone: str, compact: bool = False) -> pd.DatetimeIndex:
    """Return each row's measurement time as :func:`to_local_index` reads it, or ``NaT`` where it cannot.

    The same text rules and conversion as :func:`to_local_index`, applied to
    every row on its own: a row that is missing, not a full date and time, or
    a local time that does not exist or is ambiguous in ``timezone`` gives
    ``NaT`` instead of an error, and rows with and without an offset may be
    mixed. The loaders use it while pages are still arriving, to see whether
    a page repeats a time already received; the frame builder reads the whole
    answer with :func:`to_local_index`, which gives every row the same
    instant. Pure.
    """
    iso, has_offset, _forms = _row_text(raw, compact)
    instants, _unread, _naive = _place_rows(iso, has_offset, timezone)
    return instants


def instant_keys(instants: pd.DatetimeIndex) -> list[int | None]:
    """Return each time as nanoseconds since the epoch (UTC), equal for equal instants; ``None`` for ``NaT``. Pure."""
    index = pd.DatetimeIndex(instants).as_unit("ns")
    return [None if absent else int(value) for value, absent in zip(index.asi8, index.isna(), strict=True)]


def to_local_index(raw, timezone: str, compact: bool = False) -> pd.DatetimeIndex:
    """Parse measurement times into a ``timezone``-aware, nanosecond ``DatetimeIndex``.

    Every time must be a full date and clock time in one of the forms of
    :data:`TIME_FORMS` (or, with ``compact=True``, exactly twelve digits
    ``YYYYMMDDHHMM``, :data:`COMPACT_FORM`); each row is matched, rewritten
    and parsed on its own as ISO 8601, so rows may differ in fraction and offset spelling. Times that carry
    a UTC offset (``+09:00``, ``Z``) are converted to ``timezone``; times
    without one are read as local wall-clock times of ``timezone``. Each row
    gets the instant :func:`measurement_instants` gives it. Pure function.

    Raises
    ------
    ValueError
        If a time is missing (``None``, NaN, blank), is not a full date and
        time (a clock alone, a date alone, a bare hour), cannot be parsed, or
        lies outside the nanosecond range of pandas in UTC or in ``timezone``
        (the message names the row positions, not the text), the column mixes
        times with and without an offset, or a local time does not exist or is
        ambiguous in ``timezone`` (the 1987–1988 Korean daylight-saving
        changes; the message names the row positions with those times). No row is dropped, no date or
        clock is supplied, and no guess is made about which offset was meant.
    """
    iso, has_offset, forms = _row_text(raw, compact)
    instants, unread, naive = _place_rows(iso, has_offset, timezone)
    unread_rows = np.flatnonzero(unread)
    if len(unread_rows):
        raise ValueError(
            f"Measurement times are missing or cannot be read at {_rows_named(unread_rows)} (0-based positions in "
            f"the response); each needs a full date and time, {forms}, inside the nanosecond range of pandas "
            "(1677-09-21 to 2262-04-11, in UTC and in local time); no row is dropped."
        )
    if has_offset.any() and not has_offset.all():
        raise ValueError("Measurement times mix values with and without a UTC offset; cannot place them in time.")
    unplaceable = np.flatnonzero(instants.isna() & naive.notna())
    if len(unplaceable):
        shown = ", ".join(f"row {i} ({naive[i]})" for i in unplaceable[:5])
        raise ValueError(
            f"Local times that do not exist or are ambiguous in {timezone} (daylight-saving change) at {shown}"
            + (f" and {len(unplaceable) - 5} more" if len(unplaceable) > 5 else "")
            + " (0-based positions in the response, with the local time of each); no row is dropped."
        )
    return instants


def require_within_days(stamps: pd.DatetimeIndex, days: tuple[str, str], timezone: str, service: str) -> None:
    """Raise ``ValueError`` unless every time lies on a local day from ``days[0]`` to ``days[1]`` (inclusive).

    ``stamps`` are aware times in response order; ``days`` are ISO calendar
    days (as :func:`normalize_day` returns them). The local calendar day in
    ``timezone`` is compared, so ``2023-12-31T15:00Z`` is on 2024-01-01 in
    ``Asia/Seoul``. A time outside the requested days means the answer is not
    the one asked for (another period, or mislabelled times), so the whole
    answer is refused rather than trimmed: the message names the requested
    days and, for up to five offending rows, the 0-based row position with
    the local date it lies on (``row 0 (2023-12-31)``), not the time. Pure.
    """
    first, last = (dt.date.fromisoformat(day) for day in days)
    local_days = np.asarray(pd.DatetimeIndex(stamps).tz_convert(timezone).date)
    outside = np.flatnonzero((local_days < first) | (local_days > last))
    if len(outside):
        shown = ", ".join(f"row {i} ({local_days[i].isoformat()})" for i in outside[:5])
        more = f" and {len(outside) - 5} more" if len(outside) > 5 else ""
        raise ValueError(
            f"{service} measurement times fall outside the requested days {days[0]} to {days[1]} ({timezone}) at "
            f"{shown}{more} (0-based positions in the response, with the local date of each); the answer does not "
            "match the request, so nothing is returned or cached."
        )


def require_unique_times(stamps: pd.DatetimeIndex, service: str) -> None:
    """Raise ``ValueError`` if a measurement time occurs more than once in an answer.

    ``stamps`` are the aware times of every row of every page, in response
    order. Times are compared as instants, so ``2024-01-01T00:00+09:00`` and
    ``2023-12-31T15:00Z`` are the same time. A repeated time means the answer
    holds a page served again (in any order or number spelling) or two
    readings for one instant; which one is right is not guessed, so the whole
    answer is refused. The message names up to five repeated times (ISO 8601
    with the Asia/Seoul or given offset) and the 0-based row positions of each.
    Pure.
    """
    index = pd.DatetimeIndex(stamps)
    repeated = index.duplicated(keep=False)
    if not repeated.any():
        return
    positions: dict[pd.Timestamp, list[int]] = {}
    for position in np.flatnonzero(repeated):
        positions.setdefault(index[position], []).append(int(position))
    shown = "; ".join(
        f"{stamp.isoformat()} at rows {', '.join(str(i) for i in rows)}" for stamp, rows in list(positions.items())[:5]
    )
    more = f" and {len(positions) - 5} more repeated times" if len(positions) > 5 else ""
    raise ValueError(
        f"{service} answer repeats a measurement time: {shown}{more} (0-based positions in the response, all pages); "
        "which reading is right cannot be told, so nothing is returned or cached."
    )


def write_cache_atomically(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` as CSV to ``path`` so that ``path`` either does not exist or holds the whole frame.

    The rows are written to a temporary file in the same directory, which is
    closed and then renamed onto ``path`` with ``os.replace`` (atomic on one
    file system). If anything fails after the temporary file is created
    (closing its descriptor, a full disk, an interrupted write, the rename),
    the temporary file is removed and the error is raised; no partial cache
    is ever left under the final name, and no temporary file is left beside it.
    A zone-aware ``DatetimeIndex`` is written in UTC (``+00:00``), which
    :func:`read_cached_frame` converts back to the zone: offsets with
    seconds (Seoul's local mean time before 1908 is +08:27:52 in pandas 3)
    are not ISO 8601 text that the reader could parse.
    """
    path = Path(path)
    if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None:
        frame = frame.set_axis(frame.index.tz_convert("UTC"))
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        os.close(descriptor)
        frame.to_csv(temporary)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def require_filled(values: pd.Series, field: str, service: str) -> None:
    """Raise ``ValueError`` if any entry of ``values`` is missing (``None``, NaN) or blank text.

    Call it on each part of a measurement time *before* the parts are joined,
    so a blank part is never padded into a valid-looking time. The message
    names ``field`` and the 0-based row positions, never the values. Pure.
    """
    absent = values.isna().to_numpy()
    text = values.astype(object).where(~absent, "").map(lambda v: str(v).strip())
    blank = np.flatnonzero(absent | (text == "").to_numpy())
    if len(blank):
        shown = ", ".join(str(i) for i in blank[:5])
        raise ValueError(
            f"{service} {field} is missing or blank at row {shown}"
            + (f" and {len(blank) - 5} more" if len(blank) > 5 else "")
            + " (0-based positions in the response); no row is dropped."
        )


def finite_readings(values: pd.Series) -> pd.Series:
    """Return ``values`` as floats with every entry that is not a finite number set to NaN.

    Text that is not a number, blanks, ``±inf`` and booleans (JSON
    ``true``/``false``, which ``pandas.to_numeric`` would read as 1 and 0) are
    not observations: they become NaN, i.e. missing, so the missing flags and
    the gap rules apply to them. Pure function.
    """
    series = pd.Series(values)
    boolean = series.map(lambda v: isinstance(v, (bool, np.bool_))).to_numpy(dtype=bool)
    numbers = pd.to_numeric(series.mask(boolean), errors="coerce").astype(float)
    return numbers.where(np.isfinite(numbers))


def read_cached_frame(path, timezone: str, flag_columns) -> pd.DataFrame:
    """Read a loader cache file back into the frame that was written.

    The ``datetime`` index is parsed as ISO 8601 entry by entry (times with
    and without fractional seconds may alternate) through UTC and converted to
    ``timezone``, so it has the original dtype, zone and instants even when the file holds
    rows on both sides of a daylight-saving change (mixed offsets). Columns in
    ``flag_columns`` are restored to ``bool``. Floats are parsed exactly, so
    every value comes back bit for bit (pandas 2's default fast parser can be
    one unit in the last place off, e.g. for 2.777777777777778e305; pandas 3
    is exact by default). Reads ``path`` only.
    """
    cached = pd.read_csv(path, index_col="datetime", **_EXACT_FLOATS)
    # ISO 8601 per entry: pandas 2.2 writes 00:00:00 without a fraction and 00:01:00.5 with one,
    # and inferring a single format from the first row would reject the second.
    index = pd.DatetimeIndex(pd.to_datetime(cached.index, format="ISO8601", utc=True))
    index = index.tz_convert(timezone).as_unit("ns")
    cached.index = index.rename("datetime")
    return cached.astype({c: bool for c in flag_columns if c in cached.columns})


def missing_fraction(series: pd.Series) -> float:
    """Return the fraction of entries of ``series`` that are NaN.

    An empty series counts as fully missing (``1.0``). Pure function.
    """
    if len(series) == 0:
        return 1.0
    return float(series.isna().mean())


def warn_if_mostly_missing(fraction: float, label: str, threshold: float = MOSTLY_MISSING_THRESHOLD) -> None:
    """Emit a ``UserWarning`` when ``fraction`` exceeds ``threshold``.

    Call this with the fraction measured on the raw readings, before any
    filling, so the warning is reachable whenever the data are poor.

    Effects
    -------
    Calls ``warnings.warn`` once with the percentage and ``label``.
    """
    if fraction > threshold:
        warnings.warn(
            f"{label}: {fraction:.1%} of the readings are missing before filling (threshold {threshold:.0%}); "
            "check data quality.",
            UserWarning,
            stacklevel=3,
        )


def interpolate_limited(series: pd.Series, max_gap_hours: float) -> tuple[pd.Series, pd.Series]:
    """Linearly interpolate short interior gaps of a time-indexed series.

    A run of missing values is filled only when the two observed values that
    bracket it are at most ``max_gap_hours`` apart in time. Longer gaps, and
    missing values before the first or after the last observation, stay NaN;
    nothing is extrapolated or copied across a long gap.

    Parameters
    ----------
    series:
        Floating-point series with a sorted ``DatetimeIndex`` without
        duplicates.
    max_gap_hours:
        Largest allowed time between the two observations bracketing a gap.
        The span is the difference of the two observation times, compared
        with ``pandas.Timedelta(hours=max_gap_hours)`` (nanosecond
        resolution), so a gap exactly at the limit is bridged whatever rows
        come before it. ``inf``, or a limit beyond the ``Timedelta`` range,
        bridges every interior gap; NaN bridges none.

    Returns
    -------
    (values, filled)
        ``values`` is a copy of ``series`` with the bridgeable gaps filled;
        ``filled`` is a boolean series, ``True`` where a value was
        reconstructed. A filled value is ``w_left * left + w_right * right``
        with ``w_left = (t_right - t) / (t_right - t_left)`` and
        ``w_right = (t - t_left) / (t_right - t_left)``: each weight is its
        own integer distance (in the index's unit, of the gap's own
        neighbours; no other row changes it) over the span, so the small
        weight at either end of a long gap keeps its full relative precision
        (``1 - w`` would lose it). It lies between the two finite observations
        (up to rounding) and is normally finite (the midpoint of -1e308 and 1e308 is 0, not
        the ``inf`` that ``right - left`` would give). A reconstructed
        value that is not finite (a caller passed an ``inf`` observation;
        the loaders never do) is left missing and not flagged as filled.

    Raises
    ------
    ValueError
        If ``max_gap_hours`` is negative.
    """
    if max_gap_hours < 0:
        raise ValueError("max_gap_hours must be non-negative")
    values = series.astype(float).copy()
    filled = pd.Series(False, index=values.index)
    missing = values.isna().to_numpy()
    if not missing.any() or missing.all():
        return values, filled

    index = pd.DatetimeIndex(values.index)
    observed_at = index[~missing]
    right = observed_at.searchsorted(index[missing])
    inside = (right > 0) & (right < len(observed_at))
    # Which gaps may be bridged is decided on the observation times themselves:
    # their difference is an exact Timedelta (in the index's own unit), compared
    # with the limit as a Timedelta. Float hours measured from the first row would
    # make an exactly-at-the-limit gap depend on how far that row lies before it.
    bridge = inside.copy()
    if np.isnan(max_gap_hours):  # no comparison holds, as with a float span
        bridge[:] = False
    else:
        try:
            limit: pd.Timedelta | None = pd.Timedelta(hours=max_gap_hours)
        except (OverflowError, ValueError):  # inf or beyond the Timedelta range (pandas 3: OutOfBoundsTimedelta)
            limit = None
        if limit is not None:
            span = observed_at[right[inside]] - observed_at[right[inside] - 1]
            bridge[inside] = np.asarray(span <= limit, dtype=bool)

    # Interpolation weights: each is its own distance over the span, the distances taken between
    # the neighbouring times as exact integers in the index's own unit (no other row enters):
    # w_left = (right - missing) / span, w_right = (missing - left) / span. Float hours since
    # the first row would round distinct times together, and 1 - w_right would lose the small
    # weight at the far end of a long gap (1 ns before the right end of 152 days is 1.0).
    observed_v = values.to_numpy()[~missing]
    before = np.clip(right - 1, 0, len(observed_at) - 1)
    after = np.clip(right, 0, len(observed_at) - 1)
    elapsed = (index[missing] - observed_at[before]).asi8
    remaining = (observed_at[after] - index[missing]).asi8
    span_t = np.asarray(elapsed + remaining, dtype=float)
    weight_left = np.divide(remaining.astype(float), span_t, out=np.zeros_like(span_t), where=span_t > 0)
    weight_right = np.divide(elapsed.astype(float), span_t, out=np.zeros_like(span_t), where=span_t > 0)

    # Convex combination of the two bracketing observations: never forms their difference, so it
    # cannot overflow (numpy.interp computes ``right - left``, which is inf for -1e308 and 1e308).
    with np.errstate(over="ignore", invalid="ignore"):
        reconstructed = weight_left * observed_v[before] + weight_right * observed_v[after]
    # Bounded by the two observations, so finite; a value that is not (a rounding at the edge of
    # the float range) is left missing and unfilled rather than stored as inf.
    bridge &= np.isfinite(reconstructed)
    positions = np.flatnonzero(missing)[bridge]
    values.iloc[positions] = reconstructed[bridge]
    filled.iloc[positions] = True
    return values, filled
