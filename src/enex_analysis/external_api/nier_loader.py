"""NIER real-time water-quality loader (water temperature).

Like the KMA loader, it returns measured values with explicit quality columns:
missingness is counted before filling, only short interior gaps are
interpolated, and reconstructed values are flagged.
"""

from __future__ import annotations

import logging
import urllib.parse
from pathlib import Path

import pandas as pd
import requests  # noqa: F401  (tests replace requests.get through this module)

from ..tmhp import calc_util as cu
from . import resolve_api_key
from ._http import check_result_code, fetch_json
from ._quality import (
    DEFAULT_MAX_GAP_HOURS,
    cache_token,
    finite_readings,
    instant_keys,
    interpolate_limited,
    measurement_instants,
    missing_fraction,
    normalize_period,
    read_cached_frame,
    require_filled,
    require_unique_times,
    require_within_days,
    to_local_index,
    warn_if_mostly_missing,
    write_cache_atomically,
)
from ._response import (
    Collected,
    Page,
    collect_pages,
    envelope,
    member,
    page_number,
    refuse_if_stopped_early,
    rows,
    total_count,
)

logger = logging.getLogger(__name__)

CACHE_DIR = Path("00_data/.api_cache")
# v4: files written by v3 may hold gaps bridged beyond max_gap_hours (pandas 3 indexes in
# us/ms/s were measured as if in ns) and a fixed-offset index; they are never read.
# v5: files written by v4 may hold non-finite readings reported as observed, and frames
# built after a row with a missing or off-grid time was dropped; they are never read.
# v6: files written by v5 may hold a partial answer cached as complete, boolean readings
# counted as values, or (NIER) a row with a blank hour read as midnight; they are never read.
# v7: files written by v6 may hold a repeated page cached as a complete answer, a clock-only
# or date-only time completed with the run date or midnight, or rows outside the requested
# days; they are never read.
# v8: files written by v7 may hold an msr_dt of ten or eleven digits read with a guessed
# time (strptime's one-digit fields); they are never read.
# v9: files written by v8 may hold times read from a field that is not a measurement time
# (``updateTime``, picked as the first field whose name held "date" or "time"), readings of
# rows spelling the temperature differently replaced by interpolated values, an answer whose
# repeated times were collapsed keeping the first row, an inf filled between extreme values,
# or only the first rows of an interrupted write; they are never read.
# v10: files written by v9 may hold a row without the temperature field (``M38 `` for ``M38``)
# read as a missing reading and filled by interpolation, or a fill between sub-second times
# weighted by float hours since the first row (2 instead of 5 between 2 and 8 one nanosecond
# either side, after a row months earlier); they are never read.
# v11: files written by v10 may hold a time wrapped from 2262 to 1677 by pandas 2's UTC
# conversion, or a fill whose small weight at the far end of a long gap was lost to ``1 - w``
# (0.0 where 1.0 belongs); they are never read.
# v12: files written by v11 may hold times before 1908-04-01 00:02:08 (Seoul's local mean time),
# placed at an instant that depends on the time-zone database of the pandas that wrote them
# (+08:28 or +08:27:52), or a fill of 0 between observations so far apart that the sum of the
# two distances overflowed int64 nanoseconds; they are never read.
CACHE_VERSION = "v12"
# The measurement-time layouts the service is known to use, as (fields, how they are read).
# An answer must use exactly one of them; any other field (``updateTime``, ...) is ignored.
TIME_SCHEMES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("msrDate", "msrTime"), "date + hour"),
    (("MSR_DATE", "MSR_TIME"), "date + hour"),
    (("msrDate",), "full date and time"),
    (("MSR_DATE",), "full date and time"),
    (("msr_dt",), "YYYYMMDDHHMM"),
)
_TIME_FIELDS = tuple(sorted({field for fields, _ in TIME_SCHEMES for field in fields}))
# Names under which the service reports the water temperature (°C); an answer uses exactly one.
TEMPERATURE_FIELDS = ("M38", "m38", "ITEM_TEMP")
PAGE_SIZE = 999
REQUEST_TIMEOUT_S = 30
URL = "https://apis.data.go.kr/1480523/WaterQualityService/getRealTimeWaterQualityList"
TIMEZONE = "Asia/Seoul"
_FLAG_COLUMNS = ("Ts_missing", "Ts_filled")


def get_nier_api_key(api_key: str | None = None) -> str:
    """Return the NIER service key from ``api_key`` or ``NIER_API_KEY``.

    Raises ``MissingApiKeyError`` (a ``RuntimeError``) when neither is set.
    No key is built into the package.
    """
    return resolve_api_key(api_key, "NIER_API_KEY", "NIER")


def _fetch_nier_items(start_date: str, end_date: str, station_code: str, api_key: str) -> Collected:
    """Download every page of water-quality rows for the period.

    Preconditions: ``api_key`` is a non-empty service key.
    Result: the raw row dictionaries in the order served, and whether paging
    stopped early at a repeated or unreadable time (:class:`~._response.Collected`).
    Effects: one HTTP GET per page, each with ``REQUEST_TIMEOUT_S``.
    Failures: ``ServiceConnectionError`` (a ``ConnectionError``) on a transport
    failure or a non-200 status; ``ServiceResponseError`` (a ``ValueError``) on
    an undecodable body, a service error code, a body of an unexpected shape,
    a total count or page number that is not a whole number in range, a page
    that reports another page number than requested, or a number of rows
    different from the announced total (a partial answer); ``ValueError`` on
    an answer that announces and holds no rows. Paging stops at the first
    page that repeats a measurement time already received or earlier on the
    same page, the times read as :func:`build_nier_frame` reads them (so the
    hours ``"0"``, ``"00"``, ``"0 "`` and the integer 0 of one date are one time);
    a page served again costs one request, and the rows are then returned
    for the frame builder to refuse. Paging also stops at the first page
    holding a time that cannot be read, which the frame builder refuses too.
    No message or exception chain contains the key: the request URL is never
    shown, and a service error is reported by its result code with a message
    written in this package, never with text from the response.
    """
    start_day, end_day = normalize_period(start_date, end_date)
    start_dt = pd.Timestamp(start_day).strftime("%Y%m%d000000")
    end_dt = pd.Timestamp(end_day).strftime("%Y%m%d235959")
    service_key = urllib.parse.unquote(api_key)

    secrets = (api_key, service_key)

    def fetch_page(page_no: int) -> Page:
        params = {
            "serviceKey": service_key,
            "pageNo": page_no,
            "numOfRows": PAGE_SIZE,
            "resultType": "JSON",
            "siteId": station_code,
            "startDate": start_dt,
            "endDate": end_dt,
        }
        data = envelope("NIER", fetch_json("NIER", URL, params, secrets, REQUEST_TIMEOUT_S))
        root = member("NIER", data, "getRealTimeWaterQualityList")
        header = member("NIER", root, "header")
        # Only the result code is read; the service's message text is never shown.
        check_result_code("NIER", header.get("code"), secrets)
        return Page(
            rows("NIER", root.get("item")),
            total_count("NIER", root.get("totalCount")),
            page_number("NIER", root.get("pageNo")),
        )

    collected = collect_pages("NIER", fetch_page, instants=_page_instants)
    if not collected.items:
        raise ValueError(f"No NIER data found for {start_date} to {end_date}.")
    return collected


def _schemes_text() -> str:
    """Return the accepted time schemes as text for error messages."""
    return "; ".join(f"{' + '.join(fields)} ({form})" for fields, form in TIME_SCHEMES)


def _time_scheme(columns) -> tuple[str, ...]:
    """Return the fields of the one time scheme an answer uses, or raise ``ValueError``.

    ``columns`` are the field names of all rows. The known time fields among
    them must be exactly the fields of one entry of :data:`TIME_SCHEMES`:
    none, a part of a scheme (``MSR_TIME`` alone) or fields of two schemes
    (``msrDate`` with ``msr_dt``) is an error naming the known fields found
    and the accepted schemes. Fields outside the schemes are not considered.
    """
    known = sorted({field for fields, _ in TIME_SCHEMES for field in fields} & {str(c) for c in columns})
    for fields, _ in TIME_SCHEMES:
        if sorted(fields) == known:
            return fields
    found = ", ".join(known) if known else "none"
    raise ValueError(
        f"NIER answer does not use exactly one measurement-time scheme (time fields found: {found}); "
        f"accepted, exactly one of: {_schemes_text()}. No other field is read as the measurement time."
    )


def _field_names(items: list[dict]) -> set[str]:
    """Return the field names that occur in any row."""
    return {str(name) for row in items for name in row}


def _values(items: list[dict], field: str) -> pd.Series:
    """Return the raw value of ``field`` in each row as an object series (``None`` where a row lacks it)."""
    return pd.Series([row.get(field) for row in items], dtype=object)


def _require_in_every_row(items: list[dict], field: str, role: str) -> None:
    """Raise ``ValueError`` naming ``field`` and the 0-based rows that do not carry it.

    Presence is checked on the row objects themselves, not on a table of all
    fields: a row whose ``field`` holds ``null`` carries it (a missing
    reading), a row without the name (or with another spelling such as
    ``"M38 "``) does not.
    """
    absent = [position for position, row in enumerate(items) if field not in row]
    if absent:
        shown = ", ".join(str(i) for i in absent[:5]) + (f" and {len(absent) - 5} more" if len(absent) > 5 else "")
        raise ValueError(
            f"NIER {role} field '{field}' is absent from row {shown} (0-based positions in the response); every "
            "row must carry it under exactly this name (a null value is a missing reading, an absent field is not "
            "read as one)."
        )


def _parts(values: pd.Series) -> pd.Series:
    """Return each value as stripped text, ``""`` where it is missing (``None``, NaN) or blank."""
    absent = values.isna().to_numpy()
    return values.where(~absent, "").map(lambda v: str(v).strip())


def _time_text(items: list[dict], fields: tuple[str, ...]) -> pd.Series:
    """Return each row's measurement-time text under the scheme ``fields``.

    A date and an hour are joined as ``<date> <HH>:00:00``, the hour
    stripped and padded to two digits (``"0"``, ``"00"``, ``"0 "`` and the integer
    0 are all ``00``); a row whose date or hour is missing or blank gives
    ``""`` (unreadable), so a blank hour is never padded into midnight. A
    single field is returned as it is. The frame builder and the paging
    check both read times through this function.
    """
    if len(fields) == 2:
        dates, hours = (_parts(_values(items, field)) for field in fields)
        joined = dates + " " + hours.map(lambda hour: hour.zfill(2)) + ":00:00"
        return joined.where((dates != "") & (hours != ""), "")
    return _values(items, fields[0])


def _read_times(items: list[dict], fields: tuple[str, ...], strict: bool) -> pd.DatetimeIndex:
    """Read the measurement times of ``items`` under the scheme ``fields``: strictly, or ``NaT`` where unreadable."""
    text, compact = _time_text(items, fields), fields == ("msr_dt",)
    if strict:
        source = "NIER field" + ("s " if len(fields) > 1 else " ") + " + ".join(f"'{field}'" for field in fields)
        return to_local_index(text, TIMEZONE, source, compact=compact)
    return measurement_instants(text, TIMEZONE, compact=compact)


def _page_instants(rows: list[dict]) -> list[int | None]:
    """Return each row's measurement time as an instant key, ``None`` where the row's time cannot be read.

    Each row is read under the scheme its own time fields form; a row whose
    fields form no scheme, or whose time cannot be read, gives ``None``. An
    answer the frame builder accepts uses one scheme in every row, so it
    reads every row to the same instant.
    """
    keys: list[int | None] = [None] * len(rows)
    groups: dict[tuple[str, ...], list[int]] = {}
    for position, row in enumerate(rows):
        groups.setdefault(tuple(sorted(field for field in _TIME_FIELDS if field in row)), []).append(position)
    for known, positions in groups.items():
        fields = next((fields for fields, _ in TIME_SCHEMES if tuple(sorted(fields)) == known), None)
        if fields is None:
            continue
        times = _read_times([rows[i] for i in positions], fields, strict=False)
        for position, key in zip(positions, instant_keys(times), strict=True):
            keys[position] = key
    return keys


def _parse_timestamps(items: list[dict]) -> pd.DatetimeIndex:
    """Return the measurement time of each row (``Asia/Seoul``) from the one scheme the answer uses.

    Schemes (:data:`TIME_SCHEMES`): ``msrDate`` + ``msrTime`` or ``MSR_DATE``
    + ``MSR_TIME`` (a date and an hour, joined as ``<date> <HH>:00:00``); a
    single ``msrDate`` or ``MSR_DATE`` holding a full date and time; ``msr_dt``
    as exactly twelve digits ``YYYYMMDDHHMM``. No other field (``updateTime``,
    anything whose name merely contains "date" or "time") is read.

    Raises ``ValueError`` when the answer uses none or more than one scheme
    (see :func:`_time_scheme`), a row does not carry every field of the
    scheme (named with the row positions), a date or hour field is missing
    or blank (checked separately, before they are joined, and named with the
    row positions), a time is not a full date and time (a clock or a date
    alone is never completed), a time lies outside the supported window, or
    a time cannot be placed (see
    :func:`~enex_analysis.external_api._quality.to_local_index`; the message
    names the fields of the scheme, e.g. ``'msrDate' + 'msrTime'``).
    """
    fields = _time_scheme(_field_names(items))
    for field in fields:
        _require_in_every_row(items, field, "measurement-time")
    if len(fields) == 2:
        # Each part is checked on its own: a blank hour must not be padded to "00" (midnight).
        for field in fields:
            require_filled(_values(items, field), field, "NIER")
    return _read_times(items, fields, strict=True)


def build_nier_frame(
    items: list[dict],
    station_code: str = "",
    max_gap_hours: float = DEFAULT_MAX_GAP_HOURS,
    days: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """Turn raw NIER rows into a quality-flagged water-temperature frame.

    Parameters
    ----------
    items:
        Row dictionaries with the fields of one time scheme
        (:data:`TIME_SCHEMES`) and one water-temperature field, the same in
        every row: ``M38``, ``m38`` or ``ITEM_TEMP`` (°C). Every row carries
        each of these fields under exactly that name; ``null`` is a missing
        reading.
    station_code:
        Used only in messages.
    max_gap_hours:
        Largest time between the two observed values that bracket a gap that
        may be interpolated.
    days:
        First and last requested day (ISO ``YYYY-MM-DD``, local). When given,
        every row must lie on one of those local days.

    Returns
    -------
    pandas.DataFrame
        Index: the measurement times (``datetime64[ns, Asia/Seoul]``),
        sorted; every time occurs once. Times with a UTC offset are
        converted; times without one are local. Columns: ``Ts_C``, ``Ts_K`` (NaN where unknown),
        ``Ts_missing`` (no finite numeric raw reading: blank, text, ``±inf`` and
        booleans count as missing), ``Ts_filled`` (interpolated). No value is
        ``inf``.

    Raises
    ------
    ValueError
        If no temperature field, or more than one of ``M38``, ``m38`` and
        ``ITEM_TEMP``, occurs in the rows (rows are never merged across
        names), a row does not carry the temperature field or a field of the
        time scheme (the message names the field and the 0-based rows; checked
        on the row objects, so an absent field is not read as a missing
        reading), every reading is missing, the answer does not use exactly one
        time scheme, a date or hour field is blank, a time is missing, is not
        a full date and time, lies outside the supported window or cannot be
        placed (the message names the scheme's fields), a time occurs more than once
        (see :func:`~enex_analysis.external_api._quality.require_unique_times`),
        or, with ``days``, a time lies outside the requested days.

    Effects
    -------
    Emits a ``UserWarning`` when more than half of the raw readings are
    missing (measured before filling).
    """
    present = [c for c in TEMPERATURE_FIELDS if c in _field_names(items)]
    if len(present) != 1:
        found = ", ".join(present) if present else "none"
        raise ValueError(
            f"NIER answer must name the water temperature with exactly one of {', '.join(TEMPERATURE_FIELDS)} "
            f"in every row (found: {found}); rows spelled differently are not merged."
        )
    (temp_col,) = present
    _require_in_every_row(items, temp_col, "water-temperature")

    stamps = _parse_timestamps(items)
    if days is not None:
        require_within_days(stamps, days, TIMEZONE, "NIER")
    require_unique_times(stamps, "NIER")
    readings = pd.Series(_values(items, temp_col).to_numpy(), index=stamps).sort_index()

    # A non-finite or boolean reading is not an observation: it is missing like a blank.
    raw = finite_readings(readings)
    fraction = missing_fraction(raw)
    if fraction == 1.0:
        raise ValueError(
            f"NIER API returned data for station '{station_code}' but all Ts_C values are NaN — "
            f"check API column mapping (found column: '{temp_col}'). Cache not saved."
        )
    warn_if_mostly_missing(fraction, f"NIER water temperature (station '{station_code}')")
    values, filled = interpolate_limited(raw, max_gap_hours)
    return pd.DataFrame({"Ts_C": values, "Ts_K": cu.C2K(values), "Ts_missing": raw.isna(), "Ts_filled": filled})


def get_nier_water_temp(
    start_date: str,
    end_date: str,
    station_code: str = "S04005",
    api_key: str | None = None,
    max_gap_hours: float = DEFAULT_MAX_GAP_HOURS,
) -> pd.DataFrame:
    """Fetch NIER water temperature with explicit missing-data flags.

    Parameters
    ----------
    start_date, end_date:
        First and last day, anything ``pandas.Timestamp`` accepts
        (``2024-01-01``, ``2024/01/01``, ...). Whole days are requested.
        Both must lie from 1908-04-01 to 2099-12-31, the local days of the
        supported window (:data:`~enex_analysis.external_api._quality.WINDOW_TEXT`):
        before 1908-04-01 00:02:08 Seoul kept local mean time, whose offset
        differs between time-zone databases (pytz +08:28, zoneinfo
        +08:27:52), so pandas 2 and 3 would place its times apart; a day
        outside is a ``ValueError`` naming the argument, before any request.
        ``start_date`` may be the same day as ``end_date`` but not a later
        one (times of day are dropped first); a later start day is a
        ``ValueError`` naming both days, before the cache lookup and any
        request.
    station_code:
        NIER site id.
    api_key:
        Service key; defaults to the ``NIER_API_KEY`` environment variable.
        Only needed on a cache miss.
    max_gap_hours:
        See :func:`build_nier_frame`.

    Returns
    -------
    pandas.DataFrame
        The frame of :func:`build_nier_frame`.

    Effects
    -------
    Reads or writes ``CACHE_DIR`` (the file name carries the format version and
    ``max_gap_hours``, so a call with another limit never reuses another call's
    frame; caches written by earlier format versions, including v3 files that
    may hold over-bridged gaps, v4 files that may hold unchecked values, v6
    files that may hold a repeated page, completed times or rows outside the
    requested days, v7 files that may hold a misread ``msr_dt``, v8 files
    that may hold times read from ``updateTime``, merged temperature fields,
    collapsed repeated times or ``inf``, and v9 files that may hold a row
    without the temperature field filled by interpolation or a sub-second
    fill weighted by an earlier row, and v10 files that may hold a wrapped
    date or a fill that lost the small weight of a long gap, and v11 files
    that may hold a time before the supported window placed by another
    time-zone database or a fill of 0 across an overflowing span, are not
    reused) and may issue HTTP
    requests. On a cache hit no key is needed and nothing is requested. The
    file is written to a temporary name and renamed when complete, so an
    interrupted write leaves no cache behind. Nothing is written when the
    answer is refused, nor when paging stopped at a repeated or unreadable
    time (even if the frame builder accepted the rows).
    A cache file whose ``Ts_C`` is entirely NaN is treated as a miss: it is
    deleted (with a log warning) and the data are fetched again.

    Raises
    ------
    MissingApiKeyError
        On a cache miss without a key; no request is sent.
    ServiceConnectionError, ServiceResponseError, ValueError
        On transport, service or data failure (the first two subclass
        ``ConnectionError`` and ``ValueError``; neither message nor chain holds
        the key), or when no reading is valid.
    """
    start_day, end_day = normalize_period(start_date, end_date)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    gap = f"gap{cache_token(max_gap_hours)}"
    cache_path = CACHE_DIR / f"nier_{CACHE_VERSION}_{station_code}_{start_day}_{end_day}_{gap}.csv"

    if cache_path.exists():
        cached = read_cached_frame(cache_path, TIMEZONE, _FLAG_COLUMNS)
        if "Ts_C" in cached.columns and bool(cached["Ts_C"].isna().all()):
            logger.warning("NIER cache %s has no valid Ts_C value; discarding it and fetching again.", cache_path)
            cache_path.unlink()
        else:
            logger.info("Loading NIER water data from cache: %s", cache_path)
            return cached

    key = get_nier_api_key(api_key)
    collected = _fetch_nier_items(start_day, end_day, station_code, key)
    frame = build_nier_frame(
        collected.items, station_code=station_code, max_gap_hours=max_gap_hours, days=(start_day, end_day)
    )
    refuse_if_stopped_early(collected, "NIER")
    frame.index.name = "datetime"
    write_cache_atomically(frame, cache_path)
    return frame
