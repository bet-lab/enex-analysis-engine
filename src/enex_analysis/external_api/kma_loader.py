"""Korea Meteorological Administration (KMA) ASOS hourly weather loader.

The loader returns the measured series with explicit quality columns instead of
a gap-free series: missing readings are counted before anything is filled, only
short interior temperature gaps are interpolated, and every reconstructed or
absent value is flagged.
"""

from __future__ import annotations

import logging
import urllib.parse
from pathlib import Path

import numpy as np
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
# v8: files written by v7 may hold an answer whose repeated times were collapsed keeping the
# first row (a page served again in another order or number spelling, cached as complete),
# an irradiance of inf from an overflowing unit conversion, an inf filled between extreme
# temperatures, or only the first rows of an interrupted write; they are never read.
# v9: files written by v8 may have lost a local on-the-hour reading where Seoul's offset changed
# by 30 minutes (1912-01-01, 1954-03-21, 1961-08-10: off the hourly grid of the first row, dropped
# by the reindex), hold a time wrapped from 2262 to 1677 by pandas 2's UTC conversion, or a fill whose
# small weight at the far end of a long gap was lost to ``1 - w``; they are never read.
# v10: files written by v9 may hold times before 1908-04-01 00:02:08 (Seoul's local mean time),
# placed at an instant that depends on the time-zone database of the pandas that wrote them
# (+08:28 or +08:27:52), so another pandas reads them back seconds or a day apart; they are never read.
CACHE_VERSION = "v10"
# The field every KMA row carries its measurement time in.
TIME_FIELD = "tm"
_HOUR_NS = 3_600_000_000_000
# MJ/m² accumulated over one hour to mean W/m²: one factor, applied once, so a large finite
# reading is not pushed through an intermediate in J/m² that overflows.
MJ_PER_HOUR_TO_W = cu.MJ2J * cu.s2h
PAGE_SIZE = 999
REQUEST_TIMEOUT_S = 30
URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
TIMEZONE = "Asia/Seoul"
_FLAG_COLUMNS = ("T0_missing", "T0_filled", "ghi_missing", "ghi_night_assumed")


def get_kma_api_key(api_key: str | None = None) -> str:
    """Return the KMA service key from ``api_key`` or ``KMA_API_KEY``.

    Raises ``MissingApiKeyError`` (a ``RuntimeError``) when neither is set.
    No key is built into the package.
    """
    return resolve_api_key(api_key, "KMA_API_KEY", "KMA")


def _fetch_kma_items(start_date: str, end_date: str, stn_id: int, api_key: str) -> Collected:
    """Download every page of hourly ASOS rows for the period.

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
    same page, the times read as :func:`build_kma_frame` reads them (so
    ``2024-01-01T00:00+09:00`` and ``2023-12-31T15:00:00Z`` are one time);
    a page served again costs one request, and the rows are then returned
    for the frame builder to refuse. Paging also stops at the first page
    holding a time that cannot be read, which the frame builder refuses too.
    No message or exception chain contains the key: the request URL is never
    shown, and a service error is reported by its result code with a message
    written in this package, never with text from the response.
    """
    start_day, end_day = normalize_period(start_date, end_date)
    start_dt = pd.Timestamp(start_day).strftime("%Y%m%d")
    end_dt = pd.Timestamp(end_day).strftime("%Y%m%d")
    # requests encodes parameters itself, so pass the key in decoded form.
    service_key = urllib.parse.unquote(api_key)

    secrets = (api_key, service_key)

    def fetch_page(page_no: int) -> Page:
        params = {
            "serviceKey": service_key,
            "pageNo": page_no,
            "numOfRows": PAGE_SIZE,
            "dataType": "JSON",
            "dataCd": "ASOS",
            "dateCd": "HR",
            "stnIds": str(stn_id),
            "endDt": end_dt,
            "endHh": "23",
            "startHh": "00",
            "startDt": start_dt,
        }
        data = envelope("KMA", fetch_json("KMA", URL, params, secrets, REQUEST_TIMEOUT_S))
        response = member("KMA", data, "response")
        header = member("KMA", response, "header")
        # Only the result code is read; the service's message text is never shown.
        check_result_code("KMA", header.get("resultCode"), secrets)
        body = member("KMA", response, "body")
        items = body.get("items")
        if isinstance(items, dict):
            items = items.get("item")
        return Page(
            rows("KMA", items), total_count("KMA", body.get("totalCount")), page_number("KMA", body.get("pageNo"))
        )

    collected = collect_pages(
        "KMA", fetch_page, instants=lambda rows: instant_keys(measurement_instants(_times(rows), TIMEZONE))
    )
    if not collected.items:
        raise ValueError(f"No KMA data found for {start_date} to {end_date}.")
    return collected


def _times(items: list[dict]) -> pd.Series:
    """Return the raw ``tm`` value of each row (``None`` where a row has none), as the time column of an answer."""
    return pd.Series([row.get(TIME_FIELD) for row in items], dtype=object)


def _assume_night(index: pd.DatetimeIndex, latitude: float, longitude: float) -> np.ndarray:
    """Return a boolean array, ``True`` where the sun stayed below the horizon all hour.

    KMA labels each hourly irradiance sum with the end of the hour, so the
    hour spans ``t-60 min`` to ``t``. The sun counts as down only when its
    elevation is at or below zero at the start, middle and end of that hour.
    """
    import pvlib

    elevations = [
        pvlib.solarposition.get_solarposition(index - pd.Timedelta(minutes=m), latitude, longitude)[
            "elevation"
        ].to_numpy()
        for m in (60, 30, 0)
    ]
    return np.asarray(np.max(np.vstack(elevations), axis=0) <= 0.0, dtype=bool)


def build_kma_frame(
    items: list[dict],
    max_gap_hours: float = DEFAULT_MAX_GAP_HOURS,
    latitude: float | None = None,
    longitude: float | None = None,
    days: tuple[str, str] | None = None,
) -> pd.DataFrame:
    """Turn raw KMA rows into a quality-flagged hourly frame.

    Parameters
    ----------
    items:
        Row dictionaries with ``tm`` (hour label), ``ta`` (°C) and optionally
        ``icsr`` (MJ/m² accumulated over the hour).
    max_gap_hours:
        Largest time between the two observed temperatures that bracket a
        gap that may be interpolated.
    latitude, longitude:
        Station position in degrees. When both are given, a missing
        irradiance in an hour with the sun below the horizon is set to 0 and
        flagged ``ghi_night_assumed``; without them no night is assumed.
    days:
        First and last requested day (ISO ``YYYY-MM-DD``, local). When given,
        every row must lie on one of those local days.

    Returns
    -------
    pandas.DataFrame
        Index: complete hourly ``Asia/Seoul`` grid (``datetime64[ns, Asia/Seoul]``)
        from the first to the last row, so absent hours are visible. Times
        with a UTC offset are converted; times without one are local. Columns: ``T0_K``, ``ghi`` (W/m²,
        NaN when unknown), ``T0_missing`` (no finite numeric raw reading: blank,
        text, ``±inf`` and booleans count as missing), ``T0_filled``
        (interpolated), ``ghi_missing`` (no finite, non-negative numeric raw
        irradiance, or one whose value in W/m² is not a finite number),
        ``ghi_night_assumed``. No value is ``inf``.

    Raises
    ------
    ValueError
        If no row has a ``tm`` field, no temperature was read at all, a time
        is missing, is not a full date and time, lies outside the supported
        window or cannot be placed (the message names the field ``tm``; see
        :func:`~enex_analysis.external_api._quality.to_local_index`), a time
        is not on the hour (it would vanish from the hourly grid; the message
        names the row and the time with its fractional seconds), a time
        on the hour is not a whole number of hours after the earliest time
        (the 30-minute Seoul offset changes of 1912-01-01, 1954-03-21 and
        1961-08-10; it would vanish from the grid too; the message names the
        row and its local time), a time occurs more than once (see
        :func:`~enex_analysis.external_api._quality.require_unique_times`), or,
        with ``days``, a time lies outside the requested days.

    Effects
    -------
    Emits a ``UserWarning`` when more than half of the raw hourly
    temperatures are missing (measured before filling).
    """
    df = pd.DataFrame(items)
    if TIME_FIELD not in df.columns:
        raise ValueError(
            f"KMA response: none of the {len(df)} rows has a 'tm' (measurement time) field; cannot place the readings."
        )
    stamps = to_local_index(_times(items), TIMEZONE, f"KMA field '{TIME_FIELD}'")
    if days is not None:
        require_within_days(stamps, days, TIMEZONE, "KMA")
    off_grid = np.flatnonzero(
        (stamps.minute != 0) | (stamps.second != 0) | (stamps.microsecond != 0) | (stamps.nanosecond != 0)
    )
    if len(off_grid):
        # isoformat keeps every fraction digit, down to the nanosecond: 01:00:00.500 is not shown as 01:00:00.
        shown = ", ".join(f"row {i} ({stamps[i].isoformat()})" for i in off_grid[:5])
        raise ValueError(
            f"KMA hourly times are not on the hour at {shown}"
            + (f" and {len(off_grid) - 5} more" if len(off_grid) > 5 else "")
            + " (0-based positions in the response); the hourly grid would drop them."
        )
    require_unique_times(stamps, "KMA")
    # The grid is built on absolute (zone-aware) times from the earliest row, so a daylight-saving
    # change never creates a non-existent or doubled hour. A local on-the-hour time that is not a
    # whole number of hours after that row (Seoul moved by 30 minutes on 1912-01-01, 1954-03-21
    # and 1961-08-10) is not on the grid: the reindex would drop it, so the answer is refused. Each
    # time's remainder modulo one hour (of its UTC instant) is compared with the earliest one's,
    # so no difference of two times is formed, and the rows named are those off that grid,
    # whatever the order of the response.
    remainders = stamps.asi8 % _HOUR_NS
    off_hours = np.flatnonzero(remainders != stamps.asi8.min() % _HOUR_NS)
    if len(off_hours):
        shown = ", ".join(f"row {i} ({stamps[i].isoformat()})" for i in off_hours[:5])
        raise ValueError(
            f"KMA hourly times are not a whole number of hours after the earliest one "
            f"({stamps.min().isoformat()}) at {shown}"
            + (f" and {len(off_hours) - 5} more" if len(off_hours) > 5 else "")
            + " (0-based positions in the response, with the local time of each; the UTC offset of "
            f"{TIMEZONE} changed by a fraction of an hour in between); the hourly grid would drop them, so nothing "
            "is returned or cached."
        )
    df = df.assign(_t=stamps).set_index("_t").sort_index()
    grid = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(grid)

    # A non-finite or boolean reading is not an observation: it is missing like a blank.
    raw_temp = finite_readings(df["ta"]) if "ta" in df.columns else pd.Series(np.nan, index=df.index)
    fraction = missing_fraction(raw_temp)
    if fraction == 1.0:
        raise ValueError("KMA response contains no valid temperature reading; nothing to report.")
    warn_if_mostly_missing(fraction, "KMA temperature")
    temp_c, temp_filled = interpolate_limited(raw_temp, max_gap_hours)

    raw_icsr = finite_readings(df["icsr"]) if "icsr" in df.columns else pd.Series(np.nan, index=df.index)
    # Negative values are missing-data sentinels; non-finite and boolean ones are not observations.
    raw_icsr = raw_icsr.where(raw_icsr >= 0)
    ghi = raw_icsr * MJ_PER_HOUR_TO_W
    # A finite reading above about 6.5e305 MJ/m² has no finite W/m² value: it is missing, never inf.
    ghi = ghi.where(np.isfinite(ghi))
    ghi_missing = ghi.isna()
    night = pd.Series(False, index=df.index)
    if latitude is not None and longitude is not None:
        night = pd.Series(_assume_night(df.index, latitude, longitude), index=df.index) & ghi_missing
        ghi = ghi.mask(night, 0.0)

    return pd.DataFrame(
        {
            "T0_K": cu.C2K(temp_c),
            "ghi": ghi,
            "T0_missing": raw_temp.isna(),
            "T0_filled": temp_filled,
            "ghi_missing": ghi_missing,
            "ghi_night_assumed": night,
        }
    )


def get_kma_weather_data(
    start_date: str,
    end_date: str,
    stn_id: int = 108,
    api_key: str | None = None,
    max_gap_hours: float = DEFAULT_MAX_GAP_HOURS,
    latitude: float | None = None,
    longitude: float | None = None,
) -> pd.DataFrame:
    """Fetch KMA ASOS hourly temperature and global horizontal irradiance.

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
    stn_id:
        ASOS station number.
    api_key:
        Service key; defaults to the ``KMA_API_KEY`` environment variable.
        Only needed on a cache miss.
    max_gap_hours, latitude, longitude:
        See :func:`build_kma_frame`.

    Returns
    -------
    pandas.DataFrame
        The frame of :func:`build_kma_frame`. Values the station did not
        report are NaN and flagged, never silently filled; callers choose how
        to treat flagged rows.

    Effects
    -------
    Reads or writes ``CACHE_DIR`` (the file name carries the format version,
    ``max_gap_hours`` and the position, so a call with other options never
    reuses another call's frame; caches written by earlier format versions,
    including v3 files that may hold over-bridged gaps, v4 files that may hold
    unchecked values, v6 files that may hold a repeated page, completed
    times or rows outside the requested days, v7 files that may hold
    collapsed repeated times or ``inf``, v8 files that may have lost a
    reading at a 30-minute offset change or hold a wrapped date, and v9
    files that may hold a time before the supported window placed by
    another time-zone database, are not reused) and may issue HTTP requests. On a cache hit no key is needed and nothing is requested.
    The file is written to a temporary name and renamed when complete, so an
    interrupted write leaves no cache behind. Nothing is written when the
    answer is refused, nor when paging stopped at a repeated or unreadable
    time (even if the frame builder accepted the rows).

    Raises
    ------
    MissingApiKeyError
        On a cache miss without a key; no request is sent.
    ServiceConnectionError, ServiceResponseError, ValueError
        On transport, service or data failure (the first two subclass
        ``ConnectionError`` and ``ValueError``; neither message nor chain holds
        the key).
    """
    start_day, end_day = normalize_period(start_date, end_date)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    position = (
        "nopos" if latitude is None or longitude is None else f"pos{cache_token(latitude)}_{cache_token(longitude)}"
    )
    gap = f"gap{cache_token(max_gap_hours)}"
    cache_path = CACHE_DIR / f"kma_{CACHE_VERSION}_{stn_id}_{start_day}_{end_day}_{gap}_{position}.csv"

    if cache_path.exists():
        logger.info("Loading KMA weather data from cache: %s", cache_path)
        return read_cached_frame(cache_path, TIMEZONE, _FLAG_COLUMNS)

    key = get_kma_api_key(api_key)
    collected = _fetch_kma_items(start_day, end_day, stn_id, key)
    frame = build_kma_frame(
        collected.items, max_gap_hours=max_gap_hours, latitude=latitude, longitude=longitude, days=(start_day, end_day)
    )
    refuse_if_stopped_early(collected, "KMA")
    frame.index.name = "datetime"
    write_cache_atomically(frame, cache_path)
    return frame
