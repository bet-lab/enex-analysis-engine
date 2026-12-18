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
    interpolate_limited,
    missing_fraction,
    normalize_day,
    read_cached_frame,
    require_within_days,
    to_local_index,
    warn_if_mostly_missing,
)
from ._response import Page, collect_pages, envelope, member, page_number, rows, total_count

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
CACHE_VERSION = "v7"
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


def _fetch_kma_items(start_date: str, end_date: str, stn_id: int, api_key: str) -> list[dict]:
    """Download every page of hourly ASOS rows for the period.

    Preconditions: ``api_key`` is a non-empty service key.
    Result: the raw row dictionaries in the order served.
    Effects: one HTTP GET per page, each with ``REQUEST_TIMEOUT_S``.
    Failures: ``ServiceConnectionError`` (a ``ConnectionError``) on a transport
    failure or a non-200 status; ``ServiceResponseError`` (a ``ValueError``) on
    an undecodable body, a service error code, a body of an unexpected shape,
    a total count or page number that is not a whole number in range, a page
    that reports another page number than requested or repeats an earlier
    page, or a number of rows different from the announced total (a partial
    answer); ``ValueError`` on an answer that announces and holds no rows. No
    message or exception chain contains the key: the request URL is never
    shown, and a service error is reported by its result code with a message
    written in this package, never with text from the response.
    """
    start_dt = pd.Timestamp(normalize_day(start_date, "start_date")).strftime("%Y%m%d")
    end_dt = pd.Timestamp(normalize_day(end_date, "end_date")).strftime("%Y%m%d")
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

    all_items = collect_pages("KMA", fetch_page)
    if not all_items:
        raise ValueError(f"No KMA data found for {start_date} to {end_date}.")
    return all_items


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
        (interpolated), ``ghi_missing`` (no finite, non-negative numeric raw irradiance),
        ``ghi_night_assumed``.

    Raises
    ------
    ValueError
        If no row has a ``tm`` field, no temperature was read at all, a time
        is missing, is not a full date and time or cannot be placed (see
        :func:`~enex_analysis.external_api._quality.to_local_index`), a time
        is not on the hour (it would vanish from the hourly grid), or, with
        ``days``, a time lies outside the requested days.

    Effects
    -------
    Emits a ``UserWarning`` when more than half of the raw hourly
    temperatures are missing (measured before filling).
    """
    df = pd.DataFrame(items)
    if "tm" not in df.columns:
        raise ValueError("KMA response has no 'tm' (measurement time) field in any row; cannot place the readings.")
    stamps = to_local_index(df["tm"], TIMEZONE)
    if days is not None:
        require_within_days(stamps, days, TIMEZONE, "KMA")
    off_grid = (stamps.minute != 0) | (stamps.second != 0) | (stamps.microsecond != 0) | (stamps.nanosecond != 0)
    if off_grid.any():
        shown = ", ".join(t.strftime("%Y-%m-%d %H:%M:%S") for t in stamps[off_grid][:5])
        raise ValueError(
            f"KMA hourly times are not on the hour: {shown}"
            + (f" and {int(off_grid.sum()) - 5} more" if off_grid.sum() > 5 else "")
            + "; the hourly grid would drop them."
        )
    df = df.assign(_t=stamps).drop_duplicates("_t").set_index("_t").sort_index()
    # The grid is built on absolute (zone-aware) times, so a daylight-saving
    # change never creates a non-existent or doubled hour.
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
    ghi_missing = raw_icsr.isna()
    ghi = raw_icsr * cu.MJ2J * cu.s2h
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
    unchecked values and v6 files that may hold a repeated page, completed
    times or rows outside the requested days, are not reused) and may issue
    HTTP requests. Nothing is written when the answer is refused.

    Raises
    ------
    MissingApiKeyError
        On a cache miss without a key; no request is sent.
    ServiceConnectionError, ServiceResponseError, ValueError
        On transport, service or data failure (the first two subclass
        ``ConnectionError`` and ``ValueError``; neither message nor chain holds
        the key).
    """
    start_day = normalize_day(start_date, "start_date")
    end_day = normalize_day(end_date, "end_date")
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
    items = _fetch_kma_items(start_day, end_day, stn_id, key)
    frame = build_kma_frame(
        items, max_gap_hours=max_gap_hours, latitude=latitude, longitude=longitude, days=(start_day, end_day)
    )
    frame.index.name = "datetime"
    frame.to_csv(cache_path)
    return frame
