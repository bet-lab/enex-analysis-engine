"""Offline checks of the KMA and NIER loaders: missingness is measured, flagged and bounded."""

from __future__ import annotations

import re
import secrets
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from enex_analysis.external_api import MissingApiKeyError, ServiceResponseError, kma_loader, nier_loader
from enex_analysis.external_api._response import Page, collect_pages


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = "fake"

    def json(self):
        """Return the canned JSON body."""
        return self._payload


class FakeHttp:
    """Records calls and serves canned pages in order."""

    def __init__(self, pages: list, strict: bool = False):
        self.pages = pages
        self.strict = strict
        self.calls: list[dict] = []

    def get(self, url, params=None, **kwargs):
        """Serve the next page and remember the request.

        Past the last page the last one is served again, or, when ``strict``,
        the request fails (so a loader that keeps asking cannot loop forever).
        """
        self.calls.append({"url": url, "params": dict(params or {}), **kwargs})
        if self.strict and len(self.calls) > len(self.pages):
            raise RuntimeError("no more pages")
        return FakeResponse(self.pages[min(len(self.calls) - 1, len(self.pages) - 1)])


def kma_page(items: list[dict], total: int | None = None) -> dict:
    """Wrap items in the KMA response envelope."""
    return {
        "response": {
            "header": {"resultCode": "00", "resultMsg": "NORMAL_SERVICE"},
            "body": {"items": {"item": items}, "totalCount": len(items) if total is None else total},
        }
    }


def kma_item(hour: int, ta, icsr) -> dict:
    """Build one hourly KMA row on 2024-01-01 (``None`` omits the field's value)."""
    return {
        "tm": f"2024-01-01 {hour:02d}:00",
        "ta": "" if ta is None else str(ta),
        "icsr": "" if icsr is None else str(icsr),
    }


def nier_page(items: list[dict], total: int | None = None) -> dict:
    """Wrap items in the NIER response envelope."""
    return {
        "getRealTimeWaterQualityList": {
            "header": {"code": "00", "message": "OK"},
            "item": items,
            "totalCount": len(items) if total is None else total,
        }
    }


def nier_item(hour: int, value) -> dict:
    """Build one NIER row on 2024-01-01 (``None`` is an empty reading)."""
    return {"msrDate": "2024-01-01", "msrTime": str(hour), "M38": "" if value is None else str(value)}


pytestmark = pytest.mark.filterwarnings("ignore:.*missing before filling:UserWarning")


def without_freq(index: pd.Index) -> pd.DatetimeIndex:
    """Return ``index`` with no ``freq``: a CSV round trip does not carry it, and it is not data."""
    return pd.DatetimeIndex(index, freq=None)


def assert_same_frame(cached: pd.DataFrame, fresh: pd.DataFrame) -> None:
    """Compare a cache read with the fresh frame: index (dtype, zone, instants, name) and every column exactly."""
    pd.testing.assert_index_equal(without_freq(cached.index), without_freq(fresh.index), exact=True)
    assert str(cached.index.dtype) == str(fresh.index.dtype) == "datetime64[ns, Asia/Seoul]"
    pd.testing.assert_frame_equal(cached, fresh, check_freq=False)


@pytest.fixture
def kma_http(monkeypatch, tmp_path):
    """Route the KMA loader to a scratch cache and a fake HTTP layer."""
    monkeypatch.setattr(kma_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("KMA_API_KEY", "test-key")

    def install(pages, strict=False):
        http = FakeHttp(pages, strict)
        monkeypatch.setattr(kma_loader.requests, "get", http.get)
        return http

    return install


@pytest.fixture
def nier_http(monkeypatch, tmp_path):
    """Route the NIER loader to a scratch cache and a fake HTTP layer."""
    monkeypatch.setattr(nier_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("NIER_API_KEY", "test-key")

    def install(pages, strict=False):
        http = FakeHttp(pages, strict)
        monkeypatch.setattr(nier_loader.requests, "get", http.get)
        return http

    return install


def test_kma_short_gap_is_interpolated_and_flagged(kma_http):
    """One missing reading between two valid ones is filled, and both facts are recorded."""
    kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, None, 0), kma_item(2, 2.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert df["T0_K"].iloc[1] == pytest.approx(274.15)
    assert bool(df["T0_missing"].iloc[1]) and bool(df["T0_filled"].iloc[1])
    assert not df["T0_missing"].iloc[[0, 2]].any()
    assert not df["T0_filled"].iloc[[0, 2]].any()


def test_kma_long_gap_and_edges_are_left_missing(kma_http):
    """A gap beyond the limit, and leading or trailing blanks, stay NaN instead of being copied."""
    items = [kma_item(0, None, 0), kma_item(1, 1.0, 0)]
    items += [kma_item(h, None, 0) for h in range(2, 8)]
    items += [kma_item(8, 9.0, 0), kma_item(9, None, 0)]
    kma_http([kma_page(items)])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isnan(df["T0_K"].iloc[0]) and np.isnan(df["T0_K"].iloc[9])
    assert df["T0_K"].iloc[2:8].isna().all()
    assert not df["T0_filled"].any()
    assert df["T0_missing"].sum() == 8


def test_kma_gap_limit_is_a_parameter(kma_http):
    """Raising ``max_gap_hours`` admits a longer gap."""
    items = [kma_item(0, 0.0, 0)] + [kma_item(h, None, 0) for h in range(1, 5)] + [kma_item(5, 5.0, 0)]
    kma_http([kma_page(items)])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=6)
    assert df["T0_K"].iloc[3] == pytest.approx(273.15 + 3.0)
    assert df["T0_filled"].iloc[1:5].all()


def test_kma_absent_hourly_rows_appear_as_missing_timestamps(kma_http):
    """An hour absent from the payload is kept on the grid and counted as missing."""
    kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0), kma_item(3, 3.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(df.index.hour) == [0, 1, 2, 3]
    assert str(df.index.tz) == "Asia/Seoul"
    assert bool(df["T0_missing"].iloc[2]) and bool(df["T0_filled"].iloc[2])
    assert df["ghi_missing"].iloc[2]


def test_kma_mostly_missing_series_warns_before_filling(kma_http):
    """More than half missing triggers the warning, measured on the raw readings."""
    items = [kma_item(0, 1.0, 0), kma_item(1, None, 0), kma_item(2, 3.0, 0), kma_item(3, None, 0), kma_item(4, None, 0)]
    kma_http([kma_page(items)])
    with pytest.warns(UserWarning, match=r"60\.0%"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")


def test_kma_mostly_present_series_does_not_warn(kma_http):
    """No warning when the raw missing fraction is at or below one half."""
    kma_http([kma_page([kma_item(0, 1.0, 0), kma_item(1, None, 0), kma_item(2, 3.0, 0)])])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")


def test_kma_irradiance_blank_is_missing_but_reported_zero_is_observed(kma_http):
    """A blank irradiance is NaN with a flag; an explicit 0 is an observed zero."""
    kma_http([kma_page([kma_item(0, 0.0, "0.0"), kma_item(1, 0.0, None), kma_item(2, 0.0, 1.8)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert df["ghi"].iloc[0] == 0.0 and not df["ghi_missing"].iloc[0]
    assert np.isnan(df["ghi"].iloc[1]) and df["ghi_missing"].iloc[1]
    assert df["ghi"].iloc[2] == pytest.approx(1.8e6 / 3600.0)


def test_kma_negative_irradiance_is_a_missing_sentinel_not_zero(kma_http):
    """Negative values such as -9 mark missing data; they must not become observed zeros."""
    kma_http([kma_page([kma_item(0, 0.0, -9), kma_item(1, 0.0, 0.0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isnan(df["ghi"].iloc[0]) and df["ghi_missing"].iloc[0]


def test_kma_blank_irradiance_at_night_is_zero_only_when_location_is_given(kma_http):
    """With coordinates, blanks while the sun is down become flagged zeros; daytime blanks stay NaN."""
    items = [kma_item(hour, 0.0, None) for hour in (1, 13)]
    kma_http([kma_page(items)])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", latitude=37.57, longitude=126.97)
    assert df.index[0].hour == 1 and df.index[-1].hour == 13
    assert df["ghi"].iloc[0] == 0.0 and df["ghi_night_assumed"].iloc[0] and df["ghi_missing"].iloc[0]
    assert np.isnan(df["ghi"].iloc[-1]) and not df["ghi_night_assumed"].iloc[-1]


def test_kma_all_temperatures_missing_raises_and_is_not_cached(kma_http, tmp_path):
    """Nothing can be reported when no temperature was read, and no cache is written."""
    kma_http([kma_page([kma_item(0, None, 0), kma_item(1, None, 0)])])
    with pytest.raises(ValueError, match="temperature"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_kma_cache_round_trip_keeps_flags_and_skips_the_network(kma_http, monkeypatch):
    """The second call reads the cache, with flags and timezone intact."""
    http = kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, None, 0), kma_item(2, 2.0, 0)])])
    first = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    n_calls = len(http.calls)
    monkeypatch.setattr(kma_loader.requests, "get", lambda *a, **k: pytest.fail("cache must be used"))
    second = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert len(http.calls) == n_calls
    assert_same_frame(second, first)


def test_kma_cache_written_by_the_old_filling_algorithm_is_not_reused(kma_http, tmp_path):
    """A legacy cache file (forward/backward-filled, no flags) is ignored, not trusted."""
    legacy = tmp_path / "kma_108_2024-01-01_2024-01-01.csv"
    legacy.write_text("datetime,T0_K,ghi\n2024-01-01 00:00:00+09:00,280.0,0.0\n")
    http = kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert http.calls and "T0_missing" in df.columns


def test_kma_requests_use_a_timeout_and_follow_pagination(kma_http, monkeypatch):
    """Every request carries a timeout, and a multi-page answer is concatenated."""
    monkeypatch.setattr(kma_loader, "PAGE_SIZE", 2)
    pages = [
        kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0)], total=3),
        kma_page([kma_item(2, 2.0, 0)], total=3),
    ]
    http = kma_http(pages)
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert len(df) == 3
    assert [c["params"]["pageNo"] for c in http.calls] == [1, 2]
    assert all(c.get("timeout") for c in http.calls)


def test_nier_five_readings_with_one_valid_value_warns_and_does_not_invent_data(nier_http):
    """One valid reading of five: warn (80 % missing), keep NaN, never repeat the lone value."""
    items = [nier_item(0, None), nier_item(1, None), nier_item(2, 10.0), nier_item(3, None), nier_item(4, None)]
    nier_http([nier_page(items)])
    with pytest.warns(UserWarning, match=r"80\.0%"):
        df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(df) == 5
    assert df["Ts_C"].notna().sum() == 1
    assert df["Ts_K"].iloc[2] == pytest.approx(283.15)
    assert df["Ts_missing"].sum() == 4
    assert not df["Ts_filled"].any()


def test_nier_interior_gap_within_limit_is_interpolated_and_flagged(nier_http):
    """A short interior gap is filled linearly and marked as filled."""
    nier_http([nier_page([nier_item(0, 10.0), nier_item(1, None), nier_item(2, 12.0)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert df["Ts_C"].iloc[1] == pytest.approx(11.0)
    assert bool(df["Ts_filled"].iloc[1]) and bool(df["Ts_missing"].iloc[1])


def test_nier_all_values_missing_raises_and_is_not_cached(nier_http, tmp_path):
    """All-empty readings raise before anything is cached."""
    nier_http([nier_page([nier_item(0, None), nier_item(1, None)])])
    with pytest.raises(ValueError, match="NaN"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_nier_cache_round_trip_keeps_flags_and_skips_the_network(nier_http, monkeypatch):
    """The cached frame carries the same flags and values as the fresh one."""
    nier_http([nier_page([nier_item(0, 10.0), nier_item(1, None), nier_item(2, 12.0)])])
    first = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    monkeypatch.setattr(nier_loader.requests, "get", lambda *a, **k: pytest.fail("cache must be used"))
    second = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert_same_frame(second, first)


def test_nier_requests_use_a_timeout(nier_http):
    """Every NIER request carries a timeout."""
    http = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, 11.0)])])
    nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert http.calls and all(c.get("timeout") for c in http.calls)


def test_limited_interpolation_helper_respects_the_span_of_the_gap():
    """The helper bounds a gap by the time between its two observed neighbours."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=6, freq="h")
    series = pd.Series([0.0, np.nan, 2.0, np.nan, np.nan, np.nan], index=index)
    values, filled = interpolate_limited(series, max_gap_hours=3.0)
    assert values.iloc[1] == pytest.approx(1.0)
    assert filled.tolist() == [False, True, False, False, False, False]
    assert values.iloc[3:].isna().all()


def test_kma_cache_is_keyed_by_the_gap_limit_and_location(kma_http):
    """Changing ``max_gap_hours`` or the station position must not reuse another option set's frame."""
    items = [kma_item(0, 0.0, None)] + [kma_item(h, None, None) for h in range(1, 5)] + [kma_item(5, 5.0, None)]
    http = kma_http([kma_page(items)])
    strict = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=3)
    assert not strict["T0_filled"].any()
    loose = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=6)
    assert loose["T0_filled"].iloc[1:5].all()
    located = kma_loader.get_kma_weather_data(
        "2024-01-01", "2024-01-01", max_gap_hours=6, latitude=37.57, longitude=126.97
    )
    assert located["ghi_night_assumed"].any()
    assert len(http.calls) == 3
    kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=6)
    assert len(http.calls) == 3


def test_nier_cache_is_keyed_by_the_gap_limit(nier_http):
    """A different ``max_gap_hours`` refetches instead of returning the earlier interpolation result."""
    items = [nier_item(0, 10.0)] + [nier_item(h, None) for h in range(1, 5)] + [nier_item(5, 15.0)]
    http = nier_http([nier_page(items)])
    strict = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=3)
    assert not strict["Ts_filled"].any()
    loose = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=6)
    assert loose["Ts_filled"].iloc[1:5].all()
    assert len(http.calls) == 2


def test_cache_key_keeps_the_exact_gap_limit_at_a_boundary(kma_http, nier_http):
    """A limit just below 5 h and exactly 5 h bracket a 5 h gap and must not share a cache entry."""
    kma_items = [kma_item(0, 0.0, 0)] + [kma_item(h, None, 0) for h in range(1, 5)] + [kma_item(5, 5.0, 0)]
    kma_http_calls = kma_http([kma_page(kma_items)])
    below = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=4.999999)
    at = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=5.0)
    assert not below["T0_filled"].any() and at["T0_filled"].iloc[1:5].all()
    assert len(kma_http_calls.calls) == 2

    nier_items = [nier_item(0, 10.0)] + [nier_item(h, None) for h in range(1, 5)] + [nier_item(5, 15.0)]
    nier_http_calls = nier_http([nier_page(nier_items)])
    below_n = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=4.999999)
    at_n = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=5)
    assert not below_n["Ts_filled"].any() and at_n["Ts_filled"].iloc[1:5].all()
    assert len(nier_http_calls.calls) == 2


def test_kma_cache_key_keeps_full_coordinate_precision(kma_http):
    """Positions that agree to four decimals but differ beyond them are separate cache entries."""
    http = kma_http([kma_page([kma_item(0, 0.0, None), kma_item(1, 1.0, None)])])
    for latitude in (37.57001, 37.57004):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", latitude=latitude, longitude=126.97)
    assert len(http.calls) == 2


def test_kma_caches_from_earlier_key_schemes_are_ignored(kma_http, tmp_path):
    """Files named by the lossy v2 scheme (rounded coordinates, ``:g`` gap) are never read."""
    poisoned = "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n2024-01-01 00:00:00+09:00,1.0,0.0,False,False,False,False\n"
    stale = tmp_path / "kma_v2_108_2024-01-01_2024-01-01_gap3.5_pos37.5701_126.9701.csv"
    stale.write_text(poisoned)
    http = kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0)])])
    df = kma_loader.get_kma_weather_data(
        "2024-01-01", "2024-01-01", max_gap_hours=3.5, latitude=37.5701, longitude=126.9701
    )
    assert http.calls
    assert df["T0_K"].iloc[0] == pytest.approx(273.15)


def test_nier_caches_from_earlier_key_schemes_are_ignored(nier_http, tmp_path):
    """A v2-named NIER file is not read either."""
    stale = tmp_path / "nier_v2_S04005_2024-01-01_2024-01-01_gap3.5.csv"
    stale.write_text("datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n2024-01-01 00:00:00+09:00,99.0,372.15,False,False\n")
    http = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, 11.0)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=3.5)
    assert http.calls
    assert df["Ts_C"].iloc[0] == pytest.approx(10.0)


@pytest.mark.parametrize("tz", [None, "Asia/Seoul"])
@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_gap_limit_does_not_depend_on_the_index_resolution(unit, tz):
    """A 5 h gap is left open under a 3 h limit whatever the index unit (pandas 3 infers us or s)."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=6, freq="h", tz=tz).as_unit(unit)
    series = pd.Series([0.0, np.nan, np.nan, np.nan, np.nan, 5.0], index=index)
    values, filled = interpolate_limited(series, max_gap_hours=3.0)
    assert int(filled.sum()) == 0
    assert values.iloc[1:5].isna().all()
    values, filled = interpolate_limited(series, max_gap_hours=5.0)
    assert int(filled.sum()) == 4
    np.testing.assert_allclose(values.to_numpy(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_gap_limit_compares_fractional_hours_exactly(unit):
    """On a 30-minute grid a 3.5 h gap stays open under 3 h and a 2.5 h gap is bridged."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=14, freq="30min").as_unit(unit)
    raw = [0.0] + [np.nan] * 6 + [7.0] + [np.nan] * 4 + [12.0, 13.0]
    _values, filled = interpolate_limited(pd.Series(raw, index=index), max_gap_hours=3.0)
    assert filled.tolist() == [False] * 8 + [True] * 4 + [False, False]


# ------------------------------------------------- dates, zones and cache reads


def test_cache_read_keeps_the_index_across_a_daylight_saving_change(kma_http, nier_http, monkeypatch):
    """Rows on both sides of the 1988 Seoul DST start (+09:00 and +10:00) come back as the same aware index."""
    kma_http([kma_page([{"tm": f"1988-05-08 {h:02d}:00", "ta": str(h), "icsr": "0"} for h in (0, 1, 3, 4)])])
    fresh = kma_loader.get_kma_weather_data("1988-05-08", "1988-05-08")
    assert list(fresh.index.strftime("%H:%M%z")) == ["00:00+0900", "01:00+0900", "03:00+1000", "04:00+1000"]
    monkeypatch.setattr(kma_loader.requests, "get", lambda *a, **k: pytest.fail("cache must be used"))
    assert_same_frame(kma_loader.get_kma_weather_data("1988-05-08", "1988-05-08"), fresh)

    nier_http([nier_page([{"msrDate": "1988-10-09", "msrTime": str(h), "M38": "10"} for h in (0, 1, 3, 4)])])
    fresh_n = nier_loader.get_nier_water_temp("1988-10-09", "1988-10-09")
    monkeypatch.setattr(nier_loader.requests, "get", lambda *a, **k: pytest.fail("cache must be used"))
    assert_same_frame(nier_loader.get_nier_water_temp("1988-10-09", "1988-10-09"), fresh_n)


@pytest.mark.parametrize(
    "stamps",
    [
        ("2024-01-01T00:00:00+09:00", "2024-01-01T01:00:00+09:00"),
        ("2023-12-31T15:00:00Z", "2023-12-31T16:00:00Z"),
        ("2023-12-31 15:00+00:00", "2023-12-31 16:00+00:00"),
    ],
)
def test_times_with_an_offset_are_converted_not_relabelled(kma_http, stamps):
    """A time that carries an offset is the same instant in Asia/Seoul, not re-read as local."""
    kma_http([kma_page([{"tm": t, "ta": str(i), "icsr": "0"} for i, t in enumerate(stamps)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    expected = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00"]).tz_localize("Asia/Seoul").as_unit("ns")
    pd.testing.assert_index_equal(without_freq(df.index), expected, exact=False, check_names=False)
    assert df["T0_K"].tolist() == pytest.approx([273.15, 274.15])


@pytest.mark.parametrize(
    ("day", "hour", "label"),
    [
        ("1987-05-10", 2, r"row 1 \(1987-05-10 02:00:00\)"),
        ("1988-05-08", 2, r"row 1 \(1988-05-08 02:00:00\)"),
        ("1988-10-09", 2, r"row 1 \(1988-10-09 02:00:00\)"),
    ],
)
def test_local_time_at_a_dst_change_is_named_not_guessed(nier_http, tmp_path, day, hour, label):
    """A wall-clock time that does not exist or occurs twice in Asia/Seoul raises a ValueError naming its row and it."""
    nier_http(
        [
            nier_page(
                [{"msrDate": day, "msrTime": "0", "M38": "10"}, {"msrDate": day, "msrTime": str(hour), "M38": "11"}]
            )
        ]
    )
    with pytest.raises(ValueError, match=label):
        nier_loader.get_nier_water_temp(day, day)
    assert list(tmp_path.iterdir()) == []


def test_mixed_naive_and_offset_times_are_rejected(kma_http):
    """Half the times with an offset and half without cannot be placed safely."""
    kma_http(
        [
            kma_page(
                [
                    {"tm": "2024-01-01 00:00", "ta": "0", "icsr": "0"},
                    {"tm": "2024-01-01T01:00+09:00", "ta": "1", "icsr": "0"},
                ]
            )
        ]
    )
    with pytest.raises(ValueError, match="with and without a UTC offset"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")


def test_slash_dates_are_normalized_for_the_cache_and_the_request(kma_http, nier_http, tmp_path, monkeypatch):
    """``2024/01/01`` works: the cache file uses ISO days and each service gets its own date format."""
    http = kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0)])])
    kma_loader.get_kma_weather_data("2024/01/01", "2024/01/02")
    assert (http.calls[0]["params"]["startDt"], http.calls[0]["params"]["endDt"]) == ("20240101", "20240102")
    assert [p.name for p in tmp_path.glob("kma_*")] == ["kma_v10_108_2024-01-01_2024-01-02_gap3.0_nopos.csv"]
    kma_loader.get_kma_weather_data("2024-01-01", "20240102")
    assert len(http.calls) == 1

    http_n = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, 11.0)])])
    nier_loader.get_nier_water_temp("2024/01/01", "2024/01/02")
    params = http_n.calls[0]["params"]
    assert (params["startDate"], params["endDate"]) == ("20240101000000", "20240102235959")
    assert [p.name for p in tmp_path.glob("nier_*")] == ["nier_v12_S04005_2024-01-01_2024-01-02_gap3.0.csv"]


def test_unparseable_date_is_a_value_error(kma_http):
    """A start date that is not a date fails before any request, naming the argument."""
    http = kma_http([kma_page([kma_item(0, 0.0, 0)])])
    with pytest.raises(ValueError, match="start_date"):
        kma_loader.get_kma_weather_data("not-a-date", "2024-01-01")
    assert http.calls == []


@pytest.fixture(params=["kma", "nier"])
def one_day_service(request, kma_http, nier_http):
    """Each loader with a fake HTTP layer serving a valid two-row answer for 2024-01-01."""
    if request.param == "kma":
        http = kma_http([kma_page([kma_item(0, 0.0, 0), kma_item(1, 1.0, 0)])])
        return request.param, kma_loader.get_kma_weather_data, http
    http = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, 11.0)])])
    return request.param, nier_loader.get_nier_water_temp, http


REVERSED_ORDER = r"start_date 2024-01-02 is after end_date 2024-01-01"


@pytest.mark.parametrize(
    ("start", "end"),
    [("2024-01-02", "2024-01-01"), ("2024/01/02", "20240101"), ("2024-01-02 00:00", "2024-01-01 23:59")],
)
def test_start_day_after_end_day_is_refused_before_any_request(one_day_service, tmp_path, start, end):
    """A start day later than the end day names both days and sends nothing, whatever the spelling."""
    name, load, http = one_day_service
    with pytest.raises(ValueError, match=REVERSED_ORDER):
        load(start, end)
    assert http.calls == []
    assert list(tmp_path.glob(f"{name}_*")) == []


def test_start_day_after_end_day_is_refused_even_with_a_cache_file(one_day_service, tmp_path):
    """A cache file under the reversed pair's name is not read: the order is checked before the cache."""
    name, load, http = one_day_service
    load("2024-01-01", "2024-01-01")
    (written,) = tmp_path.glob(f"{name}_*")
    reversed_name = written.name.replace("2024-01-01_2024-01-01", "2024-01-02_2024-01-01")
    (tmp_path / reversed_name).write_bytes(written.read_bytes())
    http.calls.clear()
    with pytest.raises(ValueError, match=REVERSED_ORDER):
        load("2024-01-02", "2024-01-01")
    assert http.calls == []


@pytest.mark.parametrize(
    ("start", "end", "sent"),
    [
        ("2024-01-01", "2024-01-01", ("20240101", "20240101")),
        ("2024-01-01 23:00", "2024-01-01 01:00", ("20240101", "20240101")),
        ("2024/01/01", "2024-01-02", ("20240101", "20240102")),
    ],
)
def test_one_day_or_a_forward_period_is_requested(one_day_service, start, end, sent):
    """The same day (even with a later time of day first) and a forward period are requested as before."""
    name, load, http = one_day_service
    load(start, end)
    assert len(http.calls) == 1
    params = http.calls[0]["params"]
    if name == "kma":
        assert (params["startDt"], params["endDt"]) == sent
    else:
        assert (params["startDate"], params["endDate"]) == (sent[0] + "000000", sent[1] + "235959")


def test_nier_cache_with_no_valid_temperature_is_a_miss(nier_http, tmp_path):
    """A cache file whose Ts_C is all NaN is discarded and the data are fetched again (as on main)."""
    stale = tmp_path / "nier_v8_S04005_2024-01-01_2024-01-01_gap3.0.csv"
    stale.write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n"
        "2024-01-01 00:00:00+09:00,,,True,False\n2024-01-01 01:00:00+09:00,,,True,False\n"
    )
    http = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, 11.0)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1
    assert df["Ts_C"].tolist() == [10.0, 11.0]
    assert_same_frame(nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01"), df)
    assert len(http.calls) == 1


def test_v3_caches_that_may_hold_over_bridged_gaps_are_not_reused(kma_http, nier_http, tmp_path):
    """A v3 file can carry a 5 h gap filled under a 3 h limit (pandas 3 unit bug); it is never read."""
    kma_v3 = tmp_path / "kma_v3_108_2024-01-01_2024-01-01_gap3.0_nopos.csv"
    kma_v3.write_text(
        "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n"
        + "".join(
            f"2024-01-01 {h:02d}:00:00+09:00,{273.15 + h},0.0,{0 < h < 5},{0 < h < 5},False,False\n" for h in range(6)
        )
    )
    nier_v3 = tmp_path / "nier_v3_S04005_2024-01-01_2024-01-01_gap3.0.csv"
    nier_v3.write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n"
        + "".join(f"2024-01-01 {h:02d}:00:00+09:00,{10 + h},{283.15 + h},{0 < h < 5},{0 < h < 5}\n" for h in range(6))
    )
    kma_items = [kma_item(0, 0.0, 0)] + [kma_item(h, None, 0) for h in range(1, 5)] + [kma_item(5, 5.0, 0)]
    http = kma_http([kma_page(kma_items)])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01", max_gap_hours=3)
    assert len(http.calls) == 1 and not df["T0_filled"].any()
    nier_items = [nier_item(0, 10.0)] + [nier_item(h, None) for h in range(1, 5)] + [nier_item(5, 15.0)]
    http_n = nier_http([nier_page(nier_items)])
    df_n = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01", max_gap_hours=3)
    assert len(http_n.calls) == 1 and not df_n["Ts_filled"].any()


@pytest.mark.parametrize("bad", [None, "", "not a time", "2024-13-45 99:00"])
def test_kma_missing_or_unparseable_time_is_rejected_not_dropped(kma_http, tmp_path, bad):
    """A row whose time is missing or cannot be read raises naming its row; nothing is dropped or cached."""
    items = [kma_item(0, 1.0, 0), {"tm": bad, "ta": "20", "icsr": "0"}, kma_item(2, 3.0, 0)]
    kma_http([kma_page(items)])
    with pytest.raises(ValueError, match=r"missing or cannot be read.*row 1\b"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("bad", [None, "", "not a date"])
def test_nier_missing_or_unparseable_time_is_rejected_not_kept_as_nat(nier_http, tmp_path, bad):
    """A NIER row without a usable time raises instead of becoming a ``NaT`` index entry."""
    items = [nier_item(0, 1.0), {"msrDate": bad, "msrTime": "1", "M38": "20"}, nier_item(2, 3.0)]
    nier_http([nier_page(items)])
    with pytest.raises(ValueError, match=r"(missing or cannot be read|missing or blank).*row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_kma_time_off_the_hourly_grid_is_rejected_not_dropped(kma_http, tmp_path):
    """An hourly KMA row at 01:30 is not silently discarded by the hourly reindex."""
    items = [kma_item(0, 1.0, 0), {"tm": "2024-01-01 01:30", "ta": "20", "icsr": "0"}, kma_item(2, 3.0, 0)]
    kma_http([kma_page(items)])
    with pytest.raises(ValueError, match=r"not on the hour at row 1 \(2024-01-01T01:30:00\+09:00\)"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("text", ["inf", "-inf", "Infinity"])
def test_kma_non_finite_temperature_is_missing_and_follows_the_gap_rules(kma_http, text):
    """``inf`` is not an observation: it is flagged missing and, being a short gap, filled."""
    kma_http([kma_page([kma_item(0, 1.0, 0), kma_item(1, text, 0), kma_item(2, 3.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isfinite(df["T0_K"]).all()
    assert df["T0_K"].iloc[1] == pytest.approx(275.15)
    assert df["T0_missing"].tolist() == [False, True, False]
    assert df["T0_filled"].tolist() == [False, True, False]


@pytest.mark.parametrize("text", ["inf", "-inf"])
def test_kma_non_finite_irradiance_is_missing(kma_http, text):
    """An infinite irradiance is unknown (NaN, flagged), like a blank or a negative sentinel."""
    kma_http([kma_page([kma_item(0, 1.0, 0), kma_item(1, 2.0, text), kma_item(2, 3.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isnan(df["ghi"].iloc[1]) and df["ghi_missing"].iloc[1]
    assert df["ghi_missing"].tolist() == [False, True, False]


def test_nier_non_finite_temperature_is_missing_and_follows_the_gap_rules(nier_http):
    """A NIER ``inf`` reading is flagged missing and filled only under the gap limit."""
    nier_http([nier_page([nier_item(0, 10.0), nier_item(1, "inf"), nier_item(2, 12.0)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert df["Ts_C"].tolist() == pytest.approx([10.0, 11.0, 12.0])
    assert df["Ts_missing"].tolist() == [False, True, False]
    assert df["Ts_filled"].tolist() == [False, True, False]


def test_nier_follows_pagination_and_keeps_the_rows_of_every_page(nier_http, monkeypatch):
    """A two-page NIER answer is requested page by page and every row of both pages is returned."""
    monkeypatch.setattr(nier_loader, "PAGE_SIZE", 2)
    pages = [
        nier_page([nier_item(0, 10.0), nier_item(1, 11.0)], total=3),
        nier_page([nier_item(2, 12.0)], total=3),
    ]
    http = nier_http(pages)
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert [c["params"]["pageNo"] for c in http.calls] == [1, 2]
    assert df["Ts_C"].tolist() == [10.0, 11.0, 12.0]
    assert [t.hour for t in df.index] == [0, 1, 2]


@pytest.mark.parametrize("version", ["v4", "v5", "v6"])
def test_older_caches_that_may_hold_unchecked_values_are_not_reused(kma_http, nier_http, tmp_path, version):
    """v4, v5 and v6 files were written before the current checks; they are never read.

    v4 predates non-finite readings becoming missing and bad times being
    rejected; v5 predates the checks on partial answers, boolean readings and
    blank NIER hours; v6 predates the checks on repeated pages, incomplete
    times and rows outside the requested days. Each stale file holds an
    infinite temperature reported as observed, the kind of value the current
    loaders no longer produce.
    """
    (tmp_path / f"kma_{version}_108_2024-01-01_2024-01-01_gap3.0_nopos.csv").write_text(
        "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n"
        "2024-01-01 00:00:00+09:00,274.15,0.0,False,False,False,False\n"
        "2024-01-01 01:00:00+09:00,inf,0.0,False,False,False,False\n"
        "2024-01-01 02:00:00+09:00,276.15,0.0,False,False,False,False\n"
    )
    (tmp_path / f"nier_{version}_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n"
        "2024-01-01 00:00:00+09:00,10.0,283.15,False,False\n"
        "2024-01-01 01:00:00+09:00,inf,inf,False,False\n"
        "2024-01-01 02:00:00+09:00,12.0,285.15,False,False\n"
    )
    http = kma_http([kma_page([kma_item(0, 1.0, 0), kma_item(1, "inf", 0), kma_item(2, 3.0, 0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1
    assert np.isfinite(df["T0_K"]).all() and df["T0_missing"].tolist() == [False, True, False]
    http_n = nier_http([nier_page([nier_item(0, 10.0), nier_item(1, "inf"), nier_item(2, 12.0)])])
    df_n = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http_n.calls) == 1
    assert np.isfinite(df_n["Ts_C"]).all() and df_n["Ts_missing"].tolist() == [False, True, False]


# ------------------------------------------------------------------ response structure


def random_key() -> str:
    """Return a fresh synthetic service key with characters that need URL encoding."""
    return secrets.token_hex(23) + "+/=%"


LOADERS = {
    "kma": (kma_loader.get_kma_weather_data, kma_page, lambda h, v: kma_item(h, v, 0)),
    "nier": (nier_loader.get_nier_water_temp, nier_page, nier_item),
}


@pytest.fixture(params=sorted(LOADERS))
def loader(request, kma_http, nier_http):
    """Return ``(load, page, item, install)`` for each loader with its fake HTTP layer."""
    load, page, item = LOADERS[request.param]
    install = kma_http if request.param == "kma" else nier_http
    return load, page, item, lambda pages: install(pages, strict=True)


def page_envelope(body: dict) -> dict:
    """Return the object of a KMA or NIER page that holds ``totalCount``."""
    holder: dict = body["response"]["body"] if "response" in body else body["getRealTimeWaterQualityList"]
    return holder


def assert_fixed_response_error(caught, key: str) -> None:
    """The error is a ``ServiceResponseError`` with no response text, no key and no exception chain."""
    error = caught.value
    assert type(error) is ServiceResponseError
    assert key not in str(error) and key.lower() not in str(error).lower()
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize(
    "count",
    ["KEY", "3x", "-1", "", " ", None, True, -1, 3.0, 10**12, [3], {"n": 3}, "١", "99999999999"],
    ids=lambda c: repr(c)[:12],
)
def test_total_count_that_is_not_a_small_whole_number_is_a_fixed_response_error(loader, tmp_path, count):
    """A total count that is not a non-negative whole number in range is reported without echoing it.

    ``"KEY"`` stands for the caller's own key echoed back as the count: before,
    ``int()`` raised a ``ValueError`` whose message held it.
    """
    load, page, item, install = loader
    key = random_key()
    rows = [item(0, 1.0), item(1, 2.0), item(2, 3.0)]
    body = page(rows)
    page_envelope(body)["totalCount"] = key if count == "KEY" else count
    install([body])
    with pytest.raises(ServiceResponseError) as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert "total count" in str(caught.value)
    assert list(tmp_path.iterdir()) == []


# JSON bodies, or envelopes, that are not the object the loader reads.
NOT_OBJECTS: list[Any] = [
    None,
    [],
    [1, 2],
    "text",
    3,
    {"response": []},
    {"getRealTimeWaterQualityList": "x"},
    {"response": {"header": {"resultCode": "00"}, "body": "x"}},
    {"getRealTimeWaterQualityList": {"header": "x"}},
]


@pytest.mark.parametrize(
    "body",
    NOT_OBJECTS,
    ids=[
        "null",
        "empty-array",
        "array",
        "string",
        "number",
        "envelope-array",
        "envelope-string",
        "kma-body-string",
        "nier-header-string",
    ],
)
def test_response_that_is_not_the_expected_object_is_a_fixed_response_error(loader, tmp_path, body):
    """JSON ``null``, an array or another non-object body is a response error, not an ``AttributeError``."""
    load, _, _, install = loader
    key = random_key()
    install([body])
    with pytest.raises(ServiceResponseError) as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert list(tmp_path.iterdir()) == []


def test_rows_that_are_not_objects_are_a_fixed_response_error(loader, tmp_path):
    """A row that is not a JSON object cannot be read by column name; it is a response error."""
    load, page, item, install = loader
    key = random_key()
    install([page([item(0, 1.0), key, item(2, 3.0)], total=3)])
    with pytest.raises(ServiceResponseError) as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert list(tmp_path.iterdir()) == []


def test_missing_total_count_is_a_fixed_response_error(loader, tmp_path):
    """Without a total count the loader cannot tell a complete answer from a cut one."""
    load, page, item, install = loader
    body = page([item(0, 1.0)])
    del page_envelope(body)["totalCount"]
    install([body])
    with pytest.raises(ServiceResponseError, match="total count"):
        load("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------- partial answers


@pytest.mark.parametrize(
    ("pages", "label"),
    [
        ([(2, 3), (0, 3)], "empty page before the total"),
        ([(0, 3)], "empty first page with a positive total"),
        ([(2, 3), (0, 2)], "later page lowers the total"),
        ([(3, 2)], "more rows than announced"),
        ([(1, 0)], "rows with a zero total"),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_answer_that_does_not_reach_the_announced_total_is_rejected_and_not_cached(loader, tmp_path, pages, label):
    """The first total count is the contract: any other number of rows raises and nothing is cached.

    Before, ``totalCount=3`` with pages of 2 and 0 rows returned 2 rows with no
    warning and cached them as the complete answer, which every later call reused.
    """
    load, page, item, install = loader
    served = []
    hour = 0
    for n_rows, total in pages:
        served.append(page([item(hour + i, 1.0 + hour + i) for i in range(n_rows)], total=total))
        hour += n_rows
    http = install(served)
    with pytest.raises(ServiceResponseError, match="announced") as caught:
        load("2024-01-01", "2024-01-01")
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    assert len(http.calls) == len(pages), label
    assert list(tmp_path.iterdir()) == []


def test_zero_total_with_no_rows_is_no_data_not_a_response_error(loader, tmp_path):
    """An empty answer that announces zero rows is complete: the loader reports that no data exist."""
    load, page, _, install = loader
    install([page([], total=0)])
    with pytest.raises(ValueError, match="No .* data found") as caught:
        load("2024-01-01", "2024-01-01")
    assert not isinstance(caught.value, ServiceResponseError)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------------- blank times


@pytest.mark.parametrize("hour", ["", "  ", None])
def test_nier_blank_hour_is_rejected_naming_the_row_not_read_as_midnight(nier_http, tmp_path, hour):
    """An hour field that is blank is missing, not ``00``: the row is named and nothing is cached.

    Before, ``zfill(2)`` turned ``""`` into ``00``; the 20 °C row then collided
    with the 1 °C midnight row and was dropped as a duplicate.
    """
    items = [nier_item(0, 1.0), {"msrDate": "2024-01-01", "msrTime": hour, "M38": "20"}, nier_item(2, 3.0)]
    nier_http([nier_page(items)])
    with pytest.raises(ValueError, match=r"msrTime.*row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("date", ["", "  ", None])
def test_nier_blank_date_with_an_hour_is_rejected_naming_the_row(nier_http, tmp_path, date):
    """A blank date is checked on its own, before it is joined to the hour."""
    items = [nier_item(0, 1.0), {"msrDate": date, "msrTime": "1", "M38": "20"}, nier_item(2, 3.0)]
    nier_http([nier_page(items)])
    with pytest.raises(ValueError, match=r"msrDate.*row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_kma_rows_without_a_time_field_are_a_value_error_not_a_key_error(kma_http, tmp_path):
    """No row has ``tm``: a ``ValueError`` names the field (as for a NIER answer without a time column)."""
    items = [{k: v for k, v in kma_item(h, 1.0, 0).items() if k != "tm"} for h in range(3)]
    kma_http([kma_page(items)])
    with pytest.raises(ValueError, match="'tm'") as caught:
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert caught.value.__context__ is None
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------------- booleans


@pytest.mark.parametrize("flag", [True, False])
def test_boolean_reading_is_missing_and_follows_the_gap_rules(loader, flag):
    """JSON ``true``/``false`` is not a temperature: it is flagged missing and, as a short gap, filled.

    Before, ``true`` was read as 1 °C and reported as observed.
    """
    load, page, item, install = loader
    rows = [item(0, 1.0), item(1, 1.0), item(2, 3.0)]
    for row in rows[1:2]:
        row["ta" if "ta" in row else "M38"] = flag
    install([page(rows)])
    df = load("2024-01-01", "2024-01-01")
    missing = df["T0_missing" if "T0_missing" in df else "Ts_missing"]
    filled = df["T0_filled" if "T0_filled" in df else "Ts_filled"]
    celsius = df["T0_K"] - 273.15 if "T0_K" in df else df["Ts_C"]
    assert celsius.tolist() == pytest.approx([1.0, 2.0, 3.0])
    assert missing.tolist() == [False, True, False]
    assert filled.tolist() == [False, True, False]


def test_kma_boolean_irradiance_is_missing(kma_http):
    """A boolean irradiance is unknown (NaN, flagged), not 1 or 0 MJ/m²."""
    rows = [kma_item(0, 1.0, 0), kma_item(1, 2.0, 0), kma_item(2, 3.0, 0)]
    rows[1]["icsr"] = True
    kma_http([kma_page(rows)])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isnan(df["ghi"].iloc[1])
    assert df["ghi_missing"].tolist() == [False, True, False]


def test_column_of_only_booleans_is_entirely_missing(nier_http, tmp_path):
    """Every reading boolean: nothing was observed, so the loader raises and caches nothing."""
    nier_http([nier_page([{**nier_item(h, None), "M38": True} for h in range(3)])])
    with pytest.raises(ValueError, match="NaN"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------------- cache precision


def test_nier_subsecond_times_survive_the_cache_round_trip(nier_http, monkeypatch):
    """Times with and without fractional seconds are written and read back unchanged.

    pandas 2.2 writes 00:00:00 without a fraction and 00:01:00.500000 with one;
    reading the file back inferred one format from the first row and failed.
    """
    rows = [{"msrDate": "2024-01-01 00:00:00.000", "M38": "1"}, {"msrDate": "2024-01-01 00:01:00.500", "M38": "2"}]
    http = nier_http([nier_page(rows)])
    first = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    monkeypatch.setattr(nier_loader.requests, "get", lambda *a, **k: pytest.fail("cache must be used"))
    second = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1
    assert_same_frame(second, first)
    assert second.index[1] == pd.Timestamp("2024-01-01 00:01:00.500", tz="Asia/Seoul")
    assert second["Ts_C"].tolist() == [1.0, 2.0]


def test_cache_reader_accepts_mixed_fractional_second_text(tmp_path):
    """The cache reader parses each ISO 8601 time on its own, whatever the first row looks like."""
    from enex_analysis.external_api._quality import read_cached_frame

    path = tmp_path / "cache.csv"
    path.write_text(
        "datetime,Ts_C,Ts_missing\n"
        "2024-01-01 00:00:00+09:00,1.0,False\n"
        "2024-01-01 00:01:00.500000+09:00,2.0,True\n"
        "2024-01-01 00:02:00.25+09:00,3.0,False\n"
    )
    frame = read_cached_frame(path, "Asia/Seoul", ("Ts_missing",))
    assert [t.microsecond for t in frame.index] == [0, 500000, 250000]
    assert str(frame.index.dtype) == "datetime64[ns, Asia/Seoul]"
    assert frame["Ts_missing"].tolist() == [False, True, False]


# ------------------------------------------------------------------ repeated pages


def numbered(body: dict, page_no) -> dict:
    """Return ``body`` with the page number the service reports for it."""
    page_envelope(body)["pageNo"] = page_no
    return body


@pytest.fixture
def two_row_pages(monkeypatch):
    """Make both loaders ask for pages of two rows, so four rows take two requests."""
    monkeypatch.setattr(kma_loader, "PAGE_SIZE", 2)
    monkeypatch.setattr(nier_loader, "PAGE_SIZE", 2)


@pytest.mark.parametrize(
    "numbers",
    [(1, 1), (1, 3), ("1", "1")],
    ids=["second-page-numbered-1", "second-page-numbered-3", "text-numbers"],
)
def test_page_numbered_differently_from_the_page_asked_for_is_rejected_and_not_cached(
    loader, tmp_path, two_row_pages, numbers
):
    """A page that reports another number than the page asked for is not that page, even with new times.

    The second page holds two new hours, so no time repeats: the page number
    alone refuses the answer with ``ServiceResponseError``. A page served
    again under a consistent number, or none, is a repeated time instead
    (``test_page_served_again_with_consistent_or_absent_numbers_is_a_repeated_time``).
    """
    load, page, item, install = loader
    key = random_key()
    first = [item(0, 1.0), item(1, 2.0)]
    second = [item(2, 3.0), item(3, 4.0)]
    served = [page(rows, total=4) for rows in (first, second)]
    for body, number in zip(served, numbers, strict=True):
        if number is not None:
            numbered(body, number)
    http = install(served)
    with pytest.raises(ServiceResponseError, match="page") as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_first_page_served_again_under_its_own_number_is_a_page_number_error(loader, tmp_path, two_row_pages):
    """The first page served again as page 2 but still numbered 1 fails the page-number check first.

    The page number is checked before the times are compared, so this replay
    is ``ServiceResponseError`` (the page is not the one asked for), not the
    repeated-time ``ValueError``. Before the number check, four rows
    announced and the first two served twice passed the row count, and two
    rows were cached as the complete answer.
    """
    load, page, item, install = loader
    key = random_key()
    rows = [item(0, 1.0), item(1, 2.0)]
    http = install([numbered(page(rows, total=4), 1), numbered(page(rows, total=4), 1)])
    with pytest.raises(ServiceResponseError, match="page number") as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("numbers", [(1, 2), ("1", "2"), (None, None)], ids=["numbers", "text", "unnumbered"])
def test_page_served_again_with_consistent_or_absent_numbers_is_a_repeated_time(
    loader, tmp_path, two_row_pages, numbers
):
    """The first page's rows served again as page 2 (numbered 2, or unnumbered) repeat its times.

    The page numbers agree with the requests, so the answer is refused by the
    repeated-time rule: a plain ``ValueError`` naming the time and the
    0-based rows, after two requests, with nothing cached.
    """
    load, page, item, install = loader
    rows = [item(0, 1.0), item(1, 2.0)]
    served = [page(rows, total=4), page(rows, total=4)]
    for body, number in zip(served, numbers, strict=True):
        if number is not None:
            numbered(body, number)
    http = install(served)
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T00:00:00\+09:00 at rows 0, 2") as caught:
        load("2024-01-01", "2024-01-01")
    assert type(caught.value) is ValueError
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("numbers", [(1, 2), ("1", "2"), (None, None)], ids=["numbers", "text", "unnumbered"])
def test_distinct_pages_numbered_as_requested_are_all_kept(loader, tmp_path, two_row_pages, numbers):
    """Two different pages, numbered 1 and 2 (or not numbered), give all four rows."""
    load, page, item, install = loader
    served = [page([item(0, 1.0), item(1, 2.0)], total=4), page([item(2, 3.0), item(3, 4.0)], total=4)]
    for body, number in zip(served, numbers, strict=True):
        if number is not None:
            numbered(body, number)
    install(served)
    df = load("2024-01-01", "2024-01-01")
    assert [t.hour for t in df.index] == [0, 1, 2, 3]


@pytest.mark.parametrize("number", [0, -1, "x", True, 1.0, None], ids=repr)
def test_page_number_that_is_not_a_whole_number_is_a_fixed_response_error(loader, tmp_path, number):
    """A page number that is present but not a whole number cannot be checked, so the answer is refused."""
    load, page, item, install = loader
    key = random_key()
    body = page([item(0, 1.0)])
    page_envelope(body)["pageNo"] = key if number is None else number
    install([body])
    with pytest.raises(ServiceResponseError, match="page") as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------- incomplete and stray times


def time_rows(service: str, stamps: list, field: str | None = None) -> list[dict]:
    """Return one row per time in ``stamps`` with readings 1, 2, ...; ``field`` names the NIER time field."""
    if service == "kma":
        return [{"tm": t, "ta": str(i + 1), "icsr": "0"} for i, t in enumerate(stamps)]
    return [{field or "msrDate": t, "M38": str(i + 1)} for i, t in enumerate(stamps)]


SERVICES = {
    "kma": (kma_loader.get_kma_weather_data, kma_page),
    "nier": (nier_loader.get_nier_water_temp, nier_page),
}


@pytest.fixture(params=sorted(SERVICES))
def service(request, kma_http, nier_http):
    """Return ``(name, load, page, install)`` for each loader with its fake HTTP layer."""
    load, page = SERVICES[request.param]
    install = kma_http if request.param == "kma" else nier_http
    return request.param, load, page, install


@pytest.mark.parametrize(
    "stamps",
    [
        ["2024-01-01 00:00", "11:00"],
        ["2024-01-01 00:00", "2024-01-01"],
        ["2024-01-01 00:00", "01-01 01:00"],
        ["2024-01-01 00:00", "2024-01-01 1"],
        ["2024-01-01 00:00", "Jan 1 2024 01:00"],
        ["2024-01-01 00:00", "2024-01-01 01:00 KST"],
        ["2024-01-01 00:00", "2024-01/01 01:00"],
    ],
    ids=["clock-only", "date-only", "no-year", "bare-hour", "month-name", "zone-name", "mixed-separators"],
)
def test_time_without_a_full_date_and_clock_is_rejected_naming_the_row(service, tmp_path, stamps):
    """A time is a full date and a clock time; nothing is completed with today's date or midnight.

    Before, ``11:00`` became 11:00 on the day of the run and ``2024-01-01``
    became midnight (and then a duplicate of the midnight row).
    """
    name, load, page, install = service
    install([page(time_rows(name, stamps))])
    with pytest.raises(ValueError, match=r"missing or cannot be read.*row 1\b.*full date and time"):
        load("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stamp", ["11:00", "11", "2024-01-01"], ids=["clock", "hour", "date"])
def test_nier_single_time_field_must_hold_a_full_date_and_time(nier_http, tmp_path, stamp):
    """A NIER answer whose only time field is ``msrDate`` needs a full date and time in it."""
    nier_http([nier_page(time_rows("nier", ["2024-01-01 00:00", stamp], "msrDate"))])
    with pytest.raises(ValueError, match=r"row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("stamp", ["2024-01-01 01:00", "11:00", "11"], ids=["full", "clock", "hour"])
def test_nier_hour_field_without_its_date_field_is_not_a_time_scheme(nier_http, tmp_path, stamp):
    """``msrTime`` alone is not a scheme: even a full date and time in it is refused, naming the field.

    Before, it was read as the first field whose name held "time".
    """
    nier_http([nier_page(time_rows("nier", ["2024-01-01 00:00", stamp], "msrTime"))])
    with pytest.raises(ValueError, match=r"time fields found: msrTime\)"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_caches_of_the_previous_format_are_not_reused(kma_http, nier_http, tmp_path):
    """KMA v7 and NIER v8 files may hold collapsed repeated times or ``inf``; they are never read.

    Each stale file holds one row where the answer has three, and an ``inf``
    irradiance or temperature; the loaders fetch and return the fresh answer.
    """
    (tmp_path / "kma_v7_108_2024-01-01_2024-01-01_gap3.0_nopos.csv").write_text(
        "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n"
        "2024-01-01 00:00:00+09:00,274.15,inf,False,False,False,False\n"
    )
    (tmp_path / "nier_v8_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n2024-01-01 00:00:00+09:00,inf,inf,False,True\n"
    )
    http = kma_http([kma_page([kma_item(h, h + 1.0, 0) for h in range(3)])])
    kma = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    http_n = nier_http([nier_page([nier_item(h, h + 1.0) for h in range(3)])])
    nier = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == len(http_n.calls) == 1
    assert len(kma) == len(nier) == 3
    assert np.isfinite(kma["ghi"]).all() and np.isfinite(nier["Ts_C"]).all()


@pytest.mark.parametrize(
    "stamps",
    [
        ["2024-01-01 00:00", "2024-01-01 01:00"],
        ["2024-01-01T00:00", "2024-01-01T01:00:00"],
        ["2024/01/01 00:00", "2024/01/01 01:00:00.000"],
        ["20240101 00:00", "20240101 01:00"],
        ["2023-12-31T15:00:00Z", "2023-12-31T16:00:00.000Z"],
        ["2024-01-01T00:00:00+09:00", "2024-01-01T01:00:00.000+0900"],
    ],
    ids=["space", "T", "slashes-and-fraction", "compact-date", "utc-mixed-fraction", "offset-mixed-forms"],
)
def test_accepted_time_forms_are_read_row_by_row(service, stamps):
    """Every accepted form gives the same two instants; rows may differ in fraction and offset spelling.

    Before, ``...T00:00:00Z`` followed by ``...T01:00:00.000Z`` was a
    ``ValueError``: the first row's format was imposed on the second.
    """
    name, load, page, install = service
    install([page(time_rows(name, stamps))])
    df = load("2024-01-01", "2024-01-01")
    expected = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00"]).tz_localize("Asia/Seoul").as_unit("ns")
    pd.testing.assert_index_equal(without_freq(df.index), expected, exact=False, check_names=False)


@pytest.mark.parametrize(
    "stamps",
    [
        ["2024-01-01 00:00", "2023-02-09 01:00"],
        ["2024-01-01 00:00", "2024-04-02 00:00"],
        ["2023-12-31T15:00:00Z", "2023-12-31T14:00:00Z"],
        ["2023-12-31T15:00:00Z", "2024-04-01T15:00:00Z"],
    ],
    ids=["earlier-year", "day-after-the-end", "utc-before-the-first-local-day", "utc-after-the-last-local-day"],
)
def test_time_outside_the_requested_days_is_rejected_and_not_cached(service, tmp_path, stamps):
    """Every row must lie on a requested local day; a stray row means the answer is not the one asked for.

    Before, a 2023-02-09 row was returned and cached in a 2024-01-01 to
    2024-04-01 query.
    """
    name, load, page, install = service
    install([page(time_rows(name, stamps))])
    with pytest.raises(ValueError, match=r"outside the requested days 2024-01-01 to 2024-04-01.*row 1\b"):
        load("2024-01-01", "2024-04-01")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "stamps",
    [["2024-01-01 00:00", "2024-01-02 23:00"], ["2023-12-31T15:00:00Z", "2024-01-02T14:00:00Z"]],
    ids=["local", "utc"],
)
def test_times_on_the_first_and_last_requested_local_days_are_kept(service, stamps):
    """The range is inclusive local days: 00:00 on the first day and 23:00 on the last are inside."""
    name, load, page, install = service
    install([page(time_rows(name, stamps))])
    df = load("2024-01-01", "2024-01-02")
    assert df.index[0] == pd.Timestamp("2024-01-01 00:00", tz="Asia/Seoul")
    assert df.index[-1] == pd.Timestamp("2024-01-02 23:00", tz="Asia/Seoul")


# ------------------------------------------------------------ exact gap boundary


@pytest.mark.parametrize("start_minute", [68, 69, 83, 84, 98, 99, 113, 128])
@pytest.mark.parametrize("unit", ["ns", "us", "ms", "s"])
def test_exact_three_hour_gap_is_bridged_whatever_came_before(start_minute, unit):
    """Two observations exactly 3 h apart bracket a fillable gap, with or without an earlier midnight row.

    Before, the span was the difference of two float hours measured from the
    first row: adding a 00:00 row turned 01:08 to 04:08 into 3.0000000000000004 h.
    """
    from enex_analysis.external_api._quality import interpolate_limited

    origin = pd.Timestamp("2024-01-01")
    minutes = [start_minute, start_minute + 90, start_minute + 180]
    for prefix in ([], [0]):
        index = pd.DatetimeIndex([origin + pd.Timedelta(minutes=m) for m in prefix + minutes]).as_unit(unit)
        series = pd.Series([5.0] * len(prefix) + [10.0, np.nan, 20.0], index=index)
        values, filled = interpolate_limited(series, max_gap_hours=3.0)
        assert bool(filled.iloc[-2]), (start_minute, prefix)
        assert values.iloc[-2] == pytest.approx(15.0)


def test_gap_limit_of_infinity_or_huge_value_bridges_every_interior_gap():
    """An unbounded limit (``inf`` or beyond the Timedelta range) bridges every interior gap; NaN bridges none."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=4, freq="D")
    series = pd.Series([0.0, np.nan, np.nan, 3.0], index=index)
    for limit in (float("inf"), 1e300):
        _values, filled = interpolate_limited(series, max_gap_hours=limit)
        assert filled.tolist() == [False, True, True, False]
    _values, filled = interpolate_limited(series, max_gap_hours=float("nan"))
    assert not filled.any()


# ---------------------------------------------------------------- count bounds


def test_total_count_accepts_the_documented_largest_value_and_rejects_the_next():
    """Ten million rows (as a number or as text) is the largest accepted count; one more is refused."""
    from enex_analysis.external_api._response import total_count

    assert total_count("KMA", 10_000_000) == 10_000_000
    assert total_count("KMA", "10000000") == 10_000_000
    for value in (10_000_001, "10000001"):
        with pytest.raises(ServiceResponseError, match="total count"):
            total_count("KMA", value)


@pytest.mark.parametrize("flag", [True, False])
def test_boolean_total_count_with_a_matching_number_of_rows_is_refused(loader, tmp_path, flag):
    """``true`` is not a count even when one row arrives (``True == 1``), and ``false`` with no rows is not zero."""
    load, page, item, install = loader
    key = random_key()
    body = page([item(0, 1.0)] if flag else [])
    page_envelope(body)["totalCount"] = flag
    install([body])
    with pytest.raises(ServiceResponseError, match="total count") as caught:
        load("2024-01-01", "2024-01-01", api_key=key)
    assert_fixed_response_error(caught, key)
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------ compact NIER times


@pytest.mark.parametrize(
    "stamp",
    ["2024010101", "20240101010", "202401010", "2024010101000", "20240101 0100", "2024-01-01 01:00"],
    ids=["10-digits", "11-digits", "9-digits", "13-digits", "with-space", "iso-text"],
)
def test_nier_compact_time_needs_exactly_twelve_digits(nier_http, tmp_path, stamp):
    """``msr_dt`` is ``YYYYMMDDHHMM``: anything but twelve digits is refused, not read with one-digit fields.

    Before, ``strptime`` accepted one-digit fields, so ``2024010101`` became
    00:01 and ``20240101010`` became 01:00 without any error.
    """
    rows = [{"msr_dt": "202401010000", "M38": "1"}, {"msr_dt": stamp, "M38": "2"}]
    nier_http([nier_page(rows)])
    with pytest.raises(ValueError, match=r"row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_nier_compact_twelve_digit_times_are_read(nier_http):
    """Twelve-digit ``msr_dt`` values are local wall-clock times."""
    nier_http([nier_page([{"msr_dt": "202401010000", "M38": "1"}, {"msr_dt": "202401012330", "M38": "2"}])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(df.index) == [
        pd.Timestamp("2024-01-01 00:00", tz="Asia/Seoul"),
        pd.Timestamp("2024-01-01 23:30", tz="Asia/Seoul"),
    ]


def test_nier_v7_cache_that_may_hold_a_misread_compact_time_is_not_reused(nier_http, tmp_path):
    """A NIER v7 file may hold an ``msr_dt`` of ten or eleven digits read with a guessed time; it is never read.

    The stale file puts the reading at 00:01 (``2024010101`` read as
    ``YYYYMMDDHHM``); the fresh answer is fetched and refused.
    """
    (tmp_path / "nier_v7_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n"
        "2024-01-01 00:00:00+09:00,1.0,274.15,False,False\n"
        "2024-01-01 00:01:00+09:00,2.0,275.15,False,False\n"
    )
    http = nier_http([nier_page([{"msr_dt": "202401010000", "M38": "1"}, {"msr_dt": "2024010101", "M38": "2"}])])
    with pytest.raises(ValueError, match=r"row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1


# ------------------------------------------------------------- exact NIER fields


@pytest.mark.parametrize("order", ["update-first", "measurement-first"])
def test_nier_update_time_is_never_read_as_the_measurement_time(nier_http, tmp_path, order):
    """``updateTime`` is not a measurement field: an answer with only ``msrTime`` and ``updateTime`` is refused.

    Before, the first field whose name held ``date`` or ``time`` was read; with
    ``updateTime`` first, two hourly measurements became one 12:00 row.
    """
    rows = []
    for hour in (0, 1):
        fields = [("updateTime", "2024-01-01 12:00"), ("msrTime", f"2024-01-01 {hour:02d}:00")]
        rows.append(dict(fields if order == "update-first" else fields[::-1], M38=str(hour + 3)))
    nier_http([nier_page(rows)])
    with pytest.raises(ValueError, match=r"msrTime.*msrDate \+ msrTime") as caught:
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert "updateTime" not in str(caught.value) and "12:00" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("fields", "named"),
    [
        ({"msrDate": "2024-01-01 00:00", "msr_dt": "202401010000"}, ["msrDate", "msr_dt"]),
        ({"msrDate": "2024-01-01", "msrTime": "0", "MSR_DATE": "2024-01-01 00:00"}, ["MSR_DATE", "msrDate", "msrTime"]),
        ({"MSR_TIME": "0"}, ["MSR_TIME"]),
        ({"date": "2024-01-01 00:00"}, []),
        ({"updateTime": "2024-01-01 00:00"}, []),
    ],
    ids=["two-schemes", "pair-and-single", "hour-without-date", "generic-date", "update-time-only"],
)
def test_nier_answer_must_use_exactly_one_known_time_scheme(nier_http, tmp_path, fields, named):
    """None, or more than one, of the recognised time schemes is an error naming the fields found."""
    nier_http([nier_page([{**fields, "M38": "1"}])])
    with pytest.raises(ValueError, match="accepted") as caught:
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    message = str(caught.value)
    assert all(name in message for name in named)
    assert "msr_dt" in message and "MSR_DATE + MSR_TIME" in message
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("first", "second"),
    [("M38", "m38"), ("M38", "ITEM_TEMP"), ("m38", "ITEM_TEMP")],
)
def test_nier_rows_naming_the_temperature_differently_are_refused(nier_http, tmp_path, first, second):
    """Exactly one of ``M38``, ``m38``, ``ITEM_TEMP`` may occur in an answer; a mix is not merged or guessed.

    Before, the first name present was used for every row, so the 6 °C reading
    of a row spelled ``m38`` was replaced by an interpolated 3 °C.
    """
    rows = [
        {"msrDate": "2024-01-01", "msrTime": "0", first: "2"},
        {"msrDate": "2024-01-01", "msrTime": "1", second: "6"},
        {"msrDate": "2024-01-01", "msrTime": "2", first: "4"},
    ]
    nier_http([nier_page(rows)])
    with pytest.raises(ValueError, match="temperature") as caught:
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert first in str(caught.value) and second in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["M38", "m38", "ITEM_TEMP"])
def test_nier_each_temperature_name_alone_is_read(nier_http, name):
    """Any one of the three names, used by every row, is the water temperature."""
    nier_http([nier_page([{"msrDate": "2024-01-01", "msrTime": str(h), name: str(h + 5)} for h in range(3)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert df["Ts_C"].tolist() == [5.0, 6.0, 7.0]


# ------------------------------------------------------------- repeated times


def repeated_time_pages(item, page, case: str) -> list[dict]:
    """Return the served pages of a two-row-page answer whose rows repeat a measurement time."""
    a, b = item(0, 1.0), item(1, 2.0)
    numeric = dict(a), dict(b)
    for row in numeric:
        for field in ("ta", "M38"):
            if field in row:
                row[field] = float(row[field])
    pages = {
        "reversed-replay": [[a, b], [b, a]],
        "numeric-replay": [[a, b], list(numeric)],
        "a-b-a": [[a], [b], [a]],
        "last-repeats-previous-last": [[a, b], [b]],
        "within-one-page": [[a, b, a]],
    }[case]
    total = sum(len(rows) for rows in pages)
    return [page(rows, total=total) for rows in pages]


@pytest.mark.parametrize(
    "case",
    ["reversed-replay", "numeric-replay", "a-b-a", "last-repeats-previous-last", "within-one-page"],
)
def test_repeated_measurement_time_is_rejected_naming_the_time_and_rows(loader, tmp_path, monkeypatch, case):
    """A measurement time that occurs twice in an answer, on any page, is refused; nothing is cached.

    Before, an unnumbered first page served again in reverse order, or with
    ``1`` written as ``1.0``, passed the page check, and the repeated times
    were dropped keeping the first row, so two rows were cached as the
    complete four-row answer.
    """
    load, page, item, install = loader
    monkeypatch.setattr(kma_loader, "PAGE_SIZE", 2)
    monkeypatch.setattr(nier_loader, "PAGE_SIZE", 2)
    http = install(repeated_time_pages(item, page, case))
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T0[01]:00:00\+09:00 at rows \d, \d"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) >= 1
    assert list(tmp_path.iterdir()) == []


def test_repeated_time_message_names_both_positions(kma_http, tmp_path):
    """The message gives the repeated time and the 0-based positions of every row holding it."""
    kma_http([kma_page([kma_item(0, 1.0, 0), kma_item(1, 2.0, 0), kma_item(0, 1.0, 0)])])
    with pytest.raises(ValueError, match=r"2024-01-01T00:00:00\+09:00 at rows 0, 2"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_same_instant_written_with_an_offset_is_a_repeat(kma_http, tmp_path):
    """``2024-01-01T00:00+09:00`` and ``2023-12-31T15:00:00Z`` are one instant: a repeat, not two hours."""
    rows = [
        {"tm": "2024-01-01T00:00+09:00", "ta": "1", "icsr": "0"},
        {"tm": "2023-12-31T15:00:00Z", "ta": "9", "icsr": "0"},
    ]
    kma_http([kma_page(rows)])
    with pytest.raises(ValueError, match="repeat"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_a_b_a_pages_are_refused_by_the_repeated_time_rule():
    """Three one-row pages A, B, A (unnumbered) reach the announced total; the repeated time refuses them."""
    pages = [kma_page([kma_item(h, h + 1.0, 0)], total=3) for h in (0, 1, 0)]
    collected = collect_pages("KMA", lambda n: Page(pages[n - 1]["response"]["body"]["items"]["item"], 3, None))
    assert not collected.stopped_early
    with pytest.raises(ValueError, match="repeat"):
        kma_loader.build_kma_frame(collected.items)


# ------------------------------------------------------------- atomic cache files


def failing_writes(monkeypatch, directory, after_lines: int = 2):
    """Make every file opened for writing in ``directory`` fail with ENOSPC after ``after_lines`` lines."""
    import builtins
    import errno
    from pathlib import Path

    real_open = builtins.open

    class Stopped:
        def __init__(self, handle):
            self.handle = handle
            self.lines = 0

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()
            return False

        def __iter__(self):
            return iter(self.handle)

        def write(self, text):
            if self.lines >= after_lines:
                raise OSError(errno.ENOSPC, "simulated full disk")
            self.lines += text.count("\n")
            return self.handle.write(text)

    def stopping_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        inside = isinstance(file, (str, Path)) and Path(file).resolve().parent == Path(directory).resolve()
        return Stopped(handle) if inside and any(m in mode for m in "wax") else handle

    monkeypatch.setattr(builtins, "open", stopping_open)


@pytest.mark.parametrize("service", ["kma", "nier"])
def test_interrupted_cache_write_leaves_no_cache_to_read(kma_http, nier_http, tmp_path, monkeypatch, service):
    """A write that fails part-way (a full disk) leaves no cache file: the next call fetches again.

    Before, the loaders wrote the final file directly; after an ``OSError``
    on the second row the next call without a key read the one-row file as
    the complete answer.
    """
    if service == "kma":
        install, load = kma_http, kma_loader.get_kma_weather_data
        page = kma_page([kma_item(h, h + 1.0, 0) for h in range(3)])
    else:
        install, load = nier_http, nier_loader.get_nier_water_temp
        page = nier_page([nier_item(h, h + 1.0) for h in range(3)])
    install([page])
    with monkeypatch.context() as patched:
        failing_writes(patched, tmp_path)
        with pytest.raises(OSError, match="simulated full disk"):
            load("2024-01-01", "2024-01-01", api_key="test-key")
    assert list(tmp_path.iterdir()) == []
    monkeypatch.delenv("KMA_API_KEY")
    monkeypatch.delenv("NIER_API_KEY")
    with pytest.raises(MissingApiKeyError):
        load("2024-01-01", "2024-01-01")


@pytest.mark.parametrize("service", ["kma", "nier"])
def test_cache_file_appears_only_complete(kma_http, nier_http, tmp_path, service):
    """After a successful call the directory holds exactly the one cache file, with every row."""
    if service == "kma":
        kma_http([kma_page([kma_item(h, h + 1.0, 0) for h in range(3)])])
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    else:
        nier_http([nier_page([nier_item(h, h + 1.0) for h in range(3)])])
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    files = list(tmp_path.iterdir())
    assert len(files) == 1 and files[0].suffix == ".csv"
    assert len(pd.read_csv(files[0])) == 3


# ------------------------------------------------------------- finite results


def test_kma_large_irradiance_converts_without_overflow(kma_http):
    """1e303 MJ/m² converts to about 2.78e305 W/m²: the factor is applied as one number, so nothing overflows.

    Before, MJ were turned into J first and the intermediate 1e309 became ``inf``.
    """
    kma_http([kma_page([kma_item(0, 5.0, 1e303)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isfinite(df["ghi"].iloc[0])
    assert df["ghi"].iloc[0] == pytest.approx(1e303 * (1e6 / 3600.0), rel=1e-12)
    assert not df["ghi_missing"].iloc[0]


def test_kma_irradiance_whose_conversion_is_not_finite_is_missing(kma_http):
    """A finite reading whose W/m² value exceeds the float range is missing, never ``inf``."""
    kma_http([kma_page([kma_item(0, 5.0, 1e307), kma_item(1, 5.0, 1.0)])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert np.isnan(df["ghi"].iloc[0]) and bool(df["ghi_missing"].iloc[0])
    assert df["ghi"].iloc[1] == pytest.approx(1e6 / 3600.0)
    assert np.isfinite(df["ghi"].dropna()).all()


@pytest.mark.parametrize("service", ["kma", "nier"])
def test_interpolating_between_extreme_finite_values_stays_finite(kma_http, nier_http, monkeypatch, service):
    """The midpoint of -1e308 and +1e308 is 0, filled; no ``inf`` is stored as a value or a fill.

    Before, ``numpy.interp`` formed the difference 2e308, which overflows, and stored ``inf`` flagged as filled.
    """
    if service == "kma":
        kma_http([kma_page([kma_item(0, -1e308, 0), kma_item(1, None, 0), kma_item(2, 1e308, 0)])])
        df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
        values, filled = df["T0_K"] - 273.15, df["T0_filled"]
    else:
        nier_http([nier_page([nier_item(0, -1e308), nier_item(1, None), nier_item(2, 1e308)])])
        df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
        values, filled = df["Ts_C"], df["Ts_filled"]
    assert np.isfinite(df.select_dtypes("number")).all().all()
    assert values.iloc[1] == pytest.approx(0.0, abs=1e-6)
    assert filled.tolist() == [False, True, False]


def test_interpolation_is_exact_between_ordinary_values():
    """The convex form gives the same weights as linear interpolation: 1 h into a 3 h gap from 0 to 3 is 1."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="Asia/Seoul")
    values, filled = interpolate_limited(pd.Series([0.0, np.nan, np.nan, 3.0], index=index), 3.0)
    assert values.tolist() == pytest.approx([0.0, 1.0, 2.0, 3.0], abs=1e-12)
    assert filled.tolist() == [False, True, True, False]


# ------------------------------------------------------------- KMA time messages


@pytest.mark.parametrize(
    ("stamp", "shown"),
    [
        ("2024-01-01 01:00:00.500", "01:00:00.500"),
        ("2024-01-01T00:00:00.000000001", "00:00:00.000000001"),
        ("2024-01-01 00:30", "00:30:00"),
    ],
    ids=["half-second", "one-nanosecond", "half-hour"],
)
def test_kma_time_off_the_hour_is_named_with_its_row_and_fraction(kma_http, tmp_path, stamp, shown):
    """The message names the 0-based row and the time with its fractional seconds, so the cause is visible.

    Before, ``01:00:00.500`` was shown as ``01:00:00`` (an apparently valid hour) with no row.
    """
    kma_http([kma_page([kma_item(0, 1.0, 0), {"tm": stamp, "ta": "2", "icsr": "0"}])])
    with pytest.raises(ValueError, match=rf"not on the hour.*row 1 \(2024-01-01T{re.escape(shown)}"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_kma_time_with_a_negative_offset_is_converted_to_seoul(kma_http):
    """``2023-12-31T10:00:00-05:00`` is 2024-01-01 00:00 in Seoul: the sign of the offset is honoured."""
    kma_http([kma_page([{"tm": "2023-12-31T10:00:00-05:00", "ta": "2", "icsr": "0"}])])
    df = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert df.index[0] == pd.Timestamp("2024-01-01 00:00", tz="Asia/Seoul")


def test_kma_answer_with_no_tm_in_any_row_says_so(kma_http, tmp_path):
    """No row carries ``tm``: the message says none of the rows has it, with their count."""
    kma_http([kma_page([{"ta": "1", "icsr": "0"}, {"ta": "2", "icsr": "0"}])])
    with pytest.raises(ValueError, match=r"none of the 2 rows .*'tm'"):
        kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_times_a_few_seconds_apart_are_not_repeats(nier_http):
    """Instants are compared exactly: 00:00:00 and 00:00:30 are two measurements, not a repeat."""
    rows = [{"msrDate": "2024-01-01 00:00:00", "M38": "1"}, {"msrDate": "2024-01-01 00:00:30", "M38": "2"}]
    nier_http([nier_page(rows)])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert df["Ts_C"].tolist() == [1.0, 2.0]


def test_interpolation_never_fills_with_a_non_finite_value():
    """Called directly with an ``inf`` observation, the helper leaves the gap missing and unfilled, never ``inf``."""
    from enex_analysis.external_api._quality import interpolate_limited

    index = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Seoul")
    values, filled = interpolate_limited(pd.Series([np.inf, np.nan, 1.0], index=index), 3.0)
    assert np.isnan(values.iloc[1]) and filled.tolist() == [False, False, False]


def test_cache_round_trip_keeps_every_float_bit_for_bit(kma_http):
    """The cache reader parses floats exactly: 2.777777777777778e305 W/m² comes back unchanged.

    Before, ``read_csv``'s default fast parser read it one unit in the last place off.
    """
    kma_http([kma_page([kma_item(0, 5.0, 1e303), kma_item(1, 0.1 + 0.2, 0.3)])])
    fresh = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    cached = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    assert_same_frame(cached, fresh)
    assert cached["ghi"].iloc[0] == fresh["ghi"].iloc[0]


def test_a_page_served_again_stops_the_paging_at_once(loader, tmp_path):
    """The first page served again under a huge announced total costs one extra request, not thousands.

    Paging stops at the first page that repeats a measurement time already
    received; the frame builder then refuses the answer naming the time.
    Before this guard (after the page-fingerprint check was removed) the loader
    would keep requesting until ten million rows had arrived.
    """
    load, page, item, install = loader
    body = page([item(0, 1.0), item(1, 2.0)], total=10_000_000)
    http = install([body] * 5)
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T00:00:00\+09:00 at rows 0, 2"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_a_time_repeated_inside_the_first_page_stops_the_paging(loader, tmp_path):
    """A first page that already repeats a time is not followed by more requests, whatever total it announces."""
    load, page, item, install = loader
    http = install([page([item(0, 1.0), item(1, 2.0), item(0, 1.0)], total=10_000_000)] * 3)
    with pytest.raises(ValueError, match=r"repeat.*at rows 0, 2"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------- paging compares times as they are read


SAME_INSTANT = ["2024-01-01T00:00+09:00", "2023-12-31T15:00:00Z"]


@pytest.mark.parametrize("layout", ["across-pages", "within-a-page"])
def test_one_instant_spelled_two_ways_stops_the_paging(service, tmp_path, layout):
    """``2024-01-01T00:00+09:00`` and ``2023-12-31T15:00:00Z`` are one time: paging stops at the page holding both.

    The paging check reads the times as the frame builder does, so a repeat
    spelled differently stops it at once (one request when both spellings
    are on the first page) under a huge announced total, and the answer is
    refused naming the time and both rows. Before, the raw text was compared,
    and three requests were sent before the empty third page ended the paging
    as an incomplete answer (``ServiceResponseError``).
    """
    name, load, page, install = service
    first, second = (time_rows(name, [stamp]) for stamp in SAME_INSTANT)
    rows = [first, second, []] if layout == "across-pages" else [first + second, []]
    http = install([page(r, total=9_999_999) for r in rows], strict=True)
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T00:00:00\+09:00 at rows 0, 1") as caught:
        load("2024-01-01", "2024-01-01")
    assert type(caught.value) is ValueError
    assert len(http.calls) == (2 if layout == "across-pages" else 1)
    assert list(tmp_path.iterdir()) == []


def test_times_differing_only_in_trailing_spaces_stop_the_paging(service, tmp_path):
    """``2024-01-01 00:00`` followed by the same text with trailing spaces is one time, on the second page.

    Before, twelve one-row pages differing only in their trailing spaces were all requested.
    """
    name, load, page, install = service
    pages = [page(time_rows(name, ["2024-01-01 00:00" + " " * n]), total=9_999_999) for n in range(12)]
    http = install(pages + [page([], total=9_999_999)], strict=True)
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T00:00:00\+09:00 at rows 0, 1"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("first", "second"), [("0", "00"), ("0", 0), ("00", "0 "), (0, " 0")], ids=repr)
def test_nier_hour_spellings_of_one_time_stop_the_paging(nier_http, tmp_path, first, second):
    """The NIER hours ``0``, ``00``, ``0 `` and the integer 0 of one date are one time: the second page stops it."""
    pages = [
        nier_page([{"msrDate": "2024-01-01", "msrTime": hour, "M38": "7"}], total=9_999_999)
        for hour in (first, second, "1", "2")
    ]
    http = nier_http(pages, strict=True)
    with pytest.raises(ValueError, match=r"repeat.*2024-01-01T00:00:00\+09:00 at rows 0, 1"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("hours", "requests", "rows"),
    [((0, 0), 2, "0, 1"), ((0, 1, 0), 3, "0, 2"), ((0, 1, 2, 1), 4, "1, 3")],
    ids=["a-a", "a-b-a", "a-b-c-b"],
)
def test_one_row_pages_stop_at_the_first_repeated_time(loader, tmp_path, hours, requests, rows):
    """One-row pages under a large total: paging stops at the page that repeats any earlier page's time.

    Later pages with new hours are available, so a check that skipped
    one-row pages, or remembered only the previous page, would ask for them.
    """
    load, page, item, install = loader
    served = [page([item(h, h + 1.0)], total=100) for h in (*hours, 5, 6, 7, 8)]
    http = install(served)
    with pytest.raises(ValueError, match=rf"repeat.*at rows {rows}\b"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == requests
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("stamp", "message"),
    [
        ("11:00", r"cannot be read at row {row}\b"),
        ("", r"cannot be read at row {row}\b"),
        ("1987-05-10 02:30", r"at row {row} \(1987-05-10 02:30:00\) \(0-based"),
        ("1987-10-11 02:00", r"at row {row} \(1987-10-11 02:00:00\) \(0-based"),
        ("1912-01-01 00:00", r"at row {row} \(1912-01-01 00:00:00\) \(0-based"),
    ],
    ids=["clock-only", "blank", "nonexistent-local-time", "ambiguous-local-time", "nonexistent-at-the-1912-change"],
)
@pytest.mark.parametrize("readable_first", [False, True], ids=["first-page", "second-page"])
def test_paging_stops_at_the_first_page_with_a_time_that_cannot_be_read(
    service, tmp_path, stamp, message, readable_first
):
    """A page holding a time that cannot be read is the last one requested, whatever total is announced.

    The frame builder refuses any answer with such a time, so further pages
    cannot change the outcome. Before, such rows were left out of the repeat
    check: the same unreadable page served again under a large total was
    requested until the service ran dry.
    """
    name, load, page, install = service
    readable = [page(time_rows(name, ["2024-01-01 00:00"]), total=9_999_999)] if readable_first else []
    unreadable = [page(time_rows(name, [stamp]), total=9_999_999) for _ in range(12)]
    http = install(readable + unreadable, strict=True)
    with pytest.raises(ValueError, match=message.format(row=len(readable))):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == len(readable) + 1
    assert list(tmp_path.iterdir()) == []


def test_nier_paging_stops_at_a_date_only_row(nier_http, tmp_path):
    """A NIER row holding only ``msrDate`` (a date without a clock) ends the paging; the answer is refused.

    The row forms the single-field scheme ``msrDate``, whose date alone cannot
    be read; the frame builder then names the missing hour field of the
    answer's two-field scheme.
    """
    first = nier_page([{"msrDate": "2024-01-01", "msrTime": "0", "M38": "7"}], total=9_999_999)
    hourless = [nier_page([{"msrDate": "2024-01-01", "M38": "7"}], total=9_999_999) for _ in range(12)]
    http = nier_http([first, *hourless], strict=True)
    with pytest.raises(ValueError, match=r"'msrTime' is absent from row 1\b"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------ interpolation weights


@pytest.mark.parametrize("earlier_row", [False, True], ids=["alone", "after-a-january-row"])
def test_fill_weight_depends_only_on_the_neighbouring_times(nier_http, earlier_row):
    """2, missing, 8 at 0, 1 and 2 ns after 2024-06-01 00:00 fill 5, also after a 2024-01-01 row, and cache 5.

    Before, the weight came from float hours since the first row: with a row
    five months earlier the three times rounded to the same double, and the
    gap was filled with 2 (flagged and cached).
    """
    rows = [{"msrDate": f"2024-06-01 00:00:00.00000000{i}", "M38": v} for i, v in enumerate(["2", None, "8"])]
    if earlier_row:
        rows.insert(0, {"msrDate": "2024-01-01 00:00:00", "M38": "7"})
    http = nier_http([nier_page(rows)], strict=True)
    fresh = nier_loader.get_nier_water_temp("2024-01-01", "2024-06-01")
    cached = nier_loader.get_nier_water_temp("2024-01-01", "2024-06-01")
    lead = [7.0] if earlier_row else []
    assert fresh["Ts_C"].tolist() == [*lead, 2.0, 5.0, 8.0]
    assert fresh["Ts_filled"].tolist() == [False] * len(lead) + [False, True, False]
    assert_same_frame(cached, fresh)
    assert len(http.calls) == 1


def test_interpolation_weight_is_exact_for_nanosecond_gaps_far_from_the_first_row():
    """The helper fills 5 between 2 and 8 one nanosecond either side, whatever row precedes them."""
    from enex_analysis.external_api._quality import interpolate_limited

    for lead in ([], ["2000-01-01"]):
        stamps = [*lead, "2024-06-01 00:00:00", "2024-06-01 00:00:00.000000001", "2024-06-01 00:00:00.000000002"]
        index = pd.DatetimeIndex(stamps).tz_localize("Asia/Seoul").as_unit("ns")
        values, filled = interpolate_limited(pd.Series([7.0] * len(lead) + [2.0, np.nan, 8.0], index=index), 3.0)
        assert values.iloc[-2] == 5.0 and bool(filled.iloc[-2])


# --------------------------------------------------- atomic cache write failures


@pytest.mark.parametrize("stage", ["close", "write", "replace"])
def test_failed_cache_write_keeps_the_old_file_and_leaves_no_temporary(tmp_path, monkeypatch, stage):
    """A failure while closing, writing or renaming the temporary file removes it and keeps the existing cache.

    Before, a failing ``os.close`` right after ``mkstemp`` left an empty
    ``.tmp`` file behind, because the close was outside the cleanup.
    """
    import os

    from enex_analysis.external_api import _quality

    path = tmp_path / "cache.csv"
    path.write_text("datetime,v\nold\n")
    before = path.read_bytes()
    frame = pd.DataFrame({"v": [1.0, 2.0]}, index=pd.date_range("2024-01-01", periods=2, freq="h", name="datetime"))
    with monkeypatch.context() as patched:
        if stage == "close":
            real_close = os.close

            def failing_close(descriptor):
                real_close(descriptor)
                raise OSError("simulated close failure")

            patched.setattr(_quality.os, "close", failing_close)
        elif stage == "write":

            def failing_write(self, target, *args, **kwargs):
                with open(target, "w") as handle:
                    handle.write("datetime,v\n")
                raise OSError("simulated write failure")

            patched.setattr(pd.DataFrame, "to_csv", failing_write)
        else:
            patched.setattr(_quality.os, "replace", lambda *a: (_ for _ in ()).throw(OSError("simulated rename")))
        with pytest.raises(OSError, match="simulated"):
            _quality.write_cache_atomically(frame, path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cache.csv"]


# --------------------------------------------- NIER fields present in every row


@pytest.mark.parametrize(
    "middle",
    [{"M38 ": "6"}, {}, {"m38 ": "6", "remark": "x"}],
    ids=["name-with-a-space", "no-temperature-field", "other-fields-only"],
)
def test_nier_row_without_the_temperature_field_is_refused_naming_it(nier_http, tmp_path, middle):
    """Every row must carry the chosen temperature field: a row without ``M38`` is refused, not read as missing.

    Before, the field was looked up in the union of all rows' fields, so a
    middle row spelled ``"M38 "`` counted as a missing reading and its 6 °C
    was replaced by an interpolated 3 °C, and cached.
    """
    rows = [
        {"msrDate": "2024-01-01 00:00", "M38": "2"},
        {"msrDate": "2024-01-01 01:00", **middle},
        {"msrDate": "2024-01-01 02:00", "M38": "4"},
    ]
    nier_http([nier_page(rows)])
    with pytest.raises(ValueError, match=r"temperature field 'M38' is absent from row 1 \(0-based"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_nier_null_reading_under_the_right_name_is_a_missing_value(nier_http):
    """``M38: null`` carries the field: the reading is missing, flagged and, in a short gap, filled."""
    rows = [
        {"msrDate": "2024-01-01 00:00", "M38": "2"},
        {"msrDate": "2024-01-01 01:00", "M38": None},
        {"msrDate": "2024-01-01 02:00", "M38": "4"},
    ]
    nier_http([nier_page(rows)])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert df["Ts_C"].tolist() == [2.0, 3.0, 4.0]
    assert df["Ts_missing"].tolist() == [False, True, False]
    assert df["Ts_filled"].tolist() == [False, True, False]


@pytest.mark.parametrize(
    ("middle", "field"),
    [
        ({"msrDate": "2024-01-01"}, "msrTime"),
        ({"msrDate": "2024-01-01", "msrTime ": "1"}, "msrTime"),
        ({"msrdate": "2024-01-01", "msrTime": "1"}, "msrDate"),
    ],
    ids=["hour-absent", "hour-name-with-a-space", "date-in-lower-case"],
)
def test_nier_row_without_a_field_of_the_time_scheme_is_refused_naming_it(nier_http, tmp_path, middle, field):
    """Every row must carry every field of the answer's time scheme under its exact name."""
    rows = [
        {"msrDate": "2024-01-01", "msrTime": "0", "M38": "2"},
        {**middle, "M38": "6"},
        {"msrDate": "2024-01-01", "msrTime": "2", "M38": "4"},
    ]
    nier_http([nier_page(rows)])
    with pytest.raises(ValueError, match=rf"measurement-time field '{field}' is absent from row 1 \(0-based"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_nier_v9_cache_is_not_reused(nier_http, tmp_path):
    """NIER v9 files may hold a row without the temperature field filled by interpolation; they are never read."""
    (tmp_path / "nier_v9_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n2024-01-01 00:00:00+09:00,3.0,276.15,True,True\n"
    )
    http = nier_http([nier_page([nier_item(h, h + 1.0) for h in range(3)])])
    df = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 1 and df["Ts_C"].tolist() == [1.0, 2.0, 3.0]


# ------------------------------------------------ out-of-range dates are named


@pytest.mark.parametrize(
    ("stamps", "shown"),
    [
        (["2023-12-31T14:59:59.999999999Z", "2023-12-31T16:00:00Z"], "row 0 (2023-12-31)"),
        (["2024-01-01 00:00", "2024-01-02 00:00"], "row 1 (2024-01-02)"),
        (["2023-02-09 01:00", "2024-01-01 00:00", "2025-01-01 00:00"], "row 0 (2023-02-09), row 2 (2025-01-01)"),
    ],
    ids=["last-nanosecond-of-the-day-before", "day-after", "both-sides"],
)
def test_time_outside_the_requested_days_is_named_with_its_local_date(service, tmp_path, stamps, shown):
    """The message names each stray row's position and the local (Asia/Seoul) date it lies on.

    ``2023-12-31T14:59:59.999999999Z`` is 23:59:59.999999999 on 2023-12-31 in
    Seoul. Before, the message gave the requested days and ``row 0`` only.
    """
    name, load, page, install = service
    install([page(time_rows(name, stamps))])
    with pytest.raises(ValueError, match=rf"outside the requested days 2024-01-01 to 2024-01-01.*{re.escape(shown)}"):
        load("2024-01-01", "2024-01-01")
    assert list(tmp_path.iterdir()) == []


def test_paging_compares_instants_not_wall_clock_times_at_a_daylight_saving_change(service, tmp_path):
    """02:00+10:00 and 02:00+09:00 on 1987-10-11 share a Seoul wall clock but are two instants an hour apart.

    The paging check keys rows by instant, so the second page is not taken for
    a repeat: all three pages are requested and every row is kept. A check
    keyed by the local wall-clock time would stop after the second page and
    return two of the three rows without the total check.
    """
    name, load, page, install = service
    stamps = ["1987-10-11T02:00:00+10:00", "1987-10-11T02:00:00+09:00", "1987-10-11T04:00:00+09:00"]
    http = install([page(time_rows(name, [stamp]), total=3) for stamp in stamps], strict=True)
    df = load("1987-10-11", "1987-10-11")
    assert len(http.calls) == 3
    expected = pd.DatetimeIndex(stamps, tz="UTC").tz_convert("Asia/Seoul")
    assert set(expected).issubset(set(df.index))


def test_nier_paging_stops_at_a_row_whose_time_fields_form_no_scheme(nier_http, tmp_path):
    """A row with ``msrTime`` alone forms no time scheme: paging stops there and the answer is refused naming it.

    Row 0 has ``msrDate`` and ``msrTime``, row 1 only ``msrTime``; the total
    is 100 and a third, empty page is available. The paging check gives the
    row without a scheme no instant, so the second page is the last request,
    and the frame builder says that ``msrDate`` is absent from row 1. A check
    that skipped such rows would ask for the third page and end with an
    incomplete-answer error instead.
    """
    pages = [
        nier_page([{"msrDate": "2024-01-01", "msrTime": "0", "M38": "1"}], total=100),
        nier_page([{"msrTime": 1, "M38": "2"}], total=100),
        nier_page([], total=100),
    ]
    http = nier_http(pages, strict=True)
    with pytest.raises(ValueError, match=r"measurement-time field 'msrDate' is absent from row 1 \(0-based"):
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------- 30-minute changes of the Seoul offset


@pytest.mark.parametrize(
    ("first", "second", "shown"),
    [
        ("1961-08-09 23:00", "1961-08-10 01:00", "row 1 (1961-08-10T01:00:00+09:00)"),
        ("1954-03-20 23:00", "1954-03-21 01:00", "row 1 (1954-03-21T01:00:00+08:30)"),
        ("1911-12-31 23:00", "1912-01-01 01:00", "row 1 (1912-01-01T01:00:00+09:00)"),
    ],
    ids=["1961-08-10", "1954-03-21", "1912-01-01"],
)
def test_kma_hour_across_a_30_minute_offset_change_is_refused_naming_the_row(kma_http, tmp_path, first, second, shown):
    """Two local on-the-hour readings across a 30-minute change of the Seoul offset are refused, not trimmed.

    23:00 and 01:00 are 90 (1961, 1912) or 150 (1954) minutes apart as instants. The
    hourly grid is counted from the earliest reading, so 01:00 is not on it.
    Before, the reindex dropped it: the answer was returned and cached (v8)
    with 23:00 and a NaN half an hour off the local hour, and the 01:00
    reading was lost.
    """
    pages = [kma_page([kma_row(first, "3")], total=2), kma_page([kma_row(second, "9")], total=2)]
    http = kma_http(pages, strict=True)
    with pytest.raises(
        ValueError, match=rf"not a whole number of hours after the earliest one .* at {re.escape(shown)}"
    ):
        kma_loader.get_kma_weather_data(first[:10], second[:10])
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


def test_kma_grid_reference_is_the_earliest_time_whatever_the_response_order(kma_http, tmp_path):
    """Served as 1961-08-10 01:00 then 1961-08-09 23:00, the row off the earliest time's grid is row 0.

    The grid starts at the earliest time (23:00+08:30, 14:30Z), so 01:00+09:00
    (16:00Z) is off it by half an hour. A reference taken from the first row
    of the response instead would name 23:00 itself as row 1.
    """
    kma_http([kma_page([kma_row("1961-08-10 01:00", "9"), kma_row("1961-08-09 23:00", "3")])], strict=True)
    with pytest.raises(ValueError) as caught:
        kma_loader.get_kma_weather_data("1961-08-09", "1961-08-10")
    message = str(caught.value)
    assert "not a whole number of hours after the earliest one (1961-08-09T23:00:00+08:30)" in message
    assert "at row 0 (1961-08-10T01:00:00+09:00) (0-based" in message
    assert "row 1" not in message
    assert list(tmp_path.iterdir()) == []


def kma_row(stamp: str, ta: str) -> dict:
    """Build one KMA row at ``stamp`` with temperature ``ta`` and a zero irradiance."""
    return {"tm": stamp, "ta": ta, "icsr": "0"}


@pytest.mark.parametrize(
    ("day", "hours", "instants"),
    [
        ("2024-01-01", ["00:00", "01:00", "03:00"], ["2023-12-31T15:00Z", "16:00Z", "17:00Z", "18:00Z"]),
        ("1987-05-10", ["00:00", "01:00", "03:00"], ["1987-05-09T15:00Z", "16:00Z", "17:00Z"]),
        ("1987-10-11", ["00:00", "01:00", "03:00"], ["1987-10-10T14:00Z", "15:00Z", "16:00Z", "17:00Z", "18:00Z"]),
    ],
    ids=["ordinary-day", "1987-dst-start", "1987-dst-end"],
)
def test_kma_hours_on_an_ordinary_day_and_across_the_one_hour_dst_changes_still_load(kma_http, day, hours, instants):
    """Whole-hour shifts keep every reading on the grid: the hours load, with the absent ones as missing rows."""
    kma_http([kma_page([kma_row(f"{day} {hour}", str(i + 1)) for i, hour in enumerate(hours)])])
    df = kma_loader.get_kma_weather_data(day, day)
    first = pd.Timestamp(instants[0])
    expected = [first + pd.Timedelta(hours=i) for i in range(len(instants))]
    assert list(df.index.tz_convert("UTC")) == expected
    assert df["T0_K"].notna().sum() == len(df)
    assert df["T0_missing"].sum() == len(instants) - len(hours)


def test_kma_v8_and_nier_v10_caches_are_not_reused(kma_http, nier_http, tmp_path):
    """KMA v8 files may have lost a reading at a 30-minute offset change, NIER v10 files may hold a wrapped date."""
    (tmp_path / "kma_v8_108_2024-01-01_2024-01-01_gap3.0_nopos.csv").write_text(
        "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n"
        "2024-01-01 00:00:00+09:00,276.15,0.0,False,False,False,False\n"
    )
    (tmp_path / "nier_v10_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n2024-01-01 00:00:00+09:00,1.0,274.15,False,False\n"
    )
    http = kma_http([kma_page([kma_item(h, h + 10.0, 0) for h in range(3)])])
    kma = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    http_n = nier_http([nier_page([nier_item(h, h + 10.0) for h in range(3)])])
    nier = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == len(http_n.calls) == 1
    assert kma["T0_K"].tolist() == pytest.approx([283.15, 284.15, 285.15])
    assert nier["Ts_C"].tolist() == [10.0, 11.0, 12.0]


# --------------------------------------------------------- the supported time window

WINDOW_MESSAGE = (
    r"missing or cannot be read at {rows} \(0-based positions in the response\); each needs a full date and "
    r"time, .*inside the supported window from 1908-04-01 00:02:08 Asia/Seoul \(\+08:30, 1908-03-31T15:32:08Z\) "
    r"inclusive to 2100-01-01 00:00 Asia/Seoul \(\+09:00, 2099-12-31T15:00:00Z\) exclusive"
)
FIELD = {"kma": "KMA field 'tm'", "nier": "NIER field 'msrDate'"}


def refused_outside_the_window(name: str, rows: str) -> str:
    """Return the pattern of the unreadable-row error naming the service field and ``rows`` (``row 0, 2``)."""
    return re.escape(f"Measurement times in {FIELD[name]} are ") + WINDOW_MESSAGE.format(rows=re.escape(rows))


@pytest.mark.parametrize(
    ("day", "stamp", "utc"),
    [
        ("1908-04-01", "1908-03-31T15:32:08Z", "1908-03-31T15:32:08Z"),
        ("1908-04-01", "1908-04-01 00:02:08", "1908-03-31T15:32:08Z"),
        ("1908-04-01", "1908-03-31T15:32:07.999999999Z", None),
        ("1908-04-01", "1908-04-01 00:02:07.999999999", None),
        ("1908-04-01", "1908-04-01 00:00", None),
        ("1908-04-01", "1908-03-31T15:32:00Z", None),
        ("1908-04-01", "1908-03-31T15:30:00Z", None),
        ("2099-12-31", "2099-12-31T14:59:59.999999999Z", "2099-12-31T14:59:59.999999999Z"),
        ("2099-12-31", "2099-12-31 23:59:59.999999999", "2099-12-31T14:59:59.999999999Z"),
        ("2099-12-31", "2099-12-31T15:00:00Z", None),
        ("2099-12-31", "2100-01-01 00:00", None),
        ("1908-04-01", "1908-04-01T00:02:08+08:30", "1908-03-31T15:32:08Z"),
        ("1908-04-01", "1908-04-01T00:02:07.999999999+08:30", None),
        ("2099-12-31", "2099-12-31T23:59:59.999999999+09:00", "2099-12-31T14:59:59.999999999Z"),
        ("2099-12-31", "2100-01-01T00:00+09:00", None),
        ("1908-04-01", "1908-03-31T10:32:08-05:00", "1908-03-31T15:32:08Z"),
        ("1908-04-01", "1908-03-31T16:32:08+01:00", "1908-03-31T15:32:08Z"),
        ("2099-12-31", "2099-12-31T10:00:00-05:00", None),
    ],
    ids=[
        "lower-bound-utc",
        "lower-bound-local",
        "1ns-before-lower-utc",
        "1ns-before-lower-local",
        "local-mean-time-gap-midnight",
        "local-mean-time-15-32Z",
        "local-mean-time-15-30Z",
        "1ns-before-upper-utc",
        "1ns-before-upper-local",
        "upper-bound-utc",
        "upper-bound-local",
        "lower-bound-seoul-offset",
        "1ns-before-lower-seoul-offset",
        "1ns-before-upper-seoul-offset",
        "upper-bound-seoul-offset",
        "lower-bound-negative-offset",
        "lower-bound-non-seoul-offset",
        "upper-bound-negative-offset",
    ],
)
def test_nier_window_edges_are_the_same_on_both_pandas(nier_http, tmp_path, day, stamp, utc):
    """The lower bound (with or without an offset) loads and 1 ns before it is refused; the upper bound is refused.

    A time with an offset is judged by its UTC instant, the written clock
    minus the offset: ``00:02:08+08:30`` is the lower bound itself and
    ``2100-01-01T00:00+09:00`` the upper one. So are offsets other than
    Seoul's, with either sign: ``1908-03-31T10:32:08-05:00`` and
    ``1908-03-31T16:32:08+01:00`` are the lower bound (Seoul ``00:02:08+08:30``,
    cached as ``1908-03-31 15:32:08+00:00``) and ``2099-12-31T10:00:00-05:00``
    the upper one. Dropping the sign of a negative offset would refuse the
    ``-05:00`` lower bound; reading any non-zero offset as a wall clock would
    refuse both lower bounds. Either would let the ``-05:00`` upper bound
    past the window check.

    Before 1908-04-01 00:02:08 (+08:30, 1908-03-31T15:32:08Z) Seoul kept local
    mean time, +08:28 in pandas 2 (pytz) and +08:27:52 in pandas 3
    (zoneinfo). Before, ``1908-04-01 00:00`` loaded as 15:32:00Z on pandas 2
    and was refused as a daylight-saving gap on pandas 3, and
    ``1908-03-31T15:32:00Z`` fell on 1908-04-01 in pandas 2 and on 1908-03-31
    in pandas 3. Every time on the refused side is now an unreadable row,
    named with the field, on both.
    """
    http = nier_http([nier_page(time_rows("nier", [stamp]))], strict=True)
    if utc is None:
        with pytest.raises(ValueError, match=refused_outside_the_window("nier", "row 0")) as caught:
            nier_loader.get_nier_water_temp(day, day)
        assert type(caught.value) is ValueError
        assert list(tmp_path.iterdir()) == []
        assert len(http.calls) == 1
        return
    import csv

    fresh = nier_loader.get_nier_water_temp(day, day)
    (path,) = tmp_path.glob("nier_*.csv")
    with path.open(newline="") as handle:
        assert [record["datetime"] for record in csv.DictReader(handle)] == [str(pd.Timestamp(utc))]
    cached = nier_loader.get_nier_water_temp(day, day)
    assert list(fresh.index.tz_convert("UTC")) == [pd.Timestamp(utc)]
    assert fresh.index[0].utcoffset() == pd.Timedelta(hours=8.5 if day < "2000" else 9)
    assert_same_frame(cached, fresh)
    assert len(http.calls) == 1


@pytest.mark.parametrize(
    ("day", "stamp", "outcome"),
    [
        ("1908-04-01", "1908-03-31T15:32:08Z", "off the hour"),
        ("1908-04-01", "1908-04-01 00:02:08", "off the hour"),
        ("1908-04-01", "1908-04-01 00:00", "outside"),
        ("1908-04-01", "1908-04-01 01:00", "1908-03-31T16:30:00Z"),
        ("2099-12-31", "2099-12-31 23:00", "2099-12-31T14:00:00Z"),
        ("2099-12-31", "2099-12-31T15:00:00Z", "outside"),
        ("2099-12-31", "2100-01-01 00:00", "outside"),
    ],
    ids=[
        "lower-bound-utc",
        "lower-bound-local",
        "midnight-before-the-window",
        "first-hour",
        "last-hour",
        "upper-bound-utc",
        "upper-bound-local",
    ],
)
def test_kma_window_edges_are_the_same_on_both_pandas(kma_http, tmp_path, day, stamp, outcome):
    """KMA: the lower bound is not on the hour (refused alike), 01:00 is the first hour, 2100 is outside.

    The off-the-hour message shows ``1908-04-01T00:02:08+08:30`` on both
    pandas. Before, ``1908-04-01 00:00`` loaded on pandas 2 (+08:28) and was
    refused as a daylight-saving gap on pandas 3.
    """
    http = kma_http([kma_page(time_rows("kma", [stamp]))], strict=True)
    if outcome == "off the hour":
        with pytest.raises(ValueError, match=re.escape("not on the hour at row 0 (1908-04-01T00:02:08+08:30)")):
            kma_loader.get_kma_weather_data(day, day)
    elif outcome == "outside":
        with pytest.raises(ValueError, match=refused_outside_the_window("kma", "row 0")):
            kma_loader.get_kma_weather_data(day, day)
    else:
        fresh = kma_loader.get_kma_weather_data(day, day)
        assert list(fresh.index.tz_convert("UTC")) == [pd.Timestamp(outcome)]
        assert_same_frame(kma_loader.get_kma_weather_data(day, day), fresh)
        assert len(http.calls) == 1
        return
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("start", "end", "named"),
    [
        ("1908-03-31", "1908-04-01", "start_date 1908-03-31"),
        ("1907-12-01", "1907-12-01", "start_date 1907-12-01"),
        ("1800-01-01", "2200-01-01", "start_date 1800-01-01"),
        ("2099-12-31", "2100-01-01", "end_date 2100-01-01"),
        ("1908-04-01", "1908/03/31", "end_date 1908-03-31"),
        ("0200-01-01", "2024-01-01", "start_date 0200-01-01"),
        ("0999-12-31", "2024-01-01", "start_date 0999-12-31"),
        ("0020-01-01", "2024-01-01", "start_date 0020-01-01"),
        (np.datetime64("20000-01-01", "s"), "2024-01-01", "start_date 20000-01-01"),
    ],
)
def test_requested_day_outside_the_window_is_refused_before_any_request(service, tmp_path, start, end, named):
    """A start or end day outside 1908-04-01 to 2099-12-31 is a ``ValueError`` naming the argument; nothing is asked.

    Before, 1907-12-01 was requested and cached in UTC; pandas 3 read a
    pandas 2 cache of its midnight back as 1907-11-30 23:59:52 with no
    request, and the other way round as 1907-12-01 00:00:08. Years below 1000
    are refused and named with four digits on every platform: glibc's
    ``strftime("%Y")`` gives ``200``, which sorts between the two day texts.
    Days are compared as numbers: the text ``20000-01-01`` (a NumPy datetime
    pandas accepts) also sorts between them.
    """
    name, load, _page, install = service
    http = install([], strict=True)
    with pytest.raises(ValueError, match=re.escape(f"{named} is outside the supported days 1908-04-01 to 2099-12-31")):
        load(start, end, api_key="synthetic")
    assert http.calls == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("day", "stamps", "rows", "gap"),
    [
        ("2000-01-01", ["1800-01-01 00:00Z", "2000-01-01 00:00Z", "2200-01-01 00:00Z"], "row 0, 2", float("inf")),
        ("2000-01-01", ["1800-01-01 00:00Z", "2000-01-01 00:00Z", "2200-01-01 00:00Z"], "row 0, 2", 1e20),
        ("2000-01-01", ["1800-01-01 00:00Z", "2000-01-01 00:00Z", "2200-01-01 00:00Z"], "row 0, 2", 3.0),
        ("1909-01-01", ["1909-01-01 00:00", "2210-01-01 00:00"], "row 1", 3.0),
        ("1913-01-01", ["1913-01-01 00:00", "2213-01-01 00:00"], "row 1", 3.0),
        ("2024-01-01", ["1677-09-21 09:00"], "row 0", 3.0),
        ("2024-01-01", ["1677-09-21 00:32:00Z"], "row 0", 3.0),
        ("2024-01-01", ["1677-09-21 00:32:08Z"], "row 0", 3.0),
        ("2024-01-01", ["1677-09-21 00:12:43.145224192Z"], "row 0", 3.0),
        ("2024-01-01", ["2262-04-11 14:47:16.854775808Z"], "row 0", 3.0),
        ("2024-01-01", ["2262-04-11 23:06:33.709551616-09:00"], "row 0", 3.0),
        ("2024-01-01", ["2024-01-01 00:00", "2300-01-01 00:00"], "row 1", 3.0),
        ("2024-01-01", ["2024-01-01 12:00", "0000-01-01 00:00"], "row 1", 3.0),
        ("2024-01-01", ["2024-01-01 12:00Z", "0000-01-01 00:00Z"], "row 1", 3.0),
    ],
    ids=[
        "1800-2000-2200-inf",
        "1800-2000-2200-1e20",
        "1800-2000-2200-3h",
        "1909-2210",
        "1913-2213",
        "1677-local",
        "1677-00-32-00Z",
        "1677-00-32-08Z",
        "1ns-before-pandas-min",
        "1ns-past-seoul-pandas-max",
        "1ns-past-utc-pandas-max",
        "2300",
        "year-zero-local",
        "year-zero-utc",
    ],
)
def test_times_far_outside_the_window_are_refused_naming_the_rows(service, tmp_path, day, stamps, rows, gap):
    """Times the reviews showed overflowing, wrapping or splitting by pandas version are unreadable rows on both.

    The middle reading of 1800/2000/2200 is null. Before, NIER filled it
    with 0 (between 10 and 20) at an unbounded limit, because the sum of the
    two ~200-year distances overflowed int64 nanoseconds, and raised
    ``OverflowError`` at 3 h; KMA refused 1913/2213 as off its hourly grid
    (the difference overflowed), and the 1677 rows were read on pandas 3,
    wrapped or raised ``OverflowError``/``OutOfBoundsDatetime`` (KMA with a
    position). Every case is now a ``ValueError`` naming the field and rows,
    with nothing cached. Year 0 (``0000-01-01 00:00``, with or without
    ``Z``) is no calendar date, so the window check cannot split it; if it
    were let through to pandas, pandas 3 would end in a bare
    ``OutOfBoundsDatetime`` (a ``ValueError`` subclass) naming neither the
    field nor the row, hence the exact type.
    """
    name, load, page, install = service
    items = time_rows(name, stamps)
    if len(stamps) == 3:
        items[1]["ta" if name == "kma" else "M38"] = None
    http = install([page(items)], strict=True)
    position = {"latitude": 37.5, "longitude": 127.0} if name == "kma" else {}
    with pytest.raises(ValueError, match=refused_outside_the_window(name, rows)) as caught:
        load(day, day, max_gap_hours=gap, **position)
    assert type(caught.value) is ValueError
    assert len(http.calls) == 1
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("first", "row", "fields"),
    [
        (
            {"msrDate": "2024-01-01", "msrTime": "0"},
            {"msrDate": "2300-01-01", "msrTime": "0"},
            "fields 'msrDate' + 'msrTime'",
        ),
        (
            {"MSR_DATE": "2024-01-01", "MSR_TIME": "0"},
            {"MSR_DATE": "2300-01-01", "MSR_TIME": "0"},
            "fields 'MSR_DATE' + 'MSR_TIME'",
        ),
        ({"MSR_DATE": "2024-01-01 00:00"}, {"MSR_DATE": "2300-01-01 00:00"}, "field 'MSR_DATE'"),
        ({"msr_dt": "202401010000"}, {"msr_dt": "230001010000"}, "field 'msr_dt'"),
    ],
    ids=["msrDate-msrTime", "MSR_DATE-MSR_TIME", "MSR_DATE", "msr_dt"],
)
def test_nier_time_outside_the_window_names_the_fields_of_the_scheme(nier_http, tmp_path, first, row, fields):
    """The message names the NIER fields the time was read from and row 1, never the text written in them."""
    nier_http([nier_page([{**first, "M38": "1"}, {**row, "M38": "2"}])])
    with pytest.raises(ValueError, match=re.escape(f"Measurement times in NIER {fields} are missing")) as caught:
        nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert "at row 1 (0-based" in str(caught.value) and "2300" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


def test_supported_window_is_defined_for_asia_seoul_only():
    """The window's wall-clock bounds are Seoul's; another zone is refused rather than checked with them."""
    from enex_analysis.external_api._quality import measurement_instants, to_local_index

    with pytest.raises(ValueError, match="supported window is defined for Asia/Seoul, not UTC"):
        to_local_index(["2024-01-01 00:00"], "UTC", "a field")
    with pytest.raises(ValueError, match="supported window is defined for Asia/Seoul, not UTC"):
        measurement_instants(["2024-01-01 00:00"], "UTC")


def test_kma_v9_and_nier_v11_caches_are_not_reused(kma_http, nier_http, tmp_path):
    """KMA v9 and NIER v11 files may hold a pre-1908 time placed by another time-zone database; never read."""
    (tmp_path / "kma_v9_108_2024-01-01_2024-01-01_gap3.0_nopos.csv").write_text(
        "datetime,T0_K,ghi,T0_missing,T0_filled,ghi_missing,ghi_night_assumed\n"
        "2023-12-31 15:00:00+00:00,276.15,0.0,False,False,False,False\n"
    )
    (tmp_path / "nier_v11_S04005_2024-01-01_2024-01-01_gap3.0.csv").write_text(
        "datetime,Ts_C,Ts_K,Ts_missing,Ts_filled\n2023-12-31 15:00:00+00:00,1.0,274.15,False,False\n"
    )
    http = kma_http([kma_page([kma_item(h, h + 10.0, 0) for h in range(3)])])
    kma = kma_loader.get_kma_weather_data("2024-01-01", "2024-01-01")
    http_n = nier_http([nier_page([nier_item(h, h + 10.0) for h in range(3)])])
    nier = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == len(http_n.calls) == 1
    assert kma["T0_K"].tolist() == pytest.approx([283.15, 284.15, 285.15])
    assert nier["Ts_C"].tolist() == [10.0, 11.0, 12.0]


def test_interpolation_takes_distances_only_for_the_gaps_it_fills():
    """A missing value before the first observation, 301 years from it, is left missing without any arithmetic.

    Before, the distances of every missing value were computed, including
    the leading one, and ``OverflowError`` was raised (1909 to 2210 is more
    than int64 nanoseconds hold).
    """
    from enex_analysis.external_api._quality import interpolate_limited

    # In nanoseconds, as the loaders build it (pandas 3 would otherwise infer microseconds from the text).
    index = pd.DatetimeIndex(["1909-01-01", "2210-01-01"], tz="Asia/Seoul").as_unit("ns")
    values, filled = interpolate_limited(pd.Series([np.nan, 20.0], index=index), 3.0)
    assert np.isnan(values.iloc[0]) and values.iloc[1] == 20.0
    assert filled.tolist() == [False, False]


# ----------------------------------------- weights at the far end of a long gap


@pytest.mark.parametrize(
    ("days", "left"),
    [(152, 13_132_800_000_000_000), (1, 86_400_000_000_000)],
    ids=["152-days", "24-hours"],
)
def test_fill_one_nanosecond_before_the_right_end_of_a_long_gap_keeps_the_small_weight(nier_http, days, left):
    """Between ``left`` and 0, a fill 1 ns before the right end is ``left * 1 ns / span`` = 1.0, not 0.0 or 0.9976.

    The left weight is 1 ns over the span, taken from its own integer
    distance. Before, ``1 - w`` lost it: the 152-day case filled 0.0 and the
    24-hour case 0.9976020010071807, flagged and cached.
    """
    import math
    from fractions import Fraction

    base = pd.Timestamp("2024-01-01")
    end = base + pd.Timedelta(days=days)
    middle = end - pd.Timedelta(1, "ns")
    rows = [{"msrDate": str(t), "M38": v} for t, v in [(base, str(left)), (middle, None), (end, "0")]]
    http = nier_http([nier_page(rows)], strict=True)
    options = {"start_date": str(base.date()), "end_date": str(end.date()), "max_gap_hours": days * 24}
    fresh = nier_loader.get_nier_water_temp(**options)
    cached = nier_loader.get_nier_water_temp(**options)
    exact = Fraction(left) * Fraction(1, (end - base).value)
    assert abs(fresh["Ts_C"].iloc[1] - float(exact)) <= math.ulp(float(exact))
    assert fresh["Ts_C"].iloc[1] == 1.0
    assert fresh["Ts_filled"].tolist() == [False, True, False]
    assert_same_frame(cached, fresh)
    assert len(http.calls) == 1


def test_fill_weights_stay_within_a_few_ulp_of_the_exact_value_on_ordinary_gaps():
    """On hourly gaps of ordinary temperatures every fill is within 2 ulp (of the larger reading) of the exact value."""
    import math
    from fractions import Fraction

    from enex_analysis.external_api._quality import interpolate_limited

    rng = np.random.default_rng(20261218)
    for _ in range(200):
        span = int(rng.integers(2, 7))
        left, right = (round(float(v), 1) for v in rng.uniform(-30, 40, 2))
        index = pd.date_range("2024-01-01", periods=span + 1, freq="h", tz="Asia/Seoul")
        values = pd.Series([left] + [np.nan] * (span - 1) + [right], index=index)
        filled, _ = interpolate_limited(values, float(span))
        for step in range(1, span):
            exact = Fraction(left) * Fraction(span - step, span) + Fraction(right) * Fraction(step, span)
            assert abs(filled.iloc[step] - float(exact)) <= 2 * math.ulp(max(abs(left), abs(right)))


# --------------------------------------------------- sub-microsecond paging keys


def test_nanosecond_apart_times_on_separate_pages_are_all_requested_and_kept(nier_http):
    """0, 1 and 2 ns after 2024-01-01 00:00 on three one-row pages (2, null, 8; total 3): 3 requests, [2, 5, 8].

    A paging key rounded to whole microseconds would take the second page
    for a repeat of the first, and a key of ``None`` for a time with a
    sub-microsecond part for an unreadable one; either would stop after two
    requests with only [2, NaN].
    """
    stamps = [f"2024-01-01 00:00:00.00000000{i}" for i in range(3)]
    pages = [nier_page([{"msrDate": t, "M38": v}], total=3) for t, v in zip(stamps, ["2", None, "8"], strict=True)]
    http = nier_http(pages, strict=True)
    fresh = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    cached = nier_loader.get_nier_water_temp("2024-01-01", "2024-01-01")
    assert len(http.calls) == 3
    assert fresh["Ts_C"].tolist() == [2.0, 5.0, 8.0]
    assert_same_frame(cached, fresh)


def test_collect_pages_reports_when_it_stopped_early():
    """A repeated time stops the paging with ``stopped_early``; reaching the announced total does not."""
    pages = [[{"t": 0}], [{"t": 1}], [{"t": 0}], [{"t": 2}]]

    def keys(rows):
        return [row["t"] for row in rows]

    stopped = collect_pages("KMA", lambda n: Page(pages[n - 1], 4, None), instants=keys)
    assert stopped.stopped_early and [row["t"] for row in stopped.items] == [0, 1, 0]
    complete = collect_pages("KMA", lambda n: Page(pages[n - 1], 2, None), instants=keys)
    assert not complete.stopped_early and [row["t"] for row in complete.items] == [0, 1]


def test_answer_whose_paging_stopped_early_is_refused_even_if_the_frame_builds(service, tmp_path, monkeypatch):
    """If the paging check stops early but the frame builder accepts the rows, the loader still refuses the answer.

    The paging keys are replaced so that every row looks like a repeat: the
    paging stops after two of three distinct one-row pages, and the two rows
    build a valid frame. The loader raises ``ServiceResponseError`` and
    writes nothing, instead of returning and caching the partial answer.
    """
    name, load, page, install = service
    if name == "kma":
        monkeypatch.setattr(kma_loader, "instant_keys", lambda instants: [0] * len(instants))
    else:
        monkeypatch.setattr(nier_loader, "_page_instants", lambda rows: [0] * len(rows))
    stamps = ["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00"]
    http = install([page(time_rows(name, [stamp]), total=3) for stamp in stamps], strict=True)
    with pytest.raises(ServiceResponseError, match="paging stopped at a repeated or unreadable"):
        load("2024-01-01", "2024-01-01")
    assert len(http.calls) == 2
    assert list(tmp_path.iterdir()) == []


# ------------------------------------------------------------ cache written in UTC


@pytest.mark.parametrize(
    ("day", "hours", "written"),
    [
        ("2024-01-01", ["00:00", "01:00"], ["2023-12-31 15:00:00+00:00", "2023-12-31 16:00:00+00:00"]),
        ("1908-04-01", ["01:00", "02:00"], ["1908-03-31 16:30:00+00:00", "1908-03-31 17:30:00+00:00"]),
    ],
    ids=["2024", "first-hours-of-the-window"],
)
def test_cache_file_holds_the_utc_instants(service, tmp_path, day, hours, written):
    """The ``datetime`` field of the cache file is each instant in UTC with ``+00:00``, read back to Asia/Seoul.

    Writing the local times instead (``2024-01-01 00:00:00+09:00``) reads
    back to the same frame under one pandas, so only the file text tells
    the two apart; the reader of another pandas must find instants.
    """
    import csv

    name, load, page, install = service
    install([page(time_rows(name, [f"{day} {hour}" for hour in hours]))])
    fresh = load(day, day)
    (path,) = tmp_path.glob(f"{name}_*.csv")
    with path.open(newline="") as handle:
        assert [record["datetime"] for record in csv.DictReader(handle)] == written
    assert_same_frame(load(day, day), fresh)
