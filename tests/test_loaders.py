"""Offline checks of the KMA and NIER loaders: missingness is measured, flagged and bounded."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from enex_analysis.external_api import kma_loader, nier_loader


class FakeResponse:
    """Minimal stand-in for ``requests.Response``."""

    def __init__(self, payload: dict, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = "fake"

    def json(self) -> dict:
        """Return the canned JSON body."""
        return self._payload


class FakeHttp:
    """Records calls and serves canned pages in order."""

    def __init__(self, pages: list[dict]):
        self.pages = pages
        self.calls: list[dict] = []

    def get(self, url, params=None, **kwargs):
        """Serve the next page and remember the request."""
        self.calls.append({"url": url, "params": dict(params or {}), **kwargs})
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


@pytest.fixture
def kma_http(monkeypatch, tmp_path):
    """Route the KMA loader to a scratch cache and a fake HTTP layer."""
    monkeypatch.setattr(kma_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("KMA_API_KEY", "test-key")

    def install(pages):
        http = FakeHttp(pages)
        monkeypatch.setattr(kma_loader.requests, "get", http.get)
        return http

    return install


@pytest.fixture
def nier_http(monkeypatch, tmp_path):
    """Route the NIER loader to a scratch cache and a fake HTTP layer."""
    monkeypatch.setattr(nier_loader, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("NIER_API_KEY", "test-key")

    def install(pages):
        http = FakeHttp(pages)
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
    assert list(second.columns) == list(first.columns)
    assert second["T0_filled"].tolist() == first["T0_filled"].tolist()
    np.testing.assert_allclose(second["T0_K"], first["T0_K"])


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
    assert second["Ts_filled"].tolist() == first["Ts_filled"].tolist()
    np.testing.assert_allclose(second["Ts_K"], first["Ts_K"])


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
