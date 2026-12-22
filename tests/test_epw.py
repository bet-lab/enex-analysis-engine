"""EnergyPlus weather (EPW) files as the solar models' site, clock and schedules (``enex_analysis.epw``).

Every EPW file here is synthetic, written by the test in the format of the
EnergyPlus Auxiliary Programs manual (eight header lines, then one record per
hour with 35 fields).  The expected schedules are worked out by hand from the
records written; the end-to-end runs use a clear-sky file generated with
pvlib's simplified Solis model (generated, not observed weather).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.epw import EPWCalendarError, EPWFormatError, EPWMissingValueError, read_epw
from enex_analysis.solar_site import BeamBelowHorizonWarning, Site
from enex_analysis.tmhp.subsystems import PhotovoltaicSystem, SolarThermalCollector

HEADER_TAIL = [
    "DESIGN CONDITIONS,0",
    "TYPICAL/EXTREME PERIODS,0",
    "GROUND TEMPERATURES,0",
    "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
    "COMMENTS 1,synthetic test file",
    "COMMENTS 2,",
]
SEOUL = (37.57, 126.98, 9.0)


def record(year, month, day, hour, T="20.0", dni="0", dhi="0") -> str:
    """One hourly EPW record (35 fields); only the date, dry-bulb, DNI and DHI vary."""
    fields = [year, month, day, hour, 60, "?9?9?9?9E0?9?9?9?9*9?9?9?9?9?9?9?9?9*_*9*9*9*9*9"]
    fields += [T, 10.0, 60, 101325, 0, 1415, 350, 0, dni, dhi]  # dry bulb ... DHI (fields 7 to 16)
    fields += [0, 0, 0, 0, 180, 2.0, 5, 3, 777.7, 77777, 9, 999999999, 0, 0.2, 0, 88, 0.2, 0, 1]
    assert len(fields) == 35
    return ",".join(str(f) for f in fields)


def write_epw(
    path: Path,
    records: list[str],
    site: tuple[float, float, float] = SEOUL,
    per_hour: int = 1,
) -> Path:
    """An EPW file with the given site, records per hour and records."""
    lat, lon, tz = site
    lines = [f"LOCATION,Testville,TS,KOR,Synthetic,000000,{lat},{lon},{tz},38.0", *HEADER_TAIL]
    lines.append(f"DATA PERIODS,1,{per_hour},Data,Sunday, 1/ 1,12/31")
    path.write_text("\n".join([*lines, *records]) + "\n", encoding="ascii")
    return path


def day_records(year, month, day, temps, dni=None, dhi=None, first_hour=1) -> list[str]:
    """Consecutive records of one day from ``first_hour`` on."""
    dni = dni if dni is not None else [0] * len(temps)
    dhi = dhi if dhi is not None else [0] * len(temps)
    return [
        record(year, month, day, first_hour + i, T, n, d)
        for i, (T, n, d) in enumerate(zip(temps, dni, dhi, strict=True))
    ]


# --------------------------------------------------------------------- header and site


def test_location_signs_give_the_site(tmp_path):
    """East-positive longitude and a negative time zone are read as written: Denver is (39.74, -104.99, -7)."""
    path = write_epw(tmp_path / "w.epw", day_records(2021, 3, 5, [1.0, 2.0]), site=(39.74, -104.99, -7.0))
    w = read_epw(path)
    assert w.site == Site(39.74, -104.99, -7.0)
    assert w.start_time == pd.Timestamp("2021-03-05 00:00")
    assert w.start_time.tzinfo is None
    assert w.hours == 2


def test_location_out_of_range_is_named(tmp_path):
    path = write_epw(tmp_path / "w.epw", day_records(2021, 1, 1, [1.0]), site=(95.0, 10.0, 1.0))
    with pytest.raises(EPWFormatError, match=r"line 1: LOCATION site latitude must be finite and in \[-90, 90\]"):
        read_epw(path)


def test_sub_hourly_files_are_rejected(tmp_path):
    path = write_epw(tmp_path / "w.epw", day_records(2021, 1, 1, [1.0]), per_hour=4)
    with pytest.raises(EPWFormatError, match="4 records per hour; only hourly EPW files are read"):
        read_epw(path)


def test_a_file_without_records_is_rejected(tmp_path):
    path = write_epw(tmp_path / "w.epw", [])
    with pytest.raises(EPWFormatError, match="no data records"):
        read_epw(path)


def test_data_is_indexed_by_the_end_of_each_hour_and_read_only(tmp_path):
    """Hour N of a day ends at N:00, hour 24 at midnight of the next day; the stored arrays cannot be changed."""
    temps = [float(i) for i in range(24)] + [30.0]
    records = day_records(2021, 1, 1, temps[:24]) + day_records(2021, 1, 2, temps[24:])
    w = read_epw(write_epw(tmp_path / "w.epw", records))
    data = w.data
    assert data.index[0] == pd.Timestamp("2021-01-01 01:00")
    assert data.index[23] == pd.Timestamp("2021-01-02 00:00")
    assert data["T0 [°C]"].iloc[23] == 23.0
    assert list(data.columns) == ["T0 [°C]", "I_DN [W/m2]", "I_dH [W/m2]"]
    data.iloc[0, 0] = 99.0  # a copy
    assert w.data.iloc[0, 0] == 0.0
    with pytest.raises(ValueError, match="read-only"):
        w._T0[0] = 1.0


# ----------------------------------------------------------------------- schedules

TEMPS = [10.0, 12.0, 16.0, 14.0]
DNI = [100, 200, 300, 400]
DHI = [10, 20, 30, 40]


@pytest.fixture
def four_hours(tmp_path):
    return read_epw(write_epw(tmp_path / "w.epw", day_records(2021, 6, 1, TEMPS, DNI, DHI)))


def test_hourly_steps_take_each_records_irradiance(four_hours):
    """dt = 1 h: the irradiance is the record's; the temperature the mean of the line over the hour.

    The line runs through 10 (held before the first instant), 10 at 1 h, 12, 16, 14:
    hour 1 averages 10 and 10, hour 2 10 and 12, hour 3 12 and 16, hour 4 16 and 14.
    """
    s = four_hours.schedules(dt_s=3600)
    np.testing.assert_array_equal(s["I_DN_schedule"], [100, 200, 300, 400])
    np.testing.assert_array_equal(s["I_dH_schedule"], [10, 20, 30, 40])
    np.testing.assert_allclose(s["T0_schedule"], [10.0, 11.0, 14.0, 15.0])


def test_sub_hourly_steps_hold_the_irradiance_and_take_the_temperature_at_the_midpoint(four_hours):
    """dt = 30 min: midpoints at 0.25, 0.75, 1.25 ... h on the line 10, 10, 12, 16, 14."""
    s = four_hours.schedules(dt_s=1800)
    np.testing.assert_array_equal(s["I_DN_schedule"], [100, 100, 200, 200, 300, 300, 400, 400])
    np.testing.assert_array_equal(s["I_dH_schedule"], [10, 10, 20, 20, 30, 30, 40, 40])
    np.testing.assert_allclose(s["T0_schedule"], [10.0, 10.0, 10.5, 11.5, 13.0, 15.0, 15.5, 14.5])


def test_a_quarter_hour_step(four_hours):
    """dt = 15 min, first 1.5 h: midpoints 0.125 ... 1.375 h; the second hour climbs from 10 to 12."""
    s = four_hours.schedules(dt_s=900, simulation_period_sec=5400)
    np.testing.assert_array_equal(s["I_DN_schedule"], [100] * 4 + [200] * 2)
    np.testing.assert_allclose(s["T0_schedule"], [10.0, 10.0, 10.0, 10.0, 10.25, 10.75])


def test_multi_hour_steps_average_the_hours(four_hours):
    """dt = 2 h: irradiance (100+200)/2 and (300+400)/2; temperature the mean of the trapezoids (10+11)/2, (14+15)/2."""
    s = four_hours.schedules(dt_s=7200.0)
    np.testing.assert_allclose(s["I_DN_schedule"], [150.0, 350.0])
    np.testing.assert_allclose(s["I_dH_schedule"], [15.0, 35.0])
    np.testing.assert_allclose(s["T0_schedule"], [10.5, 14.5])


def test_starting_at_a_later_day_starts_the_line_from_the_record_before(tmp_path):
    """From day 2 the first hour's line starts at the last record of day 1 (hour 24), not at the held first value."""
    day1 = day_records(2021, 6, 1, [5.0] * 23 + [8.0])
    day2 = day_records(2021, 6, 2, [12.0, 14.0], [500, 600], [50, 60])
    w = read_epw(write_epw(tmp_path / "w.epw", day1 + day2)).starting_at("2021-06-02")
    assert w.start_time == pd.Timestamp("2021-06-02")
    assert w.hours == 2
    s = w.schedules(dt_s=1800)
    np.testing.assert_array_equal(s["I_DN_schedule"], [500, 500, 600, 600])
    np.testing.assert_allclose(s["T0_schedule"], [9.0, 11.0, 12.5, 13.5])
    assert w.data.index[0] == pd.Timestamp("2021-06-02 01:00")


def test_starting_at_reads_the_day_as_a_model_reads_start_time(tmp_path):
    """An aware day is converted to the site's local standard time; a day outside the records or not midnight fails."""
    records = day_records(2021, 6, 1, [5.0] * 24) + day_records(2021, 6, 2, [6.0] * 24)
    w = read_epw(write_epw(tmp_path / "w.epw", records))
    assert w.starting_at("2021-06-01T15:00Z").start_time == pd.Timestamp("2021-06-02")  # 00:00 at UTC+9
    with pytest.raises(ValueError, match="day must be local standard midnight"):
        w.starting_at("2021-06-02 01:00")
    with pytest.raises(ValueError, match="lies outside the records"):
        w.starting_at("2021-06-03")
    with pytest.raises(ValueError, match="lies outside the records"):
        w.starting_at("2021-05-31")


@pytest.mark.parametrize("dt", [7, 5400, 4000.0, 2.4, 3600 / 95, 1e-306, 0, -3600, True, "3600"])
def test_other_step_widths_are_rejected(four_hours, dt):
    with pytest.raises(ValueError, match="dt_s"):
        four_hours.schedules(dt_s=dt)


def test_the_period_must_fit_the_records_and_the_step(four_hours):
    with pytest.raises(ValueError, match="runs past the last record"):
        four_hours.schedules(dt_s=3600, simulation_period_sec=5 * 3600)
    with pytest.raises(ValueError, match="divisible by dt_s"):
        four_hours.schedules(dt_s=1800, simulation_period_sec=4000)
    with pytest.raises(ValueError, match="give simulation_period_sec"):
        four_hours.schedules(dt_s=3 * 3600)
    assert len(four_hours.schedules(dt_s=3 * 3600, simulation_period_sec=3 * 3600)["T0_schedule"]) == 1


# ------------------------------------------------------------------ calendar (TMY)


def test_a_typical_year_mixes_years_by_month(tmp_path):
    """The year fields after the first record are not read: January 1999 is followed by February 2003."""
    records = day_records(1999, 1, 31, [1.0] * 24) + day_records(2003, 2, 1, [2.0] * 24)
    w = read_epw(write_epw(tmp_path / "w.epw", records))
    assert w.start_time == pd.Timestamp("1999-01-31")
    assert w.hours == 48


def test_a_missing_hour_names_the_record(tmp_path):
    records = day_records(2021, 1, 1, [1.0] * 24)
    del records[5]  # hour 6
    path = write_epw(tmp_path / "w.epw", records)
    with pytest.raises(
        EPWCalendarError, match=r"line 14: the record is 01-01 hour 7, .* continues .* 2021-01-01 hour 6"
    ):
        read_epw(path)


def test_the_first_record_must_be_hour_one(tmp_path):
    path = write_epw(tmp_path / "w.epw", day_records(2021, 1, 1, [1.0, 2.0], first_hour=2))
    with pytest.raises(EPWCalendarError, match="the first record is hour 2; it must be hour 1"):
        read_epw(path)


def test_a_leap_first_year_without_29_february_asks_for_a_year(tmp_path):
    """A typical year whose February record comes from 2004 (a leap year) jumps from 28 February to 1 March."""
    records = day_records(2004, 2, 28, [1.0] * 24) + day_records(1999, 3, 1, [2.0] * 24)
    path = write_epw(tmp_path / "w.epw", records)
    with pytest.raises(
        EPWCalendarError, match=r"03-01 hour 1, .* 2004-02-29 hour 1; 2004 is a leap year .*non-leap year"
    ):
        read_epw(path)
    w = read_epw(path, year=2005)
    assert w.start_time == pd.Timestamp("2005-02-28")
    assert w.data.index[-1] == pd.Timestamp("2005-03-02 00:00")


def test_a_file_with_29_february_needs_a_leap_year(tmp_path):
    records = day_records(2021, 2, 28, [1.0] * 24) + day_records(2021, 2, 29, [2.0] * 24)
    path = write_epw(tmp_path / "w.epw", records)
    with pytest.raises(EPWCalendarError, match="the file has 29 February, which 2021 does not: .*a leap year"):
        read_epw(path)
    assert read_epw(path, year=2024).hours == 48


def test_the_leap_hint_names_the_year_the_mismatch_falls_in(tmp_path):
    """A calendar that starts on 31 December 2023 reaches 29 February in 2024, the leap year to name."""
    start = pd.Timestamp("2023-12-31")
    days = [start + pd.Timedelta(days=i) for i in range(60)]  # 2023-12-31 .. 2024-02-28
    records = [r for d in days for r in day_records(d.year, d.month, d.day, [1.0] * 24)]
    records += day_records(2024, 3, 1, [1.0])
    path = write_epw(tmp_path / "w.epw", records)
    with pytest.raises(EPWCalendarError, match="2024-02-29 hour 1; 2024 is a leap year and the file has no 29 Feb"):
        read_epw(path)


def test_a_missing_hour_on_29_february_is_no_leap_year_mismatch(tmp_path):
    records = day_records(2024, 2, 29, [1.0] * 3)
    del records[1]
    with pytest.raises(EPWCalendarError, match="2024-02-29 hour 2; the records must follow each other hour by hour"):
        read_epw(write_epw(tmp_path / "w.epw", records))


def test_a_first_record_on_29_february_of_a_common_year_asks_for_a_leap_year(tmp_path):
    path = write_epw(tmp_path / "w.epw", day_records(2021, 2, 29, [1.0]))
    with pytest.raises(EPWCalendarError, match="02-29, is no date of 2021 .*year=<a leap year>"):
        read_epw(path)


@pytest.mark.parametrize(
    ("days", "label"),
    [
        ([(2024, 2, 28), (2024, 2, 29), (2024, 2, 29)], "repeated 29 February"),
        ([(2024, 2, 28)], "29 February cut at hour 5"),
    ],
)
def test_other_mismatches_around_29_february_get_no_leap_hint(tmp_path, days, label):
    records = [r for y, m, d in days for r in day_records(y, m, d, [1.0] * 24)]
    if label.startswith("29 February cut"):
        records += day_records(2024, 2, 29, [1.0] * 5) + day_records(2024, 3, 1, [1.0], first_hour=6)
    with pytest.raises(EPWCalendarError, match="the records must follow each other hour by hour"):
        read_epw(write_epw(tmp_path / "w.epw", records))


def test_a_first_record_beyond_the_calendar_is_a_calendar_error(tmp_path):
    path = write_epw(tmp_path / "w.epw", [record(2021, 9999999999999, 1, 1)])
    with pytest.raises(EPWCalendarError, match="is no date"):
        read_epw(path)


def test_records_past_the_year_9999_are_a_calendar_error(tmp_path):
    records = day_records(2021, 12, 31, [1.0] * 24) + day_records(2022, 1, 1, [1.0])
    with pytest.raises(EPWCalendarError, match="line 33: the records run past the end of the year 9999"):
        read_epw(write_epw(tmp_path / "w.epw", records), year=9999)


@pytest.mark.parametrize("year", [True, np.bool_(True), np.timedelta64(2021, "D"), 2021.0, "2021", 0, 10000])
def test_year_must_be_an_integer(tmp_path, year):
    path = write_epw(tmp_path / "w.epw", day_records(2021, 1, 1, [1.0]))
    with pytest.raises(ValueError, match="year must be an integer from 1 to 9999"):
        read_epw(path, year=year)


# ------------------------------------------------------------------ missing values


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("T", "99.9", "the EPW missing code 99.9"),
        ("T", "70.0", "outside the EPW range"),
        ("T", "-70", "outside the EPW range"),
        ("T", "", "blank or not a finite number"),
        ("dni", "9999", "the EPW missing code 9999"),
        ("dni", "-1", "outside the EPW range"),
        ("dni", "nan", "blank or not a finite number"),
        ("dhi", "9999.0", "the EPW missing code 9999"),
        ("dhi", "inf", "blank or not a finite number"),
    ],
)
def test_missing_values_are_rejected_at_the_first_record(tmp_path, field, value, reason):
    """The first offending record (line 11, hour 3) is named; a later one (hour 4) is not reached."""
    values = {"T": ["1.0"] * 4, "dni": ["0"] * 4, "dhi": ["0"] * 4}
    values[field][2] = value
    values[field][3] = value
    records = day_records(2021, 1, 1, values["T"], values["dni"], values["dhi"])
    path = write_epw(tmp_path / "w.epw", records)
    with pytest.raises(EPWMissingValueError, match=rf"line 11 \(01-01 hour 3\): .*{reason}"):
        read_epw(path)


def test_a_short_record_is_a_format_error(tmp_path):
    path = write_epw(tmp_path / "w.epw", [",".join(record(2021, 1, 1, 1).split(",")[:10])])
    with pytest.raises(EPWFormatError, match="needs at least 16 fields"):
        read_epw(path)


def test_a_missing_file_raises_the_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_epw(tmp_path / "absent.epw")


# ------------------------------------------------------------- end to end (clear sky)

BASE = dict(
    heater_capacity=3000.0,
    V_tank_full=0.2,
    T_sup_w_C=15.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=15.0,
    T_mix_w_out_C=40.0,
    dV_mix_w_out_max=1e-4,
    UA_tank=2.0,
)
DRAWS = [("07:00", "08:00", 1.0), ("19:00", "21:00", 0.6)]


def clear_sky_epw(path: Path, written_utc_offset_h: float) -> Path:
    """Three June days of clear-sky DNI/DHI at Seoul (UTC+9), hourly averages of one-minute pvlib values.

    The irradiance is generated at the true site and clock; the LOCATION
    line writes ``written_utc_offset_h`` as the file's time zone, so a value
    other than 9 is a file whose clock does not match its weather.
    """
    import pvlib

    lat, lon, tz = SEOUL
    minutes = pd.date_range("2026-06-20", periods=3 * 24 * 60, freq="1min", tz="Etc/GMT-9")
    sun = pvlib.solarposition.get_solarposition(minutes + pd.Timedelta(seconds=30), lat, lon)
    sky = pvlib.clearsky.simplified_solis(sun["apparent_elevation"]).fillna(0.0).clip(lower=0.0)
    hourly = sky.groupby(np.arange(len(minutes)) // 60).mean()  # record N: the hour (N-1, N]
    records = []
    for i, (dni, dhi) in enumerate(zip(hourly["dni"], hourly["dhi"], strict=True)):
        hour_start = pd.Timestamp("2026-06-20") + pd.Timedelta(hours=i)
        T = 22.0 + 5.0 * np.sin(2 * np.pi * (hour_start.hour - 9) / 24)
        records.append(
            record(2026, hour_start.month, hour_start.day, hour_start.hour + 1, f"{T:.1f}", f"{dni:.0f}", f"{dhi:.0f}")
        )
    return write_epw(path, records, site=(lat, lon, written_utc_offset_h))


def solar_noon_h() -> float:
    """Solar noon of 21 June 2026 at Seoul [h, KST], from pvlib's SPA (independent of TMHP's sun)."""
    import pvlib

    day = pd.DatetimeIndex([pd.Timestamp("2026-06-21", tz="Etc/GMT-9")])
    transit = pvlib.solarposition.sun_rise_set_transit_spa(day, SEOUL[0], SEOUL[1])["transit"].iloc[0]
    return float((transit - day[0]).total_seconds()) / 3600.0


def run(model, weather, dt: int) -> tuple[pd.DataFrame, list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = model.analyze_dynamic(86400, dt, 45.0, DRAWS, **weather.schedules(dt_s=dt, simulation_period_sec=86400))
    return df, [w for w in caught if issubclass(w.category, BeamBelowHorizonWarning)]


def test_pv_on_a_clear_sky_file_peaks_at_solar_noon_without_a_dark_beam(tmp_path):
    """The file's site and clock place the sun under its own beam: no warning, and the PV peak at solar noon."""
    weather = read_epw(clear_sky_epw(tmp_path / "clear.epw", 9.0)).starting_at("2026-06-21")
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), site=weather.site, start_time=weather.start_time, **BASE)
    df, beam = run(model, weather, 3600)
    assert beam == []
    peak = int(np.argmax(df["E_pv_out [W]"].to_numpy()))
    assert abs((peak + 0.5) - solar_noon_h()) <= 1.0  # the step midpoint within one step (1 h) of solar noon
    assert df["E_pv_out [W]"].max() > 0


def test_a_collector_on_a_clear_sky_file_sees_no_dark_beam(tmp_path):
    weather = read_epw(clear_sky_epw(tmp_path / "clear.epw", 9.0)).starting_at("2026-06-21")
    model = EB_STC_tank(stc=SolarThermalCollector(), site=weather.site, start_time=weather.start_time, **BASE)
    df, beam = run(model, weather, 3600)
    assert beam == []
    assert df["Q_sol_stc [W]"].max() > 0


def test_a_file_whose_time_zone_is_off_by_an_hour_is_caught(tmp_path):
    """The same weather written as UTC+8: the model's sun reaches noon and sunset an hour earlier on the clock, so the evening beam meets a set sun.

    The PV peak moves an hour early as well (the step before the one at solar
    noon); the test fails if the reader ignored the file's time zone.
    """
    weather = read_epw(clear_sky_epw(tmp_path / "shifted.epw", 8.0)).starting_at("2026-06-21")
    assert weather.site.utc_offset_h == 8.0
    model = EB_PV_ESS(pv=PhotovoltaicSystem(), site=weather.site, start_time=weather.start_time, **BASE)
    df, beam = run(model, weather, 3600)
    assert len(beam) == 1
    assert "first starting at 68400 s" in str(beam[0].message)  # 19:00, the hour of sunset at Seoul
    peak = int(np.argmax(df["E_pv_out [W]"].to_numpy()))
    assert (peak + 0.5) - solar_noon_h() < -0.5


def test_sub_hourly_steps_hold_the_hours_beam_into_the_dark_part_of_sunrise(tmp_path):
    """At 10-min steps the sunrise hour's average DNI also falls on the steps before sunrise.

    The model drops the beam there and warns, though the file is consistent;
    the day's PV energy differs from the hourly run by less than 0.1 %.
    """
    weather = read_epw(clear_sky_epw(tmp_path / "clear.epw", 9.0)).starting_at("2026-06-21")
    hourly = EB_PV_ESS(pv=PhotovoltaicSystem(), site=weather.site, start_time=weather.start_time, **BASE)
    fine = EB_PV_ESS(pv=PhotovoltaicSystem(), site=weather.site, start_time=weather.start_time, **BASE)
    df_h, beam_h = run(hourly, weather, 3600)
    df_f, beam_f = run(fine, weather, 600)
    assert beam_h == []
    assert len(beam_f) == 1
    message = str(beam_f[0].message)
    assert "in 3 step(s)" in message  # README: three steps before sunrise
    assert "first starting at 18000 s" in message  # 05:00, before sunrise
    energy_h = df_h["E_pv_out [W]"].sum() * 3600
    energy_f = df_f["E_pv_out [W]"].sum() * 600
    assert abs(energy_f / energy_h - 1) < 1e-3
