"""Regression contracts for the fourth review of the storage-tank engine (PR #20).

U1–U3, U7 no public path takes a result frame back: exergy is computed once,
inside the run, and a failed run leaves the last results; U4 live device
configuration (PV, UV lamp, collector); U5 collector ratings; U6 the
mixing-valve root just below the target; U8 devices that fail to supply a
column; U10 witnesses for mutations that survived the fourth review.
"""

from __future__ import annotations

import inspect
import re

import numpy as np
import pandas as pd
import pytest
from test_tank_review_fixes import one_step, preheat
from test_tank_review_r2 import SPLIT_RUN, _Column, _Exergy, _Rule
from test_tank_solar_pv import BASE, assert_closed, pv_model

from enex_analysis import dynamic_context as dc
from enex_analysis import eb_pv_ess, eb_stc_preheat, eb_stc_tank, electric_boiler, gas_boiler_tank
from enex_analysis import solar_assisted_gas_boiler as sagb
from enex_analysis.dynamic_context import SolarCollectorMainsPreheat, SolarCollectorTankLoop
from enex_analysis.eb_pv_ess import EB_PV_ESS, SYSTEM_DESTRUCTION_COLUMNS
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler import GasBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.solar_assisted_gas_boiler import SolarAssistedGasBoiler
from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem, SolarThermalCollector, UVLamp

HOUR = 3600
SUNNY = dict(I_DN_schedule=[800.0])


def _collector(**kw):
    return SolarThermalCollector(**{"preheat_start_hour": 0.0, "preheat_end_hour": 24.0, "dV_stc_w": 1e-4, **kw})


# ------------------------------------- U1–U3, U7 no result frame goes back in

MODULES = [dc, electric_boiler, eb_pv_ess, eb_stc_tank, eb_stc_preheat, gas_boiler_tank, sagb]
MODELS = [ElectricBoiler, EB_PV_ESS, EB_STC_tank, EB_STC_preheat, GasBoilerTank, SolarAssistedGasBoiler]
DEVICE_CONTRACT = {"calc_exergy"}
"""The host hands its own piece rows to a device's ``calc_exergy``; nothing public takes a frame from the user."""


def _public_callables():
    for mod in MODULES:
        for name, obj in vars(mod).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != mod.__name__:
                continue
            if inspect.isfunction(obj):
                yield f"{mod.__name__}.{name}", obj
            elif inspect.isclass(obj):
                for meth_name, meth in inspect.getmembers(obj, inspect.isfunction):
                    if not meth_name.startswith("_") and meth_name not in DEVICE_CONTRACT:
                        yield f"{obj.__qualname__}.{meth_name}", meth


def test_no_public_function_takes_a_result_frame():
    """postprocess_exergy, steps_from_pieces and aggregate_pieces took edited frames back (U1–U3, U7)."""
    takes_frame = [
        label
        for label, func in _public_callables()
        if any("DataFrame" in str(p.annotation) for p in inspect.signature(func).parameters.values())
    ]
    assert takes_frame == []


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_models_offer_no_reprocessing_method(model):
    for name in ("postprocess_exergy", "steps_from_pieces"):
        assert not hasattr(model, name)
    for name in ("aggregate_pieces", "is_dynamic_frame", "DYNAMIC_FRAME_COLUMNS", "tank_core_exergy"):
        assert not hasattr(dc, name)


def test_pv_destruction_total_includes_the_collector():
    """A fresh model's reprocessed total dropped Xc_stc: 5,497.044 instead of 6,793.374 W (U1)."""
    runs = []
    for _ in range(2):
        model = pv_model(subsystems={"sun": _collector()})
        df = model.analyze_dynamic(*SPLIT_RUN, **SUNNY)
        assert df["n_pieces [-]"].iloc[0] == 3
        for frame in (df, model.pieces):
            terms = frame[list(SYSTEM_DESTRUCTION_COLUMNS)]
            np.testing.assert_allclose(frame["Xc_sys_tot [W]"], terms.sum(axis=1), rtol=1e-13)
        runs.append(df)
    assert runs[0]["Xc_stc [W]"].iloc[0] == pytest.approx(1296.3298, abs=1e-4)
    assert runs[0]["Xc_sys_tot [W]"].iloc[0] == pytest.approx(6793.3738, abs=1e-4)
    pd.testing.assert_frame_equal(runs[0], runs[1], check_exact=True)


def test_split_row_exergy_is_integrated_over_its_pieces():
    """Without n_pieces the step was recomputed from averages: Xc_mix 4.748 became 49.427 W (U2)."""
    model = ElectricBoiler(**BASE)
    df = model.analyze_dynamic(*SPLIT_RUN)
    p = model.pieces
    assert p["dt [s]"].tolist() == [600.0, 600.0, 2400.0]
    for col in ["Xc_mix [W]", "X_tank_w_out [W]", "Xst_tank [W]", "Xc_tank [W]"]:
        assert df[col].iloc[0] == pytest.approx((p[col] * p["dt [s]"]).sum() / HOUR, rel=1e-12)
    assert df["Xc_mix [W]"].iloc[0] == pytest.approx(4.748041, abs=1e-6)
    assert df["X_tank_w_out [W]"].iloc[0] == pytest.approx(50.091369, abs=1e-6)


class _FailLate:
    """Device that fails from ``t_fail`` on once armed (a solver or device failure mid-run)."""

    armed = False
    t_fail = HOUR

    def step(self, ctx, ctrl, dt, T_in):
        if self.armed and ctx.current_time_s >= self.t_fail:
            raise RuntimeError("device failed")
        return {}

    def assemble_results(self, ctx, ctrl, state, T):
        return {}


@pytest.mark.parametrize(
    "make",
    [
        lambda d: ElectricBoiler(**BASE, subsystems={"f": d}),
        lambda d: pv_model(subsystems={"f": d}, ess=EnergyStorageSystem(SOC_init=0.55)),
    ],
)
@pytest.mark.parametrize("t_fail", [0, HOUR], ids=["first-piece", "mid-run"])
def test_failed_run_leaves_the_last_results(make, t_fail):
    """A failed 3,600 s run made the last 600 s pieces rebuild as 3,600 s: −13,765 J instead of −2,294 J (U3).

    The failing run resets the battery to ``SOC_init`` before its first piece;
    the model puts back the state of charge the last successful run left.
    """
    device = _FailLate()
    device.t_fail = t_fail
    model = make(device)
    df = model.analyze_dynamic(*SPLIT_RUN, **SUNNY)
    kept = {"df": df.copy(), "pieces": model.pieces.copy(), "dt": model.dt, "time": model.time.copy()}
    kept["frac"] = model.w_use_frac.copy()
    pieces = model.pieces
    soc = model.ess.SOC_ess if hasattr(model, "ess") else None
    assert soc is None or soc != model.ess.SOC_init  # the run moved the battery
    device.armed = True
    with pytest.raises(RuntimeError, match="device failed"):
        model.analyze_dynamic(2 * HOUR, 1200, 30.0, SPLIT_RUN[3], [20.0] * 6, I_DN_schedule=[800.0] * 6)
    assert model.pieces is pieces
    pd.testing.assert_frame_equal(model.pieces, kept["pieces"], check_exact=True)
    pd.testing.assert_frame_equal(df, kept["df"], check_exact=True)
    assert model.dt == kept["dt"] == HOUR
    np.testing.assert_array_equal(model.time, kept["time"])
    np.testing.assert_array_equal(model.w_use_frac, kept["frac"])
    if soc is not None:
        assert model.ess.SOC_ess == soc


@pytest.mark.parametrize(
    "make",
    [
        lambda: pv_model(ess=EnergyStorageSystem(SOC_init=0.55)),
        lambda: GasBoilerTank(stc=_collector(), dV_mix_w_out_max=1e-4),
    ],
    ids=["pv", "gas"],
)
def test_failed_csv_write_leaves_the_last_results(make, tmp_path):
    """Saving the CSV is part of the run: a write that fails publishes nothing."""
    model = make()
    first = model.analyze_dynamic(*SPLIT_RUN, **SUNNY)
    pieces, dt, soc = model.pieces, model.dt, getattr(getattr(model, "ess", None), "SOC_ess", None)
    with pytest.raises(OSError):
        model.analyze_dynamic(
            2 * HOUR,
            1200,
            30.0,
            SPLIT_RUN[3],
            [20.0] * 6,
            I_DN_schedule=[800.0] * 6,
            result_save_csv_path=str(tmp_path / "missing" / "out.csv"),
        )
    assert model.pieces is pieces and model.dt == dt == HOUR
    if soc is not None:
        assert model.ess.SOC_ess == soc
    saved = tmp_path / "out.csv"
    again = model.analyze_dynamic(*SPLIT_RUN, **SUNNY, result_save_csv_path=str(saved))
    pd.testing.assert_frame_equal(again, first, check_exact=True)
    assert saved.exists()


def _break_csv_writes(monkeypatch):
    """Make ``DataFrame.to_csv`` write part of the rows and then fail, as a full disk does."""
    write = pd.DataFrame.to_csv

    def partial(self, path, *args, **kwargs):
        write(self.iloc[:1], path, *args, **kwargs)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pd.DataFrame, "to_csv", partial)


def test_failed_csv_write_keeps_the_existing_file(tmp_path, monkeypatch):
    """to_csv truncated the target before it wrote: a failure part-way left a cut CSV behind."""
    model = pv_model(ess=EnergyStorageSystem(SOC_init=0.55))
    saved = tmp_path / "out.csv"
    model.analyze_dynamic(*SPLIT_RUN, **SUNNY, result_save_csv_path=str(saved))
    before, pieces, soc = saved.read_bytes(), model.pieces, model.ess.SOC_ess
    _break_csv_writes(monkeypatch)
    with pytest.raises(OSError, match="No space left"):
        model.analyze_dynamic(
            2 * HOUR,
            1200,
            30.0,
            SPLIT_RUN[3],
            [20.0] * 6,
            I_DN_schedule=[800.0] * 6,
            result_save_csv_path=str(saved),
        )
    assert saved.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]  # no partial file left
    assert model.pieces is pieces and model.ess.SOC_ess == soc


def test_csv_write_matches_to_csv_and_keeps_the_file_mode(tmp_path):
    frame = pd.DataFrame({"a [W]": [1.5, np.nan], "b": ["x", "y,z"]})
    direct, replaced = tmp_path / "direct.csv", tmp_path / "replaced.csv"
    frame.to_csv(direct, index=False)
    replaced.write_text("old\n")
    replaced.chmod(0o640)
    dc._write_csv_replacing(frame, str(replaced))
    assert replaced.read_bytes() == direct.read_bytes()
    assert replaced.stat().st_mode & 0o777 == 0o640
    assert sorted(p.name for p in tmp_path.iterdir()) == ["direct.csv", "replaced.csv"]


def test_csv_write_infers_compression_and_follows_links(tmp_path):
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    packed = tmp_path / "out.csv.gz"
    dc._write_csv_replacing(frame, packed)
    pd.testing.assert_frame_equal(pd.read_csv(packed), frame)
    real, link = tmp_path / "real.csv", tmp_path / "link.csv"
    real.write_text("old\n")
    link.symlink_to(real)
    dc._write_csv_replacing(frame, str(link))
    assert link.is_symlink()
    pd.testing.assert_frame_equal(pd.read_csv(real), frame)


def test_pieces_are_a_copy_of_the_run_state():
    """model.pieces is a diagnostic: editing it changes nothing the next run reports."""
    model = ElectricBoiler(**BASE)
    first = model.analyze_dynamic(*SPLIT_RUN)
    model.pieces["E_heater [W]"] = 0.0
    pd.testing.assert_frame_equal(model.analyze_dynamic(*SPLIT_RUN), first, check_exact=True)
    assert (model.pieces["E_heater [W]"] > 0).any()


# ------------------------------------------------ steady snapshot exergy

STEADY = {
    "electric": lambda: ElectricBoiler(**BASE),
    "gas": lambda: GasBoilerTank(),
    "solar-gas without collector": lambda: SolarAssistedGasBoiler(),
}


@pytest.mark.parametrize("name", list(STEADY))
def test_steady_snapshot_carries_its_exergy(name):
    model = STEADY[name]()
    row = model.analyze_steady(55.0, 20.0, 1000.0)
    frame = model.analyze_steady(55.0, 20.0, 1000.0, return_dict=False)
    assert list(row) == list(frame.columns)
    assert row["Xst_tank [W]"] == 0.0
    assert row["X_tot [W]"] > 0
    assert "X_eff_sys [-]" in row
    pd.testing.assert_frame_equal(frame, pd.DataFrame([row]), check_exact=True)


SNAPSHOT_ONLY = {
    "gas-collector": lambda: GasBoilerTank(stc=SolarThermalCollector()),
    "gas-uv": lambda: GasBoilerTank(uv=UVLamp(lamp_watts=100.0, exposure_sec=60.0)),
    "eb-preheat": lambda: EB_STC_preheat(stc=SolarThermalCollector(), **BASE),
    "eb-loop": lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE),
    "eb-pv": lambda: pv_model(),
}


@pytest.mark.parametrize("name", list(SNAPSHOT_ONLY))
def test_steady_snapshot_of_dynamic_devices_has_no_exergy(name):
    """Subsystem and PV states exist only in dynamic runs: no exergy value is invented."""
    model = SNAPSHOT_ONLY[name]()
    row = model.analyze_steady(55.0, 20.0, 1000.0)
    assert "T_tank_w [°C]" in row
    assert not [c for c in row if c.startswith(("X", "Xc_", "Q_tank_w_out"))]


# ------------------------------------------------ U4 live device configuration


def _run(model):
    return model.analyze_dynamic(*SPLIT_RUN, **SUNNY)


def test_reassigned_pv_is_used_by_the_next_run():
    """A 10 m² PV assigned after construction reported 559.5 W instead of 1,119 W."""
    model = pv_model()
    _run(model)
    model.pv = PhotovoltaicSystem(A_pv=10.0)
    got = _run(model)
    fresh = EB_PV_ESS(**{**BASE, "pv": PhotovoltaicSystem(A_pv=10.0)})
    pd.testing.assert_frame_equal(got, _run(fresh), check_exact=True)
    assert got["E_pv_out [W]"].iloc[0] == pytest.approx(1119.0, rel=1e-3)


@pytest.mark.parametrize(
    "attr, value",
    [("eta_inv", 0.8), ("T_inv_K", 330.0), ("ess", EnergyStorageSystem(SOC_init=0.7))],
)
def test_pv_routing_settings_are_read_at_every_run(attr, value):
    model = pv_model()
    _run(model)
    setattr(model, attr, value)
    pd.testing.assert_frame_equal(_run(model), _run(pv_model(**{attr: value})), check_exact=True)


@pytest.mark.parametrize(
    "attr, value, error, match",
    [
        ("pv", "panel", TypeError, "pv"),
        ("eta_inv", 0.0, ValueError, "eta_inv"),
        ("ess", EnergyStorageSystem(SOC_init=0.0), ValueError, "SOC"),
        ("ess", "battery", TypeError, "ess"),
    ],
)
def test_invalid_pv_settings_are_rejected_at_the_next_run(attr, value, error, match):
    model = pv_model()
    setattr(model, attr, value)
    with pytest.raises(error, match=match):
        _run(model)


def _lamp():
    return UVLamp(lamp_watts=100.0, exposure_sec=60.0, period_sec=3600.0, num_switching=1)


@pytest.mark.parametrize("attr, value", [("lamp_watts", 200.0), ("exposure_sec", 120.0), ("num_switching", 0)])
def test_lamp_changed_after_construction_is_used_by_the_next_run(attr, value):
    """The lamp schedule compiled at construction kept spending 6,000 J (12,000, 12,000 and 0 J fresh)."""
    lamp = _lamp()
    model = ElectricBoiler(**BASE, subsystems={"uv": lamp})
    _run(model)
    setattr(lamp, attr, value)
    got = _run(model)
    pd.testing.assert_frame_equal(got, _run(ElectricBoiler(**BASE, subsystems={"uv": lamp})), check_exact=True)
    assert got["E_uv [W]"].iloc[0] * HOUR == pytest.approx({"num_switching": 0.0}.get(attr, 12000.0), abs=1e-9)


def test_lamp_with_invalid_ratings_after_construction_is_rejected():
    lamp = _lamp()
    model = ElectricBoiler(**BASE, subsystems={"uv": lamp})
    lamp.exposure_sec = 4000.0
    with pytest.raises(ValueError, match="UV lamp"):
        _run(model)


def test_prebuilt_lamp_adapter_follows_the_lamp():
    """An adapter built by the caller recompiles the lamp's switching at every run, like a raw lamp."""
    lamp = _lamp()
    model = ElectricBoiler(**BASE, subsystems={"uv": dc.UVLampAdapter(lamp)})
    _run(model)
    lamp.exposure_sec = 120.0
    fresh = _lamp()
    fresh.exposure_sec = 120.0
    pd.testing.assert_frame_equal(_run(model), _run(ElectricBoiler(**BASE, subsystems={"uv": fresh})), check_exact=True)


@pytest.mark.parametrize("attr, value", [("E_stc_pump", -100.0), ("dV_stc_w", 0.0)])
def test_prebuilt_collector_adapter_is_rechecked_at_every_run(attr, value):
    collector = _collector()
    model = ElectricBoiler(**BASE, subsystems={"stc": SolarCollectorTankLoop(collector)})
    _run(model)
    setattr(collector, attr, value)
    with pytest.raises(ValueError, match=attr):
        _run(model)


def test_subsystem_added_after_construction_is_used():
    model = ElectricBoiler(**BASE)
    model.subsystems["uv"] = _lamp()
    assert _run(model)["E_uv [W]"].iloc[0] * HOUR == pytest.approx(6000.0, abs=1e-9)


COLLECTOR_HOSTS = {
    "loop": lambda c: EB_STC_tank(stc=c, **BASE),
    "preheat": lambda c: EB_STC_preheat(stc=c, **BASE),
    "gas-loop": lambda c: GasBoilerTank(stc=c, dV_mix_w_out_max=1e-4),
    "gas-preheat": lambda c: GasBoilerTank(stc=c, stc_mode="mains_preheat", dV_mix_w_out_max=1e-4),
    "solar-gas": lambda c: SolarAssistedGasBoiler(stc=c, preheat_schedule=[(0.0, 24.0)], dV_mix_w_out_max=1e-4),
    "electric-subsystem": lambda c: ElectricBoiler(**BASE, subsystems={"sun": c}),
}


@pytest.mark.parametrize("host", ["loop", "preheat", "gas-loop", "solar-gas"])
def test_reassigned_collector_is_used_by_the_next_run(host):
    model = COLLECTOR_HOSTS[host](_collector())
    _run(model)
    model.stc = _collector(dV_stc_w=3e-4)
    pd.testing.assert_frame_equal(_run(model), _run(COLLECTOR_HOSTS[host](_collector(dV_stc_w=3e-4))), check_exact=True)


def test_collector_placement_and_window_are_read_at_every_run():
    model = GasBoilerTank(stc=_collector(), dV_mix_w_out_max=1e-4)
    model.stc_mode = "mains_preheat"
    model.stc_schedule = [(0.1, 0.5)]
    fresh = GasBoilerTank(stc=_collector(), stc_mode="mains_preheat", stc_schedule=[(0.1, 0.5)], dV_mix_w_out_max=1e-4)
    pd.testing.assert_frame_equal(_run(model), _run(fresh), check_exact=True)
    solar = SolarAssistedGasBoiler(stc=_collector(), dV_mix_w_out_max=1e-4)
    solar.preheat_schedule = [(0.1, 0.5)]
    other = SolarAssistedGasBoiler(stc=_collector(), preheat_schedule=[(0.1, 0.5)], dV_mix_w_out_max=1e-4)
    pd.testing.assert_frame_equal(_run(solar), _run(other), check_exact=True)
    model.stc_mode = "roof"
    with pytest.raises(ValueError, match="stc_mode"):
        _run(model)


# ----------------------------------------------------- U5 collector ratings

BAD_RATINGS = [
    ("E_stc_pump", -100.0),
    ("E_stc_pump", np.nan),
    ("E_stc_pump", np.inf),
    ("dV_stc_w", 0.0),
    ("dV_stc_w", -1e-4),
    ("dV_stc_w", np.nan),
    ("dV_stc_w", np.inf),
]


@pytest.mark.parametrize("host", list(COLLECTOR_HOSTS))
@pytest.mark.parametrize("attr, value", BAD_RATINGS)
def test_invalid_collector_rating_is_rejected_at_construction(host, attr, value):
    collector = _collector()
    setattr(collector, attr, value)
    with pytest.raises(ValueError, match=attr):
        COLLECTOR_HOSTS[host](collector)


@pytest.mark.parametrize("host", list(COLLECTOR_HOSTS))
@pytest.mark.parametrize("attr, value", BAD_RATINGS)
def test_collector_rating_changed_after_construction_is_rejected_at_every_run(host, attr, value):
    """−100 W pump power credited 2,900 W; a zero flow raised ZeroDivisionError; NaN disabled the collector."""
    collector = _collector()
    model = COLLECTOR_HOSTS[host](collector)
    setattr(collector, attr, value)
    for _ in range(2):
        with pytest.raises(ValueError, match=attr):
            _run(model)


# ------------------------------------------------ U6 valve root below target


@pytest.mark.parametrize("mains", [39.99, 39.999, 39.999999, 39.9999999, 39.99999999])
@pytest.mark.parametrize("T_init", [10.0, 12.0, 15.0, 25.0, 35.0, 38.5])
def test_hot_makeup_with_mains_just_below_the_target_converges(mains, T_init):
    """60 °C makeup and 39.99 °C mains stopped at −0.3654 J against a 0.2412 J tolerance."""
    model = ElectricBoiler(**{**BASE, "T_sup_w_C": mains, "T_tank_w_in_C": 60.0, "heater_capacity": 0.0})
    df = model.analyze_dynamic(HOUR, HOUR, T_init, [("00:00", "01:00", 1.0)], [20.0])
    assert df["solver_converged [-]"].all()
    tol = 1e-9 * model.C_tank * (T_init + 273.15) + 1e-6
    assert abs(df["r_energy_tank [J]"].iloc[0]) <= tol
    assert_closed(df, model)


@pytest.mark.parametrize("mains", [39.999999, 39.9999999, 39.99999999])
@pytest.mark.parametrize("T_init", [39.4, 39.5])
def test_preheated_makeup_with_mains_just_below_the_target_converges(mains, T_init):
    """The collector sweep stopped at 3.8, 76 and −3.1 J (tolerance 0.26 J) a microkelvin below target."""
    model = preheat(dV_stc_w=1e-4, preheat_end_hour=24)
    r = one_step(model, T_init=T_init, T_sup=mains, dt=120)
    assert r["solver_converged [-]"]
    assert abs(r["r_energy_tank [J]"]) <= 1e-9 * model.C_tank * (T_init + 273.15) + 1e-6
    assert_closed(r.to_frame().T.infer_objects(), model)


# --------------------------------------- U8 devices that fail to supply a column


class _NoCollectorTemperature(SolarCollectorTankLoop):
    def assemble_results(self, ctx, ctrl, step_state, T_solved_K):
        cols = super().assemble_results(ctx, ctrl, step_state, T_solved_K)
        cols.pop("T_stc [°C]")
        return cols


class _NoCollectorEntropy(SolarCollectorTankLoop):
    """Drops a declared column that neither its exergy nor an aggregation weight reads."""

    def assemble_results(self, ctx, ctrl, step_state, T_solved_K):
        cols = super().assemble_results(ctx, ctrl, step_state, T_solved_K)
        cols.pop("S_sol_stc [W/K]")
        return cols


class _NoCollectorDestruction(SolarCollectorMainsPreheat):
    def calc_exergy(self, df, T0_K):
        ex = super().calc_exergy(df, T0_K)
        return dc.SubsystemExergy(
            columns={k: v for k, v in ex.columns.items() if k != "Xc_stc [W]"}, X_tot_add=ex.X_tot_add
        )


class _ReadsMissing(_Exergy):
    def calc_exergy(self, df, T0_K):
        return dc.SubsystemExergy(columns={"Xc_aux [W]": df["T_aux [°C]"] * 0.0})


class _Sometimes(_Column):
    def assemble_results(self, ctx, ctrl, state, T):
        return {self.column: 1.0} if ctx.current_time_s < 600 else {}


@pytest.mark.parametrize(
    "make, device, column",
    [
        (
            lambda: ElectricBoiler(**BASE, subsystems={"stc": _NoCollectorTemperature(_collector())}),
            "stc",
            "T_stc [°C]",
        ),
        (
            lambda: ElectricBoiler(**BASE, subsystems={"stc": _NoCollectorEntropy(_collector())}),
            "stc",
            "S_sol_stc [W/K]",
        ),
        (lambda: pv_model(subsystems={"sun": _NoCollectorDestruction(_collector())}), "sun", "Xc_stc [W]"),
        (lambda: ElectricBoiler(**BASE, subsystems={"aux": _ReadsMissing("Xc_aux [W]", 0.0)}), "aux", "T_aux [°C]"),
        (lambda: ElectricBoiler(**BASE, subsystems={"aux": _Sometimes("x_aux [-]")}), "aux", "x_aux [-]"),
        (
            lambda: ElectricBoiler(
                **BASE, subsystems={"aux": _Rule("T_aux [°C]", {"T_aux [°C]": ("flow", "dV_aux [m3/s]")})}
            ),
            "aux",
            "dV_aux [m3/s]",
        ),
    ],
    ids=["builtin-result", "builtin-declared", "builtin-exergy", "custom-input", "custom-some-pieces", "custom-weight"],
)
def test_device_missing_a_column_is_named(make, device, column):
    """Missing device columns leaked KeyError or passed unnoticed (U8)."""
    with pytest.raises(
        ValueError, match=rf"{device!r}.*{re.escape(repr(column))}|{re.escape(repr(column))}.*{device!r}"
    ):
        make().analyze_dynamic(*SPLIT_RUN, **SUNNY)


# ------------------------------------------------- U10 mutation witnesses


def test_mains_a_hair_below_the_target_still_mixes_with_the_tank():
    """Bypassing 1 mK early gave hot fraction 0 instead of 1 for a tank at the target."""
    target = 313.15
    assert dc.valve_hot_fraction(target, target - 5e-4, target) == 1.0
    assert dc.valve_hot_fraction(target + 10.0, target - 5e-4, target) == pytest.approx(5e-4 / 10.0005, rel=1e-12)
    assert dc.valve_hot_fraction(target + 10.0, target, target) == 0.0


def test_gas_makeup_temperature_set_in_kelvin_is_used():
    """An offset on the explicit makeup temperature gave 30 °C instead of 25 °C."""
    model = GasBoilerTank(dV_mix_w_out_max=1e-4)
    model.T_tank_w_in_K = 298.15
    df = model.analyze_dynamic(*SPLIT_RUN)
    assert df["T_tank_w_in [°C]"].iloc[0] == pytest.approx(25.0, abs=1e-12)
    assert df["T_sup_w [°C]"].iloc[0] == 10.0


def test_direct_boiler_exhaust_uses_the_current_temperature():
    """A stale exhaust temperature gave 84.785 W instead of 102.407 W."""
    model = GasBoiler(T_exh=120.0)
    model.T_exh = 150.0
    r = model.analyze_steady(20.0, 3000.0)
    assert r["T_exh [°C]"] == 150.0
    assert r["X_exh [W]"] == pytest.approx(r["Q_exh [W]"] * (1.0 - 293.15 / 423.15), rel=1e-12)
    assert r["X_exh [W]"] == pytest.approx(102.40655, abs=1e-5)
