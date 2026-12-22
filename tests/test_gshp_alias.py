"""The empirical ground-source heat pump is TMHP's class, re-exported by enex.

``enex_engine`` used to carry its own copy of this model; enex now re-exports
the TMHP class, so its results follow the pinned TMHP. The old name
``GroundSourceHeatPump`` remains as a deprecated subclass. The two legacy
single-mode ground-source classes could not run against the pinned TMHP COP
signature and were removed.
"""

import dataclasses
import math
import warnings

import pytest

import enex_analysis.enex_engine as engine
from enex_analysis.tmhp.gshp_empirical import GroundSourceHeatPumpEmpirical as TmhpEmpirical

LOADS = (12000.0, 12000.0, 0.0, -8000.0, -8000.0, 3000.0, -16000.0, 0.0)
OUTDOOR = (30.0, 29.0, 25.0, 2.0, 1.0, 18.0, -5.0, 10.0)


def _scalars(model: object) -> dict[str, float]:
    return {k: v for k, v in vars(model).items() if isinstance(v, float)}


def _run_series(model: object) -> list[dict[str, float]]:
    rows = []
    for load, outdoor in zip(LOADS, OUTDOOR, strict=True):
        model.Q_r_iu = load  # type: ignore[attr-defined]
        model.T0 = outdoor  # type: ignore[attr-defined]
        model.system_update()  # type: ignore[attr-defined]
        rows.append(_scalars(model))
    return rows


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def test_public_name_is_the_tmhp_class():
    """The enex public name is the TMHP class object itself, not a copy, under either TMHP import name."""
    import tmhp.gshp_empirical

    assert engine.GroundSourceHeatPumpEmpirical is TmhpEmpirical
    assert engine.GroundSourceHeatPumpEmpirical is tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical


def test_legacy_single_mode_ground_classes_are_removed():
    """The two classes that raised TypeError against the pinned COP API are gone."""
    assert not hasattr(engine, "GroundSourceHeatPump_cooling")
    assert not hasattr(engine, "GroundSourceHeatPump_heating")


def test_old_name_warns_on_construction_and_subclasses_the_alias():
    """The old name still constructs, but warns users to move to the new name."""
    with pytest.warns(DeprecationWarning, match="GroundSourceHeatPumpEmpirical"):
        model = engine.GroundSourceHeatPump(sim_hours=24)
    assert isinstance(model, TmhpEmpirical)


def test_new_name_constructs_without_deprecation_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        engine.GroundSourceHeatPumpEmpirical(sim_hours=24)


def test_old_and_new_names_are_bit_identical_over_a_mixed_series():
    """Every float attribute matches exactly at every step of a mixed load series."""
    with pytest.warns(DeprecationWarning):
        old = engine.GroundSourceHeatPump(sim_hours=24)
    new = engine.GroundSourceHeatPumpEmpirical(sim_hours=24)
    for row_old, row_new in zip(_run_series(old), _run_series(new), strict=True):
        assert row_old.keys() == row_new.keys()
        mismatched = [k for k in row_new if not _same(row_old[k], row_new[k])]
        assert mismatched == []


def test_the_load_and_outdoor_temperature_follow_sim_hours():
    """``Q_r_iu`` and ``T0`` come after ``sim_hours`` by position, and can be given by keyword.

    One heating step at −8 kW and 2 °C serves the request in full (the rated
    heating capacity is 16.45 kW), with a heating COP above 1 that is the
    served heat over the compressor power.
    """
    model = engine.GroundSourceHeatPumpEmpirical(sim_hours=24, Q_r_iu=-8000.0, T0=2.0)
    assert (model.Q_r_iu, model.T0, model.gfunc_boundary_condition) == (-8000.0, 2.0, "UBWT")
    names = [f.name for f in dataclasses.fields(model) if not f.kw_only]
    before = [getattr(model, name) for name in names[: names.index("sim_hours")]]
    by_position = engine.GroundSourceHeatPumpEmpirical(*before, 24, -8000.0, 2.0)
    assert dataclasses.astuple(by_position) == dataclasses.astuple(model)
    model.system_update()
    assert model.Q_iu == -8000.0
    cop = model.COP
    assert cop > 1.0
    assert cop == pytest.approx(8000.0 / model.E_cmp, rel=1e-12)
