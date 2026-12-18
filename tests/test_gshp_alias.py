"""The empirical ground-source heat pump is TMHP's class, re-exported by enex.

``enex_engine`` used to carry its own copy of this model. The copy matched the
pinned TMHP ``GroundSourceHeatPumpEmpirical`` attribute for attribute, so enex
now re-exports the TMHP class. The old name ``GroundSourceHeatPump`` remains as
a deprecated subclass. The two legacy single-mode ground-source classes could
not run against the pinned TMHP COP signature and were removed.
"""

import math
import warnings

import pytest

import enex_analysis.enex_engine as engine
from enex_analysis.tmhp.gshp_empirical import GroundSourceHeatPumpEmpirical as TmhpEmpirical

LOADS = (12000.0, 12000.0, 0.0, -8000.0, -8000.0, 3000.0, -16000.0, 0.0)
OUTDOOR = (30.0, 29.0, 25.0, 2.0, 1.0, 18.0, -5.0, 10.0)
KEYS = ("COP", "COP_sys", "E_cmp", "Q_r_ghx", "T_f_out", "T_b", "X_c_iu", "X_c_r", "X_c_ghx", "X_c_g", "X_eff")

# Produced by the removed enex copy at 7a74967 with TMHP pinned at 28671c0,
# using GroundSourceHeatPump(sim_hours=24) and the LOADS/OUTDOOR series above.
REMOVED_COPY = (
    (
        4.1762556434724,
        3.949148204245747,
        2873.3873173583906,
        14873.38731735839,
        300.7308568963874,
        291.2593919799169,
        496.3010966177014,
        2087.447298529579,
        739.7295886401857,
        168.17233057471537,
        0.10742920123563114,
    ),
    (
        3.8830365962167837,
        3.685947981028003,
        3090.3648993912443,
        15090.364899391245,
        303.044633465172,
        293.43591867248267,
        494.8791653407106,
        2182.916439460568,
        743.1393778468683,
        286.9322636552292,
        0.08777974698795149,
    ),
    (0.0, 0.0, 0.0, 0.0, 291.70265972277565, 291.70265972277565, 0.0, 0.0, 0.0, 0.0, 0.0),
    (
        3.618655226629223,
        3.413614269798922,
        2210.7660163723303,
        -5789.23398362767,
        285.8101288257512,
        289.40887231214003,
        271.48971211332093,
        1487.7400535199913,
        223.49677136048686,
        -23.63058806299989,
        0.2735726717204457,
    ),
    (
        3.529859000316268,
        3.334485711933,
        2266.379478410672,
        -5733.620521589328,
        284.46889119047967,
        288.03245620032106,
        270.62219033839654,
        1509.7586689640625,
        222.43826449070042,
        2.1873360645391244,
        0.2783787510779406,
    ),
    (
        6.384300454179107,
        5.199075724598867,
        469.90269670598383,
        3469.902696705984,
        291.3262923223604,
        289.0681387442541,
        110.62176661715736,
        369.3317436414693,
        163.15662869111355,
        11.456781692300773,
        -0.06996942382211524,
    ),
    (
        3.564538371634082,
        3.4070451853029495,
        4488.659773541774,
        -11511.340226458226,
        279.42229921294944,
        286.6405796403521,
        572.7435494152662,
        2711.2044263844004,
        491.6295787027836,
        55.92015436354086,
        0.3527772440711197,
    ),
    (0.0, 0.0, 0.0, 0.0, 287.2511780729622, 287.2511780729622, 0.0, 0.0, 0.0, 0.0, 0.0),
)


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


def test_alias_reproduces_the_removed_enex_copy():
    """Outputs equal those of the deleted enex copy under the pinned TMHP.

    The deletion was checked bit for bit in one process. This stored snapshot
    allows only last-ulp platform differences. A TMHP pin bump that changes the
    empirical model is expected to fail here and must be reviewed as a result
    change.
    """
    model = engine.GroundSourceHeatPumpEmpirical(sim_hours=24)
    for row, expected in zip(_run_series(model), REMOVED_COPY, strict=True):
        assert tuple(row[k] for k in KEYS) == pytest.approx(expected, rel=1e-12, abs=1e-9)
