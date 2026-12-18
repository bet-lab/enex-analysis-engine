"""Regression contracts for the second review of the storage-tank engine (PR #20).

Steps split at schedule breakpoints (S1–S3), UV lamps from both import paths
(S4), reserved result columns (S5), steady post-processing with subsystems
(S6), component temperatures (S7) and the test checker itself (S8).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_tank_review_fixes import _Heater
from test_tank_solar_pv import BASE, pv_model

from enex_analysis.dynamic_context import SubsystemExergy
from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import SolarThermalCollector, UVLamp

HOUR = 3600


# ------------------------------------------------- S5 reserved result names


def test_subsystem_name_that_shadows_a_core_column_is_rejected():
    """A subsystem named ``tank`` would overwrite the total ``Q_sub_tank [W]``."""
    with pytest.raises(ValueError, match="reserved"):
        ElectricBoiler(**BASE, subsystems={"tank": _Heater()})


class _Column(_Heater):
    """Custom subsystem reporting one chosen result column."""

    def __init__(self, column: str) -> None:
        self.column = column

    def assemble_results(self, ctx, ctrl, state, T):
        return {self.column: 1.0}


@pytest.mark.parametrize("column", ["T_tank_w [°C]", "E_tot [W]", "E_heater [W]", "Q_sub_tank [W]"])
def test_subsystem_result_column_that_shadows_a_core_column_is_rejected(column):
    """A subsystem column must not overwrite a column the host reports."""
    model = ElectricBoiler(**BASE, subsystems={"c": _Column(column)})
    with pytest.raises(ValueError, match="reserved|both report"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


class _Exergy(_Heater):
    """Custom subsystem with its own exergy column."""

    def __init__(self, column: str, value: float) -> None:
        self.column, self.value = column, value

    def assemble_results(self, ctx, ctrl, state, T):
        return {}

    def calc_exergy(self, df, T0_K):
        return SubsystemExergy(
            columns={self.column: df["dt [s]"] * 0 + self.value}, X_tot_add=10.0, X_in_tank_add=10.0 - self.value
        )


def test_two_subsystems_reporting_one_exergy_column_are_rejected():
    """Two subsystems writing ``Xc_custom [W]`` would keep only the last one."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy("Xc_custom [W]", 1.0), "b": _Exergy("Xc_custom [W]", 2.0)})
    with pytest.raises(ValueError, match="both report"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


@pytest.mark.parametrize("column", ["Xc_tank [W]", "X_tot [W]", "T_tank_w [°C]", "Xst_tank [W]"])
def test_subsystem_exergy_column_that_shadows_a_host_column_is_rejected(column):
    """A subsystem exergy column must not overwrite a host column."""
    model = ElectricBoiler(**BASE, subsystems={"a": _Exergy(column, 1.0)})
    with pytest.raises(ValueError, match="reserved"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])


# ------------------------------------------- S6 steady post-processing rule


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: GasBoilerTank(stc=SolarThermalCollector()), id="gas-collector"),
        pytest.param(lambda: GasBoilerTank(uv=UVLamp(lamp_watts=100.0, exposure_sec=60.0)), id="gas-uv"),
        pytest.param(lambda: EB_STC_preheat(stc=SolarThermalCollector(), **BASE), id="eb-preheat"),
        pytest.param(lambda: EB_STC_tank(stc=SolarThermalCollector(), **BASE), id="eb-loop"),
        pytest.param(lambda: pv_model(), id="eb-pv"),
    ],
)
def test_steady_postprocess_with_dynamic_devices_is_rejected(make):
    """A steady snapshot has no subsystem or PV state: post-processing it says so instead of a KeyError."""
    model = make()
    df = model.analyze_steady(55.0, 20.0, 1000.0, return_dict=False)
    with pytest.raises(ValueError, match="steady snapshot"):
        model.postprocess_exergy(df)


# ------------------------------------------------ S7 component temperatures


@pytest.mark.parametrize("T_exh", [-273.15, -300.0, np.nan, np.inf])
def test_invalid_exhaust_temperature_is_rejected(T_exh):
    with pytest.raises(ValueError, match="T_exh"):
        GasBoilerTank(T_exh=T_exh)


@pytest.mark.parametrize("T_inv", [-10.0, 0.0, np.nan, np.inf])
def test_invalid_inverter_temperature_is_rejected(T_inv):
    with pytest.raises(ValueError, match="T_inv_K"):
        pv_model(T_inv_K=T_inv)


@pytest.mark.parametrize(
    "kw",
    [
        dict(T_tank_w_upper_bound_C=np.nan),
        dict(T_tank_w_lower_bound_C=np.inf),
        dict(T_tank_w_lower_bound_C=-300.0),
        dict(T_sup_w_C=np.nan),
        dict(T_tank_w_in_C=-280.0),
        dict(T_mix_w_out_C=np.nan),
        dict(T_tank_w_lower_bound_C=70.0, T_tank_w_upper_bound_C=60.0),
    ],
)
def test_invalid_electric_boiler_temperatures_are_rejected(kw):
    with pytest.raises(ValueError, match="T_"):
        ElectricBoiler(**{**BASE, **kw})


@pytest.mark.parametrize(
    "kw",
    [dict(T_tank_w_upper_bound=np.nan), dict(T_sup_w=-274.0), dict(T_mix_w_out=np.inf)],
)
def test_invalid_gas_tank_temperatures_are_rejected(kw):
    with pytest.raises(ValueError, match="T_"):
        GasBoilerTank(**kw)


@pytest.mark.parametrize(
    "make, attr, value",
    [
        (lambda: GasBoilerTank(), "T_exh", -273.15),
        (lambda: pv_model(), "_T_inv_K", -10.0),
        (lambda: ElectricBoiler(**BASE), "T_tank_w_upper_bound", np.nan),
    ],
)
def test_temperatures_changed_after_construction_are_rechecked(make, attr, value):
    """A component temperature set after construction is checked again before a run."""
    model = make()
    setattr(model, attr, value)
    with pytest.raises(ValueError, match="T_"):
        model.analyze_dynamic(60, 60, 45.0, [], [20.0])
