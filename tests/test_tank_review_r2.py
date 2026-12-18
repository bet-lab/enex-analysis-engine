"""Regression contracts for the second review of the storage-tank engine (PR #20).

Steps split at schedule breakpoints (S1–S3), UV lamps from both import paths
(S4), reserved result columns (S5), steady post-processing with subsystems
(S6), component temperatures (S7) and the test checker itself (S8).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_tank_solar_pv import BASE, pv_model

from enex_analysis.eb_stc_preheat import EB_STC_preheat
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.electric_boiler import ElectricBoiler
from enex_analysis.gas_boiler_tank import GasBoilerTank
from enex_analysis.tmhp.subsystems import SolarThermalCollector, UVLamp

HOUR = 3600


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
