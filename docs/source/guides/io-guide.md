# Input/Output Documentation

This document provides detailed specifications for all components, functions, and utilities in the ENEX Analysis Engine.

## Table of Contents

1. [Unit Conversion Utilities](#unit-conversion-utilities)
2. [Component Models](#component-models)
3. [Balance Dictionary Structure](#balance-dictionary-structure)
4. [Utility Functions](#utility-functions)
5. [HTTP Service Data Files](#http-service-data-files)

---

## Unit Conversion Utilities

The `calc_util` module provides comprehensive unit conversion constants and functions.

### Temperature Conversions

```python
from enex_analysis.tmhp.calc_util import C2K, K2C

# Celsius to Kelvin
T_K = C2K(25)  # Returns 298.15

# Kelvin to Celsius  
T_C = K2C(298.15)  # Returns 25.0
```

### Time Conversions

Available constants: `d2h`, `d2m`, `d2s`, `h2d`, `m2d`, `s2d`, `h2m`, `h2s`, `m2h`, `s2h`, `m2s`, `s2m`, `y2d`, `d2y`

```python
from enex_analysis.tmhp.calc_util import h2s, s2h

hours = 2
seconds = hours * h2s  # 7200
```

### Length Conversions

Available constants: `m2cm`, `cm2m`, `m2mm`, `mm2m`, `m2km`, `km2m`, `cm2mm`, `mm2cm`, `in2cm`, `cm2in`, `ft2m`, `m2ft`

### Area Conversions

Available constants: `m22cm2`, `cm22m2`, `m22mm2`, `mm22m2`

### Volume Conversions

Available constants: `m32cm3`, `cm32m3`, `m32L`, `L2m3`

### Mass Conversions

Available constants: `kg2g`, `g2kg`, `kg2mg`, `mg2kg`, `kg2t`, `t2kg`

### Energy Conversions

Available constants: `J2kJ`, `kJ2J`, `J2MJ`, `MJ2J`, `J2GJ`, `GJ2J`, `kWh2J`, `J2kWh`

### Power Conversions

Available constants: `W2kW`, `kW2W`, `W2MW`, `MW2W`

### Pressure Conversions

Available constants: `Pa2kPa`, `kPa2Pa`, `Pa2MPa`, `MPa2Pa`, `Pa2bar`, `bar2Pa`, `atm2Pa`, `Pa2atm`

### Angle Conversions

Available constants: `d2r`, `r2d`

---

## Component Models

### Storage-tank models

`ElectricBoiler`, `EB_STC_tank`, `EB_STC_preheat`, `EB_PV_ESS`, `GasBoilerTank` and `SolarAssistedGasBoiler` share one engine, `enex_analysis.dynamic_context.StorageTankModel`: a fully mixed one-node tank whose wall is at the water temperature, and a three-way mixing valve that blends tank water with mains water to the service set point. None of them has `system_update()`; results are the return values of two methods.

- `analyze_steady(T_tank_w, T0, Q_heat_target, *, return_dict=True)` returns a rated-power snapshot at the given tank and dead-state temperatures [°C]: any `Q_heat_target > 0` switches the heat source fully on (no modulation). It returns a dictionary, or a one-row DataFrame with `return_dict=False`; both carry the exergy columns, with `Xst_tank = 0` because a snapshot has no start state. A model with any subsystem (a collector, a UV lamp, a device of your own) or with PV wiring has no exergy columns in the snapshot, because those states exist only in a dynamic run.
- `analyze_dynamic(simulation_period_sec, dt_s, T_tank_w_init_C, dhw_usage_schedule, T0_schedule, ...)` returns one DataFrame row per step. `simulation_period_sec` must be a multiple of `dt_s`. `dhw_usage_schedule` is a list of `(start, end, fraction)` entries in daily clock time (`("07:00", "07:30", 1.0)`), where `fraction` multiplies `dV_mix_w_out_max`. `T0_schedule` holds one dead-state temperature [°C] per step; the optional `I_DN_schedule` (direct-normal irradiance), `I_dH_schedule` (diffuse-horizontal irradiance) [W/m²] and `T_sup_w_schedule` [°C] do too. Every schedule value must be finite, irradiance at least 0 and temperatures above 0 K.

Each step is solved by backward Euler for the end temperature (mass and energy balance of the tank, Brent's method); a step is solved in pieces that end at every whole minute and where a schedule changes, and the step row aggregates them (`n_pieces [-]`), so the thermostat reacts within a minute whatever `dt_s` is. After the solve the unscaled residuals `r_energy_tank [J]` and `r_mass_tank [m3]` are checked and kept in the row. The configuration is checked at construction and again on every call, so attributes changed after construction are checked too; a value that is not a finite real number in range raises `ValueError` naming it.

#### ElectricBoiler

`enex_analysis.electric_boiler.ElectricBoiler`: an electric heater of fixed capacity heats the tank under an on/off thermostat. The constructor takes keyword arguments only.

| Parameter | Unit | Default | Description |
|-----------|------|---------|-------------|
| `heater_capacity` | W | required | Heater power when on |
| `V_tank_full` | m³ | required | Tank volume |
| `T_sup_w_C` | °C | required | Mains water at the valve's cold port |
| `T_tank_w_lower_bound_C`, `T_tank_w_upper_bound_C` | °C | required | Thermostat switches on below / off above |
| `T_tank_w_in_C` | °C | required | Makeup water entering the tank (not colder than `T_sup_w_C` while the valve mixes) |
| `T_mix_w_out_C` | °C | required | Service (mixed-water) set point |
| `dV_mix_w_out_max` | m³/s | required | Service flow at usage fraction 1 (`1e-4` m³/s is 6 L/min) |
| `UA_tank` | W/K | 0 | Tank loss conductance to `T0` |
| `C_tank_empty` | J/K | 0 | Wall heat capacity, independent of the level |
| `M_tank_empty`, `c_tank_wall` | kg, J/(kg·K) | 0, `None` | Wall mass and specific heat (a mass needs its specific heat) |
| `on_schedule` | h | all day | Heater operating windows, `{"winter": [(start_h, end_h), ...]}` |
| `tank_always_full`, `prevent_simultaneous_flow` | - | `True`, `False` | Makeup policy (simultaneous makeup keeps the level at 1) |
| `dV_tank_w_in_refill` | m³/s | `None` | Refill rate, required by the delayed-refill policies |
| `tank_level_lower_bound`, `tank_level_upper_bound`, `tank_level_min` | - | 0.2, 0.8, 0.05 | Refill band and the lowest level water is drawn to |
| `subsystems` | - | `None` | `{name: device}`, e.g. a TMHP `UVLamp` |

Hybrids keep these arguments and add one device: `EB_STC_tank(stc=SolarThermalCollector(), ...)` circulates tank water through a collector, `EB_STC_preheat(stc=..., ...)` preheats the makeup water (the collector carries the makeup flow, driven by the mains pressure, with no pump), and `EB_PV_ESS(pv=PhotovoltaicSystem(), ess=None, eta_inv=0.95, T_inv_K=313.15, ...)` supplies the electric load from PV, a battery and the grid. The collector, the PV array and the battery must be TMHP's own `SolarThermalCollector`, `PhotovoltaicSystem` and `EnergyStorageSystem`: an instance of a subclass is a `TypeError`. All three also take the required keywords `site` (an `enex_analysis.solar_site.Site(latitude, longitude, utc_offset_h)`) and `start_time` (the local standard time of second 0, which must be local standard midnight since every schedule counts the hour of day from second 0; another time of day raises `ValueError`. A string must be ISO 8601, such as `"2026-06-01"` or `"2026-06-01T00:00+09:00"`, and is read to the microsecond (finer digits are dropped before the midnight check; a pandas or NumPy time keeps its nanoseconds); a `datetime`, `date`, `numpy.datetime64` or `pandas.Timestamp` is read too. Leave the devices at TMHP's default clock), with no default: the collector and the PV array transpose the irradiance onto their own plane with the sun position of each step. Leaving one out is Python's own `TypeError` for a missing keyword argument; passing `None` raises `MissingSolarClockError` (a `TypeError`) at construction. A `site` or `start_time` that is given is checked before that: a `site` other than `None` that is not a `Site` is a `TypeError`, and a `start_time` that is not a calendar time at local standard midnight, or a timezone-aware one given without `site` (its local standard time needs the site's offset), is a `ValueError`.

An hourly EnergyPlus weather (EPW) file gives all of these inputs at once: `enex_analysis.epw.read_epw(path, year=None)` returns its `site` (from the `LOCATION` line, longitude east positive, time zone in hours ahead of UTC), its `start_time` (local standard midnight of the first record's day) and its hourly `data`, and `schedules(dt_s, simulation_period_sec=None)` returns `T0_schedule`, `I_DN_schedule` and `I_dH_schedule` as keyword arguments of `analyze_dynamic` (`starting_at(day)` starts at a later midnight of the file). The record of hour N covers (N−1, N] in local standard time: its DNI and DHI are the hour's mean irradiance, held in each step of a `dt_s` that divides 3600 s and averaged over the hours of a `dt_s` that is a whole multiple of it (`dt_s` a whole number of seconds; any other `dt_s` raises `ValueError`); its dry-bulb temperature is the value at N:00, and a step takes the mean of the straight line through the record instants. The records are placed on the calendar of the first record's year, or of `year=`, and each must be the next hour there (`EPWCalendarError` otherwise, e.g. a typical year without 29 February whose first record falls in a leap year); a missing code (99.9 dry-bulb, 9999 DNI or DHI), a blank field or a value outside the EPW range raises `EPWMissingValueError` for the first such record, and files with more than one record per hour raise `EPWFormatError`. At steps shorter than an hour the sunrise and sunset hours' mean DNI also falls on the steps before sunrise and after sunset, which the model drops, with a `BeamBelowHorizonWarning` where it exceeds 1 W/m²; hourly steps do not spread the beam that way, though an hour whose small DNI (above 1 W/m²) comes from a sun just above the horizon can still warn when the model's sampled sun is below it. The README section "Weather from EnergyPlus EPW files" has a worked example.

The collector is TMHP's ISO 9806 model (`eta0_stc`, `a1_stc`, `a2_stc`, `b0_stc`, `stc_tilt`, `stc_azimuth`) with its differential controller (`dT_stc_on`, `dT_stc_off`) and protections: storage limit `T_stc_tank_max` (85 °C), boiling `T_stc_boil` (100 °C), freezing `T_stc_freeze` (4 °C) and stagnation lockout `T_stc_lockout` (130 °C). The result columns `stc_active`, `stc_limit_hold`, `stc_boil_protected`, `stc_freeze_protected` and `stc_stagnation_lockout` show which one acted, and a beam that arrives while the sun is below the horizon is dropped and reported once with a `BeamBelowHorizonWarning`. The former lumped collector parameters (`A_stc_pipe`, `alpha_stc`, `h_o_stc`, `h_r_stc`, `k_ins_stc`, `x_air_stc`, `x_ins_stc`) are converted by TMHP at construction with a `DeprecationWarning`; set on a collector afterwards they are rejected at run time. The models' `T_stc_w_max_C` is not accepted.

```python
import numpy as np

from enex_analysis.electric_boiler import ElectricBoiler

boiler = ElectricBoiler(
    heater_capacity=6000.0,
    V_tank_full=0.2,
    T_sup_w_C=10.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=10.0,
    T_mix_w_out_C=45.0,
    dV_mix_w_out_max=1.0e-4,
    UA_tank=2.0,
)
df = boiler.analyze_dynamic(
    simulation_period_sec=3600,
    dt_s=600,
    T_tank_w_init_C=55.0,
    dhw_usage_schedule=[("00:10", "00:40", 1.0)],
    T0_schedule=np.full(6, 10.0),
)
print(df[["T_tank_w [°C]", "E_heater [W]", "dV_mix_w_out [m3/s]", "Xc_tank [W]"]])
```

#### GasBoilerTank

`enex_analysis.gas_boiler_tank.GasBoilerTank`: a burner heats the tank. `burner_capacity` [W] (default 15,000) is the heat delivered to the water, `Q_comb_w = eta_comb * E_NG`; `eta_comb` (default 0.9) must lie in (0, 1]. The tank is sized from its geometry and insulation (`r0`, `H`, `x_shell`, `x_ins`, `k_shell`, `k_ins`, `h_o`); temperatures are in °C (`T_tank_w_lower_bound`, `T_tank_w_upper_bound`, `T_mix_w_out`, `T_sup_w`, `T_exh`), and `on_schedule` is a list of `(start_h, end_h)` windows. A collector (`stc=`, `stc_mode="tank_circuit"` or `"mains_preheat"`, `stc_schedule=`) and a UV lamp (`uv=`) can be attached; with a collector, `site` and `start_time` are required. Its `analyze_dynamic` takes the irradiance and mains schedules as keyword arguments. The burner's exergy columns are `X_NG = 0.93 E_NG`, `X_exh`, `X_comb_w` and `Xc_comb`.

#### SolarAssistedGasBoiler

`enex_analysis.solar_assisted_gas_boiler.SolarAssistedGasBoiler` is a thin subclass of `GasBoilerTank` (one physical implementation) that takes a TMHP `SolarThermalCollector` as `stc`, its operating windows as `preheat_schedule` (default `None`: the collector's `preheat_start_hour`–`preheat_end_hour` in the mains-preheat mode, read as TMHP's ordered half-open interval `start <= hour < end` that does not run over midnight, the controller alone in the tank loop; an explicit window whose start is after its end runs over midnight), default irradiance schedules `I_DN_schedule` and `I_dH_schedule`, and, with a collector, the required `site` and `start_time`.

#### Main result columns

Temperatures are in °C, flows in m³/s, powers, heat and exergy rates in W:

- State and flows: `T_tank_w`, `tank_level`, `T_mix_w_out`, `dV_mix_w_out_req`, `dV_mix_w_out`, `dV_tank_w_out`, `dV_tank_w_in`, `dV_mix_sup_w_in`.
- Unmet service: `dV_mix_w_out_unmet` and `Q_mix_w_out_unmet` (heat short of the set point relative to the mains, including water delivered below the set point).
- Energy: the heat source (`E_heater` or `E_NG`, `Q_comb_w`, `Q_exh`), `Q_tank_loss`, `Q_sub_tank`, `E_sub`, `E_tot`.
- Exergy: `X_tank_w_in`, `X_tank_w_out`, `X_mix_sup_w_in`, `X_mix_w_out`, `X_tank_loss`, `Xst_tank` (change of the tank's exergy inventory), the destructions `Xc_tank` and `Xc_mix`, `X_tot`, the mains feed `X_feed_w` and the net service `X_serv_net = X_mix_w_out - X_feed_w`, the system inputs `X_grid_fuel` and `X_natural_in`, and an instantaneous ratio `X_ratio_* [-]` (see below; not an efficiency). The exergy of heat (tank loss, burner heat `X_comb_w`, exhaust `X_exh`, collector loss `X_l_stc`) is `Q (T - T0)/T_K`, its offset from the dead state the difference of the two Celsius temperatures, so it keeps its digits and its sign near the dead state.

**Exergy efficiency (issue #17).** A tank stores exergy, so the efficiency is a period value:
`enex_analysis.exergy_efficiency.period_exergy_efficiency(df)` over consecutive rows of one run.

```text
P    = Σ X_serv_net·dt                 (service water minus all mains water fed in)
ΔB_k = Σ Xst_k·dt                      (k = tank, battery)
X_eff_sys       = (P + Σ max(ΔB_k,0)) / (Σ X_grid_fuel·dt + Σ X_natural_in·dt + Σ max(-ΔB_k,0))
X_eff_grid_fuel = (P + Σ max(ΔB_k,0)) / (Σ X_grid_fuel·dt                    + Σ max(-ΔB_k,0))
```

The makeup is fed at its mains temperature `T_makeup_w` (before a preheat collector). `X_grid_fuel` is grid electricity and fuel chemical exergy (`X_tot`, or `E_grid_import` for `EB_PV_ESS`); `X_natural_in` is sunlight on a collector or PV array (`SubsystemExergy.X_natural_add` for a custom device). A store whose exergy grew adds to the product and one whose exergy fell to the fuel (SPECO). `X_eff_sys` counts every input and never exceeds 1; `X_eff_grid_fuel` may exceed 1 for a solar system. No fuel gives NaN. Both are negative when the delivered water is closer to the dead state than the mains water it replaces (40 °C water from 15 °C mains at `T0` = 32 °C) and no store gain covers that. Renamed columns: `X_eff_sys` is now `X_ratio_mix_out_gross` (electric boilers) or `X_ratio_comb_out_gross` (gas tanks), and `ex_eff_sys` of `EB_PV_ESS` is `X_ratio_store_mix_out`.

The full contract (makeup policies, the mixing valve, subsystem coupling, the standalone step solve `solve_tank_step` and its inputs) is in `IO_DOCS.md` of the repository (in Korean) and in the API reference of `enex_analysis.dynamic_context`.

---

### GasBoiler

`enex_analysis.gas_boiler.GasBoiler`: an instantaneous (tankless) gas boiler. The combustion chamber heats mains water to `T_comb_setpoint` and the mixing valve blends it with mains water to `T_serv_w`.

| Parameter | Unit | Default | Description |
|-----------|------|---------|-------------|
| `eta_comb` | - | 0.9 | Combustion efficiency, in (0, 1] |
| `T_serv_w` | °C | 45 | Service water set point |
| `T_sup_w` | °C | 15 | Mains water |
| `T_exh` | °C | 70 | Exhaust gas |
| `T_comb_setpoint` | °C | 60 | Combustion-chamber outlet (above `T_sup_w`) |
| `dV_w_serv_m3s` | m³/s | 1e-4 | Service flow at usage fraction 1 |

- `analyze_steady(T0, Q_heat_target, *, return_dict=True)`: `Q_heat_target` [W] is the heat delivered to the water; at or below the ignition threshold `Q_comb_load_threshold` (default 100 W) the boiler is off. The result carries the energy, entropy and exergy terms and the `energy_balance`, `entropy_balance` and `exergy_balance` dictionaries.
- `analyze_dynamic(simulation_period_sec, dt_s, dhw_usage_schedule, T0_schedule, heater_capacity_const=None, heater_capacity_schedule=None, result_save_csv_path=None)`: one row per step. A capacity (at most one of the two arguments) caps the heat delivered to the water; without a tank it applies to each part of a step with its own draw, and the shortfall is reported as `dV_w_serv_unmet [m3/s]` and `Q_w_serv_unmet [W]`.

Main result columns: `E_NG`, `Q_w_comb_out`, `Q_exh`, `Q_w_serv` [W]; `X_NG = 0.93 E_NG`, `X_exh`, `X_w_serv`, `X_c_comb`, `X_c_mix`, `X_c_tot`, `X_feed_w = X_w_sup + X_w_sup_mix` [W], the exergy efficiency `X_eff = (X_w_serv - X_feed_w) / X_NG` [-] (service-based, issue #17; NaN when off) and the former gross ratio `X_ratio_serv_gross = X_w_serv / X_NG` [-] (also NaN when off, where the former column gave 0).

---

### StratifiedTankTDMA

`enex_analysis.tank_stratification_model.StratifiedTankTDMA`: a one-dimensional stratified tank of `N` nodes (node 1, array index 0, at the top) advanced by backward Euler; buoyant mixing enters through an effective conductivity. It is a standalone model: no other model of the package uses it, and the package root does not export it, so import it from its module.

- Constructor: `StratifiedTankTDMA(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o, C_d_mix)` (height, node count, inner radius [m], shell and insulation thickness [m] and conductivity [W/(m·K)], inner and outer film coefficients [W/(m²·K)], mixing coefficient [-]).
- `update_tank_temp(T, dt, T_in, dV_use, T_amb, T0, heater_node=None, heater_capacity=None, loop_outlet_node=None, loop_inlet_node=None, dV_loop=0.0, Q_loop=0.0)` returns the node temperatures [K] after one step `dt` [s]. Node numbers are 1-based. Draw water leaves the top node and mains water enters the bottom node; an external loop leaves at `loop_outlet_node` and returns `Q_loop` [W] warmer at `loop_inlet_node`. Where draw and loop pass the same nodes, the water between them moves with the net of the two flows.
- The node system is solved by `enex_analysis.tdma.solve_tridiagonal_with_entry` (a full N×N solve, because a loop coefficient may lie outside the band). An input that is not a real number raises `TypeError`, one out of range a `ValueError` naming it.

---

### Heat-pump boilers

The air-, ground- and water-source heat-pump boilers (`AirSourceHeatPumpBoiler`, `GroundSourceHeatPumpBoiler`, `WaterSourceHeatPumpBoiler` and their PV and collector variants) are TMHP models, documented under `enex_analysis.tmhp` in the API reference. This guide does not repeat their inputs.

---

### AirSourceHeatPump_cooling

A steady-state air-source heat pump in cooling mode (`enex_analysis.enex_engine`), using the empirical COP correlation `tmhp.cop.calc_ASHP_cooling_COP`.

Temperature inputs stay in °C. The air-outlet and refrigerant temperatures are derived from the approach offsets (`dT_*`) on every `system_update()` call, and Kelvin values are stored separately in `*_K` attributes (`T0_K`, `T_a_int_out_K`, ...). Repeated calls on one instance therefore give the same result, and changing `T0` updates every derived temperature.

Scalar inputs are checked and converted to Python `float` when `system_update()` starts. A value that is not a real number (`bool`, `None`, strings, complex numbers, arrays, NumPy durations and dates) raises `TypeError`; NaN, infinity or a value out of range raises `ValueError` naming the attribute. The same checks apply in Off. A running heat pump also needs a lift between its refrigerant temperatures (`ValueError`). `simulate_ashp_step` returns an operating point that cannot be computed as an `Error` row and refuses a load or outdoor temperature that is not a real number with `TypeError`.

#### Input Parameters

| Parameter | Type | Unit | Default | Description |
|-----------|------|------|---------|-------------|
| `fan_int` | dict | - | Fan().fan1 | Internal fan curve |
| `fan_ext` | dict | - | Fan().fan2 | External fan curve |
| `Q_r_max` | float | W | 20000 | Maximum cooling capacity |
| `T0` | float | °C | 32 | Outdoor air and dead-state temperature |
| `T_a_room` | float | °C | 20 | Room air temperature |
| `dT_a_int` | float | K | 10 | Room air minus internal air outlet (`T_a_int_out = T_a_room - dT_a_int`) |
| `dT_r_int` | float | K | 15 | Room air minus internal refrigerant (`T_r_int = T_a_room - dT_r_int`) |
| `dT_a_ext` | float | K | 10 | External air outlet minus outdoor air (`T_a_ext_out = T0 + dT_a_ext`) |
| `dT_r_ext` | float | K | 15 | External refrigerant minus outdoor air (`T_r_ext = T0 + dT_r_ext`) |
| `Q_r_int` | float | W | 6000 | Heat absorbed by the refrigerant at the indoor coil (gross coil capacity, the load of the COP correlation); `>= 0`, `0` is Off |
| `COP_ref` | float | - | 4 | Reference COP of the compressor at standard conditions, without the fans |

All offsets must be positive, and each refrigerant offset must exceed the matching air offset.

#### Output Attributes

**Energy-related:**
- `COP`: COP of the compressor, `Q_r_int / E_cmp` [-]. The cooling correlation gives it from `COP_ref`; the fans are added to it.
- `E_cmp`: Compressor power [W]
- `E_fan_int`, `E_fan_ext`: Internal and external fan power [W]
- `E_tot`: Total electric input `E_fan_int + E_cmp + E_fan_ext` [W]
- `Q_r_ext`: Heat rejected by the refrigerant at the external unit [W]
- `Q_a_int`: Net heat removed from room air, `Q_r_int - E_fan_int` [W]; the indoor fan's power heats the room air
- `Q_a_ext`: Heat given to outdoor air, `Q_r_ext + E_fan_ext` [W]
- `dV_int`, `dV_ext`: Air flow rates [m³/s], solved so that each air stream's enthalpy change equals coil heat plus fan power
- `COP_sys`: COP of the whole unit with both fans, `Q_r_int / E_tot` [-]
- `hp_is_on`: `False` in the Off state

**Exergy-related:**
- `X_a_int_in`, `X_a_int_out`, `X_a_ext_in`, `X_a_ext_out`: Air-stream exergy [W]
- `X_r_int`, `X_r_ext`: Exergy carried by the refrigerant heat at the internal and external coils [W]
- `X_c_int`, `X_c_r`, `X_c_ext`: Exergy destroyed in the internal unit, refrigerant loop and external unit [W]
- `X_c_exh`: Exergy of the external exhaust air, destroyed as it mixes with the environment [W]; the outdoor inlet air is at the dead state, so it is the exergy the outdoor air gains in the coil, `X_out_ext`
- `X_in`, `X_out`, `X_c`: Input (electric power), product (the exergy the room air gains in the coil, `X_out_int`) and total destruction `X_in - X_out` [W]; `X_c = X_c_int + X_c_r + X_c_ext + X_c_exh`
- `X_eff`: Exergy efficiency `X_out / X_in` [-]; the product is the signed exergy change of the room air (issue #17), so cooling air towards `T0` gives a negative value, which is kept. Off gives NaN.

`exergy_balance` has the entries internal unit, refrigerant loop, external unit and exhaust air mixing. Inlet air is listed under `in`, and every entry closes as `in - con - out = 0`. The exergy an air stream gains is the difference of its outlet and inlet flow exergies (the entries close to rounding).

**Off and errors:**
- `Q_r_int = 0` is Off: every operating output (power, flow, `COP`, `COP_sys` and exergy) is 0, and `X_eff` is NaN (no exergy input). The inputs and derived temperatures keep their values. A negative `Q_r_int` raises `ValueError`.
- Scalar inputs must be finite real numbers (`TypeError` for anything that is not a real number, `ValueError` for NaN and infinity). `Q_r_max`, the cooling `COP_ref` and the four offsets `dT_*` must be positive, each refrigerant offset must exceed the air offset of its unit, and every absolute temperature must be above 0 K. This is checked in Off as well.
- A non-physical COP from the correlation raises `ValueError` naming the reason and the inputs: a cooling COP at or below 0, a heating COP (of the whole unit) below 1, no temperature lift between the refrigerant temperatures (in cooling with 20 °C room air and the default offsets, outdoor air at or below -10 °C), or a compressor COP above the Carnot COP of the refrigerant temperatures.
- Each air flow is the lowest flow in the fan catalog range `[0, maximum]` that satisfies the air-side balance `c_a*rho_a*dT*dV = |Q_coil ± E_fan(dV)|`; if there is none, `ValueError` is raised.
- The exergy of an air stream is `c_a*rho_a*dV*T0_K*(x - ln(1 + x))` with `x = (T - T0)/T0_K`, and that of the refrigerant heat `Q*(1 - T0_K/T_r_K)`. The destructions of the four components add up to `X_c = X_in - X_out`.
- `system_update()` first removes the operating results of an earlier run, so a run that fails keeps no earlier `X_eff` or `exergy_balance`.

---

### AirSourceHeatPump_heating

A steady-state air-source heat pump in heating mode, using `tmhp.cop.calc_ASHP_heating_COP`. It has the same structure and conventions as the cooling model, with the heat directions reversed.

#### Input Parameters

| Parameter | Type | Unit | Default | Description |
|-----------|------|------|---------|-------------|
| `fan_int` | dict | - | Fan().fan1 | Internal fan curve |
| `fan_ext` | dict | - | Fan().fan2 | External fan curve |
| `Q_r_max` | float | W | 20000 | Maximum heating capacity |
| `T0` | float | °C | 0 | Outdoor air and dead-state temperature |
| `T_a_room` | float | °C | 20 | Room air temperature |
| `dT_a_int` | float | K | 10 | `T_a_int_out = T_a_room + dT_a_int` |
| `dT_r_int` | float | K | 15 | `T_r_int = T_a_room + dT_r_int` |
| `dT_a_ext` | float | K | 10 | `T_a_ext_out = T0 - dT_a_ext` |
| `dT_r_ext` | float | K | 15 | `T_r_ext = T0 - dT_r_ext` |
| `Q_r_int` | float | W | 6000 | Heat rejected by the refrigerant at the indoor coil (gross coil capacity); `0` is Off |

#### Output Attributes

The attribute names match `AirSourceHeatPump_cooling`, with these differences:
- `Q_a_int = Q_r_int + E_fan_int`: net heat delivered to room air [W]
- `Q_a_ext = Q_r_ext - E_fan_ext`: net heat taken from outdoor air [W]
- The heating correlation was fitted to the measured electricity of whole units (*Sustainability* 2023, 15(3), 1880), so it gives `COP_sys`. Both fans are inside that electricity and the compressor takes the rest: `E_tot = Q_r_int / COP_sys`, `E_cmp = E_tot - E_fan_int - E_fan_ext`, `COP = Q_r_int / E_cmp`. At 0 °C and 10 kW, `E_tot` is 2306 W and `COP_sys` 4.34; reading that power as the compressor's and adding the fans used to give 2733 W and 3.66. The heat of the correlation is taken as `Q_r_int`, without the heat the indoor fan adds (about 2 % at 10 kW).
- A correlation COP below 1, or a compressor COP above the Carnot COP, raises `ValueError`. For example, the correlation gives COP -0.38 at -20 °C and 20 kW.
- Air temperature changes so small that the fans need more than the electricity of the whole unit raise `ValueError` (0 °C, 100 W and `dT_a_ext` = 0.05 K). Larger `dT_a_int` and `dT_a_ext` need less air.

---

### GroundSourceHeatPumpEmpirical

A combined cooling and heating ground-source heat pump. `enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical` **is** `tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`; enex only re-exports it.

- COP: the EnergyPlus WaterToAir EquationFit correlation.
- Soil response: pygfunction g-functions with temporal superposition.
- Inputs: the dataclass fields (borehole, pipe, grout and soil properties, `T_g` [°C], `dV_f` [L/min], rated capacities, `E_pmp`, `dt_hours`, `sim_hours`), plus `Q_r_iu` [W] (positive cooling, negative heating, 0 Off) and `T0` [°C] set before each `system_update()` call.
- Construction: by position, `Q_r_iu`, `T0` and `T_a_room` follow `sim_hours`; the g-function's boundary condition `gfunc_boundary_condition` is keyword only.
- Outputs: see `tmhp/src/tmhp/gshp_empirical.py`.

**Names:**
- `enex_engine.GroundSourceHeatPump` is the deprecated old name of this model. Constructing it emits `DeprecationWarning`, and the results are identical.
- `tmhp.GroundSourceHeatPump` is a **different** model: a CoolProp refrigerant-cycle model.
- `GroundSourceHeatPump_cooling` and `GroundSourceHeatPump_heating` were removed. They called a COP function signature that the pinned TMHP no longer has, so they could not run.

---

### ElectricHeater

A model for an electric heater with transient analysis.

#### Input Parameters

| Parameter | Type | Unit | Default | Description |
|-----------|------|------|---------|-------------|
| `c` | float | J/(kgK) | 500 | Specific heat capacity |
| `rho` | float | kg/m³ | 7800 | Density |
| `k` | float | W/mK | 50 | Thermal conductivity |
| `D` | float | m | 0.005 | Thickness |
| `H` | float | m | 0.8 | Height |
| `W` | float | m | 1.0 | Width |
| `E_heater` | float | W | 1000 | Electricity input |
| `T0` | float | °C | 0 | Reference temperature |
| `T_mr` | float | °C | 15 | Room surface temperature |
| `T_init` | float | °C | 20 | Initial heater temperature |
| `T_a_room` | float | °C | 20 | Indoor air temperature |
| `epsilon_hs` | float | - | 1 | Heater surface emissivity |
| `epsilon_rs` | float | - | 1 | Room surface emissivity |
| `convection_correlation` | str | - | `"churchill_chu"` | Natural-convection correlation, one of the five below |
| `dt` | float | s | 10 | Time step |

**Input checks:** scalar inputs must be finite real numbers (`TypeError` for anything that is not a real number, `ValueError` for NaN and infinity). `E_heater`, `dt`, the properties `c`, `rho` and `k` and the dimensions `D`, `H` and `W` must be positive, the emissivities within [0, 1] and the temperatures above absolute zero; otherwise a `ValueError` names the attribute. An unknown `convection_correlation` is a `ValueError` too.

**Solution:** each step solves the energy balances of the body and the surface together by backward Euler, with the convection coefficient of the surface temperature the step starts from (`h_cp` is the one the last step used). The heat balance uses the net radiation exchange with the room surfaces, `A*eps_hs*eps_rs*sigma*(T_mr**4 - T_hs**4)`, so the temperatures and `Q_st`, `Q_cond` and `Q_conv` do not depend on `T0`; only the reported gross radiation `Q_rad_rs` and `Q_rad_hs` and the entropy and exergy terms refer to it.

**Steady state:** the march ends when both hold at the end of a step:

- the stored power: `|Q_st| <= 1e-6 * E_heater`;
- the surface balance with the convection coefficient re-evaluated at that surface temperature: `|E_heater + net radiation - A*h(T_hs)*(T_hs - T_a_room)| <= 1e-6 * E_heater`.

The defaults reach 341.481 K after 903 steps. The number of steps depends on `dt` (8969 at `dt = 1` s); a march that is not steady after 10000 steps raises `RuntimeError`, and a longer `dt` helps. A step so long that the convection correlation has no value at the surface temperature raises `ValueError`, and a shorter `dt` helps.

With every correlation the heat loss of the surface rises continuously with its temperature, so an input has one steady state, whatever `T_init` is.

**Choosing the correlation:** `convection_correlation` names the equation that TMHP's `calc_h_vertical_plate` uses. The results are for 1000 W and otherwise default inputs (0.8 m high, 1 m wide, room air at 20 °C). The convection share is the part of the input that leaves by convection.

| Name | Basis | Use it when | Surface [°C] | Convection share [%] | `X_eff` |
|---|---|---|---|---|---|
| `"churchill_chu"` (default) | Churchill and Chu 1975, full range: one equation for laminar and turbulent flow, up to Ra = 1e12 | you have no reason for another | 68.3 | 39.2 | 0.1614 |
| `"churchill_chu_laminar"` | Same paper, laminar layer, up to Ra = 1e9; the values at 1000 W (Ra = 1.9e9) are beyond that and have too little convection | the air is still and the surface is low or only warm, so that the layer stays laminar | 73.2 | 32.0 | 0.1654 |
| `"mcadams"` | The larger of 0.59 Ra^(1/4) (McAdams 1954) and 0.10 Ra^(1/3) (Warner and Arpaci 1968), which meet at Ra = 1.78e9 | you compare with results of earlier versions | 71.2 | 34.9 | 0.1639 |
| `"alamdari_hammond"` | Alamdari and Hammond 1983, for the surfaces of rooms, made from data of plates; air only | you want the room-surface equation of building energy programs | 68.9 | 38.3 | 0.1619 |
| `"awbi_hatton"` | Awbi and Hatton 1999, measured on heated walls of a room-sized chamber, with the air movement of the room; air only | the surface drives the air of the whole room, like a large heated wall | 66.3 | 42.1 | 0.1594 |

The surfaces of this heater have Rayleigh numbers of about 1e8 to 3e9, where the air layer turns turbulent. Published correlations differ there by up to a factor of 2 (Khalifa 2001), so no single one is exact. The model does not check that a correlation is within its own range of Ra or Gr. If the convection matters for a conclusion, run the model with more than one. The docstring of `calc_h_vertical_plate` has the equations and sources.

A run first removes the results of an earlier one (time histories, `X_eff`, balance dictionaries), so a run that fails keeps none of them. Values that follow directly from the inputs (absolute temperatures, areas, the conduction coefficient) are overwritten by the next run.

#### Output Attributes

**Time series lists** (after convergence):
- `time`: End time of each step, `(k + 1) * dt` [s]. Sample `k` of every history is the state at that time and the flows of the (backward Euler) step ending there; the initial state (`T_init`, time 0) is not a sample.
- `T_hb_list`: Heater body temperature [K]
- `T_hs_list`: Heater surface temperature [K]
- `E_heater_list`: Electric power [W]
- `Q_st_list`: Storage heat [W]
- `Q_cond_list`: Conduction heat [W]
- `Q_conv_list`: Convection heat [W]
- `Q_rad_hs_list`: Radiation from heater surface [W]
- `Q_rad_rs_list`: Radiation from room surface [W]
- `S_*_list`: Entropy-related lists [W/K]
- `X_*_list`: Exergy-related lists [W]

**Final values:**
- `X_eff`: Net exergy delivered to the room per electrical watt, `(X_rad_hs + X_conv - X_rad_rs) / E_heater` [-] (service-based, issue #17); 0.138 at 10 W, `T0 = -20` °C and 20 °C room surfaces.
- `X_ratio_out_gross`: the former `X_eff`, gross outward exergy `(X_rad_hs + X_conv) / E_heater` [-]. `X_rad_hs` includes the room radiation the surface re-emits, so it can exceed 1 at low power (2.414 in the same case).

---

### Fan

A model for fan performance with curve fitting.

#### Input Parameters

The `Fan` class has predefined fan data:
- `fan1`: Centrifugal fan with flow rate, pressure, and efficiency data
- `fan2`: Centrifugal fan with flow rate, pressure, and efficiency data
- `fan3`: Axial fan with flow rate and power data

#### Methods

- `get_efficiency(fan, dV_fan)`: Get efficiency at given flow rate
- `get_pressure(fan, dV_fan)`: Get pressure at given flow rate
- `get_power(fan, dV_fan)`: Get power consumption at given flow rate. Fans with pressure and efficiency data (`fan1`, `fan2`) use `P = dP * dV / eta` from cubic fits inside the catalog range; below the smallest catalog flow `dV_min` the fan slows down on a quadratic system curve through that point (fan affinity laws, constant efficiency), `P = P(dV_min) * (dV / dV_min)**3`. `fan3` has power data instead and uses a quartic least-squares fit of power against flow, floored at 0 W (the fit dips slightly below zero just above zero flow; its smallest catalog flow is 0, so it has no affinity segment). Zero flow gives 0 W; a negative, NaN or above-catalog flow raises `ValueError`. `dV_fan` must be a real scalar (`bool`, strings, complex numbers, arrays and NumPy durations raise `TypeError`; `True` and `timedelta64(1, "ns")` used to give 271.53 W)
- `monotone_breakpoints(fan, slope)`: Flows splitting `[0, catalog maximum]` into pieces on which `get_power(fan, dV) - slope * dV` is monotone (used to find the lowest air flow that balances a coil with its fan heat). A NaN or infinite `slope` raises `ValueError` naming `slope` (it used to fail with a `LinAlgError`); a negative finite slope, as in cooling, is valid, except one too large in magnitude for the root finder in float64 (`fan3` at ±1.7e308), which also raises `ValueError` naming `slope`
- `show_graph()`: Display performance curves

---

### Pump

A model for pump performance with curve fitting.

#### Input Parameters

The `Pump` class has predefined pump data:
- `pump1`: Pump with flow rate and efficiency data
- `pump2`: Pump with flow rate and efficiency data

#### Methods

- `get_efficiency(pump, dV_pmp)`: Get efficiency at given flow rate
- `get_power(pump, V_pmp, dP_pmp)`: Get power consumption for given flow rate and pressure difference. Both operands are converted to Python `float` first: NumPy `float16`/`float32` values give the result of the equal Python float (`np.float16(0.001)` used to give a NaN efficiency and a `ValueError`), and `bool`, `None`, strings, complex numbers, arrays and NumPy durations raise `TypeError`. The pressure rise must be finite and non-negative, checked before the zero-flow shortcut (`get_power(pump1, 0.001, inf)` used to return inf, and zero flow 0 W for an infinite or NaN pressure rise); a zero pressure rise gives 0 W. The flow must be 0 or a finite flow in the catalog range.

`Pump.get_efficiency`, `Fan.get_efficiency` and `Fan.get_pressure` take a scalar or an array under one rule: a scalar as above; a NumPy array must have an integer or float dtype, checked before it is widened to float64 (`array([True])`, `array([0.001+2j])`, string arrays, object arrays and duration arrays raise `TypeError`); a list or tuple holds real scalars or further lists and tuples of them, checked element by element (a duration element, an array inside a list or tuple and a ragged nesting raise `TypeError`; `[np.array([1], dtype="timedelta64[ns]")]` used to become an object array whose duration unboxed to the tick count 1, giving the pressure at 1 m³/s). A NaN or infinite flow is outside the catalog range and raises `ValueError`.
- `show_graph()`: Display performance curves

---

## Balance Dictionary Structure

Some models build balance dictionaries of the structure below; not every model has them:

- `ElectricHeater` sets `energy_balance`, `entropy_balance` and `exergy_balance` as attributes in `system_update()`.
- `GasBoiler.analyze_steady()` returns them as the result keys `"energy_balance"`, `"entropy_balance"` and `"exergy_balance"`.
- `AirSourceHeatPump_cooling` and `AirSourceHeatPump_heating` set only `exergy_balance` (internal unit, refrigerant loop, external unit, exhaust air mixing).

Other models, among them `ElectricBoiler` (whose `analyze_steady()` returns a dictionary of results), build none.

### Structure

```python
balance = {
    "subsystem_name": {
        "in": {
            "symbol_1": value_1,  # [W] or [W/K] for entropy
            "symbol_2": value_2,
            ...
        },
        "out": {
            "symbol_3": value_3,
            ...
        },
        "con": {  # Only for exergy balance
            "symbol_4": value_4,  # Exergy consumed/destroyed
            ...
        },
        "gen": {  # Only for entropy balance
            "symbol_5": value_5,  # Entropy generated
            ...
        }
    },
    ...
}
```

### Energy Balance

- **Units**: [W]
- **Categories**: `in`, `out`
- **Example subsystems**: "hot water tank", "mixing valve", "combustion chamber", "external unit", "refrigerant loop"

### Entropy Balance

- **Units**: [W/K]
- **Categories**: `in`, `out`, `gen` (generated)
- **Example subsystems**: Same as energy balance

### Exergy Balance

- **Units**: [W]
- **Categories**: `in`, `out`, `con` (consumed/destroyed)
- **Example subsystems**: Same as energy balance

### Printing Balances

Pass a balance dictionary to `print_balance()` to display it:

```python
from enex_analysis.components.electric_heater import ElectricHeater
from enex_analysis.enex_functions import print_balance

heater = ElectricHeater()
heater.system_update()

# Print exergy balance with 2 decimal places
print_balance(heater.exergy_balance, decimal=2)

# Print entropy balance with 3 decimal places
print_balance(heater.entropy_balance, decimal=3)
```

---

## Utility Functions

### COP Calculation Functions

#### `calculate_ASHP_cooling_COP`

Calculate COP for air-source heat pump in cooling mode.

**Parameters:**
- `T_a_int_out` (float): Indoor air temperature [K]
- `T_a_ext_in` (float): Outdoor air temperature [K]
- `Q_r_int` (float): Indoor heat load [W]
- `Q_r_max` (float): Maximum cooling capacity [W]
- `COP_ref` (float): Reference COP at standard conditions [-]

**Returns:**
- `COP` (float): Calculated COP [-]

**Reference:** [IBPSA 2023](https://publications.ibpsa.org/proceedings/bs/2023/papers/bs2023_1118.pdf)

#### `calculate_ASHP_heating_COP`

Calculate COP for air-source heat pump in heating mode.

**Parameters:**
- `T0` (float): Environmental temperature [K]
- `Q_r_int` (float): Indoor heat load [W]
- `Q_r_max` (float): Maximum heating capacity [W]

**Returns:**
- `COP` (float): Calculated COP [-]

**Reference:** [MDPI Sustainability 2023](https://www.mdpi.com/2071-1050/15/3/1880)

#### `calculate_GSHP_COP`

Calculate Carnot-based COP for ground-source heat pump.

**Parameters:**
- `Tg` (float): Undisturbed ground temperature [K]
- `T_cond` (float): Condenser refrigerant temperature [K]
- `T_evap` (float): Evaporator refrigerant temperature [K]
- `theta_hat` (float): Dimensionless average fluid temperature [-]

**Returns:**
- `COP` (float): Modified Carnot-based COP [-]

**Reference:** [Energy 2019](https://www.sciencedirect.com/science/article/pii/S0360544219304347)

### Heat Transfer Functions

#### `calc_h_vertical_plate`

Calculate the mean natural convection heat transfer coefficient of a vertical plate.

**Parameters:**
- `T_s` (float): Surface temperature [K]
- `T_inf` (float): Fluid temperature away from the surface [K]
- `L` (float): Height of the plate [m]
- `fluid` (str): CoolProp fluid name, default `"Air"`
- `is_active` (bool): `False` returns NaN
- `correlation` (str, keyword only): one of the five names in the table of `ElectricHeater` above, default `"churchill_chu"`
- `width` (float, keyword only): width of the surface [m]; only `"awbi_hatton"` uses it, and needs it

**Returns:**
- `h_cp` (float): Heat transfer coefficient [W/m²K]

#### `darcy_friction_factor`

Calculate Darcy friction factor for pipe flow.

**Parameters:**
- `Re` (float): Reynolds number [-]
- `e_d` (float): Relative roughness (e/D) [-]

**Returns:**
- `f` (float): Darcy friction factor [-]

**Method:** 
- Laminar (Re < 2300): f = 64/Re
- Turbulent: Swamee-Jain approximation

### Ground Heat Exchanger Functions

#### `G_FLS`

Calculate g-function for finite line source model (ground heat exchanger).

**Parameters:**
- `t` (float or array): Positive time or times [s], in any order or shape
- `ks` (float): Ground thermal conductivity [W/mK]
- `as_` (float): Thermal diffusivity [m²/s]
- `rb` (float): Borehole radius [m]
- `H` (float): Borehole height [m]

**Returns:**
- `g`: g-function [mK/W] — a float for a scalar or zero-dimensional `t`; for an array `t`, a flat array with one value per time (also for an array of length one; an empty array returns an empty array)

**Note:** Scalar results are cached by their exact inputs (no rounding of any argument, types kept apart) in a bounded cache of 1,024 entries, so two nearly equal diffusivities are evaluated separately. Array inputs are evaluated together without the cache.

---

## Physical Constants

The following physical constants are defined in the module:

| Constant | Value | Unit | Description |
|----------|-------|------|-------------|
| `c_a` | 1005 | J/(kgK) | Specific heat capacity of air |
| `rho_a` | 1.225 | kg/m³ | Density of air |
| `k_a` | 0.0257 | W/(mK) | Thermal conductivity of air |
| `c_w` | 4186 | J/(kgK) | Specific heat capacity of water |
| `rho_w` | 1000 | kg/m³ | Density of water |
| `mu_w` | 0.001 | Pa·s | Dynamic viscosity of water |
| `k_w` | 0.606 | W/(mK) | Thermal conductivity of water |
| `sigma` | 5.67×10⁻⁸ | W/(m²K⁴) | Stefan-Boltzmann constant |
| `k_D` | 0.000462 | - | Direct solar entropy coefficient |
| `k_d` | 0.0014 | - | Diffuse solar entropy coefficient |
| `ex_eff_NG` | 0.93 | - | Exergy efficiency of natural gas |

---

## HTTP Service Data Files

The ASHPB routes in `enex_analysis.api` read CSV files configured by
environment variables (see the configuration page). A file that cannot be used
is answered with HTTP 422 whose message names only the file's base name; it is
never padded, coerced to zero or silently skipped.

| File | Variable | Required content |
|------|----------|------------------|
| `Annex_42_DHW_1min_200L.csv` | `ENEX_DATA_DIR` | At least 1440 one-minute rows of hot-water draw in L/h, in a `Jan` column (else the first column). |
| `Seoul_250101_T0.csv`, `Seoul_250801_T0.csv`, `Seoul_251101_T0.csv` | `ENEX_DATA_DIR` | cp949 text; the station code in the column named exactly `지점` and the outdoor temperature in the column named exactly `기온(°C)`, both required; at least 1440 one-minute rows of station 108, and only those rows are used (`지점명`, the station name, is not used). |
| annual result table | `ENEX_ANNUAL_DATA_PATH` | `time_h` [h], finite and strictly increasing, and `E_tot [W]`, a finite number (not `True`/`False`), in every row; at least two rows; an energy sum that stays finite. `/api/cycle-diagram` applies the same checks as `/api/annual-data`, the energy check included. |

Every file must be an unambiguous table: each column name appears once, and
every record has exactly as many fields as the header. Empty trailing fields
count, so the row `0,1000,` under the header `time_h,E_tot [W]` has three
fields and is rejected; pandas would otherwise drop the empty field, rename a
repeated column, or move the first field into the index. A blank line (empty,
or only spaces and tabs outside quotes) between the header and the last row is
rejected with its line number: skipping it would move every later value of a
one-minute profile one minute earlier. Blank lines before the header and after
the last row are ignored, and a quoted cell or a quoted multi-line field keeps
its whitespace. A C0 control character other
than tab, CR and LF (for example NUL) anywhere in the file makes it unusable:
pandas 2.2 would otherwise read `1<NUL>000` as 1. Files may be plain text or
compressed as `.gz`, `.bz2`, `.xz` or an unencrypted `.zip` holding exactly
one file, which may sit in a folder inside the archive (stored, deflate, bzip2
or lzma); a tar archive (`.tar`, `.tar.gz`, ...), a zstd file (`.zst`), an
encrypted zip member or one in another zip method (for example deflate64) is
rejected. The weather profiles are read as cp949, the other files as UTF-8 (a
byte-order mark is allowed).

The annual table is read from the configured path, whatever its suffix. The
DHW and weather profiles are looked up in `ENEX_DATA_DIR` under their `.csv`
name or that name plus `.gz`, `.bz2`, `.xz` or `.zip` (for example
`Seoul_251101_T0.csv.gz`); exactly one of these forms must exist. None is 404
naming the `.csv` name; two or more (say `Seoul_251101_T0.csv` and
`Seoul_251101_T0.csv.gz`) is 422 naming every form found.

The outdoor temperature of a weather profile is the column named exactly
`기온(°C)`, the header of the KMA ASOS download, compared after the CSV header
is parsed. No other name, spelling or unit is taken for it: `기온`, `기온(℃)`,
`T0 [°C]`, `T0_K`, `temp [°F]` or a flag such as `T0_missing` is not a
temperature, and a file without `기온(°C)` is 422 naming the expected header.
The station is the column named exactly `지점`, and only the rows whose `지점`
is 108 are used, whatever other stations the file holds. `지점` is read as the
text written, without converting it to a number: every cell must be a station
number written as ASCII digits (`108`, `119`; `0108` is also 108), compared
with 108 by its digits after any leading zeros, so a code of any length the
CSV reader accepts is compared exactly. That reader, Python's `csv` module,
accepts a field of at most 131,072 characters (`csv.field_size_limit()`); a
longer field anywhere in the file, such as 108 written with 131,070 leading
zeros, makes the file unreadable as a CSV table (422 `... cannot be read as a
CSV table (Error).`) before any column is read. Any other cell, such as `108.0`,
`108.000000000000001` (which a float column would read as 108), an empty
cell, `inf`, `invalid` or a code padded with spaces, is 422 naming `지점` and
the 0-based data rows (at most five, then a count of the rest); such a row is
never dropped or taken for another station. A file without the column is
422 naming `지점`: `지점명` (the station name) or `지점 ` with a space is not
taken for it, and the file is never read as if all its rows were one station.
Header names are compared as written, so `기온(°C) ` with a trailing space is
not `기온(°C)`. Every other column (`지점명`, `일시`, `기온 QC플래그`,
`최고기온(°C)`, ...) is ignored.

A file is rejected with 422 when it exists but cannot be opened (for example no
read permission, or a corrupt or truncated `.csv.gz`), uses an unsupported
compression, is empty or not a parseable CSV table, is ambiguous as described
above, holds a control character, is not decodable, lacks a required column
(for a weather profile, `지점` and `기온(°C)`), has a `지점` cell that is not a
station number written as digits, has fewer than 1440 rows of station 108, or
holds a non-numeric,
boolean (`True`/`False`), empty or non-finite (`inf`) value in a required
column. The annual table is also rejected when its values are so large that the
energy sum overflows (for example two rows of 1e307 W one hour apart), by
`/api/annual-data` and `/api/cycle-diagram` alike. A file that is absent, or removed while it is being read,
is 404.

`GET /api/annual-data` returns every 15th row with `original_idx` (row position),
`time_end_h`, `cumulative_energy [kWh]` (energy up to the end of that row's
interval, integrated over all rows) and `E_tot_block_mean [W]` (the energy of the
15 rows starting there divided by their duration), plus `total_energy_kWh`. Row
`i` lasts `time_h[i+1] - time_h[i]`; the last row repeats the previous width. For
`time_h = 0, 1, 3` and `E_tot [W] = 1000, 0, 0` the total is 1 kWh and the block
mean is 1 kWh / 5 h = 200 W.

---

## Notes

1. **Temperature Units**: Most input temperatures are in °C and are automatically converted to Kelvin internally. Output temperatures are in Kelvin unless otherwise specified.

2. **Flow Rates**: Water flow rates are typically input in L/min and converted to m³/s internally.

3. **Time**: Time inputs are typically in hours and converted to seconds internally.

4. **Reference Temperature**: The reference temperature `T0` is used for exergy calculations and should be set to the environmental temperature.

5. **Iterative Solutions**: Some models (e.g., `GroundSourceHeatPumpBoiler`) use iterative numerical methods to solve coupled equations. Convergence tolerance and maximum iterations are built into the models.

6. **Balance Verification**: Energy balances should satisfy conservation (in = out), while entropy and exergy balances include generation/consumption terms.

