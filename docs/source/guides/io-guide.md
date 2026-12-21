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

Each step is solved by backward Euler for the end temperature (mass and energy balance of the tank, Brent's method); a step is split where a schedule changes inside it, and the step row aggregates its pieces (`n_pieces [-]`). After the solve the unscaled residuals `r_energy_tank [J]` and `r_mass_tank [m3]` are checked and kept in the row. The configuration is checked at construction and again on every call, so attributes changed after construction are checked too; a value that is not a finite real number in range raises `ValueError` naming it.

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

Hybrids keep these arguments and add one device: `EB_STC_tank(stc=SolarThermalCollector(), ...)` circulates tank water through a collector, `EB_STC_preheat(stc=..., ...)` preheats the makeup water (the collector carries the makeup flow, driven by the mains pressure, with no pump), and `EB_PV_ESS(pv=PhotovoltaicSystem(), ess=None, eta_inv=0.95, T_inv_K=313.15, ...)` supplies the electric load from PV, a battery and the grid. The collector, the PV array and the battery must be TMHP's own `SolarThermalCollector`, `PhotovoltaicSystem` and `EnergyStorageSystem`: an instance of a subclass is a `TypeError`. All three also take the required keywords `site` (an `enex_analysis.solar_site.Site(latitude, longitude, utc_offset_h)`) and `start_time` (the local standard time of second 0, which must be local standard midnight since every schedule counts the hour of day from second 0; another time of day raises `ValueError`. A string must be in one of the forms below, read with the package's own grammar; a `numpy.datetime64` of any unit is read exactly, a multiplied one such as `15m` included, although pandas rejects a multiplied unit (in the finest resolution that keeps it exact, so `2262-04-12` in `1000ns` is read in microseconds). Leave the devices at TMHP's default clock: TMHP reads a device's own `start_time` with pandas, so a multiplied unit there is TMHP's error), with no default: the collector and the PV array transpose the irradiance onto their own plane with the sun position of each step. Leaving one out is Python's own `TypeError` for a missing keyword argument; passing `None` raises `MissingSolarClockError` (a `TypeError`) at construction. A `site` or `start_time` that is given is checked before that: a `site` other than `None` that is not a `Site` is a `TypeError`, and a `start_time` that is not a calendar time at local standard midnight, or a timezone-aware one given without `site` (its local standard time needs the site's offset), is a `ValueError`.

The `start_time` string forms (`enex_analysis.solar_site.START_TIME_FORMS`):

- date: `YYYY-MM-DD`, `YYYYMMDD`, `YYYY/MM/DD`, `YYYY.MM.DD`, `D.M.YYYY` (a day and month of one or two digits), `21 Jun 2026`, `21-Jun-2026` or `June 21, 2026`, with a four-digit year, English month names (full or three-letter, any case), an optional ordinal day (`21st`) and an optional leading weekday, which must fit the date; `YYYY` or `YYYY-MM` alone is the first day;
- time (optional, before or after the date, joined by a space or `, `; none is 00:00): a 24-hour `HH:MM[:SS[.f]]` or `HHMM[SS[.f]]`, whose fraction `f` has 1 to 9 digits after `.` or `,`, or a 12-hour `h[:MM[:SS]] AM`/`PM`; `T` joins only an ISO date (`YYYY-MM-DD` or `YYYYMMDD`) to a 24-hour time;
- zone (optional, right after the time): `Z`, `UTC` or `GMT`, any case, or a signed offset `±HH:MM`, `±HHMM` or `±HH`.

Any other string raises a `ValueError` that shows it and lists the forms. It adds a reason only where the reason is certain: an empty string; a string in a form whose fields do not hold (a date not in the calendar; an hour out of 0–23, or 1–12 on a 12-hour clock, a minute or a second out of 0–59, each named; more than nine fraction digits; an offset hour out of 0–23 or minute out of 0–59; a weekday or ordinal suffix that does not fit the date; nanoseconds outside 1677–2262); or a whole string of one of four common mistakes, each a form with one part changed: a slashed date that is not year first (`06/21/2026`, perhaps with a time and zone), a time written with colons or AM/PM and no date (`"00:00"`), a date and a zone with no time (`"2026-06-21 -03:00"`) and a date and time whose zone is `Z`, `UTC` or `GMT` followed by an offset (`"2026-06-21 00:00 UTC+03:00"`, whose sign is ambiguous). Any other rejected string gets only the list of forms.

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

`enex_analysis.solar_assisted_gas_boiler.SolarAssistedGasBoiler` is a thin subclass of `GasBoilerTank` (one physical implementation) that takes a TMHP `SolarThermalCollector` as `stc`, its operating windows as `preheat_schedule` (default `None`: the collector's `preheat_start_hour`–`preheat_end_hour` in the mains-preheat mode, read as TMHP's ordered half-open interval `start <= hour < end` that does not run over midnight (at the resolution of every enex window: each edge rounded separately to the nearest microsecond; a breakpoint splits a step only when, as a float comparison, it lies more than `BREAKPOINT_TOL_S` = 1 µs after the step start, before the step end and after the previous kept breakpoint; each piece takes the window's value at its midpoint; enex compares the midpoint in seconds with the hours as Python floats and TMHP's `is_preheat_on` compares the midpoint hour with the hours as stored, so the two can differ, in either direction, near an edge or with NumPy hours of lower precision), the controller alone in the tank loop; an explicit window whose start is after its end runs over midnight), default irradiance schedules `I_DN_schedule` and `I_dH_schedule`, and, with a collector, the required `site` and `start_time`.

#### Main result columns

Temperatures are in °C, flows in m³/s, powers, heat and exergy rates in W:

- State and flows: `T_tank_w`, `tank_level`, `T_mix_w_out`, `dV_mix_w_out_req`, `dV_mix_w_out`, `dV_tank_w_out`, `dV_tank_w_in`, `dV_mix_sup_w_in`.
- Unmet service: `dV_mix_w_out_unmet` and `Q_mix_w_out_unmet` (heat short of the set point relative to the mains, including water delivered below the set point).
- Energy: the heat source (`E_heater` or `E_NG`, `Q_comb_w`, `Q_exh`), `Q_tank_loss`, `Q_sub_tank`, `E_sub`, `E_tot`.
- Exergy: `X_tank_w_in`, `X_tank_w_out`, `X_mix_sup_w_in`, `X_mix_w_out`, `X_tank_loss`, `Xst_tank` (change of the tank's exergy inventory), the destructions `Xc_tank` and `Xc_mix`, `X_tot` and the efficiency `X_eff_sys`. The exergy of heat (tank loss, burner heat `X_comb_w`, exhaust `X_exh`, collector loss `X_l_stc`) is `Q (T - T0)/T_K`, its offset from the dead state the difference of the two Celsius temperatures, so it keeps its digits and its sign near the dead state.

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

Main result columns: `E_NG`, `Q_w_comb_out`, `Q_exh`, `Q_w_serv` [W]; `X_NG = 0.93 E_NG`, `X_exh`, `X_w_serv`, `X_c_comb`, `X_c_mix`, `X_c_tot` [W] and `X_eff` [-].

---

### StratifiedTankTDMA

`enex_analysis.tank_stratification_model.StratifiedTankTDMA`: a one-dimensional stratified tank of `N` nodes (node 1, array index 0, at the top) advanced by backward Euler; buoyant mixing enters through an effective conductivity. It is a standalone model: no other model of the package uses it, and the package root does not export it, so import it from its module.

- Constructor: `StratifiedTankTDMA(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o, C_d_mix)` (height, node count, inner radius [m], shell and insulation thickness [m] and conductivity [W/(m·K)], inner and outer film coefficients [W/(m²·K)], mixing coefficient [-]).
- `update_tank_temp(T, dt, T_in, dV_use, T_amb, T0, heater_node=None, heater_capacity=None, loop_outlet_node=None, loop_inlet_node=None, dV_loop=0.0, Q_loop=0.0)` returns the node temperatures [K] after one step `dt` [s]. Node numbers are 1-based. Draw water leaves the top node and mains water enters the bottom node; an external loop leaves at `loop_outlet_node` and returns `Q_loop` [W] warmer at `loop_inlet_node`.
- The node system is solved by `enex_analysis.tdma.solve_tridiagonal_with_entry` (Thomas, with Sherman–Morrison for a loop coefficient outside the band). The solver accepts only strictly row diagonally dominant systems, which the tank's matrices are; a step whose rounded coefficients lose that property at extreme inputs raises `ValueError` instead of solving.

---

### Heat-pump boilers

The air-, ground- and water-source heat-pump boilers (`AirSourceHeatPumpBoiler`, `GroundSourceHeatPumpBoiler`, `WaterSourceHeatPumpBoiler` and their PV and collector variants) are TMHP models, documented under `enex_analysis.tmhp` in the API reference. This guide does not repeat their inputs.

---

### AirSourceHeatPump_cooling

A steady-state air-source heat pump in cooling mode (`enex_analysis.enex_engine`), using the empirical COP correlation `tmhp.cop.calc_ASHP_cooling_COP`.

Temperature inputs stay in °C. The air-outlet and refrigerant temperatures are derived from the approach offsets (`dT_*`) on every `system_update()` call, and Kelvin values are stored separately in `*_K` attributes (`T0_K`, `T_a_int_out_K`, ...). Repeated calls on one instance therefore give the same result, and changing `T0` updates every derived temperature. The kelvin value of a derived temperature (outlet or refrigerant) is not the stored Celsius value plus 273.15 but the exact sum of its input, its signed approach offset and 273.15, rounded once: the stored Celsius value is rounded to its spacing (5.7e-14 K near -273.15 °C), a large part of a kelvin value near absolute zero (cooling a room at -273.1499999999675 °C with a 3.3e-18 K refrigerant offset stored the refrigerant at the room temperature, admitted a COP above the true Carnot COP and returned `X_eff = 1.0000000114`).

Every scalar input is converted to a Python `float` when `system_update()` starts (NumPy `float16`, `float32`, `float64` and integers are accepted and give the result of the equal Python float; `bool`, `None`, strings, complex numbers, arrays and NumPy `timedelta64` or `datetime64` raise `TypeError`; an integer beyond the float64 range such as `10**400` raises `ValueError` naming the attribute). A duration is not a number of any unit: `timedelta64(500, "ns")` used to run as 500 seconds or fail without the input name. The refrigerant temperature lift is the exact sum of the inputs (`T_a_room - T0` and the two refrigerant offsets), so a lift of 1e-15 K is still a lift, a lift remains where the stored Celsius refrigerant temperatures are equal (two 8191 K refrigerant offsets at `T0 = T_a_room = 1e20` °C store one temperature, for a lift of 16382 K), and a lift of exactly 0 raises `ValueError`. The Carnot COP is taken from this lift, so a stored difference smaller than the lift no longer admits a COP above the Carnot COP (offsets of 8191 K and 24575 K at those temperatures used to run cooling at a COP of 4.58e15 above the true Carnot COP of 3.05e15). After the conversion every scalar input must be finite: NaN or infinity raises `ValueError` naming the attribute, before the Off branch (`simulate_ashp_step` returns it as an `Error` row). An infinite outdoor temperature used to return an Off row with NaN exergy, and an infinite load a Cooling row with infinite electricity and zero indoor flow, both as successes. The one exception is `COP_ref`, which the COP guard checks only when the unit runs: Off never evaluates the COP correlation, so it neither uses nor checks `COP_ref`, and in operation a NaN, infinite, zero or negative `COP_ref` raises a `ValueError` that names it. The rated capacity `Q_r_max` must be positive, Off included (`ValueError` otherwise); a negative capacity used to be clamped to the part-load floor of 0.2 without an error (cooling COP 2.69, heating COP 3.77).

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
| `COP_ref` | float | - | 4 | Reference COP at standard conditions |

All offsets must be positive, and each refrigerant offset must exceed the matching air offset.

#### Output Attributes

**Energy-related:**
- `COP`: Calculated COP [-]
- `E_cmp`: Compressor power [W]
- `E_fan_int`, `E_fan_ext`: Internal and external fan power [W]
- `E_tot`: Total electric input `E_fan_int + E_cmp + E_fan_ext` [W]
- `Q_r_ext`: Heat rejected by the refrigerant at the external unit [W]
- `Q_a_int`: Net heat removed from room air, `Q_r_int - E_fan_int` [W]; the indoor fan's power heats the room air
- `Q_a_ext`: Heat given to outdoor air, `Q_r_ext + E_fan_ext` [W]
- `dV_int`, `dV_ext`: Air flow rates [m³/s], solved so that each air stream's enthalpy change equals coil heat plus fan power
- `COP_sys`: `Q_r_int / E_tot` [-]
- `hp_is_on`: `False` in the Off state

**Exergy-related:**
- `X_a_int_in`, `X_a_int_out`, `X_a_ext_in`, `X_a_ext_out`: Air-stream exergy [W]
- `X_r_int`, `X_r_ext`: Exergy carried by the refrigerant heat at the internal and external coils [W]
- `X_c_int`, `X_c_r`, `X_c_ext`: Exergy destroyed in the internal unit, refrigerant loop and external unit [W]
- `X_c_exh`: Exergy of the external exhaust air, destroyed as it mixes with the environment [W]; the outdoor inlet air is at the dead state, so it is the exergy the outdoor air gains in the coil, `X_out_ext`
- `X_in`, `X_out`, `X_c`: Input (electric power), product (the exergy the room air gains in the coil, `X_out_int`) and total destruction `X_in - X_out` [W]; `X_c = X_c_int + X_c_r + X_c_ext + X_c_exh`
- `X_eff`: Exergy efficiency `X_out / X_in` [-]

`exergy_balance` has the entries internal unit, refrigerant loop, external unit and exhaust air mixing. Inlet air is listed under `in`, and every entry closes as `in - con - out = 0`. The change of an air stream is computed directly from the offset of its flow balance, not as the difference of its two flow exergies, so an entry the air passes through closes only up to rounding, with no bound in terms of the spacing of those flow exergies. The largest residual observed was 9.1e-13 W over both modes at outdoor air of -15, -5, 0, 2, 7, 15, 20, 25, 32, 35 and 40 °C, room air of 18, 20, 22 and 26 °C and 100, 1000, 3000, 6000, 12000 and 20000 W (494 runs), and 1.8e-12 W over both modes at outdoor air of -15 to 40 °C and room air of 18 to 26 °C in 1 K steps at 20000 W (882 runs); that is up to 18 spacings of the larger flow exergy. In the `T0 = 1e20` °C cooling case below the internal unit is off by -256 W, two spacings of its 9.3e17 W streams.

**Off and errors:**
- `Q_r_int = 0` is Off: the heat pump is not evaluated and every operating output (power, flow, `COP`, `COP_sys`, `X_eff` and exergy) is 0 (never NaN). The inputs, the unused `COP_ref` included (an assigned NaN stays NaN), and the derived temperatures keep their values. A negative `Q_r_int` raises `ValueError`.
- A derived temperature of finite inputs (indoor and outdoor outlet air, refrigerant temperatures and their Kelvin values) that overflows float64 raises a `ValueError` naming it and its inputs, Off included (cooling Off at `T0 = 1e308` °C, `dT_a_ext = 9e307`, `dT_r_ext = 1e308` used to return an Off row with infinite outlet and refrigerant temperatures). In operation, the air exergy is computed as `c_a*rho_a*dV*T0_K*(x - log1p(x))` with `x = (T - T0)/T0_K`, where `T - T0` is formed from the inputs: `T_a_room - T0` for the indoor inlet, 0 for the outdoor inlet, the exact sum of `T_a_room - T0` and the signed `dT_a_int` for the indoor outlet and the signed `dT_a_ext` for the outdoor outlet (the stored outlet is rounded to the spacing of its Celsius temperature). It is evaluated that way for `x > 0.5`; for `-0.5 < x <= 0.5`, where `x - log1p(x)` cancels, `(T - T0)**2/T0_K` is multiplied by the series of `(x - log1p(x))/x**2` (the indoor outlet 10 K below `T0 = T_a_room = 1e20` °C is 0 W by `x - log1p(x)`; the value is 2.95e-16 W). For `x <= -0.5`, where `1 + x` loses digits of the ratio `T_K/T0_K`, it is computed from the logarithm of the ratio itself, `x - ln(T_K/T0_K)` (cooling at `T0 = 2e17` °C and `Q_r_int = 1e-13` W used to return `X_eff = 1.794`; the value is 0.8404). Each form is first evaluated per unit `c_a*rho_a*dV`, as `(T - T0) - T0_K*log1p(x)`, `(T - T0)**2*S(x)/T0_K` (`S` the series) and `(T - T0) - T0_K*ln(T_K/T0_K)`, and its product with `c_a`, `rho_a` and `dV` is the exact value rounded once (the series form includes the square and the division by `T0_K` in that product), so it underflows or overflows only with its value. Multiplied out from the left, `c_a*rho_a*dV*T0_K` could turn subnormal before the large factor scaled its error up: cooling room air at 1e281 °C against a dead state 5.7e-14 K above absolute zero had `c_a*rho_a*dV*T0_K = 1.13e-319` and an outdoor outlet exergy of 3.97367e-25 W instead of 3.97360e-25 W (1.7e-5 relative). A per-unit-flow value past float64 whose product is not (1.2e311 K for 20 °C room air at `T0 = 1.7e308` °C) is formed scaled by 2**-64 and scaled back in the product, and the logarithm of a ratio below the smallest normal float64 is taken as `ln T_K - ln T0_K` (room air 5.7e-14 K above absolute zero against `T0 = 1e308` °C has a ratio of 5.7e-322 with two significant digits, and its logarithm put both indoor flow exergies 6.2e-7 off). Where `x` passes float64, `ln(1 + x)` is taken as the same value `ln T_K - ln T0_K` (cooling 4e302 °C room air against a dead state 5.7e-14 K above absolute zero has `x = inf` and finite flow exergies; such a run used to fail). An exergy whose product overflows raises a `ValueError` naming the stream, its flow, its temperatures and `x` (cooling at `T_a_room = 1e306` °C, `dT_r_int = 1e306` K and `COP_ref = 2e304` used to run at COP 0.7626 with both indoor air exergies inf and `X_c_int`, `X_c` and `X_eff` NaN, and published the exergy balance). The exergy an air stream gains in a coil (indoor `X_out_int`, which is `X_out`, and outdoor `X_out_ext`, which is `X_c_exh`) is computed from the inlet temperature and the temperature change of the air flow balance, not as the difference of its two flow exergies: `c_a*rho_a*dV*(D - T0_K*ln(1 + r))` with `r = D/T_in_K` and `D` the offset that set the flow with its direction (cooling: indoor `-dT_a_int`, outdoor `+dT_a_ext`; heating: indoor `+dT_a_int`, outdoor `-dT_a_ext`). The stored outlet is rounded to the float64 spacing of the Celsius temperature and can differ from `D`: at `T0 = 1e24` °C and `Q_r_int = 1e-20` W, cooling by `dT_a_int = 1.8e-15` K stores an outlet 3.55e-15 K below the inlet, and the change taken from the stored outlet gave `X_out = 66.79` W, `X_eff = 1.617` and `X_c = -25.49` W instead of 33.84 W, 0.819 and +7.46 W (cooling by 1e-15 K gave 0 W instead of 32.68 W). For `r <= 0.5` the change is evaluated as `D*(T_in - T0)/T_in_K + T0_K*g(r)` with `g(r) = r - ln(1 + r) >= 0`, `g` from its series for `-0.5 < r <= 0.5` and as `r - ln(T_out_K/T_in_K)` of the stored outlet for `r <= -0.5`, where `1 + r` loses the digits of the ratio; for `r > 0.5` as `D - T0_K*log1p(r)`, with the same value `ln T_out_K - ln T_in_K` for `log1p(r)` where `r` passes float64 (heating room air 5.7e-14 K above absolute zero by 1e300 K has `r = 1.76e313`, which overflows, and a logarithm of 721.27; such a run used to fail). Each term is the exact product and quotient with `c_a*rho_a*dV` rounded once (the first term `c_a*rho_a*dV*D*(T_in - T0)/T_in_K`, the series term `c_a*rho_a*dV*T0_K*D**2*S(r)/T_in_K**2`), so it underflows or overflows only with its value. Per unit flow the series term `D**2*S(r)/T0_K` can be subnormal (2.45e-309 K for cooling by 0.07 K at `T0 = T_a_room = 1e306` °C: `S(r)` of about 0.5 times the squared quotient `D**2/T0_K` = 4.9e-309 K), and formed first it was off by that spacing (3.1e-16 relative). Where a term overflows although the change may not, the two terms are added scaled by 2**-64, and `D - T0_K*log1p(r)` is formed with the same scale where it passes float64. A ratio or quotient formed first put the first term off as well (cooling at `T0 = 3e306` °C, `T_a_room = 1e306` °C, `COP_ref = 4e304`, `Q_r_int = 1e-36` W and `dT_a_int = 2.6e-18` K rounded `r` to a subnormal, made the first term 9.88e-18 K instead of 5.2e-18 K and returned `X_eff = 1.840` instead of 0.9685). The outdoor inlet is the dead state, so the first term is 0 there and the exhaust destruction is never negative (cooling by 4.9e-16 K at `T0 = 0` °C gave -2.41e-41 W instead of +1.07e-43 W). Each flow exergy can be far larger than the change: cooling at `T0 = 1e20` °C, `Q_r_int = 1e-16` W and `dT_a_int = 7*2**-44` K carries about 9.3e17 W in each stream, whose float64 spacing is 128 W, and used to return `X_out = 128` W, `X_eff = 3.099` and `X_c = -86.7` W instead of 31.98 W, 0.774 and 9.32 W. Against 100-digit values of the inlet, offset and dead state taken as exact, the largest error in units of `eps*max(|T_in - T0|, |T_out - T0|, |D|)` was 0.21, 0.43 and 1.18 for ordinary inputs, inlets within 1 K of the dead state and changes across it (1.64, 1.71 and 2.01 for `D - T0_K*log1p(r)`), similar to that form far from the dead state (0.34 against 0.40) and the same for air near 0 K, where both take the ratio of the same outlet kelvin value. The flow exergies `X_a_*` are those of the stored temperatures, with their offsets from the dead state formed from the inputs as above. The exergy carried by the refrigerant heat, `X_r_*`, is `Q*(T_r - T0)/T_r_K`, its offset formed from the inputs (the signed `dT_r_ext` outdoors, the exact sum of `T_a_room - T0` and the signed `dT_r_int` indoors) and the product and quotient are rounded once from their exact value like the first term. Taken as `1 - T0_K/T_r_K` of the stored kelvin temperatures, cooling at `T0 = 1e40` °C, `Q_r_int = 1e-16` W, `dT_a_ext = 1e20` K and `dT_r_ext = 2e20` K stored `T_r_ext_K` equal to `T0_K` and returned `X_r_ext = 0` instead of 82.6 W and an outdoor unit destruction of -20.62 W instead of +61.98 W; at `T0 = T_a_room = 0` °C with 2e-15 K refrigerant offsets both modes returned an indoor unit destruction of -1.83e-68 W instead of +5.49e-68 W. A change that is not finite raises a `ValueError` naming the stream, the inlet, offset and outlet, the dead state, `r`, the form and the flow. The operating outputs, refrigerant and air exergies, component exergy terms and `X_eff` must all be finite before any exergy result is published; otherwise a `ValueError` names the first that is not and its formula, and the run holds no exergy result (no refrigerant exergy `X_r_*`, air exergy `X_a_*`, component term, `X_eff` or `exergy_balance`). The derived temperatures and operating outputs of that run remain.
- Guaranteed range: in operation `Q_r_int`, the compressor power `E_cmp = Q_r_int / COP` and an outdoor coil heat `Q_r_ext` that is not exactly 0 must be at least the smallest normal float64, 2.2250738585072014e-308 W. Below it a float64 keeps fewer significant digits the smaller it is (one at 5e-324), so the air-flow balance cannot be held to its relative bound and the exergy terms lose that precision as well; such a power raises a `ValueError` naming it, its value and the inputs (cooling at `T0 = 1e24` °C and `Q_r_int = 5e-324` W carried 1.477 times the load in the indoor air, both rounded to the same watts, and returned `X_eff = 1.220`; heating at 4.4e-323 W returned 1.5; cooling at `T_a_room = 2e-20`, `dT_r_int = 1e-20`, `dT_a_int = 5e-21`, `T0 = 1e-20`, `dT_r_ext = 1e-20`, `dT_a_ext = 5e-21` °C or K, `COP_ref = 1e20` and `Q_r_int = 1e-305` W, at a COP of 1.59e20, is rejected for its compressor power of 0 W). Heating at `COP = 1`, whose `Q_r_ext` is exactly 0, is accepted. The compressor power is therefore always positive, and the denominator of `COP_sys` is never 0. With normal powers an exergy term (for example `X_r_*` of a tiny refrigerant offset) can still be subnormal; its error is then a few subnormal spacings in absolute terms, not a relative one.
- A non-physical COP from the correlation raises `ValueError` naming the reason and the inputs. Cooling and heating share the guard: a correlation that overflows float64 (heating at `T0 = 1e200` °C is a `ValueError` with the inputs, not an `OverflowError`; `simulate_ashp_step` returns it as an `Error` row), a finite cooling `COP_ref` that is not positive in operation (rejected by name before the correlation uses it; room -15 °C, outdoor 0 °C, 6000 W and `COP_ref = -0.5` used to give COP 3.18, the negative temperature factor cancelling the sign), a vanishing correlation denominator (non-finite COP, e.g. 10 °C room air and -38 °C outdoor air in cooling), cooling COP <= 0, no refrigerant temperature lift (`T_r_ext - T_r_int <= 0` in cooling, so the Carnot COP is undefined; for a running cooling unit `T0 <= T_a_room - dT_r_int - dT_r_ext`, outdoor air at or below -10 °C with 20 °C room air and the default offsets, while 15 °C room air still computes COP 8.03 at -10 °C and 25 °C room air has no lift at -9.9 °C), or a COP above the Carnot COP between the refrigerant temperatures. A COP at or below the exact Carnot COP of the inputs is accepted (equal to it is a reversible refrigerant loop): the lift and the indoor refrigerant's kelvin value are exact sums of the inputs (and the float64 value of 273.15), and `COP*lift > T_r_int_K` is decided on exact rationals without rounding. Compared with the rounded quotient `T_r_int_K/lift`, a subnormal limit rounded above its value: cooling a room at -273.1499999999999 °C against `T0 = 1.7e308` °C ran at a COP of 3.36e-322, 0.48% above the exact limit 3.3437e-322, with `X_eff = 1.00476`, and a COP of 5e-324, 95% above a limit of 2.53e-324, destroyed -0.95 times the electric input in the refrigerant loop. The message gives the COP and the limit as float64 values. At or below the exact Carnot COP the efficiency is at most 1 in exact arithmetic at the exact flow (below 1 where the fans and coils lose exergy). The flow can differ from the exact one by what the indoor air-flow balance admits, so rounding can put `X_eff` above 1 and `X_c` below 0. The bound follows from the Carnot COP. In exact arithmetic at the model's flow, fan powers and COP the indoor air carries at most `Q_r_int - E_fan_int + t` in cooling and `Q_r_int + E_fan_int + t` in heating (`t` the exact residual of the balance). The air stays between its inlet and the indoor refrigerant temperature and the outdoor refrigerant lies beyond the dead state (the input checks `dT_r_int > dT_a_int` and `dT_r_ext > 0` and the positive kelvin values ensure it), so the air gains at most `1/COP_Carnot = lift/T_r_int_K` of exergy per unit heat, and `X_in >= Q_r_int/COP + E_fan_int >= Q_r_int/COP_Carnot + E_fan_int`. The fan heat cancels (heating needs `COP_Carnot >= 1`, which `COP >= 1` gives), so `X_out - X_in <= t/COP_Carnot`, that is `X_eff <= 1 + t/Q_r_int` and `-X_c <= (t/Q_r_int)*X_in`. Nothing is divided by `Q_a_int`, so the bound holds where the fan heat cancels the load (cooling at `Q_r_int = 200` W and `dT_a_int = 1e-17` K: `E_fan_int = 200` W, `Q_a_int = 0`). The flow solver holds the residual as evaluated in float64 to the tolerance `tol = 16*eps*(Q_r_int + E_fan_int + c_a*rho_a*dT_a_int*dV_int)` (its float value; where the sum overflows float64, each of the three terms is multiplied by `16*eps` before adding); the exact residual can exceed it by the roundings of that evaluation (the three products of the carried heat, the subtractions of `Q_a_int` and of the residual), so `t <= 1.126*tol + 2**-1072` W, also with the scaled terms (heating `Q_r_int = 1e308` W has `tol` 7.1e293 W). With fan power below the load in cooling, `tol/Q_r_int` is about `64*u` = 7.1e-15 (`u = 2**-53`). The model's own roundings (the inlet and dead-state kelvin values, the two terms of `X_out` and their sum, the compressor power, the additions of `X_in` and the quotient) come on top; their size is not derived and is stated as observed only: they put `X_eff` at most about `3.73*u` (absolute) from the exact efficiency.  So a stored `X_eff` or `X_c` can exceed the bound at the actual `t` by a rounding (about `2.6*u` at most observed), and none exceeded the bound with `t` replaced by its upper bound above. The largest observed excess `X_eff - 1` was 32 spacings in cooling, both with a subnormal flow (at `T0 = 3e25` °C and `T_a_room = 1e25` °C, `Q_r_int = 2.26e-306` W flows 1.07e-308 m3/s at 32 spacings and `Q_r_int = 2.5e-307` W flows 7.9e-310 m3/s at 31) and with a normal one (`T0 = 1.92e28` °C, `T_a_room = 1.77e27` °C and `Q_r_int = 4.23e-308` W: 1.44e-306 m3/s at 32 spacings). One sample at ordinary temperatures reached 2 spacings, and heating 26. All 10,749 accepted runs of four near-Carnot cooling samples, a near-Carnot heating sample and a grid with fan heat close to the load were within the bound computed with the residual's upper bound. `X_eff` is not clipped to 1.
- Each air flow is the lowest flow in the fan catalog range `[0, maximum]` that satisfies the air-side energy balance, including a tangency where the balance holds at a single flow (a double root). The balance is accepted when its residual is within `tol(dV) = 16 * eps * (|Q_coil| + E_fan + c_a * rho_a * dT * dV)`, so the returned flow is the lowest flow at which the balance holds within `tol(dV)`. Near a tangency this can be a breakpoint where the exact fitted polynomial has no root, by at most that residual (about 1e-12 W at a few hundred watts: loads constructed 32 ulp above the exact affinity-segment maximum were 4.5e-13 to 9.0e-13 W short, and the solver returned the breakpoint although the exact fitted curve has no root there). The fan coefficients differ by about 1e-9 between platforms, so exact root existence at a tangency is not a stable property; a miss of 1e-9 of the terms is rejected. The root inside a bracket is found with a relative-only tolerance (`rtol = 4 * eps`, absolute `xtol` the smallest positive normal float), so an ordinary root meets the same bound `|r(dV)| <= tol(dV)` (with the old absolute `xtol = 1e-15` the default heating case at 100 W had an indoor residual of 2.885e-12 W against the bound 7.1e-13 W, and a 1e-12 W load got zero flow instead of the balancing 8.1e-17 m3/s). A root that still exceeds the bound is bisected within its bracket until it meets it, and `ValueError` is raised if no flow there does. When the terms add past 1.8e308 W, each is multiplied by `16 * eps` (a power of two, so exactly) before they are added, and the bound does not become inf: cooling at `COP_ref = 4.2e-305` with `dT_a_ext = 1e304` and `dT_r_ext = 1.1e304` used to accept 5 m3/s 1.07e308 W short of the 1.686e308 W outdoor heat (the correctly scaled bound is 8.18e293 W) and is now the `ValueError` of a load no catalog flow carries. A residual whose carried heat `c_a * rho_a * dT * dV` overflows is +inf; it only marks a bracket end where the air carries more than the coil heat, and that end is bisected to a finite residual before Brent's method (offsets of 4e304 and 4.4e304 K give 3.4237 m3/s instead of 0.8 m3/s, 6e304 and 6.6e304 K give 2.2825 m3/s). With the coil heat near the float64 maximum the carried heat can overflow right next to the root, and the bisection can reach adjacent floats with no finite upper end; that is a `ValueError` even when the residual at the lower float is within the bound (cooling at `Q_r_int = Q_r_max = 500` W, `COP_ref = 2.45314392900419e-306`, `dT_a_ext = 3e304` K and `dT_r_ext = 3.3e304` K: 1.7977e308 W of outdoor coil heat, a residual of -2.0e292 W at 4.867345273259054 m3/s within the 1.3e294 W bound, inf at the next float). A residual or bound that is not finite is never taken as a balance. For ordinary loads, whose terms and bound are finite, the arithmetic is unchanged. A NaN or infinite coil heat or air temperature change raises `ValueError`.
- `system_update()` first removes every result of an earlier run (the derived temperatures and their Kelvin values, `hp_is_on`, the operating outputs, the exergy terms, `X_eff` and `exergy_balance`), in heating as in cooling. A run that fails therefore holds only what it derived from the current inputs, with no `X_eff` and no `exergy_balance`. A cooling unit run once and then rerun at `T0 = 1e20` °C, `COP_ref = 0.01` and `Q_r_int = 1e-18` W used to fail in the air exergy and keep the first run's `X_eff = 0.166` and `X_a_int_in = 143` W beside its own `COP = 6.05e-21` (that input now runs, its air exergy taken from the temperature ratio).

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
- A heating COP below 1 or above the Carnot COP raises `ValueError`. For example, the correlation gives COP -0.38 at -20 °C and 20 kW.
- `COP = 1` is accepted: all compressor work becomes indoor heat (`E_cmp = Q_r_int`), the outdoor coil carries no heat (`Q_r_ext = 0`), and the outdoor unit runs with zero air flow and fan power. The correlation gives this at -35 °C and `Q_r_int = 7829.0179185593` W.

---

### GroundSourceHeatPumpEmpirical

A combined cooling and heating ground-source heat pump. `enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical` **is** `tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`; enex only re-exports it.

- COP: the EnergyPlus WaterToAir EquationFit correlation.
- Soil response: pygfunction g-functions with temporal superposition.
- Inputs: the dataclass fields (borehole, pipe, grout and soil properties, `T_g` [°C], `dV_f` [L/min], rated capacities, `E_pmp`, `dt_hours`, `sim_hours`), plus `Q_r_iu` [W] (positive cooling, negative heating, 0 Off) and `T0` [°C] set before each `system_update()` call.
- Construction: give the arguments after `sim_hours` (`gfunc_boundary_condition`, `Q_r_iu`, `T0`, `T_a_room`) by keyword, e.g. `GroundSourceHeatPumpEmpirical(sim_hours=24, Q_r_iu=-8000.0, T0=2.0)`. The pinned TMHP inserted the string field `gfunc_boundary_condition` before `Q_r_iu` and `T0`, so a load passed by position lands in that field and construction stops with `AttributeError`.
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
| `dt` | float | s | 10 | Time step |

Scalar inputs are converted to Python `float` when `system_update()` starts (non-real values raise `TypeError`). Every scalar input must then be finite, `E_heater` and `dt` positive, and `T0`, `T_mr`, `T_init` and `T_a_room` above absolute zero (`ValueError` naming the attribute; `dt = inf` used to return a history of NaN times and `T0 = -280` °C a negative exergy destruction). The properties `c`, `rho` and `k` and the dimensions `D`, `H` and `W` must be positive and the emissivities `epsilon_hs` and `epsilon_rs` must lie in [0, 1], checked before any conductance is derived (`ValueError` naming the attribute; `k = -0.05` used to give a negative entropy generation, `D = 0` a `ZeroDivisionError`, `epsilon_hs = -0.1` an `OverflowError`, and negative `rho` or `c` and `epsilon_rs = 1.5` returned a success). A derived quantity of the balance that is not a finite positive float64 (`C = c*rho`, `A`, `V`, `K_cond = k/(D/2)`, `C*V/dt`, `A*K_cond`) raises a `ValueError` naming it and its inputs before the march (`k = 1e308`, `c = 1e308` and `dt = 5e-324` used to overflow to inf without an exception, and Brent's method reported only a NaN at its bracket point). A finite input that makes Python raise instead of returning inf is a `ValueError` too: `D = 5e-324` divides by zero (the message lists the inputs), and a fourth power that overflows names the value it belongs to, `Q_rad_rs` before the first step at `T0 = 1e100` °C and `Q_rad_hs` of the step whose surface reaches 6.41e80 K (`epsilon_hs = 1e-300` or 0 with `E_heater = 1e84` W), reported like a value that is inf (the message used to say only that the inputs are beyond what float64 can represent). A coefficient can be finite while a term of the balance is not, so every evaluation of the surface balance (at the ends of the surface bracket, while the bracket is widened and at every point of Brent's method) checks the storage term `C*V/dt * T_hb`, the conduction term `A*K_cond * T_hs`, their sum with `E_heater`, the body temperature, the conduction heat, the convection heat, the net radiation and the residual. The first that is not finite raises a `ValueError` naming the step, the trial surface temperature and which evaluation it was, the term, its factors and its inputs, so Brent's method never receives a NaN (`dt = 1e-302` s: `C*V/dt = 1.56e306` W/K times 293.15 K; `k = 1e303` W/mK: `A*K_cond = 6.4e305` W/K times 294.15 K; `W = 1e306` m with `k = c = 1e-5` and `T_init = T_mr = 100` °C: the convection heat at the 374.15 K upper end; all used to end in Brent's "function value ... is NaN"). The steady surface balance after each step is checked the same way. A `dt` whose timestamp `(k + 1) * dt` overflows (`dt = 1e308` used to succeed with `time = inf`) raises `ValueError` before that step runs. Every value a step stores (temperatures, energy, entropy and exergy rates, gross radiation included) must be finite before its sample is appended; otherwise a `ValueError` names the step, the value, its formula and the temperatures at the end of the step, and the step's sample enters no history (`c = 1e304`, `D = 1` m, `dt = 1e307` s multiplied `C*V` by the temperature change first, so `Q_st` was inf while the storage power is 346.42 W; `W = 2e306` m with `E_heater = 2e306` W, `T_mr = 20` °C, `k = 1e-4` W/mK, `c = 0.01` J/kgK and `dt = 3600` s has an infinite gross radiation `Q_rad_hs`, while with the other inputs at their defaults `C*V/dt` overflows first; both used to succeed with infinite rates in the history, the second with `X_eff = nan`). `X_eff` must be finite as well before the march returns. So a sample, timestamp included, is appended to every history only when its step is complete, and the histories always have equal lengths. A run first removes every result of an earlier run (histories, step values, `X_eff`, the balance dictionaries and derived quantities), so a run that fails holds no result of an earlier run and no `X_eff` or balance (a failed second run used to keep the `X_eff` of the first beside its own empty histories). What it keeps is its own: the complete histories, the step values and the temperatures `T_hb`, `T_hs`, `T_hb_old` and `T_hb_next` of its last complete step (when none completed, no step value and `T_hb = T_hs = T_init` in K), and the derived quantities. Two of them are not those of the last complete step: `h_cp` is the coefficient of the step that was attempted (1.8106 W/m²K for the fifth step of `W = 2.18e305` m, `T0 = -270` °C, `T_mr = T_a_room = T_init = 34` °C, `E_heater = 6e306` W, `c = 0.0437`, `k = 1.06e-3` and `dt = 1` s, where the fourth step used 1.7554 W/m²K), and the room radiation `Q_rad_rs` and `S_rad_rs`, computed once before the march, stay as computed (`Q_rad_rs = inf` for the 2e306 m plate). The heat balance, in each step and in the steady test, uses the net radiation exchange with the room surfaces, `A*eps_hs*eps_rs*sigma*(T_mr**4 - T_hs**4)`, evaluated as `(T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2)`, so the temperatures and `Q_st`, `Q_cond` and `Q_conv` do not depend on the exergy reference `T0`; only the reported gross radiation `Q_rad_rs` and `Q_rad_hs` and the entropy and exergy terms do. The difference of the gross terms against `T0` did: at `T0 = 1e6` °C each is about 9e16 W with a 16 W float64 spacing, the march solved another balance (surface 344.137 K instead of 344.381 K) and the steady test cancelled to exactly 0 with 5.73 W missing. Steady state is decided from powers: the tolerances are fractions of `E_heater`, so their scale does not depend on `dt` (the old ones shrank or grew with it), while the powers of a step do (the first step stores 954.90 W at `dt = 1` s and 949.88 W at 10 s); the march ends when all three criteria hold at the end of a step: `|Q_st| <= 1e-6 * E_heater`, the body energy balance closes, `|E_heater - Q_st - Q_cond| <= 1e-7 * E_heater`, and the steady surface balance closes with the convection coefficient re-evaluated at the step's own surface temperature, `|E_heater - A*h(T_hs)*(T_hs - T_a_room) - A*eps_hs*eps_rs*sigma*(T_hs**4 - T_mr**4)| <= 1e-6 * E_heater` (the net radiation in the factored form above; `Q_rad_rs - Q_rad_hs` in exact arithmetic). Each step uses the coefficient of the previous surface temperature (`h_cp` is the one the final step used); `h(T_hs)` at the end of a step is the coefficient the next step uses, so the third criterion adds one correlation call per march, the coefficient after the final step, which no step uses (951 calls for the 950 steps of the defaults; the march without the third criterion made 950). The re-evaluation is needed because the TMHP correlation drops by 4.7 % where the Rayleigh number reaches 1e9 (a 315.4739649 K surface for the defaults, 3.502 to 3.338 W/m²K, bet-lab/TMHP#343): at `E_heater = 398.244777` W the step that crossed it balanced its ledger with the old coefficient and passed the old criteria, and the march stopped after 1196 steps 0.319 K below the steady state, with 5.86 W (1.47 %) of the input missing from the surface loss at the returned temperature. A light body (`c = 50` J/kgK, `D = 0.5` mm) with a long step also stores little power while the surface still moves; the storage test alone stopped it after 3 or 4 steps 0.35 to 1.7 mK from the steady state. Because of the same drop the steady surface loss is not monotone in the surface temperature: for the default heater, inputs of about 392.38 to 398.244 W have two steady states about 0.3 K apart, one on each side of the switch, and the march returns the one reached from `T_init` (at 395 W, surface 315.2968 K from 20 °C and 315.6164 K from 80 °C). The steady guarantee is residual-based: the three residuals are within their tolerances, not that the returned temperature is the steady state of the input. Near the jump an input within about the residual allowance (`1e-6 * E_heater`, about 0.4 mW at 400 W) outside the two-root interval can stop on the branch that has no steady state, with the body up to about 0.3 K from the unique steady temperature: 398.24443 W from 20 °C, 49 µW above the 398.244380742 W loss at the top of the lower branch, stops 0.319 K below it on the lower branch, and 392.38013 W from 80 °C, 54 µW below the 392.380184459 W loss at the bottom of the upper branch, stops 0.320 K above it on the upper branch. At the other switch (a 276.6965 K surface with a 240 K radiant wall) 147.667744 W and 143.580074 W stop 0.285 K and 0.281 K from it. This comes from the correlation's jump (bet-lab/TMHP#343) and is to be revisited with it. The old test, a body temperature change below 1e-8 relative per step, ended after one step at `dt = 1e-5` s with 955 W of 1000 W still stored, and the old balance allowance (`1000 * eps` times the size of the terms) grew with `C*V/dt` to 20.3 MW at `dt = 1e-13` s, where it accepted a frozen body with 955 W missing after 2 steps. The number of steps does depend on `dt`: a march that does not meet the three criteria within 10000 steps raises `RuntimeError` with the three residuals (the default heater already does at `dt = 0.5` s, while a step so short that `C*V/dt` overflows, such as `dt = 5e-324` s, is the `ValueError` of the derived quantities, and so does a step too short for float64 to move the body temperature, such as `dt = 1e-13` s, whose body balance misses 955 W at every step). The conduction heat is evaluated with the body temperature eliminated, `w*E_heater + C*V/dt*w * (T_hb_old - T_hs)` with `w = A*K_cond/(C*V/dt + A*K_cond)`, so one float64 spacing of the body temperature moves the body balance only through the stored power, by `C*V/dt * ulp(T_hb)`, which decreases as `dt` grows at that spacing. The conduction heat used to be `A*K_cond * (T_hb - T_hs)` of the rounded body temperature, whose `A*K_cond * ulp(T_hb)` (1.8e-9 W between 256 K and 512 K for the default body) does not depend on `dt` and exceeded the body tolerance below 18 mW: 1 mW solved at none of the 16 steps tried below, and at `k = 1.66e18` W/mK (or `k = 1.029e20` with room surfaces at -272 °C) the surface residual was negative at both ends of a bracket that holds its root. Those inputs now solve. Should the residual still be negative at both ends of a bracket, a `ValueError` names the step, both ends and both residuals before Brent's method, without claiming that there is no root. The two products of the conduction heat underflow only where their values are below the smallest float64: `C*V/dt*w` is `min(C*V/dt, A*K_cond) * (max(C*V/dt, A*K_cond)/(C*V/dt + A*K_cond))`, and when `w` is below the smallest normal float64 `w*E_heater` is the exact value of `A*K_cond*E_heater/sum` rounded once. Computing `w` first lost both when it underflowed: `dt = 1e-301` s with `k = epsilon_hs = 1e-22` stored the first surface at 288.15 K with no conduction heat instead of 293.0814 K, and `k = epsilon_hs = 1e-21`, where `w` rounded to the smallest float64, put it 0.0115 K high. When the storage sensitivity exceeds the body tolerance and the body balance does not close, the message gives it at the final body temperature, says that closure then depends on rounding, and gives the `dt` at which it equals the tolerance at that spacing (the spacing halves or doubles where the body crosses a power of two), or says that this `dt` is beyond the float64 range. The sensitivity is a diagnostic, not a verdict. Below about 2.5e-317 W the body tolerance `1e-7 * E_heater` rounds to 0; the step limit's `RuntimeError` then says so, with the steps and residuals and no `dt` (`E_heater = 1e-318` W used to divide by it and end in the `ValueError` of the balance). Of the 16 steps tried from 1e-5 s to 1e12 s with the default body, 1 mW, 3 mW and 10 mW each solve at the 12 from 3 s to 1e12 s (at 10 s in 2900, 2771 and 2629 steps) and fail at the other 4: below 1 s (1e-5 s, 1e-3 s and 0.1 s) the body balance does not close, with a storage sensitivity of 8.9 to 8.9e5 times the tolerance, and at 1 s it does not close at 1 mW (8.9 times) and closes at 3 mW and 10 mW (3 and 0.89 times), whose 10000 steps of 1 s do not reach steady state. The convection coefficient comes from the TMHP vertical-plate correlation, whose air properties cover a limited temperature range. A failure there, or a coefficient that is not finite and non-negative, raises `ValueError` naming the step, the surface, room air and body temperatures, the plate height `H` and `dt`. At the initial state the step is 0 and the message says so, gives `T_init` in °C and K and says that no time step is involved yet (`T_init = 1e6` °C; `H = 1e150` m at ordinary temperatures). After a completed step it suggests a shorter `dt`: with `epsilon_hs = 0` the surface starts at room air, the lagged coefficient of the first step is 0 and nothing leaves the surface, so one step of 86400 s carried a light plate (`c = 50` J/kgK, `D = 0.5` mm) to 5.5e5 K and a complex Nusselt number escaped from TMHP as a `TypeError`. A shorter `dt` keeps each step near the previous surface temperature (the same plate solves at 3600 s). The default plate with `epsilon_hs = 0` reaches 5832 K after one step of 86400 s and still solves, in 10 steps at 411.98 K. The default heater takes 950 steps to 344.412 K.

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
- `X_eff`: Gross outward exergy per electrical watt, `(X_rad_hs + X_conv) / E_heater` [-]. `X_rad_hs` is all the radiation the surface emits, so it includes the room radiation (`X_rad_rs`) the surface receives and re-emits, and the ratio can exceed 1 at low power (2.414 at 10 W, `T0 = -20` °C and 20 °C room surfaces). The net outward exergy per electrical watt is `(X_rad_hs + X_conv - X_rad_rs) / E_heater` (0.138 in the same case); it is not stored as an attribute. Which ratio to report as the efficiency is decided in issue #17.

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

Calculate natural convection heat transfer coefficient for a vertical plate.

**Parameters:**
- `T_s` (float): Surface temperature [K]
- `T_inf` (float): Fluid temperature [K]
- `L` (float): Characteristic length [m]

**Returns:**
- `h_cp` (float): Heat transfer coefficient [W/m²K]

**Method:** Churchill & Chu correlation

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
repeated column, or move the first field into the index. Blank lines, and
lines holding only spaces and tabs outside quotes, are skipped; a quoted cell
or a quoted multi-line field keeps its whitespace. A C0 control character other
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

