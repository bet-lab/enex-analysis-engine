# Energy-Exergy Analysis Engine

**Comprehensive thermodynamic modeling for diverse energy systems through unified energy-exergy analysis**

A Python library that enables simultaneous energy (first-law) and exergy (second-law) analysis of various energy conversion systems. Built for researchers, engineers, and educators who need to understand not just how much energy flows through a system, but also the quality and potential of that energy.

---

## Why Energy-Exergy Analysis?

Traditional energy analysis tells you _how much_ energy is used, but not _how well_ it's used. Exergy analysis reveals the true thermodynamic efficiency by accounting for energy quality and identifying where irreversibilities occur. Together, energy-exergy analysis provides:

- **Complete thermodynamic picture**: Understand both quantity (energy) and quality (exergy) of energy flows
- **Inefficiency identification**: Pinpoint where exergy is consumed through irreversible processes while energy is conserved
- **Technology comparison**: Fair comparison between different energy conversion technologies
- **Optimization guidance**: Identify the most promising areas for system improvement

This library makes energy-exergy analysis accessible by providing ready-to-use models for common energy systems, with automatic calculation of energy, entropy, and exergy balances.

---

## Core Capabilities

### Unified Balance Calculations

Every component model automatically calculates three balances:

1. **Energy Balance** (First Law of Thermodynamics): Identifies energy flows and losses
2. **Entropy Balance** (Second Law of Thermodynamics): Quantifies irreversibilities
3. **Exergy Balance** (Both First and Second Law of Thermodynamics): Reveals thermodynamic inefficiencies

These balances are calculated consistently across all components, enabling system-level analysis and comparison.

### Analysis Features

- **Balance calculation**: Construct a model with explicit parameters and call `analyze_steady()` / `analyze_dynamic()` (older attribute-based classes use `system_update()`) to get the balances
- **Steady-State & Dynamic Simulation**: Advanced models support `analyze_steady()` and `analyze_dynamic()` with schedules
- **Optimal Operation Search**: Built-in optimization algorithms to find optimal operating conditions
- **Subsystem-level analysis**: Detailed balances for each subsystem (e.g., combustion chamber, heat exchanger, mixing valve)
- **Performance metrics**: Exergy efficiency, COP, and other key performance indicators
- **Visualization support**: Built-in functions for displaying balance results
- **Unit conversion utilities**: Comprehensive unit conversion functions for all common physical quantities

---

## Energy Systems Supported

The library provides models for a wide range of energy conversion systems, organized by application:

### Domestic Hot Water (DHW) Systems

- **`ElectricBoiler`**: Electric resistance heating system with hot water storage tank
- **`GasBoiler`**: Advanced natural gas combustion boiler (supports dynamic schedules)
- **`AirSourceHeatPumpBoiler`**: Air-source heat pump for hot water production (features CoolProp integration and optimal operation search)
- **`SolarAssistedGasBoiler`**: Hybrid system combining solar thermal collectors with gas backup (a thin subclass of `GasBoilerTank`; `stc_mode` is `"tank_circuit"` or `"mains_preheat"`). Like every model with a collector or PV array it needs `site` and `start_time` (see [Solar collectors and PV](#solar-collectors-and-pv))
- **`GroundSourceHeatPumpBoiler`**: Ground-source heat pump for hot water production (features g-function borehole model)

### Heat Pump Systems

- **`AirSourceHeatPump_cooling`** / **`AirSourceHeatPump_heating`** (`enex_analysis.enex_engine`): steady-state air-source heat pump with empirical COP correlations from `tmhp.cop`. `Q_r_int` is the refrigerant-side indoor coil heat; the net heat to or from room air, including the indoor fan's heat, is `Q_a_int`. `Q_r_int = 0` is Off: every power, flow, COP and exergy term is 0 (also at a large finite outdoor temperature such as 1e20 °C: a stream without flow carries no exergy, so no logarithm is evaluated), while the derived air-outlet and refrigerant temperatures keep their values (10 °C and 5 °C indoors for the default cooling unit). The rated capacity `Q_r_max` must be positive, and a COP outside its physical range (not finite, heating < 1, cooling <= 0, no refrigerant temperature lift, above Carnot) raises `ValueError`, as does a cooling `COP_ref` that is not positive while the unit runs.
- **`GroundSourceHeatPumpEmpirical`** (`enex_analysis.enex_engine`, the same class as `tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`): combined cooling/heating ground-source heat pump with the EnergyPlus EquationFit COP and a g-function borehole model; `Q_r_iu > 0` cools and `Q_r_iu < 0` heats.
  - Give the arguments after `sim_hours` (`gfunc_boundary_condition`, `Q_r_iu`, `T0`, `T_a_room`) by keyword, e.g. `GroundSourceHeatPumpEmpirical(sim_hours=24, Q_r_iu=-8000.0, T0=2.0)`: the pinned TMHP inserted the string field `gfunc_boundary_condition` before `Q_r_iu` and `T0`, so a load passed by position lands in that field and construction stops with `AttributeError`.
  - The old name `enex_engine.GroundSourceHeatPump` still constructs the same model but emits `DeprecationWarning`. It is **not** the refrigerant-cycle model `tmhp.GroundSourceHeatPump`.
  - `GroundSourceHeatPump_cooling` and `GroundSourceHeatPump_heating` were removed; they could not run against the pinned TMHP COP API.

### Renewable Energy Systems

- **`PhotovoltaicSystem`** and **`EnergyStorageSystem`** (`tmhp.subsystems`): PV array on its own tilted plane with charge controller, and battery storage; `EB_PV_ESS` couples them to an electric boiler
- **`SolarThermalCollector`** (`tmhp.subsystems`): ISO 9806 flat-plate collector (`A_stc`, `eta0_stc`, `a1_stc`, `a2_stc`, `b0_stc`, tilt and azimuth) with its loop controller and protections; `EB_STC_tank`, `EB_STC_preheat`, `GasBoilerTank` and `SolarAssistedGasBoiler` place it in the tank loop or on the mains

### Dynamic System Models

- **`ElectricHeater`**: Dynamic heat transfer analysis for electric heating elements
- **`StratifiedTankTDMA`** (`enex_analysis.tank_stratification_model`): standalone 1D stratified hot-water tank model, solved by the Thomas algorithm with an effective thermal conductivity for buoyant mixing; not exported from the package root

### Auxiliary Components

- **`Fan`**: Air handling fan with performance curves
- **`Pump`**: Fluid circulation pump with efficiency curves

---

## API entry points

The installed Python namespace is **`enex_analysis`**, while the distribution name is `enex-analysis-engine`. The package initializer exposes the embedded TMHP package; it does not re-export component classes or `print_balance`. After `import enex_analysis`, `tmhp.X` and `enex_analysis.tmhp.X` are the same module object for every submodule, whichever of the two names a later import uses first, so `isinstance` checks hold across the two paths. The `tmhp` name is created by that initializer: in a fresh interpreter `import tmhp` alone finds no module (or, when a separate TMHP distribution is installed, finds that other package, which `enex_analysis` then leaves alone with a warning).

- [ElectricBoiler implementation](src/enex_analysis/electric_boiler.py): `enex_analysis.electric_boiler.ElectricBoiler`. Construction requires explicit heater, tank, temperature and flow parameters. `analyze_steady(T_tank_w, T0, Q_heat_target, return_dict=True)` returns a dictionary, or a one-row DataFrame when `return_dict=False`; dynamic operation uses `analyze_dynamic`.
- [Balance formatter](src/enex_analysis/enex_functions.py): `enex_analysis.enex_functions.print_balance(balance, decimal=2)` accepts a balance mapping. It is not a top-level export.
- [System models](src/enex_analysis/enex_engine.py) contain the cooling/heating classes listed above; follow the actual module and method signatures.

### Electric-boiler steady snapshot

After preparing the checkout and environment below:

```python
from enex_analysis.electric_boiler import ElectricBoiler

boiler = ElectricBoiler(
    heater_capacity=6000.0,
    V_tank_full=0.2,
    T_sup_w_C=10.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=10.0,
    T_mix_w_out_C=45.0,
    dV_mix_w_out_max=0.0001,
)
result = boiler.analyze_steady(T_tank_w=55.0, T0=10.0, Q_heat_target=4000.0)
print(result["E_heater [W]"])  # 6000.0
```

The constructor uses heater power in W, tank volume in m³, the explicitly named temperatures in °C, and maximum mixed-water volumetric flow in m³/s. In `analyze_steady`, **`Q_heat_target > 0` switches the fixed-capacity heater on**; it does not modulate heater power to the requested target. Thus this snapshot reports 6000 W with a 4000 W target. It does not solve a transient tank balance, and the steady path sets tank loss to zero. The snapshot already carries its exergy columns (`Xst_tank = 0`, since a snapshot has no start state); a model with subsystems or PV routing returns its snapshot without exergy columns, because those devices exist only in dynamic runs.

### Dynamic storage-tank behavior

`ElectricBoiler.analyze_dynamic` (and `EB_STC_tank`, `EB_STC_preheat`, `EB_PV_ESS`, `GasBoilerTank`, `SolarAssistedGasBoiler`) solve one fully mixed tank node per step, with mass and energy balances closed in the same backward-Euler step:

- By default (`tank_always_full=True`, `prevent_simultaneous_flow=False`) makeup inflow equals withdrawal in the same step, so the tank stays full. With delayed makeup (`prevent_simultaneous_flow=True` or `tank_always_full=False`), a positive `dV_tank_w_in_refill` [m³/s] is required at construction; refill is `min(rate, missing volume / dt + withdrawal in the same piece)`, so a level-band refill that continues during a draw still stops exactly at its upper bound.
- Withdrawal is limited to water above `tank_level_min` (default 0.05). Demand that cannot be served is reported in `dV_mix_w_out_unmet [m3/s]` and `Q_mix_w_out_unmet [W]`; the level is never clamped after the solve. A failed solve, or unscaled residuals above tolerance, raises `RuntimeError`.
- `dhw_usage_schedule` repeats every day (an entry ending before it starts runs over midnight); `simulation_period_sec` must be divisible by `dt_s`. Every time schedule (draws, UV lamp switching, heater, burner and collector operating windows) is piecewise constant. A step `[t, t + dt)` that contains a change of any of them is split at those times into pieces, and each piece is solved with its own constant inputs. Requested draw volumes, the scheduled on-time of every window and the lamp energy therefore follow the actual windows and do not depend on `dt_s`. What happens inside a piece still follows the backward-Euler solve: a mains-preheat collector carries the makeup that the valve draws at the end-of-piece tank temperature, so its outlet temperature and heat vary with `dt_s`. A step without such a change is one piece, solved as a whole.
- The heater (or burner) is switched at the start of each piece and cut off inside it at the upper set point; a source cut off within a piece starts the next piece off. Delayed refill is likewise decided at the start of each piece, so a refill that becomes possible when a draw ends starts within the same step.
- A step row reports time averages over its pieces for flows, powers and exergy rates, the tank state at the end of the step, flow-weighted stream temperatures (`T_tank_w_in`, `T_tank_w_out`, `T_mix_w_out`) and `n_pieces [-]`. Exergy is computed once, inside the run, from each piece's own states and integrated into the step row; ratios are recomputed from the row's integrated rates, never averaged. No function takes a result frame back: to evaluate another dead state, rerun with another `T0_schedule` (it is also the tank's ambient temperature). `model.pieces` is a read-only diagnostic: a copy of the piece rows of the last successful run, assigned only after the whole run succeeded (a failed run leaves it, the cached results and the battery state as they were).
- Schedules must be finite: irradiance ≥ 0 W/m², dead-state and mains temperatures above 0 K (`ValueError` otherwise).
- A mains-preheat collector sits in the makeup line, as TMHP's `STCPreheat`: it carries the makeup flow itself, driven by the mains pressure (no pump: `E_stc_pump [W]` is 0 and nothing enters `E_tot`/`X_tot` from it), and is in line only while makeup flows inside its operating window. `stc_duty [-]` is the share of the piece it is in line. The collector's protections stop or bypass it instead of stopping the run (see [Solar collectors and PV](#solar-collectors-and-pv)).
- Component temperatures (set points, mains, makeup, service target, exhaust and inverter temperatures) must be finite and above 0 K, and the lower thermostat bound must not exceed the upper one; this is checked at construction and again at the start of every run (`ValueError`). While the valve can mix (mains bypass below the service target), the makeup must not be colder than the bypass: colder makeup lets the step balance cross zero up to three times, so the same inputs would admit several end states, and such a model raises a `ValueError` naming both temperatures (a `T_sup_w_schedule` sets the makeup to the scheduled mains, and a device's `T_tank_w_in_override_K` is checked the same way). Ratings and temperatures must be real numbers (a string, `bool`, `None` or complex value raises a `ValueError` naming the attribute). Device configuration is read from the model's live public attributes at the start of every run and checked there too: `subsystems`, `stc`, `uv`, `stc_mode`, `stc_schedule`/`preheat_schedule`, `site`, `start_time`, `pv`, `ess`, `eta_inv`, `T_inv_K`, the collector's values (checked again by TMHP on every run; `dV_stc_w` positive and finite or `None`, `E_stc_pump` finite and ≥ 0), the lamp's ratings and switching (`num_switching` an integer of at least 1, checked before conversion, as TMHP's constructor requires: a lamp is disabled by not attaching it; `heat_to_water_fraction` in [0, 1]), the heater, burner and collector operating windows (checked on `analyze_steady` too), and the PV and battery values (efficiencies finite in (0, 1], areas and capacities finite and positive, temperatures above 0 K, `0 ≤ SOC_min < SOC_max ≤ 1`), so a reassigned device or a changed rating applies from the next run (`ValueError` naming the attribute otherwise).
- Subsystem result columns may not reuse a column the host model writes (for example the name `tank`, which would produce `Q_sub_tank [W]`), two subsystems may not report the same column, an exergy column may not overwrite a subsystem result column, and a subsystem's `aggregation` rules may cover only its own columns (`ValueError`). A device must report the same result columns in every piece (the built-in collector and lamp exactly their declared columns), may only weight its columns by reported columns, and its `calc_exergy` may only read reported columns; otherwise the run stops with a `ValueError` naming the device and the column. A `calc_exergy` returns `SubsystemExergy(columns, Xc, …)`: `Xc`, the device's own exergy destruction [W], is required (leaving it out is a `TypeError`), must match the piece rows, be finite and not below `−1e-6 W` (`DESTRUCTION_TOL_W`), and is checked on every run; `EB_PV_ESS` adds the sum of every device's `Xc` once per piece as `Xc_sub [W]` into `Xc_sys_tot`.
- Stored exergy is the exact inventory difference, `Xst_tank = [C(L1) b(T1) − C(L0) b(T_start)] / dt` with `b(T) = T − T0 − T0 ln(T/T0)` and `C(L) = C_wall + ρ c V_full L`, both inventories evaluated at the step's dead-state temperature.

### Solar collectors and PV

Every model that evaluates a solar collector or a PV array places the sun from two required inputs:

- `site`: an `enex_analysis.solar_site.Site(latitude, longitude, utc_offset_h)` (degrees north, degrees east, hours ahead of UTC).
- `start_time`: the local standard time of simulation second 0 (a date-time string such as `"2026-06-01 00:00"`, a `datetime.datetime`, `datetime.date`, `numpy.datetime64` or `pandas.Timestamp`; a number, Python or NumPy, is rejected rather than read as nanoseconds after 1970). A string may be in any format pandas reads, with a four-digit year and the whole date (only `YYYY` and `YYYY-MM` may leave a part out, read as the first: `"2026-06"` is 2026-06-01 and `"2026"` 2026-01-01), a time zone only as `Z`, `UTC` or a numeric offset such as `+09:00`, and a resolution of 1 ns. A `numpy.datetime64` of any unit is read exactly, a multiplied one such as `15m` included (pandas rejects a multiplied unit; the model reads it exactly). The string rejections cover what pandas reads but not as written: a zone name such as `KST` (pandas rejects it itself, and the message names it), a name with an offset such as `UTC+03:00` (pandas reads it as UTC−3), a name beside an offset (pandas drops it), an offset with no time of day before it such as `"2026-06-21 -00:00"` (pandas reads it as the time of day), a missing year, month or day and a two-digit year (pandas fills them in from today's date: `"00:00"`, `"06/21/26"`, `"June 2026"` and `"2026/06"` are rejected), a nonzero digit past the ninth fraction digit (pandas drops it), and a fraction after a `,` that pandas does not hold (it keeps microseconds there). Leave the collector and the PV array at TMHP's default clock: TMHP reads a device's own `start_time` with pandas when the device is built, so a multiplied unit there is TMHP's error, while the model's `start_time` takes any unit. It must be local standard midnight, 00:00:00 at `utc_offset_h`; any other time of day raises a `ValueError` naming `start_time`. A timezone-aware value is converted to the site's standard time first (as for its day of year), so `"2026-05-31 15:00+00:00"` is midnight at UTC+9 and 00:00 summer time is 23:00 standard time (rejected). The rule also holds for a `start_time` given to a model without a collector or PV array; without `site` a naive value is read as local standard time and an aware one is rejected.

There is no default location or date. `EB_STC_tank`, `EB_STC_preheat` and `EB_PV_ESS` take them as required keywords; `GasBoilerTank` and `SolarAssistedGasBoiler` with a collector, and any model given a collector subsystem, raise `MissingSolarClockError` at construction when one is missing. Models without a collector or PV array do not need them. A collector or PV array whose own `latitude`, `longitude`, `utc_offset_h` or `start_time` is set to something else is rejected (`ValueError`); leave them at TMHP's defaults and give the place once, to the model.

The schedules (`I_DN_schedule`, draws, operating windows) count the hour of day from second 0, as TMHP does (`t % 86400`), while the sun is placed from `start_time`: hence the midnight rule. A run meant to begin at another hour starts at midnight with its schedules shifted. The same rule holds for `calc_stc_performance`. `I_DN_schedule` is the direct-normal irradiance and `I_dH_schedule` the diffuse-horizontal irradiance: they are interval means of each step, transposed to the collector and array planes with the sun position averaged over the sunlit part of the whole step (TMHP's `plane_irradiance`); a step split into pieces by a schedule keeps that value in every piece. Beam irradiance above 1 W/m² that arrives while the sun is below the horizon for the whole step is dropped (TMHP's rule), and the run reports it once with a `BeamBelowHorizonWarning` giving the number of such steps (each counted once) and the start of the first; the warning is part of the run, so a filter that turns it into an error fails the run before results, CSV or battery state change: it usually means the site, the time zone or `start_time` does not match the weather.

```python
from enex_analysis.eb_stc_tank import EB_STC_tank
from enex_analysis.solar_site import Site
from enex_analysis.tmhp.subsystems import SolarThermalCollector

solar = EB_STC_tank(
    stc=SolarThermalCollector(A_stc=4.0),
    site=Site(37.57, 126.98, 9.0),  # Seoul, UTC+9
    start_time="2026-06-01 00:00",
    heater_capacity=3000.0,
    V_tank_full=0.2,
    T_sup_w_C=15.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=15.0,
    T_mix_w_out_C=40.0,
    dV_mix_w_out_max=1e-4,
)
irradiance = [0.0] * 7 + [300.0, 600.0, 800.0, 850.0, 850.0, 800.0, 600.0, 300.0] + [0.0] * 9
day = solar.analyze_dynamic(
    86400, 3600, 45.0, [("07:00", "08:00", 1.0)], [20.0] * 24, I_DN_schedule=irradiance
)
print(day["stc_active [-]"].sum() > 0, day["Q_sub_tank [W]"].max() > 0)  # True True
```

The collector is TMHP's ISO 9806 model: on the mean fluid temperature `T_m` it gains `A [η0 (K_b G_b + K_d G_d) − a1 (T_m − T0) − a2 (T_m − T0)|T_m − T0|]`, with the beam and diffuse irradiance `G_b`, `G_d` on its plane and the incidence-angle modifiers from `b0_stc` (or `K_d_stc`). In the tank loop its pump runs at the loop flow `dV_stc_w`, or at the ISO test flow 0.02 kg/(s·m²) × `A_stc` when `dV_stc_w` is `None` (the default), with the power `E_stc_pump`. Its heat into the tank follows TMHP's `_tank_loop_heat` at the end-of-piece tank temperature: nothing while the collector gain is not positive, otherwise the storage-limit/boiling share times the gain plus the pump power. The one departure from TMHP: the heat drops by the pump power where the gain reaches zero, and a backward-Euler end temperature on that drop has no root, so there (and only there) the piece runs the fraction of the running loop that closes the tank balance at the switch point (the Filippov sliding solution; `stc_duty` < 1, the next piece starts with the pump off). In the mains preheat the collector carries the tank makeup at the makeup's own flow, at every candidate of the implicit tank solve, and the mains pressure drives it: there is no pump.

The collector's control and protections are TMHP's fields and act in every piece:

| Field (default) | Tank loop (`stc_mode="tank_circuit"`) | Mains preheat (`stc_mode="mains_preheat"`) | Result column |
|---|---|---|---|
| `dT_stc_on` (6 K), `dT_stc_off` (2 K) | a stopped pump starts when the idle collector is `dT_stc_on` above the tank and the outlet would be `dT_stc_off` above it; a running pump runs on while the outlet stays `dT_stc_off` above | not used (a value other than the default raises `ValueError`) | `stc_active` |
| `T_stc_tank_max` (85 °C) | no start within 0.1 K of it, no restart until the tank is 2 K below it; a running loop stops at it within the step | the collector is not put in line when its outlet, at the makeup flow of the start-of-piece tank, would pass it; in line, it is bypassed for the rest of the piece once its outlet at the solved makeup flow passes it (the in-line share falls from 1 to 0 over 0.05 K, `stc_duty` < 1) | `stc_limit_hold` |
| `T_stc_boil` (100 °C) | no start, and a running loop stops, when the outlet would pass it | likewise | `stc_boil_protected` |
| `T_stc_freeze` (4 °C, `None` = off) | no flow while the idle collector is below it (drain-back) | likewise | `stc_freeze_protected` |
| `T_stc_lockout` (130 °C, `None` = off) | a collector held off by a protection or a closed operating window while it stagnates at or above it stays locked out until it has cooled 10 K below it | not used (a value other than the default raises `ValueError`) | `stc_stagnation_lockout` |
| `E_stc_pump` (50 W), `dV_stc_w` (`None`) | pump power and loop flow | not used: no pump, the flow is the makeup (a value other than the default raises `ValueError`) | `E_stc_pump`, `dV_stc` |

`T_stc_stag [°C]` reports the stagnation temperature of the idle collector and `I_sol_stc [W/m2]` the irradiance on its plane. In both placements `stc_limit_hold` and `stc_boil_protected` are true in a piece where that protection held the collector off from the start or stopped it within the piece (its share below 1). In the tank loop the collector runs whenever the controller lets it; an operating window (hour windows), when given, is an additional permission. The mains-preheat collector is in line inside its operating window, or else where TMHP's `SolarThermalCollector.is_preheat_on` allows it: the collector's own hours as the ordered half-open interval `preheat_start_hour <= hour < preheat_end_hour`, which does not run over midnight (an 18–06 pair is never open; enex evaluates that predicate at the resolution of every enex window: each edge rounded separately to the nearest microsecond; a breakpoint splits a step only when, as a float comparison, it lies more than `BREAKPOINT_TOL_S` = 1 µs after the step start, before the step end and after the previous kept breakpoint; each piece takes the window's value at its midpoint. enex compares the midpoint in seconds with the rounded edges of the collector's hours as Python floats, while `is_preheat_on` compares the midpoint in hours with the hours as stored on the device; the two can differ, in either direction, for a midpoint at an edge or within its rounding, and more widely when the device's hours are NumPy scalars of lower precision. See the solar-thermal theory page for examples), while makeup flows and, at the makeup flow of the start-of-piece tank, its outlet is warmer than the mains and below `T_stc_tank_max`. The operating window is `stc_schedule` of `GasBoilerTank`, `preheat_schedule` of `SolarAssistedGasBoiler`, or the `schedule` of an explicit adapter (`subsystems={"stc": SolarCollectorTankLoop(stc, schedule=[...])}` or `SolarCollectorMainsPreheat(stc, schedule=[...])`); `EB_STC_tank` and `EB_STC_preheat` take none (the preheat model uses the collector's `preheat_start_hour`–`preheat_end_hour`). Explicit operating windows are daily windows like every enex schedule: a window whose start is after its end runs over midnight. An empty window list means the collector never runs.

The PV array is TMHP's plane-of-array model (`pv_tilt`, `pv_azimuth`, incidence-angle coefficient `b0_pv`, ground `albedo`); `I_eff_pv [W/m2]` is the irradiance it converts after the incidence-angle modifier.

The former lumped collector model is gone. TMHP's `SolarThermalCollector` still converts its old constructor arguments (`A_stc_pipe` to `A_stc`, `alpha_stc` to `eta0_stc`, the construction parameters `h_o_stc`, `h_r_stc`, `k_ins_stc`, `x_air_stc`, `x_ins_stc` to `a1_stc`) with a `DeprecationWarning`; a collector that still carries one of them at run time (set after construction) is rejected with a `ValueError`. The models' `T_stc_w_max_C` is not accepted (the boiling protection `T_stc_boil` replaces it), and `calc_stc_performance` takes `collector=`, `site=`, `start_time=` and `time_s=`.

### Weather from EnergyPlus EPW files

`enex_analysis.epw.read_epw(path, year=None)` reads an hourly EnergyPlus weather (EPW) file into the inputs above; it adds no model parameter. The result carries `site` (from the `LOCATION` line: latitude, longitude east positive as EPW writes it, and the time zone in hours ahead of UTC), `start_time` (local standard midnight of the first record's day) and the hourly `data`; `schedules(dt_s, simulation_period_sec=None)` returns `T0_schedule`, `I_DN_schedule` and `I_dH_schedule` with one value per step, as keyword arguments of `analyze_dynamic`, and `starting_at(day)` starts the run at a later midnight of the file.

- **Time convention.** EPW is in local standard time. The record of hour N covers (N−1, N]: its direct normal (DNI) and diffuse horizontal (DHI) radiation, energy over the hour in Wh/m², are the hour's mean irradiance in W/m², and its dry-bulb temperature is the value at N:00. A `dt_s` (a whole number of seconds) that divides 3600 s holds the hour's irradiance in each step; a whole multiple of 3600 s averages its hours. The temperature of a step is the step mean of the straight line through the record instants (the midpoint value for steps of an hour or less); the first hour starts the line from the record before `start_time`, or holds the first record's value when there is none. Any other `dt_s` raises `ValueError`, and a file with more than one record per hour raises `EPWFormatError`.
- **Year rule.** The records are placed on the calendar of the first record's year, or of `year=`, and each must be the hour that follows its predecessor there (month, day and hour; the later records' year fields are not read, since a typical year takes its months from different years). Otherwise `EPWCalendarError` names the record: a typical year without 29 February whose first record falls in a leap year asks for a non-leap `year`, and a file with 29 February for a leap one.
- **Missing values.** A dry-bulb temperature of 99.9, a DNI or DHI of 9999 (the EPW missing codes), a blank or non-finite field, or a value outside the EPW range (dry-bulb in (−70, 70) °C, DNI and DHI in [0, 9999) W/m²) raises `EPWMissingValueError` for the first such record; the reader does not fill gaps.
- **Steps shorter than an hour.** The mean DNI of the sunrise and sunset hours also falls on the steps of that hour in which the sun is down; the model drops the beam there and, where it exceeds 1 W/m², warns with `BeamBelowHorizonWarning`, although the file matches its clock (a clear June day at Seoul at 10-minute steps: three steps before sunrise, and the day's PV energy within 0.1 % of the hourly run). Hourly steps do not spread an hour's beam over separate steps (the models still split them at every schedule change), but a warning can still appear for an hour whose small DNI (above 1 W/m²) comes from a sun just above the horizon that the model's solar position, sampled every 10 minutes, places below it.

```python
import tempfile
from pathlib import Path

from enex_analysis.eb_pv_ess import EB_PV_ESS
from enex_analysis.epw import read_epw
from enex_analysis.tmhp.subsystems import PhotovoltaicSystem

# One day in EPW form: eight header lines, then a record per hour (year, month, day, hour, minute,
# flags, dry bulb [°C] in field 7, ..., DNI and DHI [Wh/m2] in fields 15 and 16, ...; 35 fields).
header = [
    "LOCATION,Seoul,,KOR,example,471080,37.57,126.98,9.0,86.0",
    "DESIGN CONDITIONS,0",
    "TYPICAL/EXTREME PERIODS,0",
    "GROUND TEMPERATURES,0",
    "HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0",
    "COMMENTS 1,",
    "COMMENTS 2,",
    "DATA PERIODS,1,1,Data,Monday, 6/ 1, 6/ 1",
]
dni = [0] * 6 + [100, 300, 500, 650, 700, 720, 700, 650, 500, 300, 100] + [0] * 7
records = [
    f"2026,6,1,{h + 1},60,?,{18 + 6 * min(h, 24 - h) / 12:.1f},12,60,101325,0,0,0,0,{dni[h]},{dni[h] // 5}" + ",0" * 19
    for h in range(24)
]
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "seoul.epw"
    path.write_text("\n".join(header + records) + "\n", encoding="ascii")
    weather = read_epw(path)

pv_home = EB_PV_ESS(
    pv=PhotovoltaicSystem(),
    site=weather.site,  # Site(latitude=37.57, longitude=126.98, utc_offset_h=9.0)
    start_time=weather.start_time,  # 2026-06-01 00:00
    heater_capacity=3000.0,
    V_tank_full=0.2,
    T_sup_w_C=15.0,
    T_tank_w_lower_bound_C=50.0,
    T_tank_w_upper_bound_C=60.0,
    T_tank_w_in_C=15.0,
    T_mix_w_out_C=40.0,
    dV_mix_w_out_max=1e-4,
)
pv_day = pv_home.analyze_dynamic(86400, 3600, 45.0, [("07:00", "08:00", 1.0)], **weather.schedules(dt_s=3600))
print(pv_day["E_pv_out [W]"].max() > 0)  # True
```

See the [I/O reference](IO_DOCS.md#동적-저장-탱크-모델) for the result columns and the subsystem coupling contract.

This is a synthetic interface example, not a validated operating point or annual calculation. The older zero-argument `ElectricBoiler()` / `system_update()` example does not describe this class. Component imports load shared helpers from the pinned TMHP submodule; this example does not establish compatibility or physical validity of every other model. Consult the source and [I/O guide](docs/source/guides/io-guide.md) before adapting a study.

---

## Installation

### Requirements

- Python >= 3.12
- `uv` package manager

### Checkout and install

Clone the current repository with its embedded TMHP submodule:

```bash
git clone --recurse-submodules https://github.com/bet-lab/enex-analysis-engine.git
cd enex-analysis-engine
uv sync
```

For an existing checkout, run `git submodule update --init --recursive` before `uv sync`. The submodule is located at `src/enex_analysis/tmhp` and uses its own `src/tmhp` layout; importing `enex_analysis` loads that embedded source as `enex_analysis.tmhp` and makes `tmhp` an alias of it (the source is not added to `sys.path`). Do not substitute an unrelated TMHP revision without checking API compatibility.

`uv sync` installs the core scientific stack and `requests` (used by the weather and water-temperature loaders). Heavier or optional pieces are extras:

| Extra | Adds | Needed for |
|---|---|---|
| `notebook` | `notebook`, `ipykernel` | example notebooks |
| `api` | `fastapi`, `pydantic`, `uvicorn` | HTTP service (`enex_analysis.api.fastapi_main`, `enex_analysis.api.routers.ashpb_router`) |
| `study` | `SALib`, `opencv-python`, `xlrd`, `openpyxl` | sensitivity studies, image and spreadsheet scripts |
| `dev` | pytest, hypothesis, ruff, mypy, FastAPI and Pydantic | running the tests |
| `docs` | Sphinx and theme packages, FastAPI and Pydantic | building the documentation |

For example `uv sync --extra api --extra notebook`. Service keys and data paths are never built in: set `KMA_API_KEY` / `NIER_API_KEY` for the loaders and `ENEX_DATA_DIR` / `ENEX_ANNUAL_DATA_PATH` for the HTTP service (see the [configuration page](docs/source/getting-started/configuration.rst)).

---

## Documentation

Comprehensive documentation is available:

- **[Documentation source](docs/source/index.rst)**: Sphinx API reference and user guide
- **[IO_DOCS.md](IO_DOCS.md)**: Complete input/output interface documentation for all components
- **[EXAMPLES.md](EXAMPLES.md)**: Additional usage examples and tutorials (Korean)

Source documentation includes [installation](docs/source/getting-started/installation.rst), the [Quick Start](docs/source/getting-started/quickstart.rst), the [user guide](docs/source/guides/user-guide.rst), [core API](docs/source/api/core.rst), [engine API](docs/source/api/engines.rst) and [generated module reference](docs/source/api/generated/modules.rst). The Python examples in the Quick Start, configuration page, documentation index and user guide are executed by the test suite. Source signatures take precedence when an older tutorial uses a different class interface.

---

## Source map

- [Package initializer](src/enex_analysis/__init__.py): embedded TMHP import aliases.
- [Electric boiler](src/enex_analysis/electric_boiler.py), [gas boiler](src/enex_analysis/gas_boiler.py) and [system engines](src/enex_analysis/enex_engine.py): system calculations.
- [Shared functions](src/enex_analysis/enex_functions.py): balance formatting and shared calculations.
- [Stratified storage](src/enex_analysis/tank_stratification_model.py): tank model.
- [Solar site](src/enex_analysis/solar_site.py) and [EPW weather](src/enex_analysis/epw.py): the site and clock of the solar models, and EnergyPlus weather files as their inputs.
- [Documentation sources](docs/source/), [project configuration](pyproject.toml) and [submodule configuration](.gitmodules): environment and interface reference.

The heat-pump cycle implementation is embedded under `src/enex_analysis/tmhp`; preserve its submodule identity and its model-specific units, reference-state and balance conventions when comparing systems.
