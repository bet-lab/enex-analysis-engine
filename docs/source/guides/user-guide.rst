User Guide
===========

This guide describes how to use the Energy-Exergy Analysis Engine. Every Python
block below is executed by the test suite, so the module paths, arguments and
method names are the ones the installed package provides.

Getting Started
---------------

Importing a Model
^^^^^^^^^^^^^^^^^

The installed Python package is ``enex_analysis``. Each model lives in its own
module and is imported from there; nothing is re-exported at the top level:

.. code-block:: python

   from enex_analysis.electric_boiler import ElectricBoiler
   from enex_analysis.enex_functions import print_balance
   from enex_analysis.tmhp.calc_util import C2K, K2C

The heat-pump library TMHP is embedded as ``enex_analysis.tmhp``. The same
modules are also importable as the top-level ``tmhp``; both names refer to the
same module objects.

Basic Usage Pattern
^^^^^^^^^^^^^^^^^^^

Two interface styles exist:

* **Time-stepping models** (``ElectricBoiler``, ``GasBoiler``, the TMHP
  boilers): construct with explicit keyword arguments, then call
  ``analyze_steady`` for a snapshot or ``analyze_dynamic`` for a simulation.
  Results are a dictionary or a DataFrame.
* **Attribute-based models** (``ElectricHeater``, the heat pumps in
  ``enex_analysis.enex_engine``): create the object, set attributes, call
  ``system_update()`` once, and read the attributes and the
  ``energy_balance`` / ``exergy_balance`` mappings.

Example: Electric Boiler
------------------------

Construction needs the heater, tank, temperature and flow parameters. Units:
W, m³, °C and m³/s. The example passes ``prevent_simultaneous_flow`` explicitly
so that it does not depend on the default.

.. code-block:: python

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
       UA_tank=1.5,
       prevent_simultaneous_flow=False,
   )

   snapshot = boiler.analyze_steady(T_tank_w=55.0, T0=10.0, Q_heat_target=4000.0)
   print(f"Electric power input: {snapshot['E_heater [W]']:.1f} W")

   df = boiler.analyze_dynamic(
       simulation_period_sec=2 * 3600,
       dt_s=60,
       T_tank_w_init_C=55.0,
       dhw_usage_schedule=[("00:30", "01:00", 1.0)],
       T0_schedule=np.full(120, 10.0),
   )
   print(f"Final tank temperature: {df['T_tank_w [°C]'].iloc[-1]:.1f} °C")

   from enex_analysis.exergy_efficiency import period_exergy_efficiency

   eff = period_exergy_efficiency(df)
   print(f"Exergy efficiency over the run: {eff.X_eff_sys:.3f}")

``analyze_steady`` is a snapshot: ``Q_heat_target > 0`` switches the
fixed-capacity heater fully on, the tank loss is reported as zero, and no tank
balance is solved. ``analyze_dynamic`` steps the tank balance in time. Neither
is a validated operating point; the numbers are for illustrating the interface.

Available Systems
-----------------

Each class is imported from the module shown. Constructor arguments differ
between classes; read the signature before use.

Domestic Hot Water Systems
^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``enex_analysis.electric_boiler.ElectricBoiler`` with the solar and PV-ESS
  variants ``enex_analysis.eb_stc_tank.EB_STC_tank``,
  ``enex_analysis.eb_stc_preheat.EB_STC_preheat`` and
  ``enex_analysis.eb_pv_ess.EB_PV_ESS``
* ``enex_analysis.gas_boiler.GasBoiler`` and
  ``enex_analysis.gas_boiler_tank.GasBoilerTank``
* ``enex_analysis.solar_assisted_gas_boiler.SolarAssistedGasBoiler``
* ``tmhp.air_source_heat_pump_boiler.AirSourceHeatPumpBoiler``,
  ``tmhp.ground_source_heat_pump_boiler.GroundSourceHeatPumpBoiler`` and
  ``tmhp.water_source_heat_pump_boiler.WaterSourceHeatPumpBoiler`` (also
  reachable as ``enex_analysis.tmhp.<module>``)

Heat Pump Systems
^^^^^^^^^^^^^^^^^

* ``enex_analysis.enex_engine.AirSourceHeatPump_cooling`` and
  ``AirSourceHeatPump_heating``: air-source heat pump, cooling and heating
  (empirical COP)
* ``enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical``: ground-source heat
  pump, cooling and heating in one class (EquationFit COP, g-function borehole).
  It is the class ``tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`` itself. The
  old name ``enex_engine.GroundSourceHeatPump`` is deprecated and differs from the
  refrigerant-cycle model ``tmhp.GroundSourceHeatPump``.

Renewable and Storage Components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``tmhp.subsystems.PhotovoltaicSystem`` (PV panel and charge controller),
  ``EnergyStorageSystem`` (battery) and ``SolarThermalCollector`` (ISO 9806
  collector with its controller and protections)

The models take the collector, the PV array and the battery as TMHP's own
classes: an instance of a subclass of ``SolarThermalCollector``,
``PhotovoltaicSystem`` or ``EnergyStorageSystem`` is a ``TypeError``.

A model that evaluates a collector or a PV array needs the place and the clock
of the sun: ``site=enex_analysis.solar_site.Site(latitude, longitude,
utc_offset_h)`` and ``start_time`` (the local standard time of simulation second
0, which must be local standard midnight because the schedules count the hour of
day from second 0). They have no default. ``EB_STC_tank``, ``EB_STC_preheat``
and ``EB_PV_ESS`` take both as required keywords, so leaving one out is Python's
``TypeError``. A ``site`` or ``start_time`` that is given is checked first: a
``site`` other than ``None`` that is not a ``Site`` is a ``TypeError``, and a
``start_time`` that is not a calendar time at local standard midnight, or a
timezone-aware one given without ``site`` (its local standard time needs the
site's offset), is a ``ValueError``. Only then does a missing one (``None``, or
not given to a model whose clock keywords are optional) raise
``MissingSolarClockError``, a ``TypeError``, when the model is built.

Dynamic Systems and Components
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* ``enex_analysis.components.electric_heater.ElectricHeater`` (transient heat
  transfer)
* ``enex_analysis.tank_stratification_model.StratifiedTankTDMA`` (1D stratified
  tank)
* ``enex_analysis.components.fan.Fan`` and
  ``enex_analysis.components.pump.Pump`` (performance curves)

Parameter Setting Guide
-----------------------

Temperature Parameters
^^^^^^^^^^^^^^^^^^^^^^

Temperature arguments and ``[°C]`` result columns are in **Celsius**. Names that
end in ``_K`` are Kelvin. Convert explicitly:

.. code-block:: python

   from enex_analysis.tmhp.calc_util import C2K, K2C

   T_K = C2K(25)      # 298.15
   T_C = K2C(298.15)  # 25.0

Flow Rate Parameters
^^^^^^^^^^^^^^^^^^^^

Three different quantities are easy to confuse:

* a volumetric flow in **m³/s** (``dV_mix_w_out_max`` of the electric boiler,
  ``dhw_usage_schedule`` arrays of the TMHP heat-pump boilers),
* a flow in **L/min** (the usual way to quote a tap flow), and
* a **fraction** of the maximum flow (the ``(start, end, fraction)`` entries of
  the electric boiler's ``dhw_usage_schedule``).

.. code-block:: python

   from enex_analysis.tmhp.calc_util import L2m3

   tap_flow_L_per_min = 6.0
   tap_flow_m3_per_s = tap_flow_L_per_min * L2m3 / 60.0   # 1.0e-4

Geometric Parameters
^^^^^^^^^^^^^^^^^^^^

Geometric parameters use SI units: lengths in m, areas in m², volumes in m³.
``V_tank_full`` is a volume in m³, not litres.

Thermal Properties
^^^^^^^^^^^^^^^^^^

Water properties are module constants of the embedded TMHP package:

.. code-block:: python

   from enex_analysis.tmhp.constants import c_w, rho_w

   print(c_w, rho_w)   # 4186 J/(kg·K), 1000 kg/m³

PV-ESS System Sizing Guidelines
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

When simulating heat pump systems coupled with Photovoltaic (PV) arrays and
Energy Storage Systems (ESS), the following rules of thumb are often used. They
are starting points, not results of this library:

* **PV to heat-pump ratio**: about 5 to 10 kWp of PV for a 15 kW (thermal) heat pump.
* **Battery to PV ratio**: about 1.0 to 2.0 kWh of battery per kWp of PV, for
  example a 10 kWp array with 10 to 20 kWh of storage.

The efficiencies are explicit fields of the component classes. Their defaults
are the controller efficiency ``eta_ctrl`` of ``PhotovoltaicSystem`` and the
charging and discharging efficiencies ``eta_ess_chg`` and ``eta_ess_dis`` of
``EnergyStorageSystem``:

.. code-block:: python

   from enex_analysis.tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem

   pv = PhotovoltaicSystem()
   ess = EnergyStorageSystem()
   print(pv.eta_ctrl)                         # 0.95
   print(ess.eta_ess_chg, ess.eta_ess_dis)    # 0.9 0.9
   print(ess.eta_ess_chg * ess.eta_ess_dis)   # round trip, about 0.81

Understanding Results
---------------------

Time-stepping models return the energy and exergy flows as columns of the result
(for example ``E_tot [W]``, ``X_tot [W]`` and ``X_serv_net [W]`` for the electric
boiler). Attribute-based models expose balance mappings of the form
``{subsystem: {"in": ..., "out": ..., "con": ..., "gen": ...}}`` that
``print_balance`` formats:

.. code-block:: python

   from enex_analysis.components.electric_heater import ElectricHeater
   from enex_analysis.enex_functions import print_balance

   heater = ElectricHeater()
   heater.T0 = 5            # [°C]; converted to K in place by system_update()
   heater.system_update()   # call once per object
   print_balance(heater.exergy_balance, decimal=1)

``system_update()`` converts the temperature attributes to Kelvin in place, so
create a fresh object for each calculation instead of calling it twice.

Energy Balance
^^^^^^^^^^^^^^

Energy is conserved:

.. math::
   \sum \dot{E}_{in} = \sum \dot{E}_{out} + \dot{E}_{loss}

Entropy Balance
^^^^^^^^^^^^^^^

The entropy balance includes entropy generation due to irreversibilities:

.. math::
   \sum \dot{S}_{in} + \dot{S}_{gen} = \sum \dot{S}_{out}

Exergy Balance
^^^^^^^^^^^^^^

The exergy balance shows exergy destruction (irreversibilities):

.. math::
   \sum \dot{X}_{in} = \sum \dot{X}_{out} + \dot{X}_{destroyed}

Exergy destruction is related to entropy generation:

.. math::
   \dot{X}_{destroyed} = T_0 \cdot \dot{S}_{gen}

Key Performance Indicators
^^^^^^^^^^^^^^^^^^^^^^^^^^

* **Exergy efficiency** of a hot-water system (decided in issue #17): a period
  value from ``enex_analysis.exergy_efficiency.period_exergy_efficiency(df)``.
  The product is the service water's exergy minus that of all mains water fed
  to the system; a store (tank, battery) whose exergy grew over the period adds
  to the product, one whose exergy fell adds to the fuel. ``X_eff_sys`` counts
  every exergy input as fuel (grid electricity, fuel, sunlight, ground heat) and
  never exceeds 1; ``X_eff_grid_fuel`` counts only grid electricity and fuel.
  Both are negative when the delivered water is closer to ``T0`` than the mains
  water it replaces and no store gain covers that.
  The instantaneous ``X_ratio_* [-]`` columns are not efficiencies: they count
  feed water or stored exergy as product and can exceed 1. Steady models
  (``GasBoiler``, ``ElectricHeater``, the air-source heat pumps) report the same
  service-based ratio as ``X_eff``; it is NaN when the unit takes in no exergy,
  and a cooling unit that moves room air towards ``T0`` reports it negative.
* **COP** (heat pumps): coefficient of performance.
* **Energy efficiency**: ratio of useful energy output to energy input.

Utility Functions
-----------------

Unit conversion helpers and constants are in ``enex_analysis.tmhp.calc_util``:

.. code-block:: python

   from enex_analysis.tmhp.calc_util import (
       C2K, K2C, L2m3, W2kW, bar2Pa, cm2m, d2h, h2s, kPa2Pa, kW2W, kWh2J, m2s, m32L, mm2m, s2h,
   )

   seconds = 2 * h2s       # 7200
   hours = 1 * d2h         # 24
   energy_J = 1 * kWh2J    # 3.6e6

* Temperature: ``C2K(C)``, ``K2C(K)``
* Time: ``h2s = 3600``, ``s2h = 1/3600``, ``d2h = 24``, ``m2s = 60``
* Length: ``cm2m = 1/100``, ``mm2m = 1e-3`` (and ``m2cm``, ``m2mm``)
* Energy and power: ``kWh2J = 3.6e6``, ``J2kWh``, ``W2kW = 1e-3``, ``kW2W = 1e3``
* Volume: ``L2m3 = 1e-3``, ``m32L = 1e3``
* Pressure: ``kPa2Pa = 1e3``, ``Pa2kPa``, ``bar2Pa = 1e5``, ``Pa2bar``

Best Practices
--------------

1. **Pass explicit arguments.** Defaults can change between versions; examples
   that matter for a study should name every physical option they rely on.

2. **Check input ranges.** Temperatures in the model arguments are in °C and must
   be physically consistent (for example ``T_tank_w_lower_bound_C`` below the
   upper bound).

3. **Keep units straight.** Check whether an argument is in m³/s, L/min or a
   fraction of a maximum, and whether a result column is in W, K or °C.

4. **Iterative models.** Ground-source heat pump models use iterative solvers. If
   convergence issues occur, check the input parameters and the convergence flags
   in the result before reading the thermodynamic columns.

5. **Balance verification.** Energy balances should satisfy conservation (in
   equals out), while entropy and exergy balances include generation and
   destruction terms.

6. **Performance.** For parameter studies, consider caching results or using
   vectorized operations where possible.

7. **Visualization.** Use ``dartwork-mpl`` for publication-quality plots.

See the :doc:`/api/index` documentation for detailed information about each
class and function.
