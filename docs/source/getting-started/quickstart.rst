Quick Start
===========

This guide runs two real calculations with the electric boiler: a steady
snapshot and a two-hour dynamic simulation. Every Python block on this page is
executed by the test suite, so the imports, constructor arguments and method
names below match the installed package.

Import path
-----------

The installed Python package is ``enex_analysis`` (the distribution is called
``enex-analysis-engine``). Each model lives in its own module, for example
``enex_analysis.electric_boiler``. The package does not re-export classes at the
top level.

First Example: Electric Boiler Snapshot
---------------------------------------

The constructor takes keyword arguments only. Power is in W, volumes in m³,
temperatures in °C, and the maximum mixed-water flow ``dV_mix_w_out_max`` in
m³/s (``1e-4`` m³/s is 6 L/min). The example passes
``prevent_simultaneous_flow`` explicitly, so it does not depend on the default.

.. code-block:: python

   from enex_analysis.electric_boiler import ElectricBoiler

   boiler = ElectricBoiler(
       heater_capacity=6000.0,         # heater power [W]
       V_tank_full=0.2,                # tank volume [m³]
       T_sup_w_C=10.0,                 # mains supply water [°C]
       T_tank_w_lower_bound_C=50.0,    # heater switches on below this [°C]
       T_tank_w_upper_bound_C=60.0,    # heater switches off above this [°C]
       T_tank_w_in_C=10.0,             # water entering the tank [°C]
       T_mix_w_out_C=45.0,             # mixed-water set point [°C]
       dV_mix_w_out_max=1.0e-4,        # peak mixed-water flow [m³/s]
       prevent_simultaneous_flow=False,
   )

   snapshot = boiler.analyze_steady(T_tank_w=55.0, T0=10.0, Q_heat_target=4000.0)
   print(snapshot["E_heater [W]"])

``analyze_steady`` returns a dictionary (or a one-row DataFrame with
``return_dict=False``). Any ``Q_heat_target > 0`` switches the fixed-capacity
heater fully on, so the snapshot reports 6000 W for a 4000 W target; the heater
power is not modulated to the target.

Dynamic Simulation
------------------

``analyze_dynamic`` steps the tank in time and returns one DataFrame row per
step. The draw schedule is a list of ``(start, end, fraction)`` entries, where
``fraction`` multiplies ``dV_mix_w_out_max``; it is not a flow rate in L/min or
m³/s. ``T0_schedule`` holds the outdoor temperature in °C for every step.

.. code-block:: python

   import numpy as np

   dt_s = 60
   n_steps = 2 * 3600 // dt_s
   df = boiler.analyze_dynamic(
       simulation_period_sec=2 * 3600,
       dt_s=dt_s,
       T_tank_w_init_C=55.0,
       dhw_usage_schedule=[("00:30", "01:00", 1.0)],  # full draw from 00:30 to 01:00
       T0_schedule=np.full(n_steps, 10.0),
   )

   print(df[["T_tank_w [°C]", "E_heater [W]", "X_serv_net [W]"]].tail(3))
   electricity_kWh = df["E_tot [W]"].sum() * dt_s / 3.6e6
   print(f"Electricity used: {electricity_kWh:.2f} kWh")

   from enex_analysis.exergy_efficiency import period_exergy_efficiency

   eff = period_exergy_efficiency(df)
   print(f"Exergy efficiency over the run: {eff.X_eff_sys:.3f}")

The exergy efficiency is a period value: ``period_exergy_efficiency`` integrates
the net service exergy (service water minus the mains water fed in), the grid
electricity and fuel, the natural inputs (sunlight) and the change of the tank's
stored exergy over the rows it is given. An average of instantaneous ratios is
not an efficiency, because a tank stores exergy.

Basic Workflow
--------------

All time-stepping models follow this pattern:

1. **Import** the class from its module.
2. **Construct** it with explicit keyword arguments (check the signature; the
   argument names differ between models).
3. **Call** ``analyze_steady`` for a snapshot or ``analyze_dynamic`` for a
   simulation.
4. **Read** the returned dictionary or DataFrame. Column names carry their
   unit, for example ``"T_tank_w [°C]"`` and ``"E_heater [W]"``.
5. **Check units** before comparing numbers: the draw fraction, a flow in m³/s
   and a flow in L/min are three different quantities.

Some older classes (``ElectricHeater`` and the cooling/heating heat pumps in
``enex_analysis.enex_engine``) are configured by setting attributes and calling
``system_update()``; see the :doc:`../guides/user-guide`.

Next Steps
----------

* Read the :doc:`../guides/user-guide` for units, the available models and the
  balance output.
* Check the :doc:`../api/index` for detailed API references.
* Learn about the :doc:`../theory/index` behind the calculations.
