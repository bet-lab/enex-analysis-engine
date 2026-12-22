Energy System Engines
=====================

Complete reference for all energy system classes.

Heat Pump Systems
-----------------
Two different model families share the words "ground source heat pump":

* ``enex_analysis.tmhp.ground_source_heat_pump.GroundSourceHeatPump`` and
  ``enex_analysis.tmhp.air_source_heat_pump.AirSourceHeatPump`` (below) are
  CoolProp refrigerant-cycle models.
* ``enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical`` (see
  `Steady-State Empirical Engine`_) is the EquationFit-based empirical model.
  ``enex_analysis.enex_engine.GroundSourceHeatPump`` is its deprecated old name,
  not the cycle model.

.. autosummary::
   :toctree: generated/
   :recursive:

   enex_analysis.tmhp.air_source_heat_pump
   enex_analysis.tmhp.ground_source_heat_pump

Domestic Hot Water Systems
--------------------------
.. autosummary::
   :toctree: generated/
   :recursive:

   enex_analysis.electric_boiler
   enex_analysis.gas_boiler
   enex_analysis.gas_boiler_tank
   enex_analysis.solar_assisted_gas_boiler

Hybrid Heat Pump Boilers
------------------------
.. autosummary::
   :toctree: generated/
   :recursive:

   enex_analysis.tmhp.air_source_heat_pump_boiler
   enex_analysis.tmhp.ground_source_heat_pump_boiler
   enex_analysis.tmhp.water_source_heat_pump_boiler

Integrated Renewable Systems
----------------------------
.. autosummary::
   :toctree: generated/
   :recursive:

   enex_analysis.tmhp.ashpb_pv_ess
   enex_analysis.tmhp.ashpb_stc_preheat
   enex_analysis.tmhp.ashpb_stc_tank
   enex_analysis.eb_pv_ess
   enex_analysis.eb_stc_preheat
   enex_analysis.eb_stc_tank
   enex_analysis.tmhp.gshpb_pv_ess
   enex_analysis.tmhp.gshpb_stc_preheat
   enex_analysis.tmhp.gshpb_stc_tank

Steady-State Empirical Engine
-----------------------------
Air-source cooling/heating models with empirical COP correlations and the
empirical ground-source model ``GroundSourceHeatPumpEmpirical``.

.. autosummary::
   :toctree: generated/
   :recursive:

   enex_analysis.enex_engine
