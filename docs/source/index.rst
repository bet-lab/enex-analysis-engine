.. Energy-Exergy Analysis Engine documentation master file

==================================
Energy-Exergy Analysis Engine
==================================

.. rst-class:: lead

   **Comprehensive thermodynamic modeling for diverse energy systems through unified energy-exergy analysis**

This Python library enables simultaneous energy (first-law) and exergy (second-law) analysis of various energy conversion systems. Built for researchers, engineers, and educators who need to understand not just how much energy flows through a system, but also the quality and potential of that energy.

.. grid:: 2
    :gutter: 3

    .. grid-item-card:: 🚀 Getting Started
        :link: getting-started/index
        :link-type: doc

        New to the library? Start here for installation and quick start guides.

    .. grid-item-card:: 📚 User Guides
        :link: guides/index
        :link-type: doc

        Comprehensive guides and tutorials for using the library.

    .. grid-item-card:: 🔧 API Reference
        :link: api/index
        :link-type: doc

        Complete API documentation for all classes and functions.

Why Energy-Exergy Analysis?
============================

Traditional energy analysis tells you *how much* energy is used, but not *how well* it's used. Exergy analysis reveals the true thermodynamic efficiency by accounting for energy quality and identifying where irreversibilities occur. Together, energy-exergy analysis provides:

✓ **Complete thermodynamic picture**: Understand both quantity (energy) and quality (exergy) of energy flows

✓ **Inefficiency identification**: Pinpoint where and why energy is being destroyed

✓ **Technology comparison**: Fair comparison between different energy conversion technologies

✓ **Optimization guidance**: Identify the most promising areas for system improvement

Core Capabilities
==================

Unified Balance Calculations
-----------------------------

Every component model automatically calculates three balances:

1. **Energy Balance** (First Law of Thermodynamics): Identifies energy flows and losses

   .. math::
      \\sum \\dot{E}_{in} = \\sum \\dot{E}_{out} + \\dot{E}_{loss}

2. **Entropy Balance** (Second Law of Thermodynamics): Quantifies irreversibilities

   .. math::
      \\sum \\dot{S}_{in} + \\dot{S}_{gen} = \\sum \\dot{S}_{out}

3. **Exergy Balance** (Both First and Second Law): Reveals thermodynamic inefficiencies

   .. math::
      \\sum \\dot{X}_{in} = \\sum \\dot{X}_{out} + \\dot{X}_{destroyed}

   where exergy destruction is related to entropy generation:

   .. math::
      \\dot{X}_{destroyed} = T_0 \\cdot \\dot{S}_{gen}

Quick Start Example
===================

Here's a simple example to get you started:

.. code-block:: python

   from enex_analysis.electric_boiler import ElectricBoiler

   boiler = ElectricBoiler(
       heater_capacity=6000.0,         # [W]
       V_tank_full=0.2,                # [m³]
       T_sup_w_C=10.0,                 # [°C]
       T_tank_w_lower_bound_C=50.0,    # [°C]
       T_tank_w_upper_bound_C=60.0,    # [°C]
       T_tank_w_in_C=10.0,             # [°C]
       T_mix_w_out_C=45.0,             # [°C]
       dV_mix_w_out_max=1.0e-4,        # peak mixed-water flow [m³/s]
       prevent_simultaneous_flow=False,
   )

   # Steady snapshot: ambient (reference) temperature T0 in °C
   result = boiler.analyze_steady(T_tank_w=55.0, T0=10.0, Q_heat_target=4000.0)
   print(f"Electric power input: {result['E_heater [W]']:.2f} W")

For a time-stepping run (``analyze_dynamic``), units and the meaning of the draw
schedule, see :doc:`getting-started/quickstart` and the :doc:`guides/user-guide`.

Energy Systems Supported
=========================

The library provides models for a wide range of energy conversion systems. Each
class is imported from the module that defines it; constructor arguments differ
between classes.

**Domestic Hot Water (DHW) Systems**

* :class:`~enex_analysis.electric_boiler.ElectricBoiler` - Electric resistance heating
* :class:`~enex_analysis.gas_boiler.GasBoiler` - Natural gas combustion boiler
* :class:`~enex_analysis.solar_assisted_gas_boiler.SolarAssistedGasBoiler` - Hybrid solar+gas system
* ``tmhp.air_source_heat_pump_boiler.AirSourceHeatPumpBoiler`` - Air-source heat pump (embedded TMHP)
* ``tmhp.ground_source_heat_pump_boiler.GroundSourceHeatPumpBoiler`` - Ground-source heat pump (embedded TMHP)

**Heat Pump Systems**

* :class:`~enex_analysis.enex_engine.AirSourceHeatPump_cooling` and ``AirSourceHeatPump_heating``
* ``enex_analysis.enex_engine.GroundSourceHeatPumpEmpirical`` - Ground-source heat pump, cooling and heating in one class (the class ``tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`` itself)

**Dynamic System Models**

* :class:`~enex_analysis.components.electric_heater.ElectricHeater` - Transient heat transfer analysis
* :class:`~enex_analysis.tank_stratification_model.StratifiedTankTDMA` - 1D stratified hot-water tank

**Auxiliary Components**

* :class:`~enex_analysis.components.fan.Fan` - Air handling fans with performance curves
* :class:`~enex_analysis.components.pump.Pump` - Fluid circulation pumps

.. toctree::
   :maxdepth: 2
   :caption: Documentation
   :hidden:

   getting-started/index
   guides/index
   api/index
   theory/index

.. toctree::
   :maxdepth: 1
   :caption: Project Links
   :hidden:

   GitHub Repository <https://github.com/bet-lab/enex-analysis-engine>

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
