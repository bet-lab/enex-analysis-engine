Photovoltaic and Energy Storage Systems (PV + ESS)
==================================================

Photovoltaic (PV) systems generate electricity from solar irradiance, while Energy Storage Systems (ESS) allow for temporal shifting of this generated power. The integration of PV and ESS enables high-efficiency heat pump operation by maximizing self-consumption.

Weather Inputs and the Array Plane
----------------------------------

The PV array is TMHP's ``PhotovoltaicSystem``. Like the solar thermal collector
(see :doc:`solar_thermal`), it takes the **direct-normal** irradiance
:math:`I_\text{DN}` and the **diffuse-horizontal** irradiance
:math:`I_\text{dH}` and transposes them onto its own plane (``pv_tilt``,
``pv_azimuth``, ground ``albedo``) with the sun position of each step, once
over the whole step (every piece of a split step uses that value). The
model therefore needs the required ``site`` and ``start_time`` inputs, and a
beam that arrives while the sun is below the horizon is dropped and reported
once with a ``BeamBelowHorizonWarning``.

Mathematical Modeling
---------------------

PV Generation
^^^^^^^^^^^^^

Reflection at the module glass is removed with the ASHRAE incidence-angle
modifier of ``b0_pv`` for the beam and its diffuse equivalents for the sky and
ground parts. The irradiance the cells convert is

.. math::

   I_\text{eff,pv} = K_b G_b + K_\text{sky} G_\text{sky} + K_\text{gnd} G_\text{gnd}

(result column ``I_eff_pv [W/m2]``). The cell temperature :math:`T_\text{pv}`
follows from the ambient temperature :math:`T_0`, :math:`I_\text{eff,pv}`, the
absorptivity :math:`\alpha_\text{pv}` and the convective coefficient
:math:`h_o` of both faces,
:math:`T_\text{pv} = T_0 + I_\text{eff,pv} (\alpha_\text{pv} - \eta_\text{pv}) / (2 h_o)`,
and the nominal efficiency is derated with the temperature coefficient
:math:`\beta_\text{pv}`:

.. math::

   \eta_\text{pv,actual} = \eta_\text{pv,ref} \left[1 - \beta_\text{pv} (T_\text{pv} - T_\text{ref})\right]

The DC power :math:`E_\text{pv} = A_\text{pv}\, \eta_\text{pv,actual}\, I_\text{eff,pv}`
then passes the charge controller (efficiency ``eta_ctrl``).

Energy Storage System (ESS)
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ESS (Battery) model accepts charging and discharging requests subject to the physical capacity limits (:math:`C_\text{ess,max}`) and the allowable State of Charge (SOC) boundaries (:math:`SOC_\text{min}` to :math:`SOC_\text{max}`). Internal losses and exergy destruction are computed from the round-trip efficiencies (:math:`\eta_\text{ess,chg}` and :math:`\eta_\text{ess,dis}`).

Dynamic Energy Routing
^^^^^^^^^^^^^^^^^^^^^^

The energy routing between the PV array, ESS, Heat Pump (HP), and the Grid is resolved synchronously at each timestep *after* the total HVAC electrical load (:math:`E_\text{hp,load}`) is evaluated. The 3-way DC energy routing logic functions as follows:

1. **HP Off**: 
   When there is no building demand, all PV generation is routed to charge the ESS. Any overflow beyond the battery's maximum charge rate or capacity is curtailed (dumped).
   
2. **HP On + PV Surplus**: 
   When PV generation exceeds the HP electrical demand, the PV array directly supplies the HP through the inverter. The remaining surplus DC power is used to charge the ESS.

3. **HP On + PV Deficit**: 
   When PV generation is insufficient to meet the HP demand, the PV array provides its maximum output to the inverter. The ESS is discharged to cover the deficit. If the combined PV and ESS output is still insufficient, the remaining shortfall is imported from the external power grid.

The final electrical balance ensures that the grid import (:math:`E_\text{grid}`) strictly covers any unresolved deficit:

.. math::

   E_\text{grid} = \max\left(0, E_\text{hp,load} - \eta_\text{inv} (E_\text{dc,pv} + E_\text{dc,ess,dis})\right)
