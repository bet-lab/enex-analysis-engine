"""Electric boiler with a solar thermal collector preheating the mains makeup (``mains_preheat``).

In every piece in which the collector runs (see
:class:`~enex_analysis.dynamic_context.SolarCollectorMainsPreheat`) it carries
exactly the tank makeup flow of that piece and its post-pump outlet is the
tank inlet; a step split at the edge of the operating window mixes active and
idle pieces, so its row need not show these identities.  The coupling is the shared
:class:`enex_analysis.dynamic_context.SolarCollectorMainsPreheat` adapter; the
pump electricity enters ``E_tot``/``X_tot`` once.
"""

from __future__ import annotations

from .dynamic_context import STC_T_W_MAX_C, SolarCollectorMainsPreheat, is_solar_collector
from .electric_boiler import ElectricBoiler


class EB_STC_preheat(ElectricBoiler):
    """``ElectricBoiler`` with a mains-preheat collector registered as subsystem ``"stc"``.

    Result columns distinguish the collector inlet (``T_stc_w_in``, mains), the
    collector outlet before the pump (``T_stc_w_out``) and after the pump
    (``T_stc_pump_w_out``).  In a piece in which the collector runs,
    ``T_stc_pump_w_out`` equals ``T_tank_w_in`` and ``dV_stc`` equals
    ``dV_tank_w_in`` (the average collector flow; the pump runs at its rated
    flow for the duty ``stc_duty`` when the makeup is smaller, see
    :class:`~enex_analysis.dynamic_context.SolarCollectorMainsPreheat`).  A
    step row aggregated from active and idle pieces (operating window edge
    inside the step) reports a smaller ``dV_stc`` than ``dV_tank_w_in`` and an
    inlet ``T_tank_w_in`` that also averages the unheated makeup.
    ``T_stc_w_max_C`` [°C] bounds the collector water temperature; an outlet
    above it stops the run with ``RuntimeError``.

    Raises
    ------
    TypeError
        If ``stc`` is not a solar collector.
    ValueError
        If ``subsystems`` already contains ``"stc"``, or for any
        :class:`ElectricBoiler` error.
    """

    def __init__(self, *, stc, T_stc_w_max_C: float = STC_T_W_MAX_C, **kwargs) -> None:
        """Register the preheat collector and build the electric boiler."""
        if not is_solar_collector(stc):
            raise TypeError(f"stc must be a SolarThermalCollector instance, got {type(stc)!r}")
        subsystems = dict(kwargs.pop("subsystems", None) or {})
        if "stc" in subsystems:
            raise ValueError('subsystems must not contain "stc"; pass the collector as stc=')
        subsystems["stc"] = SolarCollectorMainsPreheat(stc, T_max_C=T_stc_w_max_C)
        super().__init__(subsystems=subsystems, **kwargs)
        self._stc = stc
        self.stc = stc
