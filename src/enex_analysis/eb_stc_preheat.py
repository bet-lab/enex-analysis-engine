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
    inside the step) averages both flows over the whole step: ``dV_stc`` is
    smaller than ``dV_tank_w_in`` exactly when makeup also entered in the
    idle pieces, unheated, and ``T_tank_w_in`` then averages that unheated
    makeup too; without makeup in the idle pieces both averages are equal.
    ``T_stc_w_max_C`` [°C] bounds the collector water temperature; an outlet
    above it stops the run with ``RuntimeError``.  ``stc`` and
    ``T_stc_w_max_C`` stay public attributes, read and checked at the start
    of every run.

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
        self.stc = stc
        self.T_stc_w_max_C: float = T_stc_w_max_C
        super().__init__(**kwargs)

    def _number_fields(self) -> dict[str, str]:
        """Electric-boiler numbers plus the collector temperature limit ``T_stc_w_max_C``."""
        return {**super()._number_fields(), "T_stc_w_max_C": "T_stc_w_max_C"}

    def _configured_subsystems(self) -> dict:
        """``subsystems`` plus the collector ``stc`` as subsystem ``"stc"`` (read at every run).

        Raises
        ------
        TypeError
            If ``stc`` is no longer a solar collector.
        ValueError
            If ``subsystems`` contains ``"stc"``, or for invalid collector
            ratings (``dV_stc_w``, ``E_stc_pump``) or ``T_stc_w_max_C``.
        """
        subsystems = super()._configured_subsystems()
        if "stc" in subsystems:
            raise ValueError('subsystems must not contain "stc"; pass the collector as stc=')
        subsystems["stc"] = SolarCollectorMainsPreheat(self.stc, T_max_C=self.T_stc_w_max_C)
        return subsystems
