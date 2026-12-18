"""Electric boiler with a solar thermal collector on a tank loop (``tank_circuit``).

The collector pump draws tank water, heats it in the TMHP
``SolarThermalCollector`` and returns it to the tank.  The coupling is the
shared :class:`enex_analysis.dynamic_context.SolarCollectorTankLoop` adapter,
so the collector heat enters the tank balance at the solved tank temperature
and the pump electricity enters ``E_tot``/``X_tot`` once.
"""

from __future__ import annotations

from .dynamic_context import STC_T_W_MAX_C, SolarCollectorTankLoop, is_solar_collector
from .electric_boiler import ElectricBoiler


class EB_STC_tank(ElectricBoiler):
    """``ElectricBoiler`` with a tank-loop solar collector registered as subsystem ``"stc"``.

    Parameters
    ----------
    stc : SolarThermalCollector
        TMHP collector; its ``preheat_start_hour``/``preheat_end_hour`` window,
        loop flow ``dV_stc_w`` and pump power ``E_stc_pump`` are used.
    **kwargs
        :class:`ElectricBoiler` parameters (``subsystems`` may add more devices).
    T_stc_w_max_C : float
        Maximum collector water temperature [°C]; an outlet above it stops
        the run with ``RuntimeError``.

    Raises
    ------
    TypeError
        If ``stc`` is not a solar collector.
    ValueError
        If ``subsystems`` already contains ``"stc"``, or for any
        :class:`ElectricBoiler` error.
    """

    def __init__(self, *, stc, T_stc_w_max_C: float = STC_T_W_MAX_C, **kwargs) -> None:
        """Register the collector loop and build the electric boiler."""
        if not is_solar_collector(stc):
            raise TypeError(f"stc must be a SolarThermalCollector instance, got {type(stc)!r}")
        subsystems = dict(kwargs.pop("subsystems", None) or {})
        if "stc" in subsystems:
            raise ValueError('subsystems must not contain "stc"; pass the collector as stc=')
        subsystems["stc"] = SolarCollectorTankLoop(stc, T_max_C=T_stc_w_max_C)
        super().__init__(subsystems=subsystems, **kwargs)
        self._stc = stc
        self.stc = stc
