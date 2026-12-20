"""Electric boiler with a solar thermal collector on a tank loop (``tank_circuit``).

The collector pump draws tank water, heats it in the TMHP
``SolarThermalCollector`` (ISO 9806 efficiency, irradiance on the collector
plane from the sun position) and returns it to the tank.  The coupling is the
shared :class:`enex_analysis.dynamic_context.SolarCollectorTankLoop` adapter:
the collector heat enters the tank balance at the solved tank temperature,
TMHP's collector-loop controller and protections decide when the pump runs,
and the pump electricity enters ``E_tot``/``X_tot`` once.
"""

from __future__ import annotations

from typing import Any

from .dynamic_context import SolarCollectorTankLoop, is_solar_collector
from .electric_boiler import ElectricBoiler
from .solar_site import Site


class EB_STC_tank(ElectricBoiler):
    """``ElectricBoiler`` with a tank-loop solar collector registered as subsystem ``"stc"``.

    Parameters
    ----------
    stc : SolarThermalCollector
        TMHP collector: area and orientation, ISO 9806 coefficients, loop
        flow (``dV_stc_w``, ``None`` for the ISO test flow), pump power,
        controller (``dT_stc_on``/``dT_stc_off``) and protections
        (``T_stc_tank_max``, ``T_stc_boil``, ``T_stc_freeze``,
        ``T_stc_lockout``); see
        :class:`~enex_analysis.dynamic_context.SolarCollectorTankLoop`.
    site : Site
        Location and time zone (:class:`enex_analysis.solar_site.Site`).
    start_time : str, datetime, pandas.Timestamp or numpy.datetime64
        Local standard time of simulation second 0, read as
        :mod:`enex_analysis.solar_site` states; it must be local standard
        midnight.
    **kwargs
        :class:`ElectricBoiler` parameters (``subsystems`` may add more devices).

    ``site`` and ``start_time`` are required: the collector's plane
    irradiance follows the sun at ``start_time + t``.  ``stc``, ``site`` and
    ``start_time`` stay public attributes: the collector, its values and the
    clock are read and checked at the start of every run, so a reassigned
    collector or a changed value applies from the next run.

    Raises
    ------
    TypeError
        If ``stc`` is not a TMHP ``SolarThermalCollector``, or if ``site`` is
        neither ``None`` nor a :class:`~enex_analysis.solar_site.Site`
        (checked before ``start_time``).
    MissingSolarClockError
        If ``site`` or ``start_time`` is ``None``, after a given ``site`` and
        ``start_time`` pass their own checks: a ``start_time`` that is not
        local standard midnight (or no calendar time), or a timezone-aware
        one without ``site``, whose local standard time needs the site's
        offset, is the ``ValueError`` first.
    ValueError
        If ``subsystems`` already contains ``"stc"``, for an invalid collector
        value or start time, or for an invalid value :class:`ElectricBoiler`
        checks.
    """

    def __init__(self, *, stc: Any, site: Site | None, start_time: Any, **kwargs: Any) -> None:
        """Register the collector loop and build the electric boiler."""
        if not is_solar_collector(stc):
            raise TypeError(f"stc must be a SolarThermalCollector instance, got {type(stc)!r}")
        self.stc = stc
        super().__init__(site=site, start_time=start_time, **kwargs)

    def _configured_subsystems(self) -> dict:
        """``subsystems`` plus the collector ``stc`` as subsystem ``"stc"`` (read at every run).

        Raises
        ------
        TypeError
            If ``stc`` is no longer a TMHP ``SolarThermalCollector``.
        ValueError
            If ``subsystems`` contains ``"stc"``, or for invalid collector values.
        """
        subsystems = super()._configured_subsystems()
        if "stc" in subsystems:
            raise ValueError('subsystems must not contain "stc"; pass the collector as stc=')
        subsystems["stc"] = SolarCollectorTankLoop(self.stc)
        return subsystems
