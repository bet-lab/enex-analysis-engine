"""Electric boiler with a solar thermal collector preheating the mains makeup (``mains_preheat``).

The collector sits in the mains line (TMHP's ``STCPreheat``, see
:class:`~enex_analysis.dynamic_context.SolarCollectorMainsPreheat`): in every
piece in which it is in line for the whole piece it carries exactly the tank
makeup flow of that piece and its outlet is the tank inlet; when the outlet
reaches the storage limit or the boiling protection the collector is
bypassed for the rest of the piece, and a step split at the edge of the
operating window mixes active and idle pieces, so such rows need not show
these identities.  The mains pressure drives the collector: there is no pump
(``E_stc_pump [W]`` is 0) and nothing enters ``E_tot``/``X_tot`` from it.
The collector is the TMHP ``SolarThermalCollector`` (ISO 9806 efficiency,
irradiance on the collector plane from the sun position).
"""

from __future__ import annotations

from typing import Any

from .dynamic_context import SolarCollectorMainsPreheat, is_solar_collector
from .electric_boiler import ElectricBoiler
from .solar_site import Site


class EB_STC_preheat(ElectricBoiler):
    """``ElectricBoiler`` with a mains-preheat collector registered as subsystem ``"stc"``.

    Result columns give the collector inlet (``T_stc_w_in``, mains) and
    outlet (``T_stc_w_out``; ``T_stc_pump_w_out`` is the same temperature, as
    there is no pump).  In a piece in which the collector is in line without
    reaching a limit, ``T_stc_w_out`` equals ``T_tank_w_in``, ``dV_stc``
    equals ``dV_tank_w_in`` and ``stc_duty`` (the in-line share of the piece)
    is 1, see :class:`~enex_analysis.dynamic_context.SolarCollectorMainsPreheat`.
    A step row aggregated from several pieces (an operating window edge
    inside the step) averages both flows over the whole step, so
    ``dV_tank_w_in − dV_stc`` is the time average over the pieces of
    ``(1 − stc_duty) × dV_tank_w_in``: the makeup that entered unheated,
    bypassed within an active piece or during an idle one, which
    ``T_tank_w_in`` averages too.  When every active piece runs at full
    duty, ``dV_stc`` is smaller than ``dV_tank_w_in`` exactly when makeup
    also entered in the idle pieces.

    Parameters
    ----------
    stc : SolarThermalCollector
        TMHP collector; its window ``preheat_start_hour``/``preheat_end_hour``
        (TMHP's ``is_preheat_on``: ``start <= hour < end``, not over midnight,
        at the resolution of every enex window: each edge is rounded
        separately to the nearest microsecond, a breakpoint splits a step
        only when it lies more than 1 µs (``BREAKPOINT_TOL_S``, a float
        comparison) after the step start, before the step end and after the
        previous kept breakpoint, and each piece takes the window's value
        at its midpoint, compared in seconds with the hours as Python floats;
        ``is_preheat_on`` compares the midpoint hour with the hours as stored,
        so the two can differ near an edge or with NumPy hours of lower
        precision)
        and the protections ``T_stc_freeze``, ``T_stc_tank_max`` and
        ``T_stc_boil`` are used.  The pump and loop settings ``E_stc_pump``
        and ``dV_stc_w`` and the controller settings ``dT_stc_on``,
        ``dT_stc_off`` and ``T_stc_lockout`` have no effect in this placement
        and must stay at TMHP's defaults.
    site : Site
        Location and time zone (:class:`enex_analysis.solar_site.Site`).
    start_time : str, datetime, pandas.Timestamp or numpy.datetime64
        Local standard time of simulation second 0, read as
        :mod:`enex_analysis.solar_site` states; it must be local standard
        midnight.
    **kwargs
        :class:`ElectricBoiler` parameters.

    ``stc``, ``site`` and ``start_time`` stay public attributes, read and
    checked at the start of every run.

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
        """Register the preheat collector and build the electric boiler."""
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
        subsystems["stc"] = SolarCollectorMainsPreheat(self.stc)
        return subsystems
