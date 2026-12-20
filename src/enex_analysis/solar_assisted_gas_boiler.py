"""Solar-assisted gas boiler — public alias of :class:`GasBoilerTank` with a collector.

System chain (tank circuit)::

    tank ⇄ solar collector loop;  combustor → tank → three-way valve → service

or (mains preheat)::

    mains → solar collector → tank ← combustor;  tank → three-way valve → service

All physics lives in :class:`enex_analysis.gas_boiler_tank.GasBoilerTank`;
this subclass keeps the historical constructor (``preheat_schedule`` and
constructor-level irradiance schedules) and positional ``analyze_dynamic``
signature.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .gas_boiler_tank import GasBoilerTank
from .solar_site import Site


class SolarAssistedGasBoiler(GasBoilerTank):
    """Gas boiler with a solar thermal collector (``tank_circuit`` or ``mains_preheat``).

    Parameters are those of :class:`GasBoilerTank` plus

    preheat_schedule : list of (start_h, end_h), optional
        Hour windows in which the collector may run (a window whose start is
        after its end runs over midnight).  Default ``None``: a tank-circuit
        collector is governed by its controller alone, a mains-preheat
        collector by its own ``preheat_start_hour`` / ``preheat_end_hour``
        window, read as TMHP's ``is_preheat_on`` (``start <= hour < end``,
        not over midnight; at the resolution of every enex window: each edge is rounded
        separately to the nearest microsecond, a breakpoint splits a step
        only when it lies more than 1 µs (``BREAKPOINT_TOL_S``, a float
        comparison) after the step start, before the step end and after the
        previous kept breakpoint, and each piece takes the window's value
        at its midpoint, compared in seconds with the hours as Python floats;
        ``is_preheat_on`` compares the midpoint hour with the hours as stored,
        so the two can differ near an edge or with NumPy hours of lower
        precision).  A public attribute (``stc_schedule`` is
        the same list), read at every run.
    I_DN_schedule, I_dH_schedule : array-like, optional
        Default irradiance schedules [W/m²] used when ``analyze_dynamic`` is
        called without them.
    site, start_time
        Location and clock of the run, required with a collector (see
        :class:`GasBoilerTank` and :mod:`enex_analysis.solar_site`).

    Raises
    ------
    ValueError
        For an unsupported ``stc_mode`` or an invalid value
        :class:`GasBoilerTank` checks.
    TypeError
        If ``site`` is neither ``None`` nor a
        :class:`~enex_analysis.solar_site.Site` (checked before ``start_time``),
        or if ``stc`` is not ``None`` and is neither TMHP's
        ``SolarThermalCollector`` itself nor a lamp or an object with a
        callable ``step`` (a collector subclass is rejected by name even with
        its own ``step``; checked again at every run), or if ``stc`` or
        ``uv`` is a live weak proxy whose object the model cannot establish
        (:func:`~enex_analysis.dynamic_context._identified_type`).
    MissingSolarClockError
        If a collector is configured and ``site`` or ``start_time`` is
        missing, after a given ``site`` and ``start_time`` pass their own checks: a
        ``start_time`` that is not local standard midnight (or no calendar
        time), or a timezone-aware one without ``site``, whose local standard
        time needs the site's offset, is the ``ValueError`` first.
    """

    _progress_desc = "SolarAssistedGasBoiler Simulating"

    @property
    def stc_schedule(self) -> list[tuple[float, float]] | None:  # type: ignore[override]
        """The collector operating windows: the same list as ``preheat_schedule`` (read at every run)."""
        return self.preheat_schedule

    @stc_schedule.setter
    def stc_schedule(self, value: list[tuple[float, float]] | None) -> None:
        self.preheat_schedule = value

    def __init__(
        self,
        eta_comb: float = 0.9,
        T_exh: float = 70.0,
        burner_capacity: float = 15000.0,
        r0: float = 0.2,
        H: float = 0.8,
        x_shell: float = 0.01,
        x_ins: float = 0.10,
        k_shell: float = 25,
        k_ins: float = 0.03,
        h_o: float = 15,
        T_tank_w_upper_bound: float = 65.0,
        T_tank_w_lower_bound: float = 60.0,
        T_mix_w_out: float = 45.0,
        T_sup_w: float = 10.0,
        dV_mix_w_out_max: float = 0.001,
        tank_always_full: bool = True,
        tank_level_lower_bound: float = 0.5,
        tank_level_upper_bound: float = 1.0,
        dV_tank_w_in_refill: float | None = 0.001,
        prevent_simultaneous_flow: bool = False,
        on_schedule: list[tuple[float, float]] | None = None,
        stc=None,
        uv=None,
        stc_mode: str = "tank_circuit",
        preheat_schedule: list[tuple[float, float]] | None = None,
        I_DN_schedule=None,
        I_dH_schedule=None,
        tank_level_min: float = 0.05,
        C_tank_wall: float = 0.0,
        site: Site | None = None,
        start_time: Any = None,
    ):
        """Build the shared gas-tank model with the collector on ``preheat_schedule``."""
        self.preheat_schedule = list(preheat_schedule) if preheat_schedule is not None else None
        super().__init__(
            eta_comb=eta_comb,
            T_exh=T_exh,
            burner_capacity=burner_capacity,
            r0=r0,
            H=H,
            x_shell=x_shell,
            x_ins=x_ins,
            k_shell=k_shell,
            k_ins=k_ins,
            h_o=h_o,
            T_tank_w_upper_bound=T_tank_w_upper_bound,
            T_tank_w_lower_bound=T_tank_w_lower_bound,
            T_mix_w_out=T_mix_w_out,
            T_sup_w=T_sup_w,
            dV_mix_w_out_max=dV_mix_w_out_max,
            tank_always_full=tank_always_full,
            tank_level_lower_bound=tank_level_lower_bound,
            tank_level_upper_bound=tank_level_upper_bound,
            dV_tank_w_in_refill=dV_tank_w_in_refill,
            prevent_simultaneous_flow=prevent_simultaneous_flow,
            on_schedule=on_schedule,
            stc=stc,
            uv=uv,
            stc_mode=stc_mode,
            stc_schedule=self.preheat_schedule,
            tank_level_min=tank_level_min,
            C_tank_wall=C_tank_wall,
            site=site,
            start_time=start_time,
        )
        self.I_DN_schedule = I_DN_schedule
        self.I_dH_schedule = I_dH_schedule

    def analyze_dynamic(  # type: ignore[override]
        self,
        simulation_period_sec: int,
        dt_s: int,
        T_tank_w_init_C: float,
        dhw_usage_schedule,
        T0_schedule,
        I_DN_schedule=None,
        I_dH_schedule=None,
        tank_level_init: float = 1.0,
        result_save_csv_path: str | None = None,
        T_sup_w_schedule=None,
    ) -> pd.DataFrame:
        """Run :meth:`GasBoilerTank.analyze_dynamic` with the historical argument order.

        Irradiance schedules default to the constructor's, then to zero.
        Raises as :meth:`GasBoilerTank.analyze_dynamic`.
        """
        return super().analyze_dynamic(
            simulation_period_sec,
            dt_s,
            T_tank_w_init_C,
            dhw_usage_schedule,
            T0_schedule,
            tank_level_init,
            result_save_csv_path,
            I_DN_schedule=I_DN_schedule if I_DN_schedule is not None else self.I_DN_schedule,
            I_dH_schedule=I_dH_schedule if I_dH_schedule is not None else self.I_dH_schedule,
            T_sup_w_schedule=T_sup_w_schedule,
        )
