"""Electric storage boiler: resistance heater in a fully mixed hot-water tank.

System chain::

    mains → tank (heater, optional subsystems) → three-way valve ← mains bypass
                                                     → service water

The dynamic model is the shared tank engine of
:mod:`enex_analysis.dynamic_context`; see that module for the balances,
makeup modes and exergy conventions.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .dynamic_context import (
    _CLAIMED,
    _CLAIMED_ENTRIES,
    _MODEL_METHODS,
    StepContext,
    StorageTankModel,
    _new_claim,
    _own_object,
    _RunColumns,
    _tank_core_exergy,
    celsius_K,
    real_number,
)
from .solar_site import Site
from .tmhp import calc_util as cu


class ElectricBoiler(StorageTankModel):
    """Electric resistance storage boiler.

    Parameters
    ----------
    heater_capacity : float
        Rated heater power [W]; the heater is on/off with a hysteresis
        thermostat and may switch off within a step at the upper bound.
    V_tank_full : float
        Tank water volume when full [m³].
    T_sup_w_C : float
        Mains temperature used by the valve bypass [°C].
    T_tank_w_lower_bound_C, T_tank_w_upper_bound_C : float
        Thermostat bounds [°C].
    T_tank_w_in_C : float
        Makeup inlet temperature [°C] (used when no supply schedule is given;
        a supply schedule sets the makeup to the scheduled mains).  While the
        valve can mix (``T_sup_w_C`` below ``T_mix_w_out_C``) it must not lie
        below ``T_sup_w_C``: colder makeup would give the step balance
        several end temperatures (see
        :func:`enex_analysis.dynamic_context.check_makeup_against_bypass`).
    T_mix_w_out_C : float
        Service (mixed) delivery temperature target [°C].
    dV_mix_w_out_max : float
        Service flow at usage fraction 1 [m³/s].
    on_schedule : dict, optional
        ``{"winter": [(start_h, end_h), ...]}`` heater operating windows;
        default always allowed.  A window that opens or closes within a step
        splits the step there (see :mod:`enex_analysis.dynamic_context`), so
        the heater is offered only for the part of the step inside it.
    UA_tank : float
        Loss coefficient to the dead-state air [W/K].
    M_tank_empty : float
        Empty-tank (wall) mass [kg].  Only used together with ``c_tank_wall``;
        it is never multiplied by the specific heat of water.
    C_tank_empty : float
        Wall heat capacity [J/K].  Not scaled by the fill level.
    c_tank_wall : float, optional
        Wall specific heat [J/(kg·K)] for ``M_tank_empty``.
    dV_tank_w_in_refill : float, optional
        Refill rate [m³/s]; required (> 0) when ``prevent_simultaneous_flow``
        is true or ``tank_always_full`` is false.
    tank_always_full : bool
        With ``prevent_simultaneous_flow=False`` the makeup equals the
        withdrawal in every step.
    tank_level_lower_bound, tank_level_upper_bound : float
        Level band for ``tank_always_full=False``.
    prevent_simultaneous_flow : bool
        Default ``False``.  When true, no makeup enters while water is drawn.
    tank_level_min : float
        Minimum level kept in the tank; withdrawal stops there and the
        shortfall is reported as unmet demand.  Default 0.05.
    subsystems : dict, optional
        ``{name: subsystem}`` following the coupling contract of
        :class:`enex_analysis.dynamic_context.Subsystem` (e.g. a TMHP ``UVLamp``,
        whose switching instants split the steps).  At most one subsystem of
        each known kind (solar collector, UV lamp); the name ``"tank"`` and
        columns the model reports itself are reserved.  Kept as the public
        attribute ``subsystems``; the devices and their current ratings are
        read and checked at the start of every run.  A raw solar collector
        must be TMHP's ``SolarThermalCollector`` itself (an instance of a
        subclass is a ``TypeError``).  A TMHP ``UVLamp`` is recognised
        first and wrapped as a lamp, even with a ``step`` of its own; any
        other object with its own callable ``step`` is used as given
        (:func:`~enex_analysis.dynamic_context.adapt_subsystem`), also
        behind a live weak proxy whose object the model can establish (see
        ``TypeError``).
    site : Site, optional
        Location and time zone (:class:`enex_analysis.solar_site.Site`);
        required when a device needs the sun (a solar collector among
        ``subsystems``, or the PV array of :class:`~enex_analysis.eb_pv_ess.EB_PV_ESS`).
    start_time : str, datetime, pandas.Timestamp or numpy.datetime64, optional
        Local standard time of simulation second 0, read as
        :mod:`enex_analysis.solar_site` states; required with ``site``, and it
        must be local standard midnight.  Both are public attributes read at
        every run.

    Attributes
    ----------
    pieces : pandas.DataFrame or None
        Read-only diagnostic: the piece rows of the last successful dynamic
        run (see :class:`enex_analysis.dynamic_context.StorageTankModel`).

    Raises
    ------
    ValueError
        For a ``start_time`` that is not local standard midnight, or is
        timezone-aware while ``site`` is ``None``, an inconsistent makeup
        policy, tank description or wall input,
        a temperature that is not finite and above 0 K (or a lower thermostat
        bound above the upper one), makeup colder than the valve bypass while
        the valve can mix, two subsystems of the same kind or a reserved
        subsystem name.  The same checks run again at every
        ``analyze_dynamic`` and ``analyze_steady`` call.
    TypeError
        If ``site`` is neither ``None`` nor a
        :class:`~enex_analysis.solar_site.Site` (checked before ``start_time``),
        or if a subsystem is neither a TMHP device nor an object with a
        callable ``step``: a raw collector, and the collector of a collector
        adapter given as a subsystem, must be TMHP's
        ``SolarThermalCollector`` itself (named by the subsystem's key and
        checked again at every run).  A subsystem given behind a live weak
        proxy whose object hands back none of the methods the model knows it
        by bound to itself is a ``TypeError`` naming its key, whatever
        ``step`` it has (:func:`~enex_analysis.dynamic_context._identified_type`).
    MissingSolarClockError
        If a device needs the sun and ``site`` or ``start_time`` is missing,
        after a given ``site`` and ``start_time`` pass their own checks: a
        ``start_time`` that is not local standard midnight (or no calendar
        time), or a timezone-aware one without ``site``, whose local standard
        time needs the site's offset, is the ``ValueError`` first.
    """

    _progress_desc = "ElectricBoiler Simulating"
    _SOURCE_COLUMNS = ("heater_is_on", "E_heater [W]", "E_tot [W]")
    _LEDGER_COLUMNS = ("X_heater [W]", "X_tot [W]", "Xc_tank [W]", "X_eff_sys [-]")
    _RATIO_COLUMNS = ("X_eff_sys [-]",)

    def __init__(
        self,
        *,
        heater_capacity: float,
        V_tank_full: float,
        T_sup_w_C: float,
        T_tank_w_lower_bound_C: float,
        T_tank_w_upper_bound_C: float,
        T_tank_w_in_C: float,
        T_mix_w_out_C: float,
        dV_mix_w_out_max: float,
        on_schedule: dict | None = None,
        UA_tank: float = 0.0,
        M_tank_empty: float = 0.0,
        C_tank_empty: float = 0.0,
        c_tank_wall: float | None = None,
        dV_tank_w_in_refill: float | None = None,
        tank_always_full: bool = True,
        tank_level_lower_bound: float = 0.2,
        tank_level_upper_bound: float = 0.8,
        prevent_simultaneous_flow: bool = False,
        tank_level_min: float = 0.05,
        subsystems: dict | None = None,
        site: Site | None = None,
        start_time: Any = None,
    ) -> None:
        """Store and validate the configuration (see class docstring)."""
        self.site = site
        self.start_time = start_time
        self.heater_capacity: float = heater_capacity
        self.V_tank_full: float = V_tank_full
        self.T_sup_w: float = T_sup_w_C
        self.T_tank_w_lower_bound: float = T_tank_w_lower_bound_C
        self.T_tank_w_upper_bound: float = T_tank_w_upper_bound_C
        self.T_tank_w_in_K: float = celsius_K("T_tank_w_in_C", T_tank_w_in_C)
        self.T_mix_w_out_K: float = celsius_K("T_mix_w_out_C", T_mix_w_out_C)
        self.dV_mix_w_out_max: float = dV_mix_w_out_max
        self.on_schedule: dict | None = on_schedule
        self.UA_tank: float = UA_tank
        self.dV_tank_w_in_refill = dV_tank_w_in_refill
        self.tank_always_full: bool = tank_always_full
        self.tank_level_lower_bound: float = tank_level_lower_bound
        self.tank_level_upper_bound: float = tank_level_upper_bound
        self.prevent_simultaneous_flow: bool = prevent_simultaneous_flow
        self.tank_level_min: float = tank_level_min
        self.C_tank_wall: float = self._wall_capacity(M_tank_empty, C_tank_empty, c_tank_wall)
        self.M_tank_empty: float = real_number("M_tank_empty", M_tank_empty)
        self.subsystems: dict = dict(subsystems or {})
        # Validate eagerly so that a bad configuration fails at construction.
        StorageTankModel._claim_and_check(self)

    @property
    def T_sup_w_K(self) -> float:
        """Mains (valve bypass) temperature [K], derived from ``T_sup_w`` [°C].

        Converted like the makeup (:func:`celsius_K`), so equal °C values give
        equal K values whatever their numeric type (a float32 mains is not
        rounded above the same float32 makeup).
        """
        return celsius_K("T_sup_w_C", self.T_sup_w)

    @T_sup_w_K.setter
    def T_sup_w_K(self, value: float) -> None:
        """Set the mains from a K value, checked as given before it is converted (:func:`real_number`).

        Raises
        ------
        ValueError
            If ``value`` is not a real number; ``T_sup_w`` is then unchanged.
        """
        self.T_sup_w = cu.K2C(real_number("T_sup_w_K", value))

    def _number_fields(self) -> dict[str, str]:
        """Tank numbers plus heater power, mains, makeup, service target and thermostat bounds."""
        return {
            **super()._number_fields(),
            "heater_capacity": "heater_capacity",
            "T_sup_w": "T_sup_w_C",
            "T_tank_w_in_K": "T_tank_w_in_K",
            "T_mix_w_out_K": "T_mix_w_out_K",
            "T_tank_w_lower_bound": "T_tank_w_lower_bound_C",
            "T_tank_w_upper_bound": "T_tank_w_upper_bound_C",
        }

    def _configured_subsystems(self) -> dict:
        """The devices of ``subsystems`` (``{name: device}``, read at every run)."""
        return dict(self.subsystems)

    def _validate_parameters(self) -> None:
        """Heater power must be finite and >= 0 (checked on every call, on the stored float).

        Raises
        ------
        ValueError
            For an invalid ``heater_capacity``.
        """
        power = self.heater_capacity
        if not (math.isfinite(power) and power >= 0):
            raise ValueError(f"heater_capacity must be finite and >= 0, got {power}")

    @staticmethod
    def _wall_capacity(M_empty: float, C_empty: float, c_wall: float | None) -> float:
        """Wall heat capacity [J/K] from the wall inputs.

        Result: ``C_tank_empty`` plus ``M_tank_empty · c_tank_wall`` when a wall
        specific heat is given.  A wall mass alone is only accepted next to an
        explicit ``C_tank_empty`` (then it is informational).

        Raises
        ------
        ValueError
            For inputs that are not real numbers (checked as given), negative
            inputs, or a wall mass without ``c_tank_wall`` and without
            ``C_tank_empty``.
        """
        M_empty = real_number("M_tank_empty", M_empty)
        C_empty = real_number("C_tank_empty", C_empty)
        c_wall = None if c_wall is None else real_number("c_tank_wall", c_wall)
        if M_empty < 0 or C_empty < 0 or (c_wall is not None and c_wall < 0):
            raise ValueError("tank wall mass, heat capacity and specific heat must be >= 0")
        if c_wall is not None:
            return C_empty + M_empty * c_wall
        if M_empty > 0 and C_empty == 0:
            raise ValueError(
                "M_tank_empty needs c_tank_wall (wall specific heat [J/(kg K)]) or an explicit "
                "C_tank_empty; it is not multiplied by the specific heat of water"
            )
        return C_empty

    # ------------------------------------------------------------------
    # Steady snapshot
    # ------------------------------------------------------------------

    def _calc_state(self, T_tank_w: float, T0: float, heater_on: bool) -> dict:
        """Fixed-capacity snapshot at a given tank temperature without flows."""
        T_tank_w_K: float = cu.C2K(T_tank_w)
        E_heater: float = self.heater_capacity if heater_on else 0.0
        return {
            "heater_is_on": heater_on,
            "T_tank_w [°C]": T_tank_w,
            "T_sup_w [°C]": self.T_sup_w,
            "T_tank_w_in [°C]": cu.K2C(self.T_tank_w_in_K),
            "T_mix_w_out [°C]": np.nan,
            "T0 [°C]": T0,
            "dV_mix_w_out [m3/s]": np.nan,
            "dV_tank_w_out [m3/s]": np.nan,
            "dV_tank_w_in [m3/s]": np.nan,
            "dV_mix_sup_w_in [m3/s]": np.nan,
            "E_heater [W]": E_heater,
            "Q_tank_loss [W]": self.UA_tank * (T_tank_w_K - cu.C2K(T0)),
            "E_tot [W]": E_heater,
        }

    def analyze_steady(
        self,
        T_tank_w: float,
        T0: float,
        Q_heat_target: float,
        *,
        return_dict: bool = True,
    ) -> dict | pd.DataFrame:
        """Fixed-capacity steady snapshot.

        Result: computed from the arguments and ratings as Python floats (the
        arguments are checked as given, then converted, and only the floats
        are used); the heater is on at full capacity iff the float
        ``Q_heat_target > 0`` (no modulation; the target only decides this and
        is not reported in the snapshot); no tank balance is solved and the loss is reported as 0.
        The exergy columns of the snapshot follow its state columns
        (``Xst_tank = 0``: a snapshot has no start state; flow terms are NaN
        because a snapshot has no flows), except for a model with subsystems,
        whose devices have no steady state: its snapshot carries no exergy
        columns.  Returns a dict, or a one-row DataFrame when ``return_dict``
        is false (same columns, same order).

        Raises
        ------
        TypeError
            As ``validate_configuration``, which the snapshot calls first: for a
            ``site`` that is neither ``None`` nor a
            :class:`~enex_analysis.solar_site.Site`, or a device that
            implements no supported interface; and
            :class:`~enex_analysis.solar_site.MissingSolarClockError` (a
            ``TypeError``) for a device that needs the sun while ``site`` or
            ``start_time`` is ``None``, after the ``start_time`` checks below
            (the clock order of ``validate_configuration``).
        ValueError
            If a configuration value is invalid (see
            ``validate_configuration``: a ``start_time`` that is not local
            standard midnight, or is timezone-aware while ``site`` is
            ``None``, included), ``T_tank_w`` or ``T0`` is not finite and
            above 0 K, or ``Q_heat_target`` is not finite.
        RuntimeError
            As ``validate_configuration``; or if converting the inputs ran
            code that set or deleted a setting of the model, or checked or
            ran it.  The snapshot claims the model from its check to its
            result, so no thread can set a setting, or check or run the
            model, in between; the check is the base check of
            ``validate_configuration``, which a subclass cannot override.
        """
        # From the check to the result the model is claimed: its settings cannot be set (_checked_within, _refuse_setting).
        claim = _new_claim(_own_object(self, _MODEL_METHODS), "takes its steady snapshot")
        try:
            StorageTankModel._checked_within(claim)
            T_tank_w, T0, Q_heat_target = self._check_steady_inputs(T_tank_w, T0, Q_heat_target)
            result: dict = self._calc_state(T_tank_w, T0, Q_heat_target > 0)
            result["Q_tank_loss [W]"] = 0.0
            result["tank_level [-]"] = 1.0
            return self._steady_result(result, return_dict)
        finally:
            if (claim.key, claim) in _CLAIMED_ENTRIES:  # operators only, one look (_CLAIMED)
                del _CLAIMED[claim.key]

    # ------------------------------------------------------------------
    # Dynamic simulation hooks
    # ------------------------------------------------------------------

    def _mains_K(self) -> tuple[float, float]:
        """Constructor mains temperatures ``(bypass, makeup)`` [K]."""
        return self.T_sup_w_K, self.T_tank_w_in_K

    def _temperatures_K(self) -> dict[str, float]:
        """Mains, makeup, service target and thermostat bounds [K]."""
        return {
            "T_sup_w_C": celsius_K("T_sup_w_C", self.T_sup_w),
            "T_tank_w_in_C": self.T_tank_w_in_K,
            "T_mix_w_out_C": self.T_mix_w_out_K,
            "T_tank_w_lower_bound_C": celsius_K("T_tank_w_lower_bound_C", self.T_tank_w_lower_bound),
            "T_tank_w_upper_bound_C": celsius_K("T_tank_w_upper_bound_C", self.T_tank_w_upper_bound),
        }

    def _source_windows(self) -> list[tuple[float, float]]:
        """Heater operating windows (``on_schedule["winter"]``, default always)."""
        return self.on_schedule.get("winter", []) if self.on_schedule else [(0.0, 24.0)]

    def _control(self, ctx: StepContext, is_on_prev: bool) -> tuple[bool, float, float | None]:
        """Thermostat decision from the start-of-piece tank temperature.

        Result: ``(is_on, capacity [W], upper bound [K])``; see
        :meth:`StorageTankModel._thermostat`.
        """
        return self._thermostat(ctx, is_on_prev, self._source_windows(), self.heater_capacity)

    def _source_columns(self, ctx: StepContext, is_on: bool, Q_delivered: float) -> dict:
        """Heater columns: step-average electric power equals heat to the water."""
        return {"heater_is_on": is_on, "E_heater [W]": Q_delivered, "E_tot [W]": Q_delivered}

    # ------------------------------------------------------------------
    # Exergy
    # ------------------------------------------------------------------

    def _postprocess(self, df: pd.DataFrame, columns: _RunColumns, *, snapshot: bool = False) -> pd.DataFrame:
        """Exergy columns of tank, valve and subsystems (formulas documented in IO_DOCS).

        Result: a copy of ``df`` (the run's piece rows, or with ``snapshot``
        the one steady row) with ``X_tot = E_heater + subsystem purchased
        exergy``, ``Xc_tank``, ``Xc_mix`` and exact ``Xst_tank``; the
        efficiency follows in :meth:`_ratio_columns`.  Called once per run
        and per snapshot; nothing else computes exergy.
        """
        if df.empty:
            return df
        df = df.copy()
        T0_K = cu.C2K(df["T0 [°C]"])
        _tank_core_exergy(df, self.C_tank_wall, self.V_tank_full, snapshot=snapshot)
        self._electricity_exergy(df, columns)
        X_sub_tot, X_sub_in, X_sub_out = self._subsystem_exergy(df, T0_K, columns)
        df["X_tot [W]"] = df["E_heater [W]"] + X_sub_tot
        X_in_tank = df["E_heater [W]"] + df["X_tank_w_in [W]"] + X_sub_in
        X_out_tank = df["X_tank_w_out [W]"] + df["X_tank_loss [W]"] + df["Xst_tank [W]"] + X_sub_out
        df["Xc_tank [W]"] = X_in_tank - X_out_tank
        return df

    def _ratio_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Unchanged efficiency definition ``X_eff_sys = X_mix_w_out / X_tot`` (in place)."""
        if not df.empty:
            df["X_eff_sys [-]"] = df["X_mix_w_out [W]"] / df["X_tot [W]"].replace(0, np.nan)
        return df

    def analyze_dynamic(
        self,
        simulation_period_sec: int,
        dt_s: int,
        T_tank_w_init_C: float,
        dhw_usage_schedule,
        T0_schedule,
        I_DN_schedule=None,
        I_dH_schedule=None,
        T_sup_w_schedule=None,
        tank_level_init: float = 1.0,
        result_save_csv_path: str | None = None,
    ) -> pd.DataFrame:
        """Run the dynamic simulation and return one row per step.

        Preconditions: ``simulation_period_sec`` divisible by ``dt_s``; every
        schedule has one value per step; ``dhw_usage_schedule`` holds
        ``("HH:MM", "HH:MM", fraction)`` entries applied every day;
        ``T_sup_w_schedule`` [°C], when given, sets the mains temperature of
        both the valve bypass and the makeup inlet.
        Result: per-step DataFrame with core, subsystem and exergy columns; a
        step split at schedule breakpoints aggregates its pieces
        (``n_pieces [-]``, see :mod:`enex_analysis.dynamic_context`).
        Effects: optionally writes the CSV at ``result_save_csv_path``, then
        sets the read-only diagnostic ``self.pieces``; a run that fails,
        including a failed CSV write, leaves the model state (``pieces``,
        cached results, battery state) as it was. The CSV is written in
        place, so a write that fails part-way may leave that file truncated.

        Raises
        ------
        TypeError
            As ``validate_configuration``, which the run calls first: for a
            ``site`` that is neither ``None`` nor a
            :class:`~enex_analysis.solar_site.Site`, or a device that
            implements no supported interface; and
            :class:`~enex_analysis.solar_site.MissingSolarClockError` (a
            ``TypeError``) for a device that needs the sun while ``site`` or
            ``start_time`` is ``None``, after the ``start_time`` checks below
            (the clock order of ``validate_configuration``).
        ValueError
            For an invalid configuration value (``validate_configuration``: a
            ``start_time`` that is not local standard midnight, or is
            timezone-aware while ``site`` is ``None``, included) or an
            invalid input.
        RuntimeError
            If a step cannot be solved within tolerance; or as
            ``validate_configuration`` and ``_run_dynamic``, for code the run
            calls that checks or runs a model, checks or places a collector
            adapter, or sets or deletes a setting of the model.
        """
        return self._run_dynamic(
            simulation_period_sec,
            dt_s,
            T_tank_w_init_C,
            dhw_usage_schedule,
            T0_schedule,
            I_DN_schedule=I_DN_schedule,
            I_dH_schedule=I_dH_schedule,
            T_sup_w_schedule=T_sup_w_schedule,
            tank_level_init=tank_level_init,
            result_save_csv_path=result_save_csv_path,
        )


__all__ = ["ElectricBoiler"]
