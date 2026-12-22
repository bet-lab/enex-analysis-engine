"""Gas boiler with a hot-water storage tank — dynamic model.

System chain::

    mains → [optional mains-preheat collector] → tank ← combustion heat
          (optional tank-loop collector, UV lamp) → three-way valve ← mains bypass
          → service water

The combustor delivers ``Q_comb_w = η · E_NG`` to the tank water; the
exhaust carries ``(1 − η) E_NG`` at ``T_exh``.  The tank, valve, makeup and
storage conventions are those of :mod:`enex_analysis.dynamic_context`.

Exergy topology
---------------
1. Combustor (heat-transfer boundary): ``Xc_comb = X_NG − X_exh − X_comb_w``
   with ``X_NG = 0.93 E_NG`` (chemical exergy factor of natural gas) and
   ``X_comb_w = Q_comb_w (T_tank − T0)/T_tank_K``.  The mains water does not pass
   the combustor, so it is counted once, at the tank inlet.
2. Tank: ``Xc_tank = X_comb_w + X_tank_w_in + subsystem inputs
   − X_tank_w_out − X_tank_loss − Xst_tank − subsystem outputs``.
3. Mixing valve: ``Xc_mix = X_tank_w_out + X_mix_sup_w_in − X_mix_w_out``.
4. Optional collector: ``Xc_stc`` (see the collector adapters).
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
    _SETTING,
    STC_MODES,
    StepContext,
    StorageTankModel,
    _new_claim,
    _own_object,
    _refuse_setting,
    _RunColumns,
    _tank_core_exergy,
    celsius_K,
    heat_exergy,
    is_solar_collector,
    make_solar_subsystem,
    real_number,
)
from .solar_site import Site
from .tmhp import calc_util as cu
from .tmhp.constants import ex_eff_NG
from .tmhp.heat_transfer import calc_simple_tank_UA


class GasBoilerTank(StorageTankModel):
    """Gas-fired boiler with storage tank, optional solar collector and UV lamp.

    Parameters
    ----------
    eta_comb : float
        Combustion (fuel-to-water) efficiency in (0, 1].
    T_exh : float
        Exhaust temperature [°C]; finite and above 0 K.
    burner_capacity : float
        Heat delivered to the water when firing [W] (fuel input is
        ``burner_capacity / eta_comb``).  The burner may switch off within a
        step at the upper thermostat bound.
    r0, H, x_shell, x_ins, k_shell, k_ins, h_o : float
        Tank geometry [m] and insulation properties for the loss coefficient.
    C_tank_wall : float
        Shell heat capacity [J/K] (default 0), not scaled by the level.
    T_tank_w_upper_bound, T_tank_w_lower_bound : float
        Thermostat bounds [°C].
    T_mix_w_out : float
        Service delivery temperature target [°C].
    T_sup_w : float
        Mains temperature [°C] (makeup and valve bypass).
    dV_mix_w_out_max : float
        Service flow at usage fraction 1 [m³/s].
    tank_always_full, tank_level_lower_bound, tank_level_upper_bound,
    dV_tank_w_in_refill, prevent_simultaneous_flow, tank_level_min
        Makeup policy, see :class:`enex_analysis.dynamic_context.RefillPolicy`.
    on_schedule : list of (start_h, end_h), optional
        Burner operating windows; default always allowed.  A window that
        opens or closes within a step splits the step there (see
        :mod:`enex_analysis.dynamic_context`), so the burner is offered only
        for the part of the step inside it.
    stc : SolarThermalCollector, optional
        TMHP's collector, placed according to ``stc_mode``; ``None`` (the
        default) runs without one.  A value that is, or claims to be, a
        ``SolarThermalCollector`` is placed whatever ``step`` it has: it must
        be TMHP's class itself, and an instance of a subclass is a
        ``TypeError``.  Any other value is adapted as a subsystem
        (:func:`~enex_analysis.dynamic_context.adapt_subsystem`): a TMHP
        ``UVLamp``, or an object with a callable ``step`` used as given.
    uv : UVLamp, optional
        TMHP UV lamp; its ``heat_to_water_fraction`` of the electricity heats the tank water.
    stc_mode : str
        ``"tank_circuit"`` (default; a pumped loop on the tank) or
        ``"mains_preheat"`` (the collector in the mains makeup line, driven
        by the mains pressure at the makeup flow, without a pump; see
        :class:`enex_analysis.dynamic_context.SolarCollectorMainsPreheat`).
    stc_schedule : list of (start_h, end_h), optional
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
        precision).
    site : Site, optional
        Location and time zone (:class:`enex_analysis.solar_site.Site`);
        required with a collector.
    start_time : str, datetime, pandas.Timestamp or numpy.datetime64, optional
        Local standard time of simulation second 0, read as
        :mod:`enex_analysis.solar_site` states; required with a collector, and
        it must be local standard midnight.

    ``stc``, ``uv``, ``stc_mode``, ``stc_schedule``, ``site`` and
    ``start_time`` stay public attributes; the devices, their placement,
    windows, ratings and protections are read and checked at the start of
    every run, so a change applies from the next run.

    Attributes
    ----------
    pieces : pandas.DataFrame or None
        Read-only diagnostic: the piece rows of the last successful dynamic
        run (see :class:`enex_analysis.dynamic_context.StorageTankModel`).

    Raises
    ------
    ValueError
        For a ``start_time`` that is not local standard midnight, or is
        timezone-aware while ``site`` is ``None``, an invalid efficiency,
        capacity, makeup policy, tank description,
        ``stc_mode``, or a temperature (exhaust, mains, service target,
        thermostat bounds) that is not finite and above 0 K, or an explicit
        makeup ``T_tank_w_in_K`` colder than the mains while the valve can mix
        (checked again at every run and snapshot).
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

    _progress_desc = "GasBoilerTank Simulating"
    _SOURCE_COLUMNS = (
        "burner_is_on",
        "T_exh [°C]",
        "T_NG [K]",
        "Q_comb_w [W]",
        "E_NG [W]",
        "Q_exh [W]",
        "E_tot [W]",
    )
    _LEDGER_COLUMNS = (
        "X_NG [W]",
        "X_exh [W]",
        "X_comb_w [W]",
        "X_tot [W]",
        "Xc_comb [W]",
        "Xc_tank [W]",
        "X_eff_sys [-]",
    )
    _RATIO_COLUMNS = ("X_eff_sys [-]",)

    def __init__(
        self,
        # 1. Combustion ------------------------------------
        eta_comb: float = 0.9,
        T_exh: float = 70.0,
        burner_capacity: float = 15000.0,
        # 2. Tank geometry / insulation --------------------
        r0: float = 0.2,
        H: float = 0.8,
        x_shell: float = 0.01,
        x_ins: float = 0.10,
        k_shell: float = 25,
        k_ins: float = 0.03,
        h_o: float = 15,
        # 3. Temperature set-points ------------------------
        T_tank_w_upper_bound: float = 65.0,
        T_tank_w_lower_bound: float = 60.0,
        T_mix_w_out: float = 45.0,
        T_sup_w: float = 10.0,
        dV_mix_w_out_max: float = 0.001,
        # 4. Tank water level management -------------------
        tank_always_full: bool = True,
        tank_level_lower_bound: float = 0.5,
        tank_level_upper_bound: float = 1.0,
        dV_tank_w_in_refill: float | None = 0.001,
        prevent_simultaneous_flow: bool = False,
        # 5. Operating schedule ----------------------------
        on_schedule: list[tuple[float, float]] | None = None,
        # 6. Subsystems ------------------------------------
        stc=None,
        uv=None,
        stc_mode: str = "tank_circuit",
        stc_schedule: list[tuple[float, float]] | None = None,
        # 7. Tank details ----------------------------------
        tank_level_min: float = 0.05,
        C_tank_wall: float = 0.0,
        site: Site | None = None,
        start_time: Any = None,
    ):
        """Store and validate the configuration (see class docstring)."""
        self.eta_comb: float = eta_comb
        self.T_exh: float = T_exh
        self.burner_capacity: float = burner_capacity

        geometry = {
            "r0": r0,
            "H": H,
            "x_shell": x_shell,
            "x_ins": x_ins,
            "k_shell": k_shell,
            "k_ins": k_ins,
            "h_o": h_o,
        }
        self.tank_physical: dict = {name: real_number(name, value) for name, value in geometry.items()}
        self.UA_tank: float = calc_simple_tank_UA(**self.tank_physical)
        self.V_tank_full: float = math.pi * self.tank_physical["r0"] ** 2 * self.tank_physical["H"]
        self.C_tank_wall: float = C_tank_wall

        self.T_tank_w_upper_bound: float = T_tank_w_upper_bound
        self.T_tank_w_lower_bound: float = T_tank_w_lower_bound
        self.T_sup_w: float = T_sup_w
        self._T_makeup_K: float | None = None
        self.T_mix_w_out: float = T_mix_w_out
        self.dV_mix_w_out_max: float = dV_mix_w_out_max

        self.tank_always_full: bool = tank_always_full
        self.tank_level_lower_bound: float = tank_level_lower_bound
        self.tank_level_upper_bound: float = tank_level_upper_bound
        self.dV_tank_w_in_refill = dV_tank_w_in_refill
        self.prevent_simultaneous_flow: bool = prevent_simultaneous_flow
        self.tank_level_min: float = tank_level_min

        self.on_schedule: list[tuple[float, float]] = on_schedule if on_schedule is not None else [(0.0, 24.0)]

        self.stc = stc
        self.uv = uv
        self.stc_mode: str = stc_mode
        self.stc_schedule: list[tuple[float, float]] | None = stc_schedule
        self.site = site
        self.start_time = start_time

        StorageTankModel._claim_and_check(self)

    @property
    def use_stc(self) -> bool:
        """Whether a collector is configured (``stc`` is set)."""
        return self.stc is not None

    def _configured_subsystems(self) -> dict:
        """``{"stc": collector, "uv": lamp}`` from the current attributes (read at every run).

        A TMHP collector is placed by ``stc_mode`` on ``stc_schedule`` (see
        :func:`~enex_analysis.dynamic_context.make_solar_subsystem`); any
        other ``stc`` and the lamp are adapted as given.
        """
        subsystems: dict = {}
        if self.stc is not None:
            if is_solar_collector(self.stc):
                subsystems["stc"] = make_solar_subsystem(self.stc, self.stc_mode, self.stc_schedule)
            else:
                subsystems["stc"] = self.stc
        if self.uv is not None:
            subsystems["uv"] = self.uv
        return subsystems

    # -- temperatures: Celsius attributes are the single source --------

    @property
    def T_exh_K(self) -> float:
        """Exhaust temperature [K], derived from ``T_exh`` [°C]."""
        return celsius_K("T_exh", self.T_exh)

    @property
    def T_sup_w_K(self) -> float:
        """Mains temperature [K], derived from ``T_sup_w`` [°C] like every °C input (:func:`celsius_K`)."""
        return celsius_K("T_sup_w", self.T_sup_w)

    @T_sup_w_K.setter
    def T_sup_w_K(self, value: float) -> None:
        """Set the mains from a K value, checked as given before it is converted (``ValueError`` otherwise)."""
        self.T_sup_w = cu.K2C(real_number("T_sup_w_K", value))

    @property
    def T_tank_w_in_K(self) -> float:
        """Makeup inlet temperature [K]: the mains ``T_sup_w`` unless set explicitly.

        While the valve can mix (``T_sup_w`` below ``T_mix_w_out``) an explicit
        value below the mains is rejected at the next run or snapshot (see
        :func:`enex_analysis.dynamic_context.check_makeup_against_bypass`).
        """
        return self.T_sup_w_K if self._T_makeup_K is None else self._T_makeup_K

    @T_tank_w_in_K.setter
    def T_tank_w_in_K(self, value: float) -> None:
        """Set the makeup [K], checked as given and stored as a Python float (``ValueError`` otherwise).

        The value is kept in a private attribute, so the setter itself
        refuses it while the model is claimed (:func:`_refuse_setting`), also
        when it is called directly (``fset``, ``__set__``); called so, it
        takes the model itself (``TypeError`` for a weak proxy).
        """
        token = object()
        try:
            _refuse_setting(self, "T_tank_w_in_K", token)
            self._T_makeup_K = real_number("T_tank_w_in_K", value)
        finally:
            if token in _SETTING:  # operators only (_SETTING)
                del _SETTING[token]

    @property
    def T_mix_w_out_K(self) -> float:
        """Service target [K], derived from ``T_mix_w_out`` [°C]."""
        return celsius_K("T_mix_w_out", self.T_mix_w_out)

    @T_mix_w_out_K.setter
    def T_mix_w_out_K(self, value: float) -> None:
        """Set the service target from a K value, checked as given before it is converted (``ValueError`` otherwise)."""
        self.T_mix_w_out = cu.K2C(real_number("T_mix_w_out_K", value))

    def _number_fields(self) -> dict[str, str]:
        """Tank numbers plus burner, exhaust, mains, service target and thermostat bounds."""
        names = (
            *("eta_comb", "burner_capacity", "T_exh", "T_sup_w", "T_mix_w_out"),
            *("T_tank_w_lower_bound", "T_tank_w_upper_bound"),
        )
        return {**super()._number_fields(), **{name: name for name in names}}

    def _validate_parameters(self) -> None:
        """Combustion efficiency in (0, 1] and a finite, non-negative burner capacity (checked on every call).

        Raises
        ------
        ValueError
            For an invalid ``eta_comb``, ``burner_capacity`` or ``stc_mode``.
        """
        if self.stc_mode not in STC_MODES:
            raise ValueError(f"stc_mode must be one of {STC_MODES}, got {self.stc_mode!r}")
        eta_comb = self.eta_comb
        if not 0 < eta_comb <= 1:
            raise ValueError(f"eta_comb must be in (0, 1], got {eta_comb}")
        burner = self.burner_capacity
        if not (math.isfinite(burner) and burner >= 0):
            raise ValueError(f"burner_capacity must be finite and >= 0, got {burner}")

    # =============================================================
    # Steady snapshot
    # =============================================================

    def _combustion(self, Q_comb_w: float) -> dict:
        """Fuel and exhaust rates [W] for heat ``Q_comb_w`` delivered to the water."""
        E_NG = Q_comb_w / self.eta_comb
        return {"Q_comb_w [W]": Q_comb_w, "E_NG [W]": E_NG, "Q_exh [W]": (1.0 - self.eta_comb) * E_NG}

    def analyze_steady(
        self,
        T_tank_w: float,
        T0: float,
        Q_heat_target: float,
        *,
        return_dict: bool = True,
    ) -> dict | pd.DataFrame:
        """Fixed-capacity steady snapshot of the burner at a given tank temperature.

        Result: the burner fires at ``burner_capacity`` iff ``Q_heat_target > 0``
        (compared as the float of the checked argument; the target only
        decides this and is not reported in the snapshot);
        no tank balance is solved, no water flows (flows and the mixed
        temperature are NaN, the inlet is the mains) and the loss is reported
        as 0.  The exergy columns of the snapshot follow its state columns
        (``Xst_tank = 0``: a snapshot has no start state; flow terms are NaN),
        except with a collector or UV lamp, whose devices have no steady
        state: then the snapshot carries no exergy columns.  Returns a dict,
        or a one-row DataFrame when ``return_dict`` is false (same columns).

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
            on = Q_heat_target > 0
            result = {
                "burner_is_on": on,
                "T_tank_w [°C]": T_tank_w,
                "T_sup_w [°C]": self.T_sup_w,
                "T_tank_w_in [°C]": cu.K2C(self.T_tank_w_in_K),
                "T_mix_w_out [°C]": np.nan,
                "dV_mix_w_out [m3/s]": np.nan,
                "dV_tank_w_out [m3/s]": np.nan,
                "dV_tank_w_in [m3/s]": np.nan,
                "dV_mix_sup_w_in [m3/s]": np.nan,
                "T_exh [°C]": self.T_exh,
                "T0 [°C]": T0,
                "T_NG [K]": cu.C2K(T0) / (1.0 - ex_eff_NG),
                "Q_tank_loss [W]": 0.0,
                "tank_level [-]": 1.0,
            }
            result.update(self._combustion(self.burner_capacity if on else 0.0))
            result["E_tot [W]"] = result["E_NG [W]"]
            return self._steady_result(result, return_dict)
        finally:
            if (claim.key, claim) in _CLAIMED_ENTRIES:  # operators only, one look (_CLAIMED)
                del _CLAIMED[claim.key]

    # =============================================================
    # Dynamic hooks
    # =============================================================

    def _mains_K(self) -> tuple[float, float]:
        """Constructor mains temperature for bypass and makeup [K]."""
        return self.T_sup_w_K, self.T_tank_w_in_K

    def _temperatures_K(self) -> dict[str, float]:
        """Exhaust, mains, service target and thermostat bounds [K]."""
        return {
            "T_exh": celsius_K("T_exh", self.T_exh),
            "T_sup_w": celsius_K("T_sup_w", self.T_sup_w),
            "T_tank_w_in_K": self.T_tank_w_in_K,
            "T_mix_w_out": celsius_K("T_mix_w_out", self.T_mix_w_out),
            "T_tank_w_lower_bound": celsius_K("T_tank_w_lower_bound", self.T_tank_w_lower_bound),
            "T_tank_w_upper_bound": celsius_K("T_tank_w_upper_bound", self.T_tank_w_upper_bound),
        }

    def _source_windows(self) -> list[tuple[float, float]]:
        """Burner operating windows."""
        return self.on_schedule

    def _control(self, ctx: StepContext, is_on_prev: bool) -> tuple[bool, float, float | None]:
        """Burner thermostat from the start-of-piece temperature: ``(on, capacity, cutoff K)``.

        See :meth:`StorageTankModel._thermostat`.
        """
        return self._thermostat(ctx, is_on_prev, self._source_windows(), self.burner_capacity)

    def _source_columns(self, ctx: StepContext, is_on: bool, Q_delivered: float) -> dict:
        """Combustor columns for the delivered step-average heat."""
        cols = {
            "burner_is_on": is_on,
            "T_exh [°C]": self.T_exh,
            "T_NG [K]": ctx.T0_K / (1.0 - ex_eff_NG),
        }
        cols.update(self._combustion(Q_delivered))
        cols["E_tot [W]"] = cols["E_NG [W]"]
        return cols

    # =============================================================
    # Main dynamic simulation
    # =============================================================

    def analyze_dynamic(
        self,
        simulation_period_sec: int,
        dt_s: int,
        T_tank_w_init_C: float,
        dhw_usage_schedule,
        T0_schedule,
        tank_level_init: float = 1.0,
        result_save_csv_path: str | None = None,
        *,
        I_DN_schedule=None,
        I_dH_schedule=None,
        T_sup_w_schedule=None,
    ) -> pd.DataFrame:
        """Run the dynamic simulation and return one row per step.

        Preconditions: ``simulation_period_sec`` divisible by ``dt_s``; every
        schedule has one value per step; DHW entries repeat every day;
        irradiance schedules [W/m²] feed the collector; ``T_sup_w_schedule``
        [°C] overrides the mains temperature per step.
        Result: per-step DataFrame including exergy columns; a step split at
        schedule breakpoints aggregates its pieces (``n_pieces [-]``, see
        :mod:`enex_analysis.dynamic_context`).
        Effects: optionally writes ``result_save_csv_path``, then sets the
        read-only diagnostic ``self.pieces``; a run that fails, including a
        failed CSV write, leaves the model state (``pieces``, cached results)
        as it was. The CSV is written in place, so a write that fails
        part-way may leave that file truncated.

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

    # =============================================================
    # Exergy post-processing
    # =============================================================

    def _postprocess(self, df: pd.DataFrame, columns: _RunColumns, *, snapshot: bool = False) -> pd.DataFrame:
        """Compute the gas-boiler exergy columns (topology in the module docstring).

        Result: a copy of ``df`` (the run's piece rows, or with ``snapshot``
        the one steady row) with fuel, exhaust, combustor, tank, valve and
        subsystem exergy columns; ``X_tot = X_NG + subsystem purchased
        exergy``.  The efficiency follows in :meth:`_ratio_columns`.  Called
        once per run and per snapshot; nothing else computes exergy.
        """
        if df.empty:
            return df
        df = df.copy()
        T0_K = cu.C2K(df["T0 [°C]"])

        df["X_NG [W]"] = ex_eff_NG * df["E_NG [W]"]
        df["X_exh [W]"] = heat_exergy(df["Q_exh [W]"], df["T_exh [°C]"], df["T0 [°C]"])
        df["X_comb_w [W]"] = heat_exergy(df["Q_comb_w [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])
        _tank_core_exergy(df, self.C_tank_wall, self.V_tank_full, snapshot=snapshot)
        self._electricity_exergy(df, columns)
        X_sub_tot, X_sub_in, X_sub_out = self._subsystem_exergy(df, T0_K, columns)

        df["X_tot [W]"] = df["X_NG [W]"] + X_sub_tot
        df["Xc_comb [W]"] = df["X_NG [W]"] - df["X_exh [W]"] - df["X_comb_w [W]"]
        X_in_tank = df["X_comb_w [W]"] + df["X_tank_w_in [W]"] + X_sub_in
        X_out_tank = df["X_tank_w_out [W]"] + df["X_tank_loss [W]"] + df["Xst_tank [W]"] + X_sub_out
        df["Xc_tank [W]"] = X_in_tank - X_out_tank
        return df

    def _ratio_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Unchanged efficiency definition ``X_eff_sys = X_comb_w / X_tot`` (in place)."""
        if not df.empty:
            df["X_eff_sys [-]"] = df["X_comb_w [W]"] / df["X_tot [W]"].replace(0, np.nan)
        return df
