"""Shared dynamic simulation engine for fully mixed hot-water storage tanks.

This module holds everything the dynamic tank models (``ElectricBoiler`` and
its hybrids, ``GasBoilerTank`` and ``SolarAssistedGasBoiler``) share:

* per-step context and control containers (:class:`StepContext`,
  :class:`ControlState`);
* the tank description (:class:`TankProperties`) and makeup policy
  (:class:`RefillPolicy`, :class:`MakeupPlan`);
* the implicit per-step solve (:func:`tank_mass_energy_residual`,
  :func:`solve_tank_step`), which returns one :class:`TankStepState` from which
  every result column of the step is built;
* the single subsystem coupling contract (:class:`Subsystem`) and adapters for
  the TMHP ``SolarThermalCollector`` in the two supported placements;
* exergy post-processing of the tank, valve and subsystems; and
* :class:`StorageTankModel`, the time-stepping driver.

Tank model
----------
The tank is a single fully mixed node with a wall at the water temperature.
Its heat capacity at fill level ``L`` is ``C(L) = C_wall + ρ c V_full L``.
Each step of width ``dt`` is integrated with backward Euler::

    C(L1) T1 − C(L0) T0 = dt [Q_source + Q_sub + ρ c (V̇_in T_in − V̇_out T1) − UA (T1 − T_amb)]
    (L1 − L0) V_full     = dt (V̇_in − V̇_out)

The hot-water withdrawal ``V̇_out`` follows the three-way valve at the solved
temperature ``T1`` and is limited to the water above the minimum level.  Any
service demand that cannot be met is reported as unmet flow and unmet heat.

Sub-steps at schedule breakpoints
---------------------------------
Every time schedule of a model (service-water draws, heat-source and
collector operating windows, UV lamp switching) is piecewise constant.  A
step ``[t, t + dt)`` that contains a breakpoint of any of them is split at
those breakpoints into *pieces*; each piece is solved with the balances above
(width ``dt_k``) and the piece's constant inputs, the thermostat and refill
decisions are taken at the start of each piece, and the in-piece thermostat
cutoff is handed to the next piece exactly as between steps.  A step without
a breakpoint is one piece and is solved exactly as before.

The reported row of a step aggregates its pieces: rates (flows, powers, heat
and exergy rates, duties) are time averages ``Σ x_k dt_k / dt``; tank states
are those at the start of the first and the end of the last piece; stream
temperatures are averages weighted by their flow, so every energy balance of
the row closes with the reported columns; residuals are summed.  Each piece's
exergy balance closes on its own and the step's is their time average.

Every exergy column is computed once, inside the run, from the run's own
piece states; no function takes a result frame back as input.  The pieces
of the last successful run are kept as the read-only diagnostic
``model.pieces`` (a failed run leaves them, and every other result of the
previous run, unchanged).  The device configuration (subsystems, PV,
collector ratings, lamp switching) is read from the model's public
attributes and validated at the start of every run.

Exergy
------
Specific thermal exergy is ``b(T) = T − T0 − T0 ln(T/T0)`` per unit heat
capacity.  Stored exergy over a step is ``(B_end − B_start)/dt`` with
``B = C(L) b(T)``, both inventories evaluated with the dead state of that step.
When the dead state changes between steps, the inventory revaluation caused by
the change of ``T0`` is therefore *not* reported as storage; each step's
balance is closed at its own dead state.  The dead state is constant within a
step, so the storage of a split step is the sum of its pieces' inventory
differences.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import numbers
import struct
import sys
import threading
import types
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import partial, partialmethod
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from tqdm import tqdm

from . import tdma
from .solar_site import (
    _NOT_FOUND,
    SITE_FIELDS,
    BeamLog,
    MissingSolarClockError,
    SolarClock,
    _check_site,
    _first_in_mro,
    _instance_dictionary,
    _is_data_descriptor,
    _mro,
    _namespace,
    _type_defines,
    calendar_time,
    check_device_type,
    local_midnight,
    plain_sky_model,
    reject_own_methods,
)
from .tmhp import calc_util as cu
from .tmhp._stc_scenarios import (
    SINK_LIMIT_TOL_K,
    STAGNATION_RELEASE_K,
    STC_CONTROLLER_STATE0,
    TANK_LIMIT_RAMP_K,
    TANK_LIMIT_RESTART_K,
    WATER_FREEZE_K,
)
from .tmhp.constants import c_w, rho_w
from .tmhp.subsystems import SolarThermalCollector, UVLamp

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

RHO_C_W: float = rho_w * c_w
"""Volumetric heat capacity of water [J/(m³·K)]."""

SECONDS_PER_DAY: int = 86400
LEVEL_TOL: float = 1e-9
"""Tolerance for level comparisons in the makeup controller [-]."""
THERMOSTAT_TOL_K: float = 1e-9
"""Tolerance of the thermostat bounds [K]: a tank within this distance of a
bound counts as having reached it, so a round-off below the upper bound after
an in-step cutoff does not keep the heat source on."""
BREAKPOINT_TOL_S: float = 1e-6
"""Threshold [s] of the step splitting: a schedule breakpoint ``t`` splits the step ``[t0, t1)``
only when ``t0 + BREAKPOINT_TOL_S < t < t1 - BREAKPOINT_TOL_S`` and, among the sorted breakpoints,
``t - previous > BREAKPOINT_TOL_S`` for the previous kept one, each compared in float arithmetic
(:meth:`PeriodicSchedule.breakpoints`, :meth:`StorageTankModel._breakpoints`); a breakpoint exactly
1 µs from a step edge does not split it.  Hour windows are rounded to the microsecond first
(:func:`hour_window_schedule`), so the float differences of rounded edges fall on either side of
the threshold: 2.000001 − 2.0 s exceeds it, 1.000001 − 1.0 s does not."""


# ------------------------------------------------------------------
# Per-timestep context
# ------------------------------------------------------------------


@dataclass
class StepContext:
    """Per-timestep context (time, environment, demand, start-of-step state).

    The engine builds one context per *piece* of a step (see the module
    docstring): ``current_time_s`` and ``dt_s`` then describe the piece, and
    no schedule changes within ``[current_time_s, current_time_s + dt_s)``.

    Attributes
    ----------
    n : int
        Current step index.
    current_time_s : float
        Elapsed simulation time at the start of the step (piece) [s].
    current_hour : float
        Elapsed simulation time [h].
    hour_of_day : float
        Hour within the current day (0–24, repeating).
    T0 : float
        Dead-state / outdoor-air temperature [°C].
    T0_K : float
        Dead-state temperature [K].
    activation_flags : dict[str, bool]
        Free-form per-step flags for subsystems (unused by the core models).
    T_tank_w_K : float
        Tank water temperature at the start of the step [K].
    tank_level : float
        Fractional tank fill level at the start of the step (0–1).
    dV_mix_w_out : float
        Requested service (mixed) water flow [m³/s].
    I_DN : float
        Direct-normal irradiance on the collector plane [W/m²].
    I_dH : float
        Diffuse-horizontal irradiance [W/m²].
    T_sup_w_K : float
        Mains water temperature of this step [K].
    dt_s : float
        Step (piece) width [s].
    step_time_s, step_dt_s : float or None
        Start and width of the whole step the piece belongs to [s] (``None``:
        the piece is the step).  The irradiance of a step is a measured
        interval mean, so the solar devices transpose it once over the whole
        step (:attr:`solar_interval`) and every piece of the step uses that value.
    """

    n: int
    current_time_s: float
    current_hour: float
    hour_of_day: float
    T0: float
    T0_K: float
    activation_flags: dict
    T_tank_w_K: float
    tank_level: float
    dV_mix_w_out: float
    I_DN: float = 0.0
    I_dH: float = 0.0
    T_sup_w_K: float = 288.15
    dt_s: float = 0.0
    step_time_s: float | None = None
    step_dt_s: float | None = None

    @property
    def mid_time_s(self) -> float:
        """Midpoint of the step (piece) [s], where its schedules are evaluated."""
        return self.current_time_s + 0.5 * self.dt_s

    @property
    def solar_interval(self) -> tuple[float, float]:
        """``(start, width)`` [s] of the weather interval the piece's irradiance describes: its whole step."""
        if self.step_time_s is None or self.step_dt_s is None:
            return self.current_time_s, self.dt_s
        return self.step_time_s, self.step_dt_s


@dataclass
class ControlState:
    """Heat-source and makeup decisions taken at the start of a step.

    Attributes
    ----------
    is_on : bool
        Whether the heat source is enabled by its controller.
    Q_heat_source : float
        Heat-source capacity offered to the tank this step [W]; the delivered
        step average may be lower when the thermostat switches off within the step.
    dV_tank_w_in_ctrl : float | None
        Makeup flow limit [m³/s]: ``None`` when makeup equals withdrawal
        (always-full tank), ``0.0`` when no makeup is allowed, otherwise the
        refill rate.
    result : dict
        Free-form model-specific values (kept for subclasses).
    makeup_plan : MakeupPlan | None
        The full makeup decision for the step.
    dV_tank_w_in_start : float | None
        Makeup flow [m³/s] the start-of-step tank temperature implies: the
        valve's hot share of the service request with the tank at
        ``StepContext.T_tank_w_K``, limited and refilled as ``makeup_plan``
        says (:func:`_makeup_flow_at`).  A device in the makeup line decides
        at the start of the step from this flow whether it runs (TMHP's
        ``_feed_flow`` probe); the host model sets it in every piece.
        ``None`` when it was not computed.
    """

    is_on: bool
    Q_heat_source: float
    dV_tank_w_in_ctrl: float | None
    result: dict = field(default_factory=dict)
    makeup_plan: MakeupPlan | None = None
    dV_tank_w_in_start: float | None = None


DESTRUCTION_TOL_W: float = 1e-6
"""Round-off tolerance [W] for a destruction that must not be negative.

A declared subsystem destruction (:attr:`SubsystemExergy.Xc`) or a PV
charge-controller, battery or inverter destruction below
``−DESTRUCTION_TOL_W`` stops the run.  The fifth review's sweep (573 runs,
27,746 rows) found −1.968e-11 W as the lowest destruction of any column,
round-off of balances of kilowatt terms; 1e-6 W leaves five orders of
magnitude to that and is far below any destruction a real device produces."""


@dataclass(frozen=True)
class SubsystemExergy:
    """Subsystem-specific exergy results merged by the host model.

    Attributes
    ----------
    columns : dict[str, pd.Series]
        Exergy columns to append (key = column name).
    Xc : pd.Series | float
        The subsystem's own exergy destruction [W], a Series on the run's
        piece rows (same index) or a number; required, so a ``calc_exergy``
        that leaves it out fails with ``TypeError`` instead of dropping a
        term.  It must be finite and not negative beyond
        :data:`DESTRUCTION_TOL_W`; the host checks it on every run.  A model
        that publishes a system destruction total adds it there exactly once
        per piece (``EB_PV_ESS``: ``Xc_sub``, then ``Xc_sys_tot``).
    X_tot_add : pd.Series | float
        Purchased exergy added to the system input ``X_tot [W]`` (e.g. pump electricity).
    X_in_tank_add : pd.Series | float
        Exergy entering the tank boundary (e.g. collector return flow).
    X_out_tank_add : pd.Series | float
        Exergy leaving the tank boundary (e.g. water drawn to the collector).

    The three ledger terms are signed (a device may return exergy) but
    must be finite real numbers or Series of them on the piece rows; the
    host checks them on every run before it sums them, naming the
    subsystem and the term.
    """

    columns: dict
    Xc: object
    X_tot_add: object = 0.0
    X_in_tank_add: object = 0.0
    X_out_tank_add: object = 0.0


LEDGER_TERMS: tuple[str, ...] = ("X_tot_add", "X_in_tank_add", "X_out_tank_add")
"""The signed exergy terms a :class:`SubsystemExergy` adds to the host ledgers."""


class Subsystem(Protocol):
    """The single coupling contract between a tank model and a subsystem.

    The host calls :meth:`step` exactly once per piece of a time step (see the
    module docstring) before solving the tank, :meth:`assemble_results`
    exactly once after that piece's solve, and :meth:`calc_exergy` once per
    run on the run's own piece rows (one row per piece, host and device
    columns).  A subsystem whose behaviour follows a
    time schedule offers ``breakpoints(t0, t1) -> list[float]``: the instants
    in ``(t0, t1)`` [s] where it changes; the host splits the step there, so
    within one ``step`` call the schedule is constant (evaluate it at
    ``ctx.mid_time_s``).  ``assemble_results`` columns and ``calc_exergy``
    columns must not reuse a column the host reports (``ValueError``).
    A subsystem reports the same ``assemble_results`` columns in every piece
    of a run, and ``calc_exergy`` reads only columns the host or a device
    reports; otherwise the run stops with a ``ValueError`` naming the
    subsystem and the column.  An optional ``aggregation`` dict sets how a
    step row aggregates the subsystem's own columns (rules of
    :func:`_aggregate_pieces`); a ``("flow", column)`` weight must be a
    reported column.

    ``step`` returns a dict with

    - ``"Q_contribution"``: heat delivered to the tank water [W].  Either a
      number, or a callable ``f(T_tank_K, dV_tank_w_in) -> W`` evaluated by
      the solver at the end-of-step tank temperature and makeup flow.  This
      heat enters the tank energy balance once.  It must not increase with
      the tank temperature: then the step balance strictly increases in the
      end temperature and has at most one root (see
      :func:`check_makeup_against_bypass`).  Continuity of the whole step
      balance in the end temperature (every device heat and any inlet
      override included) and a sign change over the solver's bracket
      suffice for a root to exist; continuity is not required and neither
      is checked in advance.  A heat
      that jumps can step over zero; the run then stops at the residual
      check (``RuntimeError``) only if the residual at the accepted end
      temperature exceeds the energy tolerance, so a small jump is accepted
      (see :func:`check_makeup_against_bypass`).  The UV lamp (constant
      power) satisfies both.  The tank-loop collector's heat falls as the
      tank warms and is continuous while its gain ``G (T_out − T_tank)`` is
      positive (its storage-limit and boiling ramps included), but drops by
      its pump heat where the gain reaches zero; a step that ends on that
      drop is closed by its ``"slide"`` (below).  The value (or the
      callable's result) must be a finite real number; the solver checks
      every value it evaluates and stops with a ``ValueError`` naming the
      subsystem and the term.
    - ``"E_subsystem"``: purchased electricity [W], a number or a callable
      ``f(T_tank_K, dV_tank_w_in) -> W`` (e.g. a pump whose running time
      depends on the makeup flow).  It enters the input ledgers
      ``E_tot``/``X_tot`` once and never the tank energy balance directly;
      electricity that ends up as heat in the tank must also appear in
      ``Q_contribution`` (or in the makeup inlet temperature).  Checked like
      ``Q_contribution``: a finite real number.
    - ``"T_tank_w_in_override_K"``: ``None``, a number, or a callable
      ``f(T_tank_K, dV_tank_w_in) -> K`` giving the makeup inlet temperature
      (e.g. after a mains preheater).  At most one subsystem may return a
      non-``None`` override in a piece (``ValueError`` otherwise): each
      receives the mains temperature, not another device's outlet.  While
      the valve can mix (bypass below the service target) the override must
      not lie below the bypass at any tank temperature the solver evaluates
      (bracket points included); the solver checks every value it evaluates
      (a finite real number above 0 K, and this bound) and stops with a
      ``ValueError`` naming the subsystem.  Like
      ``Q_contribution``, the heat the override adds above the bypass,
      ``ρc · dV_tank_w_in · (T_in − T_sup)``, must not increase with the tank
      temperature, or the balance can fall and have several roots (a
      callable ``T_sup + 2·max(0, T_tank − T_sup)`` gives two, 10.579358 and
      121.677915 °C in ``tests/test_tank_review_r6.py``).  This is not
      checked.  The mains preheat collector satisfies both: it only runs
      when it warms the mains, its outlet ignores the tank temperature, and
      its heat does not fall as the makeup flow grows while that flow does
      not grow as the tank warms.  An override that jumps makes the
      balance jump like a jumping heat (no root is promised; the residual
      check decides).

    - ``"slide"`` (optional): a callable ``f(T_tank_K, dV_tank_w_in) ->
      (heat, electricity)`` for a device whose heat and electricity switch
      from running to exactly zero at a tank temperature: its running side
      there.  When the step balance, refined to adjacent float64
      temperatures, still jumps over zero there and the jump is this
      device's own, the host holds the tank on it and runs the device for
      the share ``d`` in (0, 1) that closes the balance
      (:func:`_solve_sliding`); the step dict then carries ``"slide_share"
      = d`` (``None`` otherwise) before :meth:`assemble_results`, which
      must report every column of the device from that same share.

    Before :meth:`assemble_results` the host stores the solved state under the
    key ``"solved"`` of the step dict (keys ``T_tank_K``, ``dV_tank_w_in``,
    ``dV_tank_w_out``, ``T_tank_w_in_K``).

    ``calc_exergy`` returns a :class:`SubsystemExergy` whose required
    ``Xc`` is the subsystem's own exergy destruction [W] (finite, not
    negative beyond :data:`DESTRUCTION_TOL_W`; checked on every run, the
    message names the subsystem).  A subsystem whose ``calc_exergy`` is
    missing or returns ``None`` is treated as an electrical load dissipated
    inside the tank: its electricity is the exergy it delivers to the tank,
    its heat must equal its electricity, and its destruction is part of
    ``Xc_tank`` (it declares none of its own).
    """

    def step(self, ctx: StepContext, ctrl: ControlState, dt: float, T_tank_w_in_K: float) -> dict:
        """Compute the subsystem's coupling terms for one step (see class doc)."""
        ...

    def assemble_results(self, ctx: StepContext, ctrl: ControlState, step_state: dict, T_solved_K: float) -> dict:
        """Return result columns for the step from the solved state."""
        ...

    def calc_exergy(self, df: pd.DataFrame, T0_K: pd.Series) -> SubsystemExergy | None:
        """Return subsystem exergy columns and its contributions to the host ledgers."""
        ...


# ------------------------------------------------------------------
# Time-window schedules (step averages)
# ------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodicSchedule:
    """Piecewise-constant non-negative function of time repeating every ``period`` [s].

    Built from windows ``(start_s, end_s, value)`` inside one period; where
    windows overlap the largest value applies, outside every window the value
    is 0.  A window with ``start_s > end_s`` wraps over the period boundary
    (e.g. a daily window from 22:00 to 02:00); ``start_s == end_s`` is empty.

    This is the single helper through which every time schedule of the tank
    models is evaluated (service-water draws, UV lamp switching, heat-source
    and collector operating windows).  The tank engine splits a step at the
    schedule's :meth:`breakpoints` and evaluates each piece at its midpoint,
    so a step ``[t, t + dt)`` sees the schedule over the whole step instead
    of its value at ``t``; :meth:`step_average` gives the resulting average.

    Attributes
    ----------
    period : float
        Repetition period [s].
    edges : numpy.ndarray
        Sorted breakpoints ``0 = e_0 < … < e_K = period`` [s].
    values : numpy.ndarray
        Value on each ``[e_i, e_{i+1})``.
    cumulative : numpy.ndarray
        Integral of the schedule from 0 to ``e_i`` [value·s].
    """

    period: float
    edges: Any
    values: Any
    cumulative: Any

    @classmethod
    def from_windows(cls, windows: Sequence[tuple[float, float, float]], period: float) -> PeriodicSchedule:
        """Build the schedule from ``(start_s, end_s, value)`` windows.

        Raises
        ------
        ValueError
            If ``period`` is not positive and finite, a window boundary lies
            outside ``[0, period]`` or a value is negative or not finite.
        """
        if not (math.isfinite(period) and period > 0):
            raise ValueError(f"schedule period must be positive and finite, got {period}")
        pieces: list[tuple[float, float, float]] = []
        for start, end, value in windows:
            start, end, value = float(start), float(end), float(value)
            if not (0.0 <= start <= period and 0.0 <= end <= period):
                raise ValueError(f"schedule window ({start}, {end}) s lies outside [0, {period}] s")
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"schedule values must be finite and >= 0, got {value}")
            if start < end:
                pieces.append((start, end, value))
            elif start > end:
                pieces.extend([(start, period, value), (0.0, end, value)])
        edges = np.unique(np.array([0.0, period] + [x for a, b, _ in pieces for x in (a, b)], dtype=float))
        mids = 0.5 * (edges[:-1] + edges[1:])
        values = np.zeros(len(mids))
        for a, b, v in pieces:
            inside = (mids >= a) & (mids < b)
            values[inside] = np.maximum(values[inside], v)
        cumulative = np.concatenate(([0.0], np.cumsum(values * np.diff(edges))))
        return cls(period=float(period), edges=edges, values=values, cumulative=cumulative)

    def _integral(self, r: Any) -> Any:
        """Integral from 0 to ``r`` for ``r >= 0`` (any number of periods) [value·s]."""
        n = np.floor(r / self.period)
        rr = r - n * self.period
        i = np.clip(np.searchsorted(self.edges, rr, side="right") - 1, 0, len(self.values) - 1)
        return n * self.cumulative[-1] + self.cumulative[i] + self.values[i] * (rr - self.edges[i])

    def with_values(self, values: Any) -> PeriodicSchedule:
        """Same breakpoints with new piece values, e.g. ``f(self.values)`` for a step average of ``f``.

        Preconditions: ``values`` has one finite entry per piece.
        """
        values = np.asarray(values, dtype=float).reshape(-1)
        if values.shape != self.values.shape:
            raise ValueError(f"expected {self.values.size} piece values, got {values.size}")
        cumulative = np.concatenate(([0.0], np.cumsum(values * np.diff(self.edges))))
        return replace(self, values=values, cumulative=cumulative)

    def breakpoints(self, t0: float, t1: float) -> list[float]:
        """Instants in ``(t0, t1)`` [s] where the schedule value changes, sorted.

        Edges between pieces of equal value (including the period boundary
        of a window that wraps) are not breakpoints; instants within
        :data:`BREAKPOINT_TOL_S` of ``t0`` or ``t1`` are omitted.
        """
        v = self.values
        changes = [float(self.edges[i]) for i in range(1, len(v)) if v[i] != v[i - 1]]
        if v[0] != v[-1]:
            changes.append(0.0)
        if not changes:
            return []
        P = self.period
        out = []
        for k in range(math.floor(t0 / P), math.floor(t1 / P) + 1):
            for e in changes:
                t = k * P + e
                if t0 + BREAKPOINT_TOL_S < t < t1 - BREAKPOINT_TOL_S:
                    out.append(t)
        return sorted(out)

    def instant(self, t: Any) -> Any:
        """Schedule value at the instants ``t`` [s] (half-open windows)."""
        r = np.mod(np.asarray(t, dtype=float), self.period)
        i = np.clip(np.searchsorted(self.edges, r, side="right") - 1, 0, len(self.values) - 1)
        return self.values[i]

    def step_average(self, t: Any, dt: float) -> Any:
        """Average of the schedule over each step ``[t, t + dt)``.

        Preconditions: ``dt > 0``.  Result: an array shaped like ``t``.  A step
        that contains no breakpoint returns exactly :meth:`instant` at ``t``,
        so schedules aligned with the step grid are evaluated bit for bit as
        instantaneous values; other steps use the exact integral over the
        overlap with every window, including windows of later days or periods.
        """
        t = np.asarray(t, dtype=float)
        r0 = np.mod(t, self.period)
        i = np.clip(np.searchsorted(self.edges, r0, side="right") - 1, 0, len(self.values) - 1)
        inside_piece = r0 + dt <= self.edges[i + 1]
        avg = (self._integral(r0 + dt) - self._integral(r0)) / dt
        return np.where(inside_piece, self.values[i], avg)


def clock_seconds(text: str) -> int:
    """Seconds after midnight of a ``"HH:MM"`` or ``"HH:MM:SS"`` clock time (``"24:00"`` allowed).

    Raises
    ------
    ValueError
        If the text is malformed or lies outside ``00:00``–``24:00``.
    """
    parts = str(text).split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"clock time {text!r} must be 'HH:MM' or 'HH:MM:SS'")
    h = int(parts[0])
    m = int(parts[1]) if len(parts) > 1 else 0
    sec = int(parts[2]) if len(parts) > 2 else 0
    total = h * 3600 + m * 60 + sec
    if not (0 <= total <= SECONDS_PER_DAY and 0 <= m < 60 and 0 <= sec < 60):
        raise ValueError(f"clock time {text!r} lies outside 00:00-24:00")
    return total


def dhw_schedule(entries: Sequence[tuple[str, str, float]] | None) -> PeriodicSchedule:
    """Daily service-water schedule from ``(start "HH:MM", end "HH:MM", fraction)`` entries.

    Overlapping entries take the largest fraction; an entry whose end is
    earlier than its start runs over midnight.

    Raises
    ------
    ValueError
        For malformed times, a fraction that is not a real number (checked
        before it is converted) or a negative / non-finite fraction.
    """
    windows = [
        (clock_seconds(a), clock_seconds(b), real_number(f"dhw_usage_schedule[{i}] fraction", frac))
        for i, (a, b, frac) in enumerate(entries or [])
    ]
    for _, _, frac in windows:
        if not (math.isfinite(frac) and frac >= 0.0):
            raise ValueError(f"DHW usage fractions must be finite and >= 0, got {frac}")
    return PeriodicSchedule.from_windows(windows, SECONDS_PER_DAY)


def hour_window_schedule(windows: Sequence[tuple[float, float]]) -> PeriodicSchedule:
    """Daily 0/1 schedule from ``(start_h, end_h)`` hour windows.

    Hours are clipped to ``[0, 24]`` (``(0, 24)`` is always on) and each
    edge, in seconds, is rounded separately to the nearest microsecond
    (``round(3600 * hour, 6)``), so that clock times such as 7.0833… h fall on
    their second; ``start_h > end_h`` runs over midnight.  An opening at
    0.4 µs thus rounds to midnight and one at 0.8 µs to 1 µs; how a rounded
    edge splits a step is the rule of :data:`BREAKPOINT_TOL_S`.

    Raises
    ------
    ValueError
        For non-finite hours.
    """
    out = []
    for start, end in windows:
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"schedule hours must be finite, got ({start}, {end})")
        a = round(min(24.0, max(0.0, float(start))) * 3600.0, 6)
        b = round(min(24.0, max(0.0, float(end))) * 3600.0, 6)
        out.append((a, b, 1.0))
    return PeriodicSchedule.from_windows(out, SECONDS_PER_DAY)


def window_hours(name: str, windows: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """The ``(start_h, end_h)`` windows as Python floats, each hour checked as given.

    The type is checked before the conversion (:func:`real_number`), so
    ``True`` is not hour 1 and a NumPy ``float16`` hour is not compared at
    its own precision; both hours must be finite, as :func:`check_hour_windows`
    requires of a model's configured windows.

    Raises
    ------
    ValueError
        If a window is not a pair or an hour is not a finite real number;
        the message names ``name`` and the index of the first offending
        window, whatever is wrong with it (``on_schedule[1] start hour must
        be a real number``, ``on_schedule[0] hours must be finite``).
    """
    return [_finite_window_pair(name, i, window) for i, window in enumerate(windows)]


def _window_pair(name: str, i: int, window: Any) -> tuple[float, float]:
    """Window ``i`` of ``name`` as two Python floats, checked as :func:`window_hours` describes."""
    try:
        a, b = window
    except (TypeError, ValueError):
        raise ValueError(f"{name}[{i}] must be a (start hour, end hour) pair, got {window!r}") from None
    return real_number(f"{name}[{i}] start hour", a), real_number(f"{name}[{i}] end hour", b)


def _finite_window_pair(name: str, i: int, window: Any) -> tuple[float, float]:
    """Window ``i`` of ``name`` as two finite Python floats (:func:`_window_pair`, then finiteness)."""
    a, b = _window_pair(name, i, window)
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError(f"{name}[{i}] hours must be finite, got ({a}, {b})")
    return a, b


def check_hour_windows(name: str, windows: Sequence[tuple[float, float]]) -> None:
    """Check configured operating windows as :func:`hour_window_schedule` reads them.

    The windows are checked, not stored: they are kept as given and read as
    the Python floats of :func:`_window_key` wherever they are used.

    Raises
    ------
    ValueError
        If a window is not a pair of finite real hours (the type is checked
        before the conversion, :func:`window_hours`); the message names
        ``name`` and the index of the first offending window, whatever is
        wrong with it.
    """
    for i, window in enumerate(windows):
        _finite_window_pair(name, i, window)


def window_fraction(windows: Sequence[tuple[float, float]], t_s: float, dt: float) -> float:
    """Fraction of the step ``[t_s, t_s + dt)`` that lies inside the hour windows (0–1)."""
    return float(_cached_hour_schedule(_window_key(windows)).step_average(t_s, dt))


def window_open(windows: Sequence[tuple[float, float]], ctx: StepContext) -> bool:
    """Whether a piece without window breakpoints lies inside the hour windows (value at its midpoint)."""
    return bool(_cached_hour_schedule(_window_key(windows)).instant(ctx.mid_time_s) > 0)


def window_breakpoints(windows: Sequence[tuple[float, float]], t0: float, t1: float) -> list[float]:
    """Instants in ``(t0, t1)`` [s] where the hour windows open or close."""
    return _cached_hour_schedule(_window_key(windows)).breakpoints(t0, t1)


def _window_key(windows: Sequence[tuple[float, float]]) -> tuple:
    """Hashable form of an hour-window list."""
    return tuple((float(a), float(b)) for a, b in windows)


_HOUR_SCHEDULE_CACHE: dict[tuple, PeriodicSchedule] = {}


def _cached_hour_schedule(windows: tuple) -> PeriodicSchedule:
    """Memoised :func:`hour_window_schedule` (window lists are small and reused every step)."""
    sched = _HOUR_SCHEDULE_CACHE.get(windows)
    if sched is None:
        sched = hour_window_schedule(windows)
        if len(_HOUR_SCHEDULE_CACHE) < 256:
            _HOUR_SCHEDULE_CACHE[windows] = sched
    return sched


# ------------------------------------------------------------------
# Controllers
# ------------------------------------------------------------------


def check_hp_schedule_active(hour: float, hp_on_schedule: list[tuple[float, float]]) -> bool:
    """Return whether ``hour`` lies in one of the ``(start_h, end_h)`` windows.

    Windows are half-open ``[start, end)``; the hour and the windows are
    checked as given and compared as Python floats (:func:`finite_number`,
    :func:`window_hours`); no side effects.

    Raises
    ------
    ValueError
        If the hour or a window hour is not a finite real number (the
        message names ``hour`` or ``on_schedule[i]``).
    """
    hour = finite_number("hour", hour)
    return any(start_hour <= hour < end_hour for start_hour, end_hour in window_hours("on_schedule", hp_on_schedule))


def determine_heat_source_on_off(
    T_tank_w_C: float,
    T_lower: float,
    T_upper: float,
    is_on_prev: bool,
    hour_of_day: float,
    on_schedule: list[tuple[float, float]],
) -> bool:
    """Hysteresis thermostat with an operating schedule.

    Preconditions: ``T_lower <= T_upper`` [°C].
    Result: on at or below ``T_lower``, off at or above ``T_upper``, previous
    state in between, and always off outside ``on_schedule``.  Both bounds are
    compared with the tolerance :data:`THERMOSTAT_TOL_K`, so a temperature that
    lies a round-off below ``T_upper`` counts as reaching it.  Every number
    is checked as given and compared as its Python float
    (:func:`finite_number`): a NumPy ``float16`` bound of 50 °C would round
    50.01 °C down to it, and a NaN temperature or hour would compare false
    and turn the source off.  The hour and the windows are checked in every
    state, not only when the hysteresis asks for heat.  No side effects.

    Raises
    ------
    ValueError
        If a temperature [°C], the hour or a window hour is not a finite
        real number (the message names it, ``on_schedule[i]`` for a window).
    """
    T_tank_w_C = finite_number("T_tank_w_C", T_tank_w_C)
    T_lower = finite_number("T_lower", T_lower)
    T_upper = finite_number("T_upper", T_upper)
    scheduled = check_hp_schedule_active(hour_of_day, on_schedule)
    if T_tank_w_C <= T_lower + THERMOSTAT_TOL_K:
        is_on: bool = True
    elif T_tank_w_C >= T_upper - THERMOSTAT_TOL_K:
        is_on = False
    else:
        is_on = is_on_prev
    return is_on and scheduled


# ------------------------------------------------------------------
# Tank description and makeup policy
# ------------------------------------------------------------------


def positive_step(name: str, dt: float) -> float:
    """``dt`` [s] itself if it is finite and positive (every step balance divides by it).

    Raises
    ------
    ValueError
        If ``dt`` is zero, negative or not finite (the message names ``name``).
    """
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"{name} must be finite and positive, got {dt}")
    return dt


def _store_float_fields(obj: Any, names: Sequence[str], optional: Sequence[str] = ()) -> None:
    """Check the fields ``names`` of the frozen dataclass ``obj`` as given and store their Python floats.

    Runs first in ``__post_init__``, before any range check reads a field: a
    NumPy ``float16`` field would round the other operand of a comparison
    to its own precision, and ``True`` would count as 1.  A field listed in
    ``optional`` may be ``None`` and is then kept.

    Raises
    ------
    ValueError
        If a field is not a real number (``"{field} must be a real number"``).
    """
    for name in names:
        value = getattr(obj, name)
        if not (name in optional and value is None):
            object.__setattr__(obj, name, real_number(name, value))


@dataclass(frozen=True)
class TankProperties:
    """Physical description of a fully mixed tank.

    Attributes
    ----------
    V_full : float
        Water volume when full [m³]; must be positive.
    C_wall : float
        Heat capacity of the shell, held at the water temperature [J/K]; ≥ 0.
    UA : float
        Loss coefficient to the dead-state air [W/K]; ≥ 0.
    level_min : float
        Minimum fill level kept in the tank (heater and outlet stay covered);
        in ``(0, 1)``.  Withdrawal stops at this level.

    Raises
    ------
    ValueError
        If an attribute is not a real number (checked as given; the numbers
        are stored as Python floats) or is outside its range.
    """

    V_full: float
    C_wall: float
    UA: float
    level_min: float

    def __post_init__(self) -> None:
        """Store the numbers as Python floats (checked as given), then validate the ranges documented on the class."""
        _store_float_fields(self, ("V_full", "C_wall", "UA", "level_min"))
        if not (math.isfinite(self.V_full) and self.V_full > 0):
            raise ValueError(f"V_tank_full must be positive and finite, got {self.V_full}")
        if not (math.isfinite(self.C_wall) and self.C_wall >= 0):
            raise ValueError(f"tank wall heat capacity must be finite and >= 0, got {self.C_wall}")
        if not (math.isfinite(self.UA) and self.UA >= 0):
            raise ValueError(f"UA_tank must be finite and >= 0, got {self.UA}")
        if not 0.0 < self.level_min < 1.0:
            raise ValueError(f"tank_level_min must be in (0, 1), got {self.level_min}")

    def heat_capacity(self, level: float) -> float:
        """Total heat capacity ``C_wall + ρ c V_full · level`` [J/K] at fill ``level``.

        ``level`` is checked as given and only its Python float is used
        (:func:`finite_number`): a NumPy ``float16`` level would compute the
        product at its own precision and overflow.  The step solver calls
        this method for the stored energy and its tolerance, so a subclass
        that overrides it sets the heat capacity of the balance.

        Raises
        ------
        ValueError
            If ``level`` is not a finite real number.
        """
        return self.C_wall + RHO_C_W * self.V_full * finite_number("level", level)


@dataclass(frozen=True)
class RefillPolicy:
    """How makeup water enters the tank.

    Modes
    -----
    ``tank_always_full=True, prevent_simultaneous_flow=False``
        Makeup equals withdrawal in the same step; the level stays at 1.
    ``tank_always_full=True, prevent_simultaneous_flow=True``
        No makeup while water is drawn; otherwise refill at
        ``min(dV_refill, missing volume / dt)`` back to full (no water is
        drawn while it refills).
    ``tank_always_full=False``
        Level band: refilling starts once the level is at or below
        ``level_lower`` and continues up to ``level_upper`` at
        ``min(dV_refill, missing volume / dt + dV_out)``, the missing volume
        being ``(level_upper − level_start) V_full`` and ``dV_out`` the
        withdrawal of the same piece, so the level ends at ``level_upper``
        when the rate allows (see :meth:`MakeupPlan.inflow`); with
        ``prevent_simultaneous_flow`` it pauses while water is drawn.

    Raises
    ------
    ValueError
        If a number is not a real number (checked as given; ``dV_refill``
        may be ``None``; the numbers are stored as Python floats), a
        delayed-makeup mode lacks a positive ``dV_refill``, the level
        band is not ``0 < level_lower < level_upper <= 1``, or ``level_lower``
        lies below ``level_min`` (withdrawal stops at ``level_min``, so such a
        trigger could never be reached and the tank would never refill).
    """

    tank_always_full: bool
    prevent_simultaneous_flow: bool
    dV_refill: float | None
    level_lower: float
    level_upper: float
    level_min: float = 0.0

    def __post_init__(self) -> None:
        """Store the numbers as Python floats (checked as given), then validate the policy as described on the class."""
        _store_float_fields(self, ("dV_refill", "level_lower", "level_upper", "level_min"), optional=("dV_refill",))
        delayed = self.prevent_simultaneous_flow or not self.tank_always_full
        if delayed and (self.dV_refill is None or not self.dV_refill > 0):
            raise ValueError(
                "dV_tank_w_in_refill must be a positive refill rate [m3/s] when "
                "prevent_simultaneous_flow=True or tank_always_full=False, got "
                f"{self.dV_refill!r}"
            )
        if not self.tank_always_full and not 0.0 < self.level_lower < self.level_upper <= 1.0:
            raise ValueError(
                "tank level band must satisfy 0 < tank_level_lower_bound < tank_level_upper_bound <= 1, "
                f"got ({self.level_lower}, {self.level_upper})"
            )
        if not self.tank_always_full and self.level_lower < self.level_min:
            raise ValueError(
                f"tank_level_lower_bound ({self.level_lower}) must not lie below "
                f"tank_level_min ({self.level_min}); the tank could never refill"
            )


@dataclass(frozen=True)
class MakeupPlan:
    """Makeup decision for one step.

    Attributes
    ----------
    kind : str
        ``"match_outflow"`` (inflow = withdrawal), ``"none"`` (no inflow) or
        ``"fill"`` (refill towards ``target_level`` at most at ``rate``).
    rate : float
        Maximum refill flow for ``"fill"`` [m³/s].
    target_level : float
        Level the refill aims for [-].

    Raises
    ------
    ValueError
        If ``rate`` or ``target_level`` is not a real number (checked as
        given; both are stored as Python floats).
    """

    kind: str
    rate: float = 0.0
    target_level: float = 1.0

    def __post_init__(self) -> None:
        """Store ``rate`` and ``target_level`` as Python floats, checked as given."""
        _store_float_fields(self, ("rate", "target_level"))

    @property
    def control_flow(self) -> float | None:
        """Legacy ``ControlState.dV_tank_w_in_ctrl`` value for this plan."""
        if self.kind == "match_outflow":
            return None
        return self.rate if self.kind == "fill" else 0.0

    def expects_inflow(self, draw_requested: bool) -> bool:
        """Whether this plan delivers a positive makeup flow in the step.

        ``"fill"`` plans are only created when the level is below the target,
        so they always deliver; ``"match_outflow"`` delivers when water is drawn.
        """
        return self.kind == "fill" or (self.kind == "match_outflow" and draw_requested)

    def inflow(self, dV_out: float, level0: float, V_full: float, dt: float) -> float:
        """Makeup flow [m³/s] for a given withdrawal.

        Result: ``dV_out`` for ``match_outflow``; 0 for ``none``; for ``fill``
        ``min(rate, (target − level0) V_full / dt + dV_out)``, so a refill
        stops exactly at the target (partial refill within the step).  The
        arguments are checked as given and used as their Python floats
        (:func:`real_number`).

        Raises
        ------
        ValueError
            If an argument is not a real number (the message names it), or
            ``dt`` is not finite and positive.
        """
        return self._inflow(
            real_number("dV_out", dV_out),
            real_number("level0", level0),
            real_number("V_full", V_full),
            positive_step("dt", real_number("dt", dt)),
        )

    def _inflow(self, dV_out: float, level0: float, V_full: float, dt: float) -> float:
        """:meth:`inflow` for Python floats (the solver's inner loop)."""
        if self.kind == "match_outflow":
            return dV_out
        if self.kind == "fill":
            missing = (self.target_level - level0) * V_full / dt + dV_out
            return min(self.rate, max(0.0, missing))
        return 0.0

    def outflow_capacity(self, level0: float, level_min: float, V_full: float, dt: float) -> float:
        """Largest withdrawal [m³/s] that keeps the end-of-step level at or above ``level_min``.

        The arguments are checked as given and used as their Python floats.

        Raises
        ------
        ValueError
            If an argument is not a real number (the message names it), or
            ``dt`` is not finite and positive.
        """
        return self._outflow_capacity(
            real_number("level0", level0),
            real_number("level_min", level_min),
            real_number("V_full", V_full),
            positive_step("dt", real_number("dt", dt)),
        )

    def _outflow_capacity(self, level0: float, level_min: float, V_full: float, dt: float) -> float:
        """:meth:`outflow_capacity` for Python floats (the solver's inner loop)."""
        if self.kind == "match_outflow":
            return math.inf
        avail = max(0.0, (level0 - level_min) * V_full / dt)
        return avail + (self.rate if self.kind == "fill" else 0.0)


def determine_tank_refill_flow(
    policy: RefillPolicy,
    level0: float,
    draw_requested: bool,
    is_refilling: bool,
) -> tuple[MakeupPlan, bool]:
    """Decide the makeup plan of a step from the start-of-step level.

    Preconditions: ``policy`` is valid; ``level0`` is the start-of-step level.
    Result: ``(plan, is_refilling)`` where ``is_refilling`` is the level-band
    hysteresis state after the start-of-step check (it is cleared after the
    solve by :func:`update_refill_state`).  ``level0`` is checked as given
    and compared as its Python float (:func:`real_number`).  No side effects.

    Raises
    ------
    ValueError
        If ``level0`` is not a real number.
    """
    level0 = real_number("level0", level0)
    if policy.tank_always_full and not policy.prevent_simultaneous_flow:
        return MakeupPlan("match_outflow"), False
    rate = float(policy.dV_refill or 0.0)
    if policy.tank_always_full:
        if draw_requested or level0 >= 1.0 - LEVEL_TOL:
            return MakeupPlan("none"), False
        return MakeupPlan("fill", rate, 1.0), True
    if not is_refilling and level0 <= policy.level_lower + LEVEL_TOL:
        is_refilling = True
    if is_refilling and level0 >= policy.level_upper - LEVEL_TOL:
        is_refilling = False
    if not is_refilling or (policy.prevent_simultaneous_flow and draw_requested):
        return MakeupPlan("none"), is_refilling
    return MakeupPlan("fill", rate, policy.level_upper), is_refilling


def update_refill_state(policy: RefillPolicy, level_end: float, is_refilling: bool) -> bool:
    """Clear the refill hysteresis once the end-of-step level reaches the target.

    ``level_end`` is checked as given and compared as its Python float.

    Raises
    ------
    ValueError
        If ``level_end`` is not a real number.
    """
    level_end = real_number("level_end", level_end)
    if policy.tank_always_full:
        return False
    return is_refilling and level_end < policy.level_upper - LEVEL_TOL


# ------------------------------------------------------------------
# Per-step solve
# ------------------------------------------------------------------


@dataclass(frozen=True)
class TankStepInputs:
    """Everything the per-step tank solve needs, fixed during the solve.

    Temperatures are absolute [K], flows [m³/s], ``dt`` [s].  ``sub_states``
    maps subsystem names to the dicts their ``step`` returned.

    Raises
    ------
    ValueError
        If a number is not a real number (checked as given; the numbers are
        stored as Python floats before any check reads them), ``dt`` is not
        finite and positive, the service-flow request ``dV_mix_req`` is not
        finite and at least 0 m³/s, a temperature is not finite and above 0 K (the
        rule of a model's configuration check), the makeup is colder than the valve bypass while the valve can mix
        (:func:`check_makeup_against_bypass`), or more than one subsystem
        overrides the makeup inlet temperature (see :func:`inlet_override_owner`).
    """

    tank: TankProperties
    T_start_K: float
    level_start: float
    dt: float
    plan: MakeupPlan
    dV_mix_req: float
    T_sup_K: float
    T_makeup_K: float
    T_mix_target_K: float
    T_amb_K: float
    sub_states: dict

    def __post_init__(self) -> None:
        """Store the numbers as Python floats, then check the step width, the request, the makeup and the overrides."""
        _store_float_fields(
            self,
            ("T_start_K", "level_start", "dt", "dV_mix_req", "T_sup_K", "T_makeup_K", "T_mix_target_K", "T_amb_K"),
        )
        positive_step("dt", self.dt)
        if not (math.isfinite(self.dV_mix_req) and self.dV_mix_req >= 0):
            raise ValueError(f"dV_mix_req must be finite and >= 0 m³/s, got {self.dV_mix_req}")
        for name in ("T_start_K", "T_sup_K", "T_makeup_K", "T_mix_target_K", "T_amb_K"):
            absolute_temperature(name, getattr(self, name))
        check_makeup_against_bypass(self.T_sup_K, self.T_makeup_K, self.T_mix_target_K)
        inlet_override_owner(self.sub_states)


def check_makeup_against_bypass(
    T_sup_K: float, T_makeup_K: float, T_target_K: float, what: str = "makeup inlet temperature T_tank_w_in"
) -> None:
    """Reject makeup colder than the valve bypass while the valve can mix.

    Why: the step balance ``r(T)`` (:func:`tank_mass_energy_residual`) has at
    most one end temperature when it strictly increases in that temperature.
    Write the heat the makeup ``T_in`` brings above the bypass ``T_c`` as
    ``P = ρc · dV_in · (T_in − T_c)``.  On the valve's mixing branch (``T_c``
    below the target ``T_t`` below the tank ``T``, hot fraction
    ``α = (T_t − T_c)/(T − T_c)``) with makeup replacing the withdrawal
    ``α D``, the slope is::

        C + dt·UA − dt·d(Q_sub + P)/dT

    With a constant inlet, ``P = ρc D (T_t − T_c)(T_in − T_c)/(T − T_c)`` and
    ``−dt dP/dT = ρc dt D (T_t − T_c)(T_in − T_c)/(T − T_c)²``, nonnegative
    whenever ``T_in ≥ T_c`` (zero at ``T_in = T_c``, where the slope is
    still at least ``C + dt·UA > 0``); a device inlet ``T_in(T)`` adds
    ``−ρc dt dV_in dT_in/dT``, so its ``P`` must not rise with ``T`` either
    (see :class:`Subsystem`).  A level-band refill adds a constant flow into
    the missing volume, which adds a further nonnegative slope; with a fixed
    makeup flow or without makeup the withdrawal terms cancel, and below the
    target the valve draws the full (or capped, constant) flow, so the
    balance increases on every branch.  Strict increase gives at most one
    root.  Continuity of the whole balance (every device heat and the inlet
    override included) and a sign change over the solver's bracket suffice
    for that root to exist; continuity is not required in advance and is
    not checked: a device heat or override that jumps can step over zero,
    and the run then stops only if the residual at the accepted end
    temperature exceeds the energy tolerance (a jump of 2e-5 W, from +1e-5 to −1e-5 W at the
    start temperature of a lossless tank without draw, is accepted at
    −0.036 J within the 0.266 J tolerance; a 1 kW jump is rejected).
    With makeup colder than the bypass ``−dt dP/dT`` is negative and the
    balance can cross zero three times: the same inputs would admit several
    end states (e.g. 49.98 °C and 32.91 °C after an hour from 50 °C with a
    35 °C bypass and 10 °C makeup).  A valve whose bypass
    is at or above the target never mixes (hot fraction 0), so any makeup is
    accepted there.  A supply schedule sets the makeup to the scheduled
    mains, which is the bypass.

    Raises
    ------
    ValueError
        If a temperature is not a real number (checked as given and compared
        as its Python float), or ``T_sup_K < T_target_K`` and
        ``T_makeup_K < T_sup_K``; the message names ``what``, both
        temperatures and the reason.
    """
    T_sup_K = real_number("T_sup_K", T_sup_K)
    T_makeup_K = real_number(what, T_makeup_K)
    T_target_K = real_number("T_target_K", T_target_K)
    if T_sup_K < T_target_K and T_makeup_K < T_sup_K:
        raise ValueError(
            f"{what} ({cu.K2C(T_makeup_K):.6g} °C) lies below the valve bypass (mains) temperature T_sup_w "
            f"({cu.K2C(T_sup_K):.6g} °C) while the valve can mix (bypass below the service target T_mix_w_out "
            f"{cu.K2C(T_target_K):.6g} °C): with makeup colder than the bypass the step balance would admit "
            "several end temperatures; use makeup at or above the bypass temperature"
        )


def inlet_override_owner(sub_states: dict) -> str | None:
    """Name of the one subsystem that overrides the makeup inlet in a piece, or ``None``.

    Every subsystem's ``step`` receives the same mains temperature, so the
    overrides of two subsystems describe two devices each heating the mains,
    not one after the other; keeping either would drop the other's heat from
    the tank balance while its electricity and exergy stay in the ledgers.
    Only one inlet override per piece is therefore supported.

    Raises
    ------
    ValueError
        If two or more subsystems return a non-``None``
        ``T_tank_w_in_override_K`` for the same piece.
    """
    owners = [name for name, s in sub_states.items() if s.get("T_tank_w_in_override_K") is not None]
    if len(owners) > 1:
        raise ValueError(
            f"subsystems {owners} all override the makeup inlet temperature (T_tank_w_in_override_K) in "
            "the same piece; only one device may heat the makeup line, because each receives the mains "
            "temperature and the others' heat would be lost from the tank balance"
        )
    return owners[0] if owners else None


@dataclass(frozen=True)
class TankStepState:
    """One consistent tank state: every flow and temperature at the same ``T_end_K``.

    ``r_energy`` [J] and ``r_mass`` [m³] are the unscaled residuals of the
    backward-Euler energy and mass balances (zero for an accepted step).
    ``Q_sub``/``E_sub`` map subsystem names to their heat and electricity [W].
    ``source_cut_off`` is true when the thermostat switched the heat source
    off within the step at its upper bound (see :func:`solve_tank_step`); the
    driver then starts the next step with the source off.  ``sliding`` maps
    a subsystem that ran the step on its switching point to the share of its
    running side that closed the balance (see :func:`_solve_sliding`).
    """

    T_start_K: float
    level_start: float
    T_end_K: float
    level_end: float
    dt: float
    alp: float
    dV_mix_req: float
    dV_mix_served: float
    dV_mix_unmet: float
    dV_tank_out: float
    dV_tank_in: float
    dV_mix_cold: float
    T_sup_K: float
    T_in_K: float
    T_mix_K: float
    T_amb_K: float
    Q_source: float
    Q_sub: dict
    E_sub: dict
    Q_loss: float
    Q_unmet: float
    r_energy: float
    r_mass: float
    source_cut_off: bool = False
    sliding: dict = field(default_factory=dict)

    def solved(self) -> dict:
        """Solved values handed to subsystems before ``assemble_results``."""
        return {
            "T_tank_K": self.T_end_K,
            "dV_tank_w_in": self.dV_tank_in,
            "dV_tank_w_out": self.dV_tank_out,
            "T_tank_w_in_K": self.T_in_K,
        }


def valve_hot_fraction(T_hot_K: float, T_cold_K: float, T_target_K: float) -> float:
    """Hot-water fraction of an ideal thermostatic three-way mixing valve, in [0, 1].

    The hot port is the tank, the cold port the mains.

    * Cold port at or above the target: the mains alone meets it, so the
      valve draws no tank water (fraction 0) and delivers the mains.
    * Otherwise the valve mixes to the target, ``(T_target − T_cold)/(T_hot
      − T_cold)`` clipped to [0, 1]; a tank that cannot reach the target
      (including one at or below the mains) opens the hot port fully
      (fraction 1) and the service water leaves at the tank temperature,
      below target (the shortfall is reported as unmet heat).

    The fraction is continuous in ``T_hot_K``: below the target it is 1 up to
    ``T_hot = T_target``, where the mixing ratio is 1, and with a cold port
    at or above the target it does not depend on the tank.  A tank crossing
    the target within a step therefore leaves the tank balance continuous
    in the end temperature, which the root finder of the step relies on.

    The temperatures are checked as given and only their Python floats are
    used (:func:`absolute_temperature`): a NumPy ``float16`` cold port would
    round the other temperatures to its own precision.

    Raises
    ------
    ValueError
        If a temperature is not a finite real number above 0 K.
    """
    return _valve_hot_fraction(
        absolute_temperature("T_hot_K", T_hot_K),
        absolute_temperature("T_cold_K", T_cold_K),
        absolute_temperature("T_target_K", T_target_K),
    )


def _valve_hot_fraction(T_hot_K: float, T_cold_K: float, T_target_K: float) -> float:
    """:func:`valve_hot_fraction` for Python floats (the solvers' inner loop)."""
    if T_cold_K >= T_target_K:
        return 0.0
    den = T_hot_K - T_cold_K
    if den <= 0.0:
        return 1.0
    return min(1.0, (T_target_K - T_cold_K) / den)


def _evaluate(value: Any, T_K: float, dV_in: float, name: str, term: str) -> float:
    """Evaluate the coupling term ``term`` of subsystem ``name``: a number or ``f(T_tank_K, dV_in)``.

    The result is checked as returned, before it is used: it must be a
    finite real number (:func:`is_real_number`), so a text, ``bool``, time
    span, complex or ``None`` result, or a NaN or infinite heat or
    electricity, stops the run here, naming the device and the term, instead
    of being converted (``float(np.timedelta64(3000, 'ns'))`` is 3,000) or
    published with a converged solver; so does an integer beyond the float
    range (:func:`finite_float`).

    Raises
    ------
    ValueError
        If the result is not a finite real number.
    """
    out = value(T_K, dV_in) if callable(value) else value
    number = finite_float(out)
    if number is None:
        raise ValueError(
            f"subsystem {name!r} returned {term} = {out!r} ({type(out).__name__}); it must be a finite real number"
        )
    return number


def _withdrawal_and_makeup(
    alp: float, D: float, plan: MakeupPlan, level_start: float, tank: TankProperties, dt: float
) -> tuple[float, bool, float]:
    """``(withdrawal, limited, makeup)`` [m³/s] of a step with valve hot fraction ``alp`` and request ``D``.

    The withdrawal ``alp·D`` is limited so that the end level stays at or
    above ``tank.level_min`` (``limited`` says it was); the makeup follows
    from the plan (:meth:`MakeupPlan.inflow`).  Python floats only (the
    solvers' inner loop).
    """
    want_out = alp * D
    cap = plan._outflow_capacity(level_start, tank.level_min, tank.V_full, dt)
    limited = want_out > cap
    dV_out = cap if limited else want_out
    return dV_out, limited, plan._inflow(dV_out, level_start, tank.V_full, dt)


def _makeup_flow_at(
    T_tank_K: float,
    *,
    plan: MakeupPlan,
    tank: TankProperties,
    level_start: float,
    dt: float,
    dV_mix_req: float,
    T_sup_K: float,
    T_mix_target_K: float,
) -> float:
    """Makeup flow [m³/s] of a step whose tank is at ``T_tank_K``, as the step balance computes it.

    The valve's hot share of the request at ``T_tank_K``
    (:func:`valve_hot_fraction`), limited at ``tank.level_min``, and the
    makeup the plan delivers for that withdrawal: the flow
    :func:`tank_mass_energy_residual` uses at that end temperature.  The
    host evaluates it at the start-of-step tank temperature for
    :attr:`ControlState.dV_tank_w_in_start`.  Python floats only.
    """
    alp = _valve_hot_fraction(T_tank_K, T_sup_K, T_mix_target_K)
    return _withdrawal_and_makeup(alp, dV_mix_req, plan, level_start, tank, dt)[2]


def tank_mass_energy_residual(
    T_end_K: float, inputs: TankStepInputs, Q_source: float, alp: float | None = None
) -> TankStepState:
    """Evaluate the tank step at a candidate end temperature.

    Preconditions: ``inputs`` describe a valid start state;
    ``alp``, when given, is the valve hot fraction of ``T_end_K`` (see
    :func:`_solve_on_valve_fraction`, which locates the root in that variable).
    ``T_end_K``, ``Q_source`` and ``alp`` are checked as given and only
    their Python floats are used: ``T_end_K`` must be finite and above 0 K
    (:func:`absolute_temperature`), ``Q_source`` and ``alp`` finite
    (:func:`finite_number`).
    Result: a :class:`TankStepState` whose flows, level, valve state, makeup
    inlet temperature and subsystem heat are all evaluated at ``T_end_K``
    (and the valve at ``alp``, by default :func:`valve_hot_fraction` of
    ``T_end_K``), together with the unscaled energy and mass residuals.
    Withdrawal is limited so that the end level never falls below
    ``tank.level_min``.  No side effects (subsystem callables must be pure).

    Raises
    ------
    ValueError
        If a number is not a real number or outside the range above, a
        subsystem returns a heat,
        electricity or makeup inlet temperature that is not a finite real
        number (an inlet temperature also above 0 K), or a subsystem's makeup
        inlet override evaluates below the valve bypass while the valve can
        mix (:func:`check_makeup_against_bypass`; the messages name the
        subsystem).
    """
    return _tank_residual(
        absolute_temperature("T_end_K", T_end_K),
        inputs,
        finite_number("Q_source", Q_source),
        None if alp is None else finite_number("alp", alp),
    )


def _tank_residual(T_end_K: float, inputs: TankStepInputs, Q_source: float, alp: float | None = None) -> TankStepState:
    """:func:`tank_mass_energy_residual` for Python floats (the solvers' inner loop)."""
    tank = inputs.tank
    dt = inputs.dt
    D = inputs.dV_mix_req
    if alp is None:
        alp = _valve_hot_fraction(T_end_K, inputs.T_sup_K, inputs.T_mix_target_K)
    dV_out, limited, dV_in = _withdrawal_and_makeup(alp, D, inputs.plan, inputs.level_start, tank, dt)
    level_end = inputs.level_start + (dV_in - dV_out) * dt / tank.V_full

    served = (dV_out / alp if alp > 0 else D) if limited else D
    cold = served - dV_out
    if served > 0:
        T_mix = T_end_K if alp >= 1.0 else alp * T_end_K + (1.0 - alp) * inputs.T_sup_K
        delivered = served * (T_mix - inputs.T_sup_K)
    else:
        T_mix = math.nan
        delivered = 0.0
    Q_unmet = max(0.0, RHO_C_W * (D * (inputs.T_mix_target_K - inputs.T_sup_K) - delivered))

    T_in = inputs.T_makeup_K
    Q_sub: dict[str, float] = {}
    E_sub: dict[str, float] = {}
    for name, s in inputs.sub_states.items():
        override = s.get("T_tank_w_in_override_K")
        if override is not None:
            T_in = _evaluate(override, T_end_K, dV_in, name, "T_tank_w_in_override_K")
            if not T_in > 0:
                raise ValueError(
                    f"subsystem {name!r} returned T_tank_w_in_override_K = {T_in!r} K; it must be above 0 K"
                )
            check_makeup_against_bypass(
                inputs.T_sup_K,
                T_in,
                inputs.T_mix_target_K,
                f"makeup inlet T_tank_w_in_override_K of subsystem {name!r}",
            )
        Q_sub[name] = _evaluate(s.get("Q_contribution", 0.0), T_end_K, dV_in, name, "Q_contribution")
        E_sub[name] = _evaluate(s.get("E_subsystem", 0.0), T_end_K, dV_in, name, "E_subsystem")

    Q_loss = tank.UA * (T_end_K - inputs.T_amb_K)
    heat = Q_source + sum(Q_sub.values()) + RHO_C_W * (dV_in * T_in - dV_out * T_end_K) - Q_loss
    r_energy = (
        tank.heat_capacity(level_end) * T_end_K - tank.heat_capacity(inputs.level_start) * inputs.T_start_K - dt * heat
    )
    r_mass = (level_end - inputs.level_start) * tank.V_full - (dV_in - dV_out) * dt
    return TankStepState(
        T_start_K=inputs.T_start_K,
        level_start=inputs.level_start,
        T_end_K=T_end_K,
        level_end=level_end,
        dt=dt,
        alp=alp,
        dV_mix_req=D,
        dV_mix_served=served,
        dV_mix_unmet=D - served,
        dV_tank_out=dV_out,
        dV_tank_in=dV_in,
        dV_mix_cold=cold,
        T_sup_K=inputs.T_sup_K,
        T_in_K=T_in,
        T_mix_K=T_mix,
        T_amb_K=inputs.T_amb_K,
        Q_source=Q_source,
        Q_sub=Q_sub,
        E_sub=E_sub,
        Q_loss=Q_loss,
        Q_unmet=Q_unmet,
        r_energy=r_energy,
        r_mass=r_mass,
    )


def _solve_fixed_source(inputs: TankStepInputs, Q_source: float) -> TankStepState:
    """Solve the step for a fixed heat-source rate and verify the accepted state.

    Brackets the energy residual (expanding until it changes sign) and finds
    its root with Brent's method.  The residual increases in the end
    temperature (the makeup is not colder than the valve bypass while the
    valve can mix, :func:`check_makeup_against_bypass`, and no device's heat
    rises with the tank temperature, :class:`Subsystem`), so the bracket holds
    one root: the state the tank reaches from its start state.  A root on the
    valve's mixing branch that the temperature cannot resolve (mains just
    below the target, see :func:`_solve_on_valve_fraction`) is located again
    in the valve hot fraction.  A balance that jumps over zero where a device
    switches off (no root) is closed on the switching point by that device's
    sliding share (:func:`_solve_sliding`).  The accepted state is then re-checked
    against the *unscaled* residuals and the physical level bounds.

    Raises
    ------
    RuntimeError
        If no bracket is found, the root finder reports non-convergence, the
        energy or mass residual exceeds its tolerance, or the level leaves
        ``[level_min, 1]``.  When refinement has closed the bracket to two
        adjacent float64 temperatures whose residuals both exceed the
        tolerance, none of the scanned float64 neighbours outside them meets
        it (:func:`_refine_temperature`) and no sliding share applies, the
        message names both temperatures, their residuals and the change
        between them: the balance changes by more than the tolerance across
        one float64 temperature step, either because a heat term jumps there
        or because it is too steep to resolve.  ``dt * |dQ/dT| * ulp(T)``
        over the tolerance estimates that steepness (a collector far larger
        than the tank over a long step); it is a conditioning estimate, not a
        guarantee, because rounding inside a device's heat can move the
        computed balance by more than the derivative suggests across one ulp.
    """

    def f(T: float) -> float:
        return _tank_residual(T, inputs, Q_source).r_energy

    temps = [inputs.T_start_K, inputs.T_amb_K, inputs.T_makeup_K, inputs.T_sup_K]
    lo, hi = min(temps) - 1.0, max(temps) + 1.0
    lo = max(lo, 1.0)
    for _ in range(80):
        if f(hi) > 0:
            break
        hi += max(10.0, hi - lo)
    else:
        raise RuntimeError("tank solver could not bracket the end temperature from above")
    for _ in range(80):
        if f(lo) < 0:
            break
        if lo <= 1.0:
            raise RuntimeError("tank solver could not bracket the end temperature from below")
        lo = max(1.0, lo - max(10.0, hi - lo))
    else:
        raise RuntimeError("tank solver could not bracket the end temperature from below")

    T_end, info = brentq(f, lo, hi, xtol=1e-9, maxiter=200, full_output=True)
    if not getattr(info, "converged", False):
        raise RuntimeError(f"tank solver did not converge: {info}")
    tank = inputs.tank
    tol_e = 1e-9 * tank.heat_capacity(inputs.level_start) * inputs.T_start_K + 1e-6
    state, bracket = _refine_temperature(inputs, Q_source, float(T_end), lo, hi, tol_e)
    if not abs(state.r_energy) <= tol_e:
        state = _solve_on_valve_fraction(inputs, Q_source, hi, lo) or state
    if not abs(state.r_energy) <= tol_e and bracket is not None:
        state = _solve_sliding(inputs, Q_source, bracket, tol_e) or state
    if not abs(state.r_energy) <= tol_e and bracket is not None:
        lower, upper = bracket
        change = upper.r_energy - lower.r_energy
        raise RuntimeError(
            f"tank energy residual {state.r_energy:.3e} J exceeds {tol_e:.3e} J at T = {state.T_end_K:.6f} K: "
            f"the balance changes from {lower.r_energy:.3e} J at T = {lower.T_end_K!r} K to "
            f"{upper.r_energy:.3e} J at the adjacent float64 temperature {upper.T_end_K!r} K, "
            f"a change of {change:.3e} J ({change / tol_e:.2f} times the tolerance), and no float64 "
            f"temperature within {REFINE_NEIGHBOURS} steps outward from either end meets the tolerance, "
            "so the balance cannot be resolved finer than one float64 temperature step there: either a "
            "heat term jumps at that temperature (another device switching) or it is too steep to resolve "
            "(for example a collector far larger than the tank over a long step)"
        )
    if not abs(state.r_energy) <= tol_e:
        raise RuntimeError(
            f"tank energy residual {state.r_energy:.3e} J exceeds {tol_e:.3e} J at T = {state.T_end_K:.6f} K"
        )
    if not abs(state.r_mass) <= 1e-12 * max(1.0, tank.V_full):
        raise RuntimeError(f"tank mass residual {state.r_mass:.3e} m3 exceeds tolerance")
    if not (tank.level_min - 1e-12 <= state.level_end <= 1.0 + 1e-12):
        raise RuntimeError(f"tank level {state.level_end:.12f} left [{tank.level_min}, 1]")
    return state


REFINE_NEIGHBOURS: int = 16
"""Float64 temperatures on each side of a closed bracket that :func:`_refine_temperature` evaluates
before it reports the bracket (several times the few ulps by which rounding inside a device's heat,
such as the collector outlet, moves the computed balance)."""

REFINE_REACH_K: float = 1e-7
"""Farthest distance [K] from Brent's end point at which :func:`_refine_temperature` looks for the sign change
(a hundred times the temperature solve's 1e-9 K stopping distance)."""


def _refine_temperature(
    inputs: TankStepInputs, Q_source: float, T_K: float, T_lo_K: float, T_hi_K: float, tol_e: float
) -> tuple[TankStepState, tuple[TankStepState, TankStepState] | None]:
    """Refine a step root in temperature to the resolution of float64.

    Why: Brent's method stops within 1e-9 K of the root, and where a device's
    heat changes steeply with the end temperature (the 0.05 K storage-limit
    ramp of a large collector on a small tank over a long step) that
    distance leaves more energy residual than the tolerance although the
    balance is continuous and has a root.

    The bracket around ``T_K`` (Brent's end point) is widened from 1e-9 K
    by doubling, within ``[T_lo_K, T_hi_K]`` and up to
    :data:`REFINE_REACH_K`, until the residual is negative at its lower and
    positive at its upper end, and then bisected until a state meets the
    energy tolerance ``tol_e`` or the two ends are adjacent float64 values.
    The reach is a hundred times Brent's stopping distance: an end point
    farther from the sign change is not Brent's converged root, and the
    caller reports its residual instead of searching the whole bracket.

    Bisection assumes that the computed residual is monotone, so that the
    closed bracket holds the representable temperature nearest the root.
    Rounding inside a device's heat (the collector outlet moves by a few
    ulps in either direction from one tank ulp to the next) can break that
    on the ulp scale: the two bracket ends both miss the tolerance while a
    float64 temperature just outside meets it.  Before the bracket is
    reported, the :data:`REFINE_NEIGHBOURS` float64 temperatures stepping
    outward (``nextafter``) from each end are evaluated, none beyond
    :data:`REFINE_REACH_K` from ``T_K`` nor outside ``[T_lo_K, T_hi_K]``.
    Of the neighbours whose computed residual meets the tolerance, the one
    with the smallest absolute residual is returned; a tie goes to the one
    fewer steps from the bracket, then to the lower temperature (so the
    choice depends only on the computed residuals).  The acceptance test is
    the computed residual, as for every other state.

    Result: ``(state, None)`` for a state within the tolerance, else
    ``(best, (lower, upper))``: the end state with the smaller residual and
    the two states of the closed bracket, whose residuals both exceed the
    tolerance with opposite signs while no scanned neighbour meets it (the
    balance jumps over zero between two adjacent temperatures, or changes
    across them by more than the tolerance).  ``(state at T_K, None)`` when no sign change is
    found within the reach (the caller reports the residual).  No side
    effects.
    """
    at = _tank_residual(T_K, inputs, Q_source)
    if abs(at.r_energy) <= tol_e:
        return at, None
    width = 1e-9
    while True:
        a, b = max(T_lo_K, T_K - width), min(T_hi_K, T_K + width)
        lower, upper = _tank_residual(a, inputs, Q_source), _tank_residual(b, inputs, Q_source)
        for end in (lower, upper):
            if abs(end.r_energy) <= tol_e:
                return end, None
        if lower.r_energy < 0.0 < upper.r_energy:
            break
        if width >= REFINE_REACH_K or (a <= T_lo_K and b >= T_hi_K):
            return at, None
        width = min(2.0 * width, REFINE_REACH_K)
    while True:
        m = 0.5 * (a + b)
        if not a < m < b:
            break
        mid = _tank_residual(m, inputs, Q_source)
        if abs(mid.r_energy) <= tol_e:
            return mid, None
        if mid.r_energy < 0.0:
            a, lower = m, mid
        else:
            b, upper = m, mid
    neighbour = _in_tolerance_neighbour(inputs, Q_source, (a, b), T_K, T_lo_K, T_hi_K, tol_e)
    if neighbour is not None:
        return neighbour, None
    best = lower if abs(lower.r_energy) <= abs(upper.r_energy) else upper
    return best, (lower, upper)


def _in_tolerance_neighbour(
    inputs: TankStepInputs,
    Q_source: float,
    bracket_K: tuple[float, float],
    T_K: float,
    T_lo_K: float,
    T_hi_K: float,
    tol_e: float,
) -> TankStepState | None:
    """The scanned float64 neighbour of a closed bracket that meets the tolerance (see :func:`_refine_temperature`).

    Steps :data:`REFINE_NEIGHBOURS` times outward from each end of
    ``bracket_K`` with ``nextafter``, within :data:`REFINE_REACH_K` of
    ``T_K`` and within ``[T_lo_K, T_hi_K]``.  Result: the in-tolerance
    state with the smallest absolute residual (ties: fewer steps, then the
    lower temperature), or ``None``.  No side effects.
    """
    found: list[tuple[float, int, float, TankStepState]] = []
    for end_K, direction in ((bracket_K[0], -math.inf), (bracket_K[1], math.inf)):
        T = end_K
        for steps in range(1, REFINE_NEIGHBOURS + 1):
            T = math.nextafter(T, direction)
            if not (T_lo_K <= T <= T_hi_K and abs(T - T_K) <= REFINE_REACH_K):
                break
            state = _tank_residual(T, inputs, Q_source)
            if abs(state.r_energy) <= tol_e:
                found.append((abs(state.r_energy), steps, T, state))
    if not found:
        return None
    return min(found, key=lambda item: item[:3])[3]


def _solve_sliding(
    inputs: TankStepInputs, Q_source: float, bracket: tuple[TankStepState, TankStepState], tol_e: float
) -> TankStepState | None:
    """Close a step balance that jumps over zero where the collector loop stops (Filippov's sliding solution).

    Why: TMHP's collector loop runs while its gain is positive and stops at
    the tank temperature ``T*`` where the gain reaches zero; its pump heat
    stops with it, so the heat into the tank jumps from the pump heat to
    zero at ``T*`` (the storage-limit and boiling ramps are continuous).  If
    that jump crosses zero the step balance has no root: run throughout the
    step, the loop would carry the tank past ``T*``, where it is stopped;
    stopped throughout, the tank would end below ``T*``, where it runs.  The
    physical state is the tank held at ``T*`` with the loop running the
    share ``d`` of the step that closes the balance there (the loop
    "chatters" on the switching surface).  TMHP's implicit solve accepts
    ``T*`` with the jump's residual left; this closes it.

    Detection: ``bracket`` is the pair of states :func:`_refine_temperature`
    left at two adjacent temperatures ``T_a < T_b``, both beyond the
    tolerance with opposite signs, so the balance itself jumps.  A
    subsystem whose step dict offers ``"slide"``, a callable
    ``slide(T_tank_K, dV_in) -> (heat, electricity)`` returning its running
    side, is used only when the jump is its own zero-gain stop: at ``T_b``
    its heat and electricity are exactly zero, at ``T_a`` its heat is
    positive, its running side at ``T_b`` is positive, and with it held off
    the balance no longer jumps over zero.  A continuous ramp never
    qualifies (its heat above the switch is not zero), and neither does a
    jump of another device (a thermostat, a lamp).

    Result: the state at ``T_b`` with the device at ``d`` times its running
    heat and electricity, ``d = r_off / (dt Q_on)`` with ``r_off`` the
    residual with the device off, accepted for ``0 < d < 1`` when that state
    meets the energy tolerance; its ``sliding = {name: d}``.  ``None``
    otherwise (the caller reports its failure).  No side effects.

    Raises
    ------
    ValueError
        As :func:`_evaluate`, for a ``slide`` result that is not two finite
        real numbers.
    """
    lower, upper = bracket
    if not (lower.r_energy < -tol_e and upper.r_energy > tol_e):
        return None
    T_a, T_b = lower.T_end_K, upper.T_end_K
    dV_a, dV_b = lower.dV_tank_in, upper.dV_tank_in
    for name, sub in inputs.sub_states.items():
        if sub.get("slide") is None:
            continue
        Q_above = _evaluate(sub.get("Q_contribution", 0.0), T_b, dV_b, name, "Q_contribution")
        E_above = _evaluate(sub.get("E_subsystem", 0.0), T_b, dV_b, name, "E_subsystem")
        Q_below = _evaluate(sub.get("Q_contribution", 0.0), T_a, dV_a, name, "Q_contribution")
        on = sub["slide"](T_b, dV_b)
        Q_on = _evaluate(on[0], T_b, dV_b, name, "slide heat")
        E_on = _evaluate(on[1], T_b, dV_b, name, "slide electricity")
        if not (Q_above == 0.0 and E_above == 0.0 and Q_below > 0.0 and Q_on > 0.0):
            continue  # not this device's stop: it does not switch from running to zero here

        held = replace(
            inputs, sub_states={**inputs.sub_states, name: {**sub, "Q_contribution": 0.0, "E_subsystem": 0.0}}
        )
        r_off = _tank_residual(T_b, held, Q_source).r_energy
        if _tank_residual(T_a, held, Q_source).r_energy < -tol_e and r_off > tol_e:
            continue  # the jump stays with this device held off: it is another device's
        d = r_off / (inputs.dt * Q_on)
        if not 0.0 < d < 1.0:
            continue
        shared = {**sub, "Q_contribution": d * Q_on, "E_subsystem": d * E_on}
        state = _tank_residual(T_b, replace(inputs, sub_states={**inputs.sub_states, name: shared}), Q_source)
        if abs(state.r_energy) <= tol_e:
            return replace(state, sliding={name: d})
    return None


def _solve_on_valve_fraction(
    inputs: TankStepInputs, Q_source: float, T_hi_K: float, T_lo_K: float | None = None
) -> TankStepState | None:
    """Locate a root on the valve's mixing branch in the hot fraction instead of the temperature.

    Why: on the mixing branch (mains ``T_c`` below the target ``T_t`` below
    the tank ``T``) the hot fraction is ``α = (T_t − T_c)/(T − T_c)``, whose
    slope ``|∂α/∂T| = (T_t − T_c)/(T − T_c)²`` reaches ``1/(T_t − T_c)`` at
    ``T = T_t``.  Withdrawal ``α D`` and the makeup it draws enter the energy
    residual, so ``|∂r/∂T| ≥ ρ c D dt |T_in − T| · |∂α/∂T|``: with 60 °C
    makeup and a mains 1 μK below the target this is ~1e11 J/K, so the 1e-9 K
    stopping distance of the temperature solve leaves ~100 J and even one
    rounding step of ``T`` (5.7e-14 K at 313 K) can exceed the energy
    tolerance; no stopping distance in ``T`` can be chosen.  As a function
    of ``α``, with ``T(α) = T_c + (T_t − T_c)/α``, the residual's slope is
    ``ρ c D dt (T − T_in) − (C + …)(T_t − T_c)/α²``, bounded and free of the
    ``1/(T_t − T_c)`` factor, so the root is found to round-off in ``α`` and
    the state is evaluated with that ``α`` (not recomputed from the rounded
    ``T``).  The energy check of the caller is unchanged.

    Preconditions: the temperature solve bracketed a root between
    ``T_lo_K`` (default: anywhere below ``T_hi_K``) and ``T_hi_K`` but
    stopped outside the energy tolerance.
    Result: the state at the root on the mixing branch between
    ``max(T_lo_K, T_t)`` and ``T_hi_K``, or ``None`` when the valve cannot
    mix (``T_c ≥ T_t``) or the residual does not change sign on that part of
    the branch (then the temperature is a well-conditioned variable and the
    caller reports its failure).  No side effects.
    """
    T_c, T_t = inputs.T_sup_K, inputs.T_mix_target_K
    if not T_c < T_t < T_hi_K:
        return None

    def g(alp: float) -> float:
        return _tank_residual(T_c + (T_t - T_c) / alp, inputs, Q_source, alp).r_energy

    alp_hi = (T_t - T_c) / (T_hi_K - T_c)
    alp_lo = 1.0 if T_lo_K is None or T_lo_K <= T_t else (T_t - T_c) / (T_lo_K - T_c)
    if not g(alp_lo) * g(alp_hi) < 0.0:
        return None
    alp, info = brentq(g, alp_hi, alp_lo, xtol=4.0 * np.finfo(float).eps, maxiter=200, full_output=True)
    if not getattr(info, "converged", False):
        return None
    alp = float(alp)
    return _tank_residual(T_c + (T_t - T_c) / alp, inputs, Q_source, alp)


CUTOFF_TOL_K: float = 1e-6
"""How far [K] a step the thermostat cut off may end from its upper bound (postcondition of
:func:`solve_tank_step`; the re-solve ends there to the solver's 1e-9 K)."""


def solve_tank_step(inputs: TankStepInputs, Q_source: float, T_cutoff_K: float | None = None) -> TankStepState:
    """Solve one tank step, with an optional in-step thermostat cutoff.

    Preconditions: ``inputs`` as for :func:`tank_mass_energy_residual`.
    Result: the accepted :class:`TankStepState`, at the one root of the step
    balance (:func:`_solve_fixed_source`).  When ``T_cutoff_K`` is given and
    the full source rate would end the step above it, the source is reduced
    to the step-average rate that ends exactly at ``T_cutoff_K`` (the
    thermostat switching off within the step); ``state.Q_source`` holds the
    delivered rate and ``state.source_cut_off`` is true.  The re-solved end
    temperature equals ``T_cutoff_K`` only to round-off, so the cut-off is
    reported explicitly instead of being inferred from the temperature.

    The balance is linear in the source, ``r(T, Q) = r(T, 0) − dt Q``, and
    increases in ``T``.  A full-rate root above the bound therefore means
    ``r(T_cutoff, Q_source) < 0``, and the rate that ends at the bound,
    ``Q_needed = r(T_cutoff, 0)/dt``, lies below ``Q_source``.  When it is
    not positive, the tank passes the bound with the source off (heat from
    the makeup or a device) and ends where those sources take it, at or above
    the bound, with the source cut to zero.

    Postconditions of the cutoff, checked: the reduced rate lies below the
    full rate (a full-rate root within :data:`CUTOFF_TOL_K` of the bound is
    kept as it is), and the re-solved step ends within :data:`CUTOFF_TOL_K`
    of the bound, or, with the source off, not below it.

    ``Q_source`` and ``T_cutoff_K`` are checked as given
    (:func:`real_number`) before any arithmetic and only their Python
    floats are used: a NumPy ``float32`` source in the Brent loop rounded
    the balance to its own precision (and a ``float16`` one overflowed to
    NaN).

    Raises
    ------
    ValueError
        If ``Q_source`` is not a finite real number >= 0, or ``T_cutoff_K``
        is neither ``None`` nor a finite real number above 0 K; or as
        :func:`tank_mass_energy_residual` for a subsystem result.
    RuntimeError
        Propagated from the solve when a step cannot be accepted, or when a
        cutoff postcondition fails.
    """
    Q_source = real_number("Q_source", Q_source)
    if not (math.isfinite(Q_source) and Q_source >= 0):
        raise ValueError(f"Q_source must be finite and >= 0 W, got {Q_source}")
    if T_cutoff_K is not None:
        T_cutoff_K = real_number("T_cutoff_K", T_cutoff_K)
        if not (math.isfinite(T_cutoff_K) and T_cutoff_K > 0):
            raise ValueError(f"T_cutoff_K must be finite and above 0 K, got {T_cutoff_K}")
    state = _solve_fixed_source(inputs, Q_source)
    if T_cutoff_K is not None and Q_source > 0 and state.T_end_K > T_cutoff_K:
        Q_needed = max(0.0, _tank_residual(T_cutoff_K, inputs, 0.0).r_energy / inputs.dt)
        if not Q_needed < Q_source:
            if state.T_end_K - T_cutoff_K <= CUTOFF_TOL_K:
                return replace(state, source_cut_off=True)
            raise RuntimeError(
                f"thermostat cutoff postcondition failed: the step ends at {state.T_end_K:.6f} K above the "
                f"bound {T_cutoff_K:.6f} K, but ending at the bound needs {Q_needed:.6g} W, not less than the "
                f"full source {Q_source:.6g} W"
            )
        state = replace(_solve_fixed_source(inputs, Q_needed), source_cut_off=True)
        off = state.T_end_K - T_cutoff_K
        if not (abs(off) <= CUTOFF_TOL_K if Q_needed > 0 else off >= -CUTOFF_TOL_K):
            raise RuntimeError(
                f"thermostat cutoff postcondition failed: the step with the reduced source {Q_needed:.6g} W "
                f"ends at {state.T_end_K:.6f} K, not at "
                f"{'the bound' if Q_needed > 0 else 'or above the bound'} {T_cutoff_K:.6f} K"
            )
    return state


# ------------------------------------------------------------------
# Exergy helpers
# ------------------------------------------------------------------


def flow_exergy(G: Any, T_K: Any, T0_K: Any) -> Any:
    """Thermal flow exergy ``G [(T − T0) − T0 ln(T/T0)]`` [W] for capacity rate ``G`` [W/K].

    Rows with zero flow return 0 even when ``T_K`` is NaN (no stream).
    """
    G_arr = np.asarray(G, dtype=float)
    T0_arr = np.asarray(T0_K, dtype=float)
    T_arr = np.where(G_arr > 0, np.asarray(T_K, dtype=float), T0_arr)
    out = G_arr * ((T_arr - T0_arr) - T0_arr * np.log(T_arr / T0_arr))
    if isinstance(G, pd.Series):
        return pd.Series(out, index=G.index)
    if isinstance(T_K, pd.Series):
        return pd.Series(out, index=T_K.index)
    return out


def heat_exergy(Q: Any, T_C: Any, T0_C: Any) -> Any:
    """Exergy of the heat ``Q`` [W] at ``T_C`` for the dead state ``T0_C`` [°C]: ``Q (T - T0)/T_K`` [W].

    ``Q`` and both temperatures are read as float64 first, as ``float()``
    reads each value: an unsigned integer array does not wrap, an ``object``
    Series of numbers or a ``Fraction`` works as before, a ``float16`` or
    ``float32`` value keeps its value and the product is not rounded to its
    type (``np.float32(-273.15)`` lies 6.1e-6 K above absolute zero, so its
    kelvin value is not 0; ``np.float16(100)`` W 1e-6 K above the dead state
    gives 3.4e-7 W, not 0), and an integer is the float ``float()`` gives
    (two integers beyond ``2**53`` that round to the same float have no
    offset).  The offset from the dead state is then the
    difference of the two Celsius values (one rounding), divided by the
    kelvin value of ``T_C``.  The equal form ``Q (1 - T0_K/T_K)`` from the
    two rounded kelvin values cancels the leading digits where ``T`` is near
    ``T0``: at ``T0 = 20`` °C an offset of 1.4e-14 K gave 0 and 1e-9 K a
    coefficient 1.85e-5 too small (relative), at ``T0 = 1e20`` °C an offset
    of 16,384 K was 32 % off, and in ordinary runs the coefficient was off
    by up to 9.4e-13 (water 0.05 K from the dead state).  Here the result is
    within about four roundings of the exact value for the temperatures as
    read, and for ``T_C`` above absolute zero its sign is that of
    ``Q (T - T0)``.  A pandas Series argument
    keeps its index; scalar arguments give a Python float, as the other
    snapshot terms are.
    """
    heat, T, T0 = _to_float(Q), _to_float(T_C), _to_float(T0_C)
    exergy = heat * ((T - T0) / cu.C2K(T))
    return float(exergy) if np.ndim(exergy) == 0 else exergy


def _to_float(value: Any) -> Any:
    """A Series or array as float64 (``float()`` per value of an ``object`` one), any other value by ``float()``."""
    if isinstance(value, (pd.Series, np.ndarray)):
        return value.astype(float)
    return float(value)


def specific_exergy(T_K: Any, T0_K: Any) -> Any:
    """Specific thermal exergy per unit heat capacity ``T − T0 − T0 ln(T/T0)`` [K]."""
    return (T_K - T0_K) - T0_K * np.log(T_K / T0_K)


def _tank_core_exergy(df: pd.DataFrame, tank_wall_C: float, V_full: float, *, snapshot: bool) -> pd.DataFrame:
    """Add tank and valve exergy columns computed from the run's own row states.

    Preconditions: ``df`` holds the core columns the model wrote itself: the
    pieces of a run (start/end states, flows, temperatures, ``dt``) or, with
    ``snapshot``, the one row of a steady snapshot, which has no start state
    and therefore ``Xst_tank = 0``.
    Result: ``df`` (modified in place and returned) with ``X_tank_w_in``,
    ``X_tank_w_out``, ``X_mix_sup_w_in``, ``X_mix_w_out``, ``X_tank_loss``,
    ``Xst_tank`` (exact inventory difference), ``Xc_mix`` and the service
    heat ``Q_tank_w_out`` (relative to the mains) [W].
    """
    T0 = cu.C2K(df["T0 [°C]"])
    T1 = cu.C2K(df["T_tank_w [°C]"])
    T_sup = cu.C2K(df["T_sup_w [°C]"])
    T_mix = cu.C2K(df["T_mix_w_out [°C]"])
    G_in = RHO_C_W * df["dV_tank_w_in [m3/s]"]
    G_out = RHO_C_W * df["dV_tank_w_out [m3/s]"]
    G_cold = RHO_C_W * df["dV_mix_sup_w_in [m3/s]"]
    G_mix = RHO_C_W * df["dV_mix_w_out [m3/s]"]

    df["X_tank_w_in [W]"] = flow_exergy(G_in, cu.C2K(df["T_tank_w_in [°C]"]), T0)
    df["X_tank_w_out [W]"] = flow_exergy(G_out, T1, T0)
    df["X_mix_sup_w_in [W]"] = flow_exergy(G_cold, T_sup, T0)
    df["X_mix_w_out [W]"] = flow_exergy(G_mix, T_mix, T0)
    df["Q_tank_w_out [W]"] = (G_mix * (T_mix - T_sup)).where(G_mix > 0, 0.0)
    df["X_tank_loss [W]"] = heat_exergy(df["Q_tank_loss [W]"], df["T_tank_w [°C]"], df["T0 [°C]"])

    if snapshot:
        df["Xst_tank [W]"] = 0.0
    else:
        Ts = cu.C2K(df["T_tank_w_start [°C]"])
        C1 = tank_wall_C + RHO_C_W * V_full * df["tank_level [-]"]
        C0 = tank_wall_C + RHO_C_W * V_full * df["tank_level_start [-]"]
        df["Xst_tank [W]"] = (C1 * specific_exergy(T1, T0) - C0 * specific_exergy(Ts, T0)) / df["dt [s]"]
    df["Xc_mix [W]"] = df["X_tank_w_out [W]"] + df["X_mix_sup_w_in [W]"] - df["X_mix_w_out [W]"]
    return df


@dataclass
class _RunColumns:
    """Owners of the result and exergy columns of one run (run-local, never kept on the model).

    Attributes
    ----------
    result : dict[str, str]
        Result column → subsystem reporting it: declared for the built-in
        devices at run start (:func:`_declared_columns`), learned from a
        custom device the first time it reports the column in the run.
    reported : dict[str, frozenset[str]]
        Subsystem → the result columns it reported in the run's first piece
        (a device reports the same columns in every piece).
    converted : dict[str, str | None]
        Exergy column the host derives from an electricity column → owner of
        that electricity (``None`` for the host).
    exergy : dict[str, str]
        Subsystem exergy column → subsystem.
    """

    result: dict[str, str] = field(default_factory=dict)
    reported: dict[str, frozenset[str]] = field(default_factory=dict)
    converted: dict[str, str | None] = field(default_factory=dict)
    exergy: dict[str, str] = field(default_factory=dict)


def _device_exergy(name: str, sub: Any, df: pd.DataFrame, T0_K: pd.Series) -> SubsystemExergy | None:
    """``sub.calc_exergy(df, T0_K)`` (``None`` without one), naming a column the device lacks.

    Raises
    ------
    ValueError
        If the device reads a column that no device and not the host reported
        in the run (instead of the ``KeyError`` the frame raises).
    """
    if not hasattr(sub, "calc_exergy"):
        return None
    try:
        return sub.calc_exergy(df, T0_K)
    except KeyError as err:
        missing = err.args[0] if err.args else None
        if isinstance(missing, str) and missing not in df.columns:
            raise ValueError(
                f"subsystem {name!r} reads the column {missing!r} for its exergy, which no device reported in this run"
            ) from None
        raise


def _declared_series(name: str, label: str, value: Any, df: pd.DataFrame) -> pd.Series:
    """A term ``label`` that subsystem ``name`` declares in its exergy, as a finite Series on the piece rows.

    Shared by the destruction ``Xc`` and the signed ledger terms
    ``X_tot_add``, ``X_in_tank_add`` and ``X_out_tank_add``: the value is
    checked as given, before any conversion or sum (which would drop an
    imaginary part, turn a timestamp or ``True`` into a number, or publish
    NaN with a converged solver).

    Raises
    ------
    ValueError
        If the value is neither a real number (:func:`is_real_number`: a
        Boolean or a NumPy time span such as ``np.timedelta64(5, 'ns')`` is
        not) nor a Series of real numbers on the rows' index (a Boolean,
        complex, date/time or object Series is rejected), or is not finite
        (an integer beyond the float range is not, :func:`finite_float`);
        the message names the subsystem and the term
        (``subsystem 'meter' declares its X_tot_add ...``).
    """
    if isinstance(value, pd.Series):
        if not value.index.equals(df.index):
            raise ValueError(
                f"subsystem {name!r} declares its {label} on an index other than the run's piece rows "
                f"({len(value)} values for {len(df)} rows)"
            )
        dtype = value.dtype
        real = pd.api.types.is_numeric_dtype(dtype) and not (
            pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_complex_dtype(dtype)
        )
        if not real:
            raise ValueError(
                f"subsystem {name!r} declares its {label} with dtype {dtype}; give real numbers [W] "
                "(not Boolean, complex, date/time or object values)"
            )
        try:
            arr = value.to_numpy(dtype=float)
        except (TypeError, ValueError):
            raise ValueError(f"subsystem {name!r} declares its {label} with non-numeric values") from None
    elif is_real_number(value):
        number = finite_float(value)
        if number is None:
            raise ValueError(f"subsystem {name!r} declares its {label} as {value!r}, which is not finite")
        arr = np.full(len(df), number)
    else:
        raise ValueError(
            f"subsystem {name!r} declares its {label} as {type(value).__name__}; give a pandas "
            "Series on the run's piece rows or a number [W]"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"subsystem {name!r} declares its {label} with values that are not finite")
    return pd.Series(arr, index=df.index)


def _declared_destruction(name: str, value: Any, df: pd.DataFrame) -> pd.Series:
    """A subsystem's declared destruction ``Xc`` as a Series on the piece rows, checked.

    Raises
    ------
    ValueError
        As :func:`_declared_series` (a real number or a Series of real
        numbers on the rows' index, finite), or if it is negative beyond
        :data:`DESTRUCTION_TOL_W` (the message names the subsystem).
    """
    series = _declared_series(name, "destruction Xc", value, df)
    arr = series.to_numpy()
    if (arr < -DESTRUCTION_TOL_W).any():
        raise ValueError(
            f"subsystem {name!r} declares a negative destruction Xc (lowest {arr.min():.6g} W) beyond the "
            f"round-off tolerance {DESTRUCTION_TOL_W} W"
        )
    return series


def _aggregate_subsystem_exergy(
    df: pd.DataFrame,
    subsystems: dict,
    T0_K: pd.Series,
    reserved: frozenset[str],
    columns: _RunColumns,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Merge subsystem exergy columns into the run's piece rows and sum their ledger contributions.

    ``columns.result`` maps each subsystem result column to its subsystem;
    ``columns.converted`` maps each exergy column the host derived from an
    electricity column (:meth:`StorageTankModel._electricity_exergy`) to the
    owner of that electricity column (``None`` for the host).

    Result: ``(X_tot_add, X_in_tank_add, X_out_tank_add, Xc)`` as Series
    [W], ``Xc`` the sum of the subsystems' declared destructions (each added
    once; a subsystem without ``calc_exergy`` adds none, its destruction is
    inside ``Xc_tank``).
    Effects: subsystem columns are written into ``df``; ``columns.exergy``
    receives ``{exergy column: subsystem name}``.

    Raises
    ------
    ValueError
        If a subsystem without its own exergy model reports heat different from
        its electricity (the default in-tank electrical-load rule cannot apply),
        if its declared destruction is invalid (:func:`_declared_destruction`)
        or a ledger term ``X_tot_add``/``X_in_tank_add``/``X_out_tank_add``
        is not a finite real number or Series of them on the rows
        (:func:`_declared_series`; signed values are allowed),
        if its ``calc_exergy`` reads a column nobody reported
        (:func:`_device_exergy`), if a subsystem exergy column is one of the
        host's ``reserved`` columns or a result column of any subsystem, if it
        is an exergy column the host converted from the electricity of the
        host or of another subsystem (the owner of the electricity may report
        the same column, e.g. the collector's ``X_stc_pump``), or if two
        subsystems report the same exergy column (one would silently replace
        the other).
    """
    result_owners = columns.result
    converted_owners = columns.converted
    zero = pd.Series(0.0, index=df.index)
    tot, xin, xout, xc = zero.copy(), zero.copy(), zero.copy(), zero.copy()
    written: dict[str, str] = {}
    for name, sub in subsystems.items():
        ex = _device_exergy(name, sub, df, T0_K)
        if ex is None:
            E = df[f"E_sub_{name} [W]"]
            Q = df[f"Q_sub_{name} [W]"]
            if not np.allclose(Q.to_numpy(), E.to_numpy(), rtol=1e-12, atol=1e-9):
                raise ValueError(
                    f"subsystem {name!r} delivers heat different from its electricity; it must implement calc_exergy"
                )
            tot = tot + E
            xin = xin + E
            continue
        destruction = _declared_destruction(name, ex.Xc, df)
        ledger = {term: _declared_series(name, term, getattr(ex, term), df) for term in LEDGER_TERMS}
        shadow = sorted(c for c in ex.columns if c in reserved)
        if shadow:
            raise ValueError(
                f"subsystem {name!r} reports exergy columns {shadow} that are reserved for the host model; "
                "give the subsystem its own column names"
            )
        overwrite = sorted(c for c in ex.columns if c in result_owners)
        if overwrite:
            raise ValueError(
                f"subsystem {name!r} reports exergy columns {overwrite} that would overwrite the result column "
                f"of subsystem {result_owners[overwrite[0]]!r}; give the exergy columns their own names"
            )
        foreign = sorted(c for c in ex.columns if c in converted_owners and converted_owners[c] != name)
        if foreign:
            owner = converted_owners[foreign[0]]
            raise ValueError(
                f"subsystem {name!r} reports exergy columns {foreign} that the host derives from the "
                f"electricity of {'the host' if owner is None else f'subsystem {owner!r}'}; "
                "give the exergy columns their own names"
            )
        clash = sorted(c for c in ex.columns if c in written)
        if clash:
            raise ValueError(
                f"subsystems {written[clash[0]]!r} and {name!r} both report exergy columns {clash}; "
                "give each subsystem distinct result columns"
            )
        written.update(dict.fromkeys(ex.columns, name))
        for col, s in ex.columns.items():
            df[col] = s
        tot = tot + ledger["X_tot_add"]
        xin = xin + ledger["X_in_tank_add"]
        xout = xout + ledger["X_out_tank_add"]
        xc = xc + destruction
    columns.exergy.update(written)
    return tot, xin, xout, xc


ELECTRICITY_COLUMNS: tuple[str, ...] = ("E_heater [W]", "E_uv [W]", "E_stc_pump [W]")
"""Electricity columns whose exergy equals their energy (allowlist; fuel columns excluded)."""


def _electricity_to_exergy(df: pd.DataFrame) -> pd.DataFrame:
    """Copy each allow-listed electricity column ``E_x [W]`` to ``X_x [W]`` (in place).

    Fuel columns such as ``E_NG [W]`` are deliberately not converted: their
    chemical exergy is not equal to their energy.
    """
    for col in ELECTRICITY_COLUMNS:
        if col in df.columns:
            df["X_" + col[2:]] = df[col]
    return df


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _names_copy(rule: Any, copies: dict[str, str]) -> bool:
    """Whether ``rule`` is ``("flow", weight)`` whose weight names one of ``copies`` (:func:`_copied_exergy`).

    A weight names a copy when it is the same key (equal and with the same
    hash, such as ``np.str_`` or ``collections.UserString`` of the name),
    as when the rows are looked up.  Only used rules are asked: a used
    subsystem rule's weight was checked to be hashable and found among the
    reported columns, and the host's weights are column names.
    """
    if not (isinstance(rule, tuple) and len(rule) > 1 and rule[:1] == ("flow",)):
        return False
    return rule[1] in copies


def _copied_exergy(columns: _RunColumns) -> dict[str, str]:
    """The run's exergy columns that are copies of an electricity column, mapped to that column.

    These are the columns :func:`_electricity_to_exergy` derived that no
    subsystem replaced with an exergy column of its own (the collector's
    ``X_stc_pump`` replaces the copy of its pump electricity).
    """
    return {x: "E_" + x[2:] for x in columns.converted if x not in columns.exergy}


# ------------------------------------------------------------------
# Solar thermal collector adapters (TMHP SolarThermalCollector)
# ------------------------------------------------------------------

STC_MODES: tuple[str, ...] = ("tank_circuit", "mains_preheat")

COLLECTOR_NUMBERS: tuple[str, ...] = (
    "A_stc",
    "stc_tilt",
    "stc_azimuth",
    "E_stc_pump",
    "eta0_stc",
    "a1_stc",
    "a2_stc",
    "b0_stc",
    "dT_stc_on",
    "dT_stc_off",
    "T_stc_tank_max",
    "T_stc_boil",
    "albedo",
    "preheat_start_hour",
    "preheat_end_hour",
)
"""Collector numbers the adapter checks as real numbers and stores as floats at every run.

Their ranges are TMHP's own: the adapter places a copy of the collector at the
model's site and clock (:meth:`SolarClock.place`), which runs TMHP's
constructor checks on the current values again."""

COLLECTOR_OPTIONAL: tuple[str, ...] = ("dV_stc_w", "K_d_stc", "T_stc_freeze", "T_stc_lockout")
"""Collector numbers that may be ``None``: the ISO test flow of the tank loop (``loop_flow``), the
diffuse incidence modifier derived from ``b0_stc``, and the freeze and stagnation protections switched off."""

COLLECTOR_REMOVED: tuple[str, ...] = (
    "A_stc_pipe",
    "alpha_stc",
    "h_o_stc",
    "h_r_stc",
    "k_ins_stc",
    "x_air_stc",
    "x_ins_stc",
)
"""Parameters of the former lumped collector model.  TMHP still converts them at construction;
a collector that carries one at run time (set after construction) is rejected."""


def check_live_collector(
    collector: Any,
    check: Callable[[dict[str, float]], None] | None = None,
    placement: Callable[[Any], None] | None = None,
) -> Any:
    """Check a TMHP collector's current (live) values before it is placed; shared by the models and helpers.

    ``collector`` must be TMHP's ``SolarThermalCollector`` itself (the
    caller checks the type, :func:`~enex_analysis.solar_site.check_device_type`,
    and names its own argument).  The parameters of the former
    lumped model (:data:`COLLECTOR_REMOVED`) must be unset; the numbers of
    :data:`COLLECTOR_NUMBERS` and :data:`COLLECTOR_OPTIONAL` are checked as
    given (real numbers; the optional ones may be ``None``), with a positive
    finite loop flow, a finite non-negative pump power and a heat loss
    (``a1_stc`` or ``a2_stc`` positive); the site fields ``latitude``,
    ``longitude`` and ``utc_offset_h`` are checked as real numbers too (not
    stored: placement compares them with the site and replaces them on its
    own copy, :meth:`SolarClock.place`) and a ``start_time`` that is not
    ``None`` is read as a checked Timestamp (:func:`calendar_time`, the
    reading the PV array's clock gets in placement; placement compares it
    with the model's clock at the site's offset), then ``check`` (the
    caller's own checks on the converted values) and ``placement`` (on the
    converted copy) run; last, TMHP's constructor checks run on a further
    copy without a clock, which is dropped: its range checks first, then its
    sky model and protections; the sky model it accepted is then set on the
    result as the plain name
    (:func:`~enex_analysis.solar_site.plain_sky_model`).  TMHP would read a
    clock there at the collector's own ``utc_offset_h``, adding the offset
    in pandas, which overflows for a valid instant near an end of a unit's
    range (``2262-04-11 15:00Z`` held in nanoseconds at UTC+9); placement
    sets the model's clock on its own copy and runs TMHP's constructor
    there.

    Result: a shallow copy of ``collector`` whose numbers are the checked
    Python floats (:func:`store_real_numbers` with ``device`` on the copy:
    a plain Python ``float`` or ``int`` is kept), whose ``start_time`` is
    the checked Timestamp and whose ``sky_model`` is the plain name;
    callers place and compute with it (passing the
    given ``start_time`` to :meth:`SolarClock.place` for its messages).
    ``collector`` itself is not changed.

    Raises
    ------
    ValueError
        For any of these values (the message names it).
    """
    removed = [name for name in COLLECTOR_REMOVED if getattr(collector, name, None) is not None]
    if removed:
        raise ValueError(
            f"collector {removed[0]} is a parameter of the former lumped collector model and is not supported; "
            "describe the collector with A_stc, eta0_stc, a1_stc, a2_stc and b0_stc (ISO 9806)"
        )
    fields = {name: f"collector {name}" for name in (*COLLECTOR_NUMBERS, *COLLECTOR_OPTIONAL)}

    def check_values(values: dict[str, float]) -> None:
        dV = values.get("dV_stc_w")
        if dV is not None and not (math.isfinite(dV) and dV > 0):
            raise ValueError(f"collector loop flow dV_stc_w must be positive and finite, got {dV}")
        E = values["E_stc_pump"]
        if not (math.isfinite(E) and E >= 0):
            raise ValueError(f"collector pump power E_stc_pump must be finite and >= 0, got {E}")
        if values["a1_stc"] == 0.0 and values["a2_stc"] == 0.0:
            raise ValueError(
                "collector a1_stc = a2_stc = 0 describes a lossless collector, whose idle (stagnation) "
                "temperature is unbounded; give a1_stc > 0 or a2_stc > 0 (ISO 9806 heat-loss coefficients)"
            )
        if check is not None:
            check(values)

    for name in SITE_FIELDS:
        # Checked before TMHP's constructor checks on the copy, whose float() of an integer beyond float64
        # escapes as an unnamed OverflowError; placement compares them with the site (SolarClock.place).
        real_number(f"collector {name}", getattr(collector, name))
    start_time = getattr(collector, "start_time", None)
    # Read before TMHP's constructor checks hand it to pandas (a float16 overflows there, a timedelta64 escapes
    # as a TypeError, and pandas 3.1, so the TMHP constructor, rejects a 15m datetime64, which calendar_time
    # reads exactly); placement compares it with the model's clock at the site's offset (SolarClock.place).
    timestamp = None if start_time is None else calendar_time(start_time, "collector start_time")
    checked = copy.copy(collector)
    if timestamp is not None:
        checked.start_time = timestamp
    store_real_numbers(checked, fields, optional=COLLECTOR_OPTIONAL, check=check_values, device=True)
    if placement is not None:
        placement(checked)
    configured = copy.copy(checked)  # dropped: placement runs TMHP's constructor on its own copy
    configured.start_time = None  # placement compares the clock with the model's, at the site's offset
    configured.__post_init__()
    checked.sky_model = plain_sky_model("collector", checked.sky_model)
    return checked


PREHEAT_UNUSED: tuple[str, ...] = ("dT_stc_on", "dT_stc_off", "T_stc_lockout", "E_stc_pump", "dV_stc_w")
"""Collector settings that have no effect in the mains-preheat placement (TMHP's ``STCPreheat``
semantics): the collector carries the tank makeup flow, driven by the mains pressure, so it has no
pump (``E_stc_pump``) and no loop flow of its own (``dV_stc_w``), and no differential controller
(``dT_stc_on``, ``dT_stc_off``) and no stagnation lock-out (``T_stc_lockout``).  A value other than
TMHP's default is rejected there instead of being ignored."""

COLLECTOR_PERFORMANCE_KEYS: tuple[str, ...] = (
    "Q_sol_stc",
    "S_sol_stc",
    "X_sol_stc",
    "Q_stc_w_in",
    "Q_stc_w_out",
    "Q_stc_pump_w_out",
    "Q_l_stc",
    "T_stc_w_out_K",
    "T_stc_pump_w_out_K",
    "T_stc_K",
)
"""The collector performance values the adapter reads (each checked finite and used as a float)."""


def is_solar_collector(obj: object) -> bool:
    """Whether ``obj`` is a TMHP ``SolarThermalCollector`` (the ISO 9806 collector) or claims to be one.

    The models route such a value to a collector placement, which accepts
    only TMHP's class itself (:func:`check_solar_collector`); a subclass or
    a proxy is rejected there by name.  A value whose class cannot be looked
    up (an expired weak proxy, a ``__class__`` that raises) is not one: the
    models pass it on to :func:`adapt_subsystem`, which names it.
    """
    try:
        return isinstance(obj, SolarThermalCollector)
    except Exception:  # the lookup of a claimed __class__ failed
        return False


def check_solar_collector(name: str, obj: object) -> None:
    """Reject ``obj`` unless it is TMHP's ``SolarThermalCollector`` itself, with no attribute over a method.

    A subclass is rejected too (:func:`~enex_analysis.solar_site.check_device_type`), and so
    is a collector holding a callable of its own over a method of its class
    (:func:`~enex_analysis.solar_site.reject_own_methods`), which the checked and placed
    copies would share.

    Raises
    ------
    TypeError
        If ``obj``'s own type is not ``SolarThermalCollector`` (a subclass
        included), or it holds a callable of its own over a method of the
        class; the message names ``name``.
    """
    check_device_type(name, obj, SolarThermalCollector)
    reject_own_methods(name, obj)


def collector_context(ctx: StepContext) -> StepContext:
    """A copy of ``ctx`` whose numbers a collector adapter reads are checked Python floats.

    The piece start and width (``current_time_s``, ``dt_s``), the step
    interval (``step_time_s``, ``step_dt_s``, each ``None`` or a number), the
    start-of-piece tank temperature ``T_tank_w_K``, the ambient ``T0_K`` and
    the irradiances ``I_DN``, ``I_dH``.  The host builds its context from
    Python floats; a caller of an adapter may not, and a NumPy ``float16``
    or ``float32`` value would keep TMHP's arithmetic (the day of year of the
    sun's position, the collector balance) and the controller comparisons in
    its own precision.  A Python float or NumPy float64 gives the same value
    and so the same arithmetic.

    Raises
    ------
    ValueError
        If a time is not a finite real number, a width is not a finite
        positive real number, a temperature is not a finite real number
        above 0 K, or an irradiance is not a finite non-negative real number
        (the message names the field, ``StepContext.dt_s``).
    """

    def width(name: str, value: Any) -> float:
        return positive_step(f"StepContext.{name}", real_number(f"StepContext.{name}", value))

    def irradiance(name: str, value: Any) -> float:
        number = finite_number(f"StepContext.{name}", value)
        if not number >= 0.0:
            raise ValueError(f"StepContext.{name} must be >= 0 W/m2, got {number}")
        return number

    step_time, step_dt = ctx.step_time_s, ctx.step_dt_s
    return replace(
        ctx,
        current_time_s=finite_number("StepContext.current_time_s", ctx.current_time_s),
        dt_s=width("dt_s", ctx.dt_s),
        step_time_s=None if step_time is None else finite_number("StepContext.step_time_s", step_time),
        step_dt_s=None if step_dt is None else width("step_dt_s", step_dt),
        T_tank_w_K=absolute_temperature("StepContext.T_tank_w_K", ctx.T_tank_w_K),
        T0_K=absolute_temperature("StepContext.T0_K", ctx.T0_K),
        I_DN=irradiance("I_DN", ctx.I_DN),
        I_dH=irradiance("I_dH", ctx.I_dH),
    )


def trial_tank_K(T_tank_K: Any) -> float:
    """The tank temperature [K] a solver passes to a collector's coupling callable, as a checked Python float.

    Raises
    ------
    ValueError
        If it is not a finite real number above 0 K (the message names
        ``T_tank_K``).
    """
    return absolute_temperature("T_tank_K", T_tank_K)


def makeup_flow(name: str, value: Any) -> float:
    """A makeup flow [m³/s] a collector adapter reads, as a checked Python float.

    Raises
    ------
    ValueError
        If it is not a finite non-negative real number (the message names
        ``name``).
    """
    flow = finite_number(name, value)
    if not flow >= 0.0:
        raise ValueError(f"{name} must be >= 0 m3/s, got {flow}")
    return flow


def _run_share(value_C: float, limit_C: float) -> float:
    """Share of a piece the collector runs as ``value_C`` passes ``limit_C`` (TMHP's ramp).

    1 at or below the limit, falling linearly to 0 over
    :data:`~tmhp._stc_scenarios.TANK_LIMIT_RAMP_K` above it, so the step
    balance stays continuous in the end temperature.
    """
    return float(min(1.0, max(0.0, 1.0 - (value_C - limit_C) / TANK_LIMIT_RAMP_K)))


class _ModelCheck:
    """A model's finished check of a collector adapter it was given, for one build.

    ``adapter`` is the adapter itself (also when the model was given a weak
    proxy to it, :func:`_identified_object`); ``checked``, ``start_time``
    and ``placed`` are the result of the model's check of its one read of
    the adapter's ``collector`` and its placement at the model's clock.  The
    model keeps the record in :data:`_MODEL_WORK` only while it calls the
    adapter's ``check_ratings`` (:func:`_check_and_place_given_collector`),
    never on the adapter.
    """

    __slots__ = ("adapter", "checked", "start_time", "placed")

    def __init__(self, adapter: Any, checked: Any, start_time: Any, placed: Any) -> None:
        self.adapter = adapter
        self.checked = checked
        self.start_time = start_time
        self.placed = placed


class _ModelWork(threading.local):
    """The model checking its configuration or running in the current thread, its check of an adapter, new adapters.

    ``checking`` is the model whose configuration check
    (:meth:`StorageTankModel.validate_configuration`) is in progress in this
    thread, else ``None``, and ``running`` the model whose dynamic run
    (:meth:`StorageTankModel._run_dynamic`) is, from its claim until its
    results are published, its own check included; no other check of a model
    can start in either (:func:`_claim_model`), so the two are at most
    one model.  ``adapter``
    is that model's check of a collector adapter while it calls the
    adapter's ``check_ratings`` (:func:`_check_and_place_given_collector`),
    else ``None``: the model checks one adapter at a time.
    ``constructing`` holds the collector adapters whose constructor is
    checking them, innermost last: that check is not refused
    (:func:`_refuse_during_model_work`).  Each constructor puts back the
    tuple it found, so ending its entry makes no call.
    """

    def __init__(self) -> None:
        self.checking: Any = None
        self.running: Any = None
        self.adapter: _ModelCheck | None = None
        self.constructing: tuple[Any, ...] = ()


_MODEL_WORK = _ModelWork()
"""Model checks and runs in progress, per thread (:func:`_claim_model`, :func:`_refuse_during_model_work`)."""


def _model_check_of(receiver: Any) -> _ModelCheck | None:
    """The model check in progress in this thread of the adapter ``receiver`` is, else ``None``.

    ``receiver`` is that adapter if it is the adapter itself or a weak
    proxy among its weak references (:func:`weakref.getweakrefs` of the
    adapter, compared by identity), so the adapter, the proxy the model was
    given and any other proxy to it all find the record.  Any other object
    finds none: a copy of the adapter, the same adapter in another thread, a
    call after the model's call has returned, or a weak reference that is
    not a proxy (a ``weakref.ref`` subclass is its own object, even when it
    is an adapter too).  Only the receiver's type is read, by
    :func:`type`, so no code of the receiver runs.
    """
    check = _MODEL_WORK.adapter
    if check is None:
        return None
    if check.adapter is receiver:
        return check
    if _is_weak_proxy(type(receiver)) and any(ref is receiver for ref in weakref.getweakrefs(check.adapter)):
        return check
    return None


class _SolarCollectorAdapter:
    """Common parts of the two collector placements (see subclasses).

    Physics
    -------
    The collector is TMHP's ISO 9806 model: on the mean fluid temperature
    ``T_m`` it gains ``A [η0 (K_b G_b + K_d G_d) − a1 (T_m − T0) − a2 (T_m − T0)|T_m − T0|]``,
    where ``G_b``/``G_d`` are the beam and diffuse irradiance *on the
    collector plane*.  They are transposed from the ``I_DN``/``I_dH``
    schedules with the sun position averaged over the sunlit samples of the
    whole step (TMHP ``plane_irradiance`` with the step width; every piece
    of a split step uses the step's value), at the model's
    ``site`` and ``start_time`` (:mod:`enex_analysis.solar_site`): the
    adapter evaluates a copy of the collector placed there, built anew at
    every run from the collector's current values.

    Operating model
    ---------------
    Within a piece the collector may carry water only part of the time:
    ``stc_duty [-]`` (``f``, 0–1) is that share of the piece — the pump duty
    of the tank loop, the in-line share of the mains preheat (see the
    subclasses for the flow and what sets ``f``).  Every collector column is
    the piece average: heat, loss, absorbed solar and pump power are the
    running values times ``f``, the reported flow ``dV_stc`` is the average
    flow, and the temperatures are those while water flows; an idle
    collector reports no absorbed heat (the stagnating collector loses what
    it absorbs).  ``I_sol_stc [W/m2]`` is the irradiance on the collector
    plane and ``T_stc_stag [°C]`` the idle (stagnation) temperature of the
    collector in every piece.

    Protections (TMHP's collector fields, enforced in every piece)
    ---------------------------------------------------------------
    ``T_stc_freeze`` (drain-back freeze protection: no flow while the idle
    collector is below it, ``stc_freeze_protected [-]``), ``T_stc_tank_max``
    (storage limit, ``stc_limit_hold [-]``), ``T_stc_boil`` (boiling
    protection, ``stc_boil_protected [-]``) and, in the tank
    loop, the differential controller ``dT_stc_on``/``dT_stc_off`` and the
    stagnation lock-out ``T_stc_lockout`` (``stc_stagnation_lockout [-]``).
    See the subclasses for how each placement applies them.

    The operating window (``schedule``) opens and closes only at piece
    boundaries: the adapter reports its edges through :meth:`breakpoints`,
    so a piece lies wholly inside or wholly outside it.  An empty
    ``schedule`` (``[]``) permits no hour: the collector never runs; only
    ``None`` leaves the window to the placement's default.  A step row
    aggregates its pieces (duty and rates averaged, temperatures weighted by
    ``dV_stc``, flags true if any piece set them).

    An adapter holds the state of the run it is in (its checked and placed
    collector, the controller and the beam log), so one adapter is not run
    by two models at the same time, nor placed again (:meth:`bind_clock`)
    while a model runs it.  A run reads the placement alone, so checking
    the adapter again meanwhile (:meth:`check_ratings`) changes its checked
    copy but not the run.
    """

    mode: str = ""
    aggregation: dict = {  # noqa: RUF012 - read-only class constant
        "T_stc_w_in [°C]": ("flow", "dV_stc [m3/s]"),
        "T_stc_w_out [°C]": ("flow", "dV_stc [m3/s]"),
        "T_stc_pump_w_out [°C]": ("flow", "dV_stc [m3/s]"),
        "T_stc [°C]": ("flow", "dV_stc [m3/s]"),
    }
    """How the step row aggregates the collector columns of its pieces (see :func:`_aggregate_pieces`)."""
    RESULT_COLUMNS: tuple[str, ...] = (
        "stc_active [-]",
        "stc_duty [-]",
        "stc_freeze_protected [-]",
        "stc_limit_hold [-]",
        "stc_boil_protected [-]",
        "stc_stagnation_lockout [-]",
        "I_DN_stc [W/m2]",
        "I_dH_stc [W/m2]",
        "I_sol_stc [W/m2]",
        "T_stc_stag [°C]",
        "Q_sol_stc [W]",
        "S_sol_stc [W/K]",
        "X_sol_stc [W]",
        "Q_stc_w_in [W]",
        "Q_stc_w_out [W]",
        "Q_stc_pump_w_out [W]",
        "Q_l_stc [W]",
        "dV_stc [m3/s]",
        "T_stc_w_in [°C]",
        "T_stc_w_out [°C]",
        "T_stc_pump_w_out [°C]",
        "T_stc [°C]",
        "E_stc_pump [W]",
    )
    """Result columns the collector owns (declared at run start, see :func:`_declared_columns`)."""

    def __init__(
        self, collector: Any, schedule: Sequence[tuple[float, float]] | None = None, *, name: str = "stc"
    ) -> None:
        """Wrap ``collector``; ``schedule`` (hour windows) restricts when it may run (see subclasses).

        ``name`` is what the type check calls the collector here and in
        :meth:`check_ratings` (the model's argument, or ``subsystem 'key'``
        for an entry of a subsystem mapping); it is kept in a private
        attribute.  A model given this adapter reads its ``collector`` once at
        every run, checks it under the model's own argument or key and
        places the checked copy at the model's site and clock itself
        (:func:`_check_and_place_given_collector`).  Outside a model the
        adapter is placed with :meth:`bind_clock`; used without a placement
        it raises :class:`~enex_analysis.solar_site.MissingSolarClockError`.

        Raises
        ------
        TypeError
            If ``collector`` is not TMHP's ``SolarThermalCollector`` itself
            (a subclass is rejected too, :func:`check_solar_collector`).
        ValueError
            As :meth:`check_ratings`.
        """
        check_solar_collector(name, collector)
        self._collector_name = name
        self.collector = collector
        self.schedule = list(schedule) if schedule is not None else None
        self._checked: Any = None
        self._given_start_time: Any = None
        self._placed: Any = None
        self.beam_log = BeamLog("solar collector")
        self._controller: dict[str, bool] = dict(STC_CONTROLLER_STATE0)
        # Its own first check is not refused during a model's check.  Set and put back by assignment only (no call), so
        # a profile hook that raises cannot leave the adapter marked as constructing.
        constructing = _MODEL_WORK.constructing
        try:
            _MODEL_WORK.constructing = (*constructing, self)
            self.check_ratings()
        finally:
            _MODEL_WORK.constructing = constructing

    def check_ratings(self) -> None:
        """Check the collector's current values.

        ``self.collector`` is read once: the type check, the numbers and the
        placement (:meth:`bind_clock`) all use that object.  The numbers of
        :data:`COLLECTOR_NUMBERS` and :data:`COLLECTOR_OPTIONAL` are checked
        as given (real numbers; the optional ones may be ``None``) and
        converted to Python floats on a copy of the collector
        (:func:`check_live_collector`); the collector itself is not changed.
        TMHP's constructor checks then run on a further copy without a clock,
        which is dropped; the checked copy is placed at a site and clock
        later, where TMHP's constructor runs again.

        A model given this adapter checks and places the collector itself at
        the start of every run and then calls this method: while it does,
        the method reads nothing and takes copies of the model's checked
        copy and placement (:class:`_ModelCheck`), so an override that calls
        it, through the adapter or any weak proxy to it, sees the model's
        result but cannot change the copies the model then sets.  Outside a
        model's call it does not change the placement: a run reads the
        placement alone (:attr:`placed`).  Called on a weak proxy (also as
        ``SolarCollectorMainsPreheat.check_ratings(proxy)``), it checks the
        adapter the proxy refers to, by that adapter's class.

        Raises
        ------
        TypeError
            If the collector is no longer TMHP's ``SolarThermalCollector``
            itself (:func:`check_solar_collector`), named as the adapter was
            built.
        ValueError
            For a value that is not a real number, a parameter of the former
            lumped model (:data:`COLLECTOR_REMOVED`) set on the collector, a
            loop flow that is not positive and finite, a pump power that is
            negative or not finite, a lossless collector
            (``a1_stc = a2_stc = 0``), an operating window with a non-finite or
            non-real hour, a setting of :data:`PREHEAT_UNUSED` changed from
            TMHP's default on a mains-preheat collector, or a
            value TMHP rejects (the message names it).
        TypeError
            For a weak proxy whose adapter cannot be established, also an
            expired one (:func:`_receiving_adapter`).
        RuntimeError
            While a model checks its configuration or runs in this thread,
            other than in that model's own check of this adapter or in the
            adapter's constructor (:func:`_refuse_during_model_work`).
        """
        model_check = _model_check_of(self)
        if model_check is not None:
            self._checked, self._given_start_time, self._placed = (
                copy.copy(model_check.checked),
                model_check.start_time,
                copy.copy(model_check.placed),
            )
            return
        adapter = _receiving_adapter(self)
        _refuse_during_model_work(adapter)
        collector = adapter.collector
        check_solar_collector(adapter._collector_name, collector)
        adapter._checked, adapter._given_start_time = _checked_collector(type(adapter), adapter.schedule, collector)

    @property
    def checked(self) -> Any:
        """The collector's copy with its numbers checked as Python floats (:meth:`check_ratings`)."""
        if self._checked is None:
            self.check_ratings()
        return self._checked

    def bind_clock(self, clock: SolarClock) -> None:
        """Place the checked collector (:meth:`check_ratings`) at ``clock``'s site and clock, for use outside a model.

        A model given this adapter does not call this method: it places its
        own checked copy at its own site and clock
        (:func:`_check_and_place_given_collector`).  Called on a weak proxy
        (also as ``SolarCollectorMainsPreheat.bind_clock(proxy, clock)``),
        it places the adapter the proxy refers to, by that adapter's class,
        as :meth:`check_ratings` checks it.

        Raises
        ------
        ValueError
            As :meth:`SolarClock.place`.
        TypeError
            For a weak proxy whose adapter cannot be established, also an
            expired one (:func:`_receiving_adapter`).
        RuntimeError
            While a model checks its configuration or runs in this thread
            (:func:`_refuse_during_model_work`).
        """
        adapter = _receiving_adapter(self)
        _refuse_during_model_work(adapter)
        adapter._placed = _placed_collector(type(adapter), clock, adapter.checked, adapter._given_start_time)

    @property
    def placed(self) -> Any:
        """The collector placed at the model's site and clock; a run reads it alone (hours and performance).

        Raises
        ------
        MissingSolarClockError
            If no site and clock were bound.
        """
        if self._placed is None:
            raise MissingSolarClockError(
                "the solar collector has no site and start_time: use it in a model given site= and start_time="
            )
        return self._placed

    def reset(self) -> None:
        """Start a run: the pump stopped, no storage-limit hold, no lock-out, no dropped beam logged."""
        self._controller = dict(STC_CONTROLLER_STATE0)
        self.beam_log.reset()

    def _windows(self) -> list[tuple[float, float]] | None:
        """The collector's operating hour windows, ``None`` when unrestricted (subclass hook).

        An empty list permits no hour at all: the collector never runs.
        """
        raise NotImplementedError

    def _window_open(self, ctx: StepContext) -> bool:
        """Whether the piece lies inside the collector's operating window (``[]`` never, ``None`` always)."""
        windows = self._windows()
        if windows is None:
            return True
        return bool(windows) and window_open(windows, ctx)

    def breakpoints(self, t0: float, t1: float) -> list[float]:
        """Instants in ``(t0, t1)`` [s] where the operating window opens or closes."""
        windows = self._windows()
        return window_breakpoints(windows, t0, t1) if windows else []

    def _plane(self, ctx: StepContext, dt: float) -> dict:
        """Irradiance on the collector plane over the piece's whole step (a dropped beam is logged once per step).

        The step's ``I_DN``/``I_dH`` are interval means, so TMHP's
        ``plane_irradiance`` averages the sun over the sunlit samples of the
        whole step and every piece of the step uses that value
        (:attr:`StepContext.solar_interval`): splitting a step does not
        change its solar input.
        """
        return self.beam_log.plane(self.placed, ctx.I_DN, ctx.I_dH, *ctx.solar_interval)

    def _stagnation_K(self, plane: dict, T0_K: float) -> float:
        """Idle (stagnation) absorber temperature [K], finite: what the controls read.

        With no absorbed irradiance the idle absorber is at the outdoor
        temperature ``T0`` (the loss law's only root); TMHP's
        ``stagnation_temperature_K`` evaluates 0/0 there when ``a1_stc = 0``,
        so the adapter answers it.  A lossless collector is rejected by
        :meth:`check_ratings`.

        Raises
        ------
        ValueError
            If TMHP returns a non-finite stagnation temperature.
        """
        placed = self.placed
        if not placed.absorbed_irradiance(plane) > 0.0:
            return float(T0_K)
        T_stag_K = finite_float(placed.stagnation_temperature_K(plane, T0_K))
        if T_stag_K is None:
            raise ValueError("collector stagnation temperature is not finite; check a1_stc and a2_stc")
        return T_stag_K

    def _freeze(self, T_stag_K: float, T_in_K: float | None = None) -> bool:
        """TMHP's drain-back freeze protection: idle collector below ``T_stc_freeze`` (or liquid below 0 °C)."""
        limit = self.placed.T_stc_freeze
        if limit is None:
            return False
        return bool(cu.K2C(T_stag_K) < limit or (T_in_K is not None and T_in_K < WATER_FREEZE_K))

    def _performance(self, ctx: StepContext, plane: dict, T_in_K: float, dV: float) -> dict:
        """Collector performance while the pump runs at ``dV``: the values the adapter reads, as floats.

        Only the keys of :data:`COLLECTOR_PERFORMANCE_KEYS` are read and
        checked; anything else the collector reports (metadata, unread
        terms) is left alone.

        Raises
        ------
        ValueError
            If a read value is missing or is not a finite real number
            (``collector performance Q_sol_stc is not finite``,
            ``collector performance lacks T_stc_K``).
        """
        # TMHP also reports a stagnation temperature the adapter does not read; with a1_stc = 0 and no
        # absorbed irradiance it evaluates 0/0 (see _stagnation_K).  Every value read is checked below.
        with np.errstate(invalid="ignore", divide="ignore"):
            perf: dict = self.placed.calc_performance(
                ctx.I_DN, ctx.I_dH, T_in_K, ctx.T0_K, dV_stc=dV, is_active=True, plane=plane
            )
        out = {}
        for key in COLLECTOR_PERFORMANCE_KEYS:
            if key not in perf:
                raise ValueError(f"collector performance lacks {key}")
            value = finite_float(perf[key])
            if value is None:
                raise ValueError(
                    f"collector performance {key} is not finite: {perf[key]!r} ({type(perf[key]).__name__})"
                )
            out[key] = value
        return out

    def _limit_shares(self, perf: dict, T_limit_K: float | None = None) -> tuple[float, float]:
        """``(storage-limit share, boiling share)``: the shares of the piece the two protections let it run.

        ``T_limit_K`` is the temperature the storage limit ``T_stc_tank_max``
        applies to (the tank in the loop, the post-pump outlet in the mains
        line); the boiling protection ``T_stc_boil`` applies to the post-pump
        outlet.  Both are TMHP's in-step ramps; the collector runs the smaller
        share, and a share below 1 is the protection stopping it within the piece.
        """
        placed = self.placed
        T_out_C = cu.K2C(perf["T_stc_pump_w_out_K"])
        T_store_C = T_out_C if T_limit_K is None else cu.K2C(T_limit_K)
        return _run_share(T_store_C, placed.T_stc_tank_max), _run_share(T_out_C, placed.T_stc_boil)

    def _limit_share(self, perf: dict, T_limit_K: float | None = None) -> float:
        """Share of the piece the collector runs before the storage limit or the boiling protection stops it."""
        return min(self._limit_shares(perf, T_limit_K))

    def _columns(
        self, ctx: StepContext, state: dict, duty: float, perf: dict | None, dV_op: float, T_in_K: float
    ) -> dict:
        """Piece-average result columns; an idle collector reports zero heat and flow."""
        cols = {
            "stc_active [-]": duty > 0,
            "stc_duty [-]": duty,
            "stc_freeze_protected [-]": bool(state.get("freeze", False)),
            "stc_limit_hold [-]": bool(state.get("limit_hold", False)),
            "stc_boil_protected [-]": bool(state.get("boiling", False)),
            "stc_stagnation_lockout [-]": bool(state.get("lockout", False)),
            "I_DN_stc [W/m2]": ctx.I_DN,
            "I_dH_stc [W/m2]": ctx.I_dH,
            "I_sol_stc [W/m2]": float(state["plane"]["total"]),
            "T_stc_stag [°C]": cu.K2C(float(state["T_stag_K"])),
        }
        if not duty > 0 or perf is None:
            cols.update(
                {
                    "stc_duty [-]": 0.0,
                    "Q_sol_stc [W]": 0.0,
                    "S_sol_stc [W/K]": 0.0,
                    "X_sol_stc [W]": 0.0,
                    "Q_stc_w_in [W]": 0.0,
                    "Q_stc_w_out [W]": 0.0,
                    "Q_stc_pump_w_out [W]": 0.0,
                    "Q_l_stc [W]": 0.0,
                    "dV_stc [m3/s]": 0.0,
                    "T_stc_w_in [°C]": math.nan,
                    "T_stc_w_out [°C]": math.nan,
                    "T_stc_pump_w_out [°C]": math.nan,
                    "T_stc [°C]": math.nan,
                    "E_stc_pump [W]": 0.0,
                }
            )
            return cols
        cols.update(
            {
                "Q_sol_stc [W]": duty * perf["Q_sol_stc"],
                "S_sol_stc [W/K]": duty * perf["S_sol_stc"],
                "X_sol_stc [W]": duty * perf["X_sol_stc"],
                "Q_stc_w_in [W]": duty * perf["Q_stc_w_in"],
                "Q_stc_w_out [W]": duty * perf["Q_stc_w_out"],
                "Q_stc_pump_w_out [W]": duty * perf["Q_stc_pump_w_out"],
                "Q_l_stc [W]": duty * perf["Q_l_stc"],
                "dV_stc [m3/s]": duty * dV_op,
                "T_stc_w_in [°C]": cu.K2C(T_in_K),
                "T_stc_w_out [°C]": cu.K2C(perf["T_stc_w_out_K"]),
                "T_stc_pump_w_out [°C]": cu.K2C(perf["T_stc_pump_w_out_K"]),
                "T_stc [°C]": cu.K2C(perf["T_stc_K"]),
                "E_stc_pump [W]": duty * self.placed.E_stc_pump,
            }
        )
        return cols

    def _exergy(self, df: pd.DataFrame, T0_K: pd.Series) -> dict:
        """Collector exergy columns from the reported (piece-average) collector states."""
        G = RHO_C_W * df["dV_stc [m3/s]"]
        E_pump = df["E_stc_pump [W]"]
        cols = {
            "X_stc_w_in [W]": flow_exergy(G, cu.C2K(df["T_stc_w_in [°C]"]), T0_K),
            "X_stc_w_out [W]": flow_exergy(G, cu.C2K(df["T_stc_w_out [°C]"]), T0_K),
            "X_stc_pump_w_out [W]": flow_exergy(G, cu.C2K(df["T_stc_pump_w_out [°C]"]), T0_K),
            "X_stc_pump [W]": E_pump,
            "X_l_stc [W]": heat_exergy(df["Q_l_stc [W]"], df["T_stc [°C]"], df["T0 [°C]"]).where(G > 0, 0.0),
        }
        cols["Xc_stc [W]"] = (
            df["X_sol_stc [W]"] + cols["X_stc_w_in [W]"] + E_pump - cols["X_stc_pump_w_out [W]"] - cols["X_l_stc [W]"]
        )
        return cols


class SolarCollectorTankLoop(_SolarCollectorAdapter):
    """Collector in a pumped loop on the tank (``stc_mode="tank_circuit"``).

    The pump draws tank water at the end-of-piece tank temperature at the
    loop flow and returns it after the collector and the pump: heat to the
    tank ``f [G (T_out − T_tank) + E_pump]`` with ``G = ρ c loop_flow``.

    The loop is governed by TMHP's collector-loop controller, decided at the
    start of every piece from the start-of-piece tank temperature and the
    controller state the previous piece left (a run starts with the pump
    stopped):

    * a stopped pump starts when the idle collector is at least
      ``dT_stc_on`` above the tank and the running outlet would be at least
      ``dT_stc_off`` above it; a running pump runs on while its outlet stays
      ``dT_stc_off`` above the tank;
    * the collected heat must exceed the pump power and the plane irradiance
      must be positive;
    * freeze protection: no flow while the idle collector is below
      ``T_stc_freeze`` (``stc_freeze_protected [-]``);
    * storage limit: no start while the tank is within 0.1 K of
      ``T_stc_tank_max``, and after it was reached not before the tank has
      cooled 2 K below it (``stc_limit_hold [-]``);
    * boiling protection: no start when the outlet would reach ``T_stc_boil``
      (``stc_boil_protected [-]``);
    * stagnation lock-out: a collector that a protection (storage limit,
      boiling, a closed ``schedule`` window) holds off while it idles at or
      above ``T_stc_lockout`` is locked out until it has cooled 10 K below
      it (``stc_stagnation_lockout [-]``).

    Within a running piece the duty follows TMHP's ``_tank_loop_heat`` at the
    end-of-piece tank temperature: 0 while the collector gain
    ``G (T_out − T_tank)`` is not positive, otherwise the smaller of the
    storage-limit and boiling shares, each falling from 1 to 0 over 0.05 K as
    the tank passes ``T_stc_tank_max`` or the outlet passes ``T_stc_boil``
    (TMHP's ramps; the boiling share applies to the post-pump outlet
    ``T_stc_pump_w_out = T_out + E_pump / G``, as in TMHP).  Both ramps
    are continuous; when the gain reaches zero the heat drops by
    ``f E_pump`` at once, because the pump's heat and electricity stop with
    the collector.  TMHP and enex both solve the backward-Euler tank balance
    with this heat evaluated at every trial end temperature; where the end
    temperature would fall on the drop the balance has no root, and TMHP's
    Brent solve accepts the switch temperature with the jump's residual
    left.  enex closes it instead (the one place it departs from TMHP):
    only when the refined bracket has closed to adjacent temperatures and
    the jump is the loop's own zero-gain stop (see :func:`_solve_sliding`),
    the piece runs the share ``d`` in (0, 1) of its running side that
    closes the balance, holding the tank at the switch point (the Filippov
    sliding solution).  Heat, pump electricity, duty and the flow, heat and
    exergy columns all take that share, and the next piece starts with the
    pump stopped.
    ``stc_limit_hold [-]`` /
    ``stc_boil_protected [-]`` are set in a piece whose storage-limit /
    boiling ramp stopped the loop within it, as well as in one the
    protection held off from its start.  The pump is running at the end
    of the piece when it ran the whole piece.  ``schedule`` (hour windows),
    when given, is an additional permission: outside it the loop is off
    (an empty list: the loop never runs).
    With ``None`` the loop runs whenever the controller lets it (the
    collector's ``preheat_start_hour``/``preheat_end_hour`` are not used).
    """

    mode = "tank_circuit"

    def _windows(self) -> list[tuple[float, float]] | None:
        """``schedule``, or ``None`` without one (unrestricted: the controller alone decides)."""
        return self.schedule

    def _decision(self, ctx: StepContext, plane: dict, enabled: bool) -> dict:
        """TMHP's controller decision at the start-of-piece tank temperature (``runs`` and the flags)."""
        placed = self.placed
        previous = self._controller
        T_in_K = ctx.T_tank_w_K
        probe = self._performance(ctx, plane, T_in_K, placed.loop_flow)
        gain = probe["Q_stc_w_out"] - probe["Q_stc_w_in"]
        T_stag_K = self._stagnation_K(plane, ctx.T0_K)
        rise = probe["T_stc_w_out_K"] - T_in_K
        freeze = self._freeze(T_stag_K, T_in_K)
        margin = TANK_LIMIT_RESTART_K if previous["limit_hold"] else SINK_LIMIT_TOL_K
        limit_hold = bool(cu.K2C(T_in_K) >= placed.T_stc_tank_max - margin)
        boiling = bool(probe["T_stc_pump_w_out_K"] >= cu.C2K(placed.T_stc_boil))
        lockout = False
        if placed.T_stc_lockout is not None:
            T_stag_C = cu.K2C(T_stag_K)
            lockout = bool(previous["lockout"] and T_stag_C >= placed.T_stc_lockout - STAGNATION_RELEASE_K)
            if (not enabled or limit_hold or boiling) and T_stag_C >= placed.T_stc_lockout:
                lockout = True
        if previous["pump_on"]:
            differential = rise >= placed.dT_stc_off
        else:
            differential = T_stag_K - T_in_K >= placed.dT_stc_on and rise >= placed.dT_stc_off
        runs = bool(
            enabled
            and plane["total"] > 0.0
            and differential
            and gain > max(0.0, placed.E_stc_pump)
            and not (freeze or limit_hold or boiling or lockout)
        )
        return {
            "runs": runs,
            "freeze": freeze,
            "limit_hold": limit_hold,
            "boiling": boiling,
            "lockout": lockout,
            "T_stag_K": T_stag_K,
        }

    def _loop(self, ctx: StepContext, plane: dict, T_tank_K: float) -> tuple[float, float, dict]:
        """``(heat into the tank [W], duty, running performance)`` with the tank at ``T_tank_K``.

        TMHP's ``_tank_loop_heat``: the loop stops (duty 0) when the
        collector gain ``Q_stc_w_out − Q_stc_w_in`` is not positive, and
        otherwise runs the smaller of the storage-limit and boiling shares
        (:meth:`_limit_share`); the tank gains ``duty (gain + E_stc_pump)``.
        """
        perf = self._performance(ctx, plane, T_tank_K, self.placed.loop_flow)
        gain = perf["Q_stc_w_out"] - perf["Q_stc_w_in"]
        if not gain > 0.0:
            return 0.0, 0.0, perf
        duty = self._limit_share(perf, T_tank_K)
        return duty * (gain + self.placed.E_stc_pump), duty, perf

    def _running(self, ctx: StepContext, plane: dict, T_tank_K: float) -> tuple[float, float, dict]:
        """:meth:`_loop` on its running side at ``T_tank_K``, without the stop at a gain that is not positive.

        Used at the zero-gain switch, where the gain is zero to the
        resolution of float64: the running loop delivers ``duty (gain +
        E_stc_pump)``, the same heat the result columns report as
        ``Q_stc_pump_w_out − Q_stc_w_in`` from this performance.
        """
        perf = self._performance(ctx, plane, T_tank_K, self.placed.loop_flow)
        gain = perf["Q_stc_w_out"] - perf["Q_stc_w_in"]
        duty = self._limit_share(perf, T_tank_K)
        return duty * (gain + self.placed.E_stc_pump), duty, perf

    def step(self, ctx: StepContext, ctrl: ControlState, dt: float, T_tank_w_in_K: float) -> dict:
        """Take the controller decision and return the coupling terms (see :class:`Subsystem`).

        The context's numbers are read as checked Python floats first
        (:func:`collector_context`); the makeup inlet ``T_tank_w_in_K`` and the
        control state are not used by the tank loop.

        The returned ``Q_contribution``, ``E_subsystem`` and ``slide`` read
        their tank temperature as a checked Python float
        (:func:`trial_tank_K`).

        Raises
        ------
        ValueError
            As :func:`collector_context`.
        """
        ctx = collector_context(ctx)
        plane = self._plane(ctx, dt)
        decision = self._decision(ctx, plane, self._window_open(ctx))
        state = {**decision, "plane": plane, "stc_active": decision["runs"], "T_tank_w_in_override_K": None}
        if not decision["runs"]:
            return {**state, "Q_contribution": 0.0, "E_subsystem": 0.0}

        def heat(T_tank_K: float, _dV_in: float) -> float:
            return self._loop(ctx, plane, trial_tank_K(T_tank_K))[0]

        def pump(T_tank_K: float, _dV_in: float) -> float:
            power: float = self._loop(ctx, plane, trial_tank_K(T_tank_K))[1] * self.placed.E_stc_pump
            return power

        def slide(T_tank_K: float, _dV_in: float) -> tuple[float, float]:
            Q_on, duty, _ = self._running(ctx, plane, trial_tank_K(T_tank_K))
            return Q_on, duty * self.placed.E_stc_pump

        return {**state, "Q_contribution": heat, "E_subsystem": pump, "slide": slide}

    def assemble_results(self, ctx: StepContext, ctrl: ControlState, step_state: dict, T_solved_K: float) -> dict:
        """Collector columns at the solved tank temperature; commits the controller state for the next piece.

        ``stc_limit_hold [-]`` / ``stc_boil_protected [-]`` report the storage
        limit / boiling protection acting in the piece: holding the loop off
        from its start, or stopping it within the piece (its share below 1).
        The controller state carried to the next piece keeps TMHP's
        start-of-piece hold (an in-step stop is caught by the next piece's
        decision).  The context is read as in :meth:`step`; ``T_solved_K`` and
        ``step_state["slide_share"]`` are read as checked Python floats.

        Raises
        ------
        ValueError
            As :func:`collector_context`, if ``T_solved_K`` is not a finite
            real number above 0 K, or if a ``slide_share`` that is not
            ``None`` is not a finite real number in [0, 1].
        """
        ctx = collector_context(ctx)
        T_solved_K = absolute_temperature("T_solved_K", T_solved_K)
        dV = self.placed.loop_flow
        duty, perf = 0.0, None
        state = step_state
        share = step_state.get("slide_share")
        if share is not None:
            share = finite_number("step_state['slide_share']", share)
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"step_state['slide_share'] must be within [0, 1], got {share}")
        if step_state.get("stc_active", False) and share is not None:
            _, running, perf = self._running(ctx, step_state["plane"], T_solved_K)
            duty = share * running
        elif step_state.get("stc_active", False):
            _, duty, perf = self._loop(ctx, step_state["plane"], T_solved_K)
        if perf is not None:
            limit, boil = self._limit_shares(perf, T_solved_K)
            state = {
                **step_state,
                "limit_hold": bool(step_state.get("limit_hold", False) or limit < 1.0),
                "boiling": bool(step_state.get("boiling", False) or boil < 1.0),
            }
        self._controller = {
            "pump_on": bool(duty >= 1.0),
            "limit_hold": bool(step_state.get("limit_hold", False)),
            "lockout": bool(step_state.get("lockout", False)),
        }
        return self._columns(ctx, state, duty, perf if duty > 0 else None, dV, T_solved_K)

    def calc_exergy(self, df: pd.DataFrame, T0_K: pd.Series) -> SubsystemExergy:
        """Collector destruction; the loop flows cross the tank boundary."""
        cols = self._exergy(df, T0_K)
        return SubsystemExergy(
            columns=cols,
            Xc=cols["Xc_stc [W]"],
            X_tot_add=df["E_stc_pump [W]"],
            X_in_tank_add=cols["X_stc_pump_w_out [W]"],
            X_out_tank_add=cols["X_stc_w_in [W]"],
        )


class SolarCollectorMainsPreheat(_SolarCollectorAdapter):
    """Collector in the mains makeup line (``stc_mode="mains_preheat"``), as TMHP's ``STCPreheat``.

    Circuit: mains → collector → tank makeup inlet; the mixing valve's cold
    side takes mains water directly.  The collector carries the tank makeup:
    its flow is the makeup flow ``dV_in`` of every candidate end temperature
    of the implicit tank solve, so it is solved inside the tank balance and
    the makeup inlet ``T_tank_w_in`` is the preheated water.  The mains
    pressure drives it: no pump power and no pump heat (the collector is
    evaluated as a copy with ``E_stc_pump = 0``; ``E_stc_pump [W]`` is 0 and
    nothing enters ``E_tot``/``X_tot`` from the collector).

    The collector is in line in a piece when, at the start of the piece,

    * its operating window is open and the plane irradiance is positive:
      ``schedule`` (daily windows, ``start > end`` runs over midnight), else
      TMHP's ``is_preheat_on`` predicate on the collector's
      ``preheat_start_hour``/``preheat_end_hour`` (``start <= hour < end``,
      never open when ``start >= end``; at the resolution of every window:
      each edge rounded to the nearest microsecond
      (:func:`hour_window_schedule`), the step split by the float
      comparisons of :data:`BREAKPOINT_TOL_S`, each piece's midpoint
      compared in seconds with the Python-float hours of the placement
      (:attr:`placed`, which a run reads alone; a later
      :meth:`check_ratings` changes the checked copy, not these hours, until
      the adapter is placed again; before any placement, those of the
      checked copy); ``is_preheat_on`` compares the midpoint hour with the
      hours stored on the device, so the two can differ near an edge or
      with NumPy hours of lower precision);
    * the idle collector is not below ``T_stc_freeze`` (drain-back freeze
      protection, ``stc_freeze_protected [-]``);
    * the makeup flow the start-of-piece tank temperature implies
      (:attr:`ControlState.dV_tank_w_in_start`, TMHP's ``_feed_flow``
      probe) is positive, and at that flow the collector returns the mains
      warmer and below ``T_stc_tank_max`` (``stc_limit_hold [-]``
      otherwise) and below ``T_stc_boil`` (``stc_boil_protected [-]``
      otherwise).

    Otherwise it is bypassed and the tank inlet is the mains.  Within the
    piece the outlet rises as the makeup falls, so the limits are applied
    again at the solved flow (TMHP's ``_preheat``): the collector is in line
    for the share ``s = min(ramp(T_out, T_stc_tank_max), ramp(T_out,
    T_stc_boil))`` of the piece, each ramp falling from 1 to 0 over 0.05 K
    above its limit, and bypassed for the rest, so the tank inlet is
    ``T_mains + s·max(0, T_out − T_mains)``.  ``stc_duty [-]`` reports this
    in-line share ``s`` (the collector columns are its averages over the
    piece: average flow ``s·dV_in``), and ``stc_limit_hold [-]`` /
    ``stc_boil_protected [-]`` are set when the storage limit / boiling
    protection bypassed the collector for part or all of the piece.  The
    mixing of the bypassed mains with the collector outlet is part of
    ``Xc_stc``.

    There is no pump and no collector-loop controller in this placement, so
    the settings of :data:`PREHEAT_UNUSED` have no effect and are rejected
    when changed; the stagnation lock-out does not apply
    (``stc_stagnation_lockout [-]`` stays false), and between draws the
    collector idles at ``T_stc_stag``.
    """

    mode = "mains_preheat"

    def _windows(self) -> list[tuple[float, float]] | None:
        """``schedule`` (an empty list: never in line), else the collector's preheat window as TMHP reads it.

        An explicit ``schedule`` keeps the daily windows of every enex
        schedule (``start > end`` runs over midnight).  Without one the
        window follows TMHP's ``SolarThermalCollector.is_preheat_on``: the ordered
        half-open interval ``start <= hour < end``, so a pair with
        ``start >= end`` (18–06 h) is never open, and its breakpoints are
        those of ``(start, end)`` only when ``start < end``.  Like every
        window each edge is rounded to the nearest microsecond
        (:func:`hour_window_schedule`), a step is split only by the float
        comparisons of :data:`BREAKPOINT_TOL_S`, and each piece is read at its
        midpoint, compared in seconds with the rounded edges of these
        Python-float hours of the placed copy (:attr:`placed`, which a run
        reads alone; before any placement, of the checked copy, whose hours
        the placement copies).  TMHP's ``is_preheat_on``
        compares the midpoint in hours with the hours as stored on the device:
        the two can differ, in either direction, for a midpoint at an edge or
        within its rounding, and more widely when the device's hours are NumPy
        scalars of lower precision.
        """
        if self.schedule is not None:
            return self.schedule
        device = self.checked if self._placed is None else self._placed
        start, end = device.preheat_start_hour, device.preheat_end_hour
        return [(start, end)] if start < end else []

    def _in_line(self, ctx: StepContext, plane: dict, T_mains_K: float, dV_in: float) -> tuple[float, float, dict]:
        """``(storage-limit share, boiling share, performance)`` at the makeup flow ``dV_in`` > 0.

        The in-line share of the piece is the smaller of the two shares
        (TMHP's ``_preheat``).
        """
        perf = self._performance(ctx, plane, T_mains_K, dV_in)
        placed = self.placed
        T_out_C = cu.K2C(perf["T_stc_w_out_K"])
        return _run_share(T_out_C, placed.T_stc_tank_max), _run_share(T_out_C, placed.T_stc_boil), perf

    def step(self, ctx: StepContext, ctrl: ControlState, dt: float, T_tank_w_in_K: float) -> dict:
        """Decide whether the collector is in line and return the flow-dependent makeup inlet (see :class:`Subsystem`).

        The context's numbers, the mains temperature ``T_tank_w_in_K`` and
        :attr:`ControlState.dV_tank_w_in_start` are read as checked Python
        floats first (:func:`collector_context`), and the returned
        ``T_tank_w_in_override_K`` reads its makeup flow ``dV_in`` the same
        way (:func:`makeup_flow`).

        Raises
        ------
        ValueError
            If the host did not set :attr:`ControlState.dV_tank_w_in_start`,
            as :func:`collector_context`, if ``T_tank_w_in_K`` is not a finite
            real number above 0 K, or if ``dV_tank_w_in_start`` is not a
            finite non-negative real number (each message names the value).
        """
        ctx = collector_context(ctx)
        T_mains = absolute_temperature("T_tank_w_in_K", T_tank_w_in_K)
        placed = self.placed
        plane = self._plane(ctx, dt)
        T_stag_K = self._stagnation_K(plane, ctx.T0_K)
        freeze = self._freeze(T_stag_K)
        limit_hold = boiling = False
        in_line = self._window_open(ctx) and plane["total"] > 0.0 and not freeze
        if in_line:
            if ctrl.dV_tank_w_in_start is None:
                raise ValueError(
                    "the mains-preheat collector needs ControlState.dV_tank_w_in_start, the makeup flow at the "
                    "start-of-step tank temperature; the host model sets it in every piece"
                )
            flow = makeup_flow("ControlState.dV_tank_w_in_start", ctrl.dV_tank_w_in_start)
            in_line = flow > 0.0
            if in_line:
                probe = self._performance(ctx, plane, T_mains, flow)
                T_out_C = cu.K2C(probe["T_stc_w_out_K"])
                limit_hold = bool(T_out_C >= placed.T_stc_tank_max)
                boiling = bool(T_out_C >= placed.T_stc_boil)
                in_line = probe["T_stc_w_out_K"] > T_mains and not (limit_hold or boiling)
        state = {
            "plane": plane,
            "T_stag_K": T_stag_K,
            "freeze": freeze,
            "limit_hold": limit_hold,
            "boiling": boiling,
            "lockout": False,
            "T_mains_K": T_mains,
            "stc_active": bool(in_line),
            "Q_contribution": 0.0,
            "E_subsystem": 0.0,
        }
        if not in_line:
            return {**state, "T_tank_w_in_override_K": None}

        def inlet(_T_tank_K: float, dV_in: float) -> float:
            flow = makeup_flow("dV_in", dV_in)
            if not flow > 0:
                return T_mains
            limit, boil, perf = self._in_line(ctx, plane, T_mains, flow)
            return float(T_mains + min(limit, boil) * max(0.0, perf["T_stc_w_out_K"] - T_mains))

        return {**state, "T_tank_w_in_override_K": inlet}

    def assemble_results(self, ctx: StepContext, ctrl: ControlState, step_state: dict, T_solved_K: float) -> dict:
        """Collector columns at the solved makeup flow (``stc_duty [-]`` is the in-line share).

        ``stc_limit_hold [-]`` / ``stc_boil_protected [-]`` are also set when
        the storage limit / boiling protection bypassed the collector for part
        or all of an in-line piece.  The context is read as in :meth:`step`;
        the solved makeup flow and ``step_state["T_mains_K"]`` are read as
        checked Python floats.

        Raises
        ------
        ValueError
            As :func:`collector_context`, if the solved flow is not a finite
            non-negative real number, or if the mains temperature of an
            in-line piece is not a finite real number above 0 K.
        """
        ctx = collector_context(ctx)
        dV_in = makeup_flow("step_state['solved']['dV_tank_w_in']", step_state["solved"]["dV_tank_w_in"])
        if not (step_state.get("stc_active", False) and dV_in > 0):
            return self._columns(ctx, step_state, 0.0, None, 0.0, math.nan)
        T_mains = absolute_temperature("step_state['T_mains_K']", step_state["T_mains_K"])
        limit, boil, perf = self._in_line(ctx, step_state["plane"], T_mains, dV_in)
        share = min(limit, boil)
        state = {**step_state, "limit_hold": limit < 1.0, "boiling": boil < 1.0}
        return self._columns(ctx, state, share, perf if share > 0 else None, dV_in, T_mains)

    def calc_exergy(self, df: pd.DataFrame, T0_K: pd.Series) -> SubsystemExergy:
        """Collector destruction, with the mixing of the bypassed mains; the tank sees the mixed makeup as its inlet.

        No electricity crosses the boundary: the mains pressure drives the collector.
        """
        cols = self._exergy(df, T0_K)
        G_stc = RHO_C_W * df["dV_stc [m3/s]"]
        G_in = RHO_C_W * df["dV_tank_w_in [m3/s]"]
        active = G_stc > 0
        mixing = (
            cols["X_stc_pump_w_out [W]"]
            + flow_exergy((G_in - G_stc).clip(lower=0.0), cu.C2K(df["T_stc_w_in [°C]"]), T0_K)
            - flow_exergy(G_in, cu.C2K(df["T_tank_w_in [°C]"]), T0_K)
        )
        cols["Xc_stc [W]"] = cols["Xc_stc [W]"] + mixing.where(active, 0.0)
        return SubsystemExergy(columns=cols, Xc=cols["Xc_stc [W]"])


def make_solar_subsystem(
    collector: Any, mode: str, schedule: Sequence[tuple[float, float]] | None = None, *, name: str = "stc"
) -> SolarCollectorTankLoop | SolarCollectorMainsPreheat:
    """Wrap a TMHP collector for the given placement; ``name`` (keyword only) is what its type check calls it.

    Raises
    ------
    ValueError
        If ``mode`` is not one of :data:`STC_MODES` or the collector values
        are invalid.
    TypeError
        If ``collector`` is not TMHP's ``SolarThermalCollector`` itself (a
        subclass is rejected too, :func:`check_solar_collector`).
    """
    if mode == "tank_circuit":
        return SolarCollectorTankLoop(collector, schedule, name=name)
    if mode == "mains_preheat":
        return SolarCollectorMainsPreheat(collector, schedule, name=name)
    raise ValueError(f"stc_mode must be one of {STC_MODES}, got {mode!r}")


# ------------------------------------------------------------------
# UV lamp adapter (TMHP UVLamp)
# ------------------------------------------------------------------


class UVLampAdapter:
    """TMHP ``UVLamp`` with its switching evaluated as a step average.

    The lamp is on ``num_switching`` times per ``period_sec`` for
    ``exposure_sec`` each, at the instants of
    :func:`tmhp.uv_treatment.calc_uv_lamp_power`.  TMHP's ``UVLamp.step``
    integrates the lamp's on-time over the step and reports the step-average
    power (a 100 W lamp on for 60 s per hour gives 1.666667 W over that
    hour), so the lamp energy does not depend on the step width.  This
    adapter gives the same energy but reports the switching instants
    through :meth:`breakpoints`: the host splits a step there, so each
    piece couples a constant lamp load (on or off) to the tank balance
    instead of spreading it over the step.  As in TMHP, the lamp's electricity ``E_uv`` enters
    ``E_tot``/``X_tot``, the share ``heat_to_water_fraction`` (TMHP default
    0.9: the ballast sits outside the tank) heats the tank water
    (``Q_uv_tank``), and the rest leaves the tank boundary; its exergy is
    destroyed and counted in the lamp's destruction ``Xc_uv``
    (:meth:`calc_exergy`).  The switching schedule and the fraction are
    read from the lamp's current ratings at the start of every run
    (:meth:`check_ratings`), so a lamp changed after construction is used
    as it is.
    """

    RESULT_COLUMNS: tuple[str, ...] = ("E_uv [W]", "Q_uv_tank [W]")
    """Result columns the lamp owns (declared at run start, see :func:`_declared_columns`)."""

    _fraction: float
    """``heat_to_water_fraction`` checked by the last :meth:`check_ratings`."""

    _schedule: PeriodicSchedule
    """Switching schedule built by the last :meth:`check_ratings` from the lamp's values then."""

    def __init__(self, lamp: Any) -> None:
        """Wrap ``lamp`` and build its switching schedule (see :meth:`check_ratings`)."""
        self.lamp = lamp
        self.check_ratings()

    def check_ratings(self) -> None:
        """Validate the lamp's current ratings and rebuild its switching schedule.

        The schedule is rebuilt from the lamp's current values on every
        validation and is not put back when a later check of the same
        configuration fails: it then reflects the lamp's current values,
        which is harmless because every run validates again before it reads
        the schedule.

        Raises
        ------
        ValueError
            For ratings that are not real numbers (checked as given, then
            stored back on the lamp as Python floats), non-finite or negative
            ratings, a switching count ``num_switching`` that is not an
            integer of at least 1 (checked before it is converted; TMHP's
            own contract: a lamp is disabled by not attaching it), a
            non-positive period, more on-time per period than the period
            holds, or a ``heat_to_water_fraction`` outside ``[0, 1]``.
        """
        lamp = self.lamp
        n_raw = lamp.num_switching
        if not (is_real_number(n_raw) and math.isfinite(n_raw) and n_raw >= 1 and n_raw == int(n_raw)):
            raise ValueError(
                f"UV lamp num_switching must be an integer >= 1, got {n_raw!r} (to disable a lamp, do not attach it)"
            )
        n = int(n_raw)

        def check(values: dict[str, float]) -> None:
            P, watts, exposure = values["period_sec"], values["lamp_watts"], values["exposure_sec"]
            if not (math.isfinite(P) and P > 0):
                raise ValueError(f"UV lamp period_sec must be positive and finite, got {P}")
            if not (math.isfinite(watts) and watts >= 0 and math.isfinite(exposure) and exposure >= 0):
                raise ValueError("UV lamp lamp_watts and exposure_sec must be finite and >= 0")
            if n * exposure > P:
                raise ValueError(f"UV lamp on-time {n} x {exposure} s exceeds its period {P} s")
            fraction = values["heat_to_water_fraction"]
            if not 0.0 <= fraction <= 1.0:
                raise ValueError(f"UV lamp heat_to_water_fraction must lie in [0, 1], got {fraction}")

        names = ("period_sec", "lamp_watts", "exposure_sec", "heat_to_water_fraction")
        fields = {name: f"UV lamp {name}" for name in names}
        values = store_real_numbers(lamp, fields, check=check, device=True)
        P, watts, exposure = values["period_sec"], values["lamp_watts"], values["exposure_sec"]
        self._fraction = values["heat_to_water_fraction"]
        windows: list[tuple[float, float, float]] = []
        if watts > 0:
            interval = (P - n * exposure) / (n + 1)
            for i in range(n):
                start = interval * (i + 1) + i * exposure
                windows.append((start, min(P, start + exposure), watts))
        self._schedule = PeriodicSchedule.from_windows(windows, P)

    def breakpoints(self, t0: float, t1: float) -> list[float]:
        """Instants in ``(t0, t1)`` [s] where the lamp switches."""
        return self._schedule.breakpoints(t0, t1)

    def step(self, ctx: StepContext, ctrl: ControlState, dt: float, T_tank_w_in_K: float) -> dict:
        """Lamp power over the piece (constant between switching instants); its in-tank share heats the water."""
        E_uv = float(self._schedule.instant(ctx.mid_time_s))
        Q_uv = self._fraction * E_uv
        return {"Q_contribution": Q_uv, "E_subsystem": E_uv, "T_tank_w_in_override_K": None, "E_uv": E_uv}

    def assemble_results(self, ctx: StepContext, ctrl: ControlState, step_state: dict, T_solved_K: float) -> dict:
        """UV power and its heat to the tank water, in every piece: zero while the lamp is off or has no power.

        The lamp's columns are declared at run start (:func:`_declared_columns`),
        so a configured lamp reports them even at zero watts (TMHP's own lamp
        omits them then).
        """
        E_uv = float(step_state.get("E_uv", 0.0))
        return {"E_uv [W]": E_uv, "Q_uv_tank [W]": self._fraction * E_uv}

    def calc_exergy(self, df: pd.DataFrame, T0_K: pd.Series) -> SubsystemExergy:
        """The lamp's electricity is purchased exergy; its in-tank share enters the tank, the rest is destroyed.

        ``X_tot`` gains ``E_uv``; the tank boundary receives the in-tank
        share ``Q_uv_tank`` as an electrical load dissipated inside the tank
        (its conversion to heat is part of ``Xc_tank``, as for the heater);
        the share that leaves the boundary, ``E_uv − Q_uv_tank``, is the
        lamp's own destruction ``Xc_uv``.
        """
        E_uv, Q_uv = df["E_uv [W]"], df["Q_uv_tank [W]"]
        Xc = E_uv - Q_uv
        return SubsystemExergy(columns={"Xc_uv [W]": Xc}, Xc=Xc, X_tot_add=E_uv, X_in_tank_add=Q_uv)


# ------------------------------------------------------------------
# Subsystem registration
# ------------------------------------------------------------------


_ADAPTERS: tuple[type, ...] = (_SolarCollectorAdapter, UVLampAdapter)
"""This module's device adapters: a model checks, places and resets them itself."""


def _is_weak_proxy(own: type) -> bool:
    """Whether ``own`` is a weak proxy type (compared by identity, so no metaclass ``__eq__`` runs)."""
    return own is weakref.ProxyType or own is weakref.CallableProxyType


_IDENTIFYING_METHODS = ("__sizeof__", "__reduce_ex__", "step", "check_ratings", "mro")
"""Methods whose ``__self__`` :func:`_own_object` tries, in order, as a weak proxy's referent."""
_MODEL_METHODS = ("__sizeof__", "__reduce_ex__", "analyze_steady", "analyze_dynamic", "_run_dynamic")
"""The methods :func:`_own_object` tries for a model given as ``self`` behind a weak proxy: the two every object
inherits, as for a device, then the model's work methods, which a model that disables pickling and size reporting
still hands back, last the private run both works' classes share, which no instance attribute of a public name hides.
Its check, ``validate_configuration``, is not among them: it is looked up only within the claim, so an error its
lookup raises is the check's error."""


def _own_object(sub: Any, methods: tuple[str, ...] = _IDENTIFYING_METHODS) -> Any:
    """``sub`` itself, or for a live weak proxy the object it refers to, as far as that can be established.

    A weak proxy hides its referent, and the ``__class__`` it reports is
    whatever the referent claims.  The referent is taken as the ``__self__``
    of a method the proxy hands back bound to it, tried in the order of
    ``methods``: for a device (:data:`_IDENTIFYING_METHODS`) first
    ``__sizeof__`` and ``__reduce_ex__``, which every object inherits and
    whose lookup runs no code of an ordinary object, then ``step`` and
    ``check_ratings``, and last ``mro``, which a class object hands back
    bound to itself (its inherited methods and a static ``step`` come back
    unbound); for a model (:data:`_MODEL_METHODS`) the same first two, then
    its ``analyze_steady``, ``analyze_dynamic`` and private ``_run_dynamic``
    (never its check).
    A candidate is accepted only if the proxy is one of its weak references
    (:func:`weakref.getweakrefs`, compared by identity), so neither a
    claimed class nor a method bound to another object decides.  A proxy
    whose referent cannot be established that way (an expired proxy, or a
    referent that hides itself from all of them) gives the proxy itself.
    """
    if not _is_weak_proxy(type(sub)):
        return sub
    for method in methods:
        try:
            referent = getattr(sub, method).__self__
        except Exception:  # an expired proxy, no such bound method, or a lookup that raises
            continue
        if any(ref is sub for ref in weakref.getweakrefs(referent)):
            return referent
    return sub


def _own_type(sub: Any) -> type:
    """The class of ``sub`` itself, also behind a live weak proxy (the class of :func:`_own_object`)."""
    return type(_own_object(sub))


def _identified_object(sub: Any, name: str) -> Any:
    """Subsystem ``sub`` itself (:func:`_own_object`), looked up once for a model's build and run.

    A model looks this object, and so its own class, up once per
    :meth:`StorageTankModel.validate_configuration` and uses it for every
    later decision of that build and of the run (checks, placement,
    registration, declared columns, reset), so an object that answers the
    lookups of a proxy differently each time cannot be an adapter for one
    decision and a custom device for another.

    Raises
    ------
    TypeError
        Naming ``name``, if ``sub`` is a live weak proxy whose referent's
        own class cannot be established: whatever class it reports, it
        could be an adapter the model would neither check, place nor reset,
        so it is not stepped.
    """
    own = _own_object(sub)
    if _is_weak_proxy(type(own)):
        raise TypeError(
            f"{name} is a weak proxy whose object hands back none of __sizeof__, __reduce_ex__, step, "
            "check_ratings or mro bound to itself, so its own class cannot be established: pass the device itself"
        )
    return own


def _identified_type(sub: Any, name: str) -> type:
    """The own class of subsystem ``sub``, looked up once (the class of :func:`_identified_object`).

    Raises
    ------
    TypeError
        As :func:`_identified_object`.
    """
    return type(_identified_object(sub, name))


def _receiving_adapter(receiver: Any) -> Any:
    """The collector adapter that the base ``check_ratings`` or ``bind_clock`` was called on.

    ``receiver`` is the adapter itself or a weak proxy to it
    (:func:`_identified_object`, named as the adapter was built).  An
    expired proxy hands back nothing, also not that name, so it is named
    "the collector adapter".

    Raises
    ------
    TypeError
        For a weak proxy whose adapter cannot be established, also an
        expired one (:func:`_identified_object`).
    """
    try:
        name = receiver._collector_name
    except ReferenceError:  # an expired weak proxy: its adapter no longer exists
        name = "the collector adapter"
    return _identified_object(receiver, name)


def _subsystem_kind(own: type) -> str | None:
    """Kind of a subsystem of own class ``own`` whose result columns have fixed names, else ``None``."""
    if issubclass(own, _SolarCollectorAdapter):
        return "solar collector"
    if issubclass(own, UVLampAdapter):
        return "UV lamp"
    return None


def _declared_columns(sub: Any, own: type) -> tuple[str, ...]:
    """Result columns a built-in device ``sub`` of own class ``own`` owns (empty for a custom device)."""
    if issubclass(own, _ADAPTERS):
        return sub.RESULT_COLUMNS
    return ()


def subsystem_label(key: object) -> str:
    """``subsystem 'key'``, the name errors give an entry of a subsystem mapping.

    A string key is shown by ``str``'s own repr and any other key by its
    type's name, so neither runs the key's code (a ``__repr__`` of a ``str``
    subclass).
    """
    if issubclass(type(key), str):
        return f"subsystem {str.__repr__(key)}"  # type: ignore[arg-type]
    return f"subsystem key of type {tdma._type_name(type(key))}"


def adapt_subsystem(sub: Any, stc_mode: str = "tank_circuit", name: str = "subsystem") -> Any:
    """Return ``sub`` ready for the coupling contract.

    A TMHP ``UVLamp`` is wrapped in :class:`UVLampAdapter` (step-average
    power); an object with a callable ``step`` is used as it is (a custom
    subsystem); a raw collector is wrapped for ``stc_mode``
    (:func:`make_solar_subsystem`, which accepts TMHP's
    ``SolarThermalCollector`` itself only).  An object whose own type derives
    from ``SolarThermalCollector`` is never taken for a lamp, whatever its
    ``__class__`` claims, so a collector subclass without a callable ``step``
    reaches the placement and is rejected there by name.

    Raises
    ------
    TypeError
        If ``sub`` implements neither interface, is a raw collector that is
        not TMHP's class itself, or cannot be identified because looking up
        its class or ``step`` fails (an expired weak proxy, a ``__class__``
        that raises); the message names ``name`` and the type of ``sub``
        by its class's own name, running none of the object's code (its
        ``__repr__``).
    ValueError
        For an unsupported ``stc_mode`` of a raw collector or invalid ratings.
    """
    own = type(sub)
    try:
        lamp = not issubclass(own, SolarThermalCollector) and isinstance(sub, UVLamp)
        step = None if lamp else getattr(sub, "step", None)
        collector = not lamp and not callable(step) and isinstance(sub, SolarThermalCollector)
    except Exception as err:  # an expired weak proxy, or a __class__ or step that raises
        raise TypeError(
            f"{name} cannot be identified as a device: looking up the class or step() of its "
            f"{tdma._type_name(own)} raised {tdma._type_name(type(err))}"
        ) from err
    if lamp:
        return UVLampAdapter(sub)
    if callable(step):
        return sub
    if collector:
        return make_solar_subsystem(sub, stc_mode, name=name)
    raise TypeError(f"{name} of type {tdma._type_name(own)} does not implement step()")


def _checked_collector(adapter_type: type, schedule: Any, collector: Any) -> tuple[Any, Any]:
    """``(checked copy, given start_time)`` of ``collector`` for an adapter of class ``adapter_type``.

    ``collector`` is already known to be TMHP's class.  The checks are
    those of :func:`check_live_collector` and of the adapter's built-in
    placement, chosen by its class: an explicit ``schedule`` is checked as
    hour windows; without one a mains-preheat collector's
    ``preheat_start_hour``/``preheat_end_hour`` are, and its settings of
    :data:`PREHEAT_UNUSED` must be TMHP's defaults
    (:func:`_check_preheat_settings`).  No method of the adapter runs here,
    so no code of the adapter is handed the checked copy.

    Raises
    ------
    ValueError
        As :meth:`_SolarCollectorAdapter.check_ratings`.
    """
    preheat = issubclass(adapter_type, SolarCollectorMainsPreheat)

    def check(values: dict[str, float]) -> None:
        if schedule is not None:
            check_hour_windows("stc_schedule", schedule)
        elif preheat:
            check_hour_windows(
                "collector preheat_start_hour/preheat_end_hour",
                [(values["preheat_start_hour"], values["preheat_end_hour"])],
            )

    checked = check_live_collector(collector, check=check, placement=_check_preheat_settings if preheat else None)
    return checked, getattr(collector, "start_time", None)


def _check_preheat_settings(collector: Any) -> None:
    """Reject collector settings that have no effect in the mains-preheat placement (:data:`PREHEAT_UNUSED`).

    Raises
    ------
    ValueError
        If one differs from TMHP's default (the message names it).
    """
    defaults = {f.name: f.default for f in dataclasses.fields(collector)}
    for name in PREHEAT_UNUSED:
        value = getattr(collector, name)
        if value != defaults[name]:
            raise ValueError(
                f"collector {name} = {value!r} has no effect in the mains-preheat placement: the collector "
                "carries the tank makeup flow, driven by the mains pressure, with no pump and no "
                f"collector-loop controller; leave it at TMHP's default {defaults[name]!r} or place the "
                "collector in the tank circuit"
            )


def _placed_collector(adapter_type: type, clock: SolarClock, checked: Any, start_time: Any) -> Any:
    """The checked collector ``checked`` placed at ``clock`` for an adapter of class ``adapter_type``.

    :meth:`SolarClock.place` makes the copy; in the mains-preheat placement
    it has no pump (``E_stc_pump = 0``): the mains pressure drives it
    (TMHP's ``STCPreheat``).  No method of the adapter runs here.

    Raises
    ------
    ValueError
        As :meth:`SolarClock.place`.
    """
    placed = clock.place(checked, "collector", start_time)
    if issubclass(adapter_type, SolarCollectorMainsPreheat):
        placed.E_stc_pump = 0.0
    return placed


def _check_and_place_given_collector(adapter: Any, label: str, clock: Callable[[], SolarClock]) -> tuple[Any, Any, Any]:
    """Check and place collector adapter ``adapter``, given to a model as entry ``label``, on one read of its collector.

    ``adapter`` is the adapter itself (:func:`_identified_object`, also
    when the model was given a weak proxy to it).  The model reads its
    ``collector`` once, checks that this object is TMHP's class itself
    under ``label``, checks its numbers into a checked copy
    (:func:`_checked_collector`) and places that copy at ``clock()``
    (:func:`_placed_collector`), with the checks and placement of the
    adapter's built-in class: no method of the adapter runs between its
    read and the moment the model sets its result, so no code of the
    adapter holds the objects it keeps or its clock.  Only then does it call
    the adapter's ``check_ratings``, with this result in progress for the
    adapter in this thread (:data:`_MODEL_WORK`), so the base method
    reads nothing and takes further copies of the result.

    Result: the model's own three (checked copy, given start time,
    placement).  The model's build takes the adapter's three from before
    this call first, sets the result on the adapter once every device of
    the build has passed, whatever the call did, and sets the three from
    before back if this check, a later device or the registration fails
    (``_build_subsystems``), so a rejected check leaves no check or
    placement behind (an adapter never placed stays unplaced); both with
    :func:`_set_collector_states`, which lets go of the adapter's current
    three first, so code that this runs (a finalizer) comes before the
    state the model sets.  A run reads the placement alone, so it uses the
    ratings and the clock of this build only, from one validated copy.  The record is kept only while the call
    runs, in this thread, and is found only by this adapter
    (:func:`_model_check_of`), so a copy made meanwhile, another thread, or
    a callback queued meanwhile and run later checks its current collector
    under its own name.

    Raises
    ------
    TypeError
        If the collector read is not TMHP's ``SolarThermalCollector``
        itself, named by ``label``; it is checked before the adapter's
        ``schedule`` is read.
    ValueError
        As :meth:`_SolarCollectorAdapter.check_ratings` and
        :meth:`SolarClock.place`.
    """
    collector = adapter.collector
    check_solar_collector(label, collector)
    schedule = adapter.schedule
    checked, start_time = _checked_collector(type(adapter), schedule, collector)
    site_clock = clock()  # held until the model has set its result (letting go of an object may run code)
    placed = _placed_collector(type(adapter), site_clock, checked, start_time)
    model_check = _ModelCheck(adapter, checked, start_time, placed)
    try:
        _MODEL_WORK.adapter = model_check
        adapter.check_ratings()
    finally:
        _MODEL_WORK.adapter = None
    return checked, start_time, placed


def _set_collector_states(states: Sequence[tuple[Any, tuple[Any, Any, Any]]]) -> None:
    """Set each collector adapter's checked copy, given start time and placement to its state.

    ``states`` holds ``(adapter, (checked, given start time, placed))``,
    each adapter once.  Every adapter's earlier three are let go of first,
    and the states are set after: letting go of an object may run code (a
    finalizer), and the states set here come after it.  The caller lets go
    of any other object of the adapters it holds before calling.  This runs
    only in a model's configuration check, where code that checks or places
    another collector adapter is refused (:func:`_refuse_during_model_work`), so
    such code cannot replace the states, also when the objects it would
    create are let go of in turn.
    """
    for adapter, _ in states:
        adapter._checked = adapter._given_start_time = adapter._placed = None
    for adapter, (checked, start_time, placed) in states:
        adapter._checked, adapter._given_start_time, adapter._placed = checked, start_time, placed


def _refuse_during_model_work(adapter: Any) -> None:
    """Refuse to check or place collector adapter ``adapter`` (itself) while a model in this thread checks or runs.

    Code that a model's check or run calls (a number's conversion, a
    device's method, ``step`` or property, a warning filter, a finalizer)
    could otherwise check or place an adapter of that check before the
    model takes its state or after it has set its result, or replace the
    placement a run reads at every step.  The model's own check of the
    adapter (the record path of :meth:`_SolarCollectorAdapter.check_ratings`)
    and the adapter's constructor checking the new adapter are not refused.
    The code can check or place the adapter before or after the model's
    check or run.

    Raises
    ------
    RuntimeError
        If a model in this thread is checking its configuration
        (:meth:`StorageTankModel.validate_configuration`) or running
        (:meth:`StorageTankModel._run_dynamic`).
    """
    checking, running = _MODEL_WORK.checking, _MODEL_WORK.running
    model, work = (checking, "checks its configuration") if checking is not None else (running, "runs")
    if model is not None and not any(new is adapter for new in _MODEL_WORK.constructing):
        raise RuntimeError(
            f"a collector adapter cannot be checked or placed while a model ({tdma._type_name(type(model))}) {work} in this "
            "thread, other than by the model's own check: check or place it before or after"
        )


@dataclass(eq=False, slots=True)
class _Claim:
    """A thread's claim of a model (:func:`_new_claim`), kept in :data:`_CLAIMED` from :func:`_claim_model` until the
    ``finally`` of the caller that made it removes it.  Claims compare by identity only (``eq=False``): the caller
    finds its own entry so (:data:`_CLAIMED_ENTRIES`)."""

    model: Any = field(repr=False)
    """The model; held, so ``key`` names no other object while the claim lasts."""
    key: int
    """``id(model)``, taken once when the model is claimed: ending the claim calls nothing (no ``id``)."""
    work: str
    """What the model is doing (``"checks its configuration"``, ``"runs"``, ``"takes its steady snapshot"``)."""
    thread: int
    """The claiming thread (:func:`threading.get_ident`)."""
    check: str = "pending"
    """Where the model's base check is: ``"pending"`` (made, or taken but not yet admitted: no check takes a turn or
    starts, :func:`_claim_model`), ``"waiting"`` (a run or snapshot was admitted; its first ``validate_configuration``
    takes the turn, :func:`_take_own_check`), ``"due"`` (the base check may start, once, :func:`_start_check`),
    ``"checking"``, ``"checked"`` (it passed and built the devices) or ``"failed"``.  The caller that made the claim
    moves it from ``"pending"`` once :func:`_claim_model` has admitted it (and a run has marked itself running)."""
    failure: BaseException | None = None
    """What the base check raised; a run or snapshot raises it again, also when an override caught it."""
    running: bool = False
    """Whether this claim marked its thread running (``_MODEL_WORK.running``, :meth:`StorageTankModel._checked_within`):
    the caller ends the mark only then, so a nested run that is refused leaves the outer run's mark."""


_CLAIMED: dict[int, _Claim] = {}
"""``{id(model): claim}`` of the models claimed now, in any thread.  A claim holds its model, so the id names no other
object while the entry exists; a copy or pickle of the model is another object and is not claimed.

The registry takes no lock: each change and each look is one operation on a dictionary (:meth:`dict.setdefault` to
claim, one look at :data:`_CLAIMED_ENTRIES` and ``del`` to end), which no other thread can interleave with, also
where threads run at once (a build without the GIL), and which runs no code of a model.  So a callback Python runs
between two steps (a finalizer the garbage collector runs, a profile or audit hook) never finds a lock held: it can
check, run or set another model, as in any code, and no other thread waits on it.  The caller makes its claim before
its ``try`` (:func:`_new_claim`), takes it inside (:func:`_claim_model`) and ends it in its ``finally`` with operators
only: ``if (claim.key, claim) in _CLAIMED_ENTRIES: del _CLAIMED[claim.key]``.  Only an entry's owner deletes it and
``setdefault`` never replaces one, so an entry found to be the caller's own is still there to delete, and another
thread's claim of the model is left alone also when that thread ends it meanwhile (a look for the key and then a
read of its claim, two operations, could find it gone and raise ``KeyError``).  Operators make no call, so no
profile or audit hook runs there, and a hook that raises at any call or return in between (one is ``setdefault``'s
own return) leaves no entry.  A trace function (:func:`sys.settrace`) also runs at each line, the ``finally``'s
included, so one that raises on such a line (a debugger quitting there) can leave the entry."""
_CLAIMED_ENTRIES = _CLAIMED.items()
"""A live view of :data:`_CLAIMED`'s entries: ``(key, claim) in _CLAIMED_ENTRIES`` looks the key up and compares the
entry with ``claim`` by identity in one operation, with no call."""
_SETTING: dict[object, int] = {}
"""``{token: id(model)}`` of the public attributes being set or deleted now, in any thread, one token per set.  As a
claim (:data:`_CLAIMED`), the caller makes the token before its ``try``, counts it inside (:func:`_refuse_setting`)
and takes it back in its ``finally`` with operators only (``if token in _SETTING: del _SETTING[token]``; only the
set that made a token adds or removes it), so a hook that raises in between leaves no count.  A claim looks for a
counted set of its model in one copy of the dictionary (:func:`_claim_model`), never by walking the dictionary
itself, which another thread may change meanwhile."""


def _is_model(obj: Any) -> bool:
    """Whether ``obj`` is a model itself: its own type derives from :class:`StorageTankModel` (read from the type's
    own MRO, so no code of ``obj`` or its metaclass runs; a weak proxy to a model is not one)."""
    return any(klass is StorageTankModel for klass in _mro(type(obj)))


def _new_claim(model: Any, work: str) -> _Claim:
    """A claim of ``model`` for this thread's ``work``, not taken yet: the caller takes it within its ``try``
    (:func:`_claim_model`) and ends it in its ``finally`` (:data:`_CLAIMED`).

    The claim is ``"pending"``: once :func:`_claim_model` has admitted it,
    the caller sets ``check`` to ``"due"`` for a check of its own or
    ``"waiting"`` for a run or snapshot.

    Raises
    ------
    TypeError
        If ``model`` is not a model itself (such as a weak proxy given as
        ``self`` to the class's ``validate_configuration``).
    """
    if not _is_model(model):
        raise TypeError(
            f"a model is checked and run as itself, got a {tdma._type_name(type(model))} object: call the method on "
            "the model (also through a weak proxy, as in proxy.validate_configuration())"
        )
    return _Claim(model, id(model), work, threading.get_ident())


def _claim_model(claim: _Claim) -> None:
    """Take ``claim`` (:func:`_new_claim`): claim its model for this thread's work (its configuration check, a dynamic
    run or a steady snapshot).

    The claim is taken in one step (:meth:`dict.setdefault` on
    :data:`_CLAIMED`) and holds until the caller's ``finally`` ends it, so
    from the start of a check to the end of a run or snapshot no other
    thread can check or run the model or set its settings, and nothing can
    start between a run's check and the run.  A set of a setting starts by
    counting itself (:func:`_refuse_setting`), and a claim gives itself up
    when it then finds one counted: so a claim never starts while a value
    is on its way in, and of a claim and a set that start at once in two
    threads, at least one is refused.  From the claim on the model's
    settings are frozen in this thread too (:func:`_refuse_setting`), a
    subclass's ``validate_configuration`` included, so nothing can change a
    value once an override or the base check has read it.  Code that the
    work calls (a number's conversion, a device's method, ``step`` or
    property, a warning filter, a finalizer) could otherwise check the
    model again, which replaces the devices and copies its run uses (a
    second battery copy at the state of charge it started from), or check
    another model with the same adapters, which replaces their state before
    the outer check takes it or the placement the run reads.  The claim
    stays ``"pending"`` here: the caller admits it only after this returns
    (and a run after marking itself running), setting ``check`` to
    ``"due"`` for a check of its own or ``"waiting"`` for a run or
    snapshot, whose next ``validate_configuration`` of the model in this
    thread then checks it within this claim (:func:`_take_own_check`), so a
    subclass's own check runs as it does for a direct call.  A callback
    Python runs while the claim is pending (one at the return of
    ``setdefault``, before the claim has looked for a set on its way in)
    finds the model claimed: its check is refused and takes no turn, so no
    check reads a setting before the claim is admitted.  The claim is kept
    outside the model
    (:data:`_CLAIMED`): no code of the model runs while it is tested, taken
    or ended (a name is read only for an error, and then through
    ``type``'s own descriptor, :func:`~enex_analysis.tdma._type_name`).  A
    refused claim removes its own entry before it raises; the caller's
    ``finally`` removes it in any case.

    Raises
    ------
    RuntimeError
        If the model is claimed (in any thread), a public attribute of
        the model is being set or deleted (in any thread: the value would
        land during the work), or a model in this thread is checking its
        configuration or running.
    """
    key, me, model = claim.key, claim.thread, claim.model
    checking, running = _MODEL_WORK.checking, _MODEL_WORK.running
    held = _CLAIMED.setdefault(key, claim)
    setting = False
    if held is claim:
        setting = key in _SETTING.copy().values()  # one operation on _SETTING, which other threads change
        if not setting and checking is None and running is None:
            return
        del _CLAIMED[key]  # only its owner ends an entry, so the entry is still this claim
    name = tdma._type_name(type(model))
    if held is not claim:
        where = " in another thread" if held.thread != me else ""
        raise RuntimeError(f"{name} cannot be checked or run while it {held.work}{where}: check or run it after")
    if setting:
        raise RuntimeError(
            f"{name} cannot be checked or run while one of its settings is being set: check or run it after"
        )
    busy, doing = (checking, "checks its configuration") if checking is not None else (running, "runs")
    raise RuntimeError(
        f"{name} cannot be checked or run while a model ({tdma._type_name(type(busy))}) {doing} in this thread: "
        "check or run it before or after"
    )


_FUNCTION_DICT = vars(types.FunctionType)["__dict__"]
"""Python's own reader of a function's attribute dictionary (where :func:`functools.wraps` puts ``__wrapped__``)."""


def _own_checks(model: Any) -> dict[int, list[tuple[types.FunctionType, Any]]]:
    """The functions of the model's own ``validate_configuration``, what a run or snapshot calls as its check, as
    ``{id(code): [(function, receiver), ...]}``.

    The functions found under that name in the model's instance dictionary
    and in the classes along its MRO (a subclass's override, the base
    check), a bound method's function, the function a decorator's wrapper
    wraps (the ``__wrapped__`` it stores itself, as :func:`functools.wraps`
    sets it on a Python wrapper and :func:`functools.lru_cache` on its C
    wrapper), the function a :class:`functools.partialmethod` binds (its
    stored ``func``), and the ``__call__`` a callable wrapper object's
    class defines as a Python function, whose receiver must be that
    wrapper (``receiver``; otherwise absent).  A function defined inside
    any of them is not among them (:func:`_called_by_own_check`).  Read
    through Python's own descriptors (:func:`_instance_dictionary`,
    :func:`_namespace`), so no code of the model, its class or a wrapper
    runs; an instance dictionary or class that cannot be read gives no
    function.  The functions are held by the result, so each key names its
    function's code while the result lasts.
    """
    pending: list[Any] = []
    with contextlib.suppress(TypeError):  # an instance dictionary that cannot be read
        pending.append(_instance_dictionary(model).get("validate_configuration", _NOT_FOUND))
    # Comprehensions and identities (ids of objects the lists keep alive), not generator expressions: the check
    # runs in every snapshot and run, so it adds no frames of its own to what a profile or trace hook sees.
    pending.extend([_namespace(klass).get("validate_configuration", _NOT_FOUND) for klass in _mro(type(model))])
    seen: list[Any] = []  # kept alive, so the ids in done stay theirs
    done: set[int] = set()
    owners: dict[int, list[tuple[types.FunctionType, Any]]] = {}
    while pending:
        found = pending.pop()
        if type(found) is types.MethodType:
            found = found.__func__
        if found is _NOT_FOUND or id(found) in done:
            continue
        seen.append(found)
        done.add(id(found))
        if type(found) is types.FunctionType:
            owners.setdefault(id(found.__code__), []).append((found, _NOT_FOUND))
            attributes = [*dict.items(_FUNCTION_DICT.__get__(found))]  # stored pairs: no key code runs
        else:  # a wrapper that is no Python function: its class's __call__ and the attributes it stores itself
            try:
                call = _first_in_mro(type(found), "__call__")
                attributes = [*_instance_dictionary(found).items()]
            except TypeError:  # its class or its stored attributes cannot be read
                continue
            if type(call) is types.FunctionType:  # a Python __call__ (a C wrapper's, lru_cache's, has no frame)
                owners.setdefault(id(call.__code__), []).append((call, found))
        follow = "func" if type(found) is partialmethod else "__wrapped__"
        pending.extend([value for name, value in attributes if type(name) is str and name == follow])
    return owners


def _called_by_own_check(claim: _Claim, caller: types.FrameType | None) -> bool:
    """Whether ``caller``, the frame that calls the base check of ``claim``'s model, is the model's own check.

    Every Python frame from ``caller`` back to the frame of
    :meth:`StorageTankModel._checked_within` that holds ``claim`` must run
    one of the functions of the model's own ``validate_configuration``
    (:func:`_own_checks`): the run calls it, and it calls the base check,
    directly or through ``super()``, a parent's override, a decorator that
    stores ``__wrapped__`` (a C wrapper, such as
    :func:`functools.lru_cache`'s, has no frame), a callable wrapper
    object or a :class:`functools.partialmethod` (whose binding has no
    frame).  A frame runs such a function when it runs its code with the
    values that function captured (its closure's cells, so another closure
    of the same code, as a decorator factory makes for a hook, is not it)
    and, for a wrapper's ``__call__``, with that wrapper as its first
    argument.  Code that a hook, a callback or a finalizer runs in between
    has a frame of its own there, so it is not the model's check, and
    neither is a helper function the override calls, a function defined
    inside the override (one kept from an earlier call can be installed as
    a hook) or a decorator's wrapper that only holds the function: a
    Python frame does not tell a helper from a hook that the interpreter
    called while the override was calling something else, or before its
    first line.  A C callable that the interpreter calls directly as a
    callback has no frame, so it counts as the code it interrupted.
    """
    owners = _own_checks(claim.model)  # held, so the ids below stay their code's
    frame = caller
    while frame is not None:
        code = frame.f_code
        if code is _CHECKED_WITHIN_CODE:
            return frame.f_locals.get("claim") is claim
        for function, receiver in owners.get(id(code), ()):
            if _runs(frame, function, receiver):
                break
        else:
            return False
        frame = frame.f_back
    return False


def _runs(frame: types.FrameType, function: types.FunctionType, receiver: Any) -> bool:
    """Whether ``frame``, which runs the code of ``function``, runs ``function`` itself: with the values it captured
    (its closure's cells, as the frame's locals give its free variables) and, for a wrapper's ``__call__``
    (:func:`_own_checks`), with ``receiver`` as its first argument.  The frame's locals are read only then."""
    cells = function.__closure__
    if cells is None and receiver is _NOT_FOUND:
        return True
    local = frame.f_locals
    code = frame.f_code
    for name, cell in zip(code.co_freevars, cells or (), strict=True):
        try:
            captured = cell.cell_contents
        except ValueError:  # an empty cell, which the frame's locals leave out
            captured = _NOT_FOUND
        if local.get(name, _NOT_FOUND) is not captured:
            return False
    if receiver is _NOT_FOUND:
        return True
    return code.co_argcount > 0 and local.get(code.co_varnames[0], _NOT_FOUND) is receiver


def _take_own_check(model: Any, check: types.FrameType) -> _Claim | None:
    """This thread's run or snapshot claim of ``model`` if its check is ``"waiting"``, taking that turn; else ``None``.

    :meth:`StorageTankModel.validate_configuration` asks first, giving its
    own frame as ``check``: when it is the run's or snapshot's turn and the
    model's own check called it (the caller, ``check.f_back``, read only
    then, :func:`_called_by_own_check`), it checks the model within that
    claim instead of claiming it.  A check with no turn waiting, such as
    one a thread starts with no Python frame below it, does not look at
    its caller.  The turn
    is taken once, so a second check within the work is refused as any
    check of a claimed model is.

    Raises
    ------
    RuntimeError
        If it is the turn but other code called the base check (a hook, a
        callback or a helper the override calls): the turn is kept, so the
        base check runs after the model's own check if that never reaches
        it, and that code cannot change a setting before the override reads
        it.
    """
    claim = _CLAIMED.get(id(model))
    if claim is None or claim.thread != threading.get_ident() or claim.check != "waiting" or claim.model is not model:
        return None
    if not _called_by_own_check(claim, check.f_back):
        raise RuntimeError(
            f"{tdma._type_name(type(model))} cannot be checked here while it {claim.work}: within the work its base "
            "check is called only by its own validate_configuration (an override, directly or through super()), not "
            "by code a hook, a callback or a helper runs"
        )
    claim.check = "due"
    return claim


def _start_check(claim: _Claim, model: Any) -> str:
    """Start the base check of ``model``, which ``claim`` holds and is due once; return the work to give back after it.

    Raises
    ------
    RuntimeError
        If ``claim`` does not hold ``model`` (a claim of another model
        cannot pass for this one), ``claim`` is not the model's entry in
        :data:`_CLAIMED` now (a claim that has ended, whose turn could
        otherwise rebuild the devices of another claim's work), the check
        is not due (it is entered again from code the check or the work
        calls, or after the turn was used), ``claim`` is another thread's,
        or a model in this thread is checking its configuration or
        running, other than the run's own check.
    """
    checking, running = _MODEL_WORK.checking, _MODEL_WORK.running
    if claim.model is not model:
        raise RuntimeError(
            f"{tdma._type_name(type(model))} is checked within its own claim only, got the claim of another model: "
            "call validate_configuration on the model"
        )
    if (claim.key, claim) not in _CLAIMED_ENTRIES:  # one look, by identity (_CLAIMED)
        raise RuntimeError(
            f"{tdma._type_name(type(model))} is checked within the claim that holds it now only, got a claim that has "
            "ended: call validate_configuration on the model"
        )
    if (
        claim.check == "due"
        and claim.thread == threading.get_ident()
        and checking is None
        and (running is None or running is model)
    ):
        work, claim.work, claim.check = claim.work, "checks its configuration", "checking"
        return work
    name = tdma._type_name(type(model))
    if checking is None or checking is model:
        raise RuntimeError(f"{name} cannot be checked or run while it {claim.work}: check or run it after")
    raise RuntimeError(
        f"{name} cannot be checked or run while a model ({tdma._type_name(type(checking))}) checks its "
        "configuration in this thread: check or run it before or after"
    )


def _write_own_number(model: Any, attr: str, value: float) -> None:
    """Store the float of the number ``attr`` of the model during its check (``write`` of :func:`store_real_numbers`).

    A plain attribute or a slot is written directly
    (:meth:`object.__setattr__`, so no code of the model runs), with the
    model's settings frozen, so code that letting go of the replaced value
    runs (a finalizer) cannot set them.  A number the model's class
    defines with a data descriptor of its own (a ``property``) is read
    through it, and the work reads it as the check did, so it must give a
    Python float: the work computes with what it gives.  One that already
    gives a float is not written (its setter may keep the value in another
    public setting, which the check could not let it set).  One that gives
    anything else (an ``int`` it was built with) is given the float by
    Python's own assignment past the model's ``__setattr__``
    (:meth:`object.__setattr__`, which calls the descriptor's ``__set__``
    as any assignment does, a static or class method included), with the
    settings frozen as for any code the check runs: its setter may keep it
    in private attributes, and one that sets a public setting is refused
    (:func:`_refuse_setting`).  A descriptor without ``__set__`` (one that
    only deletes) is not given it.

    Raises
    ------
    TypeError
        If ``attr`` is such a descriptor and gives anything but a Python
        ``float`` (an ``int``, a NumPy float, a float subclass) also after
        it was given the float, or if a class along the model's MRO holds a
        name that is not a plain ``str`` (:func:`~enex_analysis.solar_site._namespace`).
    RuntimeError
        From a setter that sets or deletes a public setting of the model.
    """
    klass = type(model)
    first = _first_in_mro(klass, attr)
    if type(first) is types.MemberDescriptorType or not _is_data_descriptor(first):
        object.__setattr__(model, attr, value)
        return
    if type(getattr(model, attr)) is float:
        return
    if _type_defines(type(first), "__set__"):
        object.__setattr__(model, attr, value)  # Python binds the descriptor's __set__ as for any assignment
    given = getattr(model, attr)
    if type(given) is not float:
        raise TypeError(
            f"{tdma._type_name(klass)}.{attr} is a property that gives {_value_text(given)} after the check set it "
            f"to {value!r}: the run computes with what it gives, so it must give a Python float (e.g. return "
            "float(...))"
        )


def _held_result(model: Any, attr: str) -> Any:
    """The value result ``attr`` of ``model`` holds now (an instance attribute, a slot or the class default), else
    ``None``: a run holds it until all its results are written."""
    try:
        return object.__getattribute__(model, attr)
    except AttributeError:
        return None


def _refuse_setting(model: Any, name: str, token: object) -> None:
    """Refuse to set or delete ``model``'s public attribute ``name`` while the model is claimed, else count it as set.

    A model reads its settings live as it checks them, runs and takes a
    steady snapshot, so code these call (a number's conversion, a device's
    method, ``step`` or property, an input's conversion, a subclass's
    ``validate_configuration``) that set one would put a value the check
    never saw, or one an override had approved, in the result, also when
    it set the setting back later; and another thread that set one would
    do the same.  Private attributes (``_name``) are the model's own state
    and are not refused (callers pass public names only; a public property
    that keeps its value in a private attribute calls this itself).  The
    set counts itself first (the caller's new ``token`` in
    :data:`_SETTING`) and then looks for a claim, giving itself up if it
    finds one; the caller's ``finally`` takes the token back with operators
    only (``if token in _SETTING: del _SETTING[token]``), so a claim cannot
    start while a value is on its way in (a property setter converting it,
    :func:`_claim_model`), and a hook that raises in between leaves no
    count.

    Raises
    ------
    TypeError
        If ``model`` is not a model itself (a weak proxy given to a
        setter's ``fset`` or ``__set__``).
    RuntimeError
        Naming the setting and what the model is doing, if the model is
        claimed by another thread, or by this one (from its claim to the
        end of its check, run or steady snapshot).
    """
    if not _is_model(model):
        raise TypeError(
            f"{name} is set on a model itself, got a {tdma._type_name(type(model))} object: assign it as an attribute "
            f"of the model (also through a weak proxy, as in proxy.{name} = value)"
        )
    key, me = id(model), threading.get_ident()
    _SETTING[token] = key
    claim = _CLAIMED.get(key)
    if claim is None:
        return
    del _SETTING[token]
    where = " in another thread" if claim.thread != me else ""
    detail = (
        ""
        if where
        else " (code the model calls, such as a number's conversion or a device's method or step, must not set its "
        "settings)"
    )
    raise RuntimeError(
        f"{tdma._type_name(type(model))}.{name} cannot be set while the model {claim.work}{where}{detail}: set it "
        "before or after"
    )


def subsystem_columns(name: str) -> tuple[str, str]:
    """Columns the host writes for subsystem ``name``: its heat and its electricity [W]."""
    return f"Q_sub_{name} [W]", f"E_sub_{name} [W]"


def register_subsystems(subsystems: dict) -> dict:
    """Validate a ``{name: subsystem}`` mapping of already adapted subsystems.

    Result: the mapping unchanged.  A subsystem's kind is its own class
    (:func:`_identified_type`, looked up once per subsystem after its name
    is checked), never the ``__class__`` it reports.

    Raises
    ------
    TypeError
        Naming the entry (``subsystem 'key'``), for a live weak proxy whose
        referent's own class cannot be established (:func:`_identified_type`).
    ValueError
        If a name is not a non-empty string or its generated columns
        (:func:`subsystem_columns`) are reserved core columns (e.g. the name
        ``"tank"`` gives ``Q_sub_tank [W]``, the total subsystem heat), or if
        two subsystems of the same known kind (solar collector, UV lamp)
        are registered: their result columns (``E_stc_pump [W]``,
        ``E_uv [W]``, collector exergy columns …) carry fixed names and would
        overwrite each other, so only one of each kind is supported.
    """
    return _register(subsystems, lambda name, sub: _identified_type(sub, subsystem_label(name)))


def _register(subsystems: dict, own_class: Callable[[str, Any], type]) -> dict:
    """:func:`register_subsystems`, with ``own_class(name, sub)`` giving a subsystem's own class once its name passes."""
    seen: dict[str, str] = {}
    for name, sub in subsystems.items():
        if not (isinstance(name, str) and name):
            raise ValueError(f"subsystem names must be non-empty strings, got {name!r}")
        shadow = [c for c in subsystem_columns(name) if c in CORE_ROW_COLUMNS]
        if shadow:
            raise ValueError(f"subsystem name {name!r} is reserved: its column {shadow[0]!r} is a core result column")
        kind = _subsystem_kind(own_class(name, sub))
        if kind is None:
            continue
        if kind in seen:
            raise ValueError(
                f"subsystems {seen[kind]!r} and {name!r} are both a {kind}; only one {kind} per model is "
                "supported (their result columns would overwrite each other)"
            )
        seen[kind] = name
    return subsystems


# ------------------------------------------------------------------
# Time-stepping driver
# ------------------------------------------------------------------


def _schedule(values: Any, n: int, name: str, default: float | None = None) -> np.ndarray:
    """Return a per-step float array of length ``n``.

    ``None`` gives ``default`` everywhere (or raises when there is no default).

    Raises
    ------
    ValueError
        If an element is not a real number (:func:`real_array`, checked
        before the cast), the schedule length differs from the number of
        steps or a value is not finite.
    """
    if values is None:
        if default is None:
            raise ValueError(f"{name} is required")
        return np.full(n, float(default))
    arr = real_array(name, values)
    if arr.size != n:
        raise ValueError(f"{name} length ({arr.size}) != number of time steps ({n})")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must hold finite values")
    return arr


TEMPORAL_TYPES: tuple[type, ...] = (np.timedelta64, np.datetime64)
"""NumPy temporal scalars.  ``np.timedelta64`` is a NumPy integer and so a
:class:`numbers.Real`, but its value is a count of time units, not a rating."""

_NON_REAL_KINDS = frozenset("bcmMUSV")
"""NumPy dtype kinds that hold no real numbers: Boolean, complex, time span,
date, text and raw bytes (object arrays are checked element by element)."""


def is_real_number(value: Any) -> bool:
    """Whether ``value`` is a real number: not ``bool``, temporal, complex, text, ``None`` or another object."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, (bool, np.bool_))
        and not isinstance(value, TEMPORAL_TYPES)
    )


def finite_float(value: Any) -> float | None:
    """``float(value)`` for a finite real number, else ``None``.

    The type is checked first (:func:`is_real_number`), and an integer beyond
    the float range (``10**400``, which ``float()`` and ``math.isfinite``
    reject with an ``OverflowError``) counts as not finite.
    """
    if not is_real_number(value):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def real_number(name: str, value: Any) -> float:
    """``float(value)`` for a real number, else a ``ValueError`` naming ``name``.

    The type is checked on the value as given, before any conversion or range
    check: a string such as ``'0.9'`` would pass a range check after
    conversion and fail later with an unnamed ``TypeError``, ``True`` would
    count as 1 and ``np.timedelta64(5, 'ns')`` as 5.  Callers keep and use
    the returned Python float, never the original value: a NumPy ``float16``
    or ``float32`` in a comparison or sum rounds the other operand to its own
    precision.

    Raises
    ------
    ValueError
        If ``value`` is not a real number (``bool``, ``str``, ``None``,
        complex, NumPy time spans and dates and other objects are rejected;
        ``int``, ``float`` and the NumPy integer and floating types are
        accepted), or is an integer beyond the float range (``10**400``).
        The value is shown by :func:`~enex_analysis.tdma._shown`, which
        describes one it cannot write (an integer beyond Python's digit
        limit, a generic-unit ``datetime64``, an object whose ``__repr__``
        raises) instead of raising; a type check that raises (``isinstance``
        on an expired :func:`weakref.proxy`) gives this error, chained, and
        so does a conversion that raises (a ``float`` or ``int`` subclass
        whose ``__float__`` raises).
    """
    try:
        real = is_real_number(value)
    except Exception as err:
        raise ValueError(
            f"{name} must be a real number, got {tdma._shown(value)} ({tdma._type_name(type(value))})"
        ) from err
    if not real:
        raise ValueError(f"{name} must be a real number, got {tdma._shown(value)} ({tdma._type_name(type(value))})")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{name} must be a real number within the float range, got {tdma._shown(value)}") from None
    except Exception as err:  # a subclass of a real number type whose __float__ raises
        raise ValueError(
            f"{name} must be a real number float() can convert, got {tdma._shown(value)} "
            f"({tdma._type_name(type(value))})"
        ) from err


def finite_number(name: str, value: Any) -> float:
    """``float(value)`` for a finite real number (:func:`real_number`, then finiteness).

    Raises
    ------
    ValueError
        If ``value`` is not a real number or is NaN or infinite (the message
        names ``name``).
    """
    number = real_number(name, value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def absolute_temperature(name: str, value: Any) -> float:
    """``float(value)`` for a finite real temperature above 0 K (:func:`real_number`).

    Raises
    ------
    ValueError
        If ``value`` is not a real number, not finite or not above 0 K (the
        message names ``name``).
    """
    number = real_number(name, value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and above 0 K, got {number} K")
    return number


def real_array(name: str, values: Any) -> np.ndarray:
    """A flat float64 array of ``values`` whose elements are all real numbers.

    The element types are checked on the input as given, before the cast:
    ``np.asarray([True, 20.0], dtype=float)`` reads ``True`` as 1, and a cast
    of ``complex(20, nan)`` drops the imaginary part.  An array whose dtype
    holds no real numbers (Boolean, complex, time span, date, text) is
    rejected as a whole; an object array or a Python sequence is checked
    element by element (:func:`is_real_number`), a sequence before any
    array is built, so a nested list or array, or a 0-d array, is rejected
    as an element rather than converted.  A NumPy masked array with masked
    entries is rejected (its hidden payload is not a schedule value); one
    without masked entries is its data.  A pandas ``DataFrame`` is read by
    its values like an array (iterating it would yield its column labels),
    and a mapping is rejected (its keys are not a schedule).  Each element
    becomes ``float(element)``; an integer beyond the float range is
    rejected.  A single number is a one-element schedule.  No range or
    finiteness check.

    Raises
    ------
    ValueError
        Naming ``name`` and the first offending index
        (``T0_schedule[2] is masked``, ``T0_schedule[0] must be a real
        number``), the dtype of an array holding no real numbers, or a
        mapping.
    """

    def element(i: int, v: Any) -> float:
        if not is_real_number(v):
            raise ValueError(f"{name}[{i}] must be a real number, got {v!r} ({type(v).__name__})")
        try:
            return float(v)
        except OverflowError:
            raise ValueError(f"{name}[{i}] must be a real number within the float range, got {v!r}") from None

    if isinstance(values, np.ma.MaskedArray):
        hidden = np.flatnonzero(np.ma.getmaskarray(values).reshape(-1))
        if hidden.size:
            raise ValueError(f"{name}[{hidden[0]}] is masked; give a schedule without masked entries")
        values = np.ma.getdata(values)
    if isinstance(values, Mapping):
        raise ValueError(f"{name} must be a sequence or array of numbers, not a mapping ({type(values).__name__})")
    if isinstance(values, (np.ndarray, pd.Series, pd.Index, pd.DataFrame)):
        raw = np.asarray(values).reshape(-1)
    else:
        # A Python sequence is checked element by element before any array is built: building an
        # object array from [np.array([np.timedelta64(20, 'ns')])] already turns the inner array into
        # an integer, so a nested or 0-d array is rejected as the element it is.
        items = [values] if isinstance(values, (str, bytes)) or not np.iterable(values) else list(values)
        return np.array([element(i, v) for i, v in enumerate(items)], dtype=float)
    if raw.dtype.kind in _NON_REAL_KINDS:
        bad = raw[0] if raw.size else None
        raise ValueError(f"{name} must hold real numbers, got dtype {raw.dtype} ({name}[0] = {bad!r})")
    if raw.dtype.kind == "O":
        return np.array([element(i, v) for i, v in enumerate(raw)], dtype=float)
    return raw.astype(float)


def period_and_step(simulation_period_sec: Any, dt_s: Any) -> tuple[float, float]:
    """The simulation period and step [s], checked as given, as Python numbers.

    Both are checked by type before any arithmetic (:func:`real_number`): a
    NumPy ``float16`` step would round the period in ``period % dt``
    (``7201 % np.float16(600)`` is ``0.0``, so 7,201 s ran as 7,200 s) and
    overflow a one-day period, and ``True`` would count as 1.  An integer
    (``int`` or a NumPy integer, not ``bool``) is returned as a Python
    ``int``, so an integer grid keeps its exact integer arithmetic; any
    other real number as a Python ``float``.  Callers use the returned
    values everywhere (divisibility, grid, ``time``, ``dt``).

    Raises
    ------
    ValueError
        If either is not a real number, ``dt_s`` is not finite and > 0, or
        ``simulation_period_sec`` is not finite and > 0 or not divisible by
        ``dt_s``.
    """

    def exact(name: str, value: Any) -> float:
        number = real_number(name, value)
        return int(value) if isinstance(value, numbers.Integral) else number

    period, dt = exact("simulation_period_sec", simulation_period_sec), exact("dt_s", dt_s)
    if not (math.isfinite(dt) and dt > 0):
        raise ValueError(f"dt_s must be finite and positive, got {dt}")
    if not (math.isfinite(period) and period > 0) or period % dt != 0:
        raise ValueError(f"simulation_period_sec ({period}) must be positive and divisible by dt_s ({dt})")
    return period, dt


def celsius_K(name: str, value: Any) -> float:
    """A temperature given in °C, checked by :func:`real_number` before it is converted to K.

    Converting first would hide the type: ``True + 273.15`` is a valid-looking
    274.15 K, and a string fails the addition with an unnamed ``TypeError``.

    Raises
    ------
    ValueError
        If ``value`` is not a real number (the message names ``name``).
    """
    return float(cu.C2K(real_number(name, value)))


#: What :func:`store_real_numbers` reads for an attribute deleted while the numbers were converted.
_GONE: Any = object()


def _unchanged(now: Any, then: Any) -> bool:
    """Whether an attribute read as ``now`` still holds the value read before as ``then``.

    The same object, or for a computed attribute (a property returning a
    new number at each read) a plain Python ``float`` with the same bits
    (so ``-0.0`` differs from ``0.0``) or a plain ``int`` equal to it; types
    are compared by identity and no code of the values runs, so ``1.0``
    replaced by ``True`` or by a float subclass is a change.
    """
    if now is then:
        return True
    kind = type(now)
    if kind is not type(then):
        return False
    if kind is float:
        return struct.pack("<d", now) == struct.pack("<d", then)
    return kind is int and now == then


def store_real_numbers(
    owner: Any,
    fields: dict[str, str],
    *,
    optional: Sequence[str] = (),
    check: Callable[[dict[str, float]], None] | None = None,
    device: bool = False,
    write: Callable[[Any, str, Any], None] = setattr,
) -> dict[str, float]:
    """Check the attributes ``fields`` (``{attribute: name in messages}``) of ``owner`` and store them as floats.

    Every value is checked as given (:func:`real_number`), then ``check``
    (the caller's range checks, raising ``ValueError``) runs on the floats;
    only when both pass is an attribute replaced by its Python float, so a
    value this call rejects leaves the attributes of ``owner`` as they were.
    Nothing is undone when a *later* check fails: a rejected configuration
    may leave numbers that an earlier call accepted converted in place to
    ``float(value)``.  That is the same value for every NumPy or Python
    float and for integers up to 2**53 in magnitude; a larger integer or
    another exact number (a ``Fraction``) is rounded to the nearest float,
    the value every accepted configuration computes with.  An
    attribute listed in ``optional`` may be ``None`` and is then kept.  This
    is the one place a model or device turns its numbers into floats: later
    code reads the stored attribute and never converts it again.

    Every attribute is read once, before any value is converted, an
    optional ``None`` too; after the conversions each is read again and
    must still hold the value read (:func:`_unchanged`: the same object, or
    for a computed attribute an equal plain ``float`` or ``int``), else
    nothing is stored.  ``write`` stores a value (``setattr``; a model
    passes its own write, :func:`_write_own_number`, which writes an
    attribute or slot directly and a property only when it does not give
    the float).

    With ``device`` (a user-supplied TMHP lamp, or a model's own copy of a
    collector, :func:`check_live_collector`, of a PV array or of a
    battery) a value is
    written back only when its type would change the device's
    computation, i.e. when it is not already a plain Python ``float`` or
    ``int``; so no instance attribute is created over a class default that
    holds a plain Python number.
    Result: ``{attribute: float}`` of the checked values.

    Raises
    ------
    ValueError
        For the first attribute that is not a real number (the message names
        it), or from ``check``.
    RuntimeError
        If an attribute no longer holds the value read when every value has
        been converted (a value's conversion, such as a float subclass's
        ``__float__``, set or deleted it, also one read as ``None``), naming
        each; nothing is stored.
    """
    given = {attr: getattr(owner, attr) for attr in fields}
    values = {
        attr: real_number(fields[attr], value)
        for attr, value in given.items()
        if not (attr in optional and value is None)
    }
    moved = [fields[attr] for attr in given if not _unchanged(getattr(owner, attr, _GONE), given[attr])]
    if moved:  # a conversion set another number: storing would replace that value, keeping it would leave it unchecked
        raise RuntimeError(
            f"{', '.join(moved)} changed while the numbers were checked (code a number's conversion runs must not "
            "set them); check again"
        )
    if check is not None:
        check(values)
    for attr, value in values.items():
        kind = type(given[attr])
        if not (device and (kind is float or kind is int)):  # identity: a metaclass may make a type compare equal
            write(owner, attr, value)
    return values


def _require(condition: Any, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``condition`` holds for every element."""
    if not np.all(condition):
        raise ValueError(message)


CORE_ROW_COLUMNS: frozenset[str] = frozenset(
    {
        "step [-]",
        "n_pieces [-]",
        "time [s]",
        "dt [s]",
        "T0 [°C]",
        "T_tank_w_start [°C]",
        "tank_level_start [-]",
        "T_tank_w [°C]",
        "T_tank_w_out [°C]",
        "tank_level [-]",
        "T_sup_w [°C]",
        "T_tank_w_in [°C]",
        "T_mix_w_out [°C]",
        "dV_mix_w_out_req [m3/s]",
        "dV_mix_w_out [m3/s]",
        "dV_mix_w_out_unmet [m3/s]",
        "dV_tank_w_out [m3/s]",
        "dV_tank_w_in [m3/s]",
        "dV_mix_sup_w_in [m3/s]",
        "Q_mix_w_out_unmet [W]",
        "Q_tank_loss [W]",
        "Q_sub_tank [W]",
        "E_sub [W]",
        "r_energy_tank [J]",
        "r_mass_tank [m3]",
        "solver_converged [-]",
    }
)
"""Result columns the tank engine writes for every row (reserved for the host)."""

CORE_EXERGY_COLUMNS: frozenset[str] = frozenset(
    {
        "X_tank_w_in [W]",
        "X_tank_w_out [W]",
        "X_mix_sup_w_in [W]",
        "X_mix_w_out [W]",
        "Q_tank_w_out [W]",
        "X_tank_loss [W]",
        "Xst_tank [W]",
        "Xc_mix [W]",
    }
)
"""Columns :func:`_tank_core_exergy` writes (reserved for the host)."""

CORE_AGGREGATION: dict = {
    "time [s]": "first",
    "dt [s]": "step_dt",
    "T0 [°C]": "first",
    "T_sup_w [°C]": "first",
    "T_tank_w_start [°C]": "first",
    "tank_level_start [-]": "first",
    "T_tank_w [°C]": "last",
    "tank_level [-]": "last",
    "T_tank_w_in [°C]": ("flow", "dV_tank_w_in [m3/s]"),
    "T_tank_w_out [°C]": ("flow", "dV_tank_w_out [m3/s]"),
    "T_mix_w_out [°C]": ("flow", "dV_mix_w_out [m3/s]"),
    "r_energy_tank [J]": "sum",
    "r_mass_tank [m3]": "sum",
    "solver_converged [-]": "all",
}
"""How a step row aggregates the core columns of its pieces (see :func:`_aggregate_pieces`)."""


def _aggregate_pieces(pieces: pd.DataFrame, rules: dict, dt_s: float) -> pd.DataFrame:
    """Aggregate the run's piece rows (column ``step [-]``) into one row per step.

    Preconditions: rows of one step are consecutive; ``dt [s]`` holds the
    piece widths, all positive; ``dt_s`` is the step width.
    Result: one row per step with ``n_pieces [-]``.  A step of one piece is
    its piece row unchanged.  For a step of several pieces each column
    follows ``rules[col]``:

    ``"first"`` / ``"last"``
        value of the first / last piece (start and end states);
    ``"sum"``
        sum over the pieces (solver residuals);
    ``"step_dt"``
        the step width ``dt_s``;
    ``"any"`` / ``"all"``
        logical or / and (flags);
    ``("flow", flow_col)``
        temperature weighted by ``flow_col · dt`` (energy-consistent stream
        temperature); a piece whose flow is zero, negative or missing
        carries no weight, a positive flow does however small its product
        with ``dt``, and a step where nothing flows takes the last piece's
        value;
    ``"mean"`` (default for numbers)
        time average ``Σ x_k dt_k / Σ dt_k``, exactly the common value when
        all pieces agree;
    ``"ratio"``
        NaN: a ratio (efficiency) of a split row is never an average of its
        pieces' ratios; the run recomputes it from the aggregated rates
        (:meth:`StorageTankModel._finalize_steps`).

    Boolean columns default to ``"any"``, other non-numeric columns to
    ``"last"``.  No side effects.

    Only the pieces of split steps are read and computed; a step of one
    piece keeps its row as it is, whatever it holds.  The ``"sum"``,
    ``("flow", flow_col)`` and ``"mean"`` rules read each of those pieces'
    values, and the flow weights of ``("flow", flow_col)``, by ``float()``
    on the value itself, once per column in this call (a flow that weights
    several columns, or is averaged too, is read once); ``None``, ``pd.NA`` and NaN are missing
    (NaN, as a nullable ``Float64`` or ``Int64`` column already holds them).
    Columns are read in their order, a flow-weighted column's values before
    its weights, and in each the first piece in time order whose value
    ``float()`` cannot read (a string that is no number, an integer beyond
    the float range such as ``10**400``, a list, another object, or an
    object whose ``__float__`` raises) raises ``ValueError`` naming the
    column, the rule, the step, the piece's start time and the value,
    chained to the error ``float()`` raised.  Those rules give float64: an
    integer or Boolean column they compute becomes float64 in every row
    (an unsplit integer beyond ``2**53`` is then that float), and a float
    column narrower than float64 (``float16``, ``float32``) becomes float64,
    so an aggregate is never rounded back to the narrower type.

    The arithmetic is plain float64, except in the steps of the two averages
    described below, so an average or sum of finite pieces can exceed the
    float range (``x · dt`` of 1e306 W over 300 s); opposite
    overflows give NaN, not infinity (1e306 W and -1e306 W over 300 s sum
    ``inf + -inf``).  For a column whose name ends in ``[W]``
    (:func:`_is_power_column`), a split step whose pieces it read are all
    finite must give a finite value; otherwise ``ValueError`` names the
    column, its value and the step, judged on the values read, not read
    again.  For ``("flow", flow_col)`` only the pieces that flow count: the
    value and the flow of each must be finite, and something must flow (a
    step that takes its last piece is not judged).  The NaN of a piece
    that does not flow does not enter the average and so does not excuse
    an overflow; an infinite flow is a piece that is not finite.  In any
    ``("flow", flow_col)`` column, whatever its unit, finite flowing pieces
    whose weights ``flow_col · dt`` sum beyond the float range raise
    ``ValueError`` naming the column, the rule and the step (the quotient
    would be a wrong finite value, 0 for a finite numerator).  These
    judgements do not depend on NumPy's error settings: under
    ``np.errstate(all="raise")`` or warnings turned into errors the
    arithmetic still runs, an infinite flow still gives NaN and an overflow
    still raises the ``ValueError`` above.  The time average and the
    flow-weighted average are plain float64, in which a value counts with
    its weight however small: an infinite value adds its infinity also
    where its weight rounds to 0.  The exception is a step where a product
    of nonzero factors would fall below the normal range (about 2.2e-308)
    or only the quotient would leave the float range: there the average is
    computed exactly from the floats read and rounded once
    (:func:`_exact_average`).  That is a step whose float64 numerator
    ``Σ x · weight`` and weights (``dt``, or ``flow_col · dt``) sum to
    finite floats, so its entering values are finite, and where either a
    product ``flow_col · dt`` or ``x · weight`` of nonzero factors rounds
    below the normal range, to a subnormal or to 0, or only the quotient
    leaves the float range.  So a positive flow times a short ``dt`` keeps
    its weight however small (5e-324 m³/s over 0.25 s beside a piece
    without flow gives that piece's value, not the last; an infinite value
    there gives infinity, not 0), values whose products with their weights
    fall below the normal range are kept (two values of 5e-324 weighted by
    1e-200 m³/s average to 5e-324, not 0) and an average whose quotient
    alone exceeds the float range is finite (the largest float weighted by
    0.001 m³/s over 100 s and 500 s averages to the largest float, not
    infinity).  Other steps keep plain float64 and its rounding: a
    subnormal ``Σ x · weight`` left by normal products that cancel, or a
    quotient that alone falls below the normal range, is not recomputed,
    and neither is a step with an entering NaN or infinite value or with
    products or their sum beyond the float range, so the judgements above
    stand.  An entering NaN gives NaN.  Without one, ``Σ x · weight`` adds
    the entering terms in the order of the pieces, so an entering infinite
    value gives its infinity, or NaN where infinities of both
    signs meet in that running sum: an infinite value of the other sign, a
    product of the other sign that overflows by itself, or finite products
    of the other sign added before it whose sum has already overflowed.
    Added after the infinity, finite products cannot overflow the sum.
    Weights summing beyond the float range give NaN, ∞/∞.  (∞ W at
    5e-324 m³/s over 0.25 s beside 1e306 W at 1 m³/s over 599.75 s gives
    ∞; beside -1e306 W, whose product alone overflows, ``inf + -inf`` =
    NaN.  ∞, -4e305 and -4e305 W at 5e-324, 1 and 1 m³/s over 0.25 s,
    299.75 s and 300 s give ∞, and the same pieces in the reverse order
    NaN.)
    Reading the values and weights is the exception: it runs under the
    caller's settings, so a NumPy error a value's ``__float__`` raises
    under them is that column's ``ValueError``, whether the column is read
    by its own rule or as a weight.
    """
    step = pieces["step [-]"].to_numpy()
    n = len(step)
    starts = np.flatnonzero(np.r_[True, step[1:] != step[:-1]]) if n else np.array([], dtype=int)
    counts = np.diff(np.r_[starts, n])
    ends = starts + counts - 1
    out = pieces.iloc[ends].drop(columns="step [-]").reset_index(drop=True)
    out["n_pieces [-]"] = counts
    split = counts > 1
    if not split.any():
        return out
    rows = np.flatnonzero(split)  # the split steps
    read = np.flatnonzero(np.repeat(split, counts))  # their pieces, the only ones read
    sizes = counts[rows]
    group = np.repeat(np.arange(len(rows)), sizes)  # split step of each read piece
    first = np.r_[0, np.cumsum(sizes)[:-1]]  # its first and last piece among the read ones
    last = first + sizes - 1
    dt = pieces["dt [s]"].to_numpy(dtype=float)[read]
    time = pieces["time [s]"].to_numpy()

    cache: dict = {}  # each column is read once, also when it weights several columns

    def floats(name: Any, how: str, about: Any) -> np.ndarray:
        if name not in cache:
            cache[name] = _read_floats(name, how, about)
        return cache[name]

    def _read_floats(name: Any, how: str, about: Any) -> np.ndarray:  # how and about are displayed on error only
        values = pieces[name].to_numpy()[read]
        if values.dtype.kind in "fiub":
            return values.astype(float)
        out = np.empty(len(read))
        for j, value in enumerate(values):
            if value is None or value is pd.NA:
                out[j] = np.nan
                continue
            try:
                out[j] = float(value)
            except Exception as err:
                raise ValueError(
                    f"column {_shown(name)} cannot be aggregated {how} {_shown(about)} in step {step[read[j]]}: the "
                    f"piece starting at {time[read[j]]} s holds {_value_text(value)}, which float() cannot read"
                ) from err
        return out

    def average(x: np.ndarray, a: Any, b: np.ndarray, enters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``Σ x·w / Σ w`` with weights ``w = a·b`` over the read pieces that ``enters`` marks, per split step,
        and the float64 ``Σ w``.  The entering factors are positive: piece widths, and flows that flow.

        Plain float64 arithmetic, in which an entering infinite value adds its infinity to ``Σ x·w`` also
        where its weight ``a·b`` rounds to 0, for the weight is positive.  An entering NaN makes the sum NaN.
        Without one, ``np.bincount`` adds the terms in the order of the pieces, so the sum is NaN where
        infinities of both signs meet in that order: beside an
        infinite value or an overflowing product of the other sign, or where finite products of the other sign
        overflow in their partial sum before the infinity is added.  Added after it, they keep the sum infinite.
        The exception is a step whose float64
        ``Σ x·w`` and ``Σ w`` are finite (so are its entering values, their products and the factors) and where
        either some product ``a·b``, or ``x·w`` of a nonzero ``x``, falls below the normal range (rounded to a
        subnormal or to 0), or only the quotient leaves the float range.  That step's average is computed
        exactly from the floats and rounded once (:func:`_exact_average`).  Every other step keeps plain
        float64 and its rounding: one with an entering NaN or infinite value or with a product or sum that leaves the
        float range, a subnormal ``Σ x·w`` left by normal products that cancel, or a quotient that alone falls
        below the normal range.
        """
        a = np.broadcast_to(a, x.shape)
        w = np.where(enters, a * b, 0.0)
        xw = np.multiply(x, w, out=np.zeros(len(x)), where=enters)
        infinite = enters & np.isinf(x)
        xw[infinite] = x[infinite]  # its weight is positive, also where a·b rounds to 0: ±∞, not ∞·0 = NaN
        num = np.bincount(group, xw)
        den = np.bincount(group, w)
        mean = num / den
        tiny = np.finfo(float).tiny
        lost = enters & ((w < tiny) | ((x != 0) & (np.abs(xw) < tiny)))
        redo = (
            np.logical_or.reduceat(enters, first)  # a step no piece enters divides 0 by 0, as its caller expects
            & np.isfinite(num)
            & np.isfinite(den)
            & (np.logical_or.reduceat(lost, first) | ~np.isfinite(mean))
        )
        for i in np.flatnonzero(redo):
            j = first[i] + np.flatnonzero(enters[first[i] : last[i] + 1])
            mean[i] = _exact_average(x[j], a[j], b[j])
        return mean, den

    for col in out.columns:
        if col == "n_pieces [-]":
            continue
        x = pieces[col].to_numpy()
        kind = x.dtype.kind
        rule = rules.get(col, "any" if kind == "b" else "mean" if kind in "fiu" else "last")
        if rule == "last":
            continue
        if rule == "first":
            vals = x[starts[rows]]
        elif rule == "ratio":
            vals = np.full(len(rows), np.nan)
        elif rule == "step_dt":
            vals = np.full(len(rows), float(dt_s))
        elif rule in ("any", "all"):
            func = np.logical_or if rule == "any" else np.logical_and
            vals = func.reduceat(x[read].astype(bool), first)
        else:
            xf = floats(col, "by its rule", rule)
            flow = isinstance(rule, tuple) and rule[0] == "flow"
            q = floats(rule[1], "as the flow weight of", col) if flow else None
            finite = np.logical_and.reduceat(np.isfinite(xf), first)
            # values and weights are read above, under the caller's NumPy settings: an error a device's value
            # raises when read is that value's.  The arithmetic may leave the float range either way or meet
            # infinite pieces; the checks here judge its results, so those settings do not stop it
            with np.errstate(all="ignore"):
                if rule == "sum":
                    vals, how = np.bincount(group, xf), "sum"
                elif q is not None:
                    # a zero, negative or missing flow carries no weight; a positive one does, however small
                    flows = (q > 0) & (dt > 0)
                    mean, den = average(xf, q, dt, flows)
                    something = np.logical_or.reduceat(flows, first)
                    # only the pieces that flow enter the average; a step without flow keeps its last piece
                    finite = np.logical_and.reduceat(~flows | (np.isfinite(xf) & np.isfinite(q)), first) & something
                    spread = np.flatnonzero(finite & ~np.isfinite(den))
                    if len(spread):  # a finite numerator over an infinite total weight would give 0
                        i = spread[0]
                        raise ValueError(
                            f"column {_shown(col)} cannot be aggregated by its rule {_shown(rule)} in step "
                            f"{step[starts[rows[i]]]}: the weights {_shown(rule[1])} · dt of its finite pieces sum "
                            "beyond the float range"
                        )
                    vals, how = np.where(something, mean, xf[last]), "flow-weighted average"
                elif rule == "mean":
                    vals, how = xf[first], "time average"
                    differ = np.maximum.reduceat(xf, first) != np.minimum.reduceat(xf, first)
                    if differ.any():
                        vals = np.where(differ, average(xf, 1.0, dt, differ[group])[0], vals)
                else:
                    raise ValueError(f"unknown aggregation rule {_shown(rule)} for column {_shown(col)}")
            if _is_power_column(col):
                overflow = np.flatnonzero(finite & ~np.isfinite(vals))
                if len(overflow):
                    i = overflow[0]
                    raise ValueError(
                        f"result column {_shown(col)} is {vals[i]} in step {step[starts[rows[i]]]}: the {how} of its "
                        "finite pieces exceeds the float range"
                    )
        vals = np.asarray(vals)
        column = out[col].to_numpy().copy()
        if column.dtype.kind in "iub" and column.dtype.kind != vals.dtype.kind:
            column = column.astype(vals.dtype)
        elif column.dtype.kind == "f" == vals.dtype.kind and column.dtype.itemsize < vals.dtype.itemsize:
            column = column.astype(vals.dtype)  # float16 or float32 holds the float64 aggregate unrounded
        column[rows] = vals
        out[col] = column
    return out


def _exact_average(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """``Σ x·a·b / Σ a·b`` of positive finite weight factors ``a``, ``b`` and finite values ``x``, computed
    exactly from the floats and rounded once to float64.

    The exact average lies between the values, so its rounding is finite.
    """
    weights = [Fraction(float(p)) * Fraction(float(q)) for p, q in zip(a, b, strict=True)]
    return float(sum(Fraction(float(v)) * w for v, w in zip(x, weights, strict=True)) / sum(weights))


def _shown(value: Any) -> str:
    """``repr(value)`` for a message, or the name of its type when ``repr`` fails (a failing ``__repr__``, an
    integer too long to display), so the message keeps the rest of what it says."""
    try:
        return repr(value)
    except Exception:
        return f"<{type(value).__name__} object that cannot be displayed>"


def _value_text(value: Any) -> str:
    """``repr(value)`` (cut at 60 characters) and its type, or the type alone when ``repr`` fails."""
    try:
        text = repr(value)
    except Exception:  # an integer too long to display, or a failing __repr__
        return f"a value of type {type(value).__name__} that cannot be displayed"
    return f"{text if len(text) <= 60 else text[:57] + '...'} ({type(value).__name__})"


POWER_UNIT = "[W]"
"""Unit at the end of the names of the power, heat, exergy and destruction columns that must stay finite
(``E_tot [W]``, also ``meter[W]``): :func:`_aggregate_pieces` checks their averages and sums,
:func:`_check_finite_ledger` the host's rows."""


def _is_power_column(name: Any) -> bool:
    """Whether ``name`` is a column name that ends in the unit ``[W]``; a name that is not a string is not."""
    return isinstance(name, str) and name.rstrip().endswith(POWER_UNIT)


def _check_finite_ledger(frame: pd.DataFrame, columns: _RunColumns, where: Callable[[int], str]) -> None:
    """Reject a run whose host power, heat, exergy or destruction columns [W] in ``frame`` are not finite.

    Why: every term a device reports is checked as finite where it is read,
    but a sum of finite terms (two devices of 1e308 W each in ``E_tot``) can
    still exceed the float range; the arithmetic is unchanged, so such a run
    is rejected instead of published with a converged solver.

    Checked: the host's columns whose name ends in ``[W]`` (with or without
    a space before it), those no subsystem reports (:class:`_RunColumns`
    ``result`` and ``exergy``, and the exergy the host copies from a
    subsystem's electricity, ``converted``), in every row of ``frame``: the run's piece
    rows, and its step rows, whose split rows hold totals recomputed from
    the aggregates (:meth:`StorageTankModel._finalize_steps`).  The host
    computes these columns as floats.  A subsystem's own result and exergy
    columns are its report, not the host's ledger, and are not read here;
    their averages and sums into split rows are checked where they are
    computed (:func:`_aggregate_pieces`).  A column whose name is not a
    string is not checked.  Columns in other units are not checked: they
    are NaN where they are undefined, namely the service temperature
    ``T_mix_w_out [°C]`` without draw, the collector temperatures
    (``T_stc [°C]``, ``T_stc_w_in [°C]``, ``T_stc_w_out [°C]``,
    ``T_stc_pump_w_out [°C]``) while the collector idles, and the
    efficiencies (``X_eff_sys [-]``, ``cop_grid [-]``, ``ex_eff_sys [-]``)
    where their denominator vanishes.

    Raises
    ------
    ValueError
        Naming the first offending column, its value and ``where(row)``
        (the step, and for a piece row the piece's start time).
    """
    device = {*columns.result, *columns.exergy, *(c for c, owner in columns.converted.items() if owner is not None)}
    host = [c for c in frame.columns if _is_power_column(c) and c not in device]
    values = frame[host].to_numpy(dtype=float)
    for j, col in enumerate(host):
        bad = np.flatnonzero(~np.isfinite(values[:, j]))
        if len(bad):
            raise ValueError(
                f"result column {col!r} is {values[bad[0], j]} in {where(int(bad[0]))}: "
                "a sum of finite terms exceeds the float range"
            )


class StorageTankModel:
    """Time-stepping driver shared by the dynamic tank models.

    Subclasses set, in ``__init__``: ``V_tank_full`` [m³], ``C_tank_wall``
    [J/K], ``UA_tank`` [W/K], ``tank_level_min``, ``tank_always_full``,
    ``prevent_simultaneous_flow``, ``dV_tank_w_in_refill``,
    ``tank_level_lower_bound``, ``tank_level_upper_bound``, ``T_mix_w_out_K``
    and ``dV_mix_w_out_max``; implement :meth:`_control`,
    :meth:`_source_columns`, :meth:`_mains_K`, :meth:`_source_windows`,
    :meth:`_temperatures_K`, :meth:`_configured_subsystems`,
    :meth:`_postprocess` and :meth:`_ratio_columns`; and list their own
    result columns in ``_SOURCE_COLUMNS``, ``_LEDGER_COLUMNS`` and
    ``_AUGMENT_COLUMNS`` (reserved: a subsystem reporting one of them is
    rejected).

    Each piece row is built from one accepted :class:`TankStepState`; every
    registered subsystem's ``step`` and ``assemble_results`` run exactly once
    per piece, the exergy columns are computed once from the run's pieces,
    and each step row aggregates its pieces (:func:`_aggregate_pieces`).
    The devices are compiled from the model's public attributes at every
    :meth:`validate_configuration` (construction, every dynamic run and every
    steady snapshot) into ``_subsystems``; nothing is kept from an earlier
    call except the read-only results of the last successful run.
    """

    _progress_desc: str = "Tank simulating"
    _SOURCE_COLUMNS: tuple[str, ...] = ()
    _LEDGER_COLUMNS: tuple[str, ...] = ()
    _AUGMENT_COLUMNS: tuple[str, ...] = ()
    _AGGREGATION: dict = {}  # noqa: RUF012 - read-only class constant
    _RATIO_COLUMNS: tuple[str, ...] = ()
    """Ratio columns (efficiencies) recomputed from the rates of every row (aggregation ``"ratio"``)."""
    _STEP_TOTAL_COLUMNS: tuple[str, ...] = ()
    """Sums of other columns that :meth:`_system_totals` recomputes on every row (linear, so exact on split rows)."""
    _SUBSYSTEM_DESTRUCTION_COLUMN: str | None = None
    """Column that receives the sum of the subsystems' declared destructions (``None``: not published)."""
    _subsystems: dict
    """Devices compiled from the public configuration by the last :meth:`validate_configuration`."""
    _subsystem_types: dict
    """``{name: own class}`` of ``_subsystems``, looked up once by the same call (:func:`_identified_type`)."""
    site: Any = None
    """:class:`~enex_analysis.solar_site.Site` of the run; required when the model evaluates a solar collector
    or PV array (read at every run, see :mod:`enex_analysis.solar_site`)."""
    start_time: Any = None
    """Local standard time of simulation second 0; required with ``site`` (read at every run)."""
    pieces: pd.DataFrame | None = None
    """Read-only diagnostic: the piece rows (column ``step [-]``) of the last successful
    ``analyze_dynamic`` run, a copy assigned only after the whole run succeeded.
    Nothing takes it back as input; changing it changes no later result."""
    dt: float | None = None
    """Step width of the last successful dynamic run [s]."""

    # -- configuration -----------------------------------------------------

    _RESULTS: tuple[str, ...] = ("pieces", "time", "dt", "w_use_frac")
    """The results a dynamic run publishes together, in this order."""

    def __setattr__(self, name: str, value: Any) -> None:
        """Set attribute ``name``, unless it is a setting and the model refuses it (:func:`_refuse_setting`).

        The name is taken as its plain ``str`` text (``str.__str__``), so a
        ``str`` subclass's own methods cannot make a setting look private.
        """
        name = str.__str__(name)
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        token = object()
        try:
            _refuse_setting(self, name, token)
            object.__setattr__(self, name, value)
        finally:
            if token in _SETTING:  # operators only (_SETTING)
                del _SETTING[token]

    def __delattr__(self, name: str) -> None:
        """Delete attribute ``name``, unless it is a setting and the model refuses it (:func:`_refuse_setting`).

        The name is taken as its plain ``str`` text, as in :meth:`__setattr__`.
        """
        name = str.__str__(name)
        if name.startswith("_"):
            object.__delattr__(self, name)
            return
        token = object()
        try:
            _refuse_setting(self, name, token)
            object.__delattr__(self, name)
        finally:
            if token in _SETTING:  # operators only (_SETTING)
                del _SETTING[token]

    @property
    def C_tank(self) -> float:
        """Total heat capacity of the full tank ``C_wall + ρ c V_full`` [J/K]."""
        return self.C_tank_wall + RHO_C_W * self.V_tank_full

    def tank_properties(self) -> TankProperties:
        """Current tank description (validated)."""
        return TankProperties(self.V_tank_full, self.C_tank_wall, self.UA_tank, self.tank_level_min)

    def refill_policy(self) -> RefillPolicy:
        """Current makeup policy (validated; raises ValueError when inconsistent)."""
        return RefillPolicy(
            tank_always_full=self.tank_always_full,
            prevent_simultaneous_flow=self.prevent_simultaneous_flow,
            dV_refill=self.dV_tank_w_in_refill,
            level_lower=self.tank_level_lower_bound,
            level_upper=self.tank_level_upper_bound,
            level_min=self.tank_level_min,
        )

    def validate_configuration(self) -> None:
        """Check the live configuration of the model and compile its devices.

        First every number of :meth:`_number_fields` is checked as given and
        stored as a Python float (:func:`store_real_numbers`), so every later
        check and every computation of the run reads the float.  Then the
        tank description, makeup policy, component temperatures
        (:meth:`validate_temperatures`), the service flow, the heat-source
        operating windows (``on_schedule``), the model's own parameters
        (:meth:`_validate_parameters`, e.g. heater power, combustion
        efficiency, PV and battery ratings) and the devices
        (:meth:`_build_subsystems`: collector ratings and operating window,
        lamp switching, subsystem names and kinds).  Called at construction and again at every
        dynamic run and steady snapshot, so a value changed after
        construction is checked, and used, from the next call on.

        The check does not let code it runs change what it checks.  It
        claims the model for this thread (:func:`_claim_model`), so it cannot
        start while the model is claimed in any thread, while a setting of the
        model is being set, or while a model in this thread checks or runs;
        until it ends, no other thread can check or run the model or set or
        delete its public attributes.  While it runs, no other model can be
        checked or run in this thread and no collector adapter can be checked
        or placed other than by this check (:func:`_refuse_during_model_work`).
        From its start to its end, this thread cannot set or delete a public
        attribute of the model either (:func:`_refuse_setting`): a number's
        conversion or a device's method that sets one fails the check, and
        code that letting go of a replaced number runs (a finalizer) is
        refused, instead of leaving the run a value it did not check.  Its
        own write of a number's float goes to the attribute or slot itself,
        so no code of the model runs; a number the model's class defines as
        a property must give a Python float: one that does is not written
        back, and one that does not is given the float through its own
        setter, which runs with the settings frozen
        (:func:`_write_own_number`).  A dynamic run and a steady snapshot
        check the model with this method, a subclass's override included,
        within their own claim (:meth:`_checked_within`), which freezes the
        settings from its start, the override's code included; an override
        that never calls this base check has it run after it there, and one
        that catches its error does not keep the work from raising it.  The
        claim is kept outside the model, so taking and ending it runs no
        code of the model (its attribute lookup included), and it takes no
        lock: code Python runs between its steps (a finalizer, a profile or
        audit hook) holds up no other thread, and a hook that raises there
        leaves the model unclaimed (:data:`_CLAIMED`).  The base check is the
        class's own and checks the model its claim holds: a subclass cannot
        replace it other than by overriding this method.  Within a run or
        snapshot it takes the work's turn only when the model's own check
        calls it (the override, directly or through ``super()``, a parent's
        override, a decorator that stores ``__wrapped__`` or a
        :class:`functools.partialmethod`, :func:`_take_own_check`), so code
        a hook, a callback, a helper function, a function defined inside the
        override or another closure or wrapper object of the same code runs
        cannot take it before the override reads the settings.
        Effects: replaces the numbers of :meth:`_number_fields` by their
        Python floats (one the model's class defines as a property only
        through its setter, when it does not give a float), and a UV lamp's number that is not a plain Python
        ``float`` or ``int`` by its float (:func:`store_real_numbers`; a
        collector, PV array or battery is checked on the model's own copy
        and left as it is), and,
        when every check passes, sets ``_subsystems`` to the devices
        compiled from the current public attributes and ``_subsystem_types``
        to their own classes (:func:`_identified_type`).  A failed build of
        the devices sets every collector adapter it checked back to its
        checked copy, given start time and placement from before the build
        (:meth:`_build_subsystems`).  Nothing else is put back when a later
        check fails: a rejected configuration may leave numbers
        it had already accepted converted in place to ``float(value)`` (the
        same value for every NumPy or Python float and for integers up to
        2**53; :func:`store_real_numbers`), and a lamp adapter's
        switching schedule rebuilt from the lamp's current values
        (:meth:`UVLampAdapter.check_ratings`); every run validates again.

        The clock is checked in this order (:meth:`_check_clock`, then the
        devices): a ``site`` that is neither ``None`` nor a
        :class:`~enex_analysis.solar_site.Site` is a ``TypeError``; then a
        ``start_time`` that is not local standard midnight, or is
        timezone-aware while ``site`` is ``None``, is a ``ValueError``; only
        then does a device that needs the sun (a collector or PV array)
        report a ``site`` or ``start_time`` that is ``None``
        (:class:`~enex_analysis.solar_site.MissingSolarClockError`).

        Raises
        ------
        ValueError
            For a number that is not a real number (``bool``, ``str``,
            ``None``, complex, NumPy time spans; the message names it), any
            value outside its documented range, or a ``start_time`` the
            clock order above rejects.
        TypeError
            For a ``site`` that is neither ``None`` nor a
            :class:`~enex_analysis.solar_site.Site`, a device that
            implements no supported interface, or a device given behind a
            live weak proxy whose object cannot be established
            (:func:`_identified_type`), whatever ``step`` it has.  Also for
            an object that is not a model itself given as ``self`` (a weak
            proxy, as in ``ElectricBoiler.validate_configuration(proxy)``;
            ``proxy.validate_configuration()`` reaches the model and checks
            it), and for a number the model's class defines as a property
            that gives anything but a Python ``float`` also after its setter
            was given the float (:func:`_write_own_number`), or for a model
            whose class or a class along its MRO holds an attribute under a
            name that is not a plain ``str``: the check reads the class
            without running that name's code
            (:func:`~enex_analysis.solar_site._namespace`), though Python's
            own attribute lookups on the model before it (an assignment in
            the constructor, a method call) may compare a name the model
            uses with it, as on any object.
        MissingSolarClockError
            A ``TypeError``: for a device that needs the sun while ``site``
            or ``start_time`` is ``None``, after the ``start_time`` checks
            (so an aware ``start_time`` without ``site`` is the
            ``ValueError``).
        RuntimeError
            If the model is claimed (in any thread), one of its settings is
            being set, or a model in this thread is checking its
            configuration or running (:func:`_claim_model`); for a
            number set while the numbers were converted
            (:func:`store_real_numbers`); or from code the check ran that set
            a setting (:func:`_refuse_setting`) or checked or placed a
            collector adapter (:func:`_refuse_during_model_work`); within a
            run or snapshot, if code other than the model's own check calls
            it (:func:`_take_own_check`).
        """
        claim = _take_own_check(self, sys._getframe())
        if claim is not None:  # a run's or snapshot's check: within its claim
            StorageTankModel._check_claimed(self, claim)
            return
        claim = _new_claim(self, "checks its configuration")
        try:
            _claim_model(claim)
            claim.check = "due"  # admitted: its own check may start
            StorageTankModel._check_claimed(self, claim)
        finally:
            if (claim.key, claim) in _CLAIMED_ENTRIES:  # operators only, one look (_CLAIMED)
                del _CLAIMED[claim.key]

    @staticmethod
    def _checked_within(claim: _Claim, *, running: bool = False) -> None:
        """Take ``claim`` (a run's or snapshot's, :func:`_new_claim`) and check its model with :meth:`validate_configuration`.

        The claim holds from here until the caller that made it ends it in
        its ``finally`` (:data:`_CLAIMED`), so nothing can start between the
        check and what follows, and the settings are frozen from here, so a
        value an override has approved stays as it was.  The check is the
        model's own ``validate_configuration``, a subclass's override
        included; the work goes on only once the base check has passed: if
        the override never reached it, the base check runs after it, and if
        it failed, its error is raised, also when the override caught it.
        So the work always uses settings the base check passed and devices
        it built.  A dynamic run passes ``running``: it marks itself running
        in this thread from here (``_MODEL_WORK.running``, recorded in
        ``claim.running``; the caller ends the mark), so the override's own
        code is code the run calls and cannot check or run a model or check
        or place a collector adapter (:func:`_claim_model`,
        :func:`_refuse_during_model_work`), before or after the base check.
        Called as ``StorageTankModel._checked_within``, never through the
        model, so a subclass method of that name is never called.  The
        caller makes the claim of the model itself: for a weak proxy given
        as ``self`` (``ElectricBoiler.analyze_steady(proxy, ...)``), of the
        model it refers to (:func:`_own_object`), which is claimed, marked
        and checked.

        Raises
        ------
        RuntimeError
            As :func:`_claim_model`, or if the base check did not pass.
        """
        model, work = claim.model, claim.work
        _claim_model(claim)
        if running:
            claim.running = True
            _MODEL_WORK.running = model
        claim.check = "waiting"  # admitted (and marked running): the model's next check here takes the turn
        model.validate_configuration()
        if claim.check == "waiting":  # an override that never reached the base check
            claim.check = "due"
            StorageTankModel._check_claimed(model, claim)
        if claim.failure is not None:  # the base check failed and an override went on
            raise claim.failure
        if claim.check != "checked":
            raise RuntimeError(f"{tdma._type_name(type(model))} was not checked before it {work}: check it again")

    def _check_claimed(self, claim: _Claim) -> None:
        """The base check of :meth:`validate_configuration`, on the model ``claim`` holds (:func:`_claim_model`).

        Called as ``StorageTankModel._check_claimed``, never through the
        model, so a subclass cannot replace it; ``claim`` must hold ``self``
        (:func:`_start_check`), so a claim of one model cannot pass another.
        The model stores its numbers' floats with its own write
        (:func:`_write_own_number`: an attribute or slot directly, a
        property through its setter only when it does not give a float).  The claim records the outcome: ``"checked"``
        once the devices are built, else ``"failed"`` with the error.
        """
        work = _start_check(claim, self)
        try:
            _MODEL_WORK.checking = self
            store_real_numbers(
                self,
                self._number_fields(),
                optional=("dV_tank_w_in_refill",),
                write=_write_own_number,
            )
            self.tank_properties()
            self.refill_policy()
            self.validate_temperatures()
            if not (math.isfinite(self.dV_mix_w_out_max) and self.dV_mix_w_out_max >= 0):
                raise ValueError(f"dV_mix_w_out_max must be finite and >= 0, got {self.dV_mix_w_out_max}")
            check_hour_windows("on_schedule", self._source_windows())
            self._check_clock()
            self._validate_parameters()
            self._subsystems, self._subsystem_types = self._build_subsystems()
            claim.check = "checked"
        except BaseException as exc:
            claim.check, claim.failure = "failed", exc
            raise
        finally:
            _MODEL_WORK.checking = None
            claim.work = work

    def _check_clock(self) -> None:
        """A given ``site`` must be a Site and a given ``start_time`` local standard midnight, with or without a device
        that needs the sun.

        The rules hold for every model that takes them
        (:func:`~enex_analysis.solar_site.local_midnight`), so the values have
        one meaning everywhere: ``start_time`` is read at the ``utc_offset_h``
        of ``site`` when the model has one, else as a naive local standard
        time.  ``None`` is not checked here; a device that needs the sun reports
        it missing (:meth:`_solar_clock`).

        Raises
        ------
        TypeError
            If ``site`` is neither ``None`` nor of a type that is
            :class:`~enex_analysis.solar_site.Site` or a subclass of it (a
            :func:`weakref.proxy` to a ``Site`` is not one), checked before
            ``start_time`` is read.
        ValueError
            If ``start_time`` is not local standard midnight, or is
            timezone-aware while ``site`` is ``None``.
        """
        site = getattr(self, "site", None)
        if site is not None:
            _check_site(site)
        start_time = getattr(self, "start_time", None)
        if start_time is None:
            return
        local_midnight(start_time, site.utc_offset_h if site is not None else None)

    def _number_fields(self) -> dict[str, str]:
        """``{attribute: name in messages}`` of the model's numbers checked and stored as floats.

        The tank description, makeup band and service flow; subclasses add
        their ratings, efficiencies, capacities, temperatures and thermostat
        bounds.  ``dV_tank_w_in_refill`` may be ``None``.
        """
        return {
            "V_tank_full": "V_tank_full",
            "C_tank_wall": "C_tank_wall",
            "UA_tank": "UA_tank",
            "dV_mix_w_out_max": "dV_mix_w_out_max",
            "dV_tank_w_in_refill": "dV_tank_w_in_refill",
            "tank_level_lower_bound": "tank_level_lower_bound",
            "tank_level_upper_bound": "tank_level_upper_bound",
            "tank_level_min": "tank_level_min",
        }

    def _validate_parameters(self) -> None:
        """Check the model's own non-temperature parameters (subclass hook; raises ValueError)."""

    def _configured_subsystems(self) -> dict:
        """``{name: device}`` from the model's public attributes (subclass hook; default none).

        A device is a TMHP collector or UV lamp, an adapter of this module or
        any object following :class:`Subsystem`.
        """
        return {}

    def _build_subsystems(self) -> tuple[dict, dict]:
        """Adapt, check and register the configured devices (see :meth:`_configured_subsystems`), last in the check.

        Result: the devices ``{name: device}`` and their own classes
        ``{name: class}``, each looked up once (:func:`_identified_object`)
        and used for every later decision of this build and of the run.

        A raw TMHP collector or lamp is wrapped anew, so its current ratings
        apply; an adapter of this module re-checks the ratings of the device
        it wraps (``check_ratings``); the model checks a collector adapter's
        ratings and places its collector itself, from one read of its
        ``collector`` under the entry's own key, whatever an override of
        ``check_ratings`` does (:func:`_check_and_place_given_collector`).
        An adapter is known by its own class, also behind a live weak proxy
        (:func:`_own_object`).  Before the model checks a collector adapter,
        it takes the adapter's checked copy, given start time and placement;
        no other code can check or place an adapter while the model checks
        its configuration (:func:`_refuse_during_model_work`), so that is
        the adapter's state from before the check.  Once every device has
        passed and the names are registered, the model's results are set
        on the collector adapters.  If anything fails, every collector adapter taken in
        this build, also the one whose check failed, is set back to its
        three from before the build (for an adapter given twice, from
        before its first check), after the failure's message is made and
        the objects of the build are let go of (:func:`_set_collector_states`).

        Raises
        ------
        ValueError
            For invalid ratings (the message names the subsystem), a reserved
            name or two devices of the same kind (:func:`register_subsystems`).
        TypeError
            For an object that implements no device interface, a raw
            collector that is not TMHP's ``SolarThermalCollector`` itself, or
            a value whose class cannot be looked up
            (:func:`adapt_subsystem`); for a collector adapter whose
            collector is not TMHP's class itself, named by the entry's key;
            or for a live weak proxy whose referent's own class cannot be
            established (:func:`_identified_type`).
        RuntimeError
            From code the build ran that set a setting of the model, checked
            or placed a collector adapter or checked a model
            (:func:`_refuse_setting`, :func:`_refuse_during_model_work`,
            :func:`_claim_model`).
        """
        built: dict = {}
        types: dict = {}
        taken: list[tuple[Any, tuple[Any, Any, Any]]] = []  # (adapter, its three before its check), in check order
        results: list[tuple[Any, tuple[Any, Any, Any]]] = []  # (adapter, the model's three)
        try:
            for name, device in self._configured_subsystems().items():
                label = subsystem_label(name)
                try:
                    sub = adapt_subsystem(device, name=label)
                    itself = _identified_object(sub, label)
                    own = type(itself)
                    if issubclass(own, _SolarCollectorAdapter):
                        taken.append((itself, (itself._checked, itself._given_start_time, itself._placed)))
                        clock = partial(self._solar_clock, f"{label} (a solar collector)")
                        results.append((itself, _check_and_place_given_collector(itself, label, clock)))
                    elif issubclass(own, UVLampAdapter):
                        sub.check_ratings()
                except ValueError as err:  # the label added, the cause kept (a setting a conversion set)
                    raise ValueError(f"{label}: {err}") from err.__cause__
                built[name] = sub
                types[name] = own
            registered = _register(built, lambda name, sub: types[name])
        except BaseException:
            # Each adapter's three from before its first check in this build (an adapter given twice was checked
            # twice), set back once the message is made and the build's other objects are let go of, so code
            # that either runs (an error's __str__, a finalizer) comes before.
            # (A comprehension: a loop variable would hold the last adapter's objects past the set.)
            earliest = {id(adapter): (adapter, before) for adapter, before in reversed(taken)}
            taken.clear()
            results.clear()
            _set_collector_states(list(earliest.values()))
            raise
        del taken  # the adapters' earlier objects are let go of before their new state is set
        _set_collector_states(results)
        return registered, types

    def _solar_clock(self, what: str) -> SolarClock:
        """The model's ``site`` and ``start_time``, checked, for ``what`` (a device that needs the sun).

        Raises
        ------
        MissingSolarClockError
            If ``site`` or ``start_time`` is ``None``.
        TypeError
            If ``site`` is not a :class:`~enex_analysis.solar_site.Site`.
        ValueError
            If ``start_time`` is not a calendar time.
        """
        return SolarClock.require(getattr(self, "site", None), getattr(self, "start_time", None), what)

    def _beam_logs(self) -> list[BeamLog]:
        """The dropped-beam logs of the run's solar devices (subclasses add their own)."""
        return [
            sub.beam_log
            for name, sub in self._subsystems.items()
            if issubclass(self._subsystem_types[name], _SolarCollectorAdapter)
        ]

    @staticmethod
    def _check_steady_inputs(T_tank_w: float, T0: float, Q_heat_target: float) -> tuple[float, float, float]:
        """Reject a steady snapshot at a non-physical state.

        Result: ``(T_tank_w, T0, Q_heat_target)`` as Python floats, which the
        snapshot uses instead of the arguments.

        Raises
        ------
        ValueError
            If ``T_tank_w`` or ``T0`` [°C] is not finite and above 0 K, or
            ``Q_heat_target`` [W] is not finite.
        """
        values = []
        for name, T in (("T_tank_w", T_tank_w), ("T0", T0)):
            T = real_number(name, T)
            if not (math.isfinite(T) and cu.C2K(T) > 0):
                raise ValueError(f"{name} must be finite and above 0 K (-273.15 °C), got {T} °C")
            values.append(T)
        Q = real_number("Q_heat_target", Q_heat_target)
        if not math.isfinite(Q):
            raise ValueError(f"Q_heat_target must be finite, got {Q_heat_target} W")
        return values[0], values[1], Q

    def validate_temperatures(self) -> None:
        """Check the component temperatures of :meth:`_temperatures_K` and the thermostat band.

        Part of :meth:`validate_configuration`, so a temperature changed after
        construction is checked too, at every dynamic run and steady snapshot.
        Public on its own: every number it compares is checked as given and
        compared as its Python float (:func:`real_number`), so it agrees with
        :meth:`validate_configuration` even before the numbers are stored.

        Raises
        ------
        ValueError
            If a temperature is not a real number, not finite or not above 0 K, the lower
            thermostat bound lies above the upper one, or the makeup inlet is
            colder than the valve bypass while the valve can mix
            (:func:`check_makeup_against_bypass`).
        """
        for name, T_K in self._temperatures_K().items():
            T_K = real_number(name, T_K)
            if not (math.isfinite(T_K) and T_K > 0):
                raise ValueError(f"{name} must be finite and above 0 K (-273.15 °C), got {T_K} K")
        lower = real_number("T_tank_w_lower_bound", self.T_tank_w_lower_bound)
        upper = real_number("T_tank_w_upper_bound", self.T_tank_w_upper_bound)
        if not lower <= upper:
            raise ValueError(f"T_tank_w_lower_bound ({lower} °C) must not exceed T_tank_w_upper_bound ({upper} °C)")
        T_sup_K, T_makeup_K = self._mains_K()
        check_makeup_against_bypass(T_sup_K, T_makeup_K, self.T_mix_w_out_K)

    def _host_columns(self) -> frozenset[str]:
        """Every result column the host model writes itself (reserved for it)."""
        names = set(CORE_ROW_COLUMNS) | set(CORE_EXERGY_COLUMNS)
        names |= set(self._SOURCE_COLUMNS) | set(self._LEDGER_COLUMNS) | set(self._AUGMENT_COLUMNS)
        for name in self._subsystems:
            names |= set(subsystem_columns(name))
        return frozenset(names)

    def _declare_columns(self) -> _RunColumns:
        """Column owners known at run start, from the configured device types.

        Result: a fresh :class:`_RunColumns` with the result columns of the
        built-in devices (:func:`_declared_columns`, which each of them must
        report in every piece) and the exergy columns the host will derive
        from the host's and their electricity.  Custom devices add their
        columns during the run.
        """
        cols = _RunColumns()
        for name, sub in self._subsystems.items():
            declared = _declared_columns(sub, self._subsystem_types[name])
            if declared:
                cols.result.update(dict.fromkeys(declared, name))
                cols.reported[name] = frozenset(declared)
        for col in ELECTRICITY_COLUMNS:
            if col in self._SOURCE_COLUMNS:
                cols.converted["X_" + col[2:]] = None
            elif col in cols.result:
                cols.converted["X_" + col[2:]] = cols.result[col]
        return cols

    def _aggregation_rules(self, columns: _RunColumns, reported: Any = None) -> dict:
        """Aggregation rules of the core, the model and its subsystems (see :func:`_aggregate_pieces`).

        A subsystem's ``aggregation`` may only set rules for its own columns.
        ``reported`` (the run's piece columns), when given, also checks that
        every ``("flow", weight)`` rule of a subsystem weights by a reported column.

        Raises
        ------
        ValueError
            If a subsystem sets the rule of a host column, of a column another
            subsystem reports (result or exergy column, or an exergy column the
            host converted from another owner's electricity, as far as known
            in the run), or of a column another subsystem also sets; or if
            it weights one of its reported columns by a column nobody reported,
            or (``reported`` given) sets the rule of an exergy column the host
            copies from its electricity (:func:`_copied_exergy`; the copy
            follows the electricity column in every row).

        With ``reported`` given, a ``("flow", weight)`` rule of a reported
        column whose weight is such a copy weights by the electricity column
        instead: the two hold the same values, and the electricity column is
        read once.  The rules of columns nobody reported are not used and are
        left as they are, whatever their weight.
        """
        rules = dict(CORE_AGGREGATION)
        rules.update(self._AGGREGATION)
        rules.update(dict.fromkeys(self._RATIO_COLUMNS, "ratio"))
        converted = columns.converted
        host = self._host_columns() | set(rules) | {c for c, owner in converted.items() if owner is None}
        owners = {
            **columns.result,
            **{c: owner for c, owner in converted.items() if owner is not None},
            **columns.exergy,
        }
        copies = _copied_exergy(columns) if reported is not None else {}
        setter: dict[str, str] = {}
        for name, sub in self._subsystems.items():
            sub_rules = getattr(sub, "aggregation", None) or {}
            for col, rule in sub_rules.items():
                if col in host:
                    raise ValueError(
                        f"subsystem {_shown(name)} sets the aggregation of the host column {_shown(col)}; "
                        "a subsystem may only set rules for its own columns"
                    )
                other = setter.get(col) or owners.get(col)
                if other is not None and other != name:
                    raise ValueError(
                        f"subsystem {_shown(name)} sets the aggregation of column {_shown(col)}, which belongs to "
                        f"subsystem {_shown(other)}; a subsystem may only set rules for its own columns"
                    )
                if col in copies:
                    raise ValueError(
                        f"subsystem {_shown(name)} sets the aggregation of {_shown(col)}, which the host copies "
                        f"from {_shown(copies[col])} in every row; set the rule of {_shown(copies[col])}"
                    )
                setter[col] = name
                weight = rule[1] if isinstance(rule, tuple) and rule[:1] == ("flow",) else None
                if reported is None or col not in reported or weight is None:
                    continue
                # hashability is asked first: a set is found among the reported columns when they hold the
                # frozenset of its elements, yet cannot be looked up as a key
                if not _hashable(weight):
                    why = f"{_shown(weight)}, which cannot name a column: it cannot be hashed"
                elif weight not in reported:
                    why = f"the column {_shown(weight)}, which no device reported in this run"
                else:
                    continue
                raise ValueError(f"subsystem {_shown(name)} weights its column {_shown(col)} by {why}")
            rules.update(sub_rules)
        rules.update(dict.fromkeys(copies, "last"))  # not read: _steps copies the aggregated electricity
        if reported is None:
            return rules
        # a copy holds its electricity's values: a weight naming the copy reads the electricity column, once.
        # Only the rules of reported columns are used; the others are left as they are, whatever their weight
        return {
            col: ("flow", copies[rule[1]]) if col in reported and _names_copy(rule, copies) else rule
            for col, rule in rules.items()
        }

    def _electricity_exergy(self, df: pd.DataFrame, columns: _RunColumns) -> pd.DataFrame:
        """:func:`_electricity_to_exergy` with ownership of the columns it creates.

        Each ``X_x [W]`` derived from an electricity column ``E_x [W]`` belongs
        to the owner of ``E_x`` (a subsystem from the run's result columns, or
        the host).  Effects: converts in place and records the owners in
        ``columns.converted`` for :meth:`_subsystem_exergy` and :meth:`_aggregation_rules`.

        Raises
        ------
        ValueError
            If a subsystem reported a result column that the conversion
            would overwrite (e.g. ``X_uv [W]`` next to a UV lamp's ``E_uv [W]``).
        """
        result_owners = columns.result
        converted: dict[str, str | None] = {}
        for col in ELECTRICITY_COLUMNS:
            if col not in df.columns:
                continue
            target = "X_" + col[2:]
            if target in result_owners:
                source = result_owners.get(col)
                raise ValueError(
                    f"subsystem {result_owners[target]!r} reports the result column {target!r}, which the host "
                    f"derives from {col!r} of {'the host' if source is None else f'subsystem {source!r}'}; "
                    "give the column its own name"
                )
            converted[target] = result_owners.get(col)
        columns.converted = converted
        return _electricity_to_exergy(df)

    def _subsystem_exergy(
        self, df: pd.DataFrame, T0_K: pd.Series, columns: _RunColumns
    ) -> tuple[pd.Series, pd.Series, pd.Series]:
        """:func:`_aggregate_subsystem_exergy` with the host's reserved columns and the run's column owners.

        Result: ``(X_tot_add, X_in_tank_add, X_out_tank_add)``.  Effects: a
        model with :attr:`_SUBSYSTEM_DESTRUCTION_COLUMN` gets the sum of the
        subsystems' declared destructions in that column of ``df``.
        """
        tot, xin, xout, xc = _aggregate_subsystem_exergy(df, self._subsystems, T0_K, self._host_columns(), columns)
        if self._SUBSYSTEM_DESTRUCTION_COLUMN is not None:
            df[self._SUBSYSTEM_DESTRUCTION_COLUMN] = xc
        return tot, xin, xout

    # -- hooks --------------------------------------------------------------

    def _control(self, ctx: StepContext, is_on_prev: bool) -> tuple[bool, float, float | None]:
        """Return ``(is_on, Q_capacity [W], T_cutoff_K)`` for the piece (subclass hook)."""
        raise NotImplementedError

    def _source_columns(self, ctx: StepContext, is_on: bool, Q_delivered: float) -> dict:
        """Heat-source result columns, including ``E_tot [W]`` of the source (subclass hook)."""
        raise NotImplementedError

    def _mains_K(self) -> tuple[float, float]:
        """Default ``(T_supply_K, T_makeup_K)`` when no supply schedule is given (subclass hook)."""
        raise NotImplementedError

    def _source_windows(self) -> list[tuple[float, float]]:
        """Hour windows in which the heat source may run (subclass hook; default always)."""
        return [(0.0, 24.0)]

    def _temperatures_K(self) -> dict[str, float]:
        """Component temperatures [K] checked by :meth:`validate_temperatures` (subclass hook)."""
        return {}

    def _augment_results(self, row: dict, ctx: StepContext, state: TankStepState) -> dict:
        """Post-solve hook for model-level columns of a piece (e.g. electricity routing)."""
        return row

    def _reset_run_state(self) -> None:
        """Reset run-local state of the model and its devices before a run."""

    def _postprocess(self, df: pd.DataFrame, columns: _RunColumns, *, snapshot: bool = False) -> pd.DataFrame:
        """Exergy columns of the run's piece rows, or of a steady snapshot row (subclass hook)."""
        raise NotImplementedError

    def _ratio_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Recompute ratio columns (efficiencies) from the rate columns, in place (subclass hook)."""
        return df

    def _system_totals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Recompute the :attr:`_STEP_TOTAL_COLUMNS` (linear sums of other columns), in place (subclass hook)."""
        return df

    def _finalize_steps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Linear totals and ratios of aggregated rows from their own columns (in place).

        This is what a split row needs after :func:`_aggregate_pieces`: its
        integrated columns are kept, sums of them and ratios are recomputed.
        """
        return self._ratio_columns(self._system_totals(df))

    def _steady_exergy_blocker(self) -> str | None:
        """Why a steady snapshot has no exergy columns, or ``None`` when it has them."""
        if self._subsystems:
            return f"subsystems {sorted(self._subsystems)} have no state in a steady snapshot"
        return None

    def _steady_result(self, result: dict, return_dict: bool) -> dict | pd.DataFrame:
        """A steady snapshot with its exergy columns, when they are defined.

        Result: ``result`` followed by the exergy columns of
        :meth:`_postprocess` (``Xst_tank = 0``: a snapshot has no start
        state) and the ratios, as a dict or a one-row DataFrame.  A model
        whose devices exist only in dynamic runs
        (:meth:`_steady_exergy_blocker`) returns the snapshot without exergy
        columns; no value is invented for them.
        """
        frame = pd.DataFrame([result])
        if self._steady_exergy_blocker() is None:
            frame = self._ratio_columns(self._postprocess(frame, _RunColumns(), snapshot=True))
        if not return_dict:
            return frame
        return {**result, **{c: frame[c].tolist()[0] for c in frame.columns if c not in result}}

    def _thermostat(
        self,
        ctx: StepContext,
        is_on_prev: bool,
        windows: Sequence[tuple[float, float]],
        capacity: float,
    ) -> tuple[bool, float, float | None]:
        """Shared heat-source control: hysteresis thermostat within operating windows.

        Result: ``(is_on, offered capacity [W], cutoff [K])``.  The source is on
        when the thermostat (bounds ``T_tank_w_lower_bound``/``T_tank_w_upper_bound``
        [°C]) asks for heat and the piece lies inside ``windows`` (hour
        windows, whose edges split the step into pieces); it then offers its
        full ``capacity``.  Bounds and ``capacity`` are the Python floats
        stored by :meth:`validate_configuration`.  No side effects.
        """
        demand = determine_heat_source_on_off(
            T_tank_w_C=cu.K2C(ctx.T_tank_w_K),
            T_lower=self.T_tank_w_lower_bound,
            T_upper=self.T_tank_w_upper_bound,
            is_on_prev=is_on_prev,
            hour_of_day=ctx.hour_of_day,
            on_schedule=[(0.0, 24.0)],
        )
        is_on = demand and window_open(windows, ctx)
        return is_on, (capacity if is_on else 0.0), celsius_K("T_tank_w_upper_bound", self.T_tank_w_upper_bound)

    # -- run ----------------------------------------------------------------

    def _steps(self, pieces: pd.DataFrame, dt_s: float, columns: _RunColumns) -> pd.DataFrame:
        """Aggregate the run's post-processed pieces and finalize the split rows.

        An exergy column copied from an electricity column (:func:`_copied_exergy`)
        is not aggregated on its own: it is the aggregated electricity column, as
        in every piece row.
        """
        df = _aggregate_pieces(pieces, self._aggregation_rules(columns, set(pieces.columns)), dt_s)
        for exergy, electricity in _copied_exergy(columns).items():
            df[exergy] = df[electricity]
        split = df["n_pieces [-]"].to_numpy() > 1
        if split.any():
            fixed = self._finalize_steps(df.loc[split].copy())
            df.loc[split, list(fixed.columns)] = fixed
        return df

    def _run_dynamic(
        self,
        simulation_period_sec: float,
        dt_s: float,
        *args: Any,
        result_save_csv_path: str | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Simulate, compute the pieces' exergy, aggregate them into step rows and save them.

        The configuration is validated and the devices compiled from the
        public attributes first (the check of :meth:`validate_configuration`,
        within the run's claim of the model); the column
        owners are declared from the configured devices (:meth:`_declare_columns`).
        Effects: writes the step rows to ``result_save_csv_path`` when given,
        as part of the run, with :meth:`pandas.DataFrame.to_csv` on that path
        and its semantics (the file is truncated and written in place, so a
        write that fails part-way leaves what it wrote there); only after the
        whole run succeeded (the CSV included), sets ``pieces`` (a copy),
        ``time``, ``dt`` and ``w_use_frac``; a run that raises (a failed CSV
        write too) leaves them as they were.
        Raises as :meth:`validate_configuration` and :meth:`_simulate`,
        ``ValueError`` for a device that fails to supply a column it needs
        or for a power, heat, exergy or destruction column that a sum or
        time average carried beyond the float range (the host's piece rows
        by :func:`_check_finite_ledger` before the aggregation, averages and
        sums by :func:`_aggregate_pieces`, the host's step rows after it;
        all before the rows are published or the CSV is written), and as
        :meth:`pandas.DataFrame.to_csv` for the CSV.  The run's
        :class:`~enex_analysis.solar_site.BeamBelowHorizonWarning` is issued
        before the CSV is written and the results are published, so a
        warning filter that turns it into an error fails the run in the same
        way (nothing written or published).  The run claims the model from
        the start of its check until the results are published
        (:func:`_claim_model`): it cannot start while the model is claimed
        or a setting of it is being set, and meanwhile no other thread can
        check or run the model or set or delete its public attributes.  The
        check is the model's own :meth:`validate_configuration` (a
        subclass's override included, with the base check after it if the
        override skips it, and the base check's error raised if the
        override caught it; :meth:`_checked_within`).
        From the start of the run (a subclass's ``validate_configuration``
        included) until its results are published,
        no other model can be checked or run and no collector adapter
        checked or placed in this thread either (``RuntimeError``,
        :func:`_refuse_during_model_work`): code the run calls, such as a
        device's ``step``, a warning filter, a CSV path's ``__fspath__`` or a
        finalizer of a replaced result, cannot replace the devices, copies
        and placements the run uses, nor set or delete a public attribute of
        the model (:func:`_refuse_setting`, frozen from the claim), so the
        rows use the checked settings only.  The results are published last:
        the model writes all four itself and lets go of the ones they
        replace only once all four are written, so code that letting go of
        them runs (a finalizer) finds the model claimed, this thread running
        and this run's results in place, also when a subclass keeps them in
        slots.
        """
        # From the check to the published results this model is claimed: no other thread checks or runs it or sets
        # its settings, and nothing starts between the check and the run (_claim_model, _refuse_setting).
        # Until then no model is checked or run and no collector adapter checked or placed in this thread either
        # (_claim_model, _refuse_during_model_work).
        claim = _new_claim(_own_object(self, _MODEL_METHODS), "runs")
        try:
            StorageTankModel._checked_within(claim, running=True)
            columns = self._declare_columns()
            self._aggregation_rules(columns)  # host-column and duplicate rules fail before the run
            raw, run = self._simulate(simulation_period_sec, dt_s, columns, *args, **kwargs)
            pieces = self._ratio_columns(self._postprocess(raw, columns))
            step, time = pieces["step [-]"].to_numpy(), pieces["time [s]"].to_numpy()
            _check_finite_ledger(pieces, columns, lambda i: f"the piece starting at {time[i]} s of step {step[i]}")
            steps = self._steps(pieces, float(dt_s), columns)
            numbers = step[np.flatnonzero(np.r_[True, step[1:] != step[:-1]])]
            _check_finite_ledger(steps, columns, lambda i: f"step {numbers[i]}")
            # Before the CSV and the results: a warning filter that raises it fails the run like any error.
            for log in self._beam_logs():
                log.warn(stacklevel=3)
            if result_save_csv_path:
                steps.to_csv(result_save_csv_path, index=False)
            # The model writes its results itself (its settings stay frozen) and holds the ones it replaces until
            # all four are written: code that letting go of them runs (a finalizer) finds the model claimed, this
            # thread running and its results whole.
            published = (pieces.copy(), *run)
            replaced = [_held_result(self, attr) for attr in self._RESULTS]
            for attr, value in zip(self._RESULTS, published, strict=True):
                object.__setattr__(self, attr, value)
            del published, replaced
        finally:  # operators only (_CLAIMED)
            if claim.running:
                _MODEL_WORK.running = None
            if (claim.key, claim) in _CLAIMED_ENTRIES:  # one look (_CLAIMED)
                del _CLAIMED[claim.key]
        return steps

    def _breakpoints(self, draw: PeriodicSchedule, t0: float, t1: float) -> list[float]:
        """Sorted instants in ``(t0, t1)`` [s] where any schedule of the model changes.

        Gathers the draw schedule, the heat-source windows and every
        subsystem offering ``breakpoints``; an instant is kept only when it
        lies more than :data:`BREAKPOINT_TOL_S` inside the step and more than
        that after the previous kept instant, each a float comparison.

        Raises
        ------
        ValueError
            If a subsystem returns something other than a collection of
            instants, or a breakpoint that is not a finite real number
            (checked as returned, :func:`finite_float`, naming the
            subsystem).
        """
        cuts = list(draw.breakpoints(t0, t1))
        cuts += window_breakpoints(self._source_windows(), t0, t1)
        for name, sub in self._subsystems.items():
            if hasattr(sub, "breakpoints"):
                instants = sub.breakpoints(t0, t1)
                if isinstance(instants, (str, bytes)) or not np.iterable(instants):
                    raise ValueError(
                        f"subsystem {name!r} returned breakpoints = {instants!r} ({type(instants).__name__}); "
                        "it must return a collection of instants [s]"
                    )
                for t in instants:
                    number = finite_float(t)
                    if number is None:
                        raise ValueError(
                            f"subsystem {name!r} returned a breakpoint {t!r} ({type(t).__name__}); "
                            "it must be a finite real number [s]"
                        )
                    cuts.append(number)
        merged: list[float] = []
        for t in sorted(cuts):
            if t0 + BREAKPOINT_TOL_S < t < t1 - BREAKPOINT_TOL_S and (not merged or t - merged[-1] > BREAKPOINT_TOL_S):
                merged.append(t)
        return merged

    def _simulate(
        self,
        simulation_period_sec: float,
        dt_s: float,
        columns: _RunColumns,
        T_tank_w_init_C: float,
        dhw_usage_schedule: Any,
        T0_schedule: Any,
        I_DN_schedule: Any = None,
        I_dH_schedule: Any = None,
        T_sup_w_schedule: Any = None,
        tank_level_init: float = 1.0,
    ) -> tuple[pd.DataFrame, tuple[np.ndarray, float, np.ndarray]]:
        """Integrate the tank over the simulation period, piece by piece.

        Preconditions: the configuration was validated by the caller;
        ``dt_s`` and ``simulation_period_sec`` are checked here first
        (:func:`period_and_step`) and only their returned Python numbers are
        used, in ``time`` and ``dt`` too; every
        schedule has one finite value per step (irradiance >= 0 W/m², dead
        state and mains above 0 K); ``dhw_usage_schedule`` lists
        ``(start "HH:MM", end "HH:MM", fraction)`` entries applied every day;
        ``tank_level_init`` lies in ``[tank_level_min, 1]`` (exactly 1 for an
        always-full tank with simultaneous makeup).
        Result: ``(raw piece rows, (time, dt_s, w_use_frac))``: the piece rows
        (column ``step [-]``) before exergy, and the step start times, step
        width and step-average usage fractions for the model to keep after
        the run succeeded.  Each step is split at the breakpoints of the draw
        schedule, the heat-source windows and the subsystems
        (:meth:`_breakpoints`); a piece takes the schedule values at its
        midpoint, its own thermostat and refill decisions from its start
        state, and hands its end state and thermostat cutoff to the next
        piece.  A step without breakpoints is one piece of width ``dt_s``.
        Effects: resets run-local device state first (:meth:`_reset_run_state`),
        so repeated runs give identical results; records custom devices'
        columns in ``columns``.

        Raises
        ------
        ValueError
            For invalid periods, schedules or initial states, or a subsystem
            reporting a reserved or another subsystem's result column, or
            different columns in different pieces.
        RuntimeError
            If a piece cannot be solved within tolerance.
        """
        simulation_period_sec, dt_s = period_and_step(simulation_period_sec, dt_s)
        tank = self.tank_properties()
        policy = self.refill_policy()
        tank_level_init = real_number("tank_level_init", tank_level_init)
        if not tank.level_min <= tank_level_init <= 1.0:
            raise ValueError(f"tank_level_init must be in [{tank.level_min}, 1], got {tank_level_init}")
        if policy.tank_always_full and not policy.prevent_simultaneous_flow and tank_level_init != 1.0:
            raise ValueError("an always-full tank with simultaneous makeup must start full (tank_level_init=1)")
        T_tank_w_init_C = real_number("T_tank_w_init_C", T_tank_w_init_C)
        _require(
            math.isfinite(T_tank_w_init_C) and cu.C2K(T_tank_w_init_C) > 0,
            f"T_tank_w_init_C must be finite and above 0 K, got {T_tank_w_init_C}",
        )
        _require(
            math.isfinite(self.T_mix_w_out_K) and self.T_mix_w_out_K > 0,
            f"service temperature target must be finite and above 0 K, got {self.T_mix_w_out_K} K",
        )

        time = np.arange(0, simulation_period_sec, dt_s, dtype=float)
        tN = len(time)
        T0 = _schedule(T0_schedule, tN, "T0_schedule")
        I_DN = _schedule(I_DN_schedule, tN, "I_DN_schedule", 0.0)
        I_dH = _schedule(I_dH_schedule, tN, "I_dH_schedule", 0.0)
        _require(cu.C2K(T0) > 0, "T0_schedule must lie above 0 K (-273.15 °C)")
        _require(I_DN >= 0, "I_DN_schedule must be >= 0 W/m2")
        _require(I_dH >= 0, "I_dH_schedule must be >= 0 W/m2")
        T_sup_default, T_makeup_default = self._mains_K()
        if T_sup_w_schedule is None:
            T_sup = np.full(tN, T_sup_default)
            T_makeup = np.full(tN, T_makeup_default)
        else:
            T_sup = cu.C2K(_schedule(T_sup_w_schedule, tN, "T_sup_w_schedule"))
            T_makeup = T_sup
        _require(np.isfinite(T_sup) & (T_sup > 0), "mains temperature must be finite and above 0 K")
        _require(np.isfinite(T_makeup) & (T_makeup > 0), "makeup temperature must be finite and above 0 K")
        draw = dhw_schedule(list(dhw_usage_schedule or []))
        reserved = self._host_columns()
        w_use_frac = draw.step_average(time, float(dt_s))
        self._reset_run_state()
        for name, sub in self._subsystems.items():
            if issubclass(self._subsystem_types[name], _SolarCollectorAdapter):
                sub.reset()

        T = float(cu.C2K(T_tank_w_init_C))
        level = float(tank_level_init)
        is_on_prev = False
        is_refilling = False
        rows: list[dict] = []
        for n in tqdm(range(tN), desc=self._progress_desc):
            t_s = float(time[n])
            bounds = [t_s, *self._breakpoints(draw, t_s, t_s + float(dt_s)), t_s + float(dt_s)]
            for k in range(len(bounds) - 1):
                t_k = bounds[k]
                dt_k = float(dt_s) if len(bounds) == 2 else bounds[k + 1] - bounds[k]
                row, state, is_on, refilling = self._solve_piece(
                    n,
                    t_k,
                    dt_k,
                    (t_s, float(dt_s)),
                    draw,
                    T,
                    level,
                    is_on_prev,
                    is_refilling,
                    tank,
                    policy,
                    reserved,
                    columns,
                    T0=float(T0[n]),
                    I_DN=float(I_DN[n]),
                    I_dH=float(I_dH[n]),
                    T_sup_K=float(T_sup[n]),
                    T_makeup_K=float(T_makeup[n]),
                )
                rows.append(row)
                is_refilling = update_refill_state(policy, state.level_end, refilling)
                # A source the thermostat cut off within the piece starts the
                # next piece off; its end temperature is the bound only to round-off.
                T, level, is_on_prev = state.T_end_K, state.level_end, is_on and not state.source_cut_off
        return pd.DataFrame(rows), (time, dt_s, w_use_frac)

    def _solve_piece(
        self,
        n: int,
        t_s: float,
        dt_s: float,
        step: tuple[float, float],
        draw: PeriodicSchedule,
        T: float,
        level: float,
        is_on_prev: bool,
        is_refilling: bool,
        tank: TankProperties,
        policy: RefillPolicy,
        reserved: frozenset[str],
        columns: _RunColumns,
        *,
        T0: float,
        I_DN: float,
        I_dH: float,
        T_sup_K: float,
        T_makeup_K: float,
    ) -> tuple[dict, TankStepState, bool, bool]:
        """Solve one piece ``[t_s, t_s + dt_s)`` of step ``n`` (``step``: its start and width) without schedule changes.

        Result: ``(row, state, is_on, is_refilling)``; ``is_refilling`` is the
        refill hysteresis after the start-of-piece check (run state, never a
        result column).  Effects: records the owners and the column set of
        each subsystem's results in ``columns``.

        Raises
        ------
        ValueError
            If a subsystem column is reserved for the host or reported by two
            subsystems, or a subsystem reports other columns than in the
            run's first piece.
        RuntimeError
            Propagated from the tank solve.
        """
        ctx = StepContext(
            n=n,
            current_time_s=t_s,
            current_hour=t_s * cu.s2h,
            hour_of_day=(t_s % SECONDS_PER_DAY) * cu.s2h,
            T0=T0,
            T0_K=float(cu.C2K(T0)),
            activation_flags={},
            T_tank_w_K=T,
            tank_level=level,
            dV_mix_w_out=0.0,
            I_DN=I_DN,
            I_dH=I_dH,
            T_sup_w_K=T_sup_K,
            dt_s=dt_s,
            step_time_s=step[0],
            step_dt_s=step[1],
        )
        D = float(draw.instant(ctx.mid_time_s) * self.dV_mix_w_out_max)
        ctx.dV_mix_w_out = D
        is_on, Q_cap, T_cut = self._control(ctx, is_on_prev)
        plan, is_refilling = determine_tank_refill_flow(policy, level, D > 0, is_refilling)
        dV_in_start = _makeup_flow_at(
            T,
            plan=plan,
            tank=tank,
            level_start=level,
            dt=dt_s,
            dV_mix_req=D,
            T_sup_K=T_sup_K,
            T_mix_target_K=self.T_mix_w_out_K,
        )
        ctrl = ControlState(
            is_on=is_on,
            Q_heat_source=Q_cap,
            dV_tank_w_in_ctrl=plan.control_flow,
            makeup_plan=plan,
            dV_tank_w_in_start=dV_in_start,
        )
        sub_states = {name: dict(sub.step(ctx, ctrl, dt_s, T_makeup_K)) for name, sub in self._subsystems.items()}
        inputs = TankStepInputs(
            tank=tank,
            T_start_K=T,
            level_start=level,
            dt=dt_s,
            plan=plan,
            dV_mix_req=D,
            T_sup_K=T_sup_K,
            T_makeup_K=T_makeup_K,
            T_mix_target_K=self.T_mix_w_out_K,
            T_amb_K=ctx.T0_K,
            sub_states=sub_states,
        )
        state = solve_tank_step(inputs, Q_cap, T_cut if is_on else None)

        row = {"step [-]": n}
        row.update(self._core_row(ctx, state))
        row.update(self._source_columns(ctx, is_on, state.Q_source))
        row["E_tot [W]"] = row["E_tot [W]"] + row["E_sub [W]"]
        written: dict[str, str] = {}
        reported: dict[str, frozenset[str]] = {}
        for name, sub in self._subsystems.items():
            sub_states[name]["solved"] = state.solved()
            sub_states[name]["slide_share"] = state.sliding.get(name)
            cols = (
                sub.assemble_results(ctx, ctrl, sub_states[name], state.T_end_K)
                if hasattr(sub, "assemble_results")
                else {}
            )
            shadow = sorted(c for c in cols if c in reserved or c in row and c not in written)
            if shadow:
                raise ValueError(
                    f"subsystem {name!r} reports result columns {shadow} that are reserved for the host "
                    "model; give the subsystem its own column names"
                )
            owners = {**columns.result, **written}
            clash = sorted(c for c in cols if owners.get(c, name) != name)
            if clash:
                raise ValueError(
                    f"subsystems {owners[clash[0]]!r} and {name!r} both report {clash}; "
                    "give each subsystem distinct result columns"
                )
            written.update(dict.fromkeys(cols, name))
            reported[name] = frozenset(cols)
            row.update(cols)
        for name, got in reported.items():
            first = columns.reported.setdefault(name, got)
            if got != first:
                raise ValueError(
                    f"subsystem {name!r} did not report {sorted(first - got)} and reported {sorted(got - first)} "
                    f"in the piece starting at {t_s} s, unlike its other pieces or its declared columns; "
                    "a device reports the same result columns in every piece"
                )
        columns.result.update(written)
        row = self._augment_results(row, ctx, state)
        return row, state, is_on, is_refilling

    def _core_row(self, ctx: StepContext, state: TankStepState) -> dict:
        """Tank, valve, demand and solver columns of one accepted piece."""
        row = {
            "time [s]": ctx.current_time_s,
            "dt [s]": state.dt,
            "T0 [°C]": ctx.T0,
            "T_tank_w_start [°C]": cu.K2C(state.T_start_K),
            "tank_level_start [-]": state.level_start,
            "T_tank_w [°C]": cu.K2C(state.T_end_K),
            "tank_level [-]": state.level_end,
            "T_sup_w [°C]": cu.K2C(state.T_sup_K),
            "T_tank_w_in [°C]": cu.K2C(state.T_in_K),
            "T_tank_w_out [°C]": cu.K2C(state.T_end_K),
            "T_mix_w_out [°C]": cu.K2C(state.T_mix_K),
            "dV_mix_w_out_req [m3/s]": state.dV_mix_req,
            "dV_mix_w_out [m3/s]": state.dV_mix_served,
            "dV_mix_w_out_unmet [m3/s]": state.dV_mix_unmet,
            "dV_tank_w_out [m3/s]": state.dV_tank_out,
            "dV_tank_w_in [m3/s]": state.dV_tank_in,
            "dV_mix_sup_w_in [m3/s]": state.dV_mix_cold,
            "Q_mix_w_out_unmet [W]": state.Q_unmet,
            "Q_tank_loss [W]": state.Q_loss,
            "Q_sub_tank [W]": sum(state.Q_sub.values()),
            "E_sub [W]": sum(state.E_sub.values()),
        }
        for name in state.Q_sub:
            q_col, e_col = subsystem_columns(name)
            row[q_col] = state.Q_sub[name]
            row[e_col] = state.E_sub[name]
        row["r_energy_tank [J]"] = state.r_energy
        row["r_mass_tank [m3]"] = state.r_mass
        row["solver_converged [-]"] = True
        return row


_CHECKED_WITHIN_CODE = vars(StorageTankModel)["_checked_within"].__func__.__code__
"""The code of :meth:`StorageTankModel._checked_within`, whose frame ends the chain of the model's own check
(:func:`_called_by_own_check`)."""
