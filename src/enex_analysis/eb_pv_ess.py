"""Electric boiler supplied by PV + battery (ESS) through an inverter, with grid backup.

Electricity routing per piece of a step (after the tank solve of that piece,
which does not depend on it)::

    PV → charge controller → DC bus ─┬→ inverter (η_inv) → AC load (heater + subsystems)
                                     ├→ battery charge
                                     └→ dump
    battery discharge → DC bus;  grid → AC load (separate bus, not through the inverter)

``E_inv_out = η_inv · E_dc_to_inv``; the grid covers ``load − E_inv_out``.
A shortfall within :func:`grid_tolerance` of the load is round-off of the
``/η · η`` round trip and is reported as no grid import; efficiencies whose
denominator lies within that tolerance are NaN.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from .dynamic_context import (
    DESTRUCTION_TOL_W,
    StepContext,
    TankStepState,
    _is_weak_proxy,
    _own_object,
    _RunColumns,
    finite_float,
    store_real_numbers,
)
from .electric_boiler import ElectricBoiler
from .solar_site import BeamLog, Site, check_device_type, reject_own_methods
from .tmhp import calc_util as cu
from .tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem

#: Destruction columns summed into ``Xc_sys_tot``: the host's terms and
#: ``Xc_sub``, the sum of the destructions every subsystem declares
#: (:attr:`~enex_analysis.dynamic_context.SubsystemExergy.Xc`, e.g. a solar
#: collector's ``Xc_stc``), each added exactly once.
SYSTEM_DESTRUCTION_COLUMNS: tuple[str, ...] = (
    "Xc_tank [W]",
    "Xc_mix [W]",
    "Xc_sub [W]",
    "X_c_pv [W]",
    "X_c_ctrl [W]",
    "X_c_ess [W]",
    "X_c_inv [W]",
)

#: Methods whose receiver identifies the battery behind a live weak proxy given as ``ess`` (:func:`_own_object`):
#: the methods every object has, then the battery's own.
_BATTERY_METHODS: tuple[str, ...] = ("__sizeof__", "__reduce_ex__", "charge", "discharge")

GRID_REL_TOL: float = 1e-9
"""Relative tolerance of the grid import against the AC load [-]."""

PV_FRACTIONS: tuple[str, ...] = ("eta_pv", "eta_ctrl", "alp_pv")
"""PV conversion efficiencies and absorptance, each finite in (0, 1]."""
PV_POSITIVE: tuple[str, ...] = ("A_pv", "h_o", "T_ref_pv_K", "T_ctrl_K")
"""PV area [m²], film coefficient [W/(m²K)] and temperatures [K], each finite and > 0."""
PV_FINITE: tuple[str, ...] = ("beta_pv", "pv_tilt", "pv_azimuth", "b0_pv", "albedo")
"""PV temperature coefficient [1/K], orientation [°], incidence-angle coefficient and ground reflectance, finite.

Their ranges are TMHP's: the model places a copy of the PV array at its site and clock at every run
(:meth:`~enex_analysis.solar_site.SolarClock.place`), which runs TMHP's constructor checks again."""
ESS_FRACTIONS: tuple[str, ...] = ("eta_ess_chg", "eta_ess_dis")
"""Battery charge and discharge efficiencies, each finite in (0, 1]."""
ESS_POSITIVE: tuple[str, ...] = ("C_ess_max", "T_ess_K")
"""Battery capacity [J] and loss temperature [K], each finite and > 0."""
ESS_SOC: tuple[str, ...] = ("SOC_min", "SOC_max", "SOC_init")
"""Battery state-of-charge bounds and initial state, real numbers with ``0 <= SOC_min <= SOC_init <= SOC_max <= 1``."""
PV_RESULT_KEYS: tuple[str, ...] = (
    "I_sol_pv",
    "I_eff_pv",
    "T_pv_K",
    "E_pv_out",
    "E_ctrl_out",
    "X_sol",
    "X_pv_out",
    "X_ctrl_out",
    "X_c_pv",
    "X_c_ctrl",
    "X_l_pv",
    "X_l_ctrl",
)
"""Terms read from the PV performance result, each a finite real number."""
ESS_RESULT_KEYS: tuple[str, ...] = ("E_ess_chg", "E_ess_dis", "SOC_ess", "X_c_ess", "X_l_ess")
"""Terms read from the battery charge or discharge result, each a finite real number."""


def grid_tolerance(load: Any) -> Any:
    """Grid-import tolerance [W]: ``GRID_REL_TOL · max(load, 1 W)``."""
    return GRID_REL_TOL * np.maximum(load, 1.0)


def _result_floats(device: str, result: Mapping[str, Any], keys: tuple[str, ...], where: str) -> dict[str, float]:
    """The terms ``keys`` of a device result as Python floats, each checked as returned.

    The type is checked before the conversion (:func:`finite_float`): a
    NumPy ``float16`` output is read as its float (compared at its own
    precision it would round the load it is compared with), and ``True``, a
    complex number, a time span, NaN or infinity stops the run instead of
    being published as a number.

    Raises
    ------
    ValueError
        If a term is missing or is not a finite real number; the message
        names ``device``, the term and the piece (``where``).
    """
    out = {}
    for key in keys:
        if key not in result:
            raise ValueError(f"{device} result lacks {key} {where}")
        value = result[key]
        number = finite_float(value)
        if number is None:
            raise ValueError(
                f"{device} result {key} = {value!r} ({type(value).__name__}) is not a finite real number {where}"
            )
        out[key] = number
    return out


def _own_copy(name: str, device: Any) -> Any:
    """The model's own shallow copy of PV array or battery ``device``, given as ``name`` (``copy.copy``).

    Result: a new object of the device's own class, so the model can check,
    place and charge it without changing ``device``.

    Raises
    ------
    TypeError
        If the device, or its copy, holds a callable of its own over a
        method of its class (such as a saved bound method set back as
        ``ess.discharge = saved``, which the shallow copy shares, also in a
        slot or a dataclass field, or over a ``functools.partialmethod`` or
        ``singledispatchmethod``,
        :func:`~enex_analysis.solar_site.reject_own_methods`), or the copy is
        ``device`` itself or an object of another class (a class's own
        ``__copy__`` can return either), named by ``name``: the model would
        then change the device given, or compute with a device it did not
        check.
    """
    reject_own_methods(name, device)
    copied = copy.copy(device)
    if copied is device:
        raise TypeError(f"{name} must copy to a new object (copy.copy), got the {name} itself")
    if type(copied) is not type(device):
        raise TypeError(f"{name} must copy to a new {type(device).__name__} (copy.copy), got {type(copied)!r}")
    reject_own_methods(name, copied)
    return copied


def _check_device(
    prefix: str,
    fractions: tuple[str, ...],
    positive: tuple[str, ...],
    finite: tuple[str, ...],
    values: dict[str, float],
) -> None:
    """Range checks of a PV or battery's numbers, on the floats :func:`store_real_numbers` checked.

    Raises
    ------
    ValueError
        For a value outside its range (the message names ``prefix.field``) or,
        for the battery, ``SOC_init`` outside [SOC_min, SOC_max].
    """
    for name in fractions:
        value = values[name]
        if not (math.isfinite(value) and 0.0 < value <= 1.0):
            raise ValueError(f"{prefix}.{name} must be finite and in (0, 1], got {value}")
    for name in positive:
        value = values[name]
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"{prefix}.{name} must be finite and > 0, got {value}")
    for name in finite:
        value = values[name]
        if not math.isfinite(value):
            raise ValueError(f"{prefix}.{name} must be finite, got {value}")
    if prefix != "ess":
        return
    soc_min, soc_max, soc_init = (values[n] for n in ESS_SOC)
    if not 0.0 <= soc_min < soc_max <= 1.0:
        raise ValueError(
            f"ess.SOC_min and ess.SOC_max must satisfy 0 <= SOC_min < SOC_max <= 1, got ({soc_min}, {soc_max})"
        )
    if not soc_min <= soc_init <= soc_max:
        raise ValueError(f"ess.SOC_init ({soc_init}) must lie in [SOC_min, SOC_max] = [{soc_min}, {soc_max}]")


class EB_PV_ESS(ElectricBoiler):
    """``ElectricBoiler`` whose electric load is served by PV, a battery and the grid.

    Parameters
    ----------
    pv : PhotovoltaicSystem
        TMHP PV + charge-controller model.  The array sees the irradiance on
        its own plane (``A_pv``, ``pv_tilt``, ``pv_azimuth``), transposed
        from ``I_DN``/``I_dH`` with the sun position averaged over the whole
        step (every piece of a split step uses it) and reduced by the module-glass reflection
        (incidence-angle coefficient ``b0_pv``).
    site : Site
        Location and time zone (:class:`enex_analysis.solar_site.Site`).
    start_time : str, datetime, pandas.Timestamp or numpy.datetime64
        Local standard time of simulation second 0, read as
        :mod:`enex_analysis.solar_site` states; it must be local standard
        midnight.
    ess : EnergyStorageSystem, optional
        Battery; by default a TMHP battery starting at its minimum state of
        charge.  Its ``SOC_init`` must lie in ``[SOC_min, SOC_max]``; the state
        of charge is reset to ``SOC_init`` at the start of every run.
    eta_inv : float
        Inverter efficiency in (0, 1].
    T_inv_K : float
        Inverter loss temperature [K]; finite and above 0 K.

    Every device value the routing passes to TMHP is checked at
    construction and at every run, the message naming the field
    (``pv.eta_ctrl``, ``ess.SOC_max`` …): efficiencies and the PV
    absorptance finite in (0, 1] (:data:`PV_FRACTIONS`,
    :data:`ESS_FRACTIONS`), areas, capacity, film coefficient and
    temperatures finite and above 0 (:data:`PV_POSITIVE`,
    :data:`ESS_POSITIVE`), ``beta_pv`` finite and
    ``0 <= SOC_min < SOC_max <= 1``; the PV orientation, ``b0_pv`` and
    ``albedo`` are real numbers in TMHP's ranges.
    **kwargs
        :class:`ElectricBoiler` parameters.

    ``pv``, ``ess``, ``eta_inv``, ``T_inv_K``, ``site`` and ``start_time``
    stay public attributes; they are read and checked at the start of every
    run (a reassigned device or a changed setting applies from the next run).

    Raises
    ------
    TypeError
        If ``pv`` is not TMHP's ``PhotovoltaicSystem`` itself (a subclass is
        rejected too, :func:`~enex_analysis.solar_site.check_device_type`), or
        if ``site`` is neither ``None`` nor a
        :class:`~enex_analysis.solar_site.Site` (checked before
        ``start_time``).
    MissingSolarClockError
        If ``site`` or ``start_time`` is ``None``, after a given ``site`` and
        ``start_time`` pass their own checks: a ``start_time`` that is not
        local standard midnight (or no calendar time), or a timezone-aware
        one without ``site``, whose local standard time needs the site's
        offset, is the ``ValueError`` first.
    ValueError
        For an invalid PV or battery rating, an infeasible initial state of
        charge, inverter efficiency or inverter temperature, a ``start_time``
        that is not local standard midnight, or an invalid value
        :class:`ElectricBoiler` checks.

    Notes
    -----
    The routing runs once per piece of a step (pieces only differ when a
    schedule changes within the step): the battery is charged or discharged
    for each piece's width and ``SOC_ess`` of a step row is its end state.
    Before a piece is published its PV, battery and inverter ledger values
    must be finite, the charge-controller, battery and inverter destructions
    not negative beyond :data:`~enex_analysis.dynamic_context.DESTRUCTION_TOL_W`
    and the state of charge within its bounds; otherwise the run stops.  The
    PV cell destruction ``X_c_pv`` is only checked for finiteness: the TMHP
    radiation-entropy correlation makes it slightly negative at near-zero
    irradiance on the array plane (below about 1e-3 W/m², a few µW at most).
    ``Xc_sub`` is the sum of the destructions the subsystems declare
    (:attr:`~enex_analysis.dynamic_context.SubsystemExergy.Xc`).
    The model does not change ``pv`` or ``ess``: it checks, places and
    charges its own copies of them (:meth:`_validate_parameters`), so the
    battery's state of charge over a run is the ``SOC_ess [-]`` column
    alone, and a run, failed or not, leaves both objects as it found them.
    A steady snapshot (``analyze_steady``) carries no PV or battery state, so
    it has no exergy columns.
    """

    _progress_desc = "EB_PV_ESS Simulating"
    _AUGMENT_COLUMNS = (
        "I_sol_pv [W/m2]",
        "I_eff_pv [W/m2]",
        "T_pv [°C]",
        "E_pv_out [W]",
        "E_ctrl_out [W]",
        "X_sol [W]",
        "X_pv_out [W]",
        "X_ctrl_out [W]",
        "X_c_pv [W]",
        "X_c_ctrl [W]",
        "X_l_pv [W]",
        "X_l_ctrl [W]",
        "E_ess_chg [W]",
        "E_ess_dis [W]",
        "SOC_ess [-]",
        "X_c_ess [W]",
        "X_l_ess [W]",
        "E_dc_to_inv [W]",
        "E_inv_out [W]",
        "E_grid_import [W]",
        "E_dump [W]",
        "X_c_inv [W]",
        "X_l_inv [W]",
    )
    _LEDGER_COLUMNS = (
        *ElectricBoiler._LEDGER_COLUMNS,
        "Xc_sub [W]",
        "X_tot_sys [W]",
        "Xc_sys_tot [W]",
        "cop_grid [-]",
        "ex_eff_sys [-]",
    )
    _AGGREGATION = {"SOC_ess [-]": "last"}  # noqa: RUF012 - read-only class constant
    _RATIO_COLUMNS = (*ElectricBoiler._RATIO_COLUMNS, "cop_grid [-]", "ex_eff_sys [-]")
    _STEP_TOTAL_COLUMNS = ("X_tot_sys [W]", "Xc_sys_tot [W]")
    _SUBSYSTEM_DESTRUCTION_COLUMN = "Xc_sub [W]"

    def __init__(
        self,
        *,
        pv: PhotovoltaicSystem,
        site: Site | None,
        start_time: Any,
        ess: EnergyStorageSystem | None = None,
        eta_inv: float = 0.95,
        T_inv_K: float = 313.15,
        **kwargs,
    ) -> None:
        """Store the electrical devices and build (and validate) the electric boiler."""
        self.pv = pv
        self.ess = ess if ess is not None else EnergyStorageSystem(SOC_init=EnergyStorageSystem.SOC_min)
        self.eta_inv = eta_inv
        self.T_inv_K = T_inv_K
        self._pv_beam_log = BeamLog("PV array")
        super().__init__(site=site, start_time=start_time, **kwargs)

    def _validate_parameters(self) -> None:
        """Electric-boiler parameters plus the PV, battery and inverter settings (at every run).

        ``pv`` and ``ess`` are each read once here and type-checked (a live
        weak proxy given as ``ess`` stands for the battery it refers to, as
        the receiver of its object methods or its ``charge`` or
        ``discharge`` identifies it), and
        the model then works on its own shallow copies of them (:func:`_own_copy`):
        their numbers are checked as given, range-checked as floats and
        stored on the copies as Python floats (:func:`store_real_numbers`
        with ``device``), the PV copy is placed at the model's site and
        clock, and the run charges the battery copy.  So ``pv`` and ``ess``
        are not changed, and the run computes with the values checked here:
        code that a number's conversion runs, or any later code, can change
        or replace the public devices only for the next check.

        Raises
        ------
        TypeError
            If ``pv`` is not TMHP's ``PhotovoltaicSystem`` itself (a
            subclass is rejected too) or ``ess`` not an ``EnergyStorageSystem``
            (a weak proxy whose battery cannot be established included),
            or if either does not copy to a new object of its own class or
            holds an attribute of its own over a method of its class
            (:func:`_own_copy`), before any of its numbers is checked.
        MissingSolarClockError
            If ``site`` or ``start_time`` is ``None``.
        ValueError
            For a PV or battery number that is not a real number or lies
            outside its range (see the class docstring; the message names the
            field), ``eta_inv`` outside (0, 1] or ``SOC_init`` outside
            [SOC_min, SOC_max].
        """
        super()._validate_parameters()
        pv, ess = self.pv, _own_object(self.ess, _BATTERY_METHODS)  # a live weak proxy stands for its battery
        check_device_type("pv", pv, PhotovoltaicSystem)
        if _is_weak_proxy(type(ess)):
            raise TypeError(
                "ess is a weak proxy whose battery cannot be established (an expired proxy, or a battery whose methods "
                "do not identify it): give the battery itself"
            )
        if not isinstance(ess, EnergyStorageSystem):
            raise TypeError(f"ess must be an EnergyStorageSystem instance, got {type(ess)!r}")
        if not 0 < self.eta_inv <= 1:
            raise ValueError(f"eta_inv must be in (0, 1], got {self.eta_inv}")
        pv, ess = _own_copy("pv", pv), _own_copy("ess", ess)  # the checks, placement and run use these
        for prefix, device, fractions, positive, finite in (
            ("pv", pv, PV_FRACTIONS, PV_POSITIVE, PV_FINITE),
            ("ess", ess, ESS_FRACTIONS, ESS_POSITIVE, ()),
        ):
            names = (*fractions, *positive, *finite, *(ESS_SOC if prefix == "ess" else ()))
            check = partial(_check_device, prefix, fractions, positive, finite)
            store_real_numbers(device, {name: f"{prefix}.{name}" for name in names}, check=check, device=True)
        self._pv_placed = self._solar_clock("the PV array (pv)").place(pv, "pv")
        self._battery = ess

    def _number_fields(self) -> dict[str, str]:
        """Electric-boiler numbers plus the inverter efficiency and loss temperature."""
        return {**super()._number_fields(), "eta_inv": "eta_inv", "T_inv_K": "T_inv_K"}

    def _temperatures_K(self) -> dict[str, float]:
        """Electric-boiler temperatures plus the inverter loss temperature [K]."""
        return {**super()._temperatures_K(), "T_inv_K": self.T_inv_K}

    def _steady_exergy_blocker(self) -> str | None:
        """The PV, battery and inverter routing exists only in dynamic runs."""
        return super()._steady_exergy_blocker() or (
            "the PV, battery and inverter routing (X_sol, E_grid_import, ...) is computed only by analyze_dynamic"
        )

    def _reset_run_state(self) -> None:
        """Start the model's battery copy at its initial state of charge and clear the PV's dropped-beam log."""
        self._battery.SOC_ess = self._battery.SOC_init
        self._pv_beam_log.reset()

    def _beam_logs(self) -> list[BeamLog]:
        """The collectors' logs and the PV array's."""
        return [*super()._beam_logs(), self._pv_beam_log]

    def _augment_results(self, row: dict, ctx: StepContext, state: TankStepState) -> dict:
        """Route the piece's AC load (``E_tot``) through PV, battery and grid.

        Result: ``row`` with PV, battery and routing columns.  Effects: updates
        the state of charge of the model's battery copy (one charge or
        discharge call per piece, over the piece width ``state.dt``).  The terms read from the PV
        performance and from the charge or discharge result are checked as
        returned and used as their Python floats (:func:`_result_floats`) by
        the routing, the DC balance, the state-of-charge bounds and the row.

        Raises
        ------
        ValueError
            If a PV or battery result term is missing or not a finite real
            number, or the ledger fails :meth:`_check_ledger`.
        """
        load = float(row["E_tot [W]"])
        dt = state.dt
        T0_K = ctx.T0_K
        where = f"in the piece starting at {ctx.current_time_s} s"
        # The step's irradiance is an interval mean: transposed once over the whole step, used by each piece.
        plane = self._pv_beam_log.plane(self._pv_placed, ctx.I_DN, ctx.I_dH, *ctx.solar_interval)
        pv_r = _result_floats(
            "PV performance",
            self._pv_placed.calc_performance(ctx.I_DN, ctx.I_dH, T0_K, plane=plane),
            PV_RESULT_KEYS,
            where,
        )
        E_ctrl_out = pv_r["E_ctrl_out"]
        E_dc_req: float = load / self.eta_inv

        if E_ctrl_out >= E_dc_req:
            E_dc_to_inv = E_dc_req
            ess_r = _result_floats(
                "battery charge", self._battery.charge(E_ctrl_out - E_dc_req, dt, T0_K), ESS_RESULT_KEYS, where
            )
            E_dump = max(0.0, E_ctrl_out - E_dc_req - ess_r["E_ess_chg"])
        else:
            ess_r = _result_floats(
                "battery discharge", self._battery.discharge(E_dc_req - E_ctrl_out, dt, T0_K), ESS_RESULT_KEYS, where
            )
            E_dc_to_inv = E_ctrl_out + ess_r["E_ess_dis"]
            E_dump = 0.0
        E_inv_out = self.eta_inv * E_dc_to_inv
        E_grid_import = load - E_inv_out
        if E_grid_import <= grid_tolerance(load):
            # PV and battery cover the load; any remainder is round-off of load/η·η.
            E_grid_import = 0.0

        Q_l_inv = (1.0 - self.eta_inv) * E_dc_to_inv
        S_l_inv = Q_l_inv / self.T_inv_K
        ledger = {
            **{c: pv_r[c] for c in ("I_sol_pv", "E_pv_out", "X_sol", "X_pv_out", "X_ctrl_out", "X_l_pv", "X_l_ctrl")},
            **{c: ess_r[c] for c in ("E_ess_chg", "E_ess_dis", "X_l_ess")},
            "T_pv_K": pv_r["T_pv_K"],
            "E_ctrl_out": E_ctrl_out,
            "E_dc_to_inv": E_dc_to_inv,
            "E_inv_out": E_inv_out,
            "E_grid_import": E_grid_import,
            "E_dump": E_dump,
            "X_c_pv": pv_r["X_c_pv"],
        }
        destruction = {"X_c_ctrl": pv_r["X_c_ctrl"], "X_c_ess": ess_r["X_c_ess"], "X_c_inv": S_l_inv * T0_K}
        self._check_ledger(ctx, ledger, destruction, ess_r["SOC_ess"])
        row.update(
            {
                "I_sol_pv [W/m2]": pv_r["I_sol_pv"],
                "I_eff_pv [W/m2]": pv_r["I_eff_pv"],
                "T_pv [°C]": cu.K2C(pv_r["T_pv_K"]),
                "E_pv_out [W]": pv_r["E_pv_out"],
                "E_ctrl_out [W]": E_ctrl_out,
                "X_sol [W]": pv_r["X_sol"],
                "X_pv_out [W]": pv_r["X_pv_out"],
                "X_ctrl_out [W]": pv_r["X_ctrl_out"],
                "X_c_pv [W]": pv_r["X_c_pv"],
                "X_c_ctrl [W]": pv_r["X_c_ctrl"],
                "X_l_pv [W]": pv_r["X_l_pv"],
                "X_l_ctrl [W]": pv_r["X_l_ctrl"],
                "E_ess_chg [W]": ess_r["E_ess_chg"],
                "E_ess_dis [W]": ess_r["E_ess_dis"],
                "SOC_ess [-]": ess_r["SOC_ess"],
                "X_c_ess [W]": ess_r["X_c_ess"],
                "X_l_ess [W]": ess_r["X_l_ess"],
                "E_dc_to_inv [W]": E_dc_to_inv,
                "E_inv_out [W]": E_inv_out,
                "E_grid_import [W]": E_grid_import,
                "E_dump [W]": E_dump,
                "X_c_inv [W]": S_l_inv * T0_K,
                "X_l_inv [W]": Q_l_inv - S_l_inv * T0_K,
            }
        )
        return row

    def _check_ledger(self, ctx: StepContext, ledger: dict, destruction: dict, soc: float) -> None:
        """Reject a piece whose PV, battery or inverter ledger is not physical, before it is published.

        Raises
        ------
        ValueError
            If a ledger value or destruction is not finite, a destruction is
            negative beyond :data:`DESTRUCTION_TOL_W`, or the state of charge
            leaves ``[SOC_min, SOC_max]`` beyond round-off (the message names
            the value and the piece).
        """
        where = f"in the piece starting at {ctx.current_time_s} s"
        for name, value in {**ledger, **destruction}.items():
            if not math.isfinite(value):
                raise ValueError(f"PV/battery ledger value {name} is not finite ({value}) {where}")
        for name, value in destruction.items():
            if value < -DESTRUCTION_TOL_W:
                raise ValueError(
                    f"PV/battery destruction {name} = {value:.6g} W is negative beyond the round-off tolerance "
                    f"{DESTRUCTION_TOL_W} W {where}"
                )
        lo, hi = self._battery.SOC_min, self._battery.SOC_max
        if not (math.isfinite(soc) and lo - 1e-12 <= soc <= hi + 1e-12):
            raise ValueError(f"battery SOC_ess = {soc} left [SOC_min, SOC_max] = [{lo}, {hi}] {where}")

    def _postprocess(self, df: pd.DataFrame, columns: _RunColumns, *, snapshot: bool = False) -> pd.DataFrame:
        """Electric-boiler exergy plus the system totals of :meth:`_system_totals`."""
        if df.empty:
            return df
        return self._system_totals(super()._postprocess(df, columns, snapshot=snapshot))

    def _system_totals(self, df: pd.DataFrame) -> pd.DataFrame:
        """System input and destruction totals of every row (in place).

        Result: ``X_tot_sys = X_sol + E_grid_import`` and ``Xc_sys_tot`` the
        sum of :data:`SYSTEM_DESTRUCTION_COLUMNS` (a NaN in any term gives
        NaN, it is never skipped): the host's tank, valve, PV,
        charge-controller, battery and inverter destructions and ``Xc_sub``,
        the destructions every subsystem declared.  Both are linear in their
        terms, so on a split row they equal the time average of the pieces'
        totals exactly.  The terms are added one column at a time in the order
        of :data:`SYSTEM_DESTRUCTION_COLUMNS`, so the rounding does not depend
        on how pandas stores the columns (``DataFrame.sum(axis=1)`` adds a
        frame of several blocks block by block from pandas 3.1).
        """
        df["X_tot_sys [W]"] = df["X_sol [W]"] + df["E_grid_import [W]"]
        first, *rest = SYSTEM_DESTRUCTION_COLUMNS
        total = df[first].astype(float)
        for name in rest:
            total = total + df[name].astype(float)
        df["Xc_sys_tot [W]"] = total
        return df

    def _ratio_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Electric-boiler efficiency plus ``cop_grid`` and ``ex_eff_sys`` (definitions unchanged).

        Both are NaN where their denominator is within :func:`grid_tolerance`
        of the row's load.
        """
        if df.empty:
            return df
        df = super()._ratio_columns(df)
        tol = grid_tolerance(df["E_tot [W]"])
        grid = df["E_grid_import [W]"].where(df["E_grid_import [W]"].abs() > tol)
        x_tot = df["X_tot_sys [W]"].where(df["X_tot_sys [W]"].abs() > tol)
        df["cop_grid [-]"] = df["Q_tank_w_out [W]"] / grid
        df["ex_eff_sys [-]"] = (df["Xst_tank [W]"] + df["X_mix_w_out [W]"]) / x_tot
        return df
