"""
Energy, Entropy, and Exergy Analysis Engine.

This module contains classes for modeling various energy systems including:
- Domestic hot water systems (electric boiler, gas boiler, heat pump boiler)
- Air source heat pumps (cooling and heating modes)
- Ground source heat pump ``GroundSourceHeatPumpEmpirical`` (re-exported from TMHP)
"""

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ._inputs import as_python_floats, require_finite
from .components.fan import Fan
from .tmhp import calc_util as cu
from .tmhp.constants import c_a, rho_a
from .tmhp.cop import (
    calc_ASHP_cooling_COP,
    calc_ASHP_heating_COP,
)
from .tmhp.gshp_empirical import GroundSourceHeatPumpEmpirical

__all__ = [
    "AirSourceHeatPump_cooling",
    "AirSourceHeatPump_heating",
    "GroundSourceHeatPump",
    "GroundSourceHeatPumpEmpirical",
]


def _air_flow_with_fan_heat(fan, coil_heat_to_air, dT_air, unit):
    """Air flow [m3/s] and fan power [W] of one unit with the fan's heat in the air stream.

    The fan's electrical power ends up as heat in the air it moves, so
    ``c_a * rho_a * dV * dT_air = |coil_heat_to_air + E_fan(dV)|``, where
    ``coil_heat_to_air`` [W] is signed (positive when the coil heats the air)
    and ``dT_air`` [K] is the magnitude of the air temperature change.

    When the coil heats the air, fan power can grow faster than the air
    capacity, so the balance can hold at two flows of the catalog range
    ``[0, maximum]`` or at none.  The range is split where the residual is
    monotone (:meth:`Fan.monotone_breakpoints`) and the lowest balancing flow
    (least fan power) is returned.  At a double root, a breakpoint, rounding
    leaves the residual a few ulps below zero, so a breakpoint also counts as
    balancing within 16 machine epsilons of the balanced terms.

    Raises
    ------
    ValueError
        If no flow of the catalog range balances the unit.
    """
    capacity = c_a * rho_a * dT_air
    sign = 1.0 if coil_heat_to_air > 0 else -1.0
    fan_model = Fan()

    def imbalance(dV):
        # Air heat carried by the flow minus the heat the coil and fan supply.
        return capacity * dV - sign * (coil_heat_to_air + fan_model.get_power(fan, dV))

    def rounding(dV):
        terms = abs(coil_heat_to_air) + fan_model.get_power(fan, dV) + capacity * dV
        return 16 * np.finfo(float).eps * terms

    # imbalance' = capacity - sign * E_fan', monotone between these flows.
    points = fan_model.monotone_breakpoints(fan, sign * capacity)
    first = next((i for i, dV in enumerate(points) if imbalance(dV) >= -rounding(dV)), None)
    if first is None:
        raise ValueError(
            f"{unit}: coil heat {coil_heat_to_air:.6g} W with a {dT_air} K air temperature change "
            f"cannot be carried by any air flow in the fan catalog range [0, {max(fan['flow rate'])}] m3/s"
        )
    dV = points[first]
    if first > 0 and imbalance(dV) > 0:
        dV = brentq(imbalance, points[first - 1], dV, xtol=1e-15, rtol=4 * np.finfo(float).eps)
    return dV, fan_model.get_power(fan, dV)


def _air_exergy(dV, T_K, T0_K):
    """Flow exergy rate [W] of an air stream at ``T_K`` relative to the dead state ``T0_K``.

    ``c_a*rho_a*dV*((T - T0) - T0*ln(T/T0))`` written with ``x = (T - T0)/T0``.
    """
    x = (T_K - T0_K) / T0_K
    return c_a * rho_a * dV * T0_K * (x - math.log1p(x))


class _AirSourceHeatPump:
    """Shared single-step model of the cooling and heating heat pumps.

    ``_SIGN`` is +1 where the indoor coil heats the room air (heating) and -1
    where it cools it (cooling); the outdoor coil does the reverse.
    """

    _SIGN: float
    _MODE: str

    _SCALAR_INPUTS: tuple[str, ...] = (
        "Q_r_max",
        "T0",
        "T_a_room",
        "dT_a_int",
        "dT_r_int",
        "dT_a_ext",
        "dT_r_ext",
        "Q_r_int",
    )

    #: Results of a run; a new run removes them first, so a run that fails leaves none of an earlier one.
    _RESULTS = tuple(
        [
            "hp_is_on",
            "COP",
            "COP_sys",
            "E_cmp",
            "Q_r_ext",
            "dV_int",
            "dV_ext",
            "E_fan_int",
            "E_fan_ext",
            "Q_a_int",
            "Q_a_ext",
            "E_tot",
            "X_r_int",
            "X_r_ext",
            "X_a_int_in",
            "X_a_int_out",
            "X_a_ext_in",
            "X_a_ext_out",
            "X_in_int",
            "X_out_int",
            "X_c_int",
            "X_in_r",
            "X_out_r",
            "X_c_r",
            "X_in_ext",
            "X_out_ext",
            "X_c_ext",
            "X_c_exh",
            "X_in",
            "X_out",
            "X_c",
            "X_eff",
            "exergy_balance",
        ]
    )

    def __post_init__(self):
        # fan
        self.fan_int = Fan().fan1
        self.fan_ext = Fan().fan2

        self.Q_r_max = 20000  # rated (maximum) capacity [W]
        self.T_a_room = 20  # room air temperature [°C]

        # approach offsets [K]: outlet and refrigerant temperatures are derived
        # from the current T0 and T_a_room on every system_update()
        self.dT_a_int = 10  # room air to internal unit air outlet [K]
        self.dT_r_int = 15  # room air to internal unit refrigerant [K]
        self.dT_a_ext = 10  # outdoor air to external unit air outlet [K]
        self.dT_r_ext = 15  # outdoor air to external unit refrigerant [K]

        # load
        self.Q_r_int = 6000  # [W]

    def _derive_temperatures(self):
        """Derive outlet and refrigerant temperatures [°C] and all Kelvin values from the current inputs.

        Raises
        ------
        ValueError
            For approach offsets that would reverse a heat flow or divide by
            zero, or a temperature at or below absolute zero.
        """
        name = type(self).__name__
        for offset in ("dT_a_int", "dT_r_int", "dT_a_ext", "dT_r_ext"):
            if not getattr(self, offset) > 0:
                raise ValueError(f"{name}.{offset} must be positive, got {getattr(self, offset)}")
        if not (self.dT_r_int > self.dT_a_int and self.dT_r_ext > self.dT_a_ext):
            raise ValueError(
                f"{name}: refrigerant offsets must exceed the air offsets so the refrigerant "
                f"stays beyond the air outlet (dT_r_int={self.dT_r_int}, dT_a_int={self.dT_a_int}, "
                f"dT_r_ext={self.dT_r_ext}, dT_a_ext={self.dT_a_ext})"
            )
        self.T_a_int_in = self.T_a_room  # internal unit air inlet temperature [°C]
        self.T_a_int_out = self.T_a_room + self._SIGN * self.dT_a_int  # internal unit air outlet temperature [°C]
        self.T_r_int = self.T_a_room + self._SIGN * self.dT_r_int  # internal unit refrigerant temperature [°C]
        self.T_a_ext_in = self.T0  # external unit air inlet temperature [°C]
        self.T_a_ext_out = self.T0 - self._SIGN * self.dT_a_ext  # external unit air outlet temperature [°C]
        self.T_r_ext = self.T0 - self._SIGN * self.dT_r_ext  # external unit refrigerant temperature [°C]
        names = ("T0", "T_a_room", "T_a_int_in", "T_a_int_out", "T_r_int", "T_a_ext_in", "T_a_ext_out", "T_r_ext")
        for temperature in names:
            setattr(self, f"{temperature}_K", cu.C2K(getattr(self, temperature)))
        coldest = min(getattr(self, f"{temperature}_K") for temperature in names)
        if not coldest > 0:
            raise ValueError(
                f"{name}: absolute temperatures must be positive "
                f"(T0={self.T0} °C, T_a_room={self.T_a_room} °C, lowest derived {coldest} K)"
            )

    def _correlation(self):
        """COP [-] of the ``tmhp.cop`` correlation at the current inputs."""
        raise NotImplementedError

    def _run(self):
        """Set ``COP``, ``E_cmp``, ``Q_r_ext`` and the outdoor air flow and fan power of an operating unit."""
        raise NotImplementedError

    def _checked_correlation(self):
        """COP [-] of the correlation, rejected unless physical: positive in cooling, at least 1 in heating.

        The ``tmhp.cop`` correlations document no fitted temperature range
        (only the part-load ratio is clamped to [0.2, 1]), so the checks use
        physical limits.
        """
        try:
            cop = self._correlation()
        except ArithmeticError:  # a denominator of zero or an overflow
            cop = math.inf
        if not (cop >= 1 if self._SIGN > 0 else cop > 0):
            raise ValueError(
                f"{type(self).__name__}: {self._MODE} COP {cop:.6g} from calc_ASHP_{self._MODE}_COP is not physical "
                f"(must be {'>= 1' if self._SIGN > 0 else '> 0'}) at {self._where()}"
            )
        return cop

    def _check_carnot(self, E_cmp):
        """Reject a compressor power [W] below the Carnot limit ``Q_r_int * lift / T_r_int_K``.

        ``lift`` is the difference of the refrigerant temperatures.  Below
        that power the refrigerant loop would destroy negative exergy.
        """
        lift = self._SIGN * (self.T_r_int_K - self.T_r_ext_K)
        if not lift > 0:
            raise ValueError(
                f"{type(self).__name__}: no {self._MODE} temperature lift between refrigerant temperatures "
                f"{self.T_r_int} °C (indoor) and {self.T_r_ext} °C (outdoor), so the Carnot COP is undefined"
            )
        if E_cmp * self.T_r_int_K < self.Q_r_int * lift * (1 - 1e-12):  # the limit itself, but for rounding, passes
            raise ValueError(
                f"{type(self).__name__}: compressor power {E_cmp:.6g} W for {self.Q_r_int:.6g} W at the indoor coil "
                f"is beyond the Carnot limit ({self._MODE} COP {self.T_r_int_K / lift:.6g}) at {self._where()}"
            )

    def _where(self):
        return (
            f"T0={self.T0} °C, T_a_room={self.T_a_room} °C, Q_r_int={self.Q_r_int} W, Q_r_max={self.Q_r_max} W; "
            "the correlation is outside its valid regime"
        )

    def system_update(self):
        """Compute COP, flows, powers and the exergy balance from the current inputs.

        Inputs stay in °C and every derived value is recomputed, so repeated
        calls and changed inputs give the same result as a fresh instance.
        ``Q_r_int == 0`` is Off: every operating output, flow and exergy term
        is 0, and ``X_eff`` is NaN.

        Raises
        ------
        TypeError
            For an input that is not a real number.
        ValueError
            For a NaN or infinite input, a rated capacity or ``COP_ref`` that
            is not positive, a negative load, offsets or temperatures that
            give no heat pump (:meth:`_derive_temperatures`), a COP outside
            the physical limits (:meth:`_checked_correlation`,
            :meth:`_check_carnot`) or a coil heat no catalog air flow can
            carry.
        """
        for result in self._RESULTS:
            self.__dict__.pop(result, None)
        name = type(self).__name__
        as_python_floats(self, self._SCALAR_INPUTS)
        require_finite(self, self._SCALAR_INPUTS)
        for rating in ("Q_r_max", "COP_ref"):
            if rating in self._SCALAR_INPUTS and not getattr(self, rating) > 0:
                raise ValueError(f"{name}.{rating} must be positive, got {getattr(self, rating)}")
        if self.Q_r_int < 0:
            raise ValueError(
                f"{name}: Q_r_int={self.Q_r_int} W must be a non-negative magnitude; "
                "the class sets the mode (cooling or heating)"
            )
        self._derive_temperatures()
        sign = self._SIGN

        self.hp_is_on = self.Q_r_int > 0
        if self.hp_is_on:
            # Volumetric flow rate [m3/s] and fan power [W]; each fan's power heats its own air stream.
            self.dV_int, self.E_fan_int = _air_flow_with_fan_heat(
                self.fan_int, sign * self.Q_r_int, self.dT_a_int, "internal unit"
            )
            self._run()
        else:
            self.COP = self.E_cmp = self.Q_r_ext = 0.0
            self.dV_int = self.E_fan_int = self.dV_ext = self.E_fan_ext = 0.0
        self.Q_a_int = self.Q_r_int + sign * self.E_fan_int  # net heat exchanged with the room air [W]
        self.Q_a_ext = self.Q_r_ext - sign * self.E_fan_ext  # net heat exchanged with the outdoor air [W]
        self.E_tot = self.E_fan_int + self.E_cmp + self.E_fan_ext  # total electric input [W]
        self.COP_sys = self.Q_r_int / self.E_tot if self.hp_is_on else 0.0  # COP of the whole unit [-]
        self._exergy()

    def _exergy(self):
        """Exergy of the refrigerant heat and the air streams, component destructions and the balance dictionary.

        Components: internal unit, refrigerant loop, external unit and the
        mixing of the outdoor exhaust air with the environment.  Their
        destructions add up to ``X_c = X_in - X_out``.  ``X_eff = X_out / X_in``
        is the signed exergy change of the indoor air per electrical watt (the
        service-based definition of enex-analysis-engine#17): cooling air
        towards ``T0`` gives a negative value, which is kept; a unit that is
        off has ``X_eff = NaN``.
        """
        self.X_r_int = self._SIGN * self.Q_r_int * (1 - self.T0_K / self.T_r_int_K)
        self.X_r_ext = -self._SIGN * self.Q_r_ext * (1 - self.T0_K / self.T_r_ext_K)
        self.X_a_int_in = _air_exergy(self.dV_int, self.T_a_int_in_K, self.T0_K)
        self.X_a_int_out = _air_exergy(self.dV_int, self.T_a_int_out_K, self.T0_K)
        self.X_a_ext_in = _air_exergy(self.dV_ext, self.T_a_ext_in_K, self.T0_K)
        self.X_a_ext_out = _air_exergy(self.dV_ext, self.T_a_ext_out_K, self.T0_K)

        # Internal unit
        self.X_in_int = self.E_fan_int + self.X_r_int
        self.X_out_int = self.X_a_int_out - self.X_a_int_in
        self.X_c_int = self.X_in_int - self.X_out_int

        # Closed refrigerant loop
        self.X_in_r = self.E_cmp
        self.X_out_r = self.X_r_int + self.X_r_ext
        self.X_c_r = self.X_in_r - self.X_out_r

        # External unit
        self.X_in_ext = self.E_fan_ext + self.X_r_ext
        self.X_out_ext = self.X_a_ext_out - self.X_a_ext_in
        self.X_c_ext = self.X_in_ext - self.X_out_ext

        # Exhaust air leaving the external unit relaxes to T0 in the environment; its inlet air is at T0, so the
        # destruction is the exergy the outdoor air gained.
        self.X_c_exh = self.X_out_ext

        # Total exergy of ASHP
        self.X_in = self.E_tot
        self.X_out = self.X_out_int
        self.X_c = self.X_in - self.X_out
        # A unit that is off takes in no exergy, so its efficiency is undefined: NaN, not 0.
        self.X_eff = self.X_out / self.X_in if self.hp_is_on else math.nan

        self.exergy_balance = {
            "internal unit": {
                "in": {
                    "$E_{f,int}$": self.E_fan_int,
                    "$X_{r,int}$": self.X_r_int,
                    "$X_{a,int,in}$": self.X_a_int_in,
                },
                "con": {"$X_{c,int}$": self.X_c_int},
                "out": {"$X_{a,int,out}$": self.X_a_int_out},
            },
            "refrigerant loop": {
                "in": {"$E_{cmp}$": self.E_cmp},
                "con": {"$X_{c,r}$": self.X_c_r},
                "out": {"$X_{r,int}$": self.X_r_int, "$X_{r,ext}$": self.X_r_ext},
            },
            "external unit": {
                "in": {
                    "$E_{f,ext}$": self.E_fan_ext,
                    "$X_{r,ext}$": self.X_r_ext,
                    "$X_{a,ext,in}$": self.X_a_ext_in,
                },
                "con": {"$X_{c,ext}$": self.X_c_ext},
                "out": {"$X_{a,ext,out}$": self.X_a_ext_out},
            },
            "exhaust air mixing": {
                "in": {"$X_{a,ext,out}$": self.X_a_ext_out},
                "con": {"$X_{c,exh}$": self.X_c_exh},
                "out": {"$X_{a,ext,in}$": self.X_a_ext_in},
            },
        }


@dataclass
class AirSourceHeatPump_cooling(_AirSourceHeatPump):
    """Air source heat pump model for cooling mode.

    Simulates a single-step refrigerant cycle with indoor/outdoor
    heat exchangers and fans.  Call ``system_update()`` after
    setting operating conditions to compute COP, capacities, and
    component powers.

    Inputs (set as attributes, then call ``system_update()``):

    * ``Q_r_int`` [W] -- heat absorbed by the refrigerant at the indoor
      coil (gross coil capacity, the load passed to the COP correlation);
      must be ``>= 0``.
    * ``T0``, ``T_a_room`` [°C] -- outdoor/dead-state and room air
      temperatures; ``dT_*`` [K] -- approach offsets from which the air
      outlet and refrigerant temperatures are derived on every call.

    The correlation gives the compressor's ``COP = Q_r_int / E_cmp`` from
    ``COP_ref``; the power of the two fans is added to it (``COP_sys =
    Q_r_int / E_tot``).

    The indoor fan's power heats the indoor air stream, so the net heat
    removed from room air is ``Q_a_int = Q_r_int - E_fan_int``.  Likewise
    the outdoor air receives ``Q_a_ext = Q_r_ext + E_fan_ext``.  Kelvin
    values are stored in ``*_K`` attributes; inputs stay in °C, so
    ``system_update()`` may be called repeatedly.
    """

    _SIGN = -1.0
    _MODE = "cooling"
    _SCALAR_INPUTS = (*_AirSourceHeatPump._SCALAR_INPUTS, "COP_ref")

    def __post_init__(self):
        super().__post_init__()
        self.T0 = 32  # environmental (dead-state) and outdoor air temperature [°C]
        self.COP_ref = 4  # rated COP of the correlation, without the fans [-]
        self._derive_temperatures()

    def _run(self):
        self.COP = self._checked_correlation()  # COP of the compressor [-]
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self._check_carnot(self.E_cmp)
        self.Q_r_ext = self.Q_r_int + self.E_cmp  # refrigerant heat at the external unit [W]
        self.dV_ext, self.E_fan_ext = _air_flow_with_fan_heat(
            self.fan_ext, self.Q_r_ext, self.dT_a_ext, "external unit"
        )

    def _correlation(self):
        return calc_ASHP_cooling_COP(self.T_a_int_out_K, self.T_a_ext_in_K, self.Q_r_int, self.Q_r_max, self.COP_ref)


@dataclass
class AirSourceHeatPump_heating(_AirSourceHeatPump):
    """Air source heat pump model for heating mode.

    Mirror of ``AirSourceHeatPump_cooling`` configured for space
    heating.  The condenser rejects heat to the indoor side while
    the evaporator absorbs from outdoor air.

    ``Q_r_int`` [W] is the heat the refrigerant rejects at the indoor coil
    (gross coil capacity, the load passed to the COP correlation); must be
    ``>= 0``.  The indoor fan's power also heats the room air, so the net
    heat delivered to room air is ``Q_a_int = Q_r_int + E_fan_int``; the
    outdoor air gives up ``Q_a_ext = Q_r_ext - E_fan_ext``.  Temperatures
    are inputs in °C with Kelvin twins in ``*_K`` attributes.

    The correlation was fitted to the electricity of whole units (Sustainability
    2023, 15(3), 1880), so it gives ``COP_sys = Q_r_int / E_tot`` with both
    fans inside ``E_tot``.  The compressor takes what the fans leave,
    ``E_cmp = E_tot - E_fan_int - E_fan_ext``, and ``COP = Q_r_int / E_cmp``.
    """

    _SIGN = 1.0
    _MODE = "heating"

    def __post_init__(self):
        super().__post_init__()
        self.T0 = 0  # environmental (dead-state) and outdoor air temperature [°C]
        self._derive_temperatures()

    def _run(self):
        E_tot = self.Q_r_int / self._checked_correlation()  # electricity of the unit, fans included [W]
        # What the room air gains beyond the electricity comes from the outdoor air (first law of the unit).
        Q_a_ext = self.Q_r_int + self.E_fan_int - E_tot
        self.dV_ext = Q_a_ext / (c_a * rho_a * self.dT_a_ext)
        if self.dV_ext > max(self.fan_ext["flow rate"]):
            raise ValueError(
                f"external unit: {Q_a_ext:.6g} W with a {self.dT_a_ext} K air temperature change cannot be carried "
                f"by any air flow in the fan catalog range [0, {max(self.fan_ext['flow rate'])}] m3/s"
            )
        self.E_fan_ext = Fan().get_power(self.fan_ext, self.dV_ext)
        fans = self.E_fan_int + self.E_fan_ext
        if not fans < E_tot:
            raise ValueError(
                f"{type(self).__name__}: the fans take {fans:.6g} W of the {E_tot:.6g} W the correlation gives the "
                "whole unit; larger air temperature changes dT_a_int and dT_a_ext need less air"
            )
        self.E_cmp = E_tot - fans  # compressor power input [W]
        self._check_carnot(self.E_cmp)
        self.COP = self.Q_r_int / self.E_cmp  # COP of the compressor [-]
        self.Q_r_ext = self.Q_r_int - self.E_cmp  # refrigerant heat at the external unit [W]

    def _correlation(self):
        return calc_ASHP_heating_COP(T0=self.T0_K, Q_r_int=self.Q_r_int, Q_r_max=self.Q_r_max)


# class - GroundSourceHeatPump
#
# The combined cooling/heating ground-source model lives in TMHP as
# ``tmhp.gshp_empirical.GroundSourceHeatPumpEmpirical`` (EnergyPlus
# water-to-air EquationFit COP, pygfunction g-function, fixed refrigerant
# approach temperatures).  enex re-exports that class unchanged so there is
# a single source of truth.  It is a different model from
# ``tmhp.GroundSourceHeatPump``, which is a CoolProp refrigerant-cycle model.
class GroundSourceHeatPump(GroundSourceHeatPumpEmpirical):
    """Deprecated name of :class:`GroundSourceHeatPumpEmpirical`.

    Construction emits a :class:`DeprecationWarning`; behaviour and results
    are identical to :class:`GroundSourceHeatPumpEmpirical`.  The old name
    was easy to confuse with the refrigerant-cycle model
    ``tmhp.GroundSourceHeatPump``.
    """

    def __post_init__(self) -> None:
        warnings.warn(
            "enex_analysis.enex_engine.GroundSourceHeatPump is deprecated; use "
            "GroundSourceHeatPumpEmpirical (the same empirical model). It is not the "
            "refrigerant-cycle model tmhp.GroundSourceHeatPump.",
            DeprecationWarning,
            stacklevel=3,
        )
        super().__post_init__()
