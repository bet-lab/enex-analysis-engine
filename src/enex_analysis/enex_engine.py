"""
Energy, Entropy, and Exergy Analysis Engine.

This module contains classes for modeling various energy systems including:
- Domestic hot water systems (electric boiler, gas boiler, heat pump boiler)
- Air source heat pumps (cooling and heating modes)
- Ground source heat pump (re-exported from TMHP; see
  ``GroundSourceHeatPumpEmpirical``)
"""

import math
import warnings
from dataclasses import dataclass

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


def _check_offsets(hp):
    """Reject approach offsets that would reverse heat flow or divide by zero."""
    for name in ("dT_a_int", "dT_r_int", "dT_a_ext", "dT_r_ext"):
        if not getattr(hp, name) > 0:
            raise ValueError(f"{type(hp).__name__}.{name} must be positive, got {getattr(hp, name)}")
    if not (hp.dT_r_int > hp.dT_a_int and hp.dT_r_ext > hp.dT_a_ext):
        raise ValueError(
            f"{type(hp).__name__}: refrigerant offsets must exceed the air offsets so the refrigerant "
            f"stays beyond the air outlet (dT_r_int={hp.dT_r_int}, dT_a_int={hp.dT_a_int}, "
            f"dT_r_ext={hp.dT_r_ext}, dT_a_ext={hp.dT_a_ext})"
        )


def _set_kelvin(hp):
    """Set the Kelvin twins (``*_K``) of all air-source temperatures [°C]."""
    hp.T0_K = cu.C2K(hp.T0)
    hp.T_a_room_K = cu.C2K(hp.T_a_room)
    hp.T_a_int_in_K = cu.C2K(hp.T_a_int_in)
    hp.T_a_int_out_K = cu.C2K(hp.T_a_int_out)
    hp.T_r_int_K = cu.C2K(hp.T_r_int)
    hp.T_a_ext_in_K = cu.C2K(hp.T_a_ext_in)
    hp.T_a_ext_out_K = cu.C2K(hp.T_a_ext_out)
    hp.T_r_ext_K = cu.C2K(hp.T_r_ext)
    coldest = min(hp.T0_K, hp.T_a_room_K, hp.T_r_int_K, hp.T_r_ext_K)
    if not coldest > 0:
        raise ValueError(
            f"{type(hp).__name__}: absolute temperatures must be positive "
            f"(T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, lowest derived {coldest} K)"
        )


def _check_cop(hp, mode):
    """Reject a COP that no real heat pump can have at these refrigerant temperatures.

    The ``tmhp.cop`` correlations document no fitted temperature range (only
    the part-load ratio is clamped to [0.2, 1]), so the guard uses physical
    limits only: cooling COP must be positive, heating COP at least 1, and
    neither may exceed the Carnot COP between the two refrigerant
    temperatures (otherwise the refrigerant loop would destroy negative
    exergy).
    """
    cop = hp.COP
    inputs = f"T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, Q_r_int={hp.Q_r_int} W, Q_r_max={hp.Q_r_max} W" + (
        f", COP_ref={hp.COP_ref}" if mode == "cooling" else ""
    )
    minimum, rule = (1.0, ">= 1") if mode == "heating" else (0.0, "> 0")
    if not (cop >= minimum if mode == "heating" else cop > minimum):
        raise ValueError(
            f"{type(hp).__name__}: {mode} COP {cop:.6g} from calc_ASHP_{mode}_COP is not physical "
            f"(must be {rule}; compressor power would be {hp.Q_r_int / cop if cop else float('inf'):.6g} W). "
            f"The correlation is outside its valid regime at {inputs}."
        )
    # Temperature lift from the cold to the hot refrigerant side; the indoor
    # refrigerant is the hot side in heating and the cold side in cooling.
    lift = (hp.T_r_int_K - hp.T_r_ext_K) if mode == "heating" else (hp.T_r_ext_K - hp.T_r_int_K)
    cop_carnot = hp.T_r_int_K / lift if lift > 0 else math.inf
    if cop > cop_carnot:
        raise ValueError(
            f"{type(hp).__name__}: {mode} COP {cop:.6g} exceeds the Carnot limit {cop_carnot:.6g} between "
            f"refrigerant temperatures {hp.T_r_int} °C and {hp.T_r_ext} °C at {inputs}."
        )


def _air_flow_with_fan_heat(fan, coil_heat_to_air, dT_air, unit):
    """Air flow [m3/s] and fan power [W] of one unit with the fan's heat in the air stream.

    The fan's electrical power ends up as heat in the air it moves, so the air
    enthalpy change is ``coil_heat_to_air + E_fan``:
    ``c_a * rho_a * dV * dT_air = |coil_heat_to_air + E_fan(dV)|``, where
    ``coil_heat_to_air`` is signed (positive when the coil heats the air) and
    ``dT_air`` is the magnitude of the air temperature change.  Solved by
    fixed-point iteration; the fan power is a small fraction of the coil heat.
    """
    capacity = c_a * rho_a * dT_air
    dV = abs(coil_heat_to_air) / capacity
    for _ in range(100):
        E_fan = Fan().get_power(fan, dV)
        air_heat = coil_heat_to_air + E_fan
        if coil_heat_to_air * air_heat <= 0:
            raise ValueError(
                f"{unit} fan heat {E_fan:.6g} W cancels the coil heat {coil_heat_to_air:.6g} W; "
                "no air flow gives the prescribed outlet temperature"
            )
        dV_new = abs(air_heat) / capacity
        if abs(dV_new - dV) <= 1e-13 * dV_new:
            return dV_new, Fan().get_power(fan, dV_new)
        dV = dV_new
    raise ValueError(f"{unit} air flow with fan heat did not converge (last {dV} m3/s)")


# class - AirSourceHeatPump
@dataclass
class AirSourceHeatPump_cooling:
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

    The indoor fan's power heats the indoor air stream, so the net heat
    removed from room air is ``Q_a_int = Q_r_int - E_fan_int``.  Likewise
    the outdoor air receives ``Q_a_ext = Q_r_ext + E_fan_ext``.  Kelvin
    values are stored in ``*_K`` attributes; inputs stay in °C, so
    ``system_update()`` may be called repeatedly.
    """

    def __post_init__(self):
        # fan
        self.fan_int = Fan().fan1
        self.fan_ext = Fan().fan2

        # COP
        self.Q_r_max = 20000  # [W]

        # temperature inputs [°C]
        self.T0 = 32  # environmental (dead-state) and outdoor air temperature [°C]
        self.T_a_room = 20  # room air temperature [°C]

        # approach offsets [K]: outlet and refrigerant temperatures are derived
        # from the current T0 and T_a_room on every system_update()
        self.dT_a_int = 10  # room air minus internal unit air outlet [K]
        self.dT_r_int = 15  # room air minus internal unit refrigerant [K]
        self.dT_a_ext = 10  # external unit air outlet minus outdoor air [K]
        self.dT_r_ext = 15  # external unit refrigerant minus outdoor air [K]
        self._derive_temperatures()

        # load
        self.Q_r_int = 6000  # [W]

        # COP의 reference로 삼을 수 있는 값
        self.COP_ref = 4

    def _derive_temperatures(self):
        """Derive outlet/refrigerant temperatures [°C] and Kelvin values from the current inputs."""
        _check_offsets(self)
        self.T_a_int_in = self.T_a_room  # internal unit air inlet temperature [°C]
        self.T_a_int_out = self.T_a_room - self.dT_a_int  # internal unit air outlet temperature [°C]
        self.T_r_int = self.T_a_room - self.dT_r_int  # internal unit refrigerant temperature [°C]
        self.T_a_ext_in = self.T0  # external unit air inlet temperature [°C]
        self.T_a_ext_out = self.T0 + self.dT_a_ext  # external unit air outlet temperature [°C]
        self.T_r_ext = self.T0 + self.dT_r_ext  # external unit refrigerant temperature [°C]
        _set_kelvin(self)

    def system_update(self):
        # Inputs stay in °C; every Kelvin value is recomputed, so repeated
        # calls and changed inputs give the same result as a fresh instance.
        self._derive_temperatures()

        # others
        self.COP = calc_ASHP_cooling_COP(
            self.T_a_int_out_K,
            self.T_a_ext_in_K,
            self.Q_r_int,
            self.Q_r_max,
            self.COP_ref,
        )  # COP [-]
        _check_cop(self, "cooling")
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int + self.E_cmp  # heat transfer from external unit to refrigerant [W]

        # internal, external unit: volumetric flow rate [m3/s] and fan power [W].
        # Each fan's power heats its own air stream.
        self.dV_int, self.E_fan_int = _air_flow_with_fan_heat(
            self.fan_int, -self.Q_r_int, self.dT_a_int, "internal unit"
        )
        self.dV_ext, self.E_fan_ext = _air_flow_with_fan_heat(
            self.fan_ext, self.Q_r_ext, self.dT_a_ext, "external unit"
        )
        self.Q_a_int = self.Q_r_int - self.E_fan_int  # net heat removed from room air [W]
        self.Q_a_ext = self.Q_r_ext + self.E_fan_ext  # heat given to outdoor air [W]
        self.E_tot = self.E_fan_int + self.E_cmp + self.E_fan_ext  # total electric input [W]

        # System COP
        self.COP_sys = self.Q_r_int / (self.E_fan_int + self.E_fan_ext + self.E_cmp)

        # exergy result
        self.X_a_int_in = (
            c_a
            * rho_a
            * self.dV_int
            * ((self.T_a_int_in_K - self.T0_K) - self.T0_K * math.log(self.T_a_int_in_K / self.T0_K))
        )
        self.X_a_int_out = (
            c_a
            * rho_a
            * self.dV_int
            * ((self.T_a_int_out_K - self.T0_K) - self.T0_K * math.log(self.T_a_int_out_K / self.T0_K))
        )
        self.X_a_ext_in = (
            c_a
            * rho_a
            * self.dV_ext
            * ((self.T_a_ext_in_K - self.T0_K) - self.T0_K * math.log(self.T_a_ext_in_K / self.T0_K))
        )
        self.X_a_ext_out = (
            c_a
            * rho_a
            * self.dV_ext
            * ((self.T_a_ext_out_K - self.T0_K) - self.T0_K * math.log(self.T_a_ext_out_K / self.T0_K))
        )

        self.X_r_int = -self.Q_r_int * (1 - self.T0_K / self.T_r_int_K)
        self.X_r_ext = self.Q_r_ext * (1 - self.T0_K / self.T_r_ext_K)

        # Internal unit of ASHP
        self.X_in_int = self.E_fan_int + self.X_r_int
        self.X_out_int = self.X_a_int_out - self.X_a_int_in
        self.X_c_int = self.X_in_int - self.X_out_int

        # Closed refrigerant loop system of ASHP
        self.X_in_r = self.E_cmp
        self.X_out_r = self.X_r_int + self.X_r_ext
        self.X_c_r = self.X_in_r - self.X_out_r

        # External unit of ASHP
        self.X_in_ext = self.E_fan_ext + self.X_r_ext
        self.X_out_ext = self.X_a_ext_out - self.X_a_ext_in
        self.X_c_ext = self.X_in_ext - self.X_out_ext

        # Total exergy of ASHP
        self.X_in = self.E_fan_int + self.E_cmp + self.E_fan_ext
        self.X_out = self.X_a_int_out - self.X_a_int_in
        self.X_c = self.X_in - self.X_out

        self.X_eff = self.X_out / self.X_in

        ## Exergy Balance ========================================
        self.exergy_balance = {}
        # Internal Unit
        self.exergy_balance["internal unit"] = {
            "in": {
                "$E_{f,int}$": self.E_fan_int,
                "$X_{r,int}$": self.X_r_int,
            },
            "con": {
                "$X_{c,int}$": self.X_c_int,
            },
            "out": {
                "$X_{a,int,out}$": self.X_a_int_out,
                "$X_{a,int,in}$": self.X_a_int_in,
            },
        }

        # Refrigerant
        self.exergy_balance["refrigerant loop"] = {
            "in": {
                "$E_{cmp}$": self.E_cmp,
            },
            "con": {
                "$X_{c,r}$": self.X_c_r,
            },
            "out": {
                "$X_{r,int}$": self.X_r_int,
                "$X_{r,ext}$": self.X_r_ext,
            },
        }

        # External Unit
        self.exergy_balance["external unit"] = {
            "in": {
                "$E_{f,ext}$": self.E_fan_ext,
                "$X_{r,ext}$": self.X_r_ext,
            },
            "con": {
                "$X_{c,ext}$": self.X_c_ext,
            },
            "out": {
                "$X_{a,ext,out}$": self.X_a_ext_out,
                "$X_{a,ext,in}$": self.X_a_ext_in,
            },
        }


@dataclass
class AirSourceHeatPump_heating:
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
    """

    def __post_init__(self):

        # fan
        self.fan_int = Fan().fan1
        self.fan_ext = Fan().fan2

        # COP
        self.Q_r_max = 20000  # maximum heating capacity [W]

        # temperature inputs [°C]
        self.T0 = 0  # environmental (dead-state) and outdoor air temperature [°C]
        self.T_a_room = 20  # room air temperature [°C]

        # approach offsets [K]: outlet and refrigerant temperatures are derived
        # from the current T0 and T_a_room on every system_update()
        self.dT_a_int = 10  # internal unit air outlet minus room air [K]
        self.dT_r_int = 15  # internal unit refrigerant minus room air [K]
        self.dT_a_ext = 10  # outdoor air minus external unit air outlet [K]
        self.dT_r_ext = 15  # outdoor air minus external unit refrigerant [K]
        self._derive_temperatures()

        # load
        self.Q_r_int = 6000  # [W]

    def _derive_temperatures(self):
        """Derive outlet/refrigerant temperatures [°C] and Kelvin values from the current inputs."""
        _check_offsets(self)
        self.T_a_int_in = self.T_a_room  # internal unit air inlet temperature [°C]
        self.T_a_int_out = self.T_a_room + self.dT_a_int  # internal unit air outlet temperature [°C]
        self.T_r_int = self.T_a_room + self.dT_r_int  # internal unit refrigerant temperature [°C]
        self.T_a_ext_in = self.T0  # external unit air inlet temperature [°C]
        self.T_a_ext_out = self.T0 - self.dT_a_ext  # external unit air outlet temperature [°C]
        self.T_r_ext = self.T0 - self.dT_r_ext  # external unit refrigerant temperature [°C]
        _set_kelvin(self)

    def system_update(self):
        # Inputs stay in °C; every Kelvin value is recomputed, so repeated
        # calls and changed inputs give the same result as a fresh instance.
        self._derive_temperatures()

        # others
        self.COP = calc_ASHP_heating_COP(T0=self.T0_K, Q_r_int=self.Q_r_int, Q_r_max=self.Q_r_max)  # COP [-]
        _check_cop(self, "heating")
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int - self.E_cmp  # heat transfer from external unit to refrigerant [W]

        # internal, external unit: volumetric flow rate [m3/s] and fan power [W].
        # Each fan's power heats its own air stream.
        self.dV_int, self.E_fan_int = _air_flow_with_fan_heat(
            self.fan_int, self.Q_r_int, self.dT_a_int, "internal unit"
        )
        self.dV_ext, self.E_fan_ext = _air_flow_with_fan_heat(
            self.fan_ext, -self.Q_r_ext, self.dT_a_ext, "external unit"
        )
        self.Q_a_int = self.Q_r_int + self.E_fan_int  # net heat delivered to room air [W]
        self.Q_a_ext = self.Q_r_ext - self.E_fan_ext  # net heat taken from outdoor air [W]
        self.E_tot = self.E_fan_int + self.E_cmp + self.E_fan_ext  # total electric input [W]

        # System COP
        self.COP_sys = self.Q_r_int / (self.E_fan_int + self.E_fan_ext + self.E_cmp)

        # exergy result
        self.X_a_int_in = (
            c_a
            * rho_a
            * self.dV_int
            * ((self.T_a_int_in_K - self.T0_K) - self.T0_K * math.log(self.T_a_int_in_K / self.T0_K))
        )
        self.X_a_int_out = (
            c_a
            * rho_a
            * self.dV_int
            * ((self.T_a_int_out_K - self.T0_K) - self.T0_K * math.log(self.T_a_int_out_K / self.T0_K))
        )
        self.X_a_ext_in = (
            c_a
            * rho_a
            * self.dV_ext
            * ((self.T_a_ext_in_K - self.T0_K) - self.T0_K * math.log(self.T_a_ext_in_K / self.T0_K))
        )
        self.X_a_ext_out = (
            c_a
            * rho_a
            * self.dV_ext
            * ((self.T_a_ext_out_K - self.T0_K) - self.T0_K * math.log(self.T_a_ext_out_K / self.T0_K))
        )

        self.X_r_int = self.Q_r_int * (1 - self.T0_K / self.T_r_int_K)
        self.X_r_ext = -self.Q_r_ext * (1 - self.T0_K / self.T_r_ext_K)

        # Internal unit of ASHP
        self.X_in_int = self.E_fan_int + self.X_r_int
        self.X_out_int = self.X_a_int_out - self.X_a_int_in
        self.X_c_int = self.E_fan_int + self.X_r_int - (self.X_a_int_out - self.X_a_int_in)

        # Refrigerant loop of ASHP
        self.X_in_r = self.E_cmp
        self.X_out_r = self.X_r_int + self.X_r_ext
        self.X_c_r = self.E_cmp - (self.X_r_int + self.X_r_ext)

        # External unit of ASHP
        self.X_in_ext = self.E_fan_ext + self.X_r_ext
        self.X_out_ext = self.X_a_ext_out - self.X_a_ext_in
        self.X_c_ext = self.E_fan_ext + self.X_r_ext - (self.X_a_ext_out - self.X_a_ext_in)

        # Total exergy of ASHP
        self.X_in = self.E_fan_int + self.E_cmp + self.E_fan_ext
        self.X_out = self.X_a_int_out - self.X_a_int_in
        self.X_c = self.X_in - self.X_out

        self.X_eff = self.X_out / self.X_in

        ## Exergy Balance ========================================
        self.exergy_balance = {}

        # Internal Unit of ASHP
        self.exergy_balance["internal unit"] = {
            "in": {
                "$E_{f,int}$": self.E_fan_int,
                "$X_{r,int}$": self.X_r_int,
            },
            "con": {
                "$X_{c,int}$": self.X_c_int,
            },
            "out": {
                "$X_{a,int,out}$": self.X_a_int_out,
                "$X_{a,int,in}$": self.X_a_int_in,
            },
        }

        # Refrigerant loop of ASHP
        self.exergy_balance["refrigerant loop"] = {
            "in": {
                "$E_{cmp}$": self.E_cmp,
            },
            "con": {
                "$X_{c,r}$": self.X_c_r,
            },
            "out": {
                "$X_{r,int}$": self.X_r_int,
                "$X_{r,ext}$": self.X_r_ext,
            },
        }

        # External Unit of ASHP
        self.exergy_balance["external unit"] = {
            "in": {
                "$E_{f,ext}$": self.E_fan_ext,
                "$X_{r,ext}$": self.X_r_ext,
            },
            "con": {
                "$X_{c,ext}$": self.X_c_ext,
            },
            "out": {
                "$X_{a,ext,out}$": self.X_a_ext_out,
                "$X_{a,ext,in}$": self.X_a_ext_in,
            },
        }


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
