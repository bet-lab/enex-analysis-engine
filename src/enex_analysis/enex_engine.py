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


# class - AirSourceHeatPump
@dataclass
class AirSourceHeatPump_cooling:
    """Air source heat pump model for cooling mode.

    Simulates a single-step refrigerant cycle with indoor/outdoor
    heat exchangers and fans.  Call ``system_update()`` after
    setting operating conditions to compute COP, capacities, and
    component powers.
    """

    def __post_init__(self):
        # fan
        self.fan_int = Fan().fan1
        self.fan_ext = Fan().fan2

        # COP
        self.Q_r_max = 20000  # [W]

        # temperature
        self.T0 = 32  # environmental temperature [°C]
        self.T_a_room = 20  # room air temperature [°C]

        self.T_r_int = self.T_a_room - 15  # internal unit refrigerant temperature [°C]
        self.T_a_int_out = self.T_a_room - 10  # internal unit air outlet temperature [°C]

        self.T_a_ext_out = self.T0 + 10  # external unit air outlet temperature [°C]
        self.T_r_ext = self.T0 + 15  # external unit refrigerant temperature [°C]

        # load
        self.Q_r_int = 6000  # [W]

        # COP의 reference로 삼을 수 있는 값
        self.COP_ref = 4

    def system_update(self):
        # Celcius to Kelvin
        self.T0 = cu.C2K(self.T0)
        self.T_a_room = cu.C2K(self.T_a_room)
        self.T_a_int_out = cu.C2K(self.T_a_int_out)
        self.T_a_ext_out = cu.C2K(self.T_a_ext_out)
        self.T_r_int = cu.C2K(self.T_r_int)
        self.T_r_ext = cu.C2K(self.T_r_ext)

        # temperature
        self.T_a_int_in = self.T_a_room  # internal unit air inlet temperature [K]
        self.T_a_ext_in = self.T0  # external unit air inlet temperature [K]

        # others
        self.COP = calc_ASHP_cooling_COP(
            self.T_a_int_out,
            self.T_a_ext_in,
            self.Q_r_int,
            self.Q_r_max,
            self.COP_ref,
        )  # COP [-]
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int + self.E_cmp  # heat transfer from external unit to refrigerant [W]

        # internal, external unit
        self.dV_int = self.Q_r_int / (
            c_a * rho_a * (abs(self.T_a_int_out - self.T_a_int_in))
        )  # volumetric flow rate of internal unit [m3/s]
        self.dV_ext = self.Q_r_ext / (
            c_a * rho_a * (abs(self.T_a_ext_out - self.T_a_ext_in))
        )  # volumetric flow rate of external unit [m3/s]

        # fan power
        self.E_fan_int = Fan().get_power(self.fan_int, self.dV_int)  # power input of internal unit fan [W]
        self.E_fan_ext = Fan().get_power(self.fan_ext, self.dV_ext)  # power input of external unit fan [W]

        # System COP
        self.COP_sys = self.Q_r_int / (self.E_fan_int + self.E_fan_ext + self.E_cmp)

        # exergy result
        self.X_a_int_in = (
            c_a * rho_a * self.dV_int * ((self.T_a_int_in - self.T0) - self.T0 * math.log(self.T_a_int_in / self.T0))
        )
        self.X_a_int_out = (
            c_a * rho_a * self.dV_int * ((self.T_a_int_out - self.T0) - self.T0 * math.log(self.T_a_int_out / self.T0))
        )
        self.X_a_ext_in = (
            c_a * rho_a * self.dV_ext * ((self.T_a_ext_in - self.T0) - self.T0 * math.log(self.T_a_ext_in / self.T0))
        )
        self.X_a_ext_out = (
            c_a * rho_a * self.dV_ext * ((self.T_a_ext_out - self.T0) - self.T0 * math.log(self.T_a_ext_out / self.T0))
        )

        self.X_r_int = -self.Q_r_int * (1 - self.T0 / self.T_r_int)
        self.X_r_ext = self.Q_r_ext * (1 - self.T0 / self.T_r_ext)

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
    """

    def __post_init__(self):

        # fan
        self.fan_int = Fan().fan1
        self.fan_ext = Fan().fan2

        # COP
        self.Q_r_max = 20000  # maximum heating capacity [W]

        # temperature
        self.T0 = 0  # environmental temperature [°C]
        self.T_a_room = 20  # room air temperature [°C]

        self.T_r_int = self.T_a_room + 15  # internal unit refrigerant temperature [°C]
        self.T_a_int_out = self.T_a_room + 10  # internal unit air outlet temperature [°C]

        self.T_a_ext_out = self.T0 - 10  # external unit air outlet temperature [°C]
        self.T_r_ext = self.T0 - 15  # external unit refrigerant temperature [°C]

        # load
        self.Q_r_int = 6000  # [W]

    def system_update(self):

        # Celcius to Kelvin
        self.T0 = cu.C2K(self.T0)
        self.T_a_room = cu.C2K(self.T_a_room)
        self.T_a_int_out = cu.C2K(self.T_a_int_out)
        self.T_a_ext_out = cu.C2K(self.T_a_ext_out)
        self.T_r_int = cu.C2K(self.T_r_int)
        self.T_r_ext = cu.C2K(self.T_r_ext)

        # temperature
        self.T_a_int_in = self.T_a_room
        self.T_a_ext_in = self.T0  # external unit air inlet temperature [K]

        # others
        self.COP = calc_ASHP_heating_COP(T0=self.T0, Q_r_int=self.Q_r_int, Q_r_max=self.Q_r_max)  # COP [-]
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int - self.E_cmp  # heat transfer from external unit to refrigerant [W]

        # internal, external unit
        self.dV_int = self.Q_r_int / (
            c_a * rho_a * abs(self.T_a_int_out - self.T_a_int_in)
        )  # volumetric flow rate of internal unit [m3/s]
        self.dV_ext = self.Q_r_ext / (
            c_a * rho_a * abs(self.T_a_ext_out - self.T_a_ext_in)
        )  # volumetric flow rate of external unit [m3/s]

        # fan power
        self.E_fan_int = Fan().get_power(self.fan_int, self.dV_int)  # power input of internal unit fan [W]
        self.E_fan_ext = Fan().get_power(self.fan_ext, self.dV_ext)  # power input of external unit fan [W]

        # System COP
        self.COP_sys = self.Q_r_int / (self.E_fan_int + self.E_fan_ext + self.E_cmp)

        # exergy result
        self.X_a_int_in = (
            c_a * rho_a * self.dV_int * ((self.T_a_int_in - self.T0) - self.T0 * math.log(self.T_a_int_in / self.T0))
        )
        self.X_a_int_out = (
            c_a * rho_a * self.dV_int * ((self.T_a_int_out - self.T0) - self.T0 * math.log(self.T_a_int_out / self.T0))
        )
        self.X_a_ext_in = (
            c_a * rho_a * self.dV_ext * ((self.T_a_ext_in - self.T0) - self.T0 * math.log(self.T_a_ext_in / self.T0))
        )
        self.X_a_ext_out = (
            c_a * rho_a * self.dV_ext * ((self.T_a_ext_out - self.T0) - self.T0 * math.log(self.T_a_ext_out / self.T0))
        )

        self.X_r_int = self.Q_r_int * (1 - self.T0 / self.T_r_int)
        self.X_r_ext = -self.Q_r_ext * (1 - self.T0 / self.T_r_ext)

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
