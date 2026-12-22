import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .._inputs import as_python_floats, require_finite
from ..tmhp import calc_util as cu
from ..tmhp.constants import sigma
from ..tmhp.heat_transfer import VERTICAL_PLATE_CORRELATIONS, calc_h_vertical_plate

# Steady-state tolerance as a fraction of the electric input (see ``system_update``).  A power, unlike the
# temperature change per step, does not shrink with the time step.
_STEADY_RTOL = 1e-6
_MAX_STEPS = 10000

# The values of one step: each has a history ``<name>_list``, and the attribute ``<name>`` holds the last step's.
_SAMPLE = (
    "T_hb",
    "T_hs",
    "E_heater",
    "Q_st",
    "Q_cond",
    "Q_conv",
    "Q_rad_hs",
    "Q_rad_rs",
    "S_st",
    "S_heater",
    "S_cond",
    "S_conv",
    "S_rad_rs",
    "S_rad_hs",
    "S_g_hb",
    "S_g_hs",
    "X_st",
    "X_heater",
    "X_cond",
    "X_conv",
    "X_rad_rs",
    "X_rad_hs",
    "X_c_hb",
    "X_c_hs",
)
_RESULTS = (
    *("time", "h_cp", "X_eff", "X_ratio_out_gross", "energy_balance", "entropy_balance", "exergy_balance"),
    *(name for name in _SAMPLE if name != "E_heater"),  # an input as well
    *(f"{name}_list" for name in _SAMPLE),
)


@dataclass
class ElectricHeater:
    # Scalar inputs that ``system_update`` converts to Python ``float``.
    _SCALAR_INPUTS = (
        "c",
        "rho",
        "k",
        "D",
        "H",
        "W",
        "E_heater",
        "T0",
        "T_mr",
        "T_init",
        "T_a_room",
        "epsilon_hs",
        "epsilon_rs",
        "dt",
    )

    def __post_init__(self):

        # hb: heater body
        # hs: heater surface
        # ms: room surface

        # Heater material properties (냉간압연 탄소강판 SPCC)
        self.c = 500  # [J/kgK]
        self.rho = 7800  # [kg/m3]
        self.k = 50  # [W/mK]

        # Heater geometry [m]
        self.D = 0.005
        self.H = 0.8
        self.W = 1.0

        # Electricity input to the heater [W]
        self.E_heater = 1000

        # Temperature [°C]
        self.T0 = 0
        self.T_mr = 15
        self.T_init = 20  # Initial temperature of the heater [°C]
        self.T_a_room = 20  # Indoor air temperature [°C]

        # Emissivity [-]
        self.epsilon_hs = 1  # hs: heater surface
        self.epsilon_rs = 1  # rs: room surface

        # Natural convection: "churchill_chu", "churchill_chu_laminar", "mcadams", "alamdari_hammond" or
        # "awbi_hatton" (see ``system_update``)
        self.convection_correlation = "churchill_chu"

        # Time step [s]
        self.dt = 10

    def system_update(self):
        """March the heater from ``T_init`` to steady state with time step ``dt``.

        Inputs stay in °C (``T0``, ``T_mr``, ``T_init``, ``T_a_room``); Kelvin
        twins are stored in ``*_K`` attributes, so repeated calls give the same
        result.  Each step solves the body and surface energy balances
        implicitly (a bracketed scalar root in ``T_hs``), with the convection
        coefficient of the surface temperature the step starts from.  The
        conduction layer between the body and the surface belongs to the
        surface control volume.

        Every heat flow ``Q`` crossing a boundary at temperature ``T`` carries
        entropy ``Q / T`` and exergy ``Q - T0 * S``.  The reported radiation
        uses the blackbody split relative to ``T0`` (energy
        ``A*eps*sigma*(T**4 - T0**4)``, entropy ``4/3*A*eps*sigma*(T**3 -
        T0**3)``); the heat balance uses the net exchange between surface and
        room, which does not depend on ``T0``.  Body storage uses the exact
        finite-step entropy ``C*V*ln(T_new/T_old)/dt``.  Hence each destruction
        equals ``T0 * S_gen`` and ``S_gen >= 0``.

        ``X_eff = (X_rad_hs + X_conv - X_rad_rs) / E_heater`` is the *net*
        exergy the heater delivers to the room per electrical watt of the
        final step: surface radiation plus convection minus the room
        radiation ``X_rad_rs`` the surface receives (service-based definition,
        enex-analysis-engine#17); 0.138 at 10 W, ``T0 = -20`` °C and 20 °C room
        surfaces.  ``X_ratio_out_gross = (X_rad_hs + X_conv) / E_heater`` is
        the former ``X_eff``: ``X_rad_hs`` includes the room radiation the
        surface re-emits, so it can exceed 1 at low power (2.414 there).

        The history lists hold one sample per implicit (backward Euler) step:
        ``time[k] = (k + 1) * dt`` is the end of step ``k``, ``T_hb_list[k]``
        and ``T_hs_list[k]`` are the temperatures at that time, and every flow
        in the ``*_list`` histories is the one of the step ending there.  The
        initial state ``T_init`` at time 0 is not a sample.

        The march ends when, at the end of a step,

        1. the body stores almost nothing: ``|Q_st| <= 1e-6 * E_heater``;
        2. the steady surface balance closes at the step's own surface
           temperature: ``|E_heater + net radiation - A*h(T_hs)*(T_hs -
           T_a_room)| <= 1e-6 * E_heater``.

        The second test re-evaluates ``h`` because a step uses the coefficient
        of the surface temperature it starts from: a light body stores almost
        nothing while that coefficient still changes.  The loss of the surface
        rises with its temperature for every correlation, so an input has one
        steady state, whatever ``T_init`` is.

        The number of steps depends on ``dt``: the default heater needs 903
        steps at 10 s and 8969 at 1 s.

        ``convection_correlation`` names the natural-convection correlation of
        ``tmhp.heat_transfer.calc_h_vertical_plate``, whose docstring gives
        the equations and sources.  No choice is exact: the surfaces of this
        heater have Rayleigh numbers of about 1e8 to 3e9, where the air layer
        turns turbulent and published correlations differ by up to a factor of
        2.  At 1000 W and otherwise default inputs:

        ===========================  ===========  =======  ========
        ``convection_correlation``   T_hs [°C]    h_cp     X_eff
        ===========================  ===========  =======  ========
        ``"churchill_chu"``          68.3         5.08     0.1614
        ``"churchill_chu_laminar"``  73.2         3.76     0.1654
        ``"mcadams"``                71.2         4.26     0.1639
        ``"alamdari_hammond"``       68.9         4.89     0.1619
        ``"awbi_hatton"``            66.3         5.69     0.1594
        ===========================  ===========  =======  ========

        ``"churchill_chu"`` (default) is one equation for laminar and
        turbulent flow.  ``"churchill_chu_laminar"`` is for a surface that
        stays laminar in still air, up to a Rayleigh number of 1e9 (1.9e9 in
        the table, so its convection is too small there), ``"mcadams"`` has the coefficients of
        earlier versions, ``"alamdari_hammond"`` is made for the surfaces of
        rooms, and ``"awbi_hatton"`` was measured on heated walls of a
        room-sized chamber and includes the air movement of the room.  The
        model does not check that a correlation is within its own range.

        Raises
        ------
        TypeError
            For an input that is not a real number.
        ValueError
            For a NaN or infinite input; a power, time step, material property
            or dimension that is not positive; a temperature at or below
            absolute zero; an emissivity outside [0, 1]; an unknown
            ``convection_correlation``; or a step that carries
            the surface to a temperature where the convection correlation has
            no value (a shorter ``dt`` helps).
        RuntimeError
            If the march is not steady after 10000 steps.
        """
        for name in _RESULTS:  # a run that fails leaves no result of an earlier one
            self.__dict__.pop(name, None)
        as_python_floats(self, self._SCALAR_INPUTS)
        require_finite(self, self._SCALAR_INPUTS)
        for name in ("c", "rho", "k", "D", "H", "W", "E_heater", "dt"):
            if not getattr(self, name) > 0:
                raise ValueError(f"ElectricHeater.{name} must be positive, got {getattr(self, name)}")
        for name in ("epsilon_hs", "epsilon_rs"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(
                    f"ElectricHeater.{name} is an emissivity and must lie in [0, 1], got {getattr(self, name)}"
                )
        if self.convection_correlation not in VERTICAL_PLATE_CORRELATIONS:
            raise ValueError(
                f"ElectricHeater.convection_correlation must be one of {', '.join(VERTICAL_PLATE_CORRELATIONS)}, "
                f"got {self.convection_correlation!r}"
            )
        for name in ("T0", "T_mr", "T_init", "T_a_room"):
            kelvin = cu.C2K(getattr(self, name))
            if not kelvin > 0:
                raise ValueError(
                    f"ElectricHeater.{name} = {getattr(self, name)} °C is at or below absolute zero; "
                    "absolute temperatures must be positive"
                )
            setattr(self, f"{name}_K", kelvin)
        self._march()
        self._store_balances()

    def _convection_coefficient(self, T_hs, step):
        """Coefficient of the TMHP vertical-plate correlation at surface ``T_hs`` [W/m²K] after ``step`` steps."""
        try:
            h = float(
                calc_h_vertical_plate(
                    T_hs, self.T_a_room_K, self.H, correlation=self.convection_correlation, width=self.W
                )
            )
        except (TypeError, ValueError, ArithmeticError):  # e.g. a complex Nusselt number beyond the air properties
            h = math.nan
        if not h >= 0.0:
            raise ValueError(
                f"ElectricHeater: the natural-convection correlation has no value at the surface temperature "
                f"{T_hs:.6g} K reached after {step} steps of dt = {self.dt} s (room air {self.T_a_room_K:.6g} K, "
                f"H = {self.H} m); a shorter dt keeps each step closer to the previous surface temperature"
            )
        return h

    def _march(self):
        """March the body and surface to steady state, one sample per step (see ``system_update``)."""
        self.time = []
        for name in _SAMPLE:
            setattr(self, f"{name}_list", [])

        T0, T_mr, T_air, E = self.T0_K, self.T_mr_K, self.T_a_room_K, self.E_heater
        T_hb = T_hs = self.T_init_K  # hb: heater body, hs: heater surface

        self.C = self.c * self.rho  # volumetric heat capacity [J/m³K]
        self.A = self.H * self.W * 2  # double side
        self.V = self.H * self.W * self.D
        self.K_cond = self.k / (self.D / 2)  # conductance [W/m²K]
        rad = self.A * self.epsilon_hs * self.epsilon_rs * sigma  # radiative exchange factor [W/K⁴]

        # Body balance per step, linear in T_hb: a*(T_hb - T_hb_old) + b*(T_hb - T_hs) = E_heater.
        a = self.C * self.V / self.dt  # storage conductance [W/K]
        b = self.A * self.K_cond  # body-to-surface conductance [W/K]

        def conduction(T_hs, T_hb_old):
            """Heat from the body to the surface [W], with the body temperature eliminated from its balance."""
            return b / (a + b) * (E + a * (T_hb_old - T_hs))

        def net_radiation(T_hs):
            """Net radiation from the room surfaces to the heater surface [W]."""
            return rad * (T_mr - T_hs) * (T_mr + T_hs) * (T_mr**2 + T_hs**2)

        # Radiation of the room surfaces and its entropy, gross against T0: reported, not used in the balance.
        Q_rad_rs = rad * (T_mr**4 - T0**4)
        S_rad_rs = 4 / 3 * rad * (T_mr**3 - T0**3)

        h_next = self._convection_coefficient(T_hs, 0)
        for step in range(1, _MAX_STEPS + 1):
            self.h_cp, T_hb_old = h_next, T_hb

            def surface_residual(T_hs, h=h_next, T_hb_old=T_hb_old):
                return conduction(T_hs, T_hb_old) + net_radiation(T_hs) - self.A * h * (T_hs - T_air)

            # The residual decreases strictly with T_hs, so the root is unique.
            coldest = min(T_hb_old, T_air, T_mr)
            lower = max(coldest - 1.0, coldest / 2)
            upper = max(T_hb_old, T_air, T_mr) + 1.0
            while surface_residual(upper) > 0:
                upper += 2 * (upper - lower)
            T_hs = brentq(surface_residual, lower, upper, xtol=1e-12, rtol=4 * np.finfo(float).eps)
            T_hb = (E + a * T_hb_old + b * T_hs) / (a + b)

            # Energy [W]
            Q_st = a * (T_hb - T_hb_old)
            Q_cond = conduction(T_hs, T_hb_old)
            Q_conv = self.A * self.h_cp * (T_hs - T_air)
            Q_rad_hs = rad * (T_hs**4 - T0**4)

            # Entropy balance [W/K]
            S_st = a * math.log(T_hb / T_hb_old)
            S_heater = 0.0  # electricity carries no entropy
            S_cond = Q_cond / T_hb
            S_conv = Q_conv / T_hs
            S_rad_hs = 4 / 3 * rad * (T_hs**3 - T0**3)

            # Exergy balance [W]: X = Q - T0 * S for every flow
            X_st = Q_st - T0 * S_st
            X_cond = Q_cond - T0 * S_cond
            X_conv = Q_conv - T0 * S_conv
            X_rad_rs = Q_rad_rs - T0 * S_rad_rs
            X_rad_hs = Q_rad_hs - T0 * S_rad_hs

            sample = {
                "T_hb": T_hb,
                "T_hs": T_hs,
                "E_heater": E,
                "Q_st": Q_st,
                "Q_cond": Q_cond,
                "Q_conv": Q_conv,
                "Q_rad_hs": Q_rad_hs,
                "Q_rad_rs": Q_rad_rs,
                "S_st": S_st,
                "S_heater": S_heater,
                "S_cond": S_cond,
                "S_conv": S_conv,
                "S_rad_rs": S_rad_rs,
                "S_rad_hs": S_rad_hs,
                "S_g_hb": S_st + S_cond - S_heater,
                "S_g_hs": S_rad_hs + S_conv - S_cond - S_rad_rs,
                "X_st": X_st,
                "X_heater": E,
                "X_cond": X_cond,
                "X_conv": X_conv,
                "X_rad_rs": X_rad_rs,
                "X_rad_hs": X_rad_hs,
                "X_c_hb": E - X_st - X_cond,
                "X_c_hs": X_cond + X_rad_rs - X_rad_hs - X_conv,
            }
            self.time.append(step * self.dt)
            for name, value in sample.items():
                setattr(self, name, value)
                getattr(self, f"{name}_list").append(value)

            # The coefficient at the surface temperature just reached: the steady test and the next step use it.
            h_next = self._convection_coefficient(T_hs, step)
            surface = abs(E + net_radiation(T_hs) - self.A * h_next * (T_hs - T_air))
            if max(abs(Q_st), surface) <= _STEADY_RTOL * E:
                return
        raise RuntimeError(
            f"ElectricHeater: did not reach steady state within {_MAX_STEPS} steps of dt = {self.dt} s: "
            f"stored power {abs(Q_st):.3g} W and steady surface balance residual {surface:.3g} W (limit "
            f"{_STEADY_RTOL * E:.3g} W each); use a longer time step"
        )

    def _store_balances(self):
        """Set ``X_eff``, ``X_ratio_out_gross`` and the balance dictionaries of the final step."""
        # Net exergy delivered to the room per electrical watt (see the system_update docstring);
        # the gross ratio counts the re-emitted room radiation and can exceed 1.
        self.X_eff = (self.X_rad_hs + self.X_conv - self.X_rad_rs) / self.X_heater
        self.X_ratio_out_gross = (self.X_rad_hs + self.X_conv) / self.X_heater

        def table(**groups):
            """``{group: {name: value}}``; ``into`` is the group ``in``, a Python keyword."""
            return {
                "in" if group == "into" else group: {name: getattr(self, name) for name in names}
                for group, names in groups.items()
            }

        self.energy_balance = {
            "heater body": table(into=["E_heater"], out=["Q_st", "Q_cond"]),
            "heater surface": table(into=["Q_cond", "Q_rad_rs"], out=["Q_conv", "Q_rad_hs"]),
        }
        self.entropy_balance = {
            "heater body": table(into=["S_heater"], gen=["S_g_hb"], out=["S_st", "S_cond"]),
            "heater surface": table(into=["S_cond", "S_rad_rs"], gen=["S_g_hs"], out=["S_conv", "S_rad_hs"]),
        }
        self.exergy_balance = {
            "heater body": table(into=["X_heater"], con=["X_c_hb"], out=["X_st", "X_cond"]),
            "heater surface": table(into=["X_cond", "X_rad_rs"], con=["X_c_hs"], out=["X_conv", "X_rad_hs"]),
        }
