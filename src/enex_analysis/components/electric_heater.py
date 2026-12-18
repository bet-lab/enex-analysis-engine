import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .._inputs import as_python_floats, require_finite
from ..tmhp import calc_util as cu
from ..tmhp.constants import sigma
from ..tmhp.heat_transfer import calc_h_vertical_plate

# Time marching stops when the power stored in the body is below this fraction of
# the electric input and the body energy balance closes (see
# ``system_update``).  A storage *rate* does not shrink with the time step, unlike
# the temperature change per step.
_STORAGE_RTOL = 1e-6
# The surface temperature must also have stopped: it changes by less than this per step [K].
# A light body (small ``c*rho*D``) stores little power while the surface still moves, and the
# convection coefficient of a step comes from the previous surface temperature.
_SURFACE_ATOL = 1e-6
_MAX_STEPS = 10000
# Body energy residual allowed, in float64 machine epsilons times the size of the
# terms it is formed from, ``E + a*T_hb_old + b*T_hs`` and ``(a + b)*T_hb`` [W].
_BODY_RESIDUAL_EPS = 1000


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

        # Time step [s]
        self.dt = 10

    def system_update(self):
        """March the heater from ``T_init`` to steady state with time step ``dt``.

        Inputs stay in °C (``T0``, ``T_mr``, ``T_init``, ``T_a_room``); Kelvin
        twins are stored in ``*_K`` attributes, so repeated calls give the same
        result.  Each step solves the body and surface energy balances
        implicitly (a bracketed scalar root in ``T_hs``).  The surface emits at
        its own temperature ``T_hs``.  The
        convection coefficient is evaluated between the surface and room air.

        Every heat flow ``Q`` crossing a boundary at temperature ``T`` carries
        entropy ``Q / T`` and exergy ``Q - T0 * S``.  Radiation uses the
        blackbody split relative to ``T0`` (energy ``A*eps*sigma*(T**4 - T0**4)``,
        entropy ``4/3*A*eps*sigma*(T**3 - T0**3)``).  Body storage uses the
        exact finite-step entropy ``C*V*ln(T_new/T_old)/dt``.  Hence each
        destruction equals ``T0 * S_gen`` and ``S_gen >= 0``.  The conduction
        layer between the body and the surface belongs to the surface control
        volume.

        Every scalar input is first replaced by the Python ``float`` of equal
        value (a non-real input raises :class:`TypeError`): with a NumPy
        ``float32`` ``E_heater`` the body temperature became float32 and the
        march stopped after 487 steps with a 1.6 W body energy error instead of
        837 steps and 3e-9 W.  Every scalar input must then be finite, ``E_heater``
        and ``dt`` positive, and ``T0``, ``T_mr``, ``T_init`` and ``T_a_room``
        above absolute zero; otherwise :class:`ValueError` names the input
        (``dt = inf`` returned a history of NaN times, ``dt = 0`` raised
        :class:`ZeroDivisionError`, and ``T0 = -280`` °C ran to a negative body
        exergy destruction of -19.9 W).

        Steady state is decided from the power the body still stores, which
        does not depend on ``dt``: the march ends when
        ``|Q_st| <= _STORAGE_RTOL * E_heater`` (``_STORAGE_RTOL = 1e-6``), the surface
        temperature changes by at most ``_SURFACE_ATOL = 1e-6`` K in the step (a light
        body stores little power while the surface still moves, and the convection
        coefficient of a step comes from the previous surface temperature: with
        ``c = 50`` J/kgK, ``D = 0.5`` mm and a long step the march used to stop after
        3 or 4 steps 0.35 to 1.7 mK from the steady state) **and**
        the body energy balance ``E_heater = Q_st + Q_cond`` closes within
        ``_BODY_RESIDUAL_EPS = 1000`` float machine epsilons times the size of
        the terms it is formed from.  The old test, a body temperature change
        below 1e-8 relative per step, shrinks with ``dt``: at ``dt = 1e-5`` s the
        march stopped after one step at 293.150001 K with 955 W of 1000 W still
        stored (steady state 344.412 K).  A march that does not meet all three within
        ``_MAX_STEPS`` steps raises :class:`RuntimeError`; a time step too short
        to reach steady state in that many steps raises it as well.
        """
        as_python_floats(self, self._SCALAR_INPUTS)
        require_finite(self, self._SCALAR_INPUTS)
        if not self.E_heater > 0:
            raise ValueError(f"ElectricHeater.E_heater must be a positive finite power, got {self.E_heater} W")
        if not self.dt > 0:
            raise ValueError(f"ElectricHeater.dt must be a positive finite time step, got {self.dt} s")
        for name in ("T0", "T_mr", "T_init", "T_a_room"):
            if not cu.C2K(getattr(self, name)) > 0:
                raise ValueError(
                    f"ElectricHeater.{name} = {getattr(self, name)} °C is at or below absolute zero; "
                    "absolute temperatures must be positive"
                )
        # Temperature [K]
        self.T0_K = cu.C2K(self.T0)
        self.T_mr_K = cu.C2K(self.T_mr)
        self.T_a_room_K = cu.C2K(self.T_a_room)
        self.T_init_K = cu.C2K(self.T_init)
        T0 = self.T0_K
        self.T_hb = self.T_init_K  # hb: heater body
        self.T_hs = self.T_init_K  # hs: heater surface

        # Heater material properties
        self.C = self.c * self.rho
        self.A = self.H * self.W * 2  # double side
        self.V = self.H * self.W * self.D

        # Conductance [W/m²K]
        self.K_cond = self.k / (self.D / 2)
        rad = self.A * self.epsilon_hs * self.epsilon_rs * sigma  # radiative exchange factor [W/K⁴]

        # Iterative calculation
        self.time = []
        self.T_hb_list = []
        self.T_hs_list = []

        self.E_heater_list = []
        self.Q_st_list = []
        self.Q_cond_list = []
        self.Q_conv_list = []
        self.Q_rad_hs_list = []
        self.Q_rad_rs_list = []

        self.S_st_list = []
        self.S_heater_list = []
        self.S_cond_list = []
        self.S_conv_list = []
        self.S_rad_rs_list = []
        self.S_rad_hs_list = []
        self.S_g_hb_list = []
        self.S_g_hs_list = []

        self.X_st_list = []
        self.X_heater_list = []
        self.X_cond_list = []
        self.X_conv_list = []
        self.X_rad_rs_list = []
        self.X_rad_hs_list = []
        self.X_c_hb_list = []
        self.X_c_hs_list = []

        # Incoming radiation from the room surfaces (fixed T_mr)
        self.Q_rad_rs = rad * (self.T_mr_K**4 - T0**4)
        self.S_rad_rs = 4 / 3 * rad * (self.T_mr_K**3 - T0**3)

        index = 0
        while True:
            self.time.append(index * self.dt)

            # Heat transfer coefficient between surface and room air [W/m²K]
            self.h_cp = calc_h_vertical_plate(self.T_hs, self.T_a_room_K, self.H)
            T_hb_old = self.T_hb
            T_hs_old = self.T_hs

            # Body balance is linear in T_hb: T_hb = (E + a*T_hb_old + b*T_hs) / (a + b).
            a = self.C * self.V / self.dt
            b = self.A * self.K_cond

            def body_temperature(T_hs, a=a, b=b, T_hb_old=T_hb_old):
                return (self.E_heater + a * T_hb_old + b * T_hs) / (a + b)

            def surface_residual(T_hs, b=b, body_temperature=body_temperature):
                q_cond = b * (body_temperature(T_hs) - T_hs)
                q_conv = self.A * self.h_cp * (T_hs - self.T_a_room_K)
                return q_cond + self.Q_rad_rs - q_conv - rad * (T_hs**4 - T0**4)

            # The residual decreases strictly with T_hs, so the root is unique.
            lower = min(T_hb_old, self.T_a_room_K, self.T_mr_K) - 1.0
            upper = max(T_hb_old, self.T_a_room_K, self.T_mr_K) + 1.0
            while surface_residual(upper) > 0:
                upper += 2 * (upper - lower)
            T_hs_new = brentq(surface_residual, lower, upper, xtol=1e-12, rtol=4 * np.finfo(float).eps)
            self.T_hb_next, self.T_hs = body_temperature(T_hs_new), T_hs_new
            self.T_hb_old = T_hb_old

            # Temperature update
            self.T_hb = self.T_hb_next

            # Temperature [K]
            self.T_hb_list.append(self.T_hb)
            self.T_hs_list.append(self.T_hs)

            # Energy [W]
            self.Q_st = self.C * self.V * (self.T_hb - self.T_hb_old) / self.dt
            self.Q_cond = self.A * self.K_cond * (self.T_hb - self.T_hs)
            self.Q_conv = self.A * self.h_cp * (self.T_hs - self.T_a_room_K)
            self.Q_rad_hs = rad * (self.T_hs**4 - T0**4)

            self.E_heater_list.append(self.E_heater)
            self.Q_st_list.append(self.Q_st)
            self.Q_cond_list.append(self.Q_cond)
            self.Q_conv_list.append(self.Q_conv)
            self.Q_rad_hs_list.append(self.Q_rad_hs)
            self.Q_rad_rs_list.append(self.Q_rad_rs)

            # Entropy balance [W/K]
            self.S_st = self.C * self.V * math.log(self.T_hb / self.T_hb_old) / self.dt
            self.S_heater = 0.0  # electricity carries no entropy
            self.S_cond = self.Q_cond / self.T_hb
            self.S_conv = self.Q_conv / self.T_hs
            self.S_rad_hs = 4 / 3 * rad * (self.T_hs**3 - T0**3)
            self.S_g_hb = self.S_st + self.S_cond - self.S_heater
            self.S_g_hs = self.S_rad_hs + self.S_conv - self.S_cond - self.S_rad_rs

            self.S_st_list.append(self.S_st)
            self.S_heater_list.append(self.S_heater)
            self.S_cond_list.append(self.S_cond)
            self.S_conv_list.append(self.S_conv)
            self.S_rad_rs_list.append(self.S_rad_rs)
            self.S_rad_hs_list.append(self.S_rad_hs)
            self.S_g_hb_list.append(self.S_g_hb)
            self.S_g_hs_list.append(self.S_g_hs)

            # Exergy balance [W]: X = Q - T0 * S for every flow
            self.X_st = self.Q_st - T0 * self.S_st
            self.X_heater = self.E_heater
            self.X_cond = self.Q_cond - T0 * self.S_cond
            self.X_conv = self.Q_conv - T0 * self.S_conv
            self.X_rad_rs = self.Q_rad_rs - T0 * self.S_rad_rs
            self.X_rad_hs = self.Q_rad_hs - T0 * self.S_rad_hs
            self.X_c_hb = -(self.X_st + self.X_cond - self.X_heater)
            self.X_c_hs = -(self.X_rad_hs + self.X_conv - self.X_cond - self.X_rad_rs)

            self.X_st_list.append(self.X_st)
            self.X_heater_list.append(self.X_heater)
            self.X_cond_list.append(self.X_cond)
            self.X_conv_list.append(self.X_conv)
            self.X_rad_rs_list.append(self.X_rad_rs)
            self.X_rad_hs_list.append(self.X_rad_hs)
            self.X_c_hb_list.append(self.X_c_hb)
            self.X_c_hs_list.append(self.X_c_hs)

            index += 1
            body_residual = abs(self.E_heater - self.Q_st - self.Q_cond)
            term_size = abs(self.E_heater) + a * (self.T_hb + T_hb_old) + b * (self.T_hb + self.T_hs)
            body_closes = body_residual <= _BODY_RESIDUAL_EPS * np.finfo(float).eps * term_size
            storage_ratio = abs(self.Q_st) / self.E_heater
            surface_change = abs(self.T_hs - T_hs_old)
            if storage_ratio <= _STORAGE_RTOL and surface_change <= _SURFACE_ATOL and body_closes:
                break

            if index >= _MAX_STEPS:
                if storage_ratio <= _STORAGE_RTOL and surface_change <= _SURFACE_ATOL:
                    raise RuntimeError(
                        f"ElectricHeater: the stored power is negligible but the body energy balance "
                        f"does not close within {_MAX_STEPS} steps: |E_heater - Q_st - Q_cond| = "
                        f"{body_residual:.3g} W at E_heater = {self.E_heater} W"
                    )
                raise RuntimeError(
                    f"ElectricHeater: did not reach steady state within {_MAX_STEPS} steps of dt = {self.dt} s "
                    f"(still storing {storage_ratio:.3g} of E_heater, limit {_STORAGE_RTOL}; surface changing "
                    f"{surface_change:.3g} K per step, limit {_SURFACE_ATOL}); "
                    f"use a longer time step"
                )

        self.X_eff = (self.X_rad_hs + self.X_conv) / self.X_heater
        self.energy_balance = {}
        self.energy_balance["heater body"] = {
            "in": {
                "E_heater": self.E_heater,
            },
            "out": {"Q_st": self.Q_st, "Q_cond": self.Q_cond},
        }

        self.energy_balance["heater surface"] = {
            "in": {
                "Q_cond": self.Q_cond,
                "Q_rad_rs": self.Q_rad_rs,
            },
            "out": {"Q_conv": self.Q_conv, "Q_rad_hs": self.Q_rad_hs},
        }

        self.entropy_balance = {}
        self.entropy_balance["heater body"] = {
            "in": {
                "S_heater": self.S_heater,
            },
            "gen": {
                "S_g_hb": self.S_g_hb,
            },
            "out": {"S_st": self.S_st, "S_cond": self.S_cond},
        }

        self.entropy_balance["heater surface"] = {
            "in": {
                "S_cond": self.S_cond,
                "S_rad_rs": self.S_rad_rs,
            },
            "gen": {
                "S_g_hs": self.S_g_hs,
            },
            "out": {"S_conv": self.S_conv, "S_rad_hs": self.S_rad_hs},
        }

        self.exergy_balance = {}
        self.exergy_balance["heater body"] = {
            "in": {
                "X_heater": self.X_heater,
            },
            "con": {
                "X_c_hb": self.X_c_hb,
            },
            "out": {"X_st": self.X_st, "X_cond": self.X_cond},
        }

        self.exergy_balance["heater surface"] = {
            "in": {
                "X_cond": self.X_cond,
                "X_rad_rs": self.X_rad_rs,
            },
            "con": {
                "X_c_hs": self.X_c_hs,
            },
            "out": {"X_conv": self.X_conv, "X_rad_hs": self.X_rad_hs},
        }
