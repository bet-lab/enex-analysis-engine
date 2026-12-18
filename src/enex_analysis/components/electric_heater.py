import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .._inputs import as_python_floats, require_finite
from ..tmhp import calc_util as cu
from ..tmhp.constants import sigma
from ..tmhp.heat_transfer import calc_h_vertical_plate

# Time marching stops when three criteria hold (see ``system_update``): the power stored in the
# body is at most this fraction of the electric input, the body energy balance closes to
# ``_BODY_RTOL``, and the steady surface balance, with the convection coefficient re-evaluated
# at the step's own surface temperature and the net radiation exchange with the room surfaces,
# closes to this same fraction.  A storage *rate* and a
# power residual do not shrink with the time step, unlike the temperature change per step.
# The re-evaluation matters at the Ra = 1e9 switch of the TMHP correlation (bet-lab/TMHP#343):
# a step that crosses it balances its ledger with the coefficient of the previous surface
# temperature, and at 398.244777 W the march used to stop 0.319 K below the steady state with
# 5.86 W of the input missing from the surface loss at the returned temperature.
_STORAGE_RTOL = 1e-6
_MAX_STEPS = 10000
# Body energy residual ``|E_heater - Q_st - Q_cond|`` allowed at steady state, as a
# fraction of the electric power: a physical scale that does not grow as ``dt``
# shrinks.  Ten times below ``_STORAGE_RTOL``, so a ledger error cannot pass for the
# power still stored; about 80 times the largest rounding residual of the 68 ordinary
# runs of the review grid (1.19e-9 of E_heater, 1 W with dt = 30 s).
_BODY_RTOL = 1e-7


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

    # Inputs that must be positive, with their units.
    _POSITIVE_INPUTS = {
        "c": "J/kgK",
        "rho": "kg/m3",
        "k": "W/mK",
        "D": "m",
        "H": "m",
        "W": "m",
    }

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
        entropy ``Q / T`` and exergy ``Q - T0 * S``.  The reported radiation
        uses the blackbody split relative to ``T0`` (energy
        ``A*eps*sigma*(T**4 - T0**4)``, entropy ``4/3*A*eps*sigma*(T**3 -
        T0**3)``).  The heat balance itself, in each step and in the steady
        test, uses the net exchange ``A*eps*sigma*(T_mr**4 - T_hs**4)``
        evaluated as ``(T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2)``, so the
        temperatures and the heat flows ``Q_st``, ``Q_cond`` and ``Q_conv`` do
        not depend on ``T0``.  The difference of the gross terms did: at ``T0 =
        1e6`` °C each is about 9e16 W with a 16 W float64 spacing, the march
        solved another balance (surface 344.137 K instead of 344.381 K) and the
        steady test cancelled to exactly 0 with 5.73 W missing.  Body storage uses the
        exact finite-step entropy ``C*V*ln(T_new/T_old)/dt``.  Hence, in exact
        arithmetic, each destruction equals ``T0 * S_gen`` and ``S_gen >= 0``;
        the reported values are differences of the gross terms and lose that
        precision when ``T0`` is very large (at ``T0 = 1e7`` °C the smallest
        surface ``S_gen`` of the default run is -0.015625 W/K and the smallest
        destruction -131072 W, while the temperatures stay those of ``T0 =
        0``).  The conduction
        layer between the body and the surface belongs to the surface control
        volume.

        ``X_eff = (X_rad_hs + X_conv) / E_heater`` is the *gross* outward
        exergy (surface radiation plus convection) per electrical watt of the
        final step.  ``X_rad_hs`` is all the radiation the surface emits, which
        includes the room radiation ``X_rad_rs`` it receives and re-emits, so
        the ratio can exceed 1 at low power: 2.414 at 10 W, ``T0 = -20`` °C and
        20 °C room surfaces.  The net outward exergy per electrical watt is
        ``(X_rad_hs + X_conv - X_rad_rs) / E_heater`` (0.138 there); it is not
        stored.  Which ratio is the efficiency is decided in issue #17.

        The history lists hold one sample per implicit (backward Euler) step:
        ``time[k] = (k + 1) * dt`` is the end of step ``k``, ``T_hb_list[k]``
        and ``T_hs_list[k]`` are the temperatures at that time, and every flow
        in the ``*_list`` histories (``Q_st``, ``Q_cond``, ``S_g_hb``, ...) is
        the one of the step ending there.  The initial state ``T_init`` at time
        0 is not a sample.  ``time[0]`` used to be 0 while ``T_hb_list[0]`` was
        already the state after the first step (293.759 K from 293.15 K).

        Every scalar input is first replaced by the Python ``float`` of equal
        value (a non-real input raises :class:`TypeError`): with a NumPy
        ``float32`` ``E_heater`` the body temperature became float32 and the
        march stopped after 487 steps with a 1.6 W body energy error instead of
        837 steps and 3e-9 W.  Every scalar input must then be finite, ``E_heater``
        and ``dt`` positive, and ``T0``, ``T_mr``, ``T_init`` and ``T_a_room``
        above absolute zero; otherwise :class:`ValueError` names the input
        (``dt = inf`` returned a history of NaN times, ``dt = 0`` raised
        :class:`ZeroDivisionError`, and ``T0 = -280`` °C ran to a negative body
        exergy destruction of -19.9 W).  The material properties ``c``, ``rho``
        and ``k`` and the dimensions ``D``, ``H`` and ``W`` must be positive and
        both emissivities must lie in [0, 1], checked before any conductance is
        derived (``k = -0.05`` gave a negative surface entropy generation,
        ``D = 0`` a :class:`ZeroDivisionError` and ``epsilon_hs = -0.1`` an
        :class:`OverflowError`; negative ``rho`` or ``c`` and ``epsilon_rs = 1.5``
        returned a success).  A derived quantity of the balance that is not a
        finite positive float64 (``C = c*rho``, ``A``, ``V``, ``K_cond =
        k/(D/2)``, ``C*V/dt``, ``A*K_cond``) raises :class:`ValueError` naming
        its inputs before the march: ``k = 1e308``, ``c = 1e308`` and ``dt =
        5e-324`` overflowed to inf without raising and Brent's method reported
        only a NaN at its bracket point.  A finite input that still overflows
        float64 where Python raises (``T0 = 1e100`` °C to the fourth power,
        ``D = 5e-324`` dividing by zero) raises :class:`ValueError` listing the
        inputs.  A coefficient can be finite while its product with a
        temperature is not: before Brent's method runs, every step checks the
        storage term ``C*V/dt * T_hb``, the conduction term ``A*K_cond * T_hs``,
        their sum with ``E_heater`` and the conduction heat at the ends of its
        surface bracket, and the first that is not finite raises
        :class:`ValueError` naming that term, its factors and its inputs (``dt =
        1e-302`` s: ``C*V/dt = 1.56e306`` W/K times 293.15 K; ``k = 1e303`` W/mK:
        ``A*K_cond = 6.4e305`` W/K times 287.15 K; both used to end in Brent's
        "function value ... is NaN").  A ``dt`` whose timestamp ``(k + 1) * dt`` overflows (``dt =
        1e308`` returned ``time = inf``) raises it before step ``k`` runs.  A
        sample, timestamp included, is appended to every history only when its
        step is complete, so the histories always have equal lengths.

        Steady state is decided from powers.  The tolerances are fractions of
        ``E_heater``, so their scale does not depend on ``dt`` (the old ones
        shrank or grew with it); the powers of a step do (the first step stores
        954.90 W at ``dt = 1`` s and 949.88 W at 10 s).  The march ends when
        all three of these hold at the end of a step:

        1. the body stores almost nothing: ``|Q_st| <= _STORAGE_RTOL * E_heater``
           (``_STORAGE_RTOL = 1e-6``);
        2. the body energy balance closes: ``|E_heater - Q_st - Q_cond| <=
           _BODY_RTOL * E_heater`` (``_BODY_RTOL = 1e-7``);
        3. the steady surface balance closes at the step's own surface
           temperature: ``|E_heater - A*h(T_hs)*(T_hs - T_a_room) -
           A*eps_hs*eps_rs*sigma*(T_hs**4 - T_mr**4)| <= _STORAGE_RTOL *
           E_heater``, where ``h(T_hs)`` is the convection coefficient
           re-evaluated at the returned ``T_hs`` and the net radiation is
           evaluated in the factored form above (``Q_rad_rs - Q_rad_hs`` in
           exact arithmetic).

        Each step uses the coefficient of the previous surface temperature (the
        first step that of ``T_init``); ``h(T_hs)`` of a step is the coefficient
        the next step uses, so the third test adds one correlation call per
        march, the coefficient after the final step, which no step uses (951
        calls for the 950 steps of the defaults; the march without the third
        test made 950).
        It is the coefficient at the returned temperature rather than the one
        the step used because the TMHP correlation drops by 4.7 % where the
        Rayleigh number reaches 1e9 (3.502 to 3.338 W/m2K at a 315.4739649 K
        surface for the defaults, bet-lab/TMHP#343).  At ``E_heater =
        398.244777`` W (other inputs default) the step that crossed it moved the
        surface by 0.25 uK and balanced its ledger with the old coefficient, so
        it passed the storage and body tests and the surface-change test (at
        most 1e-6 K per step) that the third test replaces; the march stopped
        after 1196 steps 0.319 K below the steady state, with 5.86 W (1.47 %)
        of the input missing from the surface loss at the returned temperature.
        The third test also covers a light body (``c = 50`` J/kgK, ``D = 0.5``
        mm) with a long step, which stores little power while the surface still
        moves: a storage test alone stopped it after 3 or 4 steps 0.35 to 1.7 mK
        from the steady state.

        Because of the same drop the steady surface loss is not monotone in the
        surface temperature: for the default heater, inputs of about 392.38 to
        398.244 W have two steady states about 0.3 K apart, one on each side of
        the switch.  The march returns the one reached from ``T_init`` (at 395 W,
        surface 315.2968 K from 20 °C and 315.6164 K from 80 °C).

        The steady guarantee is residual-based: the three residuals are within
        their tolerances, not that the returned temperature is the steady state
        of the input.  Near the jump an input within about the residual
        allowance (``1e-6 * E_heater``, 0.4 mW at 400 W) outside the two-root
        interval can stop on the branch that has no steady state, with the body
        up to about 0.3 K from the unique steady temperature: 398.24443 W from
        20 °C, 49 uW above the 398.244380742 W loss at the top of the lower
        branch, stops 0.319 K below it on the lower branch, and 392.38013 W from
        80 °C, 54 uW below the 392.380184459 W loss at the bottom of the upper
        branch, stops 0.320 K above it on the upper branch.  At the other
        switch, a 276.6965 K surface with a 240 K radiant wall, 147.667744 W and
        143.580074 W stop 0.285 K and 0.281 K from it.  This follows from the
        correlation's jump (bet-lab/TMHP#343) and is to be revisited with it.

        The old balance allowance, 1000 float machine epsilons times the terms of
        the balance, grew as ``C*V/dt`` times the body temperature (20.3 MW at
        ``dt = 1e-13`` s) and accepted a frozen body with 955 W missing.  The old
        test, a body temperature change below 1e-8 relative per step, shrinks
        with ``dt``: at ``dt = 1e-5`` s the march stopped after one step at
        293.150001 K with 955 W of 1000 W still stored (steady state 344.412 K).
        A march that does not meet all three within ``_MAX_STEPS`` steps raises
        :class:`RuntimeError` with the three residuals.  The number of steps
        depends on ``dt``: the default heater needs 950 steps at 10 s and 9439 at
        1 s, so shorter steps run out (a step so short that ``C*V/dt``
        overflows, such as ``dt = 5e-324`` s, is the :class:`ValueError` of the
        derived quantities instead).  So does a step too short for float64 to
        move the body temperature (``dt = 1e-13`` s: the full-power change
        ``E_heater*dt/(C*V)`` is 6.4e-15 K, below the 5.7e-14 K spacing at
        293.15 K), whose body balance misses 955 W at every step.  When one
        float64 spacing of the body temperature moves the body balance,
        ``(C*V/dt + A*K_cond) * ulp(T_hb)``, by more than its tolerance and the
        balance does not close, the message gives that sensitivity at the final
        body temperature, its storage part ``C*V/dt * ulp(T_hb)``, which
        decreases as ``dt`` grows at that spacing, and its conduction part
        ``A*K_cond * ulp(T_hb)``, which does not depend on ``dt`` (1.8e-9 W
        between 256 K and 512 K for the default body), and says whether the
        conduction part is below the limit or at or above it there.  The
        float64 spacing halves or doubles where the body crosses a power of two,
        so the statement holds at that temperature only, and beyond the
        adjacent power of two the message says only that the spacing is at
        least twice (above) or at most half (below): at 12 mW a body held
        at 255.999 K has a conduction part 0.76 times the limit, but the run at
        3600 s settles at 289.6 K, where it is 1.52 times; a body held at
        256.001 K has 1.52 times, but in a -40 °C room the run at 3600 s
        settles at 233.2 K with 0.76 times and solves.  The sensitivity is a
        diagnostic, not a verdict, and convergence near it holds step by step,
        not over intervals of ``dt``.  Of the 16 steps tried from 1e-5 s to
        1e12 s with the default body, 3 mW (conduction part 6 times its 3e-10 W
        tolerance) solved at ``dt`` = 3, 10, 30, 100 and 3600 s only (not at 1,
        3.5, 7, 777, 3500 or 1e5 s, nor at the others); 10 mW solved at the 11
        of them from 3 s to 1e12 s except 1e8 s (which solved, in 14 steps,
        while the balance subtracted gross radiation terms: closure there is a
        matter of one rounding), and 1 mW at none of the 16.

        The convection coefficient comes from the TMHP vertical-plate
        correlation, whose air properties cover a limited temperature range.  A
        failure there, or a coefficient that is not finite and non-negative,
        raises :class:`ValueError` naming the step, the surface, air and body
        temperatures, the plate height ``H`` and ``dt``.  At the initial state
        the step is 0 and the message gives ``T_init`` in °C and K and says that
        no time step is involved yet (``T_init = 1e6`` °C; ``H = 1e150`` m at
        ordinary temperatures).  After a completed step it suggests a shorter
        ``dt``: with ``epsilon_hs = 0`` the surface starts at room air, the
        lagged coefficient of the first step is 0 and nothing leaves the
        surface, so one step of 86400 s carried a light plate (``c = 50``
        J/kgK, ``D = 0.5`` mm) to 5.5e5 K and a complex Nusselt number escaped
        from TMHP as a :class:`TypeError`.  A shorter ``dt`` keeps each step
        near the previous surface temperature (the same plate solves at 3600
        s).  The default plate with ``epsilon_hs = 0`` reaches 5832 K after one
        step of 86400 s and still solves, in 10 steps at 411.98 K.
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
        for name, unit in self._POSITIVE_INPUTS.items():
            if not getattr(self, name) > 0:
                raise ValueError(f"ElectricHeater.{name} must be positive, got {getattr(self, name)} {unit}")
        for name in ("epsilon_hs", "epsilon_rs"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(
                    f"ElectricHeater.{name} is an emissivity and must lie in [0, 1], got {getattr(self, name)}"
                )
        try:
            self._march()
        except (OverflowError, ZeroDivisionError) as error:
            # Python float arithmetic raises instead of giving inf: T0 = 1e100 °C to the fourth power, or a
            # dimension so small that D / 2 underflows to 0.
            inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._SCALAR_INPUTS)
            raise ValueError(
                f"ElectricHeater: the inputs are beyond what float64 can represent in the balance ({error}); {inputs}"
            ) from error

    def _no_steady_state_message(self, a, b, body_residual, steady_residual):
        """Facts of a march that did not meet the three criteria within ``_MAX_STEPS`` steps."""
        storage_ratio = abs(self.Q_st) / self.E_heater
        body_tolerance = _BODY_RTOL * self.E_heater
        steady_tolerance = _STORAGE_RTOL * self.E_heater
        head = f"ElectricHeater: did not reach steady state within {_MAX_STEPS} steps of dt = {self.dt} s: "
        residuals = (
            f"stored power {storage_ratio:.3g} of E_heater (limit {_STORAGE_RTOL}), steady surface balance "
            f"residual {steady_residual:.3g} W (limit {steady_tolerance:.3g} W), body energy balance residual "
            f"|E_heater - Q_st - Q_cond| = {body_residual:.3g} W (limit {body_tolerance:.3g} W)"
        )
        # Sensitivity of the body balance to one float64 spacing of the body temperature (a diagnostic, not a
        # bound on every rounding error): C*V/dt from the storage term, A*K_cond from the conduction term.
        # Above the limit the balance may still close by rounding (3 mW closed at dt = 10 s but not at 7 s although
        # A*K_cond*ulp is 6 times the limit), so the message states the sensitivity and claims no outcome.  The
        # spacing is that of the final body temperature: it halves or doubles where the body crosses a power of
        # two (256 K, 512 K), so a statement about it holds only between those powers.
        spacing = math.ulp(self.T_hb)
        shift, floor = (a + b) * spacing, b * spacing
        if body_residual > body_tolerance and shift > body_tolerance:
            low = 2.0 ** (math.frexp(self.T_hb)[1] - 1)
            message = (
                f"{head}{residuals}; one float64 spacing of the body temperature ({spacing:.3g} K at "
                f"{self.T_hb:.6g} K) moves the body balance by (C*V/dt + A*K_cond) * ulp(T_hb) = {shift:.3g} W, "
                f"above its limit; of that, the storage part C*V/dt * ulp(T_hb) = {a * spacing:.3g} W decreases "
                f"as dt grows at this spacing and the conduction part A*K_cond * ulp(T_hb) = {floor:.3g} W does "
                f"not depend on dt.  The spacing holds while the body stays between {low:g} K and {2 * low:g} K"
            )
            if floor < body_tolerance:
                message += (
                    "; at this temperature the conduction part is below the limit, so a longer time step brings "
                    f"the sensitivity below the limit there; a body that settles at or above {2 * low:g} K has at "
                    "least twice the spacing"
                )
            else:
                message += (
                    "; at this temperature the conduction part alone is at or above the limit, so no time step "
                    "brings the sensitivity below it there; a body that settles below "
                    f"{low:g} K has at most half the spacing, and whether the body balance closes depends on rounding"
                )
            return message
        if storage_ratio <= _STORAGE_RTOL and abs(steady_residual) <= steady_tolerance:
            return (
                f"{head}the stored power and the steady surface balance residual are negligible but the body "
                f"energy balance does not close: {residuals}"
            )
        return f"{head}{residuals}; use a longer time step"

    def _convection_coefficient(self, T_hs, step):
        """Coefficient of the TMHP vertical-plate correlation at surface ``T_hs`` [W/m²K].

        ``step`` is the number of steps already taken (0: the coefficient of ``T_init``).  A
        failure inside the correlation, or a value that is not a finite non-negative coefficient,
        is a :class:`ValueError` naming the step, the temperatures, ``H`` and ``dt``; at step 0 it says
        that the initial state failed and gives ``T_init`` in °C and K, after a step it suggests a
        shorter ``dt``: a long step on a body
        that cannot lose heat can carry the surface out of the air property range (``epsilon_hs = 0``,
        ``dt = 86400`` s: a complex Nusselt number and a :class:`TypeError` from TMHP).
        """
        try:
            h = float(calc_h_vertical_plate(T_hs, self.T_a_room_K, self.H))
            failure = None if math.isfinite(h) and h >= 0.0 else f"coefficient {h!r} W/m2K"
        except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
            failure = f"{type(error).__name__}: {error}"
        if failure is None:
            return h
        if step == 0:
            where = (
                f"at the initial state (step 0, before any step of dt = {self.dt!r} s), surface at T_init = "
                f"{self.T_init!r} °C = {T_hs!r} K, plate height H = {self.H!r} m"
            )
            advice = "the initial inputs are outside the range of the correlation; no time step is involved yet"
        else:
            where = (
                f"at the surface temperature {T_hs!r} K reached by step {step} of dt = {self.dt!r} s, "
                f"plate height H = {self.H!r} m"
            )
            advice = (
                "the step carried the surface outside the range of the correlation; a shorter dt keeps each "
                "step closer to the previous surface temperature (if the steady surface temperature itself lies "
                "outside that range, no dt helps)"
            )
        raise ValueError(
            f"ElectricHeater: the natural-convection correlation failed {where}, with room air at "
            f"{self.T_a_room_K!r} K and body at {self.T_hb!r} K ({failure}); {advice}"
        )

    def _require_finite_derived(self, derived):
        """Raise :class:`ValueError` naming the inputs of the first derived quantity that is not finite and positive.

        ``derived`` maps a description to ``(value, input names)``.  Float products and quotients give
        ``inf`` (or 0) without raising: ``k = 1e308`` made the conductance infinite and Brent's method
        received NaN at its first bracket point.
        """
        for label, (value, names) in derived.items():
            if not (math.isfinite(value) and value > 0.0):
                inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in names)
                raise ValueError(
                    f"ElectricHeater: {label} = {value!r} is not a finite positive float64 for {inputs}; "
                    "the inputs are beyond what float64 can represent in the balance"
                )

    def _require_representable_step(self, a, b, T_hb_old, ends, step):
        """Raise :class:`ValueError` naming the first term of step ``step + 1`` that overflows float64.

        The body balance meets the storage coefficient ``a = C*V/dt`` with the body temperature
        ``T_hb_old`` and the conduction coefficient ``b = A*K_cond`` with the surface temperature.  Each
        coefficient can be finite while its product with an ordinary absolute temperature is not
        (``dt = 1e-302`` s: ``C*V/dt = 1.56e306`` W/K; ``k = 1e303`` W/mK: ``A*K_cond = 6.4e305`` W/K), and
        Brent's method then reported only a NaN at a bracket point.  The terms are linear in the surface
        temperature, so checking them at the bracket ``ends`` covers every point Brent's method evaluates.
        """
        storage = ("c", "rho", "H", "W", "D", "dt")
        conduction = ("H", "W", "k", "D")
        if step == 0:
            where = f"in step 1, from the initial state T_init = {self.T_init!r} °C = {T_hb_old!r} K"
        else:
            where = f"in step {step + 1}, from the body at {T_hb_old!r} K"
        stored = a * T_hb_old
        terms = [("the storage term C*V/dt * T_hb", f"{a!r} W/K * {T_hb_old!r} K", stored, storage)]
        for T_hs in ends:
            conducted = b * T_hs
            numerator = self.E_heater + stored + conducted
            T_hb = numerator / (a + b)
            terms += [
                ("the conduction term A*K_cond * T_hs", f"{b!r} W/K * {T_hs!r} K", conducted, conduction),
                (
                    "the body balance E_heater + C*V/dt * T_hb + A*K_cond * T_hs",
                    f"{self.E_heater!r} W + {stored!r} W + {conducted!r} W",
                    numerator,
                    ("E_heater",) + storage + ("k",),
                ),
                (
                    "the conduction heat A*K_cond * (T_hb - T_hs)",
                    f"{b!r} W/K * ({T_hb!r} K - {T_hs!r} K)",
                    b * (T_hb - T_hs),
                    storage + ("k", "E_heater"),
                ),
            ]
        for label, product, value, names in terms:
            if not math.isfinite(value):
                inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in names)
                raise ValueError(
                    f"ElectricHeater: {label} = {product} = {value!r} overflows float64 {where} (surface bracket "
                    f"ends {', '.join(f'{end!r}' for end in ends)} K) for {inputs}; the inputs are beyond what "
                    "float64 can represent in the balance"
                )

    def _march(self):
        """Derive the conductances and march the body and surface to steady state (see ``system_update``)."""
        # Iterative calculation: one sample per completed step, appended to every history together.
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

        # Temperature [K]
        self.T0_K = cu.C2K(self.T0)
        self.T_mr_K = cu.C2K(self.T_mr)
        self.T_a_room_K = cu.C2K(self.T_a_room)
        self.T_init_K = cu.C2K(self.T_init)
        T0 = self.T0_K
        T_mr = self.T_mr_K
        self.T_hb = self.T_init_K  # hb: heater body
        self.T_hs = self.T_init_K  # hs: heater surface

        # Heater material properties
        self.C = self.c * self.rho
        self.A = self.H * self.W * 2  # double side
        self.V = self.H * self.W * self.D

        # Conductance [W/m²K]
        self.K_cond = self.k / (self.D / 2)
        rad = self.A * self.epsilon_hs * self.epsilon_rs * sigma  # radiative exchange factor [W/K⁴]

        # Body balance per step, linear in T_hb: a*(T_hb - T_hb_old) + b*(T_hb - T_hs) = E_heater.
        a = self.C * self.V / self.dt  # storage conductance [W/K]
        b = self.A * self.K_cond  # body-to-surface conductance [W/K]
        body_tolerance = _BODY_RTOL * self.E_heater
        self._require_finite_derived(
            {
                "C = c*rho": (self.C, ("c", "rho")),
                "A = 2*H*W": (self.A, ("H", "W")),
                "V = H*W*D": (self.V, ("H", "W", "D")),
                "K_cond = k/(D/2)": (self.K_cond, ("k", "D")),
                "C*V/dt": (a, ("c", "rho", "H", "W", "D", "dt")),
                "A*K_cond": (b, ("H", "W", "k", "D")),
                "C*V/dt + A*K_cond": (a + b, ("c", "rho", "H", "W", "D", "dt", "k")),
            }
        )

        def net_radiation(T_hs):
            """Net radiation from the room surfaces to the heater surface [W], ``rad*(T_mr**4 - T_hs**4)``.

            Factored so that it does not depend on ``T0`` and keeps its relative precision near
            ``T_hs = T_mr``: the difference of the gross terms ``rad*(T**4 - T0**4)`` cancels digits of
            the size of ``T0**4`` (16 W spacing of 9e16 W terms at ``T0 = 1e6`` °C).
            """
            return rad * (T_mr - T_hs) * (T_mr + T_hs) * (T_mr**2 + T_hs**2)

        # Incoming radiation from the room surfaces (fixed T_mr), gross against T0: reported, not used in the balance.
        self.Q_rad_rs = rad * (T_mr**4 - T0**4)
        self.S_rad_rs = 4 / 3 * rad * (T_mr**3 - T0**3)

        # Heat transfer coefficient between surface and room air [W/m²K], at the current surface temperature.
        # A step uses the coefficient of the surface temperature it starts from (``h_cp``).
        h_next = self._convection_coefficient(self.T_hs, 0)
        index = 0
        while True:
            # Sample k is the state at the end of implicit step k, (k + 1) * dt; T_init is the state at 0.
            # The timestamp overflows float64 for a huge dt (dt = 1e308: 2 * dt = inf); a history must not hold it.
            timestamp = (index + 1) * self.dt
            if not math.isfinite(timestamp):
                raise ValueError(
                    f"ElectricHeater: the end of step {index + 1}, {index + 1} * dt = {index + 1} * {self.dt} s, "
                    f"exceeds the float64 range; dt is too long to label the history"
                )

            self.h_cp = h_next
            T_hb_old = self.T_hb

            # T_hb = (E + a*T_hb_old + b*T_hs) / (a + b).
            def body_temperature(T_hs, a=a, b=b, T_hb_old=T_hb_old):
                return (self.E_heater + a * T_hb_old + b * T_hs) / (a + b)

            def surface_residual(T_hs, b=b, body_temperature=body_temperature):
                q_cond = b * (body_temperature(T_hs) - T_hs)
                q_conv = self.A * self.h_cp * (T_hs - self.T_a_room_K)
                return q_cond + net_radiation(T_hs) - q_conv

            # The residual decreases strictly with T_hs, so the root is unique.
            lower = min(T_hb_old, self.T_a_room_K, T_mr) - 1.0
            upper = max(T_hb_old, self.T_a_room_K, T_mr) + 1.0
            self._require_representable_step(a, b, T_hb_old, (lower, upper), index)
            while surface_residual(upper) > 0:
                upper += 2 * (upper - lower)
                self._require_representable_step(a, b, T_hb_old, (upper,), index)
            T_hs_new = brentq(surface_residual, lower, upper, xtol=1e-12, rtol=4 * np.finfo(float).eps)
            self.T_hb_next, self.T_hs = body_temperature(T_hs_new), T_hs_new
            self.T_hb_old = T_hb_old

            # Temperature update
            self.T_hb = self.T_hb_next

            # Energy [W]
            self.Q_st = self.C * self.V * (self.T_hb - self.T_hb_old) / self.dt
            self.Q_cond = self.A * self.K_cond * (self.T_hb - self.T_hs)
            self.Q_conv = self.A * self.h_cp * (self.T_hs - self.T_a_room_K)
            self.Q_rad_hs = rad * (self.T_hs**4 - T0**4)

            # Entropy balance [W/K]
            self.S_st = self.C * self.V * math.log(self.T_hb / self.T_hb_old) / self.dt
            self.S_heater = 0.0  # electricity carries no entropy
            self.S_cond = self.Q_cond / self.T_hb
            self.S_conv = self.Q_conv / self.T_hs
            self.S_rad_hs = 4 / 3 * rad * (self.T_hs**3 - T0**3)
            self.S_g_hb = self.S_st + self.S_cond - self.S_heater
            self.S_g_hs = self.S_rad_hs + self.S_conv - self.S_cond - self.S_rad_rs

            # Exergy balance [W]: X = Q - T0 * S for every flow
            self.X_st = self.Q_st - T0 * self.S_st
            self.X_heater = self.E_heater
            self.X_cond = self.Q_cond - T0 * self.S_cond
            self.X_conv = self.Q_conv - T0 * self.S_conv
            self.X_rad_rs = self.Q_rad_rs - T0 * self.S_rad_rs
            self.X_rad_hs = self.Q_rad_hs - T0 * self.S_rad_hs
            self.X_c_hb = -(self.X_st + self.X_cond - self.X_heater)
            self.X_c_hs = -(self.X_rad_hs + self.X_conv - self.X_cond - self.X_rad_rs)

            # The completed sample, appended to every history at once.
            self.time.append(timestamp)
            self.T_hb_list.append(self.T_hb)
            self.T_hs_list.append(self.T_hs)

            self.E_heater_list.append(self.E_heater)
            self.Q_st_list.append(self.Q_st)
            self.Q_cond_list.append(self.Q_cond)
            self.Q_conv_list.append(self.Q_conv)
            self.Q_rad_hs_list.append(self.Q_rad_hs)
            self.Q_rad_rs_list.append(self.Q_rad_rs)

            self.S_st_list.append(self.S_st)
            self.S_heater_list.append(self.S_heater)
            self.S_cond_list.append(self.S_cond)
            self.S_conv_list.append(self.S_conv)
            self.S_rad_rs_list.append(self.S_rad_rs)
            self.S_rad_hs_list.append(self.S_rad_hs)
            self.S_g_hb_list.append(self.S_g_hb)
            self.S_g_hs_list.append(self.S_g_hs)

            self.X_st_list.append(self.X_st)
            self.X_heater_list.append(self.X_heater)
            self.X_cond_list.append(self.X_cond)
            self.X_conv_list.append(self.X_conv)
            self.X_rad_rs_list.append(self.X_rad_rs)
            self.X_rad_hs_list.append(self.X_rad_hs)
            self.X_c_hb_list.append(self.X_c_hb)
            self.X_c_hs_list.append(self.X_c_hs)

            index += 1
            # The coefficient at the surface temperature just reached: the next step uses it, and the steady
            # surface balance is checked with it (criterion 3 of ``system_update``).
            h_next = self._convection_coefficient(self.T_hs, index)
            steady_residual = self.E_heater + net_radiation(self.T_hs) - self.A * h_next * (self.T_hs - self.T_a_room_K)
            stores_little = abs(self.Q_st) <= _STORAGE_RTOL * self.E_heater
            body_residual = abs(self.E_heater - self.Q_st - self.Q_cond)
            body_closes = body_residual <= body_tolerance
            surface_steady = abs(steady_residual) <= _STORAGE_RTOL * self.E_heater
            if stores_little and body_closes and surface_steady:
                break

            if index >= _MAX_STEPS:
                raise RuntimeError(self._no_steady_state_message(a, b, body_residual, steady_residual))

        # Gross outward exergy per electrical watt (see the system_update docstring); it counts
        # re-emitted room radiation, so it can exceed 1.  Net: (X_rad_hs + X_conv - X_rad_rs) / X_heater.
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
