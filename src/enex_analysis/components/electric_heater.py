import math
import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .._exponent_range import product_quotient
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
# power still stored.  The rounding residual at steady state is bounded by the stored
# power's sensitivity to one float64 spacing of the body temperature, C*V/dt * ulp(T_hb),
# plus a few roundings of the terms: it is at most 2.1e-12 of E_heater over the 14 runs of
# the test grid (10 W to 3 kW, dt 30 s and 3600 s), and at most 4.9e-8 over the 307 of 400
# random runs that solve (1 mW to 10 kW, dt 0.1 s to 1e5 s; 2.7 mW with dt = 425 s, where
# that sensitivity is 7.8e-8 of the input).
_BODY_RTOL = 1e-7

# Every value a step stores in its sample, with how it is computed (for the message when one is not finite).
_SAMPLE_FORMULAS = {
    "time": "(k + 1) * dt",
    "T_hb": "(E_heater + C*V/dt * T_hb_old + A*K_cond * T_hs) / (C*V/dt + A*K_cond)",
    "T_hs": "the root of the surface balance",
    "E_heater": "E_heater",
    "Q_st": "C*V * (T_hb - T_hb_old) / dt",
    "Q_cond": "w*E_heater + C*V/dt*w * (T_hb_old - T_hs) with w = A*K_cond/(C*V/dt + A*K_cond)",
    "Q_conv": "A*h * (T_hs - T_a_room)",
    "Q_rad_hs": "A*eps_hs*eps_rs*sigma * (T_hs**4 - T0**4)",
    "Q_rad_rs": "A*eps_hs*eps_rs*sigma * (T_mr**4 - T0**4)",
    "S_st": "C*V * ln(T_hb / T_hb_old) / dt",
    "S_heater": "0",
    "S_cond": "Q_cond / T_hb",
    "S_conv": "Q_conv / T_hs",
    "S_rad_rs": "4/3 * A*eps_hs*eps_rs*sigma * (T_mr**3 - T0**3)",
    "S_rad_hs": "4/3 * A*eps_hs*eps_rs*sigma * (T_hs**3 - T0**3)",
    "S_g_hb": "S_st + S_cond - S_heater",
    "S_g_hs": "S_rad_hs + S_conv - S_cond - S_rad_rs",
    "X_st": "Q_st - T0 * S_st",
    "X_heater": "E_heater",
    "X_cond": "Q_cond - T0 * S_cond",
    "X_conv": "Q_conv - T0 * S_conv",
    "X_rad_rs": "Q_rad_rs - T0 * S_rad_rs",
    "X_rad_hs": "Q_rad_hs - T0 * S_rad_hs",
    "X_c_hb": "-(X_st + X_cond - X_heater)",
    "X_c_hs": "-(X_rad_hs + X_conv - X_cond - X_rad_rs)",
}

# Everything a run of ``system_update`` sets on the heater.  A run removes it all first, so a run that fails keeps
# only what it completed itself, never an ``X_eff``, a balance or a step value of an earlier run.
_RUN_OUTPUTS = (
    *(f"{name}_list" for name in _SAMPLE_FORMULAS if name != "time"),
    *(name for name in _SAMPLE_FORMULAS if name != "E_heater"),
    "T_hb_old",
    "T_hb_next",
    "h_cp",
    "X_eff",
    "X_ratio_out_gross",
    "energy_balance",
    "entropy_balance",
    "exergy_balance",
    "T0_K",
    "T_mr_K",
    "T_a_room_K",
    "T_init_K",
    "C",
    "A",
    "V",
    "K_cond",
)


def _series_conductance(a, b):
    """``a*b/(a + b)`` [W/K] for positive finite ``a``, ``b`` with a finite sum, without forming ``a*b``.

    ``min(a, b) * (max(a, b)/(a + b))``: the second factor is in [0.5, 1] (rounded, at most 1, since ``a + b`` rounds
    to at least the larger term), so the product is at most ``min(a, b)`` and underflows only where the value is
    below the smallest float64.  ``a * (b/(a + b))`` lost it whenever ``b/(a + b)`` underflowed first: at ``a =
    1.56e305`` W/K and ``b = 6.4e-20`` W/K the ratio 4.1e-325 rounds to 0 although the conductance is 6.4e-20 W/K.
    """
    small, large = (a, b) if a <= b else (b, a)
    return small * (large / (a + b))


def _conduction_share(b, power, total):
    """``b*power/total`` [W], the share ``w*E_heater`` of the input that a step conducts, ``w = b/total``.

    ``total = a + b >= b``, so ``w`` is at most 1.  When ``w`` is a normal float64 its rounding is relative and ``w *
    power`` is at most ``power``.  Below the smallest normal float ``w`` keeps few or no digits (``k = epsilon_hs =
    1e-21`` with ``dt = 1e-301`` s rounded it to the smallest subnormal and put the first surface 0.0115 K high), and
    neither ``b*power`` nor ``power/total`` underflows or overflows only with the value (``power/total`` overflows
    for ``power = 1e300`` W over ``total = 3e-10`` W/K), so the value is taken from :func:`product_quotient`.  Then
    ``b/total`` is below 2.3e-308 and the value below 4.2 W: it cannot overflow, and it is rounded into the subnormal
    range only where it is that small.
    """
    w = b / total
    if w >= sys.float_info.min:
        return w * power
    return product_quotient((b, power), (total,))


def _trial_point(T_hs, who, lower, upper):
    """Which evaluation of a step's surface balance ``T_hs`` was, for messages."""
    if who == "bracket":
        return f"the upper end of the surface bracket [{lower!r}, {upper!r}] K"
    if who == "widened":
        return f"the upper end of the surface bracket widened to [{lower!r}, {upper!r}] K"
    if T_hs in (lower, upper):
        end = "lower" if T_hs == lower else "upper"
        return f"the {end} end of the surface bracket [{lower!r}, {upper!r}] K, as Brent's method takes it"
    return f"a point of Brent's method inside the surface bracket [{lower!r}, {upper!r}] K"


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
        only a NaN at its bracket point.  A finite input that makes Python
        raise instead of returning inf is a :class:`ValueError` too: ``D =
        5e-324`` divides by zero (the message lists the inputs), and a fourth
        power that overflows names the value it belongs to, ``Q_rad_rs`` before
        the first step at ``T0 = 1e100`` °C and ``Q_rad_hs`` of the step whose
        surface reaches 6.41e80 K (``epsilon_hs = 1e-300`` or 0 with ``E_heater
        = 1e84`` W), reported like a value that is inf (the user used to get
        only "the inputs are beyond what float64 can represent").  A
        coefficient can be finite while a term of the balance is
        not, so every evaluation of the surface balance, at the ends of the
        surface bracket, while the bracket is widened and at every point of
        Brent's method, checks its terms: the storage term ``C*V/dt * T_hb``,
        the conduction term ``A*K_cond * T_hs``, their sum with ``E_heater``,
        the body temperature, the conduction heat, the convection heat, the net
        radiation and the residual.  The first that is not finite raises
        :class:`ValueError` naming the step, the trial surface temperature and
        which evaluation it was, the term, its factors and its inputs, so
        Brent's method never receives a NaN (``dt = 1e-302`` s: ``C*V/dt =
        1.56e306`` W/K times 293.15 K; ``k = 1e303`` W/mK: ``A*K_cond =
        6.4e305`` W/K times 294.15 K; ``W = 1e306`` m with ``k = c = 1e-5`` and
        ``T_init = T_mr = 100`` °C: the convection heat at 374.15 K, the upper
        end of the bracket, where Brent's method used to stop at 333.15 K with
        "function value ... is NaN").  The steady surface balance after each
        step is checked the same way.  The surface bracket starts 1 K below the
        coldest of body, room air and room surfaces, or at half of it when that
        is below 2 K (1 K below room surfaces at 0.15 K was -0.85 K, and ``T_mr
        = -273`` °C with ``k = 1e-15`` W/mK and ``E_heater = 1e-9`` W ended in
        SciPy's bare "f(a) and f(b) must have different signs").  A bracket
        whose residual is negative at both ends raises :class:`ValueError`
        naming the step, both ends and both residuals before Brent's method
        runs.  A ``dt`` whose timestamp ``(k + 1) * dt`` overflows (``dt =
        1e308`` returned ``time = inf``) raises it before step ``k`` runs.  Every value a step
        stores (temperatures, energy, entropy and exergy rates, gross radiation
        included) must be finite before its sample is appended; otherwise
        :class:`ValueError` names the step, the value, its formula and the
        temperatures at the end of the step, and the step's sample enters no
        history (``c = 1e304``, ``D = 1`` m, ``dt = 1e307`` s: ``C*V`` times the
        temperature change overflows before the division by ``dt``, so
        ``Q_st`` is inf although the storage power is 346.42 W; ``W = 2e306``
        m with ``E_heater = 2e306`` W, ``T_mr = 20`` °C, ``k = 1e-4`` W/mK, ``c
        = 0.01`` J/kgK and ``dt = 3600`` s: the gross radiation ``Q_rad_hs`` is
        inf; with the other inputs at their defaults ``C*V/dt`` overflows
        first).  Both used to return a success with infinite rates in the
        history and, for the second, ``X_eff = nan``.  ``X_eff`` must be finite
        as well before the march returns.  So a sample, timestamp included, is
        appended to every history only when its step is complete, and the
        histories always have equal lengths.  A run first removes every result
        of an earlier run (histories, step values, ``X_eff``, the balances and
        derived quantities), so a run that fails holds no result of an earlier
        run and no ``X_eff`` or balance.  What it keeps is its own: the
        complete histories, the step values and the temperatures ``T_hb``,
        ``T_hs``, ``T_hb_old`` and ``T_hb_next`` of its last complete step
        (when none completed, no step value and ``T_hb = T_hs = T_init`` in
        K), and the derived quantities.
        Two of them are not those of the last complete step: ``h_cp`` is the
        coefficient of the step that was attempted (1.8106 W/m2K for the fifth
        step of ``W = 2.18e305`` m, ``T0 = -270`` °C, ``T_mr = T_a_room =
        T_init = 34`` °C, ``E_heater = 6e306`` W, ``c = 0.0437``, ``k =
        1.06e-3``, ``dt = 1`` s, where the fourth step used 1.7554), and the
        room radiation ``Q_rad_rs`` and ``S_rad_rs``, computed once before the
        march, stay as computed, ``Q_rad_rs = inf`` for the 2e306 m plate.  (A
        failed second run used to keep the ``X_eff`` of the first beside its
        own empty histories.)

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
        293.15 K), whose body balance misses 955 W at every step.  The
        conduction heat is evaluated with the body temperature eliminated
        (``w*E_heater + C*V/dt*w * (T_hb_old - T_hs)``, ``w = A*K_cond/(C*V/dt
        + A*K_cond)``), so one float64 spacing of the body temperature moves
        the body balance only through the stored power, by ``C*V/dt *
        ulp(T_hb)``; the conduction term ``A*K_cond * ulp(T_hb)`` (1.8e-9 W
        between 256 K and 512 K for the default body, above the body tolerance
        below 18 mW) does not enter it.  With it, the rounded body temperature
        times ``A*K_cond`` was noise in both the body balance and the surface
        residual: 1 mW solved at no step, and at ``k = 1.66e18`` W/mK the
        residual was negative at both ends of a bracket that held its root.
        When the storage sensitivity exceeds the tolerance and the balance does
        not close, the message gives it at the final body temperature, says
        that closure then depends on rounding, and gives the step at which it
        equals the tolerance at that spacing (the spacing doubles where the body
        crosses a power of two), or says that step is beyond float64.  It is a
        diagnostic, not a verdict.  Below about 2.5e-317 W the tolerance
        ``1e-7 * E_heater`` rounds to 0, and the message says so and gives no
        step (``E_heater = 1e-318`` W divided by it and ended in the
        :class:`ValueError` of the balance).  Of the 16
        steps tried from 1e-5 s to 1e12 s with the default body, 1 mW, 3 mW and
        10 mW each solve at the 12 from 3 s to 1e12 s and fail at the 3 below 1
        s (1e-5 s, 1e-3 s and 0.1 s), where the body balance does not close (a
        storage sensitivity of 8.9 to 8.9e5 times the tolerance), and at 1 s,
        where it does not close at 1 mW (8.9 times) and closes at 3 mW and 10 mW
        (3 and 0.89 times), whose 10000 steps of 1 s do not reach steady state.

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
        for name in _RUN_OUTPUTS:
            self.__dict__.pop(name, None)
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
            # Python float arithmetic raises instead of giving inf: a dimension so small that D / 2 underflows to 0.
            # The powers of the radiation are named where they are computed (Q_rad_rs, Q_rad_hs, the net radiation).
            inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._SCALAR_INPUTS)
            raise ValueError(
                f"ElectricHeater: the inputs are beyond what float64 can represent in the balance ({error}); {inputs}"
            ) from error

    def _no_steady_state_message(self, a, body_residual, steady_residual):
        """Facts of a march that did not meet the three criteria within ``_MAX_STEPS`` steps."""
        storage_ratio = abs(self.Q_st) / self.E_heater
        body_tolerance = _BODY_RTOL * self.E_heater
        steady_tolerance = _STORAGE_RTOL * self.E_heater
        head = f"ElectricHeater: did not reach steady state within {_MAX_STEPS} steps of dt = {self.dt} s: "
        # |Q_st| / E_heater overflows for a power near the smallest float64 while the body still stores watts
        # (E_heater = 1e-315 W stores 30.5 W at step 50).
        stored = (
            f"{storage_ratio:.3g} of E_heater"
            if math.isfinite(storage_ratio)
            else f"{abs(self.Q_st):.3g} W, beyond float64 as a fraction of E_heater"
        )
        residuals = (
            f"stored power {stored} (limit {_STORAGE_RTOL}), steady surface balance "
            f"residual {steady_residual:.3g} W (limit {steady_tolerance:.3g} W), body energy balance residual "
            f"|E_heater - Q_st - Q_cond| = {body_residual:.3g} W (limit {body_tolerance:.3g} W)"
        )
        # Sensitivity of the body balance to one float64 spacing of the body temperature (a diagnostic, not a
        # bound on every rounding error).  The conduction heat is evaluated without the body temperature, so only
        # the storage term C*V/dt * (T_hb - T_hb_old) moves with it: C*V/dt * ulp(T_hb), which falls as 1/dt.  The
        # spacing is that of the final body temperature; it doubles where the body crosses a power of two.
        spacing = math.ulp(self.T_hb)
        shift = a * spacing
        if body_tolerance == 0:
            # 1e-7 * E_heater below half the smallest subnormal: no residual but an exact 0 meets it, and no step
            # length brings the sensitivity down to it.
            return (
                f"{head}{residuals}; the body balance limit {_BODY_RTOL} * E_heater = {_BODY_RTOL} * "
                f"{self.E_heater!r} W rounds to 0 in float64, so this power has no representable limit and the body "
                f"balance can close only exactly (one float64 spacing of the body temperature moves the stored power "
                f"by C*V/dt * ulp(T_hb) = {shift:.3g} W)"
            )
        if body_residual > body_tolerance and shift > body_tolerance:
            # C*V * ulp(T_hb) / limit as its exact value rounded once: a*dt*ulp(T_hb) underflowed to 0 s for
            # c = 1e-318, dt = 1e-320 s and E_heater = 1e-15 W, whose step is 1.77e-308 s.
            equal_step = product_quotient((self.C * self.V, spacing), (body_tolerance,))
            where = (
                f"equals the limit at dt = {equal_step:.3g} s at this spacing"
                if math.isfinite(equal_step)
                else "would equal the limit only at a dt beyond the float64 range"
            )
            return (
                f"{head}{residuals}; one float64 spacing of the body temperature ({spacing:.3g} K at "
                f"{self.T_hb:.6g} K) moves the stored power C*V/dt * (T_hb - T_hb_old) by C*V/dt * ulp(T_hb) = "
                f"{shift:.3g} W, above the limit, so whether the body balance closes depends on rounding; that "
                f"sensitivity falls as 1/dt and {where}"
            )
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

    def _step_origin(self, step, T_hb_old):
        """Where step ``step`` starts, for messages: the initial state for step 1, else the body temperature."""
        if step == 1:
            return f"in step 1, from the initial state T_init = {self.T_init!r} °C = {T_hb_old!r} K"
        return f"in step {step}, from the body at {T_hb_old!r} K"

    def _raise_first_non_finite(self, terms, where):
        """Raise :class:`ValueError` for the first of ``terms`` that is not a finite float.

        ``terms`` holds ``(label, factors, value, input names)`` in the order the balance computes them, so the
        first non-finite one is where float64 failed; every later term only inherits it.  A value may be the
        :class:`OverflowError` that Python float powers raise instead of returning inf.
        """
        for label, factors, value, names in terms:
            if isinstance(value, OverflowError) or not math.isfinite(value):
                shown = f"OverflowError ({value})" if isinstance(value, OverflowError) else repr(value)
                inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in names)
                raise ValueError(
                    f"ElectricHeater: {label} = {factors} = {shown} is not a finite float64 {where}, for {inputs}"
                )
        raise AssertionError("a non-finite balance has a non-finite term")  # pragma: no cover

    def _require_finite_sample(self, sample, step, T_hb_old):
        """Raise :class:`ValueError` naming the first value of step ``step``'s ``sample`` that is not finite.

        The step's balance can be finite while a stored value is not: ``Q_st`` multiplies ``C*V`` by the
        temperature change before dividing by ``dt`` (``c = 1e304``, ``D = 1`` m, ``dt = 1e307`` s: inf, while the
        storage power is 346.42 W), and the gross radiation ``Q_rad_hs`` grows with the area (``W = 2e306`` m, with
        ``E_heater = 2e306`` W, ``T_mr = 20`` °C, ``k = 1e-4``, ``c = 0.01`` and ``dt = 3600`` s).  A value may be the
        :class:`OverflowError` that a Python float power raised instead of returning inf (``T_hs**4`` of a surface at
        6.41e80 K); it is reported in the same way.
        """
        for name, value in sample.items():
            if isinstance(value, OverflowError) or not math.isfinite(value):
                shown = f"OverflowError ({value})" if isinstance(value, OverflowError) else repr(value)
                inputs = ", ".join(f"{item}={getattr(self, item)!r}" for item in self._SCALAR_INPUTS)
                raise ValueError(
                    f"ElectricHeater: {name} = {_SAMPLE_FORMULAS[name]} = {shown} is not a finite float64 "
                    f"{self._step_origin(step, T_hb_old)} (body {sample['T_hb']!r} K, surface {sample['T_hs']!r} K "
                    f"at the end of the step), so the step's sample is not stored, for {inputs}"
                )

    def _surface_balance(self, T_hs, a, b, T_hb_old, net_radiation):
        """Terms of a step's surface balance at trial surface ``T_hs`` and its residual [W].

        Returns ``(stored, conducted, numerator, T_hb, q_cond, q_conv, q_net, residual)`` in the order they are
        computed; the residual is ``q_cond + q_net - q_conv``, the body temperature ``T_hb = (E_heater + a*T_hb_old
        + b*T_hs) / (a + b)`` with ``a = C*V/dt`` and ``b = A*K_cond``.  When a Python float power in the net
        radiation raises :class:`OverflowError`, ``q_net`` is that error and the residual is ``None``.

        The conduction heat ``b*(T_hb - T_hs)`` is evaluated with ``T_hb`` eliminated from the body balance, as
        ``w*E_heater + a*w*(T_hb_old - T_hs)`` with ``w = b/(a + b)`` in [0, 1]: multiplying the rounded body
        temperature by ``b`` adds ``b*ulp(T_hb)`` of noise, and at ``k = 1.66e18`` W/mK (``b = 1.06e21`` W/K) that
        noise turned the residual negative at both ends of the first bracket although its root is at 293.7588867833
        K.  The two products are formed so that each underflows only with its value (:func:`_series_conductance`,
        :func:`_conduction_share`): computing ``w`` first lost both when it fell below the smallest float64 (``dt =
        1e-301`` s with ``k = epsilon_hs = 1e-22`` stored the first surface at 288.15 K with no conduction heat
        instead of 293.0814 K).  ``a*w`` is never larger than ``a`` or ``b``, so no product of ``a`` and ``b`` is
        formed, ``w*E_heater`` is at most ``E_heater``, and ``a*w*|T_hb_old - T_hs|`` is at most the larger of
        ``a*T_hb_old`` and ``b*T_hs``: wherever the storage and conduction terms of the body balance are finite, so
        is the conduction heat.
        """
        stored = a * T_hb_old
        conducted = b * T_hs
        numerator = self.E_heater + stored + conducted
        T_hb = numerator / (a + b)
        q_cond = _conduction_share(b, self.E_heater, a + b) + _series_conductance(a, b) * (T_hb_old - T_hs)
        q_conv = self.A * self.h_cp * (T_hs - self.T_a_room_K)
        try:
            q_net = net_radiation(T_hs)
        except OverflowError as error:
            return stored, conducted, numerator, T_hb, q_cond, q_conv, error, None
        return stored, conducted, numerator, T_hb, q_cond, q_conv, q_net, q_cond + q_net - q_conv

    def _surface_balance_failure(self, terms, T_hs, a, b, T_hb_old, rad, T_mr, where):
        """Raise :class:`ValueError` for the first term of ``_surface_balance`` that is not finite."""
        stored, conducted, numerator, T_hb, q_cond, q_conv, q_net, residual = terms
        storage = ("c", "rho", "H", "W", "D", "dt")
        body = ("E_heater",) + storage + ("k",)
        named = [
            ("the storage term C*V/dt * T_hb", f"{a!r} W/K * {T_hb_old!r} K", stored, storage),
            ("the conduction term A*K_cond * T_hs", f"{b!r} W/K * {T_hs!r} K", conducted, ("H", "W", "k", "D")),
            (
                "the body balance E_heater + C*V/dt * T_hb + A*K_cond * T_hs",
                f"{self.E_heater!r} W + {stored!r} W + {conducted!r} W",
                numerator,
                body,
            ),
            (
                "the body temperature (E_heater + C*V/dt * T_hb + A*K_cond * T_hs) / (C*V/dt + A*K_cond)",
                f"{numerator!r} W / {a + b!r} W/K",
                T_hb,
                body,
            ),
            (
                "the conduction heat w*E_heater + C*V/dt*w * (T_hb_old - T_hs) with w = A*K_cond/(C*V/dt + A*K_cond)",
                f"{_conduction_share(b, self.E_heater, a + b)!r} W + {_series_conductance(a, b)!r} W/K * "
                f"({T_hb_old!r} K - {T_hs!r} K)",
                q_cond,
                body,
            ),
            (
                "the convection heat A*h * (T_hs - T_a_room)",
                f"{self.A!r} m2 * {self.h_cp!r} W/m2K * ({T_hs!r} K - {self.T_a_room_K!r} K)",
                q_conv,
                ("H", "W", "T_a_room"),
            ),
            (
                "the net radiation A*eps_hs*eps_rs*sigma * (T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2)",
                f"{rad!r} W/K4 * ({T_mr!r} K - {T_hs!r} K)*({T_mr!r} K + {T_hs!r} K)*({T_mr!r}**2 + {T_hs!r}**2) K2",
                q_net,
                ("H", "W", "epsilon_hs", "epsilon_rs", "T_mr"),
            ),
            (
                "the surface balance residual (conduction heat + net radiation - convection heat)",
                f"{q_cond!r} W + {q_net!r} W - {q_conv!r} W",
                residual,
                self._SCALAR_INPUTS,
            ),
        ]
        self._raise_first_non_finite(named, where)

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
        # A Python float power raises instead of returning inf (T0 = 1e100 °C to the fourth power); the cubes of
        # S_rad_rs cannot overflow where the fourth powers did not.
        try:
            self.Q_rad_rs = rad * (T_mr**4 - T0**4)
        except OverflowError as error:
            inputs = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._SCALAR_INPUTS)
            raise ValueError(
                f"ElectricHeater: Q_rad_rs = {_SAMPLE_FORMULAS['Q_rad_rs']} = OverflowError ({error}) is not a finite "
                f"float64 before the first step (room surfaces at T_mr = {T_mr!r} K, dead state T0 = {T0!r} K), "
                f"for {inputs}"
            ) from error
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
            step = index + 1

            def surface_residual(T_hs, evaluation, a=a, b=b, T_hb_old=T_hb_old, step=step):
                """Surface balance residual at trial ``T_hs``; a term that is not finite is a named ValueError.

                ``evaluation`` is ``(who, lower, upper)``: ``who`` is "bracket" or "widened" for the upper end that
                the bracket loop tests, "brent" for Brent's method.
                """
                terms = self._surface_balance(T_hs, a, b, T_hb_old, net_radiation)
                residual = terms[-1]
                # The residual does not use the body temperature, so both are tested: a non-finite storage or
                # conduction term or body balance makes T_hb non-finite, any other term the residual (or None).
                # float64 has no operation here that turns inf or NaN back into a finite number.
                if residual is None or not math.isfinite(residual) or not math.isfinite(terms[3]):
                    where = (
                        f"{self._step_origin(step, T_hb_old)}, where the surface balance was evaluated at the trial "
                        f"surface temperature {T_hs!r} K ({_trial_point(T_hs, *evaluation)})"
                    )
                    self._surface_balance_failure(terms, T_hs, a, b, T_hb_old, rad, T_mr, where)
                return residual

            # The residual decreases strictly with T_hs, so the root is unique.  The lower end stays above absolute
            # zero: 1 K below a 0.15 K room surface is -0.85 K, where the fourth power of the radiation makes the
            # residual negative and the bracket missed the positive root.
            coldest = min(T_hb_old, self.T_a_room_K, T_mr)
            lower = max(coldest - 1.0, coldest / 2)
            upper = max(T_hb_old, self.T_a_room_K, T_mr) + 1.0
            who = "bracket"
            while (upper_residual := surface_residual(upper, (who, lower, upper))) > 0:
                upper += 2 * (upper - lower)
                who = "widened"
            lower_residual = surface_residual(lower, ("brent", lower, upper))
            if lower_residual < 0 and upper_residual < 0:
                raise ValueError(
                    "ElectricHeater: the surface balance residual is negative at both ends of its bracket "
                    f"{self._step_origin(step, T_hb_old)}: "
                    f"{lower_residual!r} W at the lower end {lower!r} K and {upper_residual!r} W at the upper end "
                    f"{upper!r} K, so Brent's method has no sign change to start from"
                )
            T_hs_new = brentq(
                lambda T_hs, ends=(lower, upper): surface_residual(T_hs, ("brent", *ends)),
                lower,
                upper,
                xtol=1e-12,
                rtol=4 * np.finfo(float).eps,
            )
            # The body temperature of the root, E_heater + a*T_hb_old + b*T_hs over a + b, and the conduction heat
            # the residual used, with T_hb eliminated: the step stores the heat its surface balance closed with.
            root_terms = self._surface_balance(T_hs_new, a, b, T_hb_old, net_radiation)
            T_hb, Q_cond = root_terms[3], root_terms[4]
            T_hs = T_hs_new

            # Energy [W]
            Q_st = self.C * self.V * (T_hb - T_hb_old) / self.dt
            Q_conv = self.A * self.h_cp * (T_hs - self.T_a_room_K)
            try:
                Q_rad_hs = rad * (T_hs**4 - T0**4)
            except OverflowError as error:
                # A Python float power raises where a product gives inf (a surface at 6.41e80 K with epsilon_hs =
                # 1e-300): the sample so far, with this value as the error, names the first value that is not finite.
                # T0**4 was computed for Q_rad_rs, and T_hs**3 of S_rad_hs is below T_hs**4, so this is the only power.
                computed = {"time": timestamp, "T_hb": T_hb, "T_hs": T_hs, "E_heater": self.E_heater}
                computed |= {"Q_st": Q_st, "Q_cond": Q_cond, "Q_conv": Q_conv, "Q_rad_hs": error}
                self._require_finite_sample(computed, step, T_hb_old)
                raise AssertionError("a sample with an overflow has a non-finite value") from error  # pragma: no cover

            # Entropy balance [W/K]
            S_st = self.C * self.V * math.log(T_hb / T_hb_old) / self.dt
            S_heater = 0.0  # electricity carries no entropy
            S_cond = Q_cond / T_hb
            S_conv = Q_conv / T_hs
            S_rad_hs = 4 / 3 * rad * (T_hs**3 - T0**3)
            S_g_hb = S_st + S_cond - S_heater
            S_g_hs = S_rad_hs + S_conv - S_cond - self.S_rad_rs

            # Exergy balance [W]: X = Q - T0 * S for every flow
            X_st = Q_st - T0 * S_st
            X_heater = self.E_heater
            X_cond = Q_cond - T0 * S_cond
            X_conv = Q_conv - T0 * S_conv
            X_rad_rs = self.Q_rad_rs - T0 * self.S_rad_rs
            X_rad_hs = Q_rad_hs - T0 * S_rad_hs
            X_c_hb = -(X_st + X_cond - X_heater)
            X_c_hs = -(X_rad_hs + X_conv - X_cond - X_rad_rs)

            # The completed sample: every value is checked before any history grows, and then appended to every
            # history at once; a value that is not finite leaves the model as it was before the step.
            sample = {
                "time": timestamp,
                "T_hb": T_hb,
                "T_hs": T_hs,
                "E_heater": self.E_heater,
                "Q_st": Q_st,
                "Q_cond": Q_cond,
                "Q_conv": Q_conv,
                "Q_rad_hs": Q_rad_hs,
                "Q_rad_rs": self.Q_rad_rs,
                "S_st": S_st,
                "S_heater": S_heater,
                "S_cond": S_cond,
                "S_conv": S_conv,
                "S_rad_rs": self.S_rad_rs,
                "S_rad_hs": S_rad_hs,
                "S_g_hb": S_g_hb,
                "S_g_hs": S_g_hs,
                "X_st": X_st,
                "X_heater": X_heater,
                "X_cond": X_cond,
                "X_conv": X_conv,
                "X_rad_rs": X_rad_rs,
                "X_rad_hs": X_rad_hs,
                "X_c_hb": X_c_hb,
                "X_c_hs": X_c_hs,
            }
            self._require_finite_sample(sample, step, T_hb_old)
            self.T_hb_old, self.T_hb_next, self.T_hb, self.T_hs = T_hb_old, T_hb, T_hb, T_hs
            for name, value in sample.items():
                if name != "time":
                    setattr(self, name, value)
                getattr(self, name if name == "time" else f"{name}_list").append(value)

            index += 1
            # The coefficient at the surface temperature just reached: the next step uses it, and the steady
            # surface balance is checked with it (criterion 3 of ``system_update``).
            h_next = self._convection_coefficient(self.T_hs, index)
            q_net = net_radiation(self.T_hs)
            q_conv = self.A * h_next * (self.T_hs - self.T_a_room_K)
            steady_residual = self.E_heater + q_net - q_conv
            if not math.isfinite(steady_residual):
                self._raise_first_non_finite(
                    [
                        (
                            "the net radiation A*eps_hs*eps_rs*sigma * (T_mr**4 - T_hs**4)",
                            f"{rad!r} W/K4 with T_mr = {T_mr!r} K and T_hs = {self.T_hs!r} K",
                            q_net,
                            ("H", "W", "epsilon_hs", "epsilon_rs", "T_mr"),
                        ),
                        (
                            "the convection heat A*h * (T_hs - T_a_room)",
                            f"{self.A!r} m2 * {h_next!r} W/m2K * ({self.T_hs!r} K - {self.T_a_room_K!r} K)",
                            q_conv,
                            ("H", "W", "T_a_room"),
                        ),
                        (
                            "the steady surface balance residual E_heater + net radiation - convection heat",
                            f"{self.E_heater!r} W + {q_net!r} W - {q_conv!r} W",
                            steady_residual,
                            self._SCALAR_INPUTS,
                        ),
                    ],
                    f"in the steady surface test after step {index}, at the surface temperature {self.T_hs!r} K "
                    f"that step reached, with its convection coefficient {h_next!r} W/m2K",
                )
            stores_little = abs(self.Q_st) <= _STORAGE_RTOL * self.E_heater
            body_residual = abs(self.E_heater - self.Q_st - self.Q_cond)
            body_closes = body_residual <= body_tolerance
            surface_steady = abs(steady_residual) <= _STORAGE_RTOL * self.E_heater
            if stores_little and body_closes and surface_steady:
                break

            if index >= _MAX_STEPS:
                raise RuntimeError(self._no_steady_state_message(a, body_residual, steady_residual))

        # Net exergy delivered to the room per electrical watt (see the system_update docstring);
        # the gross ratio counts the re-emitted room radiation and can exceed 1.
        X_ratio_out_gross = (self.X_rad_hs + self.X_conv) / self.X_heater
        X_eff = (self.X_rad_hs + self.X_conv - self.X_rad_rs) / self.X_heater
        for formula, terms, value in (
            (
                "X_ratio_out_gross = (X_rad_hs + X_conv) / X_heater",
                f"({self.X_rad_hs!r} W + {self.X_conv!r} W) / {self.X_heater!r} W",
                X_ratio_out_gross,
            ),
            (
                "X_eff = (X_rad_hs + X_conv - X_rad_rs) / X_heater",
                f"({self.X_rad_hs!r} W + {self.X_conv!r} W - {self.X_rad_rs!r} W) / {self.X_heater!r} W",
                X_eff,
            ),
        ):
            if not math.isfinite(value):
                self._raise_first_non_finite(
                    [(formula, terms, value, self._SCALAR_INPUTS)],
                    f"after the steady step {index}; the run is not returned as a success",
                )
        self.X_ratio_out_gross = X_ratio_out_gross
        self.X_eff = X_eff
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
