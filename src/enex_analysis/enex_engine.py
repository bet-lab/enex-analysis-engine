"""
Energy, Entropy, and Exergy Analysis Engine.

This module contains classes for modeling various energy systems including:
- Domestic hot water systems (electric boiler, gas boiler, heat pump boiler)
- Air source heat pumps (cooling and heating modes)
- Ground source heat pump ``GroundSourceHeatPumpEmpirical`` (re-exported from TMHP)
"""

import math
import sys
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from ._exponent_range import product_quotient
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


# Derived temperatures [°C] and the inputs each one is computed from.
_DERIVED_TEMPERATURES = {
    "T_a_int_out": ("T_a_room", "dT_a_int"),
    "T_r_int": ("T_a_room", "dT_r_int"),
    "T_a_ext_out": ("T0", "dT_a_ext"),
    "T_r_ext": ("T0", "dT_r_ext"),
}


# The constant of ``calc_util.C2K`` (the float64 nearest 273.15), so the kelvin values summed from the inputs below
# are those of ``T + 273.15`` without the rounding of ``T``.
_KELVIN_OFFSET = cu.C2K(0.0)


def _exact_sum(*terms):
    """The sum of ``terms`` rounded once (:func:`math.fsum`), or an infinity of the largest term's sign when a partial
    sum overflows float64 (``math.fsum`` raises :class:`OverflowError` there)."""
    try:
        return math.fsum(terms)
    except OverflowError:
        return math.copysign(math.inf, max(terms, key=abs))


def _signed_offset(hp, name):
    """``(base, offset)`` of the derived temperature ``name`` (see ``_DERIVED_TEMPERATURES``): the input it is derived
    from and the input offset with the sign of ``_derive_temperatures`` (the cooling indoor temperatures lie below the
    room air and the outdoor ones above ``T0``, heating the reverse)."""
    base, offset = _DERIVED_TEMPERATURES[name]
    below = (base == "T_a_room") == isinstance(hp, AirSourceHeatPump_cooling)
    return base, -getattr(hp, offset) if below else getattr(hp, offset)


def _offset_from_dead_state(hp, name):
    """``T - T0`` [K] of the derived temperature ``name``, summed exactly from the inputs.

    A derived temperature is stored rounded to the float64 spacing of its Celsius value: subtracting ``T0`` from it,
    or ``T0_K`` from its kelvin value, loses the offset where it is below that spacing (a refrigerant 2e20 K above
    ``T0 = 1e40`` °C is stored at ``T0`` itself, and 2e-15 K at ``T0 = 0`` °C vanishes when 273.15 is added).  The
    offset is the signed input offset for the outdoor temperatures and the exactly rounded sum of ``T_a_room - T0``
    and the signed indoor offset for the indoor ones (:func:`_exact_sum`).
    """
    base, signed = _signed_offset(hp, name)
    return _exact_sum(hp.T_a_room, -hp.T0, signed) if base == "T_a_room" else signed


def _set_kelvin(hp):
    """Set the Kelvin twins (``*_K``) of all air-source temperatures [°C].

    The kelvin value of a derived temperature is the exactly rounded sum of its input, its signed input offset and
    273.15 (:func:`_exact_sum`), not the stored Celsius value plus 273.15: that value is rounded to the spacing of the
    Celsius temperature (5.7e-14 K near -273.15 °C), which near absolute zero is a large part of the kelvin value.  A
    room 3.25e-11 K above absolute zero with a 3.3e-18 K refrigerant offset stored the refrigerant at the room
    temperature, and the indoor destruction of cooling came out -1.1e-7 of its terms with ``X_eff = 1.00000001``.
    Inputs and the dead state are single values, so their kelvin values are ``T + 273.15`` as before.

    A derived temperature or its Kelvin value that is not finite raises :class:`ValueError` naming it and its
    inputs, Off included: finite inputs can still overflow when added (``T0 = 1e308`` °C with ``dT_r_ext = 1e308``
    K gave an infinite outdoor refrigerant temperature, which the lowest-temperature check cannot see).
    """
    for name, inputs in _DERIVED_TEMPERATURES.items():
        celsius = getattr(hp, name)
        base, signed = _signed_offset(hp, name)
        kelvin = _exact_sum(getattr(hp, base), signed, _KELVIN_OFFSET)
        if not (math.isfinite(celsius) and math.isfinite(kelvin)):
            given = ", ".join(f"{item}={getattr(hp, item)}" for item in inputs)
            raise ValueError(
                f"{type(hp).__name__}: the derived temperature {name} = {celsius} °C ({name}_K = {kelvin} K) "
                f"is not finite for {given}; the inputs are beyond what float64 can represent"
            )
        setattr(hp, f"{name}_K", kelvin)
    hp.T0_K = cu.C2K(hp.T0)
    hp.T_a_room_K = cu.C2K(hp.T_a_room)
    hp.T_a_int_in_K = cu.C2K(hp.T_a_int_in)
    hp.T_a_ext_in_K = cu.C2K(hp.T_a_ext_in)
    coldest = min(hp.T0_K, hp.T_a_room_K, hp.T_r_int_K, hp.T_r_ext_K)
    if not coldest > 0:
        raise ValueError(
            f"{type(hp).__name__}: absolute temperatures must be positive "
            f"(T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, lowest derived {coldest} K)"
        )


def _correlation_cop(hp, mode):
    """COP [-] of the ``tmhp.cop`` correlation for ``mode``, rejected unless physical.

    Heating and cooling share this guard.  The ``tmhp.cop`` correlations
    document no fitted temperature range (only the part-load ratio is clamped
    to [0.2, 1]), so the guard uses physical limits only, each raising
    :class:`ValueError` with its reason and the inputs:

    * a finite cooling ``COP_ref`` that is not positive, before the
      correlation uses it: the correlation divides ``COP_ref`` by a
      temperature factor that is negative for a cold indoor outlet, so a
      negative ``COP_ref`` gave a positive COP below the Carnot limit (3.18 at
      room -15 °C, outdoor 0 °C, 6000 W, ``COP_ref = -0.5``).  Heating has no
      rated COP;
    * the correlation's denominator vanishes (``ZeroDivisionError``; the
      inputs are Python floats by then), a Python float operation inside it
      overflows (``OverflowError``; ``T0 = 1e200`` °C), or the COP is otherwise not finite:
      a non-finite cooling ``COP_ref`` is named as the cause, any other
      non-finite result is reported as an overflow of the correlation;
    * cooling COP not positive, or heating COP below 1 (``COP = 1`` is
      accepted: all compressor work becomes indoor heat, the outdoor coil
      carries no heat);
    * the refrigerant temperatures give no lift, i.e. the hot-side refrigerant
      (indoor in heating, outdoor in cooling) is not warmer than the cold-side
      one, so the Carnot COP ``T_r_int / lift`` is undefined;
    * COP above the exact Carnot COP ``T_r_int_K / lift`` of the inputs: the
      lift and the indoor refrigerant's kelvin value are the exact sums of the
      inputs (with the constant 273.15 of ``C2K``), and ``COP * lift >
      T_r_int_K`` is decided on exact rationals, without rounding the quotient
      (a COP at or below it is accepted; equal to it is a reversible
      refrigerant loop).  Above it the refrigerant loop would destroy negative
      exergy.  The rounded quotient admitted COPs above the limit where it is
      subnormal: cooling a room at -273.1499999999999 °C with ``T0 = 1.7e308``
      °C has an exact limit of 3.3437e-322, which rounds to the stored COP
      3.36e-322 (0.48% above it), and ran at ``X_eff = 1.00476``.  At or
      below the limit the efficiency is at most 1 in exact arithmetic at the
      exact flow.  In exact arithmetic at the model's flow, fan powers and COP
      the indoor air carries at most ``Q_r_int -/+ E_fan_int + t`` (cooling/
      heating; ``t`` the exact residual of the indoor flow balance), gains at
      most ``1/COP_Carnot`` of exergy per unit heat (it stays between its
      inlet and the indoor refrigerant, the outdoor refrigerant lies beyond the
      dead state),
      and ``X_in >= Q_r_int/COP_Carnot + E_fan_int``; the fan heat cancels, so
      ``X_eff <= 1 + t/Q_r_int`` and ``-X_c <= (t/Q_r_int)*X_in``, also where
      the fan heat cancels the load (``Q_a_int = 0``).  ``t <= 1.126*tol +
      2**-1072`` W with ``tol`` the solver's float tolerance of the balance
      (the terms scaled before adding where their sum overflows).  The model's
      own roundings come on top, observed only: at most about ``3.73*u`` from
      the exact efficiency, so a stored value can exceed the bound at the
      actual ``t`` (by up to about ``2.6*u`` observed) and stayed within it
      with ``t`` replaced by its upper bound; ``X_eff - 1`` up to 32 float64
      spacings, with subnormal and with normal flows.
    """
    inputs = f"T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, Q_r_int={hp.Q_r_int} W, Q_r_max={hp.Q_r_max} W" + (
        f", COP_ref={hp.COP_ref}" if mode == "cooling" else ""
    )
    name = f"{type(hp).__name__}: calc_ASHP_{mode}_COP"
    if mode == "cooling" and math.isfinite(hp.COP_ref) and not hp.COP_ref > 0:
        # The correlation is COP_ref * PLR / (EIR_by_T * EIR_by_PLR): a negative rated COP and a negative
        # temperature factor (cold indoor outlet) cancel to a positive COP that every later check accepts.
        raise ValueError(
            f"{type(hp).__name__}: COP_ref={hp.COP_ref} is not a positive rated cooling COP; a running cooling "
            f"unit needs COP_ref > 0 at {inputs}"
        )
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if mode == "heating":
                cop = calc_ASHP_heating_COP(T0=hp.T0_K, Q_r_int=hp.Q_r_int, Q_r_max=hp.Q_r_max)
            else:
                cop = calc_ASHP_cooling_COP(hp.T_a_int_out_K, hp.T_a_ext_in_K, hp.Q_r_int, hp.Q_r_max, hp.COP_ref)
    except ZeroDivisionError as error:
        raise ValueError(f"{name} divides by zero (its denominator vanishes) at {inputs}") from error
    except OverflowError as error:
        # Python float arithmetic raises (NumPy's would give inf): T0 = 1e200 °C squares past 1.8e308.
        raise ValueError(f"{name} overflows float64 (the correlation polynomial) at {inputs}") from error
    cop = float(cop)
    if not math.isfinite(cop):
        # Every operating input is finite here (require_finite); COP_ref is only checked now, when the unit runs.
        if mode == "cooling" and not math.isfinite(hp.COP_ref):
            raise ValueError(
                f"{name} gave a non-finite COP {cop} because COP_ref={hp.COP_ref} is not finite at {inputs}"
            )
        raise ValueError(f"{name} gave a non-finite COP {cop} (the correlation overflowed) at {inputs}")
    minimum, rule = (1.0, ">= 1") if mode == "heating" else (0.0, "> 0")
    if not (cop >= minimum if mode == "heating" else cop > minimum):
        raise ValueError(
            f"{type(hp).__name__}: {mode} COP {cop:.6g} from calc_ASHP_{mode}_COP is not physical "
            f"(must be {rule}; compressor power would be {hp.Q_r_int / cop if cop else float('inf'):.6g} W). "
            f"The correlation is outside its valid regime at {inputs}."
        )
    # Temperature lift [K] from the cold to the hot refrigerant side; the indoor
    # refrigerant is the hot side in heating and the cold side in cooling.  It
    # is summed exactly from the inputs: adding 273.15 to each temperature first
    # rounds a lift of 1e-15 K to 0 (or leaves it as noise), and the stored
    # Celsius temperatures lose a lift below their own spacing (two 1000 K
    # offsets about T0 = T_a_room = 1e20 C store equal temperatures).
    if mode == "heating":
        lift = math.fsum((hp.T_a_room, -hp.T0, hp.dT_r_int, hp.dT_r_ext))
    else:
        lift = math.fsum((hp.T0, -hp.T_a_room, hp.dT_r_int, hp.dT_r_ext))
    if not lift > 0:
        raise ValueError(
            f"{type(hp).__name__}: no {mode} temperature lift between refrigerant temperatures "
            f"{hp.T_r_int} °C (indoor) and {hp.T_r_ext} °C (outdoor); the Carnot COP is undefined at {inputs}"
        )
    # The Carnot COP T_r_int_K/lift, compared without rounding: the quotient rounds, and where it is subnormal it
    # rounds by up to half the subnormal spacing (an exact limit of 3.3437e-322 rounds to 3.36e-322, 0.48% above it,
    # and one of 2.53e-324 to 4.94e-324).  The lift and the indoor refrigerant's kelvin value are the exact sums of
    # the inputs (with the constant 273.15 of C2K), so COP*lift > T_r_int_K is decided on exact rationals: integers
    # in units of 2**-1074, the spacing every finite float64 is a multiple of.
    lift_exact = _scaled_exact_sum(
        (hp.T_a_room, -hp.T0, hp.dT_r_int, hp.dT_r_ext)
        if mode == "heating"
        else (hp.T0, -hp.T_a_room, hp.dT_r_int, hp.dT_r_ext)
    )
    base, signed = _signed_offset(hp, "T_r_int")
    kelvin_exact = _scaled_exact_sum((getattr(hp, base), signed, _KELVIN_OFFSET))
    if _scaled_exact_sum((cop,)) * lift_exact > kelvin_exact << _SUBNORMAL_EXPONENT:
        try:
            limit = kelvin_exact / lift_exact
        except OverflowError:
            limit = math.inf
        raise ValueError(
            f"{type(hp).__name__}: {mode} COP {cop!r} exceeds the Carnot limit T_r_int_K/lift = {limit!r} (the exact "
            f"quotient of the inputs' refrigerant kelvin value {hp.T_r_int_K!r} K and lift {lift!r} K, rounded to "
            f"float64; the comparison COP*lift > T_r_int_K is exact) between refrigerant temperatures {hp.T_r_int} °C "
            f"and {hp.T_r_ext} °C at {inputs}."
        )
    return cop


# Every finite float64 is an integer multiple of 2**-1074, the smallest subnormal.
_SUBNORMAL_EXPONENT = 1074


def _scaled_exact_sum(terms):
    """The exact sum of float ``terms`` times 2**1074, an :class:`int` (no rounding: each float is an integer
    multiple of 2**-1074, and :meth:`float.as_integer_ratio` gives its denominator as a power of two)."""
    total = 0
    for value in terms:
        top, bottom = value.as_integer_ratio()
        total += top << (_SUBNORMAL_EXPONENT - bottom.bit_length() + 1)
    return total


# Relative tolerance factor of the air-flow energy balance, in units of the
# float machine epsilon times the magnitude of the terms being balanced.
_BALANCE_TOL_EPS = 16

# Bracket tolerances of the air-flow root: relative only (the smallest positive normal float
# as the absolute floor).  An absolute ``xtol`` of 1e-15 m3/s is 1.2e-11 W of residual at
# c_a*rho_a*dT = 1.2e4 W/(m3/s), 17 times the documented bound at 100 W, and returned zero
# flow for a 1e-12 W load whose balancing flow is 8e-17 m3/s.
_FLOW_XTOL = sys.float_info.min
_FLOW_RTOL = 4 * np.finfo(float).eps
_FLOW_MAXITER = 5000

# The bound's factor 16 * eps is 2**-48: scaling by a power of two is exact, so a bound whose terms add past
# 1.8e308 W is formed from the scaled terms with the value the formula has without the float64 range limit.
_TOL_SCALE = _BALANCE_TOL_EPS * float(np.finfo(float).eps)


def _finite_bracket_end(imbalance, lo, hi, unit):
    """Narrow ``[lo, hi]`` to an upper end with a finite, non-negative residual.

    ``imbalance(lo)`` is finite and negative, ``imbalance(hi)`` is +inf: the heat the air carries at ``hi`` exceeds
    the coil heat by more than float64 holds.  The residual is monotone in the bracket, so it is finite and positive
    between its root and the flow where it passes 1.8e308 W; bisection finds such a flow, and Brent's method then
    works on finite values only.  Returns ``(lo, hi)``.

    When the bisection reaches adjacent floats with the upper one still +inf, :class:`ValueError` is raised, also if
    the residual at ``lo`` is within its bound: with the coil heat at the largest float64 no finite upper end may
    exist (cooling ``Q_r_int = Q_r_max = 500`` W, ``COP_ref = 2.45314392900419e-306``, ``dT_a_ext = 3e304`` K and
    ``dT_r_ext = 3.3e304`` K: -2.0e292 W at 4.867345273259054 m3/s against a bound of 1.3e294 W, inf at the next
    float).  No flow is published from such a bracket.
    """
    while True:
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            raise ValueError(
                f"{unit}: the air-flow residual is not finite at {hi} m3/s and no flow in [{lo}, {hi}] m3/s gives a "
                "finite upper end for the root"
            )
        residual = imbalance(mid)
        if not math.isfinite(residual):
            hi = mid
        elif residual < 0:
            lo = mid
        else:
            return lo, mid


def _polish_to_tolerance(imbalance, tolerance, lo, hi):
    """Bisect ``[lo, hi]`` (``imbalance(lo) < 0 <= imbalance(hi)``) until ``|imbalance| <= tolerance``.

    Returns the flow, or ``None`` when the bracket cannot be narrowed any further (adjacent floats)
    without meeting the tolerance.
    """
    for _ in range(2200):  # enough halvings to go from 5 m3/s to the smallest subnormal
        mid = 0.5 * (lo + hi)
        if not lo < mid < hi:
            return None
        residual = imbalance(mid)
        if abs(residual) <= tolerance(mid):
            return mid
        if residual < 0:
            lo = mid
        else:
            hi = mid
    return None


def _air_flow_with_fan_heat(fan, coil_heat_to_air, dT_air, unit):
    """Air flow [m3/s] and fan power [W] of one unit with the fan's heat in the air stream.

    The fan's electrical power ends up as heat in the air it moves, so the air
    enthalpy change is ``coil_heat_to_air + E_fan``:
    ``c_a * rho_a * dV * dT_air = |coil_heat_to_air + E_fan(dV)|``, where
    ``coil_heat_to_air`` is signed (positive when the coil heats the air) and
    ``dT_air`` is the magnitude of the air temperature change.

    The balance is solved over the fan's admissible flow range
    ``[0, catalog maximum]``.  When the coil heats the air the fan heat adds to
    it, and fan power can grow faster than the air capacity, so the balance can
    hold at two flows, or inside the range only.  The range is split where the
    residual is monotone (:meth:`Fan.monotone_breakpoints`) and the lowest
    balancing flow (least fan power) is returned.  No flow in the range
    satisfying the balance raises :class:`ValueError`.

    A breakpoint counts as balancing when the residual
    ``r(dV) = c_a*rho_a*dT_air*dV - |coil_heat_to_air + E_fan(dV)|`` there is
    at least ``-tol(dV)`` with
    ``tol(dV) = 16 * eps * (|coil_heat_to_air| + E_fan(dV) + c_a*rho_a*dT_air*dV)``
    (``eps`` the float64 machine epsilon).  At a tangency the residual's local
    maximum is exactly 0 (a double root at a breakpoint), and rounding in the
    three terms leaves it a few ulps below zero: up to ``0.53 * eps`` times
    their magnitude in 366 constructed tangencies on all three fans (affinity
    and fitted segments; a 72 W, 0.2557 K case gave -1.4e-14 W).  A strict
    ``r >= 0`` skipped that piece and returned a larger flow or no flow.  The
    factor 16 keeps a 30-fold margin, and the tolerance stays near 1e-12 W at
    a few hundred watts, far below any physical meaning.

    Contract: the returned flow is the lowest flow at which the balance holds
    within ``tol(dV)``.  Near a tangency this can be a breakpoint at which the
    exact fitted polynomial has no root, by at most that residual.  The fan
    coefficients come from ``curve_fit`` and differ by about 1e-9 between
    platforms, so whether an exact root exists at a tangency is not a stable
    property, and residuals of 1e-13 W have no physical meaning.  An exact
    (Sturm chain) count of the fitted catalog roots, for loads 32 ulp above the
    exact maximum of the affinity segment, which is 4.5e-13 W (fan1, 0.2557 K),
    4.5e-13 W (fan2, 0.3129 K) and 9.0e-13 W (fan2, 0.467 K) short of the
    balance, finds no root in the whole catalog range for fan2, 0.3129 K, and
    a first root only at 1.4788 m3/s (fan1) and 1.9871 m3/s (fan2, 0.467 K).
    The solver returns the breakpoints 0.3434, 0.3909 and 0.4775 m3/s.  A miss
    of 1e-9 of the terms is rejected.
    No high-precision root certification is attempted.

    The root inside a bracket is found with a relative-only bracket tolerance
    (``rtol = 4 * eps``, absolute ``xtol`` the smallest positive normal float), so
    an ordinary root meets the same bound ``|r(dV)| <= tol(dV)``: default heating at
    100 W had a residual of 2.885e-12 W against the bound 7.105e-13 W when the
    absolute ``xtol`` was 1e-15 m3/s.  A root that still exceeds the bound is
    bisected within its bracket until it meets it; if no flow in the bracket does
    (adjacent floats), :class:`ValueError` is raised.  The tangency policy above
    is unchanged.

    Terms near the float64 limit: when ``|coil_heat_to_air| + E_fan +
    c_a*rho_a*dT_air*dV`` exceeds 1.8e308 W, each term is scaled by ``16 * eps``
    (a power of two, so exactly) before they are added; the bound keeps its
    value instead of becoming inf, which accepted any residual (cooling at
    ``COP_ref = 4.2e-305`` with ``dT_a_ext = 1e304`` K returned 5 m3/s, 1.07e308
    W short of the 1.686e308 W outdoor heat; the bound is 8.18e293 W).  A
    residual whose carried heat ``c_a*rho_a*dT_air*dV`` overflows is +inf
    (the coil heat and fan power are finite, so it cannot be -inf or NaN); it
    only marks a bracket end whose air carries more than the coil heat, and
    that end is bisected to a finite residual before Brent's method starts
    (``dT_a_ext = 4e304`` K: 3.4237 m3/s, where the inf bound accepted 0.8
    m3/s).  Where no finite upper end exists down to adjacent floats, the run is
    rejected (:func:`_finite_bracket_end`), even when the residual at the lower
    float is within the bound: an outdoor coil heat of 1.8e308 W at ``dT_a_ext =
    3e304`` K.  A non-finite residual or bound is never taken as a balance.  Where every term and the bound are finite (all ordinary loads)
    the arithmetic is unchanged.

    A coil heat of exactly 0 (for example the outdoor coil at heating
    ``COP = 1``) balances at ``dV = 0`` with no fan power.  A NaN or infinite
    coil heat or air temperature change raises :class:`ValueError` (``-inf``
    passed the breakpoint test as ``-inf >= -inf`` and returned zero flow).
    """
    if not (math.isfinite(coil_heat_to_air) and math.isfinite(dT_air)):
        raise ValueError(f"{unit}: coil heat {coil_heat_to_air} W and air temperature change {dT_air} K must be finite")
    capacity = c_a * rho_a * dT_air
    sign = 1.0 if coil_heat_to_air > 0 else -1.0
    q_max = float(max(fan["flow rate"]))
    fan_model = Fan()

    def imbalance(dV):
        # Air heat carried by the flow minus the heat the coil and fan supply.
        # +inf when the carried heat overflows float64: only a bracket end, narrowed before Brent's method.
        return capacity * dV - sign * (coil_heat_to_air + fan_model.get_power(fan, dV))

    def tolerance(dV):
        power = fan_model.get_power(fan, dV)
        terms = abs(coil_heat_to_air) + power + capacity * dV
        if math.isfinite(terms):
            return _BALANCE_TOL_EPS * np.finfo(float).eps * terms
        # The terms add past 1.8e308 W: scale each before adding, so the bound is finite and not inf.
        return _TOL_SCALE * abs(coil_heat_to_air) + _TOL_SCALE * power + (_TOL_SCALE * capacity) * dV

    # imbalance' = capacity - sign * E_fan', monotone between these flows.
    points = fan_model.monotone_breakpoints(fan, sign * capacity)
    residuals = [imbalance(q) for q in points]
    first = next((i for i, (q, r) in enumerate(zip(points, residuals, strict=True)) if r >= -tolerance(q)), None)
    if first is None:
        raise ValueError(
            f"{unit}: coil heat {coil_heat_to_air:.6g} W with a {dT_air} K air temperature change "
            f"cannot be carried by any air flow in the fan catalog range [0, {q_max}] m3/s"
        )
    if first == 0 or residuals[first] < 0:
        # Balanced at the breakpoint itself, within rounding (dV = 0 only for zero coil heat).
        dV = points[first]
    else:
        lo, hi = points[first - 1], points[first]
        if not math.isfinite(residuals[first]):
            # +inf: the air carries more than the coil heat by more than float64 holds; Brent's method needs finite ends.
            lo, hi = _finite_bracket_end(imbalance, lo, hi, unit)
        dV = brentq(imbalance, lo, hi, xtol=_FLOW_XTOL, rtol=_FLOW_RTOL, maxiter=_FLOW_MAXITER)
        residual = imbalance(dV)
        if abs(residual) > tolerance(dV):
            # Brent's root is within the bracket tolerance; the residual bound is the contract, so bisect.
            lo, hi = (dV, hi) if residual < 0 else (lo, dV)
            polished = _polish_to_tolerance(imbalance, tolerance, lo, hi)
            if polished is None:
                raise ValueError(
                    f"{unit}: the air-flow balance has a residual of {abs(residual):.3g} W at {dV} m3/s, above "
                    f"its bound {tolerance(dV):.3g} W, and no flow in the bracket [{lo}, {hi}] m3/s meets it"
                )
            dV = polished
    E_fan = fan_model.get_power(fan, dV)
    return dV, E_fan


_OFF_ZERO = (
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
)

# Everything ``system_update`` derives or computes on an air-source heat pump: the derived temperatures and every
# Kelvin value, the state, the operating outputs and the exergy terms.  A run removes it all first, so a run that
# fails keeps only what it derived from the current inputs, never an ``X_eff``, a balance or a flow of an earlier run.
_ASHP_RUN_OUTPUTS = (
    "T_a_int_in",
    "T_a_ext_in",
    *_DERIVED_TEMPERATURES,
    "T0_K",
    "T_a_room_K",
    "T_a_int_in_K",
    "T_a_int_out_K",
    "T_r_int_K",
    "T_a_ext_in_K",
    "T_a_ext_out_K",
    "T_r_ext_K",
    "hp_is_on",
    *_OFF_ZERO,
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
)


def _start_update(hp):
    """Derive temperatures and handle the Off state; return True when the heat pump runs.

    A run first removes every result of an earlier run (``_ASHP_RUN_OUTPUTS``: the derived temperatures and
    their Kelvin values, ``hp_is_on``, the operating outputs, the exergy terms, ``X_eff`` and ``exergy_balance``),
    so a run that fails holds only what it derived from the current inputs.  A rerun that failed used to keep the
    ``X_eff`` and the air exergies of the earlier run beside its own ``COP`` (a cooling unit run once, then rerun
    with ``T0 = 1e20`` °C, ``COP_ref = 0.01`` and ``Q_r_int = 1e-18`` W, kept ``X_eff = 0.166`` and
    ``X_a_int_in = 143`` W next to ``COP = 6.05e-21``; that input now runs, its air exergy taken from the
    temperature ratio).

    Every scalar input is then replaced by the Python ``float`` of equal value
    (:func:`as_python_floats`; a non-real input raises :class:`TypeError`), so
    the result does not depend on the NumPy type the caller used.  Every scalar
    input except the reference ``COP_ref`` (the COP guard rejects that one when
    the unit runs; Off does not use it) must then be finite (:func:`require_finite`; NaN or infinity raises
    :class:`ValueError` naming it), before the Off branch: an infinite outdoor
    temperature used to return an Off row with NaN exergy, and an infinite
    load a Cooling row with infinite electricity and zero indoor flow.

    The rated capacity ``Q_r_max`` must be positive (:class:`ValueError`
    otherwise, also in Off).  The correlations divide the load by it and clamp
    the part-load ratio to [0.2, 1]; a negative capacity gave a negative ratio
    that was clamped to 0.2 without an error (cooling COP 2.69, heating COP
    3.77 at -20000 W), and zero divided by zero.  This check is separate from
    the clamp, which still applies to loads above the rated capacity.

    ``Q_r_int == 0`` is Off: the heat pump is not evaluated and every operating
    output (power, flow, ``COP``, ``COP_sys``, ``X_eff`` and every exergy term) is
    exactly 0 (never NaN), also at a large finite ``T0`` such as 1e20 °C: a
    stream with no flow carries no exergy (see :func:`_air_exergy`).  The inputs, ``COP_ref`` included (Off does not use
    it, so an assigned NaN stays NaN), and the derived temperatures keep their
    values.  A derived temperature that is not finite is rejected before the
    Off branch (:func:`_set_kelvin`).  A running load below the smallest normal
    float64 is rejected here, and the compressor power and outdoor coil heat
    once the COP is known (:func:`_require_normal_power`).
    """
    for name in _ASHP_RUN_OUTPUTS:
        hp.__dict__.pop(name, None)
    as_python_floats(hp, hp._SCALAR_INPUTS)
    # COP_ref is not a physical operating point and Off never evaluates the correlation: it is checked by the
    # COP guard, with its own message, only when the unit runs.
    require_finite(hp, tuple(name for name in hp._SCALAR_INPUTS if name != "COP_ref"))
    if not hp.Q_r_max > 0:
        raise ValueError(f"{type(hp).__name__}: Q_r_max={hp.Q_r_max} W must be a positive rated capacity")
    hp._derive_temperatures()
    if not hp.Q_r_int >= 0:
        raise ValueError(
            f"{type(hp).__name__}: Q_r_int={hp.Q_r_int} W must be a non-negative magnitude; "
            "the class sets the mode (cooling or heating)"
        )
    hp.hp_is_on = hp.Q_r_int > 0
    if not hp.hp_is_on:
        for name in _OFF_ZERO:
            setattr(hp, name, 0.0)
        # No air flows, so no change of either stream: the offsets are not used.
        _air_exergy_and_balance(hp, 0.0, 0.0, 0.0, 0.0)
    else:
        _require_normal_power(hp, "Q_r_int", hp.Q_r_int)
    return hp.hp_is_on


def _air_exergy(dV, T, T_K, difference, T0, T0_K, stream, hp):
    """Flow exergy rate [W] of an air stream at ``T`` [°C] relative to the dead state ``T0`` [°C].

    ``c_a*rho_a*dV*((T - T0) - T0_K*ln(T_K/T0_K))`` written with
    ``x = (T - T0)/T0_K`` as ``c_a*rho_a*dV*T0_K*(x - log1p(x))``.  The
    temperature difference ``difference = T - T0`` [K] and the kelvin value
    ``T_K`` are the caller's, formed from the inputs (:func:`_offset_from_dead_state`,
    :func:`_set_kelvin`; the stored Celsius outlet is rounded to its own spacing),
    and ``x - log1p(x)`` is about
    ``x**2/2``: the old form subtracted two numbers of size ``T - T0`` to get
    one of size ``(T - T0)**2/(2*T0_K)`` and lost the leading digits, so 0.05 K
    of exhaust air (T0 = 0 °C, 100 W) gave 0.00219235 W only to 3e-9 relative
    and, with NumPy float32 inputs, -0.00025 W.  ``x - log1p(x) >= 0``, so
    the destruction by mixing with the environment is never negative.  For
    ``-0.5 < x <= 0.5`` it is evaluated as ``(T - T0)**2/T0_K * S(x)`` with
    ``S(x) = (x - log1p(x))/x**2`` from its series (the one
    :func:`_air_exergy_change` uses) and the square formed by
    :func:`product_quotient`: ``x - log1p(x)`` still subtracts two numbers of
    size ``x``, keeps only the digits of ``x**2/2`` above the float64 spacing
    of ``x`` and none below ``|x|`` of about 2e-16 (an outlet 10 K below the
    dead state at ``T0 = 1e20`` °C had an exergy of 0).

    Each branch forms the exergy per unit ``c_a*rho_a*dV`` in kelvin and takes
    its product with ``c_a``, ``rho_a`` and ``dV`` as the exact value rounded
    once (:func:`product_quotient`; the series branch includes the square and
    the division by ``T0_K`` in that product): ``(T - T0) - T0_K*log1p(x)``
    for ``x > 0.5`` (within ``[0, T - T0]``), ``(T - T0)**2/T0_K*S(x)``, and
    ``(T - T0) - T0_K*ln(T_K/T0_K)`` for ``x <= -0.5``.  Multiplied out from
    the left, ``c_a*rho_a*dV*T0_K`` could be subnormal before the large factor
    ``x - log1p(x)`` scaled its error up: air at 1e281 °C leaving the outdoor
    coil against a dead state 5.7e-14 K above absolute zero had
    ``c_a*rho_a*dV*T0_K = 1.13e-319`` and an exergy of 3.97367e-25 W, 1.7e-5
    above 3.97360e-25 W.  The per-flow exergy of the ratio branch can pass
    1.8e308 K although the product does not; it is then formed scaled by
    2**-64 (:func:`_scaled_difference`), and the log of a ratio below the
    smallest normal float64 is the difference of the logs (:func:`_log_of_ratio`).

    A stream with no flow carries no exergy: ``dV == 0`` (Off) returns 0 before
    the logarithm (room air with ``T0 = 1e20`` °C raised "math domain error" in
    Off).  ``difference`` is finite (formed from finite inputs, with ``T0`` and
    every kelvin value above absolute zero), so ``x`` is finite or +inf.  Where
    ``x`` overflows, ``ln(1 + x)`` is ``ln(T_K) - ln(T0_K)``
    (:func:`_log_one_plus`): cooling 4e302 °C room air against a dead state
    5.7e-14 K above absolute zero has ``x = inf`` and finite flow exergies, and
    the run was rejected.

    For ``x <= -0.5`` (air at most half the dead-state temperature in kelvin) the
    logarithm is taken of the ratio itself, ``(T - T0) - T0_K*ln(T_K/T0_K)``: ``1 + x`` keeps
    only the digits of the ratio above the float64 spacing at 1, and at ``T0 =
    2e17`` °C cooling ``Q_r_int = 1e-13`` W returned ``X_eff = 1.794`` (0.8404
    with the ratio).  For ``x > 0.5`` ``log1p(x)`` is kept: ``x - log1p(x)`` is
    more than 0.189 of ``x`` there (``1 - 2*ln(1.5)`` at ``x = 0.5``).  ``T_K`` needs no check: the cold outlet air is no colder
    than the refrigerant, whose kelvin value :func:`_set_kelvin` requires positive.

    A finite exergy per unit flow can still give an exergy that is not finite: the product
    overflows (cooling at ``T_a_room = 1e306`` °C, ``dT_r_int = 1e306`` K and
    ``COP_ref = 2e304``: ``x = 3.277e303`` at the indoor inlet, and both
    indoor exergies were inf, ``X_eff`` NaN).  The evaluated exergy is checked
    before it is returned, and :class:`ValueError` names the stream, its flow,
    its temperatures and ``x``.
    """
    if dV == 0:
        return 0.0
    x = difference / T0_K
    if x > 0.5:
        # In [0, T - T0]: T0_K*ln(1 + x) is below T0_K*x.
        form = "(T - T0) - T0_K*log1p(x)" if x < math.inf else "(T - T0) - T0_K*(ln(T_K) - ln(T0_K))"
        exergy = product_quotient((c_a, rho_a, dV, difference - T0_K * _log_one_plus(x, T_K, T0_K)))
    elif x > -0.5:
        form = "(T - T0)**2/T0_K*(x - log1p(x))/x**2, the series"
        series = _log1p_remainder_over_r_squared(x)
        exergy = product_quotient((c_a, rho_a, dV, difference, difference, series), (T0_K,))
    else:
        # 1 + x keeps only the digits of T_K/T0_K above the float64 spacing at 1: take the log of the ratio.
        form = "(T - T0) - T0_K*ln(T_K/T0_K)"
        per_flow, scale = _scaled_difference(difference, T0_K, _log_of_ratio(T_K, T0_K))
        exergy = product_quotient((c_a, rho_a, dV, per_flow, scale))
    if not math.isfinite(exergy):
        raise ValueError(
            f"{type(hp).__name__}: the exergy of the {stream} air at T={T} °C relative to the dead state "
            f"T0={T0} °C (T0_K={T0_K} K), c_a*rho_a*dV*({form}) with x = (T - T0)/T0_K = {x!r}, "
            f"is {exergy!r}, not a finite float64 (flow {dV!r} m3/s, Q_r_int={hp.Q_r_int} W)"
        )
    return exergy


# 2**64: scales a per-flow difference whose terms pass the float64 range (see _scaled_difference).
_PER_FLOW_SCALE = 2.0**64


def _scaled_difference(a, b, c):
    """``(d, s)`` with ``d*s`` the value of ``a - b*c`` [K] and ``s`` 1 or 2**64 (an exact power of two).

    A per-flow exergy ``a - b*c`` (``b = T0_K`` times a logarithm) can pass 1.8e308 K although its product with
    ``c_a*rho_a*dV`` is an ordinary float64.  Then ``a`` and ``b`` are divided by 2**64 first, which is exact except for
    an ``a`` below 4e-289 K, negligible against ``b*c`` beyond 1.8e308 K, and ``s`` is passed to
    :func:`product_quotient` with the other factors.
    """
    value = a - b * c
    if math.isfinite(value):
        return value, 1.0
    return a / _PER_FLOW_SCALE - (b / _PER_FLOW_SCALE) * c, _PER_FLOW_SCALE


def _sum_of_products(first, second):
    """The sum of :func:`product_quotient` of the two ``(factors, divisors)`` pairs ``first`` and ``second``.

    Where a term overflows although the sum may not (two terms of opposite sign beyond 1.8e308 W gave ``inf - inf =
    nan``), both terms are taken with the extra factor 2**-64, added, and the sum scaled back by 2**64 (exact, or
    the infinity of the sum's sign where the sum itself overflows).  The second term of a coil change is at most
    ``c_a*rho_a*dV*T0_K`` times a logarithm of at most 1500, so its scaled value is finite.
    """
    a, b = (product_quotient(factors, divisors) for factors, divisors in (first, second))
    if math.isfinite(a) and math.isfinite(b):
        return a + b
    a, b = (product_quotient((*factors, 1.0 / _PER_FLOW_SCALE), divisors) for factors, divisors in (first, second))
    return (a + b) * _PER_FLOW_SCALE


def _log_of_ratio(a, b):
    """``ln(a/b)`` for positive ``a`` and ``b``: the log of the quotient, or ``ln(a) - ln(b)`` where the quotient is
    below the smallest normal float64 and has lost digits (a 5.7e-14 K inlet against ``T0_K = 1e308`` K has a ratio of
    5.7e-322 with two significant digits; the difference of the logs is then beyond 708 and keeps its precision)."""
    ratio = a / b
    if ratio >= sys.float_info.min:
        return math.log(ratio)
    return math.log(a) - math.log(b)


def _log_one_plus(q, a, b):
    """``ln(1 + q)`` for ``q = (a - b)/b > 0.5`` and the positive kelvin values ``a`` and ``b``: ``log1p(q)``, or
    ``ln(a) - ln(b)`` where the quotient ``q`` overflowed to inf although the log is finite (heating room air 5.7e-14
    K above absolute zero by 1e300 K has ``q = 1.76e313`` and a log of 721.27; ``log1p(inf)`` is inf).  ``a`` is the
    exactly rounded sum of the inputs, so the difference of the two logs (each below 750 in size) keeps its relative
    precision."""
    if q < math.inf:
        return math.log1p(q)
    return math.log(a) - math.log(b)


# 1/(k + 2), k = 0..59: r - log1p(r) = r*r*sum_k (-r)**k/(k + 2).  For |r| <= 0.5 the terms after the 60th add
# less than 1e-19 of the sum (0.5**60/62 against a sum of at least 0.378).
_LOG1P_REMAINDER_SERIES = tuple(1.0 / (k + 2) for k in range(60))


def _log1p_remainder_over_r_squared(r):
    """``(r - log1p(r))/r**2`` from its Taylor series (Horner), used for ``-0.5 < r <= 0.5``.

    ``r - log1p(r)`` subtracts two numbers that agree to about ``r/2`` of their size; the series has no such
    cancellation (its terms all have one sign for ``r < 0`` and decrease in size for ``r > 0``).
    """
    total = 0.0
    for coefficient in reversed(_LOG1P_REMAINDER_SERIES):
        total = total * -r + coefficient
    return total


def _air_exergy_change(dV, T_in, D, T_out_K, T0, T0_K, stream, hp):
    """Change [W] of the flow exergy of an air stream that a coil takes from ``T_in`` [°C] by the offset ``D`` [K].

    ``D`` is the signed temperature change of the air flow balance that set ``dV``: the input offset itself, negative
    when the coil cools the air (cooling indoor ``-dT_a_int``, heating outdoor ``-dT_a_ext``) and positive when it
    heats it.  The stored Celsius outlet is rounded to its float64 spacing, which can be larger than ``D``: at ``T0 =
    1e24`` °C cooling 20 °C room air by 1.8e-15 K stores an outlet 3.55e-15 K lower, and
    the change taken from it gave ``X_out = 66.79`` W, ``X_eff = 1.617`` and ``X_c = -25.49`` W instead of 33.84 W,
    0.819 and +7.46 W (cooling by 1e-15 K stores the inlet itself and gave 0 W instead of 32.68 W).

    With ``r = D/T_in_K`` the change is ``c_a*rho_a*dV*(D - T0_K*ln(1 + r))``, evaluated as

    - ``r > 0.5``: ``D - T0_K*log1p(r)``, with ``ln(T_out_K) - ln(T_in_K)`` for ``log1p(r)`` where ``r`` overflows
      (:func:`_log_one_plus`: heating room air 5.7e-14 K above absolute zero by 1e300 K has ``r = 1.76e313``, and
      ``log1p(inf)`` made the per-flow change ``-inf``, an argument :func:`product_quotient` cannot take);
    - ``r <= 0.5``: ``D*(T_in - T0)/T_in_K + T0_K*g(r)`` with ``g(r) = r - ln(1 + r) >= 0`` (the same value, as
      ``T_in_K - T0_K = T_in - T0``), ``g`` from its series for ``-0.5 < r <= 0.5`` and as ``r - ln(T_out_K/T_in_K)``
      for ``r <= -0.5``, where ``1 + r`` keeps only the digits of the ratio above the float64 spacing at 1 (the reason
      :func:`_air_exergy` has the same branch).  That branch takes the outlet's kelvin value ``T_out_K``, the exactly
      rounded sum of the inputs (:func:`_set_kelvin`), which is positive (it is no colder than the refrigerant, whose
      kelvin value is checked positive); ``T_in_K + D`` can round to 0 for an outlet the model accepts.

    The split keeps the part that ``D - T0_K*log1p(r)`` loses to cancellation when the inlet is near the dead state.
    The outdoor inlet is the dead state, so its first term is exactly 0 and the exhaust change ``T0_K*g(r)`` is never
    negative: the direct form gave -2.41e-41 W instead of +1.07e-43 W for 4.9e-16 K at ``T0 = 0`` °C.  For ``r > 0.5``
    both terms of the split grow like ``r*T0_K`` while the change grows like ``T0_K*ln(r)``, so the direct form is
    kept there.  Each term is taken with its factor ``c_a*rho_a*dV`` as the exact value rounded once
    (:func:`product_quotient`), the first ``c_a*rho_a*dV*D*(T_in - T0)/T_in_K`` and the series term
    ``c_a*rho_a*dV*T0_K*D**2/T_in_K**2*S(r)``, so a term underflows or overflows only with its value: a quotient or a
    ratio ``r`` formed first can overflow or round to a subnormal (the ratio -2.6e-324 of air cooled by 2.6e-18 K at an
    inlet 1e306 C below a 3e306 C dead state rounds to -4.94e-324, and ``r*(T_in - T0)`` came out 9.88e-18 K instead
    of 5.2e-18 K), and so can a per-flow term before its product with ``c_a*rho_a*dV``.  Where a term overflows
    although the change may not, the terms are added scaled (:func:`_sum_of_products`); the per-flow difference
    ``D - T0_K*log1p(r)`` is scaled where it passes 1.8e308 K (:func:`_scaled_difference`).  Against 100-digit values of ``(T_in, D, T0)``
    taken as exact, the largest error in units of ``eps*max(|T_in - T0|, |T_out - T0|, |D|)`` was 0.21, 0.43 and
    1.18 for ordinary inputs, inlets within 1 K of the dead state and changes across it (1.64, 1.71 and 2.01 for ``D -
    T0_K*log1p(r)``), similar far from the dead state (0.34 against 0.40) and the same near 0 K, where both take the
    ratio of the same outlet kelvin value.

    Each stream exergy can be far larger than the change, so the change is not their difference.  A stream with no
    flow carries no exergy: ``dV == 0`` (Off) returns 0 before the logarithm.  A change that is not finite (the
    product overflows) raises :class:`ValueError` naming the ``stream`` of ``hp``, the inlet, offset and outlet, the
    dead state, ``r``, the form and the flow.
    """
    if dV == 0:
        return 0.0
    T_in_K = cu.C2K(T_in)
    r = D / T_in_K
    if r > 0.5:
        form = "D - T0_K*log1p(r)" if r < math.inf else "D - T0_K*(ln(T_out_K) - ln(T_in_K))"
        per_flow, scale = _scaled_difference(D, T0_K, _log_one_plus(r, T_out_K, T_in_K))
        change = product_quotient((c_a, rho_a, dV, per_flow, scale))
    else:
        # Each term with the factor c_a*rho_a*dV, rounded once: a per-flow term formed first can be subnormal.
        first = ((c_a, rho_a, dV, D, T_in - T0), (T_in_K,))
        if r > -0.5:
            form = "D*(T_in - T0)/T_in_K + T0_K*(r - log1p(r))"
            remainder = ((c_a, rho_a, dV, T0_K, D, D, _log1p_remainder_over_r_squared(r)), (T_in_K, T_in_K))
        else:
            form = "D*(T_in - T0)/T_in_K + T0_K*(r - ln(T_out_K/T_in_K))"
            remainder = ((c_a, rho_a, dV, T0_K, r - _log_of_ratio(T_out_K, T_in_K)), ())
        change = _sum_of_products(first, remainder)
    if not math.isfinite(change):
        raise ValueError(
            f"{type(hp).__name__}: the exergy change of the {stream} air from T_in={T_in} °C by D={D!r} K "
            f"(T_out_K={T_out_K} K) against the dead state T0={T0} °C (T0_K={T0_K} K), c_a*rho_a*dV*({form}) with "
            f"r = D/T_in_K = {r!r}, is {change!r}, not a finite float64 (flow {dV!r} m3/s, Q_r_int={hp.Q_r_int} W)"
        )
    return change


# Every float result of a run, in the order it is computed, with its formula (for the message when one is not
# finite).  The derived temperatures are checked when they are derived (``_set_kelvin``).
_ASHP_RESULT_FORMULAS = {
    "COP": "the COP correlation",
    "E_cmp": "Q_r_int / COP",
    "Q_r_ext": "Q_r_int + E_cmp (cooling) or Q_r_int - E_cmp (heating)",
    "dV_int": "the indoor air flow",
    "E_fan_int": "the indoor fan power at dV_int",
    "dV_ext": "the outdoor air flow",
    "E_fan_ext": "the outdoor fan power at dV_ext",
    "Q_a_int": "Q_r_int - E_fan_int (cooling) or Q_r_int + E_fan_int (heating)",
    "Q_a_ext": "Q_r_ext + E_fan_ext (cooling) or Q_r_ext - E_fan_ext (heating)",
    "E_tot": "E_fan_int + E_cmp + E_fan_ext",
    "COP_sys": "Q_r_int / (E_fan_int + E_fan_ext + E_cmp)",
    "X_r_int": "-Q_r_int * (T_r_int - T0)/T_r_int_K (cooling) or Q_r_int * (T_r_int - T0)/T_r_int_K (heating)",
    "X_r_ext": "Q_r_ext * (T_r_ext - T0)/T_r_ext_K (cooling) or -Q_r_ext * (T_r_ext - T0)/T_r_ext_K (heating)",
    "X_a_int_in": "c_a*rho_a*dV_int*T0_K*(x - log1p(x)) at T_a_int_in",
    "X_a_int_out": "c_a*rho_a*dV_int*T0_K*(x - log1p(x)) at T_a_int_out",
    "X_a_ext_in": "c_a*rho_a*dV_ext*T0_K*(x - log1p(x)) at T_a_ext_in",
    "X_a_ext_out": "c_a*rho_a*dV_ext*T0_K*(x - log1p(x)) at T_a_ext_out",
    "X_in_int": "E_fan_int + X_r_int",
    "X_out_int": "c_a*rho_a*dV_int*(D - T0_K*ln(1 + D/T_a_int_in_K)), D = -dT_a_int (cooling) or dT_a_int (heating)",
    "X_c_int": "X_in_int - X_out_int",
    "X_in_r": "E_cmp",
    "X_out_r": "X_r_int + X_r_ext",
    "X_c_r": "X_in_r - X_out_r",
    "X_in_ext": "E_fan_ext + X_r_ext",
    "X_out_ext": "c_a*rho_a*dV_ext*(D - T0_K*ln(1 + D/T_a_ext_in_K)), D = dT_a_ext (cooling) or -dT_a_ext (heating)",
    "X_c_ext": "X_in_ext - X_out_ext",
    "X_c_exh": "X_out_ext (the outdoor inlet air is at the dead state)",
    "X_in": "E_fan_int + E_cmp + E_fan_ext",
    "X_out": "X_out_int",
    "X_c": "X_in - X_out",
    "X_eff": "X_out / X_in",
}


def _require_normal_power(hp, name, value, formula=None):
    """Reject a running unit's power ``name`` [W] whose magnitude is below the smallest normal float64.

    Below 2.2250738585072014e-308 a float64 keeps fewer significant digits the smaller it is, down to one at 5e-324,
    so the air-flow balance, which holds each flow to a relative bound, and the exergy terms formed from the powers
    lose the relative precision they have elsewhere: at 5e-324 W of cooling (``T0 = 1e24`` °C) the indoor air
    carried 1.477 times the load, both rounded to the same watts, and ``X_eff`` was 1.220; at 4.4e-323 W of heating
    it was 1.5.  Such powers are outside the range the model guarantees and raise :class:`ValueError` naming the
    power, its value and the inputs.  ``Q_r_int`` and ``E_cmp`` are checked, and ``Q_r_ext`` unless it is exactly 0
    (heating ``COP = 1``: the outdoor coil carries no heat).  ``formula`` is how the power was computed from
    ``Q_r_int`` and the COP; the load itself has none.
    """
    if abs(value) >= sys.float_info.min or (name == "Q_r_ext" and value == 0):
        return
    computed = "" if formula is None else f" = {formula}"
    inputs = f"T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, Q_r_int={hp.Q_r_int!r} W" + (
        "" if formula is None else f", COP={hp.COP!r}"
    )
    raise ValueError(
        f"{type(hp).__name__}: {name}{computed} = {value!r} W is below the smallest normal float64 "
        f"({sys.float_info.min!r} W), where float64 keeps less than its full relative precision; the flow and "
        f"exergy balances are not guaranteed there, so the run is rejected ({inputs})"
    )


def _require_normal_cycle_powers(hp):
    """:func:`_require_normal_power` for the compressor power and the outdoor coil heat of a running unit."""
    _require_normal_power(hp, "E_cmp", hp.E_cmp, "Q_r_int / COP")
    cooling = isinstance(hp, AirSourceHeatPump_cooling)
    _require_normal_power(hp, "Q_r_ext", hp.Q_r_ext, "Q_r_int + E_cmp" if cooling else "Q_r_int - E_cmp")


def _refrigerant_exergy(hp, heat, name):
    """``heat*(T_r - T0)/T_r_K`` [W] at the refrigerant temperature ``name`` (``"T_r_int"`` or ``"T_r_ext"``).

    The exergy of heat at ``T_r`` is ``heat*(1 - T0_K/T_r_K)``; written as ``heat*(T_r - T0)/T_r_K`` its offset from
    the dead state is formed from the inputs (:func:`_offset_from_dead_state`) and the product and quotient are
    rounded once from their exact value (:func:`product_quotient`).  From the stored kelvin temperatures the offset was
    lost where the refrigerant temperature rounds to the dead state: cooling at ``T0 = 1e40`` °C and ``Q_r_int =
    1e-16`` W with ``dT_r_ext = 2e20`` K stores ``T_r_ext_K = T0_K``, ``X_r_ext`` was 0 instead of 82.6 W and the
    outdoor destruction -20.62 W instead of +61.98 W.
    """
    return product_quotient((heat, _offset_from_dead_state(hp, name)), (getattr(hp, f"{name}_K"),))


def _require_finite_results(hp, results):
    """Raise :class:`ValueError` naming the first of ``results`` (name to value, in computing order) that is not finite.

    The first non-finite result is where float64 failed; every later one only inherits it.
    """
    for name, value in results.items():
        if not math.isfinite(value):
            raise ValueError(
                f"{type(hp).__name__}: {name} = {_ASHP_RESULT_FORMULAS[name]} = {value!r} is not a finite float64, "
                f"so the run is not returned as a success (T0={hp.T0} °C, T_a_room={hp.T_a_room} °C, "
                f"Q_r_int={hp.Q_r_int} W)"
            )


def _air_exergy_and_balance(hp, X_r_int, X_r_ext, D_int, D_ext):
    """Air exergies, component destructions and the exergy-balance dictionary.

    ``X_r_int`` and ``X_r_ext`` are the exergy carried by the refrigerant heat
    at the indoor and outdoor coils; all flows and powers must be set.
    ``D_int`` and ``D_ext`` [K] are the signed air temperature changes of the
    two flow balances (positive when the coil heats the air).
    Components: internal unit, refrigerant loop, external unit and the mixing
    of the outdoor exhaust air with the environment.  Their destructions add
    up to ``X_c = X_in - X_out``.  ``X_eff = X_out / X_in`` is the signed
    exergy change of the indoor air per electrical watt (the service-based
    definition of enex-analysis-engine#17): cooling air towards ``T0`` gives a
    negative value, which is kept; a unit that is off has ``X_eff = NaN``.

    The exergy an air stream gains in a coil (``X_out_int``, which is also
    ``X_out``, and ``X_out_ext``, which is also the exhaust destruction
    ``X_c_exh`` because the outdoor inlet air is at the dead state) is
    computed directly from the inlet temperature and the offset that set the
    air flow (:func:`_air_exergy_change`), not as the difference of the
    published outlet and inlet flow exergies, which can be far larger than the
    change.  The published flow exergies ``X_a_*`` are those of the stored
    temperatures.

    Before anything of the balance is published, every float result of the run
    (operating outputs, air exergies, component terms and ``X_eff``) must be
    finite (:func:`_require_finite_results`): finite terms can still add,
    subtract or divide past float64 (a 1e300 W change over the 3e-10 W input
    of a 1e-9 W load).  Otherwise
    :class:`ValueError` names the first that is not finite, and the run holds
    no exergy result: no refrigerant or air exergy, component term, ``X_eff``
    or balance.  Every one of them is computed into a local and published only
    after the check.
    """
    terms = {"X_r_int": X_r_int, "X_r_ext": X_r_ext}
    room = hp.T_a_room - hp.T0  # the indoor inlet's offset from the dead state; the outdoor inlet's is 0
    indoor_outlet = _offset_from_dead_state(hp, "T_a_int_out")
    outdoor_outlet = _offset_from_dead_state(hp, "T_a_ext_out")
    terms["X_a_int_in"] = _air_exergy(
        hp.dV_int, hp.T_a_int_in, hp.T_a_int_in_K, room, hp.T0, hp.T0_K, "indoor-unit inlet", hp
    )
    terms["X_a_int_out"] = _air_exergy(
        hp.dV_int, hp.T_a_int_out, hp.T_a_int_out_K, indoor_outlet, hp.T0, hp.T0_K, "indoor-unit outlet", hp
    )
    terms["X_a_ext_in"] = _air_exergy(
        hp.dV_ext, hp.T_a_ext_in, hp.T_a_ext_in_K, 0.0, hp.T0, hp.T0_K, "outdoor-unit inlet", hp
    )
    terms["X_a_ext_out"] = _air_exergy(
        hp.dV_ext, hp.T_a_ext_out, hp.T_a_ext_out_K, outdoor_outlet, hp.T0, hp.T0_K, "outdoor-unit outlet", hp
    )

    # Internal unit
    terms["X_in_int"] = X_in_int = hp.E_fan_int + X_r_int
    terms["X_out_int"] = X_out_int = _air_exergy_change(
        hp.dV_int, hp.T_a_int_in, D_int, hp.T_a_int_out_K, hp.T0, hp.T0_K, "indoor-unit", hp
    )
    terms["X_c_int"] = X_in_int - X_out_int

    # Closed refrigerant loop
    terms["X_in_r"] = X_in_r = hp.E_cmp
    terms["X_out_r"] = X_out_r = X_r_int + X_r_ext
    terms["X_c_r"] = X_in_r - X_out_r

    # External unit
    terms["X_in_ext"] = X_in_ext = hp.E_fan_ext + X_r_ext
    terms["X_out_ext"] = X_out_ext = _air_exergy_change(
        hp.dV_ext, hp.T_a_ext_in, D_ext, hp.T_a_ext_out_K, hp.T0, hp.T0_K, "outdoor-unit", hp
    )
    terms["X_c_ext"] = X_in_ext - X_out_ext

    # Exhaust air leaving the external unit relaxes to T0 in the environment; its inlet air is at T0, so the
    # destruction is the exergy the outdoor air gained.
    terms["X_c_exh"] = X_out_ext

    # Total exergy of ASHP
    terms["X_in"] = X_in = hp.E_fan_int + hp.E_cmp + hp.E_fan_ext
    terms["X_out"] = X_out = X_out_int
    terms["X_c"] = X_in - X_out
    # A unit that is off takes in no exergy, so its efficiency is undefined: NaN, not 0
    # (enex-analysis-engine#17).  A negative product (cooling air towards T0) is kept as it is.
    terms["X_eff"] = X_out / X_in if hp.hp_is_on else math.nan

    # Nothing of the balance is published unless every result of the run is finite.
    computed = [name for name in _ASHP_RESULT_FORMULAS if name not in terms]
    checked = {name: getattr(hp, name) for name in computed} | terms
    if not hp.hp_is_on:
        del checked["X_eff"]
    _require_finite_results(hp, checked)
    for name, value in terms.items():
        setattr(hp, name, value)

    ## Exergy Balance ========================================
    hp.exergy_balance = {
        "internal unit": {
            "in": {
                "$E_{f,int}$": hp.E_fan_int,
                "$X_{r,int}$": hp.X_r_int,
                "$X_{a,int,in}$": hp.X_a_int_in,
            },
            "con": {"$X_{c,int}$": hp.X_c_int},
            "out": {"$X_{a,int,out}$": hp.X_a_int_out},
        },
        "refrigerant loop": {
            "in": {"$E_{cmp}$": hp.E_cmp},
            "con": {"$X_{c,r}$": hp.X_c_r},
            "out": {"$X_{r,int}$": hp.X_r_int, "$X_{r,ext}$": hp.X_r_ext},
        },
        "external unit": {
            "in": {
                "$E_{f,ext}$": hp.E_fan_ext,
                "$X_{r,ext}$": hp.X_r_ext,
                "$X_{a,ext,in}$": hp.X_a_ext_in,
            },
            "con": {"$X_{c,ext}$": hp.X_c_ext},
            "out": {"$X_{a,ext,out}$": hp.X_a_ext_out},
        },
        "exhaust air mixing": {
            "in": {"$X_{a,ext,out}$": hp.X_a_ext_out},
            "con": {"$X_{c,exh}$": hp.X_c_exh},
            "out": {"$X_{a,ext,in}$": hp.X_a_ext_in},
        },
    }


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

    # Scalar inputs that ``system_update`` converts to Python ``float``.
    _SCALAR_INPUTS = ("Q_r_max", "T0", "T_a_room", "dT_a_int", "dT_r_int", "dT_a_ext", "dT_r_ext", "Q_r_int", "COP_ref")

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
        if not _start_update(self):
            return

        # others
        self.COP = _correlation_cop(self, "cooling")  # COP [-]
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int + self.E_cmp  # heat transfer from external unit to refrigerant [W]
        _require_normal_cycle_powers(self)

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
        X_r_int = -_refrigerant_exergy(self, self.Q_r_int, "T_r_int")
        X_r_ext = _refrigerant_exergy(self, self.Q_r_ext, "T_r_ext")
        # The coil cools the room air by dT_a_int and warms the outdoor air by dT_a_ext, the offsets of the flows.
        _air_exergy_and_balance(self, X_r_int, X_r_ext, -self.dT_a_int, self.dT_a_ext)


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

    # Scalar inputs that ``system_update`` converts to Python ``float``.
    _SCALAR_INPUTS = ("Q_r_max", "T0", "T_a_room", "dT_a_int", "dT_r_int", "dT_a_ext", "dT_r_ext", "Q_r_int")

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
        if not _start_update(self):
            return

        # others
        self.COP = _correlation_cop(self, "heating")  # COP [-]
        self.E_cmp = self.Q_r_int / self.COP  # compressor power input [W]
        self.Q_r_ext = self.Q_r_int - self.E_cmp  # heat transfer from external unit to refrigerant [W]
        _require_normal_cycle_powers(self)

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
        X_r_int = _refrigerant_exergy(self, self.Q_r_int, "T_r_int")
        X_r_ext = -_refrigerant_exergy(self, self.Q_r_ext, "T_r_ext")
        # The coil warms the room air by dT_a_int and cools the outdoor air by dT_a_ext, the offsets of the flows.
        _air_exergy_and_balance(self, X_r_int, X_r_ext, self.dT_a_int, -self.dT_a_ext)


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
