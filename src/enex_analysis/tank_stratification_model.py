"""
Stratified tank model using TDMA (Tri-Diagonal Matrix Algorithm).

This module provides a 1D stratified hot-water tank model with vertical discretization.
The model uses effective thermal conductivity to account for both molecular conduction
and natural convection driven by buoyancy forces.
"""

import math
import numbers
import sys
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

import numpy as np

from .tdma import _add_loop_advection_terms, _integer_value, _real_array, _shown, solve_tridiagonal_with_entry
from .tmhp.constants import beta, c_w, g, k_w, mu_w, rho_w

_TINY = sys.float_info.min  # 2⁻¹⁰²², the smallest normal float
_HUGE = sys.float_info.max

# Regime cutoffs of the unstable correlation and the band around each in which the
# floating Ra cannot decide the regime (see ``_effective_conductivity``): the band,
# 2⁻⁴⁶ relative, exceeds the error bound of the floating evaluation, below 2⁻⁴⁹, by
# a factor above 8, which also covers the rounding of the band limits themselves.
_RA_BAND = 2.0**-46
_RA_LAMINAR_LO, _RA_LAMINAR_HI = 1e3 * (1.0 - _RA_BAND), 1e3 * (1.0 + _RA_BAND)
_RA_TURBULENT_LO, _RA_TURBULENT_HI = 1e7 * (1.0 - _RA_BAND), 1e7 * (1.0 + _RA_BAND)
# Below this the exact Ra rounds to a finite float; above it the floating Ra may be
# finite while the exact value rounds to infinity, so the exact path decides.
_RA_FINITE_HI = _HUGE * (1.0 - _RA_BAND)

# Diagnostics format exact values in this context, never in the caller's: six significant
# digits, the default exponent limits and rounding, and no traps, so a caller who traps
# Inexact or Rounded, or narrows the precision or exponent range, gets the same message.
_DIAGNOSTIC_CONTEXT = Context(prec=6, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999, traps=[], flags=[])


def calc_node_UA_arr(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """Node-to-ambient conductance of a vertically layered cylindrical tank.

    Every node receives the radial conductance of its own side-wall segment of
    height ``H / N``: inner film, steel shell, insulation and outer film in
    series, the formula of ``tmhp.heat_transfer.calc_UA_tank_arr``. The top
    node (index 0) and the bottom node (index N-1) each add one flat end disc
    in parallel; with ``N == 1`` the single node receives both discs.

    An end disc is a plane wall in series: inner film and shell over the inner
    disc area ``π r0²``; insulation and outer film over the outer disc area
    ``π (r0 + x_shell + x_ins)²``.

    Every input is converted to a Python float first (exactly; ``bool``,
    complex, non-finite and non-representable values are refused), so the
    arithmetic does not depend on the input type. The side and end
    conductances are then each evaluated in exact rational arithmetic and
    rounded once (π is ``math.pi``; a logarithm ``ln(1 + x/r)`` is accurate to a
    few ulps, also when ``x`` is far below ``r``). No resistance can vanish
    because a product overflows or a radius ``r + x`` rounds back to ``r``.
    The earlier model allowed both: it formed the radii ``r0 + x_shell`` and
    ``r0 + x_shell + x_ins`` in floats and passed their diameters to the
    pinned TMHP helper, which takes the logarithm of the supplied diameter
    ratio, and it divided the end-disc resistances by products such as
    ``k_shell · π r0²``.

    Parameters
    ----------
    H : float
        Tank inner height [m], > 0.
    N : int
        Number of layers, ≥ 1.
    r0 : float
        Inner radius [m], > 0.
    x_shell, x_ins : float
        Shell and insulation thickness [m], ≥ 0.
    k_shell, k_ins : float
        Shell and insulation conductivity [W/(m·K)], > 0.
    h_w, h_o : float
        Water-side and ambient-side film coefficients [W/(m²·K)], > 0.

    Returns
    -------
    np.ndarray
        Per-node UA [W/K], shape (N,). Its sum is the whole-tank UA (side over
        the full height plus both end discs).

    No rounded area, radius or layer height enters the result, so none is
    checked here: a radius whose ``π r0²`` is subnormal (``r0 = 1.5e-162``)
    still has an exactly evaluated, positive wall conductance.
    ``StratifiedTankTDMA`` adds its own domain checks on the rounded
    cross-section, layer height, volume and heat capacity.

    Raises
    ------
    ValueError
        If ``N`` is not a positive integer (``bool``, NumPy booleans, durations
        and dates are not integers here), an input is not a real number
        exactly representable in float64 or out of range, or the side or
        end-disc conductance, or the conductance of an end node, rounds to
        zero or exceeds the largest float (e.g. ``r0 = 1e-200`` with ordinary
        films gives an end-disc conductance of about 1e-397 W/K, which rounds
        to 0; ``r0 = 1e200`` one beyond the largest float).
    """
    N, H, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = _tank_inputs(
        H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o
    )
    try:
        ua_side, ua_cap = _wall_conductances(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o)
    except OverflowError:  # rounding an exact conductance beyond the largest float
        raise ValueError("the tank dimensions give no finite wall conductance (OverflowError)") from None
    _require_positive(ua_side=ua_side, ua_cap=ua_cap)
    _require_positive(UA=ua_side + ua_cap + (ua_cap if N == 1 else 0.0))  # the largest node, in Python floats

    ua = np.full(N, ua_side)
    ua[0] += ua_cap
    ua[-1] += ua_cap
    return ua


def _wall_conductances(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """Return the per-node side and the end-disc conductance [W/K], each rounded once.

    With ``r1 = r0 + x_shell``, ``r2 = r1 + x_ins`` and ``dz = H / N`` exact::

        side = 2π dz / (1/(h_w r0) + ln(r1/r0)/k_shell + ln(r2/r1)/k_ins + 1/(h_o r2))
        cap  = π / ((1/h_w + x_shell/k_shell)/r0² + (x_ins/k_ins + 1/h_o)/r2²)

    are the series resistances of ``calc_node_UA_arr`` with the common factors
    taken out. Everything but π and the logarithms is exact; ``float`` rounds
    the result once and raises ``OverflowError`` beyond the largest float.
    """
    pi = Fraction(math.pi)
    r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = map(Fraction, (r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o))
    r1 = r0 + x_shell
    r2 = r1 + x_ins
    dz = Fraction(H) / N
    side = (
        2
        * pi
        * dz
        / (1 / (h_w * r0) + _log1p_ratio(x_shell, r0) / k_shell + _log1p_ratio(x_ins, r1) / k_ins + 1 / (h_o * r2))
    )
    cap = pi / ((1 / h_w + x_shell / k_shell) / r0**2 + (x_ins / k_ins + 1 / h_o) / r2**2)
    return float(side), float(cap)


def _log1p_ratio(x, r):
    """Return ``ln(1 + x/r)`` for exact ``x ≥ 0`` and ``r > 0`` as a Fraction, within a few ulps.

    Below 2⁻⁶⁰ the ratio itself is returned (``ln(1 + q) = q(1 - q/2 + …)``);
    above 2¹⁰⁰⁰, ``ln q`` from the integer numerator and denominator
    (``ln(1 + q) - ln q < 1/q``); in between ``math.log1p`` of the correctly
    rounded ratio, whose condition number is at most 1.
    """
    q = x / r
    if q < Fraction(1, 2**60):
        return q
    if q > 2**1000:
        return Fraction(math.log(q.numerator) - math.log(q.denominator))
    return Fraction(math.log1p(float(q)))


def _finite_real(name, value):
    """Return ``value`` as a float, or raise ValueError unless it is a finite real number.

    Uses the same validator as the array inputs (``tdma._real_array``), so
    complex and boolean values are refused in every form, including NumPy
    scalars and (object) arrays such as ``np.array(True, dtype=object)``.
    """
    try:
        arr = _real_array(name, value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite real number, got {_shown(value)} ({exc})") from None
    if arr.ndim != 0 or not math.isfinite(float(arr)):
        raise ValueError(f"{name} must be a finite real number, got {_shown(value)}")
    return float(arr)


def _finite_real_profile(name, value, n, *, non_negative=False):
    """Return ``value`` as a float array of shape (n,), or raise ValueError.

    Complex or non-numeric entries, a wrong shape and non-finite entries are
    refused; with ``non_negative`` negative entries are refused as well.
    """
    arr = _real_array(name, value)
    if arr.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    if non_negative and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return arr


def _node_index(value, name, N):
    """Convert a 1-based node number to a 0-based index in ``range(N)``.

    Integers and integer-valued floats are accepted; fractional values
    (which ``int()`` would truncate), ``bool`` and non-numeric values raise.
    """
    try:
        number = _integer_value(value, name)
    except ValueError:
        raise ValueError(f"{name} must be an integer node number in 1..{N}, got {_shown(value)}") from None
    if not 1 <= number <= N:
        raise ValueError(f"{name} must be in 1..{N}, got {_shown(value)}")
    return number - 1


def _validate_layer_count(N):
    """Return ``N`` as an int, or raise ValueError unless it is an integer ≥ 1.

    Only Python and NumPy integers count. ``bool`` and ``np.bool_``, and NumPy
    durations and dates (``timedelta64`` is a NumPy integer: ``np.timedelta64(3,
    'ns')`` would build three layers) are refused before any comparison or
    ``int()``; so are integer-valued floats.
    """
    if isinstance(N, bool | np.bool_ | np.timedelta64 | np.datetime64) or not isinstance(N, numbers.Integral):
        raise ValueError(f"N must be an integer number of layers >= 1, got {_shown(N)}")
    N = int(N)
    if N < 1:
        raise ValueError(f"N must be an integer number of layers >= 1, got {_shown(N)}")
    return N


def _tank_inputs(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o):
    """Return ``N`` as an int and the other tank inputs as Python floats, or raise ValueError.

    Each must be a real number that float64 represents exactly (``_finite_real``),
    not a ``bool``: ``H``, ``r0``, ``k_shell``, ``k_ins``, ``h_w`` and ``h_o``
    positive, ``x_shell`` and ``x_ins`` non-negative. Arithmetic then runs in
    Python floats or exact rationals, whatever the input type (a float16
    dimension no longer overflows).
    """
    values = [_validate_layer_count(N)]
    for name, value, positive in (
        ("H", H, True),
        ("r0", r0, True),
        ("x_shell", x_shell, False),
        ("x_ins", x_ins, False),
        ("k_shell", k_shell, True),
        ("k_ins", k_ins, True),
        ("h_w", h_w, True),
        ("h_o", h_o, True),
    ):
        x = _finite_real(name, value)
        if not positive and not x >= 0.0:
            raise ValueError(f"{name} must be a non-negative finite number, got {_shown(value)}")
        if positive and not x > 0.0:
            raise ValueError(f"{name} must be a positive finite number, got {_shown(value)}")
        values.append(x)
    return values


def _require_positive(**quantities):
    """Raise ValueError unless every derived quantity is a finite positive number."""
    for name, value in quantities.items():
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f"the tank dimensions give {name} = {value!r}; it must be finite and positive")


def _approximately(q):
    """Format the non-negative Fraction ``q`` to six digits, also beyond the float range.

    Runs in ``_DIAGNOSTIC_CONTEXT`` whatever the caller's Decimal context, so
    formatting a diagnostic cannot itself raise a Decimal signal.
    """
    if q == 0:
        return "0"
    with localcontext(_DIAGNOSTIC_CONTEXT):
        return f"{Decimal(q.numerator) / Decimal(q.denominator):.5e}"


def _require_tank_quantity(name, unit, value, exact, *, normal=True):
    """Raise ValueError unless ``value`` is a positive normal float (with ``normal``) or finite and positive.

    ``exact`` is called only on failure; its Fraction is the unrounded quantity
    the message reports, so a value that rounds to 0 or overflows is not
    reported as 0.0 or inf alone.
    """
    ok = (_TINY <= value <= _HUGE) if normal else (0.0 < value <= _HUGE)
    if ok:
        return
    rule = (
        f"the model needs a positive normal float, between {_TINY!r} and {_HUGE!r}"
        if normal
        else "it must be finite and positive"
    )
    raise ValueError(
        f"the tank dimensions give {name} = {value!r} {unit} (exact value about {_approximately(exact())} {unit}); "
        + rule
    )


class StratifiedTankTDMA:
    """
    TDMA-based 1D stratified hot-water tank model (vertical discretization).

    This class models a cylindrical storage tank split into N vertical layers (nodes).
    Each node enforces an energy balance that includes:

    - Storage term ``C·V·dT/dt`` with volumetric heat capacity C = ρ c
      [J/(m³·K)] and node volume V; ``C·V`` is the node heat capacity [J/K].
    - Effective thermal conduction between adjacent nodes using effective
      conductivity (k_eff) that accounts for both molecular conduction and
      natural convection driven by buoyancy forces.
    - Advection due to draw/inlet flow (G = rho_w * c_w * dV).
    - Heat loss to ambient through a per-node UA array (side wall segment for
      every node; one top and one bottom disc added once to the end nodes,
      see ``calc_node_UA_arr``).
    - Optional point heater applied at a single node.
    - Optional external loop advection across a node range in either direction,
      with loop heat input Q_loop.

    Effective Thermal Conductivity Approach:
    ----------------------------------------
    The model uses an effective thermal conductivity (k_eff) approach to
    integrate molecular conduction and natural convection effects. For each
    node pair (i, i+1), the effective conductivity is calculated based on:

    - Temperature difference (dT = T[i+1] - T[i])
    - Rayleigh number (Ra), which characterizes the buoyancy-driven flow
    - Nusselt number (Nu), which relates effective to molecular conductivity

    Stable stratification (dT < 0, upper warmer than lower):

    - Convection is suppressed, primarily molecular conduction
    - Nu = 1 + 0.1 · (Ra / 1708)^0.25

    Unstable stratification (dT > 0, lower warmer than upper) and dT = 0:

    - Conduction (Ra < 1e3): Nu = 1
    - Laminar convection (1e3 ≤ Ra < 1e7): Nu = 0.2 · Ra^0.25
    - Turbulent convection (Ra ≥ 1e7): Nu = 0.1 · Ra^0.33

    The method ``effective_conductivity`` states which value of ``Ra`` decides
    the branch and which one the correlation is evaluated at.

    The effective conduction coefficient between nodes is:
    K_eff = k_eff * A / dh, where k_eff = k_molecular * Nu

    Each step is backward Euler: storage, conduction, wall loss, draw and
    loop advection all use the new temperatures, while k_eff is evaluated
    from the old profile. The tri-diagonal system (plus one off-band entry
    when a closed loop connects non-adjacent nodes) is solved directly, so
    the discrete whole-tank energy balance closes to rounding error.

    Units

    - Temperatures: K
    - Geometry: m
    - Volumetric flow: m³/s
    - UA, K: W/K
    - Heater power, heat flows: W

    Parameters
    ----------
    H : float
        Tank height [m].
    N : int
        Number of vertical layers (nodes), ≥ 1. Node 1 (index 0) is the top.
    r0 : float
        Inner radius of tank [m] (D = 2*r0).
    x_shell : float
        Shell thickness [m].
    x_ins : float
        Insulation thickness [m].
    k_shell : float
        Shell thermal conductivity [W/mK].
    k_ins : float
        Insulation thermal conductivity [W/mK].
    h_w : float
        Internal convective heat transfer coefficient (water side) [W/m²K].
    h_o : float
        External convective heat transfer coefficient (ambient side) [W/m²K].
    C_d_mix : float
        Empirical discharge coefficient for buoyancy-driven mixing [-].
        (Note: This parameter is retained for compatibility but is not used
        in the effective conductivity approach.)

    Attributes
    ----------
    H, D, N : float, float, int
        Geometry and discretization (D = 2*r0).
    A : float
        Cross-sectional area [m²].
    dh : float
        Layer height [m].
    V : float
        Per-node volume [m³].
    UA : np.ndarray
        Node-to-ambient UA per node [W/K], shape (N,).
    K : float
        Reference axial conduction equivalent between nodes [W/K]
        (based on molecular conductivity only, for reference).
    C : float
        Volumetric heat capacity of water ρ c [J/(m³·K)] (not a node
        capacitance; the node heat capacity is ``C * V`` [J/K]).
    C_d_mix : float
        Mixing discharge coefficient [-] (retained for compatibility).
    g : float
        Gravitational acceleration [m/s²].
    beta : float
        Volumetric expansion coefficient of water [1/K].
    nu : float
        Kinematic viscosity of water [m²/s].
    alpha : float
        Thermal diffusivity of water [m²/s].
    Pr : float
        Prandtl number [-].
    k_molecular : float
        Molecular thermal conductivity of water [W/m·K].
    Ra_critical : float
        Critical Rayleigh number for stable stratification (≈1708).
    k_eff : np.ndarray
        Effective thermal conductivity between node pairs [W/m·K],
        shape (N-1,), updated during each time step.
    K_eff : np.ndarray
        Effective conduction coefficient between node pairs [W/K],
        shape (N-1,), updated during each time step.
    G_use, G_loop : float
        Flow-related terms cached from the last update step.

    Methods
    -------
    effective_conductivity(T_upper, T_lower)
        Calculate effective thermal conductivity between two nodes based on
        temperature difference and Rayleigh number.
    update_tank_temp(...)
        Advance temperatures by one time step using the TDMA scheme.
        Heater and optional external loop can be applied. Heater and loop
        node indices are 1-based in the public API.
    info(as_dict=False, precision=3)
        Print or return a concise summary of model geometry and thermal properties.

    Notes
    -----
    - Heater/loop node indices are 1-based (converted to 0-based internally).
    - External loop terms represent directed advection across a node range;
      the loop return temperature is ``T_out + Q_loop / G_loop`` with
      ``T_out`` at the new time level, so the loop delivers exactly Q_loop.
      The loop carries no water inventory (no transport delay).
    - The effective conductivity approach replaces the previous Boussinesq
      mixing flow model, providing a more physically consistent representation
      of heat transfer in stratified tanks.
    """

    def __init__(self, H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o, C_d_mix):
        """Build the tank geometry and per-node wall conductance.

        Parameters are described in the class docstring. ``self.UA`` comes
        from ``calc_node_UA_arr``; it may be replaced afterwards by any
        non-negative array of shape (N,) (e.g. zeros for an adiabatic tank).

        Supported domain: the rounded cross-section ``A``, layer height
        ``dh``, layer volume ``V`` and node heat capacity ``C·V``, which the
        energy balance uses, must each be a positive *normal* float (at least
        2⁻¹⁰²² ≈ 2.2e-308 and finite). A subnormal one carries too few
        significant bits: with ``H = r0 = 1e-108`` and ``N = 1`` the volume
        ``π r0² H ≈ 3.1e-324`` m³ rounds to 5e-324, and a heater step would store
        only 64 % of its power. ``A`` is ``π D²/4`` in floats, or the exact
        ``π r0²`` rounded once where that is not a normal float (``D²``
        overflows for ``r0 = 7e153`` although ``π r0² ≈ 1.54e308`` does not);
        ``dh``, ``V = A·dh`` and ``C·V`` are single roundings of normal
        operands, so none of the four underflows or overflows unless its
        complete value does. The message reports the exact value as well as
        its float. The reference conductance ``K`` is not used by the balance
        and must only be finite and positive. ``update_tank_temp`` applies the
        same rule to the storage coefficient ``C·V/dt`` of each step.

        Raises
        ------
        ValueError
            As ``calc_node_UA_arr``, or if ``A``, ``dh``, ``V`` or ``C·V`` is
            not a positive normal float, or ``K`` is not finite and positive.
        """
        N, H, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o = _tank_inputs(
            H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o
        )
        self.UA = calc_node_UA_arr(H, N, r0, x_shell, x_ins, k_shell, k_ins, h_w, h_o)
        self.H = H
        self.D = 2 * r0
        self.N = N
        area = Fraction(math.pi) * Fraction(r0) ** 2  # exact π r0², π = math.pi
        try:
            self.A = np.pi * (self.D**2) / 4.0
        except OverflowError:
            self.A = math.inf
        if not _TINY <= self.A <= _HUGE:  # D² overflowed or A is not normal: round the exact π r0² once
            try:
                self.A = float(area)
            except OverflowError:
                self.A = math.inf
        self.dh = H / N
        self.V = self.A * self.dh
        self.K = k_w * self.A / self.dh
        self.C = c_w * rho_w
        _require_tank_quantity("A", "m^2", self.A, lambda: area)
        _require_tank_quantity("dh", "m", self.dh, lambda: Fraction(H) / N)
        _require_tank_quantity("V", "m^3", self.V, lambda: area * Fraction(H) / N)
        _require_tank_quantity("capacity", "J/K", self.C * self.V, lambda: Fraction(self.C) * area * Fraction(H) / N)
        _require_tank_quantity("K", "W/K", self.K, lambda: Fraction(k_w) * area * N / Fraction(H), normal=False)
        self.C_d_mix = C_d_mix

        # Water transport properties (for effective conductivity calculation)
        self.g = g  # Gravitational acceleration [m/s²]
        self.beta = beta  # Volumetric expansion coefficient [1/K]
        self.nu = mu_w / rho_w  # Kinematic viscosity [m²/s]
        self.alpha = k_w / (rho_w * c_w)  # Thermal diffusivity [m²/s]
        self.Pr = (mu_w / rho_w) / (k_w / (rho_w * c_w))  # Prandtl number [-]
        self.k_molecular = k_w  # Molecular thermal conductivity [W/m·K]
        self.Ra_critical = 1708  # Critical Rayleigh number (horizontal layer)

    def effective_conductivity(self, T_upper, T_lower):
        """Calculate effective thermal conductivity between two adjacent nodes.

        Integrates molecular conduction and buoyancy-driven natural convection
        into a single effective conductivity using the Rayleigh–Nusselt approach.

        With ``dT = T_lower - T_upper`` and the node height ``dh`` as length
        scale, ``Ra = g β |dT| dh³ / (ν α)`` where ``ν = μ_w / ρ_w`` and
        ``α = k_w / (ρ_w c_w)``; ``k_eff = k_w · Nu``.

        Stable stratification (dT < 0, upper warmer):
            Convection is suppressed; heat transfer is primarily by conduction.
            Nu = 1 + 0.1 · (Ra / Ra_c)^0.25 with Ra_c = 1708.

        Unstable stratification (dT > 0, lower warmer) and dT = 0:
            Buoyancy drives natural convection, enhancing heat transfer.
            - Ra < 1e3:  Nu = 1.0 (conduction-dominated)
            - Ra < 1e7:  Nu = 0.2 · Ra^0.25 (laminar convection)
            - Ra ≥ 1e7:  Nu = 0.1 · Ra^0.33 (turbulent convection)

        The coefficients above are this model's; the references below are
        background for the Rayleigh–Nusselt approach, not the source of a
        specific equation. ``tests/test_stratified_tank.py`` pins hand-computed
        values of every branch.

        ``Ra`` is the exact value of the formula for the stored doubles
        ``g``, ``beta``, ``nu``, ``alpha``, ``dh`` and the two temperatures.
        What is guaranteed is the regime: the branch of the correlation (for
        an unstable pair ``Ra < 1e3``, ``Ra < 1e7`` or above) and whether
        the exact ``Ra`` rounds to a finite float are always those of this exact value. The value
        of ``k_eff`` then comes from one of two paths (details in
        ``_effective_conductivity``):

        - Fast path, wherever a floating evaluation of ``Ra`` provably selects
          the same regime: the correlation is evaluated at that floating
          ``Ra``, which is within a relative 2⁻⁴⁹ of the exact one. ``k_eff``
          can therefore differ by a few ulps from the correlation at the exact
          ``Ra`` rounded once (at ``H = 1``, ``N = 2``, ``[300, 318]`` K:
          176.68172042838597 against 176.68172042838603).
        - Exact path: for an unstable pair whose floating ``Ra`` lies within a
          relative 2⁻⁴⁶ of 1e3 or 1e7, a floating ``Ra`` that is not a normal
          float or lies above ``maxfloat (1 - 2⁻⁴⁶)``, and any zero, subnormal
          or non-finite intermediate. The correlation is evaluated at the
          exact ``Ra`` rounded once.

        A stable pair has a single correlation, so the bands around 1e3 and
        1e7 do not apply to it: there it stays on the fast path.

        Parameters
        ----------
        T_upper : float
            Temperature of the upper node [K].
        T_lower : float
            Temperature of the lower node [K].

        Returns
        -------
        k_eff : float
            Effective thermal conductivity [W/m·K].

        Raises
        ------
        ValueError
            If ``T_upper`` or ``T_lower`` is not a finite real number exactly
            representable in float64 (``bool`` and NumPy booleans, complex
            values, durations, dates, strings, masked values, NaN and
            infinities are refused, naming the argument), or if rounding the
            exact ``Ra`` to float64 overflows (the message names both
            temperatures and ``dh``). An exact ``Ra`` less than half an ulp
            above the largest float rounds to it and is accepted.

        References
        ----------
        Incropera & DeWitt, *Fundamentals of Heat and Mass Transfer*, 7th ed.
        Bejan, *Convection Heat Transfer*, 4th ed.
        """
        return self._effective_conductivity(_finite_real("T_upper", T_upper), _finite_real("T_lower", T_lower))

    def _effective_conductivity(self, T_upper, T_lower):
        """``effective_conductivity`` for two finite Python floats, already validated by the caller.

        Fast path. ``dT = fl(T_lower - T_upper)``, ``gb = fl(g β)``,
        ``p = fl(gb dT)``, ``L3 = fl(fl(dh dh) dh)``, ``num = fl(|p| L3)``,
        ``den = fl(ν α)``, ``Ra = fl(num / den)``. Let ``Ra*`` be the exact
        value, ``u = 2⁻⁵³`` and ``v = u / (1 - u)``. If ``gb``, ``p``, ``L3``,
        ``num``, ``den`` and ``Ra`` are all normal and finite (then so is
        ``fl(dh dh)``), each of the eight operations returns its exact result
        times ``(1 + δ)`` with ``|δ| ≤ v``. Where the exact result is normal,
        ``|δ| ≤ u``; an exact result just below 2⁻¹⁰²² can still round up to
        2⁻¹⁰²², and then ``|δ|`` reaches ``v``: at ``dh = 0.5`` and ``dT =
        8.765870805230593e-305`` K, ``p = 1.780059086805761e-307`` and the exact
        ``|p| dh³`` lies halfway between the largest subnormal and 2⁻¹⁰²²,
        which it rounds to with relative error exactly
        ``v = 1/9007199254740991``. The subtraction is exact if its result is
        subnormal. Seven factors multiply ``Ra`` and one (``den``) divides it,
        so ``(1-v)⁷/(1+v) ≤ Ra / Ra* ≤ (1+v)⁷/(1-v)``, and both
        ``1 - (1-v)⁷/(1+v)`` and ``(1+v)⁷/(1-v) - 1`` are below 2⁻⁴⁹ (the
        tests compare them in exact rationals). Outside the ``_RA_BAND``
        (2⁻⁴⁶) bands around 1e3 and 1e7 the floating ``Ra`` is therefore on
        the same side of every cutoff as ``Ra*``, and up to
        ``maxfloat (1 - 2⁻⁴⁶)`` inclusive the rounded ``Ra*`` is finite too.
        (At the bottom no band is needed: for ``Ra*`` near ``2⁻¹⁰²²`` both
        branches give ``k_molecular``.) This path guarantees the regime only:
        the correlation is evaluated at the floating ``Ra``, so ``k_eff`` may
        differ by a few ulps from its value at ``float(Ra*)``. Stable pairs
        stay on this path inside the bands around 1e3 and 1e7, which concern
        only the unstable branches.

        Exact path: when an intermediate is zero, subnormal or non-finite
        (``dh³`` overflowing for ``dh = 1e103``; vanishing for ``dh = 1e-108``;
        ``g β dT`` underflowing for ``dT = 5e-324``), when the floating ``Ra``
        is not normal or lies above ``maxfloat (1 - 2⁻⁴⁶)``, or an unstable
        pair falls in a band, ``Ra*`` is computed in rationals. The regime is
        decided on ``Ra*`` and the correlation uses ``float(Ra*)``, the exact
        ``Ra`` rounded once; if that overflows, the ValueError of
        ``effective_conductivity`` is raised.
        """
        k_molecular = self.k_molecular  # Molecular conductivity [W/m·K]
        dT = T_lower - T_upper  # Temperature difference [K]; zero exactly when the temperatures are equal
        if dT == 0:
            return k_molecular  # Ra = 0: conduction only, whatever the node height
        L_char = self.dh  # Characteristic length = node height [m]

        # Rayleigh number: ratio of buoyancy to viscous forces
        gb = self.g * self.beta
        p = gb * dT
        L3 = L_char * L_char * L_char
        num = abs(p) * L3
        den = self.nu * self.alpha
        normal = gb >= _TINY and abs(p) >= _TINY and L3 >= _TINY and num >= _TINY and den >= _TINY
        Ra = num / den if normal else 0.0  # 0.0: an intermediate is not normal, take the exact path
        if not _TINY <= Ra <= _RA_FINITE_HI or (
            dT > 0 and (_RA_LAMINAR_LO <= Ra <= _RA_LAMINAR_HI or _RA_TURBULENT_LO <= Ra <= _RA_TURBULENT_HI)
        ):
            regime = self._exact_rayleigh(T_upper, T_lower)  # exact Fraction decides the regime
            Ra = self._rounded_rayleigh(regime, T_upper, T_lower)
        else:
            regime = Ra  # same side of every cutoff as the exact value; k may differ from the exact path by ulps

        # Stable stratification (upper warmer, dT < 0) — convection suppressed
        if dT < 0:
            Nu = 1.0 + 0.1 * (Ra / self.Ra_critical) ** 0.25 if Ra > 0 else 1.0

        # Unstable stratification (lower warmer, dT > 0) — buoyancy-driven convection
        else:
            if regime < 1e3:
                Nu = 1.0  # Conduction-dominated
            elif regime < 1e7:
                Nu = 0.2 * Ra**0.25  # Laminar convection
            else:
                Nu = 0.1 * Ra**0.33  # Turbulent convection

        # Effective conductivity: k_eff = k_molecular · Nu
        k_eff = k_molecular * Nu

        return k_eff

    def _conduction_coefficient(self, i, k):
        """Return ``K_eff = k A / dh`` [W/K] of the pair (i, i+1), or raise ValueError if no float holds it.

        The floating ``fl(fl(k A) / dh)`` is used when finite; otherwise the
        product ``k A`` (or the rounding of the quotient) has overflowed and the
        quotient is evaluated exactly and rounded once. ``H = 2e90``, ``N = 2``,
        ``r0 = 2e105`` and ``k = 6.47e99`` overflow ``k A`` while
        ``K_eff ≈ 8.13e220`` W/K.
        """
        K = k * self.A / self.dh
        if K <= _HUGE:
            return K
        try:
            return float(Fraction(k) * Fraction(self.A) / Fraction(self.dh))
        except OverflowError:
            raise ValueError(
                f"the conduction coefficient K_eff = k_eff A / dh between nodes {i + 1} and {i + 2} exceeds the "
                f"largest float (its exact value too): k_eff = {k!r} W/(m K), A = {self.A!r} m^2, dh = {self.dh!r} m"
            ) from None

    def _exact_rayleigh(self, T_upper, T_lower):
        """Return ``Ra = g β |T_lower - T_upper| dh³ / (ν α)`` of the stored doubles as an exact Fraction."""
        g_, beta_, nu, alpha, dh = (Fraction(float(v)) for v in (self.g, self.beta, self.nu, self.alpha, self.dh))
        dT = Fraction(T_lower) - Fraction(T_upper)
        return abs(g_ * beta_ * dT) * dh**3 / (nu * alpha)

    def _rounded_rayleigh(self, ra, T_upper, T_lower):
        """Return the exact ``ra`` rounded once, or raise ValueError if no float holds it."""
        try:
            return float(ra)
        except OverflowError:
            raise ValueError(
                f"the Rayleigh number Ra = g beta |dT| dh^3 / (nu alpha) of the stratification correlation "
                f"rounds beyond the largest float for T_upper = {T_upper!r} K, T_lower = {T_lower!r} K "
                f"and node height dh = {float(self.dh)!r} m"
            ) from None

    # ═══ Time-stepping ═════════════════════════════════════════════════════

    def update_tank_temp(
        self,
        T,
        dt,
        T_in,
        dV_use,
        T_amb,
        T0,
        heater_node=None,
        heater_capacity=None,
        loop_outlet_node=None,
        loop_inlet_node=None,
        dV_loop=0.0,
        Q_loop=0.0,
    ):
        """Advance node temperatures by one backward-Euler time step.

        Energy balance of node i (index 0 = top)::

            C·V·(T'_i - T_i)/dt = conduction to neighbours + UA_i (T_amb - T'_i)
                                  + heater + draw advection + loop advection

        where primed temperatures are unknown and k_eff is evaluated from
        ``T``. Draw water leaves the top node and mains water enters the
        bottom node. The loop leaves at ``loop_outlet_node`` and returns at
        ``loop_inlet_node`` at ``T'_out + Q_loop / G_loop``. Summed over all
        nodes, the step satisfies exactly (to rounding)::

            Σ C·V·(T'_i - T_i)/dt = heater + Q_loop
                                    + G_use (T_in - T'_top) - Σ UA_i (T'_i - T_amb)

        Parameters
        ----------
        T : array_like
            Current node temperatures [K], shape (N,).
        dt : float
            Time step size [s], > 0.
        T_in : float
            Inlet (mains) water temperature [K].
        dV_use : float
            Draw-off volumetric flow rate [m³/s], ≥ 0.
        T_amb : float
            Ambient temperature [K].
        T0 : float
            Dead-state (reference) temperature for exergy [K]; stored as
            ``self.T0`` and not used in the balance.
        heater_node : int, optional
            1-based node index of the heater, in ``1..N``. Node numbers
            (here and for the loop) must be integers; integer-valued floats
            such as ``5.0`` are accepted, fractional values are rejected.
        heater_capacity : float, optional
            Heater thermal output [W]. ``None`` means 0 W. A non-zero value
            requires ``heater_node``; 0 W needs no node.
        loop_outlet_node : int, optional
            1-based node index where the external loop leaves the tank.
        loop_inlet_node : int, optional
            1-based node index where the external loop returns. With
            ``dV_loop > 0`` it must differ from ``loop_outlet_node``; with zero
            flow the two node numbers are only range-checked and may be equal.
        dV_loop : float, optional
            External loop volumetric flow rate [m³/s], ≥ 0. A positive value
            requires both loop nodes.
        Q_loop : float, optional
            Heat added to the loop stream outside the tank [W]. Non-zero only
            with ``dV_loop > 0``.

        Returns
        -------
        np.ndarray
            Node temperatures at the end of the step [K], shape (N,).

        Raises
        ------
        ValueError
            If ``T`` or ``self.UA`` does not have shape (N,), is complex or
            holds a non-finite value, or ``self.UA`` holds a negative value;
            ``dt``, ``T_in``, ``T_amb``, ``T0``, ``dV_use``, ``dV_loop``,
            ``Q_loop`` or ``heater_capacity`` is not a finite real number
            (complex values are refused, not truncated); ``dt`` is not
            positive; a flow rate is negative; ``heater_capacity`` is non-zero
            without ``heater_node``; a node number that is given is not an
            integer or out of range (also when its flow is zero); loop nodes
            are missing or equal while ``dV_loop > 0``; or ``Q_loop`` is
            non-zero without loop flow. These inputs would otherwise drop,
            move or corrupt a source or sink silently. Also raised, before
            any coefficient is assembled, when the storage coefficient
            ``C·V/dt`` is not a positive normal float: the constructor's
            supported domain extended to the step. A coefficient rounded to
            zero or to a subnormal drops or distorts the stored heat
            ``C·V·T/dt`` even where that term is a normal float. One node with
            ``H = r0 = 1e-102`` m has a normal ``C·V ≈ 1.3e-299`` J/K; ``dt =
            1e25`` s rounds ``C·V/dt`` to 0 and the step returned the ambient
            temperature, ``dt = 1e24`` s rounds it to 1.5e-323 and the step was
            5 % off. The message names the nodes, ``C·V/dt`` and its exact
            value, ``C·V`` and ``dt``. Also raised by the
            solver (``enex_analysis.tdma``) when the assembled matrix fails
            its checks: strict row dominance with margins of at least 2⁻¹⁰²²,
            the conservative cutoffs for the error bound and for overflow.
            Also raised when rounding the exact Rayleigh number of a node pair
            to float64 overflows (the message names the two temperatures and
            the node height ``dh``), or when rounding the exact conduction
            coefficient ``K_eff = k_eff A / dh`` of a pair does (the message
            names the node pair, ``k_eff``, ``A`` and ``dh``). In exact arithmetic the row
            margin of node i is exactly ``C·V/dt + UA_i``, and exactly
            ``C·V/dt + UA_i + G_use`` for the bottom node (mains water enters at
            the known ``T_in``); the loop terms leave every margin unchanged.
            So the exactly assembled matrix is strictly dominant. The floating
            coefficients are rounded sums, and the solver checks them exactly: the margin
            ``C·V/dt`` can be lost to the rounding of a much larger conduction
            or flow term. A 1 m tank of radius 0.2 m with ``N ≥ 2``, ``UA = 0``
            and no flow loses row 0 at ``dt = 1e200``; with a draw of
            ``dV_use = 1e16`` m³/s it loses it already at ``dt = 60``. The
            other checks can fail too: a single adiabatic node at 320 K and
            ``dt = 1e-300`` has a normal ``C·V/dt ≈ 5.26e305`` and a finite
            right-hand side, but its a priori solution bound exceeds the
            overflow cutoff. A single node without flow keeps its margin at
            every ``dt`` the step accepts, since ``C·V/dt ≥ 2⁻¹⁰²²`` there.

        Notes
        -----
        Side effects: on success sets ``self.T0``, ``self.G_use``,
        ``self.G_loop``, ``self.k_eff`` and ``self.K_eff``. A call that raises
        leaves them unchanged. ``T`` is not modified.
        """
        N = self.N
        T = _finite_real_profile("T", T, N)
        UA = _finite_real_profile("UA", self.UA, N, non_negative=True)
        dt = _finite_real("dt", dt)
        T_in = _finite_real("T_in", T_in)
        T_amb = _finite_real("T_amb", T_amb)
        T0 = _finite_real("T0", T0)
        dV_use = _finite_real("dV_use", dV_use)
        dV_loop = _finite_real("dV_loop", dV_loop)
        Q_loop = _finite_real("Q_loop", Q_loop)
        heater = 0.0 if heater_capacity is None else _finite_real("heater_capacity", heater_capacity)
        if not dt > 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if dV_use < 0.0:
            raise ValueError(f"dV_use must be non-negative, got {dV_use}")
        if dV_loop < 0.0:
            raise ValueError(f"dV_loop must be non-negative, got {dV_loop}")

        # ---- Storage coefficient C·V/dt [W/K], the same for every node -------------
        capacity = self.C * self.V
        cap = capacity / dt
        if not _TINY <= cap <= _HUGE:  # zero or subnormal: the stored heat C·V·T/dt would lose its bits
            nodes = "node 1" if N == 1 else f"nodes 1 to {N}"
            raise ValueError(
                f"the storage coefficient C*V/dt of {nodes} is {cap!r} W/K (exact value about "
                f"{_approximately(Fraction(capacity) / Fraction(dt))} W/K) for C*V = {capacity!r} J/K and "
                f"dt = {dt!r} s; the model needs a positive normal float, between {_TINY!r} and {_HUGE!r}"
            )

        # ---- Node numbers: validated whenever given, even with zero flow -----------
        heater_idx = None if heater_node is None else _node_index(heater_node, "heater_node", N)
        out_idx = None if loop_outlet_node is None else _node_index(loop_outlet_node, "loop_outlet_node", N)
        in_idx = None if loop_inlet_node is None else _node_index(loop_inlet_node, "loop_inlet_node", N)
        if heater_idx is None and heater != 0.0:
            raise ValueError(f"heater_capacity = {heater} W needs a heater_node to reach the tank")
        G_use = c_w * rho_w * dV_use
        G_loop = c_w * rho_w * dV_loop
        if G_loop > 0.0:
            if out_idx is None or in_idx is None:
                raise ValueError("dV_loop > 0 requires both loop_outlet_node and loop_inlet_node")
            if out_idx == in_idx:
                raise ValueError(f"loop nodes must be distinct; got outlet={loop_outlet_node}, inlet={loop_inlet_node}")
        elif Q_loop != 0.0:
            raise ValueError(f"Q_loop = {Q_loop} W needs a positive dV_loop to reach the tank")

        # ---- Effective conduction coefficient between adjacent nodes [W/K] ---------
        temps = T.tolist()  # Python floats, validated above
        k_list = [self._effective_conductivity(temps[i], temps[i + 1]) for i in range(N - 1)]
        k_eff = np.array(k_list, dtype=float)
        # fl(fl(k A) / dh) is monotone in k >= 0: finite for the largest k_eff means finite for all
        if N > 1 and not max(k_list) * self.A / self.dh <= _HUGE:  # Python floats: inf, no NumPy warning
            K_eff = np.array([self._conduction_coefficient(i, k) for i, k in enumerate(k_list)], dtype=float)
        else:
            K_eff = k_eff * self.A / self.dh

        # ---- Heater source ---------------------------------------------------------
        S = np.zeros(N)
        if heater_idx is not None:
            S[heater_idx] = heater

        # ---- Padded-N coefficients: a[i]·T'[i-1] + b[i]·T'[i] + c[i]·T'[i+1] = d[i] ----
        K_up = np.r_[0.0, K_eff]  # conduction to the node above (none for the top)
        K_dn = np.r_[K_eff, 0.0]  # conduction to the node below (none for the bottom)
        a = -K_up
        b = cap + G_use + K_up + K_dn + UA
        c = -(K_dn + G_use)  # draw: each node receives water from the node below
        c[N - 1] = 0.0
        d = cap * T + UA * T_amb + S
        d[N - 1] += G_use * T_in  # mains water enters the bottom node

        # ---- External loop (forced advection across node range) ---------------------
        extra = 0.0
        row = col = 0
        if G_loop > 0.0:
            row, col = in_idx, out_idx
            extra = _add_loop_advection_terms(a, b, c, d, in_idx, out_idx, G_loop, Q_loop)

        # ---- Solve (tri-diagonal plus the loop return coupling, if off-band) --------
        T_next = solve_tridiagonal_with_entry(a, b, c, d, row, col, extra)

        # ---- Cache on the instance only after the step succeeded -------------------
        self.T0 = T0  # Dead-state temperature
        self.G_use = G_use
        self.G_loop = G_loop
        self.k_eff = k_eff  # Effective conductivity array [W/m·K]
        self.K_eff = K_eff  # Effective conduction coefficient array [W/K]
        return T_next

    def info(self, as_dict: bool = False, precision: int = 3):
        """Print or return a summary of tank geometry and thermal properties.

        Parameters
        ----------
        as_dict : bool
            If True, return as dict; otherwise print a formatted summary.
        precision : int
            Number of significant digits for display.
        """

        H = float(self.H)
        D = float(self.D)
        N = int(self.N)
        dz = float(self.dh)
        A = float(self.A)
        V_node = float(self.V)
        V_tot = V_node * N
        C_node = float(self.C * self.V)
        C_tot = C_node * N
        K_ax = float(self.K)  # Axial conduction coefficient [W/K]
        UA_arr = np.asarray(self.UA, dtype=float)
        UA_sum = float(UA_arr.sum())
        UA_min = float(UA_arr.min()) if UA_arr.size else np.nan
        UA_max = float(UA_arr.max()) if UA_arr.size else np.nan

        out = {
            "geometry": {
                "H_m": H,
                "D_m": D,
                "area_m2": A,
                "layers_N": N,
                "dz_m": dz,
                "volume_node_m3": V_node,
                "volume_total_m3": V_tot,
            },
            "thermal": {
                "C_node_J_per_K": C_node,
                "C_total_J_per_K": C_tot,
                "K_axial_W_per_K": K_ax,
                "UA_sum_W_per_K": UA_sum,
                "UA_min_W_per_K": UA_min,
                "UA_max_W_per_K": UA_max,
            },
        }

        if as_dict:
            return out

        # pretty print
        p = precision

        def fmt(x):
            try:
                return f"{x:.{p}g}" if abs(x) >= 1 else f"{x:.{p}f}"
            except Exception:
                return str(x)

        lines = []
        lines.append("=== StratifiedTankTDMA :: Model Info ===")
        lines.append("[Geometry]")
        lines.append(f"  H = {fmt(H)} m,  D = {fmt(D)} m,  A = {fmt(A)} m²")
        lines.append(f"  N = {N} layers,  dz = {fmt(dz)} m")
        lines.append(f"  V_node = {fmt(V_node)} m³,  V_total = {fmt(V_tot)} m³")
        lines.append("[Thermal]")
        lines.append(f"  C_node = {fmt(C_node)} J/K,  C_total = {fmt(C_tot)} J/K")
        lines.append(f"  K_axial (conduction) = {fmt(K_ax)} W/K")
        lines.append(f"  UA_sum = {fmt(UA_sum)} W/K  (min {fmt(UA_min)}, max {fmt(UA_max)})")
        lines.append("[Mixing]")
        lines.append(f"  C_d_mix = {fmt(getattr(self, 'C_d_mix', None))}")
        print("\n".join(lines))
