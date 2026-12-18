"""Unit air flow with fan heat: the lowest balancing flow, tangencies included.

``_air_flow_with_fan_heat`` solves ``c_a*rho_a*dT*dV = |Q_coil + E_fan(dV)|``.
When the coil heats the air, the residual ``c_a*rho_a*dT*dV - Q - E_fan(dV)``
can just touch zero at a local maximum (a double root).  Rounding left that
maximum a few ulps below zero (-5.7e-14 W at 183 W), so the solver skipped the
lowest flow: 1.4788 instead of 0.3434 m3/s, a ValueError instead of
0.3909 m3/s, and 1.9871 m3/s with 959 W of fan power instead of 0.4775 m3/s
with 91.5 W.  The references below are computed independently, in 60-digit
Decimal arithmetic on the same fitted fan coefficients, or by a dense scan.
"""

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest

from enex_analysis.components.fan import Fan
from enex_analysis.enex_engine import _air_flow_with_fan_heat
from enex_analysis.tmhp.constants import c_a, rho_a

getcontext().prec = 60
FAN = Fan()


def _dec_power(fan: dict, q: Decimal) -> Decimal:
    """Fan power [W] in Decimal from the same float coefficients ``Fan.get_power`` uses."""
    q_min = Decimal(min(fan["flow rate"]))
    if q == 0:
        return Decimal(0)
    if q_min > 0 and q < q_min:  # affinity law below the catalog
        return Decimal(FAN.get_power(fan, float(q_min))) * (q / q_min) ** 3
    if "power" in fan:
        a, b, c, d, e = (Decimal(x) for x in FAN._fitted(fan, "power", "quartic"))
        return max(a * q**4 + b * q**3 + c * q**2 + d * q + e, Decimal(0))
    pa, pb, pc, pd = (Decimal(x) for x in FAN._fitted(fan, "pressure"))
    ea, eb, ec, ed = (Decimal(x) for x in FAN._fitted(fan, "efficiency"))
    return (pa * q**3 + pb * q**2 + pc * q + pd) * q / (ea * q**3 + eb * q**2 + ec * q + ed)


def _dec_slope(fan: dict, q: Decimal) -> Decimal:
    h = Decimal("1e-25")
    return (_dec_power(fan, q + h) - _dec_power(fan, q - h)) / (2 * h)


def _dec_tangent_flow(fan: dict, capacity: float, lo: float, hi: float) -> Decimal:
    """Flow in (lo, hi) where dE_fan/ddV equals ``capacity`` (Decimal bisection)."""
    a, b = Decimal(lo), Decimal(hi)
    f_a = _dec_slope(fan, a) - Decimal(capacity)
    assert (f_a > 0) != (_dec_slope(fan, b) - Decimal(capacity) > 0)
    for _ in range(190):
        mid = (a + b) / 2
        f_mid = _dec_slope(fan, mid) - Decimal(capacity)
        if (f_mid > 0) == (f_a > 0):
            a, f_a = mid, f_mid
        else:
            b = mid
    return (a + b) / 2


def _assert_lowest_tangent(fan: dict, coil: float, dT: float, x_star: Decimal) -> None:
    """The solver returns the tangent flow ``x_star`` and its balance holds."""
    capacity = c_a * rho_a * dT
    # Precondition: no balancing flow below the tangency (Decimal residual < 0).
    below = [Decimal(q) for q in np.linspace(0.0, float(x_star) * 0.999, 80)]
    assert all(Decimal(capacity) * q - Decimal(coil) - _dec_power(fan, q) < 0 for q in below)
    dV, E_fan = _air_flow_with_fan_heat(fan, coil, dT, "unit")
    # A tangency is ill-conditioned (sqrt of the rounding in the load); 1e-7 m3/s.
    assert dV == pytest.approx(float(x_star), abs=1e-7)
    assert E_fan == FAN.get_power(fan, dV)
    assert capacity * dV == pytest.approx(coil + E_fan, rel=1e-12)


def _round_down(value: Decimal) -> float:
    """Largest float not above ``value``: a load the tangent maximum can still carry."""
    result = float(value)
    return math.nextafter(result, 0.0) if Decimal(result) > value else result


@pytest.mark.parametrize(
    ("fan_name", "dT", "reported_load", "flow", "fan_power"),
    [
        ("fan1", 0.2557, 72.06289887451646, 0.343376, 36.03145),
        ("fan2", 0.3129, 100.37931156640342, 0.390866, 50.18966),
        ("fan2", 0.467, 183.02532594715754, 0.477511, 91.51266),
    ],
)
def test_reported_tangencies_return_the_lowest_flow(fan_name, dT, reported_load, flow, fan_power):
    """The three reported heating loads touch zero below the catalog (affinity segment).

    The reported loads are the exact tangencies of the fan fits on the machine
    that found them.  ``curve_fit`` gives coefficients that differ between
    platforms in about the ninth digit, which moves the tangent load by more
    than the solver's tolerance (on Linux CI one load then has two close roots
    and another none).  So the load is rebuilt as this platform's tangency,
    rounded down, and checked against the reported value.
    """
    fan = getattr(FAN, fan_name)
    q_min = min(fan["flow rate"])
    capacity = c_a * rho_a * dT
    # Exact maximum of capacity*q - E_min*(q/q_min)**3: dE/dq = capacity.
    x_star = (Decimal(capacity) * Decimal(q_min) ** 3 / (3 * Decimal(FAN.get_power(fan, q_min)))).sqrt()
    coil = _round_down(Decimal(capacity) * x_star - _dec_power(fan, x_star))
    assert coil == pytest.approx(reported_load, rel=1e-7)
    _assert_lowest_tangent(fan, coil, dT, x_star)
    dV, E_fan = _air_flow_with_fan_heat(fan, coil, dT, "unit")
    assert dV == pytest.approx(flow, abs=1e-6)
    assert E_fan == pytest.approx(fan_power, abs=1e-4)


@pytest.mark.parametrize("fan_name", ["fan1", "fan2"])
@pytest.mark.parametrize("fraction", [0.02, 0.15, 0.4, 0.7, 0.9, 0.99])
@pytest.mark.parametrize("rounding", ["down", "nearest"])
def test_affinity_segment_tangencies(fan_name, fraction, rounding):
    """Maxima of the residual below the catalog minimum, where E_fan ~ dV**3."""
    fan = getattr(FAN, fan_name)
    q_min = min(fan["flow rate"])
    E_min = FAN.get_power(fan, q_min)
    capacity_limit = 3 * E_min / q_min  # tangency reaches q_min at this capacity
    dT = fraction * capacity_limit / (c_a * rho_a)
    capacity = c_a * rho_a * dT
    x_star = (Decimal(capacity) * Decimal(q_min) ** 3 / (3 * Decimal(E_min))).sqrt()
    load = Decimal(capacity) * x_star - _dec_power(fan, x_star)
    coil = _round_down(load) if rounding == "down" else float(load)
    _assert_lowest_tangent(fan, coil, dT, x_star)


@pytest.mark.parametrize(
    ("fan_name", "near"),
    [
        ("fan1", 1.6656),
        ("fan1", 2.0148),
        ("fan1", 2.3640),
        ("fan1", 2.7131),
        ("fan2", 2.4611),
        ("fan2", 3.0722),
        ("fan2", 3.6833),
        ("fan2", 4.2943),
        ("fan3", 0.3900),
        ("fan3", 0.8697),
        ("fan3", 1.3495),
        ("fan3", 2.5000),
    ],
)
@pytest.mark.parametrize("rounding", ["down", "nearest"])
def test_fitted_segment_tangencies(fan_name, near, rounding):
    """Maxima of the residual on the fitted catalog curves (E_fan'' > 0 there)."""
    fan = getattr(FAN, fan_name)
    capacity = float(_dec_slope(fan, Decimal(near)))
    dT = capacity / (c_a * rho_a)
    capacity = c_a * rho_a * dT  # the float capacity the solver forms
    x_star = _dec_tangent_flow(fan, capacity, near - 0.05, near + 0.05)
    load = Decimal(capacity) * x_star - _dec_power(fan, x_star)
    assert load > 0
    coil = _round_down(load) if rounding == "down" else float(load)
    _assert_lowest_tangent(fan, coil, dT, x_star)


def test_power_floor_kink_tangency():
    """The quartic power fit is floored at 0 W; the residual peaks at that kink."""
    fan = FAN.fan3
    kink = next(q for q in FAN.monotone_breakpoints(fan, 1.0) if 0.2 < q < 0.21)
    assert FAN.get_power(fan, kink) == pytest.approx(0.0, abs=1e-9)
    dT = 50.0 / (c_a * rho_a)
    capacity = c_a * rho_a * dT
    x_star = Decimal(kink)
    coil = _round_down(Decimal(capacity) * x_star - _dec_power(fan, x_star))
    _assert_lowest_tangent(fan, coil, dT, x_star)


@pytest.mark.parametrize("coil", [0.0, -0.0])
def test_zero_coil_heat_needs_no_air_flow(coil):
    """At heating COP = 1 the outdoor coil carries no heat: no flow, no fan power."""
    for fan in FAN.fan_list:
        assert _air_flow_with_fan_heat(fan, coil, 10.0, "external unit") == (0.0, 0.0)


@pytest.mark.parametrize("fan_index", [0, 1, 2])
def test_lowest_flow_matches_an_independent_dense_scan(fan_index):
    """Random loads and air temperature changes against a 20 001-point scan."""
    fan = FAN.fan_list[fan_index]
    q_max = float(max(fan["flow rate"]))
    grid = np.linspace(0.0, q_max, 20_001)
    power = np.array([FAN.get_power(fan, q) for q in grid])
    rng = np.random.default_rng(20261218 + fan_index)
    solved = rejected = 0
    for _ in range(80):
        dT = float(rng.choice([rng.uniform(0.1, 1.5), rng.uniform(1.5, 15.0)]))
        coil = float(rng.uniform(-30000.0, 30000.0) * rng.choice([1.0, 1e-2]))
        sign = 1.0 if coil > 0 else -1.0
        residual = c_a * rho_a * dT * grid - sign * (coil + power)
        feasible = np.flatnonzero(residual >= 0)
        try:
            dV, E_fan = _air_flow_with_fan_heat(fan, coil, dT, "unit")
        except ValueError:
            # The scan must agree that no flow balances (up to grid resolution).
            assert not feasible.size or residual[feasible[0]] <= 1e-6 * max(1.0, abs(coil))
            rejected += 1
            continue
        solved += 1
        assert feasible.size
        assert dV <= grid[feasible[0]] + 1e-9 * q_max
        assert dV >= grid[max(feasible[0] - 1, 0)] - 1e-9 * q_max
        assert c_a * rho_a * dT * dV == pytest.approx(sign * (coil + E_fan), rel=1e-12, abs=1e-9)
    assert solved and rejected


@pytest.mark.parametrize("miss", [1e-9, 1e-8, 1e-6])
@pytest.mark.parametrize(
    ("fan_name", "dT", "other_root_above"),
    [("fan2", 0.3129, None), ("fan1", 0.2557, 1.0), ("fan2", 0.467, 1.0)],
)
def test_a_near_miss_of_a_tangency_is_not_accepted_as_one(fan_name, dT, other_root_above, miss):
    """A load above the tangent maximum by ``miss`` times the balance terms has no root there.

    The tolerance is 16 eps = 3.6e-15 of the terms: it absorbs the rounding of a constructed
    tangency, not a miss of 1e-9 (raising the factor to 1e8 would accept 2e-8 and return the
    tangent flow for all of these).  Where the fitted curve has another root further up the
    catalog (fan1, 1.48 m3/s; fan2, 1.99 m3/s) that one is returned, otherwise the solver raises.
    """
    fan = getattr(FAN, fan_name)
    q_min = min(fan["flow rate"])
    capacity = c_a * rho_a * dT
    x_star = (Decimal(capacity) * Decimal(q_min) ** 3 / (3 * Decimal(FAN.get_power(fan, q_min)))).sqrt()
    tangent_load = Decimal(capacity) * x_star - _dec_power(fan, x_star)
    terms = tangent_load + _dec_power(fan, x_star) + Decimal(capacity) * x_star
    coil = float(tangent_load + Decimal(miss) * terms)
    # Decimal check of the premise: the residual maximum is clearly negative.
    assert Decimal(capacity) * x_star - Decimal(coil) - _dec_power(fan, x_star) < -Decimal(miss) * terms / 2
    if other_root_above is None:
        with pytest.raises(ValueError, match="cannot be carried"):
            _air_flow_with_fan_heat(fan, coil, dT, "unit")
    else:
        dV, _ = _air_flow_with_fan_heat(fan, coil, dT, "unit")
        assert dV > other_root_above
        assert abs(dV - float(x_star)) > 0.5


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan], ids=repr)
@pytest.mark.parametrize("fan", [FAN.fan1, FAN.fan2], ids=["fan1", "fan2"])
def test_a_non_finite_coil_heat_is_rejected(fan, bad):
    """``-inf`` coil heat gave ``-inf >= -inf`` at the breakpoint test and returned a flow of 0 with an
    infinite residual; the solver now rejects a non-finite coil heat or air temperature change itself."""
    with pytest.raises(ValueError, match="finite"):
        _air_flow_with_fan_heat(fan, bad, 10.0, "unit")
    with pytest.raises(ValueError, match="finite"):
        _air_flow_with_fan_heat(fan, 5000.0, bad, "unit")


# --- Ordinary bracketed roots meet the documented residual bound --------------------------------

EPS = float(np.finfo(float).eps)


def _residual_and_bound(fan: dict, coil_heat: float, dT_air: float, dV: float) -> tuple[float, float]:
    """``|c*rho*dT*dV - |Q + E_fan||`` and the documented ``16*eps*(|Q| + E_fan + c*rho*dT*dV)`` [W]."""
    capacity = c_a * rho_a * dT_air
    sign = 1.0 if coil_heat > 0 else -1.0
    e_fan = FAN.get_power(fan, dV)
    residual = capacity * dV - sign * (coil_heat + e_fan)
    return abs(residual), 16 * EPS * (abs(coil_heat) + e_fan + capacity * dV)


ORDINARY = [100.0, 1.0, 1e-3, 1e-12, 7.3, 1234.5, 6000.0, 12000.0]


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["heating", "cooling"])
@pytest.mark.parametrize("coil_heat", ORDINARY)
@pytest.mark.parametrize("fan_name", ["fan1", "fan2"])
def test_ordinary_roots_meet_the_documented_residual_bound(fan_name, coil_heat, sign):
    """Default heating at 100 W had an indoor residual of 2.885e-12 W against the documented bound
    7.105e-13 W (``xtol = 1e-15`` is an absolute flow tolerance, 1.2e-11 W of residual at 1.2e4 W/(m3/s)),
    and 1e-12 W returned zero flow although the balancing flow is 8.123e-17 m3/s."""
    fan = FAN.fan1 if fan_name == "fan1" else FAN.fan2
    dV, e_fan = _air_flow_with_fan_heat(fan, sign * coil_heat, 10.0, "unit")
    assert e_fan == FAN.get_power(fan, dV)
    residual, bound = _residual_and_bound(fan, sign * coil_heat, 10.0, dV)
    assert residual <= bound, (dV, residual, bound)
    assert dV > 0.0


@pytest.mark.parametrize("coil_heat", [1e-12, 1e-30, 1e-300])
def test_a_tiny_coil_heat_gets_the_tiny_balancing_flow_not_zero(coil_heat):
    """At 1e-12 W the old absolute ``xtol`` returned 0 flow; the balancing flow is 8.123e-17 m3/s.
    The fan power at that flow is below 1e-40 W, so the flow is ``Q / (c_a*rho_a*dT)``."""
    dV, e_fan = _air_flow_with_fan_heat(FAN.fan1, coil_heat, 10.0, "unit")
    assert dV == pytest.approx(coil_heat / (c_a * rho_a * 10.0), rel=1e-9)
    assert e_fan <= 1e-40


def test_ordinary_roots_need_no_polishing(monkeypatch):
    """The bracket tolerance is relative only, so Brent's root already meets the bound; the bisection
    that rescues a loose root is never reached.  A loose absolute ``xtol`` (1e-13) makes it necessary."""
    import enex_analysis.enex_engine as engine

    def forbidden(*args, **kwargs):
        raise AssertionError("an ordinary root needed polishing")

    monkeypatch.setattr(engine, "_polish_to_tolerance", forbidden)
    for coil_heat in ORDINARY:
        _air_flow_with_fan_heat(FAN.fan1, coil_heat, 10.0, "unit")
        _air_flow_with_fan_heat(FAN.fan2, -coil_heat, 10.0, "unit")


@pytest.mark.parametrize("loose", [1e-6, 1e-3])
@pytest.mark.parametrize("coil_heat", [100.0, 6000.0])
def test_a_root_outside_the_bound_is_polished_to_it(loose, coil_heat, monkeypatch):
    """With a root solver stopped at ``xtol = rtol = loose`` the result is bisected until the residual
    meets the bound, and equals the flow of the accurate solver."""
    import enex_analysis.enex_engine as engine

    exact, _ = _air_flow_with_fan_heat(FAN.fan1, coil_heat, 10.0, "unit")
    real_brentq = engine.brentq
    monkeypatch.setattr(engine, "brentq", lambda f, a, b, **kw: real_brentq(f, a, b, xtol=loose, rtol=loose))
    dV, _ = _air_flow_with_fan_heat(FAN.fan1, coil_heat, 10.0, "unit")
    residual, bound = _residual_and_bound(FAN.fan1, coil_heat, 10.0, dV)
    assert residual <= bound
    assert dV == pytest.approx(exact, rel=1e-12)


def test_polishing_bisects_a_monotone_bracket_to_the_tolerance():
    import enex_analysis.enex_engine as engine

    root = 0.3
    flow = engine._polish_to_tolerance(lambda x: x - root, lambda x: 1e-9, 0.0, 2.0)
    assert flow is not None
    assert abs(flow - root) <= 1e-9


def test_polishing_gives_up_when_the_imbalance_jumps_over_the_tolerance():
    """A jump from -1 to +1 leaves no flow with a residual within 0.1: the bracket shrinks to adjacent floats."""
    import enex_analysis.enex_engine as engine

    jump = lambda x: -1.0 if x < 0.5 else 1.0  # noqa: E731
    assert engine._polish_to_tolerance(jump, lambda x: 0.1, 0.0, 2.0) is None


def test_a_root_that_cannot_be_brought_within_the_bound_raises(monkeypatch):
    """A loose root whose bracket holds no flow within the bound is an error, not a returned flow."""
    import enex_analysis.enex_engine as engine

    real_brentq = engine.brentq
    monkeypatch.setattr(engine, "brentq", lambda f, a, b, **kw: real_brentq(f, a, b, xtol=1e-3, rtol=1e-3))
    monkeypatch.setattr(engine, "_polish_to_tolerance", lambda *args: None)
    with pytest.raises(ValueError, match="residual"):
        _air_flow_with_fan_heat(FAN.fan1, 100.0, 10.0, "internal unit")
