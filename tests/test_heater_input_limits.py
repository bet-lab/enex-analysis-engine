"""Electric heater: non-physical properties and float64 overflow are ValueErrors naming the input.

* ``k = -0.05`` gave negative entropy generation, ``D = 0`` a ``ZeroDivisionError`` and
  ``epsilon_hs = -0.1`` an ``OverflowError``; negative density or specific heat and a room
  emissivity of 1.5 returned a success.
* ``dt = 1e308`` returned a history whose time was ``inf``.
"""

import math
import re

import pytest

from enex_analysis.components import ElectricHeater


@pytest.mark.parametrize("step", [1e308, 1.5e308])
def test_a_time_step_whose_timestamp_overflows_is_rejected_before_the_history_grows(step):
    """``dt = 1e308`` returned ``time[-1] = inf`` as a success: the second timestamp, ``2 * dt``, overflows."""
    heater = ElectricHeater()
    heater.dt = step
    # Named from dt before the step runs, not later as a non-finite stored time.
    with pytest.raises(ValueError, match=re.escape(f"the end of step 2, 2 * dt = 2 * {step} s, exceeds the float64")):
        heater.system_update()
    assert heater.time
    assert all(math.isfinite(t) for t in heater.time)
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)}


@pytest.mark.parametrize("name", ["T0", "T_mr", "E_heater"])
def test_a_heater_input_that_overflows_the_balance_is_a_value_error(name):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, 1e300)
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()


# --- properties ---------------------------------------------------------------------

_POSITIVE: dict[str, list[float]] = {
    "c": [-500, -1e-9, 0],
    "rho": [-7800, 0],
    "k": [-1, -0.05, 0],
    "D": [-0.005, 0],
    "H": [-0.8, 0],
    "W": [-1.0, 0],
}
_EMISSIVITY: dict[str, list[float]] = {"epsilon_hs": [-0.1, -1e-12, 1.0000001, 1.5], "epsilon_rs": [-0.1, 1.5, 2]}
INVALID_PROPERTIES = [
    (name, value) for table in (_POSITIVE, _EMISSIVITY) for name, values in table.items() for value in values
]


@pytest.mark.parametrize(("name", "value"), INVALID_PROPERTIES, ids=str)
def test_a_non_physical_heater_property_is_rejected_naming_it(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    with pytest.raises(ValueError, match=f"ElectricHeater.{name}"):
        heater.system_update()
    assert not hasattr(heater, "time")  # rejected before anything was derived or marched


@pytest.mark.parametrize(
    ("name", "value"),
    [("epsilon_hs", 0.0), ("epsilon_hs", 1.0), ("epsilon_rs", 0.0), ("epsilon_rs", 1.0)],
)
def test_emissivities_at_the_ends_of_the_interval_are_accepted(name, value):
    heater = ElectricHeater()
    heater.dt = 3600
    setattr(heater, name, value)
    heater.system_update()
    assert heater.S_g_hs >= 0.0
    assert heater.S_g_hb >= 0.0


def test_a_dimension_too_small_for_its_conductance_is_a_value_error():
    """``D = 5e-324`` is positive, but ``D / 2`` underflows to 0 and ``k / (D / 2)`` divided by zero."""
    heater = ElectricHeater()
    heater.dt = 3600
    heater.D = 5e-324
    with pytest.raises(ValueError, match="ElectricHeater"):
        heater.system_update()


# --- derived quantities ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inputs", "derived", "named"),
    [
        ({"k": 1e308}, "K_cond = k/(D/2)", ("k=1e+308", "D=0.005")),
        ({"c": 1e308}, "C = c*rho", ("c=1e+308", "rho=7800.0")),
        ({"dt": 5e-324}, "C*V/dt", ("dt=5e-324", "c=500.0")),
        ({"c": 1e-200, "rho": 1e-200}, "C = c*rho", ("c=1e-200", "rho=1e-200")),
        (
            {"dt": 1.56e-304, "k": 1.5625e305},
            "C*V/dt + A*K_cond = inf",
            ("c=500.0", "rho=7800.0", "H=0.8", "W=1.0", "D=0.005", "dt=1.56e-304", "k=1.5625e+305"),
        ),
    ],
    ids=["k", "c", "dt", "c*rho underflow", "sum"],
)
def test_a_derived_quantity_that_overflows_is_a_value_error_naming_the_inputs(inputs, derived, named):
    """Float products and quotients overflow to inf without raising: Brent's method received NaN and said only
    "The function value at x=287.15 is NaN", with a timestamp in the history and no sample."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match="ElectricHeater") as raised:
        heater.system_update()
    message = str(raised.value)
    assert derived in message
    assert all(item in message for item in named), message
    assert "NaN" not in message
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {0}


_LARGEST_BELOW_MAX = 1.7976931348623155e308  # the float64 just below sys.float_info.max


def _histories(heater):
    return {name: getattr(heater, name) for name in vars(heater) if name.endswith("_list")} | {"time": heater.time}


def _assert_complete_samples(heater, count):
    """Every history holds ``count`` samples and every stored value is finite."""
    histories = _histories(heater)
    assert {len(values) for values in histories.values()} == {count}
    assert all(math.isfinite(value) for values in histories.values() for value in values)


@pytest.mark.parametrize(
    ("inputs", "named", "evaluation", "inputs_named"),
    [
        (
            {"dt": 1e-302},
            "the storage term C*V/dt * T_hb = 1.56e+306 W/K * 293.15 K = inf",
            "294.15 K (the upper end of the surface bracket [287.15, 294.15] K)",
            ("c=500.0", "rho=7800.0", "H=0.8", "W=1.0", "D=0.005", "dt=1e-302"),
        ),
        (
            {"k": 1e303},
            "the conduction term A*K_cond * T_hs = 6.4e+305 W/K * 294.15 K = inf",
            "294.15 K (the upper end of the surface bracket [287.15, 294.15] K)",
            ("H=0.8", "W=1.0", "k=1e+303", "D=0.005"),
        ),
        (
            {"k": 1e230, "E_heater": 1e300},
            "the conduction term A*K_cond * T_hs = 6.4e+232 W/K * ",
            "(the upper end of the surface bracket widened to [287.15, ",
            ("H=0.8", "W=1.0", "k=1e+230", "D=0.005"),
        ),
        (
            # Both products are finite (9.1e307 W and 9.4e307 W); only their sum with E_heater overflows.
            {"dt": 5e-302, "k": 5e302},
            "the body balance E_heater + C*V/dt * T_hb + A*K_cond * T_hs = 1000.0 W + 9.146279999999998e+307 W + "
            "9.412799999999999e+307 W = inf",
            "294.15 K (the upper end of the surface bracket [287.15, 294.15] K)",
            ("E_heater=1000.0", "dt=5e-302", "k=5e+302"),
        ),
        (
            # The numerator is finite; dividing it by C*V/dt + A*K_cond = 6.7e-308 W/K is not.
            {"c": 1e-310, "k": 1e-310, "dt": 1.0},
            "the body temperature (E_heater + C*V/dt * T_hb + A*K_cond * T_hs) / (C*V/dt + A*K_cond) = 1000.0 W / "
            "6.71199999999998e-308 W/K = inf",
            "294.15 K (the upper end of the surface bracket [287.15, 294.15] K)",
            ("c=1e-310", "k=1e-310", "dt=1.0"),
        ),
        (
            # Python raises OverflowError for T_hs**2 above 1.3e154 K: the bracket widened that far because
            # nothing but convection carries 1e300 W away.
            {"epsilon_hs": 0.0, "E_heater": 1e300},
            "the net radiation A*eps_hs*eps_rs*sigma * (T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2) = 0.0 W/K4 * ",
            "(the upper end of the surface bracket widened to [287.15, ",
            ("epsilon_hs=0.0", "T_mr=15.0"),
        ),
    ],
    ids=["storage", "conduction", "conduction at a widened bracket", "body balance", "body temperature", "radiation"],
)
def test_a_balance_term_that_is_not_finite_is_named_with_its_trial_temperature(inputs, named, evaluation, inputs_named):
    """Each coefficient is finite (``C*V/dt = 1.56e306`` W/K at ``dt = 1e-302`` s, ``A*K_cond = 6.4e305`` W/K at
    ``k = 1e303`` W/mK) and passes the derived-quantity check, but a term of the surface balance is not: Brent's method
    said only "The function value at x=1.2387504179959832e+79 is NaN".  Every evaluation of the balance checks its
    terms and names the first that is not finite, the step and the trial surface temperature."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match=re.escape(named)) as raised:
        heater.system_update()
    message = str(raised.value)
    assert (
        "is not a finite float64 in step 1, from the initial state T_init = 20.0 °C = 293.15 K, where the surface "
        "balance was evaluated at the trial surface temperature " in message
    )
    assert evaluation in message
    assert all(item in message for item in inputs_named), message
    assert "NaN" not in message
    assert "beyond what float64 can represent" not in message
    _assert_complete_samples(heater, 0)


@pytest.mark.parametrize(
    ("inputs", "named", "evaluation"),
    [
        (
            # A 1e306 m wide plate at the default 1000 W: the convection heat 1.6e306 m2 * 4.8 W/m2K * 81 K overflows at
            # the upper end; the old bracket check looked at the conduction heat only and Brent's method met NaN at
            # 333.15 K.
            {"W": 1e306, "k": 1e-5, "c": 1e-5, "T_init": 100.0, "T_mr": 100.0},
            "the convection heat A*h * (T_hs - T_a_room) = 1.6000000000000002e+306 m2 * ",
            "374.15 K (the upper end of the surface bracket [292.15, 374.15] K)",
        ),
        (
            # The conduction heat was finite at both ends and overflowed by one rounding at 433.15 K inside.
            {
                "W": 1e305,
                "k": 4.959079920828454e-19,
                "c": 1e-40,
                "T_init": 300.0,
                "T_mr": 20.0,
                "E_heater": _LARGEST_BELOW_MAX,
            },
            "the convection heat A*h * (T_hs - T_a_room) = 1.6e+305 m2 * ",
            "574.15 K (the upper end of the surface bracket [292.15, 574.15] K)",
        ),
        (
            # Solved in one step at 332aa2a with a +inf residual at the lower end.  The conduction heat there is
            # E_heater to within 1e-300 W, the largest float64 below the maximum; the residual adds 2.9e305 W of net
            # radiation and convection to it and is inf.
            {
                "W": 1.5186266610710023e304,
                "k": 3.6340581255732835e-18,
                "c": 1e-40,
                "T_init": 300.0,
                "T_mr": 20.0,
                "T0": 20.0,
                "E_heater": _LARGEST_BELOW_MAX,
            },
            "the surface balance residual (conduction heat + net radiation - convection heat) = "
            "1.7976931348623155e+308 W + ",
            "292.15 K (the lower end of the surface bracket [292.15, 574.15] K, as Brent's method takes it)",
        ),
    ],
    ids=["convection", "one rounding inside", "lower end"],
)
def test_a_bracket_end_whose_balance_is_not_finite_is_named_before_brent_sees_nan(inputs, named, evaluation):
    """The old check covered the storage and conduction terms at the bracket ends only: Brent's method still met
    ``The function value at x=333.15 is NaN`` (convection and net radiation inf) and, inside [292.15, 574.15] K, a
    conduction heat that overflowed by one rounding.  A step is rejected at the first evaluation that is not finite,
    whichever term and whichever evaluation it is."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match=re.escape(named)) as raised:
        heater.system_update()
    message = str(raised.value)
    assert f"where the surface balance was evaluated at the trial surface temperature {evaluation}" in message
    assert "NaN" not in message
    _assert_complete_samples(heater, 0)


def test_a_later_step_whose_balance_is_not_finite_keeps_the_complete_samples():
    """The step-3 numerator overflows (the body warms past what ``C*V/dt * T_hb`` can hold at 3.9e-302 s); the
    message names step 3 and its starting body temperature, and the two completed samples stay whole."""
    heater = ElectricHeater()
    heater.dt, heater.k, heater.E_heater = 3.9e-302, 1.5625e302, 8e306
    with pytest.raises(ValueError) as raised:
        heater.system_update()
    message = str(raised.value)
    assert message.startswith(
        "ElectricHeater: the body balance E_heater + C*V/dt * T_hb + A*K_cond * T_hs = 8e+306 W + "
    ), message
    assert (
        "is not a finite float64 in step 3, from the body at 333.1500000000001 K, where the surface balance was "
        "evaluated at the trial surface temperature " in message
    )
    assert "NaN" not in message
    _assert_complete_samples(heater, 2)
    assert heater.T_hb == heater.T_hb_list[-1] == 333.1500000000001


@pytest.mark.parametrize(
    ("who", "T_hs", "expected"),
    [
        ("bracket", 294.15, "the upper end of the surface bracket [287.15, 294.15] K"),
        ("widened", 308.15, "the upper end of the surface bracket widened to [287.15, 308.15] K"),
        ("brent", 287.15, "the lower end of the surface bracket [287.15, 308.15] K, as Brent's method takes it"),
        ("brent", 308.15, "the upper end of the surface bracket [287.15, 308.15] K, as Brent's method takes it"),
        ("brent", 300.0, "a point of Brent's method inside the surface bracket [287.15, 308.15] K"),
    ],
)
def test_the_message_says_which_evaluation_of_the_balance_failed(who, T_hs, expected):
    """No input was found whose balance fails only inside the bracket: every term is monotone in ``T_hs`` except for
    rounding, and both ends are evaluated first.  The label of such a point is checked here directly."""
    from enex_analysis.components.electric_heater import _trial_point

    upper = 294.15 if who == "bracket" else 308.15
    assert _trial_point(T_hs, who, 287.15, upper) == expected


@pytest.mark.parametrize(
    ("inputs", "root", "steady"),
    [
        ({"T_mr": -273.0, "k": 1e-15, "E_heater": 1e-9}, 0.2252158352368018, False),
        ({"T_mr": -273.0, "dt": 1e16, "E_heater": 1e-8}, 0.5833049548120247, True),
    ],
    ids=["k=1e-15", "dt=1e16"],
)
def test_the_surface_bracket_stays_above_absolute_zero(inputs, root, steady):
    """Room surfaces at -273 C are 0.15 K, and the lower end of the first surface bracket was 1 K below it, -0.85 K:
    the fourth power of the radiation made the residual negative there, as at the upper end, and SciPy's bare
    ``f(a) and f(b) must have different signs`` came out of the first step.  The lower end is now half the coldest
    temperature when 1 K would reach below it, and the first surface temperature is the positive root, ``root`` K by
    an 80-digit Decimal bisection of the step's balance.  At ``dt = 1e16`` s the conduction heat ``b*(T_hb - T_hs)``
    of the rounded body temperature, 3.3e-13 K above a 0.58 K surface, was 3e-4 off and put that root 1.07e-5 K low;
    the run now reaches steady state.  At ``k = 1e-15`` W/mK it ends at the step limit, not in a bracket failure."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    if steady:
        heater.system_update()
    else:
        with pytest.raises(RuntimeError, match="did not reach steady state within") as raised:
            heater.system_update()
        assert "different signs" not in str(raised.value)
    assert heater.time[0] == heater.dt
    assert heater.T_hs_list[0] == pytest.approx(root, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    ("inputs", "root"),
    [
        ({"k": 1.66e18}, 293.75888678330369),
        ({"T_mr": -272.0, "k": 1.029e20}, 293.36031668128965),
        ({"T_mr": -272.0, "k": 1.613e18}, 293.36031668128965),
    ],
    ids=["k=1.66e18", "T_mr=-272, k=1.029e20", "T_mr=-272, k=1.613e18"],
)
def test_a_conductance_far_above_the_storage_still_finds_every_surface_root(inputs, root):
    """With ``k = 1.66e18`` W/mK the body-to-surface conductance ``A*K_cond`` is 1.06e21 W/K, and one float64 spacing of
    the body temperature times it is 6e7 W.  The conduction heat was ``A*K_cond*(T_hb - T_hs)`` of the rounded body
    temperature: that noise made the residual negative at both ends of the first bracket, and the run was rejected
    although the surface root is at 293.7588867833 K.  With room surfaces at -272 C, ``k = 1.029e20`` was rejected the
    same way and ``k = 1.613e18`` stored a first step at 4.53 K, which is not a root (``Q_st = -450247`` W, ``Q_cond =
    0``), and was rejected in step 2.  The conduction heat is now evaluated with the body temperature eliminated:
    every step's first surface root matches the 80-digit Decimal bisection, each run reaches steady state, and each
    stored step closes the body balance to the storage sensitivity ``C*V/dt * ulp(T_hb)`` plus a few roundings of its
    terms."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    heater.system_update()
    assert heater.T_hs_list[0] == pytest.approx(root, rel=0, abs=1e-12)
    storage = heater.C * heater.V / heater.dt
    eps = 2.0**-52
    for q_st, q_cond, body in zip(heater.Q_st_list, heater.Q_cond_list, heater.T_hb_list, strict=True):
        roundings = eps * (heater.E_heater + abs(q_st) + abs(q_cond))
        assert abs(heater.E_heater - q_st - q_cond) <= 3 * (storage * math.ulp(body) + roundings)


def test_the_conduction_heat_is_finite_where_the_body_balance_is():
    """``a*w`` with ``w = b/(a + b)`` is never larger than ``a`` or ``b``, so the conduction heat is evaluated without
    forming ``a*b``: with ``a = b = 5e307`` W/K (2.5e615 W2/K2) and storage and conduction terms of 5e307 W, half of
    a 1e8 W input reaches the surface.  The body temperature itself rounds to the 1 K it started from, and the old
    ``b*(T_hb - T_hs)`` gave 0 W."""
    heater = ElectricHeater()
    heater.E_heater, heater.A, heater.h_cp, heater.T_a_room_K = 1e8, 1.0, 0.0, 293.15
    terms = heater._surface_balance(1.0, 5e307, 5e307, 1.0, lambda T_hs: 0.0)
    assert terms[3] == 1.0
    assert terms[4] == 0.5e8
    assert terms[-1] == terms[4]


def _first_surface_root(heater: ElectricHeater) -> tuple[float, float]:
    """First surface temperature and conduction heat of a step from an 80-digit Decimal bisection of its balance.

    The balance is ``a*b/(a + b) * (E/a + T_old - T) + rad*(T_mr**4 - T**4) - A*h*(T - T_a_room)`` with the model's
    float64 ``a = C*V/dt``, ``b = A*K_cond``, ``rad`` and the coefficient of the step taken as exact: the conduction
    heat with the body temperature eliminated, written so that no term needs 300 digits."""
    from decimal import Decimal, localcontext

    from enex_analysis.tmhp.constants import sigma

    with localcontext() as context:
        context.prec = 80
        a = Decimal(heater.C * heater.V / heater.dt)
        b = Decimal(heater.A * heater.K_cond)
        rad = Decimal(heater.A * heater.epsilon_hs * heater.epsilon_rs * sigma)
        old, wall, air = Decimal(heater.T_init_K), Decimal(heater.T_mr_K), Decimal(heater.T_a_room_K)
        energy, convection = Decimal(heater.E_heater), Decimal(heater.A) * Decimal(heater.h_cp)
        conductance = a * b / (a + b)

        def conduction(t):
            return conductance * (energy / a + old - t)

        def residual(t):
            return conduction(t) + rad * (wall**4 - t**4) - convection * (t - air)

        low, high = Decimal(1), Decimal(1000)
        assert residual(low) > 0 > residual(high)
        for _ in range(300):
            mid = (low + high) / 2
            if residual(mid) > 0:
                low = mid
            else:
                high = mid
        return float(low), float(conduction(low))


@pytest.mark.parametrize(
    ("inputs", "root"),
    [
        ({"dt": 1e-301, "k": 1e-22, "epsilon_hs": 1e-22}, 293.0813660953937),
        ({"dt": 1e-301, "k": 1e-22, "epsilon_hs": 0.0}, 293.15),
        ({"dt": 1e-301, "k": 1e-22, "epsilon_hs": 1e-22, "E_heater": 1e306}, 299.39849394654834),
        ({"dt": 1e-301, "k": 1e-21, "epsilon_hs": 1e-21}, 293.0813660953937),
    ],
    ids=["w underflows to 0", "no radiation", "w*E_heater underflows", "w rounds to the smallest float"],
)
def test_a_conduction_ratio_below_the_smallest_float_keeps_the_conduction_heat(monkeypatch, inputs, root):
    """At ``dt = 1e-301`` s, ``k = 1e-22`` W/mK and ``epsilon_hs = 1e-22`` the storage conductance ``a = C*V/dt`` is
    1.56e305 W/K and ``b = A*K_cond`` 6.4e-20 W/K, so ``w = b/(a + b)`` (4.1e-325) rounded to 0 and took ``a*w`` and
    ``w*E_heater`` with it: the first step lost its conduction heat and stored the surface at 288.15 K with
    ``Q_cond = 0`` instead of 293.0813660953937 K and 4.39e-21 W.  Without radiation the residual was 0 at every
    trial and the lower bracket end 287.15 K was stored; with ``E_heater = 1e306`` W the surface was 288.15 K
    instead of 299.3985 K; and at ``k = epsilon_hs = 1e-21`` ``w`` rounded to the smallest float64 and put the
    surface 0.0115 K high.  ``a*w`` is now ``min(a, b)*(max(a, b)/(a + b))`` and ``w*E_heater`` the scaled
    ``b*E_heater/(a + b)`` when ``w`` is below the smallest normal float.  These runs do not reach steady state;
    the step limit is set to 1 so that the first step is the whole history, and its sample is compared with the
    80-digit bisection."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_MAX_STEPS", 1)
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(RuntimeError, match="did not reach steady state within 1 steps"):
        heater.system_update()
    assert len(heater.time) == 1
    expected_root, expected_heat = _first_surface_root(heater)
    assert expected_root == pytest.approx(root, rel=0, abs=1e-12)
    assert heater.T_hs_list[0] == pytest.approx(expected_root, rel=0, abs=1e-12)
    if inputs["epsilon_hs"]:
        assert expected_heat > 0.0
        assert heater.Q_cond_list[0] == pytest.approx(expected_heat, rel=1e-9, abs=0)
    if inputs == {"dt": 1e-301, "k": 1e-22, "epsilon_hs": 1e-22}:
        assert heater.Q_cond_list[0] == pytest.approx(4.39257e-21, rel=1e-5, abs=0)


@pytest.mark.parametrize(
    ("a", "b", "energy"),
    [
        (1.56e305, 6.4e-20, 1000.0),
        (1.56e305, 6.4e-20, 1e306),
        (4.0, 4e-318, 1e300),
        (3e-10, 7e-321, 1e300),
        (3e-10, 7e-321, 12345.678),
        (2.0, 3.0, 10.0),
    ],
    ids=[
        "w and w*E_heater underflow",
        "w underflows, w*E_heater does not",
        "w subnormal",
        "E_heater/(a + b) overflows",
        "b*E_heater underflows",
        "ordinary",
    ],
)
def test_the_conduction_terms_keep_their_size_when_the_ratio_is_subnormal(a, b, energy):
    """``w*E_heater`` with ``w`` below the smallest normal float is the exact value of ``b*E_heater/(a + b)`` rounded
    once, so it underflows or overflows only with its value: neither ``b*E_heater`` nor
    ``E_heater/(a + b)`` alone has that property (the fourth case divides 1e300 W by 3e-10 W/K, and in the fifth
    ``b*E_heater`` is 8.6e-317 W, a subnormal, of a 2.9e-307 W share).  ``a*w`` is ``min(a,
    b)`` times ``max(a, b)/(a + b)``, a factor in [0.5, 1].  At a trial surface equal to ``T_hb_old`` the conduction
    heat is ``w*E_heater`` alone, 1 K below it ``w*E_heater + a*w``; both are compared with 60-digit values (a
    subnormal result to its own spacing)."""
    from decimal import Decimal, localcontext

    heater = ElectricHeater()
    heater.E_heater, heater.A, heater.h_cp, heater.T_a_room_K = energy, 1.0, 0.0, 293.15
    with localcontext() as context:
        context.prec = 60
        exact_a, exact_b, exact_e = Decimal(a), Decimal(b), Decimal(energy)
        share = exact_b * exact_e / (exact_a + exact_b)
        conductance = exact_a * exact_b / (exact_a + exact_b)
        expected_at_old, expected_below = float(share), float(share + conductance)
    at_old = heater._surface_balance(300.0, a, b, 300.0, lambda T_hs: 0.0)[4]
    below = heater._surface_balance(299.0, a, b, 300.0, lambda T_hs: 0.0)[4]
    assert at_old == pytest.approx(expected_at_old, rel=2e-15, abs=1e-323)
    assert below == pytest.approx(expected_below, rel=2e-15, abs=1e-323)


def test_a_bracket_whose_residual_is_negative_at_both_ends_is_named_before_brent(monkeypatch):
    """The conduction heat used to be ``A*K_cond*(T_hb - T_hs)`` of the rounded body temperature, and with a large
    conductance (``k = 1.66e18`` W/mK, or ``k = 1.029e20`` with room surfaces at -272 C) its noise made the residual
    negative at both ends of a bracket that does enclose the root.  Evaluated with the body temperature eliminated,
    those inputs solve, and no other input was found whose residual is negative at both ends: above 2 K the lower end
    is 1 K below the coldest of body, room air and room surfaces, below 2 K half of it, and every heat flow into the
    surface is non-negative there.  The check is run here with the residual forced down by 1 MW, which SciPy used to
    report only as ``f(a) and f(b) must have different signs``.  The message names the step, both ends and both
    residuals without claiming that there is no root, and no sample is kept."""
    heater = ElectricHeater()
    surface_balance = heater._surface_balance

    def shifted(*args):
        terms = surface_balance(*args)
        return (*terms[:-1], terms[-1] - 1e6)

    monkeypatch.setattr(heater, "_surface_balance", shifted)
    with pytest.raises(ValueError) as raised:
        heater.system_update()
    message = str(raised.value)
    assert message.startswith(
        "ElectricHeater: the surface balance residual is negative at both ends of its bracket in step 1, from the "
        "initial state T_init = 20.0 °C = 293.15 K: -"
    ), message
    assert re.search(
        r" W at the lower end 287\.15 K and -[0-9.e+]+ W at the upper end 294\.15 K, so Brent's method has no sign "
        r"change to start from$",
        message,
    )
    assert "no root" not in message
    assert "different signs" not in message
    _assert_complete_samples(heater, 0)


def test_only_step_1_is_said_to_start_from_the_initial_state():
    heater = ElectricHeater()
    heater.T_init = 20.0
    assert heater._step_origin(1, 293.15) == "in step 1, from the initial state T_init = 20.0 °C = 293.15 K"
    assert heater._step_origin(2, 300.5) == "in step 2, from the body at 300.5 K"


def test_a_steady_test_whose_balance_is_not_finite_is_named_after_the_completed_step(monkeypatch):
    """The coefficient at the surface just reached enters only the steady test of that step: a finite but huge one
    (1.7e308 W/m2K, times the area 1.6 m2) made its convection heat inf and the test compared ``abs(-inf)``."""
    import enex_analysis.components.electric_heater as module

    calls = []

    def correlation(t_s, t_air, height):
        calls.append(t_s)
        return 1.7e308 if len(calls) == 2 else 3.0

    monkeypatch.setattr(module, "calc_h_vertical_plate", correlation)
    heater = ElectricHeater()
    with pytest.raises(
        ValueError, match=re.escape("the convection heat A*h * (T_hs - T_a_room) = 1.6 m2 * 1.7e+308 W/m2K")
    ) as raised:
        heater.system_update()
    assert "in the steady surface test after step 1, at the surface temperature " in str(raised.value)
    _assert_complete_samples(heater, 1)


# --- the stored sample and the run-level ratio ---------------------------------------------------------


@pytest.mark.parametrize(
    ("inputs", "named", "step", "kept"),
    [
        (
            # C*V = 3.1e307 J/K times a 55.5 K change overflows before the division by dt = 1e307 s; the storage
            # power is 346.42 W (the same inputs with c and dt scaled down by 1e301 store 346.4236114696898 W).
            {"c": 1e304, "D": 1.0, "dt": 1e307},
            "Q_st = C*V * (T_hb - T_hb_old) / dt = inf",
            "in step 1, from the initial state T_init = 20.0 °C = 293.15 K (body 348.6666044021941 K",
            0,
        ),
        (
            # The gross radiation of a 2e306 m wide plate: 1.8e299 W/K4 times (293.26 K)**4 - (273.15 K)**4.
            {"W": 2e306, "E_heater": 2e306, "T_mr": 20.0, "k": 1e-4, "c": 0.01, "dt": 3600.0},
            "Q_rad_hs = A*eps_hs*eps_rs*sigma * (T_hs**4 - T0**4) = inf",
            "in step 1, from the initial state T_init = 20.0 °C = 293.15 K (body 308.8628995396908 K",
            0,
        ),
        (
            # The surface warms over four steps until rad*T_hs**4 (rad = 2e298 W/K4) passes 1.8e308 W at 308.9 K.
            {
                "W": 2.18e305,
                "T0": -270.0,
                "T_mr": 34.0,
                "T_a_room": 34.0,
                "T_init": 34.0,
                "E_heater": 6e306,
                "c": 0.0437,
                "D": 0.005,
                "k": 1.06e-3,
                "dt": 1.0,
            },
            "Q_rad_hs = A*eps_hs*eps_rs*sigma * (T_hs**4 - T0**4) = inf",
            "in step 5, from the body at 340.7604048567331 K (body 343.65306066525596 K",
            4,
        ),
    ],
    ids=["storage power", "gross radiation", "gross radiation at step 5"],
)
def test_a_step_whose_stored_value_is_not_finite_is_rejected_and_not_stored(inputs, named, step, kept):
    """These runs used to succeed with infinite rates in the history (``Q_st``, ``X_st`` and ``X_c_hb`` of the first
    step; both gross radiations) and, for the wide plate, ``X_eff = nan``.  The step is rejected by name and leaves the
    model as it was: no value of it is stored."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match=re.escape(named)) as raised:
        heater.system_update()
    message = str(raised.value)
    assert f"is not a finite float64 {step}" in message
    assert "so the step's sample is not stored" in message
    _assert_complete_samples(heater, kept)
    assert not hasattr(heater, "X_eff")
    if kept:
        assert heater.T_hs == heater.T_hs_list[-1] and heater.T_hb == heater.T_hb_list[-1]
        assert heater.Q_rad_hs == heater.Q_rad_hs_list[-1]
    else:
        assert heater.T_hb == heater.T_hs == heater.T_init_K
        assert not hasattr(heater, "Q_st")


# Every value a step stores, in the order the step computes them.
_FIELDS = [
    "time",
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
]


def _last_sample(heater):
    return {name: (heater.time if name == "time" else getattr(heater, f"{name}_list"))[-1] for name in _FIELDS}


def test_every_stored_history_is_a_checked_sample_field():
    """A history added later must be added to the checked sample as well."""
    heater = ElectricHeater()
    heater.dt = 3600.0
    heater.system_update()
    from enex_analysis.components.electric_heater import _SAMPLE_FORMULAS

    histories = {name.removesuffix("_list") for name in vars(heater) if name.endswith("_list")} | {"time"}
    assert histories == set(_FIELDS) == set(_SAMPLE_FORMULAS)
    assert list(_SAMPLE_FORMULAS) == _FIELDS


def test_every_result_of_a_run_is_removed_by_the_next_run():
    """A result added later must be cleared by a new run as well, or a failed run would keep it."""
    from enex_analysis.components.electric_heater import _RUN_OUTPUTS

    heater = ElectricHeater()
    heater.system_update()
    assert set(vars(heater)) - set(ElectricHeater._SCALAR_INPUTS) == set(_RUN_OUTPUTS)


@pytest.mark.parametrize(
    ("change", "kept"),
    [
        ({"c": 1e304, "D": 1.0, "dt": 1e307}, 0),  # fails in the march, at the sample of step 1
        ({"k": -1.0}, None),  # fails before the march
    ],
    ids=["in the march", "before the march"],
)
def test_a_failed_run_keeps_nothing_of_an_earlier_successful_run(change, kept):
    """A second run that fails used to keep the X_eff and the balances of the first beside its own histories."""
    heater = ElectricHeater()
    heater.system_update()
    assert math.isfinite(heater.X_eff)
    for name, value in change.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError):
        heater.system_update()
    for name in ("X_eff", "energy_balance", "entropy_balance", "exergy_balance", "Q_st", "X_c_hs"):
        assert not hasattr(heater, name), name
    if kept is None:
        assert not hasattr(heater, "time")
        assert not hasattr(heater, "h_cp")
    else:
        _assert_complete_samples(heater, kept)
        # The coefficient the failed step used is this run's: that of the initial surface, not the first run's last.
        assert heater.h_cp == heater._convection_coefficient(heater.T_init_K, 0)


@pytest.mark.parametrize("field", _FIELDS)
@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_each_stored_value_of_a_step_is_checked_by_name(field, value):
    """Every value a step stores is checked before the sample is appended, and the message names it."""
    from enex_analysis.components.electric_heater import _SAMPLE_FORMULAS

    heater = ElectricHeater()
    heater.dt = 3600.0
    heater.system_update()
    sample = _last_sample(heater) | {field: value}
    lengths = {name: len(values) for name, values in _histories(heater).items()}
    with pytest.raises(ValueError, match=re.escape(f"ElectricHeater: {field} = {_SAMPLE_FORMULAS[field]} = {value!r}")):
        heater._require_finite_sample(sample, 7, 344.0)
    assert {name: len(values) for name, values in _histories(heater).items()} == lengths


_BALANCE_TERMS = [
    "the storage term C*V/dt * T_hb",
    "the conduction term A*K_cond * T_hs",
    "the body balance E_heater + C*V/dt * T_hb + A*K_cond * T_hs",
    "the body temperature (E_heater + C*V/dt * T_hb + A*K_cond * T_hs) / (C*V/dt + A*K_cond)",
    "the conduction heat w*E_heater + C*V/dt*w * (T_hb_old - T_hs) with w = A*K_cond/(C*V/dt + A*K_cond)",
    "the convection heat A*h * (T_hs - T_a_room)",
    "the net radiation A*eps_hs*eps_rs*sigma * (T_mr - T_hs)*(T_mr + T_hs)*(T_mr**2 + T_hs**2)",
    "the surface balance residual (conduction heat + net radiation - convection heat)",
]


@pytest.mark.parametrize(("position", "label"), list(enumerate(_BALANCE_TERMS)))
def test_each_term_of_the_surface_balance_is_named_when_it_is_the_first_that_is_not_finite(position, label):
    """The terms of a balance evaluation are reported in the order they are computed: the first non-finite one is
    where float64 failed, and every later term only inherits it."""
    heater = ElectricHeater()
    heater.dt = 3600.0
    heater.system_update()
    terms = [1.0] * len(_BALANCE_TERMS)
    terms[position:] = [math.inf] * (len(_BALANCE_TERMS) - position)
    with pytest.raises(ValueError, match=re.escape(f"ElectricHeater: {label} = ")) as raised:
        heater._surface_balance_failure(tuple(terms), 300.0, 1.0, 2.0, 299.0, 1e-7, 288.15, "in step 4, here")
    assert str(raised.value).count("is not a finite float64 in step 4, here, for ") == 1


def test_an_overflow_inside_the_net_radiation_is_named_as_that_term():
    """Python float powers raise OverflowError where products give inf (``T_hs**2`` above 1.3e154 K)."""
    heater = ElectricHeater()
    heater.dt = 3600.0
    heater.system_update()
    error = OverflowError((34, "Result too large"))
    terms = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, error, None)
    with pytest.raises(ValueError, match=re.escape(f"{_BALANCE_TERMS[6]} = ")) as raised:
        heater._surface_balance_failure(terms, 300.0, 1.0, 2.0, 299.0, 1e-7, 288.15, "in step 4, here")
    assert "= OverflowError ((34, 'Result too large')) is not a finite float64 in step 4, here" in str(raised.value)


def test_a_steady_run_whose_exergy_ratio_is_not_finite_is_not_a_success(monkeypatch):
    """``X_ratio_out_gross`` divides the gross outward exergy by ``E_heater`` (checked before ``X_eff``, #17).  No ordinary input was found where that alone
    overflows (the stored ``X_c_hs`` overflows first with the same sum), so the tolerances are opened to stop after
    one step of a 5e-324 W heater whose gross exergy is a few watts."""
    import enex_analysis.components.electric_heater as module

    monkeypatch.setattr(module, "_STORAGE_RTOL", math.inf)
    monkeypatch.setattr(module, "_BODY_RTOL", math.inf)
    heater = ElectricHeater()
    heater.E_heater = 5e-324
    with pytest.raises(ValueError, match=re.escape("X_ratio_out_gross = (X_rad_hs + X_conv) / X_heater = (")) as raised:
        heater.system_update()
    assert "W) / 5e-324 W = inf is not a finite float64 after the steady step 1" in str(raised.value)
    assert not hasattr(heater, "X_eff")
    assert not hasattr(heater, "X_ratio_out_gross")
    _assert_complete_samples(heater, 1)


# --- the convection correlation's range ------------------------------------------------


@pytest.mark.parametrize("step", [86400.0, 1e7])
def test_a_step_that_leaves_the_correlation_range_is_a_value_error_naming_the_step(step):
    """With ``epsilon_hs = 0`` and the surface starting at room air, the lagged coefficient of the first step is 0
    and nothing leaves the surface: one long step carried it far beyond the air property range, and a complex
    Nusselt number escaped from TMHP as ``TypeError: float() argument must be ... not 'complex'``."""
    heater = ElectricHeater()
    heater.epsilon_hs = 0.0
    heater.dt = step
    if step == 86400.0:
        heater.c, heater.D = 50.0, 0.0005
    with pytest.raises(ValueError, match=r"natural-convection correlation failed .* step 1 of dt = ") as raised:
        heater.system_update()
    assert "shorter dt" in str(raised.value)
    assert "plate height H = 0.8 m" in str(raised.value)
    # The failing coefficient belongs to the next step: the completed first sample is kept whole.
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {1}


def test_zero_emissivity_still_solves_with_a_lagged_coefficient_and_a_shorter_step():
    heater = ElectricHeater()
    heater.epsilon_hs = 0.0
    heater.c, heater.D, heater.dt = 50.0, 0.0005, 3600.0
    heater.system_update()
    assert heater.Q_rad_hs == heater.Q_rad_rs == 0.0
    assert heater.Q_conv == pytest.approx(heater.E_heater, rel=1e-5)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, -1.0, -5e-324])
def test_a_coefficient_that_is_not_finite_and_non_negative_is_a_value_error_naming_the_step(value, monkeypatch):
    """The correlation's value is checked as well as its exceptions: a NaN coefficient would reach Brent's method,
    and a finite negative one would make convection heat the surface from cooler air."""
    import enex_analysis.components.electric_heater as module

    calls = []

    def correlation(t_s, t_air, height):
        calls.append(t_s)
        return value if len(calls) == 3 else 3.0

    monkeypatch.setattr(module, "calc_h_vertical_plate", correlation)
    heater = ElectricHeater()
    with pytest.raises(
        ValueError, match=rf"correlation failed .* step 2 of dt = 10.0 s.*coefficient {re.escape(repr(value))} W/m2K"
    ):
        heater.system_update()
    assert len(heater.time) == 2


@pytest.mark.parametrize(
    ("inputs", "initial"),
    [
        ({"T_init": 1e6}, "T_init = 1000000.0 °C = 1000273.15 K, plate height H = 0.8 m"),
        ({"H": 1e150}, "T_init = 20.0 °C = 293.15 K, plate height H = 1e+150 m"),
    ],
    ids=["T_init", "H"],
)
def test_a_correlation_failure_at_the_initial_state_is_not_reported_as_a_step(inputs, initial):
    """The coefficient of ``T_init`` is evaluated before any step.  Its failure said only "T_init = 1000273.15 K"
    (no step, no ``dt``, no ``H``; ``H = 1e150`` m showed ordinary temperatures only).  It must not read as a step
    that carried the surface out of range, with the advice to shorten ``dt``."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(ValueError, match="natural-convection correlation failed at the initial state") as raised:
        heater.system_update()
    message = str(raised.value)
    assert "(step 0, before any step of dt = 10.0 s)" in message
    assert initial in message
    assert "no time step is involved yet" in message
    assert "shorter dt" not in message
    assert "reached by step" not in message
    assert heater.time == []


def test_a_step_that_fails_midway_leaves_no_partial_sample(monkeypatch):
    """The timestamp was appended before the step was solved: a failure inside the step left one more time than
    samples.  Every history now grows only when the step is complete."""
    import enex_analysis.components.electric_heater as module

    solve = module.brentq
    calls = []

    def failing_on_the_third_step(*args, **kwargs):
        calls.append(None)
        if len(calls) == 3:
            raise OverflowError("simulated")
        return solve(*args, **kwargs)

    monkeypatch.setattr(module, "brentq", failing_on_the_third_step)
    heater = ElectricHeater()
    with pytest.raises(ValueError, match="simulated"):
        heater.system_update()
    lengths = {len(getattr(heater, name)) for name in vars(heater) if name.endswith("_list")}
    assert lengths == {len(heater.time)} == {2}


# --- Python float powers that raise instead of returning inf ------------------------------------------------------


@pytest.mark.parametrize(
    "inputs",
    [{"epsilon_hs": 1e-300, "E_heater": 1e84}, {"epsilon_hs": 0.0, "E_heater": 1e84}, {"epsilon_hs": 0.0, "W": 1e-90}],
    ids=["tiny emissivity", "zero emissivity", "narrow plate"],
)
def test_a_power_that_raises_in_a_step_sample_is_named_like_an_infinite_value(inputs):
    """A nearly non-emitting surface reaches 6.41e80 K in the first step; ``T_hs**4`` raised ``OverflowError`` before
    the sample was checked, and the user got only "the inputs are beyond what float64 can represent".  The power is
    named as the value of its field, with the step and the temperatures at its end, like a product that gives inf."""
    heater = ElectricHeater()
    for name, value in inputs.items():
        setattr(heater, name, value)
    with pytest.raises(
        ValueError,
        match=re.escape("ElectricHeater: Q_rad_hs = A*eps_hs*eps_rs*sigma * (T_hs**4 - T0**4) = OverflowError ("),
    ) as raised:
        heater.system_update()
    message = str(raised.value)
    assert "is not a finite float64 in step 1, from the initial state T_init = 20.0 °C = 293.15 K (body " in message
    assert re.search(
        r"surface \d\.\d+e\+(80|89) K at the end of the step\), so the step's sample is not stored", message
    )
    assert "beyond what float64 can represent" not in message
    _assert_complete_samples(heater, 0)
    assert heater.T_hb == heater.T_hs == heater.T_init_K
    assert not hasattr(heater, "Q_rad_hs")
    assert not hasattr(heater, "X_eff")


def test_an_earlier_infinite_field_is_named_before_a_power_that_raises():
    """With a 3.2e228 J/(kg K) body and dt = 1e227 s the stored power ``Q_st`` is already inf when ``T_hs**4`` raises.
    The sample names its first non-finite field in computing order, so ``Q_st`` is reported, not the radiation."""
    heater = ElectricHeater()
    for name, value in {"epsilon_hs": 0.0, "E_heater": 1e84, "c": 3.2e228, "dt": 1e227}.items():
        setattr(heater, name, value)
    with pytest.raises(
        ValueError, match=re.escape("ElectricHeater: Q_st = C*V * (T_hb - T_hb_old) / dt = inf is not a finite float64")
    ):
        heater.system_update()
    _assert_complete_samples(heater, 0)


@pytest.mark.parametrize("name", ["T0", "T_mr"])
def test_a_room_radiation_whose_power_raises_is_named_before_the_first_step(name):
    """``Q_rad_rs`` is computed once before the march; at 1e100 °C its fourth power raised ``OverflowError`` and the
    message only listed the inputs.  It now names the value, its formula and both temperatures."""
    heater = ElectricHeater()
    setattr(heater, name, 1e100)
    with pytest.raises(
        ValueError,
        match=re.escape("ElectricHeater: Q_rad_rs = A*eps_hs*eps_rs*sigma * (T_mr**4 - T0**4) = OverflowError ("),
    ) as raised:
        heater.system_update()
    message = str(raised.value)
    assert "is not a finite float64 before the first step (room surfaces at T_mr = " in message
    assert "beyond what float64 can represent" not in message
    assert heater.time == []


# --- A failed run before the march keeps no output, whatever the previous run was ---------------------------------


@pytest.mark.parametrize("before", ["fresh", "after a run"])
def test_a_run_that_fails_at_input_conversion_keeps_no_run_output(before):
    """The clearing must precede the conversion of the inputs: a run with ``T0 = None`` raises ``TypeError`` there, and
    moving the clearing after it kept the previous ``X_eff = 0.167`` and all three balances."""
    from enex_analysis.components.electric_heater import _RUN_OUTPUTS

    heater = ElectricHeater()
    if before == "after a run":
        heater.dt = 3600.0
        heater.system_update()
        assert math.isfinite(heater.X_eff)
    heater.T0 = None
    with pytest.raises(TypeError):
        heater.system_update()
    assert [name for name in _RUN_OUTPUTS if hasattr(heater, name)] == []
