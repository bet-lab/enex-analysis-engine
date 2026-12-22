import math

import numpy as np

from enex_analysis._inputs import as_python_float
from enex_analysis.enex_engine import AirSourceHeatPump_cooling, AirSourceHeatPump_heating

OFF_DEADBAND_W = 100.0  # |load| below this is Off [W]


def _real(name, value):
    """``value`` as a Python float; any real number (NumPy scalars included) is accepted.

    A NumPy duration or date, ``bool``, ``None``, string, complex number or array raises
    :class:`TypeError`; an integer beyond ``float64`` raises :class:`ValueError`.  Both name the input.
    """
    return as_python_float(f"simulate_ashp_step: {name}", value)


def _step(value):
    """``value`` as a non-negative Python ``int``: a Python int or a NumPy integer scalar.

    The step was only unboxed, so ``(nan, 0, 20)`` gave ``Hour: nan``, ``array([2])`` gave
    ``Hour: array([3])`` and ``True`` gave hour 2.  ``bool`` and ``np.timedelta64`` (a NumPy
    integer subclass) are not steps.
    """
    # np.timedelta64 is a subclass of np.signedinteger: timedelta64(2, "ns") gave hour 3.
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"simulate_ashp_step: step must be an integer (a Python int or a NumPy integer scalar), "
            f"got {type(value).__name__} {value!r}"
        )
    if value < 0:
        raise ValueError(f"simulate_ashp_step: step must be non-negative, got {value}")
    return int(value)


def _builtin(value):
    """A NumPy scalar as the equivalent Python scalar; other values unchanged."""
    return value.item() if isinstance(value, np.generic) else value


def simulate_ashp_step(args):
    """Worker function for parallel ASHP simulation.

    Parameters
    ----------
    args : tuple
        ``(step, q_load, t0_val)``: zero-based step index (a non-negative
        Python int or NumPy integer scalar; ``bool``, floats and arrays raise
        :class:`TypeError`, a negative step :class:`ValueError`), requested load
        [W] (positive = cooling, negative = heating) and outdoor/dead-state
        temperature [°C].  ``q_load`` and ``t0_val`` may be any real number,
        NumPy scalars included; they are converted to Python ``float``.
        Anything else (a NumPy duration such as ``timedelta64(500, "ns")``
        included) raises :class:`TypeError` naming the input, and an integer
        beyond ``float64`` (``10**400``) raises :class:`ValueError` naming it.

    Returns
    -------
    dict
        Every scalar attribute of the solved model (inputs, derived
        temperatures and outputs) plus ``Hour`` (one-based),
        ``Mode`` (``"Cooling"``, ``"Heating"`` or ``"Off"``),
        ``X_Eff_percent`` and the totals ``E_tot`` (compressor plus both
        fans [W]), ``X_in_tot`` (= ``X_in``) and ``X_out_tot`` (= ``X_out``).
        Values are Python scalars, and the keys of a row depend only on its
        mode, not on the NumPy or Python type of the inputs.

    Notes
    -----
    In Cooling/Heating the model's ``Q_r_int`` is ``abs(q_load)``: the
    refrigerant-side indoor coil heat.  The net heat delivered to room air,
    including the indoor fan's heat, is reported as ``Q_a_int``.  Off
    (``abs(q_load) < 100`` W) does not evaluate the heat pump; every operating
    output in the row (power, flow, ``COP``, ``COP_sys``, exergy and the
    totals) is 0 and ``X_eff``/``X_Eff_percent`` are NaN (no exergy input, so
    no efficiency; enex-analysis-engine#17), while the inputs (``T0``, ``Q_r_max``, ``COP_ref``, ...)
    and the derived temperatures keep their values.  A failing operating point (for example
    a COP outside its physical range) returns an error row with ``Error`` and
    ``E_tot = 0``; a NaN or infinite ``q_load`` returns one whose ``Error``
    names the caller's signed value (``q_load must be finite, got -inf W``).
    That row's ``Mode`` follows the sign of an infinite load and is ``"Off"``
    for NaN, which requests no direction.
    """
    step, q_load, t0_val = args
    # NumPy scalars (np.float32, np.int64, ...) are not Python floats; normalise
    # them so the model state and the row are the same for every input type.
    step = _step(step)
    q_load = _real("q_load", q_load)
    t0_val = _real("t0_val", t0_val)

    # Identify mode and instantiate model. NaN has no sign, so its error row
    # below reports "Off"; an infinite load keeps the direction it requests.
    if math.isnan(q_load) or abs(q_load) < OFF_DEADBAND_W:
        mode = "Off"
        model = AirSourceHeatPump_cooling()  # Off state: no heat pump evaluation
        model.Q_r_int = 0
    elif q_load > 0:
        mode = "Cooling"
        model = AirSourceHeatPump_cooling()
        model.Q_r_int = abs(q_load)
    else:
        mode = "Heating"
        model = AirSourceHeatPump_heating()
        model.Q_r_int = abs(q_load)  # the heating model takes a positive magnitude

    if not math.isfinite(q_load):
        # The model only sees the magnitude: report the caller's signed request (-inf was reported as inf).
        return {
            "Hour": step + 1,
            "Mode": mode,
            "Error": f"simulate_ashp_step: q_load must be finite, got {q_load!r} W",
            "E_tot": 0,
        }

    model.T0 = t0_val

    try:
        model.system_update()
    except Exception as e:
        # In case of numerical or physical failure, return an error row
        return {"Hour": step + 1, "Mode": mode, "Error": str(e), "E_tot": 0}

    # Extract all scalar variables from the model instance, as Python scalars
    scalars = {k: _builtin(v) for k, v in vars(model).items()}
    res = {k: v for k, v in scalars.items() if isinstance(v, (int, float, str, bool))}

    res.update(
        {
            "Hour": step + 1,
            "Mode": mode,
            "X_Eff_percent": float(model.X_eff * 100),
            "E_tot": float(model.E_fan_int + model.E_cmp + model.E_fan_ext),
            "X_in_tot": float(model.X_in),
            "X_out_tot": float(model.X_out),
        }
    )

    return res
