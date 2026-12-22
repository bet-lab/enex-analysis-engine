"""Conversion of scalar model inputs to Python ``float``."""

import math
import numbers

import numpy as np


def as_python_float(name: str, value: object) -> float:
    """``value`` as a Python ``float``; the function-argument form of :func:`as_python_floats`.

    Every real number is accepted; ``bool``, ``None``, strings, complex numbers,
    arrays and NumPy durations and dates raise :class:`TypeError` naming ``name``.
    ``np.timedelta64`` is registered as an integer, so ``numbers.Real`` accepts it, and
    its conversion returned the raw tick count (``timedelta64(500, "ns")`` ran as 500 s)
    or failed without the input name; a duration is not a number of any unit.  An
    integer or fraction too large for ``float64`` raises :class:`ValueError` naming
    ``name`` (``float(10**400)`` is an ``OverflowError``).  Evaluating a fitted
    polynomial with a NumPy ``float16`` argument overflows or loses digits
    (``np.float16(0.001)`` gave NaN pump efficiency), so functions that take a
    scalar operand convert it here first.
    """
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(
            f"{name} must be a real number, got {type(value).__name__} {value!r}: "
            "a duration or date is not a number; convert it to a number of seconds first"
        )
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__} {value!r}")
    try:
        return float(value)
    except OverflowError as error:
        raise ValueError(
            f"{name} is too large to represent as a float64: a value of type {type(value).__name__} "
            "above 1.8e308 in magnitude"
        ) from error


def as_float64(name: str, value: object) -> "float | np.ndarray":
    """A real scalar as a Python ``float``, an array of real numbers as a float64 :class:`numpy.ndarray`.

    One input rule for functions that take a scalar or an array (fan and pump curves):

    * a scalar must be a real number, as in :func:`as_python_float` (``bool``, ``None``,
      strings, complex numbers and NumPy durations raise :class:`TypeError`; a number beyond
      ``float64`` raises :class:`ValueError`);
    * a NumPy array (zero-dimensional and empty ones included) must have an integer or
      floating dtype, so object arrays are rejected too; its type is checked *before* it
      is widened to float64, since the cast
      ``np.asarray(x, dtype=float)`` turned ``array([True])`` into 1.0 and dropped the
      imaginary part of ``array([0.001+2j])`` with only a warning;
    * a list or tuple holds real scalars, or further lists and tuples of them, each checked with
      the scalar rule before anything is converted (``np.asarray([True, 1.5])`` is already a
      float array, so its dtype cannot tell).  An array inside a list or tuple is not a scalar
      and raises :class:`TypeError`: materialising the list as an object array unboxed
      ``[np.array([1], dtype="timedelta64[ns]")]`` into the tick count 1, which ran as 1 m3/s.
      A ragged nesting raises :class:`TypeError` as well.

    Anything else array-like (a pandas Series, for example) is converted with
    :func:`numpy.asarray` and must then have an integer or floating dtype.

    A masked array with masked entries raises :class:`ValueError`: the cast
    would read the numbers under the mask as measurements.
    """
    if np.ma.is_masked(value):
        raise ValueError(f"{name} has masked (missing) entries")
    if isinstance(value, (list, tuple)):
        tree = _real_tree(f"{name} element", value)
        try:
            return np.array(tree, dtype=np.float64)
        except ValueError as error:  # nested lists of Python floats fail here only by their shape
            raise TypeError(f"{name} must be a rectangular nesting of lists of real numbers: {error}") from error
    if not isinstance(value, np.ndarray) and np.ndim(value) == 0:
        return as_python_float(name, value)
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must hold real numbers (integer or float dtype), got an array of dtype {array.dtype}")
    return array.astype(np.float64)


def _real_tree(name: str, value: object) -> "float | list":
    """``value`` with every list or tuple kept as a list and every leaf converted by :func:`as_python_float`."""
    if isinstance(value, (list, tuple)):
        return [_real_tree(name, item) for item in value]
    return as_python_float(name, value)


def as_python_floats(model: object, names: tuple[str, ...]) -> None:
    """Replace the attributes ``names`` of ``model`` by the Python ``float`` of equal value.

    NumPy scalars keep their narrow type through arithmetic with Python floats
    (``np.float32(1000) + 0.5`` is a float32), and mixed ``np.float32`` and
    ``np.float64`` inputs round differently, so the same physical input could
    give different results, or a different branch, depending on its type.
    Every real number is accepted (``int``, ``float``, ``Fraction``, NumPy
    integers and floats); ``bool``, ``None``, strings, complex numbers and
    arrays and NumPy durations and dates raise :class:`TypeError` naming the attribute; an
    integer or fraction beyond ``float64`` raises :class:`ValueError` naming it.  Nothing
    is changed when any attribute is rejected.
    """
    values = {}
    for name in names:
        values[name] = as_python_float(f"{type(model).__name__}.{name}", getattr(model, name))
    for name, value in values.items():
        setattr(model, name, value)


def require_finite(model: object, names: tuple[str, ...]) -> None:
    """Raise :class:`ValueError` naming the first attribute of ``names`` that is NaN or infinite.

    Call it after :func:`as_python_floats`.  An infinite load or temperature
    otherwise runs through the model and returns a row of ``inf`` and ``NaN``
    values without an error: an Off row with NaN exergy for an infinite outdoor
    temperature, a Cooling row with infinite electricity and zero indoor flow
    for an infinite load.
    """
    for name in names:
        value = getattr(model, name)
        if not math.isfinite(value):
            raise ValueError(f"{type(model).__name__}.{name} must be finite, got {value!r}")
