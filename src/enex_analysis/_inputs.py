"""Conversion of scalar model inputs to Python ``float``."""

import numbers

import numpy as np


def as_python_floats(model: object, names: tuple[str, ...]) -> None:
    """Replace the attributes ``names`` of ``model`` by the Python ``float`` of equal value.

    NumPy scalars keep their narrow type through arithmetic with Python floats
    (``np.float32(1000) + 0.5`` is a float32), and mixed ``np.float32`` and
    ``np.float64`` inputs round differently, so the same physical input could
    give different results, or a different branch, depending on its type.
    Every real number is accepted (``int``, ``float``, ``Fraction``, NumPy
    integers and floats); ``bool``, ``None``, strings, complex numbers and
    arrays raise :class:`TypeError` naming the attribute.  Nothing is changed
    when any attribute is rejected.
    """
    values = {}
    for name in names:
        value = getattr(model, name)
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
            raise TypeError(f"{type(model).__name__}.{name} must be a real number, got {type(value).__name__} {value!r}")
        values[name] = float(value)
    for name, value in values.items():
        setattr(model, name, value)
