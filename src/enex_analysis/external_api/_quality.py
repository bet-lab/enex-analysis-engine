"""Shared input-quality helpers for the external-data loaders.

The loaders measure how much of a series is missing *before* anything is
filled, bound how far a gap may be bridged, and report which values were
reconstructed so a caller can exclude them.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

MOSTLY_MISSING_THRESHOLD = 0.5
DEFAULT_MAX_GAP_HOURS = 3.0


def cache_token(value: float) -> str:
    """Return a file-name-safe, lossless text form of a number for cache keys.

    Uses ``repr(float(value))``, which round-trips every double: two different
    values never share a token, and ``5`` and ``5.0`` do. Pure function.
    """
    return repr(float(value))


def missing_fraction(series: pd.Series) -> float:
    """Return the fraction of entries of ``series`` that are NaN.

    An empty series counts as fully missing (``1.0``). Pure function.
    """
    if len(series) == 0:
        return 1.0
    return float(series.isna().mean())


def warn_if_mostly_missing(fraction: float, label: str, threshold: float = MOSTLY_MISSING_THRESHOLD) -> None:
    """Emit a ``UserWarning`` when ``fraction`` exceeds ``threshold``.

    Call this with the fraction measured on the raw readings, before any
    filling, so the warning is reachable whenever the data are poor.

    Effects
    -------
    Calls ``warnings.warn`` once with the percentage and ``label``.
    """
    if fraction > threshold:
        warnings.warn(
            f"{label}: {fraction:.1%} of the readings are missing before filling (threshold {threshold:.0%}); "
            "check data quality.",
            UserWarning,
            stacklevel=3,
        )


def interpolate_limited(series: pd.Series, max_gap_hours: float) -> tuple[pd.Series, pd.Series]:
    """Linearly interpolate short interior gaps of a time-indexed series.

    A run of missing values is filled only when the two observed values that
    bracket it are at most ``max_gap_hours`` apart in time. Longer gaps, and
    missing values before the first or after the last observation, stay NaN;
    nothing is extrapolated or copied across a long gap.

    Parameters
    ----------
    series:
        Floating-point series with a sorted ``DatetimeIndex`` without
        duplicates.
    max_gap_hours:
        Largest allowed time between the two observations bracketing a gap.

    Returns
    -------
    (values, filled)
        ``values`` is a copy of ``series`` with the bridgeable gaps filled;
        ``filled`` is a boolean series, ``True`` where a value was
        reconstructed.

    Raises
    ------
    ValueError
        If ``max_gap_hours`` is negative.
    """
    if max_gap_hours < 0:
        raise ValueError("max_gap_hours must be non-negative")
    values = series.astype(float).copy()
    filled = pd.Series(False, index=values.index)
    missing = values.isna().to_numpy()
    if not missing.any() or missing.all():
        return values, filled

    # Elapsed hours from the first stamp, computed through Timedelta arithmetic so
    # the result does not depend on the index resolution (ns, us, ms or s):
    # ``DatetimeIndex.asi8`` counts in the index's own unit, not always ns.
    index = pd.DatetimeIndex(values.index)
    stamps = np.asarray((index - index[0]) / pd.Timedelta(hours=1), dtype=float)
    observed_t = stamps[~missing]
    observed_v = values.to_numpy()[~missing]
    gap_t = stamps[missing]
    right = np.searchsorted(observed_t, gap_t)
    inside = (right > 0) & (right < len(observed_t))
    span_h = np.full(gap_t.shape, np.inf)
    span_h[inside] = observed_t[right[inside]] - observed_t[right[inside] - 1]
    bridge = inside & (span_h <= max_gap_hours)

    reconstructed = np.interp(gap_t, observed_t, observed_v)
    positions = np.flatnonzero(missing)[bridge]
    values.iloc[positions] = reconstructed[bridge]
    filled.iloc[positions] = True
    return values, filled
