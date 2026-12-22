"""Period exergy efficiencies of the dynamic hot-water models (enex-analysis-engine#17).

The exergy efficiency of a hot-water system is defined over a period, not at
an instant: a tank stores exergy, so at one instant the service water may
carry more exergy than the system takes in (the tank discharges) or none at
all (the tank charges).  Over a period the product and the fuels are
integrated and the change of every store enters once, by the rule of the
SPECO method (Lazzaretto and Tsatsaronis, *Energy* 31, 2006): a store whose
exergy grew is a product, one whose exergy fell is a fuel.

With ``P = Σ X_serv_net·Δt`` (service water minus all mains water fed to the
system), ``ΔB_k`` the change of store ``k`` (tank, battery) over the period,
``F_gf = Σ X_grid_fuel·Δt`` (grid electricity and fuel chemical exergy) and
``F_nat = Σ X_natural_in·Δt`` (sunlight, ground heat):

.. code-block:: text

    X_eff_sys       = (P + Σ max(ΔB_k, 0)) / (F_gf + F_nat + Σ max(-ΔB_k, 0))   (R2)
    X_eff_grid_fuel = (P + Σ max(ΔB_k, 0)) / (F_gf         + Σ max(-ΔB_k, 0))   (R1)

``X_eff_sys`` counts every exergy input, so the exergy balance bounds it by 1
(``fuel - product = losses + destruction >= 0``); a value above 1 points to a
model error.  ``X_eff_grid_fuel`` counts only the grid electricity and fuel
the system takes in, so a solar system may exceed 1.  A period with no fuel
gives NaN.  Neither has a lower bound of 0: water delivered closer to the
dead state than the mains water it replaces is a negative product, kept as it
is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

STORE_COLUMNS: dict[str, str] = {"tank": "Xst_tank [W]", "ess": "Xst_ess [W]"}
"""Store name → column of the rate of change of its stored exergy [W] (the stores a model may report)."""

REQUIRED_COLUMNS: tuple[str, ...] = ("dt [s]", "X_serv_net [W]", "X_grid_fuel [W]", "X_natural_in [W]")
"""Columns every dynamic hot-water model writes for the period efficiency."""


@dataclass(frozen=True)
class PeriodExergyEfficiency:
    """Exergy efficiencies of one period and the integrated terms behind them.

    Attributes
    ----------
    X_eff_sys : float
        Efficiency over all exergy inputs (R2) [-]; NaN when the fuel is 0.
    X_eff_grid_fuel : float
        Efficiency over grid electricity and fuel only (R1) [-]; NaN when that fuel is 0.
    duration : float
        Length of the period [s].
    product : float
        ``P``, net service exergy (service water minus mains feed) [J].
    store_change : dict[str, float]
        ``ΔB`` of each store the rows report, keyed by the store name of
        :data:`STORE_COLUMNS` (``"tank"``, ``"ess"``) [J]; 0 when it is
        below 1e-9 of the exergy that passed through the system (all rate
        columns, summed without sign): a store back at its start.
    store_gain : float
        ``Σ max(ΔB_k, 0)``, stored exergy counted as product [J].
    store_depletion : float
        ``Σ max(-ΔB_k, 0)``, stored exergy counted as fuel [J].
    grid_fuel : float
        ``F_gf``, grid electricity and fuel chemical exergy [J].
    natural : float
        ``F_nat``, exergy taken from the natural environment [J].
    """

    X_eff_sys: float
    X_eff_grid_fuel: float
    duration: float
    product: float
    store_change: dict
    store_gain: float
    store_depletion: float
    grid_fuel: float
    natural: float


def _integral(df: pd.DataFrame, column: str, dt: np.ndarray) -> float:
    """``Σ x·Δt`` of a rate column [J]; NaN in any row gives NaN (never skipped)."""
    return math.fsum(df[column].to_numpy(dtype=float) * dt)


def _ratio(numerator: float, denominator: float) -> float:
    """``numerator / denominator``, NaN for a zero or non-finite denominator."""
    if not (math.isfinite(denominator) and denominator != 0.0):
        return math.nan
    return numerator / denominator


def period_exergy_efficiency(df: pd.DataFrame) -> PeriodExergyEfficiency:
    """Exergy efficiencies of the period the rows ``df`` cover.

    Parameters
    ----------
    df : pandas.DataFrame
        Consecutive result rows of one dynamic run (step rows from
        ``analyze_dynamic``, or the piece rows ``model.pieces``), whole or a
        slice such as one day.  Each row's rates are averages over its width
        ``dt [s]``, so ``Σ x·dt`` is the period integral.

    Returns
    -------
    PeriodExergyEfficiency
        The efficiencies (see the module docstring) and the integrated terms.

    Raises
    ------
    ValueError
        If ``df`` has no rows, lacks a column of :data:`REQUIRED_COLUMNS` or
        a row width is not finite and positive.

    Examples
    --------
    >>> df = model.analyze_dynamic(...)  # doctest: +SKIP
    >>> eff = period_exergy_efficiency(df)  # doctest: +SKIP
    >>> eff.X_eff_sys, eff.X_eff_grid_fuel  # doctest: +SKIP
    """
    if df.empty:
        raise ValueError("period_exergy_efficiency needs at least one result row")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"period_exergy_efficiency needs the columns {missing}, which a dynamic hot-water model writes"
        )
    dt = df["dt [s]"].to_numpy(dtype=float)
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("every row width dt [s] must be finite and positive")

    product = _integral(df, "X_serv_net [W]", dt)
    grid_fuel = _integral(df, "X_grid_fuel [W]", dt)
    natural = _integral(df, "X_natural_in [W]", dt)
    stores = {name: col for name, col in STORE_COLUMNS.items() if col in df.columns}
    # A store back at its start (a battery emptied and filled again) sums to a rounding error, not to 0, and would
    # count as a fuel.  The error is far below the exergy that passed through the system.
    terms = df[["X_serv_net [W]", "X_grid_fuel [W]", "X_natural_in [W]", *stores.values()]].to_numpy(dtype=float)
    negligible = 1e-9 * float((np.abs(terms).sum(axis=1) * dt).sum())
    changes = {name: _integral(df, col, dt) for name, col in stores.items()}
    changes = {name: 0.0 if abs(v) < negligible else v for name, v in changes.items()}
    gain = math.fsum(max(v, 0.0) for v in changes.values())
    depletion = math.fsum(max(-v, 0.0) for v in changes.values())
    if any(math.isnan(v) for v in changes.values()):
        gain = depletion = math.nan

    numerator = product + gain
    return PeriodExergyEfficiency(
        X_eff_sys=_ratio(numerator, grid_fuel + natural + depletion),
        X_eff_grid_fuel=_ratio(numerator, grid_fuel + depletion),
        duration=math.fsum(dt),
        product=product,
        store_change=changes,
        store_gain=gain,
        store_depletion=depletion,
        grid_fuel=grid_fuel,
        natural=natural,
    )
