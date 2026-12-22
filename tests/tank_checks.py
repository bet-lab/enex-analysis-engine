"""Physics contract checks shared by the dynamic hot-water tank tests.

Every check reconstructs a balance only from the reported result columns and
the model's declared tank properties, so a passing check means the published
row is internally consistent, not merely that the solver closed its own
residual.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from enex_analysis.tmhp.constants import c_w, rho_w

RHO_C = rho_w * c_w

#: A float numpy array (numpy is not followed by the CI type check, so it is typed as Any).
Array = Any


def k(series: pd.Series) -> Array:
    """Return a column in °C as an absolute-temperature array in K."""
    return series.to_numpy(dtype=float) + 273.15


def capacitance(model, level: np.ndarray) -> Array:
    """Total tank heat capacity [J/K] at the given fill levels.

    Precondition: the model exposes ``C_tank_wall`` [J/K] and ``V_tank_full`` [m³].
    Result: ``C_wall + ρ c V_full · level`` for each level.
    """
    return model.C_tank_wall + RHO_C * model.V_tank_full * level


def flow(df: pd.DataFrame, name: str) -> Array:
    """Volumetric flow column [m³/s] as an array.

    A missing column fails the check (``KeyError``) and NaN values are kept,
    so a model that stops reporting a flow, or reports NaN, cannot pass a
    balance as if the flow were zero.
    """
    if name not in df.columns:
        raise KeyError(f"result column {name!r} is missing")
    return df[name].to_numpy(dtype=float)


def mass_residual(df: pd.DataFrame, model) -> Array:
    """Per-step tank mass residual [m³] from reported levels, flows and dt.

    Result: ``ΔV_stored − (V̇_in − V̇_out)·dt`` for each row; zero for a closed balance.
    """
    dt = df["dt [s]"].to_numpy(dtype=float)
    stored = (df["tank_level [-]"] - df["tank_level_start [-]"]).to_numpy(dtype=float) * model.V_tank_full
    return stored - (flow(df, "dV_tank_w_in [m3/s]") - flow(df, "dV_tank_w_out [m3/s]")) * dt


def energy_residual(df: pd.DataFrame, model, source_col: str) -> Array:
    """Per-step first-law residual [J] of the tank control volume.

    Preconditions: rows carry start and end tank states, flows, the effective
    makeup inlet temperature, the outlet temperature ``T_tank_w_out`` (the
    end state for one piece, the flow-weighted mean over the pieces of a
    split step), loss, subsystem heat and the heat-source column
    ``source_col`` [W] delivered to the water.
    Result: ``U_end − U_start − dt·(Q_source + Q_sub + H_in − H_out − Q_loss)``
    with ``U = C(level)·T`` and enthalpy flows ``ρ c V̇ T``.
    """
    dt = df["dt [s]"].to_numpy(dtype=float)
    T1 = k(df["T_tank_w [°C]"])
    T0 = k(df["T_tank_w_start [°C]"])
    U1 = capacitance(model, df["tank_level [-]"].to_numpy(dtype=float)) * T1
    U0 = capacitance(model, df["tank_level_start [-]"].to_numpy(dtype=float)) * T0
    h_in = RHO_C * flow(df, "dV_tank_w_in [m3/s]") * k(df["T_tank_w_in [°C]"])
    h_out = RHO_C * flow(df, "dV_tank_w_out [m3/s]") * k(df["T_tank_w_out [°C]"])
    q = (
        df[source_col].to_numpy(dtype=float)
        + df["Q_sub_tank [W]"].to_numpy(dtype=float)
        - df["Q_tank_loss [W]"].to_numpy(dtype=float)
    )
    return U1 - U0 - dt * (q + h_in - h_out)


def valve_residuals(df: pd.DataFrame) -> tuple[Array, Array]:
    """Mixing-valve mass [m³/s] and enthalpy [W] residuals from reported columns.

    The hot port carries tank water at ``T_tank_w_out``.  Rows without
    service flow contribute zero to both residuals.
    """
    hot = flow(df, "dV_tank_w_out [m3/s]")
    cold = flow(df, "dV_mix_sup_w_in [m3/s]")
    mixed = flow(df, "dV_mix_w_out [m3/s]")
    t_mix = np.where(mixed > 0, k(df["T_mix_w_out [°C]"].fillna(0.0)), 0.0)
    mass = hot + cold - mixed
    energy = RHO_C * (hot * k(df["T_tank_w_out [°C]"]) + cold * k(df["T_sup_w [°C]"]) - mixed * t_mix)
    return mass, energy


def specific_exergy(T_K: np.ndarray, T0_K: np.ndarray) -> Array:
    """Specific thermal exergy per unit heat capacity [K]: ``T − T0 − T0 ln(T/T0)``."""
    return T_K - T0_K - T0_K * np.log(T_K / T0_K)


def stored_exergy_rate(df: pd.DataFrame, model) -> Array:
    """Exact stored-exergy rate [W] from start and end inventories at the row's dead state."""
    T0 = k(df["T0 [°C]"])
    dt = df["dt [s]"].to_numpy(dtype=float)
    B1 = capacitance(model, df["tank_level [-]"].to_numpy(dtype=float)) * specific_exergy(k(df["T_tank_w [°C]"]), T0)
    B0 = capacitance(model, df["tank_level_start [-]"].to_numpy(dtype=float)) * specific_exergy(
        k(df["T_tank_w_start [°C]"]), T0
    )
    return (B1 - B0) / dt


#: Site of the solar tests: Seoul, Korea Standard Time.  Imported lazily by the tests that need it.
SITE_ARGS: tuple[float, float, float] = (37.57, 126.98, 9.0)

#: Seoul's coordinates on a clock 12 h behind Korea Standard Time (UTC−3).  A run on this clock
#: starts at local midnight (the rule for ``start_time``) at the instant of noon KST, so the sun
#: stands where it stands at noon in Seoul: short runs of constant irradiance use it.
NOON_SUN_SITE_ARGS: tuple[float, float, float] = (37.57, 126.98, -3.0)

#: Start date of the solar tests: local midnight of the June solstice.
MIDNIGHT = "2026-06-21 00:00"


def solar_clock(start_time: str = MIDNIGHT, site_args: tuple[float, float, float] = SITE_ARGS) -> dict:
    """``site`` and ``start_time`` keyword arguments of a model that evaluates a collector or PV array.

    The default starts the run at local midnight (KST) of the June solstice,
    so an irradiance profile that counts its hour of day from second 0
    matches the sun.  ``start_time`` must be local standard midnight.
    """
    from enex_analysis.solar_site import Site

    return {"site": Site(*site_args), "start_time": start_time}


def noon_sun_clock() -> dict:
    """``site`` and ``start_time`` of a short run of constant irradiance: midnight on the noon-sun clock.

    The run starts at local midnight of :data:`NOON_SUN_SITE_ARGS`, the
    instant of noon KST in Seoul, so the sun is up for hours from second 0
    and every hour-of-day schedule counts from that midnight
    (``test_solar_controls.py::test_the_noon_sun_clock_is_the_noon_sun_of_seoul``).
    """
    return solar_clock(MIDNIGHT, NOON_SUN_SITE_ARGS)


def iso9806_outlet_K(stc: Any, S: float, T_in_K: float, T0_K: float, dV: float) -> float:
    """Collector outlet [K] from the ISO 9806 balance at the flow ``dV`` [m³/s], solved in closed form.

    The steady balance of the collector with absorbed irradiance ``S``
    [W/m²] (``η0 (K_b G_b + K_d G_d)``) and mean fluid temperature
    ``T_m = (T_in + T_out)/2`` is

        ρ c V̇ (T_out − T_in) = A [S − a1 y − a2 y|y|],   y = T_m − T0.

    With ``T_out = 2 (T0 + y) − T_in`` it becomes
    ``a2 y|y| + b y − c = 0`` with ``b = 2 ρ c V̇ / A + a1`` and
    ``c = S + 2 ρ c V̇ (T_in − T0) / A``, whose root has the sign of ``c``:
    the positive root of ``a2 y² + b y − c`` for ``c ≥ 0``, the negative root
    of ``a2 y² − b y + c`` otherwise (``y = c / b`` without ``a2``).
    """
    A, a1, a2 = float(stc.A_stc), float(stc.a1_stc), float(stc.a2_stc)
    G = RHO_C * dV
    b = 2.0 * G / A + a1
    c = S + 2.0 * G * (T_in_K - T0_K) / A
    if a2 == 0.0:
        y = c / b
    elif c >= 0.0:
        y = (-b + float(np.sqrt(b * b + 4.0 * a2 * c))) / (2.0 * a2)
    else:
        y = (b - float(np.sqrt(b * b - 4.0 * a2 * c))) / (2.0 * a2)
    return float(2.0 * (T0_K + y) - T_in_K)
