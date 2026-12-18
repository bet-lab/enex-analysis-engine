"""Electric boiler supplied by PV + battery (ESS) through an inverter, with grid backup.

Electricity routing per piece of a step (after the tank solve of that piece,
which does not depend on it)::

    PV → charge controller → DC bus ─┬→ inverter (η_inv) → AC load (heater + subsystems)
                                     ├→ battery charge
                                     └→ dump
    battery discharge → DC bus;  grid → AC load (separate bus, not through the inverter)

``E_inv_out = η_inv · E_dc_to_inv``; the grid covers ``load − E_inv_out``.
A shortfall within :func:`grid_tolerance` of the load is round-off of the
``/η · η`` round trip and is reported as no grid import; efficiencies whose
denominator lies within that tolerance are NaN.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .dynamic_context import StepContext, TankStepState
from .electric_boiler import ElectricBoiler
from .tmhp import calc_util as cu
from .tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem

#: Destruction columns summed into ``Xc_sys_tot``.  Every one is mandatory
#: except :data:`OPTIONAL_DESTRUCTION_COLUMNS` (present only with a collector).
SYSTEM_DESTRUCTION_COLUMNS: tuple[str, ...] = (
    "Xc_tank [W]",
    "Xc_mix [W]",
    "Xc_stc [W]",
    "X_c_pv [W]",
    "X_c_ctrl [W]",
    "X_c_ess [W]",
    "X_c_inv [W]",
)
OPTIONAL_DESTRUCTION_COLUMNS: tuple[str, ...] = ("Xc_stc [W]",)

GRID_REL_TOL: float = 1e-9
"""Relative tolerance of the grid import against the AC load [-]."""


def grid_tolerance(load: Any) -> Any:
    """Grid-import tolerance [W]: ``GRID_REL_TOL · max(load, 1 W)``."""
    return GRID_REL_TOL * np.maximum(load, 1.0)


class EB_PV_ESS(ElectricBoiler):
    """``ElectricBoiler`` whose electric load is served by PV, a battery and the grid.

    Parameters
    ----------
    pv : PhotovoltaicSystem
        TMHP PV + charge-controller model.
    ess : EnergyStorageSystem, optional
        Battery; by default a TMHP battery starting at its minimum state of
        charge.  Its ``SOC_init`` must lie in ``[SOC_min, SOC_max]``; the state
        of charge is reset to ``SOC_init`` at the start of every run.
    eta_inv : float
        Inverter efficiency in (0, 1].
    T_inv_K : float
        Inverter loss temperature [K]; finite and above 0 K.
    **kwargs
        :class:`ElectricBoiler` parameters.

    Raises
    ------
    TypeError
        If ``pv`` is not a ``PhotovoltaicSystem``.
    ValueError
        For an infeasible initial state of charge, inverter efficiency or
        inverter temperature.

    Notes
    -----
    The routing runs once per piece of a step (pieces only differ when a
    schedule changes within the step): the battery is charged or discharged
    for each piece's width and ``SOC_ess`` of a step row is its end state.
    A steady snapshot (``analyze_steady``) carries no PV or battery state, so
    :meth:`postprocess_exergy` rejects it.
    """

    _progress_desc = "EB_PV_ESS Simulating"
    _AUGMENT_COLUMNS = (
        "I_sol_pv [W/m2]",
        "T_pv [°C]",
        "E_pv_out [W]",
        "E_ctrl_out [W]",
        "X_sol [W]",
        "X_pv_out [W]",
        "X_ctrl_out [W]",
        "X_c_pv [W]",
        "X_c_ctrl [W]",
        "X_l_pv [W]",
        "X_l_ctrl [W]",
        "E_ess_chg [W]",
        "E_ess_dis [W]",
        "SOC_ess [-]",
        "X_c_ess [W]",
        "X_l_ess [W]",
        "E_dc_to_inv [W]",
        "E_inv_out [W]",
        "E_grid_import [W]",
        "E_dump [W]",
        "X_c_inv [W]",
        "X_l_inv [W]",
    )
    _LEDGER_COLUMNS = (
        *ElectricBoiler._LEDGER_COLUMNS,
        "X_tot_sys [W]",
        "Xc_sys_tot [W]",
        "cop_grid [-]",
        "ex_eff_sys [-]",
    )
    _AGGREGATION = {"SOC_ess [-]": "last"}  # noqa: RUF012 - read-only class constant
    _RATIO_COLUMNS = (*ElectricBoiler._RATIO_COLUMNS, "cop_grid [-]", "ex_eff_sys [-]")
    _STEP_TOTAL_COLUMNS = ("X_tot_sys [W]", "Xc_sys_tot [W]")
    _INPUT_COLUMNS = (
        *ElectricBoiler._INPUT_COLUMNS,
        "E_tot [W]",
        "X_sol [W]",
        "E_grid_import [W]",
        "X_c_pv [W]",
        "X_c_ctrl [W]",
        "X_c_ess [W]",
        "X_c_inv [W]",
    )

    def __init__(
        self,
        *,
        pv: PhotovoltaicSystem,
        ess: EnergyStorageSystem | None = None,
        eta_inv: float = 0.95,
        T_inv_K: float = 313.15,
        **kwargs,
    ) -> None:
        """Validate the electrical devices and build the electric boiler."""
        if not isinstance(pv, PhotovoltaicSystem):
            raise TypeError("pv must be a PhotovoltaicSystem instance")
        if not 0 < eta_inv <= 1:
            raise ValueError(f"eta_inv must be in (0, 1], got {eta_inv}")
        if ess is None:
            ess = EnergyStorageSystem(SOC_init=EnergyStorageSystem.SOC_min)
        if not ess.SOC_min <= ess.SOC_init <= ess.SOC_max:
            raise ValueError(
                f"ESS SOC_init ({ess.SOC_init}) must lie in [SOC_min, SOC_max] = [{ess.SOC_min}, {ess.SOC_max}]"
            )
        self._pv = pv
        self._ess = ess
        self._eta_inv = eta_inv
        self._T_inv_K = T_inv_K
        self.pv = pv
        super().__init__(**kwargs)

    def _validate_parameters(self) -> None:
        """Electric-boiler parameters plus inverter efficiency and initial state of charge.

        Raises
        ------
        ValueError
            For ``eta_inv`` outside (0, 1] or ``SOC_init`` outside [SOC_min, SOC_max].
        """
        super()._validate_parameters()
        if not 0 < self._eta_inv <= 1:
            raise ValueError(f"eta_inv must be in (0, 1], got {self._eta_inv}")
        ess = self._ess
        if not ess.SOC_min <= ess.SOC_init <= ess.SOC_max:
            raise ValueError(
                f"ESS SOC_init ({ess.SOC_init}) must lie in [SOC_min, SOC_max] = [{ess.SOC_min}, {ess.SOC_max}]"
            )

    def _temperatures_K(self) -> dict[str, float]:
        """Electric-boiler temperatures plus the inverter loss temperature [K]."""
        return {**super()._temperatures_K(), "T_inv_K": self._T_inv_K}

    def _steady_postprocess_blocker(self) -> str | None:
        """The PV, battery and inverter routing exists only in dynamic runs."""
        return super()._steady_postprocess_blocker() or (
            "the PV, battery and inverter routing (X_sol, E_grid_import, ...) is computed only by analyze_dynamic"
        )

    def _reset_run_state(self) -> None:
        """Restore the battery to its initial state of charge before a run."""
        self._ess.SOC_ess = self._ess.SOC_init

    def _augment_results(self, row: dict, ctx: StepContext, state: TankStepState) -> dict:
        """Route the piece's AC load (``E_tot``) through PV, battery and grid.

        Result: ``row`` with PV, battery and routing columns.  Effects: updates
        the battery state of charge (one charge or discharge call per piece,
        over the piece width ``state.dt``).
        """
        load = float(row["E_tot [W]"])
        dt = state.dt
        T0_K = ctx.T0_K
        pv_r = self._pv.calc_performance(ctx.I_DN, ctx.I_dH, T0_K)
        E_ctrl_out: float = pv_r["E_ctrl_out"]
        E_dc_req: float = load / self._eta_inv

        if E_ctrl_out >= E_dc_req:
            E_dc_to_inv = E_dc_req
            ess_r = self._ess.charge(E_ctrl_out - E_dc_req, dt, T0_K)
            E_dump = max(0.0, E_ctrl_out - E_dc_req - ess_r["E_ess_chg"])
        else:
            ess_r = self._ess.discharge(E_dc_req - E_ctrl_out, dt, T0_K)
            E_dc_to_inv = E_ctrl_out + ess_r["E_ess_dis"]
            E_dump = 0.0
        E_inv_out = self._eta_inv * E_dc_to_inv
        E_grid_import = load - E_inv_out
        if E_grid_import <= grid_tolerance(load):
            # PV and battery cover the load; any remainder is round-off of load/η·η.
            E_grid_import = 0.0

        Q_l_inv = (1.0 - self._eta_inv) * E_dc_to_inv
        S_l_inv = Q_l_inv / self._T_inv_K
        row.update(
            {
                "I_sol_pv [W/m2]": pv_r["I_sol_pv"],
                "T_pv [°C]": cu.K2C(pv_r["T_pv_K"]),
                "E_pv_out [W]": pv_r["E_pv_out"],
                "E_ctrl_out [W]": E_ctrl_out,
                "X_sol [W]": pv_r["X_sol"],
                "X_pv_out [W]": pv_r["X_pv_out"],
                "X_ctrl_out [W]": pv_r["X_ctrl_out"],
                "X_c_pv [W]": pv_r["X_c_pv"],
                "X_c_ctrl [W]": pv_r["X_c_ctrl"],
                "X_l_pv [W]": pv_r["X_l_pv"],
                "X_l_ctrl [W]": pv_r["X_l_ctrl"],
                "E_ess_chg [W]": ess_r["E_ess_chg"],
                "E_ess_dis [W]": ess_r["E_ess_dis"],
                "SOC_ess [-]": ess_r["SOC_ess"],
                "X_c_ess [W]": ess_r["X_c_ess"],
                "X_l_ess [W]": ess_r["X_l_ess"],
                "E_dc_to_inv [W]": E_dc_to_inv,
                "E_inv_out [W]": E_inv_out,
                "E_grid_import [W]": E_grid_import,
                "E_dump [W]": E_dump,
                "X_c_inv [W]": S_l_inv * T0_K,
                "X_l_inv [W]": Q_l_inv - S_l_inv * T0_K,
            }
        )
        return row

    def _postprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """Electric-boiler exergy plus the system totals of :meth:`_system_totals`."""
        if df.empty:
            return df
        return self._system_totals(super()._postprocess(df))

    def _system_totals(self, df: pd.DataFrame) -> pd.DataFrame:
        """System input and destruction totals of every row (in place).

        Result: ``X_tot_sys = X_sol + E_grid_import`` and ``Xc_sys_tot`` the
        sum of :data:`SYSTEM_DESTRUCTION_COLUMNS` (recomputed, so repeated
        calls do not accumulate; a NaN in any term gives NaN, it is never
        skipped).  Both are linear in their terms, so on a split row they
        equal the time average of the pieces' totals exactly.

        Raises
        ------
        ValueError
            If a mandatory destruction column is missing; only the collector
            destruction ``Xc_stc`` may be absent (a model without collector).
        """
        missing = [
            c for c in SYSTEM_DESTRUCTION_COLUMNS if c not in df.columns and c not in OPTIONAL_DESTRUCTION_COLUMNS
        ]
        if missing:
            raise ValueError(f"Xc_sys_tot needs the destruction columns {missing}, which the frame lacks")
        df["X_tot_sys [W]"] = df["X_sol [W]"] + df["E_grid_import [W]"]
        cols = [c for c in SYSTEM_DESTRUCTION_COLUMNS if c in df.columns]
        df["Xc_sys_tot [W]"] = df[cols].sum(axis=1, skipna=False)
        return df

    def _ratio_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Electric-boiler efficiency plus ``cop_grid`` and ``ex_eff_sys`` (definitions unchanged).

        Both are NaN where their denominator is within :func:`grid_tolerance`
        of the row's load.
        """
        if df.empty:
            return df
        df = super()._ratio_columns(df)
        tol = grid_tolerance(df["E_tot [W]"])
        grid = df["E_grid_import [W]"].where(df["E_grid_import [W]"].abs() > tol)
        x_tot = df["X_tot_sys [W]"].where(df["X_tot_sys [W]"].abs() > tol)
        df["cop_grid [-]"] = df["Q_tank_w_out [W]"] / grid
        df["ex_eff_sys [-]"] = (df["Xst_tank [W]"] + df["X_mix_w_out [W]"]) / x_tot
        return df
