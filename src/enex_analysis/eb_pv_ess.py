"""Electric boiler supplied by PV + battery (ESS) through an inverter, with grid backup.

Electricity routing per step (after the tank solve, which does not depend on it)::

    PV → charge controller → DC bus ─┬→ inverter (η_inv) → AC load (heater + subsystems)
                                     ├→ battery charge
                                     └→ dump
    battery discharge → DC bus;  grid → AC load (separate bus, not through the inverter)

``E_inv_out = η_inv · E_dc_to_inv``; the grid covers ``load − E_inv_out``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .dynamic_context import StepContext, TankStepState
from .electric_boiler import ElectricBoiler
from .tmhp import calc_util as cu
from .tmhp.subsystems import EnergyStorageSystem, PhotovoltaicSystem

#: Destruction columns summed into ``Xc_sys_tot`` when present.
SYSTEM_DESTRUCTION_COLUMNS: tuple[str, ...] = (
    "Xc_tank [W]",
    "Xc_mix [W]",
    "Xc_stc [W]",
    "X_c_pv [W]",
    "X_c_ctrl [W]",
    "X_c_ess [W]",
    "X_c_inv [W]",
)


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
        Inverter loss temperature [K].
    **kwargs
        :class:`ElectricBoiler` parameters.

    Raises
    ------
    TypeError
        If ``pv`` is not a ``PhotovoltaicSystem``.
    ValueError
        For an infeasible initial state of charge or inverter efficiency.
    """

    _progress_desc = "EB_PV_ESS Simulating"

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
        super().__init__(**kwargs)
        self._pv = pv
        self._ess = ess
        self._eta_inv = eta_inv
        self._T_inv_K = T_inv_K
        self.pv = pv

    def _reset_run_state(self) -> None:
        """Restore the battery to its initial state of charge before a run."""
        self._ess.SOC_ess = self._ess.SOC_init

    def _augment_results(self, row: dict, ctx: StepContext, state: TankStepState) -> dict:
        """Route the step's AC load (``E_tot``) through PV, battery and grid.

        Result: ``row`` with PV, battery and routing columns.  Effects: updates
        the battery state of charge (one charge or discharge call per step).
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
        E_grid_import = max(0.0, load - E_inv_out)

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
        """Electric-boiler exergy plus system totals.

        Result: ``Xc_sys_tot`` is the sum of the explicit destruction columns in
        :data:`SYSTEM_DESTRUCTION_COLUMNS` (recomputed, so repeated calls do not
        accumulate); ``X_tot_sys`` and ``ex_eff_sys`` keep their definitions.
        """
        if df.empty:
            return df
        df = super()._postprocess(df)
        df["X_tot_sys [W]"] = df["X_sol [W]"] + df["E_grid_import [W]"]
        cols = [c for c in SYSTEM_DESTRUCTION_COLUMNS if c in df.columns]
        df["Xc_sys_tot [W]"] = df[cols].sum(axis=1)
        df["cop_grid [-]"] = df["Q_tank_w_out [W]"] / df["E_grid_import [W]"].replace(0, np.nan)
        df["ex_eff_sys [-]"] = (df["Xst_tank [W]"] + df["X_mix_w_out [W]"]) / df["X_tot_sys [W]"].replace(0, np.nan)
        return df
