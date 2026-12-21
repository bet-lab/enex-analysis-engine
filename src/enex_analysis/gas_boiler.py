"""Gas boiler model for steady-state and dynamic energy analysis.

Models a direct-supply gas boiler without a storage tank.
The system chain is: Combustion Chamber → Mixing Valve → Service Water.
Full energy, entropy, and exergy balances are computed at each operating point.
"""

import math

import numpy as np
import pandas as pd
from tqdm import tqdm

from .dynamic_context import (
    PeriodicSchedule,
    celsius_K,
    dhw_schedule,
    heat_exergy,
    period_and_step,
    real_array,
    real_number,
    store_real_numbers,
)
from .enex_functions import (
    calc_mixing_valve_flows,
    calc_mixing_valve_temp,
)
from .tmhp import calc_util as cu
from .tmhp.constants import (
    c_w,
    ex_eff_NG,
    rho_w,
)


class GasBoiler:
    """Direct-supply gas boiler with energy / entropy / exergy accounting.

    The boiler heats mains water to ``T_comb_setpoint`` and mixes it with
    bypass water through a mixing valve to deliver service water at
    ``T_serv_w``.  No thermal storage tank is used.  A setpoint below the
    service target delivers water at the setpoint; the missing heat is
    reported as unmet by :meth:`analyze_dynamic`.

    The Celsius attributes (``T_serv_w``, ``T_sup_w``, ``T_exh``,
    ``T_comb_setpoint``) are the single source of every temperature; the
    Kelvin values are derived from them, and the configuration is checked
    again at every :meth:`analyze_steady` and :meth:`analyze_dynamic` call
    (:meth:`validate_configuration`), so a value changed after construction
    is used and checked.

    Raises
    ------
    ValueError
        If ``eta_comb`` is not in (0, 1], a temperature or the service flow is
        not finite, the service flow is negative, or ``T_comb_setpoint`` does
        not exceed ``T_sup_w`` (the boiler could not heat the mains water).
    """

    def __init__(
        self,
        eta_comb=0.9,  # Combustion efficiency [-]
        T_serv_w=45.0,  # Service (delivery) water temperature [°C]
        T_sup_w=15.0,  # Mains water supply temperature [°C]
        T_exh=70.0,  # Exhaust gas temperature [°C]
        T_comb_setpoint=60.0,  # Boiler outlet setpoint [°C]
        dV_w_serv_m3s=0.0001,  # Maximum service flow rate [m³/s]
    ):
        self.eta_comb = eta_comb
        self.T_serv_w = T_serv_w
        self.T_sup_w = T_sup_w
        self.T_exh = T_exh
        self.T_comb_setpoint = T_comb_setpoint
        self.dV_w_serv_m3s = dV_w_serv_m3s
        self.Q_comb_load_threshold = 100.0  # Minimum combustion load [W]
        self.validate_configuration()

    # Kelvin views of the Celsius attributes (the single source of truth), each
    # checked as given before it is converted (celsius_K).
    T_serv_w_K = property(lambda self: celsius_K("T_serv_w", self.T_serv_w), doc="Service target [K].")
    T_sup_w_K = property(lambda self: celsius_K("T_sup_w", self.T_sup_w), doc="Mains temperature [K].")
    T_exh_K = property(lambda self: celsius_K("T_exh", self.T_exh), doc="Exhaust temperature [K].")
    T_comb_setpoint_K = property(
        lambda self: celsius_K("T_comb_setpoint", self.T_comb_setpoint), doc="Boiler outlet setpoint [K]."
    )

    NUMBER_FIELDS = ("eta_comb", "T_serv_w", "T_sup_w", "T_exh", "T_comb_setpoint", "dV_w_serv_m3s",
                     "Q_comb_load_threshold")
    """Numbers checked as given and stored as Python floats at every :meth:`validate_configuration`."""

    def validate_configuration(self):
        """Check the live configuration (called at construction and by every analysis).

        Every number of :data:`NUMBER_FIELDS` is first checked as given and
        stored as a Python float (``store_real_numbers``), like the tank
        models; later code reads the stored floats.  Nothing is put back when
        a later check fails: a rejected configuration may leave these numbers
        converted in place to ``float(value)`` (the same value for every NumPy
        or Python float and for integers up to 2**53; ``store_real_numbers``).

        Raises
        ------
        ValueError
            If a number is not a real number (``bool``, ``str``, ``None``,
            complex, NumPy time spans; the message names it), ``eta_comb`` is
            not in (0, 1], a temperature is not finite and above 0 K,
            ``T_comb_setpoint`` does not exceed ``T_sup_w``, the service
            flow ``dV_w_serv_m3s`` is not finite and >= 0, or the firing
            threshold ``Q_comb_load_threshold`` [W] (a steady target heat at or
            below it leaves the boiler off) is not finite and >= 0.
        """
        store_real_numbers(self, {name: name for name in self.NUMBER_FIELDS})
        if not 0 < self.eta_comb <= 1:
            raise ValueError(f"eta_comb must be in (0, 1], got {self.eta_comb}")
        for name in ("T_serv_w", "T_sup_w", "T_exh", "T_comb_setpoint"):
            value = getattr(self, name)
            if not (math.isfinite(value) and cu.C2K(value) > 0):
                raise ValueError(f"{name} must be finite and above 0 K, got {value}")
        if not self.T_comb_setpoint_K > self.T_sup_w_K:
            raise ValueError(f"T_comb_setpoint ({self.T_comb_setpoint} °C) must exceed T_sup_w ({self.T_sup_w} °C)")
        if not (math.isfinite(self.dV_w_serv_m3s) and self.dV_w_serv_m3s >= 0):
            raise ValueError(f"dV_w_serv_m3s must be finite and >= 0, got {self.dV_w_serv_m3s}")
        if not (math.isfinite(self.Q_comb_load_threshold) and self.Q_comb_load_threshold >= 0):
            raise ValueError(f"Q_comb_load_threshold must be finite and >= 0, got {self.Q_comb_load_threshold}")

    @staticmethod
    def _calc_mixing_flow_context(
        dV_w_serv: float,
        T_serv_w_K: float,
        T_sup_w_K: float,
        T_comb_setpoint_K: float,
    ) -> dict:
        mix_state = calc_mixing_valve_temp(T_comb_setpoint_K, T_sup_w_K, T_serv_w_K)
        flows = calc_mixing_valve_flows(dV_w_serv, mix_state["alp"])

        return {
            "alp": mix_state["alp"],
            "dV_w_serv": dV_w_serv,
            "dV_w_sup_comb": flows["dV_hot_in"],
            "dV_w_sup_mix": flows["dV_cold_in"],
            "T_serv_w_actual_K": mix_state["T_mix_w_out_K"],
        }

    def _calc_on_state(self, Q_comb_load, T0, flow_state: dict):
        """Compute energy / entropy / exergy balance for the ON state.

        Parameters
        ----------
        Q_comb_load : float
            Required combustion heat load [W].
        T0 : float
            Dead-state (ambient) temperature for exergy analysis [°C].
        flow_state : dict
            Flow rates and mixed temperatures resulting from `_build_flow_state`.

        Returns
        -------
        dict
            Result dictionary with energy, entropy, and exergy terms.
        """
        T0_K = cu.C2K(T0)

        alp = flow_state["alp"]
        dV_w_serv = flow_state["dV_w_serv"]
        dV_w_sup_comb = flow_state["dV_w_sup_comb"]
        dV_w_sup_mix = flow_state["dV_w_sup_mix"]
        T_serv_w_actual_K = flow_state["T_serv_w_actual_K"]
        T_serv_w_actual = cu.K2C(T_serv_w_actual_K)
        T_w_comb_out = self.T_comb_setpoint

        # --- Combustion chamber (0 < eta_comb <= 1 is checked at construction) ---
        E_NG = Q_comb_load / self.eta_comb
        Q_w_comb_out = c_w * rho_w * dV_w_sup_comb * (self.T_comb_setpoint_K - T0_K)
        Q_exh = (1 - self.eta_comb) * E_NG
        Q_w_sup = c_w * rho_w * dV_w_sup_comb * (self.T_sup_w_K - T0_K)

        # --- Mixing valve ---
        Q_w_sup_mix = c_w * rho_w * dV_w_sup_mix * (self.T_sup_w_K - T0_K)
        Q_w_serv = c_w * rho_w * dV_w_serv * (T_serv_w_actual_K - T0_K)

        # --- Entropy balance ---
        T_NG = T0_K / (1 - ex_eff_NG)  # Effective NG temperature [K]

        S_NG = (1 / T_NG) * E_NG
        S_w_sup = c_w * rho_w * dV_w_sup_comb * math.log(self.T_sup_w_K / T0_K)
        S_w_comb_out = c_w * rho_w * dV_w_sup_comb * math.log(self.T_comb_setpoint_K / T0_K)
        S_exh = (1 / self.T_exh_K) * Q_exh
        S_g_comb = (S_w_comb_out + S_exh) - (S_NG + S_w_sup)

        S_w_sup_mix = c_w * rho_w * dV_w_sup_mix * math.log(self.T_sup_w_K / T0_K)
        S_w_serv = c_w * rho_w * dV_w_serv * math.log(T_serv_w_actual_K / T0_K)
        S_g_mix = S_w_serv - (S_w_comb_out + S_w_sup_mix)

        # --- Exergy balance ---
        X_NG = ex_eff_NG * E_NG
        X_w_sup = c_w * rho_w * dV_w_sup_comb * ((self.T_sup_w_K - T0_K) - T0_K * math.log(self.T_sup_w_K / T0_K))
        X_w_comb_out = (
            c_w
            * rho_w
            * dV_w_sup_comb
            * ((self.T_comb_setpoint_K - T0_K) - T0_K * math.log(self.T_comb_setpoint_K / T0_K))
        )
        X_exh = heat_exergy(Q_exh, self.T_exh, T0)
        X_c_comb = S_g_comb * T0_K

        X_w_sup_mix = c_w * rho_w * dV_w_sup_mix * ((self.T_sup_w_K - T0_K) - T0_K * math.log(self.T_sup_w_K / T0_K))
        X_w_serv = c_w * rho_w * dV_w_serv * ((T_serv_w_actual_K - T0_K) - T0_K * math.log(T_serv_w_actual_K / T0_K))
        X_c_mix = S_g_mix * T0_K

        # Total exergy consumption
        X_c_tot = X_c_comb + X_c_mix
        # Service-based exergy efficiency (enex-analysis-engine#17): the product is the
        # service water minus all mains water fed to the burner and the valve.
        # Without fuel the ratio is undefined (NaN).  X_ratio_serv_gross is the
        # former X_eff, which does not subtract the feed.
        X_feed_w = X_w_sup + X_w_sup_mix
        X_eff = (X_w_serv - X_feed_w) / X_NG if X_NG > 0 else math.nan
        X_ratio_serv_gross = X_w_serv / X_NG if X_NG > 0 else math.nan

        # --- Build result dictionary ---
        result = {
            "is_on": True,
            "converged": True,
            "Q_comb_load [W]": Q_comb_load,
            "E_NG [W]": E_NG,
            "Q_w_comb_out [W]": Q_w_comb_out,
            "Q_exh [W]": Q_exh,
            "Q_w_sup [W]": Q_w_sup,
            "Q_w_sup_mix [W]": Q_w_sup_mix,
            "Q_w_serv [W]": Q_w_serv,
            "dV_w_serv [m3/s]": dV_w_serv,
            "dV_w_sup_comb [m3/s]": dV_w_sup_comb,
            "dV_w_sup_mix [m3/s]": dV_w_sup_mix,
            "T0 [°C]": T0,
            "T_serv_w [°C]": T_serv_w_actual,
            "T_sup_w [°C]": self.T_sup_w,
            "T_w_comb_out [°C]": T_w_comb_out,
            "T_exh [°C]": self.T_exh,
            "alp [-]": alp,
            # Entropy
            "S_NG [W/K]": S_NG,
            "S_w_sup [W/K]": S_w_sup,
            "S_w_comb_out [W/K]": S_w_comb_out,
            "S_exh [W/K]": S_exh,
            "S_g_comb [W/K]": S_g_comb,
            "S_w_sup_mix [W/K]": S_w_sup_mix,
            "S_w_serv [W/K]": S_w_serv,
            "S_g_mix [W/K]": S_g_mix,
            # Exergy
            "X_NG [W]": X_NG,
            "X_w_sup [W]": X_w_sup,
            "X_w_comb_out [W]": X_w_comb_out,
            "X_exh [W]": X_exh,
            "X_c_comb [W]": X_c_comb,
            "X_w_sup_mix [W]": X_w_sup_mix,
            "X_w_serv [W]": X_w_serv,
            "X_c_mix [W]": X_c_mix,
            "X_c_tot [W]": X_c_tot,
            "X_feed_w [W]": X_feed_w,
            "X_eff [-]": X_eff,
            "X_ratio_serv_gross [-]": X_ratio_serv_gross,
        }

        # Balance dictionaries (for print_balance utility)
        result["energy_balance"] = {
            "combustion chamber": {
                "in": {"E_NG": E_NG, "Q_w_sup": Q_w_sup},
                "out": {"Q_w_comb_out": Q_w_comb_out, "Q_exh": Q_exh},
            },
            "mixing valve": {
                "in": {
                    "Q_w_comb_out": Q_w_comb_out,
                    "Q_w_sup_mix": Q_w_sup_mix,
                },
                "out": {"Q_w_serv": Q_w_serv},
            },
        }

        result["entropy_balance"] = {
            "combustion chamber": {
                "in": {"S_NG": S_NG, "S_w_sup": S_w_sup},
                "out": {"S_w_comb_out": S_w_comb_out, "S_exh": S_exh},
                "gen": {"S_g_comb": S_g_comb},
            },
            "mixing valve": {
                "in": {
                    "S_w_comb_out": S_w_comb_out,
                    "S_w_sup_mix": S_w_sup_mix,
                },
                "out": {"S_w_serv": S_w_serv},
                "gen": {"S_g_mix": S_g_mix},
            },
        }

        result["exergy_balance"] = {
            "combustion chamber": {
                "in": {"X_NG": X_NG, "X_w_sup": X_w_sup},
                "out": {"X_w_comb_out": X_w_comb_out, "X_exh": X_exh},
                "con": {"X_c_comb": X_c_comb},
            },
            "mixing valve": {
                "in": {
                    "X_w_comb_out": X_w_comb_out,
                    "X_w_sup_mix": X_w_sup_mix,
                },
                "out": {"X_w_serv": X_w_serv},
                "con": {"X_c_mix": X_c_mix},
            },
        }

        return result

    def _calc_off_state(self, T0):
        """Compute off-state result (zero loads, retain temperature fields).

        Parameters
        ----------
        T0 : float
            Dead-state temperature [°C].

        Returns
        -------
        dict
            Off-state result dictionary.
        """
        flow_state = self._calc_mixing_flow_context(
            dV_w_serv=0.0,
            T_serv_w_K=self.T_serv_w_K,
            T_sup_w_K=self.T_sup_w_K,
            T_comb_setpoint_K=self.T_comb_setpoint_K,
        )
        result = self._calc_on_state(Q_comb_load=0.0, T0=T0, flow_state=flow_state)

        # Zero out all numeric values except temperatures and mixing ratio
        for key, value in result.items():
            if isinstance(value, (int, float)) and "T_" not in key and "alp" not in key:
                result[key] = 0.0

        result["is_on"] = False
        result["converged"] = True
        result["X_eff [-]"] = math.nan
        result["X_ratio_serv_gross [-]"] = math.nan

        result["T0 [°C]"] = T0
        result["T_serv_w [°C]"] = cu.K2C(flow_state["T_serv_w_actual_K"])
        result["T_sup_w [°C]"] = self.T_sup_w
        result["T_w_comb_out [°C]"] = self.T_comb_setpoint
        result["T_exh [°C]"] = self.T_exh

        return result

    def _flow_state_for_heat(self, Q_comb: float, dV_w_serv_req: float | None = None) -> dict:
        """Flow state that heats mains water to the setpoint with ``Q_comb`` [W].

        Preconditions: ``T_comb_setpoint > T_sup_w`` and ``T_serv_w > T_sup_w``.
        Result: combustor flow ``Q / (ρ c (T_set − T_sup))``, the valve state at
        the setpoint, and the service flow that this hot flow supports
        (``dV_comb / α``).  With ``dV_w_serv_req`` the served flow is capped at
        the request and the unmet part is reported.  No side effects.

        Raises
        ------
        ValueError
            If the setpoint or service temperature does not exceed the mains.
        """
        lift = self.T_comb_setpoint_K - self.T_sup_w_K
        if not lift > 0 or not self.T_serv_w_K > self.T_sup_w_K:
            raise ValueError("T_comb_setpoint and T_serv_w must exceed T_sup_w")
        mix_state = calc_mixing_valve_temp(self.T_comb_setpoint_K, self.T_sup_w_K, self.T_serv_w_K)
        alp = mix_state["alp"]
        dV_comb = Q_comb / (c_w * rho_w * lift)
        dV_serv = dV_comb / alp if alp > 0 else 0.0
        if dV_w_serv_req is not None:
            dV_serv = min(dV_serv, dV_w_serv_req)
        flows = calc_mixing_valve_flows(dV_serv, alp)
        return {
            "alp": alp,
            "dV_w_serv": dV_serv,
            "dV_w_sup_comb": flows["dV_hot_in"],
            "dV_w_sup_mix": flows["dV_cold_in"],
            "T_serv_w_actual_K": mix_state["T_mix_w_out_K"],
        }

    def _heat_request(self, dV_w_serv: float) -> tuple[dict, float]:
        """Valve state for a service flow and the heat that heats its hot branch to the setpoint [W]."""
        demand = self._calc_mixing_flow_context(
            dV_w_serv=dV_w_serv,
            T_serv_w_K=self.T_serv_w_K,
            T_sup_w_K=self.T_sup_w_K,
            T_comb_setpoint_K=self.T_comb_setpoint_K,
        )
        return demand, c_w * rho_w * demand["dV_w_sup_comb"] * (self.T_comb_setpoint_K - self.T_sup_w_K)

    @staticmethod
    def _step_heat_load(
        schedule: PeriodicSchedule, Q_req_piece: np.ndarray, Q_req: float, capacity: float, t: float, dt: float
    ) -> tuple[float, bool]:
        """Step-average heat ``(Q_comb_load, limited)`` of an instantaneous boiler.

        The boiler has no storage, so while a draw ``w_i`` lasts it delivers
        ``min(Q_req(w_i), capacity)``; the step average is the time average of
        that over the schedule pieces in ``[t, t + dt)``, not
        ``min(Q_req(w̄), capacity)`` of the average draw, which would let a
        quiet part of the step cover a peak the burner cannot supply.  All
        balance terms of the on state are linear in the delivered heat at
        fixed temperatures, so the state at this average heat is the step
        average of the per-piece states.

        ``limited`` is true when some piece exceeds the capacity; otherwise
        the result is ``min(Q_req, capacity)`` of the average draw, as before.
        """
        exceeds = schedule.with_values((Q_req_piece > capacity).astype(float)).step_average(t, dt)
        if not exceeds > 0:
            return min(Q_req, capacity), False
        delivered = schedule.with_values(np.minimum(Q_req_piece, capacity)).step_average(t, dt)
        return float(delivered), True

    def analyze_steady(
        self,
        T0: float,
        Q_heat_target: float,
        *,
        return_dict: bool = True,
    ) -> dict | pd.DataFrame:
        """Steady snapshot that delivers ``Q_heat_target`` [W] to the water.

        Result: for ``Q_heat_target`` above the firing threshold
        ``Q_comb_load_threshold`` (100 W unless changed) the
        combustor flow is derived from the target heat
        (``dV = Q / (ρ c (T_set − T_sup))``) and the service flow from the valve,
        so energy, entropy and exergy balances close; otherwise the off state.
        Returns a dict, or a one-row DataFrame when ``return_dict`` is false.

        Raises
        ------
        ValueError
            If the configuration is invalid (:meth:`validate_configuration`),
            ``T0`` or ``Q_heat_target`` is not a real number (checked as
            given; the snapshot then uses their floats), ``T0`` is not finite
            and above 0 K, ``Q_heat_target`` is not finite, or the setpoint or service temperature does not exceed
            the mains.
        """
        self.validate_configuration()
        T0 = real_number("T0", T0)
        Q_heat_target = real_number("Q_heat_target", Q_heat_target)
        if not (math.isfinite(T0) and cu.C2K(T0) > 0):
            raise ValueError(f"T0 must be finite and above 0 K (-273.15 °C), got {T0} °C")
        if not math.isfinite(Q_heat_target):
            raise ValueError(f"Q_heat_target must be finite, got {Q_heat_target} W")
        if Q_heat_target <= self.Q_comb_load_threshold:
            result = self._calc_off_state(T0=T0)
        else:
            flow_state = self._flow_state_for_heat(Q_heat_target)
            result = self._calc_on_state(Q_comb_load=Q_heat_target, T0=T0, flow_state=flow_state)
        if return_dict:
            return result
        return pd.DataFrame([result])

    def analyze_dynamic(
        self,
        simulation_period_sec,
        dt_s,
        dhw_usage_schedule,
        T0_schedule,
        heater_capacity_const=None,
        heater_capacity_schedule=None,
        result_save_csv_path=None,
    ):
        """Run a time-stepping simulation of the direct boiler.

        Parameters
        ----------
        simulation_period_sec : int
            Total simulation duration [s]; must be divisible by ``dt_s``.
        dt_s : int
            Time step size [s].
        dhw_usage_schedule : list of tuple
            ``(start "HH:MM", end "HH:MM", fraction)`` entries applied every
            day; each step reports the average over the step.  The boiler has
            no storage, so the capacity limits the heat of each draw as it
            happens: a step holding a 1 h peak above the capacity and 1 h
            without draw reports the peak's shortfall, averaged over the step.
        T0_schedule : array-like
            Dead-state temperature per time step [°C].
        heater_capacity_const : float, optional
            Maximum heat delivered to the water [W] (not fuel input); finite
            and >= 0.  Without either capacity argument the heat is unlimited.
        heater_capacity_schedule : array-like, optional
            Time-varying maximum delivered heat [W], one finite value >= 0 per step.
        result_save_csv_path : str, optional
            Path to save result CSV, written in place with
            :meth:`pandas.DataFrame.to_csv` (a write that fails part-way leaves
            what it wrote there).

        Effects: sets ``time``, ``dt`` and ``w_use_frac`` together, only after
        the whole run succeeded (the CSV included); a run that raises leaves
        them as they were.

        Returns
        -------
        pd.DataFrame
            Per-timestep results.  When the capacity limits the heat, the
            setpoint and service temperature are kept and the service flow is
            reduced; the shortfall is reported in ``dV_w_serv_unmet [m3/s]``
            and ``Q_w_serv_unmet [W]``.  ``Q_w_serv_unmet`` is the requested
            service heat ``ρ c dV_req (T_serv − T_sup)`` minus the heat
            actually delivered above the mains, so a setpoint below the
            service target also counts as unmet heat.

        Raises
        ------
        ValueError
            For an invalid configuration (:meth:`validate_configuration`), a
            period or step that is not a real number, not finite and > 0 or
            not divisible (checked as given before any arithmetic, then used
            as the Python numbers of ``period_and_step``), a schedule
            element or capacity that is not
            a real number (checked as given, naming the schedule and the first
            offending index), mismatched schedules, negative or
            non-finite capacities or dead-state temperatures, or both
            capacity arguments at once.
        """
        self.validate_configuration()
        simulation_period_sec, dt_s = period_and_step(simulation_period_sec, dt_s)
        if dhw_usage_schedule is None or len(dhw_usage_schedule) == 0:
            raise ValueError("dhw_usage_schedule must be provided")
        if heater_capacity_const is not None and heater_capacity_schedule is not None:
            raise ValueError("give either heater_capacity_const or heater_capacity_schedule, not both")

        time = np.arange(0, simulation_period_sec, dt_s)
        tN = len(time)
        T0_schedule = real_array("T0_schedule", T0_schedule)
        if len(T0_schedule) != tN:
            raise ValueError(f"T0_schedule length ({len(T0_schedule)}) must match time array length ({tN})")
        if not (np.isfinite(T0_schedule).all() and (cu.C2K(T0_schedule) > 0).all()):
            raise ValueError("T0_schedule must hold finite temperatures above 0 K")
        if heater_capacity_schedule is not None:
            capacity = real_array("heater_capacity_schedule", heater_capacity_schedule)
            if capacity.size != tN:
                raise ValueError(f"heater_capacity_schedule length ({capacity.size}) must be {tN}")
        elif heater_capacity_const is not None:
            capacity = np.full(tN, real_number("heater_capacity_const", heater_capacity_const))
        else:
            capacity = np.full(tN, np.inf)
        limited = heater_capacity_schedule is not None or heater_capacity_const is not None
        if limited and not (np.isfinite(capacity).all() and (capacity >= 0).all()):
            raise ValueError("heater capacity must be finite and >= 0")

        results_data = []
        # Step average of the daily DHW schedule over [t, t + dt).
        schedule = dhw_schedule(dhw_usage_schedule)
        w_use_frac = schedule.step_average(time, float(dt_s))
        # Heat requested while each schedule piece is drawn.  The boiler has no
        # storage, so the capacity limits this instantaneous request, not the
        # step-average one (see _step_heat_load).
        Q_req_piece = np.array([self._heat_request(w * self.dV_w_serv_m3s)[1] for w in schedule.values])

        for n in tqdm(range(tN), desc="GasBoiler Simulating"):
            T0 = T0_schedule[n]
            dV_w_serv_req = w_use_frac[n] * self.dV_w_serv_m3s
            demand, Q_req = self._heat_request(dV_w_serv_req)
            Q_comb_load, limited_in_step = self._step_heat_load(
                schedule, Q_req_piece, Q_req, capacity[n], time[n], float(dt_s)
            )
            flow_state = demand if not limited_in_step else self._flow_state_for_heat(Q_comb_load, dV_w_serv_req)
            is_on = Q_comb_load > 0 and flow_state["dV_w_sup_comb"] > 0

            result = self._calc_on_state(Q_comb_load=Q_comb_load, T0=T0, flow_state=flow_state)
            unmet = dV_w_serv_req - flow_state["dV_w_serv"]
            # Unmet heat = target service heat - heat actually delivered above
            # the mains, so a setpoint below the target counts as a shortfall.
            Q_target = c_w * rho_w * dV_w_serv_req * (self.T_serv_w_K - self.T_sup_w_K)
            Q_served = c_w * rho_w * flow_state["dV_w_serv"] * (flow_state["T_serv_w_actual_K"] - self.T_sup_w_K)
            result["is_on"] = is_on
            result["dV_w_serv_req [m3/s]"] = dV_w_serv_req
            result["dV_w_serv_unmet [m3/s]"] = unmet
            result["Q_w_serv_unmet [W]"] = max(0.0, Q_target - Q_served)
            result["time [s]"] = time[n]
            results_data.append(result)

        results_df = pd.DataFrame(results_data)
        if result_save_csv_path:
            results_df.to_csv(result_save_csv_path, index=False)
        # Published together, only after the whole run (the CSV included) succeeded.
        self.time, self.dt, self.w_use_frac = time, dt_s, w_use_frac
        return results_df
