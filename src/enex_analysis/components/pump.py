import math
from dataclasses import dataclass
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

try:
    import dartwork_mpl as dm
except ImportError:
    dm = None

from .._inputs import as_float64, as_python_float
from ..enex_functions import cubic_function
from ..tmhp import calc_util as cu
from ._catalog_graph import pin_tick_label_sizes


@cache
def _fit_efficiency(flows: tuple[float, ...], values: tuple[float, ...]) -> tuple[float, ...]:
    """Cubic least-squares fit of one immutable catalog curve, computed once."""
    coeffs, _ = curve_fit(cubic_function, np.asarray(flows), np.asarray(values))
    return tuple(float(c) for c in coeffs)


@dataclass
class Pump:
    """Pump performance dataclass with curve-fit interpolation.

    Stores flow-rate vs efficiency data for two reference pumps.
    Provides cubic curve-fit prediction of efficiency and power draw.

    The fit is only valid inside the tabulated flow range of each pump.
    Outside it the cubic extrapolates to negative efficiency (e.g. pump 1 at
    8 m3/h), so :meth:`get_efficiency` and :meth:`get_power` raise
    :class:`ValueError` for any flow outside the catalog range.  A flow of
    exactly zero means the pump is off and :meth:`get_power` returns 0 W.
    """

    def __post_init__(self):
        """Store flow-rate and efficiency data for two reference pumps."""
        self.pump1 = {
            "flow rate": np.array([2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6]) / cu.h2s,  # m3/s
            "efficiency": [
                0.255,
                0.27,
                0.3,
                0.33,
                0.34,
                0.33,
                0.32,
                0.3,
                0.26,
            ],  # [-]
        }
        self.pump2 = {
            "flow rate": np.array([1.8, 2.2, 2.8, 3.3, 3.8, 4.3, 4.8, 5.3, 5.8]) / cu.h2s,  # m3/s
            "efficiency": [
                0.23,
                0.26,
                0.29,
                0.32,
                0.35,
                0.34,
                0.33,
                0.31,
                0.28,
            ],  # [-]
        }
        self.pump_list = [self.pump1, self.pump2]

    def get_efficiency(self, pump, dV_pmp):
        """Return pump efficiency via cubic curve fit.

        Parameters
        ----------
        pump : dict
            Reference pump data (``self.pump1`` or ``self.pump2``).
        dV_pmp : float
            Volume flow rate [m³/s].
        """
        q_min, q_max = float(min(pump["flow rate"])), float(max(pump["flow rate"]))
        # The cubic is evaluated with the same float64 value the domain check uses: a NumPy float16
        # flow overflowed the polynomial (NaN efficiency).  An array is widened to float64 after its
        # dtype is checked (``as_float64``): a complex array used to lose its imaginary part.
        q = as_float64("dV_pmp", dV_pmp)
        # Written so that NaN fails it too: get_efficiency(pump1, array([nan])) returned [nan].
        if not np.all((q >= q_min) & (q <= q_max)):
            raise ValueError(
                f"pump flow {dV_pmp} m3/s is not a finite flow in the catalog flow range [{q_min}, {q_max}] m3/s; "
                "the fitted efficiency curve is not valid there"
            )
        self.efficiency_coeffs = _fit_efficiency(
            tuple(float(x) for x in pump["flow rate"]), tuple(float(x) for x in pump["efficiency"])
        )
        eff = cubic_function(q, *self.efficiency_coeffs)
        return eff

    def get_power(self, pump, V_pmp, dP_pmp):
        """Compute pump power consumption.

        Parameters
        ----------
        pump : dict
            Reference pump data.
        V_pmp : float
            Volume flow rate [m³/s].
        dP_pmp : float
            Pressure rise [Pa].

        Returns
        -------
        float
            Electrical power draw [W]; 0 when ``V_pmp`` is 0.  Both operands are
            converted to Python ``float`` first (any real number is accepted,
            NumPy scalars included; anything else raises :class:`TypeError`), so
            equal values give identical results whatever their NumPy type.

        Raises
        ------
        ValueError
            If ``V_pmp`` is not zero and not a finite flow in the catalog flow
            range, or ``dP_pmp`` is not finite and non-negative.  The pressure
            rise is checked before the zero-flow shortcut: ``get_power(pump1,
            0.001, inf)`` returned inf and ``get_power(pump1, 0, nan)`` 0 W.  A
            zero pressure rise is valid and gives 0 W.
        """
        V_pmp = as_python_float("V_pmp", V_pmp)
        dP_pmp = as_python_float("dP_pmp", dP_pmp)
        if not (math.isfinite(dP_pmp) and dP_pmp >= 0):
            raise ValueError(f"pump pressure rise {dP_pmp} Pa must be finite and non-negative")
        if V_pmp == 0:
            return 0.0
        efficiency = self.get_efficiency(pump, V_pmp)
        if not efficiency > 0:
            raise ValueError(f"pump efficiency fit gave {efficiency} at {V_pmp} m3/s")
        power = (V_pmp * dP_pmp) / efficiency
        return power

    def show_graph(self):
        """Plot flow-rate vs efficiency curves for all pumps.

        Raw datapoints are shown as dots; cubic curve fits as lines.

        Raises
        ------
        ImportError
            If ``dartwork_mpl`` is not installed.
        """
        if dm is None:
            raise ImportError("dartwork_mpl is required for show_graph(). Install it with: pip install dartwork-mpl")
        # The dartwork-mpl "scientific" style on top of the Matplotlib defaults: the caller's
        # style (a dark theme, a legend position) stays out of the graph, and both contexts
        # restore the caller's rcParams on exit.
        with plt.style.context("default"), dm.style.context("scientific"):
            fig, ax = plt.subplots(figsize=(10 / 2.54, 5 / 2.54))  # 10 cm x 5 cm

            # 그래프 색상 설정
            scatter_colors = ["oc.red3", "oc.blue3", "oc.green3", "oc.orange3"]
            plot_colors = ["oc.red6", "oc.blue6", "oc.green6", "oc.orange6"]

            for i, pump in enumerate(self.pump_list):
                # 원본 데이터 (dot 형태)
                ax.scatter(
                    pump["flow rate"] * cu.h2s,
                    pump["efficiency"],
                    label=f"Pump {i + 1} Data",
                    color=scatter_colors[i],
                    s=2,
                )

                # 곡선 피팅 수행
                coeffs, _ = curve_fit(cubic_function, pump["flow rate"] * cu.h2s, pump["efficiency"])
                flow_range = np.linspace(min(pump["flow rate"]), max(pump["flow rate"]), 100) * cu.h2s
                fitted_values = cubic_function(flow_range, *coeffs)

                # 피팅된 곡선 (line 형태)
                a, b, c, d = coeffs
                ax.plot(
                    flow_range,
                    fitted_values,
                    label=f"Pump {i + 1} Fit",
                    color=plot_colors[i],
                    linestyle="-",
                )
                print(f"pump {i + 1}: {a:.4f}x³ + {b:.4f}x² + {c:.4f}x + {d:.4f}")

            ax.set_xlabel("Flow Rate [m$^3$/h]", fontsize=dm.fs(0.5))
            ax.set_ylabel("Efficiency [-]", fontsize=dm.fs(0.5))
            ax.legend()

            dm.simple_layout(fig, margin=0.05)  # 5 % of the figure on every side
            pin_tick_label_sizes(fig)
            plt.show()
