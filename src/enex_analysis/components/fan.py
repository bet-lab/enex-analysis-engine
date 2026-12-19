import math
from dataclasses import dataclass
from functools import cache

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial import Polynomial
from scipy.optimize import curve_fit

try:
    import dartwork_mpl as dm
except ImportError:
    dm = None

from .._inputs import as_float64, as_python_float
from ..enex_functions import cubic_function, quartic_function
from ..tmhp import calc_util as cu
from ._catalog_graph import pin_tick_label_sizes


@cache
def _fit(model: str, flows: tuple[float, ...], values: tuple[float, ...]) -> tuple[float, ...]:
    """Least-squares fit of one immutable catalog curve, computed once."""
    func = cubic_function if model == "cubic" else quartic_function
    coeffs, _ = curve_fit(func, np.asarray(flows), np.asarray(values))
    return tuple(float(c) for c in coeffs)


def _flow_domain(fan: dict) -> tuple[float, float]:
    flows = fan["flow rate"]
    return float(min(flows)), float(max(flows))


@dataclass
class Fan:
    """Catalog fan curves with a documented validity domain.

    Fans with ``pressure`` and ``efficiency`` data use cubic least-squares fits
    of the catalog points; fans with ``power`` data use a quartic fit.  The
    fits are only evaluated inside the tabulated flow range.

    Domain rules for :meth:`get_power`:

    * ``dV_fan < 0`` or ``dV_fan`` above the largest catalog flow raises
      :class:`ValueError`; the fan cannot deliver that flow.
    * ``dV_fan == 0`` returns 0 W (fan off).
    * Below the smallest catalog flow the fan is taken to slow down on a
      quadratic system curve through that catalog point (fan affinity laws,
      constant efficiency), so power scales with ``(dV_fan / dV_min)**3``.
    * Power-curve fans: the quartic fit dips slightly below zero just above
      zero flow, so the fitted power is floored at 0 W.
    """

    def __post_init__(self):
        # Fan reference: https://www.krugerfan.com/public/uploads/KATCAT006.pdf
        self.fan1 = {
            "flow rate": [
                0.6,
                0.8,
                1.0,
                1.2,
                1.4,
                1.6,
                1.8,
                2.0,
                2.5,
                3.0,
            ],  # [m3/s]
            "pressure": [
                140,
                136,
                137,
                147,
                163,
                178,
                182,
                190,
                198,
                181,
            ],  # [Pa]
            "efficiency": [
                0.43,
                0.48,
                0.52,
                0.55,
                0.60,
                0.65,
                0.68,
                0.66,
                0.63,
                0.52,
            ],  # [-]
            "fan type": "centrifugal",
        }
        # self.fan2 = {
        #     'flow rate'  : [0.5, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0], # [m3/s]
        #     'pressure'   : [137, 138, 143, 168, 182, 191, 198, 200, 201, 170, 160], # [Pa]
        #     'efficiency' : [0.45, 0.49, 0.57, 0.62, 0.67, 0.69, 0.68, 0.67, 0.63, 0.40, 0.48], # [-]
        #     'fan type' : 'centrifugal',
        # }
        self.fan2 = {
            "flow rate": [
                0.8,
                1.0,
                1.2,
                1.4,
                1.6,
                1.8,
                2.0,
                2.5,
                3.0,
                3.5,
                4.0,
                5.0,
            ],  # [m3/s]
            "pressure": [
                244,
                241,
                239,
                242,
                260,
                290,
                305,
                340,
                345,
                350,
                320,
                230,
            ],  # [Pa]
            "efficiency": [
                0.44,
                0.47,
                0.50,
                0.52,
                0.56,
                0.58,
                0.63,
                0.67,
                0.65,
                0.60,
                0.55,
                0.31,
            ],  # [-]
            "fan type": "centrifugal",
        }

        self.fan3 = {  # https://ventilatorry.ru/downloads/ebmpapst/datasheet/w3g710-go81-01-en-datasheet-ebmpapst.pdf
            "flow rate": [
                0 / cu.h2s,
                6245 / cu.h2s,
                8330 / cu.h2s,
                10410 / cu.h2s,
                12610 / cu.h2s,
            ],  # [m3/s]
            "power": [0, 100, 238, 465, 827],  # [-]
            "fan type": "axial",
        }
        self.fan_list = [self.fan1, self.fan2, self.fan3]

    def _fitted(self, fan, key, model="cubic"):
        return _fit(model, tuple(float(q) for q in fan["flow rate"]), tuple(float(v) for v in fan[key]))

    @staticmethod
    def _flow_as_float64(dV_fan):
        """A scalar flow as a Python ``float``, an array as float64: the cubic is evaluated in float64.

        A NumPy ``float16`` flow would otherwise carry its narrow type through the polynomial.  The
        input rule is :func:`~enex_analysis._inputs.as_float64`: real scalars, or arrays of integers or
        floats; ``bool``, strings and complex values raise :class:`TypeError`.
        """
        return as_float64("dV_fan", dV_fan)

    @staticmethod
    def _check_in_catalog(fan, dV_fan):
        q_min, q_max = _flow_domain(fan)
        q = np.asarray(dV_fan, dtype=float)
        # Written so that NaN fails it too: ``nan < q_min`` is false, so get_pressure(fan, nan) returned NaN.
        if not np.all((q >= q_min) & (q <= q_max)):
            raise ValueError(
                f"fan flow {dV_fan} m3/s is not a finite flow in the catalog flow range [{q_min}, {q_max}] m3/s; "
                "the fitted curve is not valid there"
            )

    def get_efficiency(self, fan, dV_fan):
        """Fitted fan efficiency [-] inside the catalog flow range."""
        if "efficiency" not in fan:
            raise ValueError("Selected fan does not have efficiency data.")
        dV_fan = self._flow_as_float64(dV_fan)
        self._check_in_catalog(fan, dV_fan)
        self.efficiency_coeffs = self._fitted(fan, "efficiency")
        return cubic_function(dV_fan, *self.efficiency_coeffs)

    def get_pressure(self, fan, dV_fan):
        """Fitted fan pressure rise [Pa] inside the catalog flow range."""
        if "pressure" not in fan:
            raise ValueError("Selected fan does not have pressure data.")
        dV_fan = self._flow_as_float64(dV_fan)
        self._check_in_catalog(fan, dV_fan)
        self.pressure_coeffs = self._fitted(fan, "pressure")
        return cubic_function(dV_fan, *self.pressure_coeffs)

    def get_power(self, fan, dV_fan):
        """Fan electrical power [W] at volume flow ``dV_fan`` [m3/s].

        See the class docstring for the domain rules; the result is never
        negative.  ``dV_fan`` must be a real scalar (:func:`~enex_analysis._inputs.as_python_float`):
        ``bool``, strings, complex numbers and arrays raise :class:`TypeError`.  A bare ``float()``
        used to turn ``True`` into 1 m3/s (271.53 W for fan 1).
        """
        dV_fan = as_python_float("dV_fan", dV_fan)
        q_min, q_max = _flow_domain(fan)
        if not (0.0 <= dV_fan <= q_max):
            raise ValueError(f"fan flow {dV_fan} m3/s must lie in [0, {q_max}] m3/s (catalog maximum)")
        if dV_fan == 0.0:
            return 0.0
        if "efficiency" in fan and "pressure" in fan:
            if dV_fan < q_min:
                # Fan affinity laws on a quadratic system curve: P ~ dV**3.
                return self.get_power(fan, q_min) * (dV_fan / q_min) ** 3
            eff = self.get_efficiency(fan, dV_fan)
            pressure = self.get_pressure(fan, dV_fan)
            power = pressure * dV_fan / eff
        elif "power" in fan:
            if dV_fan < q_min:
                return self.get_power(fan, q_min) * (dV_fan / q_min) ** 3
            self.power_coeffs = self._fitted(fan, "power", model="quartic")
            power = max(float(quartic_function(dV_fan, *self.power_coeffs)), 0.0)
        else:
            raise ValueError("Fan must have either ('efficiency' + 'pressure') or 'power' data to compute power.")
        if not power >= 0.0:
            raise ValueError(f"fan curve gave non-physical power {power} W at {dV_fan} m3/s")
        return float(power)

    def monotone_breakpoints(self, fan, slope):
        """Flows [m3/s] that split ``[0, catalog maximum]`` into pieces on which
        ``get_power(fan, dV) - slope * dV`` is monotone.

        The returned sorted list holds 0, the smallest and largest catalog
        flows, and every flow where the derivative of the fan power equals
        ``slope`` or the power curve is not smooth (the affinity-law segment
        joint, the zero floor of a power-curve fan).  These are polynomial
        roots of the fitted curves, so no critical point is missed: a function
        of the form ``a * dV - get_power(fan, dV)`` changes sign at most once
        between consecutive breakpoints.

        ``slope`` [W/(m3/s)] is converted to a Python ``float`` first: with a
        NumPy ``float16`` slope of 400 the affinity breakpoint of fan 1 was
        computed in float16 (0.38701171875 instead of 0.38706478885 m3/s), so
        the piece around it was not monotone.  A NaN or infinite ``slope`` raises
        :class:`ValueError` naming it (it failed inside the linear algebra of the
        root finder), and so does a finite one too large in magnitude for the
        root finder (``1.7e308`` for fan 3); a negative finite slope, as for
        cooling, is valid.
        """
        slope = as_python_float("slope", slope)
        if not math.isfinite(slope):
            raise ValueError(f"Fan.monotone_breakpoints: slope must be finite, got {slope!r} W/(m3/s)")
        q_min, q_max = _flow_domain(fan)
        points = {0.0, q_min, q_max}
        E_min = self.get_power(fan, q_min)
        if E_min > 0.0 and slope > 0.0:
            # Affinity segment E = E_min (dV/q_min)**3 has dE/ddV = slope here.
            points.add(q_min * float(np.sqrt(slope * q_min / (3.0 * E_min))))
        if "efficiency" in fan and "pressure" in fan:
            pressure = Polynomial(self._fitted(fan, "pressure")[::-1])
            eff = Polynomial(self._fitted(fan, "efficiency")[::-1])
            air_power = pressure * Polynomial([0.0, 1.0])
            # d/ddV (air_power / eff) = slope, cleared of the eff**2 denominator.
            polys = [air_power.deriv() * eff - air_power * eff.deriv() - slope * eff**2, eff]
        elif "power" in fan:
            power = Polynomial(self._fitted(fan, "power", model="quartic")[::-1])
            polys = [power.deriv() - slope, power]
        else:
            raise ValueError("Fan must have either ('efficiency' + 'pressure') or 'power' data to compute power.")
        for poly in polys:
            # At |slope| = 1.7e308 the companion matrix of P'(dV) - slope (fan 3) overflows and eigvals raises.
            with np.errstate(over="ignore"):
                try:
                    roots = poly.roots()
                except np.linalg.LinAlgError as error:
                    raise ValueError(
                        f"Fan.monotone_breakpoints: slope = {slope!r} W/(m3/s) is too large in magnitude for float64 "
                        f"to find where the fan power derivative equals it ({error})"
                    ) from error
            for root in roots:
                # Keep near-real roots too: an extra breakpoint only refines the split.
                if abs(root.imag) <= 1e-6 * (1.0 + abs(root.real)):
                    points.add(float(root.real))
        return sorted(q for q in points if 0.0 <= q <= q_max)

    def show_graph(self):
        """Plot flow-rate vs pressure and efficiency curves of the catalog fans.

        Raw datapoints are shown as dots; cubic curve fits as lines.  Each panel
        shows the fans that tabulate its quantity; a fan given only as a power
        curve (``fan3``) has neither and appears in neither panel.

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
            fig, axes = plt.subplots(1, 2, figsize=(15 / 2.54, 5 / 2.54))  # 15 cm x 5 cm

            # 그래프 색상 설정
            scatter_colors = ["oc.red3", "oc.blue3", "oc.green3", "oc.orange3"]
            plot_colors = ["oc.red6", "oc.blue6", "oc.green6", "oc.orange6"]

            data_pairs = [
                ("pressure", "Pressure [Pa]", "Flow Rate vs Pressure"),
                ("efficiency", "Efficiency [-]", "Flow Rate vs Efficiency"),
            ]

            for ax, (key, ylabel, title) in zip(axes, data_pairs, strict=False):
                print(f"\n{'=' * 10} {title} {'=' * 10}")
                for i, fan in enumerate(self.fan_list):
                    if key not in fan:
                        continue
                    # 원본 데이터 (dot 형태)
                    ax.scatter(
                        fan["flow rate"],
                        fan[key],
                        label=f"Fan {i + 1} Data",
                        color=scatter_colors[i],
                        s=2,
                    )

                    # 곡선 피팅 수행
                    coeffs, _ = curve_fit(cubic_function, fan["flow rate"], fan[key])
                    flow_range = np.linspace(min(fan["flow rate"]), max(fan["flow rate"]), 100)
                    fitted_values = cubic_function(flow_range, *coeffs)

                    # 피팅된 곡선 (line 형태)
                    ax.plot(
                        flow_range,
                        fitted_values,
                        label=f"Fan {i + 1} Fit",
                        color=plot_colors[i],
                        linestyle="-",
                    )
                    a, b, c, d = coeffs
                    print(f"fan {i + 1}: {a:.4f}x³ + {b:.4f}x² + {c:.4f}x + {d:.4f}")

                ax.set_xlabel("Flow Rate [m$^3$/s]", fontsize=dm.fs(0.5))
                ax.set_ylabel(ylabel, fontsize=dm.fs(0.5))
                ax.set_title(title, fontsize=dm.fs(0.5))
                ax.legend()

            plt.subplots_adjust(wspace=0.3)
            dm.simple_layout(fig, margin=0.05)  # 5 % of the figure on every side
            pin_tick_label_sizes(fig)
            plt.show()
