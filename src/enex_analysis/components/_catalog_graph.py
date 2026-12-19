"""Drawing step shared by the Pump and Fan catalogue graphs."""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties


def pin_tick_label_sizes(fig: Figure) -> None:
    """Store the tick-label sizes of the active style on every axis of ``fig``, in points.

    Matplotlib reads ``xtick.labelsize`` and ``ytick.labelsize`` again each time
    it places automatic ticks, since the label size sets how many ticks fit.
    Stored on the axes, the sizes of the drawing style still hold when a window
    or notebook redraws the figure after the style context has ended, so the
    redrawn graph keeps its ticks.
    """
    for ax in fig.axes:
        for axis in ("x", "y"):
            size = FontProperties(size=mpl.rcParams[f"{axis}tick.labelsize"]).get_size_in_points()
            ax.tick_params(axis=axis, which="both", labelsize=size)
