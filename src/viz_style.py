"""Shared chart styling, following the project's dataviz skill reference palette.

Categorical hues are used in fixed slot order (never cycled/reassigned) so a
series keeps its color across filtered views. Sequential/diverging ramps are
single/dual-hue by design -- never a rainbow.
"""

import matplotlib.pyplot as plt

CATEGORICAL = [
    "#2a78d6",  # 1 blue
    "#1baf7a",  # 2 aqua
    "#eda100",  # 3 yellow
    "#008300",  # 4 green
    "#4a3aa7",  # 5 violet
    "#e34948",  # 6 red
    "#e87ba4",  # 7 magenta
    "#eb6834",  # 8 orange
]

SEQUENTIAL_BLUE = [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
    "#256abf", "#1c5cab", "#104281", "#0d366b",
]

DIVERGING_BLUE_RED = ["#0d366b", "#256abf", "#6da7ec", "#f0efec", "#e34948", "#c02f2e", "#8a1f1e"]

STATUS = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

INK = {
    "surface": "#fcfcfb",
    "page": "#f9f9f7",
    "primary": "#0b0b0b",
    "secondary": "#52514e",
    "muted": "#898781",
    "gridline": "#e1e0d9",
    "baseline": "#c3c2b7",
}


def apply_matplotlib_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": INK["surface"],
        "axes.facecolor": INK["surface"],
        "axes.edgecolor": INK["baseline"],
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "text.color": INK["primary"],
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "grid.color": INK["gridline"],
        "font.family": "sans-serif",
        "axes.prop_cycle": plt.cycler(color=CATEGORICAL),
        "axes.grid": True,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
