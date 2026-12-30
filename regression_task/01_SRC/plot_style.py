"""One chart style for all notebooks. The colours are the same as in the final presentation."""

import matplotlib.pyplot as plt

BLUE, ORANGE, LIGHT_BLUE = "#44687d", "#c55a11", "#5b9bd5"
GREY, DARK = "#bfbfbf", "#222222"
PALETTE = [BLUE, ORANGE, LIGHT_BLUE, "#7f7f7f", "#d9a441", "#6b8e4e", "#8c5a7d", DARK]

# Fuel groups have the same colours in every chart
FUEL_COLORS = {"Only electricity": LIGHT_BLUE, "Gas": ORANGE, "District steam": DARK}


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#191919", "xtick.color": "#666666",
        "ytick.color": "#666666", "axes.titleweight": "bold", "axes.titlesize": 11,
        "axes.prop_cycle": plt.cycler(color=PALETTE), "legend.frameon": False,
    })
