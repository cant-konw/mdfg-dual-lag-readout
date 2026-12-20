import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def make_panel():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.fontsize": 8.3,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    figure, axis = plt.subplots(figsize=(3.25, 1.62))
    figure.subplots_adjust(left=0.145, right=0.978, bottom=0.245, top=0.80)
    axis.tick_params(pad=2)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dedede", linewidth=0.50)
    return figure, axis
