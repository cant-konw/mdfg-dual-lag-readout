import csv
from pathlib import Path

from plot_style import make_panel


FIGURES = Path(__file__).resolve().parent
LINES = (
    ("occupancy", "Occupancy", "#4d4d4d", (0, (3.2, 1.6))),
    ("global_1_4", "Original dual lag", "#a24b16", (0, (3.2, 1.1, 0.9, 1.1))),
    ("fixed_1_4", "Fixed-endpoint dual lag", "#005a8d", "-"),
)


def main():
    with (FIGURES / "redrozy_thresholds.csv").open(encoding="utf-8", newline="") as stream:
        points = list(csv.DictReader(stream))
    thresholds = [float(point["threshold"]) for point in points]
    figure, axis = make_panel()
    axis.axvline(0.50, color="#777777", linewidth=0.8, linestyle=":")
    for key, label, color, line_style in LINES:
        f1 = [100 * float(point[key]) for point in points]
        axis.plot(thresholds, f1, color=color, linestyle=line_style, linewidth=1.15, label=label)
    axis.set(xlabel="Shared decision threshold", ylabel="Release weighted F1 (%)")
    axis.set_xticks([0.10, 0.30, 0.50, 0.70, 0.90])
    axis.set_xlim(0.08, 0.92)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 1.015),
                  handlelength=1.5, columnspacing=0.9, handletextpad=0.4)
    figure.subplots_adjust(top=0.77)
    figure.savefig(FIGURES / "redrozy_thresholds.pdf")
    figure.savefig(FIGURES / "redrozy_thresholds.png", dpi=240, facecolor="white")


if __name__ == "__main__":
    main()
