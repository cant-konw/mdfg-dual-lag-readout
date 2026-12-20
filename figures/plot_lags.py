import csv
from pathlib import Path

from plot_style import make_panel


FIGURES = Path(__file__).resolve().parent
MARKERS = (
    ("1", "Single lag", "o", "#6b7075"),
    ("2", "Lag pair", "^", "#4f6d86"),
)


def main():
    with (FIGURES / "redrozy_lags.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    figure, axis = make_panel()
    figure.subplots_adjust(top=0.82)
    axis.grid(axis="y", color="#e7e8ea", linewidth=0.45)
    for count, label, marker, color in MARKERS:
        points = [row for row in rows if row["lag_count"] == count and not row["selection"]]
        axis.scatter(
            [100 * float(point["dev_f1"]) for point in points],
            [100 * float(point["release_f1"]) for point in points],
            marker=marker, s=14, facecolors="none", edgecolors=color,
            linewidths=0.8, label=label, zorder=3,
        )
        for point in rows:
            if point["lag_count"] == count and point["selection"]:
                is_reference = point["selection"] == "reference"
                axis.scatter(
                    100 * float(point["dev_f1"]), 100 * float(point["release_f1"]),
                    marker="D" if is_reference else marker, s=27 if is_reference else 22,
                    facecolors="#162a3a", edgecolors="white", linewidths=0.45, zorder=4,
                )
    axis.set(xlim=(82, 84.15), ylim=(73.4, 77.1),
             xlabel="Development F1 (%)", ylabel="Release F1 (%)")
    axis.set_xticks([82, 82.5, 83, 83.5, 84], ["82", "82.5", "83", "83.5", "84"])
    axis.set_yticks([74, 75, 76, 77])
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.54, 0.985),
                  handlelength=1.0, columnspacing=1.4, handletextpad=0.35)
    figure.savefig(FIGURES / "redrozy_lags.pdf")


if __name__ == "__main__":
    main()
