"""Plot paired relative trajectories for intervention-created cut-in events."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

WIDTH_IN = 190.0 / 25.4
BASELINE_COLOR = "#666666"
INTERVENTION_COLOR = "#0072B2"
COLLISION_COLOR = "#D55E00"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(WIDTH_IN, 6.0)
    for extension in ("pdf", "svg"):
        fig.savefig(base.with_suffix(f".{extension}"), bbox_inches=None)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches=None)
    plt.close(fig)


def read_trace(path: Path) -> dict[tuple[str, int, str], list[dict[str, float]]]:
    grouped: dict[tuple[str, int, str], list[dict[str, float]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["cell_id"], int(row["seed"]), row["arm"])
            grouped[key].append(
                {
                    "step": float(row["step"]),
                    "time_s": float(row["time_s"]),
                    "relative_longitudinal_m": float(row["relative_longitudinal_m"]),
                    "relative_lateral_m": float(row["relative_lateral_m"]),
                    "intervention_triggered": float(
                        row["intervention_triggered"].lower() == "true"
                    ),
                    "crash_vehicle": float(row["crash_vehicle"].lower() == "true"),
                }
            )
    return grouped


def main() -> None:
    args = parse_args()
    configure_style()
    artifact = json.loads(args.artifact.read_text(encoding="utf-8"))
    grouped = read_trace(args.trace)
    comparisons = [
        row
        for row in artifact["created_event_matched_time_comparisons"]
        if row["arm"] == "ttc-0.90"
    ]
    comparisons.sort(key=lambda row: (row["seed"], row["cell_id"]))
    if len(comparisons) != 5:
        raise ValueError(
            f"expected five unique scenario-step comparisons, found {len(comparisons)}"
        )
    scenario_labels = {
        seed: chr(ord("A") + index)
        for index, seed in enumerate(sorted({int(row["seed"]) for row in comparisons}))
    }

    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
    for ax, comparison in zip(axes.flat, comparisons, strict=False):
        cell_id = comparison["cell_id"]
        seed = int(comparison["seed"])
        baseline = grouped[(cell_id, seed, "none")]
        intervention = grouped[(cell_id, seed, "ttc-0.90")]
        trigger_time = float(comparison["trigger_time_s"])
        collision_time = float(comparison["collision_time_s"])
        window_start = trigger_time - 0.25
        baseline_window = [
            row for row in baseline if window_start <= row["time_s"] <= collision_time
        ]
        intervention_window = [
            row
            for row in intervention
            if window_start <= row["time_s"] <= collision_time
        ]
        ax.add_patch(
            Circle(
                (0.0, 0.0),
                radius=3.0,
                fill=False,
                edgecolor="#BBBBBB",
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )
        )
        ax.plot(
            [row["relative_longitudinal_m"] for row in baseline_window],
            [row["relative_lateral_m"] for row in baseline_window],
            color=BASELINE_COLOR,
            linewidth=1.4,
        )
        ax.plot(
            [row["relative_longitudinal_m"] for row in intervention_window],
            [row["relative_lateral_m"] for row in intervention_window],
            color=INTERVENTION_COLOR,
            linewidth=1.7,
        )
        trigger = next(row for row in intervention if row["time_s"] == trigger_time)
        collision = next(row for row in intervention if bool(row["crash_vehicle"]))
        baseline_matched = next(
            row for row in baseline if row["step"] == collision["step"]
        )
        ax.scatter(
            trigger["relative_longitudinal_m"],
            trigger["relative_lateral_m"],
            s=20,
            facecolor="white",
            edgecolor=INTERVENTION_COLOR,
            linewidth=1.2,
            zorder=4,
        )
        ax.scatter(
            collision["relative_longitudinal_m"],
            collision["relative_lateral_m"],
            s=27,
            color=COLLISION_COLOR,
            marker="X",
            zorder=5,
        )
        ax.scatter(
            baseline_matched["relative_longitudinal_m"],
            baseline_matched["relative_lateral_m"],
            s=22,
            color=BASELINE_COLOR,
            marker="s",
            zorder=4,
        )
        step_label = "0.05 s" if cell_id.endswith("005") else "0.10 s"
        ax.set_title(f"Scenario {scenario_labels[seed]} | {step_label} step")
        ax.axvline(0, color="#DDDDDD", linewidth=0.6)
        ax.axhline(0, color="#DDDDDD", linewidth=0.6)
        ax.grid(color="#E8E8E8", linewidth=0.5, zorder=-1)
        ax.set_xlim(-9.0, 4.0)
        ax.set_ylim(0.0, 3.8)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[
            Line2D([0], [0], color=BASELINE_COLOR, lw=1.4, label="Baseline path"),
            Line2D([0], [0], color=INTERVENTION_COLOR, lw=1.7, label="TTC 0.90 path"),
            Line2D(
                [0],
                [0],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INTERVENTION_COLOR,
                linestyle="none",
                label="Brake trigger",
            ),
            Line2D(
                [0],
                [0],
                marker="X",
                color=COLLISION_COLOR,
                linestyle="none",
                label="Intervention collision",
            ),
            Line2D(
                [0],
                [0],
                marker="s",
                color=BASELINE_COLOR,
                linestyle="none",
                label="Baseline at matched time",
            ),
            Line2D(
                [0],
                [0],
                color="#BBBBBB",
                linestyle="--",
                label="3 m TTC gate (not contact model)",
            ),
        ],
        loc="center",
        frameon=False,
    )
    fig.supxlabel("Challenger minus ego longitudinal position (m)", y=0.04)
    fig.supylabel("Challenger minus ego lateral position (m)", x=0.035)
    fig.suptitle(
        "Paired replay shows braking shifts the ego rearward into the lateral merge window",
        y=0.985,
        fontsize=10,
    )
    fig.tight_layout(rect=(0.04, 0.06, 1.0, 0.95), h_pad=1.4, w_pad=1.0)
    save_figure(fig, args.output_dir / "FS1-created-cut-in-trajectory-replay")
    print(
        json.dumps(
            {"panels": len(comparisons), "output_dir": str(args.output_dir.resolve())}
        )
    )


if __name__ == "__main__":
    main()
