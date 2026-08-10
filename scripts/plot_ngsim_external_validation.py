"""Plot the NGSIM external-validation sensitivity results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

WIDTH_IN = 190.0 / 25.4
COLORS = {6.0: "#0072B2", 7.5: "#E69F00", 9.0: "#009E73"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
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


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    configure_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 3.0), constrained_layout=True, sharex=True
    )
    for ax, mapping, panel in zip(axes, ("mcmurry", "nhtsa"), ("a", "b"), strict=True):
        entries = [
            entry for entry in payload["analyses"] if entry["injury_mapping"] == mapping
        ]
        for deceleration in (6.0, 7.5, 9.0):
            selected = sorted(
                (
                    entry
                    for entry in entries
                    if entry["deceleration_mps2"] == deceleration
                ),
                key=lambda entry: entry["ttc_threshold_s"],
            )
            x = [entry["ttc_threshold_s"] for entry in selected]
            y = [100.0 * entry["selection_shift"] for entry in selected]
            ax.plot(
                x,
                y,
                color=COLORS[deceleration],
                marker="o",
                linewidth=1.1,
                markersize=4,
            )
        central = next(
            entry
            for entry in entries
            if entry["deceleration_mps2"] == 7.5 and entry["ttc_threshold_s"] == 0.55
        )
        interval = central["selection_interval_95"]
        point = 100.0 * central["selection_shift"]
        ax.errorbar(
            [0.55],
            [point],
            yerr=[
                [point - 100.0 * interval["lower"]],
                [100.0 * interval["upper"] - point],
            ],
            color="#222222",
            capsize=2.5,
            elinewidth=1.0,
            marker="none",
            zorder=5,
        )
        ax.axhline(0, color="#555555", linestyle="--", linewidth=0.8)
        ax.set_xticks((0.45, 0.55, 0.60))
        ax.set_xlabel("TTC trigger threshold (s)")
        ax.set_title(
            f"({panel}) {'McMurry' if mapping == 'mcmurry' else 'NHTSA'} mapping"
        )
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.5)
    axes[0].set_ylabel("Selection shift (percentage points)")
    fig.legend(
        handles=[
            Line2D([], [], color=COLORS[value], marker="o", label=f"{value:g} m/s²")
            for value in (6.0, 7.5, 9.0)
        ],
        loc="outside lower center",
        frameon=False,
        ncol=3,
        title="Braking deceleration",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".svg"):
        fig.savefig(args.output.with_suffix(suffix))
    fig.savefig(args.output.with_suffix(".png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
