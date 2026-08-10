"""Generate publication figures from fixed analysis outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle

WIDTH_IN = 190.0 / 25.4
COLORS = {
    "mcmurry": "#0072B2",
    "nhtsa": "#D55E00",
    "selection": "#E69F00",
    "mitigation": "#0072B2",
    "created": "#CC79A7",
}

FAMILY_LABELS = {
    "crossing-ttc": "Crossing TTC",
    "crossing-stopping": "Crossing stopping envelope",
    "rear-end-ttc": "Rear-end TTC",
    "cut-in-v2-ttc": "Cut-in v2 TTC",
}

SYNTHESIS_FAMILY_LABELS = {
    "crossing-ttc": "Crossing TTC",
    "crossing-stopping-envelope": "Crossing stopping envelope",
    "rear-end-ttc": "Rear-end TTC",
    "cut-in-v2-ttc": "Cut-in v2 TTC",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simultaneous", type=Path, required=True)
    parser.add_argument("--synthesis", type=Path, required=True)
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
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_figure(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(WIDTH_IN, fig.get_size_inches()[1])
    for extension in ("pdf", "svg"):
        fig.savefig(base.with_suffix(f".{extension}"), bbox_inches=None)
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches=None)
    plt.close(fig)


def _box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str,
    edgecolor: str = "#4D4D4D",
    fontsize: float = 7.2,
    hatch: str | None = None,
) -> None:
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.0,
        hatch=hatch,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#222222",
    )


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=9,
            linewidth=1.0,
            color="#555555",
            connectionstyle="arc3,rad=0.0",
        )
    )


def _vehicle(
    ax: plt.Axes,
    xy: tuple[float, float],
    *,
    width: float = 0.16,
    height: float = 0.09,
    color: str,
    label: str,
    angle: float = 0,
) -> None:
    vehicle = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.01,rounding_size=0.015",
        facecolor=color,
        edgecolor="#333333",
        linewidth=0.9,
    )
    transform = matplotlib.transforms.Affine2D().rotate_deg_around(
        xy[0] + width / 2, xy[1] + height / 2, angle
    )
    vehicle.set_transform(transform + ax.transData)
    ax.add_patch(vehicle)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        label,
        ha="center",
        va="center",
        fontsize=6.8,
        color="white" if color != "#D9D9D9" else "#222222",
        fontweight="bold",
        transform=transform + ax.transData,
    )


def _scenario_panel_base(ax: plt.Axes, title: str) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, loc="left", fontweight="bold", pad=4)


def plot_scenario_mechanisms(output_dir: Path) -> None:
    """Draw the three frozen scenario families and their intervention probes."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_IN, 3.2), constrained_layout=True)

    # Crossing conflict: orthogonal paths share a conflict point.
    ax = axes[0]
    _scenario_panel_base(ax, "(a) Crossing")
    ax.add_patch(Rectangle((0.02, 0.48), 0.96, 0.22, color="#F2F2F2", zorder=0))
    ax.add_patch(Rectangle((0.45, 0.28), 0.22, 0.62, color="#F2F2F2", zorder=0))
    ax.plot([0.02, 0.98], [0.59, 0.59], "--", color="#B0B0B0", linewidth=0.8)
    ax.plot([0.56, 0.56], [0.28, 0.90], "--", color="#B0B0B0", linewidth=0.8)
    _vehicle(ax, (0.14, 0.535), color=COLORS["mcmurry"], label="Ego")
    _vehicle(ax, (0.51, 0.77), width=0.10, height=0.16, color="#777777", label="Other")
    _arrow(ax, (0.31, 0.58), (0.49, 0.58))
    _arrow(ax, (0.56, 0.76), (0.56, 0.65))
    ax.scatter([0.56], [0.59], marker="x", s=45, linewidths=1.5, color="#D55E00")
    ax.text(0.59, 0.62, "conflict point", fontsize=6.8, color="#555555")
    ax.annotate(
        "$d_{ego}=22$--$42$ m",
        xy=(0.38, 0.52),
        xytext=(0.15, 0.42),
        arrowprops={"arrowstyle": "-[", "color": "#777777", "lw": 0.7},
        fontsize=6.8,
    )
    ax.text(
        0.03,
        0.22,
        "Collision-course gate\nTTC: 0.55/0.60/0.65 s\nor stopping envelope $v^2/(2a)$",
        fontsize=7.0,
        va="top",
    )

    # Rear-end conflict: a closing ego responds to prescribed lead braking.
    ax = axes[1]
    _scenario_panel_base(ax, "(b) Rear-end")
    ax.add_patch(Rectangle((0.02, 0.42), 0.96, 0.30, color="#F2F2F2", zorder=0))
    ax.plot([0.02, 0.98], [0.57, 0.57], "--", color="#B0B0B0", linewidth=0.8)
    _vehicle(ax, (0.14, 0.525), color=COLORS["mcmurry"], label="Ego")
    _vehicle(ax, (0.68, 0.525), color="#777777", label="Lead")
    _arrow(ax, (0.31, 0.57), (0.46, 0.57))
    ax.annotate(
        "20--45 m headway",
        xy=(0.47, 0.49),
        xytext=(0.47, 0.39),
        ha="center",
        arrowprops={"arrowstyle": "-[", "color": "#777777", "lw": 0.7},
        fontsize=6.8,
    )
    ax.annotate(
        "lead brake\n5--10 m/s$^2$",
        xy=(0.76, 0.64),
        xytext=(0.76, 0.86),
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "-|>", "color": "#D55E00", "lw": 0.9},
        fontsize=6.8,
        color="#A34200",
    )
    ax.text(
        0.03,
        0.22,
        "Closing-speed conflict\nLead braking begins at 0.5--1.5 s\nTTC trigger: 0.45/0.55/0.60 s",
        fontsize=7.0,
        va="top",
    )

    # Cut-in conflict: the challenger follows a bounded smooth lane change.
    ax = axes[2]
    _scenario_panel_base(ax, "(c) Cut-in")
    ax.add_patch(Rectangle((0.02, 0.36), 0.96, 0.46, color="#F2F2F2", zorder=0))
    for y in (0.51, 0.67):
        ax.plot([0.02, 0.98], [y, y], "--", color="#B0B0B0", linewidth=0.8)
    _vehicle(ax, (0.15, 0.455), color=COLORS["mcmurry"], label="Ego")
    _vehicle(ax, (0.57, 0.665), color=COLORS["selection"], label="Cut-in")
    _arrow(ax, (0.32, 0.50), (0.47, 0.50))
    ax.add_patch(
        FancyArrowPatch(
            (0.64, 0.67),
            (0.83, 0.50),
            arrowstyle="-|>",
            mutation_scale=9,
            connectionstyle="arc3,rad=0.22",
            linewidth=1.2,
            color="#A34200",
        )
    )
    ax.text(0.68, 0.83, "3.5-m smoothstep", fontsize=6.8, ha="center")
    ax.text(0.68, 0.29, "$20$--$42$ m initial center gap", fontsize=6.8, ha="center")
    ax.text(
        0.03,
        0.22,
        "Bounded lane-change path\nDuration: 2.8--4.0 s; peak $a_y\\leq2.679$ m/s$^2$\nTTC trigger: 0.80/0.90/0.95 s",
        fontsize=7.0,
        va="top",
    )

    fig.text(
        0.5,
        0.005,
        "Schematics show the frozen conflict mechanisms and intervention probes; geometry is not to scale.",
        ha="center",
        fontsize=7.2,
        color="#444444",
    )
    save_figure(fig, output_dir / "F2-scenario-mechanisms-intervention-probes")


def plot_f1(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.55), constrained_layout=True)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.12, 0.92, "(a) Seed-matched evaluation", ha="center", fontsize=9)
    ax.text(0.52, 0.92, "(b) Collision principal strata", ha="center", fontsize=9)
    ax.text(0.86, 0.92, "(c) Component attribution", ha="center", fontsize=9)

    _box(
        ax,
        (0.02, 0.42),
        0.16,
        0.19,
        "Exogenous scenario i\nFixed seed and\nparameters",
        facecolor="#F0F0F0",
    )
    _box(
        ax,
        (0.23, 0.64),
        0.16,
        0.15,
        "Baseline z=0\nCollision C(0)\nRisk Y(0) if C(0)=1",
        facecolor="#E6F2FA",
    )
    _box(
        ax,
        (0.23, 0.24),
        0.16,
        0.15,
        "Intervention z=1\nCollision C(1)\nRisk Y(1) if C(1)=1",
        facecolor="#FFF2CC",
    )
    _arrow(ax, (0.18, 0.52), (0.23, 0.71))
    _arrow(ax, (0.18, 0.50), (0.23, 0.32))
    ax.text(
        0.205,
        0.50,
        "same exposure",
        ha="center",
        va="center",
        fontsize=6.4,
        rotation=90,
        color="#555555",
    )

    matrix_x, matrix_y = 0.46, 0.28
    cell_w, cell_h = 0.13, 0.22
    ax.text(matrix_x + cell_w, 0.82, "Intervention collision C(1)", ha="center")
    ax.text(matrix_x + 0.5 * cell_w, 0.77, "Yes", ha="center", fontsize=7)
    ax.text(matrix_x + 1.5 * cell_w, 0.77, "No", ha="center", fontsize=7)
    ax.text(
        0.405,
        matrix_y + cell_h,
        "Baseline C(0)",
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.5,
    )
    ax.text(0.452, matrix_y + 1.5 * cell_h, "Yes", ha="right", fontsize=7)
    ax.text(0.452, matrix_y + 0.5 * cell_h, "No", ha="right", fontsize=7)
    cells = (
        (matrix_x, matrix_y + cell_h, "Always\ncollision\n(1,1)", "#B3D9F2", None),
        (
            matrix_x + cell_w,
            matrix_y + cell_h,
            "Prevented\ncollision\n(1,0)",
            "#B8E0B8",
            None,
        ),
        (matrix_x, matrix_y, "Created\ncollision\n(0,1)", "#E8C1D9", "//"),
        (
            matrix_x + cell_w,
            matrix_y,
            "Never\ncollision\n(0,0)",
            "#E5E5E5",
            None,
        ),
    )
    for x, y, label, color, hatch in cells:
        ax.add_patch(
            Rectangle(
                (x, y),
                cell_w,
                cell_h,
                facecolor=color,
                edgecolor="white",
                linewidth=1.5,
                hatch=hatch,
            )
        )
        ax.text(
            x + cell_w / 2,
            y + cell_h / 2,
            label,
            ha="center",
            va="center",
            fontsize=7.2,
        )
    _arrow(ax, (0.395, 0.71), (0.455, 0.65))
    _arrow(ax, (0.395, 0.32), (0.455, 0.39))

    _box(
        ax,
        (0.77, 0.57),
        0.21,
        0.22,
        "Exact conditional identity\n\n"
        r"$\Delta_{cond}=S+M+G$"
        "\nselection + mitigation\n+ created-event mixing",
        facecolor="#FAFAFA",
        fontsize=7.4,
    )
    _box(
        ax,
        (0.77, 0.24),
        0.21,
        0.23,
        "Minimum reporting set\n\nCollision incidence\nExposure expected harm\n"
        "Always-collision mitigation\nCreated-event analysis",
        facecolor="#F7F3E8",
        fontsize=7.1,
    )
    _arrow(ax, (0.73, 0.61), (0.77, 0.68))
    _arrow(ax, (0.73, 0.39), (0.77, 0.35))
    save_figure(fig, output_dir / "F1-paired-principal-strata-pipeline")


def plot_f2(simultaneous_path: Path, output_dir: Path) -> None:
    payload = json.loads(simultaneous_path.read_text(encoding="utf-8"))
    entries = {
        (entry["contrast_id"], entry["injury_mapping"]): entry
        for entry in payload["entries"]
    }
    order = list(FAMILY_LABELS)
    y_positions = list(reversed(range(len(order))))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.55), constrained_layout=True)

    for mapping, offset, marker in (
        ("mcmurry", 0.12, "o"),
        ("nhtsa", -0.12, "s"),
    ):
        for contrast_id, y_position in zip(order, y_positions, strict=True):
            entry = entries[(contrast_id, mapping)]
            point = 100.0 * entry["selection_shift"]
            interval = entry["simultaneous_interval"]
            lower = 100.0 * interval["lower"]
            upper = 100.0 * interval["upper"]
            ax.errorbar(
                point,
                y_position + offset,
                xerr=[[point - lower], [upper - point]],
                fmt=marker,
                markersize=5,
                color=COLORS[mapping],
                markerfacecolor="white" if mapping == "nhtsa" else COLORS[mapping],
                markeredgewidth=1.1,
                capsize=2.5,
                elinewidth=1.2,
            )

    ax.axvline(0, color="#4D4D4D", linewidth=0.9, linestyle="--")
    ax.set_yticks(y_positions, [FAMILY_LABELS[item] for item in order])
    ax.set_xlabel("Selection shift in modeled MAIS3+ probability (percentage points)")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS["mcmurry"],
                marker="o",
                linestyle="none",
                label="McMurry mapping",
            ),
            Line2D(
                [],
                [],
                color=COLORS["nhtsa"],
                marker="s",
                markerfacecolor="white",
                linestyle="none",
                label="NHTSA mapping",
            ),
        ],
        loc="lower right",
        frameon=False,
    )
    save_figure(fig, output_dir / "F2-simultaneous-primary-selection")


def _central_entries(synthesis_path: Path) -> dict[tuple[str, str], dict]:
    payload = json.loads(synthesis_path.read_text(encoding="utf-8"))
    central = {
        "crossing-ttc": ("ttc-step005", "ttc-0.60"),
        "crossing-stopping-envelope": ("stop-step005", "stop-a16"),
        "rear-end-ttc": ("rear-end-step005", "ttc-0.55"),
        "cut-in-v2-ttc": ("cut-in-v2-step005", "ttc-0.90"),
    }
    selected = {}
    for entry in payload["entries"]:
        key = central.get(entry["family"])
        if key is None or (entry["cell_id"], entry["arm"]) != key:
            continue
        selected[(entry["family"], entry["injury_mapping"])] = entry
    return selected


def _arm_label(family: str, arm: str) -> str:
    if family == "crossing-stopping-envelope":
        return f"a={arm.removeprefix('stop-a')}"
    return f"TTC {arm.removeprefix('ttc-')} s"


def plot_f3(synthesis_path: Path, output_dir: Path) -> None:
    payload = json.loads(synthesis_path.read_text(encoding="utf-8"))
    family_order = list(SYNTHESIS_FAMILY_LABELS)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(WIDTH_IN, 4.8),
        constrained_layout=True,
    )
    offsets = {
        ("mcmurry", "005"): -0.18,
        ("mcmurry", "010"): -0.06,
        ("nhtsa", "005"): 0.06,
        ("nhtsa", "010"): 0.18,
    }

    for panel_index, (ax, family) in enumerate(
        zip(axes.flat, family_order, strict=True)
    ):
        family_entries = [
            entry for entry in payload["entries"] if entry["family"] == family
        ]
        arms = sorted(
            {entry["arm"] for entry in family_entries},
            key=lambda arm: float(arm.split("-")[-1].removeprefix("a")),
        )
        arm_positions = {arm: position for position, arm in enumerate(arms)}
        for entry in family_entries:
            step = "005" if "step005" in entry["cell_id"] else "010"
            mapping = entry["injury_mapping"]
            point = 100.0 * entry["selection_shift"]
            interval = entry["selection_interval_95"]
            lower = 100.0 * interval["lower_95"]
            upper = 100.0 * interval["upper_95"]
            filled = step == "005"
            ax.errorbar(
                arm_positions[entry["arm"]] + offsets[(mapping, step)],
                point,
                yerr=[[point - lower], [upper - point]],
                fmt="o" if mapping == "mcmurry" else "s",
                markersize=4.2,
                color=COLORS[mapping],
                markerfacecolor=COLORS[mapping] if filled else "white",
                markeredgewidth=0.9,
                capsize=1.8,
                elinewidth=0.9,
            )
        ax.axhline(0, color="#4D4D4D", linewidth=0.8, linestyle="--")
        ax.set_xticks(
            range(len(arms)), [_arm_label(family, arm) for arm in arms], rotation=0
        )
        ax.set_ylabel("Selection shift (percentage points)")
        ax.set_title(f"({chr(97 + panel_index)}) {SYNTHESIS_FAMILY_LABELS[family]}")
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.5)
        ax.margins(x=0.14, y=0.18)

    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                color=COLORS["mcmurry"],
                marker="o",
                linestyle="none",
                label="McMurry, 0.05 s",
            ),
            Line2D(
                [],
                [],
                color=COLORS["mcmurry"],
                marker="o",
                markerfacecolor="white",
                linestyle="none",
                label="McMurry, 0.10 s",
            ),
            Line2D(
                [],
                [],
                color=COLORS["nhtsa"],
                marker="s",
                linestyle="none",
                label="NHTSA, 0.05 s",
            ),
            Line2D(
                [],
                [],
                color=COLORS["nhtsa"],
                marker="s",
                markerfacecolor="white",
                linestyle="none",
                label="NHTSA, 0.10 s",
            ),
        ],
        loc="outside lower center",
        frameon=False,
        ncol=4,
    )
    save_figure(fig, output_dir / "F3-selection-polarity-sensitivity")


def plot_f4(synthesis_path: Path, output_dir: Path) -> None:
    selected = _central_entries(synthesis_path)
    family_order = [
        "crossing-ttc",
        "crossing-stopping-envelope",
        "rear-end-ttc",
        "cut-in-v2-ttc",
    ]
    labels = [
        "Crossing TTC",
        "Crossing stopping envelope",
        "Rear-end TTC",
        "Cut-in v2 TTC",
    ]
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(WIDTH_IN, 3.85),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for ax, mapping, panel in zip(axes, ("mcmurry", "nhtsa"), ("a", "b"), strict=True):
        for y_position, family in enumerate(reversed(family_order)):
            entry = selected[(family, mapping)]
            denominator = abs(entry["net_conditional_shift"])
            components = (
                ("mitigation", entry["mitigation_shift"] / denominator),
                ("selection", entry["selection_shift"] / denominator),
                ("created", entry["created_mixture_shift"] / denominator),
            )
            negative_left = 0.0
            positive_left = 0.0
            for component, value in components:
                if abs(value) < 1e-12:
                    continue
                left = negative_left if value < 0 else positive_left
                ax.barh(
                    y_position,
                    value,
                    left=left,
                    height=0.58,
                    color=COLORS[component],
                    edgecolor="white",
                    linewidth=0.5,
                    hatch="//" if component == "created" else None,
                )
                if value < 0:
                    negative_left += value
                else:
                    positive_left += value
            attribution = 100.0 * entry["absolute_attribution_fraction"]
            created_count = entry["n_created_collisions"]
            net_pp = 100.0 * entry["net_conditional_shift"]
            annotation = f"{attribution:.1f}% attributed; net {net_pp:+.3f} pp"
            if created_count:
                annotation += f"; C={created_count}"
            ax.text(
                0.03,
                y_position + 0.33,
                annotation,
                fontsize=6.2,
                ha="left",
                va="bottom",
                color="#333333",
            )
        ax.axvline(0, color="#4D4D4D", linewidth=0.8)
        ax.axvline(-1, color="#777777", linewidth=0.8, linestyle="--")
        ax.set_title(
            f"({panel}) {'McMurry' if mapping == 'mcmurry' else 'NHTSA'} mapping"
        )
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.5)
        ax.set_xlabel("Component / |naive conditional shift|")

    axes[0].set_yticks(range(4), list(reversed(labels)))
    axes[0].set_xlim(-1.8, 0.85)
    fig.legend(
        handles=[
            Patch(color=COLORS["mitigation"], label="Always-collision mitigation (M)"),
            Patch(color=COLORS["selection"], label="Selection (S)"),
            Patch(
                facecolor=COLORS["created"],
                hatch="//",
                label="Created-event mixture (G)",
            ),
        ],
        loc="outside lower center",
        frameon=False,
        ncol=3,
    )
    save_figure(fig, output_dir / "F4-conditional-attribution-decomposition")


def main() -> None:
    args = parse_args()
    configure_style()
    plot_f1(args.output_dir)
    plot_scenario_mechanisms(args.output_dir)
    plot_f2(args.simultaneous, args.output_dir)
    plot_f3(args.synthesis, args.output_dir)
    plot_f4(args.synthesis, args.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "figures": ["F1", "F2-scenario", "F2", "F3", "F4"],
            }
        )
    )


if __name__ == "__main__":
    main()
