"""Replay unique cut-in created-collision scenarios with dense paired traces."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from aap_safety_sim.cut_in import CutInConfig, run_cut_in_exposure
from aap_safety_sim.event_log import ExposureEvent, read_events_jsonl

CELLS = (
    ("cut-in-v2-step005", "cut-in-v2-step005-300pairs.jsonl", 0.05),
    ("cut-in-v2-step010", "cut-in-v2-step010-300pairs.jsonl", 0.10),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def config_from_event(event: ExposureEvent) -> CutInConfig:
    parameters = event.scenario_parameters
    if parameters is None:
        raise ValueError("scenario parameters are required")
    return CutInConfig(
        run_id=event.run_id,
        seed=event.exogenous_seed,
        arm=event.arm,
        ego_speed_mps=parameters["ego_speed_mps"],
        challenger_speed_mps=parameters["challenger_speed_mps"],
        initial_center_gap_m=parameters["initial_center_gap_m"],
        cut_in_onset_s=parameters["cut_in_onset_s"],
        cut_in_duration_s=parameters["cut_in_duration_s"],
        collision_distance_m=parameters["collision_distance_m"],
        horizon_s=parameters["horizon_s"],
        decision_step_s=parameters["decision_step_s"],
        lane_change_width_m=parameters["lane_change_width_m"],
        behavior_version=int(parameters["behavior_version"]),
    )


def trace_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    minimum = min(rows, key=lambda row: float(row["pre_center_distance_m"]))
    trigger = next((row for row in rows if bool(row["intervention_triggered"])), None)
    collision = next((row for row in rows if bool(row["crash_vehicle"])), None)
    return {
        "steps": len(rows),
        "minimum_pre_center_distance_m": minimum["pre_center_distance_m"],
        "minimum_pre_center_distance_time_s": minimum["time_s"],
        "trigger_time_s": None if trigger is None else trigger["time_s"],
        "collision_time_s": None if collision is None else collision["time_s"],
        "collision_step": None if collision is None else collision["step"],
    }


def main() -> None:
    args = parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    seeds = sorted(
        int(entry["seed"])
        for entry in audit["created_cut_in_cases"]["unique_seed_recurrence"]
    )
    if len(seeds) != 3:
        raise ValueError(f"expected three unique created-event seeds, found {seeds}")

    replay_records: dict[tuple[str, int, str], dict[str, object]] = {}
    summaries: list[dict[str, object]] = []
    all_trace_rows: list[dict[str, object]] = []

    for cell_id, filename, expected_step in CELLS:
        frozen_events = read_events_jsonl(args.input_dir / filename)
        selected = [event for event in frozen_events if event.exogenous_seed in seeds]
        if len(selected) != 12:
            raise ValueError(
                f"{cell_id}: expected 12 selected events, found {len(selected)}"
            )
        for frozen in selected:
            parameters = frozen.scenario_parameters
            if parameters is None or parameters["decision_step_s"] != expected_step:
                raise ValueError(f"{cell_id}: decision-step mismatch")
            trace: list[dict[str, object]] = []
            replay = run_cut_in_exposure(config_from_event(frozen), trace_rows=trace)
            if replay != frozen:
                frozen_dict = asdict(frozen)
                replay_dict = asdict(replay)
                differences = sorted(
                    key for key in frozen_dict if frozen_dict[key] != replay_dict[key]
                )
                raise ValueError(
                    f"replay mismatch for {cell_id}/{frozen.exogenous_seed}/"
                    f"{frozen.arm}: {differences}"
                )
            key = (cell_id, frozen.exogenous_seed, frozen.arm)
            replay_records[key] = {"event": replay, "trace": trace}
            summaries.append(
                {
                    "cell_id": cell_id,
                    "seed": frozen.exogenous_seed,
                    "arm": frozen.arm,
                    "collided": frozen.collided,
                    "termination_reason": frozen.termination_reason,
                    **trace_summary(trace),
                }
            )
            for row in trace:
                all_trace_rows.append(
                    {"cell_id": cell_id, "seed": frozen.exogenous_seed, **row}
                )

    created_comparisons: list[dict[str, object]] = []
    for summary in summaries:
        if summary["arm"] == "none" or not summary["collided"]:
            continue
        cell_id = str(summary["cell_id"])
        seed = int(summary["seed"])
        arm = str(summary["arm"])
        intervention_trace = replay_records[(cell_id, seed, arm)]["trace"]
        baseline_trace = replay_records[(cell_id, seed, "none")]["trace"]
        if not isinstance(intervention_trace, list) or not isinstance(
            baseline_trace, list
        ):
            raise TypeError("trace storage is invalid")
        collision = next(
            row for row in intervention_trace if bool(row["crash_vehicle"])
        )
        step = int(collision["step"])
        baseline_at_collision = next(
            row for row in baseline_trace if int(row["step"]) == step
        )
        created_comparisons.append(
            {
                "cell_id": cell_id,
                "seed": seed,
                "arm": arm,
                "collision_time_s": collision["time_s"],
                "trigger_time_s": collision["intervention_time_s"],
                "intervention_pre_center_distance_m": collision[
                    "pre_center_distance_m"
                ],
                "baseline_matched_pre_center_distance_m": baseline_at_collision[
                    "pre_center_distance_m"
                ],
                "intervention_relative_longitudinal_m": collision[
                    "relative_longitudinal_m"
                ],
                "baseline_matched_relative_longitudinal_m": baseline_at_collision[
                    "relative_longitudinal_m"
                ],
                "intervention_relative_lateral_m": collision["relative_lateral_m"],
                "baseline_matched_relative_lateral_m": baseline_at_collision[
                    "relative_lateral_m"
                ],
                "ego_longitudinal_shift_due_to_intervention_m": float(
                    collision["ego_longitudinal_target_lane_m"]
                )
                - float(baseline_at_collision["ego_longitudinal_target_lane_m"]),
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    trace_path = args.output_dir / "created-cut-in-trajectory-traces-v1.csv"
    with trace_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_trace_rows[0]))
        writer.writeheader()
        writer.writerows(all_trace_rows)
    artifact = {
        "artifact_type": "created_cut_in_trajectory_replay",
        "version": 1,
        "source_audit": str(args.audit.resolve()),
        "seeds": seeds,
        "cells": [cell[0] for cell in CELLS],
        "arms_per_cell": 4,
        "replays": len(summaries),
        "replay_matches_frozen_event": True,
        "trace_rows": len(all_trace_rows),
        "summaries": summaries,
        "created_event_matched_time_comparisons": created_comparisons,
        "interpretation_boundary": (
            "The replay can describe within-simulator timing and geometry but "
            "does not validate contact mechanics or road transportability."
        ),
    }
    artifact_path = args.output_dir / "created-cut-in-trajectory-replay-v1.json"
    with artifact_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "artifact": str(artifact_path.resolve()),
                "trace": str(trace_path.resolve()),
                "replays": len(summaries),
                "trace_rows": len(all_trace_rows),
                "created_comparisons": len(created_comparisons),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
