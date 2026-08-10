"""Run the NGSIM natural-trajectory external-data replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from aap_safety_sim.decomposition import (
    PairedPotentialOutcome,
    decompose_principal_strata,
)
from aap_safety_sim.ngsim_validation import (
    NgsimEncounter,
    event_mais3_probability,
    replay_encounter,
)

FT_TO_M = 0.3048
STEP_MS = 100
PRE_MS = 1_000
POST_MS = 4_000
BOOTSTRAP_REPLICATES = 50_000
BOOTSTRAP_SEED = 20_260_807
CENTRAL_THRESHOLD_S = 0.55
CENTRAL_DECELERATION_MPS2 = 7.5
THRESHOLDS_S = (0.45, 0.55, 0.60)
DECELERATIONS_MPS2 = (6.0, 7.5, 9.0)
MAPPINGS = ("mcmurry", "nhtsa")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--duplicate-mode",
        choices=("exclude-all", "keep-first-exact"),
        default="exclude-all",
    )
    parser.add_argument(
        "--ego-acceleration-mode",
        choices=("zero", "bounded-preindex"),
        default="zero",
    )
    parser.add_argument("--collision-clearance-m", type=float, default=0.0)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_and_verify(
    path: Path,
    manifest_path: Path,
    *,
    duplicate_mode: str = "exclude-all",
) -> tuple[pd.DataFrame, dict, dict]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_hash = sha256_file(path)
    if actual_hash != manifest["sha256"]:
        raise ValueError("raw NGSIM extract hash does not match its manifest")
    data = pd.read_csv(
        path,
        usecols=[
            "vehicle_id",
            "frame_id",
            "total_frames",
            "global_time",
            "local_x",
            "local_y",
            "v_length",
            "v_width",
            "v_class",
            "v_vel",
            "lane_id",
            "preceding",
            "space_headway",
            "location",
        ],
        dtype={
            "vehicle_id": "int32",
            "frame_id": "int32",
            "total_frames": "int32",
            "global_time": "int64",
            "local_x": "float32",
            "local_y": "float32",
            "v_length": "float32",
            "v_width": "float32",
            "v_class": "int8",
            "v_vel": "float32",
            "lane_id": "int8",
            "preceding": "int32",
            "space_headway": "float32",
            "location": "category",
        },
    )
    if len(data) != manifest["row_count"]:
        raise ValueError("raw NGSIM extract row count does not match its manifest")
    duplicate_mask = data.duplicated(["vehicle_id", "global_time"], keep=False)
    duplicate_rows = int(duplicate_mask.sum())
    duplicate_keys = int(
        data.loc[duplicate_mask, ["vehicle_id", "global_time"]]
        .drop_duplicates()
        .shape[0]
    )
    duplicate_subset = data.loc[duplicate_mask]
    exact_duplicate_rows = int(
        duplicate_subset.duplicated(list(data.columns), keep=False).sum()
    )
    all_duplicate_key_rows_exact = exact_duplicate_rows == duplicate_rows
    if duplicate_mode == "exclude-all":
        data = data.loc[~duplicate_mask].copy()
        rows_removed = duplicate_rows
    elif duplicate_mode == "keep-first-exact":
        if not all_duplicate_key_rows_exact:
            raise ValueError(
                "conflicting rows found within duplicated vehicle-time keys"
            )
        before = len(data)
        data = data.drop_duplicates(["vehicle_id", "global_time"], keep="first").copy()
        rows_removed = before - len(data)
    else:
        raise ValueError(f"unknown duplicate mode: {duplicate_mode}")
    if set(data["location"].unique()) != {"us-101"}:
        raise ValueError("unexpected location in validation extract")
    data = data.sort_values(["vehicle_id", "global_time"])
    episode_start = (
        data.groupby("vehicle_id", sort=False)["global_time"].diff().ne(STEP_MS)
    )
    data["trajectory_episode"] = episode_start.groupby(data["vehicle_id"]).cumsum()
    data["trajectory_id"] = (
        data["vehicle_id"].astype(str) + "-" + data["trajectory_episode"].astype(str)
    )
    extract_start = int(manifest["start_global_time"])
    duplicate_period_counts: dict[str, int] = {}
    if duplicate_rows:
        relative_period = (
            duplicate_subset["global_time"] - extract_start
        ) // 900_000 + 1
        duplicate_period_counts = {
            f"relative_15min_bin_{int(period)}": int(count)
            for period, count in relative_period.value_counts().sort_index().items()
        }
    integrity = {
        "raw_rows": int(manifest["row_count"]),
        "duplicate_mode": duplicate_mode,
        "duplicate_rows_found": duplicate_rows,
        "duplicate_keys_found": duplicate_keys,
        "exact_duplicate_rows": exact_duplicate_rows,
        "all_duplicate_key_rows_exact": all_duplicate_key_rows_exact,
        "duplicate_rows_by_relative_15min_bin": duplicate_period_counts,
        "duplicate_rows_removed": int(rows_removed),
        "rows_retained": len(data),
        "continuous_trajectory_episodes": int(data["trajectory_id"].nunique()),
    }
    return data, manifest, integrity


def prepare_candidates(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    data = data.sort_values(["trajectory_id", "global_time"]).copy()
    data["speed_mps"] = data["v_vel"] * FT_TO_M
    data["headway_m"] = data["space_headway"] * FT_TO_M
    data["smooth_speed_mps"] = data.groupby("trajectory_id", sort=False)[
        "speed_mps"
    ].transform(lambda values: values.rolling(11, min_periods=11).median())

    leader = data[
        [
            "vehicle_id",
            "trajectory_id",
            "global_time",
            "v_class",
            "lane_id",
            "smooth_speed_mps",
        ]
    ].rename(
        columns={
            "vehicle_id": "preceding",
            "trajectory_id": "leader_trajectory_id",
            "v_class": "leader_class",
            "lane_id": "leader_lane",
            "smooth_speed_mps": "leader_smooth_speed_mps",
        }
    )
    paired = data.merge(leader, on=["preceding", "global_time"], how="inner")
    paired = paired.sort_values(["trajectory_id", "global_time"])
    paired["closing_speed_mps"] = (
        paired["smooth_speed_mps"] - paired["leader_smooth_speed_mps"]
    )
    paired["ttc_s"] = paired["headway_m"] / paired["closing_speed_mps"].where(
        paired["closing_speed_mps"] > 0
    )
    grouped = paired.groupby("trajectory_id", sort=False)
    paired["previous_ttc_s"] = grouped["ttc_s"].shift(1)
    paired["previous_global_time"] = grouped["global_time"].shift(1)
    paired["previous_preceding"] = grouped["preceding"].shift(1)

    candidate_mask = (
        (paired["v_class"] == 2)
        & (paired["leader_class"] == 2)
        & (paired["preceding"] > 0)
        & (paired["lane_id"] == paired["leader_lane"])
        & paired["smooth_speed_mps"].between(10.0, 35.0)
        & paired["closing_speed_mps"].between(1.0, 12.0)
        & paired["headway_m"].between(5.0, 40.0)
        & (paired["ttc_s"] <= 4.0)
        & (paired["previous_ttc_s"] > 4.0)
        & ((paired["global_time"] - paired["previous_global_time"]) == STEP_MS)
        & (paired["preceding"] == paired["previous_preceding"])
    )
    candidates = paired.loc[candidate_mask].drop_duplicates(
        "trajectory_id", keep="first"
    )
    relevant_ids = set(str(value) for value in candidates["trajectory_id"])
    relevant_ids.update(str(value) for value in candidates["leader_trajectory_id"])
    relevant = data[data["trajectory_id"].isin(relevant_ids)]
    trajectories = {
        str(trajectory_id): group.set_index("global_time").sort_index()
        for trajectory_id, group in relevant.groupby("trajectory_id", sort=False)
    }
    return candidates, trajectories


def build_encounters(
    candidates: pd.DataFrame,
    trajectories: dict[str, pd.DataFrame],
    *,
    ego_acceleration_mode: str = "zero",
) -> tuple[list[NgsimEncounter], list[dict], Counter[str]]:
    encounters: list[NgsimEncounter] = []
    ledger: list[dict] = []
    exclusions: Counter[str] = Counter()
    for row in candidates.itertuples(index=False):
        ego_id = int(row.vehicle_id)
        leader_id = int(row.preceding)
        ego_trajectory_id = str(row.trajectory_id)
        leader_trajectory_id = str(row.leader_trajectory_id)
        t0 = int(row.global_time)
        full_times = np.arange(t0 - PRE_MS, t0 + POST_MS + STEP_MS, STEP_MS)
        future_times = np.arange(t0, t0 + POST_MS + STEP_MS, STEP_MS)
        stable_times = np.arange(t0 - PRE_MS, t0 + PRE_MS + STEP_MS, STEP_MS)
        ego = trajectories.get(ego_trajectory_id)
        leader = trajectories.get(leader_trajectory_id)
        if ego is None or leader is None:
            exclusions["missing_vehicle"] += 1
            continue
        if not set(full_times).issubset(ego.index) or not set(full_times).issubset(
            leader.index
        ):
            exclusions["incomplete_window"] += 1
            continue
        ego_window = ego.loc[full_times]
        leader_window = leader.loc[full_times]
        if (
            ego_window["lane_id"].nunique() != 1
            or leader_window["lane_id"].nunique() != 1
            or int(ego_window["lane_id"].iloc[0])
            != int(leader_window["lane_id"].iloc[0])
        ):
            exclusions["lane_instability"] += 1
            continue
        if (
            ego.loc[stable_times, "preceding"].nunique() != 1
            or int(ego.loc[stable_times, "preceding"].iloc[0]) != leader_id
        ):
            exclusions["preceding_instability"] += 1
            continue
        numeric = pd.concat(
            [
                ego_window[
                    ["local_y", "v_length", "v_width", "speed_mps", "smooth_speed_mps"]
                ],
                leader_window[
                    ["local_y", "v_length", "v_width", "speed_mps", "smooth_speed_mps"]
                ],
            ]
        )
        if not np.isfinite(numeric.to_numpy(dtype=float)).all():
            exclusions["nonfinite"] += 1
            continue
        if (
            (numeric[["v_length", "v_width"]] <= 0).any().any()
            or not numeric["speed_mps"].between(0, 45).all()
            or not numeric["smooth_speed_mps"].between(0, 45).all()
        ):
            exclusions["physical_plausibility"] += 1
            continue

        leader_future = leader.loc[future_times]
        if ego_acceleration_mode == "zero":
            baseline_acceleration_mps2 = 0.0
        elif ego_acceleration_mode == "bounded-preindex":
            preindex_speeds = ego.loc[
                np.arange(t0 - PRE_MS, t0 + STEP_MS, STEP_MS),
                "smooth_speed_mps",
            ]
            elapsed_s = (len(preindex_speeds) - 1) * STEP_MS / 1_000
            raw_acceleration = (
                float(preindex_speeds.iloc[-1]) - float(preindex_speeds.iloc[0])
            ) / elapsed_s
            baseline_acceleration_mps2 = float(np.clip(raw_acceleration, -2.0, 2.0))
        else:
            raise ValueError(f"unknown ego acceleration mode: {ego_acceleration_mode}")
        encounter = NgsimEncounter(
            encounter_id=(f"us101-{ego_trajectory_id}-{leader_trajectory_id}-{t0}"),
            step_s=0.1,
            initial_gap_m=float(row.headway_m),
            ego_speed_mps=float(row.smooth_speed_mps),
            leader_positions_m=tuple(
                float(value) * FT_TO_M for value in leader_future["local_y"]
            ),
            leader_speeds_mps=tuple(
                float(value) for value in leader_future["smooth_speed_mps"]
            ),
            baseline_acceleration_mps2=baseline_acceleration_mps2,
        )
        encounters.append(encounter)
        ledger.append(
            {
                "encounter_id": encounter.encounter_id,
                "ego_vehicle_id": ego_id,
                "leader_vehicle_id": leader_id,
                "ego_trajectory_id": ego_trajectory_id,
                "leader_trajectory_id": leader_trajectory_id,
                "index_global_time": t0,
                "lane_id": int(row.lane_id),
                "initial_gap_m": encounter.initial_gap_m,
                "ego_speed_mps": encounter.ego_speed_mps,
                "leader_speed_mps": float(row.leader_smooth_speed_mps),
                "closing_speed_mps": float(row.closing_speed_mps),
                "ttc_s": float(row.ttc_s),
                "baseline_acceleration_mps2": baseline_acceleration_mps2,
            }
        )
    return encounters, ledger, exclusions


def bootstrap_selection_interval(
    rows: list[PairedPotentialOutcome], *, replicates: int, seed: int
) -> tuple[float, float]:
    baseline = np.array(
        [row.baseline_severity if row.baseline_collided else np.nan for row in rows]
    )
    always = np.array(
        [
            row.baseline_severity
            if row.baseline_collided and row.intervention_collided
            else np.nan
            for row in rows
        ]
    )
    rng = np.random.default_rng(seed)
    estimates: list[np.ndarray] = []
    for start in range(0, replicates, 1_000):
        size = min(1_000, replicates - start)
        indices = rng.integers(0, len(rows), size=(size, len(rows)))
        with np.errstate(invalid="ignore"):
            estimates.append(
                np.nanmean(always[indices], axis=1)
                - np.nanmean(baseline[indices], axis=1)
            )
    values = np.concatenate(estimates)
    if not np.isfinite(values).all():
        raise ValueError("bootstrap produced an unsupported resample")
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def analyze(
    encounters: list[NgsimEncounter], *, collision_clearance_m: float = 0.0
) -> tuple[list[dict], list[dict]]:
    baseline_outcomes = {
        encounter.encounter_id: replay_encounter(
            encounter,
            ttc_threshold_s=None,
            deceleration_mps2=0.0,
            collision_clearance_m=collision_clearance_m,
        )
        for encounter in encounters
    }
    arm_rows: list[dict] = []
    analyses: list[dict] = []
    for deceleration in DECELERATIONS_MPS2:
        for threshold in THRESHOLDS_S:
            intervention_outcomes = {
                encounter.encounter_id: replay_encounter(
                    encounter,
                    ttc_threshold_s=threshold,
                    deceleration_mps2=deceleration,
                    collision_clearance_m=collision_clearance_m,
                )
                for encounter in encounters
            }
            for mapping in MAPPINGS:
                paired: list[PairedPotentialOutcome] = []
                for encounter in encounters:
                    baseline = baseline_outcomes[encounter.encounter_id]
                    intervention = intervention_outcomes[encounter.encounter_id]
                    paired.append(
                        PairedPotentialOutcome(
                            exposure_id=encounter.encounter_id,
                            baseline_collided=baseline.collided,
                            baseline_severity=event_mais3_probability(
                                baseline, mapping=mapping
                            ),
                            intervention_collided=intervention.collided,
                            intervention_severity=event_mais3_probability(
                                intervention, mapping=mapping
                            ),
                        )
                    )
                    arm_rows.append(
                        {
                            "encounter_id": encounter.encounter_id,
                            "ttc_threshold_s": threshold,
                            "deceleration_mps2": deceleration,
                            "injury_mapping": mapping,
                            "baseline_collided": baseline.collided,
                            "intervention_collided": intervention.collided,
                            "baseline_collision_time_s": baseline.collision_time_s,
                            "intervention_collision_time_s": intervention.collision_time_s,
                            "baseline_relative_impact_speed_mps": baseline.relative_impact_speed_mps,
                            "intervention_relative_impact_speed_mps": intervention.relative_impact_speed_mps,
                            "baseline_mais3_probability": event_mais3_probability(
                                baseline, mapping=mapping
                            ),
                            "intervention_mais3_probability": event_mais3_probability(
                                intervention, mapping=mapping
                            ),
                        }
                    )
                decomposition = decompose_principal_strata(paired)
                entry = {
                    "ttc_threshold_s": threshold,
                    "deceleration_mps2": deceleration,
                    "injury_mapping": mapping,
                    **asdict(decomposition),
                }
                if (
                    threshold == CENTRAL_THRESHOLD_S
                    and deceleration == CENTRAL_DECELERATION_MPS2
                ):
                    lower, upper = bootstrap_selection_interval(
                        paired,
                        replicates=BOOTSTRAP_REPLICATES,
                        seed=BOOTSTRAP_SEED,
                    )
                    entry["selection_interval_95"] = {"lower": lower, "upper": upper}
                    entry["bootstrap_replicates"] = BOOTSTRAP_REPLICATES
                    entry["bootstrap_seed"] = BOOTSTRAP_SEED
                analyses.append(entry)
    return arm_rows, analyses


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    fieldnames = list(rows[0])
    for row in rows[1:]:
        fieldnames.extend(key for key in row if key not in fieldnames)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_report(payload: dict) -> str:
    central = [
        entry
        for entry in payload["analyses"]
        if entry["ttc_threshold_s"] == CENTRAL_THRESHOLD_S
        and entry["deceleration_mps2"] == CENTRAL_DECELERATION_MPS2
    ]
    scope = payload["raw_manifest"].get("scope", "first15min")
    scope_label = "all-window extension" if scope == "all-us101" else "first window"
    lines = [
        f"# NGSIM US-101 external validation - {scope_label}",
        "",
        f"Raw integrity: `{json.dumps(payload['raw_integrity'], sort_keys=True)}`.",
        f"Eligible encounters: {payload['eligible_encounters']}.",
        f"Protocol candidates before full-window gates: {payload['candidate_encounters']}.",
        f"Exclusions: `{json.dumps(payload['exclusions'], sort_keys=True)}`.",
        "",
        "## Central contrast",
        "",
        "| Mapping | Baseline collisions | Always | Prevented | Created | Selection shift | 95% interval | Harm ratio |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in central:
        interval = entry["selection_interval_95"]
        harm_ratio = (
            entry["intervention_expected_harm"] / entry["baseline_expected_harm"]
        )
        lines.append(
            f"| {entry['injury_mapping']} | {entry['n_always_collision'] + entry['n_prevented_collision']} "
            f"| {entry['n_always_collision']} | {entry['n_prevented_collision']} "
            f"| {entry['n_created_collision']} | {entry['selection_shift']:.6f} "
            f"| [{interval['lower']:.6f}, {interval['upper']:.6f}] "
            f"| {harm_ratio:.4f} |"
        )
    lines.extend(
        [
            "",
            f"Support gate passed: **{payload['support_gate_passed']}**.",
            "",
            "## Interpretation boundary",
            "",
            "These estimates are an empirically parameterized kinematic replay of",
            "natural freeway trajectories. They are not observed crashes, contact-physics",
            "validation, production-system evaluation, or road-effectiveness estimates.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, manifest, raw_integrity = load_and_verify(
        args.input,
        args.manifest,
        duplicate_mode=args.duplicate_mode,
    )
    candidates, trajectories = prepare_candidates(data)
    encounters, ledger, exclusions = build_encounters(
        candidates,
        trajectories,
        ego_acceleration_mode=args.ego_acceleration_mode,
    )
    if not encounters:
        raise ValueError("no eligible encounters")
    arm_rows, analyses = analyze(
        encounters, collision_clearance_m=args.collision_clearance_m
    )
    central = next(
        entry
        for entry in analyses
        if entry["ttc_threshold_s"] == CENTRAL_THRESHOLD_S
        and entry["deceleration_mps2"] == CENTRAL_DECELERATION_MPS2
        and entry["injury_mapping"] == "mcmurry"
    )
    support_gate_passed = (
        central["n_always_collision"] + central["n_prevented_collision"] >= 100
        and central["n_always_collision"] >= 50
    )
    payload = {
        "protocol_version": "1.1.0",
        "analysis_specification": {
            "duplicate_mode": args.duplicate_mode,
            "ego_acceleration_mode": args.ego_acceleration_mode,
            "collision_clearance_m": args.collision_clearance_m,
        },
        "raw_manifest": manifest,
        "raw_integrity": raw_integrity,
        "candidate_encounters": int(len(candidates)),
        "eligible_encounters": len(encounters),
        "exclusions": dict(exclusions),
        "support_gate_passed": support_gate_passed,
        "central_threshold_s": CENTRAL_THRESHOLD_S,
        "central_deceleration_mps2": CENTRAL_DECELERATION_MPS2,
        "analyses": analyses,
    }
    write_csv(args.output_dir / "ngsim-encounter-ledger-v1.csv", ledger)
    write_csv(args.output_dir / "ngsim-arm-outcomes-v1.csv", arm_rows)
    summary_rows = []
    for entry in analyses:
        summary = {
            key: value
            for key, value in entry.items()
            if key not in {"selection_interval_95"}
        }
        interval = entry.get("selection_interval_95")
        summary["selection_interval_lower_95"] = interval["lower"] if interval else None
        summary["selection_interval_upper_95"] = interval["upper"] if interval else None
        writeable = {
            key: value
            for key, value in summary.items()
            if not isinstance(value, (dict, list))
        }
        summary_rows.append(writeable)
    write_csv(args.output_dir / "ngsim-analysis-summary-v1.csv", summary_rows)
    (args.output_dir / "ngsim-external-validation-v1.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "ngsim-external-validation-report-v1.md").write_text(
        render_report(payload), encoding="utf-8"
    )
    print(render_report(payload))


if __name__ == "__main__":
    main()
