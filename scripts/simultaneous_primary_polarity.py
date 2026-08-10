"""Bonferroni-bootstrap intervals for four central selection-polarity contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from aap_safety_sim.confirmatory_analysis import event_injury_probability
from aap_safety_sim.event_log import read_events_jsonl

CONTRASTS = (
    ("crossing-ttc", "ttc-step005-300pairs.jsonl", "ttc-0.60"),
    ("crossing-stopping", "stop-step005-300pairs.jsonl", "stop-a16"),
    ("rear-end-ttc", "rear-end-step005-300pairs.jsonl", "ttc-0.55"),
    ("cut-in-v2-ttc", "cut-in-v2-step005-300pairs.jsonl", "ttc-0.90"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=50_000)
    return parser.parse_args()


def _selection_samples(
    baseline_severity: np.ndarray,
    always_collision: np.ndarray,
    *,
    replicates: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = baseline_severity.size
    samples = np.empty(replicates, dtype=float)
    offset = 0
    while offset < replicates:
        size = min(1000, replicates - offset)
        indices = rng.integers(0, n, size=(size, n))
        severity = baseline_severity[indices]
        baseline_mask = np.isfinite(severity)
        always_mask = always_collision[indices]
        baseline_mean = np.where(baseline_mask, severity, 0.0).sum(
            axis=1
        ) / baseline_mask.sum(axis=1)
        always_mean = np.where(always_mask, severity, 0.0).sum(
            axis=1
        ) / always_mask.sum(axis=1)
        samples[offset : offset + size] = always_mean - baseline_mean
        offset += size
    return samples


def main() -> None:
    args = parse_args()
    if args.replicates < 10_000:
        raise ValueError("at least 10,000 replicates are required")
    family_size = len(CONTRASTS)
    tail_probability = 0.05 / (2.0 * family_size)
    entries = []
    for mapping_index, mapping in enumerate(("mcmurry", "nhtsa")):
        for contrast_index, (contrast_id, filename, arm) in enumerate(CONTRASTS):
            events = read_events_jsonl(args.input_dir / filename)
            by_key = {(event.pair_id, event.arm): event for event in events}
            pair_ids = sorted(event.pair_id for event in events if event.arm == "none")
            baseline = np.array(
                [
                    np.nan
                    if not by_key[(pair_id, "none")].collided
                    else event_injury_probability(
                        by_key[(pair_id, "none")], mapping=mapping
                    )
                    for pair_id in pair_ids
                ],
                dtype=float,
            )
            always = np.array(
                [
                    by_key[(pair_id, "none")].collided
                    and by_key[(pair_id, arm)].collided
                    for pair_id in pair_ids
                ],
                dtype=bool,
            )
            point = float(baseline[always].mean() - np.nanmean(baseline))
            samples = _selection_samples(
                baseline,
                always,
                replicates=args.replicates,
                seed=20270907 + 100 * mapping_index + contrast_index,
            )
            lower, upper = np.quantile(
                samples, [tail_probability, 1.0 - tail_probability]
            )
            entries.append(
                {
                    "contrast_id": contrast_id,
                    "injury_mapping": mapping,
                    "arm": arm,
                    "selection_shift": point,
                    "simultaneous_interval": {
                        "lower": float(lower),
                        "upper": float(upper),
                        "per_interval_coverage": 1.0 - 0.05 / family_size,
                    },
                    "polarity": (
                        "positive"
                        if lower > 0
                        else "negative"
                        if upper < 0
                        else "uncertain"
                    ),
                }
            )
    artifact = {
        "artifact_type": "simultaneous_primary_selection_polarity",
        "primary_family_selected_after_stage14_review": True,
        "family_definition": "central arm at primary 0.05 s decision step",
        "family_size_per_injury_mapping": family_size,
        "familywise_error_rate_per_mapping": 0.05,
        "method": "paired percentile bootstrap with Bonferroni simultaneous coverage",
        "replicates": args.replicates,
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "entries": len(entries)}))


if __name__ == "__main__":
    main()
