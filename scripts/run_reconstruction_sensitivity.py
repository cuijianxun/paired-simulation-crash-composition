"""Post-confirmatory mass-ratio and restitution robustness bracket."""

import argparse
import json
from pathlib import Path

from aap_safety_sim.confirmatory_analysis import (
    audit_paired_cell,
    event_injury_probability_central_sensitivity,
    file_sha256,
)
from aap_safety_sim.decomposition import (
    PairedPotentialOutcome,
    decompose_selection_mitigation,
)
from aap_safety_sim.event_log import read_events_jsonl

CELL_SPECS = (
    (
        "ttc-step005",
        "ttc-step005-300pairs.jsonl",
        ("none", "ttc-0.55", "ttc-0.60", "ttc-0.65"),
    ),
    (
        "ttc-step010",
        "ttc-step010-300pairs.jsonl",
        ("none", "ttc-0.55", "ttc-0.60", "ttc-0.65"),
    ),
    (
        "stop-step005",
        "stop-step005-300pairs.jsonl",
        ("none", "stop-a15", "stop-a16", "stop-a17"),
    ),
    (
        "stop-step010",
        "stop-step010-300pairs.jsonl",
        ("none", "stop-a15", "stop-a16", "stop-a17"),
    ),
)
MECHANICS = (
    ("equal-e0", 1.0, 1.0, 0.0),
    ("ego-light-e0", 0.75, 1.0, 0.0),
    ("ego-heavy-e0", 1.3333333333333333, 1.0, 0.0),
    ("equal-e02", 1.0, 1.0, 0.2),
    ("ego-light-e02", 0.75, 1.0, 0.2),
    ("ego-heavy-e02", 1.3333333333333333, 1.0, 0.2),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cells = []
    for cell_id, filename, arms in CELL_SPECS:
        path = args.input_dir / filename
        events = read_events_jsonl(path)
        audit_paired_cell(events, expected_arms=arms)
        by_key = {(event.pair_id, event.arm): event for event in events}
        pair_ids = sorted(event.pair_id for event in events if event.arm == "none")
        estimates = []
        for mechanics_id, ego_mass, other_mass, restitution in MECHANICS:
            for mapping in ("mcmurry", "nhtsa"):
                for arm in arms[1:]:
                    paired = []
                    for pair_id in pair_ids:
                        baseline = by_key[(pair_id, "none")]
                        intervention = by_key[(pair_id, arm)]
                        paired.append(
                            PairedPotentialOutcome(
                                exposure_id=pair_id,
                                baseline_collided=baseline.collided,
                                baseline_severity=event_injury_probability_central_sensitivity(
                                    baseline,
                                    mapping=mapping,
                                    ego_mass_ratio=ego_mass,
                                    other_mass_ratio=other_mass,
                                    restitution=restitution,
                                ),
                                intervention_collided=intervention.collided,
                                intervention_severity=event_injury_probability_central_sensitivity(
                                    intervention,
                                    mapping=mapping,
                                    ego_mass_ratio=ego_mass,
                                    other_mass_ratio=other_mass,
                                    restitution=restitution,
                                ),
                            )
                        )
                    result = decompose_selection_mitigation(paired)
                    estimates.append(
                        {
                            "mechanics_id": mechanics_id,
                            "ego_mass_ratio": ego_mass,
                            "other_mass_ratio": other_mass,
                            "restitution": restitution,
                            "injury_mapping": mapping,
                            "intervention_arm": arm,
                            "selection_shift": result.selection_shift,
                            "mitigation_shift": result.mitigation_shift,
                            "net_conditional_shift": result.net_conditional_shift,
                            "conditional_reversal": result.conditional_reversal,
                            "expected_harm_change": result.intervention_expected_harm
                            - result.baseline_expected_harm,
                            "expected_harm_improved": result.expected_harm_improved,
                        }
                    )
        cells.append(
            {
                "cell_id": cell_id,
                "source_sha256": file_sha256(path),
                "estimates": estimates,
            }
        )
    artifact = {
        "artifact_type": "post_confirmatory_reconstruction_sensitivity",
        "protocol_id": "crossing-selection-mitigation-v1",
        "predeclared": False,
        "interpretation": (
            "Central-impact robustness bracket; PDOF directions are held fixed. "
            "This is not contact-mechanics validation."
        ),
        "cells": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "cells": len(cells)}))


if __name__ == "__main__":
    main()
