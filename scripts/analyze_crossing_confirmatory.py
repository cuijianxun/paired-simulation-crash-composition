"""Audit and analyze the four frozen crossing confirmatory cells."""

import argparse
import json
from pathlib import Path

from aap_safety_sim.confirmatory_analysis import (
    analyze_arm,
    audit_paired_cell,
    file_sha256,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cells = []
    for cell_index, (cell_id, filename, arms) in enumerate(CELL_SPECS):
        path = args.input_dir / filename
        events = read_events_jsonl(path)
        audit = audit_paired_cell(events, expected_arms=arms)
        analyses = []
        for mapping_index, mapping in enumerate(("mcmurry", "nhtsa")):
            for arm_index, arm in enumerate(arms[1:]):
                analyses.append(
                    analyze_arm(
                        events,
                        intervention_arm=arm,
                        mapping=mapping,
                        bootstrap_replicates=args.bootstrap_replicates,
                        bootstrap_seed=20270807
                        + 100 * cell_index
                        + 10 * mapping_index
                        + arm_index,
                    )
                )
        cells.append(
            {
                "cell_id": cell_id,
                "source": str(path.resolve()),
                "sha256": file_sha256(path),
                "audit": audit,
                "analyses": analyses,
            }
        )

    artifact = {
        "artifact_type": "frozen_confirmatory_analysis",
        "protocol_id": "crossing-selection-mitigation-v1",
        "confirmatory": True,
        "minimum_residual_events_gate": 50,
        "extension_triggered": False,
        "cells": cells,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "cells": len(cells)}))


if __name__ == "__main__":
    main()
