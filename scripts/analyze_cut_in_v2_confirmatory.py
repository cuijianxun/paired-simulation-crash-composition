"""Audit and analyze the physically bounded cut-in v2 study."""

import argparse
import json
from pathlib import Path

from aap_safety_sim.confirmatory_analysis import (
    analyze_arm_general_strata,
    audit_paired_cell,
    file_sha256,
)
from aap_safety_sim.event_log import read_events_jsonl

ARMS = ("none", "ttc-0.80", "ttc-0.90", "ttc-0.95")
CELLS = (
    ("cut-in-v2-step005", "cut-in-v2-step005-300pairs.jsonl"),
    ("cut-in-v2-step010", "cut-in-v2-step010-300pairs.jsonl"),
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
    for cell_index, (cell_id, filename) in enumerate(CELLS):
        path = args.input_dir / filename
        events = read_events_jsonl(path)
        cells.append(
            {
                "cell_id": cell_id,
                "source": str(path.resolve()),
                "sha256": file_sha256(path),
                "audit": audit_paired_cell(events, expected_arms=ARMS),
                "analyses": [
                    analyze_arm_general_strata(
                        events,
                        intervention_arm=arm,
                        mapping=mapping,
                        bootstrap_replicates=args.bootstrap_replicates,
                        bootstrap_seed=20270867
                        + 100 * cell_index
                        + 10 * mapping_index
                        + arm_index,
                    )
                    for mapping_index, mapping in enumerate(("mcmurry", "nhtsa"))
                    for arm_index, arm in enumerate(ARMS[1:])
                ],
            }
        )
    artifact = {
        "artifact_type": "cut_in_v2_frozen_confirmatory_analysis",
        "protocol_id": "cut-in-principal-stratum-v2",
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
