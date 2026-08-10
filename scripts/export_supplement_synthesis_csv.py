"""Export the frozen 48-estimate synthesis as a flat supplement CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []
    for entry in payload["entries"]:
        interval = entry["selection_interval_95"]
        rows.append(
            {
                "family": entry["family"],
                "cell_id": entry["cell_id"],
                "arm": entry["arm"],
                "injury_mapping": entry["injury_mapping"],
                "n_always_collisions": entry["n_always_collisions"],
                "n_created_collisions": entry["n_created_collisions"],
                "selection_shift": entry["selection_shift"],
                "selection_lower_95": interval["lower_95"],
                "selection_upper_95": interval["upper_95"],
                "mitigation_shift": entry["mitigation_shift"],
                "created_mixture_shift": entry["created_mixture_shift"],
                "net_conditional_shift": entry["net_conditional_shift"],
                "absolute_attribution_fraction": entry["absolute_attribution_fraction"],
                "expected_harm_ratio": entry["expected_harm_ratio"],
            }
        )
    if len(rows) != 48:
        raise ValueError(f"expected 48 synthesis rows, found {len(rows)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"output": str(args.output.resolve()), "rows": len(rows)}))


if __name__ == "__main__":
    main()
