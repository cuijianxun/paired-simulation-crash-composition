"""Synthesize selection polarity across all frozen confirmatory studies."""

import argparse
import json
from hashlib import sha256
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crossing", type=Path, required=True)
    parser.add_argument("--rear-end", type=Path, required=True)
    parser.add_argument("--cut-in", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _family(study: str, cell_id: str, arm: str) -> str:
    if study == "crossing" and arm.startswith("stop-"):
        return "crossing-stopping-envelope"
    if study == "crossing":
        return "crossing-ttc"
    if study == "rear-end":
        return "rear-end-ttc"
    if study == "cut-in":
        return "cut-in-v2-ttc"
    raise ValueError(f"unknown study: {study}, {cell_id}, {arm}")


def main() -> None:
    args = parse_args()
    entries = []
    sources = []
    for study, path in (
        ("crossing", args.crossing),
        ("rear-end", args.rear_end),
        ("cut-in", args.cut_in),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sources.append(
            {"study": study, "path": str(path.resolve()), "sha256": _digest(path)}
        )
        for cell in payload["cells"]:
            for analysis in cell["analyses"]:
                point = analysis["point_estimate"]
                intervals = analysis["paired_bootstrap"]["intervals"]
                selection_interval = intervals["selection_shift"]
                if selection_interval["lower_95"] > 0:
                    polarity = "positive"
                elif selection_interval["upper_95"] < 0:
                    polarity = "negative"
                else:
                    polarity = "uncertain"
                baseline_harm = point["baseline_expected_harm"]
                intervention_harm = point["intervention_expected_harm"]
                created_mixture_shift = point.get("created_mixture_shift", 0.0)
                attribution_error = (
                    point["net_conditional_shift"] - point["mitigation_shift"]
                )
                if point["net_conditional_shift"] == 0:
                    attribution_fraction = None
                else:
                    attribution_fraction = abs(attribution_error) / abs(
                        point["net_conditional_shift"]
                    )
                entries.append(
                    {
                        "study": study,
                        "family": _family(
                            study, cell["cell_id"], analysis["intervention_arm"]
                        ),
                        "cell_id": cell["cell_id"],
                        "arm": analysis["intervention_arm"],
                        "injury_mapping": analysis["injury_mapping"],
                        "n_always_collisions": point.get(
                            "n_residual_collisions", point.get("n_always_collision")
                        ),
                        "n_created_collisions": point.get("n_created_collision", 0),
                        "monotonicity_assumed": analysis.get(
                            "monotonicity_assumed", True
                        ),
                        "selection_shift": point["selection_shift"],
                        "selection_interval_95": selection_interval,
                        "selection_polarity": polarity,
                        "mitigation_shift": point["mitigation_shift"],
                        "created_mixture_shift": created_mixture_shift,
                        "net_conditional_shift": point["net_conditional_shift"],
                        "conditional_attribution_error": attribution_error,
                        "absolute_attribution_fraction": attribution_fraction,
                        "attribution_interpretation": (
                            "naive conditional contrast overstates improvement"
                            if attribution_error < 0
                            else "naive conditional contrast understates improvement"
                            if attribution_error > 0
                            else "no attribution distortion"
                        ),
                        "expected_harm_ratio": point.get(
                            "expected_harm_ratio", intervention_harm / baseline_harm
                        ),
                    }
                )
    summary = {}
    for family in sorted({entry["family"] for entry in entries}):
        family_entries = [entry for entry in entries if entry["family"] == family]
        summary[family] = {
            "n_estimates": len(family_entries),
            "positive": sum(
                entry["selection_polarity"] == "positive" for entry in family_entries
            ),
            "negative": sum(
                entry["selection_polarity"] == "negative" for entry in family_entries
            ),
            "uncertain": sum(
                entry["selection_polarity"] == "uncertain" for entry in family_entries
            ),
            "selection_shift_range": [
                min(entry["selection_shift"] for entry in family_entries),
                max(entry["selection_shift"] for entry in family_entries),
            ],
            "mitigation_shift_range": [
                min(entry["mitigation_shift"] for entry in family_entries),
                max(entry["mitigation_shift"] for entry in family_entries),
            ],
            "expected_harm_ratio_range": [
                min(entry["expected_harm_ratio"] for entry in family_entries),
                max(entry["expected_harm_ratio"] for entry in family_entries),
            ],
            "absolute_attribution_fraction_range": [
                min(
                    entry["absolute_attribution_fraction"]
                    for entry in family_entries
                    if entry["absolute_attribution_fraction"] is not None
                ),
                max(
                    entry["absolute_attribution_fraction"]
                    for entry in family_entries
                    if entry["absolute_attribution_fraction"] is not None
                ),
            ],
            "created_collision_count_range": [
                min(entry["n_created_collisions"] for entry in family_entries),
                max(entry["n_created_collisions"] for entry in family_entries),
            ],
        }
    artifact = {
        "artifact_type": "cross_mechanism_confirmatory_synthesis_v2",
        "confirmatory_sources": sources,
        "excluded_evidence": {
            "cut-in-principal-stratum-v1": (
                "invalidated before synthesis because prescribed lateral acceleration "
                "was physically implausible"
            )
        },
        "selection_polarity_definition": "sign of Cov(Y0, residual collision | baseline collision)",
        "conditional_attribution_identity": (
            "net conditional shift = selection shift + mitigation shift + "
            "created-mixture shift; the last term is zero under monotonicity"
        ),
        "summary_by_family": summary,
        "entries": entries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(artifact, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "entries": len(entries)}))


if __name__ == "__main__":
    main()
