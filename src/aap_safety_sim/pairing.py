"""Integrity checks for matched counterfactual intervention exposures."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ScenarioArmOutcome:
    """One intervention-arm result for a shared exogenous scenario draw."""

    pair_id: str
    arm: str
    controller_id: str
    mechanism: str
    exogenous_seed: int
    collided: bool
    severity: float | None
    scenario_parameters: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, slots=True)
class PairingReport:
    """Counts returned after all pairing invariants pass."""

    n_pairs: int
    n_rows: int


def validate_paired_design(
    rows: Iterable[ScenarioArmOutcome], *, expected_arms: set[str]
) -> PairingReport:
    """Reject missing arms, duplicates, and arm-specific scenario drift."""

    if not expected_arms or any(not arm for arm in expected_arms):
        raise ValueError("expected_arms must contain non-empty names")

    materialized = tuple(rows)
    if not materialized:
        raise ValueError("at least one paired-design row is required")

    grouped: dict[str, list[ScenarioArmOutcome]] = defaultdict(list)
    observed_keys: set[tuple[str, str]] = set()
    for row in materialized:
        if not row.pair_id or not row.arm:
            raise ValueError("pair_id and arm must be non-empty")
        key = (row.pair_id, row.arm)
        if key in observed_keys:
            raise ValueError(f"duplicate pair-arm: {row.pair_id}/{row.arm}")
        observed_keys.add(key)
        grouped[row.pair_id].append(row)

    for pair_id, pair_rows in grouped.items():
        observed_arms = {row.arm for row in pair_rows}
        missing = expected_arms - observed_arms
        extra = observed_arms - expected_arms
        if missing:
            raise ValueError(f"pair {pair_id} missing arms: {sorted(missing)}")
        if extra:
            raise ValueError(f"pair {pair_id} has unexpected arms: {sorted(extra)}")

        signatures = {
            (
                row.controller_id,
                row.mechanism,
                row.exogenous_seed,
                row.scenario_parameters,
            )
            for row in pair_rows
        }
        if len(signatures) != 1:
            raise ValueError(f"pair {pair_id} exogenous parameters differ across arms")

    return PairingReport(n_pairs=len(grouped), n_rows=len(materialized))
