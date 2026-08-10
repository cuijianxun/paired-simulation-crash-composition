"""Auditable paired analysis for the frozen crossing-vehicle experiment."""

from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
from math import ceil, floor, isfinite
from pathlib import Path
from random import Random
from typing import Iterable

from aap_safety_sim.decomposition import (
    PairedPotentialOutcome,
    decompose_principal_strata,
    decompose_selection_mitigation,
)
from aap_safety_sim.event_log import ExposureEvent
from aap_safety_sim.injury_risk import (
    mcmurry_mais3_plus_probability,
    nhtsa_mais3_plus_probability,
)

EXPECTED_SCHEMA = "1.2.0"
EXPECTED_RECONSTRUCTION = "pre-decision-step-equal-mass-inelastic-v1"


def file_sha256(path: Path) -> str:
    """Return a lowercase SHA-256 digest without modifying the artifact."""

    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_paired_cell(
    events: Iterable[ExposureEvent], *, expected_arms: tuple[str, ...]
) -> dict[str, object]:
    """Fail closed unless a cell is complete and exogenously paired."""

    rows = tuple(events)
    if not rows:
        raise ValueError("cell must contain events")
    expected_arm_set = set(expected_arms)
    by_pair: dict[str, list[ExposureEvent]] = {}
    keys: set[tuple[str, str]] = set()
    for event in rows:
        key = (event.pair_id, event.arm)
        if key in keys:
            raise ValueError(f"duplicate pair-arm row: {key}")
        keys.add(key)
        if event.arm not in expected_arm_set:
            raise ValueError(f"unexpected arm: {event.arm}")
        if event.schema_version != EXPECTED_SCHEMA:
            raise ValueError(f"unexpected schema: {event.schema_version}")
        if (
            event.collided
            and event.collision_reconstruction_id != EXPECTED_RECONSTRUCTION
        ):
            raise ValueError(
                f"unexpected collision reconstruction: {event.collision_reconstruction_id}"
            )
        by_pair.setdefault(event.pair_id, []).append(event)

    seeds: set[int] = set()
    for pair_id, pair_rows in by_pair.items():
        arms = {event.arm for event in pair_rows}
        if arms != expected_arm_set or len(pair_rows) != len(expected_arms):
            raise ValueError(f"incomplete arm set for {pair_id}: {sorted(arms)}")
        first = pair_rows[0]
        for event in pair_rows[1:]:
            if event.exogenous_seed != first.exogenous_seed:
                raise ValueError(f"seed mismatch within {pair_id}")
            if event.scenario_parameters != first.scenario_parameters:
                raise ValueError(f"exogenous scenario mismatch within {pair_id}")
        if first.exogenous_seed in seeds:
            raise ValueError(f"duplicate exogenous seed: {first.exogenous_seed}")
        seeds.add(first.exogenous_seed)

    baseline = {event.pair_id: event for event in rows if event.arm == "none"}
    created = [
        (event.pair_id, event.arm)
        for event in rows
        if event.arm != "none"
        and event.collided
        and not baseline[event.pair_id].collided
    ]
    return {
        "passed": True,
        "n_rows": len(rows),
        "n_pairs": len(by_pair),
        "seed_min": min(seeds),
        "seed_max": max(seeds),
        "arms": list(expected_arms),
        "intervention_created_collisions": len(created),
        "monotonicity_passed": not created,
    }


def event_injury_probabilities(
    event: ExposureEvent, *, mapping: str
) -> tuple[float, float] | None:
    """Return reconstructed ego and other-vehicle occupant injury probabilities."""

    if not event.collided:
        return None
    if event.collision_kinematics is None:
        raise ValueError("collision event lacks reconstructed kinematics")
    kinematics = event.collision_kinematics
    if mapping == "mcmurry":
        ego = mcmurry_mais3_plus_probability(
            kinematics["ego_delta_v_kph"], kinematics["ego_pdof_rad"]
        )
        other = mcmurry_mais3_plus_probability(
            kinematics["other_delta_v_kph"], kinematics["other_pdof_rad"]
        )
    elif mapping == "nhtsa":
        ego = nhtsa_mais3_plus_probability(kinematics["ego_delta_v_kph"])
        other = nhtsa_mais3_plus_probability(kinematics["other_delta_v_kph"])
    else:
        raise ValueError(f"unknown injury mapping: {mapping}")
    return ego, other


def aggregate_event_injury_probability(
    event: ExposureEvent, *, mapping: str, aggregation: str
) -> float | None:
    """Aggregate the two reconstructed vehicle risks under a declared rule."""

    vehicle_risks = event_injury_probabilities(event, mapping=mapping)
    if vehicle_risks is None:
        return None
    ego, other = vehicle_risks
    if aggregation == "maximum":
        return max(ego, other)
    if aggregation == "mean":
        return 0.5 * (ego + other)
    if aggregation == "ego":
        return ego
    if aggregation == "other":
        return other
    raise ValueError(f"unknown event severity aggregation: {aggregation}")


def event_injury_probability(event: ExposureEvent, *, mapping: str) -> float | None:
    """Return primary event severity as the higher two-vehicle risk."""

    return aggregate_event_injury_probability(
        event, mapping=mapping, aggregation="maximum"
    )


def event_injury_probability_central_sensitivity(
    event: ExposureEvent,
    *,
    mapping: str,
    ego_mass_ratio: float,
    other_mass_ratio: float,
    restitution: float,
) -> float | None:
    """Recompute event risk under a declared central-impact sensitivity.

    PDOF directions remain those reconstructed from the logged relative
    velocity. Only impulse magnitude is varied. This is a post-confirmatory
    robustness bracket, not a contact-mechanics validation.
    """

    if not event.collided:
        return None
    parameters = (ego_mass_ratio, other_mass_ratio, restitution)
    if any(not isfinite(value) for value in parameters):
        raise ValueError("mass ratios and restitution must be finite")
    if ego_mass_ratio <= 0 or other_mass_ratio <= 0:
        raise ValueError("mass ratios must be positive")
    if not 0.0 <= restitution <= 1.0:
        raise ValueError("restitution must be within [0, 1]")
    if event.collision_kinematics is None or event.relative_impact_speed_mps is None:
        raise ValueError("collision event lacks reconstructed kinematics")

    closing_kph = event.relative_impact_speed_mps * 3.6
    mass_sum = ego_mass_ratio + other_mass_ratio
    ego_delta_v = (1.0 + restitution) * other_mass_ratio / mass_sum * closing_kph
    other_delta_v = (1.0 + restitution) * ego_mass_ratio / mass_sum * closing_kph
    kinematics = event.collision_kinematics
    if mapping == "mcmurry":
        ego = mcmurry_mais3_plus_probability(ego_delta_v, kinematics["ego_pdof_rad"])
        other = mcmurry_mais3_plus_probability(
            other_delta_v, kinematics["other_pdof_rad"]
        )
    elif mapping == "nhtsa":
        ego = nhtsa_mais3_plus_probability(ego_delta_v)
        other = nhtsa_mais3_plus_probability(other_delta_v)
    else:
        raise ValueError(f"unknown injury mapping: {mapping}")
    return max(ego, other)


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = floor(position)
    upper = ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _point_metrics(rows: list[PairedPotentialOutcome]) -> dict[str, float | bool | int]:
    metrics = asdict(decompose_selection_mitigation(rows))
    metrics["collision_incidence_change"] = (
        metrics["intervention_collision_incidence"]
        - metrics["baseline_collision_incidence"]
    )
    metrics["expected_harm_change"] = (
        metrics["intervention_expected_harm"] - metrics["baseline_expected_harm"]
    )
    metrics["expected_harm_ratio"] = (
        metrics["intervention_expected_harm"] / metrics["baseline_expected_harm"]
    )
    return metrics


def analyze_arm(
    events: Iterable[ExposureEvent],
    *,
    intervention_arm: str,
    mapping: str,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20270807,
) -> dict[str, object]:
    """Estimate paired effects and percentile intervals by exposure resampling."""

    materialized = tuple(events)
    by_key = {(event.pair_id, event.arm): event for event in materialized}
    pair_ids = sorted(event.pair_id for event in materialized if event.arm == "none")
    rows = [
        PairedPotentialOutcome(
            exposure_id=pair_id,
            baseline_collided=by_key[(pair_id, "none")].collided,
            baseline_severity=event_injury_probability(
                by_key[(pair_id, "none")], mapping=mapping
            ),
            intervention_collided=by_key[(pair_id, intervention_arm)].collided,
            intervention_severity=event_injury_probability(
                by_key[(pair_id, intervention_arm)], mapping=mapping
            ),
        )
        for pair_id in pair_ids
    ]
    point = _point_metrics(rows)
    numeric_fields = [
        name
        for name, value in point.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    ]
    samples: dict[str, list[float]] = {name: [] for name in numeric_fields}
    rng = Random(bootstrap_seed)
    replicate = 0
    attempts = 0
    while replicate < bootstrap_replicates:
        attempts += 1
        sampled = [rows[rng.randrange(len(rows))] for _ in rows]
        unique_sample = [
            PairedPotentialOutcome(
                exposure_id=f"bootstrap-{replicate}-{index}",
                baseline_collided=row.baseline_collided,
                baseline_severity=row.baseline_severity,
                intervention_collided=row.intervention_collided,
                intervention_severity=row.intervention_severity,
            )
            for index, row in enumerate(sampled)
        ]
        try:
            estimate = _point_metrics(unique_sample)
        except ValueError as exc:
            if "residual collision support is required" not in str(exc):
                raise
            continue
        for name in numeric_fields:
            samples[name].append(float(estimate[name]))
        replicate += 1

    intervals = {
        name: {
            "lower_95": _percentile(values, 0.025),
            "upper_95": _percentile(values, 0.975),
        }
        for name, values in samples.items()
    }
    return {
        "intervention_arm": intervention_arm,
        "injury_mapping": mapping,
        "event_severity_aggregation": "maximum two-vehicle occupant probability",
        "point_estimate": point,
        "paired_bootstrap": {
            "replicates": bootstrap_replicates,
            "attempts": attempts,
            "seed": bootstrap_seed,
            "interval_type": "percentile 95%",
            "intervals": intervals,
        },
    }


def analyze_arm_general_strata(
    events: Iterable[ExposureEvent],
    *,
    intervention_arm: str,
    mapping: str,
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20270807,
) -> dict[str, object]:
    """Estimate all four collision strata without monotone prevention."""

    materialized = tuple(events)
    by_key = {(event.pair_id, event.arm): event for event in materialized}
    pair_ids = sorted(event.pair_id for event in materialized if event.arm == "none")
    rows = [
        PairedPotentialOutcome(
            exposure_id=pair_id,
            baseline_collided=by_key[(pair_id, "none")].collided,
            baseline_severity=event_injury_probability(
                by_key[(pair_id, "none")], mapping=mapping
            ),
            intervention_collided=by_key[(pair_id, intervention_arm)].collided,
            intervention_severity=event_injury_probability(
                by_key[(pair_id, intervention_arm)], mapping=mapping
            ),
        )
        for pair_id in pair_ids
    ]
    point = asdict(decompose_principal_strata(rows))
    numeric_fields = [
        name
        for name, value in point.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and value is not None
    ]
    samples: dict[str, list[float]] = {name: [] for name in numeric_fields}
    rng = Random(bootstrap_seed)
    for replicate in range(bootstrap_replicates):
        sampled = [rows[rng.randrange(len(rows))] for _ in rows]
        unique_sample = [
            PairedPotentialOutcome(
                exposure_id=f"bootstrap-general-{replicate}-{index}",
                baseline_collided=row.baseline_collided,
                baseline_severity=row.baseline_severity,
                intervention_collided=row.intervention_collided,
                intervention_severity=row.intervention_severity,
            )
            for index, row in enumerate(sampled)
        ]
        estimate = asdict(decompose_principal_strata(unique_sample))
        for name in numeric_fields:
            value = estimate[name]
            if value is not None:
                samples[name].append(float(value))
    intervals = {
        name: {
            "lower_95": _percentile(values, 0.025),
            "upper_95": _percentile(values, 0.975),
        }
        for name, values in samples.items()
        if values
    }
    return {
        "intervention_arm": intervention_arm,
        "injury_mapping": mapping,
        "event_severity_aggregation": "maximum two-vehicle occupant probability",
        "monotonicity_assumed": False,
        "point_estimate": point,
        "paired_bootstrap": {
            "replicates": bootstrap_replicates,
            "seed": bootstrap_seed,
            "interval_type": "percentile 95%",
            "intervals": intervals,
        },
    }
