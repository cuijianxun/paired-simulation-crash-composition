"""Deterministic kinematic replay for the NGSIM external-data analysis."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi

from .injury_risk import (
    equal_mass_inelastic_delta_v_kph,
    mcmurry_mais3_plus_probability,
    nhtsa_mais3_plus_probability,
)


@dataclass(frozen=True, slots=True)
class NgsimEncounter:
    """One eligible ego--leader encounter in SI units."""

    encounter_id: str
    step_s: float
    initial_gap_m: float
    ego_speed_mps: float
    leader_positions_m: tuple[float, ...]
    leader_speeds_mps: tuple[float, ...]
    baseline_acceleration_mps2: float = 0.0


@dataclass(frozen=True, slots=True)
class ReplayOutcome:
    """Collision outcome from one deterministic replay arm."""

    collided: bool
    collision_time_s: float | None
    relative_impact_speed_mps: float | None


def validate_encounter(encounter: NgsimEncounter) -> None:
    if not encounter.encounter_id:
        raise ValueError("encounter_id is required")
    if not isfinite(encounter.step_s) or encounter.step_s <= 0:
        raise ValueError("step_s must be finite and positive")
    if not isfinite(encounter.initial_gap_m) or encounter.initial_gap_m <= 0:
        raise ValueError("initial_gap_m must be finite and positive")
    if not isfinite(encounter.ego_speed_mps) or not 0 <= encounter.ego_speed_mps <= 45:
        raise ValueError("ego_speed_mps must be within [0, 45]")
    if len(encounter.leader_positions_m) < 2:
        raise ValueError("at least two leader positions are required")
    if len(encounter.leader_positions_m) != len(encounter.leader_speeds_mps):
        raise ValueError("leader position and speed lengths must match")
    if any(not isfinite(value) for value in encounter.leader_positions_m):
        raise ValueError("leader positions must be finite")
    if any(
        not isfinite(value) or not 0 <= value <= 45
        for value in encounter.leader_speeds_mps
    ):
        raise ValueError("leader speeds must be within [0, 45]")
    if (
        not isfinite(encounter.baseline_acceleration_mps2)
        or not -2.0 <= encounter.baseline_acceleration_mps2 <= 2.0
    ):
        raise ValueError("baseline_acceleration_mps2 must be within [-2, 2]")


def replay_encounter(
    encounter: NgsimEncounter,
    *,
    ttc_threshold_s: float | None,
    deceleration_mps2: float,
    collision_clearance_m: float = 0.0,
) -> ReplayOutcome:
    """Replay a bounded-acceleration baseline or TTC-triggered braking arm."""

    validate_encounter(encounter)
    if ttc_threshold_s is not None and (
        not isfinite(ttc_threshold_s) or ttc_threshold_s <= 0
    ):
        raise ValueError("ttc_threshold_s must be positive when supplied")
    if not isfinite(deceleration_mps2) or deceleration_mps2 < 0:
        raise ValueError("deceleration_mps2 must be finite and non-negative")
    if ttc_threshold_s is not None and deceleration_mps2 == 0:
        raise ValueError("an intervention requires positive deceleration")
    if not isfinite(collision_clearance_m) or not -5 <= collision_clearance_m <= 5:
        raise ValueError("collision_clearance_m must be finite and within [-5, 5]")

    step = encounter.step_s
    ego_speed = encounter.ego_speed_mps
    ego_displacement = 0.0
    leader_origin = encounter.leader_positions_m[0]
    previous_gap = encounter.initial_gap_m
    previous_margin = previous_gap - collision_clearance_m
    triggered = False

    for index in range(1, len(encounter.leader_positions_m)):
        leader_speed = encounter.leader_speeds_mps[index - 1]
        closing_speed = ego_speed - leader_speed
        ttc = previous_gap / closing_speed if closing_speed > 0 else float("inf")
        if ttc_threshold_s is not None and ttc <= ttc_threshold_s:
            triggered = True

        net_acceleration = encounter.baseline_acceleration_mps2
        if triggered:
            net_acceleration -= deceleration_mps2
        next_ego_speed = max(0.0, ego_speed + net_acceleration * step)
        ego_displacement += 0.5 * (ego_speed + next_ego_speed) * step
        leader_displacement = encounter.leader_positions_m[index] - leader_origin
        gap = encounter.initial_gap_m + leader_displacement - ego_displacement
        margin = gap - collision_clearance_m
        if margin <= 0:
            fraction = (
                previous_margin / (previous_margin - margin)
                if margin < previous_margin
                else 1.0
            )
            collision_time = ((index - 1) + fraction) * step
            leader_impact_speed = encounter.leader_speeds_mps[index - 1] + fraction * (
                encounter.leader_speeds_mps[index]
                - encounter.leader_speeds_mps[index - 1]
            )
            ego_impact_speed = ego_speed + fraction * (next_ego_speed - ego_speed)
            return ReplayOutcome(
                collided=True,
                collision_time_s=collision_time,
                relative_impact_speed_mps=max(
                    0.0, ego_impact_speed - leader_impact_speed
                ),
            )
        previous_gap = gap
        previous_margin = margin
        ego_speed = next_ego_speed

    return ReplayOutcome(False, None, None)


def event_mais3_probability(outcome: ReplayOutcome, *, mapping: str) -> float | None:
    """Map a replay collision to event-level modeled occupant MAIS3+ risk."""

    if not outcome.collided:
        return None
    assert outcome.relative_impact_speed_mps is not None
    delta_v_kph = equal_mass_inelastic_delta_v_kph(outcome.relative_impact_speed_mps)
    if mapping == "nhtsa":
        return nhtsa_mais3_plus_probability(delta_v_kph)
    if mapping == "mcmurry":
        return max(
            mcmurry_mais3_plus_probability(delta_v_kph, 0.0),
            mcmurry_mais3_plus_probability(delta_v_kph, pi),
        )
    raise ValueError(f"unknown injury mapping: {mapping}")
