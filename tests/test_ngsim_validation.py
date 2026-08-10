from math import isclose

import pytest

from aap_safety_sim.ngsim_validation import (
    NgsimEncounter,
    event_mais3_probability,
    replay_encounter,
)


def encounter_with_stopped_leader() -> NgsimEncounter:
    return NgsimEncounter(
        encounter_id="test",
        step_s=0.1,
        initial_gap_m=12.0,
        ego_speed_mps=10.0,
        leader_positions_m=tuple(0.0 for _ in range(41)),
        leader_speeds_mps=tuple(0.0 for _ in range(41)),
    )


def test_baseline_collision_and_braking_prevention() -> None:
    encounter = encounter_with_stopped_leader()
    baseline = replay_encounter(encounter, ttc_threshold_s=None, deceleration_mps2=0.0)
    intervention = replay_encounter(
        encounter, ttc_threshold_s=2.0, deceleration_mps2=8.0
    )
    assert baseline.collided
    assert isclose(baseline.collision_time_s or 0.0, 1.2)
    assert not intervention.collided


def test_noncollision_has_no_injury_probability() -> None:
    outcome = replay_encounter(
        encounter_with_stopped_leader(),
        ttc_threshold_s=2.0,
        deceleration_mps2=8.0,
    )
    assert event_mais3_probability(outcome, mapping="mcmurry") is None
    assert event_mais3_probability(outcome, mapping="nhtsa") is None


def test_colliding_arm_maps_to_bounded_risk() -> None:
    outcome = replay_encounter(
        encounter_with_stopped_leader(), ttc_threshold_s=None, deceleration_mps2=0
    )
    for mapping in ("mcmurry", "nhtsa"):
        risk = event_mais3_probability(outcome, mapping=mapping)
        assert risk is not None
        assert 0 < risk < 1


def test_invalid_length_mismatch_fails_closed() -> None:
    invalid = NgsimEncounter(
        encounter_id="bad",
        step_s=0.1,
        initial_gap_m=10,
        ego_speed_mps=10,
        leader_positions_m=(0.0, 1.0),
        leader_speeds_mps=(10.0,),
    )
    with pytest.raises(ValueError, match="lengths must match"):
        replay_encounter(invalid, ttc_threshold_s=None, deceleration_mps2=0)


def test_braking_cannot_create_collision_when_baseline_is_safe() -> None:
    encounter = NgsimEncounter(
        encounter_id="safe",
        step_s=0.1,
        initial_gap_m=20.0,
        ego_speed_mps=10.0,
        leader_positions_m=tuple(index * 1.0 for index in range(41)),
        leader_speeds_mps=tuple(10.0 for _ in range(41)),
    )
    baseline = replay_encounter(encounter, ttc_threshold_s=None, deceleration_mps2=0.0)
    intervention = replay_encounter(
        encounter, ttc_threshold_s=0.55, deceleration_mps2=7.5
    )
    assert not baseline.collided
    assert not intervention.collided


def test_bounded_acceleration_changes_baseline_kinematics() -> None:
    constant = encounter_with_stopped_leader()
    accelerating = NgsimEncounter(
        encounter_id="accelerating",
        step_s=constant.step_s,
        initial_gap_m=constant.initial_gap_m,
        ego_speed_mps=constant.ego_speed_mps,
        leader_positions_m=constant.leader_positions_m,
        leader_speeds_mps=constant.leader_speeds_mps,
        baseline_acceleration_mps2=2.0,
    )
    constant_outcome = replay_encounter(
        constant, ttc_threshold_s=None, deceleration_mps2=0.0
    )
    accelerating_outcome = replay_encounter(
        accelerating, ttc_threshold_s=None, deceleration_mps2=0.0
    )
    assert constant_outcome.collided
    assert accelerating_outcome.collided
    assert (accelerating_outcome.collision_time_s or 0) < (
        constant_outcome.collision_time_s or 0
    )


def test_positive_clearance_declares_collision_earlier() -> None:
    encounter = encounter_with_stopped_leader()
    central = replay_encounter(encounter, ttc_threshold_s=None, deceleration_mps2=0.0)
    early = replay_encounter(
        encounter,
        ttc_threshold_s=None,
        deceleration_mps2=0.0,
        collision_clearance_m=1.0,
    )
    assert central.collided
    assert early.collided
    assert (early.collision_time_s or 0) < (central.collision_time_s or 0)


def test_invalid_acceleration_and_clearance_fail_closed() -> None:
    invalid = NgsimEncounter(
        encounter_id="invalid-acceleration",
        step_s=0.1,
        initial_gap_m=12.0,
        ego_speed_mps=10.0,
        leader_positions_m=(0.0, 0.0),
        leader_speeds_mps=(0.0, 0.0),
        baseline_acceleration_mps2=float("nan"),
    )
    with pytest.raises(ValueError, match="baseline_acceleration_mps2"):
        replay_encounter(invalid, ttc_threshold_s=None, deceleration_mps2=0.0)
    with pytest.raises(ValueError, match="collision_clearance_m"):
        replay_encounter(
            encounter_with_stopped_leader(),
            ttc_threshold_s=None,
            deceleration_mps2=0.0,
            collision_clearance_m=float("nan"),
        )
