import pytest

from aap_safety_sim.crossing_vehicle import (
    CrossingVehicleConfig,
    closest_approach_ttc_s,
    should_trigger_stopping_distance_brake,
)


def test_crossing_config_freezes_supported_decision_steps() -> None:
    CrossingVehicleConfig(run_id="step-005", seed=1, arm="none", decision_step_s=0.05)
    CrossingVehicleConfig(run_id="step-010", seed=1, arm="none", decision_step_s=0.1)

    with pytest.raises(ValueError, match="decision_step_s"):
        CrossingVehicleConfig(
            run_id="step-invalid", seed=1, arm="none", decision_step_s=0.02
        )


def test_stopping_distance_controller_triggers_inside_envelope() -> None:
    assert should_trigger_stopping_distance_brake(
        collision_course_ttc_s=1.2,
        speed_mps=12.0,
        distance_to_conflict_m=13.0,
        maximum_deceleration_mps2=6.0,
        stop_buffer_m=2.0,
    )
    assert not should_trigger_stopping_distance_brake(
        collision_course_ttc_s=None,
        speed_mps=12.0,
        distance_to_conflict_m=10.0,
        maximum_deceleration_mps2=6.0,
        stop_buffer_m=2.0,
    )


def test_stopping_distance_arm_encodes_frozen_deceleration() -> None:
    CrossingVehicleConfig(
        run_id="stop-a16",
        seed=1,
        arm="stop-a16",
        controller_family="stopping-distance",
        maximum_deceleration_mps2=16.0,
    )
    with pytest.raises(ValueError, match="disagree"):
        CrossingVehicleConfig(
            run_id="stop-mismatch",
            seed=1,
            arm="stop-a15",
            controller_family="stopping-distance",
            maximum_deceleration_mps2=16.0,
        )


def test_perpendicular_collision_course_has_finite_ttc() -> None:
    result = closest_approach_ttc_s(
        relative_position=(10.0, -10.0),
        relative_velocity=(-5.0, 5.0),
        collision_distance_m=2.0,
    )

    assert result == pytest.approx(2.0)


def test_future_miss_is_not_a_collision_course() -> None:
    result = closest_approach_ttc_s(
        relative_position=(10.0, -10.0),
        relative_velocity=(-5.0, 3.0),
        collision_distance_m=2.0,
    )

    assert result is None


def test_diverging_vehicles_have_no_future_ttc() -> None:
    result = closest_approach_ttc_s(
        relative_position=(10.0, 0.0),
        relative_velocity=(5.0, 0.0),
        collision_distance_m=2.0,
    )

    assert result is None


def test_current_overlap_returns_zero() -> None:
    result = closest_approach_ttc_s(
        relative_position=(1.0, 0.0),
        relative_velocity=(0.0, 0.0),
        collision_distance_m=2.0,
    )

    assert result == 0.0


def test_collision_distance_must_be_positive() -> None:
    with pytest.raises(ValueError, match="collision_distance_m"):
        closest_approach_ttc_s(
            relative_position=(1.0, 0.0),
            relative_velocity=(-1.0, 0.0),
            collision_distance_m=0.0,
        )
