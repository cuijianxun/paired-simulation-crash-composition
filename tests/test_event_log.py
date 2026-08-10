import json
from dataclasses import asdict
from pathlib import Path

import pytest

from aap_safety_sim.event_log import (
    EVENT_SCHEMA_VERSION,
    ExposureEvent,
    read_events_jsonl,
    write_events_jsonl,
)


def _event(**overrides: object) -> ExposureEvent:
    values: dict[str, object] = {
        "schema_version": EVENT_SCHEMA_VERSION,
        "run_id": "pilot-001",
        "pair_id": "lead-braking-seed-7",
        "arm": "threshold-brake",
        "controller_id": "idm-ego-v1",
        "mechanism": "lead-braking",
        "exogenous_seed": 7,
        "simulator_name": "MetaDrive",
        "simulator_version": "0.4.3",
        "step_count": 40,
        "termination_reason": "horizon",
        "collided": False,
        "collision_type": None,
        "relative_impact_speed_mps": None,
        "intervention_triggered": True,
        "intervention_time_s": 1.25,
        "min_ttc_s": 1.40,
        "scenario_parameters": {
            "ego_speed_mps": 15.0,
            "headway_m": 30.0,
        },
        "collision_reconstruction_id": None,
        "collision_kinematics": None,
        "controller_parameters": {"ttc_threshold_s": 1.4},
    }
    values.update(overrides)
    return ExposureEvent(**values)  # type: ignore[arg-type]


def test_event_log_round_trip_is_lossless(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    events = [_event(), _event(pair_id="lead-braking-seed-8", exogenous_seed=8)]

    write_events_jsonl(path, events)

    assert read_events_jsonl(path) == events


def test_writer_refuses_to_overwrite_existing_log(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    write_events_jsonl(path, [_event()])

    with pytest.raises(FileExistsError):
        write_events_jsonl(path, [_event()])


def test_collision_requires_typed_impact_state() -> None:
    with pytest.raises(ValueError, match="collision_type"):
        _event(collided=True)

    with pytest.raises(ValueError, match="relative_impact_speed_mps"):
        _event(collided=True, collision_type="vehicle")

    with pytest.raises(ValueError, match="collision_reconstruction_id"):
        _event(
            collided=True,
            collision_type="vehicle",
            relative_impact_speed_mps=2.0,
        )


def test_non_collision_rejects_impact_fields() -> None:
    with pytest.raises(ValueError, match="non-collision"):
        _event(collision_type="vehicle", relative_impact_speed_mps=2.0)


def test_current_collision_schema_requires_complete_kinematics() -> None:
    with pytest.raises(ValueError, match="collision_kinematics"):
        _event(
            collided=True,
            collision_type="vehicle",
            relative_impact_speed_mps=2.0,
            collision_reconstruction_id="equal-mass-inelastic-v1",
        )

    kinematics = {
        name: 0.0
        for name in (
            "ego_velocity_x_mps",
            "ego_velocity_y_mps",
            "other_velocity_x_mps",
            "other_velocity_y_mps",
            "ego_heading_rad",
            "other_heading_rad",
            "ego_assumed_mass_ratio",
            "other_assumed_mass_ratio",
            "assumed_restitution",
            "ego_delta_v_kph",
            "other_delta_v_kph",
            "ego_pdof_rad",
            "other_pdof_rad",
        )
    }
    event = _event(
        collided=True,
        collision_type="vehicle",
        relative_impact_speed_mps=2.0,
        collision_reconstruction_id="equal-mass-inelastic-v1",
        collision_kinematics=kinematics,
    )

    assert event.collision_kinematics == kinematics


def test_intervention_time_matches_trigger_flag() -> None:
    with pytest.raises(ValueError, match="intervention_time_s"):
        _event(intervention_triggered=True, intervention_time_s=None)

    with pytest.raises(ValueError, match="non-triggered"):
        _event(intervention_triggered=False, intervention_time_s=1.0)


def test_reader_rejects_unknown_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    record = {**asdict(_event()), "schema_version": "99.0.0"}
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported event schema"):
        read_events_jsonl(path)


def test_current_schema_requires_finite_scenario_parameters() -> None:
    with pytest.raises(ValueError, match="scenario_parameters"):
        _event(scenario_parameters=None)

    with pytest.raises(ValueError, match="invalid scenario_parameters"):
        _event(scenario_parameters={"headway_m": float("nan")})

    with pytest.raises(ValueError, match="controller_parameters"):
        _event(controller_parameters={"ttc_threshold_s": float("nan")})
