from dataclasses import replace

import pytest

from aap_safety_sim.confirmatory_analysis import (
    aggregate_event_injury_probability,
    analyze_arm,
    audit_paired_cell,
    event_injury_probabilities,
    event_injury_probability,
    event_injury_probability_central_sensitivity,
)
from aap_safety_sim.event_log import ExposureEvent


def _event(pair: str, arm: str, collided: bool, delta_v: float = 20.0) -> ExposureEvent:
    kinematics = None
    if collided:
        kinematics = {
            "ego_velocity_x_mps": 10.0,
            "ego_velocity_y_mps": 0.0,
            "other_velocity_x_mps": 0.0,
            "other_velocity_y_mps": 5.0,
            "ego_heading_rad": 0.0,
            "other_heading_rad": 1.57,
            "ego_assumed_mass_ratio": 1.0,
            "other_assumed_mass_ratio": 1.0,
            "assumed_restitution": 0.0,
            "ego_delta_v_kph": delta_v,
            "other_delta_v_kph": delta_v,
            "ego_pdof_rad": 0.0,
            "other_pdof_rad": 1.0,
        }
    seed = int(pair.removeprefix("p"))
    return ExposureEvent(
        schema_version="1.2.0",
        run_id="test",
        pair_id=pair,
        arm=arm,
        controller_id="controller",
        mechanism="crossing-vehicle",
        exogenous_seed=seed,
        simulator_name="MetaDrive",
        simulator_version="0.4.3",
        step_count=1,
        termination_reason="collision" if collided else "horizon",
        collided=collided,
        collision_type="vehicle" if collided else None,
        relative_impact_speed_mps=delta_v / 1.8 if collided else None,
        intervention_triggered=arm != "none",
        intervention_time_s=0.5 if arm != "none" else None,
        min_ttc_s=0.2,
        scenario_parameters={"decision_step_s": 0.05, "seed_value": float(seed)},
        collision_reconstruction_id=(
            "pre-decision-step-equal-mass-inelastic-v1" if collided else None
        ),
        collision_kinematics=kinematics,
        controller_parameters={},
    )


def test_audit_and_analysis_preserve_pairing() -> None:
    events = [
        _event("p1", "none", True, 30.0),
        _event("p1", "active", True, 20.0),
        _event("p2", "none", True, 20.0),
        _event("p2", "active", False),
        _event("p3", "none", True, 25.0),
        _event("p3", "active", True, 15.0),
    ]
    audit = audit_paired_cell(events, expected_arms=("none", "active"))
    assert audit["n_pairs"] == 3
    result = analyze_arm(
        events,
        intervention_arm="active",
        mapping="nhtsa",
        bootstrap_replicates=50,
        bootstrap_seed=7,
    )
    assert result["point_estimate"]["n_residual_collisions"] == 2
    assert result["point_estimate"]["expected_harm_improved"] is True


def test_audit_rejects_exogenous_mismatch() -> None:
    baseline = _event("p1", "none", True)
    active = replace(
        _event("p1", "active", True),
        scenario_parameters={"decision_step_s": 0.05, "seed_value": 999.0},
    )
    with pytest.raises(ValueError, match="exogenous scenario mismatch"):
        audit_paired_cell([baseline, active], expected_arms=("none", "active"))


def test_event_probability_uses_more_exposed_vehicle() -> None:
    event = _event("p1", "none", True)
    probability = event_injury_probability(event, mapping="mcmurry")
    assert probability is not None
    assert 0.0 < probability < 1.0


def test_event_probability_aggregation_exposes_both_vehicles() -> None:
    event = _event("p1", "none", True)
    kinematics = dict(event.collision_kinematics or {})
    kinematics["other_delta_v_kph"] = 35.0
    asymmetric = replace(event, collision_kinematics=kinematics)
    vehicle_risks = event_injury_probabilities(asymmetric, mapping="nhtsa")
    assert vehicle_risks is not None
    ego, other = vehicle_risks
    assert other > ego
    assert aggregate_event_injury_probability(
        asymmetric, mapping="nhtsa", aggregation="maximum"
    ) == pytest.approx(other)
    assert aggregate_event_injury_probability(
        asymmetric, mapping="nhtsa", aggregation="mean"
    ) == pytest.approx((ego + other) / 2.0)
    assert aggregate_event_injury_probability(
        asymmetric, mapping="nhtsa", aggregation="ego"
    ) == pytest.approx(ego)
    assert aggregate_event_injury_probability(
        asymmetric, mapping="nhtsa", aggregation="other"
    ) == pytest.approx(other)


def test_event_probability_aggregation_rejects_unknown_rule() -> None:
    with pytest.raises(ValueError, match="unknown event severity aggregation"):
        aggregate_event_injury_probability(
            _event("p1", "none", True),
            mapping="nhtsa",
            aggregation="median",
        )


def test_equal_mass_sensitivity_reproduces_logged_nhtsa_risk() -> None:
    event = _event("p1", "none", True)
    central = event_injury_probability(event, mapping="nhtsa")
    sensitivity = event_injury_probability_central_sensitivity(
        event,
        mapping="nhtsa",
        ego_mass_ratio=1.0,
        other_mass_ratio=1.0,
        restitution=0.0,
    )
    assert sensitivity == pytest.approx(central)


def test_sensitivity_rejects_invalid_mechanics() -> None:
    with pytest.raises(ValueError, match="mass ratios must be positive"):
        event_injury_probability_central_sensitivity(
            _event("p1", "none", True),
            mapping="mcmurry",
            ego_mass_ratio=0.0,
            other_mass_ratio=1.0,
            restitution=0.0,
        )
