"""Deterministic lead-braking mechanism pilot for MetaDrive.

This module is instrumentation for event-support testing. Relative impact speed
is a kinematic surrogate and must not be described as an observed injury.
"""

from dataclasses import dataclass
from math import hypot, isfinite

from .event_log import EVENT_SCHEMA_VERSION, ExposureEvent
from .injury_risk import equal_mass_inelastic_collision_kinematics


def compute_ttc_s(gap_m: float, closing_speed_mps: float) -> float | None:
    """Return constant-velocity TTC, or ``None`` when vehicles are not closing."""

    if not isfinite(gap_m) or not isfinite(closing_speed_mps):
        raise ValueError("gap and closing speed must be finite")
    if closing_speed_mps <= 0:
        return None
    return max(gap_m, 0.0) / closing_speed_mps


def should_trigger_brake(*, ttc_s: float | None, threshold_s: float) -> bool:
    """Apply a frozen TTC threshold; lower TTC means more imminent conflict."""

    if not isfinite(threshold_s) or threshold_s <= 0:
        raise ValueError("threshold_s must be finite and positive")
    return ttc_s is not None and ttc_s <= threshold_s


def intervention_threshold_s(arm: str, *, fallback_s: float) -> float | None:
    """Resolve an arm label to its TTC threshold.

    The legacy ``threshold-brake`` label is retained for the lifecycle smoke
    test. Pilot response surfaces use explicit labels such as ``ttc-1.5``.
    """

    if arm == "none":
        return None
    if arm == "threshold-brake":
        threshold = fallback_s
    elif arm.startswith("ttc-"):
        try:
            threshold = float(arm.removeprefix("ttc-"))
        except ValueError as exc:
            raise ValueError(f"unsupported arm: {arm}") from exc
    else:
        raise ValueError(f"unsupported arm: {arm}")
    if not isfinite(threshold) or threshold <= 0:
        raise ValueError(f"arm threshold must be finite and positive: {arm}")
    return threshold


@dataclass(frozen=True, slots=True)
class LeadBrakingConfig:
    """Parameters defining one paired lead-braking exposure."""

    run_id: str
    seed: int
    arm: str
    ego_speed_mps: float = 15.0
    lead_speed_mps: float = 8.0
    headway_m: float = 30.0
    lead_brake_onset_s: float = 1.0
    lead_deceleration_mps2: float = 7.0
    intervention_ttc_s: float = 1.5
    horizon_s: float = 6.0
    decision_step_s: float = 0.1

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        intervention_threshold_s(self.arm, fallback_s=self.intervention_ttc_s)
        positive = {
            "ego_speed_mps": self.ego_speed_mps,
            "headway_m": self.headway_m,
            "lead_deceleration_mps2": self.lead_deceleration_mps2,
            "intervention_ttc_s": self.intervention_ttc_s,
            "horizon_s": self.horizon_s,
            "decision_step_s": self.decision_step_s,
        }
        if any(not isfinite(value) or value <= 0 for value in positive.values()):
            raise ValueError(f"positive finite parameters required: {positive}")
        if not isfinite(self.lead_speed_mps) or self.lead_speed_mps < 0:
            raise ValueError("lead_speed_mps must be finite and non-negative")
        if not isfinite(self.lead_brake_onset_s) or self.lead_brake_onset_s < 0:
            raise ValueError("lead_brake_onset_s must be finite and non-negative")
        if self.decision_step_s not in {0.05, 0.1}:
            raise ValueError("decision_step_s must be 0.05 or 0.1")


def run_lead_braking_exposure(config: LeadBrakingConfig) -> ExposureEvent:
    """Run one headless MetaDrive exposure and return a validated terminal event."""

    from metadrive import MetaDriveEnv
    from metadrive.component.pgblock.first_block import FirstPGBlock
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
    from metadrive.version import VERSION

    step_dt_s = config.decision_step_s
    physics_step_s = 0.01
    decision_repeat = round(step_dt_s / physics_step_s)
    horizon_steps = round(config.horizon_s / step_dt_s)
    env = MetaDriveEnv(
        {
            "use_render": False,
            "image_observation": False,
            "map": "S",
            "num_scenarios": 1,
            "start_seed": config.seed,
            "random_spawn_lane_index": False,
            "traffic_density": 0.0,
            "accident_prob": 0.0,
            "show_logo": False,
            "show_fps": False,
            "log_level": 30,
            "physics_world_step_size": physics_step_s,
            "decision_repeat": decision_repeat,
            "horizon": horizon_steps,
            "crash_vehicle_done": True,
            "agent_configs": {
                "default_agent": {
                    "spawn_lane_index": (
                        FirstPGBlock.NODE_1,
                        FirstPGBlock.NODE_2,
                        0,
                    ),
                    "spawn_longitude": 5.0,
                    "spawn_velocity": [config.ego_speed_mps, 0.0],
                    "spawn_velocity_car_frame": True,
                }
            },
        }
    )

    intervention_triggered = False
    intervention_time_s: float | None = None
    min_ttc_s: float | None = None
    collided = False
    relative_impact_speed_mps: float | None = None
    collision_kinematics: dict[str, float] | None = None
    termination_reason = "horizon"
    completed_steps = 0
    threshold_s = intervention_threshold_s(
        config.arm, fallback_s=config.intervention_ttc_s
    )

    try:
        env.reset(seed=config.seed)
        ego = env.agent
        lane = env.current_map.road_network.get_lane(ego.lane_index)
        ego_longitudinal, _ = lane.local_coordinates(ego.position)
        lead = env.engine.spawn_object(
            TrafficDefaultVehicle,
            vehicle_config={
                "spawn_lane_index": ego.lane_index,
                "spawn_longitude": float(ego_longitudinal + config.headway_m),
                "spawn_lateral": 0.0,
                "spawn_velocity": [config.lead_speed_mps, 0.0],
                "spawn_velocity_car_frame": True,
                "show_navi_mark": False,
                "show_dest_mark": False,
            },
        )

        for step in range(horizon_steps):
            time_s = step * step_dt_s
            if time_s >= config.lead_brake_onset_s:
                elapsed = time_s - config.lead_brake_onset_s
                lead_speed = max(
                    0.0,
                    config.lead_speed_mps - config.lead_deceleration_mps2 * elapsed,
                )
                lead.set_velocity([1.0, 0.0], lead_speed, in_local_frame=True)

            ego_longitudinal, _ = lane.local_coordinates(ego.position)
            lead_longitudinal, _ = lane.local_coordinates(lead.position)
            bumper_gap = (
                lead_longitudinal - ego_longitudinal - 0.5 * (ego.LENGTH + lead.LENGTH)
            )
            ttc_s = compute_ttc_s(bumper_gap, ego.speed - lead.speed)
            if ttc_s is not None:
                min_ttc_s = ttc_s if min_ttc_s is None else min(min_ttc_s, ttc_s)

            if (
                threshold_s is not None
                and not intervention_triggered
                and should_trigger_brake(ttc_s=ttc_s, threshold_s=threshold_s)
            ):
                intervention_triggered = True
                intervention_time_s = time_s

            action = [0.0, -1.0 if intervention_triggered else 0.0]
            pre_step_ego_velocity = (
                float(ego.velocity[0]),
                float(ego.velocity[1]),
            )
            pre_step_other_velocity = (
                float(lead.velocity[0]),
                float(lead.velocity[1]),
            )
            pre_step_ego_heading = float(ego.heading_theta)
            pre_step_other_heading = float(lead.heading_theta)
            _, _, terminated, truncated, info = env.step(action)
            completed_steps = step + 1

            if bool(info["crash_vehicle"]):
                collided = True
                relative_velocity = (
                    pre_step_ego_velocity[0] - pre_step_other_velocity[0],
                    pre_step_ego_velocity[1] - pre_step_other_velocity[1],
                )
                relative_impact_speed_mps = hypot(
                    float(relative_velocity[0]), float(relative_velocity[1])
                )
                collision_kinematics = equal_mass_inelastic_collision_kinematics(
                    ego_velocity_mps=pre_step_ego_velocity,
                    other_velocity_mps=pre_step_other_velocity,
                    ego_heading_rad=pre_step_ego_heading,
                    other_heading_rad=pre_step_other_heading,
                )
                collision_kinematics.update(
                    {
                        "post_step_ego_velocity_x_mps": float(ego.velocity[0]),
                        "post_step_ego_velocity_y_mps": float(ego.velocity[1]),
                        "post_step_other_velocity_x_mps": float(lead.velocity[0]),
                        "post_step_other_velocity_y_mps": float(lead.velocity[1]),
                        "post_step_ego_heading_rad": float(ego.heading_theta),
                        "post_step_other_heading_rad": float(lead.heading_theta),
                    }
                )
                termination_reason = "vehicle-collision"
                break
            if terminated:
                termination_reason = "terminated"
                break
            if truncated:
                termination_reason = "truncated"
                break
    finally:
        env.close()

    return ExposureEvent(
        schema_version=EVENT_SCHEMA_VERSION,
        run_id=config.run_id,
        pair_id=f"lead-braking-seed-{config.seed}",
        arm=config.arm,
        controller_id="open-loop-coast-ttc-brake-v1",
        mechanism="lead-braking",
        exogenous_seed=config.seed,
        simulator_name="MetaDrive",
        simulator_version=VERSION,
        step_count=completed_steps,
        termination_reason=termination_reason,
        collided=collided,
        collision_type="vehicle" if collided else None,
        relative_impact_speed_mps=relative_impact_speed_mps,
        collision_reconstruction_id=(
            "pre-decision-step-equal-mass-inelastic-v1" if collided else None
        ),
        collision_kinematics=collision_kinematics,
        intervention_triggered=intervention_triggered,
        intervention_time_s=intervention_time_s,
        min_ttc_s=min_ttc_s,
        controller_parameters={
            "intervention_enabled": 0.0 if config.arm == "none" else 1.0,
            "ttc_threshold_s": 0.0 if threshold_s is None else threshold_s,
        },
        scenario_parameters={
            "ego_speed_mps": config.ego_speed_mps,
            "lead_speed_mps": config.lead_speed_mps,
            "headway_m": config.headway_m,
            "lead_brake_onset_s": config.lead_brake_onset_s,
            "lead_deceleration_mps2": config.lead_deceleration_mps2,
            "horizon_s": config.horizon_s,
            "decision_step_s": config.decision_step_s,
        },
    )
