"""Perpendicular crossing-vehicle mechanism pilot for MetaDrive."""

from dataclasses import dataclass
from math import cos, hypot, isclose, isfinite, sin

from .event_log import EVENT_SCHEMA_VERSION, ExposureEvent
from .injury_risk import equal_mass_inelastic_collision_kinematics
from .lead_braking import intervention_threshold_s, should_trigger_brake


def closest_approach_ttc_s(
    *,
    relative_position: tuple[float, float],
    relative_velocity: tuple[float, float],
    collision_distance_m: float,
) -> float | None:
    """Return time to closest collision-course approach under constant velocity."""

    values = (*relative_position, *relative_velocity, collision_distance_m)
    if any(not isfinite(value) for value in values):
        raise ValueError("closest-approach inputs must be finite")
    if collision_distance_m <= 0:
        raise ValueError("collision_distance_m must be positive")

    rx, ry = relative_position
    vx, vy = relative_velocity
    if hypot(rx, ry) <= collision_distance_m:
        return 0.0
    speed_squared = vx * vx + vy * vy
    if speed_squared == 0:
        return None
    time_s = -(rx * vx + ry * vy) / speed_squared
    if time_s < 0:
        return None
    miss_x = rx + vx * time_s
    miss_y = ry + vy * time_s
    if hypot(miss_x, miss_y) > collision_distance_m:
        return None
    return time_s


def should_trigger_stopping_distance_brake(
    *,
    collision_course_ttc_s: float | None,
    speed_mps: float,
    distance_to_conflict_m: float,
    maximum_deceleration_mps2: float,
    stop_buffer_m: float,
) -> bool:
    """Return whether a collision course has entered the stopping envelope."""

    values = (
        speed_mps,
        distance_to_conflict_m,
        maximum_deceleration_mps2,
        stop_buffer_m,
    )
    if any(not isfinite(value) for value in values):
        raise ValueError("stopping-distance inputs must be finite")
    if speed_mps < 0 or maximum_deceleration_mps2 <= 0 or stop_buffer_m < 0:
        raise ValueError("invalid stopping-distance parameters")
    if collision_course_ttc_s is None or distance_to_conflict_m <= 0:
        return False
    stopping_envelope_m = (
        speed_mps * speed_mps / (2.0 * maximum_deceleration_mps2) + stop_buffer_m
    )
    return distance_to_conflict_m <= stopping_envelope_m


@dataclass(frozen=True, slots=True)
class CrossingVehicleConfig:
    """Parameters defining one perpendicular crossing exposure."""

    run_id: str
    seed: int
    arm: str
    ego_speed_mps: float = 15.0
    crossing_speed_mps: float = 8.0
    conflict_longitudinal_m: float = 28.0
    crossing_arrival_s: float = 1.9
    collision_distance_m: float = 3.0
    intervention_ttc_s: float = 1.5
    horizon_s: float = 5.0
    decision_step_s: float = 0.1
    controller_family: str = "ttc"
    maximum_deceleration_mps2: float = 6.0
    stop_buffer_m: float = 2.0

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.controller_family == "ttc":
            intervention_threshold_s(self.arm, fallback_s=self.intervention_ttc_s)
        elif self.arm not in {"none", "threshold-brake"}:
            if not self.arm.startswith("stop-a"):
                raise ValueError(f"unsupported stopping-distance arm: {self.arm}")
            try:
                arm_deceleration = float(self.arm.removeprefix("stop-a"))
            except ValueError as exc:
                raise ValueError(
                    f"unsupported stopping-distance arm: {self.arm}"
                ) from exc
            if not isclose(
                arm_deceleration,
                self.maximum_deceleration_mps2,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("stop arm and maximum_deceleration_mps2 disagree")
        positive = {
            "ego_speed_mps": self.ego_speed_mps,
            "crossing_speed_mps": self.crossing_speed_mps,
            "conflict_longitudinal_m": self.conflict_longitudinal_m,
            "crossing_arrival_s": self.crossing_arrival_s,
            "collision_distance_m": self.collision_distance_m,
            "intervention_ttc_s": self.intervention_ttc_s,
            "horizon_s": self.horizon_s,
            "decision_step_s": self.decision_step_s,
            "maximum_deceleration_mps2": self.maximum_deceleration_mps2,
        }
        if any(not isfinite(value) or value <= 0 for value in positive.values()):
            raise ValueError(f"positive finite parameters required: {positive}")
        if self.decision_step_s not in {0.05, 0.1}:
            raise ValueError("decision_step_s must be 0.05 or 0.1")
        if self.controller_family not in {"ttc", "stopping-distance"}:
            raise ValueError("controller_family must be ttc or stopping-distance")
        if not isfinite(self.stop_buffer_m) or self.stop_buffer_m < 0:
            raise ValueError("stop_buffer_m must be finite and non-negative")


def run_crossing_vehicle_exposure(config: CrossingVehicleConfig) -> ExposureEvent:
    """Run one headless perpendicular-conflict exposure."""

    from metadrive import MetaDriveEnv
    from metadrive.component.pgblock.first_block import FirstPGBlock
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
    from metadrive.version import VERSION

    step_dt_s = config.decision_step_s
    physics_step_s = 0.01
    decision_repeat = round(step_dt_s / physics_step_s)
    horizon_steps = round(config.horizon_s / step_dt_s)
    threshold_s = (
        intervention_threshold_s(config.arm, fallback_s=config.intervention_ttc_s)
        if config.controller_family == "ttc"
        else (None if config.arm == "none" else 1.0)
    )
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

    try:
        env.reset(seed=config.seed)
        ego = env.agent
        lane = env.current_map.road_network.get_lane(ego.lane_index)
        ego_longitudinal, _ = lane.local_coordinates(ego.position)
        conflict_longitudinal = ego_longitudinal + config.conflict_longitudinal_m
        conflict_position = lane.position(conflict_longitudinal, 0.0)
        lane_heading = lane.heading_theta_at(conflict_longitudinal)
        cross_heading = lane_heading + 0.5 * 3.141592653589793
        cross_direction = (-sin(lane_heading), cos(lane_heading))
        start_offset_m = config.crossing_speed_mps * config.crossing_arrival_s
        cross_start = [
            float(conflict_position[0] - cross_direction[0] * start_offset_m),
            float(conflict_position[1] - cross_direction[1] * start_offset_m),
        ]
        crossing = env.engine.spawn_object(
            TrafficDefaultVehicle,
            vehicle_config={
                "spawn_position_heading": [cross_start, cross_heading],
                "spawn_velocity": [config.crossing_speed_mps, 0.0],
                "spawn_velocity_car_frame": True,
                "navigation_module": None,
                "show_navi_mark": False,
                "show_dest_mark": False,
            },
        )

        for step in range(horizon_steps):
            time_s = step * step_dt_s
            crossing.set_velocity(
                [1.0, 0.0], config.crossing_speed_mps, in_local_frame=True
            )
            relative_position = crossing.position - ego.position
            relative_velocity = crossing.velocity - ego.velocity
            ttc_s = closest_approach_ttc_s(
                relative_position=(
                    float(relative_position[0]),
                    float(relative_position[1]),
                ),
                relative_velocity=(
                    float(relative_velocity[0]),
                    float(relative_velocity[1]),
                ),
                collision_distance_m=config.collision_distance_m,
            )
            if ttc_s is not None:
                min_ttc_s = ttc_s if min_ttc_s is None else min(min_ttc_s, ttc_s)
            ego_longitudinal, _ = lane.local_coordinates(ego.position)
            distance_to_conflict_m = max(
                0.0,
                conflict_longitudinal - ego_longitudinal - config.collision_distance_m,
            )
            ttc_trigger = (
                config.controller_family == "ttc"
                and threshold_s is not None
                and should_trigger_brake(ttc_s=ttc_s, threshold_s=threshold_s)
            )
            stopping_trigger = (
                config.controller_family == "stopping-distance"
                and threshold_s is not None
                and should_trigger_stopping_distance_brake(
                    collision_course_ttc_s=ttc_s,
                    speed_mps=float(ego.speed),
                    distance_to_conflict_m=distance_to_conflict_m,
                    maximum_deceleration_mps2=config.maximum_deceleration_mps2,
                    stop_buffer_m=config.stop_buffer_m,
                )
            )
            if not intervention_triggered and (ttc_trigger or stopping_trigger):
                intervention_triggered = True
                intervention_time_s = time_s

            action = [0.0, -1.0 if intervention_triggered else 0.0]
            pre_step_ego_velocity = (
                float(ego.velocity[0]),
                float(ego.velocity[1]),
            )
            pre_step_other_velocity = (
                float(crossing.velocity[0]),
                float(crossing.velocity[1]),
            )
            pre_step_ego_heading = float(ego.heading_theta)
            pre_step_other_heading = float(crossing.heading_theta)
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
                        "post_step_other_velocity_x_mps": float(crossing.velocity[0]),
                        "post_step_other_velocity_y_mps": float(crossing.velocity[1]),
                        "post_step_ego_heading_rad": float(ego.heading_theta),
                        "post_step_other_heading_rad": float(crossing.heading_theta),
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
        pair_id=f"crossing-vehicle-seed-{config.seed}",
        arm=config.arm,
        controller_id=(
            "open-loop-coast-closest-approach-brake-v1"
            if config.controller_family == "ttc"
            else "open-loop-coast-stopping-envelope-brake-v1"
        ),
        mechanism="crossing-vehicle",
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
        controller_parameters=(
            {
                "intervention_enabled": 0.0 if config.arm == "none" else 1.0,
                "ttc_threshold_s": (
                    config.intervention_ttc_s
                    if config.arm == "threshold-brake"
                    else (
                        float(config.arm.removeprefix("ttc-"))
                        if config.arm.startswith("ttc-")
                        else 0.0
                    )
                ),
            }
            if config.controller_family == "ttc"
            else {
                "intervention_enabled": 0.0 if config.arm == "none" else 1.0,
                "maximum_deceleration_mps2": config.maximum_deceleration_mps2,
                "stop_buffer_m": config.stop_buffer_m,
            }
        ),
        scenario_parameters={
            "ego_speed_mps": config.ego_speed_mps,
            "crossing_speed_mps": config.crossing_speed_mps,
            "conflict_longitudinal_m": config.conflict_longitudinal_m,
            "crossing_arrival_s": config.crossing_arrival_s,
            "collision_distance_m": config.collision_distance_m,
            "horizon_s": config.horizon_s,
            "decision_step_s": config.decision_step_s,
        },
    )
