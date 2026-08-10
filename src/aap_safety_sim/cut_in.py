"""Deterministic adjacent-lane cut-in mechanism for paired safety simulation."""

from dataclasses import dataclass
from math import atan2, cos, hypot, isclose, isfinite, sin

from numpy import array

from .crossing_vehicle import closest_approach_ttc_s
from .event_log import EVENT_SCHEMA_VERSION, ExposureEvent
from .injury_risk import equal_mass_inelastic_collision_kinematics
from .lead_braking import intervention_threshold_s, should_trigger_brake


def smooth_lane_change_progress(
    *, time_s: float, onset_s: float, duration_s: float
) -> tuple[float, float]:
    """Return smoothstep progress and time derivative for a lane change."""

    if any(not isfinite(value) for value in (time_s, onset_s, duration_s)):
        raise ValueError("lane-change timing must be finite")
    if onset_s < 0 or duration_s <= 0:
        raise ValueError("onset must be non-negative and duration positive")
    normalized = (time_s - onset_s) / duration_s
    if normalized <= 0:
        return 0.0, 0.0
    if normalized >= 1:
        return 1.0, 0.0
    progress = 3.0 * normalized**2 - 2.0 * normalized**3
    derivative = 6.0 * normalized * (1.0 - normalized) / duration_s
    return progress, derivative


def smoothstep_peak_lateral_acceleration_mps2(
    *, lane_change_width_m: float, duration_s: float
) -> float:
    """Return the endpoint peak magnitude for a cubic smoothstep lane change."""

    if (
        not isfinite(lane_change_width_m)
        or not isfinite(duration_s)
        or lane_change_width_m <= 0
        or duration_s <= 0
    ):
        raise ValueError("lane-change width and duration must be positive and finite")
    return 6.0 * lane_change_width_m / duration_s**2


@dataclass(frozen=True, slots=True)
class CutInConfig:
    """Parameters defining one adjacent-lane cut-in exposure."""

    run_id: str
    seed: int
    arm: str
    ego_speed_mps: float = 22.0
    challenger_speed_mps: float = 14.0
    initial_center_gap_m: float = 22.0
    cut_in_onset_s: float = 0.8
    cut_in_duration_s: float = 1.0
    collision_distance_m: float = 3.0
    horizon_s: float = 6.0
    decision_step_s: float = 0.05
    lane_change_width_m: float = 3.5
    behavior_version: int = 1

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        intervention_threshold_s(self.arm, fallback_s=0.6)
        positive = {
            "ego_speed_mps": self.ego_speed_mps,
            "challenger_speed_mps": self.challenger_speed_mps,
            "initial_center_gap_m": self.initial_center_gap_m,
            "cut_in_duration_s": self.cut_in_duration_s,
            "collision_distance_m": self.collision_distance_m,
            "horizon_s": self.horizon_s,
            "decision_step_s": self.decision_step_s,
            "lane_change_width_m": self.lane_change_width_m,
        }
        if any(not isfinite(value) or value <= 0 for value in positive.values()):
            raise ValueError(f"positive finite parameters required: {positive}")
        if not isfinite(self.cut_in_onset_s) or self.cut_in_onset_s < 0:
            raise ValueError("cut_in_onset_s must be finite and non-negative")
        if self.decision_step_s not in {0.05, 0.1}:
            raise ValueError("decision_step_s must be 0.05 or 0.1")
        if self.behavior_version not in {1, 2}:
            raise ValueError("behavior_version must be 1 or 2")


def run_cut_in_exposure(
    config: CutInConfig, *, trace_rows: list[dict[str, object]] | None = None
) -> ExposureEvent:
    """Run one headless cut-in exposure, optionally capturing a state trace.

    Trace capture is observational: it records the same pre/post decision-step
    states used by the frozen event calculation and does not change actions,
    collision labels, or termination logic.
    """

    from metadrive import MetaDriveEnv
    from metadrive.component.pgblock.first_block import FirstPGBlock
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
    from metadrive.version import VERSION

    physics_step_s = 0.01
    decision_repeat = round(config.decision_step_s / physics_step_s)
    horizon_steps = round(config.horizon_s / config.decision_step_s)
    threshold_s = intervention_threshold_s(config.arm, fallback_s=0.6)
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
        target_lane = env.current_map.road_network.get_lane(ego.lane_index)
        adjacent_index = (
            FirstPGBlock.NODE_1,
            FirstPGBlock.NODE_2,
            1,
        )
        adjacent_lane = env.current_map.road_network.get_lane(adjacent_index)
        ego_longitudinal, _ = target_lane.local_coordinates(ego.position)
        initial_longitudinal = ego_longitudinal + config.initial_center_gap_m
        target_center = target_lane.position(initial_longitudinal, 0.0)
        adjacent_center = adjacent_lane.position(initial_longitudinal, 0.0)
        actual_lane_width = hypot(
            float(target_center[0] - adjacent_center[0]),
            float(target_center[1] - adjacent_center[1]),
        )
        if not isclose(actual_lane_width, config.lane_change_width_m, abs_tol=0.05):
            raise ValueError(
                f"lane width mismatch: actual={actual_lane_width}, "
                f"expected={config.lane_change_width_m}"
            )
        challenger = env.engine.spawn_object(
            TrafficDefaultVehicle,
            vehicle_config={
                "spawn_lane_index": adjacent_index,
                "spawn_longitude": float(initial_longitudinal),
                "spawn_lateral": 0.0,
                "spawn_velocity": [config.challenger_speed_mps, 0.0],
                "spawn_velocity_car_frame": True,
                "navigation_module": None,
                "show_navi_mark": False,
                "show_dest_mark": False,
            },
        )

        for step in range(horizon_steps):
            time_s = step * config.decision_step_s
            longitudinal = initial_longitudinal + config.challenger_speed_mps * time_s
            progress, progress_rate = smooth_lane_change_progress(
                time_s=time_s,
                onset_s=config.cut_in_onset_s,
                duration_s=config.cut_in_duration_s,
            )
            adjacent_position = adjacent_lane.position(longitudinal, 0.0)
            target_position = target_lane.position(longitudinal, 0.0)
            world_position = (
                1.0 - progress
            ) * adjacent_position + progress * target_position
            lateral_displacement = target_position - adjacent_position
            lane_heading = target_lane.heading_theta_at(longitudinal)
            longitudinal_velocity = config.challenger_speed_mps * array(
                [cos(lane_heading), sin(lane_heading)]
            )
            velocity = longitudinal_velocity + progress_rate * lateral_displacement
            heading = atan2(float(velocity[1]), float(velocity[0]))
            challenger.set_position(world_position)
            challenger.set_heading_theta(heading)
            challenger.set_velocity([float(velocity[0]), float(velocity[1])])

            pre_ego_position = (
                float(ego.position[0]),
                float(ego.position[1]),
            )
            pre_other_position = (
                float(challenger.position[0]),
                float(challenger.position[1]),
            )
            pre_ego_longitudinal, pre_ego_lateral = target_lane.local_coordinates(
                pre_ego_position
            )
            pre_other_longitudinal, pre_other_lateral = target_lane.local_coordinates(
                pre_other_position
            )

            relative_position = challenger.position - ego.position
            relative_velocity = challenger.velocity - ego.velocity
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
            if (
                threshold_s is not None
                and not intervention_triggered
                and should_trigger_brake(ttc_s=ttc_s, threshold_s=threshold_s)
            ):
                intervention_triggered = True
                intervention_time_s = time_s

            pre_step_ego_velocity = (
                float(ego.velocity[0]),
                float(ego.velocity[1]),
            )
            pre_step_other_velocity = (
                float(challenger.velocity[0]),
                float(challenger.velocity[1]),
            )
            pre_step_ego_heading = float(ego.heading_theta)
            pre_step_other_heading = float(challenger.heading_theta)
            action = [0.0, -1.0 if intervention_triggered else 0.0]
            _, _, terminated, truncated, info = env.step(action)
            completed_steps = step + 1
            if trace_rows is not None:
                post_ego_position = (
                    float(ego.position[0]),
                    float(ego.position[1]),
                )
                post_other_position = (
                    float(challenger.position[0]),
                    float(challenger.position[1]),
                )
                post_ego_longitudinal, post_ego_lateral = target_lane.local_coordinates(
                    post_ego_position
                )
                post_other_longitudinal, post_other_lateral = (
                    target_lane.local_coordinates(post_other_position)
                )
                trace_rows.append(
                    {
                        "step": step,
                        "time_s": time_s,
                        "arm": config.arm,
                        "decision_step_s": config.decision_step_s,
                        "ttc_s": ttc_s,
                        "threshold_s": threshold_s,
                        "intervention_triggered": intervention_triggered,
                        "intervention_time_s": intervention_time_s,
                        "lane_change_progress": progress,
                        "ego_longitudinal_target_lane_m": float(pre_ego_longitudinal),
                        "ego_lateral_target_lane_m": float(pre_ego_lateral),
                        "other_longitudinal_target_lane_m": float(
                            pre_other_longitudinal
                        ),
                        "other_lateral_target_lane_m": float(pre_other_lateral),
                        "relative_longitudinal_m": float(
                            pre_other_longitudinal - pre_ego_longitudinal
                        ),
                        "relative_lateral_m": float(
                            pre_other_lateral - pre_ego_lateral
                        ),
                        "pre_center_distance_m": hypot(
                            pre_other_position[0] - pre_ego_position[0],
                            pre_other_position[1] - pre_ego_position[1],
                        ),
                        "pre_ego_velocity_x_mps": pre_step_ego_velocity[0],
                        "pre_ego_velocity_y_mps": pre_step_ego_velocity[1],
                        "pre_other_velocity_x_mps": pre_step_other_velocity[0],
                        "pre_other_velocity_y_mps": pre_step_other_velocity[1],
                        "post_ego_longitudinal_target_lane_m": float(
                            post_ego_longitudinal
                        ),
                        "post_ego_lateral_target_lane_m": float(post_ego_lateral),
                        "post_other_longitudinal_target_lane_m": float(
                            post_other_longitudinal
                        ),
                        "post_other_lateral_target_lane_m": float(post_other_lateral),
                        "post_center_distance_m": hypot(
                            post_other_position[0] - post_ego_position[0],
                            post_other_position[1] - post_ego_position[1],
                        ),
                        "crash_vehicle": bool(info["crash_vehicle"]),
                        "terminated": bool(terminated),
                        "truncated": bool(truncated),
                    }
                )
            if bool(info["crash_vehicle"]):
                collided = True
                relative_impact_speed_mps = hypot(
                    pre_step_ego_velocity[0] - pre_step_other_velocity[0],
                    pre_step_ego_velocity[1] - pre_step_other_velocity[1],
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
                        "post_step_other_velocity_x_mps": float(challenger.velocity[0]),
                        "post_step_other_velocity_y_mps": float(challenger.velocity[1]),
                        "post_step_ego_heading_rad": float(ego.heading_theta),
                        "post_step_other_heading_rad": float(challenger.heading_theta),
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
        pair_id=f"cut-in-seed-{config.seed}",
        arm=config.arm,
        controller_id="cut-in-closest-approach-ttc-brake-v1",
        mechanism=f"adjacent-lane-cut-in-v{config.behavior_version}",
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
            "challenger_speed_mps": config.challenger_speed_mps,
            "initial_center_gap_m": config.initial_center_gap_m,
            "cut_in_onset_s": config.cut_in_onset_s,
            "cut_in_duration_s": config.cut_in_duration_s,
            "collision_distance_m": config.collision_distance_m,
            "horizon_s": config.horizon_s,
            "decision_step_s": config.decision_step_s,
            "lane_change_width_m": config.lane_change_width_m,
            "peak_lateral_acceleration_mps2": (
                smoothstep_peak_lateral_acceleration_mps2(
                    lane_change_width_m=config.lane_change_width_m,
                    duration_s=config.cut_in_duration_s,
                )
            ),
            "behavior_version": float(config.behavior_version),
        },
    )
