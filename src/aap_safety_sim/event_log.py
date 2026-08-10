"""Versioned, append-only exposure event records for simulator pilots."""

import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Iterable

EVENT_SCHEMA_VERSION = "1.2.0"
SUPPORTED_EVENT_SCHEMA_VERSIONS = {"1.0.0", "1.1.0", EVENT_SCHEMA_VERSION}

REQUIRED_COLLISION_KINEMATICS = {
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
}


def _validate_optional_nonnegative(value: float | None, *, field: str) -> None:
    if value is None:
        return
    if not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative")


@dataclass(frozen=True, slots=True)
class ExposureEvent:
    """Terminal summary for one arm of one matched scenario exposure."""

    schema_version: str
    run_id: str
    pair_id: str
    arm: str
    controller_id: str
    mechanism: str
    exogenous_seed: int
    simulator_name: str
    simulator_version: str
    step_count: int
    termination_reason: str
    collided: bool
    collision_type: str | None
    relative_impact_speed_mps: float | None
    intervention_triggered: bool
    intervention_time_s: float | None
    min_ttc_s: float | None
    scenario_parameters: dict[str, float] | None = None
    collision_reconstruction_id: str | None = None
    collision_kinematics: dict[str, float] | None = None
    controller_parameters: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_EVENT_SCHEMA_VERSIONS:
            raise ValueError(
                f"unsupported event schema: {self.schema_version}; "
                f"supported {sorted(SUPPORTED_EVENT_SCHEMA_VERSIONS)}"
            )
        identifiers = {
            "run_id": self.run_id,
            "pair_id": self.pair_id,
            "arm": self.arm,
            "controller_id": self.controller_id,
            "mechanism": self.mechanism,
            "simulator_name": self.simulator_name,
            "simulator_version": self.simulator_version,
            "termination_reason": self.termination_reason,
        }
        empty = [name for name, value in identifiers.items() if not value]
        if empty:
            raise ValueError(f"identifier fields must be non-empty: {empty}")
        if self.exogenous_seed < 0:
            raise ValueError("exogenous_seed must be non-negative")
        if self.step_count < 0:
            raise ValueError("step_count must be non-negative")
        if self.schema_version in {"1.1.0", EVENT_SCHEMA_VERSION}:
            if not self.scenario_parameters:
                raise ValueError(
                    "scenario_parameters are required by event schema 1.1.0+"
                )
            invalid_parameters = [
                name
                for name, value in self.scenario_parameters.items()
                if not name or not isfinite(value)
            ]
            if invalid_parameters:
                raise ValueError(f"invalid scenario_parameters: {invalid_parameters}")

        _validate_optional_nonnegative(
            self.relative_impact_speed_mps, field="relative_impact_speed_mps"
        )
        _validate_optional_nonnegative(
            self.intervention_time_s, field="intervention_time_s"
        )
        _validate_optional_nonnegative(self.min_ttc_s, field="min_ttc_s")
        if self.controller_parameters is not None:
            invalid_controller_parameters = [
                name
                for name, value in self.controller_parameters.items()
                if not name or not isfinite(value)
            ]
            if invalid_controller_parameters:
                raise ValueError(
                    f"invalid controller_parameters: {invalid_controller_parameters}"
                )

        if self.collided:
            if not self.collision_type:
                raise ValueError("collision_type is required for a collision")
            if self.relative_impact_speed_mps is None:
                raise ValueError(
                    "relative_impact_speed_mps is required for a collision"
                )
            if self.schema_version == EVENT_SCHEMA_VERSION:
                if not self.collision_reconstruction_id:
                    raise ValueError(
                        "collision_reconstruction_id is required by schema 1.2.0"
                    )
                if self.collision_kinematics is None:
                    raise ValueError(
                        "collision_kinematics are required by schema 1.2.0"
                    )
                missing = (
                    REQUIRED_COLLISION_KINEMATICS - self.collision_kinematics.keys()
                )
                invalid = [
                    name
                    for name, value in self.collision_kinematics.items()
                    if not name or not isfinite(value)
                ]
                if missing or invalid:
                    raise ValueError(
                        f"invalid collision_kinematics: missing={sorted(missing)}, "
                        f"invalid={invalid}"
                    )
        elif (
            self.collision_type is not None
            or self.relative_impact_speed_mps is not None
            or self.collision_reconstruction_id is not None
            or self.collision_kinematics is not None
        ):
            raise ValueError("non-collision event must not contain impact fields")

        if self.intervention_triggered and self.intervention_time_s is None:
            raise ValueError(
                "intervention_time_s is required when intervention is triggered"
            )
        if not self.intervention_triggered and self.intervention_time_s is not None:
            raise ValueError("non-triggered intervention must not have a trigger time")


def write_events_jsonl(path: Path, events: Iterable[ExposureEvent]) -> None:
    """Write a new immutable JSONL event file, refusing accidental overwrite."""

    rows = tuple(events)
    if not rows:
        raise ValueError("at least one event is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for event in rows:
            stream.write(json.dumps(asdict(event), sort_keys=True) + "\n")


def read_events_jsonl(path: Path) -> list[ExposureEvent]:
    """Read and validate every record in a versioned JSONL event file."""

    events: list[ExposureEvent] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                raise ValueError(f"blank line at {line_number}")
            try:
                payload = json.loads(line)
                events.append(ExposureEvent(**payload))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid event at line {line_number}: {exc}") from exc
    if not events:
        raise ValueError("event log is empty")
    return events
