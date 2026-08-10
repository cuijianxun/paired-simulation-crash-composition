"""Published occupant injury-risk mappings for planar vehicle crashes.

These functions map reconstructed collision kinematics to injury probability.
They do not turn simulator relative speed into observed injury data. Collision
reconstruction assumptions must be reported separately from the risk mapping.
"""

from __future__ import annotations

from math import atan2, cos, exp, hypot, isfinite, pi, sin

MPS_TO_KPH = 3.6
KPH_TO_MPH = 0.621371192237334


def _probability_from_log_odds(log_odds: float) -> float:
    if log_odds >= 0:
        inverse = exp(-log_odds)
        return 1.0 / (1.0 + inverse)
    odds = exp(log_odds)
    return odds / (1.0 + odds)


def _require_finite_nonnegative(value: float, *, field: str) -> None:
    if not isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative")


def nhtsa_mais3_plus_probability(delta_v_kph: float) -> float:
    """Return NHTSA all-crash occupant P(MAIS3+) from delta-v.

    The published model is ``logit(p) = -6.9540 + 0.1637 * D``, where
    ``D`` is delta-v in mph. The source pooled 2010--2015 NASS-CDS
    passenger-vehicle crashes. Values above 60 mph were consolidated at
    60 mph during model fitting, so this implementation rejects extrapolation.
    """

    _require_finite_nonnegative(delta_v_kph, field="delta_v_kph")
    delta_v_mph = delta_v_kph * KPH_TO_MPH
    if delta_v_mph > 60.0:
        raise ValueError("delta-v exceeds the NHTSA model's 60 mph fit boundary")
    return _probability_from_log_odds(-6.9540 + 0.1637 * delta_v_mph)


def mcmurry_mais3_plus_probability(
    delta_v_kph: float,
    pdof_rad: float,
    *,
    struck_heavy_vehicle: float = 0.0,
    unbelted: float = 0.17,
    rear_seat: float = 0.0,
    passenger: float = 0.0,
    female: float = 0.54,
    age_years: float = 42.0,
    vehicle_model_year: float = 2012.0,
) -> float:
    """Return omni-directional occupant P(MAIS3+) for a planar crash.

    Coefficients are the complete-case McMurry et al. model reproduced in
    Campolettano et al. (2025). Delta-v is in km/h and PDOF in radians.
    Binary covariates may be population-average fractions when computing a
    generalized rather than individual-specific risk.
    """

    _require_finite_nonnegative(delta_v_kph, field="delta_v_kph")
    if not isfinite(pdof_rad):
        raise ValueError("pdof_rad must be finite")
    for field, value in {
        "struck_heavy_vehicle": struck_heavy_vehicle,
        "unbelted": unbelted,
        "rear_seat": rear_seat,
        "passenger": passenger,
        "female": female,
    }.items():
        if not isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{field} must be finite and within [0, 1]")
    if not isfinite(age_years) or age_years < 18.0:
        raise ValueError("age_years must be finite and at least 18")
    if not isfinite(vehicle_model_year) or vehicle_model_year < 2002.0:
        raise ValueError("vehicle_model_year must be finite and at least 2002")

    model_year_relative_to_2010 = vehicle_model_year - 2010.0
    log_odds = (
        -9.995
        + 0.117 * delta_v_kph
        + 0.264 * cos(pdof_rad)
        - 0.249 * sin(pdof_rad)
        + 0.053 * cos(2.0 * pdof_rad)
        + 0.298 * sin(2.0 * pdof_rad)
        + 0.008 * cos(pdof_rad) * delta_v_kph
        - 0.010 * sin(pdof_rad) * delta_v_kph
        - 0.033 * cos(2.0 * pdof_rad) * delta_v_kph
        - 0.009 * sin(2.0 * pdof_rad) * delta_v_kph
        + 1.135 * struck_heavy_vehicle
        + 1.579 * unbelted
        + 0.091 * rear_seat
        + 0.331 * passenger
        + 0.257 * female
        + 0.047 * age_years
        - 0.052 * model_year_relative_to_2010
    )
    return _probability_from_log_odds(log_odds)


def equal_mass_inelastic_delta_v_kph(relative_impact_speed_mps: float) -> float:
    """Return a transparent equal-mass, perfectly inelastic delta-v proxy.

    This is a reconstruction sensitivity assumption for two passenger cars,
    not a measured delta-v. Each vehicle's delta-v is one half of closing
    speed only under the stated central-collision assumptions.
    """

    _require_finite_nonnegative(
        relative_impact_speed_mps, field="relative_impact_speed_mps"
    )
    return 0.5 * relative_impact_speed_mps * MPS_TO_KPH


def frontal_pdof_grid_rad() -> tuple[float, ...]:
    """Return the -40 to +40 degree PDOF grid used for TARGET frontal risk."""

    return tuple(degrees * pi / 180.0 for degrees in range(-40, 41, 10))


def pdof_from_delta_velocity_rad(
    delta_velocity: tuple[float, float], vehicle_heading_rad: float
) -> float:
    """Return SAE-style PDOF with frontal force centered at zero radians."""

    delta_x, delta_y = delta_velocity
    if any(not isfinite(value) for value in (*delta_velocity, vehicle_heading_rad)):
        raise ValueError("delta velocity and heading must be finite")
    if hypot(delta_x, delta_y) == 0.0:
        raise ValueError("PDOF is undefined for zero delta velocity")
    angle_in_vehicle_frame = atan2(delta_y, delta_x) - vehicle_heading_rad
    return (angle_in_vehicle_frame - pi + pi) % (2.0 * pi) - pi


def equal_mass_inelastic_collision_kinematics(
    *,
    ego_velocity_mps: tuple[float, float],
    other_velocity_mps: tuple[float, float],
    ego_heading_rad: float,
    other_heading_rad: float,
) -> dict[str, float]:
    """Reconstruct and retain a transparent two-car collision state."""

    values = (
        *ego_velocity_mps,
        *other_velocity_mps,
        ego_heading_rad,
        other_heading_rad,
    )
    if any(not isfinite(value) for value in values):
        raise ValueError("collision kinematics inputs must be finite")
    final_velocity = (
        0.5 * (ego_velocity_mps[0] + other_velocity_mps[0]),
        0.5 * (ego_velocity_mps[1] + other_velocity_mps[1]),
    )
    ego_delta_velocity = (
        final_velocity[0] - ego_velocity_mps[0],
        final_velocity[1] - ego_velocity_mps[1],
    )
    other_delta_velocity = (
        final_velocity[0] - other_velocity_mps[0],
        final_velocity[1] - other_velocity_mps[1],
    )
    relative_speed = hypot(
        ego_velocity_mps[0] - other_velocity_mps[0],
        ego_velocity_mps[1] - other_velocity_mps[1],
    )
    if relative_speed == 0.0:
        raise ValueError("collision reconstruction requires non-zero relative speed")
    return {
        "ego_velocity_x_mps": ego_velocity_mps[0],
        "ego_velocity_y_mps": ego_velocity_mps[1],
        "other_velocity_x_mps": other_velocity_mps[0],
        "other_velocity_y_mps": other_velocity_mps[1],
        "ego_heading_rad": ego_heading_rad,
        "other_heading_rad": other_heading_rad,
        "ego_assumed_mass_ratio": 1.0,
        "other_assumed_mass_ratio": 1.0,
        "assumed_restitution": 0.0,
        "ego_delta_v_kph": hypot(*ego_delta_velocity) * MPS_TO_KPH,
        "other_delta_v_kph": hypot(*other_delta_velocity) * MPS_TO_KPH,
        "ego_pdof_rad": pdof_from_delta_velocity_rad(
            ego_delta_velocity, ego_heading_rad
        ),
        "other_pdof_rad": pdof_from_delta_velocity_rad(
            other_delta_velocity, other_heading_rad
        ),
    }
