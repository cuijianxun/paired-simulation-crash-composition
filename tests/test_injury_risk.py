import math

import pytest

from aap_safety_sim.injury_risk import (
    equal_mass_inelastic_collision_kinematics,
    equal_mass_inelastic_delta_v_kph,
    frontal_pdof_grid_rad,
    mcmurry_mais3_plus_probability,
    nhtsa_mais3_plus_probability,
)


def test_nhtsa_mais3_curve_matches_published_coefficients() -> None:
    expected_at_zero = 1.0 / (1.0 + math.exp(6.9540))
    expected_at_sixty_mph = 1.0 / (1.0 + math.exp(-(-6.9540 + 0.1637 * 60.0)))

    assert nhtsa_mais3_plus_probability(0.0) == pytest.approx(expected_at_zero)
    assert nhtsa_mais3_plus_probability(60.0 / 0.621371192237334) == pytest.approx(
        expected_at_sixty_mph
    )


def test_nhtsa_curve_refuses_extrapolation_beyond_fit_boundary() -> None:
    with pytest.raises(ValueError, match="60 mph"):
        nhtsa_mais3_plus_probability(100.0)


def test_mcmurry_defaults_reproduce_published_frontal_target() -> None:
    # Campolettano et al. report a 99 km/h equal-mass closing-speed threshold
    # for 10% population-average MAIS3+ risk. That implies 49.5 km/h delta-v.
    probabilities = [
        mcmurry_mais3_plus_probability(49.5, pdof) for pdof in frontal_pdof_grid_rad()
    ]

    assert sum(probabilities) / len(probabilities) == pytest.approx(0.10, abs=0.002)


def test_equal_mass_inelastic_proxy_is_half_closing_speed() -> None:
    assert equal_mass_inelastic_delta_v_kph(10.0) == pytest.approx(18.0)


def test_equal_mass_reconstruction_retains_raw_state_and_pdof() -> None:
    state = equal_mass_inelastic_collision_kinematics(
        ego_velocity_mps=(10.0, 0.0),
        other_velocity_mps=(0.0, 0.0),
        ego_heading_rad=0.0,
        other_heading_rad=0.0,
    )

    assert state["ego_delta_v_kph"] == pytest.approx(18.0)
    assert state["other_delta_v_kph"] == pytest.approx(18.0)
    assert state["ego_pdof_rad"] == pytest.approx(0.0)
    assert abs(state["other_pdof_rad"]) == pytest.approx(math.pi)


@pytest.mark.parametrize("value", [-1.0, math.inf, math.nan])
def test_mappings_reject_invalid_delta_v(value: float) -> None:
    with pytest.raises(ValueError):
        nhtsa_mais3_plus_probability(value)
    with pytest.raises(ValueError):
        mcmurry_mais3_plus_probability(value, 0.0)
