import pytest

from aap_safety_sim.lead_braking import (
    LeadBrakingConfig,
    compute_ttc_s,
    intervention_threshold_s,
    should_trigger_brake,
)


@pytest.mark.parametrize(
    ("gap_m", "closing_speed_mps", "expected"),
    [
        (20.0, 10.0, 2.0),
        (0.0, 10.0, 0.0),
        (-1.0, 10.0, 0.0),
        (20.0, 0.0, None),
        (20.0, -1.0, None),
    ],
)
def test_compute_ttc_s(
    gap_m: float, closing_speed_mps: float, expected: float | None
) -> None:
    result = compute_ttc_s(gap_m, closing_speed_mps)

    if expected is None:
        assert result is None
    else:
        assert result == pytest.approx(expected)


def test_threshold_brake_requires_finite_imminent_ttc() -> None:
    assert should_trigger_brake(ttc_s=1.5, threshold_s=2.0) is True
    assert should_trigger_brake(ttc_s=2.1, threshold_s=2.0) is False
    assert should_trigger_brake(ttc_s=None, threshold_s=2.0) is False


def test_threshold_must_be_positive() -> None:
    with pytest.raises(ValueError, match="threshold_s"):
        should_trigger_brake(ttc_s=1.0, threshold_s=0.0)


def test_arm_label_resolves_frozen_threshold() -> None:
    assert intervention_threshold_s("none", fallback_s=1.5) is None
    assert intervention_threshold_s("threshold-brake", fallback_s=1.5) == 1.5
    assert intervention_threshold_s("ttc-1.0", fallback_s=9.0) == 1.0
    assert intervention_threshold_s("ttc-2.0", fallback_s=9.0) == 2.0


def test_invalid_arm_label_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported arm"):
        intervention_threshold_s("learned-magic", fallback_s=1.5)


def test_lead_config_rejects_unfrozen_decision_step() -> None:
    with pytest.raises(ValueError, match="decision_step_s"):
        LeadBrakingConfig(
            run_id="test",
            seed=1,
            arm="none",
            decision_step_s=0.08,
        )
