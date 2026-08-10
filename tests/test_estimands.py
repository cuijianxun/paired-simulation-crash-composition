import math

import pytest

from aap_safety_sim.estimands import ExposureOutcome, summarize_arm


def test_summarize_arm_separates_incidence_conditional_severity_and_harm() -> None:
    outcomes = [
        ExposureOutcome("e1", collided=True, severity=0.8),
        ExposureOutcome("e2", collided=True, severity=0.2),
        ExposureOutcome("e3", collided=False, severity=None),
        ExposureOutcome("e4", collided=False, severity=None),
    ]

    summary = summarize_arm(outcomes)

    assert summary.n_exposures == 4
    assert summary.n_collisions == 2
    assert summary.collision_incidence == pytest.approx(0.5)
    assert summary.conditional_severity == pytest.approx(0.5)
    assert summary.expected_harm == pytest.approx(0.25)


def test_summarize_arm_rejects_severity_on_non_collision() -> None:
    outcomes = [ExposureOutcome("e1", collided=False, severity=0.1)]

    with pytest.raises(ValueError, match="non-collision"):
        summarize_arm(outcomes)


def test_summarize_arm_rejects_missing_or_invalid_collision_severity() -> None:
    with pytest.raises(ValueError, match="requires severity"):
        summarize_arm([ExposureOutcome("e1", collided=True, severity=None)])

    with pytest.raises(ValueError, match="finite and non-negative"):
        summarize_arm([ExposureOutcome("e1", collided=True, severity=math.nan)])


def test_summarize_arm_rejects_duplicate_exposure_ids() -> None:
    outcomes = [
        ExposureOutcome("e1", collided=False, severity=None),
        ExposureOutcome("e1", collided=True, severity=0.4),
    ]

    with pytest.raises(ValueError, match="duplicate exposure_id"):
        summarize_arm(outcomes)


def test_conditional_severity_is_undefined_without_collisions() -> None:
    summary = summarize_arm(
        [
            ExposureOutcome("e1", collided=False, severity=None),
            ExposureOutcome("e2", collided=False, severity=None),
        ]
    )

    assert summary.collision_incidence == 0.0
    assert summary.expected_harm == 0.0
    assert summary.conditional_severity is None
