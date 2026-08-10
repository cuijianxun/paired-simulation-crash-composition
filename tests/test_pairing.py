import pytest

from aap_safety_sim.pairing import ScenarioArmOutcome, validate_paired_design


def _row(pair_id: str, arm: str, *, seed: int = 7) -> ScenarioArmOutcome:
    return ScenarioArmOutcome(
        pair_id=pair_id,
        arm=arm,
        controller_id="controller-a",
        mechanism="lead-braking",
        exogenous_seed=seed,
        collided=False,
        severity=None,
    )


def test_accepts_complete_paired_design() -> None:
    rows = [
        _row("p1", "none"),
        _row("p1", "threshold-brake"),
        _row("p2", "none", seed=8),
        _row("p2", "threshold-brake", seed=8),
    ]

    report = validate_paired_design(rows, expected_arms={"none", "threshold-brake"})

    assert report.n_pairs == 2
    assert report.n_rows == 4


def test_rejects_missing_intervention_arm() -> None:
    with pytest.raises(ValueError, match="missing arms"):
        validate_paired_design(
            [_row("p1", "none")], expected_arms={"none", "threshold-brake"}
        )


def test_rejects_duplicate_pair_arm() -> None:
    rows = [_row("p1", "none"), _row("p1", "none")]

    with pytest.raises(ValueError, match="duplicate pair-arm"):
        validate_paired_design(rows, expected_arms={"none"})


def test_rejects_exogenous_drift_between_arms() -> None:
    rows = [_row("p1", "none", seed=7), _row("p1", "threshold-brake", seed=8)]

    with pytest.raises(ValueError, match="exogenous parameters differ"):
        validate_paired_design(rows, expected_arms={"none", "threshold-brake"})
