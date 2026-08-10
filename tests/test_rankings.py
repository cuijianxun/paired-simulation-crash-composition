from aap_safety_sim.estimands import ArmSummary
from aap_safety_sim.rankings import compare_rankings


def test_detects_opposite_conditional_and_expected_harm_rankings() -> None:
    # Explicit unit-test fixture, not an empirical result: arm B has fewer but
    # more severe residual collisions, while its exposure-level harm is lower.
    arm_a = ArmSummary(100, 40, 0.40, 0.20, 0.08)
    arm_b = ArmSummary(100, 10, 0.10, 0.50, 0.05)

    comparison = compare_rankings("A", arm_a, "B", arm_b, margin=0.0)

    assert comparison.conditional_severity_preferred == "A"
    assert comparison.expected_harm_preferred == "B"
    assert comparison.is_reversal is True


def test_treats_differences_within_margin_as_equivalent() -> None:
    arm_a = ArmSummary(100, 20, 0.20, 0.40, 0.080)
    arm_b = ArmSummary(100, 20, 0.20, 0.41, 0.082)

    comparison = compare_rankings("A", arm_a, "B", arm_b, margin=0.01)

    assert comparison.conditional_severity_preferred is None
    assert comparison.expected_harm_preferred is None
    assert comparison.is_reversal is False


def test_no_conditional_ranking_when_an_arm_has_no_collisions() -> None:
    arm_a = ArmSummary(100, 0, 0.0, None, 0.0)
    arm_b = ArmSummary(100, 10, 0.10, 0.50, 0.05)

    comparison = compare_rankings("A", arm_a, "B", arm_b, margin=0.0)

    assert comparison.conditional_severity_preferred is None
    assert comparison.expected_harm_preferred == "A"
    assert comparison.is_reversal is False
