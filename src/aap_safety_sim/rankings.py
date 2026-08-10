"""Intervention-ranking comparisons for lower-is-better safety metrics."""

from dataclasses import dataclass
from math import isfinite

from .estimands import ArmSummary


@dataclass(frozen=True, slots=True)
class RankingComparison:
    """Comparison of two arms under conditional severity and expected harm."""

    conditional_severity_preferred: str | None
    expected_harm_preferred: str | None
    is_reversal: bool


def _preferred_lower(
    name_a: str,
    value_a: float | None,
    name_b: str,
    value_b: float | None,
    margin: float,
) -> str | None:
    if value_a is None or value_b is None:
        return None
    difference = value_a - value_b
    if abs(difference) <= margin:
        return None
    return name_a if difference < 0 else name_b


def compare_rankings(
    name_a: str,
    arm_a: ArmSummary,
    name_b: str,
    arm_b: ArmSummary,
    *,
    margin: float,
) -> RankingComparison:
    """Detect whether two safety estimands prefer opposite intervention arms.

    ``margin`` is an absolute practical-equivalence threshold applied to each
    normalized metric. Confirmatory studies must freeze its value before
    inspecting results.
    """

    if not name_a or not name_b or name_a == name_b:
        raise ValueError("arm names must be non-empty and distinct")
    if not isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and non-negative")

    conditional = _preferred_lower(
        name_a,
        arm_a.conditional_severity,
        name_b,
        arm_b.conditional_severity,
        margin,
    )
    expected = _preferred_lower(
        name_a,
        arm_a.expected_harm,
        name_b,
        arm_b.expected_harm,
        margin,
    )
    return RankingComparison(
        conditional_severity_preferred=conditional,
        expected_harm_preferred=expected,
        is_reversal=(
            conditional is not None and expected is not None and conditional != expected
        ),
    )
