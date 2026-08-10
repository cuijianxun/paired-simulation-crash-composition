import pytest

from aap_safety_sim.decomposition import (
    PairedPotentialOutcome,
    decompose_principal_strata,
    decompose_selection_mitigation,
)


def test_decomposition_separates_selection_and_mitigation() -> None:
    rows = [
        PairedPotentialOutcome("a", True, 2.0, False, None),
        PairedPotentialOutcome("b", True, 4.0, False, None),
        PairedPotentialOutcome("c", True, 10.0, True, 8.0),
    ]

    result = decompose_selection_mitigation(rows)

    assert result.baseline_conditional_severity == pytest.approx(16 / 3)
    assert result.residual_baseline_severity == pytest.approx(10.0)
    assert result.residual_intervention_severity == pytest.approx(8.0)
    assert result.selection_shift == pytest.approx(14 / 3)
    assert result.mitigation_shift == pytest.approx(-2.0)
    assert result.net_conditional_shift == pytest.approx(8 - 16 / 3)
    assert result.conditional_reversal is True
    assert result.expected_harm_improved is True


def test_rejects_intervention_created_collision_under_monotonicity() -> None:
    rows = [PairedPotentialOutcome("a", False, None, True, 3.0)]

    with pytest.raises(ValueError, match="created collision"):
        decompose_selection_mitigation(rows)


def test_requires_residual_collision_support() -> None:
    rows = [PairedPotentialOutcome("a", True, 2.0, False, None)]

    with pytest.raises(ValueError, match="residual collision"):
        decompose_selection_mitigation(rows)


def test_general_decomposition_accounts_for_created_collisions() -> None:
    rows = [
        PairedPotentialOutcome("always-1", True, 10.0, True, 8.0),
        PairedPotentialOutcome("always-2", True, 20.0, True, 12.0),
        PairedPotentialOutcome("prevented", True, 5.0, False, None),
        PairedPotentialOutcome("created", False, None, True, 6.0),
        PairedPotentialOutcome("never", False, None, False, None),
    ]
    result = decompose_principal_strata(rows)
    assert result.n_always_collision == 2
    assert result.n_prevented_collision == 1
    assert result.n_created_collision == 1
    assert result.n_never_collision == 1
    assert result.net_conditional_shift == pytest.approx(
        result.selection_shift + result.mitigation_shift + result.created_mixture_shift
    )
    assert result.expected_harm_change == pytest.approx((8 + 12 + 6) / 5 - 35 / 5)
