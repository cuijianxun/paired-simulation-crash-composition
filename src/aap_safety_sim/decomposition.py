"""Paired selection–mitigation decomposition for collision interventions."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Iterable


@dataclass(frozen=True, slots=True)
class PairedPotentialOutcome:
    """Baseline and intervention outcomes for one exogenous exposure."""

    exposure_id: str
    baseline_collided: bool
    baseline_severity: float | None
    intervention_collided: bool
    intervention_severity: float | None


@dataclass(frozen=True, slots=True)
class SelectionMitigationDecomposition:
    """Point-estimate decomposition under monotone collision prevention."""

    n_exposures: int
    n_baseline_collisions: int
    n_residual_collisions: int
    baseline_collision_incidence: float
    intervention_collision_incidence: float
    baseline_conditional_severity: float
    residual_baseline_severity: float
    residual_intervention_severity: float
    selection_shift: float
    mitigation_shift: float
    net_conditional_shift: float
    baseline_expected_harm: float
    intervention_expected_harm: float
    conditional_reversal: bool
    expected_harm_improved: bool


@dataclass(frozen=True, slots=True)
class PrincipalStrataDecomposition:
    """Exact conditional-risk decomposition allowing intervention-created crashes."""

    n_exposures: int
    n_always_collision: int
    n_prevented_collision: int
    n_created_collision: int
    n_never_collision: int
    baseline_collision_incidence: float
    intervention_collision_incidence: float
    baseline_conditional_severity: float
    always_baseline_severity: float
    always_intervention_severity: float
    created_intervention_severity: float | None
    intervention_conditional_severity: float
    selection_shift: float
    mitigation_shift: float
    created_mixture_shift: float
    net_conditional_shift: float
    baseline_expected_harm: float
    intervention_expected_harm: float
    expected_harm_change: float


def _validated_severity(
    *, collided: bool, severity: float | None, label: str
) -> float | None:
    if not collided:
        if severity is not None:
            raise ValueError(f"{label} non-collision must not have severity")
        return None
    if severity is None or not isfinite(severity) or severity < 0:
        raise ValueError(f"{label} collision requires finite non-negative severity")
    return float(severity)


def decompose_selection_mitigation(
    rows: Iterable[PairedPotentialOutcome],
) -> SelectionMitigationDecomposition:
    """Decompose a conditional-severity contrast into selection and mitigation."""

    materialized = tuple(rows)
    if not materialized:
        raise ValueError("at least one paired exposure is required")

    seen: set[str] = set()
    baseline_severities: list[float] = []
    residual_baseline: list[float] = []
    residual_intervention: list[float] = []
    for row in materialized:
        if not row.exposure_id or row.exposure_id in seen:
            raise ValueError(f"invalid or duplicate exposure_id: {row.exposure_id}")
        seen.add(row.exposure_id)
        baseline = _validated_severity(
            collided=row.baseline_collided,
            severity=row.baseline_severity,
            label="baseline",
        )
        intervention = _validated_severity(
            collided=row.intervention_collided,
            severity=row.intervention_severity,
            label="intervention",
        )
        if row.intervention_collided and not row.baseline_collided:
            raise ValueError(
                f"intervention-created collision violates monotonicity: {row.exposure_id}"
            )
        if baseline is not None:
            baseline_severities.append(baseline)
        if intervention is not None:
            assert baseline is not None
            residual_baseline.append(baseline)
            residual_intervention.append(intervention)

    if not baseline_severities:
        raise ValueError("baseline collision support is required")
    if not residual_intervention:
        raise ValueError("residual collision support is required")

    n_exposures = len(materialized)
    baseline_mean = fsum(baseline_severities) / len(baseline_severities)
    residual_baseline_mean = fsum(residual_baseline) / len(residual_baseline)
    residual_intervention_mean = fsum(residual_intervention) / len(
        residual_intervention
    )
    selection_shift = residual_baseline_mean - baseline_mean
    mitigation_shift = residual_intervention_mean - residual_baseline_mean
    baseline_expected_harm = fsum(baseline_severities) / n_exposures
    intervention_expected_harm = fsum(residual_intervention) / n_exposures

    return SelectionMitigationDecomposition(
        n_exposures=n_exposures,
        n_baseline_collisions=len(baseline_severities),
        n_residual_collisions=len(residual_intervention),
        baseline_collision_incidence=len(baseline_severities) / n_exposures,
        intervention_collision_incidence=len(residual_intervention) / n_exposures,
        baseline_conditional_severity=baseline_mean,
        residual_baseline_severity=residual_baseline_mean,
        residual_intervention_severity=residual_intervention_mean,
        selection_shift=selection_shift,
        mitigation_shift=mitigation_shift,
        net_conditional_shift=selection_shift + mitigation_shift,
        baseline_expected_harm=baseline_expected_harm,
        intervention_expected_harm=intervention_expected_harm,
        conditional_reversal=residual_intervention_mean > baseline_mean,
        expected_harm_improved=intervention_expected_harm < baseline_expected_harm,
    )


def decompose_principal_strata(
    rows: Iterable[PairedPotentialOutcome],
) -> PrincipalStrataDecomposition:
    """Decompose conditional severity over all four collision principal strata."""

    materialized = tuple(rows)
    if not materialized:
        raise ValueError("at least one paired exposure is required")
    seen: set[str] = set()
    always_baseline: list[float] = []
    always_intervention: list[float] = []
    prevented_baseline: list[float] = []
    created_intervention: list[float] = []
    never_count = 0
    for row in materialized:
        if not row.exposure_id or row.exposure_id in seen:
            raise ValueError(f"invalid or duplicate exposure_id: {row.exposure_id}")
        seen.add(row.exposure_id)
        baseline = _validated_severity(
            collided=row.baseline_collided,
            severity=row.baseline_severity,
            label="baseline",
        )
        intervention = _validated_severity(
            collided=row.intervention_collided,
            severity=row.intervention_severity,
            label="intervention",
        )
        if baseline is not None and intervention is not None:
            always_baseline.append(baseline)
            always_intervention.append(intervention)
        elif baseline is not None:
            prevented_baseline.append(baseline)
        elif intervention is not None:
            created_intervention.append(intervention)
        else:
            never_count += 1

    if not always_baseline:
        raise ValueError("always-collision support is required")
    baseline_all = always_baseline + prevented_baseline
    intervention_all = always_intervention + created_intervention
    n_exposures = len(materialized)
    baseline_mean = fsum(baseline_all) / len(baseline_all)
    always_baseline_mean = fsum(always_baseline) / len(always_baseline)
    always_intervention_mean = fsum(always_intervention) / len(always_intervention)
    created_mean = (
        fsum(created_intervention) / len(created_intervention)
        if created_intervention
        else None
    )
    intervention_mean = fsum(intervention_all) / len(intervention_all)
    created_weight = len(created_intervention) / len(intervention_all)
    selection_shift = always_baseline_mean - baseline_mean
    mitigation_shift = always_intervention_mean - always_baseline_mean
    created_mixture_shift = (
        created_weight * (created_mean - always_intervention_mean)
        if created_mean is not None
        else 0.0
    )
    net_conditional_shift = intervention_mean - baseline_mean
    baseline_expected_harm = fsum(baseline_all) / n_exposures
    intervention_expected_harm = fsum(intervention_all) / n_exposures
    if (
        abs(
            net_conditional_shift
            - (selection_shift + mitigation_shift + created_mixture_shift)
        )
        > 1e-12
    ):
        raise AssertionError("principal-strata conditional-risk identity failed")

    return PrincipalStrataDecomposition(
        n_exposures=n_exposures,
        n_always_collision=len(always_baseline),
        n_prevented_collision=len(prevented_baseline),
        n_created_collision=len(created_intervention),
        n_never_collision=never_count,
        baseline_collision_incidence=len(baseline_all) / n_exposures,
        intervention_collision_incidence=len(intervention_all) / n_exposures,
        baseline_conditional_severity=baseline_mean,
        always_baseline_severity=always_baseline_mean,
        always_intervention_severity=always_intervention_mean,
        created_intervention_severity=created_mean,
        intervention_conditional_severity=intervention_mean,
        selection_shift=selection_shift,
        mitigation_shift=mitigation_shift,
        created_mixture_shift=created_mixture_shift,
        net_conditional_shift=net_conditional_shift,
        baseline_expected_harm=baseline_expected_harm,
        intervention_expected_harm=intervention_expected_harm,
        expected_harm_change=intervention_expected_harm - baseline_expected_harm,
    )
