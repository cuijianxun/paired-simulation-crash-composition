"""Core safety estimands defined over randomized scenario exposures.

The module deliberately keeps collision incidence, severity conditional on a
collision, and exposure-level expected harm separate. Simulator adapters should
validate their raw logs before constructing :class:`ExposureOutcome` objects.
"""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Iterable


@dataclass(frozen=True, slots=True)
class ExposureOutcome:
    """Outcome for one scenario exposure under one intervention arm."""

    exposure_id: str
    collided: bool
    severity: float | None


@dataclass(frozen=True, slots=True)
class ArmSummary:
    """Point estimates for one intervention arm.

    ``conditional_severity`` is ``None`` when the arm has no collisions. It is
    not set to zero because zero would incorrectly imply observed harmless
    collisions rather than an undefined conditional estimand.
    """

    n_exposures: int
    n_collisions: int
    collision_incidence: float
    conditional_severity: float | None
    expected_harm: float


def summarize_arm(outcomes: Iterable[ExposureOutcome]) -> ArmSummary:
    """Calculate the three estimands after validating exposure-level outcomes."""

    rows = tuple(outcomes)
    if not rows:
        raise ValueError("at least one exposure is required")

    seen_ids: set[str] = set()
    collision_severities: list[float] = []

    for row in rows:
        if not row.exposure_id:
            raise ValueError("exposure_id must be non-empty")
        if row.exposure_id in seen_ids:
            raise ValueError(f"duplicate exposure_id: {row.exposure_id}")
        seen_ids.add(row.exposure_id)

        if not isinstance(row.collided, bool):
            raise ValueError("collided must be a boolean")
        if not row.collided:
            if row.severity is not None:
                raise ValueError("non-collision exposure must not have severity")
            continue

        if row.severity is None:
            raise ValueError("collision exposure requires severity")
        severity = float(row.severity)
        if not isfinite(severity) or severity < 0:
            raise ValueError("severity must be finite and non-negative")
        collision_severities.append(severity)

    n_exposures = len(rows)
    n_collisions = len(collision_severities)
    total_harm = fsum(collision_severities)

    return ArmSummary(
        n_exposures=n_exposures,
        n_collisions=n_collisions,
        collision_incidence=n_collisions / n_exposures,
        conditional_severity=(total_harm / n_collisions if n_collisions else None),
        expected_harm=total_harm / n_exposures,
    )
