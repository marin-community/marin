# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only gate assertions over the scratch authority, persisted as typed facts."""

from enum import StrEnum

from finestore.atlas.types import Record
from sqlalchemy import Engine, text

from experiments.post_training.task_curation.atlas_recovery.manifest import Case, GateManifest, intent_id
from experiments.post_training.task_curation.atlas_recovery.subjects import identity


class CheckOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    UNPASSED = "unpassed"


class GateCheck(Record):
    key: str
    outcome: CheckOutcome
    reason_code: str
    observed_count: int | None
    expected_count: int | None
    intent_id: str | None


def count_check(key: str, observed: int, expected: int, case: Case | None = None) -> GateCheck:
    return GateCheck(
        key=key,
        outcome=CheckOutcome.PASSED if observed == expected else CheckOutcome.FAILED,
        reason_code="exact_count" if observed == expected else "count_mismatch",
        observed_count=observed,
        expected_count=expected,
        intent_id=str(intent_id(case)) if case is not None else None,
    )


def verify_case(reader: Engine, manifest: GateManifest, case: Case) -> tuple[GateCheck, ...]:
    values = {"intent": str(intent_id(case)), "run": str(identity(manifest, f"run/{case.value}"))}
    checks = []
    with reader.connect() as connection:
        for key, sql, expected in (
            ("intents", "SELECT count(*) FROM atlas_ledger.dispatch_intent WHERE id=:intent", 1),
            (
                "markers",
                "SELECT count(*) FROM atlas_ledger.dispatch_attempt WHERE intent_id=:intent",
                0 if case == Case.BUDGET_REFUSAL else 1,
            ),
            (
                "completions",
                "SELECT count(*) FROM atlas_ledger.stage_completion WHERE run_id=:run",
                0 if case in (Case.APPLICATION_FAILURE, Case.BUDGET_REFUSAL) else 1,
            ),
            (
                "registrations",
                "SELECT count(*) FROM atlas_ledger.output_registration WHERE run_id=:run",
                0 if case in (Case.APPLICATION_FAILURE, Case.BUDGET_REFUSAL) else 1,
            ),
        ):
            observed = connection.execute(text(sql), values).scalar_one()
            checks.append(count_check(f"{case.value}/{key}", observed, expected, case))
        if case == Case.APPLICATION_FAILURE:
            observed = connection.execute(
                text(
                    "SELECT count(*) FROM atlas_ledger.dispatch_observation o "
                    "JOIN atlas_ledger.dispatch_terminal_result t ON t.observation_id=o.id "
                    "JOIN atlas_ledger.dispatch_intent i ON i.id=o.intent_id "
                    "JOIN atlas_ledger.aggregate_head h ON h.aggregate_type='work_item' "
                    "AND h.aggregate_id=i.work_item_id "
                    "WHERE o.intent_id=:intent AND t.outcome='failed' AND t.error_class='integration' "
                    "AND t.cost_microunits IS NULL AND h.state='failed' AND h.owner IS NULL "
                    "AND h.lease_expires_at IS NULL AND NOT EXISTS "
                    "(SELECT 1 FROM atlas_ledger.budget_settlement s WHERE s.intent_id=i.id)"
                ),
                values,
            ).scalar_one()
            checks.append(count_check("application-failure/failed_unknown_cost_released", observed, 1, case))
        if case == Case.BUDGET_REFUSAL:
            observed = connection.execute(
                text(
                    "SELECT count(*) FROM atlas_ledger.budget_reservation b WHERE intent_id=:intent "
                    "AND NOT EXISTS (SELECT 1 FROM atlas_ledger.budget_settlement s WHERE s.intent_id=b.intent_id)"
                ),
                values,
            ).scalar_one()
            checks.append(count_check("budget-refusal/reservation_retained", observed, 1, case))
    return tuple(checks)


def record_checks(writer: Engine, manifest: GateManifest, checks: tuple[GateCheck, ...]) -> None:
    """Never overwrite a failed assertion or turn an unpassed gate into a success."""
    with writer.begin() as connection:
        for check in checks:
            values = {
                "run": str(manifest.id),
                "key": check.key,
                "outcome": check.outcome.value,
                "reason": check.reason_code,
                "observed": check.observed_count,
                "expected": check.expected_count,
                "intent": check.intent_id,
            }
            connection.execute(
                text(
                    "INSERT INTO atlas_recovery.assertion "
                    "(run_id,assertion_key,outcome,reason_code,observed_count,expected_count,intent_id) "
                    "VALUES (:run,:key,:outcome,:reason,:observed,:expected,:intent) ON CONFLICT DO NOTHING"
                ),
                values,
            )
            prior = connection.execute(
                text(
                    "SELECT outcome,reason_code,observed_count,expected_count,intent_id::text "
                    "FROM atlas_recovery.assertion WHERE run_id=:run AND assertion_key=:key"
                ),
                values,
            ).one()
            if tuple(prior) != (
                check.outcome.value,
                check.reason_code,
                check.observed_count,
                check.expected_count,
                check.intent_id,
            ):
                raise ValueError("a prior immutable gate assertion differs from this replay")
    if any(check.outcome == CheckOutcome.FAILED for check in checks):
        raise RuntimeError("scratch authority failed a recorded recovery assertion")


def required_check_keys() -> frozenset[str]:
    return frozenset(
        (
            *(f"{case.value}/{key}" for case in Case for key in ("intents", "markers", "completions", "registrations")),
            "intent-committed/before_marker",
            "accepted-unrecorded/before_reconciliation",
            "application-failure/failed_unknown_cost_released",
            "budget-refusal/reservation_retained",
            *(f"no-production-facts/{table}" for table in ("source_version", "source_selection", "release_publication")),
        )
    )
