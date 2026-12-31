# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve the Datakit SFT decisions one frozen Atlas load carries.

A Datakit SFT source has no TaskSpec catalog row: its declaration is the
registration receipt projection the release published. The load row therefore
carries that declaration beside the status the load froze, and this module
projects it into the same shapes the catalog rows use, so one payload serves
both kinds of source.
"""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, text

from .contamination import Contamination
from .content_access import content_is_withheld
from .daytona import daytona
from .difficulty import difficulty_summary, table_difficulty
from .lifecycle import lifecycle_projection, served_lifecycle_row
from .quality import Quality, QualityDisplay, quality_display, review_coverage, served_use
from .quality_evidence import quality_explanation
from .source_identity import canonical_source_id
from .typed_status import require_typed_served_declaration

SFT_TYPE = "SFT"
SFT_METHOD_TAG = "SFT-viable"
"""The method tag a Datakit preparation receipt establishes for its variant."""

ADMITTED_REASON = "Admission rests on the Datakit SFT registration receipt; no TaskSpec curation applies"
EXCLUDED_REASON = "Excluded by the Datakit SFT source review; each exclusion claim records its evidence"
PENDING_REASON = "The Datakit SFT source awaits its registration receipt; no curation or grade applies yet"
SFT_FILTRATION_STATE = "sft-registration"
"""Retained conversations are the receipt's training population, not a filtered task count."""

SFT_ROWS_SQL = """
SELECT source_id, status, declaration
FROM atlas_v2_load_sources
WHERE load_id = :load_id AND declaration IS NOT NULL
ORDER BY source_id
"""


def sft_declarations(connection: Connection, load_id: str) -> dict[str, dict[str, Any]]:
    """The frozen Datakit SFT declarations of one load, keyed by canonical source id."""
    rows = connection.execute(text(SFT_ROWS_SQL), {"load_id": load_id}).mappings()
    declarations: dict[str, dict[str, Any]] = {}
    for row in rows:
        declaration = row["declaration"]
        if isinstance(declaration, str):
            declaration = json.loads(declaration)
        declaration = {**declaration, "status": str(row["status"])}
        declarations[canonical_source_id(str(row["source_id"]))] = declaration
    return declarations


def sft_status_counts(declarations: dict[str, dict[str, Any]]) -> dict[str, int]:
    """The status counts the SFT decisions add to a load's own counters."""
    return dict(Counter(declaration["status"] for declaration in declarations.values()))


def _timestamp(value: Any) -> str:
    if isinstance(value, datetime):
        return value.astimezone(UTC).isoformat()
    return str(value or "")


def _filtration(declaration: dict[str, Any]) -> dict[str, Any]:
    """The retained-conversation count a Datakit registration measured, or its pending or exclusion state."""
    receipt = declaration.get("sft_registration")
    if receipt is not None:
        return {
            "state": SFT_FILTRATION_STATE,
            "example_count": int(receipt["training_rows"]),
            "reason": "Conversations retained by the Datakit SFT registration receipt.",
        }
    if declaration.get("status") == "Pending":
        return {
            "state": "pending",
            "example_count": None,
            "reason": "No Datakit SFT registration receipt covers this source yet.",
        }
    return {
        "state": "excluded",
        "example_count": None,
        "reason": "The Datakit SFT source review excluded this candidate before registration.",
    }


def _assessment_reason(status: str) -> str:
    """Why no assessment applies to a served Datakit SFT row."""
    if status == "Available":
        return ADMITTED_REASON
    if status == "Pending":
        return PENDING_REASON
    return EXCLUDED_REASON


def _assessment(declaration: dict[str, Any], reason: str) -> dict[str, Any]:
    return {
        "status": "skipped",
        "pipeline_key": None,
        "latest_attempt_key": None,
        "latest_attempt_status": "skipped",
        "reason": reason,
        "scope": None,
        "model": None,
    }


def _declared_tags(declaration: dict[str, Any]) -> list[str]:
    tags = declaration.get("tags")
    return [str(tag) for tag in tags] if isinstance(tags, list) else []


@dataclass(frozen=True)
class _SftQcProjection:
    display: QualityDisplay
    result: str | None
    issue_rate: float | None
    result_provisional: bool | None


@dataclass(frozen=True)
class _SftContaminationProjection:
    status: str
    lexical: dict[str, Any] | None


def _sft_qc_projection(declaration: dict[str, Any]) -> _SftQcProjection:
    """Derive served QC quality, result, issue rate, and provisional flag for one SFT declaration."""
    receipt = declaration.get("sft_registration")
    qc = receipt.get("qc") if isinstance(receipt, dict) else None
    if isinstance(qc, dict) and qc.get("verdict"):
        verdict = str(qc["verdict"]).upper()
        reviewed = int(qc.get("reviewed") or 0)
        inconclusive = int(qc.get("inconclusive_count") or 0)
        issue_count = int(qc["issue_count"] if qc.get("issue_count") is not None else len(qc.get("findings") or ()))
        # ``reviewed`` already counts conclusive verdicts, so ``reviewed + inconclusive_count`` is the
        # sample size: the rate divides by the conclusive count and the completeness check compares
        # inconclusives with the whole sample.
        sample_size = reviewed + inconclusive
        issue_rate = round(issue_count / reviewed, 4) if reviewed > 0 else None
        provisional = (inconclusive / sample_size > 0.05) if sample_size > 0 else False
        population = int(qc.get("population_size") or 0)
        level = Quality.FULL if population > 0 and reviewed >= population and inconclusive == 0 else Quality.SAMPLE
        reviewer = str(qc.get("judge_model") or "reviewer")
        review_status = f"{reviewed:,} reviewed · {issue_count:,} issues ({reviewer})"
        return _SftQcProjection(
            display=QualityDisplay(quality=level, review_status=review_status),
            result=verdict,
            issue_rate=issue_rate,
            result_provisional=provisional,
        )

    independent = declaration.get("independent_qc")
    if isinstance(independent, dict) and independent.get("verdict"):
        verdict = str(independent["verdict"]).upper()
        method = str(independent.get("method") or "") or None
        return _SftQcProjection(
            display=QualityDisplay(quality=Quality.SAMPLE, review_status=method),
            result=verdict,
            issue_rate=None,
            result_provisional=False,
        )

    if declaration.get("status") == "Available":
        raise ValueError(f"Available SFT source {declaration.get('id')} has no QC verdict; 'Not assessed' is invalid")
    return _SftQcProjection(
        display=quality_display(declaration, None, None),
        result=None,
        issue_rate=None,
        result_provisional=None,
    )


def _sft_contamination(declaration: dict[str, Any]) -> _SftContaminationProjection:
    """Derive served decontamination status and lexical summary for one SFT declaration."""
    receipt = declaration.get("sft_registration")
    if isinstance(receipt, dict):
        decon = receipt.get("decontaminated_against")
        if not isinstance(decon, dict):
            if declaration.get("status") == "Available":
                raise ValueError(
                    f"Available SFT source {declaration.get('id')} has no decontamination evidence; "
                    "'NOT MEASURED' is invalid"
                )
            return _SftContaminationProjection(status=Contamination.NOT_MEASURED.value, lexical=None)
        reg_status = str(receipt.get("status") or "").lower()
        dropped = int(receipt.get("dropped_rows") or 0)
        measured = int(receipt.get("chat_rows") or 0)
        status = (
            Contamination.REMEDIATED.value
            if reg_status == "remediated" or dropped > 0
            else Contamination.NO_ISSUES.value
        )
        lexical: dict[str, Any] = {
            "measured_tasks": measured,
            "contaminated_tasks": dropped,
            "ngram_length": int(decon.get("key_width") or 20),
            "matched_evals": decon.get("matched_evals") or {},
        }
        stages = receipt.get("stages")
        if isinstance(stages, dict):
            decon_stage = stages.get("decon_scan") or stages.get("decon_mark")
            if isinstance(decon_stage, dict) and decon_stage.get("uri"):
                lexical["evidence_url"] = str(decon_stage["uri"])
        return _SftContaminationProjection(status=status, lexical=lexical)

    if declaration.get("status") == "Available":
        raise ValueError(
            f"Available SFT source {declaration.get('id')} has no registration receipt; 'NOT MEASURED' is invalid"
        )
    return _SftContaminationProjection(status=Contamination.NOT_MEASURED.value, lexical=None)


def sft_source_row(declaration: dict[str, Any], load: dict[str, Any]) -> dict[str, Any]:
    """Project one frozen SFT decision into the served ``/sources`` row shape."""
    status = str(declaration["status"])
    qc = _sft_qc_projection(declaration)
    contam = _sft_contamination(declaration)
    summary = difficulty_summary(declaration, ())
    row = {
        **declaration,
        "status": status,
        "method_tags": [SFT_METHOD_TAG],
        "method_variants": [],
        "data_restriction": "open",
        "task_count": None,
        "curation": None,
        "quality": qc.display.quality,
        "quality_review_status": qc.display.review_status,
        "quality_explanation": quality_explanation(declaration, qc.display.quality, []),
        "review_scope": qc.display.quality.value,
        "review_coverage": review_coverage(declaration, None),
        "filtration": _filtration(declaration),
        "review_completeness": None,
        "result_provisional": qc.result_provisional,
        "contamination_status": contam.status,
        "lexical_contamination": contam.lexical,
        "result": qc.result,
        "issue_rate": qc.issue_rate,
        "updated_at": _timestamp(load.get("created_at")),
        "daytona": daytona(declaration, 10),
        "coverage": None,
        "difficulty": table_difficulty(summary),
        "intended_use": served_use(declaration.get("intended_use")),
        "backend_capabilities": None,
        "partial_overlaps": [],
        "source_fingerprint": None,
        "duplicate_group": None,
        "pending_claims": [],
        "assessment": _assessment(declaration, _assessment_reason(status)),
        "tags": _declared_tags(declaration),
    }
    row["display_name"] = str(declaration.get("display_name") or declaration.get("name") or declaration["id"])
    return require_typed_served_declaration(row)


def sft_status_rows(connection: Connection, v2_load: dict[str, Any]) -> list[dict[str, Any]]:
    """The Status page rows for the load's frozen Datakit SFT decisions."""
    rows = [served_lifecycle_row(row) for row in _status_records(sft_declarations(connection, str(v2_load["load_id"])))]
    for row in rows:
        row["intended_use"] = served_use(row.get("intended_use"))
    return rows


def _status_records(declarations: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": declaration["id"],
            "display_name": declaration.get("display_name") or declaration["id"],
            "status": declaration["status"],
            "stage": declaration.get("stage"),
            "owner": "datakit-sft",
            "exclusion_claims": declaration.get("exclusion_claims") or [],
            "pending_claims": [],
            "consumer_findings": [],
            "intended_use": declaration.get("intended_use"),
            "data_restriction": "open",
            "content_withheld": False,
            "method_tags": [SFT_METHOD_TAG],
            "replacement_source_id": None,
            "notes": declaration.get("notes") or "",
        }
        for declaration in declarations.values()
    ]


def sft_source_response(declaration: dict[str, Any], load: dict[str, Any], *, reason: str) -> dict[str, Any]:
    """Project one frozen SFT decision into the ``/api/source`` detail shape."""
    status = str(declaration["status"])
    qc = _sft_qc_projection(declaration)
    contam = _sft_contamination(declaration)
    decision = served_lifecycle_row(
        {
            "id": declaration["id"],
            "display_name": declaration.get("display_name") or declaration["id"],
            "status": status,
            "stage": declaration.get("stage"),
            "owner": "datakit-sft",
            "exclusion_claims": declaration.get("exclusion_claims") or [],
            "pending_claims": [],
            "consumer_findings": [],
            "intended_use": declaration.get("intended_use"),
            "data_restriction": "open",
            "content_withheld": False,
            "method_tags": [SFT_METHOD_TAG],
            "replacement_source_id": None,
            "notes": declaration.get("notes") or "",
        }
    )
    projected = require_typed_served_declaration(lifecycle_projection(declaration, decision))
    if contam.lexical is not None:
        projected = {**projected, "lexical_contamination": contam.lexical}
    return {
        "declaration": projected,
        "coverage": None,
        "difficulty": difficulty_summary(declaration, ()),
        "intended_use": served_use(projected.get("intended_use")),
        "method_tags": [SFT_METHOD_TAG],
        "method_variants": [],
        "contamination_status": contam.status,
        "filtration": _filtration(declaration),
        "curation": None,
        "diagnostics": [],
        "backend_capabilities": None,
        "duplicate_group": None,
        "partial_overlaps": [],
        "latest_attempt": {"key": None, "status": "skipped", "reason": reason},
        "assessment": None,
        "cohorts": {},
        "archived_reviews": [],
        "quality": qc.display.quality,
        "quality_review_status": qc.display.review_status,
        "quality_explanation": quality_explanation(projected, qc.display.quality, []),
        "review_scope": qc.display.quality.value,
        "review_coverage": review_coverage(projected, None),
        "review_completeness": None,
        "result_provisional": qc.result_provisional,
        "result": qc.result,
        "issue_rate": qc.issue_rate,
        "daytona": daytona(projected, 10),
        "daytona_snapshot_limit": 10,
        "updated_at": _timestamp(load.get("created_at")),
        "content_withheld": content_is_withheld(projected),
    }
