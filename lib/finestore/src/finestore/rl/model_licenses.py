# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned per-model license records and one-time human judgments about them.

A model license is many documents rather than one. Weights terms, output-use terms,
training-other-models and competing-model or distillation clauses, attribution, user or
revenue caps, acceptable-use policies and service or security-review clauses each bind a
different use. Every record pins one model at one revision, or one closed-API model at one
dated terms snapshot, and pins its weights license and its output terms separately with the
document URL, the SHA-256 of the fetched text and the exact lines that matter.

The records live in ``model_licenses.yaml`` beside this module. A license family holds the
upstream license once: its name and ids, the quoted lines that establish it, and its
output-terms summary and clauses. A model record names its family and keeps only what is
model-specific: its ids and aliases, its provider, its repository pin or terms snapshot, the
SHA-256 of each pinned document, and its notes. A card that only declares a license takes its
output terms from one of the canonical texts under ``texts``. Loading resolves a record from its
family and the record's pin.

Marin's policy: a weights license on the Blue Oak Council permissive list, or OpenMDW, passes
automatically. Every other model escalates until a person records one judgment for it, scoped
to the uses Marin makes of it (``ModelUse``). A custom license is a question, not a verdict:
there is no automatic FAIL, and no record here pre-fills a judgment. A record's ``decision``
stays None until a human records one against ``MODEL_LICENSE_REGISTRY_ISSUE``.

A data source built from a model's outputs names that model in its ``LicenseReceipt`` and
resolves through the record here, so one recorded judgment covers every source built from
that model instead of each source inventing a teacher policy.
"""

from collections.abc import Mapping
from datetime import date
from enum import StrEnum
from importlib.resources import files
from types import MappingProxyType

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from finestore.rl.licenses import (
    BLUE_OAK_LICENSES,
    LicenseBan,
    LicenseCheck,
    LicenseCheckRule,
    LicenseCheckVerdict,
    LicenseEvidence,
    LicenseReceipt,
    check_license,
    is_openmdw_license,
    require_issue_url,
    require_timezone_timestamp,
)
from finestore.schema import SHA256_PATTERN

# The issue that records model-license judgments; every decision links to it.
MODEL_LICENSE_REGISTRY_ISSUE = "https://github.com/marin-community/marin/issues/13948"
# The data file beside this module: license families, canonical texts and the model records.
MODEL_LICENSE_DATA_FILE = "model_licenses.yaml"
MODEL_UNNAMED_QUOTE = "the receipt marks model-generated outputs but names no generating model"


class ModelUse(StrEnum):
    """The uses Marin makes of a model's outputs; a recorded judgment covers a subset."""

    RL_ROLLOUTS = "rl_rollouts"
    SFT_TRACES = "sft_traces"
    DISTILLATION = "distillation"
    EVALUATION = "evaluation"


class ModelEvidenceKind(StrEnum):
    """What one pinned document is: a declaration, a license, or a provider's terms."""

    WEIGHTS_LICENSE = "weights_license"
    WEIGHTS_LICENSE_SCOPE = "weights_license_scope"
    MODEL_CARD_LICENSE = "model_card_license"
    PROVIDER_TERMS = "provider_terms"
    OUTPUT_TERMS = "output_terms"
    NO_MODEL_IDENTIFIED = "no_model_identified"


class ModelOutputClause(StrEnum):
    """The categories of output-use terms a model's license can impose."""

    TRAINING_OTHER_MODELS = "training_other_models"
    COMPETING_MODELS_OR_DISTILLATION = "competing_models_or_distillation"
    ATTRIBUTION = "attribution"
    USER_OR_REVENUE_CAP = "user_or_revenue_cap"
    ACCEPTABLE_USE = "acceptable_use"
    SERVICE_OR_SECURITY_REVIEW = "service_or_security_review"


class ModelOutputTerm(BaseModel):
    """One quoted output-use clause from a pinned document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    clause: ModelOutputClause
    quoted_lines: list[str] = Field(min_length=1)


class ModelOutputTerms(BaseModel):
    """A model's output-use terms, pinned apart from the weights license it ships with."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    evidence: list[LicenseEvidence] = Field(min_length=1)
    summary: str = Field(min_length=1)
    terms: list[ModelOutputTerm] = Field(min_length=1)


class ModelLicenseDecision(BaseModel):
    """One person's judgment for one model, scoped to the uses it approves or denies."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    approved: bool
    who: str = Field(min_length=1)
    when: str
    model_id: str = Field(min_length=1)
    scope: list[ModelUse] = Field(min_length=1)
    rationale: str = Field(min_length=1)
    evidence_urls: list[str] = Field(min_length=1)
    issue_url: str

    @field_validator("when")
    @classmethod
    def validate_time(cls, value: str) -> str:
        return require_timezone_timestamp(value, "Model license decision time")

    @field_validator("issue_url")
    @classmethod
    def validate_issue(cls, value: str) -> str:
        return require_issue_url(
            value, MODEL_LICENSE_REGISTRY_ISSUE, "Model license decisions must link to the model-license registry issue"
        )


class ModelLicenseRecord(BaseModel):
    """One model at one pin: what its weights and its outputs are licensed for."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    provider: str = Field(min_length=1)
    license_name: str = Field(min_length=1)
    weights_license_ids: list[str] = Field(min_length=1)
    repository: str | None = None
    revision: str | None = None
    terms_snapshot_date: str | None = None
    weights_evidence: list[LicenseEvidence] = Field(min_length=1)
    output_terms: ModelOutputTerms
    notes: str = Field(min_length=1)
    decision: ModelLicenseDecision | None = None

    @model_validator(mode="after")
    def validate_pin(self) -> "ModelLicenseRecord":
        if (self.repository is None) != (self.revision is None):
            raise ValueError(f"{self.model_id} pins a repository and its revision together")
        if (self.repository is None) == (self.terms_snapshot_date is None):
            raise ValueError(f"{self.model_id} needs either a repository revision or a terms snapshot date")
        if self.terms_snapshot_date is not None:
            date.fromisoformat(self.terms_snapshot_date)
        if self.decision is not None and self.decision.model_id != self.model_id:
            raise ValueError(f"{self.model_id} carries a decision for {self.decision.model_id}")
        return self

    @property
    def weights_permissive(self) -> bool:
        """Whether every weights license id is on the automatic pass set."""
        return all(is_model_permissive_license(card_id) for card_id in self.weights_license_ids)


class ModelLicenseRule(StrEnum):
    PERMISSIVE = "P1"
    RECORDED_APPROVAL = "D1"
    RECORDED_DENIAL = "D2"
    UNRESOLVED = "E1"
    USE_UNRECORDED = "E2"
    UNREGISTERED_MODEL = "E3"


class ModelLicenseCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    use: ModelUse
    verdict: LicenseCheckVerdict
    rule_id: ModelLicenseRule
    quote: str
    evidence_url: str


class _Document(BaseModel):
    """One pinned document, named as a file at the record's revision or as a URL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    file: str | None = None
    url: str | None = None
    sha256: str = Field(pattern=SHA256_PATTERN)
    kind: ModelEvidenceKind | None = None
    quoted_lines: list[str] | None = None

    @model_validator(mode="after")
    def validate_source(self) -> "_Document":
        if (self.file is None) == (self.url is None):
            raise ValueError("a pinned document names either a file or a URL")
        return self


class _Text(BaseModel):
    """A canonical license text, pinned for records whose declaration only names a license."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    url: str = Field(min_length=1)
    sha256: str = Field(pattern=SHA256_PATTERN)


class _Output(BaseModel):
    """A record's deviations from its family's output terms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str | None = None
    quoted_lines: list[str] | None = None
    summary: str | None = None
    terms: list[ModelOutputTerm] | None = None


class _Family(BaseModel):
    """One upstream license, quoted once for every model that carries it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    license_name: str = Field(min_length=1)
    weights_license_ids: list[str] = Field(min_length=1)
    weights_kind: ModelEvidenceKind = ModelEvidenceKind.WEIGHTS_LICENSE
    evidence: dict[ModelEvidenceKind, list[str]] = Field(default_factory=dict)
    output_summary: str = Field(min_length=1)
    output_quotes: list[str] = Field(min_length=1)
    output_terms: list[ModelOutputTerm] = Field(min_length=1)


class _Record(BaseModel):
    """One model record: its family plus the fields that are specific to this model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)
    provider: str = Field(min_length=1)
    family: str = Field(min_length=1)
    repository: str | None = None
    revision: str | None = None
    terms_snapshot_date: str | None = None
    weights: list[_Document] = Field(min_length=1)
    output: _Output | None = None
    notes: str = Field(min_length=1)
    decision: ModelLicenseDecision | None = None


class _Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    families: dict[str, _Family]
    texts: dict[str, _Text]
    models: list[_Record]

    @model_validator(mode="after")
    def validate_references(self) -> "_Registry":
        for record in self.models:
            if record.family not in self.families:
                raise ValueError(f"{record.model_id} names an unknown license family: {record.family}")
            text = record.output.text if record.output is not None else None
            if text is not None and text not in self.texts:
                raise ValueError(f"{record.model_id} names an unknown license text: {text}")
        return self


def is_model_permissive_license(card_id: str) -> bool:
    """Blue Oak Council permissive or OpenMDW: the model policy's automatic pass."""
    normalized = card_id.strip().lower()
    return normalized in BLUE_OAK_LICENSES or is_openmdw_license(normalized)


def _document_url(record: _Record, document: _Document) -> str:
    if document.url is not None:
        return document.url
    if record.repository is None or record.revision is None:
        raise ValueError(f"{record.model_id} pins no repository for {document.file}")
    return f"https://huggingface.co/{record.repository}/raw/{record.revision}/{document.file}"


def _document_lines(family: _Family, kind: ModelEvidenceKind, document: _Document) -> list[str]:
    if document.quoted_lines is not None:
        return document.quoted_lines
    if kind not in family.evidence:
        raise ValueError(f"{family.license_name} quotes no {kind} document")
    return family.evidence[kind]


def _weights_evidence(family: _Family, record: _Record) -> list[LicenseEvidence]:
    evidence = []
    for document in record.weights:
        kind = document.kind or family.weights_kind
        evidence.append(
            LicenseEvidence(
                url=_document_url(record, document),
                kind=kind,
                sha256=document.sha256,
                license_ids=family.weights_license_ids,
                quoted_lines=_document_lines(family, kind, document),
            )
        )
    return evidence


def _output_terms(family: _Family, record: _Record, texts: dict[str, _Text]) -> ModelOutputTerms:
    override = record.output or _Output()
    if override.text is None:
        weights = record.weights[0]
        url, sha256 = _document_url(record, weights), weights.sha256
    else:
        url, sha256 = texts[override.text].url, texts[override.text].sha256
    return ModelOutputTerms(
        evidence=[
            LicenseEvidence(
                url=url,
                kind=ModelEvidenceKind.OUTPUT_TERMS,
                sha256=sha256,
                license_ids=family.weights_license_ids,
                quoted_lines=family.output_quotes if override.quoted_lines is None else override.quoted_lines,
            )
        ],
        summary=family.output_summary if override.summary is None else override.summary,
        terms=family.output_terms if override.terms is None else override.terms,
    )


def _build_record(registry: _Registry, record: _Record) -> ModelLicenseRecord:
    family = registry.families[record.family]
    return ModelLicenseRecord(
        model_id=record.model_id,
        aliases=record.aliases,
        provider=record.provider,
        license_name=family.license_name,
        weights_license_ids=family.weights_license_ids,
        repository=record.repository,
        revision=record.revision,
        terms_snapshot_date=record.terms_snapshot_date,
        weights_evidence=_weights_evidence(family, record),
        output_terms=_output_terms(family, record, registry.texts),
        notes=record.notes,
        decision=record.decision,
    )


def _load_records() -> tuple[ModelLicenseRecord, ...]:
    raw = yaml.safe_load(files("finestore.rl").joinpath(MODEL_LICENSE_DATA_FILE).read_text())
    registry = _Registry.model_validate(raw)
    return tuple(_build_record(registry, record) for record in registry.models)


def _gate_quote(record: ModelLicenseRecord) -> tuple[str, str]:
    """The clause a reviewer should read first, with the document it comes from."""
    terms = record.output_terms
    selected = next(
        (term for term in terms.terms if term.clause is ModelOutputClause.COMPETING_MODELS_OR_DISTILLATION),
        terms.terms[0],
    )
    return selected.quoted_lines[0], terms.evidence[0].url


def find_model_license(identifier: str) -> ModelLicenseRecord | None:
    """Look a model up by its registry id, a teacher label or a repository id."""
    return MODEL_LICENSE_RECORDS.get(identifier.strip().lower())


def _model_check(
    record: ModelLicenseRecord,
    use: ModelUse,
    verdict: LicenseCheckVerdict,
    rule_id: ModelLicenseRule,
    quote: str,
    evidence_url: str,
) -> ModelLicenseCheck:
    return ModelLicenseCheck(
        model_id=record.model_id, use=use, verdict=verdict, rule_id=rule_id, quote=quote, evidence_url=evidence_url
    )


def check_model_license_record(record: ModelLicenseRecord, use: ModelUse) -> ModelLicenseCheck:
    """A recorded judgment wins over the automatic pass; without one, a custom license escalates."""
    decision = record.decision
    if decision is not None:
        evidence_url = decision.evidence_urls[0]
        if use not in decision.scope:
            quote = _gate_quote(record)[0]
            return _model_check(
                record, use, LicenseCheckVerdict.ESCALATE, ModelLicenseRule.USE_UNRECORDED, quote, evidence_url
            )
        if not decision.approved:
            return _model_check(
                record,
                use,
                LicenseCheckVerdict.FAIL,
                ModelLicenseRule.RECORDED_DENIAL,
                decision.rationale,
                evidence_url,
            )
        return _model_check(
            record,
            use,
            LicenseCheckVerdict.PASS,
            ModelLicenseRule.RECORDED_APPROVAL,
            decision.rationale,
            evidence_url,
        )
    if record.weights_permissive:
        selected = record.weights_evidence[0]
        return _model_check(
            record, use, LicenseCheckVerdict.PASS, ModelLicenseRule.PERMISSIVE, selected.quoted_lines[0], selected.url
        )
    quote, evidence_url = _gate_quote(record)
    return _model_check(record, use, LicenseCheckVerdict.ESCALATE, ModelLicenseRule.UNRESOLVED, quote, evidence_url)


def check_model_license(model_id: str, use: ModelUse) -> ModelLicenseCheck:
    """Check one model by any of its ids; an unregistered model escalates rather than failing."""
    record = find_model_license(model_id)
    if record is None:
        return ModelLicenseCheck(
            model_id=model_id,
            use=use,
            verdict=LicenseCheckVerdict.ESCALATE,
            rule_id=ModelLicenseRule.UNREGISTERED_MODEL,
            quote="No pinned model license record names this model",
            evidence_url=MODEL_LICENSE_REGISTRY_ISSUE,
        )
    return check_model_license_record(record, use)


def check_receipt_licenses(receipt: LicenseReceipt, use: ModelUse, ban: LicenseBan | None = None) -> LicenseCheck:
    """The dataset rules, then the records of the models that generated the source.

    A model-generated source escalates when one of its models is unresolved, when a recorded
    decision does not cover this use, and fails when a decision denied the model. A permissive
    model, or one approved for this use, adds no escalation. A receipt that names no model is
    checked on its dataset evidence alone.
    """
    check = check_license(receipt, ban)
    if check.verdict is LicenseCheckVerdict.FAIL:
        return check
    if not receipt.models:
        if receipt.model_generated_outputs:
            # A receipt that says its outputs came from a model but names none cannot be
            # checked on dataset evidence alone: without the model there is no record to
            # consult, so the check escalates instead of passing.
            return _receipt_check(
                receipt,
                LicenseCheckVerdict.ESCALATE,
                LicenseCheckRule.MODEL_UNRESOLVED,
                MODEL_UNNAMED_QUOTE,
                MODEL_LICENSE_REGISTRY_ISSUE,
            )
        return check
    denied: list[ModelLicenseCheck] = []
    unresolved: list[ModelLicenseCheck] = []
    for model_id in receipt.models:
        result = check_model_license(model_id, use)
        if result.verdict is LicenseCheckVerdict.FAIL:
            denied.append(result)
        elif result.verdict is LicenseCheckVerdict.ESCALATE:
            unresolved.append(result)
    if denied:
        selected = denied[0]
        return _receipt_check(
            receipt, LicenseCheckVerdict.FAIL, LicenseCheckRule.MODEL_DENIED, selected.quote, selected.evidence_url
        )
    if unresolved:
        selected = unresolved[0]
        return _receipt_check(
            receipt,
            LicenseCheckVerdict.ESCALATE,
            LicenseCheckRule.MODEL_UNRESOLVED,
            selected.quote,
            selected.evidence_url,
        )
    if check.verdict is LicenseCheckVerdict.PASS:
        return _receipt_check(
            receipt,
            LicenseCheckVerdict.PASS,
            LicenseCheckRule.MODELS_RESOLVED,
            check.quote,
            check.evidence_url,
        )
    return check


def _receipt_check(
    receipt: LicenseReceipt,
    verdict: LicenseCheckVerdict,
    rule_id: LicenseCheckRule,
    quote: str,
    evidence_url: str,
) -> LicenseCheck:
    return LicenseCheck(
        source_id=receipt.source_id,
        dataset_id=receipt.dataset_id,
        revision=receipt.revision,
        verdict=verdict,
        rule_id=rule_id,
        quote=quote,
        evidence_url=evidence_url,
    )


def _index_records(records: tuple[ModelLicenseRecord, ...]) -> Mapping[str, ModelLicenseRecord]:
    index: dict[str, ModelLicenseRecord] = {}
    for record in records:
        for key in (record.model_id, *record.aliases):
            normalized = key.strip().lower()
            if normalized in index:
                raise ValueError(f"Two model license records claim {normalized}")
            index[normalized] = record
    return MappingProxyType(index)


# The seed teachers Marin serves for rollout generation, pinned at the revisions their serving
# configs name, followed by the teachers the CommonTraces SFT ingestion catalogs. Nothing in
# the data file pre-fills a judgment: a person records one against MODEL_LICENSE_REGISTRY_ISSUE.
_MODEL_RECORDS: tuple[ModelLicenseRecord, ...] = _load_records()
MODEL_LICENSE_RECORDS: Mapping[str, ModelLicenseRecord] = _index_records(_MODEL_RECORDS)
