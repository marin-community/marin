# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Content-bound evidence from the Datakit SFT registration workflow."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from finestore.rl.curation import ContentEvidenceReference as SftEvidenceReference
from finestore.rl.curation import DeconReceiptStatus
from finestore.schema import SHA256_PATTERN

Sha256 = Annotated[str, Field(pattern=SHA256_PATTERN)]


class SftEvalFamily(StrEnum):
    AA = "aa"
    LM_EVAL = "lm_eval"
    UNCHEATABLE = "uncheatable"
    ATLAS_REFERENCES = "atlas_references"


REQUIRED_SFT_EVAL_FAMILIES = frozenset(SftEvalFamily)


class SftRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DatasetVariantInput(SftRecord):
    """The exact dataset variant that a preparation workflow consumed."""

    source_id: str = Field(min_length=1)
    variant_id: str = Field(min_length=1)
    repository: str = Field(min_length=1)
    revision: str = Field(min_length=1)
    data_sha256: Sha256
    task_specs_sha256: Sha256 | None = None


class SftStage(StrEnum):
    DOWNLOAD = "download"
    CHAT = "chat_normalization"
    RENDER = "chat_rendering"
    NORMALIZE = "text_normalization"
    EVAL_ITEMS = "eval_items"
    DECON_KEYS = "decon_keys"
    DECON_SCAN = "decon_scan"
    DECON_SCORE = "decon_score"
    DECONTAM = "decontamination"
    FILTER = "filtering_and_deduplication"
    TRAINING = "training_preparation"


SFT_FILE_STAGES = frozenset({SftStage.CHAT, SftStage.NORMALIZE, SftStage.DECONTAM})


class SftEvalCoverage(SftRecord):
    """Readable coverage of the eval corpus used for decontamination."""

    eval_corpus_version: str = Field(min_length=1)
    items_version: str = Field(min_length=1)
    key_width: int = Field(gt=0)
    scorer_version: str = Field(min_length=1)
    cutoff: float = Field(gt=0.0, le=1.0)
    eval_keys_uri: str = Field(min_length=1)
    aa: tuple[str, ...] = Field(min_length=1)
    lm_eval: tuple[str, ...] = Field(min_length=1)
    uncheatable: tuple[str, ...] = Field(min_length=1)
    atlas_references: tuple[str, ...] = Field(min_length=1)


class SftDecontaminationEvidence(SftEvalCoverage):
    """Covered benchmarks and counts of flagged conversations matched to each."""

    matched_evals: dict[str, Annotated[int, Field(gt=0)]]


class SftPreparationReceipt(SftRecord):
    """A completed registration, with output and stage identities for one variant."""

    protocol: Literal["datakit-sft-registration-v1"] = "datakit-sft-registration-v1"
    input: DatasetVariantInput
    registry_source: str = Field(min_length=1)
    implementation_sha256: Sha256
    stages: dict[SftStage, SftEvidenceReference]
    status: Literal[DeconReceiptStatus.CLEAN, DeconReceiptStatus.REMEDIATED]
    decontaminated_against: SftDecontaminationEvidence
    eval_manifests: dict[SftEvalFamily, SftEvidenceReference]
    eval_policy_sha256: Sha256
    output_manifest: SftEvidenceReference
    tokenizer: SftEvidenceReference
    chat_template_sha256: Sha256
    input_rows: int = Field(gt=0)
    training_rows: int = Field(gt=0)
    dropped_rows: int = Field(ge=0)
    duplicate_dropped_rows: int = Field(ge=0)
    chat_rows: int = Field(gt=0)
    normalization_counters: dict[str, dict[str, int | float]]
    stage_files: dict[SftStage, SftEvidenceReference]
    training_tokens: int = Field(gt=0)
    supervised_tokens: int = Field(gt=0)
    training_sha256: Sha256
    completed_at: datetime

    @model_validator(mode="after")
    def _require_consistent_receipt(self) -> Self:
        if set(self.stages) != set(SftStage):
            raise ValueError("SFT registration requires every completed Datakit stage")
        if set(self.eval_manifests) != REQUIRED_SFT_EVAL_FAMILIES:
            raise ValueError("SFT registration requires core, Uncheatable and Atlas reference coverage")
        if self.training_rows + self.dropped_rows + self.duplicate_dropped_rows != self.chat_rows:
            raise ValueError("Decontamination receipt does not conserve the measured population")
        if (self.status == DeconReceiptStatus.REMEDIATED) != (self.dropped_rows > 0):
            raise ValueError("SFT decontamination status disagrees with the contaminated drops")
        evidence = self.decontaminated_against
        if bool(evidence.matched_evals) != (self.dropped_rows > 0):
            raise ValueError("SFT matched evals disagree with the contaminated drops")
        benchmarks = set(evidence.aa + evidence.lm_eval + evidence.uncheatable + evidence.atlas_references)
        if any(name not in benchmarks or count > self.dropped_rows for name, count in evidence.matched_evals.items()):
            raise ValueError("SFT matched evals must be covered benchmarks counted within the contaminated drops")
        if self.stage_files.keys() != SFT_FILE_STAGES:
            raise ValueError("SFT registration requires pinned chat, text and decontamination files")
        if self.supervised_tokens > self.training_tokens:
            raise ValueError("SFT supervision exceeds the tokenized population")
        return self

    def admission_blocker(self, selected: DatasetVariantInput) -> str | None:
        """Return the reason this receipt cannot certify the selected dataset variant."""
        if self.input != selected:
            return "decontamination receipt belongs to a different dataset pin"
        return None


def require_decontamination(receipt: SftPreparationReceipt | None, selected: DatasetVariantInput) -> None:
    """Require a clean or remediated receipt for the exact selected dataset variant."""
    if receipt is None:
        raise ValueError("Decontamination measurement and private-release admission receipt are missing")
    if blocker := receipt.admission_blocker(selected):
        raise ValueError(f"Decontamination admission blocked: {blocker}")
