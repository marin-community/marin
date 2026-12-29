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
from finestore.sft_qc import SftPiiScan, SftQcRecord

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

UNDETERMINED_LANGUAGE_ID = "und"
"""The language label a conversation carries when its row declares none."""

OVER_32K_TOKENS = 32_768
"""The token length a conversation must exceed to count in ``share_over_32k``."""

OVER_65K_TOKENS = 65_536
"""The token length a conversation must exceed to count in ``share_over_65k``."""


class TurnStatistics(SftRecord):
    """Reply turns per retained conversation, where one assistant message is one turn."""

    mean: float = Field(ge=0.0)
    p50: int = Field(ge=0)
    p90: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered_percentiles(self) -> Self:
        if self.p50 > self.p90:
            raise ValueError("Turn p50 cannot exceed p90")
        return self


class TokenLengthDistribution(SftRecord):
    """Token lengths of the retained conversations, with the long-context shares."""

    p50: int = Field(gt=0)
    p90: int = Field(gt=0)
    p99: int = Field(gt=0)
    share_over_32k: float = Field(ge=0.0, le=1.0)
    share_over_65k: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _ordered_percentiles(self) -> Self:
        if not self.p50 <= self.p90 <= self.p99:
            raise ValueError("Token length percentiles must not decrease")
        if self.share_over_65k > self.share_over_32k:
            raise ValueError("The share above 65k tokens cannot exceed the share above 32k")
        return self


class SftMixingStats(SftRecord):
    """The measured shape of one SFT source's retained conversations.

    ``rows`` counts the rows measured in the source payload and ``conversations``
    the retained conversations the distributions describe, so a source whose
    filtering dropped rows still reports both.
    """

    rows: int = Field(ge=0)
    conversations: int = Field(gt=0)
    turns_per_conversation: TurnStatistics
    token_length_distribution: TokenLengthDistribution
    language_id_mix: dict[str, float]
    supervised_token_share: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _measured_population(self) -> Self:
        if self.conversations > self.rows:
            raise ValueError("Retained conversations cannot exceed the measured payload rows")
        if not self.language_id_mix:
            raise ValueError("A language mix needs at least one language label")
        if any(not 0.0 <= share <= 1.0 for share in self.language_id_mix.values()):
            raise ValueError("Language mix shares must be fractions")
        if abs(sum(self.language_id_mix.values()) - 1.0) > 1e-9:
            raise ValueError("Language mix shares must sum to one")
        return self


SFT_CURRICULUM_SAMPLE_SIZE = 2000
"""The conversation floor a curriculum classifier samples from each SFT source."""


class SftCurriculumSample(SftRecord):
    """The seeded curriculum-classification panel one SFT source was sampled on."""

    population_size: int = Field(gt=0)
    sample_size: int = Field(gt=0)
    seed: int = Field(ge=0)
    sample_sha256: Sha256

    @model_validator(mode="after")
    def _fixed_floor(self) -> Self:
        if self.sample_size != min(self.population_size, SFT_CURRICULUM_SAMPLE_SIZE):
            raise ValueError("An SFT curriculum panel is the fixed floor over the retained population")
        return self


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
    mixing_stats: SftMixingStats | None = None
    """The retained conversations' mixing shape; None on receipts written before it was measured."""
    pii_scan: SftPiiScan | None = None
    """Deterministic PII and credential findings on the content-QC panel; a finding never blocks."""
    qc: SftQcRecord | None = None
    """The model content review of that panel; None when no reviewer ran on this receipt."""
    curriculum_sample: SftCurriculumSample | None = None
    """The seeded panel the curriculum classifier reads; None on receipts written before it."""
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
        if self.mixing_stats is not None and (
            self.mixing_stats.rows,
            self.mixing_stats.conversations,
        ) != (self.input_rows, self.training_rows):
            raise ValueError("SFT mixing stats describe another population")
        panels = [panel for panel in (self.pii_scan, self.qc, self.curriculum_sample) if panel is not None]
        if any(panel.population_size != self.training_rows for panel in panels):
            raise ValueError("SFT QC and curriculum panels describe another retained population")
        if (
            self.pii_scan is not None
            and self.qc is not None
            and (self.pii_scan.panel_sha256 != self.qc.panel_sha256 or self.pii_scan.panel_size != self.qc.panel_size)
        ):
            raise ValueError("The SFT PII scan and content QC review describe different panels")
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
