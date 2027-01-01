# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and verify completed Datakit artifacts before issuing SFT qualification."""

import functools
import hashlib
import json
import sqlite3
import tempfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import finestore.sft as receipt_models
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from finestore.rl.curation import DeconReceiptStatus
from finestore.sft import (
    REQUIRED_SFT_EVAL_FAMILIES,
    SFT_FILE_STAGES,
    UNDETERMINED_LANGUAGE_ID,
    DatasetVariantInput,
    SftCurriculumSample,
    SftDecontaminationEvidence,
    SftEvalCoverage,
    SftEvalFamily,
    SftEvidenceReference,
    SftMixingStats,
    SftPreparationReceipt,
    SftRecord,
    SftStage,
    require_decontamination,
)
from finestore.sft_mixing import ConversationMeasurement, SftMixingMeasurements
from finestore.sft_qc import SftConversation, SftPiiScan, SftQcRecord, pii_scan
from levanter.data.text.formats import ChatProcessor
from levanter.tokenizers import load_tokenizer
from openai_harmony import Message
from pydantic import Field
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath, prefix_join
from zephyr.readers import SUPPORTED_EXTENSIONS

from marin.datakit.chat_normalize import (
    ChatSourceData,
    chat_source_data,
    validate_chat_messages,
    validate_tool_definitions,
)
from marin.datakit.chat_render import to_template_messages
from marin.datakit.decon import ITEMS_SUBDIR, DeconAttributes, DeconKeys, DeconScan, DeconScores
from marin.datakit.download.quarantined_lines import load_jsonl_rows, quarantined_jsonl_lines
from marin.datakit.eval_manifests import validate_best_effort_manifest, validate_required_manifest
from marin.datakit.low_value.model import read_pinned_bytes
from marin.datakit.normalize import NormalizedData
from marin.datakit.sft_curriculum import SftCurriculumPanel, qc_panel_ids, sft_curriculum_panel
from marin.datakit.sft_qc import SftQcJudge, sft_qc_record
from marin.datakit.source_key import datakit_source_key, datakit_source_path
from marin.execution.artifact import ARTIFACT_LOAD_CONTEXT_KEY, RECORD_FILENAME, ArtifactRecord
from marin.execution.step_status import StatusFile

TRAINING_MANIFEST_FILENAME = "training-manifest.json"
DOWNLOAD_SUFFIXES = tuple(suffix for suffix in SUPPORTED_EXTENSIONS if suffix != ".json")
"""Suffixes of the row files a source's download holds.

Every source selects Parquet or line-delimited JSON, compressed or not. A bare `.json`
in a dataset repository is its metadata or tool-definition document — a pretty-printed
object, not rows — and no conversion reads one, so a registration neither counts it as
input nor pins it as a source file.
"""
_PARQUET_SHARDS = "*.parquet"
_DECON_STAGES = (
    SftStage.EVAL_ITEMS,
    SftStage.DECON_KEYS,
    SftStage.DECON_SCAN,
    SftStage.DECON_SCORE,
    SftStage.DECONTAM,
)
_COPIED_PREBUILT_STAGES = frozenset({SftStage.EVAL_ITEMS, SftStage.DECON_KEYS})

_REFRESHABLE_RECEIPT_FIELDS = frozenset(
    {
        "completed_at",
        "implementation_sha256",
        "mixing_stats",
        "pii_scan",
        "qc",
        "curriculum_sample",
    }
)
"""Receipt fields a re-qualification refreshes without changing the evidence it rests on.

Every measurement here reads the pinned input, output and stage evidence the rest
of the receipt states, so an older receipt that predates one of them still belongs
to the same dataset variant and keeps its pin. ``implementation_sha256`` is
refreshed because the re-qualification names the code that measured the evidence
again; the population, token and stage counts below it are what decide whether two
receipts describe one variant.
"""


class SftFileManifest(SftRecord):
    """A complete file selection, pinned as one content identity."""

    files: tuple[SftEvidenceReference, ...] = Field(min_length=1)
    rows: int = Field(ge=0)


class PreparedSftData(SftRecord):
    input: DatasetVariantInput
    output_manifest: SftEvidenceReference
    input_rows: int = Field(ge=0)
    filtered_rows: int = Field(ge=0)
    input_manifest: SftEvidenceReference
    stage_files: dict[SftStage, SftEvidenceReference]


@dataclass(frozen=True)
class EncodedChat:
    input_ids: np.ndarray
    assistant_masks: np.ndarray
    encoding_sha256: str


@dataclass(frozen=True)
class _ContentPanels:
    """The sampled measurements the receipt publishes beside its population."""

    pii_scan: SftPiiScan
    qc: SftQcRecord | None
    curriculum_sample: SftCurriculumSample


@dataclass(frozen=True)
class TrainingSummary:
    rows: int
    chat_rows: int
    dropped_rows: int
    duplicate_dropped_rows: int
    matched_evals: dict[str, int]
    training_tokens: int
    supervised_tokens: int
    mixing_stats: SftMixingStats
    content_panels: _ContentPanels
    sha256: str


class SftEvalRequirement(SftRecord):
    manifest: SftEvidenceReference
    version: str
    names: tuple[str, ...] = ()
    required_tasks: dict[str, int] = Field(default_factory=dict)
    source_catalog_sha256: str | None = None


class SftRegistrationPlan(SftRecord):
    """Pinned inputs to a terminal check; this plan does not convert data."""

    input: DatasetVariantInput
    registry_source: str
    input_manifest: SftEvidenceReference
    stages: dict[SftStage, SftEvidenceReference]
    stage_files: dict[SftStage, SftEvidenceReference]
    evals: dict[SftEvalFamily, SftEvalRequirement]
    output_manifest: SftEvidenceReference
    tokenizer: SftEvidenceReference
    chat_template: SftEvidenceReference


@dataclass(frozen=True)
class ValidatedSftEvals:
    coverage: SftEvalCoverage
    policy_sha256: str
    locators_uri: str
    covered_benchmarks: frozenset[str]


def qualification_implementation_sha256() -> str:
    """Return the SHA-256 of the registration implementation and receipt schema."""
    return hashlib.sha256(Path(__file__).read_bytes() + Path(receipt_models.__file__).read_bytes()).hexdigest()


def read_pinned(reference: SftEvidenceReference) -> bytes:
    """Read a small manifest or record only if its byte digest matches."""
    return read_pinned_bytes(reference.uri, reference.sha256)


def _verify_file(reference: SftEvidenceReference) -> None:
    with StoragePath(reference.uri).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != reference.sha256:
            raise ValueError(f"SFT dataset file changed: {reference.uri}")


def _parquet_rows(paths: Iterable[StoragePath]) -> Iterator[dict[str, Any]]:
    for path in paths:
        with path.open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=256):
                yield from batch.to_pylist()


def _rows(files: tuple[SftEvidenceReference, ...]) -> Iterator[dict[str, Any]]:
    for reference in files:
        _verify_file(reference)
        yield from _parquet_rows([StoragePath(reference.uri)])


def _row_ids(files: tuple[SftEvidenceReference, ...]) -> Iterator[str]:
    """Read only the retained conversation ids, so a panel is drawn before its rows are audited."""
    for reference in files:
        with StoragePath(reference.uri).open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=1024, columns=["id"]):
                yield from batch.column("id").to_pylist()


_STAGE_READERS: dict[SftStage, Callable[[dict[str, Any]], ChatSourceData | NormalizedData | DeconAttributes]] = {
    SftStage.CHAT: chat_source_data,
    SftStage.NORMALIZE: lambda result: NormalizedData.model_validate(result, context={ARTIFACT_LOAD_CONTEXT_KEY: True}),
    SftStage.DECONTAM: lambda result: DeconAttributes.model_validate(result, context={ARTIFACT_LOAD_CONTEXT_KEY: True}),
}


def _stage_rows(plan: SftRegistrationPlan, stage: SftStage, record: ArtifactRecord) -> Iterator[dict[str, Any]]:
    value = _STAGE_READERS[stage](record.result)
    manifest = SftFileManifest.model_validate_json(read_pinned(plan.stage_files[stage]))
    actual = {str(path) for path in (StoragePath(value.main_output_dir) / _PARQUET_SHARDS).glob()}
    if actual != {str(StoragePath(ref.uri)) for ref in manifest.files}:
        raise ValueError("SFT stage files do not match its pinned complete manifest")
    count = 0
    for row in _rows(manifest.files):
        count += 1
        yield row
    if count != manifest.rows:
        raise ValueError("SFT stage manifest row count differs from its files")


def _chat_digest(row: dict[str, Any]) -> str:
    value = {"messages": row["messages"], "chat_template_kwargs": row.get("chat_template_kwargs")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _encode_chat(row: dict[str, Any], processor: ChatProcessor, template: str) -> EncodedChat:
    messages = [Message.from_dict(message) for message in row["messages"]]
    validate_chat_messages(messages)
    kwargs = json.loads(row["chat_template_kwargs"]) if row.get("chat_template_kwargs") else {}
    if kwargs.get("chat_template", template) != template:
        raise ValueError("SFT row overrides the pinned chat template")
    validate_tool_definitions(kwargs.get("tools", []), messages)
    actual = processor([{"messages": list(to_template_messages(messages)), "chat_template_kwargs": kwargs}])[0]
    pair = json.dumps([actual["input_ids"].tolist(), actual["assistant_masks"].tolist()], separators=(",", ":")).encode()
    return EncodedChat(actual["input_ids"], actual["assistant_masks"], hashlib.sha256(pair).hexdigest())


ENCODE_PROCESSES = 8
"""Processes one registration encodes chat rows on.

Encoding holds the GIL for the template render and the mask mapping and measures about
35 rows per second per process, so a source of several hundred thousand conversations
takes hours on one core; threads buy nothing. The registration job requests eight CPUs,
and each process binds one of them.
"""
ENCODE_MIN_ROWS = 512
"""The smallest population that pays for a process pool; a fixture encodes in place."""


@functools.lru_cache(maxsize=1)
def _encode_processor(tokenizer_dir: str, template: str) -> ChatProcessor:
    """The processor an encode process loads once from the staged tokenizer files."""
    return ChatProcessor(load_tokenizer(tokenizer_dir), chat_template=template)


def _encode_in_pool(tokenizer_dir: str, template: str, row: dict[str, Any]) -> EncodedChat:
    """Encode one row in its process."""
    return _encode_chat(row, _encode_processor(tokenizer_dir, template), template)


def encode_rows(
    rows: Iterable[dict[str, Any]], *, tokenizer_dir: str, template: str, population: int
) -> Iterator[tuple[dict[str, Any], EncodedChat]]:
    """Encode each chat row, in the order given.

    A population large enough to pay for it encodes on ``ENCODE_PROCESSES`` processes; a
    fixture encodes in place. Rows are handed out in order and resolved in order, so the
    caller sees no difference beyond the wall clock.
    """
    processes = min(ENCODE_PROCESSES, max(1, population // ENCODE_MIN_ROWS))
    if processes == 1:
        processor = ChatProcessor(load_tokenizer(tokenizer_dir), chat_template=template)
        for row in rows:
            yield row, _encode_chat(row, processor, template)
        return
    with ProcessPoolExecutor(max_workers=processes) as pool:
        pending: deque[tuple[dict[str, Any], Future[EncodedChat]]] = deque()
        for row in rows:
            pending.append((row, pool.submit(_encode_in_pool, tokenizer_dir, template, row)))
            if len(pending) >= 2 * processes:
                queued, future = pending.popleft()
                yield queued, future.result()
        while pending:
            queued, future = pending.popleft()
            yield queued, future.result()


@dataclass(frozen=True)
class _DeconPolicy:
    items_version: str
    keys_version: Any
    key_width: int
    shards_per_source: Any
    seed: Any
    scan_version: Any
    scorer: str
    cutoff: float
    attribute_schema_version: Any


def _stage_dir(plan: SftRegistrationPlan, stage: SftStage) -> str:
    return str(StoragePath(plan.stages[stage].uri).parent)


def _matches_stage_location(actual_dir: str, recorded_output_path: str, *, allow_copied: bool) -> bool:
    if str(StoragePath(actual_dir)) == str(StoragePath(recorded_output_path)):
        return True
    if not allow_copied:
        return False
    try:
        return datakit_source_key(actual_dir) == datakit_source_key(recorded_output_path)
    except ValueError:
        return False


def _validate_decon_pipeline(
    plan: SftRegistrationPlan,
    records: dict[SftStage, ArtifactRecord],
) -> tuple[DeconKeys, _DeconPolicy, str]:
    normalize_dir = _stage_dir(plan, SftStage.NORMALIZE)
    items_stage_dir = _stage_dir(plan, SftStage.EVAL_ITEMS)
    keys_stage_dir = _stage_dir(plan, SftStage.DECON_KEYS)
    scan_stage_dir = _stage_dir(plan, SftStage.DECON_SCAN)
    score_stage_dir = _stage_dir(plan, SftStage.DECON_SCORE)
    items_record = records[SftStage.EVAL_ITEMS]
    keys_record = records[SftStage.DECON_KEYS]
    scan_record = records[SftStage.DECON_SCAN]
    score_record = records[SftStage.DECON_SCORE]
    mark_record = records[SftStage.DECONTAM]

    if (
        not any(_matches_stage_location(items_stage_dir, dep, allow_copied=True) for dep in keys_record.dep_paths)
        or keys_stage_dir not in scan_record.dep_paths
        or normalize_dir not in scan_record.dep_paths
        or scan_stage_dir not in score_record.dep_paths
        or keys_stage_dir not in score_record.dep_paths
        or score_stage_dir not in mark_record.dep_paths
        or normalize_dir not in mark_record.dep_paths
    ):
        raise ValueError("SFT decontamination stages do not form one items->keys->scan->score->mark chain")

    items_config = items_record.config or {}
    items_version = items_config.get("version")
    if not isinstance(items_version, str) or not items_version:
        raise ValueError("SFT eval items stage lacks an item-table version")
    expected_items_dir = prefix_join(items_stage_dir, ITEMS_SUBDIR)
    if isinstance(items_record.result, dict) and (raw_items_dir := items_record.result.get("items_dir")) is not None:
        resolved_items_dir = datakit_source_path(str(raw_items_dir))
        if not _matches_stage_location(expected_items_dir, resolved_items_dir, allow_copied=True):
            raise ValueError("SFT eval items record points to another item directory")

    keys_evidence = DeconKeys.model_validate(keys_record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    keys_config = keys_record.config or {}
    if not _matches_stage_location(expected_items_dir, keys_evidence.items_dir, allow_copied=True):
        raise ValueError("SFT decontamination keys use another eval item table")
    if keys_evidence.width <= 0 or keys_config.get("width") != keys_evidence.width or "keys_version" not in keys_config:
        raise ValueError("SFT decontamination keys lack a valid key configuration")
    if keys_evidence.counters.get("items", 0) <= 0 or keys_evidence.counters.get("keyed_items", 0) <= 0:
        raise ValueError("SFT decontamination keys have no keyed eval items")

    DeconScan.model_validate(scan_record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    scan_config = scan_record.config or {}
    if "scan_version" not in scan_config:
        raise ValueError("SFT decontamination scan lacks a scan version")

    DeconScores.model_validate(score_record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    score_config = score_record.config or {}
    scorer_version = score_config.get("scorer")
    if not isinstance(scorer_version, str) or not scorer_version:
        raise ValueError("SFT decontamination score stage lacks a scorer version")

    DeconAttributes.model_validate(mark_record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    mark_config = mark_record.config or {}
    cutoff = mark_config.get("cutoff")
    if (
        not isinstance(cutoff, int | float)
        or isinstance(cutoff, bool)
        or not (0.0 < float(cutoff) <= 1.0)
        or "attribute_schema_version" not in mark_config
    ):
        raise ValueError("SFT decontamination marks lack a valid cutoff policy")

    policy = _DeconPolicy(
        items_version=items_version,
        keys_version=keys_config["keys_version"],
        key_width=keys_evidence.width,
        shards_per_source=keys_config.get("shards_per_source"),
        seed=keys_config.get("seed"),
        scan_version=scan_config["scan_version"],
        scorer=scorer_version,
        cutoff=float(cutoff),
        attribute_schema_version=mark_config["attribute_schema_version"],
    )
    return keys_evidence, policy, expected_items_dir


def _validate_evals(plan: SftRegistrationPlan, records: dict[SftStage, ArtifactRecord]) -> ValidatedSftEvals:
    """Return the validated corpus coverage and its evidence-and-policy digest."""
    if plan.evals.keys() != REQUIRED_SFT_EVAL_FAMILIES:
        raise ValueError("SFT qualification requires every mandatory eval family")
    keys_evidence, policy, items_dir = _validate_decon_pipeline(plan, records)
    aa = plan.evals[SftEvalFamily.AA]
    uncheatable = plan.evals[SftEvalFamily.UNCHEATABLE]
    lmh = plan.evals[SftEvalFamily.LM_EVAL]
    supplement = plan.evals[SftEvalFamily.ATLAS_REFERENCES]
    if not (aa.version == uncheatable.version == lmh.version):
        raise ValueError("SFT eval manifests use different corpus versions")
    if not lmh.required_tasks:
        raise ValueError("SFT eval requirements lack required lm-eval leaf-task coverage")

    expected_item_counts: dict[str, int] = {}
    for requirement in (aa, uncheatable, supplement):
        manifest = json.loads(read_pinned(requirement.manifest))
        validate_required_manifest(
            requirement.manifest.uri,
            requirement.version,
            requirement.names,
            expected_source_catalog_sha256=requirement.source_catalog_sha256,
            manifest=manifest,
        )
        for entry in manifest["benchmarks"]:
            expected_item_counts[entry["name"]] = entry["expected_records"]

    lmh_manifest = json.loads(read_pinned(lmh.manifest))
    validate_best_effort_manifest(
        lmh.manifest.uri,
        lmh.version,
        lmh.required_tasks,
        manifest=lmh_manifest,
    )
    lmh_records = {entry["task"]: entry["records"] for entry in lmh_manifest["artifacts"]}
    lmh_leaves = sorted({leaf for leaves in lmh_manifest["required_tasks"].values() for leaf in leaves})
    if not lmh_leaves:
        raise ValueError("SFT lm-eval manifest has no required leaf tasks")
    for leaf in lmh_leaves:
        expected_item_counts[leaf] = lmh_records[leaf]

    for benchmark, expected_count in sorted(expected_item_counts.items()):
        item_path = StoragePath(prefix_join(items_dir, f"{benchmark}.parquet"))
        if not item_path.exists():
            raise ValueError(f"SFT eval item table is missing required benchmark: {benchmark}")
        with item_path.open("rb") as stream:
            actual_count = pq.ParquetFile(stream).metadata.num_rows
        if actual_count != expected_count:
            raise ValueError(f"SFT eval item table has {actual_count} rows for {benchmark}, expected {expected_count}")

    coverage = SftEvalCoverage(
        eval_corpus_version=aa.version,
        items_version=policy.items_version,
        key_width=keys_evidence.width,
        scorer_version=policy.scorer,
        cutoff=policy.cutoff,
        eval_keys_uri=keys_evidence.keys_path,
        aa=tuple(sorted(aa.names)),
        lm_eval=tuple(lmh_leaves),
        uncheatable=tuple(sorted(uncheatable.names)),
        atlas_references=tuple(sorted(supplement.names)),
    )
    policy_sha256 = hashlib.sha256(
        json.dumps(
            {
                "evals": {k: v.model_dump(mode="json") for k, v in plan.evals.items()},
                "matching_policy": asdict(policy),
                "stages": {stage.value: plan.stages[stage].model_dump(mode="json") for stage in _DECON_STAGES},
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    covered = frozenset(coverage.aa + coverage.lm_eval + coverage.uncheatable + coverage.atlas_references)
    return ValidatedSftEvals(coverage, policy_sha256, keys_evidence.locators_path, covered)


def verify_download_files(files: tuple[SftEvidenceReference, ...]) -> None:
    """Check the download still holds the bytes its manifest pinned.

    The filter stage counted the rows of those bytes when it measured the population and the
    manifest carries that count, so qualification re-reads each file once to prove the bytes
    are unchanged instead of decoding it a second time to count rows again. A large source's
    raw file is hundreds of gigabytes, and the second read added hours without adding
    evidence.
    """
    for reference in files:
        _verify_file(reference)


def count_download_rows(
    download: StoragePath, files: tuple[SftEvidenceReference, ...], *, repository: str, revision: str
) -> int:
    """Count the raw rows a pinned download holds, under the source's own quarantine rule.

    A source's conversion skips the lines its revision declares undecodable, so the row
    count that pins the population skips exactly those lines too.
    """
    total = 0
    for reference in files:
        _verify_file(reference)
        path = StoragePath(reference.uri)
        if path.name.endswith(".parquet"):
            with path.open() as stream:
                total += pq.ParquetFile(stream).metadata.num_rows
            continue
        quarantined = quarantined_jsonl_lines(repository, revision, path.relative_to(download))
        total += sum(1 for _ in load_jsonl_rows(reference.uri, quarantined))
    return total


def _load_completed_stages(plan: SftRegistrationPlan) -> tuple[SftFileManifest, dict[SftStage, ArtifactRecord]]:
    if set(plan.stages) != set(SftStage):
        raise ValueError("SFT qualification requires all completed Datakit stages")
    inputs = SftFileManifest.model_validate_json(read_pinned(plan.input_manifest))
    records = {stage: ArtifactRecord.model_validate_json(read_pinned(ref)) for stage, ref in plan.stages.items()}
    download = records[SftStage.DOWNLOAD]
    download_path = StoragePath(download.output_path)
    for reference in inputs.files:
        location = StoragePath(reference.uri)
        if any(segment in {".", ".."} for segment in location.segments):
            raise ValueError("SFT input file has an ambiguous storage path")
        if not location.relative_to(download_path):
            raise ValueError("SFT input files are outside the pinned download")
    verify_download_files(inputs.files)
    if plan.stage_files.keys() != SFT_FILE_STAGES:
        raise ValueError("SFT preparation requires content-pinned stage manifests")
    stage_dirs = {stage: _stage_dir(plan, stage) for stage in SftStage}
    for stage, record in records.items():
        stage_dir = stage_dirs[stage]
        if plan.stages[stage].uri != str(StoragePath(stage_dir) / RECORD_FILENAME) or not _matches_stage_location(
            stage_dir, record.output_path, allow_copied=stage in _COPIED_PREBUILT_STAGES
        ):
            raise ValueError("SFT stage record does not identify its pinned output")
        if not record.name or StatusFile(stage_dir, worker_id="sft-registration").status != STATUS_SUCCESS:
            raise ValueError("SFT qualification refuses incomplete stage records")
    download = records[SftStage.DOWNLOAD]
    download_config = download.config or {}
    if (download_config.get("hf_dataset_id"), download_config.get("revision")) != (
        plan.input.repository,
        plan.input.revision,
    ):
        raise ValueError("SFT download does not match the selected repository and revision")
    if dataset_digest(inputs, download_path) != plan.input.data_sha256:
        raise ValueError("SFT input manifest does not match the dataset variant")
    stage_by_dir = {directory: stage for stage, directory in stage_dirs.items()}
    pending = [stage_dirs[SftStage.TRAINING]]
    ancestors = set()
    while pending:
        path = pending.pop()
        if path in ancestors:
            continue
        ancestors.add(path)
        stage = stage_by_dir.get(path)
        artifact_path = StoragePath(path) / RECORD_FILENAME
        pinned = plan.stages[stage] if stage is not None else None
        raw = read_pinned(pinned) if pinned is not None else artifact_path.read_bytes()
        record = ArtifactRecord.model_validate_json(raw)
        if not _matches_stage_location(path, record.output_path, allow_copied=stage in _COPIED_PREBUILT_STAGES) or (
            StatusFile(path, worker_id="sft-registration").status != STATUS_SUCCESS
        ):
            raise ValueError("SFT lineage contains an incomplete upstream stage")
        if stage is SftStage.DECON_KEYS:
            # Key rarity counts draw from the PT reference corpus; only the eval item table enters
            # this SFT variant's audit lineage.
            items_stage_dir = stage_dirs[SftStage.EVAL_ITEMS]
            if any(_matches_stage_location(items_stage_dir, dep, allow_copied=True) for dep in record.dep_paths):
                pending.append(items_stage_dir)
        else:
            pending.extend(record.dep_paths)
    if any(stage_dir not in ancestors for stage_dir in stage_dirs.values()):
        raise ValueError("SFT preparation does not descend from every required stage")
    return inputs, records


def _stage_tokenizer(root: Path, files: SftFileManifest) -> None:
    """Write the pinned tokenizer files under *root*, where every encode process loads them."""
    for reference in files.files:
        name = StoragePath(reference.uri).name
        if not name.startswith(("tokenizer", "special_tokens", "added_tokens", "vocab", "merges", "chat_template")):
            raise ValueError("SFT tokenizer manifest contains a non-tokenizer file")
        (root / name).write_bytes(read_pinned(reference))


def _contamination_mark(row: dict[str, Any]) -> tuple[str, bool]:
    if not isinstance(row["contaminated"], bool):
        raise ValueError("SFT decontamination contains an unmeasured row")
    return row["id"], row["contaminated"]


def _count_contaminated_by_eval(db: sqlite3.Connection, evals: ValidatedSftEvals) -> dict[str, int]:
    item_ids = {item_id for (item_id,) in db.execute("SELECT DISTINCT item_id FROM hits")}
    if not item_ids:
        return {}
    matched_benchmarks: dict[str, set[str]] = {}
    with StoragePath(evals.locators_uri).open("rb") as stream:
        for batch in pq.ParquetFile(stream).iter_batches(batch_size=4096, columns=["item", "eval"]):
            for item_id, eval_name in zip(batch["item"].to_pylist(), batch["eval"].to_pylist(), strict=True):
                if item_id in item_ids:
                    matched_benchmarks.setdefault(item_id, set()).add(eval_name)
    db.execute("CREATE TABLE eval_matches (item_id TEXT, benchmark TEXT, PRIMARY KEY (item_id, benchmark))")
    for item_id in item_ids:
        names = matched_benchmarks.get(item_id, set())
        if len(names) != 1:
            raise ValueError("SFT decontamination match does not identify one covered benchmark")
        benchmark = next(iter(names))
        if benchmark not in evals.covered_benchmarks:
            raise ValueError(f"SFT decontamination matched an uncovered benchmark: {benchmark}")
        db.execute("INSERT OR IGNORE INTO eval_matches VALUES (?, ?)", (item_id, benchmark))
    return dict(
        db.execute(
            "SELECT benchmark, COUNT(DISTINCT chat_id) FROM eval_matches "
            "JOIN hits USING(item_id) JOIN text ON text.id = hits.id JOIN chat ON chat.id = text.chat_id "
            "GROUP BY benchmark ORDER BY benchmark"
        )
    )


def _unselected_clean_rows(db: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """The chat rows the selection did not keep and contamination does not explain."""
    for row in rows:
        if db.execute("SELECT 1 FROM selected WHERE id=?", (row["id"],)).fetchone():
            continue
        contaminated = db.execute(
            "SELECT 1 FROM text JOIN marks USING(id) WHERE chat_id=? AND contaminated=1", (row["id"],)
        ).fetchone()
        if contaminated:
            continue
        yield row


def _audit_dropped_rows(
    db: sqlite3.Connection, rows: Iterable[dict[str, Any]], tokenizer_dir: Path, template: str, population: int
) -> tuple[int, int]:
    dropped = sum(
        1
        for _ in db.execute(
            "SELECT 1 FROM text JOIN marks USING(id) LEFT JOIN selected USING(id) "
            "WHERE marks.contaminated=1 AND selected.id IS NULL"
        )
    )
    duplicate_dropped = 0
    for _row, encoded in encode_rows(
        _unselected_clean_rows(db, rows), tokenizer_dir=str(tokenizer_dir), template=template, population=population
    ):
        if not db.execute("SELECT 1 FROM selected WHERE encoding_sha=?", (encoded.encoding_sha256,)).fetchone():
            raise ValueError("SFT filtering discarded a distinct clean conversation")
        duplicate_dropped += 1
    return dropped, duplicate_dropped


def _conversation_measurement(row: dict[str, Any], encoded: EncodedChat) -> ConversationMeasurement:
    """Measure one retained conversation for the mixing summary.

    The canonical chat record carries no language label, so the conversation counts as
    undetermined instead of inheriting a language the row never declared.
    """
    return ConversationMeasurement(
        token_length=len(encoded.input_ids),
        supervised_tokens=int(encoded.assistant_masks.sum()),
        turns=sum(1 for message in row["messages"] if message["role"] == "assistant"),
        language_id=UNDETERMINED_LANGUAGE_ID,
    )


def _content_panels(
    curriculum: SftCurriculumPanel,
    messages: Mapping[str, tuple[dict[str, Any], ...]],
    *,
    population_size: int,
    qc_judge: SftQcJudge | None,
) -> _ContentPanels:
    """Scan and review the conversations of the panel the curriculum draw selected."""
    panel_ids = qc_panel_ids(curriculum)
    if set(messages) != set(panel_ids):
        raise ValueError("SFT preparation did not present every sampled conversation")
    panel = [
        SftConversation(conversation_id=conversation_id, messages=messages[conversation_id])
        for conversation_id in panel_ids
    ]
    return _ContentPanels(
        pii_scan=pii_scan(population_size, panel, seed=curriculum.sample.seed),
        qc=None if qc_judge is None else sft_qc_record(panel, qc_judge, population_size=population_size),
        curriculum_sample=curriculum.sample,
    )


def _audit_training(
    plan: SftRegistrationPlan,
    inputs: SftFileManifest,
    records: dict[SftStage, ArtifactRecord],
    output: SftFileManifest,
    filtering: PreparedSftData,
    evals: ValidatedSftEvals,
    qc_judge: SftQcJudge | None,
) -> TrainingSummary:
    template = read_pinned(plan.chat_template).decode("utf-8")
    tokenizer_files = SftFileManifest.model_validate_json(read_pinned(plan.tokenizer))
    count = tokens = supervised = 0
    mixing = SftMixingMeasurements()
    training_digest = hashlib.sha256()
    curriculum = sft_curriculum_panel(_row_ids(output.files), population_size=output.rows)
    panel_ids = qc_panel_ids(curriculum)
    panel_id_set = set(panel_ids)
    messages_by_id: dict[str, tuple[dict[str, Any], ...]] = {}
    with tempfile.TemporaryDirectory(prefix="datakit-sft-registration-") as temporary:
        root = Path(temporary)
        _stage_tokenizer(root, tokenizer_files)
        with sqlite3.connect(root / "selection.sqlite") as db:
            db.execute("CREATE TABLE chat (id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            db.execute("CREATE TABLE text (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL UNIQUE)")
            db.execute("CREATE TABLE marks (id TEXT PRIMARY KEY, contaminated INTEGER NOT NULL)")
            db.execute("CREATE TABLE hits (id TEXT, item_id TEXT)")
            db.execute("CREATE TABLE selected (id TEXT PRIMARY KEY, encoding_sha TEXT UNIQUE NOT NULL)")
            for row in _stage_rows(plan, SftStage.CHAT, records[SftStage.CHAT]):
                db.execute("INSERT INTO chat VALUES (?,?)", (row["id"], _chat_digest(row)))
            chat_rows = db.execute("SELECT COUNT(*) FROM chat").fetchone()[0]
            for row in _stage_rows(plan, SftStage.NORMALIZE, records[SftStage.NORMALIZE]):
                db.execute("INSERT INTO text VALUES (?,?)", (row["id"], row["source_id"]))
            for row in _stage_rows(plan, SftStage.DECONTAM, records[SftStage.DECONTAM]):
                row_id, contaminated = _contamination_mark(row)
                db.execute("INSERT INTO marks VALUES (?,?)", (row_id, contaminated))
                matched_items = row["matched_items"]
                if contaminated:
                    if not matched_items:
                        raise ValueError("SFT decontamination marked a contaminated row without matched items")
                    db.executemany(
                        "INSERT INTO hits VALUES (?,?)", ((row_id, str(item_id)) for item_id in matched_items)
                    )
                elif matched_items:
                    raise ValueError("SFT decontamination recorded matched items on a clean row")
            if db.execute("SELECT COUNT(*) FROM text LEFT JOIN marks USING(id) WHERE marks.id IS NULL").fetchone() != (
                0,
            ) or db.execute("SELECT COUNT(*) FROM marks LEFT JOIN text USING(id) WHERE text.id IS NULL").fetchone() != (
                0,
            ):
                raise ValueError("SFT decontamination does not cover the complete normalized population")
            for row, encoded in encode_rows(
                _rows(output.files), tokenizer_dir=str(root), template=template, population=output.rows
            ):
                original = db.execute("SELECT digest FROM chat WHERE id=?", (row["id"],)).fetchone()
                mark = db.execute(
                    "SELECT text.chat_id,marks.contaminated FROM text JOIN marks USING(id) WHERE id=?",
                    (row["normalized_id"],),
                ).fetchone()
                if original != (_chat_digest(row),) or mark != (row["id"], 0):
                    raise ValueError("SFT output changed an original chat or retained unmeasured/contaminated text")
                if not np.array_equal(encoded.input_ids, row["input_ids"]) or not np.array_equal(
                    encoded.assistant_masks, row["assistant_masks"]
                ):
                    raise ValueError("SFT tokens or assistant masks differ from the pinned tokenizer/template")
                db.execute("INSERT INTO selected VALUES (?,?)", (row["id"], encoded.encoding_sha256))
                training_digest.update(json.dumps([row["id"], encoded.encoding_sha256]).encode() + b"\n")
                count += 1
                tokens += len(encoded.input_ids)
                supervised += int(encoded.assistant_masks.sum())
                mixing.add(_conversation_measurement(row, encoded))
                if row["id"] in panel_id_set:
                    messages_by_id[row["id"]] = tuple(row["messages"])
            dropped, duplicate_dropped = _audit_dropped_rows(
                db, _stage_rows(plan, SftStage.CHAT, records[SftStage.CHAT]), root, template, chat_rows
            )
            if (
                count != output.rows
                or filtering.input_rows != inputs.rows
                or filtering.filtered_rows != dropped + duplicate_dropped
            ):
                raise ValueError("SFT preparation does not reconcile its complete population")
            matched_evals = _count_contaminated_by_eval(db, evals)
    content = _content_panels(curriculum, messages_by_id, population_size=count, qc_judge=qc_judge)
    return TrainingSummary(
        rows=count,
        chat_rows=chat_rows,
        dropped_rows=dropped,
        duplicate_dropped_rows=duplicate_dropped,
        matched_evals=matched_evals,
        training_tokens=tokens,
        supervised_tokens=supervised,
        mixing_stats=mixing.stats(rows=inputs.rows),
        content_panels=content,
        sha256=training_digest.hexdigest(),
    )


def qualify_sft_variant(
    plan: SftRegistrationPlan, output_path: str, *, qc_judge: SftQcJudge | None = None
) -> SftPreparationReceipt:
    """Check full input/output content, original chats, filtering, and actual masks.

    Run beside the data. Prepared Parquet retains canonical messages and their
    normalized-text ID beside input_ids/assistant_masks; it is the training input,
    not a sampled audit. No teacher calls, conversion or label backfill occur here.

    ``qc_judge`` is the pinned content reviewer; without one the receipt still
    records the deterministic PII scan and the seeded curriculum panel, and the
    content-QC record stays absent rather than blocking registration.
    """
    inputs, records = _load_completed_stages(plan)
    evals = _validate_evals(plan, records)
    filtering = PreparedSftData.model_validate(records[SftStage.FILTER].result)
    if filtering.input_manifest != plan.input_manifest or filtering.stage_files != plan.stage_files:
        raise ValueError("SFT measured selection differs from its pinned source manifests")
    if PreparedSftData.model_validate(records[SftStage.TRAINING].result) != filtering:
        raise ValueError("SFT training handoff differs from the measured selection")
    if filtering.input != plan.input or filtering.output_manifest != plan.output_manifest:
        raise ValueError("SFT filtering evidence belongs to another input or training selection")
    output = SftFileManifest.model_validate_json(read_pinned(plan.output_manifest))
    training = _audit_training(plan, inputs, records, output, filtering, evals, qc_judge)
    receipt = SftPreparationReceipt(
        input=plan.input,
        registry_source=plan.registry_source,
        implementation_sha256=qualification_implementation_sha256(),
        stages=plan.stages,
        status=DeconReceiptStatus.REMEDIATED if training.dropped_rows else DeconReceiptStatus.CLEAN,
        decontaminated_against=SftDecontaminationEvidence(
            **evals.coverage.model_dump(), matched_evals=training.matched_evals
        ),
        eval_manifests={key: value.manifest for key, value in plan.evals.items()},
        eval_policy_sha256=evals.policy_sha256,
        output_manifest=plan.output_manifest,
        tokenizer=plan.tokenizer,
        chat_template_sha256=plan.chat_template.sha256,
        input_rows=inputs.rows,
        training_rows=training.rows,
        dropped_rows=training.dropped_rows,
        duplicate_dropped_rows=training.duplicate_dropped_rows,
        chat_rows=training.chat_rows,
        normalization_counters=chat_source_data(records[SftStage.CHAT].result).counters,
        stage_files=plan.stage_files,
        training_tokens=training.training_tokens,
        supervised_tokens=training.supervised_tokens,
        mixing_stats=training.mixing_stats,
        pii_scan=training.content_panels.pii_scan,
        qc=training.content_panels.qc,
        curriculum_sample=training.content_panels.curriculum_sample,
        training_sha256=training.sha256,
        completed_at=datetime.now(UTC),
    )
    destination_path = StoragePath(output_path)
    if destination_path.exists():
        previous = SftPreparationReceipt.model_validate_json(destination_path.read_bytes())
        require_decontamination(previous, plan.input)
        if previous.model_dump(exclude=_REFRESHABLE_RECEIPT_FIELDS) != receipt.model_dump(
            exclude=_REFRESHABLE_RECEIPT_FIELDS
        ):
            raise ValueError("Existing SFT receipt belongs to different preparation evidence")
        if previous.model_dump(exclude={"completed_at"}) == receipt.model_dump(exclude={"completed_at"}):
            return previous
    destination_path.parent.mkdirs()
    with destination_path.open("wt") as destination:
        destination.write(receipt.model_dump_json(indent=2) + "\n")
    return receipt


class SftPreparationInput(SftRecord):
    source_id: str
    variant_id: str
    repository: str
    revision: str
    task_specs_sha256: str | None = None
    stage_paths: dict[SftStage, str]
    tokenizer: SftEvidenceReference
    chat_template: SftEvidenceReference


def pin_file(path: StoragePath) -> SftEvidenceReference:
    with path.open() as stream:
        return SftEvidenceReference(uri=str(path), sha256=hashlib.file_digest(stream, "sha256").hexdigest())


def dataset_digest(manifest: SftFileManifest, root: StoragePath) -> str:
    """A location-independent digest of a pinned file selection.

    Hashes each file's path relative to ``root`` with its content digest and the
    measured row count, so identical bytes at another storage prefix keep one
    variant identity. The manifest itself still pins absolute URIs.
    """
    entries = [(StoragePath(reference.uri).relative_to(root), reference.sha256) for reference in manifest.files]
    payload = json.dumps([sorted(entries), manifest.rows], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_file_manifest(path: StoragePath, files: list[StoragePath], rows: int) -> SftEvidenceReference:
    manifest = SftFileManifest(files=tuple(pin_file(file) for file in files), rows=rows)
    path.parent.mkdirs()
    path.write_text(manifest.model_dump_json(indent=2) + "\n")
    return pin_file(path)


@dataclass(frozen=True)
class PreparationFiles:
    download_rows: int
    download_digest: str
    input_manifest: SftEvidenceReference
    stage_manifests: dict[SftStage, SftEvidenceReference]
    stage_datasets: dict[SftStage, SftFileManifest]


def download_row_files(download: StoragePath) -> list[StoragePath]:
    """The row files a download holds, in a stable order."""
    return sorted(
        (
            file
            for file in (download / "**/*").glob()
            if any(file.name.endswith(suffix) for suffix in DOWNLOAD_SUFFIXES)
            and not any(segment.startswith(".") for segment in file.relative_to(download).split("/"))
        ),
        key=str,
    )


def _measure_preparation_files(config: SftPreparationInput, root: StoragePath) -> PreparationFiles:
    download = StoragePath(config.stage_paths[SftStage.DOWNLOAD])
    files = download_row_files(download)
    if not files:
        raise ValueError("The selected download has no supported dataset files")
    references = tuple(pin_file(file) for file in files)
    raw_count = count_download_rows(download, references, repository=config.repository, revision=config.revision)
    input_manifest = write_file_manifest(root / "input-manifest.json", files, raw_count)
    manifests = {}
    datasets_by_stage = {}
    for stage in (SftStage.CHAT, SftStage.NORMALIZE, SftStage.DECONTAM):
        record = ArtifactRecord.model_validate_json(
            (StoragePath(config.stage_paths[stage]) / RECORD_FILENAME).read_bytes()
        )
        result = _STAGE_READERS[stage](record.result)
        paths = sorted((StoragePath(result.main_output_dir) / _PARQUET_SHARDS).glob(), key=str)
        measured = 0
        for path in paths:
            with path.open() as stream:
                measured += pq.ParquetFile(stream).metadata.num_rows
        manifests[stage] = write_file_manifest(root / f"{stage.value}-files.json", paths, measured)
        datasets_by_stage[stage] = SftFileManifest.model_validate_json(read_pinned(manifests[stage]))
    dataset = SftFileManifest(files=references, rows=raw_count)
    return PreparationFiles(raw_count, dataset_digest(dataset, download), input_manifest, manifests, datasets_by_stage)


_TRAINING_EXTRA_FIELDS = (
    pa.field("normalized_id", pa.string(), nullable=False),
    pa.field("input_ids", pa.list_(pa.int64()), nullable=False),
    pa.field("assistant_masks", pa.list_(pa.int64()), nullable=False),
)


def training_schema(chat_schema: pa.Schema) -> pa.Schema:
    """Append the SFT preparation columns to a CHAT-stage Parquet schema."""
    overlap = {field.name for field in _TRAINING_EXTRA_FIELDS}.intersection(chat_schema.names)
    if overlap:
        raise ValueError(f"Chat stage schema collides with training columns: {sorted(overlap)}")
    return pa.schema([*chat_schema, *_TRAINING_EXTRA_FIELDS])


def _chat_stage_training_schema(chat_files: tuple[SftEvidenceReference, ...]) -> pa.Schema:
    if not chat_files:
        raise ValueError("SFT preparation has no chat parquet shards")
    shard_schemas = []
    for reference in chat_files:
        with StoragePath(reference.uri).open() as stream:
            shard_schemas.append(pq.ParquetFile(stream).schema_arrow)
    return training_schema(pa.unify_schemas(shard_schemas, promote_options="permissive"))


def _append_training_batch(
    writer: pq.ParquetWriter | None, stream: BinaryIO, rows: list[dict], schema: pa.Schema
) -> pq.ParquetWriter:
    table = pa.Table.from_pylist(rows, schema=schema)
    if writer is None:
        writer = pq.ParquetWriter(stream, schema)
    writer.write_table(table)
    rows.clear()
    return writer


def _clean_chat_rows(db: sqlite3.Connection, chat_files: tuple[SftEvidenceReference, ...]) -> Iterator[dict[str, Any]]:
    """The chat rows a decontamination mark keeps, which are the rows a preparation encodes."""
    for row in _rows(chat_files):
        mark = db.execute("SELECT contaminated FROM texts JOIN marks USING(id) WHERE chat_id=?", (row["id"],)).fetchone()
        if mark is None:
            continue
        if mark[0] is None:
            raise ValueError("SFT preparation has a missing decontamination mark")
        if not mark[0]:
            yield row


def _write_selected_training(
    config: SftPreparationInput, datasets_by_stage: dict[SftStage, SftFileManifest], destination: StoragePath
) -> int:
    template = read_pinned(config.chat_template).decode()
    tokenizer = SftFileManifest.model_validate_json(read_pinned(config.tokenizer))
    schema = _chat_stage_training_schema(datasets_by_stage[SftStage.CHAT].files)
    selected_count = 0
    with tempfile.TemporaryDirectory(prefix="datakit-sft-prepare-") as temporary:
        local = Path(temporary)
        _stage_tokenizer(local, tokenizer)
        with sqlite3.connect(local / "selection.sqlite") as db, destination.open("wb") as stream:
            db.execute("CREATE TABLE texts(id TEXT PRIMARY KEY, chat_id TEXT UNIQUE)")
            db.execute("CREATE TABLE marks(id TEXT PRIMARY KEY, contaminated INTEGER)")
            db.execute("CREATE TABLE encodings(digest TEXT PRIMARY KEY)")
            for row in _rows(datasets_by_stage[SftStage.NORMALIZE].files):
                db.execute("INSERT INTO texts VALUES (?,?)", (row["id"], row["source_id"]))
            db.executemany(
                "INSERT INTO marks VALUES (?,?)",
                map(_contamination_mark, _rows(datasets_by_stage[SftStage.DECONTAM].files)),
            )
            writer = None
            batch = []
            try:
                for row, encoded in encode_rows(
                    _clean_chat_rows(db, datasets_by_stage[SftStage.CHAT].files),
                    tokenizer_dir=str(local),
                    template=template,
                    population=datasets_by_stage[SftStage.CHAT].rows,
                ):
                    normalized_id = db.execute("SELECT id FROM texts WHERE chat_id=?", (row["id"],)).fetchone()[0]
                    if db.execute("SELECT 1 FROM encodings WHERE digest=?", (encoded.encoding_sha256,)).fetchone():
                        continue
                    db.execute("INSERT INTO encodings VALUES (?)", (encoded.encoding_sha256,))
                    batch.append(
                        {
                            **row,
                            "normalized_id": normalized_id,
                            "input_ids": encoded.input_ids.tolist(),
                            "assistant_masks": encoded.assistant_masks.tolist(),
                        }
                    )
                    selected_count += 1
                    if len(batch) == 256:
                        writer = _append_training_batch(writer, stream, batch, schema)
                if batch:
                    writer = _append_training_batch(writer, stream, batch, schema)
            finally:
                if writer is not None:
                    writer.close()
    if selected_count == 0:
        raise ValueError("SFT preparation retained no trainable conversations")
    return selected_count


def prepare_sft_training(config: SftPreparationInput, output_path: str) -> PreparedSftData:
    """Apply measured decontamination and exact token/mask dedup to full chats."""
    root = StoragePath(output_path)
    root.mkdirs()
    files = _measure_preparation_files(config, root)
    identity = DatasetVariantInput(
        source_id=config.source_id,
        variant_id=config.variant_id,
        repository=config.repository,
        revision=config.revision,
        data_sha256=files.download_digest,
        task_specs_sha256=config.task_specs_sha256,
    )
    destination = root / "training.parquet"
    selected_count = _write_selected_training(config, files.stage_datasets, destination)
    output_manifest = write_file_manifest(root / TRAINING_MANIFEST_FILENAME, [destination], selected_count)
    return PreparedSftData(
        input=identity,
        output_manifest=output_manifest,
        input_rows=files.download_rows,
        filtered_rows=files.stage_datasets[SftStage.CHAT].rows - selected_count,
        input_manifest=files.input_manifest,
        stage_files=files.stage_manifests,
    )
