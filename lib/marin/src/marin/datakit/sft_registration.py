# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare and verify completed Datakit artifacts before issuing SFT qualification."""

import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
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
    SFT_NGRAM_LENGTH,
    DatasetVariantInput,
    SftDecontaminationEvidence,
    SftEvalCoverage,
    SftEvalFamily,
    SftEvidenceReference,
    SftPreparationReceipt,
    SftRecord,
    SftStage,
    require_decontamination,
)
from levanter.data.text.formats import ChatProcessor
from levanter.tokenizers import load_tokenizer
from openai_harmony import Message
from pydantic import Field
from rigging.filesystem.step_status import STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath
from zephyr.readers import SUPPORTED_EXTENSIONS, load_file

from marin.datakit.chat_normalize import (
    ChatSourceData,
    validate_chat_messages,
    validate_tool_definitions,
)
from marin.datakit.chat_render import to_template_messages
from marin.datakit.decon import (
    DeconAttributes,
    EvalBloom,
    NGramConfig,
    _eval_record_id,
    _validate_best_effort_eval_manifest,
    _validate_required_eval_manifest,
)
from marin.datakit.low_value.model import read_pinned_bytes
from marin.datakit.normalize import NormalizedData
from marin.execution.artifact import ARTIFACT_LOAD_CONTEXT_KEY, RECORD_FILENAME, ArtifactRecord
from marin.execution.step_status import StatusFile

SFT_MIN_MATCHED_FEATURES = 2
TRAINING_MANIFEST_FILENAME = "training-manifest.json"
DOWNLOAD_SUFFIXES = SUPPORTED_EXTENSIONS
_PARQUET_SHARDS = "*.parquet"
_MATCHING_POLICY_FIELDS = (
    "text_field",
    "ngram_length",
    "overlap_threshold",
    "min_matched_features",
    "paragraph_delimiter",
    "feature_filter_version",
)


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
class TrainingSummary:
    rows: int
    chat_rows: int
    dropped_rows: int
    duplicate_dropped_rows: int
    matched_evals: dict[str, int]
    training_tokens: int
    supervised_tokens: int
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
    index_uri: str
    benchmark_artifacts: tuple[tuple[str, str], ...]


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


def _stage_rows(
    plan: SftRegistrationPlan,
    stage: SftStage,
    record: ArtifactRecord,
    schema: type[ChatSourceData] | type[NormalizedData] | type[DeconAttributes],
) -> Iterator[dict[str, Any]]:
    value = schema.model_validate(record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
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


def _validate_bloom_config(
    evals: dict[SftEvalFamily, SftEvalRequirement], config: dict[str, Any], mark_config: dict[str, Any]
) -> NGramConfig:
    if evals.keys() != REQUIRED_SFT_EVAL_FAMILIES:
        raise ValueError("SFT qualification requires every mandatory eval family")
    if config.get("exclude_eval_dirs"):
        raise ValueError("SFT Bloom cannot exclude directories from the eval manifests")
    if any(key not in config or mark_config.get(key) != config[key] for key in _MATCHING_POLICY_FIELDS):
        raise ValueError("SFT decontamination marks and Bloom use different matching policies")
    aa = evals[SftEvalFamily.AA]
    uncheatable = evals[SftEvalFamily.UNCHEATABLE]
    lmh = evals[SftEvalFamily.LM_EVAL]
    required = sorted([sorted(aa.names), sorted(uncheatable.names)])
    if config.get("ngram_length") != SFT_NGRAM_LENGTH or config.get("required_eval_suites") != required:
        raise ValueError("SFT Bloom does not bind the required suites and thirteen-word policy")
    if not config.get("required_eval_corpus_version") == aa.version == uncheatable.version == lmh.version:
        raise ValueError("SFT Bloom uses another eval corpus")
    if dict(config.get("best_effort_required_tasks", [])) != lmh.required_tasks or not lmh.required_tasks:
        raise ValueError("SFT Bloom lacks required lm-eval leaf-task coverage")
    supplement = evals[SftEvalFamily.ATLAS_REFERENCES]
    expected = [supplement.manifest.uri, supplement.version, list(supplement.names), supplement.source_catalog_sha256]
    if (
        config.get("additional_required_eval_manifests") != [expected]
        or config.get("best_effort_eval_corpus_version") != lmh.version
    ):
        raise ValueError("SFT Bloom does not bind the pinned reference supplement and lm-eval version")
    return NGramConfig(
        ngram_length=config["ngram_length"],
        overlap_threshold=float(config["overlap_threshold"]),
        min_matched_features=int(config["min_matched_features"]),
        paragraph_delimiter=str(config["paragraph_delimiter"]),
    )


def _validate_evals(plan: SftRegistrationPlan, bloom: ArtifactRecord, marks: ArtifactRecord) -> ValidatedSftEvals:
    """Return the validated corpus coverage and its evidence-and-policy digest."""
    evidence = EvalBloom.model_validate(bloom.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    if evidence.n_eval_records <= 0:
        raise ValueError("SFT Bloom has no measured eval records")
    mark_evidence = DeconAttributes.model_validate(marks.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
    if mark_evidence.eval_hash_index_path != evidence.eval_hash_index_path:
        raise ValueError("SFT decontamination marks and Bloom use different eval hash indexes")
    config = bloom.config or {}
    ngram = _validate_bloom_config(plan.evals, config, marks.config or {})
    aa = plan.evals[SftEvalFamily.AA]
    uncheatable = plan.evals[SftEvalFamily.UNCHEATABLE]
    lmh = plan.evals[SftEvalFamily.LM_EVAL]
    supplement = plan.evals[SftEvalFamily.ATLAS_REFERENCES]
    benchmark_artifacts = []
    for requirement in (aa, uncheatable, supplement):
        manifest = json.loads(read_pinned(requirement.manifest))
        paths = _validate_required_eval_manifest(
            requirement.manifest.uri,
            manifest,
            requirement.version,
            requirement.names,
            text_field=str(config["text_field"]),
            ngram=ngram,
            expected_source_catalog_sha256=requirement.source_catalog_sha256,
        )
        benchmark_artifacts.extend(zip((entry["name"] for entry in manifest["benchmarks"]), paths, strict=True))
    lmh_manifest = json.loads(read_pinned(lmh.manifest))
    paths = _validate_best_effort_eval_manifest(lmh.manifest.uri, lmh_manifest, lmh.version, lmh.required_tasks)
    benchmark_artifacts.extend(zip((entry["task"] for entry in lmh_manifest["artifacts"]), paths, strict=True))
    coverage = SftEvalCoverage(
        eval_corpus_version=aa.version,
        ngram_length=ngram.ngram_length,
        min_matched_features=ngram.min_matched_features,
        eval_bloom_uri=evidence.bloom_path,
        aa=tuple(sorted(aa.names)),
        lm_eval=tuple(sorted(lmh_manifest["included_leaf_tasks"])),
        uncheatable=tuple(sorted(uncheatable.names)),
        atlas_references=tuple(sorted(supplement.names)),
    )
    policy_sha256 = hashlib.sha256(
        json.dumps(
            {
                "evals": {k: v.model_dump(mode="json") for k, v in plan.evals.items()},
                "matching_policy": {key: config[key] for key in _MATCHING_POLICY_FIELDS},
                "bloom": plan.stages[SftStage.EVAL_BLOOM].model_dump(mode="json"),
                "decontamination": plan.stages[SftStage.DECONTAM].model_dump(mode="json"),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return ValidatedSftEvals(coverage, policy_sha256, evidence.eval_hash_index_path, tuple(benchmark_artifacts))


def count_download_rows(files: tuple[SftEvidenceReference, ...]) -> int:
    total = 0
    for reference in files:
        _verify_file(reference)
        path = StoragePath(reference.uri)
        if path.name.endswith(".parquet"):
            with path.open() as stream:
                total += pq.ParquetFile(stream).metadata.num_rows
        else:
            with closing(load_file(reference.uri)) as reader:
                total += sum(1 for _ in reader)
    return total


def _load_completed_stages(plan: SftRegistrationPlan) -> tuple[SftFileManifest, dict[SftStage, ArtifactRecord]]:
    if set(plan.stages) != set(SftStage):
        raise ValueError("SFT qualification requires all completed Datakit stages")
    inputs = SftFileManifest.model_validate_json(read_pinned(plan.input_manifest))
    if count_download_rows(inputs.files) != inputs.rows:
        raise ValueError("SFT input manifest row count differs from its files")
    if plan.stage_files.keys() != SFT_FILE_STAGES:
        raise ValueError("SFT preparation requires content-pinned stage manifests")
    records = {stage: ArtifactRecord.model_validate_json(read_pinned(ref)) for stage, ref in plan.stages.items()}
    for stage, record in records.items():
        if plan.stages[stage].uri != str(StoragePath(record.output_path) / RECORD_FILENAME):
            raise ValueError("SFT stage record does not identify its pinned output")
        if not record.name or StatusFile(record.output_path, worker_id="sft-registration").status != STATUS_SUCCESS:
            raise ValueError("SFT qualification refuses incomplete stage records")
    download = records[SftStage.DOWNLOAD]
    download_config = download.config or {}
    if (download_config.get("hf_dataset_id"), download_config.get("revision")) != (
        plan.input.repository,
        plan.input.revision,
    ):
        raise ValueError("SFT download does not match the selected repository and revision")
    for reference in inputs.files:
        location = StoragePath(reference.uri)
        if any(segment in {".", ".."} for segment in location.segments):
            raise ValueError("SFT input file has an ambiguous storage path")
        if not location.relative_to(StoragePath(download.output_path)):
            raise ValueError("SFT input files are outside the pinned download")
    if dataset_digest(inputs, StoragePath(download.output_path)) != plan.input.data_sha256:
        raise ValueError("SFT input manifest does not match the dataset variant")
    pending = [records[SftStage.TRAINING].output_path]
    ancestors = set()
    while pending:
        path = pending.pop()
        if path in ancestors:
            continue
        ancestors.add(path)
        artifact_path = StoragePath(path) / RECORD_FILENAME
        pinned = next((ref for ref in plan.stages.values() if StoragePath(ref.uri) == artifact_path), None)
        raw = read_pinned(pinned) if pinned is not None else artifact_path.read_bytes()
        record = ArtifactRecord.model_validate_json(raw)
        if record.output_path != path or StatusFile(path, worker_id="sft-registration").status != STATUS_SUCCESS:
            raise ValueError("SFT lineage contains an incomplete upstream stage")
        pending.extend(record.dep_paths)
    if any(record.output_path not in ancestors for record in records.values()):
        raise ValueError("SFT preparation does not descend from every required stage")
    return inputs, records


def _load_processor(root: Path, files: SftFileManifest, template: str) -> ChatProcessor:
    for reference in files.files:
        name = StoragePath(reference.uri).name
        if not name.startswith(("tokenizer", "special_tokens", "added_tokens", "vocab", "merges", "chat_template")):
            raise ValueError("SFT tokenizer manifest contains a non-tokenizer file")
        (root / name).write_bytes(read_pinned(reference))
    return ChatProcessor(load_tokenizer(str(root)), chat_template=template)


def _contamination_mark(row: dict[str, Any]) -> tuple[str, bool]:
    if not isinstance(row["contaminated"], bool):
        raise ValueError("SFT decontamination contains an unmeasured row")
    return row["id"], row["contaminated"]


def _benchmarks_by_eval_id(artifacts: tuple[tuple[str, str], ...]) -> dict[str, set[str]]:
    benchmarks: dict[str, set[str]] = {}
    for name, path in artifacts:
        with StoragePath(path).open("rb") as stream:
            parquet = pq.ParquetFile(stream)
            if "id" in parquet.schema_arrow.names:
                ids = (value for batch in parquet.iter_batches(columns=["id"]) for value in batch["id"].to_pylist())
            else:
                ids = (None for _ in range(parquet.metadata.num_rows))
            for index, value in enumerate(ids):
                eval_id = _eval_record_id(value, path, index)
                benchmarks.setdefault(eval_id, set()).add(name)
    return benchmarks


def _count_contaminated_by_eval(db: sqlite3.Connection, evals: ValidatedSftEvals) -> dict[str, int]:
    hashes = {int.from_bytes(key, "big"): key for (key,) in db.execute("SELECT DISTINCT hash FROM hits")}
    if not hashes:
        return {}
    benchmarks = _benchmarks_by_eval_id(evals.benchmark_artifacts)
    db.execute("CREATE TABLE eval_matches (hash BLOB, benchmark TEXT, PRIMARY KEY (hash, benchmark))")
    for row in _parquet_rows([StoragePath(evals.index_uri)]):
        if (key := hashes.get(row["hash"])) is None:
            continue
        names = benchmarks.get(row["eval_id"], set())
        if len(names) != 1:
            raise ValueError("SFT Bloom index match does not identify one covered benchmark")
        db.execute("INSERT OR IGNORE INTO eval_matches VALUES (?, ?)", (key, next(iter(names))))
    return dict(
        db.execute(
            "SELECT benchmark, COUNT(DISTINCT chat_id) FROM eval_matches "
            "JOIN hits USING(hash) JOIN text ON text.id = hits.id JOIN chat ON chat.id = text.chat_id "
            "GROUP BY benchmark ORDER BY benchmark"
        )
    )


def _audit_dropped_rows(
    db: sqlite3.Connection, rows: Iterable[dict[str, Any]], processor: ChatProcessor, template: str
) -> tuple[int, int]:
    dropped = duplicate_dropped = 0
    for row in rows:
        if db.execute("SELECT 1 FROM selected WHERE id=?", (row["id"],)).fetchone():
            continue
        contaminated = db.execute(
            "SELECT 1 FROM text JOIN marks USING(id) WHERE chat_id=? AND contaminated=1", (row["id"],)
        ).fetchone()
        if contaminated:
            dropped += 1
            continue
        encoded = _encode_chat(row, processor, template)
        if not db.execute("SELECT 1 FROM selected WHERE encoding_sha=?", (encoded.encoding_sha256,)).fetchone():
            raise ValueError("SFT filtering discarded a distinct clean conversation")
        duplicate_dropped += 1
    return dropped, duplicate_dropped


def _audit_training(
    plan: SftRegistrationPlan,
    inputs: SftFileManifest,
    records: dict[SftStage, ArtifactRecord],
    output: SftFileManifest,
    filtering: PreparedSftData,
    evals: ValidatedSftEvals,
) -> TrainingSummary:
    template = read_pinned(plan.chat_template).decode("utf-8")
    tokenizer_files = SftFileManifest.model_validate_json(read_pinned(plan.tokenizer))
    count = tokens = supervised = 0
    training_digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(prefix="datakit-sft-registration-") as temporary:
        root = Path(temporary)
        processor = _load_processor(root, tokenizer_files, template)
        with sqlite3.connect(root / "selection.sqlite") as db:
            db.execute("CREATE TABLE chat (id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
            db.execute("CREATE TABLE text (id TEXT PRIMARY KEY, chat_id TEXT NOT NULL UNIQUE)")
            db.execute("CREATE TABLE marks (id TEXT PRIMARY KEY, contaminated INTEGER NOT NULL)")
            db.execute("CREATE TABLE hits (id TEXT, hash BLOB)")
            db.execute("CREATE TABLE selected (id TEXT PRIMARY KEY, encoding_sha TEXT UNIQUE NOT NULL)")
            for row in _stage_rows(plan, SftStage.CHAT, records[SftStage.CHAT], ChatSourceData):
                db.execute("INSERT INTO chat VALUES (?,?)", (row["id"], _chat_digest(row)))
            chat_rows = db.execute("SELECT COUNT(*) FROM chat").fetchone()[0]
            for row in _stage_rows(plan, SftStage.NORMALIZE, records[SftStage.NORMALIZE], NormalizedData):
                db.execute("INSERT INTO text VALUES (?,?)", (row["id"], row["source_id"]))
            for row in _stage_rows(plan, SftStage.DECONTAM, records[SftStage.DECONTAM], DeconAttributes):
                row_id, contaminated = _contamination_mark(row)
                db.execute("INSERT INTO marks VALUES (?,?)", (row_id, contaminated))
                if contaminated:
                    db.executemany(
                        "INSERT INTO hits VALUES (?,?)",
                        ((row_id, feature.to_bytes(8, "big")) for feature in row["matched_hashes"]),
                    )
            if db.execute("SELECT COUNT(*) FROM text LEFT JOIN marks USING(id) WHERE marks.id IS NULL").fetchone() != (
                0,
            ) or db.execute("SELECT COUNT(*) FROM marks LEFT JOIN text USING(id) WHERE text.id IS NULL").fetchone() != (
                0,
            ):
                raise ValueError("SFT decontamination does not cover the complete normalized population")
            for row in _rows(output.files):
                original = db.execute("SELECT digest FROM chat WHERE id=?", (row["id"],)).fetchone()
                mark = db.execute(
                    "SELECT text.chat_id,marks.contaminated FROM text JOIN marks USING(id) WHERE id=?",
                    (row["normalized_id"],),
                ).fetchone()
                if original != (_chat_digest(row),) or mark != (row["id"], 0):
                    raise ValueError("SFT output changed an original chat or retained unmeasured/contaminated text")
                encoded = _encode_chat(row, processor, template)
                if not np.array_equal(encoded.input_ids, row["input_ids"]) or not np.array_equal(
                    encoded.assistant_masks, row["assistant_masks"]
                ):
                    raise ValueError("SFT tokens or assistant masks differ from the pinned tokenizer/template")
                db.execute("INSERT INTO selected VALUES (?,?)", (row["id"], encoded.encoding_sha256))
                training_digest.update(json.dumps([row["id"], encoded.encoding_sha256]).encode() + b"\n")
                count += 1
                tokens += len(encoded.input_ids)
                supervised += int(encoded.assistant_masks.sum())
            dropped, duplicate_dropped = _audit_dropped_rows(
                db, _stage_rows(plan, SftStage.CHAT, records[SftStage.CHAT], ChatSourceData), processor, template
            )
            if (
                count != output.rows
                or filtering.input_rows != inputs.rows
                or filtering.filtered_rows != dropped + duplicate_dropped
            ):
                raise ValueError("SFT preparation does not reconcile its complete population")
            matched_evals = _count_contaminated_by_eval(db, evals)
    return TrainingSummary(
        rows=count,
        chat_rows=chat_rows,
        dropped_rows=dropped,
        duplicate_dropped_rows=duplicate_dropped,
        matched_evals=matched_evals,
        training_tokens=tokens,
        supervised_tokens=supervised,
        sha256=training_digest.hexdigest(),
    )


def qualify_sft_variant(plan: SftRegistrationPlan, output_path: str) -> SftPreparationReceipt:
    """Check full input/output content, original chats, filtering, and actual masks.

    Run beside the data. Prepared Parquet retains canonical messages and their
    normalized-text ID beside input_ids/assistant_masks; it is the training input,
    not a sampled audit. No teacher calls, conversion or label backfill occur here.
    """
    inputs, records = _load_completed_stages(plan)
    evals = _validate_evals(plan, records[SftStage.EVAL_BLOOM], records[SftStage.DECONTAM])
    filtering = PreparedSftData.model_validate(records[SftStage.FILTER].result)
    if filtering.input_manifest != plan.input_manifest or filtering.stage_files != plan.stage_files:
        raise ValueError("SFT measured selection differs from its pinned source manifests")
    if PreparedSftData.model_validate(records[SftStage.TRAINING].result) != filtering:
        raise ValueError("SFT training handoff differs from the measured selection")
    if filtering.input != plan.input or filtering.output_manifest != plan.output_manifest:
        raise ValueError("SFT filtering evidence belongs to another input or training selection")
    output = SftFileManifest.model_validate_json(read_pinned(plan.output_manifest))
    training = _audit_training(plan, inputs, records, output, filtering, evals)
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
        normalization_counters=ChatSourceData.model_validate(
            records[SftStage.CHAT].result, context={ARTIFACT_LOAD_CONTEXT_KEY: True}
        ).counters,
        stage_files=plan.stage_files,
        training_tokens=training.training_tokens,
        supervised_tokens=training.supervised_tokens,
        training_sha256=training.sha256,
        completed_at=datetime.now(UTC),
    )
    destination_path = StoragePath(output_path)
    if destination_path.exists():
        previous = SftPreparationReceipt.model_validate_json(destination_path.read_bytes())
        require_decontamination(previous, plan.input)
        if previous.model_dump(exclude={"completed_at"}) != receipt.model_dump(exclude={"completed_at"}):
            raise ValueError("Existing SFT receipt belongs to different preparation evidence")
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


def _measure_preparation_files(config: SftPreparationInput, root: StoragePath) -> PreparationFiles:
    download = StoragePath(config.stage_paths[SftStage.DOWNLOAD])
    files = [
        file
        for file in (download / "**/*").glob()
        if any(file.name.endswith(suffix) for suffix in DOWNLOAD_SUFFIXES)
        and not any(segment.startswith(".") for segment in file.relative_to(download).split("/"))
    ]
    if not files:
        raise ValueError("The selected download has no supported dataset files")
    references = tuple(pin_file(file) for file in sorted(files, key=str))
    raw_count = count_download_rows(references)
    input_manifest = write_file_manifest(root / "input-manifest.json", sorted(files, key=str), raw_count)
    schemas = {SftStage.CHAT: ChatSourceData, SftStage.NORMALIZE: NormalizedData, SftStage.DECONTAM: DeconAttributes}
    manifests = {}
    datasets_by_stage = {}
    for stage, schema in schemas.items():
        record = ArtifactRecord.model_validate_json(
            (StoragePath(config.stage_paths[stage]) / RECORD_FILENAME).read_bytes()
        )
        result = schema.model_validate(record.result, context={ARTIFACT_LOAD_CONTEXT_KEY: True})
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


def _write_selected_training(
    config: SftPreparationInput, datasets_by_stage: dict[SftStage, SftFileManifest], destination: StoragePath
) -> int:
    template = read_pinned(config.chat_template).decode()
    tokenizer = SftFileManifest.model_validate_json(read_pinned(config.tokenizer))
    schema = _chat_stage_training_schema(datasets_by_stage[SftStage.CHAT].files)
    selected_count = 0
    with tempfile.TemporaryDirectory(prefix="datakit-sft-prepare-") as temporary:
        local = Path(temporary)
        processor = _load_processor(local, tokenizer, template)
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
                for row in _rows(datasets_by_stage[SftStage.CHAT].files):
                    mark = db.execute(
                        "SELECT texts.id,marks.contaminated FROM texts LEFT JOIN marks USING(id) WHERE chat_id=?",
                        (row["id"],),
                    ).fetchone()
                    if mark is None:
                        continue
                    if mark[1] is None:
                        raise ValueError("SFT preparation has a missing decontamination mark")
                    if mark[1]:
                        continue
                    encoded = _encode_chat(row, processor, template)
                    if db.execute("SELECT 1 FROM encodings WHERE digest=?", (encoded.encoding_sha256,)).fetchone():
                        continue
                    db.execute("INSERT INTO encodings VALUES (?)", (encoded.encoding_sha256,))
                    batch.append(
                        {
                            **row,
                            "normalized_id": mark[0],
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
