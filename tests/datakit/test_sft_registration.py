# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from finestore.rl.curation import DeconReceiptStatus, Verdict
from finestore.sft import (
    REQUIRED_SFT_EVAL_FAMILIES,
    DatasetVariantInput,
    SftEvalFamily,
    SftEvidenceReference,
    SftPreparationReceipt,
    SftStage,
)
from finestore.sft_qc import SftConversation, SftPiiHit, SftPiiKind, SftPiiScan
from marin.datakit import sft_registration
from marin.datakit.chat_normalize import CHAT_SCHEMA, ChatChannel, _normalize_chat_record
from marin.datakit.chat_render import render_chat_record
from marin.datakit.normalize import _make_normalize_fn
from marin.datakit.sft_qc import SFT_QC_JUDGE_MODEL, SFT_QC_JUDGE_SPEC_ID, SftQcJudgment, require_published_sft_qc
from marin.datakit.sft_registration import (
    SftEvalRequirement,
    SftFileManifest,
    SftPreparationInput,
    SftRegistrationPlan,
    _stage_tokenizer,
    _validate_evals,
    dataset_digest,
    download_row_files,
    encode_rows,
    prepare_sft_training,
    qualify_sft_variant,
    training_schema,
)
from marin.execution.artifact import ArtifactRecord
from marin.execution.step_status import StatusFile
from openai_harmony import Message, Role
from rigging.filesystem.step_status import STATUS_FAILED, STATUS_SUCCESS
from rigging.filesystem.storage_path import StoragePath
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.normalizers import Lowercase
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from experiments.datakit.decontam import items as decontam_items
from experiments.datakit.decontam import prepare_eval_corpus


def pin(path: Path) -> SftEvidenceReference:
    return SftEvidenceReference(uri=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def json_file(path: Path, value) -> SftEvidenceReference:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")
    return pin(path)


def parquet(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> SftEvidenceReference:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)
    return pin(path)


def artifact(path: Path, value: dict | None, deps=(), config=None) -> SftEvidenceReference:
    record = ArtifactRecord(
        name=path.name, output_path=str(path), dep_paths=[str(dep) for dep in deps], result=value, config=config
    )
    StatusFile(str(path), worker_id="test").write_status(STATUS_SUCCESS)
    return json_file(path / ".artifact.json", record.model_dump(mode="json"))


def _repin_stage_evidence(
    plan: SftRegistrationPlan, root: Path, *, marks_path: Path | None = None
) -> SftRegistrationPlan:
    stage_files = dict(plan.stage_files)
    if marks_path is not None:
        stage_files[SftStage.DECONTAM] = json_file(
            root / "new-marks-manifest.json",
            {"files": [pin(marks_path).model_dump()], "rows": 3},
        )
    stages = dict(plan.stages)
    filter_record = json.loads(Path(stages[SftStage.FILTER].uri).read_text())
    filter_record["result"]["output_manifest"] = plan.output_manifest.model_dump(mode="json")
    filter_record["result"]["stage_files"] = {
        stage.value: ref.model_dump(mode="json") for stage, ref in stage_files.items()
    }
    stages[SftStage.FILTER] = json_file(Path(stages[SftStage.FILTER].uri), filter_record)
    training_record = json.loads(Path(stages[SftStage.TRAINING].uri).read_text())
    training_record["result"] = filter_record["result"]
    stages[SftStage.TRAINING] = json_file(Path(stages[SftStage.TRAINING].uri), training_record)
    return plan.model_copy(update={"stage_files": stage_files, "stages": stages})


def _tokenizer_fixture(tmp_path: Path) -> tuple[SftEvidenceReference, SftEvidenceReference]:
    token_dir = tmp_path / "tokenizer"
    backend = Tokenizer(
        WordLevel({"[UNK]": 0, "question": 1, "answer": 2, "different": 3, "excluded": 4}, unk_token="[UNK]")
    )
    backend.normalizer = Lowercase()
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.save_pretrained(token_dir)
    template_path = tmp_path / "template.jinja"
    template_path.write_text(
        "{% for message in messages %}{% if message['role'] == 'assistant' %}"
        "{% generation %}{{message['content']}}{% endgeneration %}"
        "{% else %}{{message['content']}} {% endif %}{% endfor %}"
    )
    template = pin(template_path)
    tokenizer_manifest = json_file(
        tmp_path / "tokenizer.json", {"files": [pin(f).model_dump() for f in sorted(token_dir.iterdir())], "rows": 0}
    )
    return tokenizer_manifest, template


def _eval_fixtures(tmp_path: Path) -> dict:
    evals = {}
    for family in sorted(REQUIRED_SFT_EVAL_FAMILIES):
        root = tmp_path / "evals" / family
        data = parquet(root / "data.parquet", [{"id": f"{family}-1", "text": "one two three four five six seven"}])
        if family == "lm_eval":
            parquet(root / "optional.parquet", [{"id": "optional", "text": "another eval with at least thirteen words"}])
            manifest = json_file(
                root / "manifest.json",
                {
                    "corpus_version": "fixture-v1",
                    "required": False,
                    "status": "complete",
                    "included_leaf_tasks": ["optional", "core"],
                    "required_tasks": {"core": ["core"]},
                    "artifacts": [
                        {"task": "core", "artifact": "data.parquet", "records": 1},
                        {"task": "optional", "artifact": "optional.parquet", "records": 1},
                    ],
                },
            )
            evals[family] = SftEvalRequirement(manifest=manifest, version="fixture-v1", required_tasks={"core": 1})
        else:
            manifest = json_file(
                root / "manifest.json",
                {
                    "corpus_version": "fixture-v1",
                    "required": True,
                    "status": "complete",
                    "benchmarks": [
                        {"name": family, "artifact": "data.parquet", "expected_records": 1, "sha256": data.sha256}
                    ],
                },
            )
            evals[family] = SftEvalRequirement(manifest=manifest, version="fixture-v1", names=(family,))
    return evals


@dataclass(frozen=True)
class RegistrationFixture:
    plan: SftRegistrationPlan
    root: Path
    training_row: dict


class _GoodJudge:
    """The pinned reviewer answering ``good`` for every conversation."""

    @property
    def model_id(self) -> str:
        return SFT_QC_JUDGE_MODEL

    @property
    def judge_spec_id(self) -> str:
        return SFT_QC_JUDGE_SPEC_ID

    def review(self, conversation: SftConversation) -> SftQcJudgment:
        return SftQcJudgment(verdict=Verdict.GOOD, note="coherent and complete")


@pytest.fixture(params=["parquet", "jsonl"])
def registration(tmp_path, request):
    conversations = [("Question", "Answer"), ("Different", "Excluded"), ("QUESTION", "Answer")]
    raw = parquet(
        tmp_path / "download/data.parquet",
        [{"prompt": question, "answer": answer} for question, answer in conversations],
    )
    if request.param == "jsonl":
        path = tmp_path / "download/data.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in pq.read_table(raw.uri).to_pylist()) + "\n")
        Path(raw.uri).unlink()
        raw = pin(path)
    input_manifest = json_file(tmp_path / "input.json", {"files": [raw.model_dump()], "rows": 3})
    identity = DatasetVariantInput(
        source_id="Fixture:source",
        variant_id="chat-v1",
        repository="fixture/source",
        revision="a" * 40,
        data_sha256=dataset_digest(SftFileManifest(files=(raw,), rows=3), StoragePath(str(tmp_path / "download"))),
        task_specs_sha256="b" * 64,
    )
    chats = []
    for question, answer in conversations:
        messages = [
            Message.from_role_and_content(Role.USER, question),
            Message.from_role_and_content(Role.ASSISTANT, answer).with_channel(ChatChannel.FINAL),
        ]
        chats.append(_normalize_chat_record({"messages": [m.to_dict() for m in messages]}, "messages", "id"))
    parquet(tmp_path / "chat/outputs/main/part-000.parquet", chats, schema=CHAT_SCHEMA)
    normalized = [_make_normalize_fn("text", "id")(render_chat_record(row)) for row in chats]
    parquet(tmp_path / "normalize/outputs/main/part-000.parquet", normalized)
    parquet(
        tmp_path / "decontam/outputs/main/part-000.parquet",
        [
            {
                "id": row["id"],
                "partition_id": 0,
                "contaminated": index == 1,
                "max_score": 0.9 if index == 1 else 0.0,
                "matched_items": ["aa-1", "core-1"] if index == 1 else [],
            }
            for index, row in enumerate(normalized)
        ],
    )
    prepared = {**chats[0], "normalized_id": normalized[0]["id"], "input_ids": [1, 2], "assistant_masks": [0, 1]}
    training_file = parquet(tmp_path / "training/part-000.parquet", [prepared], schema=training_schema(CHAT_SCHEMA))
    output = json_file(tmp_path / "output.json", {"files": [training_file.model_dump()], "rows": 1})
    tokenizer_manifest, template = _tokenizer_fixture(tmp_path)
    evals = _eval_fixtures(tmp_path)
    paths = {stage: tmp_path / stage.name.lower() for stage in SftStage}
    paths[SftStage.CHAT] = tmp_path / "chat"
    paths[SftStage.NORMALIZE] = tmp_path / "normalize"
    paths[SftStage.DECONTAM] = tmp_path / "decontam"
    paths[SftStage.TRAINING] = tmp_path / "training"
    items_dir = paths[SftStage.EVAL_ITEMS] / "items"
    for benchmark in ("aa", "uncheatable", "atlas_references", "core"):
        parquet(items_dir / f"{benchmark}.parquet", [{"id": f"{benchmark}-1", "eval": benchmark}])
    keys_file = parquet(paths[SftStage.DECON_KEYS] / "keys.parquet", [{"id": "aa-1", "kind": "question"}])
    locators_file = parquet(
        paths[SftStage.DECON_KEYS] / "locators.parquet",
        [
            {"item": "aa-1", "eval": "aa"},
            {"item": "core-1", "eval": "core"},
            {"item": "uncheatable-1", "eval": "uncheatable"},
            {"item": "atlas_references-1", "eval": "atlas_references"},
        ],
    )
    stage_files = {
        stage: json_file(
            tmp_path / f"{stage.name}-files.json",
            {"files": [pin(paths[stage] / "outputs/main/part-000.parquet").model_dump()], "rows": 3},
        )
        for stage in [SftStage.CHAT, SftStage.NORMALIZE, SftStage.DECONTAM]
    }
    stages = {
        SftStage.DOWNLOAD: artifact(
            paths[SftStage.DOWNLOAD], None, config={"hf_dataset_id": identity.repository, "revision": identity.revision}
        ),
        SftStage.CHAT: artifact(
            paths[SftStage.CHAT],
            {
                "main_output_dir": str(tmp_path / "chat/outputs/main"),
                "dup_output_dir": str(tmp_path / "chat/dups"),
                "counters": {"conversion": {}, "normalization": {"normalize_chat/records_validated": 3}},
            },
            [paths[SftStage.DOWNLOAD]],
        ),
        SftStage.RENDER: artifact(paths[SftStage.RENDER], None, [paths[SftStage.CHAT]]),
        SftStage.NORMALIZE: artifact(
            paths[SftStage.NORMALIZE],
            {
                "main_output_dir": str(tmp_path / "normalize/outputs/main"),
                "dup_output_dir": str(tmp_path / "normalize/dups"),
                "counters": {},
            },
            [paths[SftStage.RENDER]],
        ),
        SftStage.EVAL_ITEMS: artifact(
            paths[SftStage.EVAL_ITEMS],
            {
                "items_dir": str(items_dir),
                "report_path": str(paths[SftStage.EVAL_ITEMS] / "report.json"),
                "counters": {"evals": 4, "items": 4},
            },
            config={"version": "fixture-v1+r1"},
        ),
        SftStage.DECON_KEYS: artifact(
            paths[SftStage.DECON_KEYS],
            {
                "keys_path": keys_file.uri,
                "locators_path": locators_file.uri,
                "items_dir": str(items_dir),
                "width": 20,
                "counters": {"items": 4, "streams": 4, "keyed_items": 4, "reference_shards": 1},
            },
            [paths[SftStage.EVAL_ITEMS], paths[SftStage.NORMALIZE]],
            config={"keys_version": 1, "shards_per_source": 2, "seed": 11, "width": 20},
        ),
        SftStage.DECON_SCAN: artifact(
            paths[SftStage.DECON_SCAN],
            {
                "pairs_dir": str(paths[SftStage.DECON_SCAN] / "pairs"),
                "pair_files": ["part-000.parquet"],
                "counters": {
                    "decon/records": 3,
                    "decon/candidate_records": 1,
                    "decon/pairs": 2,
                    "decon/long_records": 0,
                },
            },
            [paths[SftStage.NORMALIZE], paths[SftStage.DECON_KEYS]],
            config={"scan_version": 1},
        ),
        SftStage.DECON_SCORE: artifact(
            paths[SftStage.DECON_SCORE],
            {
                "scores_dir": str(paths[SftStage.DECON_SCORE] / "scores"),
                "counters": {"decon/scored_pairs": 2},
            },
            [paths[SftStage.DECON_SCAN], paths[SftStage.DECON_KEYS]],
            config={"scorer": "it16-s0-s1"},
        ),
        SftStage.DECONTAM: artifact(
            paths[SftStage.DECONTAM],
            {
                "main_output_dir": str(tmp_path / "decontam/outputs/main"),
                "flagged_output_dir": "",
                "num_partitions": 1,
                "counters": {"decon/contaminated": 1, "decon/clean": 2},
            },
            [paths[SftStage.NORMALIZE], paths[SftStage.DECON_SCORE]],
            config={"cutoff": 0.6, "flagged_sample_size": 8, "attribute_schema_version": 6},
        ),
        SftStage.FILTER: artifact(
            paths[SftStage.FILTER],
            {
                "input": identity.model_dump(mode="json"),
                "input_rows": 3,
                "filtered_rows": 2,
                "output_manifest": output.model_dump(),
                "input_manifest": input_manifest.model_dump(),
                "stage_files": {stage.value: ref.model_dump() for stage, ref in stage_files.items()},
            },
            [paths[SftStage.DECONTAM]],
        ),
    }
    stages[SftStage.TRAINING] = artifact(
        paths[SftStage.TRAINING],
        json.loads(Path(stages[SftStage.FILTER].uri).read_text())["result"],
        [paths[SftStage.FILTER]],
    )
    plan = SftRegistrationPlan(
        input=identity,
        registry_source="fixture",
        input_manifest=input_manifest,
        stages=stages,
        stage_files=stage_files,
        evals=evals,
        output_manifest=output,
        tokenizer=tokenizer_manifest,
        chat_template=template,
    )
    return RegistrationFixture(plan, tmp_path, prepared)


def test_registration_writes_only_content_bound_complete_receipt(registration):
    plan, root = registration.plan, registration.root
    result = qualify_sft_variant(plan, str(root / "receipt.json"))
    loaded = SftPreparationReceipt.model_validate_json((root / "receipt.json").read_text())
    assert loaded == result
    assert loaded.status is DeconReceiptStatus.REMEDIATED
    assert loaded.decontaminated_against.model_dump(mode="json") == {
        "eval_corpus_version": "fixture-v1",
        "items_version": "fixture-v1+r1",
        "key_width": 20,
        "scorer_version": "it16-s0-s1",
        "cutoff": 0.6,
        "eval_keys_uri": str(root / "decon_keys/keys.parquet"),
        "aa": ["aa"],
        "lm_eval": ["core"],
        "uncheatable": ["uncheatable"],
        "atlas_references": ["atlas_references"],
        "matched_evals": {"aa": 1, "core": 1},
    }
    assert (
        loaded.input_rows,
        loaded.training_rows,
        loaded.dropped_rows,
        loaded.duplicate_dropped_rows,
        loaded.training_tokens,
        loaded.supervised_tokens,
    ) == (3, 1, 1, 1, 2, 1)
    assert loaded.mixing_stats is not None
    assert (loaded.mixing_stats.rows, loaded.mixing_stats.conversations) == (3, 1)
    assert loaded.mixing_stats.turns_per_conversation.model_dump() == {"mean": 1.0, "p50": 1, "p90": 1}
    assert loaded.mixing_stats.token_length_distribution.model_dump() == {
        "p50": 2,
        "p90": 2,
        "p99": 2,
        "share_over_32k": 0.0,
        "share_over_65k": 0.0,
    }
    # The canonical chat record declares no language, so the retained conversation is undetermined.
    assert loaded.mixing_stats.language_id_mix == {"und": 1.0}
    assert loaded.mixing_stats.supervised_token_share == 0.5
    receipt_path = root / "receipt.json"
    assert qualify_sft_variant(plan, str(receipt_path)) == loaded
    stale = loaded.model_dump(mode="json")
    stale["input"]["task_specs_sha256"] = "c" * 64
    json_file(receipt_path, stale)
    with pytest.raises(ValueError, match="decontamination receipt belongs to a different dataset pin"):
        qualify_sft_variant(plan, str(receipt_path))


def test_registration_records_the_content_panels_on_the_retained_population(registration):
    plan, root = registration.plan, registration.root
    receipt = qualify_sft_variant(plan, str(root / "receipt.json"))
    # One retained conversation: the fixed floors are censuses of what the source holds.
    assert receipt.curriculum_sample is not None
    assert (
        receipt.curriculum_sample.population_size,
        receipt.curriculum_sample.sample_size,
        receipt.curriculum_sample.seed,
    ) == (1, 1, 0)
    assert receipt.pii_scan is not None
    assert (receipt.pii_scan.sample_size, receipt.pii_scan.hits) == (1, [])
    assert receipt.qc is None


def test_registration_records_a_pinned_content_review(registration):
    plan, root = registration.plan, registration.root
    receipt_path = root / "receipt.json"
    assert qualify_sft_variant(plan, str(receipt_path)).qc is None
    # Re-qualification measures the same evidence more fully and keeps the pin.
    receipt = qualify_sft_variant(plan, str(receipt_path), qc_judge=_GoodJudge())
    assert receipt.qc is not None
    assert receipt.qc.judge_spec_id == SFT_QC_JUDGE_SPEC_ID
    assert (receipt.qc.reviewed, receipt.qc.issue_count, receipt.qc.verdict) == (1, 0, Verdict.GOOD)
    assert receipt.qc.sample_sha256 == receipt.pii_scan.sample_sha256
    require_published_sft_qc(receipt, source_id="fixture")
    assert SftPreparationReceipt.model_validate_json(receipt_path.read_text()) == receipt


def test_requalification_refreshes_the_measurements_of_the_same_evidence(registration):
    plan, root = registration.plan, registration.root
    receipt_path = root / "receipt.json"
    receipt = qualify_sft_variant(plan, str(receipt_path))
    # A receipt written before these measurements existed names the same variant.
    legacy = receipt.model_dump(mode="json")
    legacy["implementation_sha256"] = "d" * 64
    for field in ("mixing_stats", "pii_scan", "curriculum_sample"):
        legacy.pop(field)
    json_file(receipt_path, legacy)
    refreshed = qualify_sft_variant(plan, str(receipt_path))
    assert refreshed.mixing_stats is not None
    assert refreshed.pii_scan is not None
    assert refreshed.curriculum_sample is not None
    assert refreshed.implementation_sha256 == receipt.implementation_sha256
    assert SftPreparationReceipt.model_validate_json(receipt_path.read_text()) == refreshed


def test_personal_data_in_a_source_is_recorded_and_never_blocks_it(registration):
    plan, root = registration.plan, registration.root
    receipt = qualify_sft_variant(plan, str(root / "receipt.json"), qc_judge=_GoodJudge())
    hit = SftPiiHit(
        kind=SftPiiKind.EMAIL,
        conversation_id=registration.training_row["id"],
        message_index=0,
        matches=1,
        characters=21,
    )
    scanned = SftPiiScan(
        population_size=receipt.pii_scan.population_size,
        sample_size=receipt.pii_scan.sample_size,
        seed=receipt.pii_scan.seed,
        sample_sha256=receipt.pii_scan.sample_sha256,
        hits=[hit],
        kind_counts={SftPiiKind.EMAIL: 1},
    )
    with_hits = receipt.model_copy(update={"pii_scan": scanned})
    # A hit is a finding: the pin still admits, the scan states no verdict, and the review is unchanged.
    assert with_hits.admission_blocker(with_hits.input) is None
    assert with_hits.qc == receipt.qc
    assert with_hits.pii_scan.hits == [hit]
    require_published_sft_qc(with_hits, source_id="fixture")


@pytest.mark.parametrize(
    "defect",
    [
        "unfinished_stage",
        "changed_content",
        "wrong_mask",
        "unmeasured_row",
        "contaminated_row",
        "dropped_clean",
        "overwritten_marks",
        "wrong_population",
        "wrong_eval_benchmarks",
        "missing_item_benchmark",
    ],
)
def test_incomplete_or_changed_preparation_never_writes_receipt(registration, defect):
    plan, root = registration.plan, registration.root
    prepared = dict(registration.training_row)
    if defect == "unfinished_stage":
        StatusFile(str(root / "filter"), worker_id="test").write_status(STATUS_FAILED)
    elif defect == "changed_content":
        Path(json.loads(Path(plan.input_manifest.uri).read_text())["files"][0]["uri"]).write_bytes(b"changed input")
    elif defect == "wrong_population":
        input_value = json.loads(Path(plan.input_manifest.uri).read_text())
        input_value["rows"] = 9
        reference = json_file(Path(plan.input_manifest.uri), input_value)
        plan = plan.model_copy(
            update={
                "input_manifest": reference,
                "input": plan.input.model_copy(update={"data_sha256": reference.sha256}),
            }
        )
    elif defect == "wrong_eval_benchmarks":
        evals = dict(plan.evals)
        aa = evals[SftEvalFamily.AA]
        path = Path(aa.manifest.uri)
        manifest = json.loads(path.read_text())
        manifest["benchmarks"][0]["name"] = "other-eval"
        evals[SftEvalFamily.AA] = aa.model_copy(update={"manifest": json_file(path, manifest)})
        plan = plan.model_copy(update={"evals": evals})
    elif defect == "missing_item_benchmark":
        (root / "eval_items/items/core.parquet").unlink()
    elif defect in {"contaminated_row", "overwritten_marks"}:
        path = root / "decontam/outputs/main/part-000.parquet"
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            contaminated = defect == "contaminated_row"
            row["contaminated"] = contaminated
            row["matched_items"] = ["aa-1"] if contaminated else []
        parquet(path, rows)
    elif defect == "dropped_clean":
        path = root / "decontam/outputs/main/part-000.parquet"
        rows = pq.read_table(path).to_pylist()
        for row in rows:
            row["contaminated"] = False
            row["matched_items"] = []
        parquet(path, rows)
    else:
        if defect == "wrong_mask":
            prepared["assistant_masks"] = [1, 0]
        else:
            prepared["normalized_id"] = "unmeasured-text-id"
        parquet(root / "training/part-000.parquet", [prepared], schema=training_schema(CHAT_SCHEMA))
        output = json_file(
            root / "output.json", {"files": [pin(root / "training/part-000.parquet").model_dump()], "rows": 1}
        )
        plan = plan.model_copy(update={"output_manifest": output})
    if defect in {"wrong_mask", "unmeasured_row", "contaminated_row", "dropped_clean"}:
        marks_path = (
            root / "decontam/outputs/main/part-000.parquet" if defect in {"contaminated_row", "dropped_clean"} else None
        )
        plan = _repin_stage_evidence(plan, root, marks_path=marks_path)
    expected = {
        "wrong_mask": "tokens or assistant masks",
        "unmeasured_row": "unmeasured/contaminated text",
        "contaminated_row": "unmeasured/contaminated text",
        "dropped_clean": "discarded a distinct clean conversation",
        "wrong_eval_benchmarks": "required eval manifest benchmarks",
        "missing_item_benchmark": "missing required benchmark",
    }.get(defect)
    with pytest.raises(ValueError, match=expected):
        qualify_sft_variant(plan, str(root / "receipt.json"))
    assert not (root / "receipt.json").exists()


def test_prepare_item_table_and_validator_share_one_uncheatable_benchmark_name(registration, monkeypatch):
    """The prepare step, item builder, locators, and SFT validator use one Uncheatable benchmark name."""
    subset = "bbc_news"
    monkeypatch.setattr(prepare_eval_corpus, "UNCHEATABLE_RECORDS", {subset: 1})
    manifest = prepare_eval_corpus._uncheatable_manifest("complete")
    canonical = manifest["benchmarks"][0]["name"]
    assert canonical in prepare_eval_corpus.UNCHEATABLE_BENCHMARK_NAMES

    monkeypatch.setattr(decontam_items, "UNCHEATABLE_RECORDS", {subset: 1})
    monkeypatch.setattr(
        decontam_items,
        "_uncheatable_records",
        lambda subset_name: [{"id": f"{canonical}-0", "text": "First article."}],
    )
    built = list(decontam_items.uncheatable_rows())
    assert [entry.name for entry in built] == [canonical]
    assert [row["eval"] for row in built[0].rows] == [canonical]

    lmh_manifest = registration.root / "naming-lmh.json"
    coverage_manifest = registration.root / "naming-coverage.json"
    lmh_manifest.write_text(json.dumps({"artifacts": [], "required_tasks": {}}))
    coverage_manifest.write_text(json.dumps({"benchmarks": []}))
    assert decontam_items.expected_records(str(lmh_manifest), str(coverage_manifest))[canonical] == 1

    plan, root = registration.plan, registration.root
    uncheatable = plan.evals[SftEvalFamily.UNCHEATABLE]
    old_manifest = json.loads(Path(uncheatable.manifest.uri).read_text())
    uncheatable_manifest = json_file(
        Path(uncheatable.manifest.uri),
        {
            **old_manifest,
            "benchmarks": [
                {
                    "name": canonical,
                    "artifact": "data.parquet",
                    "expected_records": 1,
                    "sha256": old_manifest["benchmarks"][0]["sha256"],
                }
            ],
        },
    )
    evals = dict(plan.evals)
    evals[SftEvalFamily.UNCHEATABLE] = uncheatable.model_copy(
        update={"manifest": uncheatable_manifest, "names": (canonical,)}
    )
    parquet(root / f"eval_items/items/{canonical}.parquet", [{"id": f"{canonical}-1", "eval": canonical}])
    (root / "eval_items/items/uncheatable.parquet").unlink()

    locators_path = root / "decon_keys/locators.parquet"
    locators = pq.read_table(locators_path).to_pylist()
    parquet(
        locators_path,
        [{"item": f"{canonical}-1", "eval": canonical} if row["item"] == "uncheatable-1" else row for row in locators],
    )
    marks_path = root / "decontam/outputs/main/part-000.parquet"
    marks = pq.read_table(marks_path).to_pylist()
    marks[1]["matched_items"] = ["aa-1", "core-1", f"{canonical}-1"]
    parquet(marks_path, marks)
    plan = _repin_stage_evidence(plan.model_copy(update={"evals": evals}), root, marks_path=marks_path)

    records = {
        stage: ArtifactRecord.model_validate_json(Path(ref.uri).read_text()) for stage, ref in plan.stages.items()
    }
    validated = _validate_evals(plan, records)
    assert validated.coverage.uncheatable == (canonical,)
    assert canonical in validated.covered_benchmarks

    receipt = qualify_sft_variant(plan, str(root / "canonical-receipt.json"))
    assert receipt.decontaminated_against.uncheatable == (canonical,)
    assert receipt.decontaminated_against.matched_evals == {"aa": 1, "core": 1, canonical: 1}
    assert receipt.eval_manifests[SftEvalFamily.UNCHEATABLE] == uncheatable_manifest


def test_dataset_digest_is_independent_of_the_storage_prefix(registration):
    """Identical download bytes at another prefix keep one variant digest."""
    plan, root = registration.plan, registration.root
    moved = root / "another-region" / "download"
    moved.mkdir(parents=True)
    for path in sorted((root / "download").iterdir()):
        path.replace(moved / path.name)
    manifest = SftFileManifest.model_validate_json(Path(plan.input_manifest.uri).read_text())
    re_pinned = SftFileManifest(
        files=tuple(
            SftEvidenceReference(uri=str(moved / Path(ref.uri).name), sha256=ref.sha256) for ref in manifest.files
        ),
        rows=manifest.rows,
    )
    assert dataset_digest(re_pinned, StoragePath(str(moved))) == plan.input.data_sha256
    tampered = SftFileManifest(files=re_pinned.files, rows=manifest.rows + 1)
    assert dataset_digest(tampered, StoragePath(str(moved))) != plan.input.data_sha256


@pytest.mark.parametrize("status", [DeconReceiptStatus.CLEAN, DeconReceiptStatus.REMEDIATED])
def test_preparation_produces_training_selection_and_qualifies_it(registration, status):
    plan, root = registration.plan, registration.root
    if status is DeconReceiptStatus.CLEAN:
        path = root / "decontam/outputs/main/part-000.parquet"
        rows = pq.read_table(path).to_pylist()
        parquet(path, [{**row, "contaminated": False, "max_score": 0.0, "matched_items": []} for row in rows])
    configuration = SftPreparationInput(
        source_id=plan.input.source_id,
        variant_id=plan.input.variant_id,
        repository=plan.input.repository,
        revision=plan.input.revision,
        task_specs_sha256=plan.input.task_specs_sha256,
        stage_paths={stage: str(Path(ref.uri).parent) for stage, ref in plan.stages.items()},
        tokenizer=plan.tokenizer,
        chat_template=plan.chat_template,
    )
    result = prepare_sft_training(configuration, str(root / "actual-preparation"))
    stages = dict(plan.stages)
    stages[SftStage.FILTER] = artifact(
        root / "filter", result.model_dump(mode="json"), [Path(stages[SftStage.DECONTAM].uri).parent]
    )
    stages[SftStage.TRAINING] = artifact(root / "training", result.model_dump(mode="json"), [root / "filter"])
    completed = plan.model_copy(
        update={
            "input": result.input,
            "input_manifest": result.input_manifest,
            "output_manifest": result.output_manifest,
            "stage_files": result.stage_files,
            "stages": stages,
        }
    )
    receipt = qualify_sft_variant(completed, str(root / "completed-receipt.json"))
    assert receipt.status is status
    assert (receipt.chat_rows, receipt.training_rows, receipt.dropped_rows, receipt.duplicate_dropped_rows) == (
        (3, 2, 0, 1) if status is DeconReceiptStatus.CLEAN else (3, 1, 1, 1)
    )


def test_a_download_metadata_document_is_not_a_source_row_file(tmp_path):
    """A repository's tool or dataset metadata JSON is a document, not rows: a source
    selects Parquet or line-delimited JSON, so the registration neither counts it as
    input nor pins it as a source file."""
    parquet(tmp_path / "download/data.parquet", [{"index": 0}])
    (tmp_path / "download/tools.json").write_text('{\n  "tools": []\n}\n')
    (tmp_path / "download/.gitattributes").write_text("*.parquet filter=lfs\n")

    files = download_row_files(StoragePath(str(tmp_path / "download")))

    assert [file.name for file in files] == ["data.parquet"]


def test_encode_rows_encodes_on_a_process_pool_in_the_order_given(tmp_path, monkeypatch):
    """A population large enough for a pool encodes the same rows in the same order with
    the same tokens and digests as an in-place encode."""
    tokenizer_manifest, template = _tokenizer_fixture(tmp_path)
    tokenizer_files = SftFileManifest.model_validate_json(Path(tokenizer_manifest.uri).read_text())
    tokenizer_dir = tmp_path / "staged-tokenizer"
    tokenizer_dir.mkdir()
    _stage_tokenizer(tokenizer_dir, tokenizer_files)
    template_text = Path(template.uri).read_text()
    rows = []
    for index in range(6):
        messages = [
            Message.from_role_and_content(Role.USER, "question" if index % 2 else "different"),
            Message.from_role_and_content(Role.ASSISTANT, "answer").with_channel(ChatChannel.FINAL),
        ]
        row = _normalize_chat_record({"messages": [m.to_dict() for m in messages]}, "messages", "id")
        row["id"] = f"row-{index}"
        rows.append(row)

    inline = list(encode_rows(rows, tokenizer_dir=str(tokenizer_dir), template=template_text, population=1))
    monkeypatch.setattr(sft_registration, "ENCODE_MIN_ROWS", 1)
    monkeypatch.setattr(sft_registration, "ENCODE_PROCESSES", 2)
    pooled = list(encode_rows(rows, tokenizer_dir=str(tokenizer_dir), template=template_text, population=len(rows)))

    assert [row["id"] for row, _ in pooled] == [row["id"] for row, _ in inline]
    for (_, inline_encoded), (_, pooled_encoded) in zip(inline, pooled, strict=True):
        assert (pooled_encoded.input_ids == inline_encoded.input_ids).all()
        assert (pooled_encoded.assistant_masks == inline_encoded.assistant_masks).all()
        assert pooled_encoded.encoding_sha256 == inline_encoded.encoding_sha256


def test_prepare_sft_training_preserves_wider_chat_schema_and_nullable_fields_across_batches(tmp_path):
    """Wider source chat columns and late-populated nullable chat fields survive across batches."""
    source_schema = pa.schema([*CHAT_SCHEMA, pa.field("reward", pa.float64(), nullable=True)])
    chats = []
    for index in range(260):
        prompt = " ".join("question" if (index >> bit) & 1 else "different" for bit in range(9))
        messages = [
            Message.from_role_and_content(Role.USER, prompt),
            Message.from_role_and_content(Role.ASSISTANT, "answer").with_channel(ChatChannel.FINAL),
        ]
        chat = _normalize_chat_record({"messages": [m.to_dict() for m in messages]}, "messages", "id")
        chat["reward"] = float(index) if index >= 256 else None
        chat["chat_template_kwargs"] = '{"enable_thinking": false}' if index >= 256 else None
        chats.append(chat)
    parquet(tmp_path / "download/data.parquet", [{"index": index} for index in range(len(chats))])
    parquet(tmp_path / "chat/outputs/main/part-000.parquet", chats, schema=source_schema)
    normalized = [_make_normalize_fn("text", "id")(render_chat_record(row)) for row in chats]
    parquet(tmp_path / "normalize/outputs/main/part-000.parquet", normalized)
    parquet(
        tmp_path / "decontam/outputs/main/part-000.parquet",
        [
            {"id": row["id"], "partition_id": 0, "contaminated": False, "max_score": 0.0, "matched_items": []}
            for row in normalized
        ],
    )
    tokenizer_manifest, template = _tokenizer_fixture(tmp_path)
    artifact(tmp_path / "download", None, config={"hf_dataset_id": "fixture/source", "revision": "a" * 40})
    artifact(
        tmp_path / "chat",
        {
            "main_output_dir": str(tmp_path / "chat/outputs/main"),
            "dup_output_dir": str(tmp_path / "chat/dups"),
            "counters": {"conversion": {}, "normalization": {}},
        },
        [tmp_path / "download"],
    )
    artifact(
        tmp_path / "normalize",
        {
            "main_output_dir": str(tmp_path / "normalize/outputs/main"),
            "dup_output_dir": str(tmp_path / "normalize/dups"),
            "counters": {},
        },
        [tmp_path / "chat"],
    )
    artifact(
        tmp_path / "decontam",
        {
            "main_output_dir": str(tmp_path / "decontam/outputs/main"),
            "flagged_output_dir": "",
            "num_partitions": 1,
            "counters": {},
        },
        [tmp_path / "normalize"],
    )
    configuration = SftPreparationInput(
        source_id="Fixture:source",
        variant_id="chat-v1",
        repository="fixture/source",
        revision="a" * 40,
        task_specs_sha256="b" * 64,
        stage_paths={
            SftStage.DOWNLOAD: str(tmp_path / "download"),
            SftStage.CHAT: str(tmp_path / "chat"),
            SftStage.NORMALIZE: str(tmp_path / "normalize"),
            SftStage.DECONTAM: str(tmp_path / "decontam"),
        },
        tokenizer=tokenizer_manifest,
        chat_template=template,
    )
    prepare_sft_training(configuration, str(tmp_path / "prepared"))
    table = pq.read_table(tmp_path / "prepared/training.parquet")
    assert table.schema.equals(training_schema(source_schema))
    assert table.num_rows == 260
    assert table.column("reward")[0].as_py() is None
    assert table.column("reward")[259].as_py() == 259.0
    assert table.column("chat_template_kwargs")[0].as_py() is None
    assert table.column("chat_template_kwargs")[256].as_py() == '{"enable_thinking": false}'


def test_registration_accepts_copied_relative_item_table_and_pt_key_deps(registration, monkeypatch):
    """Real ItemTable artifacts serialize relative DatakitArtifactPaths and may be copied across regions,
    and shared PT keys carry unrelated PT reference sources in their dep_paths."""
    plan, root = registration.plan, registration.root
    monkeypatch.setenv("MARIN_PREFIX", str(root))

    stages = dict(plan.stages)
    items_record = json.loads(Path(stages[SftStage.EVAL_ITEMS].uri).read_text())
    items_record["output_path"] = "s3://marin-us-east-02a/marin/eval_items"
    items_record["result"]["items_dir"] = "eval_items/items"
    stages[SftStage.EVAL_ITEMS] = json_file(Path(stages[SftStage.EVAL_ITEMS].uri), items_record)

    keys_record = json.loads(Path(stages[SftStage.DECON_KEYS].uri).read_text())
    keys_record["output_path"] = "s3://marin-us-east-02a/marin/decon_keys"
    keys_record["dep_paths"] = [
        "s3://marin-us-east-02a/marin/eval_items",
        "s3://marin-us-east-02a/marin/datakit/normalize/unrelated_pt_source",
    ]
    keys_record["result"]["items_dir"] = "eval_items/items"
    keys_record["result"]["keys_path"] = "decon_keys/keys.parquet"
    keys_record["result"]["locators_path"] = "decon_keys/locators.parquet"
    stages[SftStage.DECON_KEYS] = json_file(Path(stages[SftStage.DECON_KEYS].uri), keys_record)

    receipt = qualify_sft_variant(plan.model_copy(update={"stages": stages}), str(root / "copied-receipt.json"))
    assert receipt.status is DeconReceiptStatus.REMEDIATED
    assert receipt.decontaminated_against.matched_evals == {"aa": 1, "core": 1}

    # Dropping the eval item table from DECON_KEYS lineage must still be refused.
    keys_record["dep_paths"] = ["s3://marin-us-east-02a/marin/datakit/normalize/unrelated_pt_source"]
    stages[SftStage.DECON_KEYS] = json_file(Path(stages[SftStage.DECON_KEYS].uri), keys_record)
    with pytest.raises(ValueError, match="descend from every required stage"):
        qualify_sft_variant(plan.model_copy(update={"stages": stages}), str(root / "bad-lineage.json"))
