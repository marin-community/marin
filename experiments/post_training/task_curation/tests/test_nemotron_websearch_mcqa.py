# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repaired web-search MCQA source keeps its search tools on a pinned offline corpus.

The behavior tests convert real retained rows (one four-option and one ten-option question) through
the declaration the ingest runs, check that each task binds the pinned retrieval corpus and no live
search credential, exercise the reference and wrong-letter controls, and cover the typed rejections
for package shapes the conversion refuses. The snapshot tests seal a staged population over the same
rows and cover the retrieval measurement the job publishes beside it.
"""

import json
from collections import Counter
from pathlib import Path

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.openresearcher import OPENRESEARCHER_ACTION_INTERFACE, openresearcher_tools
from taskcompendium.pipeline.controls import Controls, answer_reply, reference_reply, run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from verifyit.modes.grade_mcq import grade_mcq_candidate
from verifyit.spec import McqExtraction, McqSpec

from experiments.post_training.task_curation.datasets import nemotron_websearch_mcqa as declaration
from experiments.post_training.task_curation.scripts import nemotron_websearch_corpus as corpus
from experiments.post_training.task_curation.sources import all_sources, runnable_sources

SOURCE_ID = "Nemotron:Nemotron-RL-knowledge-web_search-mcqa"
CONTEXT = ConversionContext({}, None)
FIXTURE = Path(__file__).with_name("fixtures") / "nemotron-websearch-mcqa-rows.json"
STATE = declaration.RETRIEVAL.model_dump(mode="json")
ROWS: list[dict] = json.loads(FIXTURE.read_text())


@pytest.fixture(autouse=True)
def supported_rows(monkeypatch):
    """The pinned support snapshot read from S3, replaced by the fixture rows' own measurement."""
    monkeypatch.setattr(
        declaration,
        "support_records",
        lambda: {
            f"{declaration.FILE}:{index}": {
                "row": f"{declaration.FILE}:{index}",
                "support": {row["expected_answer"]: 0.9},
                "expected": row["expected_answer"],
            }
            for index, row in enumerate(ROWS)
        },
    )


def raw_row(index: int, data: dict) -> RawRow:
    """A row shaped the way the pipeline supplies it: pinned provenance and its own identity."""
    source = Source(
        dataset=declaration.DATASET,
        revision=declaration.REVISION,
        row=f"{declaration.FILE}:{index}",
        importer_revision="1",
    )
    return RawRow(id=f"fixture-row-{index}", source=source, data=data)


def converted(index: int, data: dict) -> TaskSpec:
    result = declaration.convert(raw_row(index, data), CONTEXT)
    assert not isinstance(result, ImportRejection), f"row {index} rejected: {result.reason}: {result.detail}"
    return result.task if isinstance(result, NormalizedTask) else result


def test_the_repaired_source_is_runnable_rather_than_excluded() -> None:
    """The credential exclusion is the state this repair replaces, so the registry must not carry it."""
    source = all_sources()[SOURCE_ID]
    assert source.declaration.status == "Available"
    assert "excluded" not in source.info.tags
    assert runnable_sources()[source.name].declaration.id == SOURCE_ID


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_every_fixture_row_converts_to_a_letter_task_on_the_pinned_corpus(index: int) -> None:
    data = ROWS[index]
    task = converted(index, data)
    grader = task.grader
    assert isinstance(grader, VerifyitGrader)
    spec = verifyit_spec(grader)
    assert isinstance(spec, McqSpec)
    assert spec.expected == data["expected_answer"].strip().upper()
    options = declaration.labeled_choices(data["responses_create_params"]["input"])
    assert spec.options == len(options) + 1
    assert spec.extraction is McqExtraction.FINAL_CHOICE
    assert spec.option_texts == (*[text for _, text in options], declaration.ABSTENTION_OPTION)
    assert spec.abstention == chr(ord("A") + len(options))
    assert spec.abstention_reward == round(1 / len(options), 6)
    requirements = task.environment_requirements
    assert requirements.capabilities == ()
    assert requirements.command_semantics is CommandSemantics.LINUX_PROCESS
    assert requirements.docker_image == declaration.ACTOR_IMAGE
    assert requirements.working_directory == "/app"
    requirement = requirements.tool_providers["retrieval"]
    assert requirement.action_interface == OPENRESEARCHER_ACTION_INTERFACE
    assert requirement.initial_state == declaration.RETRIEVAL.model_dump(mode="json")
    assert task.interaction_tools == openresearcher_tools(declaration.RETRIEVAL)
    prompt = task.context.events[0].content
    assert data["responses_create_params"]["input"].strip() in prompt
    assert f"{spec.abstention}: {declaration.ABSTENTION_OPTION}" in prompt
    assert f"one option letter from A through {spec.abstention} inside \\boxed{{}}" in prompt
    assert "search" in prompt and "get_document" in prompt
    keyed = dict(options)[spec.expected]
    assert task.labels["retrieval_support"] == (
        declaration.NO_DISTINCTIVE_TERM if not declaration.distinctive_terms(keyed) else declaration.SUPPORTED
    )
    assert task.labels["abstention_reward"] == str(spec.abstention_reward)


def test_a_task_whose_retrieved_documents_miss_the_key_is_bucketed_unsupported(monkeypatch) -> None:
    """The bucket follows the pinned snapshot: below the support threshold the key is unsupported."""
    monkeypatch.setattr(
        declaration,
        "support_records",
        lambda: {f"{declaration.FILE}:1": {"support": {"C": 0.2}, "expected": "C"}},
    )
    contract = declaration.mcqa_contract(ROWS[1])
    assert isinstance(contract, declaration.McqaContract)
    assert declaration.row_support_bucket(f"{declaration.FILE}:1", contract) == declaration.UNSUPPORTED_KEY


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_the_spec_scores_the_keyed_letter_and_pays_only_abstention_beside_it(index: int) -> None:
    """The converted spec keeps the source's key at full credit, pays the abstention share, and zero
    for every distractor."""
    spec = verifyit_spec(converted(index, data=ROWS[index]).grader)
    assert isinstance(spec, McqSpec)
    assert grade_mcq_candidate(spec, spec.expected).reward == 1.0
    for letter in "ABCDEFGHIJK"[: spec.options]:
        if letter == spec.expected:
            continue
        expected = spec.abstention_reward if letter == spec.abstention else 0.0
        assert grade_mcq_candidate(spec, letter).reward == expected


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_the_declared_reference_control_passes(index: int) -> None:
    positive = run_controls(converted(index, data=ROWS[index]), controls=Controls(golden=reference_reply), machines=None)
    assert [check.status.value for check in positive.checks] == ["pass"]


@pytest.mark.parametrize("index", range(len(ROWS)))
def test_the_documented_boxed_answer_grades_through_a_reasoning_reply(index: int) -> None:
    """A reply that reasons and then boxes the key scores one; a boxed wrong letter scores zero."""
    task = converted(index, data=ROWS[index])
    expected = verifyit_spec(task.grader).expected
    reasoning = f"Working through the options, option {expected} is the one that holds.\n\n\\boxed{{{expected}}}"
    correct = run_controls(task, controls=Controls(golden=lambda _: answer_reply(task, reasoning)), machines=None)
    assert [check.status.value for check in correct.checks] == ["pass"]
    wrong = "A" if expected != "A" else "B"
    negative = run_controls(
        task, controls=Controls(negative=lambda _: answer_reply(task, f"\\boxed{{{wrong}}}")), machines=None
    )
    assert [check.status.value for check in negative.checks] == ["pass"]


@pytest.mark.parametrize(
    "data, reason",
    [
        (
            {"responses_create_params": {"input": "Which label?\nB: beta\nC: gamma"}, "expected_answer": "B"},
            "unsupported_choice_contract",
        ),
        (
            {"responses_create_params": {"input": "Which label?\nA: alpha\nB: beta"}, "expected_answer": "E"},
            "invalid_reference",
        ),
        ({"responses_create_params": {"input": ""}, "expected_answer": "A"}, "missing_question"),
    ],
    ids=["labels-not-from-a", "key-outside-options", "no-question"],
)
def test_an_unconvertible_row_rejects_typed(data, reason) -> None:
    result = declaration.convert(raw_row(0, data), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == reason


def test_option_text_is_split_from_the_question_and_its_labels() -> None:
    question = "Which holds?\nA: alpha beta\nB: gamma delta\nC: epsilon\nD: zeta"
    options = declaration.labeled_choices(question)
    assert options == (("A", "alpha beta"), ("B", "gamma delta"), ("C", "epsilon"), ("D", "zeta"))
    assert declaration.question_stem(question) == "Which holds?"


def test_support_counts_a_question_that_retrieves_the_keyed_option_and_not_its_alternatives() -> None:
    """One probe, one set of snippets: the keyed option is what the retrieved evidence actually names."""
    contract = declaration.mcqa_contract(
        {
            "responses_create_params": {
                "input": (
                    "Which pathway confirms hepatotoxicity?\nA: transient transaminase elevation\n"
                    "B: isolated hyperbilirubinemia\nC: reduced renal clearance\nD: elevated creatinine kinase"
                )
            },
            "expected_answer": "A",
        }
    )
    assert isinstance(contract, declaration.McqaContract)
    hits = [{"docid": "d1", "score": 4.5, "snippet": "transient transaminase elevation confirms hepatotoxicity"}]
    record = corpus.retrieval_record("task", "row:0", "digest", contract, hits)
    assert record.support["A"] == 1.0
    assert record.support["B"] < 0.5
    assert record.supported and record.distinctive
    assert record.keyed_terms == 3 and record.best_option in {"B", "C", "D"}
    assert record.docids == ("d1",) and record.scores == (4.5,)


def test_phrase_support_counts_only_a_pair_the_evidence_states_together() -> None:
    """A collection can carry an option's words without ever stating the option."""
    phrases = corpus.distinctive_phrases("transient transaminase elevation confirms hepatotoxicity")
    assert phrases == {
        "transient transaminase",
        "transaminase elevation",
        "elevation confirms",
        "confirms hepatotoxicity",
    }
    assert corpus.support("transient transaminase elevation confirms hepatotoxicity", phrases) == 1.0
    assert corpus.support("transient findings unrelated to the transaminase pathway", phrases) == 0.0


def test_a_question_whose_evidence_names_every_option_is_not_distinctive() -> None:
    contract = declaration.mcqa_contract(
        {
            "responses_create_params": {
                "input": (
                    "Which mechanism is reported?\nA: alpha mechanism\nB: alpha mechanism\n"
                    "C: alpha mechanism\nD: alpha mechanism"
                )
            },
            "expected_answer": "A",
        }
    )
    assert isinstance(contract, declaration.McqaContract)
    hits = [{"docid": "d1", "score": 1.0, "snippet": "the alpha mechanism is reported"}]
    record = corpus.retrieval_record("task", "row:0", "digest", contract, hits)
    assert record.supported and not record.distinctive


def test_a_probe_without_hits_supports_nothing() -> None:
    contract = declaration.mcqa_contract(
        {
            "responses_create_params": {"input": "Which holds?\nA: alpha beta\nB: gamma delta"},
            "expected_answer": "A",
        }
    )
    assert isinstance(contract, declaration.McqaContract)
    record = corpus.retrieval_record("task", "row:0", "digest", contract, [])
    assert not record.supported and not record.distinctive and record.support["A"] == 0.0


def test_coverage_reports_each_population_count_and_both_means() -> None:
    covered = corpus.RetrievalRecord(
        task_id="a",
        row="row:0",
        row_sha256="0",
        options=2,
        expected="A",
        probe="q",
        docids=("d1",),
        scores=(1.0,),
        support={"A": 0.8, "B": 0.2},
        supported=True,
        distinctive=True,
        keyed_terms=4,
        best_option="B",
        best_support=0.2,
        phrase={"A": 0.5, "B": 0.0},
    )
    uncovered = corpus.RetrievalRecord(
        task_id="b",
        row="row:1",
        row_sha256="1",
        options=2,
        expected="B",
        probe="q",
        docids=(),
        scores=(),
        support={"A": 0.1, "B": 0.2},
        supported=False,
        distinctive=False,
        keyed_terms=0,
        best_option="A",
        best_support=0.1,
        phrase={"A": 0.0, "B": 0.25},
    )
    measured = corpus.coverage([covered, uncovered])
    assert measured["tasks"] == 2 and measured["with_hits"] == 1 and measured["documents"] == 1
    assert measured["supported"] == 1 and measured["distinctive"] == 1
    assert measured["keyed_best"] == 2 and measured["ties"] == 0 and measured["distractor_best"] == 0
    assert measured["mean_margin"] == 0.35
    assert measured["phrase"] == {"keyed_best": 2, "mean_keyed": 0.375, "mean_distractor": 0.0}
    assert measured["supported_by_threshold"] == {"0.4": 1, "0.6": 1, "0.8": 1}
    assert measured["mean_keyed_support"] == 0.5
    assert measured["mean_distractor_support"] == 0.15


def fixture_bytes(*, extra: bytes = b"") -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ROWS).encode() + extra


def records_for(source: bytes) -> tuple[list[corpus.RetrievalRecord], Counter]:
    staged, rejections = corpus.rows(source)
    records = [
        corpus.retrieval_record(
            row.task_id, row.row, row.row_sha256, row.contract, [{"docid": "d1", "score": 1.0, "snippet": "text"}]
        )
        for row in staged
    ]
    return records, rejections


def test_the_snapshot_seals_every_convertible_task_and_its_measurement() -> None:
    source = fixture_bytes()
    records, rejected = records_for(source)
    files, manifest = corpus.snapshot_files(source, records, rejected, "test", STATE, 14878084)
    assert manifest["retrieval"]["document_check"] is None
    tasks = manifest["tasks"]
    assert (tasks["converted"], tasks["total"]) == (len(ROWS), len(ROWS))
    assert tasks["option_counts"] == {"10": 1, "4": 1}
    assert tasks["rejected"] == {}
    assert manifest["retrieval"]["tasks"] == len(ROWS)
    assert manifest["retrieval"]["index_manifest_sha256"] == STATE["index_manifest_sha256"]
    inventory = manifest["files"]
    assert [item["path"] for item in inventory] == [
        f"source/{declaration.FILE}",
        "evidence/tasks.jsonl",
        "evidence/unsupported.jsonl",
    ]
    for item in inventory:
        assert item["sha256"] == corpus.bytes_sha256(files[item["path"]])
        assert item["bytes"] == len(files[item["path"]])
    written = [json.loads(line) for line in files["evidence/tasks.jsonl"].splitlines()]
    assert [record["row"] for record in written] == [f"{declaration.FILE}:{index}" for index in range(len(ROWS))]
    assert written[0]["expected"] == ROWS[0]["expected_answer"]
    assert written[0]["probe"] == declaration.question_stem(ROWS[0]["responses_create_params"]["input"])


def test_a_task_whose_options_carry_no_distinctive_term_is_recorded_unsupported() -> None:
    """An option of short words is unmeasurable: every option's support is zero, so no reading decides it."""
    contract = declaration.mcqa_contract(
        {
            "responses_create_params": {"input": "Which holds?\nA: 5 eggs\nB: 6 eggs\nC: 7 eggs\nD: 8 eggs"},
            "expected_answer": "A",
        }
    )
    assert isinstance(contract, declaration.McqaContract)
    unsupported = corpus.unsupported_tasks([corpus.retrieval_record("task", "row:0", "digest", contract, [])])
    assert [task.reason for task in unsupported] == [corpus.NO_DISTINCTIVE_TERM]
    assert unsupported[0].keyed_terms == 0


def test_a_task_whose_retrieved_documents_miss_the_keyed_option_is_recorded_unsupported() -> None:
    contract = declaration.mcqa_contract(
        {
            "responses_create_params": {
                "input": (
                    "Which pathway confirms hepatotoxicity?\nA: transient transaminase elevation\n"
                    "B: isolated hyperbilirubinemia\nC: reduced renal clearance\nD: elevated creatinine kinase"
                )
            },
            "expected_answer": "A",
        }
    )
    assert isinstance(contract, declaration.McqaContract)
    hits = [{"docid": "d1", "score": 1.0, "snippet": "unrelated text about a different organ"}]
    record = corpus.retrieval_record("task", "row:0", "digest", contract, hits)
    assert not record.supported
    assert [task.reason for task in corpus.unsupported_tasks([record])] == [corpus.UNSUPPORTED_KEY]


def test_an_unconvertible_row_is_reported_instead_of_counted_as_measured() -> None:
    broken = {"responses_create_params": {"input": "No options here."}, "expected_answer": "A"}
    source = fixture_bytes(extra=json.dumps(broken).encode() + b"\n")
    records, rejected = records_for(source)
    files, manifest = corpus.snapshot_files(source, records, rejected, "test", STATE, 14878084)
    tasks = manifest["tasks"]
    assert (tasks["converted"], tasks["total"]) == (len(ROWS), len(ROWS) + 1)
    assert tasks["rejected"] == {"unsupported_choice_contract": 1}
    assert len(files["evidence/tasks.jsonl"].splitlines()) == len(ROWS)
