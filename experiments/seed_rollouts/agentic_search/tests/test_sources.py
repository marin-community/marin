# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the web-search source prompts, support buckets and graders."""

import json

from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from verifyit.modes.grade_judge import grade_judge_candidate

from experiments.post_training.task_curation.datasets.openresearcher.environment import ACTOR_IMAGE
from experiments.seed_rollouts.agentic.placement import placements
from experiments.seed_rollouts.agentic_search import sources
from experiments.seed_rollouts.agentic_search.corpus_support import Row, SupportRecord
from experiments.seed_rollouts.agentic_search.rebuild_pool import proof_manifest, update_row


def test_distinctive_terms_and_support_cover_latin_and_cjk() -> None:
    terms = sources.distinctive_terms("The Falcon was a 1941 film directed by Stuart Rosenberg")
    assert "falcon" in terms and "stuart" in terms and "rosenberg" in terms
    assert "the" not in terms and "1941" not in terms
    assert sources.support("The Falcon (1941) stars...", terms) < 1.0
    cjk = sources.distinctive_terms("河南省商品房市场")
    assert {"河南", "南省", "省商", "商品", "品房"} <= cjk
    assert sources.support("河南省商品房市场报告", cjk) == 1.0
    assert sources.support("", terms) == 0.0


def test_support_bucket_matches_the_mcqa_threshold_rule() -> None:
    assert sources.support_bucket(0, 0.0) == sources.NO_DISTINCTIVE_TERM
    assert sources.support_bucket(4, 0.2) == sources.UNSUPPORTED_KEY
    assert sources.support_bucket(4, sources.SUPPORT_THRESHOLD) == sources.SUPPORTED


def test_abstention_prompt_and_reward_are_bound_per_grader() -> None:
    grader = sources.deep_research_grader("Who directed Move?", "Stuart Rosenberg")
    spec = verifyit_spec(grader)
    assert spec.references == ("Stuart Rosenberg",)
    assert spec.model == sources.JUDGE_MODEL == "zai-org/GLM-5.3-Flash"
    assert spec.max_completion_tokens == sources.JUDGE_MAX_COMPLETION_TOKENS
    assert spec.incomplete_retry_tokens == sources.JUDGE_INCOMPLETE_RETRY_TOKENS
    assert spec.label_scores == {"A": 1.0, "B": 0.0, "C": sources.ABSTENTION_REWARD}
    assert spec.exact_gate_answers == (sources.ABSTENTION_TOKEN,)
    assert spec.exact_gate_label == "C"
    verdict = grade_judge_candidate(spec, "ABSTAIN", connection=None, runtime=None)
    assert verdict.reward == sources.ABSTENTION_REWARD
    assert verdict.detail["verdict"] == "C"


def test_open_deep_research_grader_judges_the_request_text() -> None:
    request = "Write a report on system 1 and system 2 RAG designs."
    spec = verifyit_spec(sources.open_deep_research_grader(request))
    assert spec.references == (request,)
    assert spec.rubric == "labels"
    assert spec.max_completion_tokens == 8192
    assert spec.incomplete_retry_tokens == 16384
    assert "ABSTAIN" in sources.open_deep_research_prompt(request)
    verdict = grade_judge_candidate(spec, "ABSTAIN", connection=None, runtime=None)
    assert verdict.reward == sources.ABSTENTION_REWARD


def test_task_spec_binds_the_search_provider_and_round_trips_grader() -> None:
    grader = sources.deep_research_grader("Who directed Move?", "Stuart Rosenberg")
    task = sources.build_task_spec(
        row_key="artillerywu_deepresearch_9k:0",
        source=sources.DEEP_RESEARCH_SOURCE,
        revision=sources.DEEP_RESEARCH_REVISION,
        upstream_row="DeepResearch-9K/train-00000-of-00001.parquet:0",
        prompt=sources.deep_research_prompt("Who directed Move?"),
        grader=grader,
        answer_format=sources.Boxed(),
        labels={"retrieval_support": sources.SUPPORTED},
    )
    assert task.environment_requirements.docker_image == ACTOR_IMAGE
    assert set(task.environment_requirements.tool_providers) == {"retrieval"}
    assert [tool.name for tool in task.interaction_tools] == ["search", "get_document"]
    assert task.answer_format.kind == "boxed"
    restored = TaskSpec.model_validate_json(task.model_dump_json())
    assert isinstance(restored.grader, VerifyitGrader)
    assert verifyit_spec(restored.grader).references == ("Stuart Rosenberg",)


def test_update_row_writes_the_environment_grader_and_prompt_columns() -> None:
    row = {
        "POOL_TASK_KEY": "artillerywu_deepresearch_9k:0",
        "TASK_ID": "artillerywu_deepresearch_9k:0",
        "TASK": "Who directed Move?",
        "SOURCE": sources.DEEP_RESEARCH_SOURCE,
        "REVISION": f"{sources.DEEP_RESEARCH_SOURCE}@{sources.DEEP_RESEARCH_REVISION}",
        "LICENSE": "undeclared",
        "GRADER": "",
        "ENVIRONMENT": "",
        "ENVIRONMENT_FILES": "",
        "WORKDIR": "",
        "HARNESS": "pi",
        "MODE": "agentic",
        "MODE_BASIS": "row_environment",
        "BACKEND": "daytona:data",
        "MODEL": "",
        "RESPONSE": "",
        "BENCHMARK": None,
        "task_spec": None,
    }
    upstream = Row(
        index=0,
        task_id="artillerywu_deepresearch_9k:0",
        source=sources.DEEP_RESEARCH_SOURCE,
        upstream_row="DeepResearch-9K/train-00000-of-00001.parquet:0",
        question="Who directed Move?",
        reference="Stuart Rosenberg",
    )
    record = SupportRecord(
        source=sources.DEEP_RESEARCH_SOURCE,
        task_id="artillerywu_deepresearch_9k:0",
        upstream_row="DeepResearch-9K/train-00000-of-00001.parquet:0",
        probe="Who directed Move?",
        support_kind="answer_terms",
        support_terms=4,
        support=0.5,
        question_terms=4,
        question_support=0.75,
        bucket=sources.SUPPORTED,
        docids=("doc-1",),
        scores=(12.0,),
        with_hits=True,
        language="en",
    )
    updated = update_row(row, upstream_row=upstream, record=record)
    assert updated["HARNESS"] == "shell"
    assert updated["MODE_BASIS"] == "row_environment"
    assert "Who directed Move?" in updated["TASK"]
    assert sources.ABSTENTION_TOKEN in updated["TASK"]
    environment = json.loads(updated["ENVIRONMENT"])
    assert environment["image"] == ACTOR_IMAGE
    grader = VerifyitGrader.model_validate_json(updated["GRADER"])
    spec = verifyit_spec(grader)
    assert spec.references == ("Stuart Rosenberg",)
    task = TaskSpec.model_validate_json(updated["task_spec"])
    assert task.labels["retrieval_support"] == sources.SUPPORTED
    assert task.labels["abstention_reward"] == str(sources.ABSTENTION_REWARD)


def test_proof_manifest_only_uses_teachers_with_a_placement() -> None:
    rows = [
        {
            "SOURCE": sources.DEEP_RESEARCH_SOURCE,
            "TASK_ID": sources.deep_research_task_id(0),
            "POOL_TASK_KEY": "deepresearch-0",
        },
        {
            "SOURCE": sources.OPEN_DEEP_RESEARCH_SOURCE,
            "TASK_ID": sources.open_deep_research_task_id(0),
            "POOL_TASK_KEY": "opendeepresearch-0",
        },
    ]
    manifest, selected = proof_manifest(rows, pool="pool", pool_revision="rev", tasks_per_source=1)
    placed = set(placements())
    assert {row["teacher"] for row in manifest} == placed
    assert len(manifest) == 2 * len(placed)
    assert selected == {
        sources.DEEP_RESEARCH_SOURCE: [rows[0]["TASK_ID"]],
        sources.OPEN_DEEP_RESEARCH_SOURCE: [rows[1]["TASK_ID"]],
    }
