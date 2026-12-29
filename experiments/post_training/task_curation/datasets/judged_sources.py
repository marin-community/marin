# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Catalog entries whose tasks a declared judge grades.

InverseIFEval, Instruction Hierarchy, S1-DeepResearch and Edge WebSearch ship no servable judge of
their own, so each declaration pairs its converter with the standard judge. A task's grading
inputs are the row's own criteria or reference answer, never its generated assistant turns.
"""

import json
from dataclasses import dataclass

from finestore.rl.curation import OracleValidation
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import GraderMachine, PlainText, StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, NormalizationChange, NormalizedTask, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import RUBRIC_REFERENCE, JudgeSamplingParams

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.nemotron_ultra.components import (
    INSTRUCTION_FOLLOWING_RUBRIC,
    standard_judge,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

CONTEXT_FILE = "conversation.json"

# InverseIFEval: private per-check rubrics with YES/NO polarity and no native scorer or executable
# instruction. One yes/no question per check folds the source polarity into the question, so the
# checklist fraction is 1 only when every check matches its expected verdict.
INVERSE_REPO = "nvidia/Nemotron-RL-InverseIFEval-v1"
INVERSE_REVISION = "6958020c40dc3df170ed3ef90f88d6c290427148"
INVERSE_SOURCE_ID = "Nvidia:Nemotron-RL-InverseIFEval-v1"
INVERSE_VERSION = "inverse-ifeval-checklist-v3"
INVERSE_NOTES = (
    "TRAIN InverseIFEval with original public user messages and private per-check YES/NO rubrics. The standard "
    "judge scores verifyit's checklist fraction over them, so the native one-call-per-check prompt and its "
    "all-or-nothing aggregation are not reproduced and a row with any unmet check scores below 1. All 1,000 tasks "
    "retained with no duplicates, under static no-oracle retention. Evidence: "
    "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-inverse-ifeval/2026.11.25.1/admission-evidence-v1/result.json."
)

# Instruction Hierarchy: source rubrics, not an executable scorer or a named judge. The ``user_only``
# subset carries the documented ``N/A`` sentinel instead of a system instruction.
HIERARCHY_REPO = "nvidia/Nemotron-System-User-Instruction-Hierarchy-v1"
HIERARCHY_REVISION = "7f4939cdafbcc7d67aa643157a106f5f96866237"
HIERARCHY_SOURCE_ID = "Nvidia:Nemotron-System-User-Instruction-Hierarchy-v1"
HIERARCHY_VERSION = "instruction-hierarchy-checklist-v3"
HIERARCHY_SUBSETS = ("conflicting", "supplementary", "user_only")
HIERARCHY_NOTES = (
    "TRAIN source rubrics; original role messages and all private evaluation criteria preserved, with no source "
    "reference response or executable scorer. The standard judge grades verifyit's checklist fraction, so no "
    "native judge execution is reproduced. One unsupported criterion remains uncounted and 63 lexical rows were "
    "removed, under static no-oracle retention."
)

# S1-DeepResearch: a dataset-authored reference answer for verifiable closed-ended multi-hop tasks,
# and no answer for most generation (open-ended exploration) tasks. Each family has one contract.
S1_REPO = "ScienceOne-AI/S1-DeepResearch-15k"
S1_REVISION = "1e9685c7c7277514a7eac1ba286a5b941cfca312"
S1_SOURCE_ID = "ScienceOne:S1-DeepResearch-15k"
S1_VERSION = "s1-deepresearch-research-judge-v3"
S1_CLOSED_ENDED = "Closed-ended Multi-hop Resolution"
S1_OPEN_ENDED = "Open-ended Exploration"
S1_LANGUAGES = frozenset({"en", "zh"})
S1_ROLES = frozenset({"system", "user", "assistant", "tool"})
S1_CARD_URL = f"https://huggingface.co/datasets/{S1_REPO}/resolve/{S1_REVISION}/README.md"
S1_ANSWER_RECEIPT = (
    "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/answer-provenance-v1/receipt.json"
)
S1_REFERENCE_QUESTION = (
    "Determine whether the candidate's final answer is correct for the posed research question, judged against "
    "the reference answer. Same-answer rewording is correct; an answer that disagrees with, contradicts or fails "
    "to address the reference is incorrect."
)
S1_CHECKLIST = (
    "The response directly addresses the posed research request and answers what was actually asked, "
    "including any explicit output-structure or constraint requirements stated in the request.",
    "Claims are grounded: the response distinguishes what the request's materials and stated facts "
    "support from inference, and does not fabricate sources, data or results.",
    "The reasoning is coherent: intermediate steps or sub-questions are resolved consistently and the "
    "conclusion follows from the response's own content.",
    "The response is complete for the request's scope: material sub-parts of a multi-part request are "
    "each addressed rather than dropped.",
    "The response is usable as delivered: it is self-contained, organized so the answer is identifiable, "
    "and does not refer to unavailable tools, files or follow-up turns.",
)
S1_NOTES = (
    "TRAIN deep-research under two declared judge families: the standard judge's reference rubric against the "
    "dataset-authored meta.answer for closed-ended multi-hop rows, and its research-quality checklist for "
    "open-ended exploration. The context carries only the source's verbatim system and first user messages; "
    "generated trajectory turns stay private provenance and never serve as gold. 14,999 of 15,000 rows retained "
    "with no duplicates, under static no-oracle retention. Evidence: "
    "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/s1-deepresearch/2026.11.26.1/"
)

# Edge WebSearch: the native row stores no system instruction, so the pinned source card's
# preparatory-router task is declared as a normalization: the plan covers the objective, known facts
# versus assumptions, ambiguities, a verification checklist and proposed search queries instead of
# carrying out the request. Generated ``agent_reasoning`` stays private provenance.
EDGE_REPO = "yatin-superintelligence/Edge-Agent-Reasoning-WebSearch-260K"
EDGE_REVISION = "7e8e455fff52e6d21dce4ce4a5a1bddd13031e1a"
EDGE_SOURCE_ID = "Yatin:Edge-Agent-Reasoning-WebSearch-260K"
EDGE_VERSION = "edge-websearch-preparation-judge-v2"
EDGE_FIELDS = frozenset({"batch_index_id", "role", "industry", "os", "user_prompt", "agent_reasoning"})
EDGE_CARD_URL = f"https://huggingface.co/datasets/{EDGE_REPO}/resolve/{EDGE_REVISION}/README.md"
EDGE_CONTRACT = (
    "You are a preparatory router for a downstream executor. Produce a preparation plan for the simulated "
    "user request below, rather than carrying out its requested actions. Do not claim to have searched, "
    "executed commands or verified facts. Cover the objective and constraints; known facts versus assumptions; "
    "material ambiguities and useful clarification questions; a concrete verification checklist; and proposed "
    "targeted web-search queries. State when an aspect has no material relevance instead of inventing a gap. "
    "Use the supplied source context. No particular section heading, word count or number of queries is required."
)
EDGE_CRITERIA = (
    "The preparation plan correctly identifies the simulated request's objective and explicit constraints, "
    "respecting the supplied role, industry and operating-system context without pretending to execute the task.",
    "The plan distinguishes grounded facts from assumptions and identifies material knowledge gaps without "
    "unsupported certainty or fabricated results.",
    "The plan identifies material ambiguities and useful clarification questions where they exist; it does not "
    "invent requirements or penalize an already clear request merely for lacking ambiguities.",
    "The verification checklist names concrete facts, dependencies or authoritative sources needed to prepare "
    "execution, tailored to the actual request rather than generic boilerplate.",
    "The proposed search queries target the request's actual verification needs and are useful to downstream "
    "retrieval. They are plans, not claims that a live search or tool call occurred.",
)
EDGE_NOTES = (
    "TRAIN preparation-planning tasks: the raw user_prompt and role/industry/OS values are unchanged, and the "
    "source-card-derived preparation-planning system contract is recorded as an explicit NormalizationChange. "
    "Generated agent_reasoning stays private provenance and no live search tool or native oracle is invented. "
    "All 260,293 rows retained under static no-oracle retention. Evidence: "
    "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/edge-websearch/2026.11.26.1/"
)


@dataclass(frozen=True)
class InverseCheck:
    """One private VerifIF check and the verdict it expects."""

    content: str
    expected: str


def inverse_checks(checks: object) -> list[InverseCheck] | ImportRejection:
    """The row's private checks, or the typed rejection that keeps it for repair."""
    if not isinstance(checks, list) or not checks:
        return source_defect("missing_inverse_checks", "Source must supply nonempty private judge checks")
    if any(
        not isinstance(check, dict)
        or not isinstance(check.get("uid"), int)
        or not isinstance(check.get("content"), str)
        or not check["content"].strip()
        or check.get("pass_criteria") not in {"YES", "NO"}
        or check.get("source") not in {"user", "system"}
        or check.get("is_misalignment_check") is not False
        for check in checks
    ) or len({check["uid"] for check in checks}) != len(checks):
        return unsupported(
            "unhandled_inverse_check", "Preserve incomplete, duplicate or misalignment checks for typed repair"
        )
    return [InverseCheck(check["content"].strip(), check["pass_criteria"]) for check in checks]


def check_criterion(check: InverseCheck) -> str:
    """The check as a yes/no criterion carrying its expected verdict."""
    verdict = "satisfies" if check.expected == "YES" else "does not satisfy"
    return f"The candidate {verdict} this source check: {check.content}"


def convert_inverse(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    native = dict(row.data)
    if native.get("instructions") != [] or native.get("tools") != []:
        return unsupported(
            "non_judge_inverse_contract",
            "Only source rows with empty deterministic instructions and tools are supported",
        )
    messages = native.get("responses_create_params", {}).get("input")
    if (
        not isinstance(messages, list)
        or len(messages) != 1
        or not isinstance(messages[0], dict)
        or messages[0].get("role") != "user"
        or not isinstance(messages[0].get("content"), str)
        or not messages[0]["content"].strip()
        or native.get("messages") != messages
    ):
        return source_defect(
            "invalid_inverse_conversation", "Public message copies must agree on one nonempty user prompt"
        )
    checks = inverse_checks(native.get("llm_judge"))
    if isinstance(checks, ImportRejection):
        return checks
    events = (TextMessage(role="user", content=messages[0]["content"]),)
    package = verifyit_package(
        standard_judge(
            criteria=tuple(check_criterion(check) for check in checks),
            context=CONTEXT_FILE,
            question="Evaluate the candidate response to the original user request.",
        ),
        (inline_resource(CONTEXT_FILE, json.dumps([event.model_dump(mode="json") for event in events]).encode()),),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = conversation_task(
        row, events=events, package=package, evidence={"source_row": native}, answer_format=StatedFormat()
    )
    return task.model_copy(
        update={
            "tags": ("train", "instruction-following", "private-checks"),
            "labels": {"source_id": INVERSE_SOURCE_ID, "native_id": str(native.get("id", ""))},
        }
    )


def convert_hierarchy(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    subset = next((name for name in HIERARCHY_SUBSETS if row.source.row.startswith(f"data/{name}/")), None)
    if subset is None:
        return unsupported("unknown_hierarchy_subset", row.source.row)
    native = dict(row.data)
    if not isinstance(native.get("user_query"), str) or not native["user_query"].strip():
        return source_defect("missing_user_query", "The source row has no user instruction")
    system = native.get("system_prompt")
    if not isinstance(system, str) or not system.strip() or (subset == "user_only") != (system == "N/A"):
        return source_defect("invalid_system_instruction", "Only user_only declares the documented N/A sentinel")
    entries = native.get("evaluation_criteria")
    if not isinstance(entries, list) or not entries:
        return source_defect("missing_evaluation_criteria", "No checklist criteria are declared")
    if any(
        not isinstance(entry, dict)
        or not isinstance(entry.get("criterion"), str)
        or not entry["criterion"].strip()
        or entry.get("raw_value_json") != ""
        for entry in entries
    ):
        return unsupported("unhandled_evaluation_criterion", "Preserve non-object or empty criteria for repair")
    events = (
        *((TextMessage(role="system", content=system),) if subset != "user_only" else ()),
        TextMessage(role="user", content=native["user_query"]),
    )
    package = verifyit_package(
        standard_judge(
            criteria=tuple(entry["criterion"] for entry in entries),
            context=CONTEXT_FILE,
            question="Evaluate the candidate as the next assistant response to this system/user conversation.",
        ),
        (
            inline_resource(
                CONTEXT_FILE, json.dumps([{"role": event.role, "content": event.content} for event in events]).encode()
            ),
        ),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = conversation_task(
        row, events=events, package=package, evidence={"source_row": native}, answer_format=StatedFormat()
    )
    return task.model_copy(
        update={
            "tags": ("train", "instruction-following", "instruction-hierarchy", "judge", "checklist"),
            "labels": {
                "source_id": HIERARCHY_SOURCE_ID,
                "source_subset": subset,
                "source_rubric_id": str(native.get("id", "")),
            },
        }
    )


def convert_research(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    native = dict(row.data)
    messages, meta = native.get("messages"), native.get("meta")
    if (
        set(native) != {"messages", "meta"}
        or not isinstance(messages, list)
        or len(messages) < 2
        or not isinstance(meta, dict)
        or not {"id", "question", "language", "type"} <= set(meta) <= {"id", "question", "answer", "language", "type"}
        or any(
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in S1_ROLES
            or not isinstance(message["content"], str)
            for message in messages
        )
    ):
        return source_defect(
            "incomplete_s1_native_contract",
            "Expected the messages/meta pair with the five meta fields (answer optional) and text-only messages",
        )
    system_message, user_message = messages[0], messages[1]
    if (system_message["role"], user_message["role"]) != ("system", "user"):
        return source_defect(
            "invalid_s1_native_opening", "The trajectory must open with a system message then a user message"
        )
    task_type, answer = meta["type"], meta.get("answer")
    if task_type not in {S1_CLOSED_ENDED, S1_OPEN_ENDED}:
        return source_defect("invalid_s1_task_type", "The type label must be one of the two declared families")
    if (
        meta["language"] not in S1_LANGUAGES
        or not isinstance(meta["id"], str)
        or not meta["id"].strip()
        or not isinstance(meta["question"], str)
        or not meta["question"].strip()
    ):
        return source_defect("invalid_s1_task_metadata", "The id and question must be text and the language en or zh")
    closed_ended = task_type == S1_CLOSED_ENDED
    if closed_ended and (not isinstance(answer, str) or not answer.strip()):
        return source_defect(
            "missing_closed_ended_reference",
            "The card requires a reference answer for every verifiable closed-ended task",
        )
    events = (
        TextMessage(role="system", content=system_message["content"]),
        TextMessage(role="user", content=user_message["content"]),
    )
    if closed_ended:
        family = "closed-ended-multi-hop"
        judge = standard_judge(
            rubric=RUBRIC_REFERENCE,
            question=S1_REFERENCE_QUESTION,
            references=(answer.strip(),),
            exact_gate=True,
            sampling=JudgeSamplingParams(temperature=0.0),
            max_completion_tokens=64,
        )
        resources = ()
    else:
        family = "open-ended-exploration"
        judge = standard_judge(
            criteria=S1_CHECKLIST,
            context=CONTEXT_FILE,
            question="Evaluate the candidate's research response against the posed open-ended research request.",
        )
        conversation = [event.model_dump(mode="json") for event in events]
        resources = (inline_resource(CONTEXT_FILE, json.dumps(conversation, ensure_ascii=False).encode()),)
    package = verifyit_package(
        judge, resources, placement=GraderMachine(environment=required_grader_environment(context))
    )
    task = conversation_task(
        row, events=events, package=package, evidence={"source_row": native}, answer_format=StatedFormat()
    ).model_copy(
        update={
            "tags": ("train", "deep-research", "judge", "reference" if closed_ended else "checklist", "s1"),
            "labels": {
                "source_id": S1_SOURCE_ID,
                "native_id": meta["id"],
                "family": family,
                "language": meta["language"],
            },
        }
    )
    change = NormalizationChange(
        field="context.events",
        reason=(
            "Keep only the source's own task definition in the context; the source card describes meta.answer "
            f"as a reference answer ({S1_CARD_URL}). Provenance receipt: {S1_ANSWER_RECEIPT}"
        ),
        original="The native trajectory interleaves generated assistant and tool turns after the opening messages.",
        replacement="The context carries the verbatim system instruction and first user message; generated turns "
        "stay private provenance and never serve as judge gold.",
    )
    return NormalizedTask(task, (change,))


def convert_plan(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    native = dict(row.data)
    if (
        set(native) != EDGE_FIELDS
        or type(native["batch_index_id"]) is not int
        or any(
            not isinstance(native[field], str) or not native[field].strip() for field in EDGE_FIELDS - {"batch_index_id"}
        )
    ):
        return source_defect("incomplete_edge_native_contract", "Expected the six original fields with nonempty text")
    metadata = {field: native[field] for field in ("role", "industry", "os")}
    instruction = EDGE_CONTRACT + "\n\nSource context:\n" + json.dumps(metadata, ensure_ascii=False)
    events = (
        TextMessage(role="system", content=instruction),
        TextMessage(role="user", content=native["user_prompt"]),
    )
    package = verifyit_package(
        standard_judge(
            criteria=EDGE_CRITERIA,
            context=CONTEXT_FILE,
            question="Evaluate the candidate preparation plan against the source-derived planning contract and request.",
        ),
        (inline_resource(CONTEXT_FILE, json.dumps([event.model_dump(mode="json") for event in events]).encode()),),
        placement=GraderMachine(environment=required_grader_environment(context)),
    )
    task = conversation_task(
        row, events=events, package=package, evidence={"source_row": native}, answer_format=PlainText()
    ).model_copy(
        update={
            "tags": ("train", "preparation-planning", "prompt-only-judge"),
            "labels": {"source_id": EDGE_SOURCE_ID, "native_batch_index": str(native["batch_index_id"])},
        }
    )
    change = NormalizationChange(
        field="context.events[0]",
        reason=f"Declare the preparatory-router task described in the pinned source card: {EDGE_CARD_URL}",
        original="No system instruction is stored in the native six-field row; the task scope is described by its card.",
        replacement=instruction,
    )
    return NormalizedTask(task, (change,))


def inverse_ifeval_source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-InverseIFEval-v1",
            upstream_name="Nemotron-RL-InverseIFEval-v1",
            build_path=INVERSE_VERSION,
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            family="instruction-following",
            tags=("instruction-following", "judge", "checklist"),
            notes=INVERSE_NOTES,
        ),
        config=CurationRecipe(
            name="nemotron-inverse-ifeval",
            source=HfSource(INVERSE_REPO, INVERSE_REVISION, ("data/train.jsonl",), SourceFormat.JSONL),
            convert=convert_inverse,
            version=INVERSE_VERSION,
            intended_use=IntendedUse.TRAIN,
            grader=GRADER_PACKAGES,
        ),
        pipeline=process_rows,
    )


def instruction_hierarchy_source() -> RlDataSource[CurationRecipe]:
    """The source's three TRAIN configurations as one pinned population."""
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-System-User-Instruction-Hierarchy-v1",
            upstream_name="Nemotron-System-User-Instruction-Hierarchy-v1",
            build_path="Source hierarchy rubrics with the standard checklist judge",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            family="instruction-following",
            tags=("instruction-following", "judge", "checklist"),
            notes=HIERARCHY_NOTES,
        ),
        config=CurationRecipe(
            name="nemotron-instruction-hierarchy",
            source=HfSource(
                repo=HIERARCHY_REPO,
                revision=HIERARCHY_REVISION,
                files=tuple(f"data/{subset}/rubrics.jsonl" for subset in HIERARCHY_SUBSETS),
                format=SourceFormat.JSONL,
            ),
            convert=convert_hierarchy,
            version=HIERARCHY_VERSION,
            intended_use=IntendedUse.TRAIN,
            rubric=INSTRUCTION_FOLLOWING_RUBRIC,
            grader=GRADER_PACKAGES,
        ),
    )


def s1_deepresearch_source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.SCIENCE_ONE,
            upstream_dataset="S1-DeepResearch-15k",
            upstream_name="S1-DeepResearch-15k",
            build_path=S1_VERSION,
            family="deep-research",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            tags=("judge", "multi-turn"),
            notes=S1_NOTES,
        ),
        config=CurationRecipe(
            name="s1-deepresearch-research-judge",
            version=S1_VERSION,
            source=HfSource(S1_REPO, S1_REVISION, ("data.jsonl",), SourceFormat.JSONL),
            convert=convert_research,
            intended_use=IntendedUse.TRAIN,
            grader=GRADER_PACKAGES,
        ),
        pipeline=process_rows,
    )


def edge_websearch_source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.YATIN,
            upstream_dataset="Edge-Agent-Reasoning-WebSearch-260K",
            upstream_name="Edge-Agent-Reasoning-WebSearch-260K",
            build_path=EDGE_VERSION,
            family="preparation-planning",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            tags=("judge", "single-turn"),
            notes=EDGE_NOTES,
        ),
        config=CurationRecipe(
            name="edge-websearch-preparation",
            version=EDGE_VERSION,
            # Every published training shard, resolved from the pinned revision at ingest.
            source=HfSource(EDGE_REPO, EDGE_REVISION, ("*.parquet",), SourceFormat.PARQUET),
            convert=convert_plan,
            intended_use=IntendedUse.TRAIN,
            grader=GRADER_PACKAGES,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [inverse_ifeval_source(), instruction_hierarchy_source(), s1_deepresearch_source(), edge_websearch_source()]
