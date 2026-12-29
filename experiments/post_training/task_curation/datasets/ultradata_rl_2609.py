# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""openbmb/UltraData-RL-2609 short-answer verifiable-reward RL slices.

The pinned release is the MiniCPM5-2B RL corpus from UltraData's L3 refinement
stage. Each JSONL row is one verifiable task carrying ``uuid``, ``query``,
``ground_truth``, ``source`` and ``domain``, and the release splits that schema
into four configs: ``Math``, ``Knowledge``, ``Long-Context`` and ``Code``. This
module declares the two short-answer configs.

Math rows ask for a step-by-step solution with the final answer in
``\\boxed{}`` and carry one extractable reference, so the verifyit symbolic
comparator grades the reply. Knowledge rows mix numeric, short-phrase and
full-sentence references, so the standard judge compares the reply with the
reference and returns the verdict. The judge runs without the reference rubric's
exact gate, because a control decided by that gate never reaches the model and
the pipeline records it as an unverified judge control.

``Long-Context`` and ``Code`` are not declared here. A Long-Context row averages
197 KB of document in its query, so its converted artifact is 6.2 GB and the
single-process dedup stage exhausts a 64 GB worker; it needs the sharded
pipeline. Code rows are 184 GB across twelve files and need an execution-based
grader rather than a reference answer.

The release card declares Apache-2.0 and keeps the upstream MIT, CC BY 4.0 and
CC BY-SA 4.0 terms for derived content; every one of those licenses is permitted.
The same card also forbids reposting, mirroring or re-hosting its artifacts
without prior written permission, so both sources declare ``PRIVATE_ALWAYS``:
the rows serve training, and the Atlas shows their counts, statuses and receipts
instead of ever republishing task text, prompts, answers or samples.
"""

from collections.abc import Callable, Mapping

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import answer_task, math_answer_task, source_defect
from taskcompendium.models import PlainText, StatedFormat, TaskSpec, verifyit_spec
from taskcompendium.pipeline.controls import answer_reply, reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from verifyit.spec import RUBRIC_REFERENCE, JudgeSamplingParams, JudgeSpec

from experiments.post_training.task_curation.datasets.nemotron_ultra.components import standard_judge
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

DATASET = "UltraData-RL-2609"
REPO = "openbmb/UltraData-RL-2609"
REVISION = "e6ecfa733708a4c54b5a98c3ca0fd16fc6923790"
README_SHA256 = "c9e13e938e28adeb3e5529f5c78b2f81d060044eb6d645964dc2dcdae910e556"
README_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
CARD_LICENSE_IDS = ("apache-2.0",)
UPSTREAM_LICENSE_IDS = ("mit", "cc-by-4.0", "cc-by-sa-4.0")
CARD_LICENSE_QUOTE = ("license:", "- apache-2.0")
UPSTREAM_TERMS_QUOTE = (
    "Upstream datasets are licensed under MIT, CC BY 4.0 and CC BY-SA 4.0, which continue to apply to content "
    "derived from them.",
    "Apache 2.0 does not override those terms.",
)
REDISTRIBUTION_TERMS_KIND = "readme_redistribution_terms"
REDISTRIBUTION_TERMS_QUOTE = (
    "No unauthorized unchanged redistribution: Without prior written permission from the original authors (or this "
    "organization), any institution, organization, or third-party platform is strictly prohibited from directly "
    "reposting, mirroring, re-hosting, or commercially repackaging and republishing any artifacts of this project in "
    "any form.",
)
VERSION = "2026.12.26.1"
MATH_VERSION = "2026.12.29.1"
RESOLVED_AT = "2026-12-26T12:00:00+00:00"

MATH = "Math"
KNOWLEDGE = "Knowledge"

MATH_FILES = (
    "data/Math/Math_part-1-of-4.jsonl",
    "data/Math/Math_part-2-of-4.jsonl",
    "data/Math/Math_part-3-of-4.jsonl",
    "data/Math/Math_part-4-of-4.jsonl",
)
KNOWLEDGE_FILES = (
    "data/Knowledge/Knowledge_part-1-of-2.jsonl",
    "data/Knowledge/Knowledge_part-2-of-2.jsonl",
)

# The standard judge reasons before it states a verdict, so a small budget truncated it to no verdict.
REFERENCE_JUDGE_COMPLETION_TOKENS = 2048

MATH_RUBRIC = """
Preserve the problem statement, its units and its requested answer form; the boxed reference answer is the key.

Difficulty is not a defect. Check that the reference answer actually solves the stated problem.
"""

KNOWLEDGE_RUBRIC = """
Preserve the question and its reference answer; the reference is the key rather than a preferred phrasing.

A reference that names a value in words or symbols is still one answer; check that it answers what was asked.

Difficulty is not a defect. A reference that does not answer the question is a concrete mismatch.
"""

NOTES = (
    "TRAIN {config} config of the pinned openbmb/UltraData-RL-2609 RL release: the row's own query is the solver "
    "prompt and its ground_truth the reference. {grading} No source solution or assistant turn is reproduced. The "
    "card forbids reposting or re-hosting its artifacts without written permission, so the source is private-always: "
    "Marin never republishes its content."
)
MATH_GRADING = "The verifyit math comparator grades the last boxed answer against that reference."
JUDGE_GRADING = "The standard judge compares the reply with that reference and returns the verdict."


def license_receipt(source_id: str) -> LicenseReceipt:
    """The pinned card's Apache-2.0 release license, the upstream terms it keeps, and its no-reposting clause."""
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=README_URL,
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=list(CARD_LICENSE_IDS),
                quoted_lines=list(CARD_LICENSE_QUOTE),
            ),
            LicenseEvidence(
                url=README_URL,
                kind="readme_upstream_terms",
                sha256=README_SHA256,
                license_ids=list(UPSTREAM_LICENSE_IDS),
                quoted_lines=list(UPSTREAM_TERMS_QUOTE),
            ),
            # The card's separate no-reposting clause governs publication, not the
            # training use the licenses above grant. It is recorded here so the
            # receipt carries it, and the sources declare PRIVATE_ALWAYS so no
            # content of theirs is ever republished.
            LicenseEvidence(
                url=README_URL,
                kind=REDISTRIBUTION_TERMS_KIND,
                sha256=README_SHA256,
                license_ids=[],
                quoted_lines=list(REDISTRIBUTION_TERMS_QUOTE),
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _evidence(row: RawRow) -> Mapping[str, object]:
    native = row.data
    return {key: native[key] for key in ("uuid", "source", "domain") if key in native}


def _query_and_reference(row: RawRow) -> tuple[str, str] | ImportRejection:
    query, reference = row.data.get("query"), row.data.get("ground_truth")
    if not isinstance(query, str) or not query.strip():
        return source_defect("missing_query", "The pinned row has no nonempty query")
    if not isinstance(reference, str) or not reference.strip():
        return source_defect("missing_reference", "The pinned row has no nonempty ground_truth")
    return query.strip(), reference.strip()


def _tagged(task: TaskSpec, config: str, tags: tuple[str, ...]) -> TaskSpec:
    return task.model_copy(update={"tags": ("train", *tags), "labels": {**task.labels, "config": config}})


def convert_math(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """A Math row: the source prompt as asked, graded against its boxed reference."""
    pair = _query_and_reference(row)
    if isinstance(pair, ImportRejection):
        return pair
    query, reference = pair
    task = math_answer_task(row, prompt=query, answer=reference, evidence=_evidence(row), answer_format=StatedFormat())
    if isinstance(task, ImportRejection):
        return task
    return _tagged(task, MATH, ("math", "short-answer"))


def reference_judge(query: str, reference: str) -> JudgeSpec:
    """The standard judge's reference verdict over one source question and its answer."""
    return standard_judge(
        rubric=RUBRIC_REFERENCE,
        question=query,
        references=(reference,),
        exact_gate=False,
        sampling=JudgeSamplingParams(temperature=0.0),
        max_completion_tokens=REFERENCE_JUDGE_COMPLETION_TOKENS,
    )


def reference_golden(task: TaskSpec) -> Reply | None:
    """The task's own reference answer as the known-correct control submission.

    A judge task submits its reference verbatim so the judge can return a verdict on it;
    every other task uses verifyit's own reference reply.
    """
    spec = verifyit_spec(task.grader)
    if isinstance(spec, JudgeSpec) and spec.references:
        return answer_reply(task, spec.references[0])
    return reference_reply(task)


CONTROLS = Controls(golden=reference_golden)


def convert_knowledge(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """A Knowledge row: the source question graded against its short or sentence reference."""
    pair = _query_and_reference(row)
    if isinstance(pair, ImportRejection):
        return pair
    query, reference = pair
    task = answer_task(
        row, prompt=query, spec=reference_judge(query, reference), evidence=_evidence(row), answer_format=PlainText()
    )
    return _tagged(task, KNOWLEDGE, ("knowledge", "stem"))


def _source(
    *,
    config: str,
    files: tuple[str, ...],
    convert: Callable[[RawRow, ConversionContext], TaskSpec | ImportRejection],
    family: str,
    tags: tuple[str, ...],
    rubric: str,
    grading: str,
    version: str = VERSION,
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            origin=SourceOrigin.OPENBMB,
            upstream_dataset=DATASET,
            upstream_name=REPO,
            subset=config,
            build_path=VERSION,
            data_restriction=DataRestriction.PRIVATE_ALWAYS,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            license_receipt=license_receipt(source_identifier(SourceOrigin.OPENBMB, DATASET, config, None)),
            family=family,
            tags=("rlvr", "single-turn", "license:apache-2.0", "gym/ultradata_rl_2609", *tags),
            notes=NOTES.format(config=config, grading=grading),
        ),
        config=CurationRecipe(
            name=f"ultradata-rl-2609-{config.lower()}",
            source=HfSource(REPO, REVISION, files, SourceFormat.JSONL),
            convert=convert,
            version=version,
            intended_use=IntendedUse.TRAIN,
            rubric=rubric,
            controls=CONTROLS,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source(
            config=MATH,
            files=MATH_FILES,
            convert=convert_math,
            family="math-answer",
            tags=("math",),
            rubric=MATH_RUBRIC,
            grading=MATH_GRADING,
            version=MATH_VERSION,
        ),
        _source(
            config=KNOWLEDGE,
            files=KNOWLEDGE_FILES,
            convert=convert_knowledge,
            family="qa-short-answer",
            tags=("knowledge", "llm-judge"),
            rubric=KNOWLEDGE_RUBRIC,
            grading=JUDGE_GRADING,
        ),
    ]
