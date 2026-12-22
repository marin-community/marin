# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve the standalone QA-abstention and formatting source contracts.

One pinned NeMo Gym revision declares all three families. The formatting families grade
through the source's own deterministic verifier; only semantic abstention rows consult the
``MEDIUM`` judge, with the native prompt, temperature 0 and the 64-token cap.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

from finestore.rl.curation import OracleValidation
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.convert.nemotron_ultra import BlendRequest, text_request
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage
from taskcompendium.models import (
    FileReward,
    GraderMachine,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import EmptyOutputPolicy, JudgeSamplingParams

from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.judges import MEDIUM_JUDGE
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
GYM_REVISION = "e597c962af405a9c2c6aa91296be51fdcc2f44bb"
GRADER_IMAGE = (
    "ghcr.io/marin-community/iris-task@sha256:c646ef8b571571edfc96c75fd9c8cc712ad286b61b33781070bdc29ab9f9a6ab"
)
VERSION = "standalone-nemotron-qa-formatting-native-v1"
JUDGE_GRADER_TIMEOUT = 7200.0
"""The branch ran these graders without a script timeout; main's grader model requires a bound.

The script's own transport budget (1800 s for the MEDIUM tier) still terminates a hung endpoint,
so the bound only has to be generous enough not to cut a legitimate semantic-judge call short.
"""
SOURCES = {
    "abstention": ("Nemotron-RL-QA-Abstention-v1", "7c2ead1dcfd549874c106c0da8a24554cc4dc746", "data/train.jsonl"),
    "freeform": (
        "Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1",
        "cc50bed77acc58bd710499402c8903c873db3577",
        "ds2_freeform_train.jsonl",
    ),
    "citation": (
        "Nemotron-RL-Instruction-Following-Citation-Formatting-v1",
        "06ef53e2f2ddbac6b7c45dba9f522e3ce3b02584",
        "ds3_citation_train.jsonl",
    ),
}
NATIVE_MODULE_PATH = "experiments/post_training/task_curation/datasets"
FORMAT_MODULE = "nemotron_ultra/scorers/skyrl_gym/envs/nemotron_ultra/format_verification.py"
ABSTENTION_PROMPT = "nemotron_ultra/scorers/skyrl_gym/envs/nemotron_ultra/abstention_prompt.txt"
"""The Gym abstention prompt main's Ultra scorers already vendor at this revision."""
SCORER_PACKAGE_PATHS = (
    "experiments",
    "experiments/post_training",
    "experiments/post_training/task_curation",
    NATIVE_MODULE_PATH,
    f"{NATIVE_MODULE_PATH}/nemotron_ultra",
    f"{NATIVE_MODULE_PATH}/nemotron_ultra/scorers",
    f"{NATIVE_MODULE_PATH}/nemotron_ultra/scorers/skyrl_gym",
    f"{NATIVE_MODULE_PATH}/nemotron_ultra/scorers/skyrl_gym/envs",
    f"{NATIVE_MODULE_PATH}/nemotron_ultra/scorers/skyrl_gym/envs/nemotron_ultra",
)
# The retained-release records at
# open-athena/marin-rl-data-atlas-registry record each family's measured conversion
# (9,525 citation / 9,036 freeform / 3,150 abstention tasks) and the SAMPLE review
# behind the admission; the notes below reproduce the served provenance.
SERVED_NOTES = {
    "citation": (
        "TRAIN citation formatting: the original native user prompts, role metadata and the source's own "
        "system instructions are preserved verbatim; the tasks grade through deterministic native format "
        "verifiers (no judge), so no judge execution is claimed or needed. Standard lexical retention removed "
        "0 input row(s); no within-source duplicates. Canonical static retention covers all 9,525 current-pin "
        "tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed "
        "100/100, found 16 issues and 0 unavailable; Result some_issues; findings remain verbatim. The content "
        "survey measured ten neighbors and the recorded disposition acknowledges the four family pairs: the "
        "Ultra SFT components carry these sources' prompts verbatim (40/40 inspected pairs identical) and the "
        "TaskTrove freeform/citation cohorts rephrase the shared upstream questions (0/40 identical); retain "
        "both, no double-counting. Quality never vetoes admission. Evidence: "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/"
        "admission-evidence-citation-v1/result.json and "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/"
        "consumer-binding-citation-v1/result.json."
    ),
    "freeform": (
        "TRAIN freeform formatting: the original native user prompts, role metadata and the source's own "
        "system instructions are preserved verbatim; the tasks grade through deterministic native format "
        "verifiers (no judge), so no judge execution is claimed or needed. Standard lexical retention removed "
        "1 input row(s); no within-source duplicates. Canonical static retention covers all 9,036 current-pin "
        "tasks under the no-oracle policy, executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed "
        "100/100, found 7 issues and 0 unavailable; Result good; findings remain verbatim. The content survey "
        "measured ten neighbors and the recorded disposition acknowledges the four family pairs: the Ultra SFT "
        "components carry these sources' prompts verbatim (40/40 inspected pairs identical) and the TaskTrove "
        "freeform/citation cohorts rephrase the shared upstream questions (0/40 identical); retain both, no "
        "double-counting. Quality never vetoes admission. Evidence: "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/"
        "admission-evidence-freeform-v1/result.json and "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/formatting/2026.11.26.1/"
        "consumer-binding-freeform-v1/result.json."
    ),
    "abstention": (
        "TRAIN abstention only: the original 3,150-task native train split with the original abstention prompt, "
        "private native A/B/C rewards 1/0/0.5 and the native MEDIUM genrm judge (temperature 0, top_p 1, "
        "64-token cap) preserved at Gym e597c962; the boxed-answer and grade parsing bodies are unchanged. No "
        "exact-only replacement, agent budget or native oracle is invented. Source user prompts and all "
        "retained TaskSpec/runtime bytes are preserved. Standard lexical retention removed zero of 3,150 input "
        "rows; no within-source duplicates. Canonical static retention covers all 3,150 current-pin tasks under "
        "the no-oracle policy, with executability unmeasured. Fresh seed-zero V4 SAMPLE reviewed 99/100, found "
        "2 issues and one unavailable; Result some_issues; both findings remain verbatim in the SAMPLE receipt. "
        "The content survey measured ten neighbors: seven distinct and three partial pairs with the admitted "
        "Nemotron-Ultra SFT abstention components. Training mixes must not treat the routes as independent "
        "abstention data or double-count the shared content; labels, digests and inputs are unchanged. This "
        "records loader and launch binding, not a live judge response or executable-grader qualification. "
        "Evidence: "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/"
        "admission-evidence-v1/result.json and "
        "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/qa-abstention/2026.11.26.1/"
        "consumer-binding-v1/result.json."
    ),
}


def convert_native(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    native = dict(row.data)
    request = text_request(
        native, ("abstention_simple_agent", "freeform_formatting_simple_agent", "citation_format_simple_agent")
    )
    if not isinstance(request, BlendRequest):
        return request
    if native.get("tools", []) or (
        "messages" in native and native["messages"] != native["responses_create_params"]["input"]
    ):
        return source_defect("inconsistent_native_request", "Native message copies must agree and tools must be empty")
    config = {"family": "formatting", "gym_revision": GYM_REVISION}
    judge = None
    if request.agent == "abstention_simple_agent":
        question, answer = native.get("question"), native.get("answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str) or not answer.strip():
            return source_defect("missing_abstention_target", "Native semantic QA requires its question and target")
        config.update(family="abstention", question=question, answer=answer)
        judge = replace(
            MEDIUM_JUDGE,
            question=question,
            references=(answer,),
            sampling=JudgeSamplingParams(temperature=0.0),
            max_completion_tokens=64,
        )
    else:
        verifier = native.get("verifier")
        if not isinstance(verifier, dict) or verifier.get("type") not in {"regex", "inline_prose", "string_match"}:
            return unsupported(
                "unhandled_native_format_verifier", "Native verifier must name an implemented format rule"
            )
        pattern_field = "verify_regex" if verifier["type"] in {"regex", "inline_prose"} else "patterns"
        patterns = verifier.get(pattern_field, [])
        if not isinstance(patterns, list) or not all(isinstance(pattern, str) for pattern in patterns):
            return source_defect("invalid_native_patterns", "Native regex patterns must be a list of strings")
        try:
            for pattern in patterns:
                re.compile(pattern)
        except re.error as error:
            return source_defect("invalid_native_regex", str(error))
        config["verifier"] = verifier
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/tests",
        placement=GraderMachine(environment=required_grader_environment(context)),
        timeout=JUDGE_GRADER_TIMEOUT,
        reward=FileReward(files=(RewardFile(path="/app/verdict.json", format=RewardFileFormat.VERDICT_JSON),)),
        judge=judge,
        empty_output=EmptyOutputPolicy.GRADE,
    )
    resources = (
        # Explicit packages keep an installed experiments package from shadowing this bundle.
        *(inline_resource(f"{path}/__init__.py", b"") for path in SCORER_PACKAGE_PATHS),
        inline_resource("grade.py", (HERE / "qa_formatting_grade.py").read_bytes()),
        inline_resource(
            f"{NATIVE_MODULE_PATH}/qa_abstention_native.py", (HERE / "qa_abstention_native.py").read_bytes()
        ),
        inline_resource(f"{NATIVE_MODULE_PATH}/{FORMAT_MODULE}", (HERE / FORMAT_MODULE).read_bytes()),
        inline_resource(f"{NATIVE_MODULE_PATH}/{ABSTENTION_PROMPT}", (HERE / ABSTENTION_PROMPT).read_bytes()),
        inline_resource("config.json", json.dumps(config, ensure_ascii=False).encode()),
        inline_resource("source-row.json", json.dumps(native, ensure_ascii=False).encode()),
        inline_resource("GYM-LICENSE", (HERE / "nemotron_gym_LICENSE").read_bytes()),
    )
    task = conversation_task(row, events=request.context.events, package=GraderPackage(grader, resources))
    return task.model_copy(update={"tags": ("train", "native-qa-formatting"), "labels": {"gym_revision": GYM_REVISION}})


def source(family: str) -> RlDataSource[CurationRecipe]:
    name, revision, filename = SOURCES[family]
    return RlDataSource(
        info=SourceInfo(
            origin=SourceOrigin.NVIDIA,
            upstream_dataset=name,
            upstream_name=name,
            build_path=VERSION,
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            oracle_validation=OracleValidation.SKIPPED,
            notes=SERVED_NOTES[family],
        ),
        config=CurationRecipe(
            name="nemotron-standalone-" + family,
            source=HfSource("nvidia/" + name, revision, (filename,), SourceFormat.JSONL),
            convert=convert_native,
            version=VERSION,
            intended_use=IntendedUse.TRAIN,
            grader=Environment(image=GRADER_IMAGE),
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    """The three standalone native families, each at its own pinned upstream revision."""
    return [source(family) for family in SOURCES]
