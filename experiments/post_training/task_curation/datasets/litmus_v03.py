# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Litmus Bench v0.3 train split, graded by the pinned NeMo litmus scorer and SynClaw.

v0.3 carries the v0.2 short-answer property/ADME questions in the same NeMo shape plus new
agentic retrosynthesis rows that need the BioNeMo-SynClaw environment. The short-answer rows
are normalized to the v0.2 request layout and reuse the existing v0.2 conversion policy
(computed-descriptor families, rejecting ungraded answer types and unsupported tolerances).
Tier 7 retrosynthesis rows become SynClaw tool tasks over the pinned offline actor image and
verifier replay; the validation split is never read.
"""

import json
from pathlib import Path
from typing import Any, NoReturn

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import unsupported
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizedTask,
    RawRow,
    Reply,
)
from taskcompendium.runtime.resources import inline_resource
from taskcompendium.synclaw import SynClawTaskState, synclaw_requirement, synclaw_tools

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.litmus.tasks import AGENT
from experiments.post_training.task_curation.datasets.litmus.tasks import convert as litmus_convert
from experiments.post_training.task_curation.datasets.litmus.tasks import golden as litmus_golden
from experiments.post_training.task_curation.datasets.synclaw import runtime
from experiments.post_training.task_curation.datasets.synclaw.environment import (
    ACTOR_IMAGE,
    DATABASE_SHA256,
    GRADER_IMAGE,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-RL-litmus-bench-v0.3"
REPO = "nvidia/Nemotron-RL-litmus-bench-v0.3"
REVISION = "dc6300b25841ff35b45242c9e4fda20790ca9c8b"
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, "train", None)
README_SHA256 = "7f1c61749e980ce506b6af44a04a1f629a3db42258bccff1da59f40c4b7b7cee"
TIER7_FAMILY = "tier7_synclaw"
REQUIRED_CONFIG_KEYS = frozenset(
    {"target_smiles", "excluded_tools", "max_turns", "max_tool_calls", "max_tokens", "max_model_len"}
)
GRADE_SCRIPT = (Path(__file__).with_name("synclaw") / "image_runtime" / "grade.py").read_text(encoding="utf-8")


def license_receipt() -> LicenseReceipt:
    """The dataset card's two allowed data licenses at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T15:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-sa-4.0", "openmdw-1.1"],
                quoted_lines=["license:", "- cc-by-sa-4.0", "- openmdw-1.1"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def v03_row(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize one flat v0.3 short-answer row into the v0.2 NeMo request layout."""
    row = dict(data)
    messages = row.pop("messages")
    config = row.pop("task_config", None)
    if isinstance(config, str):
        config = json.loads(config)
    if config is not None and not isinstance(config, dict):
        raise ValueError("Litmus v0.3 task_config must be an object")
    normalized = {**row, **(config or {})}
    normalized["agent_ref"] = {"name": AGENT}
    normalized["responses_create_params"] = {"input": messages}
    return normalized


def decode(row: dict[str, Any], _context: ConversionContext) -> dict[str, Any]:
    if row.get("question_family") == TIER7_FAMILY:
        return dict(row)
    return v03_row(row)


def _budget(value: Any, name: str) -> int | str:
    if value == "inf":
        return value
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    raise ValueError(f"task_config.{name} must be a positive integer or 'inf', got {value!r}")


def _metadata(data: dict[str, Any]) -> dict[str, Any]:
    metadata = data.get("metadata")
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    if not isinstance(metadata, dict):
        raise ValueError("Tier 7 row metadata must be an object")
    return metadata


class _Tier7Rejection(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _reject(reason: str, detail: str) -> NoReturn:
    raise _Tier7Rejection(reason, detail)


def _tier7_config(data: dict[str, Any]) -> tuple[str, str, str, tuple[str, ...], dict[str, int | str]]:
    if data.get("question_family") != TIER7_FAMILY:
        _reject("unsupported_question_family", "Expected a Tier 7 SynClaw row")
    if (data.get("method"), data.get("answer_type"), data.get("property")) != (
        "agentic",
        "string",
        "retrosynthesis",
    ):
        _reject("unsupported_synclaw_answer", "Tier 7 rows must be agentic retrosynthesis strings")
    if data.get("question_license") != "CC-BY-SA-4.0":
        _reject("unsupported_question_license", str(data.get("question_license")))
    uuid = data.get("uuid")
    if not isinstance(uuid, str) or not uuid:
        _reject("missing_uuid", "Tier 7 rows require a non-empty uuid")
    config = data.get("task_config")
    if not isinstance(config, dict):
        _reject("missing_task_config", "Tier 7 rows require a task_config object")
    missing = REQUIRED_CONFIG_KEYS - set(config)
    if missing:
        _reject("missing_task_config", f"Missing keys: {sorted(missing)}")
    unexpected = set(config) - REQUIRED_CONFIG_KEYS - {"budget_feedback"}
    if unexpected:
        _reject("unsupported_task_config", f"Unexpected keys: {sorted(unexpected)}")
    target = config.get("target_smiles")
    if not isinstance(target, str) or not target:
        _reject("invalid_target_smiles", "Tier 7 rows require a target SMILES")
    expected = data.get("expected_answer")
    if not isinstance(expected, str) or not expected:
        _reject("invalid_expected_answer", "Tier 7 rows require a canonical target SMILES")
    excluded = config.get("excluded_tools")
    if not isinstance(excluded, list) or any(not isinstance(name, str) for name in excluded):
        _reject("invalid_excluded_tools", "task_config.excluded_tools must be a list of names")
    budgets = {
        name: _budget(config.get(name), name)
        for name in sorted(REQUIRED_CONFIG_KEYS - {"target_smiles", "excluded_tools"})
    }
    if "budget_feedback" in config and not isinstance(config["budget_feedback"], bool):
        _reject("invalid_budget_feedback", "task_config.budget_feedback must be a boolean")
    return uuid, target, expected, tuple(excluded), budgets


def _tier7_prompts(data: dict[str, Any], target: str) -> tuple[str, str]:
    messages = data.get("messages")
    if not isinstance(messages, list) or len(messages) != 2:
        _reject("invalid_messages", "Tier 7 rows require system and user messages")
    roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
    if roles != ["system", "user"]:
        _reject("invalid_messages", f"Tier 7 messages must be system then user, got {roles}")
    if any(
        not isinstance(message, dict) or set(message) != {"role", "content"} or not isinstance(message["content"], str)
        for message in messages
    ):
        _reject("invalid_messages", "Tier 7 messages require role and content strings")
    system_prompt = str(messages[0]["content"])
    user_prompt = str(messages[1]["content"])
    if not system_prompt.strip() or user_prompt != f"Target molecule: {target}":
        _reject("message_target_mismatch", "Tier 7 user message must name the task target")
    return system_prompt, user_prompt


def _tier7_subset(data: dict[str, Any], image_state: Any) -> str:
    metadata = _metadata(data)
    synclaw = metadata.get("synclaw")
    if not isinstance(synclaw, dict):
        _reject("missing_synclaw_metadata", "Tier 7 rows require metadata.synclaw")
    if synclaw.get("synclaw_version") != f"v{image_state.synclaw_version}":
        _reject("unsupported_synclaw_version", str(synclaw.get("synclaw_version")))
    if synclaw.get("stock") != f"eMolecules {image_state.emolecules_release} and common reagents":
        _reject("unsupported_synclaw_stock", str(synclaw.get("stock")))
    if synclaw.get("prompt_fingerprint") != image_state.prompt_fingerprint:
        _reject("unsupported_synclaw_prompt", str(synclaw.get("prompt_fingerprint")))
    subset = synclaw.get("subset")
    if not isinstance(subset, str) or not subset:
        _reject("missing_synclaw_subset", "metadata.synclaw.subset must be non-empty")
    return subset


def _tier7_grader() -> ScriptGrader:
    return ScriptGrader(
        argv=("python3", "/tests/synclaw_grade.py"),
        cwd="/opt/synclaw",
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image=GRADER_IMAGE,
                network=NetworkPolicy.DENY,
            )
        ),
        answer_path=None,
        reward=FileReward(
            files=(RewardFile(path="/logs/verifier/reward.json", format=RewardFileFormat.JSON, key="reward"),)
        ),
        timeout=300.0,
    )


def tier7_task(row: RawRow) -> TaskSpec | ImportRejection:
    """Convert one published Tier 7 retrosynthesis row into its offline SynClaw task."""
    data = row.data
    try:
        uuid, target, expected, excluded, budgets = _tier7_config(data)
        system_prompt, user_prompt = _tier7_prompts(data, target)
        image_state = runtime.pinned_state(DATABASE_SHA256)
        subset = _tier7_subset(data, image_state)
        state = SynClawTaskState(
            **image_state.model_dump(),
            target_smiles=target,
            excluded_tools=excluded,
        )
        requirement = synclaw_requirement(state)
        tools = synclaw_tools(requirement)
        meta = {
            "target_smiles": target,
            "canonical_target_smiles": expected,
            "uuid": uuid,
            "subset": subset,
            "question_family": TIER7_FAMILY,
            "synclaw_version": image_state.synclaw_version,
            "prompt_fingerprint": image_state.prompt_fingerprint,
            "stock": f"eMolecules {image_state.emolecules_release} and common reagents",
            "hide_target_building_block": image_state.hide_target_building_block,
            "max_similarity_reward": image_state.max_similarity_reward,
            "excluded_tools": list(excluded),
            **budgets,
        }
        return TaskSpec(
            id=uuid,
            source=row.source,
            context=ConversationInput(
                events=(
                    TextMessage(role="system", content=system_prompt),
                    TextMessage(role="user", content=user_prompt),
                )
            ),
            environment_requirements=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_image=ACTOR_IMAGE,
                working_directory="/app",
                network=NetworkPolicy.DENY,
                tool_providers={"synclaw": requirement},
            ),
            interaction_tools=tools,
            answer_type=AnswerType.TEXT,
            answer_format=StatedFormat(),
            grader=_tier7_grader(),
            resources=ResourceGroups(
                verifier=(
                    inline_resource("synclaw_grade.py", GRADE_SCRIPT.encode()),
                    inline_resource("meta.json", json.dumps(meta, allow_nan=False, sort_keys=True).encode()),
                )
            ),
            tags=("agentic", "chemistry", "retrosynthesis", "tool-use", "license:cc-by-sa-4.0"),
            labels={"family": TIER7_FAMILY, "subset": subset, "synclaw_version": image_state.synclaw_version},
        )
    except _Tier7Rejection as rejected:
        return unsupported(rejected.reason, rejected.detail)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return unsupported("malformed_synclaw_row", str(error))


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | NormalizedTask | ImportRejection:
    if row.data.get("question_family") == TIER7_FAMILY:
        return tier7_task(row)
    return litmus_convert(row, context)


def golden(task: TaskSpec) -> Reply | None:
    if task.labels.get("family") == TIER7_FAMILY:
        return None
    return litmus_golden(task)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                subset="train",
                build_path="Litmus-Bench training intake",
                family="mixed-chemistry",
                tags=("rlvr", "single-turn", "agentic", "retrosynthesis", "license:cc-by-sa-4.0", "license:openmdw-1.1"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Converted from nvidia/Nemotron-RL-litmus-bench-v0.3 train.jsonl. The computed-descriptor "
                    "short-answer rows reuse the pinned v0.2 NeMo litmus scorer; the 47,217 Tier 7 retrosynthesis "
                    "rows run the pinned BioNeMo-SynClaw v0.1.1 actor environment over eMolecules 2026-12-01 plus "
                    "37 common reagents and are graded by SynClaw pathway replay. Validation/test questions are "
                    "excluded."
                ),
            ),
            config=CurationRecipe(
                name="nemotron-rl-litmus-bench-v0-3-train",
                source=HfSource(REPO, REVISION, ("train.jsonl",), SourceFormat.JSONL, decode=decode),
                convert=convert,
                version="4",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden, memory_mb=4096, storage_mb=10240),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
