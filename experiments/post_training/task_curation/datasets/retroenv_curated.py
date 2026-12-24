# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LiteFold RetroEnv-Curated retrosynthesis training tasks.

Each row of the public training split names a target SMILES, a maximum route depth, a stock
identity and optional constraints. The task image pins the stock file; the grader validates a
proposed route JSON with RDKit against the target, depth budget, stock and excluded-stock rules.
The validation, held-out and test splits are not read.
"""

import json
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    MissingArtifactPolicy,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "RetroEnv-Curated"
REPO = "LiteFold/RetroEnv-Curated"
REVISION = "59e54ce336297dca637e0d69b6b71eddd1c6c820"
SOURCE_ID = source_identifier(SourceOrigin.LITEFOLD, DATASET, "train", None)
VERSION = "2026.12.24.1"
GRADE_SCRIPT_PATH = Path(__file__).with_name("retroenv_curated_grade.py")
README_SHA256 = "23b3280a173464fea8c09c9e431c3f1ce0e5be979022489aaced399d48648640"
STOCK_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/stocks/paroutes-archive-leaves.smi"
STOCK_SHA256 = "fef3c876efa32c2584b171bfd95d3f8d40ec7195d379b2b782d667423d84b1c7"
WORKSPACE = "/workspace"
STOCK_PATH = "/opt/retroenv/stock.smi"
DOCKERFILE = f"""FROM python:3.12.13-bookworm
RUN apt-get update \\
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl \\
 && rm -rf /var/lib/apt/lists/* \\
 && pip install --no-cache-dir rdkit==2025.9.3 \\
 && mkdir -p /opt/retroenv \\
 && curl -fsSL "{STOCK_URL}" -o {STOCK_PATH} \\
 && echo "{STOCK_SHA256}  {STOCK_PATH}" | sha256sum -c -
WORKDIR {WORKSPACE}
"""

TASK_BUILD = DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),))
"""The image the agent and the fresh grader machine are each built from."""


def license_receipt() -> LicenseReceipt:
    """The dataset card's CC BY 4.0 data license at the pinned revision."""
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
                license_ids=["cc-by-4.0"],
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _prompt(data: dict[str, Any]) -> str:
    constraints = json.dumps(data.get("constraints") or {}, sort_keys=True)
    return (
        f"Retrosynthesis planning task `{data['task_id']}`.\n\n"
        f"- **Target molecule (SMILES):** `{data['target_smiles']}`\n"
        f"- **Maximum route depth:** {data['max_depth']}\n"
        f"- **Constraints:** `{constraints}`\n"
        f"- **Stock building blocks:** `{STOCK_PATH}` (`{data['stock_id']}`)\n\n"
        "Design a valid retrosynthetic route from stock building blocks in the stock file to the target "
        "within the maximum depth. You may use Python with RDKit to validate SMILES and check the stock "
        "file.\n"
        f"Write your final route to `{WORKSPACE}/route.json` with format:\n"
        '```json\n{"steps": [{"product": "<SMILES>", "reactants": ["<SMILES>", "..."]}]}\n```'
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    if str(data.get("split") or "train") != "train":
        return source_defect("non_train_split", str(data.get("split")))
    if str(data.get("stock_id") or "") != "paroutes-archive-leaves":
        return source_defect("unsupported_stock", str(data.get("stock_id")))
    try:
        max_depth = int(data["max_depth"])
        if max_depth <= 0:
            return source_defect("invalid_max_depth", str(max_depth))
        constraints = data.get("constraints") or {}
        if not isinstance(constraints, dict):
            return source_defect("invalid_constraints", str(constraints))
        if constraints.get("forbidden_classes"):
            return source_defect("unsupported_forbidden_classes", json.dumps(constraints["forbidden_classes"]))
        instruction = _prompt(data)
        meta = {
            "target_smiles": str(data["target_smiles"]),
            "max_depth": max_depth,
            "constraints": constraints,
        }
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("malformed_retroenv_row", str(error))
    workspace = WORKSPACE
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=TASK_BUILD,
        capabilities=("shell", "filesystem"),
        working_directory=workspace,
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/",
        placement=GraderMachine(
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                docker_build=TASK_BUILD,
            ),
            artifacts=(
                VerifierArtifact(
                    source=f"{workspace}/route.json",
                    target=f"{workspace}/route.json",
                    kind=ArtifactKind.FILE,
                    missing=MissingArtifactPolicy.SKIP,
                ),
            ),
        ),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=300.0,
    )
    return TaskSpec(
        id=row.id,
        source=row.source,
        context=ConversationInput(events=(TextMessage(role="user", content=instruction),)),
        environment_requirements=environment,
        output_paths=(f"{workspace}/route.json",),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=grader,
        resources=ResourceGroups(
            verifier=(
                *grade_script(GRADE_SCRIPT_PATH),
                inline_resource("meta.json", json.dumps(meta, allow_nan=False, sort_keys=True).encode()),
            )
        ),
        tags=("agentic", "chemistry", "retrosynthesis"),
        labels={"retro_task_id": str(data["task_id"]), "stock_id": str(data["stock_id"])},
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.LITEFOLD,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                subset="train",
                build_path="RetroEnv-Curated retrosynthesis training intake",
                family="retrosynthesis",
                tags=("agentic", "chemistry", "retrosynthesis", "tool-use", "license:cc-by-4.0"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "13,200 public train retrosynthesis tasks from tasks-public/train.jsonl, graded by RDKit "
                    "route validation against the pinned stock file. Validation, held-out and test splits are excluded."
                ),
            ),
            config=CurationRecipe(
                name="retroenv-curated-train",
                source=HfSource(REPO, REVISION, ("tasks-public/train.jsonl",), SourceFormat.JSONL),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
