# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""yil384/rtl-single-rl-pool's permissive-source Verilog and Python RL rows.

The pool repackages rows from five parent datasets with per-source terms. Only the
permissively licensed parents (CodeV-R1 CC-BY-SA-4.0, VeriMM CC-BY-4.0, VeriThoughts
MIT) are admitted; rows from the unlicensed/GPL/OpenAI-derived vericoder and
verireason_luna subsets are rejected at convert. Python rows carry ``source``
directly; the Verilog pool's source field is empty at this pin, so each row is
matched by its reference RTL to the upstream ``provenance.source`` at the pinned
rtl-verilog-sft revision. Verilog rows are graded by a CodeV-R1-style equivalence
testbench in Icarus Verilog; Python rows replay the released 300-cycle trace.
"""

import gzip
import hashlib
import io
import json
import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from huggingface_hub import hf_hub_download
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import CommandSemantics, NetworkPolicy
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    TextMessage,
)
from taskcompendium.models import TaskSpec as TaskCompendiumSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets import rtl_single_rl_pool_grade
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "rtl-single-rl-pool"
REPO = "yil384/rtl-single-rl-pool"
REVISION = "a3f925034add91cfaf35af391e1c0739559f3c84"
VERILOG_UPSTREAM = "yil384/rtl-verilog-sft"
VERILOG_REVISION = "ccb40da5feac4b9fd0d897f22d21974faff224f6"
SOURCE_ID = source_identifier(SourceOrigin.YIL384, DATASET, "train", None)
VERSION = "2026.12.24.1"
POOL_FILES = ("pool/pool.verilog.jsonl.gz", "pool/pool.python.jsonl.gz")
ALLOWED_SOURCES = frozenset({"codev_r1", "verimm", "verithoughts"})
SOURCE_MAP_FILE = "raw/code.train.jsonl"
README_SHA256 = "204cc4cbb3d79c223b34544a194cb10abc101fd99220819ceb8d20c38de72c37"
LICENSE_NOTICE_SHA256 = "cd175062adaa352a150dd811b7992711a408c37fbeafd42b0ee9f320704ebeed"
UBUNTU_IMAGE = "ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517"
SETUP_COMMAND = (
    "export DEBIAN_FRONTEND=noninteractive; apt-get update && "
    "apt-get install -y --no-install-recommends python3 iverilog && rm -rf /var/lib/apt/lists/*"
)
GRADE_SCRIPT = Path(__file__).with_name("rtl_single_rl_pool_grade.py").read_text(encoding="utf-8")
REWARD_PATH = str(rtl_single_rl_pool_grade.REWARD)


def license_receipt() -> LicenseReceipt:
    """The pinned per-source terms for the three permissive parents this source keeps."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T17:30:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-sa-4.0", "cc-by-4.0", "mit"],
                quoted_lines=[
                    "Rows inherit the per-source licenses of their parent datasets.",
                    "See the [rtl-verilog-sft license notice]",
                ],
            ),
            LicenseEvidence(
                url=(
                    f"https://huggingface.co/datasets/{VERILOG_UPSTREAM}/blob/" f"{VERILOG_REVISION}/LICENSE_NOTICE.md"
                ),
                kind="license_file",
                sha256=LICENSE_NOTICE_SHA256,
                license_ids=["cc-by-sa-4.0", "cc-by-4.0", "mit"],
                quoted_lines=[
                    "- License: CC-BY-SA-4.0",
                    "- License: CC-BY-4.0",
                    "- License: MIT",
                ],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


@lru_cache(maxsize=1)
def _verilog_source_map() -> dict[str, str]:
    """Map each released reference RTL hash to its upstream provenance source."""
    path = Path(
        hf_hub_download(
            repo_id=VERILOG_UPSTREAM,
            repo_type="dataset",
            filename=SOURCE_MAP_FILE,
            revision=VERILOG_REVISION,
        )
    )
    mapping: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row.get("messages") or []
            if not messages:
                continue
            blocks = re.findall(r"```verilog\s*([\s\S]*?)\s*```", messages[-1].get("content", ""))
            if not blocks:
                continue
            digest = hashlib.sha256(blocks[-1].strip().encode("utf-8")).hexdigest()
            mapping[digest] = str(row.get("provenance", {}).get("source") or "")
    return mapping


def _reference_source(row: RawRow) -> str | None:
    if row.data.get("_pool") == "python" or row.data.get("lang") == "python":
        return str(row.data.get("source") or "")
    code = str((row.data.get("ground_truth") or {}).get("code") or "")
    return _verilog_source_map().get(hashlib.sha256(code.strip().encode("utf-8")).hexdigest())


def read_pool(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Stream one gzipped pool JSONL file and tag each row with its pool kind."""
    pool = "verilog" if "verilog" in str(path) else "python"
    with (
        path.open("rb") as handle,
        gzip.GzipFile(fileobj=handle) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8") as text,
    ):
        for line in text:
            if line.strip():
                row = json.loads(line)
                row["_pool"] = pool
                yield row


def convert(row: RawRow, _context: ConversionContext) -> TaskCompendiumSpec | ImportRejection:
    source = _reference_source(row)
    task_id = str(row.data.get("id") or "")
    if not task_id:
        return source_defect("missing_task_id", "pool row has no id")
    if source not in ALLOWED_SOURCES:
        return source_defect(
            "non_permissive_source",
            f"{task_id}: upstream source {source or 'unknown'!r} is outside the permissive-only pool",
        )
    lang = str(row.data.get("lang") or row.data.get("_pool") or "")
    raw_prompt = row.data.get("prompt") or []
    events = tuple(
        TextMessage(role=str(message.get("role") or "user"), content=str(message.get("content") or ""))
        for message in raw_prompt
        if isinstance(message, dict)
    )
    if not events:
        return source_defect("empty_prompt", f"{task_id}: prompt has no messages")
    ground_truth = dict(row.data.get("ground_truth") or {})
    task_payload = {"lang": lang, "source": source, **ground_truth}
    environment = EnvironmentRequirements(
        capabilities=("shell", "filesystem"),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=UBUNTU_IMAGE,
        working_directory="/app",
        setup_commands=(SETUP_COMMAND,),
        network=NetworkPolicy.ALLOW,
        offline_after_setup=True,
        cpus=2,
        memory_mb=4096,
        storage_mb=10240,
    )
    grader = ScriptGrader(
        argv=("python3", "/tests/grade.py"),
        cwd="/app",
        placement=AgentMachine(),
        answer_path=None,
        reward=FileReward(files=(RewardFile(path=REWARD_PATH, format=RewardFileFormat.NUMBER),)),
        timeout=180.0,
    )
    return TaskCompendiumSpec(
        id=task_id,
        context=ConversationInput(events=events),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=row.source,
        resources=ResourceGroups(
            verifier=(
                inline_resource("grade.py", GRADE_SCRIPT.encode("utf-8")),
                inline_resource("task.json", json.dumps(task_payload, separators=(",", ":")).encode("utf-8")),
            )
        ),
        tags=("rlvr", "single-turn", lang),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.YIL384,
                upstream_dataset=DATASET,
                upstream_name="RTL single-RL candidate pools",
                subset="train",
                build_path="RTL single-RL permissive-source pool intake",
                family="rtl",
                tags=(
                    "rlvr",
                    "single-turn",
                    "verilog",
                    "python",
                    "license:cc-by-sa-4.0",
                    "license:cc-by-4.0",
                    "license:mit",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "The Verilog (97,002 rows) and Python (96,511 rows) training pools filtered to rows from "
                    "the three permissively licensed parents codev_r1 (CC-BY-SA-4.0), verimm (CC-BY-4.0) and "
                    "verithoughts (MIT); vericoder (NOASSERTION, GPL/OpenAI provenance) and verireason_luna "
                    "(no license) rows are rejected at convert. Verilog rows use the released CodeV-R1 "
                    "equivalence metadata; Python rows use the released 300-cycle golden traces."
                ),
            ),
            config=CurationRecipe(
                name="rtl-single-rl-pool-train",
                source=HfSource(REPO, REVISION, POOL_FILES, SourceFormat.JSONL, read=read_pool),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
