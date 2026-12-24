# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""silicon-evol/SiliconGym-Data's permissively licensed hardware-design tasks.

The data pack archives instance definitions, prompts and released reference material for
CodeV-R1, ChipSeek, OpenTitan, async_fifo, VeriThoughts, CorrectBench and EDAFlowQA. The
custom-licensed NVDLA family is dropped; the seven retained families are MIT, Apache-2.0,
CC-BY-SA-4.0 or CC-BY-4.0. CodeV-R1 rows are graded with the released equivalence metadata,
ChipSeek rows against the released verification testbench, the remaining small families
by candidate syntax compilation (EDAFlowQA as a text response).
"""

import json
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
import zstandard
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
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

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "SiliconGym-Data"
REPO = "silicon-evol/SiliconGym-Data"
REVISION = "92e25d2ac4b53cddf31847db70ce5ea0121d96f2"
SOURCE_ID = source_identifier(SourceOrigin.SILICON_EVOL, DATASET, "train", None)
VERSION = "2026.12.24.1"
ARCHIVES = (
    "archives/designs-codev.tar.zst",
    "archives/designs-chipseek.tar.zst",
    "archives/designs-opentitan.tar.zst",
    "archives/designs-other.tar.zst",
)
LICENSES_SHA256 = "2b4df14163bc22d6f5757845d0401fbdce724495ba444304af36bcbedf881abf"
UBUNTU_IMAGE = "ubuntu:24.04@sha256:33ceb71981b602c1a7443a53469e4dba065f7503eab3078a2d7a57a2ab987517"
SETUP_COMMAND = (
    "export DEBIAN_FRONTEND=noninteractive; apt-get update && "
    "apt-get install -y --no-install-recommends python3 iverilog && rm -rf /var/lib/apt/lists/* "
    "&& mkdir -p /runfiles/rtl /runfiles/tb"
)
GRADE_SCRIPT = Path(__file__).with_name("silicon_gym_grade.py").read_text(encoding="utf-8")
DROPPED_DESIGNS = frozenset({"nvdla"})
EDAFLOWQA_PREFIX = "edaflowqa"
PROMPT_FILE = "agent-files/prompt.json"
TASK_FILE = "agent-files/task.md"


def license_receipt() -> LicenseReceipt:
    """The per-family license table at the data pack pin, minus the custom NVDLA family."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T17:30:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSES.md",
                kind="license_file",
                sha256=LICENSES_SHA256,
                license_ids=["cc-by-sa-4.0", "apache-2.0", "cc-by-4.0", "mit"],
                quoted_lines=[
                    "| CodeV-R1 | ... | CC-BY-SA-4.0",
                    "| ChipSeek | ... | Apache-2.0",
                    "| OpenTitan ... | Apache-2.0",
                    "| async_fifo | ... | MIT",
                    "| VeriThoughts ... | MIT",
                    "| CorrectBench ... | MIT",
                    "| EDAFlowQA ... | Apache-2.0",
                ],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _port_widths(field: Any) -> list[list[Any]]:
    if not isinstance(field, dict):
        return []
    return [[port[0], port[1]] for batch in field.get("batches") or [] for port in batch]


def _reset_ports(field: Any) -> list[list[Any]]:
    if not isinstance(field, dict):
        return []
    entries = [port for batch in field.get("batches") or [] for port in batch]
    return [[port[0], port[1], bool(port[2]) if len(port) > 2 else False] for port in entries]


def _prompt_events(instance: Path) -> tuple[dict[str, str], ...]:
    prompt_path = instance / PROMPT_FILE
    if prompt_path.is_file():
        raw = json.loads(prompt_path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return tuple(
                {"role": str(item.get("role") or "user"), "content": str(item.get("content") or "")}
                for item in raw
                if isinstance(item, dict)
            )
    task_path = instance / TASK_FILE
    if task_path.is_file():
        return ({"role": "user", "content": task_path.read_text(encoding="utf-8")},)
    return ()


def _reference_file(design: Path) -> Path | None:
    matches = sorted(design.glob("snapshots/*/assets/references.json"))
    return matches[0] if matches else None


def _codev_payload(reference_path: Path) -> dict[str, Any] | None:
    document = json.loads(reference_path.read_text(encoding="utf-8"))
    references = document.get("references") or []
    if not references:
        return None
    reference = references[0]
    return {
        "lang": "codev",
        "code": str(reference.get("code") or ""),
        "input_port_width": _flatten_port_set(reference.get("input_port_width")),
        "output_port_width": _flatten_port_set(reference.get("output_port_width")),
        "clock_port_polarity": _flatten_port_set(reference.get("clock_port_polarity")),
        "reset_port_polarity_sync": _flatten_port_set(reference.get("reset_port_polarity_sync"), reset=True),
    }


def _chipseek_payload(reference_path: Path) -> dict[str, Any] | None:
    document = json.loads(reference_path.read_text(encoding="utf-8"))
    verification = document.get("verification_info")
    if isinstance(verification, str):
        verification = json.loads(verification)
    if not isinstance(verification, dict) or not verification.get("testbench"):
        return None
    return {
        "lang": "chipseek",
        "code": str(document.get("gold_standard_solution") or ""),
        "top": str(verification.get("top_module") or ""),
        "testbench": str(verification["testbench"]),
    }


def _extract_zst(source: StoragePath, destination: Path) -> None:
    with source.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as reader:
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            archive.extractall(destination, filter="data")


def _visible_resources(design: Path, instance: Path) -> list[dict[str, Any]]:
    """Inline the declared read-only source files of an instance under ``/source``."""
    interface_path = instance / "agent-interface.yaml"
    if not interface_path.is_file():
        return []
    interface = yaml.safe_load(interface_path.read_text(encoding="utf-8")) or {}
    resources: list[dict[str, Any]] = []
    snapshots = sorted(design.glob("snapshots/*/assets"))
    for source in interface.get("sources") or []:
        relative = str(source.get("relative_path") or "")
        if not relative:
            continue
        roots = [design / "assets", *snapshots]
        target = next((root / relative for root in roots if (root / relative).exists()), None)
        if target is None:
            continue
        if target.is_dir():
            for path in sorted(target.rglob("*")):
                if path.is_file():
                    resources.append(
                        {
                            "path": f"source/{relative}/{path.relative_to(target).as_posix()}",
                            "data": path.read_bytes(),
                        }
                    )
        elif target.is_file():
            resources.append({"path": f"source/{relative}", "data": target.read_bytes()})
    if interface_path.is_file():
        resources.append({"path": "task/candidate-interface.yaml", "data": interface_path.read_bytes()})
    return resources


def _other_payload(instance: Path, design_name: str) -> dict[str, Any]:
    if design_name.startswith(EDAFLOWQA_PREFIX):
        reference = instance / "oracle" / "reference.json"
        document = json.loads(reference.read_text(encoding="utf-8")) if reference.is_file() else {}
        return {"lang": "json", "expected": document.get("expected")}
    task_text = (instance / TASK_FILE).read_text(encoding="utf-8") if (instance / TASK_FILE).is_file() else ""
    if "testbench generation" in task_text.lower():
        golden = instance / "oracle" / "golden.sv"
        mutant = instance / "oracle" / "mutant.sv"
        if golden.is_file() and mutant.is_file():
            return {
                "lang": "tb_generation",
                "golden": golden.read_text(encoding="utf-8"),
                "mutant": mutant.read_text(encoding="utf-8"),
                "path": "tb/candidate.sv",
            }
    module = re.search(r"module named `([A-Za-z_][A-Za-z0-9_$]*)`", task_text)
    accepted = re.search(r"Write[^`]*`([^`]+\.(?:sv|v))`", task_text)
    return {
        "lang": "compile",
        "module": module.group(1) if module else None,
        "path": (
            accepted.group(1)
            if accepted
            else ("runfiles/tb/async_fifo_unit_test.sv" if "async_fifo" in design_name else None)
        ),
    }


def _iter_design_rows(designs_root: Path) -> Iterator[dict[str, Any]]:
    for design in sorted(designs_root.iterdir()):
        if not design.is_dir() or design.name in DROPPED_DESIGNS:
            continue
        reference = _reference_file(design)
        if design.name.startswith("codev") and reference is not None:
            payload = _codev_payload(reference)
        elif design.name.startswith("chipseek") and reference is not None:
            payload = _chipseek_payload(reference)
        else:
            payload = None
        for instance in sorted(design.glob("subdesigns/*/tasks/*/instances/*")):
            events = _prompt_events(instance)
            if not events:
                continue
            task_payload = dict(payload) if payload is not None else _other_payload(instance, design.name)
            task_id = str(instance.relative_to(designs_root)).replace("/", "--")
            yield {
                "id": task_id,
                "prompt": list(events),
                "payload": task_payload,
                "design": design.name,
                "resources": _visible_resources(design, instance),
            }


def read_archive(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Extract one design archive and yield every retained instance as a row."""
    if not path.name.endswith(".tar.zst"):
        return
    with TemporaryDirectory(prefix="silicon-gym-archive-") as root:
        extracted = Path(root) / "extract"
        extracted.mkdir()
        _extract_zst(path, extracted)
        designs_root = extracted / "data" / "designs"
        if not designs_root.is_dir():
            candidates = list(extracted.glob("**/data/designs"))
            if not candidates:
                return
            designs_root = candidates[0]
        yield from _iter_design_rows(designs_root)


def convert(row: RawRow, _context: ConversionContext) -> TaskCompendiumSpec | ImportRejection:
    task_id = str(row.data.get("id") or "")
    messages = row.data.get("prompt") or []
    if not task_id:
        return source_defect("missing_task_id", "archive row has no task id")
    if not messages:
        return source_defect("empty_prompt", f"{task_id}: no prompt file in package")
    events = tuple(
        TextMessage(role=str(item.get("role") or "user"), content=str(item.get("content") or ""))
        for item in messages
        if isinstance(item, dict)
    )
    payload = dict(row.data.get("payload") or {})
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
        reward=FileReward(files=(RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER),)),
        timeout=180.0,
    )
    worker = tuple(inline_resource(item["path"], item["data"]) for item in row.data.get("resources") or ())
    return TaskCompendiumSpec(
        id=task_id,
        context=ConversationInput(events=events),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
        source=row.source,
        resources=ResourceGroups(
            worker=worker,
            verifier=(
                inline_resource("grade.py", GRADE_SCRIPT.encode("utf-8")),
                inline_resource("task.json", json.dumps(payload, separators=(",", ":")).encode("utf-8")),
            ),
        ),
        tags=("rlvr", "single-turn", str(payload.get("lang") or "compile")),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SILICON_EVOL,
                upstream_dataset=DATASET,
                upstream_name="SiliconGym Data Pack",
                subset="train",
                build_path="SiliconGym hardware-design task intake",
                family="hardware-design",
                tags=(
                    "rlvr",
                    "single-turn",
                    "verilog",
                    "hardware-design",
                    "license:cc-by-sa-4.0",
                    "license:apache-2.0",
                    "license:cc-by-4.0",
                    "license:mit",
                ),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "All permissively licensed SiliconGym families (CodeV-R1, ChipSeek, OpenTitan, async_fifo, "
                    "VeriThoughts, CorrectBench, EDAFlowQA) at v0.1.0; the custom NVIDIA Open NVDLA family is "
                    "dropped. Each instance keeps its released prompt, reference RTL/ports or ChipSeek "
                    "verification testbench, and is graded inside a fresh Ubuntu environment with Icarus Verilog."
                ),
            ),
            config=CurationRecipe(
                name="silicon-gym-data-train",
                source=HfSource(REPO, REVISION, ARCHIVES, SourceFormat.GENERATED, read=read_archive),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
            ),
        )
    ]
