# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BinPrey's x86-64 instruction test vectors: give the architectural state an instruction leaves behind.

``BinPrey/x86-instruction-test-vectors`` records, per row, one x86-64 encoding executed on real
silicon: its bytes, its listing, the architectural state it ran against and the state the part
produced. Each row is therefore one measured (state, instruction, state) transition, which is a task
and its answer; the corpus is not a table of mnemonic definitions.

The rows of one CPU config differ only in the states the release sampled, so this source declares the
release's smallest config, the 2008 Nehalem part, and leaves the seventeen newer parts out: they
re-measure the same instruction set at 10.5M-13.6M vectors each and name themselves in the row's new
``cpu`` label if a later declaration ingests one.

:mod:`binprey_x86_vectors_grade` compares the reply's JSON state against the measured one: every
register the instruction changes and the flags register must match, and any register the reply repeats
must hold the value the row recorded for it. The golden control replies with the row's own measured
state, which the same grader scores.
"""

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc
import pyarrow.parquet as pq
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import source_defect
from taskcompendium.convert.script_grader import grade_script, script_package
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import grader_config
from taskcompendium.models import StatedFormat, TaskSpec, TextMessage
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ControlSubmission, ImportRejection, IntendedUse, RawRow
from verifyit.spec import DEFAULT_OUTPUT

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
DATASET = "x86-instruction-test-vectors"
REPO = "BinPrey/x86-instruction-test-vectors"
REVISION = "3f4d4284c0bf6d4a567e287522722366f44349eb"
CONFIG = "Intel_R_Core_TM_i7_CPU_920_2_67GHz_f6m26s5"
"""The release's smallest config: 753,638 measured transitions on one Nehalem part."""
ARROW_FILE = f"data/{CONFIG}.parquet"
README_SHA256 = "1fa869fc3dd8e498efc8ac560d866959e9c69b1bb544ae1d5b65312d48bed632"
VERSION = "2026.12.26.1"
CPU_MODEL = "Intel Core i7 920 (Nehalem, 2.67 GHz)"
GRADE_SCRIPT = "binprey_x86_vectors_grade.py"
GRADER_TIMEOUT = 120.0
FAMILY = "assembly"
INSTRUCTION = """\
The table below records one x86-64 instruction that was executed on a real {cpu}. `encoding` holds the \
instruction's bytes. `asm` is its listing in Intel syntax. `state` is the architectural state before \
the instruction ran: every register it reads, with the register's 8-byte value written most-significant \
byte first, and `flags`, the 32-bit RFLAGS register. Each value is hexadecimal.

Instruction `{encoding}`:

```asm
{asm}
```

State before the instruction:

```json
{state}
```

Reply with the state after the instruction executes, as one JSON object that maps register names and \
`flags` to their hexadecimal values. Include every register whose value changes and `flags`. You may \
also repeat registers that keep their value. Report no other keys, and no prose.
"""


def read_parquet(path: StoragePath, context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield every row of the config's single Parquet shard."""
    del context
    with path.open("rb") as handle:
        yield from pq.read_table(pa.BufferReader(handle.read())).to_pylist()


def _defect(data: dict[str, Any]) -> str | None:
    """The defect that makes a row ungradeable, or ``None`` when the row is a usable transition."""
    for field in ("asm", "encoding", "inputs", "outputs"):
        if not str(data.get(field) or "").strip():
            return f"missing_{field}"
    if str(data.get("exception") or "").strip():
        return "fault_case"
    for field in ("inputs", "outputs"):
        try:
            state = json.loads(str(data[field]))
        except json.JSONDecodeError:
            return f"unreadable_{field}"
        if not isinstance(state, dict) or not state:
            return f"unreadable_{field}"
    return None


def instruction(data: dict[str, Any]) -> str:
    """The prompt: the encoding, the listing and the measured state before the instruction."""
    return INSTRUCTION.format(
        cpu=CPU_MODEL,
        encoding=str(data["encoding"]).strip(),
        asm=str(data["asm"]).strip(),
        state=json.dumps(json.loads(str(data["inputs"])), indent=2, sort_keys=True),
    )


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one measured instruction transition into a state-prediction task."""
    data = dict(row.data)
    defect = _defect(data)
    if defect is not None:
        return source_defect(defect, str(data.get("address") or ""))
    package = script_package(
        grade_script(HERE / GRADE_SCRIPT),
        {
            "address": data.get("address"),
            "asm": str(data["asm"]),
            "encoding": str(data["encoding"]),
            "inputs": str(data["inputs"]),
            "outputs": str(data["outputs"]),
        },
        environment=required_grader_environment(context),
        timeout=GRADER_TIMEOUT,
        answer_path=DEFAULT_OUTPUT,
    )
    task = conversation_task(
        row,
        events=(TextMessage(role="user", content=instruction(data)),),
        package=package,
        answer_format=StatedFormat(),
    )
    return task.model_copy(
        update={
            "tags": ("rlvr", "single-turn", "assembly", "instruction-semantics", "language:assembly"),
            "labels": {
                "mnemonic": str(data.get("mnemonic") or ""),
                "encoding": str(data["encoding"]),
                "cpu": CONFIG,
            },
        }
    )


def golden_source(task: TaskSpec) -> ControlSubmission | None:
    """The row's own measured post-state, which the row's own grader scores."""
    outputs = grader_config(task).get("outputs")
    if not isinstance(outputs, str) or not outputs.strip():
        return None
    return answer_reply(task, json.dumps(json.loads(outputs), indent=2, sort_keys=True))


def license_receipt() -> LicenseReceipt:
    """The card's MIT declaration at the pinned revision; the release ships no licence file."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.BINPREY, DATASET, CONFIG, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-26T13:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["mit"],
                quoted_lines=["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.BINPREY,
                upstream_dataset=DATASET,
                upstream_name="x86-64 instruction test vectors measured on silicon",
                upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                subset=CONFIG,
                family=FAMILY,
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path="Instruction semantics graded by the release's own measured post-state",
                tags=("rlvr", "single-turn", "assembly", "instruction-semantics", "license:mit"),
                license_receipt=license_receipt(),
                notes=(
                    "One row per measured execution of one x86-64 encoding: the bytes, the listing, the "
                    "architectural state before the instruction and the state the part produced. The task "
                    "asks for the resulting registers and flags; the grader compares them with the measured "
                    "state. The declared config is the release's smallest, 753,638 transitions on a 2008 "
                    "Nehalem part; the release's other seventeen configs re-measure the same instruction "
                    "set on newer Intel and AMD parts at 10.5M-13.6M rows each. Rows that record a fault "
                    "carry no post-state and are rejected at conversion."
                ),
            ),
            config=CurationRecipe(
                name="binprey-x86-instruction-vectors",
                version=VERSION,
                source=HfSource(REPO, REVISION, (ARROW_FILE,), SourceFormat.PARQUET, read=read_parquet),
                convert=convert,
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden_source),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
