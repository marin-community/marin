# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""LLM4Decompile's decompile-eval C split: recover a C function from its x86-64 assembly.

``LLM4Binary/decompile-eval`` publishes the evaluation benchmark of the LLM4Decompile project. Its
``humaneval`` split compiles 164 HumanEval functions at four optimisation levels and carries, per row,
the C source, the x86-64 assembly, the original file's includes and a ``test`` translation unit whose
``main`` asserts the function's results. Half of the rows are C and half C++ (the same 164 functions
compiled from a C++ source file); this source declares the C rows only, 164 functions times four
optimisation levels.

The task asks for the C source of the function. :mod:`decompile_eval_grade` compiles the original
includes, the submitted function and the row's test main with gcc, and rewards one when the harness
exits zero. The golden control replies with the source's own C function, which the same harness grades.

The split is the LLM4Decompile project's published decompilation benchmark, so the source is declared
evaluation-only.
"""

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.ipc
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

from experiments.post_training.task_curation.datasets.environments import COMPILER_GRADER_PACKAGES
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

HERE = Path(__file__).parent
DATASET = "decompile-eval"
REPO = "LLM4Binary/decompile-eval"
REVISION = "b9271fae3c556e46948559f4176ffa6f8b4f9491"
SUBSET = "humaneval"
ARROW_FILE = "humaneval/data-00000-of-00001.arrow"
README_SHA256 = "075c3c19c83a3e77ee4f7def61413f6d2c192231974595dd1894bb46c5e317c0"
LICENSE_SHA256 = "6d489af6292662d9e36d34ce49423784984a5f6e41d7b58f49b01264df59fa03"
VERSION = "2026.12.26.1"
LANGUAGE = "c"
"""The C rows; the split's other half is the same functions compiled from a C++ source file."""
GRADE_SCRIPT = "decompile_eval_grade.py"
GRADER_TIMEOUT = 180.0
FAMILY = "decompilation"
INSTRUCTION = """\
The x86-64 assembly listing below is the body of one C function, `{name}`, as GNU objdump prints it in \
AT&T syntax. It was produced by compiling the function's source file, whose includes are also given, \
with gcc at `-{opt}`.

Includes of the original source file:

```c
{includes}
```

Recover C source for `{name}` that behaves as the listing does.

The verifier compiles those includes, your function and a hidden test `main` that calls `{name}` and \
asserts its results; every assertion must pass. Reply with the definition of `{name}` alone — no \
`main`, no includes, no build commands, no explanation — inside one ```c fence.
"""


def read_arrow(path: StoragePath, context: ConversionContext) -> Iterator[dict[str, Any]]:
    """Yield every row of the split's single Arrow IPC file, which the Parquet reader cannot read."""
    del context
    with path.open("rb") as handle, io.BytesIO(handle.read()) as buffer:
        for batch in pa.ipc.open_stream(buffer).read_all().to_batches():
            yield from batch.to_pylist()


def select_c(row: dict[str, Any], context: ConversionContext) -> bool:
    """Keep the C rows; the C++ half is the same functions under a C++ source file."""
    del context
    return str(row.get("language") or "").strip().lower() == LANGUAGE


def _defect(data: dict[str, Any]) -> str | None:
    """The defect that makes a row ungradeable, or ``None`` when the row is well formed."""
    for field in ("func_name", "asm", "func", "test", "opt"):
        if not str(data.get(field) or "").strip():
            return f"missing_{field}"
    return None


def instruction(data: dict[str, Any]) -> str:
    """The prompt: the listing, the original includes and the answer contract."""
    return "\n".join(
        [
            INSTRUCTION.format(
                name=str(data["func_name"]).strip(),
                opt=str(data["opt"]).strip(),
                includes=str(data.get("func_dep") or "").strip() or "/* none */",
            ),
            "Assembly listing:",
            "",
            "```asm",
            str(data["asm"]).strip(),
            "```",
        ]
    )


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one C decompilation row into an assembly-to-C recovery task."""
    data = dict(row.data)
    defect = _defect(data)
    if defect is not None:
        return source_defect(defect, str(data.get("index") or ""))
    name = str(data["func_name"]).strip()
    package = script_package(
        grade_script(HERE / GRADE_SCRIPT),
        {
            "index": data.get("index"),
            "name": name,
            "opt": str(data["opt"]).strip(),
            "includes": str(data.get("func_dep") or ""),
            "test": str(data["test"]),
            "reference": str(data["func"]),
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
            "tags": ("rlvr", "single-turn", "decompilation", "language:assembly", "language:c"),
            "labels": {
                "function": name,
                "optimisation": str(data["opt"]).strip(),
                "index": str(data.get("index")),
            },
        }
    )


def golden_source(task: TaskSpec) -> ControlSubmission | None:
    """The row's own C function, which the row's own test harness grades."""
    reference = grader_config(task).get("reference")
    return answer_reply(task, reference) if isinstance(reference, str) and reference else None


def license_receipt() -> LicenseReceipt:
    """The card's CC0-1.0 declaration beside the repository's CC0 licence file, at the pinned revision."""
    return LicenseReceipt(
        source_id=source_identifier(SourceOrigin.LLM4BINARY, DATASET, SUBSET, None),
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-26T12:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc0-1.0"],
                quoted_lines=["license: cc0-1.0"],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["cc0-1.0"],
                quoted_lines=["Creative Commons Legal Code", "CC0 1.0 Universal"],
            ),
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.LLM4BINARY,
                upstream_dataset=DATASET,
                upstream_name="LLM4Decompile decompile-eval C functions",
                upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
                subset=SUBSET,
                family=FAMILY,
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path="Assembly-to-C recovery graded by the release's own assert harness",
                tags=(
                    "eval",
                    "rlvr",
                    "single-turn",
                    "decompilation",
                    "language:assembly",
                    "language:c",
                    "license:cc0-1.0",
                ),
                license_receipt=license_receipt(),
                notes=(
                    "The C half of the humaneval split: 164 HumanEval functions compiled at O0-O3, each "
                    "shipped with its x86-64 assembly, the original file's includes and a test main that "
                    "asserts the function's results. The task asks for the C source; the grader compiles "
                    "the includes, the submission and the test with gcc and needs every assertion to pass. "
                    "The 656 C++ rows are the same functions compiled from a C++ source file and stay out "
                    "of this C declaration, as do the mbpp and untested github splits. The split is the "
                    "LLM4Decompile project's published decompilation benchmark, so it is declared for "
                    "evaluation and never training."
                ),
            ),
            config=CurationRecipe(
                name="decompile-eval-humaneval-c",
                version=VERSION,
                source=HfSource(REPO, REVISION, (ARROW_FILE,), SourceFormat.PARQUET, select=select_c, read=read_arrow),
                convert=convert,
                intended_use=IntendedUse.EVAL,
                controls=Controls(golden=golden_source),
                grader=COMPILER_GRADER_PACKAGES,
            ),
        )
    ]
