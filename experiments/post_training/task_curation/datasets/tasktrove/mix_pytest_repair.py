# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair-convert the pinned mix pytest cohorts into hidden-pytest TaskSpecs.

The retained cohorts' rows are native packages with a ``NoGrader`` placeholder whose
verifier resources carry the original TaskTrove python-tests archive: the
``instruction.md``, the hidden ``tests/test_solution.py`` and the ``environment/``
Dockerfile. The row converter rebuilds that unpacked archive shape and applies the
maintained hidden-pytest conversion — the agent writes under ``/app``, and one hidden
pytest file grades it in the workspace image.

The archive's grading behavior is pinned, not carried as a floating script (ruling
2026-11-19: a task's environment spec must fully determine its behavior). The
Dockerfile's floating ``pip install pytest pytest-timeout`` becomes the compiled
actor lock, and the harness's grading-time dependency whitelist becomes the compiled
grader lock installed after the workspace setup — the same packages the archive's
own ``tests/test.sh`` installed before running pytest, now resolved and hashed for
the source's python:3.10 interpreter. Each cohort's lock directory is keyed by its
TaskTrove config name, and the converter reads the cohort a row belongs to from its
declared dataset pin.

A row whose package deviates from the family contract its own grader requires (no
parsable hidden pytest file, several, or a test-free one) is a demonstrated source
defect recorded with the converter's evidence — the archive's ``tests/test.sh`` could
not have graded it either. A missing instruction, an unreadable archive, or an
unrecognized cohort pin rejects typed as well; nothing is silently rewritten.
"""

import base64
import json

from finestore.rl.curation import TaskFormat
from taskcompendium.convert.answers import source_defect, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.archives import TaskTroveConverter
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    INSTRUCTION,
    VERIFIER_DATA,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import (
    tasktrove_archive_task,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.python_unit_tests import (
    convert as convert_unit_tests,
)
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import (
    LOCKS_PACKAGE,
    pinned_setup,
)
from experiments.post_training.task_curation.environment_fidelity import archive_environment
from experiments.post_training.task_curation.images.build import compile_lock
from experiments.post_training.task_curation.ingest_stages.converter_binding import RowConverterBinding

COHORT_CONFIGS = {
    "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-f5dfdde8-retained-20261116-v1": (
        "laion__mix_h11_single_skill_only-v2"
    ),
    "open-athena/task-trove-laion-mix-h11-single-skill-only-v2-8d3e081c-taskcompendium-20261112": (
        "laion__mix_h11_single_skill_only-v2"
    ),
    "open-athena/task-trove-laion-mix-h8-original-tests-v2-5693c617-retained-20261116-v1": (
        "laion__mix_h8_original_tests-v2"
    ),
    "open-athena/task-trove-laion-mix-h8-original-tests-v2-0a779549-taskcompendium-20261112": (
        "laion__mix_h8_original_tests-v2"
    ),
}
"""The retained dataset pin each binding's rows carry, mapped to its TaskTrove config
name: the key the compiled actor and grader locks are stored under."""


def retained_package(row: RawRow, config: str) -> dict | ImportRejection:
    """One retained carrier row's unpacked archive shape, rebuilt from its package bytes."""
    try:
        task = TaskSpec.model_validate_json(row.data["task_spec"])
    except (KeyError, TypeError, ValueError) as error:
        return source_defect("missing_task_spec", f"The row carries no parsable TaskSpec: {error}")
    files: dict[str, str] = {}
    file_metadata: dict[str, dict] = {}
    for resource in task.resources.verifier:
        content = getattr(resource.source, "content_base64", None)
        if not isinstance(content, str):
            return unsupported("non_inline_package", f"{resource.path}: the package file is not an inline resource")
        files[resource.path] = content
        file_metadata[resource.path] = {"mode": resource.mode, "mtime_ns": resource.mtime_ns}
    if INSTRUCTION not in files:
        return unsupported("missing_instruction", f"The package carries no {INSTRUCTION}")
    data = {
        "path": task.source.row or row.data.get("path", ""),
        "instruction": base64.b64decode(files[INSTRUCTION]).decode(),
        "files": files,
        "file_metadata": file_metadata,
        "archive_links": {},
        "directory_metadata": {},
        "cohort_config": config,
    }
    if VERIFIER_DATA in files:
        try:
            data["verifier_data"] = json.loads(base64.b64decode(files[VERIFIER_DATA]))
        except (UnicodeDecodeError, ValueError) as error:
            return source_defect("invalid_verifier_data", str(error))
    return data


def _convert_row(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """The per-row conversion with the cohort's pinned environments applied."""
    config = row.data["cohort_config"]
    pinned_actor, grader_environment, pinned = pinned_setup(config, archive_environment(row.data["files"]))
    if pinned is None:
        return source_defect(
            "missing_compiled_locks",
            f"{config}: the cohort's compiled actor and grader locks are required before conversion",
        )
    converted = tasktrove_archive_task(
        row,
        convert=convert_unit_tests,
        environment=pinned_actor,
        grader_environment=grader_environment,
        output_paths=("/app",),
        pinned=pinned,
    )
    if isinstance(converted, ImportRejection) and converted.reason == "unsupported_variant":
        # The package deviates from the family contract its own grader requires: the hidden
        # pytest file is absent, unparsable, test-free, or the archive carries several. The
        # archive's tests/test.sh could not have graded it either — a demonstrated source
        # defect, recorded with the converter's evidence.
        return source_defect("package_variant", converted.detail)
    return converted


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Convert one retained mix row through the maintained hidden-pytest conversion."""
    config = COHORT_CONFIGS.get(row.source.dataset)
    if config is None:
        return source_defect("unknown_cohort_pin", f"{row.source.dataset}: the row's pin is not a mix cohort")
    data = retained_package(row, config)
    if isinstance(data, ImportRejection):
        return data
    return TaskTroveConverter(config, _convert_row)(RawRow(id=row.id, source=row.source, data=data), context)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    grader=None,
    controls=Controls(),
)

ACTOR_REQUIREMENTS = ("pytest", "pytest-timeout")
"""The archive Dockerfile's floating install, pinned by the compiled actor lock."""
GRADER_REQUIREMENTS = (
    "pytest-json-report",
    "requests",
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "tensorflow",
    "keras",
    "httpx",
    "aiohttp",
    "ddtrace",
    "django",
    "flask",
    "fastapi",
    "matplotlib",
    "seaborn",
    "pillow",
    "pydantic",
    "pytest-mock",
    "requests-mock",
    "faker",
    "pyyaml",
    "pytz",
    "cryptography",
    "bcrypt",
    "hypothesis",
)
"""The archive harness's grading-time dependency whitelist, pinned by the compiled grader
lock: the same packages the source's own ``tests/test.sh`` installed before running pytest.
The list's ``sklearn`` entry is omitted: it is the deprecated PyPI stub whose install always
failed and whose import ``scikit-learn`` already satisfies."""
LOCK_PYTHON_VERSION = "3.10"
"""The cohorts' python:3.10-slim base interpreter; a lock compiled for another
interpreter cannot install on it."""


def compile_cohort_locks() -> None:
    """Compile each cohort's actor and grader locks into its locks directory."""
    directory = LOCKS_PACKAGE
    for config in COHORT_CONFIGS.values():
        target = directory / config
        target.mkdir(parents=True, exist_ok=True)
        compile_lock(ACTOR_REQUIREMENTS, target / "actor.lock", python_version=LOCK_PYTHON_VERSION)
        compile_lock(GRADER_REQUIREMENTS, target / "grader.lock", python_version=LOCK_PYTHON_VERSION)


if __name__ == "__main__":
    compile_cohort_locks()
