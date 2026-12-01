# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the pinned codenet-python-v4 case sets from the sealed generation artifact.

The exclusion claim: only 3 hidden cases and a whitespace-collapsing compare; the
oracle exists — regenerate 20+ cases per task. The ruled campaign (coordinator
ruling 2026-12-01 msg 715814560f, option (b)) seals what the oracle actually
produced and admits only what meets the claim's own floor: rows whose sealed
case set carries 20+ hidden cases convert with their regenerated verifier
packages; the under-floor rows route as ruled-row exclusions (typed reason
``hidden-case coverage below the 20-case floor``, each row's measured case
count and oracle-rejection note bound in the checked-in ruled-exclusion
document from the sealed artifact). Graders fail closed — a 4-9-case verifier
is a weak grader we would be training against.

The binding verifies each row's recorded hash, loads its case set from the
sealed artifact fail-closed by body digest, rebuilds the verifier package (the
row's own ``tests/test.sh`` loop is unchanged — it globs
``tests/inputs/input_*.txt``), updates the metadata lineage, keeps every other
task contract byte-identical, and retargets the row identity. The population is
oracle-bearing (the golden ``solution/solve.sh`` per task), so the controls
stage runs the solve-script golden control per task.
"""

import base64
import hashlib
import json

from finestore.rl.curation import TaskFormat
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.code import EXECUTABLE_CONTROLS
from experiments.post_training.task_curation.ingest_stages.converter_binding import (
    TASK_SHA256_COLUMN,
    TASK_SPEC_COLUMN,
    RowConverterBinding,
    retarget_row_identity,
)

ARTIFACT_URI = (
    "s3://marin-us-east-02a/marin/users/benfeuer/atlas-cc-codenet-generation-20261201a/shards/"
    "generation-artifact.jsonl"
)
ARTIFACT_BODY_SHA256 = "45e3b701b1d1e5854a93f73e9f6fb9585b93c141c1e1e80b16e638e3ca6f807a"
CASE_FLOOR = 20
LINEAGE_REASON = (
    "Regenerated hidden-case sets from the pinned oracle (coordinator ruling 2026-12-01 msg 715814560f, "
    "option b: admit rows meeting the claim's 20-case floor; under-floor rows are ruled-row exclusions)"
)

_RECORDS: dict[str, dict] | None = None


def artifact_records() -> dict[str, dict]:
    """The sealed artifact's per-row records, loaded once and digest-verified."""
    global _RECORDS
    if _RECORDS is None:
        from rigging.filesystem.s3_compat import configure_coreweave_s3  # noqa: PLC0415
        from rigging.filesystem.storage_path import StoragePath  # noqa: PLC0415

        configure_coreweave_s3()
        body = StoragePath(ARTIFACT_URI).read_bytes()
        digest = hashlib.sha256(body).hexdigest()
        if digest != ARTIFACT_BODY_SHA256:
            raise ValueError(
                f"the sealed generation artifact {ARTIFACT_URI} hashes to {digest}, not the pinned "
                f"{ARTIFACT_BODY_SHA256}; the repair refuses to serve unverified case sets"
            )
        records: dict[str, dict] = {}
        for line in body.decode().splitlines():
            record = json.loads(line)
            records[record["path"]] = record
        _RECORDS = records
    return _RECORDS


def select(row: RawRow, context: ConversionContext) -> bool:
    """Admit only rows whose sealed case set meets the claim's 20-case floor.

    A row absent from the sealed artifact fails closed (the artifact covers the
    whole pinned population; a missing row means the wrong artifact).
    """
    record = artifact_records().get(row.data["path"])
    if record is None:
        raise ValueError(f"row {row.data['path']!r} is absent from the sealed generation artifact")
    return len(record["cases"]) >= CASE_FLOOR


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask:
    """One pinned row: verify its hash, rebuild its verifier package from the sealed artifact."""
    serialized = row.data[TASK_SPEC_COLUMN]
    if not isinstance(serialized, str):
        raise ValueError(f"repair row {row.data.get('path')!r} carries no serialized TaskSpec")
    if hashlib.sha256(serialized.encode()).hexdigest() != row.data[TASK_SHA256_COLUMN]:
        raise ValueError(f"row {row.data['path']!r} differs from its recorded content hash")
    original = TaskSpec.model_validate_json(serialized)
    # The grader stays the row's own native-package verifier (kind none — the Harbor
    # trial executes the package's declared tests/test.sh); nothing about it changes.
    if original.grader is not None and original.grader.kind not in (None, "none"):
        raise ValueError("codenet repair pins a native-package verifier; a converted grader is unexpected")

    record = artifact_records().get(row.data["path"])
    if record is None or len(record["cases"]) < CASE_FLOOR:
        raise ValueError(
            f"row {row.data['path']!r} is absent from the sealed artifact or below the {CASE_FLOOR}-case "
            "floor; under-floor rows route as ruled-row exclusions, never through this binding"
        )

    template = original.resources.verifier[0]
    regenerated = tuple(
        template.model_copy(
            update={
                "path": f"tests/inputs/input_{index}.txt",
                "source": template.source.model_copy(
                    update={"content_base64": base64.b64encode(case["inputs"].encode()).decode()}
                ),
            }
        )
        for index, case in enumerate(record["cases"])
    ) + tuple(
        template.model_copy(
            update={
                "path": f"tests/outputs/output_{index}.txt",
                "source": template.source.model_copy(
                    update={"content_base64": base64.b64encode(case["outputs"].encode()).decode()}
                ),
            }
        )
        for index, case in enumerate(record["cases"])
    )
    kept = tuple(
        item
        for item in original.resources.verifier
        if not str(item.path).startswith(("tests/inputs/", "tests/outputs/"))
    )
    rebuilt = []
    for item in kept:
        if str(item.path) == "metadata.json":
            document = json.loads(base64.b64decode(item.source.content_base64))
            document["num_tests"] = len(record["cases"])
            document["case_regeneration"] = {
                "artifact_body_sha256": ARTIFACT_BODY_SHA256,
                "cases": len(record["cases"]),
                "floor": CASE_FLOOR,
            }
            item = item.model_copy(
                update={
                    "source": item.source.model_copy(
                        update={"content_base64": base64.b64encode(json.dumps(document, indent=1).encode()).decode()}
                    )
                }
            )
        rebuilt.append(item)
    resources = original.resources.model_copy(update={"verifier": tuple(rebuilt) + tuple(regenerated)})

    repaired_task = original.model_copy(update={"resources": resources})
    repaired, identity = retarget_row_identity(repaired_task, row)
    return NormalizedTask(repaired, identity)


INGEST_CONVERTER = RowConverterBinding(
    convert=convert,
    select=select,
    source_format=SourceFormat.PARQUET,
    task_format=TaskFormat.TASKSPEC,
    # The rows' own build contexts and graders stand; no environment is rebuilt.
    grader=None,
    controls=EXECUTABLE_CONTROLS,
)
