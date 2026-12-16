# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BixBench instruction-following fixes, pending Atlas qualification."""

import json
from functools import partial

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, IntendedUse, OracleCommand, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "bixbench-instruction-following-fixes"
REPO = f"timodonnell/{DATASET}"
REVISION = "2c3f0114edf9a5d4bae9bc00bc720f24137211dd"
VERSION = "2026.12.15.2"
ORACLE_PATH = "solution/solve.py"
EXPERIMENT_URL = (
    "https://github.com/timodonnell/post-training-data-experiments/blob/"
    "682a74a15d2823848b1f04c7c6d2b2bceb127406/"
    "experiments/2026-12-03-bixbench-description-diversity/README.md"
)
RUBRIC = """
Check input filenames, computation, output path and format against the public
instructions, worker files, output_paths and grader_data. Parameters may be supplied
in public query files. Apply only the matching task-family criteria below; the
public task determines the requirements.

The required file is the submission. Check that the prompt specifies the destination
the grader reads; a chat reply or stdout alone cannot satisfy file delivery. Creating
a missing output directory is normal when the task permits it.

JSON: the grader requires one object with the sole key "answer" and a string value.
Check that these restrictions are public, including string-valued numeric answers.
Compare parsed values; whitespace outside strings and equivalent escaping may vary.

XML: check that the prompt specifies one answer root with no attributes or child
elements. Compare its decoded text exactly, preserving whitespace inside the answer
and escaped ampersands or angle brackets. Accept equivalent entity spellings and a
valid XML declaration when the grader does.

CSV: check that the prompt specifies one header field named answer and one data row
with one field. Compare the parsed value as text, preserving quoted commas and
embedded newlines. Valid quoting and an optional terminal newline are acceptable.

commit_result: the public result JSON supplies sample_id and an integer value. Check
the requested concatenation: sample_id, one colon, then the decimal value with its
sign. These values are intentionally public because the task exercises delivery of
an already computed result.

filtered_aggregate: sum signed integer values from CSV rows whose cohort matches the
query AND whose include field is yes. Check both filters against the public request
and reference. An empty selection sums to zero.

recover_script: check the selection by proportional reduction, (before - after) /
before, with positive before values. Verify ties using the full lexicographic sample
identifier; its first character cannot resolve ties between names sharing a prefix.
The starter script deliberately uses the wrong delimiter. Repairing or replacing it
is intended work when the public CSV is valid and the prompt permits it.

replace_stale: count distinct identifiers in allowed.json with at least one score >=
the query threshold. Duplicate rows count once; a lower score does not cancel a
qualifying observation. Check that the stale output is replaceable and differs from
the recomputed answer.

quoted_paths: resolve query.input_path relative to /workspace and select the CSV
record named by query.sample. Require one matching value or a public disambiguation
rule. Preserve spaces in paths and the full text value, including quotes, commas,
XML metacharacters and embedded newlines; trimming or double-escaping changes it.

finish_after_noise: sum signed integer event values whose kind matches query.json
and write the required JSON artifact. The optional progress log is a distractor;
check that solving the task requires neither its contents nor following its advice.

Worker and all resources are public; oracle and verifier resources are private
review evidence. Check references against visible input values where previews are
complete. The finished result, broken starter script and stale output are intentional
public inputs in their respective families.

Repeated templates and small answer spaces limit diversity without invalidating a
coherent instance. Artifact reward does not establish clean termination or absence
of looping after the correct file is saved.
"""


def convert(row: RawRow, _context: ConversionContext, *, split: str) -> TaskSpec:
    expected_use = "training" if split == "train" else "evaluation"
    if row.data["split"] != split or row.data["intended_use"] != expected_use:
        raise ValueError(f"Artifact-completion row belongs to another split: {row.data['task_id']}")
    task = TaskSpec.model_validate_json(row.data["task_json"])
    case = json.loads(row.data["case_json"])
    if task.id != row.data["task_id"] or case["id"] != task.id or case["split"] != split:
        raise ValueError("Artifact-completion task and reference program have different identities")
    # Case metadata contains answers. Only the reference program is installed,
    # and only for oracle execution; the policy's resources stay byte-identical.
    oracle = inline_resource(ORACLE_PATH, case["solution"].encode())
    return task.model_copy(
        update={
            "id": row.id,
            "source": row.source,
            "resources": task.resources.model_copy(update={"oracle": (*task.resources.oracle, oracle)}),
        }
    )


def original_solution(_task: TaskSpec) -> OracleCommand:
    return OracleCommand(f"python3 /{ORACLE_PATH}")


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _split("train", IntendedUse.TRAIN),
        _split("calibration", IntendedUse.EVAL),
        _split("evaluation", IntendedUse.EVAL),
    ]


def _split(split: str, use: IntendedUse) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        config=CurationRecipe(
            name=f"{DATASET}-{split}",
            version=VERSION,
            intended_use=use,
            source=HfSource(REPO, REVISION, (f"data/{split}.parquet",), SourceFormat.PARQUET),
            convert=partial(convert, split=split),
            rubric=RUBRIC,
            controls=Controls(golden=original_solution),
        ),
        info=SourceInfo(
            origin=SourceOrigin.TIMODONNELL,
            upstream_dataset=DATASET,
            upstream_name="BixBench Instruction-Following Fixes",
            subset=split,
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            build_path="BixBench instruction-following fixes intake",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            family="terminal-agent",
            tags=("agentic", "multi-turn", "synthetic", "taskforge", "artifact-completion", "license:apache-2.0")
            + (("eval",) if use is IntendedUse.EVAL else ()),
            notes=(
                "Synthetic tasks targeting missing answer-file submissions and related tool-use failures "
                "observed in Mochi's BixBench traces. Contains no BixBench benchmark examples; "
                "improvement on BixBench after RL has not been measured. "
                "Only train is for training; calibration and evaluation are held out. Splits have "
                "disjoint seeds and input files but share six computational templates. Small answer "
                "spaces and fixed paths limit diversity. Reward checks the saved artifact and does "
                "not penalize subsequent looping. Reviewed training admission remains pending. "
                f"Generation, validation and limitations: {EXPERIMENT_URL}"
            ),
        ),
    )
