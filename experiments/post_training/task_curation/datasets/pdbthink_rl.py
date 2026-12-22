# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""
PDBThink coordinate-reasoning RL tasks.

These tasks use the benchmark's 19 question families with separately sampled structures
and questions. Programmatic coordinate oracles supply gold answers; DeepSeek v4.1 Flash
authors the model-visible prose. The RL validation/test splits belong to this generated
release and are separate from the published PDBThink evaluation panel.

The pinned release's validation found zero duplicate questions or overlap between splits
by source entry, source group, sequence or recorded RCSB 30% sequence cluster. It also
checked exclusion against the recorded benchmark inventory. All 68 structure hashes in
Marin's benchmark manifest at PDBThink revision 1bf06a464b2eab2f1e16c4dd16714314f225e196
are in that exclusion inventory. These checks cover the recorded inventories; a changed
benchmark panel needs another overlap check. See the published evidence:
https://huggingface.co/datasets/timodonnell/pdbthink-rl/blob/7724388831f4fdeaa8b1f77a626c2ea6dfc1fd74/release/validation.json
https://huggingface.co/datasets/timodonnell/pdbthink-rl/blob/7724388831f4fdeaa8b1f77a626c2ea6dfc1fd74/release/audits/exclusion.json

Use `pdbthink-rl` for all 19 groups in the training split, with catalog ID
`timodonnell:pdbthink-rl/train`. Validation and test remain separate sources.

Use `pdbthink-rl-train-mochi-sft-screened` to select the 11 question groups accepted by
the Mochi-SFT sequential screening run, informally called the "30% threshold":
https://github.com/marin-community/marin/pull/13611#issuecomment-7872763497
This preset freezes that run's pass decisions. They apply to step 400407, at most
16 rollouts per task and a 16,384-token output budget.
Both combined training sources require an explicit `--source` selection. A curation
run without `--source` processes the 19 individual training sources once each.

Print a conversion plan with:

    uv run python -m experiments.post_training.task_curation.driver --mode quick \
      --source pdbthink-rl-train-mochi-sft-screened --output-root /tmp/pdbthink-screened

After FULL curation, select catalog ID `timodonnell:pdbthink-rl/train/mochi-sft-screened`
in the experiment's task-set definition, where task quotas are configured. See
`docs/references/task-curation.md#define-and-lock-a-task-set` for the build and lock
workflow. The screened source must pass curation before building a training task set.

All 19 groups are also available separately in each original split. For example,
`pdbthink-rl-train-g01` has catalog ID `timodonnell:pdbthink-rl/train/G01`; replace
`train` with `validation` or `test` for held-out sources. Choose one combined training
source, or individual sources for per-group quotas, to avoid overlapping inputs in
a task set. Each task retains its `family`,
`split` and `source_group` labels.
"""

import hashlib
import io
import json
import tarfile
from functools import partial
from pathlib import Path
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.tasks import conversation_task
from taskcompendium.grader import GraderPackage
from taskcompendium.models import TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    archive_file,
    archive_resources,
    archive_script_grader,
    unpack_task_binary,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import (
    CurationSelection,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "pdbthink-rl"
REPO = f"timodonnell/{DATASET}"
REVISION = "7724388831f4fdeaa8b1f77a626c2ea6dfc1fd74"
VERSION = "2026.12.22.1"
FAMILIES = (
    "G01",
    "G02",
    "G03",
    "G04",
    "I01",
    "N01",
    "P01",
    "P02",
    "P03",
    "S01",
    "S02",
    "S03",
    "S04",
    "S05",
    "S06",
    "S07",
    "S08",
    "S09",
    "T01",
)
# Frozen decisions from the Mochi-SFT step 400407 sequential screen, with up to 16 rollouts
# per task and a 16,384-token output budget (the informal "30% threshold").
# https://github.com/marin-community/marin/pull/13611#issuecomment-7872763497
MOCHI_SFT_SCREENED_FAMILIES = (
    "G01",
    "G02",
    "G03",
    "P02",
    "P03",
    "S01",
    "S02",
    "S03",
    "S04",
    "S08",
    "S09",
)
SOLUTION_PATH = "solution/answer.txt"
STATUS_ADAPTER_PATH = "pdbthink_rl_grader.py"
STATUS_ADAPTER = inline_resource(STATUS_ADAPTER_PATH, Path(__file__).with_name(STATUS_ADAPTER_PATH).read_bytes())
RUBRIC = """
The solver answers from the displayed protein coordinates without tools or external
resources. Check that the question identifies its atoms, residues, chains or candidates
unambiguously and supplies the necessary coordinates and operational definitions.
Use the task's private packaged gold contract and verifier as review evidence.
Do not substitute biological intuition for the stated geometric definitions.

Distances, contact cutoffs, torsion intervals and numerical tolerances must agree with
the question and gold contract. Residue sets require every qualifying member; a partial
match is not a successful answer. G04 ranks nonbonded steric overlaps and excludes
unsupported ligand/cap topology. S04 uses Kabsch-Sander DSSP hydrogen-bond assignments:
H/G/I are helix, E/B are strand and other assigned states are coil. Extended torsions
alone do not imply strand. S05 uses the stated DSSP denominator and class thresholds.
T01 distinguishes gained and lost contacts in the order specified by the two structures.

The system and user messages are the complete model input. Gold, source metadata,
solution files and verifier programs must remain private. The answer is a final chat
reply in the prompt's FINAL format; no file creation or computational tool use is
required or permitted. The host writes the captured reply to the verifier's input file.
"""


def select(row: dict[str, Any], _context: ConversionContext, *, split: str, families: tuple[str, ...]) -> bool:
    return row["split"] == split and row["family"] in families


def decode(row: dict[str, Any], context: ConversionContext) -> dict[str, Any]:
    """Keep source metadata and private answers in the JSON-safe row used by admission."""
    data = unpack_task_binary(row, context)
    with tarfile.open(fileobj=io.BytesIO(row["solution_binary"]), mode="r:gz") as archive:
        stream = archive.extractfile(SOLUTION_PATH)
        assert stream is not None
        solution = stream.read().decode()
    return {
        **{key: value for key, value in row.items() if key not in ("task_binary", "solution_binary")},
        **data,
        "solution": solution,
    }


def validated_prompt(data: dict[str, Any], *, split: str, families: tuple[str, ...]) -> dict[str, str]:
    """Bind the displayed input to the corrected release and the requested population."""
    if data["split"] != split:
        raise ValueError(f"PDBThink row belongs to another split: {data['path']}")
    if data["family"] not in families:
        raise ValueError(f"PDBThink row belongs to another question group: {data['path']}")
    if data["dataset_version"] != "1.5.0":
        raise ValueError("PDBThink RL requires the corrected v1.5.0 release")
    if data["archive_sha256"] != data["task_sha256"]:
        raise ValueError("PDBThink task archive checksum mismatch")
    prompt_file = archive_file(data, "prompt.json")
    assert prompt_file is not None
    prompt = json.loads(prompt_file)
    digest = hashlib.sha256((prompt["system_prompt"] + "\n" + prompt["user_prompt"]).encode()).hexdigest()
    if digest != data["prompt_sha256"]:
        raise ValueError("PDBThink model input checksum mismatch")
    return prompt


def convert(
    row: RawRow, context: ConversionContext, *, split: str, families: tuple[str, ...]
) -> TaskSpec | ImportRejection:
    data = row.data
    prompt = validated_prompt(data, split=split, families=families)
    grader = archive_script_grader(
        data,
        required=("tests/gold.json", "tests/verify.py", "tests/coordinate_scoring/scorers.py"),
        environment=required_grader_environment(context),
        answer_path="/app/answer.txt",
    )
    if isinstance(grader, ImportRejection):
        return grader
    grader = grader.model_copy(update={"argv": ("python3", f"/tests/{STATUS_ADAPTER_PATH}")})
    resources = archive_resources(data)
    solution = inline_resource(SOLUTION_PATH, data["solution"].encode())
    task = conversation_task(
        row,
        events=(
            TextMessage(role="system", content=prompt["system_prompt"]),
            TextMessage(role="user", content=prompt["user_prompt"]),
        ),
        package=GraderPackage(grader, (*resources.verifier, STATUS_ADAPTER, solution)),
    )
    return task.model_copy(
        update={
            "tags": ("protein", "coordinate-reasoning", "single-turn", "tool-free", row.data["family"]),
            "labels": {"family": row.data["family"], "split": split, "source_group": row.data["source_group"]},
        }
    )


def original_solution(task: TaskSpec) -> Reply:
    solution = next(resource for resource in task.resources.verifier if resource.path == SOLUTION_PATH)
    return Reply(TextMessage(role="assistant", content=resource_bytes(solution).decode()))


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _source("train", IntendedUse.TRAIN, group=None, families=FAMILIES, selection=CurationSelection.EXPLICIT),
        *(
            _source(split, use, group=family, families=(family,), selection=CurationSelection.DEFAULT)
            for split, use in (
                ("train", IntendedUse.TRAIN),
                ("validation", IntendedUse.EVAL),
                ("test", IntendedUse.EVAL),
            )
            for family in FAMILIES
        ),
        _source(
            "train",
            IntendedUse.TRAIN,
            group="mochi-sft-screened",
            families=MOCHI_SFT_SCREENED_FAMILIES,
            selection=CurationSelection.EXPLICIT,
        ),
    ]


def _source(
    split: str, use: IntendedUse, *, group: str | None, families: tuple[str, ...], selection: CurationSelection
) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        selection=selection,
        pipeline=process_rows,
        config=CurationRecipe(
            name=f"{DATASET}-{split}-{group.lower()}" if group else DATASET,
            version=VERSION,
            intended_use=use,
            source=HfSource(
                REPO,
                REVISION,
                (f"release/data/{split}-*.parquet",),
                SourceFormat.PARQUET,
                select=partial(select, split=split, families=families),
                decode=decode,
            ),
            convert=partial(convert, split=split, families=families),
            rubric=RUBRIC,
            controls=Controls(golden=original_solution),
            grader=GRADER_PACKAGES,
        ),
        info=SourceInfo(
            origin=SourceOrigin.TIMODONNELL,
            upstream_dataset=DATASET,
            upstream_name="PDBThink RL Coordinate Tasks",
            subset=f"{split}/{group}" if group else split,
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            build_path="PDBThink RL coordinate-task intake",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKCOMPENDIUM,
            family="protein-coordinate-reasoning",
            tags=("rlvr", "single-turn", "tool-free", "protein", "synthetic", "license:apache-2.0")
            + (("eval",) if use is IntendedUse.EVAL else ()),
            notes=(
                "Corrected v1.5.0 coordinate questions with deterministic gold and DeepSeek-authored prose. "
                "Uses the source's private packaged verifier and preserves grouped splits. "
                f"Generation, validation and limitations: https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md"
            ),
        ),
    )
