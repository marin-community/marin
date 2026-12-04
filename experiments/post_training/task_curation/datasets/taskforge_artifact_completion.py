# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RL data for BixBench artifact-completion failures, pending Atlas qualification."""

import json
from functools import partial

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, IntendedUse, OracleCommand, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "taskforge-artifact-completion"
REPO = f"timodonnell/{DATASET}"
REVISION = "2c3f0114edf9a5d4bae9bc00bc720f24137211dd"
VERSION = "2026.12.04.1"
ORACLE_PATH = "solution/solve.py"
EVIDENCE_URL = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}"
BASELINE_EVIDENCE_URL = f"https://huggingface.co/datasets/{REPO}/blob/8c031fe9f495fd251b2f25c83a8c04c0f6163542"
EXPERIMENT_URL = (
    "https://github.com/timodonnell/post-training-data-experiments/blob/"
    "682a74a15d2823848b1f04c7c6d2b2bceb127406/"
    "experiments/2026-12-03-bixbench-description-diversity/README.md"
)
RUBRIC = """
Check that the supplied files and instructions determine the answer artifact, and
that its required path and JSON, XML or CSV format agree with the private grader.
Run the released reference program when checking solvability; do not accept the
private expected answer as proof. Look for ambiguous calculations, inconsistent
fixtures, impossible recovery steps, and answer leakage into the policy workspace.
The six families exercise answer-file delivery, aggregation, script recovery,
stale outputs, quoted paths and optional diagnostics. They share generator
templates across train and held-out splits. Small answer spaces and fixed paths
limit diversity. Reward checks the artifact, not clean termination after success.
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


def original_solution(task: TaskSpec) -> OracleCommand:
    return OracleCommand(f"python3 /{ORACLE_PATH}", answer_file=task.output_paths[0])


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        _split("train", 5000, IntendedUse.TRAIN),
        _split("calibration", 6, IntendedUse.EVAL),
        _split("evaluation", 60, IntendedUse.EVAL),
    ]


def _split(split: str, count: int, use: IntendedUse) -> RlDataSource[CurationRecipe]:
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
            oracle_solutions=True,
        ),
        info=SourceInfo(
            origin=SourceOrigin.TIMODONNELL,
            upstream_dataset=DATASET,
            upstream_name="RL data for BixBench artifact-completion failures",
            subset=split,
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}",
            build_path="BixBench artifact-completion intake",
            data_restriction=DataRestriction.OPEN,
            task_format=TaskFormat.TASKSPEC,
            count=count,
            family="terminal-agent",
            tags=("agentic", "multi-turn", "synthetic", "taskforge", "artifact-completion", "license:apache-2.0")
            + (("eval",) if use is IntendedUse.EVAL else ()),
            notes=(
                "Synthetic tasks targeting missing answer-file submissions and related tool-use and stopping "
                "problems observed in Mochi's BixBench traces. Contains no BixBench benchmark examples; "
                "improvement on BixBench after RL has not been measured. "
                f"{count:,} {split} tasks. Only train is for training; calibration and evaluation are held out. "
                "DeepSeek V4.1 Flash authored six seeded generators through Taskforge's staged SDK; "
                "their seeded expansion supplied 5,000 training fixtures. DeepSeek then rewrote every "
                "training description and GLM 5.3 independently reviewed each rewrite. Normalized unique "
                "descriptions increased from 6 to 5,000; executable contracts remained identical. "
                "The six calibration and 60 evaluation tasks retain their original bytes. Splits have "
                "disjoint seeds and visible fixtures but share six computational templates. "
                "On a fixed balanced sample of 60 rewritten training tasks, DeepSeek achieved 60/60 "
                "artifact and clean-stop successes in fresh contexts. It also authored the descriptions; "
                "the full training set has not been evaluated with a model. On the unchanged evaluation "
                "split: DeepSeek 60/60 artifact and clean-stop successes; mochi 53/60 artifact, 40/60 "
                "with clean stop. Small answer spaces and fixed paths limit problem diversity; artifact "
                "reward does not penalize subsequent looping. Case metadata, grader "
                "resources and reference programs contain private answers. Atlas qualification is pending. "
                f"Baseline executable validation reused: {count:,}/{count:,} Docker reference programs passed; "
                f"{6 * count:,}/{6 * count:,} invalid-answer checker calls rejected. These are not full agent "
                "episodes; missing-file and chat-only/wrong-path checks share the absent-file input. "
                "Scripted rollout/private-verifier controls cover 12 training and 6 calibration tasks, "
                "four controls each. "
                f"Baseline validation evidence: {BASELINE_EVIDENCE_URL}/metadata/validation.jsonl. "
                f"Baseline rollout controls: {BASELINE_EVIDENCE_URL}/metadata/training-integration.json. "
                f"Rewrite contract and answer checks: {EVIDENCE_URL}/metadata/packaging.json. "
                f"Rewritten training sample: {EVIDENCE_URL}/metadata/solver-validation-60.json. "
                f"Generation, proposals, validation and limitations: {EXPERIMENT_URL}"
            ),
        ),
    )
