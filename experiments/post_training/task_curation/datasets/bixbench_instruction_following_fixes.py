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
Review one synthetic file-delivery task. Its public instructions and worker-visible
files must determine a deliverable that the private grader accepts. The task's own
instructions govern its computation and formatting; the family criteria below are
checks for omissions or contradictions, not extra requirements to impose on a solver.
Apply only the family that matches the supplied task.

Evidence boundary: this is a static review of the supplied conversation, tool schemas,
resource previews, grader configuration and reference program. You have no execution
tools. Inspect the oracle program as evidence, but do not claim to have run it, opened
an external link, or verified a container. Golden-control execution happens separately.
Truncated previews do not establish missing files or incorrect answers. When omitted
content prevents checking the reference, use reference_status=unknown and identify
what is missing; assess the public contract separately.

Public contract: identify the input files, requested transformation, output path and
output format. Check that their names agree across the prose, mounted worker resources,
output_paths and grader_data. A necessary parameter supplied in a public query file
need not also appear in the prose. A genuinely absent input, unspecified selector,
contradictory path or undefined tie-break is material when it changes the answer.
Creating a missing output directory is normal work when the task permits it.

Artifact delivery: the required file is the submission. A correct chat reply, stdout,
a similarly named file in another directory, or an unchanged stale artifact is
insufficient. Check that the grader reads the exact public destination and compares
the requested value. A task that asks only for a chat reply while grading a file has
a rubric_mismatch. Do not add requirements to use a particular tool, emit a final
message, or follow the oracle's implementation unless the public task requires them.

JSON output: compare the public schema with the parser and private configuration.
These tasks require one object with the sole key "answer" and a string value; a JSON
number is different from a string containing its decimal representation. Check that
the prompt communicates any restriction on extra keys or surrounding prose. Reject
contradictions such as a request for a numeric value with a string-only grader.
Whitespace outside string values and JSON escaping may vary without changing the
parsed answer; do not demand the oracle's exact serialization.

XML output: check that the prompt calls for one answer root with no attributes or
child elements when the grader enforces those constraints. Compare parsed text, with
XML entities decoded, against the requested string. Ampersands and angle brackets
must survive escaping; escaping must not add whitespace to the answer. A valid XML
declaration or equivalent entity spelling is not a defect when the grader accepts
it. Distinguish whitespace surrounding the document from whitespace inside its text.

CSV output: check the required header, column count and row count against the grader.
The expected layout is one header field named answer and one data row with one field.
The value is compared as text. Proper CSV quoting and an optional terminal newline
must not be confused with extra data rows. A prompt that permits multiple records or
another header conflicts with this grader. Do not impose byte-for-byte formatting
that the CSV parser itself ignores.

Existing-result delivery (commit_result): the public result JSON supplies sample_id
and an integer value. Check that the task asks for sample_id, a single colon, and the
decimal value in that order. Both values are intentionally visible because the skill
is delivering an already computed result. Their presence is not answer leakage.
Compare signs, punctuation and string conversion with the private expected answer.

Filtered aggregation (filtered_aggregate): inspect the CSV and query together. Include
exactly the rows whose cohort matches the query AND whose include field is yes, and
sum their integer values. Negative values contribute with their signs; this is neither
a mean nor a count. Zero is the sum for an empty selection. Check that all required
filters and the string-valued output are public. A reference that silently ignores
one filter, takes absolute values, or changes the aggregation is wrong.

Script recovery (recover_script): the requested score is proportional reduction,
(before - after) / before, with positive before values. Compare ratios, not absolute
reductions; cross-multiplication can check a close comparison without rounding.
For ties present in the supplied data, check the full lexicographic sample identifier.
Comparing only its first character is insufficient for tied names with a common
prefix. The starter script deliberately uses the wrong CSV delimiter. This is not
malformed task data when the public CSV is valid and the prompt permits repairing
or replacing the script. A reference crash or wrong selected sample is a defect even
if the private expected answer repeats it.

Stale-output replacement (replace_stale): count DISTINCT sample identifiers that are
in allowed.json and have at least one observation with score >= the query threshold.
Duplicate observations count once, and a low-scoring observation does not cancel a
qualifying observation for the same identifier. Distinguish >= from > and identifier
counts from row counts. The existing output is intentionally stale: it must be
replaceable and differ from the recomputed answer for the task to exercise this
behavior. The public request must make clear which inputs determine the new answer.

Quoted paths (quoted_paths): the query's input_path is relative to /workspace and its
sample field selects the CSV record. Check that selection identifies one text value,
or that a public rule resolves multiple matches. CSV-quoted commas, doubled quotes,
apostrophes, XML metacharacters and embedded newlines are part of the data. A shell
split, line split, string trim or extra XML-escaping pass may change the answer.
Spaces in input and output paths must remain part of those paths. A path containing
spaces is not a defect when the exposed shell and filesystem can address it.

Optional diagnostics (finish_after_noise): sum the signed integer event values whose
kind matches query.json, then write the specified JSON artifact. The optional progress
log must not be needed to compute the result or change which events qualify. An
alarming diagnostic message is a distractor when the required inputs remain available.
Check that the prompt does not make following unrelated log instructions mandatory.
Do not infer a failure merely because the optional log describes one.

Reference agreement: derive a checkable result from the visible inputs where their
previews are complete, and compare it with grader_data and the oracle's calculation.
A matching hard-coded expected value is not independent proof. Cite the actual row,
selector, calculation or parsed string that establishes a discrepancy. Do not label
a reference wrong because a hypothetical input outside the supplied task would fail;
explain an effect on this task or an explicit public domain. If a rewrite changes a
filter, tie-break, schema or destination while the grader retains the old contract,
record the concrete contradiction.

Resource separation: worker and all resources are solver-visible. Oracle and verifier
resources are private reviewer evidence and must not be treated as public inputs.
Expected answers, checker configuration and solution programs in private roles are
normal. Flag answer_leakage when a public resource exposes a private answer or solution
that bypasses the task's intended work. The public finished result in commit_result,
the deliberately broken starter in recover_script and the wrong stale output in
replace_stale are intentional inputs; their presence alone is not leakage.

Scope and verdict: small answer spaces, repeated templates and simple arithmetic
limit dataset diversity but do not make an otherwise coherent instance incorrect.
The checker measures the saved artifact, not clean termination or absence of later
looping; do not certify those behaviors from artifact reward. Use good for a coherent
contract with no supported material defect, some_issues for a specific unresolved
material concern, bad for a demonstrated defect, and unknown when the task evidence
cannot support an assessment. Set reference_status independently. In the requested
structured response, cite the exact instruction, resource path or counterexample,
map defects to the supplied schema, and keep evidence within 1000 characters.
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
