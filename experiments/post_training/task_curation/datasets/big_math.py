# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert Big-Math's verified closed-form problems with verifyit's in-process math comparator."""

import re

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import demands_proof, math_answer_task, source_defect, unsupported
from taskcompendium.pipeline.controls import reference_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import (
    Controls,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    RawRow,
)

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

REPO = "SynthLabsAI/Big-Math-RL-Verified"
REVISION = "c75d2f117cddfecb6bd08756e61e508e59732b21"
SOURCE_ID = "SynthLabs:Big-Math-RL-Verified"
NATIVE_FIELDS = frozenset({"problem", "answer", "source", "domain", "llama8b_solve_rate"})
CARD_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/README.md"

CONTROLS = Controls(golden=reference_reply)

# Some answers went through one string escape too few or too many. Unescaped once more, a LaTeX command's backslash and
# first letter became a JSON single-letter escape (RFC 8259, section 7): ``\text`` -> tab + ``ext``, ``\frac`` -> form
# feed + ``rac``. Escaped once more, every backslash was doubled (``\\text{ or }``). The newline is not repaired: before
# a letter it is also a line break in a multi-line answer.
ESCAPED_LETTERS = {"\t": "t", "\r": "r", "\f": "f", "\b": "b"}
# Every command that the pinned revision's answers spell with a control character in place of the backslash, some of
# them misspelled at the source (``\rigth``). A control character before other letters is whitespace and stays: a tab
# that indents a line before ``sin`` (``\n\tsin x``) or separates a variable (``x =\ty + 1``).
DAMAGED_COMMANDS = frozenset(
    """
    bar beta bi big bigcup bigg binom bm bold boxed buildrel bullet
    ffrac finity forall frac from frown
    rDelta rangle rdots re redirect reflect rg rho rig right rightarrow rigth ring ringtext rob root rugnick
    tan tau text textarea textbackslash textbf textcirc textcircled textdegree textinfty textit textmathbb textpi
    textpm textprime textrm textsqrt the theta thood tilde times tiny tleq tleqslant to token top triangle
    """.split()
)
CONTROL_BEFORE_LETTERS = re.compile("([" + "".join(ESCAPED_LETTERS) + "])([A-Za-z]+)")
DOUBLED_COMMAND = re.compile(r"\\\\(?=[A-Za-z])")
BACKSLASH_RUN = re.compile(r"\\+")


def repaired_answer(answer: str) -> str:
    """The answer with each LaTeX command's single backslash restored."""
    # Escaping doubles every backslash, so only an answer whose backslash runs all have even length was escaped twice.
    # Elsewhere a double backslash before a letter is a row break (``x = 4 \\y = -3``).
    if DOUBLED_COMMAND.search(answer) and all(len(run) % 2 == 0 for run in BACKSLASH_RUN.findall(answer)):
        answer = answer.replace("\\\\", "\\")
    return CONTROL_BEFORE_LETTERS.sub(_restored_command, answer)


def _restored_command(match: re.Match[str]) -> str:
    name = ESCAPED_LETTERS[match.group(1)] + match.group(2)
    return "\\" + name if name in DAMAGED_COMMANDS else match.group()


def convert_problem(row: RawRow, _context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Build the comparator task for the row, dropping rows no comparator can carry."""
    native = dict(row.data)
    if (
        set(native) != NATIVE_FIELDS
        or not isinstance(native["problem"], str)
        or not native["problem"].strip()
        or not isinstance(native["answer"], str)
        or not native["answer"].strip()
        or not isinstance(native["source"], str)
        or not isinstance(native["domain"], list)
        or not all(isinstance(item, str) for item in native["domain"])
        or not isinstance(native["llama8b_solve_rate"], float)
    ):
        return source_defect(
            "incomplete_big_math_contract", "Expected the five original fields with a nonempty problem and answer"
        )
    # Restore before stripping: a damaged command at the start of the answer begins with a control character.
    problem, answer = native["problem"].strip(), repaired_answer(native["answer"]).strip()
    if demands_proof(problem, answer):
        return unsupported(
            "unsupported_proof_contract", "A proof response cannot be compared with one closed-form reference answer"
        )
    task = math_answer_task(
        row,
        prompt=problem,
        answer=answer,
        evidence={
            "source_id": SOURCE_ID,
            "native_source": native["source"],
            "domain": native["domain"],
            "llama8b_solve_rate": native["llama8b_solve_rate"],
        },
    )
    if isinstance(task, ImportRejection):
        return task
    task = task.model_copy(
        update={
            "tags": ("train", "math", "big-math"),
            "labels": {
                "source_id": SOURCE_ID,
                "native_source": native["source"],
                "domain": ",".join(native["domain"]),
            },
        }
    )
    change = NormalizationChange(
        field="context.events",
        reason=(
            f"Carry only the problem into the context; the dataset's llama8b_solve_rate difficulty column is "
            f"retained as verifier evidence and never shown to the policy. Source card: {CARD_URL}"
        ),
        original="The native row carries the problem alongside its verified answer and difficulty metadata.",
        replacement=(
            "The task context carries the verbatim problem as the sole user message; the answer stays bound "
            "as the comparator's expected answer and the difficulty metadata stays in verifier evidence."
        ),
    )
    changes = [change]
    if answer != native["answer"].strip():
        changes.append(
            NormalizationChange(
                field="expected_answer",
                reason="Restore LaTeX backslashes that a string escape turned into control characters or doubled",
                original=native["answer"],
                replacement=answer,
            )
        )
    return NormalizedTask(task, tuple(changes))


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                origin=SourceOrigin.SYNTHLABS,
                upstream_dataset="Big-Math-RL-Verified",
                upstream_name="SynthLabsAI/Big-Math-RL-Verified",
                build_path="Big-Math intake",
                family="math-answer",
                data_restriction=DataRestriction.OPEN,
                tags=("rlvr", "single-turn"),
                notes=(
                    "Verified closed-form problems, graded in process by verifyit's math comparator against the "
                    "dataset's own answer. Proof requests and references the comparator cannot parse are dropped "
                    "at conversion rather than graded permissively. The llama8b_solve_rate difficulty column stays "
                    "in verifier evidence and never enters the policy context."
                ),
            ),
            config=CurationRecipe(
                name="big-math-mathspec",
                source=HfSource(REPO, REVISION, ("data/train-00000-of-00001.parquet",), SourceFormat.PARQUET),
                convert=convert_problem,
                version="2",
                intended_use=IntendedUse.TRAIN,
                controls=CONTROLS,
            ),
            pipeline=process_rows,
        )
    ]
