# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""NuminaMath-LEAN rows whose statement and proof people wrote, as Lean training tasks.

NuminaMath-LEAN (Project Numina, Apache-2.0) pairs competition problems with Lean 4 statements, most of
them autoformalized. This source keeps the 9,475 rows with a human statement and a complete human proof
(``author == "human"``, ``ground_truth_type == "complete"``). Each task asks for a proof of the frozen
statement and is graded like ProofNet-Verified (``proofs.py``). The row's own proof, kept in the task's
evidence and never shown to the solver, is the golden control. At the pinned revision 6,834 rows have a
statement the grader can freeze, and the human proofs of 4,035 of them compile without ``sorry`` with
the grader's toolchain (``PASSING_PROOFS``); only those 4,035 become tasks, so every task has a working
golden control whether or not the pipeline samples it.

A row is rejected before it reaches the grader when it comes from MATH's test split, which holds
MATH-500, when Prime Intellect's Lean environments (Apache-2.0), which pin the same toolchain, record
its statement as not compiling or as misformalized, when its statement does not compile for another
reason (``UNCOMPILABLE``), when its statement or proof uses the ``∑ x in s`` syntax that current Mathlib
no longer parses, when its proof uses ``native_decide``, ``sorry`` or ``admit`` or runs code while it
elaborates, when its statement runs code, when its statement proves other theorems before the target,
which the solver would see, when it restates one of the eval problems (``eval_overlap.py``), and when its
human proof does not compile.

A task is also left out when its hypotheses contradict each other: ``CONTRADICTION_REPLY``, which ignores
the conclusion, proves it, so any reply that derives ``False`` scores. Every other task carries the label
``lean.fixed_reply``, which says whether ``FIXED_REPLY``, one constant reply that tries fifteen tactics,
proves it, so that a selection can drop or downweight the tasks a constant reply already solves. Both
come from ``numina_replies.json``, which the recipe fetches by URL and SHA-256; curation never runs Lean.
Two LLM judges' flags in ``numina_statement_flags.json`` leave out the tasks whose statement they found
vacuous or whose answer a hypothesis gives away, and label ``lean.statement_flag`` the tasks whose
statement they found weaker than the problem or different from it.
"""

import gzip
import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import TaskFormat
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.convert.answers import EVIDENCE_PATH, source_defect, unsupported
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.controls import answer_reply
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, ImportRejection, IntendedUse, RawRow, Reply
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.lean_grade import TARGET_NAME, Contract, without_comments
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEADING_OPTIONS,
    LEAN_GRADER_MEMORY_MB,
    LEAN_VERSION,
    proof_task,
    statement_contract,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, UrlSource, process_rows
from experiments.post_training.task_curation.reference_data import load_referenced_document
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin

NUMINA_REVISION = "51fa67f1f647ae1ecd81eef9f19306aa8a7b3a94"
NUMINA_FILE = "data/train-00000-of-00001.parquet"
PRIME_ENVS_REVISION = "15e4e9d2f7d52d8d725a2668e483cf51a067e5ba"
PRIME_LISTS = {
    "unported": "480bbc9ac658e375a3f2c17a351bd847c3b157c7f2e3c65a60a23294365c6cae",
    "misformalized": "970772080d78a7e9383cce98235417c0a49124fa4b6e56b3039e44fab7903709",
}
"""Prime Intellect's two lists of NuminaMath-LEAN uuids, by SHA-256: statements that do not compile with
its toolchain, and statements that bind a misspelled name as a new variable."""
UNCOMPILABLE = frozenset(
    {
        "02ebf693-3300-56be-bb03-c2698fed047b",
        "16364ea0-2c3d-5ee0-bcf7-2b063ce7e435",
        "1ea042ec-2381-52b6-97b3-f914aa475ece",
        "4a0c0c05-35fa-5b46-a458-f14802c28962",
        "5448eed8-0238-5c1a-9bcc-143755ae842b",
        "6e6c4a43-2598-52a3-87ff-0dd122860c72",
        "7d3b55e0-7416-59e3-b94e-a23d67a519e6",
        "80cc5f79-626f-5bd4-95b6-2f8e468d49c5",
        "823823da-b876-5d55-bb7d-12f23e3b5105",
        "89528741-3b0b-5e53-b664-38ea45ae3e0c",
        "8f9719f2-54a2-5803-a6d4-e8d6cc090c11",
        "9cf2b5ae-0a00-57bb-a770-d6b927b1b8d6",
        "9d4bb29e-2eb1-51bd-9b6b-ea86ddea6abc",
        "c2c91166-9b1c-52d6-b76a-07ad11f6ecb9",
        "d020f221-f004-589a-989f-8de795c88d71",
        "dbece6f1-2292-525c-8294-2220eb303453",
    }
)
"""Rows whose statements Prime Intellect's lists pass but which do not compile with the grader's toolchain,
mostly because they import Mathlib modules that have since moved; ``check_statements.py numina`` finds
them once this set is emptied."""

EVAL_OVERLAP_FILE = Path(__file__).resolve().parent / "eval_overlap.json"
EVAL_OVERLAP = frozenset(json.loads(EVAL_OVERLAP_FILE.read_text())["overlapping"])
"""Rows that state one of the frozen eval problems (miniF2F, ProofNet-Verified, PutnamBench), as
``eval_overlap.py`` finds them at the pinned revisions; rerun it, and bump the recipe's ``version``, when
an eval set changes."""

DERIVED_INDEX = Path(__file__).resolve().parents[1] / "derived" / "index.json"


@cache
def proofs_document() -> dict:
    """The derived ``numina_proofs.json`` document: its provenance and the passing proof keys.

    ``check_statements.py numina --write-proofs`` publishes it to the referenced derived-data
    registry; the write creates a new immutable dataset revision and stages the committed
    index bump for the next landing.
    """
    return load_referenced_document(DERIVED_INDEX, "lean/numina_proofs.json")


def passing_proofs() -> frozenset[str]:
    """Proof keys whose human proof compiles as the golden control submits it.

    A row becomes a task only when its key is in this set, so every task has a
    working golden control.
    """
    return frozenset(proofs_document().get("passing", ()))


"""Rows whose human proof, as the golden control submits it, compiles without ``sorry`` with the grader's
toolchain, by ``proof_key``. ``check_statements.py numina --write-proofs`` writes the file; rerun it, and
bump the recipe's ``version``, when the toolchain or the revision moves."""


class ReplyOutcome(StrEnum):
    """How the grader's candidate step ends on a fixed reply."""

    PROVED = "proved"
    """The reply compiles without ``sorry``."""
    NOT_PROVED = "not_proved"
    """Lean reports an error, or the reply leaves ``sorry``; the grader scores either 0."""
    UNKNOWN = "unknown"
    """The compile ran out of time or crashed, which a busy machine can cause as well as the reply."""


FIXED_REPLY_TACTICS = (
    "rfl",
    "decide",
    "trivial",
    "norm_num",
    "simp",
    "omega",
    "linarith",
    "positivity",
    "simp_all",
    "tauto",
    "ring",
    "nlinarith",
    "aesop",
    "grind",
    "exact?",
)
FIXED_REPLY = "by\n  first " + " ".join(f"| ({tactic}; done)" for tactic in FIXED_REPLY_TACTICS)
"""One constant reply that tries each tactic in turn, cheapest first, within one declaration's heartbeats.
``done`` makes an alternative that leaves goals fail, so that ``first`` moves on. ``first`` does not catch a
runtime error, such as ``simp`` reaching the maximum recursion depth, which ends the whole reply."""
CONTRADICTION_REPLY = "by\n  intros\n  fail_if_success guard_target =ₛ False\n  exfalso\n  grind"
"""A reply that ignores the conclusion: it proves a statement only when ``grind`` derives ``False`` from the
hypotheses and the goal's leading binders. It cannot see a hypothesis it does not introduce, such as one
inside a set or under an existential, so it finds only some of the statements whose hypotheses contradict.
It fails on a statement whose conclusion after ``intros`` is ``False``: such a task asks to show that the
hypotheses contradict each other, so deriving ``False`` is its proof."""
REPLIES = {"contradiction": CONTRADICTION_REPLY, "fixed_reply": FIXED_REPLY}
"""The replies ``check_statements.py numina --write-replies`` compiles on each task, by the name its results use."""
REPLIES_URL = "https://gist.githubusercontent.com/XiaoyuanWang111/5a7f19bdfb58ba9940300d11f14d8a41/raw/972bb14061d34ff08cd17c40ca6483ae71f8e1c0/numina_replies.json"
REPLIES_SHA256 = "123426457f36c2819d7c11fe072bd80870fd706104d75664a3100a6315477150"
"""``numina_replies.json``, by URL and SHA-256: the two replies compiled on every task like the grader's candidate
step, by ``proof_key``. ``check_statements.py numina --write-replies`` writes it; rerun it, publish the new file,
update both, and bump the recipe's ``version``, when the toolchain, the revision, ``PASSING_PROOFS`` or a reply
moves."""


@dataclass(frozen=True)
class ReplyChecks:
    """The pinned outcomes of the two replies."""

    contradictory: frozenset[str]
    """Tasks that ``CONTRADICTION_REPLY`` proves."""
    fixed_reply: Mapping[str, ReplyOutcome]
    """``FIXED_REPLY``'s outcome on every task outside ``contradictory``."""


def replies_source() -> UrlSource:
    return UrlSource(REPLIES_URL, REPLIES_SHA256, "numina_replies.json", SourceFormat.JSON)


@cache
def reply_checks(path: StoragePath) -> ReplyChecks:
    """The outcomes in ``numina_replies.json``; fails when they are for other replies, another check than
    the derived ``numina_proofs.json``'s, or name a task twice."""
    with path.open("rb") as stream:
        record = json.loads(stream.read())
    checked = record["checked"]
    if checked["replies"] != REPLIES:
        raise ValueError("numina_replies.json was compiled for other replies; rerun check_statements.py")
    proofs_checked = proofs_document()["checked"]
    if {key: checked[key] for key in proofs_checked} != proofs_checked:
        raise ValueError("numina_replies.json and numina_proofs.json come from different checks")
    keys = [*record["contradictory"], *(key for keys in record["fixed_reply"].values() for key in keys)]
    if len(keys) != len(set(keys)):
        raise ValueError("numina_replies.json names a task twice")
    return ReplyChecks(
        contradictory=frozenset(record["contradictory"]),
        fixed_reply={key: ReplyOutcome(outcome) for outcome, keys in record["fixed_reply"].items() for key in keys},
    )


FIXED_REPLY_LABEL = "lean.fixed_reply"
"""The task label that carries ``ReplyChecks.fixed_reply``."""


class StatementFlag(StrEnum):
    """How two LLM judges found a statement unfaithful to its problem."""

    VACUOUS = "vacuous"
    """The hypotheses cannot hold, or admit a degenerate case that makes the claim easy."""
    GIVEN_AWAY = "given_away"
    """A hypothesis states the answer or the key step."""
    WEAKER = "weaker"
    """The claim is true and not trivial but weaker than the problem's: a bound that is not shown to be
    attained, one direction of an equivalence, or existence without uniqueness."""
    DIFFERENT = "different"
    """The claim differs from the problem's."""


STATEMENT_FLAGS_FILE = Path(__file__).resolve().parent / "numina_statement_flags.json"
STATEMENT_FLAGS = {
    key: StatementFlag(flag)
    for flag, keys in json.loads(STATEMENT_FLAGS_FILE.read_text())["flags"].items()
    for key in keys
}
"""Tasks whose statement two LLM judges, each reading the problem and the statement, both found unfaithful,
sorted into ``StatementFlag`` by a third pass, by ``proof_key``. The list comes from
https://github.com/marin-community/marin/issues/10842#issuecomment-7139831462."""
REJECTED_FLAGS = {
    StatementFlag.VACUOUS: "Two LLM judges found that the hypotheses cannot hold or admit a degenerate case",
    StatementFlag.GIVEN_AWAY: "Two LLM judges found that a hypothesis states the answer or the key step",
}
"""Flags whose tasks are left out, with the rejection detail: a reply can score without solving the problem."""
STATEMENT_FLAG_LABEL = "lean.statement_flag"
"""The task label that carries the other ``STATEMENT_FLAGS``."""
HELD_OUT_SOURCES = frozenset({"math_test"})
"""NuminaMath-LEAN sources taken from a test split Marin evaluates on: MATH's test split holds MATH-500."""

DECLARATION_START = re.compile(
    rf"^[ \t]*{LEADING_OPTIONS}(?:theorem|lemma)\s+(?P<name>{TARGET_NAME.pattern})(?![\w'.!?])", re.MULTILINE
)
"""Where a theorem's declaration begins, with its ``set_option ... in``, ``open ... in`` and attributes."""
OPEN_PROOF = re.compile(r":=\s*(?:by\s*)?$")
"""A statement that ends where its proof would start, as NuminaMath-LEAN writes them."""
OLD_BIG_OPERATOR = re.compile(r"[∑∏][^,∑∏]*?\s+in\s+")
"""``∑ x in s, f x``, which Mathlib replaced by ``∑ x ∈ s, f x``; the pattern Prime Intellect rewrites."""
RUNS_CODE = (
    r"(?<![\w.'])(?:run_cmd|run_tac|run_elab|run_meta|by_elab|elab|elab_rules|macro|macro_rules|simproc|"
    r"dsimproc|initialize|unsafe|implemented_by|extern)(?![\w'])|#eval|(?<![\w.'])IO\."
)
"""Commands that run code while a file elaborates."""
UNUSABLE_STATEMENT = re.compile(RUNS_CODE)
"""What a statement must not hold: the reference compiles it as root on every grade."""
UNUSABLE_PROOF = re.compile(rf"(?<![\w.'])(?:native_decide|sorry|admit|axiom)(?![\w'])|{RUNS_CODE}")
"""What makes a human proof unusable as the golden control: what the grader rejects, and code that runs."""


def is_human_proof_row(row: dict[str, Any], _context: ConversionContext | None) -> bool:
    return row.get("author") == "human" and row.get("ground_truth_type") == "complete"


@cache
def prime_list(path: StoragePath) -> frozenset[str]:
    with path.open("rb") as stream:
        return frozenset(json.loads(gzip.decompress(stream.read())))


def excluded_by_prime(uuid: str, context: ConversionContext) -> str | None:
    """Which of Prime Intellect's lists holds ``uuid``, if any."""
    for name in PRIME_LISTS:
        if uuid in prime_list(context.inputs[name] / prime_list_source(name).filename):
            return name
    return None


def numina_contract(formal_statement: str, lean_version: str = LEAN_VERSION) -> Contract | ImportRejection:
    """The frozen contract of a statement's last theorem, with what precedes it as the prefix.

    ``lean_version`` is the Lean release the grading image installs; a family pinned to another
    toolchain passes its own release, which the contract seals for the grader's health probe."""
    source = without_comments(formal_statement).rstrip()
    declarations = list(DECLARATION_START.finditer(source))
    if not declarations:
        return source_defect("ambiguous_target", "The statement declares no theorem")
    target = declarations[-1]
    statement = source[target.start() :]
    if OPEN_PROOF.search(statement):
        statement = f"{statement} sorry"
    contract = statement_contract(source[: target.start()], statement, target["name"], lean_version)
    if not isinstance(contract, ImportRejection) and len(declarations) > 1:
        return unsupported("solved_helper", "The statement proves other theorems first, which the solver would see")
    return contract


def proof_key(data: Mapping[str, Any]) -> str:
    """A row's uuid and a digest of its statement and proof: some uuids name several different rows."""
    digest = hashlib.sha256(f"{data['formal_statement']}\0{data['formal_ground_truth']}".encode()).hexdigest()
    return f"{data['uuid']}:{digest[:12]}"


def row_contract(
    data: Mapping[str, Any], listed: Callable[[str], str | None], *, require_passing_proof: bool = True
) -> Contract | ImportRejection:
    """The frozen contract of one row, or why the row is left out; ``listed`` names the Prime Intellect list
    that holds a uuid, if any. ``require_passing_proof`` is off only while the derived proofs document is written."""
    uuid, problem, statement, proof = (
        data.get(key) for key in ("uuid", "problem", "formal_statement", "formal_ground_truth")
    )
    if not all(isinstance(value, str) and value.strip() for value in (uuid, problem, statement, proof)):
        return source_defect("missing_input", "uuid, problem, formal_statement and formal_ground_truth are required")
    if data.get("source") in HELD_OUT_SOURCES:
        return unsupported("held_out_split", "The problem comes from a test split Marin evaluates on")
    if (name := listed(uuid)) is not None:
        return source_defect(f"prime_{name}", f"Prime Intellect's Lean environments list this row as {name}")
    if uuid in UNCOMPILABLE:
        return source_defect("does_not_compile", "The statement does not compile with the grader's toolchain")
    if uuid in EVAL_OVERLAP:
        return unsupported("eval_overlap", "The row states a problem of the frozen Lean eval set")
    if OLD_BIG_OPERATOR.search(without_comments(statement)) or OLD_BIG_OPERATOR.search(without_comments(proof)):
        return source_defect("old_big_operator_syntax", "Current Mathlib no longer parses `∑ x in s`")
    if UNUSABLE_PROOF.search(without_comments(proof)):
        return unsupported("unusable_proof", "The human proof cannot serve as the golden control")
    if UNUSABLE_STATEMENT.search(without_comments(statement)):
        return unsupported("unusable_statement", "The statement runs code, which the reference would run as root")
    contract = numina_contract(statement)
    if not isinstance(contract, ImportRejection) and require_passing_proof and proof_key(data) not in passing_proofs():
        return unsupported("proof_does_not_compile", "The human proof does not compile with the grader's toolchain")
    return contract


def convert_numina(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    data = row.data
    contract = row_contract(data, lambda uuid: excluded_by_prime(uuid, context))
    if isinstance(contract, ImportRejection):
        return contract
    row_key = proof_key(data)
    checks = reply_checks(context.inputs["replies"] / replies_source().filename)
    if row_key in checks.contradictory:
        return source_defect(
            "contradictory_hypotheses", "The hypotheses prove False, so a reply that ignores the conclusion scores"
        )
    flag = STATEMENT_FLAGS.get(row_key)
    if flag in REJECTED_FLAGS:
        return source_defect(f"judged_{flag}", REJECTED_FLAGS[flag])
    evidence = {key: data[key] for key in ("uuid", "source", "problem_type", "question_type", "exam") if key in data}
    task = proof_task(row, context, contract, data["problem"], {**evidence, "proof": data["formal_ground_truth"]})
    if row_key not in checks.fixed_reply:
        raise ValueError(f"numina_replies.json has no outcome for {row_key}; rerun check_statements.py")
    labels = {FIXED_REPLY_LABEL: checks.fixed_reply[row_key].value}
    if flag is not None:
        labels[STATEMENT_FLAG_LABEL] = flag.value
    return task.model_copy(update={"labels": labels})


def human_proof(task: TaskSpec) -> Reply:
    """The row's own proof file, which restates the theorem and proves it, without its comments (some hold
    code fences)."""
    resource = next(resource for resource in task.resources.verifier if resource.path == EVIDENCE_PATH)
    proof = without_comments(json.loads(resource_bytes(resource))["proof"]).strip()
    return answer_reply(task, f"```lean4\n{proof}\n```")


NUMINA_CONTROLS = Controls(golden=human_proof, memory_mb=LEAN_GRADER_MEMORY_MB)


def prime_list_source(name: str) -> UrlSource:
    url = (
        f"https://raw.githubusercontent.com/PrimeIntellect-ai/prime-envs/{PRIME_ENVS_REVISION}"
        f"/environments/lean/numina/numina/data/{name}.json.gz"
    )
    return UrlSource(url, PRIME_LISTS[name], f"{name}.json.gz", SourceFormat.JSON)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.PROJECT_NUMINA,
                upstream_dataset="NuminaMath-LEAN",
                upstream_name="NuminaMath-LEAN",
                build_path="Lean kernel replay",
                task_format=TaskFormat.TASKSPEC,
                family="math-proof",
                tags=("lean", "theorem-proving", "single-turn", "license:apache-2.0"),
                count=9475,
                notes="Competition problems with human Lean statements and proofs; the proofs are golden controls.",
            ),
            config=CurationRecipe(
                name="lean-numina-human",
                source=HfSource(
                    "project-numina/NuminaMath-LEAN",
                    NUMINA_REVISION,
                    (NUMINA_FILE,),
                    SourceFormat.PARQUET,
                    select=is_human_proof_row,
                ),
                convert=convert_numina,
                version="2",
                intended_use=IntendedUse.TRAIN,
                controls=NUMINA_CONTROLS,
                inputs={**{name: prime_list_source(name) for name in PRIME_LISTS}, "replies": replies_source()},
                grader=LEAN_KERNEL_GRADER_PACKAGES,
            ),
        )
    ]
