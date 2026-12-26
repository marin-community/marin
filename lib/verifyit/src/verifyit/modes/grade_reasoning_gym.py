# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode reasoning-gym: score with the pinned scorer and targeted repairs.

The task ships the generated entry (its reference answer or null and metadata) as JSON under tests/; the spec
names the dataset it came from. ``score_answer`` returns a float in [0, 1], which becomes the
reward directly -- several reasoning-gym datasets award partial credit. A reply the scorer raises on
while parsing it scores 0.0, provided the scorer accepts the entry's own answer. A dataset name the
library does not know, or an entry file that is missing or not an entry, is a task defect.

Upstream scorers parse reply text with SymPy, so the in-process entrypoint runs one score in a child
process under ``SCORE_PROCESS_TIMEOUT``: a reply such as ``9**9**9`` cannot stall the caller's
worker, and a kill at that deadline is an infrastructure error. The file grader remains the
sandboxed path, and a direct caller of ``grade_reasoning_gym_candidate`` owns its own isolation.
"""

import json
import re
import string
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import cast

import reasoning_gym
from reasoning_gym.factory import DATASETS

from verifyit.execution.fork_server import DeadlineExceeded, ForkFailure, call_forked
from verifyit.file_ops.read import read_text
from verifyit.grade import GradingInfraError, InvalidTask, Reward, empty_output_policy, read_output, scored
from verifyit.json_objects import unique_object
from verifyit.modes.extract import (
    ANSWER_HEADING,
    BOXED,
    NEXT_SECTION,
    extract_boxed,
    extract_markdown_answer,
    last_line,
    strip_math_delimiters,
    unwrap_bold_answer,
    unwrap_enclosing_fence,
)
from verifyit.modes.reasoning_gym_scorers import GAME_OF_LIFE, score_reasoning_gym_reply
from verifyit.spec import EmptyOutputPolicy, ReasoningGymSpec

CANDIDATE_DETAIL_CHARS = 200
SCORE_PROCESS_TIMEOUT = 30.0
"""Wall time for one in-process reasoning-gym score. The score runs in a child process: upstream
scorers evaluate reply-controlled expressions with SymPy, and one huge integer power outlives any
parse limit. A kill at this deadline does not say which step ran long, so it is an infrastructure
error."""
REASONING_GYM_VERIFIER_DEADLINE = "reasoning_gym_verifier_deadline"
PRIME_FACTORIZATION = "prime_factorization"
# What the pinned scorers raise while parsing a reply: TypeError and AttributeError (boxnet, JSON that is
# not a list of plans), OverflowError (coin_flip, calendar_arithmetic and time_intervals,
# a number too large for a float), RecursionError (propositional_logic, 5,000 nested parentheses),
# and ValueError (prime_factorization, prose).
MALFORMED_REPLY_ERRORS = (AttributeError, KeyError, OverflowError, RecursionError, TypeError, ValueError)
AB_DATASET = "ab"
ANSWER_TAG_OPEN = "<answer>"
ANSWER_TAG_CLOSE = "</answer>"
CODE_FENCE = "```"
SENTENCE_SUFFIX = string.whitespace + ".!?"
ANSWER_LABEL = r"(?:final[ \t]+(?:answer|state|result)|answer)[ \t]*:"
ANSWER_MARKER = re.compile(
    rf"{ANSWER_HEADING.pattern}|{ANSWER_TAG_OPEN}|{re.escape(BOXED)}"
    rf"|(?<!\w)(?:\*\*{ANSWER_LABEL}\*\*|__{ANSWER_LABEL}__|{ANSWER_LABEL})"
)
AB_TOKEN = re.compile(r"(?<!\w)(?:#[AB]|[AB]#)(?!\w)")
GRID_START = re.compile(r"\[\s*(?:\[|-?\d)")


def _decode_entry(text: str, name: str) -> dict:
    try:
        entry = json.loads(text, object_pairs_hook=unique_object)
        json.dumps(entry, allow_nan=False)
    except (ValueError, RecursionError) as error:
        # A document nested past the interpreter's limit cannot be decoded at all; it is malformed
        # task data, not a failure of the grader.
        raise InvalidTask(f"reasoning-gym entry {name} is not JSON: {error}") from error
    if not isinstance(entry, dict) or "metadata" not in entry:
        raise InvalidTask(f"reasoning-gym entry {name} must be an object with a metadata field")
    return entry


def load_entry(path: Path) -> dict:
    """The reasoning-gym entry at ``path``. Raises ``InvalidTask`` when it is absent or malformed."""
    if not path.is_file():
        raise InvalidTask(f"reasoning-gym entry not found: {path}")
    try:
        text = read_text(path)
    except UnicodeDecodeError as error:
        raise InvalidTask(f"reasoning-gym entry {path} is not UTF-8") from error
    return _decode_entry(text, str(path))


def validate_reasoning_gym(spec: ReasoningGymSpec) -> None:
    """Check the dataset and the staged entry path; a params file stays with the file grader.

    Terminal ejection validation also runs this for placed tasks, so it must not reject a spec the
    file grader can score.
    """
    empty_output_policy(spec)
    entry = PurePosixPath(spec.entry)
    if not spec.entry or entry.is_absolute() or ".." in entry.parts:
        raise InvalidTask("reasoning-gym entry must be a path under the tests directory")
    _score_answer(spec.dataset, None)


def _score_staged_entry(spec: ReasoningGymSpec, entry: dict, candidate: str | None) -> Reward:
    return grade_reasoning_gym_candidate(spec, entry, candidate)


def grade_reasoning_gym_resource_candidate(spec: ReasoningGymSpec, candidate: str | None, entry_data: bytes) -> Reward:
    """Score a candidate with the entry a caller staged, supplied as UTF-8 resource bytes.

    In-process grading uses the dataset's own defaults, so a spec that names a params file is a task
    defect here; the file grader decodes params. The score runs in a child process under
    ``SCORE_PROCESS_TIMEOUT`` because the scorer evaluates reply text.
    """
    if spec.params is not None:
        raise InvalidTask("in-process reasoning-gym grading cannot decode a params file")
    try:
        text = entry_data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise InvalidTask(f"reasoning-gym entry {spec.entry} is not UTF-8") from error
    entry = _decode_entry(text, spec.entry)
    try:
        return call_forked(
            _score_staged_entry,
            spec,
            entry,
            candidate,
            timeout=SCORE_PROCESS_TIMEOUT,
            preload=(__name__, "reasoning_gym"),
        )
    except DeadlineExceeded as error:
        raise GradingInfraError(
            "reasoning-gym scoring process missed its deadline", code=REASONING_GYM_VERIFIER_DEADLINE
        ) from error
    except ForkFailure as error:
        raise GradingInfraError("reasoning-gym scoring process ended without a result") from error


def _load_params(spec: ReasoningGymSpec, tests_dir: Path) -> dict | None:
    if spec.params is None:
        return None
    if not isinstance(spec.params, str) or not spec.params:
        raise InvalidTask("reasoning-gym params must name a JSON file")
    params_path = tests_dir / spec.params
    if not params_path.is_file():
        raise InvalidTask(f"reasoning-gym params not found: {params_path}")
    try:
        params = json.loads(read_text(params_path), object_pairs_hook=unique_object)
        if not isinstance(params, dict):
            raise ValueError("params must be an object")
        json.dumps(params, allow_nan=False)
    except (ValueError, UnicodeError) as error:
        raise InvalidTask(f"invalid reasoning-gym params: {error}") from error
    return params


def _score_answer(dataset: str, params: dict | None) -> Callable[[str, dict], float]:
    if params is None:
        try:
            return cast(Callable[[str, dict], float], reasoning_gym.get_score_answer_fn(dataset))
        except ValueError as error:
            raise InvalidTask(f"unknown reasoning-gym dataset {dataset!r}") from error
    try:
        _, config_cls = DATASETS[dataset]
    except KeyError as error:
        raise InvalidTask(f"unknown reasoning-gym dataset {dataset!r}") from error
    # Upstream permits configs without validate (power_function and tsumego).
    try:
        config = config_cls(**params)
        validate = getattr(config, "validate", None)
        if validate is not None:
            validate()
    except (TypeError, ValueError, AssertionError) as error:
        raise InvalidTask(f"invalid reasoning-gym configuration: {error}") from error
    return reasoning_gym.create_dataset(dataset, **params).score_answer


def grade_reasoning_gym_candidate(
    spec: ReasoningGymSpec, entry: dict, candidate: str | None, *, params: dict | None = None
) -> Reward:
    """Score extracted text with the dataset's configured scorer, retaining partial credit.

    Supply decoded params for a spec that names a params file. A direct caller owns isolation:
    upstream scorers can parse or execute candidate expressions, which the in-process entrypoint
    bounds with a child-process deadline.
    """
    if spec.params is not None and params is None:
        raise InvalidTask("reasoning-gym candidate grading requires decoded params")
    score_answer = _score_answer(spec.dataset, params)
    _validate_entry(spec, entry)
    return _grade_candidate(spec, entry, candidate, score_answer)


def _validate_entry(spec: ReasoningGymSpec, entry: dict) -> None:
    metadata = entry.get("metadata")
    if not isinstance(metadata, dict) or metadata.get("source_dataset") != spec.dataset:
        raise InvalidTask("reasoning-gym entry dataset differs from its verifier")
    if "answer" not in entry or (entry["answer"] is not None and not isinstance(entry["answer"], str)):
        raise InvalidTask("reasoning-gym entry requires an answer field containing a string or null")


def _score_candidate(dataset: str, entry: dict, answer: str, score_answer: Callable[[str, dict], float]) -> float:
    if dataset == PRIME_FACTORIZATION:
        reference = entry["answer"]
        if not isinstance(reference, str):
            raise InvalidTask("prime_factorization requires a string reference answer")
        try:
            score_answer(reference, entry)
        except ValueError as error:
            raise InvalidTask("prime_factorization reference answer is malformed") from error
    try:
        score = score_reasoning_gym_reply(dataset, answer, entry, score_answer)
    except MALFORMED_REPLY_ERRORS:
        # A broken entry raises the same types and stays an error: the scorer must accept the entry's own
        # answer with a valid reward. An entry without an answer (boxnet, propositional_logic) cannot be
        # checked this way.
        if entry["answer"] is not None:
            scored(_checked_score(dataset, score_answer(entry["answer"], entry)))
        return 0.0
    return _checked_score(dataset, score)


def _checked_score(dataset: str, score: object) -> float:
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise TypeError(f"reasoning-gym scorer for {dataset} returned {type(score).__name__}")
    return float(score)


def _contains_answer_syntax(dataset: str, text: str) -> bool:
    if dataset == AB_DATASET:
        return AB_TOKEN.search(text) is not None
    return dataset == GAME_OF_LIFE and GRID_START.search(text) is not None


def _explicit_answer(dataset: str, text: str, marker: re.Match[str]) -> str | None:
    prefix = text[: marker.start()]
    if CODE_FENCE in prefix or _contains_answer_syntax(dataset, prefix):
        return None
    if marker[0].lower() == ANSWER_TAG_OPEN or marker[0] == BOXED:
        return text[marker.start() :]
    if prefix.rpartition("\n")[2].strip():
        return None
    value = text[marker.end() :].strip()
    if ANSWER_HEADING.fullmatch(marker[0]):
        if ANSWER_HEADING.search(value):
            return None
        boundary = NEXT_SECTION.search(value)
        if boundary:
            if boundary[0] == CODE_FENCE:
                return value
            suffix = value[boundary.start() :]
            if CODE_FENCE in suffix or ANSWER_MARKER.search(suffix) or _contains_answer_syntax(dataset, suffix):
                return None
        return extract_markdown_answer(text)
    return value


def _unwrap_answer_wrappers(text: str) -> str | None:
    while True:
        if text.startswith(CODE_FENCE):
            answer = unwrap_enclosing_fence(text).strip()
            if answer == text:
                return None
            text = answer
        elif text.lower().startswith(ANSWER_TAG_OPEN):
            answer, closing, suffix = text[len(ANSWER_TAG_OPEN) :].partition(ANSWER_TAG_CLOSE)
            if not closing or suffix.strip().strip(SENTENCE_SUFFIX):
                return None
            text = answer.strip()
        elif text.startswith(BOXED):
            text = text.rstrip(SENTENCE_SUFFIX).rstrip()
            boxed = extract_boxed(text)
            if boxed is None or not text.endswith("}") or text[len(BOXED) : -1].strip() != boxed:
                return None
            text = boxed
        elif (stripped := text.rstrip(SENTENCE_SUFFIX)) != (inner := strip_math_delimiters(stripped)):
            text = inner
        elif (bold := unwrap_bold_answer(text)) != text.strip():
            text = bold
        else:
            return None if CODE_FENCE in text or ANSWER_MARKER.search(text) else text


def _reply_candidate(dataset: str, reply: str) -> str | None:
    """Return candidate text, including an empty answer, or None for an ambiguous reply."""
    if reply.count(CODE_FENCE) not in (0, 2):
        return None
    text = unwrap_enclosing_fence(reply).strip()
    if marker := ANSWER_MARKER.search(text):
        text = _explicit_answer(dataset, text, marker)
    return _unwrap_answer_wrappers(text) if text is not None else None


def _score_reply(dataset: str, entry: dict, reply: str, score_answer: Callable[[str, dict], float]) -> tuple[float, str]:
    answer = _reply_candidate(dataset, reply)
    if answer is None:
        return 0.0, reply.strip()
    reward = _score_candidate(dataset, entry, answer, score_answer)
    if reward == 0.0 and dataset == AB_DATASET and (line := last_line(answer)) and line != answer:
        # An earlier A::B token can be a competing state, even when it appears in prose.
        if not _contains_answer_syntax(dataset, answer.removesuffix(line)):
            return _score_candidate(dataset, entry, line, score_answer), line
    return reward, answer


def score_reasoning_gym_answer(dataset: str, entry: dict, answer: str) -> float:
    """Score one reply, returning zero for blank, ambiguous or malformed answers."""
    spec = ReasoningGymSpec(dataset=dataset)
    score_answer = _score_answer(dataset, None)
    _validate_entry(spec, entry)
    if not answer.strip():
        # Several upstream scorers give any reply, even a blank one, a small format reward.
        return 0.0
    reward, _ = _score_reply(dataset, entry, answer, score_answer)
    return reward


def _grade_candidate(
    spec: ReasoningGymSpec, entry: dict, candidate: str | None, score_answer: Callable[[str, dict], float]
) -> Reward:
    policy = empty_output_policy(spec)
    if candidate is None or (not candidate.strip() and policy is EmptyOutputPolicy.ZERO):
        return scored(0.0, reason="no_output")
    metadata = entry["metadata"]
    output = metadata.get("output")
    if isinstance(output, list) and all(isinstance(row, list) for row in output):
        # JSON turns tuple grids into lists, while the grid scorers parse replies into tuples.
        entry = {**entry, "metadata": {**metadata, "output": tuple(tuple(row) for row in output)}}
    score, answer = _score_reply(spec.dataset, entry, candidate, score_answer)
    return scored(score, dataset=spec.dataset, answer=answer[:CANDIDATE_DETAIL_CHARS])


def grade(spec: ReasoningGymSpec, tests_dir: Path, workspace: Path) -> Reward:
    entry = load_entry(tests_dir / spec.entry)
    params = _load_params(spec, tests_dir)
    score_answer = _score_answer(spec.dataset, params)
    _validate_entry(spec, entry)
    return _grade_candidate(spec, entry, read_output(spec, workspace), score_answer)
