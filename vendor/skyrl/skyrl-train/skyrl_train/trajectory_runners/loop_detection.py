"""Canonicalize assistant actions and detect repetition for trajectory reward shaping."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rolloutengine.agents.terminus.terminus_xml_plain_parser import TerminusXMLPlainParser

from skyrl_train.config.reward_shaping import LoopFamilyConfig

PART_SEPARATOR = "\x1e"
"""Joins the parts of one identity string; a character no action payload contains."""

_WAIT_COMMANDS = ("sleep", "ps", "wait", "jobs")
"""Shell commands that observe or wait without changing anything."""
_SHELL_OPERATORS = {"&&", "||", ";", "|", "&", ">", "<", ">>"}
"""Standalone shell tokens that disqualify an otherwise wait-only command."""


@dataclass(frozen=True)
class CommandBatch:
    """The Terminus commands parsed from one assistant message."""

    keystrokes: tuple[str, ...]
    durations: tuple[float, ...]


def canonical_arguments(arguments: Any) -> str:
    """Serialize tool-call arguments so equal content compares equal regardless of key order."""
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return arguments.strip()
    else:
        parsed = arguments
    return json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def normalize_text(text: str) -> str:
    """Collapse whitespace runs so actions that differ only in spacing compare equal."""
    return " ".join(text.split())


def parse_commands(content: Any) -> CommandBatch | None:
    """Parse Terminus commands from a message's text content, or return ``None``.

    The reply's recorded form selects the parser: JSON replies, the format
    SkyRL binds Terminus to, are read directly, including replies the agent's
    own parser rejected; a Terminus XML reply falls back to that format's
    parser, built per message so its mutable parser state is never shared.
    """
    if not isinstance(content, str) or not content.strip():
        return None
    commands = _json_commands(content)
    if commands is not None:
        return commands
    result = TerminusXMLPlainParser().parse_response(content)
    if result.commands:
        return CommandBatch(
            keystrokes=tuple(command.keystrokes for command in result.commands),
            durations=tuple(float(command.duration) for command in result.commands),
        )
    if not result.error:
        return CommandBatch(keystrokes=(), durations=())
    return None


def _json_commands(content: str) -> CommandBatch | None:
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("commands"), list):
        return None
    keystrokes = []
    durations = []
    for command in parsed["commands"]:
        if not isinstance(command, dict):
            return None
        value = command.get("keystrokes", "")
        if not isinstance(value, str):
            return None
        keystrokes.append(value)
        durations.append(_command_duration(command.get("duration")))
    return CommandBatch(keystrokes=tuple(keystrokes), durations=tuple(durations))


def _command_duration(value: Any) -> float:
    """The recorded duration, or the agent parser's 1.0 fallback for unusable values."""
    if isinstance(value, bool):
        return 1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 1.0


def _tool_call_identities(message: Mapping[str, Any]) -> list[str]:
    identities = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, Mapping):
            continue
        raw_function = call.get("function")
        function = raw_function if isinstance(raw_function, Mapping) else {}
        name = call.get("name") or function.get("name") or ""
        arguments = call.get("arguments") or function.get("arguments")
        identities.append(f"tool{PART_SEPARATOR}{name}{PART_SEPARATOR}{canonical_arguments(arguments)}")
    return identities


def _is_wait_shell_command(command: str) -> bool:
    """Whether one shell command line only observes or waits: a sleep or process-state query.

    A line with shell operators can act (pipes, redirects, chaining), so only
    plain words qualify; the first word must be a wait command.
    """
    words = command.split()
    if not words or words[0] not in _WAIT_COMMANDS:
        return False
    return not any(word in _SHELL_OPERATORS for word in words[1:])


def _is_wait_shell_call(identity: str) -> bool:
    prefix = f"tool{PART_SEPARATOR}"
    if not identity.startswith(prefix):
        return False
    arguments = identity[len(prefix) :].partition(PART_SEPARATOR)[2]
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return False
    command = parsed.get("command") if isinstance(parsed, Mapping) else None
    return isinstance(command, str) and _is_wait_shell_command(command)


def _is_wait_keystroke(keystrokes: str) -> bool:
    """Whether one normalized Terminus keystroke batch only waits.

    The empty batch is the parser's own wait form, and typing ``sleep N`` at the
    terminal is what its empty-commands warning recommends for waiting. A bare
    newline presses Enter on the running command's output and acts on nothing.
    """
    stripped = keystrokes.strip()
    return stripped == "" or _is_wait_shell_command(stripped)


def wait_only(message: Mapping[str, Any]) -> bool:
    """Whether an action batch only waits: empty or Enter-only Terminus keystrokes, a sleep, or a pure poll.

    The shell actions here are both forms the agent emits: Terminus keystrokes
    typed at the terminal and the tool-call arguments of the standard shell tool.
    In both, a ``sleep`` or process-state query acts on nothing.
    """
    commands = parse_commands(message.get("content"))
    if commands is not None:
        return all(_is_wait_keystroke(keystrokes) for keystrokes in commands.keystrokes)
    calls = _tool_call_identities(message)
    if not calls:
        return False
    return all(_is_wait_shell_call(call) for call in calls)


def action_identity(message: Mapping[str, Any]) -> str:
    """The canonical identity of one assistant action batch.

    A Terminus command batch is identified by its normalized keystrokes alone, so
    churn in the analysis or plan text and a changed wait duration do not make a
    new action. Tool calls are identified by name plus canonical JSON arguments.
    A message with neither is identified by its normalized text.
    """
    commands = parse_commands(message.get("content"))
    if commands is not None:
        keystrokes = (normalize_text(text) for text in commands.keystrokes)
        return f"terminus{PART_SEPARATOR}{PART_SEPARATOR.join(keystrokes)}"
    identities = _tool_call_identities(message)
    if identities:
        return PART_SEPARATOR.join(identities)
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
    return f"text{PART_SEPARATOR}{normalize_text(text or '')}"


def action_identities(messages: Sequence[dict[str, Any]]) -> list[str]:
    """The loop-detector identities of a conversation's acting assistant turns.

    Wait-only turns (empty-keystroke Terminus batches, sleeps, process-state
    polls) are omitted: polling a long job is legitimate waiting, not looping,
    and three polls inside the near-duplicate window must not fire the chain.
    """
    return [
        action_identity(message)
        for message in messages
        if message.get("role") == "assistant" and not wait_only(message)
    ]


def _active_segments(token_ids: Sequence[int], loss_mask: Sequence[int]) -> list[tuple[list[int], list[int]]]:
    if len(token_ids) != len(loss_mask):
        raise ValueError("response IDs and loss masks must have the same length")

    segments: list[tuple[list[int], list[int]]] = []
    segment_tokens: list[int] = []
    segment_positions: list[int] = []
    for position, (token_id, active) in enumerate(zip(token_ids, loss_mask, strict=True)):
        if active:
            segment_tokens.append(int(token_id))
            segment_positions.append(position)
        elif segment_tokens:
            segments.append((segment_tokens, segment_positions))
            segment_tokens = []
            segment_positions = []
    if segment_tokens:
        segments.append((segment_tokens, segment_positions))
    return segments


@dataclass(frozen=True)
class TailLoop:
    """Token coordinates for a periodic suffix within the last trainable segment."""

    start: int
    period: int
    end: int

    @property
    def repeat_start(self) -> int:
        return self.start + self.period


def final_trainable_tail(response_ids: Sequence[int], loss_mask: Sequence[int], tail_tokens: int) -> list[int]:
    """The last ``tail_tokens`` token IDs of the final trainable segment, or an empty list."""
    segments = _active_segments(response_ids, loss_mask)
    if not segments:
        return []
    return segments[-1][0][-tail_tokens:]


def detect_tail_loop(
    response_ids: Sequence[int],
    loss_mask: Sequence[int],
    *,
    max_period_tokens: int,
    tail_tokens: int,
    minimum_occurrences: int,
) -> TailLoop | None:
    """Find a repeating trainable suffix and return its original token coordinates."""
    segments = _active_segments(response_ids, loss_mask)
    if not segments:
        return None

    segment_tokens, segment_positions = segments[-1]
    tail = segment_tokens[-tail_tokens:]
    max_period = min(max_period_tokens, len(tail) // minimum_occurrences)
    period = next(
        (
            candidate
            for candidate in range(1, max_period + 1)
            if all(
                tail[-offset] == tail[-offset - candidate]
                for offset in range(1, candidate * (minimum_occurrences - 1) + 1)
            )
        ),
        None,
    )
    if period is None:
        return None

    periodic_start = len(segment_tokens) - period * minimum_occurrences
    while periodic_start > 0 and segment_tokens[periodic_start - 1] == segment_tokens[periodic_start - 1 + period]:
        periodic_start -= 1
    return TailLoop(segment_positions[periodic_start], period, segment_positions[-1] + 1)


def has_periodic_run(
    response_ids: Sequence[int], loss_mask: Sequence[int], family: LoopFamilyConfig
) -> bool:
    """Whether the family's token window contains a periodic run anywhere in its span."""
    tokens = np.asarray(final_trainable_tail(response_ids, loss_mask, family.periodic_tail_tokens), dtype=np.int64)
    length = tokens.shape[0]
    minimum_occurrences = family.periodic_minimum_occurrences
    if length < minimum_occurrences:
        return False
    for period in range(1, family.periodic_max_period_tokens + 1):
        needed = period * (minimum_occurrences - 1)
        if needed >= length:
            break
        equal = tokens[:-period] == tokens[period:]
        padded = np.concatenate(([False], equal, [False]))
        starts = np.flatnonzero(padded[1:] & ~padded[:-1])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        if starts.size and (ends - starts).max() >= needed:
            return True
    return False


def _char_gram_set(text: str, n: int) -> frozenset[str]:
    """The lowercase whitespace-collapsed character n-grams of one identity string."""
    normalized = " ".join(text.split()).lower()
    if len(normalized) < n:
        return frozenset({normalized})
    return frozenset(normalized[index : index + n] for index in range(len(normalized) - n + 1))


def _jaccard(first: frozenset[str], second: frozenset[str]) -> float:
    if not first and not second:
        return 1.0
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def near_duplicate_chain(
    identities: Sequence[str],
    *,
    window: int,
    chain: int,
    threshold: float,
    gram_size: int = 3,
) -> bool:
    """Whether one action matches at least ``chain - 1`` others in the last ``window`` turns.

    Compare canonical identities by character n-gram Jaccard similarity. Callers
    that must not treat waiting as looping omit wait-only turns first. The
    shaping path passes its configured ``near_dup_*`` values.
    """
    if chain < 2 or len(identities) < chain:
        return False
    grams = [_char_gram_set(identity, gram_size) for identity in identities[-window:]]
    for index, first in enumerate(grams):
        similar = sum(
            1 for other_index, other in enumerate(grams) if other_index != index and _jaccard(first, other) >= threshold
        )
        if similar >= chain - 1:
            return True
    return False


def has_periodic_cycle(
    identities: Sequence[str],
    *,
    period: int = 2,
    span: int = 4,
    threshold: float,
    gram_size: int = 3,
) -> bool:
    """Whether the last ``span`` actions alternate as a near-duplicate A,B,A,B cycle.

    Turns ``period`` apart must be near-duplicates while adjacent turns stay
    distinct, so a two-action cycle counts and straight repetition does not.
    """
    if len(identities) < span:
        return False
    grams = [_char_gram_set(identity, gram_size) for identity in identities[-span:]]
    across = all(_jaccard(grams[i], grams[i + period]) >= threshold for i in range(span - period))
    within = all(_jaccard(grams[i], grams[i + 1]) < threshold for i in range(span - 1))
    return across and within


def ngram_degeneration_ratio(
    response_ids: Sequence[int],
    loss_mask: Sequence[int],
    *,
    n: int,
    min_tokens: int,
) -> float | None:
    """The distinct n-gram share of the final trainable segment, or ``None`` below ``min_tokens``.

    A ratio near 1.0 is fully varied text; a low ratio marks degenerate
    repetition that exact periodicity cannot express. ``None`` keeps short turns
    unjudged.
    """
    segments = _active_segments(response_ids, loss_mask)
    if not segments:
        return None
    tokens = segments[-1][0]
    if len(tokens) < min_tokens:
        return None
    total = len(tokens) - n + 1
    if total < 1:
        return None
    grams = {tuple(tokens[index : index + n]) for index in range(total)}
    return len(grams) / total
