# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect the visible requests and reference in a multi-round recall task."""

import re
from dataclasses import dataclass

from taskcompendium.models import TaskSpec, TextMessage

REQUEST = re.compile(r"Write (?:a|an|one) (?P<format>[^\n.]+?) about (?P<topic>[^\n.]+)\.")
FINAL = re.compile(
    r"Prepend (?P<prefix>[0-9a-f]{12}) directly to response (?P<ordinal>[1-9][0-9]*) "
    r"among the (?P<format>[^\n.]+?) requests about (?P<topic>[^\n.]+)\. "
    r"Reproduce that response verbatim and output nothing else\."
)


@dataclass(frozen=True, slots=True)
class RecallReference:
    prefix: str
    reply: str
    other_reply: str
    reply_index: int


def recall_reference(task: TaskSpec) -> RecallReference | None:
    """Locate the selected reply and a same-format, same-topic distractor."""
    events = task.context.events
    if len(events) < 7 or len(events) % 2 != 1:
        return None
    final_request = events[-1]
    if (
        not isinstance(final_request, TextMessage)
        or final_request.role != "user"
        or (final := FINAL.fullmatch(final_request.content)) is None
    ):
        return None
    match_key = (final["format"], final["topic"])
    matches = []
    has_near_distractor = False
    for index, (request, response) in enumerate(zip(events[:-1:2], events[1::2], strict=True)):
        if (
            not isinstance(request, TextMessage)
            or not isinstance(response, TextMessage)
            or request.role != "user"
            or response.role != "assistant"
            or not response.content.strip()
        ):
            return None
        opening = request.content.partition("\n")[0]
        if (match := REQUEST.fullmatch(opening)) is None:
            return None
        key = (match["format"], match["topic"])
        if key == match_key:
            matches.append((index * 2 + 1, response.content))
        elif (key[0] == match_key[0]) != (key[1] == match_key[1]):
            has_near_distractor = True
    ordinal = int(final["ordinal"])
    distinct = {" ".join(reply.casefold().split()) for _, reply in matches}
    if len(matches) < 2 or len(distinct) != len(matches) or ordinal > len(matches) or not has_near_distractor:
        return None
    index, reply = matches[ordinal - 1]
    return RecallReference(final["prefix"], reply, matches[ordinal % len(matches)][1], index)
