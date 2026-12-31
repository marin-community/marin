# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher identities and their per-region endpoints for the agentic seed-task shards.

Each entry is a served teacher identity, lowered as the teacher fleet serves it,
plus the endpoint that serves it in each region. An endpoint is reachable only from its own cluster, so
a shard's region and its endpoint always agree.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType

TEACHER_DIRECTORY = Path(__file__).parent / "teachers"
RETIRED_TEACHERS = frozenset({"glm-5.3-awq-int4", "hy4-nvfp4-h100", "kimi-k3.1-pro-reap50-h100"})


def is_retired_teacher(label: str) -> bool:
    """Recognize retired teacher labels and their named slots."""
    label = label.removeprefix("teacher-")
    return (
        label == "kimi"
        or label.startswith("kimi-")
        or any(label == retired or label.startswith(f"{retired}-") for retired in RETIRED_TEACHERS)
    )


@dataclass(frozen=True)
class Teacher:
    """One served teacher: its model identity and the endpoints that serve it per region."""

    label: str
    served_model: str
    repo: str
    revision: str
    license: str
    context_window: int
    thinking_format: str
    thinking: str | None
    interleaved_thinking: bool
    chat_template_kwargs: MappingProxyType
    thinking_off_template_kwargs: MappingProxyType
    extra_gen_kwargs: MappingProxyType
    agent_extra_body: MappingProxyType
    endpoints: MappingProxyType
    trust_remote_code: bool = False
    input_modalities: tuple[str, ...] = ("text",)

    def endpoint_names(self, region: str) -> tuple[str, ...]:
        """The endpoint names serving this teacher on ``region``."""
        if region not in self.endpoints:
            raise KeyError(f"{self.label} has no endpoint on {region}")
        return tuple(self.endpoints[region])


@cache
def teachers() -> dict[str, Teacher]:
    """Every teacher identity, keyed by its label."""
    loaded = {}
    for path in sorted(TEACHER_DIRECTORY.glob("*.json")):
        document = json.loads(path.read_text())
        teacher = Teacher(
            label=document["label"],
            served_model=document["served_model"],
            repo=document["repo"],
            revision=document["revision"],
            license=document["license"],
            context_window=document["context_window"],
            thinking_format=document["thinking_format"],
            thinking=document.get("thinking"),
            interleaved_thinking=bool(document["interleaved_thinking"]),
            chat_template_kwargs=MappingProxyType(dict(document["chat_template_kwargs"])),
            thinking_off_template_kwargs=MappingProxyType(dict(document["thinking_off_template_kwargs"])),
            extra_gen_kwargs=MappingProxyType(dict(document["extra_gen_kwargs"])),
            agent_extra_body=MappingProxyType(dict(document["agent_extra_body"])),
            endpoints=MappingProxyType({region: tuple(names) for region, names in document["endpoints"].items()}),
            trust_remote_code=bool(document.get("trust_remote_code", False)),
            input_modalities=tuple(document.get("input_modalities", ("text",))),
        )
        if teacher.label in loaded:
            raise ValueError(f"Two teacher files claim {teacher.label}")
        loaded[teacher.label] = teacher
    return loaded
