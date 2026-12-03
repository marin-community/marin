# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind a model to the content-pinned Micro210 evaluation protocol."""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.agents.pi.agent import PI_HARNESS

MODEL_IDENTITY_PREFIX = "sha256:"

# The policy is versioned by calendar version on Hugging Face. Each version is
# published to open-athena/micro210-policy as a git tag on the dataset
# repository, so a policy reference pins three things: the version (the tag
# name, "-together" marking the switch to the Together judge), the commit the
# tag resolved to, and the content digest of policy.json at that commit.
LEGACY_POLICY_DIGEST = "e0faa32c68994e8bf01d0ab7177893aa9c29f8c4309b9183de5c3dfcb6fa67aa"
LEGACY_POLICY_REVISION = "2026.11.18"
LEGACY_POLICY_COMMIT = "6ae1211cf3aa80beb0ca364b171f149a9506c05a"

POLICY_REPO = "open-athena/micro210-policy"
POLICY_DIGEST = "9d850b9f05c13c7a56df4c0bd9db23e7c805c505018cd330b175519ddca2057e"
POLICY_REVISION = "2026.11.23-together"
POLICY_COMMIT = "7ab57cf5e33cacc98440bfcc2dfd452b94c44344"


@dataclass(frozen=True)
class Micro210PolicyReference:
    """One immutable policy publication: ``revision`` is the dataset tag, the ``uri`` pins its commit."""

    uri: str
    """``hf://datasets/<repo>@<commit>/policy.json`` — the commit the published tag resolved to."""
    revision: str
    """The calendar-version tag on the policy dataset, e.g. ``2026.11.23-together``."""
    sha256: str
    byte_size: int


# Human-readable copy (sha256: e0faa32c68994e8bf01d0ab7177893aa9c29f8c4309b9183de5c3dfcb6fa67aa): https://gist.github.com/penfever/b9b7be780c14969634e897621454deef/0b5add0ef2843418eaded61258a91f51f3b1b69a
LEGACY_POLICY_REFERENCE = Micro210PolicyReference(
    uri=f"hf://datasets/{POLICY_REPO}@{LEGACY_POLICY_COMMIT}/policy.json",
    revision=LEGACY_POLICY_REVISION,
    sha256=LEGACY_POLICY_DIGEST,
    byte_size=122243,
)


POLICY_REFERENCE = Micro210PolicyReference(
    uri=f"hf://datasets/{POLICY_REPO}@{POLICY_COMMIT}/policy.json",
    revision=POLICY_REVISION,
    sha256=POLICY_DIGEST,
    byte_size=131430,
)


# The prepared table re-hosts benchmark items that must not be public, so it lives in a
# private repository that CoreWeave tasks read with the standard HF_TOKEN.
PREPARED_REPO = "open-athena/micro210-prepared-tasks"
PREPARED_COMMIT = "2d33d7be129e6a93bb4279af8a4998a6915771a9"


@dataclass(frozen=True)
class Micro210Model:
    """Immutable model and tokenizer identities, with no generation settings."""

    uri: str
    identity: str
    tokenizer_uri: str
    tokenizer_revision: str

    def __post_init__(self) -> None:
        if re.fullmatch(re.escape(MODEL_IDENTITY_PREFIX) + r"[0-9a-f]{64}", self.identity) is None:
            raise ValueError("model identity must pin the export manifest as sha256:<64 lowercase hex characters>")
        if re.fullmatch(r"[0-9a-f]{40}", self.tokenizer_revision) is None:
            raise ValueError("tokenizer_revision must be an immutable 40-character commit SHA")


@dataclass(frozen=True)
class Micro210Record:
    """Serializable identity of the model, protocol and evaluation outputs."""

    model: Micro210Model
    run_id: str
    output_uri: str
    policy_reference: Micro210PolicyReference
    lowered_inputs_uri: str
    """The verified lowered inputs artifact the evaluation ran on."""
    lowered_inputs_sha256: str
    """Digest of the derived task table, recorded in that artifact's binding receipt."""


@dataclass(frozen=True)
class Micro210Evaluation:
    """A model binding and output location under the frozen protocol."""

    model: Micro210Model
    run_id: str
    output_uri: str
    lowered_inputs_sha256: str | None = None
    lowered_inputs_uri: str | None = None

    def policy(self) -> dict:
        return read_micro210_policy(POLICY_REFERENCE)

    def record(self) -> Micro210Record:
        self.policy()
        if self.lowered_inputs_sha256 is None or self.lowered_inputs_uri is None:
            raise ValueError("Micro210 lowered inputs must be verified before recording")
        return Micro210Record(
            self.model,
            self.run_id,
            self.output_uri,
            POLICY_REFERENCE,
            self.lowered_inputs_uri,
            self.lowered_inputs_sha256,
        )


def micro210_evaluation(model: Micro210Model, *, run_id: str, output_uri: str) -> Micro210Evaluation:
    """Verify the frozen policy and bind the model and run identity."""
    request = Micro210Evaluation(model, run_id, output_uri)
    request.policy()
    return request


def read_micro210_policy(reference: Micro210PolicyReference) -> dict:
    """Read and verify a policy from a current or historical evaluation record."""
    raw = StoragePath(reference.uri).read_bytes()
    if len(raw) != reference.byte_size or hashlib.sha256(raw).hexdigest() != reference.sha256:
        raise ValueError("Canonical Micro210 specification hash mismatch")
    return json.loads(raw)


class PiHarnessSession(BaseModel):
    """The frozen Pi agent's session settings in the rollout runtime."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    thinking: str
    thinking_format: str
    setup_timeout: float


class DaytonaSessions(BaseModel):
    """The task-machine provisioning the frozen Harbor protocol selects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_key_env: str
    ttl_minutes: int
    image_build: str


class TaskSessionSettings(BaseModel):
    """The ``environment.task_sessions`` entries bound from the frozen Harbor protocol."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    daytona: DaytonaSessions
    agent_max_retries: int
    max_concurrent_agents: int | None
    agent_harnesses: dict[str, PiHarnessSession]


def rollout_error_handling() -> dict:
    """How the rollout runner treats agent failures the frozen protocol still scores."""
    return {
        "enable_error_classification": True,
        "default_error_treatment": "mask",
        "passthrough_exceptions": ("ContextLengthExceededError", "AgentTimeoutError"),
    }


def task_session_settings(policy: dict) -> TaskSessionSettings:
    """Bind the frozen Harbor block into typed task-session settings."""
    harbor_block = policy["evaluation"]["config"]["terminal_bench"]
    harbor, installed = harbor_block["harbor"], harbor_block["installed_agent"]
    agent = installed["agent"]
    if agent["name"] != "pi":
        raise ValueError("Micro210 requires the frozen Pi agent")
    return TaskSessionSettings(
        daytona=DaytonaSessions(
            api_key_env=harbor["daytona_api_key_env"],
            ttl_minutes=180,
            image_build=harbor["daytona_provisioning"],
        ),
        agent_max_retries=harbor["max_retries"],
        max_concurrent_agents=harbor["n_concurrent_trials"],
        agent_harnesses={
            PI_HARNESS: PiHarnessSession(
                version=agent["kwargs"]["version"],
                thinking=agent["kwargs"]["thinking"],
                thinking_format=agent["kwargs"]["thinking_format"],
                setup_timeout=installed["setup_timeout"],
            )
        },
    )


def runtime_policy_config(policy: dict) -> dict:
    """Bind the frozen Harbor protocol to the rollout evaluation runtime."""
    config = deepcopy(policy["evaluation"]["config"])
    config.pop("entrypoint")
    config.pop("config_groups")
    config.pop("terminal_bench")
    config["trainer"]["placement"]["colocate_all"] = False
    config["environment"]["task_sessions"].update(task_session_settings(policy).model_dump())
    config["generator"]["error_handling"] = rollout_error_handling()
    return config
