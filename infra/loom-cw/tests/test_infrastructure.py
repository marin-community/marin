# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from typing import Any

import pulumi
import pytest
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

LOOM_CW_ROOT = Path(__file__).resolve().parents[1]
if str(LOOM_CW_ROOT) not in sys.path:
    sys.path.insert(0, str(LOOM_CW_ROOT))

from infrastructure import LoomConfig, create_infrastructure  # noqa: E402  # pyrefly: ignore[missing-import]

REVISION = "a" * 40
IMAGE = "ghcr.io/marin-community/loom@sha256:" + "b" * 64


class RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs):
        self.resources.append(args)
        return f"{args.name}_id", {**args.inputs, "ref": IMAGE}

    def call(self, args: MockCallArgs) -> tuple[dict[str, Any], list[tuple[str, str]] | None]:
        return {}, []

    def specs(self, kind: str) -> dict[str, Any]:
        return {r.inputs["metadata"]["name"]: r.inputs["spec"] for r in self.resources if r.typ.endswith(f":{kind}")}


@pytest.fixture
def stack() -> RecordingMocks:
    mocks = RecordingMocks()
    pulumi.runtime.set_mocks(mocks, project="marin-loom-cw", stack="test", preview=False)

    @pulumi.runtime.test
    def deploy() -> None:
        create_infrastructure(
            LoomConfig(kube_context="test", loom_revision=REVISION, owners={"ada": "ada-gh", "bob": "bob-gh"})
        )

    deploy()
    return mocks


def test_each_owner_gets_a_private_home_volume(stack: RecordingMocks) -> None:
    pods = {name: spec["template"]["spec"] for name, spec in stack.specs("StatefulSet").items()}
    claims = {name: [v["persistentVolumeClaim"]["claimName"] for v in pod["volumes"]] for name, pod in pods.items()}

    assert claims == {"loom-ada": ["loom-ada-home"], "loom-bob": ["loom-bob-home"]}
    assert set(stack.specs("PersistentVolumeClaim")) == {"loom-ada-home", "loom-bob-home"}
    for name, login in (("loom-ada", "ada-gh"), ("loom-bob", "bob-gh")):
        env = {entry["name"]: entry["value"] for entry in pods[name]["containers"][0]["env"]}
        assert env["LOOM_OWNER_GITHUB"] == login


def test_pods_run_in_a_vm_without_cluster_credentials(stack: RecordingMocks) -> None:
    for spec in stack.specs("StatefulSet").values():
        pod = spec["template"]["spec"]
        assert pod["runtimeClassName"] == "cw-kata-qemu"
        assert pod["automountServiceAccountToken"] is False
        assert "tolerations" not in pod
        (container,) = pod["containers"]
        assert container["image"] == IMAGE
        assert "privileged" not in container["securityContext"]


@pytest.mark.parametrize("revision", ["main", "a" * 7])
def test_mutable_or_ambiguous_loom_revisions_are_rejected(revision: str) -> None:
    with pytest.raises(ValueError, match="full commit SHA"):
        LoomConfig(kube_context="test", loom_revision=revision, owners={})
