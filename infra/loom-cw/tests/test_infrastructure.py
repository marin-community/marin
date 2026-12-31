# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path
from typing import Any

import pulumi
import pytest
from pulumi.runtime import MockCallArgs, MockResourceArgs, Mocks

LOOM_CW_ROOT = Path(__file__).resolve().parents[1]
if str(LOOM_CW_ROOT) not in sys.path:
    sys.path.insert(0, str(LOOM_CW_ROOT))

from infrastructure import LoomConfig, Owner, create_infrastructure  # noqa: E402  # pyrefly: ignore[missing-import]

REVISION = "a" * 40
IMAGE = "ghcr.io/marin-community/loom@sha256:" + "b" * 64


class RecordingMocks(Mocks):
    def __init__(self) -> None:
        self.resources: list[MockResourceArgs] = []

    def new_resource(self, args: MockResourceArgs):
        self.resources.append(args)
        return f"{args.name}_id", {**args.inputs, "ref": IMAGE, "aud": f"aud-of-{args.inputs.get('domain')}"}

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
            LoomConfig(
                kube_context="test",
                loom_revision=REVISION,
                cloudflare_account_id="account",
                cloudflare_zone_id="zone",
                traefik_target="traefik.example.com",
                owners={
                    "ada": Owner(github_login="ada-gh", email="ada@example.com"),
                    "bob": Owner(github_login="bob-gh", email="bob@example.com"),
                },
            )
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
    # The VM is the only boundary around agent code. Without it, agents share the node's kernel.
    for spec in stack.specs("StatefulSet").values():
        pod = spec["template"]["spec"]
        assert pod["runtimeClassName"] == "cw-kata-qemu"
        assert pod["automountServiceAccountToken"] is False


def test_each_web_address_admits_only_its_owner(stack: RecordingMocks) -> None:
    admitted = {
        app.inputs["domain"]: [rule for policy in app.inputs["policies"] for rule in policy["includes"]]
        for app in stack.resources
        if app.typ.endswith(":ZeroTrustAccessApplication")
    }
    assert admitted == {
        "loom-ada.oa.dev": [{"email": {"email": "ada@example.com"}}],
        "loom-bob.oa.dev": [{"email": {"email": "bob@example.com"}}],
    }

    # Loom trusts every request that the proxy passes, so the proxy must accept only tokens for the
    # Access application of the same owner.
    for name, spec in stack.specs("StatefulSet").items():
        loom, proxy = spec["template"]["spec"]["containers"]
        assert loom["args"][-1] == "127.0.0.1:7878"
        (listener,) = json.loads(proxy["args"][1])["static_resources"]["listeners"]
        filters = listener["filter_chains"][0]["filters"][0]["typed_config"]["http_filters"]
        jwt = filters[0]["typed_config"]
        assert jwt["providers"]["cloudflare_access"]["audiences"] == [f"aud-of-{name}.oa.dev"]
        assert jwt["rules"] == [{"match": {"prefix": "/"}, "requires": {"provider_name": "cloudflare_access"}}]
