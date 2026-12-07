# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from google.api_core.exceptions import PermissionDenied
from google.cloud import secretmanager
from iris.rpc import job_pb2
from rigging.secrets import SecretResolutionError
from taskforge.sandbox.image_builder import REGISTRY_CREDENTIAL_ENV, REGISTRY_CREDENTIAL_SOURCE

from experiments.post_training.task_curation.atlas_recovery.launcher import build_request, image_build_secrets
from experiments.post_training.task_curation.atlas_recovery.preparation import BuildPlan
from experiments.post_training.task_curation.atlas_recovery.runtime_contract import ImageBuildSpec
from experiments.post_training.task_curation.atlas_recovery.runtime_identity import RuntimeContext


@pytest.fixture
def secret_transport(monkeypatch, tmp_path):
    monkeypatch.setenv("RIGGING_SECRETS_DIR", str(tmp_path))
    monkeypatch.setenv("CW_KEY_ID", "fixture-storage-id")
    monkeypatch.setenv("CW_KEY_SECRET", "fixture-storage-secret")
    monkeypatch.setenv(REGISTRY_CREDENTIAL_ENV, "stale-local-fixture")
    monkeypatch.setenv("UNRELATED_SECRET", "fixture-not-for-the-job")
    client = Mock(spec=secretmanager.SecretManagerServiceClient)
    monkeypatch.setattr(secretmanager, "SecretManagerServiceClient", lambda: client)
    return client


def test_versioned_registry_secret_reaches_only_the_isolated_native_mount(secret_transport, gate_manifest):
    value = '{"registry":"ghcr.io","user":"fixture","password":"fixture-registry-password"}'
    calls = []

    def access(*, name):
        calls.append(name)
        return SimpleNamespace(payload=SimpleNamespace(data=value.encode()))

    secret_transport.access_secret_version.side_effect = access
    secrets = image_build_secrets()
    assert calls == [REGISTRY_CREDENTIAL_SOURCE.removeprefix("gcp-secret://")]
    spec = ImageBuildSpec(
        contract_version=4,
        code=gate_manifest.code,
        context=RuntimeContext(
            code_revision=gate_manifest.code.revision,
            uv_lock_sha256="a" * 64,
            build_digest="fixture-build",
            archive_sha256="b" * 64,
            archive_bytes=1,
            file_count=1,
        ),
        context_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/context",
        context_version="fixture",
        receipt_uri="s3://marin-us-east-02a/atlas-db-recovery/fixture/receipt",
        repository="marin-community/rollout-images",
        deadline=gate_manifest.deadline,
        prior_build=gate_manifest.prior_build,
        completed_build=gate_manifest.completed_build,
        history=gate_manifest.history,
    )
    plan = BuildPlan(
        code=gate_manifest.code,
        workspace=gate_manifest.workspace,
        spec=gate_manifest.runtime_build,
        receipt_uri=spec.receipt_uri,
        deadline=spec.deadline,
    )
    request = build_request(plan, spec, b"code fixture", secrets)
    # Bundle staging and the publisher's child RPCs need the private controller route.
    assert request.egress_policy == job_pb2.EGRESS_POLICY_CLUSTER
    assert dict(request.environment.secrets) == {
        "CW_KEY_ID": "fixture-storage-id",
        "CW_KEY_SECRET": "fixture-storage-secret",
        REGISTRY_CREDENTIAL_ENV: value,
    }
    assert "UNRELATED_SECRET" not in request.environment.env_vars


def test_registry_permission_failure_does_not_fall_back_to_local_values(secret_transport):
    secret_transport.access_secret_version.side_effect = PermissionDenied("fixture policy refusal")
    with pytest.raises(SecretResolutionError):
        image_build_secrets()
