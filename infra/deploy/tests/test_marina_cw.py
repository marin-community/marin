# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Unit and CLI behavior tests for CoreWeave Marina Kubernetes rollouts."""

import os
from dataclasses import dataclass
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner
from marin_deploy.cli import cli
from marin_deploy.marina_cw import (
    DEFAULT_CW_CONTEXT,
    inspect_marina_manifest,
    normalize_manifest_namespaces,
    rewrite_marina_manifest_image,
    validate_marina_image,
)

DIGEST_A = "a" * 64
DIGEST_B = "b" * 64
PINNED_IMAGE_A = f"ghcr.io/marin-community/marina:1a2b3c4@sha256:{DIGEST_A}"
PINNED_IMAGE_B = f"ghcr.io/marin-community/marina@sha256:{DIGEST_B}"

SAMPLE_MANIFEST = """# CoreWeave Marina manifest comment (must be preserved)
apiVersion: v1
kind: List
items:
  - apiVersion: apps/v1
    kind: Deployment
    metadata:
      name: marina
      namespace: marina
    spec:
      template:
        spec:
          initContainers:
            - name: cw-marina-creds-init
              # Pin to a verified digest before production cutover.
              image: ghcr.io/marin-community/marina:latest
          containers:
            - name: cw-marina-creds-refresher
              image: "ghcr.io/marin-community/marina:latest"
            - name: marina
              image: ghcr.io/marin-community/marina:latest  # app server
            - name: unrelated-sidecar
              image: ghcr.io/marin-community/marina-sidecar:v1
  - apiVersion: apps/v1
    kind: Deployment
    metadata:
      name: marina-public-applets
      namespace: marina
    spec:
      template:
        spec:
          containers:
            - name: marina-public-applets
              image: ghcr.io/marin-community/marina:latest
  - apiVersion: batch/v1
    kind: CronJob
    metadata:
      name: marina-hourly
      namespace: marina
    spec:
      schedule: "0 * * * *"
      jobTemplate:
        spec:
          template:
            spec:
              containers:
                - name: marina-hourly
                  image: ghcr.io/marin-community/marina:latest
  - apiVersion: batch/v1
    kind: CronJob
    metadata:
      name: marina-evaldash
      namespace: marina
    spec:
      schedule: "*/15 * * * *"
      jobTemplate:
        spec:
          template:
            spec:
              initContainers:
                - name: cw-marina-creds-init
                  image: ghcr.io/marin-community/marina:latest
              containers:
                - name: marina-evaldash
                  image: ghcr.io/marin-community/marina:latest
"""


@dataclass(frozen=True)
class KubectlRecord:
    calls: Path
    stdin: Path


@pytest.fixture
def kubectl_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> KubectlRecord:
    calls_path = tmp_path / "kubectl-calls.log"
    stdin_path = tmp_path / "kubectl-stdin.yaml"
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/bin/sh
printf '%s\\n' "$*" >> "$KUBECTL_CALLS"
has_stdin=0
for arg in "$@"; do
    if [ "$arg" = "-" ]; then
        has_stdin=1
    fi
done
if [ "$has_stdin" = "1" ]; then
    cat > "$KUBECTL_STDIN"
fi
if [ -n "${KUBECTL_FAIL_ON:-}" ]; then
    case "$*" in
        *"$KUBECTL_FAIL_ON"*)
            exit "${KUBECTL_EXIT:-1}"
            ;;
    esac
fi
exit 0
""",
        encoding="utf-8",
    )
    kubectl.chmod(0o755)

    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("KUBECTL_CALLS", str(calls_path))
    monkeypatch.setenv("KUBECTL_STDIN", str(stdin_path))
    return KubectlRecord(calls=calls_path, stdin=stdin_path)


@pytest.fixture
def manifest_file(tmp_path: Path) -> Path:
    path = tmp_path / "cw-us-east-02a.yaml"
    path.write_text(SAMPLE_MANIFEST, encoding="utf-8")
    return path


def test_validate_marina_image_accepts_pinned_variants() -> None:
    assert validate_marina_image(PINNED_IMAGE_A) == PINNED_IMAGE_A
    assert validate_marina_image(PINNED_IMAGE_B) == PINNED_IMAGE_B


@pytest.mark.parametrize(
    "bad_image",
    [
        "ghcr.io/marin-community/marina:latest",
        "ghcr.io/marin-community/marina",
        "ghcr.io/marin-community/marina@sha256:deadbeef",
        "ghcr.io/marin-community/marina@sha256:" + "G" * 64,
        f"ghcr.io/marin-community/finelog@sha256:{DIGEST_A}",
        f"ghcr.io/marin-community/marina:tag@sha256:{DIGEST_A} extra",
    ],
)
def test_validate_marina_image_rejects_unpinned_or_malformed(bad_image: str) -> None:
    with pytest.raises(click.ClickException):
        validate_marina_image(bad_image)


def test_validate_marina_image_allows_unpinned_when_opted_in() -> None:
    assert validate_marina_image("ghcr.io/marin-community/marina:latest", allow_unpinned=True) == (
        "ghcr.io/marin-community/marina:latest"
    )
    with pytest.raises(click.ClickException):
        validate_marina_image("ghcr.io/marin-community/finelog:latest", allow_unpinned=True)


def test_rewrite_marina_manifest_updates_all_workloads_and_preserves_comments() -> None:
    rewritten, summary = rewrite_marina_manifest_image(SAMPLE_MANIFEST, PINNED_IMAGE_A)

    assert [d.name for d in summary.deployments] == ["marina", "marina-public-applets"]
    assert len(summary.marina_images) == 7
    assert all(ref.image == PINNED_IMAGE_A for ref in summary.marina_images)
    assert "# CoreWeave Marina manifest comment (must be preserved)" in rewritten
    assert "# Pin to a verified digest before production cutover." in rewritten
    assert f"image: {PINNED_IMAGE_A}  # app server" in rewritten
    assert f'image: "{PINNED_IMAGE_A}"' in rewritten
    assert "image: ghcr.io/marin-community/marina-sidecar:v1" in rewritten

    # Rewriting an already-pinned manifest to a new digest works identically.
    rewritten_again, summary_again = rewrite_marina_manifest_image(rewritten, PINNED_IMAGE_B)
    assert len(summary_again.marina_images) == 7
    assert all(ref.image == PINNED_IMAGE_B for ref in summary_again.marina_images)
    assert "image: ghcr.io/marin-community/marina-sidecar:v1" in rewritten_again


def test_rewrite_marina_manifest_fails_closed_on_flow_style_yaml() -> None:
    flow_manifest = """apiVersion: apps/v1
kind: Deployment
metadata: {name: marina, namespace: marina}
spec:
  template:
    spec:
      containers: [{name: marina, image: ghcr.io/marin-community/marina:latest}]
"""
    with pytest.raises(click.ClickException, match="Failed to rewrite every Marina container image line"):
        rewrite_marina_manifest_image(flow_manifest, PINNED_IMAGE_A)


def test_cw_rollout_applies_pinned_image_and_waits_for_deployments(
    kubectl_record: KubectlRecord, manifest_file: Path
) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--kubeconfig",
            "/tmp/cw.kubeconfig",
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    calls = kubectl_record.calls.read_text(encoding="utf-8").splitlines()
    assert calls == [
        f"--kubeconfig /tmp/cw.kubeconfig --context {DEFAULT_CW_CONTEXT} apply -f -",
        f"--kubeconfig /tmp/cw.kubeconfig --context {DEFAULT_CW_CONTEXT} "
        "rollout status deployment/marina -n marina --timeout=10m",
        f"--kubeconfig /tmp/cw.kubeconfig --context {DEFAULT_CW_CONTEXT} "
        "rollout status deployment/marina-public-applets -n marina --timeout=10m",
    ]

    applied = inspect_marina_manifest(kubectl_record.stdin.read_text(encoding="utf-8"))
    assert len(applied.marina_images) == 7
    assert all(ref.image == PINNED_IMAGE_A for ref in applied.marina_images)
    # Without --pin-manifest, the manifest on disk is untouched.
    assert manifest_file.read_text(encoding="utf-8") == SAMPLE_MANIFEST


def test_cw_rollout_rejects_unpinned_manifest_without_image_override(
    kubectl_record: KubectlRecord, manifest_file: Path
) -> None:
    result = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(manifest_file), "--yes"],
    )

    assert result.exit_code != 0
    assert "not digest-pinned" in result.output
    assert not kubectl_record.calls.exists()


def test_cw_rollout_pin_manifest_persists_only_after_success(
    kubectl_record: KubectlRecord, manifest_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # When rollout status fails, --pin-manifest must not overwrite the file on disk.
    monkeypatch.setenv("KUBECTL_FAIL_ON", "rollout status")
    monkeypatch.setenv("KUBECTL_EXIT", "17")
    failed = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--pin-manifest",
            "--yes",
        ],
    )
    assert failed.exit_code == 17
    assert manifest_file.read_text(encoding="utf-8") == SAMPLE_MANIFEST

    # Once rollout succeeds, --pin-manifest writes the pinned manifest atomically.
    monkeypatch.delenv("KUBECTL_FAIL_ON")
    monkeypatch.delenv("KUBECTL_EXIT")
    succeeded = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--pin-manifest",
            "--yes",
        ],
    )
    assert succeeded.exit_code == 0, succeeded.output
    pinned_summary = inspect_marina_manifest(manifest_file.read_text(encoding="utf-8"))
    assert all(ref.image == PINNED_IMAGE_A for ref in pinned_summary.marina_images)

    # A follow-up rollout with no --image now succeeds directly against the pinned manifest.
    reapply = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(manifest_file), "--yes"],
    )
    assert reapply.exit_code == 0, reapply.output


def test_cw_rollout_dry_run_skips_rollout_status_and_rejects_pin_manifest(
    kubectl_record: KubectlRecord, manifest_file: Path
) -> None:
    dry = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--dry-run",
        ],
    )
    assert dry.exit_code == 0, dry.output
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        f"--context {DEFAULT_CW_CONTEXT} apply --dry-run=server -f -",
    ]

    conflict = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--dry-run",
            "--pin-manifest",
        ],
    )
    assert conflict.exit_code != 0
    assert "--pin-manifest cannot be combined with --dry-run" in conflict.output


def test_cw_rollout_aborts_when_confirmation_declined(kubectl_record: KubectlRecord, manifest_file: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(manifest_file), "--image", PINNED_IMAGE_A],
        input="n\n",
    )

    assert result.exit_code == 0, result.output
    assert "Aborted." in result.output
    assert not kubectl_record.calls.exists()


def test_cw_rollback_discovers_deployments_from_manifest(kubectl_record: KubectlRecord, manifest_file: Path) -> None:
    result = CliRunner().invoke(
        cli,
        ["marina", "cw-rollback", "--manifest", str(manifest_file), "--yes"],
    )

    assert result.exit_code == 0, result.output
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        f"--context {DEFAULT_CW_CONTEXT} rollout undo deployment/marina -n marina",
        f"--context {DEFAULT_CW_CONTEXT} rollout status deployment/marina -n marina --timeout=10m",
        f"--context {DEFAULT_CW_CONTEXT} rollout undo deployment/marina-public-applets -n marina",
        f"--context {DEFAULT_CW_CONTEXT} rollout status deployment/marina-public-applets -n marina --timeout=10m",
    ]


def test_cw_rollback_to_revision_requires_single_deployment(kubectl_record: KubectlRecord, manifest_file: Path) -> None:
    multi = CliRunner().invoke(
        cli,
        ["marina", "cw-rollback", "--manifest", str(manifest_file), "--to-revision", "3", "--yes"],
    )
    assert multi.exit_code != 0
    assert "single --deployment" in multi.output
    assert not kubectl_record.calls.exists()

    single = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollback",
            "--deployment",
            "marina",
            "--to-revision",
            "3",
            "--timeout",
            "5m",
            "--yes",
        ],
    )
    assert single.exit_code == 0, single.output
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        f"--context {DEFAULT_CW_CONTEXT} rollout undo deployment/marina -n marina --to-revision=3",
        f"--context {DEFAULT_CW_CONTEXT} rollout status deployment/marina -n marina --timeout=5m",
    ]


def test_cw_rollout_handles_multi_document_yaml(kubectl_record: KubectlRecord, tmp_path: Path) -> None:
    doc = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "marina", "namespace": "marina-staging"},
        "spec": {
            "template": {
                "spec": {
                    "containers": [{"name": "marina", "image": "ghcr.io/marin-community/marina:latest"}],
                }
            }
        },
    }
    manifest = tmp_path / "multi.yaml"
    manifest.write_text("---\n" + yaml.safe_dump(doc), encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest),
            "--image",
            PINNED_IMAGE_B,
            "--context",
            "",
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        "apply -f -",
        "rollout status deployment/marina -n marina-staging --timeout=10m",
    ]


def test_cw_rollout_edge_cases(
    kubectl_record: KubectlRecord, manifest_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(tmp_path / "missing.yaml"), "--image", PINNED_IMAGE_A, "--yes"],
    )
    assert missing.exit_code != 0
    assert "not found" in missing.output

    no_image_pin = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(manifest_file), "--pin-manifest", "--yes"],
    )
    assert no_image_pin.exit_code != 0
    assert "--pin-manifest requires --image" in no_image_pin.output

    allow_unpinned = CliRunner().invoke(
        cli,
        ["marina", "cw-rollout", "--manifest", str(manifest_file), "--allow-unpinned", "--yes"],
    )
    assert allow_unpinned.exit_code == 0, allow_unpinned.output

    kubectl_record.calls.unlink()
    monkeypatch.setenv("KUBECTL_FAIL_ON", "apply")
    monkeypatch.setenv("KUBECTL_EXIT", "23")
    apply_failed = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest_file),
            "--image",
            PINNED_IMAGE_A,
            "--pin-manifest",
            "--yes",
        ],
    )
    assert apply_failed.exit_code == 23
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        f"--context {DEFAULT_CW_CONTEXT} apply -f -",
    ]
    assert manifest_file.read_text(encoding="utf-8") == SAMPLE_MANIFEST


def test_normalize_manifest_namespaces_fills_missing_and_preserves_explicit_and_cluster_scoped() -> None:
    # A manifest where every resource already declares metadata.namespace is returned untouched.
    assert normalize_manifest_namespaces(SAMPLE_MANIFEST, default_namespace="marina-custom") == SAMPLE_MANIFEST

    mixed_manifest = """apiVersion: v1
kind: List
items:
  - apiVersion: v1
    kind: Namespace
    metadata:
      name: marina-custom
  - apiVersion: rbac.authorization.k8s.io/v1
    kind: ClusterRole
    metadata:
      name: marina-reader
  - apiVersion: apps/v1
    kind: Deployment
    metadata:
      name: marina
    spec:
      template:
        spec:
          containers:
            - name: marina
              image: ghcr.io/marin-community/marina:latest
  - apiVersion: apps/v1
    kind: Deployment
    metadata:
      name: marina-public-applets
      namespace: marina-explicit
    spec:
      template:
        spec:
          containers:
            - name: marina-public-applets
              image: ghcr.io/marin-community/marina:latest
  - apiVersion: batch/v1
    kind: CronJob
    metadata:
      name: marina-hourly
      namespace: ""
    spec:
      schedule: "0 * * * *"
      jobTemplate:
        spec:
          template:
            spec:
              containers:
                - name: marina-hourly
                  image: ghcr.io/marin-community/marina:latest
"""
    normalized = normalize_manifest_namespaces(mixed_manifest, default_namespace="marina-custom")
    parsed = yaml.safe_load(normalized)
    by_kind_name = {(item["kind"], item["metadata"]["name"]): item for item in parsed["items"]}

    assert "namespace" not in by_kind_name[("Namespace", "marina-custom")]["metadata"]
    assert "namespace" not in by_kind_name[("ClusterRole", "marina-reader")]["metadata"]
    assert by_kind_name[("Deployment", "marina")]["metadata"]["namespace"] == "marina-custom"
    assert by_kind_name[("Deployment", "marina-public-applets")]["metadata"]["namespace"] == "marina-explicit"
    assert by_kind_name[("CronJob", "marina-hourly")]["metadata"]["namespace"] == "marina-custom"


def test_cw_rollout_normalizes_missing_namespaces_for_apply_and_status(
    kubectl_record: KubectlRecord, tmp_path: Path
) -> None:
    manifest_text = """# Preserve this comment when pinning
apiVersion: v1
kind: Namespace
metadata:
  name: marina-custom
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: marina
spec:
  template:
    spec:
      containers:
        - name: marina
          image: ghcr.io/marin-community/marina:latest
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: marina-public-applets
  namespace: marina-explicit
spec:
  template:
    spec:
      containers:
        - name: marina-public-applets
          image: ghcr.io/marin-community/marina:latest
---
apiVersion: batch/v1
kind: CronJob
metadata:
  name: marina-hourly
spec:
  schedule: "0 * * * *"
  jobTemplate:
    spec:
      template:
        spec:
          containers:
            - name: marina-hourly
              image: ghcr.io/marin-community/marina:latest
"""
    manifest = tmp_path / "missing-ns.yaml"
    manifest.write_text(manifest_text, encoding="utf-8")

    result = CliRunner().invoke(
        cli,
        [
            "marina",
            "cw-rollout",
            "--manifest",
            str(manifest),
            "--image",
            PINNED_IMAGE_A,
            "--namespace",
            "marina-custom",
            "--pin-manifest",
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    assert kubectl_record.calls.read_text(encoding="utf-8").splitlines() == [
        f"--context {DEFAULT_CW_CONTEXT} apply -f -",
        f"--context {DEFAULT_CW_CONTEXT} rollout status deployment/marina -n marina-custom --timeout=10m",
        f"--context {DEFAULT_CW_CONTEXT} "
        "rollout status deployment/marina-public-applets -n marina-explicit --timeout=10m",
    ]

    applied_docs = list(yaml.safe_load_all(kubectl_record.stdin.read_text(encoding="utf-8")))
    by_kind_name = {(doc["kind"], doc["metadata"]["name"]): doc for doc in applied_docs}
    assert "namespace" not in by_kind_name[("Namespace", "marina-custom")]["metadata"]
    assert by_kind_name[("Deployment", "marina")]["metadata"]["namespace"] == "marina-custom"
    assert by_kind_name[("Deployment", "marina-public-applets")]["metadata"]["namespace"] == "marina-explicit"
    assert by_kind_name[("CronJob", "marina-hourly")]["metadata"]["namespace"] == "marina-custom"

    # --pin-manifest preserves original comments/formatting on disk without serializing injected namespaces.
    pinned_on_disk = manifest.read_text(encoding="utf-8")
    assert "# Preserve this comment when pinning" in pinned_on_disk
    assert PINNED_IMAGE_A in pinned_on_disk
    disk_docs = list(yaml.safe_load_all(pinned_on_disk))
    disk_by_kind_name = {(doc["kind"], doc["metadata"]["name"]): doc for doc in disk_docs}
    assert "namespace" not in disk_by_kind_name[("Deployment", "marina")]["metadata"]
