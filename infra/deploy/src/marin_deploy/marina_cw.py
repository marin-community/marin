# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CoreWeave Kubernetes rollout and rollback commands for Marina."""

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import click
import yaml

from marin_deploy.pulumi import REPOSITORY_ROOT

MARINA_IMAGE_REPOSITORY = "ghcr.io/marin-community/marina"
DEFAULT_CW_CONTEXT = "marin-gpu_US-EAST-02A"
DEFAULT_CW_NAMESPACE = "marina"
DEFAULT_CW_MANIFEST = REPOSITORY_ROOT / "infra" / "marina" / "k8s" / "cw-us-east-02a.yaml"
DEFAULT_ROLLOUT_TIMEOUT = "10m"

_TAG_PATTERN = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}"
_DIGEST_PATTERN = r"@sha256:[0-9a-f]{64}"
_PINNED_MARINA_IMAGE_RE = re.compile(rf"^{re.escape(MARINA_IMAGE_REPOSITORY)}(?::{_TAG_PATTERN})?{_DIGEST_PATTERN}$")
_UNPINNED_MARINA_IMAGE_RE = re.compile(rf"^{re.escape(MARINA_IMAGE_REPOSITORY)}(?::{_TAG_PATTERN})?$")
_MARINA_IMAGE_LINE_RE = re.compile(
    r"^(?P<prefix>\s*(?:-\s*)?image:\s*)(?P<quote>['\"]?)"
    rf"{re.escape(MARINA_IMAGE_REPOSITORY)}(?:[:@][^\s'\"#]+)?"
    r"(?P=quote)(?P<suffix>\s*(?:#.*)?)$",
    re.MULTILINE,
)
_CLUSTER_SCOPED_KINDS = frozenset(
    {
        "APIService",
        "CertificateSigningRequest",
        "ClusterIssuer",
        "ClusterRole",
        "ClusterRoleBinding",
        "CSIDriver",
        "CSINode",
        "CustomResourceDefinition",
        "FlowSchema",
        "IngressClass",
        "MutatingWebhookConfiguration",
        "Namespace",
        "Node",
        "PersistentVolume",
        "PriorityClass",
        "PriorityLevelConfiguration",
        "RuntimeClass",
        "StorageClass",
        "ValidatingAdmissionPolicy",
        "ValidatingAdmissionPolicyBinding",
        "ValidatingWebhookConfiguration",
        "VolumeAttachment",
    }
)


@dataclass(frozen=True)
class DeploymentTarget:
    """A Kubernetes Deployment targeted by rollout status or rollback."""

    name: str
    namespace: str


@dataclass(frozen=True)
class ContainerImageRef:
    """A Marina container image reference discovered inside a K8s manifest."""

    kind: str
    workload: str
    namespace: str
    container: str
    image: str


@dataclass(frozen=True)
class MarinaManifestSummary:
    """Workloads and Marina image references extracted from a Kubernetes manifest."""

    deployments: tuple[DeploymentTarget, ...]
    marina_images: tuple[ContainerImageRef, ...]


def is_marina_image(image: str) -> bool:
    """Return True if ``image`` refers to the Marina GHCR repository."""
    return (
        image == MARINA_IMAGE_REPOSITORY
        or image.startswith(f"{MARINA_IMAGE_REPOSITORY}:")
        or image.startswith(f"{MARINA_IMAGE_REPOSITORY}@")
    )


def validate_marina_image(image: str, *, allow_unpinned: bool = False) -> str:
    """Validate a Marina GHCR image reference, requiring a sha256 digest by default."""
    if _PINNED_MARINA_IMAGE_RE.fullmatch(image):
        return image
    if _UNPINNED_MARINA_IMAGE_RE.fullmatch(image):
        if allow_unpinned:
            return image
        raise click.ClickException(
            f"Image reference {image!r} is not digest-pinned. "
            "CoreWeave manifests use imagePullPolicy: IfNotPresent, so pass a "
            f"{MARINA_IMAGE_REPOSITORY}[:<tag>]@sha256:<digest> reference or --allow-unpinned."
        )
    raise click.ClickException(
        f"Invalid Marina image reference {image!r}; expected {MARINA_IMAGE_REPOSITORY}[:<tag>]@sha256:<64 hex chars>."
    )


def _parse_manifest_documents(manifest_text: str) -> list[dict[str, Any]]:
    """Parse a K8s manifest into validated non-empty top-level YAML mapping documents."""
    try:
        raw_documents = list(yaml.safe_load_all(manifest_text))
    except yaml.YAMLError as exc:
        raise click.ClickException(f"Failed to parse Kubernetes manifest YAML: {exc}") from exc

    documents: list[dict[str, Any]] = []
    for document in raw_documents:
        if document is None:
            continue
        if not isinstance(document, dict):
            raise click.ClickException("Kubernetes manifest documents must be YAML mappings.")
        if document.get("kind") == "List":
            items = document.get("items") or []
            if not isinstance(items, list):
                raise click.ClickException("Kubernetes List manifest 'items' must be a sequence.")
            for item in items:
                if not isinstance(item, dict):
                    raise click.ClickException("Every entry in Kubernetes List 'items' must be a mapping.")
        documents.append(document)
    return documents


def _iter_document_resources(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand top-level documents (unwrapping ``kind: List``) into individual resource dicts."""
    objects: list[dict[str, Any]] = []
    for document in documents:
        if document.get("kind") == "List":
            objects.extend(document.get("items") or [])
        else:
            objects.append(document)
    return objects


def _iter_manifest_objects(manifest_text: str) -> list[dict[str, Any]]:
    """Parse a K8s manifest (List or multi-document YAML) into resource dicts."""
    return _iter_document_resources(_parse_manifest_documents(manifest_text))


def normalize_manifest_namespaces(
    manifest_text: str,
    *,
    default_namespace: str = DEFAULT_CW_NAMESPACE,
) -> str:
    """Fill missing ``metadata.namespace`` on namespaced resources with ``default_namespace``.

    Preserves explicitly declared namespaces, leaves cluster-scoped resources untouched, and
    returns ``manifest_text`` unchanged when no resource requires normalization.
    """
    if not default_namespace:
        return manifest_text

    documents = _parse_manifest_documents(manifest_text)
    modified = False
    for resource in _iter_document_resources(documents):
        kind = str(resource.get("kind") or "")
        if not kind or kind in _CLUSTER_SCOPED_KINDS:
            continue
        metadata = resource.get("metadata")
        if not isinstance(metadata, dict):
            continue
        if not metadata.get("namespace"):
            metadata["namespace"] = default_namespace
            modified = True

    if not modified:
        return manifest_text
    return yaml.safe_dump_all(documents, sort_keys=False)


def _pod_spec(resource: dict[str, Any]) -> dict[str, Any] | None:
    kind = resource.get("kind")
    spec = resource.get("spec")
    if not isinstance(spec, dict):
        return None
    if kind == "CronJob":
        job_template = spec.get("jobTemplate")
        if not isinstance(job_template, dict):
            return None
        spec = job_template.get("spec")
        if not isinstance(spec, dict):
            return None
    elif kind not in {"Deployment", "StatefulSet", "DaemonSet", "Job"}:
        return None
    template = spec.get("template")
    if not isinstance(template, dict):
        return None
    pod_spec = template.get("spec")
    return pod_spec if isinstance(pod_spec, dict) else None


def inspect_marina_manifest(
    manifest_text: str,
    *,
    default_namespace: str = DEFAULT_CW_NAMESPACE,
) -> MarinaManifestSummary:
    """Extract Deployments and Marina container image references from a K8s manifest."""
    deployments: list[DeploymentTarget] = []
    marina_images: list[ContainerImageRef] = []

    for resource in _iter_manifest_objects(manifest_text):
        kind = str(resource.get("kind") or "")
        metadata = resource.get("metadata")
        if not isinstance(metadata, dict):
            continue
        name = str(metadata.get("name") or "")
        namespace = str(metadata.get("namespace") or default_namespace)
        if kind == "Deployment" and name:
            deployments.append(DeploymentTarget(name=name, namespace=namespace))

        pod_spec = _pod_spec(resource)
        if pod_spec is None:
            continue
        for field in ("initContainers", "containers"):
            containers = pod_spec.get(field) or []
            if not isinstance(containers, list):
                continue
            for container in containers:
                if not isinstance(container, dict):
                    continue
                image = container.get("image")
                if isinstance(image, str) and is_marina_image(image):
                    marina_images.append(
                        ContainerImageRef(
                            kind=kind,
                            workload=name,
                            namespace=namespace,
                            container=str(container.get("name") or ""),
                            image=image,
                        )
                    )

    return MarinaManifestSummary(
        deployments=tuple(deployments),
        marina_images=tuple(marina_images),
    )


def rewrite_marina_manifest_image(
    manifest_text: str,
    image: str,
    *,
    allow_unpinned: bool = False,
    default_namespace: str = DEFAULT_CW_NAMESPACE,
) -> tuple[str, MarinaManifestSummary]:
    """Replace all Marina image references in ``manifest_text`` while preserving YAML formatting."""
    validated_image = validate_marina_image(image, allow_unpinned=allow_unpinned)
    before = inspect_marina_manifest(manifest_text, default_namespace=default_namespace)
    if not before.marina_images:
        raise click.ClickException(f"Manifest contains no container images referencing {MARINA_IMAGE_REPOSITORY}.")

    rewritten = _MARINA_IMAGE_LINE_RE.sub(
        lambda match: (
            f"{match.group('prefix')}{match.group('quote')}{validated_image}"
            f"{match.group('quote')}{match.group('suffix')}"
        ),
        manifest_text,
    )
    after = inspect_marina_manifest(rewritten, default_namespace=default_namespace)

    before_keys = [(r.kind, r.workload, r.namespace, r.container) for r in before.marina_images]
    after_keys = [(r.kind, r.workload, r.namespace, r.container) for r in after.marina_images]
    if before_keys != after_keys or any(r.image != validated_image for r in after.marina_images):
        raise click.ClickException(
            "Failed to rewrite every Marina container image line cleanly; check manifest YAML formatting."
        )
    return rewritten, after


def _read_manifest(manifest_path: Path) -> str:
    if not manifest_path.is_file():
        raise click.ClickException(
            f"CoreWeave Marina manifest not found: {manifest_path}. "
            "Pass --manifest PATH or ensure infra/marina/k8s/cw-us-east-02a.yaml is checked out."
        )
    return manifest_path.read_text(encoding="utf-8")


def _write_file_atomically(path: Path, content: str) -> None:
    mode = path.stat().st_mode & 0o777 if path.exists() else None
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _kubectl_flags(*, context: str | None, kubeconfig: Path | None) -> list[str]:
    flags: list[str] = []
    if kubeconfig is not None:
        flags.extend(["--kubeconfig", str(kubeconfig.expanduser())])
    if context:
        flags.extend(["--context", context])
    return flags


def _run_kubectl(
    *args: str,
    context: str | None,
    kubeconfig: Path | None,
    stdin: str | None = None,
) -> None:
    command = ["kubectl", *_kubectl_flags(context=context, kubeconfig=kubeconfig), *args]
    result = subprocess.run(command, input=stdin, text=True, check=False)
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)


def _cw_rollout(
    *,
    manifest_path: Path,
    image: str | None,
    pin_manifest: bool,
    allow_unpinned: bool,
    context: str | None,
    kubeconfig: Path | None,
    namespace: str,
    timeout: str,
    dry_run: bool,
    yes: bool,
) -> None:
    if pin_manifest and image is None:
        raise click.ClickException("--pin-manifest requires --image.")
    if pin_manifest and dry_run:
        raise click.ClickException("--pin-manifest cannot be combined with --dry-run.")

    manifest_text = _read_manifest(manifest_path)

    if image is not None:
        rendered_manifest, summary = rewrite_marina_manifest_image(
            manifest_text,
            image,
            allow_unpinned=allow_unpinned,
            default_namespace=namespace,
        )
    else:
        summary = inspect_marina_manifest(manifest_text, default_namespace=namespace)
        if not summary.marina_images:
            raise click.ClickException(
                f"Manifest {manifest_path} contains no container images referencing {MARINA_IMAGE_REPOSITORY}."
            )
        for ref in summary.marina_images:
            validate_marina_image(ref.image, allow_unpinned=allow_unpinned)
        rendered_manifest = manifest_text

    unique_images = sorted({ref.image for ref in summary.marina_images})
    workload_labels = sorted({f"{ref.kind}/{ref.workload}" for ref in summary.marina_images})
    deployment_labels = [f"{d.namespace}/{d.name}" for d in summary.deployments]

    click.echo(f"Manifest:    {manifest_path}")
    click.echo(f"Context:     {context or '(current-context)'}")
    click.echo(f"Image(s):    {', '.join(unique_images)}")
    click.echo(f"Workloads:   {', '.join(workload_labels)} ({len(summary.marina_images)} containers)")
    if deployment_labels:
        click.echo(f"Deployments: {', '.join(deployment_labels)}")

    if not dry_run and not yes and not click.confirm("Apply CoreWeave Marina manifest?"):
        click.echo("Aborted.")
        return

    apply_manifest = normalize_manifest_namespaces(rendered_manifest, default_namespace=namespace)

    apply_args = ["apply"]
    if dry_run:
        apply_args.append("--dry-run=server")
    apply_args.extend(["-f", "-"])
    _run_kubectl(*apply_args, context=context, kubeconfig=kubeconfig, stdin=apply_manifest)

    if dry_run:
        click.echo("Server-side dry-run succeeded.")
        return

    for deployment in summary.deployments:
        _run_kubectl(
            "rollout",
            "status",
            f"deployment/{deployment.name}",
            "-n",
            deployment.namespace,
            f"--timeout={timeout}",
            context=context,
            kubeconfig=kubeconfig,
        )

    if pin_manifest:
        _write_file_atomically(manifest_path, rendered_manifest)
        click.echo(f"Pinned image digest in {manifest_path}.")

    click.echo("CoreWeave Marina rollout complete.")


def _cw_rollback(
    *,
    manifest_path: Path,
    deployments: tuple[str, ...],
    to_revision: int | None,
    context: str | None,
    kubeconfig: Path | None,
    namespace: str,
    timeout: str,
    yes: bool,
) -> None:
    if deployments:
        targets = tuple(DeploymentTarget(name=name, namespace=namespace) for name in deployments)
    else:
        summary = inspect_marina_manifest(_read_manifest(manifest_path), default_namespace=namespace)
        if not summary.deployments:
            raise click.ClickException(f"No Deployment resources found in {manifest_path}.")
        targets = summary.deployments

    if to_revision is not None and len(targets) > 1:
        raise click.ClickException(
            "--to-revision requires selecting a single --deployment because revision numbers "
            "are tracked independently per Deployment."
        )

    target_labels = [f"{target.namespace}/{target.name}" for target in targets]
    click.echo(f"Context:     {context or '(current-context)'}")
    click.echo(f"Deployments: {', '.join(target_labels)}")
    if to_revision is not None:
        click.echo(f"Revision:    {to_revision}")

    if not yes and not click.confirm("Roll back CoreWeave Marina Deployment(s)?"):
        click.echo("Aborted.")
        return

    for target in targets:
        undo_args = ["rollout", "undo", f"deployment/{target.name}", "-n", target.namespace]
        if to_revision is not None:
            undo_args.append(f"--to-revision={to_revision}")
        _run_kubectl(*undo_args, context=context, kubeconfig=kubeconfig)
        _run_kubectl(
            "rollout",
            "status",
            f"deployment/{target.name}",
            "-n",
            target.namespace,
            f"--timeout={timeout}",
            context=context,
            kubeconfig=kubeconfig,
        )

    click.echo("CoreWeave Marina rollback complete.")


def attach_marina_cw_commands(group: click.Group) -> None:
    """Attach CoreWeave Kubernetes rollout and rollback commands to the ``marina`` group."""

    @group.command("cw-rollout")
    @click.option(
        "--image",
        default=None,
        help=(
            f"Digest-pinned Marina image ({MARINA_IMAGE_REPOSITORY}[:<tag>]@sha256:<digest>) "
            "to apply across all Marina Deployments and CronJobs."
        ),
    )
    @click.option(
        "--pin-manifest",
        is_flag=True,
        help="Persist --image into the manifest file on disk after the rollout succeeds.",
    )
    @click.option(
        "--allow-unpinned",
        is_flag=True,
        help="Allow a mutable tag without @sha256:... (not recommended with imagePullPolicy: IfNotPresent).",
    )
    @click.option(
        "--manifest",
        "manifest_path",
        type=click.Path(path_type=Path),
        default=DEFAULT_CW_MANIFEST,
        show_default=True,
        help="Path to the CoreWeave Kubernetes manifest.",
    )
    @click.option(
        "--context",
        default=DEFAULT_CW_CONTEXT,
        show_default=True,
        help="Kubernetes context for kubectl (pass empty string to use current-context).",
    )
    @click.option(
        "--kubeconfig",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional kubeconfig file path for kubectl.",
    )
    @click.option(
        "--namespace",
        default=DEFAULT_CW_NAMESPACE,
        show_default=True,
        help="Fallback Kubernetes namespace when a manifest resource omits metadata.namespace.",
    )
    @click.option(
        "--timeout",
        default=DEFAULT_ROLLOUT_TIMEOUT,
        show_default=True,
        help="Per-Deployment kubectl rollout status timeout.",
    )
    @click.option(
        "--dry-run",
        is_flag=True,
        help="Run kubectl apply --dry-run=server without mutating the cluster or manifest.",
    )
    @click.option("-y", "--yes", is_flag=True, help="Skip interactive confirmation.")
    def cw_rollout_cmd(
        image: str | None,
        pin_manifest: bool,
        allow_unpinned: bool,
        manifest_path: Path,
        context: str,
        kubeconfig: Path | None,
        namespace: str,
        timeout: str,
        dry_run: bool,
        yes: bool,
    ) -> None:
        """Apply the CoreWeave Kubernetes Marina manifest and wait for Deployments to roll out."""
        _cw_rollout(
            manifest_path=manifest_path,
            image=image,
            pin_manifest=pin_manifest,
            allow_unpinned=allow_unpinned,
            context=context or None,
            kubeconfig=kubeconfig,
            namespace=namespace,
            timeout=timeout,
            dry_run=dry_run,
            yes=yes,
        )

    @group.command("cw-rollback")
    @click.option(
        "--deployment",
        "deployments",
        multiple=True,
        help="Deployment name(s) to roll back (defaults to every Deployment in --manifest).",
    )
    @click.option(
        "--to-revision",
        type=int,
        default=None,
        help="Restore an exact retained Kubernetes Deployment revision (requires a single --deployment).",
    )
    @click.option(
        "--manifest",
        "manifest_path",
        type=click.Path(path_type=Path),
        default=DEFAULT_CW_MANIFEST,
        show_default=True,
        help="Manifest used to discover Deployments when --deployment is omitted.",
    )
    @click.option(
        "--context",
        default=DEFAULT_CW_CONTEXT,
        show_default=True,
        help="Kubernetes context for kubectl (pass empty string to use current-context).",
    )
    @click.option(
        "--kubeconfig",
        type=click.Path(path_type=Path),
        default=None,
        help="Optional kubeconfig file path for kubectl.",
    )
    @click.option(
        "--namespace",
        default=DEFAULT_CW_NAMESPACE,
        show_default=True,
        help="Kubernetes namespace for --deployment targets.",
    )
    @click.option(
        "--timeout",
        default=DEFAULT_ROLLOUT_TIMEOUT,
        show_default=True,
        help="Per-Deployment kubectl rollout status timeout.",
    )
    @click.option("-y", "--yes", is_flag=True, help="Skip interactive confirmation.")
    def cw_rollback_cmd(
        deployments: tuple[str, ...],
        to_revision: int | None,
        manifest_path: Path,
        context: str,
        kubeconfig: Path | None,
        namespace: str,
        timeout: str,
        yes: bool,
    ) -> None:
        """Roll back CoreWeave Kubernetes Marina Deployment(s) to a previous revision."""
        _cw_rollback(
            manifest_path=manifest_path,
            deployments=deployments,
            to_revision=to_revision,
            context=context or None,
            kubeconfig=kubeconfig,
            namespace=namespace,
            timeout=timeout,
            yes=yes,
        )
