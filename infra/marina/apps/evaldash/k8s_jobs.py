# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-cluster Kubernetes CronJob trigger for manual EvalDash catalog refreshes."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import httpx

BATCH_API_VERSION = "batch/v1"
K8S_SERVICEACCOUNT_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")


@dataclass(frozen=True)
class K8sClientConfig:
    api_base: str
    headers: dict[str, str]
    verify: str | bool


def k8s_api_base_from_env(environ: Mapping[str, str] | None = None) -> str | None:
    """Resolve the in-cluster Kubernetes API server base URL from the environment."""
    env = os.environ if environ is None else environ
    host = (env.get("KUBERNETES_SERVICE_HOST") or "").strip()
    if not host:
        return None
    port = (env.get("KUBERNETES_SERVICE_PORT") or "443").strip()
    return f"https://{host}:{port}"


def _cronjob_target(cronjob: str, namespace: str | None) -> tuple[str, str]:
    if "/" in cronjob:
        resolved_ns, cronjob_name = cronjob.split("/", 1)
    else:
        resolved_ns = namespace or (K8S_SERVICEACCOUNT_DIR / "namespace").read_text(encoding="utf-8").strip()
        cronjob_name = cronjob
    if not resolved_ns or not cronjob_name:
        raise ValueError(f"invalid Kubernetes CronJob target {cronjob!r}")
    return resolved_ns, cronjob_name


def _client_config(api_base: str | None, token: str | None, ca_cert: str | bool | None) -> K8sClientConfig:
    resolved_base = api_base or k8s_api_base_from_env()
    if not resolved_base:
        raise RuntimeError("KUBERNETES_SERVICE_HOST is not set; cannot trigger in-cluster CronJob")
    resolved_token = (
        token if token is not None else (K8S_SERVICEACCOUNT_DIR / "token").read_text(encoding="utf-8").strip()
    )
    verify: str | bool = ca_cert if ca_cert is not None else str(K8S_SERVICEACCOUNT_DIR / "ca.crt")
    headers = {"Authorization": f"Bearer {resolved_token}", "Accept": "application/json"}
    return K8sClientConfig(api_base=resolved_base.rstrip("/"), headers=headers, verify=verify)


def _job_manifest_from_cronjob(namespace: str, cronjob_name: str, cronjob_body: dict[str, object]) -> dict[str, object]:
    spec = cronjob_body.get("spec")
    job_template = spec.get("jobTemplate") if isinstance(spec, dict) else None
    job_spec = job_template.get("spec") if isinstance(job_template, dict) else None
    if not isinstance(job_spec, dict):
        raise ValueError(f"CronJob {namespace}/{cronjob_name} has no spec.jobTemplate.spec")
    template_meta = job_template.get("metadata") if isinstance(job_template, dict) else None
    raw_annotations = template_meta.get("annotations") if isinstance(template_meta, dict) else None
    raw_labels = template_meta.get("labels") if isinstance(template_meta, dict) else None
    metadata: dict[str, object] = {
        "generateName": f"{cronjob_name}-manual-",
        "namespace": namespace,
        "labels": dict(raw_labels) if isinstance(raw_labels, dict) else {},
        "annotations": {
            **(dict(raw_annotations) if isinstance(raw_annotations, dict) else {}),
            "cronjob.kubernetes.io/instantiate": "manual",
        },
    }
    cronjob_meta = cronjob_body.get("metadata")
    uid = cronjob_meta.get("uid") if isinstance(cronjob_meta, dict) else None
    if isinstance(uid, str) and uid:
        metadata["ownerReferences"] = [
            {
                "apiVersion": BATCH_API_VERSION,
                "kind": "CronJob",
                "name": cronjob_name,
                "uid": uid,
                "controller": True,
                "blockOwnerDeletion": True,
            }
        ]
    return {"apiVersion": BATCH_API_VERSION, "kind": "Job", "metadata": metadata, "spec": job_spec}


def trigger_k8s_cronjob(
    cronjob: str,
    *,
    namespace: str | None = None,
    api_base: str | None = None,
    token: str | None = None,
    ca_cert: str | bool | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Instantiate one Kubernetes Job from an existing CronJob and return ``<namespace>/<job_name>``."""
    resolved_ns, cronjob_name = _cronjob_target(cronjob, namespace)
    config = _client_config(api_base, token, ca_cert)
    with httpx.Client(
        base_url=config.api_base,
        headers=config.headers,
        verify=config.verify,
        timeout=30.0,
        transport=transport,
    ) as client:
        cronjob_response = client.get(f"/apis/{BATCH_API_VERSION}/namespaces/{resolved_ns}/cronjobs/{cronjob_name}")
        cronjob_response.raise_for_status()
        job_payload = _job_manifest_from_cronjob(resolved_ns, cronjob_name, cronjob_response.json())
        create_response = client.post(f"/apis/{BATCH_API_VERSION}/namespaces/{resolved_ns}/jobs", json=job_payload)
        create_response.raise_for_status()
        created = create_response.json()
    job_name = (created.get("metadata") or {}).get("name")
    if not isinstance(job_name, str) or not job_name:
        raise ValueError("Kubernetes returned a Job without metadata.name")
    return f"{resolved_ns}/{job_name}"
