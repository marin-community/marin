# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve one seed-rollout teacher as a persistent Iris endpoint.

Loads a ``experiments/evaluation/serve/models/`` catalog entry unchanged and lowers it through
``marin.evaluation.serving_config.inference_config_for_model``, so the endpoint runs exactly the serving
geometry, vLLM build, parsers and reasoning-effort defaults that marin PR #13659 verified.

One Iris root job per teacher. With one replica the job serves directly; with more, ``run_iris_service``
starts the requested instances behind Marin's inference broker and exposes a single endpoint. There is no
wall-clock deadline: the endpoint lives until the job is cancelled.

Run it from a Marin checkout at the revision that carries the catalog entry (the #13659 branch), because
the submitted workspace supplies the worker code::

    uv run python logbooks/155-seed-task-rollouts/teacher_fleet/serve_teacher.py \
        --model-config experiments/evaluation/serve/models/unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml \
        --cluster cw-us-east-02a --endpoint-name /serve/teacher-muse-spark
"""

import argparse
import json
import logging
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from fray.iris_backend import convert_constraints, convert_resources, resolve_coscheduling
from fray.types import EnvironmentConfig, JobTags, ResourceConfig, create_environment
from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import AcceleratorChoice, Platform, serving_geometry
from marin.evaluation.model_config import ServeBackend, load_model_config
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.config import BrokerConfig, InferenceProxyConfig, InferenceWorkerConfig
from marin.inference.iris import IrisServiceConfig, run_iris_service
from rigging.connect import proxy_path
from rigging.secrets import SecretBehavior

from experiments.seed_rollouts.agentic.teachers import is_retired_teacher

logger = logging.getLogger(__name__)

API_MODEL_PREFIX = "teacher-"
GH_ISSUE = "https://github.com/marin-community/marin-logbooks/issues/155"
WORKER_ENV_VARS = {"HF_HUB_DISABLE_XET": "1"}


def _parse_worker_env(pairs: list[str]) -> dict[str, str]:
    """Turn repeated ``KEY=VALUE`` flags into worker environment variables."""
    env: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key:
            raise ValueError(f"--worker-env takes KEY=VALUE, not {pair!r}")
        env[key] = value
    return env


def _accelerator(gpu: str) -> AcceleratorChoice:
    """Parse ``H100x8`` or ``GB200x4`` into an accelerator choice with no cluster or region pin."""
    variant, _, count = gpu.partition("x")
    if not variant or not count.isdigit():
        raise ValueError(f"--gpu must look like H100x8 or GB200x4, not {gpu!r}")
    return AcceleratorChoice(platform=Platform.GPU, gpu_type=variant.upper(), gpu_count=int(count))


def _default_gpu(model) -> str:
    """Derive the per-node GPU slice from ``model.resource_hint.gpu``, defaulting to ``H100x8``."""
    hint = getattr(model, "resource_hint", None)
    gpu_map = getattr(hint, "gpu", None) if hint is not None else None
    if gpu_map:
        variant, count = next(iter(gpu_map.items()))
        return f"{variant}x{count}"
    return "H100x8"


def _workspace_environment(
    secret_refs: tuple[str, ...], extra_env_vars: dict[str, str] | None = None
) -> EnvironmentConfig:
    """Run the worker from the submitted checkout instead of a published marin-core."""
    env_vars = {**WORKER_ENV_VARS, **(extra_env_vars or {})}
    return create_environment(
        workspace=str(Path.cwd()),
        env_vars=env_vars,
        secret_refs=list(secret_refs),
        secret_behavior=SecretBehavior.ISOLATE,
    )


def _broker(
    max_in_flight: int,
    worker_timeout_seconds: float,
    lease_timeout_seconds: float,
    proxy_timeout_seconds: float,
) -> BrokerConfig:
    """Build the brokered endpoint's queue policy.

    The stock ``BrokerConfig`` caps each replica at 16 in-flight requests and gives a request 180 s
    before the worker abandons it, which both under-fills engines with spare KV and discards long
    generations that the client then pays for again. Seed-task teachers need a longer lease than
    the reply and a concurrency that matches the engine's KV budget.
    """
    return BrokerConfig(
        worker=InferenceWorkerConfig(max_in_flight=max_in_flight, request_timeout_seconds=worker_timeout_seconds),
        request_lease_timeout_seconds=lease_timeout_seconds,
        proxy=InferenceProxyConfig(request_timeout_seconds=proxy_timeout_seconds),
    )


def _service_for(
    model_config_path: Path,
    *,
    cluster: str,
    endpoint_name: str,
    instances: int,
    priority: str,
    preemptible: bool,
    secret_refs: tuple[str, ...],
    broker: BrokerConfig | None = None,
    gpu: str | None = None,
    model_location: str | None = None,
    worker_env: Mapping[str, str] | None = None,
) -> tuple[IrisServiceConfig, ResourceConfig]:
    """Lower one catalog entry into a persistent service plus its top-level submission resources."""
    model = load_model_config(model_config_path)
    if is_retired_teacher(model.name) or model.name.lower().startswith("hy4-"):
        raise ValueError(f"Teacher {model.name} is retired")
    if model.location.startswith(("s3://", "gs://", "mirror://")):
        if model.serve.backend is ServeBackend.VLLM and model.serve.auto_overrides:
            raise ValueError(
                "Object-store catalog entries require explicit serve settings (serve.auto_overrides: false)"
            )
        if model.resource_hint.memory is None:
            raise ValueError("Object-store catalog entries require resource_hint.memory for Iris placement")
    accelerator = _accelerator(gpu or _default_gpu(model))
    accelerator = replace(accelerator, geometry=serving_geometry(model.serve, accelerator, model.resource_hint))
    priority_band = priority_band_value(priority)
    api_model = API_MODEL_PREFIX + model.name
    run_env = {**WORKER_ENV_VARS, **(worker_env or {})}
    remote = inference_config_for_model(
        model,
        accelerator,
        env_vars=run_env,
        priority=priority_band,
        api_model=api_model,
        instances=instances,
        broker=broker,
        request_timeout_seconds=model.evaluation_request_timeout,
        secret_refs=secret_refs,
    )
    worker_resources = replace(remote.iris.worker_resources, preemptible=preemptible)
    base_env_vars = dict(remote.iris.worker_environment.env_vars) if remote.iris.worker_environment else {}
    iris = replace(
        remote.iris,
        worker_resources=worker_resources,
        worker_environment=_workspace_environment(secret_refs, {**base_env_vars, **(worker_env or {})}),
    )
    served_model = remote.model
    if model_location is not None:
        # The catalog pins metadata and placement. Only the Iris worker opens the snapshot override.
        served_model = replace(served_model, weights=model_location, tokenizer=model.tokenizer or model_location)
    service = IrisServiceConfig(
        model=served_model,
        engine=remote.engine,
        iris=iris,
        endpoint_name=endpoint_name,
        instances=instances,
        broker=broker,
        timeout_hours=None,
        controller_proxy_timeout_seconds=model.evaluation_request_timeout,
    )
    if instances > 1:
        # Multiple instances are brokered: the root job is the lightweight broker and the servers are
        # its children, so the top-level placement is CPU on the teacher's cluster.
        submission = ResourceConfig.with_cpu(cpu=2, ram="8g", disk="20g", preemptible=False, target_cluster=cluster)
    else:
        submission = replace(worker_resources, regions=None, target_cluster=cluster)
    return service, submission


def _plan(service: IrisServiceConfig, submission: ResourceConfig, cluster: str, job_name: str) -> str:
    geometry = service.iris.serving_geometry
    engine = service.engine
    extra_args = getattr(engine, "extra_args", ())
    version = getattr(engine, "version", None)
    broker = service.broker
    return json.dumps(
        {
            "cluster": cluster,
            "job_name": job_name,
            "endpoint": service.endpoint_name,
            "served_model": service.model.api_model,
            "weights": service.model.weights,
            "revision": service.model.revision,
            "max_model_len": service.model.max_model_len,
            "object_store_load_mode": str(service.model.object_store_load_mode),
            "instances": service.instances,
            "broker": (
                None
                if broker is None
                else {
                    "max_in_flight": broker.worker.max_in_flight,
                    "worker_timeout_s": broker.worker.request_timeout_seconds,
                    "lease_timeout_s": broker.request_lease_timeout_seconds,
                    "proxy_timeout_s": broker.proxy.request_timeout_seconds,
                }
            ),
            "geometry": geometry.label if geometry is not None else "worker-resolved",
            "tasks": submission.replicas,
            "gpus_per_task": service.iris.worker_resources.device.count,
            "preemptible": service.iris.worker_resources.preemptible,
            "priority": service.iris.priority,
            "vllm_version": version,
            "vllm_release": str(getattr(engine, "release", None)),
            "vllm_extra_args": list(extra_args),
        },
        indent=2,
        default=str,
    )


def submit_service(
    client: IrisClient,
    service: IrisServiceConfig,
    submission: ResourceConfig,
    *,
    secret_refs: tuple[str, ...],
    job_name: str,
    description: str | None,
) -> object:
    """Submit one serving root from an already-lowered service.

    Shared by the CLI and the replica autoscaler, so an automatic replica is submitted with exactly the
    environment, priority, tags and retry policy a hand-launched one gets.
    """
    env_vars = {
        **WORKER_ENV_VARS,
        **(dict(service.iris.worker_environment.env_vars) if service.iris.worker_environment else {}),
    }
    environment = EnvironmentSpec(
        extras=(),
        env_vars=env_vars,
        secrets={},
        secret_behavior=SecretBehavior.ISOLATE,
        secret_refs=list(secret_refs),
    )
    tags = JobTags(category=JobCategory.INFERENCE, gh_issue=GH_ISSUE)
    return client.submit(
        entrypoint=Entrypoint.from_callable(run_iris_service, service),
        name=job_name,
        resources=convert_resources(submission),
        environment=environment,
        ports=["http"],
        replicas=submission.replicas,
        coscheduling=resolve_coscheduling(submission, submission.replicas),
        constraints=convert_constraints(submission) or None,
        max_retries_failure=0,
        max_retries_preemption=service.iris.max_retries_preemption,
        task_image=None,
        priority_band=service.iris.priority,
        tags=job_pb2.JobTags(category=tags.category, gh_issue=tags.gh_issue),
        description=description,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True, help="catalog YAML to serve unchanged")
    parser.add_argument("--cluster", default="marin", help="controller the CLI talks to")
    parser.add_argument("--target-cluster", required=True, help="peer cluster that hosts the teacher")
    parser.add_argument("--endpoint-name", required=True, help="absolute endpoint, e.g. /serve/teacher-muse")
    parser.add_argument(
        "--job-name",
        default=None,
        help="root job name; defaults to the endpoint's last path segment. A rolling restart submits the"
        " replacement under a temporary name while the old root still owns the production name.",
    )
    parser.add_argument("--instances", type=int, default=1, help="replicas behind one endpoint")
    parser.add_argument(
        "--model-location",
        default=None,
        help="Iris worker path for a copy of the catalog's pinned snapshot; the catalog supplies serving metadata",
    )
    parser.add_argument(
        "--worker-env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra environment variable for the serving workers, e.g. MARIN_TEMP_PREFIX=s3://marin-rno2a/marin"
        " to read the serving cache from the cluster's own region bucket",
    )
    parser.add_argument("--priority", default="interactive", choices=("interactive", "batch", "production"))
    parser.add_argument("--preemptible", action="store_true", help="allow preemptible placement")
    parser.add_argument(
        "--gpu",
        default=None,
        help="per-node GPU slice such as H100x8 or GB200x4 (defaults from model.resource_hint.gpu)",
    )
    parser.add_argument("--secret-ref", action="append", default=[], help="OpenBao secret ref for the worker")
    parser.add_argument("--description", default=None, help="Iris job description")
    parser.add_argument(
        "--max-in-flight",
        type=int,
        default=None,
        help="broker concurrency per replica; the library default is 16",
    )
    parser.add_argument(
        "--worker-request-timeout",
        type=float,
        default=None,
        help="seconds a broker worker waits for one generation; the library default is 180",
    )
    parser.add_argument("--lease-timeout", type=float, default=None, help="broker request lease in seconds")
    parser.add_argument("--proxy-request-timeout", type=float, default=None, help="broker proxy timeout in seconds")
    parser.add_argument("--dry-run", action="store_true", help="print the resolved plan and exit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.endpoint_name.startswith("/"):
        parser.error("--endpoint-name must be absolute, e.g. /serve/teacher-muse")
    if "." in args.endpoint_name:
        parser.error("--endpoint-name cannot contain '.': it breaks controller proxy routing")
    if args.instances < 1:
        parser.error("--instances must be positive")

    job_name = args.job_name or args.endpoint_name.rsplit("/", 1)[-1]
    if "/" in job_name:
        parser.error("--job-name cannot contain '/': Iris job names are a single path segment")

    secret_refs = tuple(args.secret_ref)
    if args.instances < 1:
        parser.error("--instances must be positive")
    tunables = (args.max_in_flight, args.worker_request_timeout, args.lease_timeout, args.proxy_request_timeout)
    if any(value is not None for value in tunables) and args.instances == 1:
        parser.error("broker tuning requires --instances above 1; a single instance serves without a broker")
    broker = None
    if args.instances > 1 and any(value is not None for value in tunables):
        stock = BrokerConfig()
        broker = _broker(
            max_in_flight=args.max_in_flight or stock.worker.max_in_flight,
            worker_timeout_seconds=args.worker_request_timeout or stock.worker.request_timeout_seconds,
            lease_timeout_seconds=args.lease_timeout or stock.request_lease_timeout_seconds,
            proxy_timeout_seconds=args.proxy_request_timeout or stock.proxy.request_timeout_seconds,
        )
    worker_env = _parse_worker_env(args.worker_env)
    service, submission = _service_for(
        args.model_config,
        cluster=args.target_cluster,
        endpoint_name=args.endpoint_name,
        instances=args.instances,
        priority=args.priority,
        preemptible=args.preemptible,
        secret_refs=secret_refs,
        broker=broker,
        gpu=args.gpu,
        model_location=args.model_location,
        worker_env=worker_env,
    )
    print(_plan(service, submission, args.target_cluster, job_name))
    if args.dry_run:
        return 0

    with connect_controller(cluster_name=args.cluster) as endpoint_info:
        with IrisClient.remote(endpoint_info.url, workspace=Path.cwd(), credentials=endpoint_info.credentials) as client:
            job = submit_service(
                client,
                service,
                submission,
                secret_refs=secret_refs,
                job_name=job_name,
                description=args.description,
            )
            proxy_url = client.resolve_endpoint(args.endpoint_name)
            print(f"job       {job}")
            print(f"endpoint  {args.endpoint_name}")
            print(f"proxy     {proxy_url}")
            print(f"path      {proxy_path(args.endpoint_name)}/")
            if endpoint_info.config is not None and endpoint_info.config.dashboard_url:
                print(f"share url {endpoint_info.config.dashboard_url.rstrip('/')}{proxy_path(args.endpoint_name)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
