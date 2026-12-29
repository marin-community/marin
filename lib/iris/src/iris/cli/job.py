# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Job management via command passthrough (replaces ``iris-run``).

Usage:
    iris --config cluster.yaml job run -- python train.py --epochs 10
    iris --config cluster.yaml job run --tpu v5litepod-16 -- python train.py
"""

import difflib
import logging
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import click
import humanfriendly
import yaml
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from rigging.credentials import ClientCredentials
from rigging.secrets import SecretBehavior, resolve_secret_spec
from rigging.timing import Duration, Timestamp
from tabulate import tabulate

from iris.cli.connect import format_cluster_flag, iris_client_for_ctx, require_controller_url
from iris.cli.logs import echo_workload_logs, workload_log_options
from iris.cli.targets import collect_resource_ids
from iris.cli.tracking import description_option, tracking_options
from iris.client.client import IrisClient, JobFailedError
from iris.client.workload import JobStatus, TaskStatus
from iris.cluster.constraints import (
    CLUSTER_CONSTRAINT_KEY,
    Constraint,
    ConstraintOp,
    WellKnownAttribute,
    availability_constraint,
    device_variant_constraint,
    get_device_variant,
    infer_preemptible_constraint,
    preemptible_constraint,
    region_constraint,
    zone_constraint,
)
from iris.cluster.egress import parse_egress_rules
from iris.cluster.platforms.k8s.coreweave_topology import gpu_gang_coscheduling_level
from iris.cluster.redaction import redact_submit_argv
from iris.cluster.secrets import (
    IRIS_ENABLE_INSECURE_SECRET_ENV,
    InsecureSecretError,
    format_insecure_secret_error,
    insecure_secret_enabled,
)
from iris.cluster.tpu_topology import get_tpu_topology
from iris.cluster.types import (
    CoschedulingConfig,
    Entrypoint,
    EnvironmentSpec,
    JobName,
    ResourceSpec,
    gpu_device,
    tpu_device,
)
from iris.preemption import MAX_RPC_TERMINATION_GRACE, MAX_TERMINATION_GRACE
from iris.resources.state import TERMINAL_TASK_STATES, JobState
from iris.rpc import job_pb2
from iris.rpc.errors import format_connect_error
from iris.rpc.proto_display import (
    CONTAINER_PROFILE_NAMES,
    EGRESS_POLICY_NAMES,
    PRIORITY_BAND_NAMES,
    priority_band_value,
)

logger = logging.getLogger(__name__)

# Default page size for `iris job list`. The server sorts by submission date
# descending, so this fetches the most recent jobs rather than walking the whole
# jobs table (which would hit the controller's deep-offset cap on a busy cluster).
DEFAULT_JOB_LIST_LIMIT = 50
_SYSTEM_PRIORITY_NAME = "system"
_SYSTEM_REASON_PATTERN = re.compile(r"\b(?:hero|finelog|iris)\b", re.IGNORECASE)


def _remote_client(ctx: click.Context) -> IrisClient:
    return iris_client_for_ctx(ctx, workspace=Path.cwd())


def _cancel_jobs(
    client: IrisClient,
    job_ids: tuple[str, ...],
    prefix: bool,
) -> list[JobName]:
    cancelled: list[JobName] = []
    for raw in job_ids:
        if prefix:
            cancelled.extend(client.cancel_jobs_with_prefix(raw))
            continue

        name = JobName.from_wire(raw)
        try:
            client.cancel_job(name)
        except ConnectError as exc:
            if exc.code != Code.NOT_FOUND:
                raise
            candidates = client.list_jobs(prefix=name.to_wire(), limit=5)
            suggestion = ""
            if candidates:
                candidate_names = ", ".join(str(job.job_id) for job in candidates)
                suggestion = f" Did you mean: {candidate_names}?"
            raise click.ClickException(f"No job named '{name}'.{suggestion}") from exc
        cancelled.append(name)
    return cancelled


def _print_cancelled(cancelled: list[JobName]) -> None:
    if cancelled:
        click.echo("Cancelled jobs:")
        for job_name in cancelled:
            click.echo(f"  {job_name}")
    else:
        click.echo("No running jobs matched.")


def load_env_vars(env_flags: tuple[tuple[str, ...], ...] | list | None) -> dict[str, str]:
    """Load environment variables from .marin.yaml and merge with flags.

    Args:
        env_flags: Tuple/list of (KEY,) or (KEY, VALUE) tuples from Click

    Returns:
        Merged environment variables
    """
    env_vars: dict[str, str] = {}
    marin_yaml = Path(".marin.yaml")
    if marin_yaml.exists():
        with open(marin_yaml) as f:
            cfg = yaml.safe_load(f) or {}
        if isinstance(cfg.get("env"), dict):
            for k, v in cfg["env"].items():
                env_vars[str(k)] = "" if v is None else str(v)

    if env_flags:
        for item in env_flags:
            if len(item) > 2:
                raise ValueError(f"Too many values for env var: {' '.join(item)}")
            if "=" in item[0]:
                raise ValueError(
                    f"Key cannot contain '=': {item[0]}\nYou probably meant to do '-e {' '.join(item[0].split('='))}'"
                )
            env_vars[item[0]] = item[1] if len(item) == 2 else ""

    return env_vars


def add_standard_env_vars(env_vars: dict[str, str]) -> dict[str, str]:
    """Add standard environment variables used by Marin jobs."""
    result = dict(env_vars)

    defaults = {
        "PYTHONPATH": ".",
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": "~/.cache/huggingface",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    }

    for key, value in defaults.items():
        if key not in result:
            result[key] = value

    for key in ("GCS_RESOLVE_REFRESH_SECS",):
        if key not in result and os.environ.get(key):
            result[key] = os.environ[key]

    return result


KNOWN_GPU_VARIANTS: frozenset[str] = frozenset(
    {
        "A100",
        "A10G",
        "B100",
        "B200",
        "GB200",
        "GH200",
        "H100",
        "H200",
        "L4",
        "L40",
        "L40S",
        "RTX4090",
        "T4",
        "V100",
    }
)

_GPU_VARIANT_LOOKUP: dict[str, str] = {v.lower(): v for v in KNOWN_GPU_VARIANTS}


def parse_gpu_spec(spec: str) -> tuple[str, int]:
    """Parse a GPU spec string into (variant, count).

    Accepts: 'H100x8' → ("H100", 8), '8' → ("", 8), 'H100' → ("H100", 1).
    The variant must be a known GPU name from KNOWN_GPU_VARIANTS (case-insensitive).
    """
    if not spec:
        raise ValueError("GPU spec must not be empty")

    if spec.isdigit():
        count = int(spec)
        if count <= 0:
            raise ValueError(f"GPU count must be positive, got {count}")
        return "", count

    spec_lower = spec.lower()
    for known_lower, canonical in _GPU_VARIANT_LOOKUP.items():
        if not spec_lower.startswith(known_lower):
            continue
        rest = spec[len(known_lower) :]
        if not rest:
            return canonical, 1
        if rest[0] == "x" and rest[1:].isdigit():
            count = int(rest[1:])
            if count <= 0:
                raise ValueError(f"GPU count must be positive, got {count}")
            return canonical, count

    known = ", ".join(sorted(KNOWN_GPU_VARIANTS))
    raise ValueError(
        f"Unknown GPU spec: {spec!r}. "
        f"Expected a known variant (e.g., H100), VARIANTxCOUNT (e.g., H100x8), "
        f"or a bare count (e.g., 8). Known variants: {known}"
    )


def _validate_egress_allow(ctx: click.Context, param: click.Parameter, value: tuple[str, ...]) -> tuple[str, ...]:
    try:
        parse_egress_rules(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from e
    return value


def _find_closest(value: str, known: set[str]) -> str | None:
    """Return the closest match from *known* by sequence similarity, or None."""
    matches = difflib.get_close_matches(value, sorted(known), n=1, cutoff=0.6)
    return matches[0] if matches else None


def _known_regions_and_zones(config) -> tuple[set[str], set[str]]:
    """Extract known regions and zones from an IrisClusterConfig.

    Returns:
        (regions, zones) sets derived from scale group worker attributes.
    """
    regions: set[str] = set()
    zones: set[str] = set()
    for sg in config.scale_groups.values():
        attrs = sg.worker.attributes
        if WellKnownAttribute.REGION in attrs:
            regions.add(attrs[WellKnownAttribute.REGION])
        if WellKnownAttribute.ZONE in attrs:
            zones.add(attrs[WellKnownAttribute.ZONE])
    return regions, zones


def validate_region_zone(
    regions: tuple[str, ...] | None,
    zone: str | None,
    config,
) -> None:
    """Validate --region/--zone CLI values against the cluster config.

    Raises click.BadParameter if a value doesn't match any known region/zone.
    Only validates when a config is available (i.e. --config was passed).
    """
    if config is None:
        return

    known_regions, known_zones = _known_regions_and_zones(config)

    if not known_regions and not known_zones:
        return

    if regions:
        for r in regions:
            if r not in known_regions:
                suggestion = _find_closest(r, known_regions)
                hint = f" Did you mean '{suggestion}'?" if suggestion else ""
                raise click.BadParameter(
                    f"'{r}' is not a known region in the cluster config.{hint}"
                    f" Known regions: {', '.join(sorted(known_regions))}",
                    param_hint="'--region'",
                )

    if zone:
        if zone not in known_zones:
            suggestion = _find_closest(zone, known_zones)
            hint = f" Did you mean '{suggestion}'?" if suggestion else ""
            raise click.BadParameter(
                f"'{zone}' is not a known zone in the cluster config.{hint}"
                f" Known zones: {', '.join(sorted(known_zones))}",
                param_hint="'--zone'",
            )


def build_resources(
    tpu: str | None,
    gpu: str | None,
    cpu: float = 0.5,
    memory: str = "1GB",
    disk: str = "5GB",
) -> ResourceSpec:
    """Build ResourceSpec from CLI arguments.

    When ``tpu`` contains multiple comma-separated variants, the first one is
    used as the canonical device (its chip count drives resource accounting),
    and the alternatives are surfaced separately via ``build_tpu_alternatives``
    so the caller can attach a ``device_variant_constraint`` accepting any of
    them. All variants must have the same ``vm_count``.
    """
    spec = ResourceSpec(cpu=cpu, memory=memory, disk=disk)

    if tpu:
        primary, _ = _parse_tpu_alternatives(tpu)
        spec.device = tpu_device(primary)
    elif gpu:
        variant, count = parse_gpu_spec(gpu)
        spec.device = gpu_device(variant, count)

    return spec


def _parse_tpu_alternatives(tpu_arg: str) -> tuple[str, list[str]]:
    """Split a ``--tpu`` value into (primary, alternatives).

    The CLI accepts a comma-separated list (e.g. ``v6e-4,v5litepod-4``) so a
    single job can be schedulable on any of the listed variants. The first
    variant is canonical; the rest are alternatives. All listed variants must
    share the same ``vm_count`` so multinode coscheduling stays consistent.
    """
    variants = [v.strip() for v in tpu_arg.split(",") if v.strip()]
    if not variants:
        raise click.BadParameter("--tpu must specify at least one TPU variant")
    if len(variants) == 1:
        return variants[0], []

    primary = variants[0]
    alternatives = variants[1:]
    primary_topo = get_tpu_topology(primary)
    for alt in alternatives:
        alt_topo = get_tpu_topology(alt)
        if alt_topo.vm_count != primary_topo.vm_count:
            raise click.BadParameter(
                f"TPU alternative {alt!r} has vm_count={alt_topo.vm_count} "
                f"but primary {primary!r} has vm_count={primary_topo.vm_count}. "
                f"All TPU alternatives must share the same vm_count."
            )
    return primary, alternatives


def build_tpu_alternatives(tpu_arg: str | None) -> list[str]:
    """Return the list of all TPU variants requested via ``--tpu``."""
    if not tpu_arg:
        return []
    primary, alternatives = _parse_tpu_alternatives(tpu_arg)
    return [primary, *alternatives]


# Thresholds above which the entrypoint job is considered "extra-resource-heavy"
# and requires --enable-extra-resources to proceed.
_LARGE_MEMORY_THRESHOLD_BYTES: int = humanfriendly.parse_size("4GB")
_LARGE_DISK_THRESHOLD_BYTES: int = humanfriendly.parse_size("10GB")

_ACCELERATOR_HINT = (
    "The top-level entrypoint (coordinator) job only needs CPU to schedule and "
    "dispatch work; accelerators are attached to worker tasks spawned by the job. "
    "If you truly need an accelerator on this entrypoint, pass --enable-extra-resources."
)
_LARGE_RESOURCE_HINT = (
    "The top-level entrypoint (coordinator) job typically needs only modest CPU/RAM/disk "
    "to schedule and dispatch work. "
    "If this large resource request is intentional, pass --enable-extra-resources."
)


def validate_extra_resources(
    tpu: str | None,
    gpu: str | None,
    memory: str,
    disk: str,
    enable_extra_resources: bool,
) -> None:
    """Raise UsageError if heavy resources are requested without --enable-extra-resources.

    Guards against common mistakes where users attach accelerators or request
    large RAM/disk on the entrypoint (coordinator) job instead of on worker tasks.

    Args:
        tpu: TPU type string, or None.
        gpu: GPU spec string, or None.
        memory: Memory size string (e.g. "8GB").
        disk: Disk size string (e.g. "64GB").
        enable_extra_resources: True if the user explicitly opted in.
    """
    if enable_extra_resources:
        return

    if tpu:
        raise click.UsageError(f"--tpu requires --enable-extra-resources.\n{_ACCELERATOR_HINT}")

    if gpu:
        raise click.UsageError(f"--gpu requires --enable-extra-resources.\n{_ACCELERATOR_HINT}")

    try:
        memory_bytes = humanfriendly.parse_size(memory)
    except humanfriendly.InvalidSize:
        memory_bytes = 0  # let build_resources surface the parse error

    if memory_bytes >= _LARGE_MEMORY_THRESHOLD_BYTES:
        raise click.UsageError(f"--memory {memory} (>= 4 GB) requires --enable-extra-resources.\n{_LARGE_RESOURCE_HINT}")

    try:
        disk_bytes = humanfriendly.parse_size(disk)
    except humanfriendly.InvalidSize:
        disk_bytes = 0  # let build_resources surface the parse error

    if disk_bytes >= _LARGE_DISK_THRESHOLD_BYTES:
        raise click.UsageError(f"--disk {disk} (>= 10 GB) requires --enable-extra-resources.\n{_LARGE_RESOURCE_HINT}")


def reserve_spec_to_availability(spec: str) -> Constraint:
    """Turn a ``--reserve`` spec like ``4:H100x8`` or ``v5litepod-16`` into a hard
    ``availability:<variant>`` constraint.

    Format: ``[COUNT:]DEVICE_SPEC``. The count is ignored — availability is a
    zone-level placement constraint ("schedule me where this accelerator can be
    found"), not a capacity hold, so the number of workers is meaningless.
    DEVICE_SPEC resolves as a known TPU variant first, then falls back to a GPU
    spec.
    """
    device_spec = spec.split(":", 1)[1] if ":" in spec else spec

    try:
        get_tpu_topology(device_spec)
        device = tpu_device(device_spec)
    except ValueError:
        variant, gpu_count = parse_gpu_spec(device_spec)
        device = gpu_device(variant, gpu_count)

    variant = get_device_variant(device)
    if not variant:
        raise click.UsageError(f"--reserve {spec!r} does not name an accelerator variant.")
    return availability_constraint(variant)


def generate_job_name(command: list[str]) -> str:
    """Generate a job name from the command."""
    script_name = "job"
    for arg in command:
        path = Path(arg)
        if path.suffix == ".py":
            script_name = path.stem
            break

    timestamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"iris-run-{script_name}-{timestamp}"


def resolve_multinode_defaults(
    tpu: str | None,
    gpu: str | None,
    replicas: int | None,
) -> tuple[int, CoschedulingConfig | None]:
    """Auto-detect multinode topology and set replicas/coscheduling.

    For TPUs with vm_count > 1, infers replicas from the topology and enables
    coscheduling by ``tpu-name`` so that all tasks land on workers in the same
    TPU slice. For GPUs with replicas > 1, the coscheduling level is derived from
    the GPU variant: NVL72 (GB200/GB300) gangs that fit a rack's guaranteed-schedulable
    node slice bind HARD to ``nvlink.domain``; larger NVL72 gangs bind to
    ``nvlink.domain.sliced``, which partitions them into rack-sized slices placed one per
    NVLink domain (balanced N racks x 16); H100 and other GPUs coschedule on the soft
    ``leafgroup`` IB level. A sliced gang whose size cannot split into equal, more-than-half-a-rack
    slices, or whose pods are not node-saturating, is rejected here with a ``click.UsageError``
    rather than deferred to a controller-side failure.

    Args:
        tpu: TPU type string (e.g. ``"v6e-32"``), or ``None``.
        gpu: GPU spec string (e.g. ``"H100x8"``, ``"GB200x4"``), or ``None``.
        replicas: Explicit replica count from the caller, or ``None`` if not
            specified (meaning the default should be inferred).

    Returns:
        A ``(replicas, coscheduling)`` tuple.  ``coscheduling`` is ``None``
        for single-host or non-multinode jobs.
    """
    if not tpu:
        if gpu and replicas is not None and replicas > 1:
            variant, gpu_count = parse_gpu_spec(gpu)
            try:
                level = gpu_gang_coscheduling_level(variant, gpu_count, replicas)
            except ValueError as e:
                raise click.UsageError(f"--replicas {replicas} for {variant}: {e}") from e
            return replicas, CoschedulingConfig(group_by=level)
        return replicas or 1, None

    try:
        topo = get_tpu_topology(tpu)
    except ValueError:
        return replicas or 1, None

    if topo.vm_count <= 1:
        return replicas or 1, None

    # Multinode TPU: auto-set replicas and coscheduling.
    if replicas is None:
        replicas = topo.vm_count
        logger.info(
            f"Multinode TPU '{tpu}' detected (vm_count={topo.vm_count}). "
            f"Auto-setting replicas={replicas} and coscheduling by tpu-name."
        )
    else:
        logger.info(
            f"Multinode TPU '{tpu}' detected (vm_count={topo.vm_count}). "
            f"Using explicit replicas={replicas} with coscheduling by tpu-name."
        )

    coscheduling = CoschedulingConfig(group_by=WellKnownAttribute.TPU_NAME)
    return replicas, coscheduling


def build_job_constraints(
    resources_proto: job_pb2.ResourceSpecProto,
    tpu_variants: list[str],
    replicas: int,
    regions: tuple[str, ...] | None = None,
    zone: str | None = None,
    preemptible: bool | None = None,
    target_cluster: str | None = None,
) -> list[Constraint]:
    """Assemble the constraint list for a submitted job.

    An explicit ``preemptible`` value wins over the executor heuristic:
    ``infer_preemptible_constraint`` short-circuits when any preemptible
    constraint is already present, so we append the user's choice first.

    ``target_cluster``, if set, appends a ``cluster EQ <peer>`` federation
    pin (``CLUSTER_CONSTRAINT_KEY``) that routes the whole job to the named
    federation peer instead of scheduling it locally.
    """
    constraints: list[Constraint] = []
    if regions:
        constraints.append(region_constraint(list(regions)))
    if zone:
        constraints.append(zone_constraint(zone))
    if len(tpu_variants) > 1:
        constraints.append(device_variant_constraint(tpu_variants))
    if preemptible is not None:
        constraints.append(preemptible_constraint(preemptible))
    if target_cluster:
        constraints.append(Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=target_cluster))

    # Executor heuristic: small CPU-only CLI jobs (no accelerators, 1 replica,
    # CPU ≤ 0.5 cores, RAM ≤ 4 GiB) are auto-tagged as non-preemptible so
    # coordinators survive spot reclamation. Skipped when the user supplied
    # --preemptible / --no-preemptible.
    inferred = infer_preemptible_constraint(resources_proto, replicas, constraints)
    if inferred is not None:
        constraints.append(inferred)
        logger.info("Executor heuristic: auto-tagging job as non-preemptible")
    return constraints


def run_iris_job(
    command: list[str],
    env_vars: dict[str, str],
    controller_url: str,
    tpu: str | None = None,
    gpu: str | None = None,
    cpu: float = 0.5,
    memory: str = "1GB",
    disk: str = "5GB",
    wait: bool = True,
    job_name: str | None = None,
    replicas: int | None = None,
    max_retries: int = 0,
    max_preemption_retries: int = 1000,
    timeout: int = 0,
    termination_grace: int | None = None,
    extras: list[str] | None = None,
    setup_scripts: list[str] | None = None,
    sync_packages: list[str] | None = None,
    cancel_on_exit: bool = True,
    regions: tuple[str, ...] | None = None,
    zone: str | None = None,
    user: str | None = None,
    reserve: tuple[str, ...] | None = None,
    priority: str | None = None,
    preemptible: bool | None = None,
    task_image: str | None = None,
    container_profile: str | None = None,
    egress_policy: str | None = None,
    egress_allow: Sequence[str] = (),
    credentials: ClientCredentials | None = None,
    submit_argv: list[str] | None = None,
    dashboard_url: str | None = None,
    target_cluster: str | None = None,
    bundle_exclude: re.Pattern[str] | None = None,
    extra_bundle_includes: Sequence[str] = (),
    secrets: dict[str, str] | None = None,
    secret_behavior: SecretBehavior = SecretBehavior.INHERIT,
    secret_refs: Sequence[str] = (),
    tags: job_pb2.JobTags | None = None,
    description: str | None = None,
) -> int:
    """Core job submission logic.

    Args:
        controller_url: Controller URL (from parent context tunnel).
        dashboard_url: Public dashboard origin (e.g. https://iris.oa.dev). When
            set, a clickable job URL is logged on submit.
        cancel_on_exit: Cancel the Job when the local command is interrupted
            (KeyboardInterrupt, unexpected exceptions). Normal completion is unaffected.
        regions: If provided, restrict the job to workers in these regions.
        zone: If provided, restrict the job to workers in this zone.
        reserve: Hard availability constraints (e.g., ("4:H100x8", "v5litepod-16"))
            that confine the job to a zone where the named accelerator can be found.
        preemptible: If True/False, force scheduling on (non-)preemptible workers
            and bypass the executor heuristic. If None (default), the heuristic runs.
        target_cluster: If provided, federate the whole job to this peer cluster
            instead of scheduling it locally. Distinct from the connection-level
            ``--cluster`` option, which only selects which controller the CLI talks to.
        task_image: Optional task container image override. When None, workers use
            their cluster-configured default task image.
        bundle_exclude: Regex matched against each candidate bundle path (POSIX,
            relative to the workspace); matching paths are dropped from the bundle
            so a job can trim otherwise-tracked files it does not need.
        extra_bundle_includes: Globs for required files excluded by default, such as tests.

    Returns:
        Exit code: 0 for success, 1 for failure
    """
    env_vars = add_standard_env_vars(env_vars)
    resources = build_resources(tpu, gpu, cpu=cpu, memory=memory, disk=disk)
    job_name = job_name or generate_job_name(command)
    extras = extras or []

    tpu_variants = build_tpu_alternatives(tpu)
    primary_tpu = tpu_variants[0] if tpu_variants else None

    replicas, coscheduling = resolve_multinode_defaults(primary_tpu, gpu, replicas)

    resources_proto = resources.to_proto()
    constraints = build_job_constraints(
        resources_proto=resources_proto,
        tpu_variants=tpu_variants,
        replicas=replicas,
        regions=regions,
        zone=zone,
        preemptible=preemptible,
        target_cluster=target_cluster,
    )

    if reserve:
        # --reserve is now a hard, zone-level availability constraint: "schedule me
        # only in a zone where this accelerator can be found." It filters candidate
        # zones rather than holding capacity, so it composes with --region/--zone.
        availability = [reserve_spec_to_availability(spec) for spec in reserve]
        constraints = [*(constraints or []), *availability]

    logger.info(f"Submitting job: {job_name}")
    logger.info(f"Command: {' '.join(command)}")
    logger.info(f"Resources: cpu={resources.cpu:g}, memory={resources.memory}, disk={resources.disk}")
    if resources.device and resources.device.HasField("tpu"):
        if len(tpu_variants) > 1:
            logger.info(f"TPU: {resources.device.tpu.variant} (alternatives: {', '.join(tpu_variants[1:])})")
        else:
            logger.info(f"TPU: {resources.device.tpu.variant}")
    if resources.device and resources.device.HasField("gpu"):
        gpu_dev = resources.device.gpu
        logger.info(f"GPU: {gpu_dev.count}x {gpu_dev.variant or 'any'}")
    if replicas > 1:
        logger.info(f"Replicas: {replicas}")
    if coscheduling:
        logger.info(f"Coscheduling: group_by={coscheduling.group_by}")
    if regions:
        logger.info(f"Region constraint: {', '.join(regions)}")
    if zone:
        logger.info(f"Zone constraint: {zone}")
    if preemptible is not None:
        logger.info(f"Preemptible constraint: {preemptible}")
    if target_cluster:
        logger.info(f"Federating to peer cluster: {target_cluster}")
    if reserve:
        logger.info(f"Availability constraint: {', '.join(reserve)}")
    if task_image:
        logger.info(f"Task image: {task_image}")

    logger.info(f"Using controller: {controller_url}")
    priority_band = job_pb2.PRIORITY_BAND_INHERIT
    if priority is not None:
        priority_band = priority_band_value(priority)
        logger.info(f"Priority band: {priority}")

    profile = job_pb2.CONTAINER_PROFILE_UNSPECIFIED
    if container_profile is not None:
        profile = job_pb2.ContainerProfile.Value(container_profile)
        logger.info(f"Container profile: {container_profile}")
    egress = job_pb2.EGRESS_POLICY_UNSPECIFIED
    if egress_policy is not None:
        egress = job_pb2.EgressPolicy.Value(egress_policy)
        logger.info(f"Egress policy: {egress_policy}")

    return _submit_and_wait_job(
        controller_url=controller_url,
        job_name=job_name,
        command=command,
        resources=resources,
        env_vars=env_vars,
        secrets=secrets,
        secret_behavior=secret_behavior,
        secret_refs=secret_refs,
        replicas=replicas,
        max_retries=max_retries,
        max_preemption_retries=max_preemption_retries,
        timeout=timeout,
        termination_grace=termination_grace,
        wait=wait,
        extras=extras,
        setup_scripts=setup_scripts,
        sync_packages=sync_packages,
        cancel_on_exit=cancel_on_exit,
        constraints=constraints or None,
        coscheduling=coscheduling,
        user=user,
        priority_band=priority_band,
        container_profile=profile,
        egress_policy=egress,
        egress_allow=egress_allow,
        credentials=credentials,
        submit_argv=submit_argv,
        dashboard_url=dashboard_url,
        task_image=task_image,
        bundle_exclude=bundle_exclude,
        extra_bundle_includes=extra_bundle_includes,
        tags=tags,
        description=description,
    )


def _submit_and_wait_job(
    controller_url: str,
    job_name: str,
    command: list[str],
    resources: ResourceSpec,
    env_vars: dict[str, str],
    replicas: int,
    max_retries: int,
    max_preemption_retries: int,
    timeout: int,
    wait: bool,
    termination_grace: int | None = None,
    extras: list[str] | None = None,
    setup_scripts: list[str] | None = None,
    sync_packages: list[str] | None = None,
    cancel_on_exit: bool = True,
    constraints: list[Constraint] | None = None,
    coscheduling: CoschedulingConfig | None = None,
    user: str | None = None,
    priority_band: job_pb2.PriorityBand = job_pb2.PRIORITY_BAND_INHERIT,
    container_profile: job_pb2.ContainerProfile = job_pb2.CONTAINER_PROFILE_UNSPECIFIED,
    egress_policy: job_pb2.EgressPolicy = job_pb2.EGRESS_POLICY_UNSPECIFIED,
    egress_allow: Sequence[str] = (),
    credentials: ClientCredentials | None = None,
    submit_argv: list[str] | None = None,
    dashboard_url: str | None = None,
    task_image: str | None = None,
    bundle_exclude: re.Pattern[str] | None = None,
    extra_bundle_includes: Sequence[str] = (),
    secrets: dict[str, str] | None = None,
    secret_behavior: SecretBehavior = SecretBehavior.INHERIT,
    secret_refs: Sequence[str] = (),
    tags: job_pb2.JobTags | None = None,
    description: str | None = None,
) -> int:
    """Submit job and optionally wait for completion.

    Only KeyboardInterrupt terminates the remote job; connection failures
    are logged and re-raised without killing the job.
    """
    client = IrisClient.remote(
        controller_url,
        workspace=Path.cwd(),
        credentials=credentials,
        bundle_exclude=bundle_exclude,
        extra_bundle_includes=extra_bundle_includes,
    )
    entrypoint = Entrypoint.from_command(*command)

    job = client.submit(
        entrypoint=entrypoint,
        name=job_name,
        resources=resources,
        environment=EnvironmentSpec(
            env_vars=env_vars,
            secrets=dict(secrets or {}),
            secret_behavior=secret_behavior,
            secret_refs=tuple(secret_refs),
            extras=extras or [],
            setup_scripts=setup_scripts,
            sync_packages=sync_packages or [],
        ),
        constraints=constraints,
        coscheduling=coscheduling,
        replicas=replicas,
        max_retries_failure=max_retries,
        max_retries_preemption=max_preemption_retries,
        max_task_failures=max_retries,
        timeout=Duration.from_seconds(timeout) if timeout else None,
        termination_grace=Duration.from_seconds(termination_grace) if termination_grace is not None else None,
        user=user,
        priority_band=priority_band,
        container_profile=container_profile,
        egress_policy=egress_policy,
        egress_allow=egress_allow,
        submit_argv=submit_argv,
        task_image=task_image,
        tags=tags,
        description=description,
    )

    logger.info(f"Job submitted: {job.job_id}")
    if dashboard_url:
        logger.info(f"Dashboard: {job.job_id.dashboard_url(dashboard_url)}")
    click.echo(str(job.job_id))

    if not wait:
        return 0

    logger.info(
        "Streaming logs (Ctrl+C to stop). If disconnected, reconnect with: iris job logs -f %s",
        job.job_id,
    )
    try:
        try:
            status = job.wait(stream_logs=True, timeout=float("inf"))
            logger.info(f"Job completed with state: {status.state}")
            return 0 if status.state is JobState.SUCCEEDED else 1
        except JobFailedError as e:
            logger.error(f"Job failed: {e}")
            return 1
    except KeyboardInterrupt:
        if cancel_on_exit:
            logger.info(f"Cancelling job {job.job_id}...")
            cancelled = _cancel_jobs(client, (str(job.job_id),), prefix=False)
            for target in cancelled:
                logger.info(f"  Cancelled: {target}")
        return 130
    except Exception:
        logger.warning(
            "Connection lost; job %s is still running. Reconnect with: iris job logs -f %s",
            job.job_id,
            job.job_id,
        )
        raise


def validate_system_reason(priority: str | None, system_reason: str | None) -> None:
    """Restrict CLI system submissions to named critical workload classes."""
    if priority == _SYSTEM_PRIORITY_NAME:
        if system_reason is None or _SYSTEM_REASON_PATTERN.search(system_reason) is None:
            raise click.UsageError(
                "--priority system requires --system-reason=<reason> containing hero, finelog, or iris."
            )
        return
    if system_reason is not None:
        raise click.UsageError("--system-reason is only valid with --priority system.")


@click.group("job")
def job() -> None:
    """Manage Iris jobs."""


@job.command(
    "run",
    context_settings={"ignore_unknown_options": True},
    help="""Submit jobs to Iris clusters.

Examples:

  \b
  # Simple CPU job
  iris --config cluster.yaml job run -- python script.py

  \b
  # TPU job with a W&B project override
  iris --config cluster.yaml job run --tpu v5litepod-16 \\
    -e WANDB_PROJECT my-project -- python train.py

  \b
  # Submit and detach
  iris --config cluster.yaml job run --no-wait -- python long_job.py
""",
)
@click.option(
    "-e",
    "--env-vars",
    "env_vars",
    multiple=True,
    type=(str, str),
    help=(
        "Set environment variables for the job (KEY VALUE). Can be repeated. "
        "Use --secret-ref (preferred) for secret file delivery."
    ),
)
@click.option(
    "--secret",
    "secret_sources",
    multiple=True,
    type=(str, str),
    help=(
        "Legacy plaintext secret file delivery (NAME SOURCE), e.g. --secret SERVICE_KEY file:/path/to/key. "
        f"Requires {IRIS_ENABLE_INSECURE_SECRET_ENV}=1; prefer `iris secret put` with --secret-ref."
    ),
)
@click.option(
    "--secret-behavior",
    type=click.Choice([behavior.name.lower() for behavior in SecretBehavior]),
    default="inherit",
    show_default=True,
    help="Forward the current secrets bundle or use only explicit secrets. Sandboxes always isolate.",
)
@click.option(
    "--secret-ref",
    "secret_refs",
    multiple=True,
    help=(
        "OpenBao KV v2 secret reference to fetch at task startup "
        "(e.g. --secret-ref secret/tasks/users/me/hf or secret/tasks/teams/research/wandb). Repeatable."
    ),
)
@click.option(
    "--tpu",
    type=str,
    help=(
        "TPU type to request (e.g., v5litepod-16). Pass a comma-separated list "
        "(e.g., v6e-4,v5litepod-4) to allow scheduling on any of the listed "
        "variants — useful when capacity is contested. All variants must share "
        "the same vm_count. Requires --enable-extra-resources."
    ),
)
@click.option(
    "--gpu",
    type=str,
    help="GPU spec: VARIANTxCOUNT (e.g., H100x8), COUNT (e.g., 8), or VARIANT (e.g., H100). Needs --enable-extra-resources.",  # noqa: E501
)
@click.option(
    "--enable-extra-resources",
    is_flag=True,
    default=False,
    help=(
        "Allow accelerators (--tpu/--gpu) and large resource requests (>= 4 GB RAM or >= 10 GB disk) "
        "on the entrypoint job. Not needed for typical coordinator jobs — accelerators should be "
        "requested by worker tasks spawned by the job."
    ),
)
@click.option("--cpu", type=float, default=0.1, show_default=True, help="Number of CPUs to request")
@click.option("--memory", type=str, default="1GB", show_default=True, help="Memory size to request (e.g., 8GB, 512MB)")
@click.option(
    "--disk", type=str, default="5GB", show_default=True, help="Ephemeral disk size to request (e.g., 64GB, 1TB)"
)
@click.option("--no-wait", is_flag=True, help="Don't wait for job completion")
@click.option("--job-name", type=str, help="Custom job name (default: auto-generated)")
@click.option("--user", type=str, help="Override the user prefix for the submitted job.")
@click.option(
    "--replicas", type=int, default=None, help="Number of tasks for gang scheduling (auto-detected for multinode TPUs)"
)
@click.option("--max-retries", type=int, default=0, help="Max retries on failure (default: 0)")
@click.option(
    "--max-preemption-retries",
    type=int,
    default=1000,
    show_default=True,
    help="Max retries on preemption.",
)
@click.option("--timeout", type=int, default=0, show_default=True, help="Job timeout in seconds (0 = no timeout)")
@click.option(
    "--termination-grace",
    type=int,
    default=None,
    help=(
        f"Graceful SIGTERM shutdown budget in seconds (Kubernetes: 1-{MAX_TERMINATION_GRACE.to_seconds():g}, "
        f"RPC workers: 1-{MAX_RPC_TERMINATION_GRACE.to_seconds():g}; default: controller setting)."
    ),
)
@click.option("--region", multiple=True, help="Restrict to region(s) (e.g., --region us-central2). Can be repeated.")
@click.option("--zone", type=str, help="Restrict to zone (e.g., --zone us-central2-b).")
@click.option(
    "--target-cluster",
    type=str,
    default=None,
    help=(
        "Federate the whole job to this peer cluster instead of scheduling it locally. "
        "This is distinct from the top-level --cluster option, which only selects which "
        "controller the CLI connects to; --target-cluster stays connected to that "
        "controller and asks it to hand the job off to the named peer."
    ),
)
@click.option("--extra", multiple=True, help="UV extras to install (e.g., --extra cpu). Can be repeated.")
@click.option(
    "--sync-package",
    multiple=True,
    help=(
        "Scope the default `uv sync --all-packages --no-dev` to specific "
        "workspace members (e.g., --sync-package marin-core). Can be repeated."
    ),
)
@click.option(
    "--no-sync",
    is_flag=True,
    help="Skip environment setup entirely: run the command in the task image as-is (no uv sync).",
)
@click.option(
    "--reserve",
    multiple=True,
    help=(
        "Availability constraint: schedule only in a zone where this accelerator can "
        "be found (the job waits otherwise). Format: [COUNT:]DEVICE (e.g., 4:H100x8, "
        "v5litepod-16); the count is ignored. Can be repeated. This only constrains "
        "placement — it holds no capacity and attaches no device. Use --tpu/--gpu to "
        "actually request an accelerator."
    ),
)
@click.option(
    "--priority",
    type=click.Choice(PRIORITY_BAND_NAMES, case_sensitive=False),
    default=None,
    help="Priority band for scheduling (default: interactive, or your max band if it is lower).",
)
@click.option(
    "--system-reason",
    type=str,
    default=None,
    metavar="REASON",
    help="Required justification for --priority system; must contain hero, finelog, or iris.",
)
@click.option(
    "--preemptible/--no-preemptible",
    "preemptible",
    default=None,
    help=(
        "Force scheduling on preemptible (--preemptible) or non-preemptible "
        "(--no-preemptible) workers. Overrides the executor heuristic. "
        "Default: heuristic-based (small CPU-only jobs pinned to non-preemptible)."
    ),
)
@click.option(
    "--task-image",
    type=str,
    default=None,
    help=(
        "Override the task container image for this job. The image must already exist in a registry visible to workers."
    ),
)
@click.option(
    "--container-profile",
    type=click.Choice(CONTAINER_PROFILE_NAMES, case_sensitive=False),
    default=None,
    help=(
        "Container security profile (default: CONTAINER_PROFILE_DEFAULT). RESTRICTED hardens "
        "the container; USERNS isolates the pod in an unprivileged Kubernetes user namespace for nested "
        "bubblewrap sandboxes (CPU-only, Kubernetes-only); SANDBOX runs under the cluster's sandbox "
        "runtime with only the job's -e variables and no workspace bundle; DOCKER_ACCESS and PRIVILEGED "
        "are elevated and require admin."
    ),
)
@click.option(
    "--egress-policy",
    type=click.Choice(EGRESS_POLICY_NAMES, case_sensitive=False),
    default=None,
    help=(
        "What the job's network reaches (default: the parent job's policy, else the cluster's: "
        "INTERNET for SANDBOX, ALLOWLIST where the cluster's allowlist is the default, CLUSTER "
        "otherwise). CLUSTER is unrestricted. ALLOWLIST reaches Iris services, other tasks and "
        "allowlisted destinations; a cluster that cannot enforce it runs the job under CLUSTER. "
        "INTERNET reaches public addresses only and NONE nothing; "
        "neither reaches the controller, so the task cannot launch child jobs."
    ),
)
@click.option(
    "--egress-allow",
    "egress_allow",
    multiple=True,
    metavar="DEST[:PORT[,PORT...]]",
    callback=_validate_egress_allow,
    help=(
        "Repeatable. A destination the job needs beyond the cluster allowlist: a "
        "domain (api.openai.com), a one-label wildcard (*.openai.com) or a CIDR "
        "(203.0.113.0/24), optionally limited to TCP ports. Applies when the job runs under "
        "EGRESS_POLICY_ALLOWLIST, by default or by --egress-policy."
    ),
)
@tracking_options
@description_option
@click.option(
    "--cancel-on-exit/--no-cancel-on-exit",
    default=True,
    help="Cancel the Job on Ctrl+C. Tunnel failures leave it running.",
)
@click.option(
    "--include",
    "--bundle-include",
    multiple=True,
    metavar="GLOB",
    help=(
        "Glob relative to the workspace for required files excluded by default, "
        "such as tests. Repeat to add globs. Explicit --exclude patterns and "
        "exclusions for credentials, caches, and local builds still apply."
    ),
)
@click.option(
    "--exclude",
    multiple=True,
    help=(
        "Regex matched against each candidate bundle path (POSIX, relative to the "
        "workspace); matching paths are dropped from the workspace bundle. Repeat to "
        "add patterns; they are OR'd together. Use to keep tracked-but-unneeded files "
        "(e.g. --exclude '^docs/') out of the bundle and under its size cap."
    ),
)
@click.argument("cmd", nargs=-1, type=click.UNPROCESSED, required=True)
@click.pass_context
def run(
    ctx,
    env_vars: tuple[tuple[str, str], ...],
    secret_sources: tuple[tuple[str, str], ...],
    secret_behavior: str,
    secret_refs: tuple[str, ...],
    tpu: str | None,
    gpu: str | None,
    cpu: float,
    memory: str,
    disk: str,
    enable_extra_resources: bool,
    no_wait: bool,
    job_name: str | None,
    user: str | None,
    replicas: int | None,
    max_retries: int,
    max_preemption_retries: int,
    timeout: int,
    termination_grace: int | None,
    region: tuple[str, ...],
    zone: str | None,
    target_cluster: str | None,
    extra: tuple[str, ...],
    sync_package: tuple[str, ...],
    no_sync: bool,
    reserve: tuple[str, ...],
    priority: str | None,
    system_reason: str | None,
    preemptible: bool | None,
    task_image: str | None,
    container_profile: str | None,
    egress_policy: str | None,
    egress_allow: tuple[str, ...],
    tracking_category: str | None,
    tracking_gh_issue: str | None,
    description: str | None,
    cancel_on_exit: bool,
    include: tuple[str, ...],
    exclude: tuple[str, ...],
    cmd: tuple[str, ...],
):
    """Submit jobs to Iris clusters."""
    controller_url = require_controller_url(ctx)
    config = ctx.obj.get("config") if ctx.obj else None
    dashboard_url = config.dashboard_url if config else None
    validate_extra_resources(tpu, gpu, memory, disk, enable_extra_resources)
    validate_region_zone(region or None, zone, ctx.obj.get("config"))
    if no_sync and sync_package:
        raise click.UsageError("--no-sync skips setup entirely; it cannot be combined with --sync-package.")
    validate_system_reason(priority, system_reason)

    command = list(cmd)
    if not command:
        raise click.UsageError("No command provided after --")

    submit_argv = redact_submit_argv(list(sys.argv))

    # ignore_unknown_options silently passes typo'd flags (e.g. --reservation
    # instead of --reserve) into cmd. Catch any flags that leaked through
    # before the actual command starts — these were meant for iris, not the
    # user's program.
    for arg in command:
        if not arg.startswith("-"):
            break
        raise click.UsageError(
            f"Unknown option {arg!r}. Iris options must come before '--'. Did you mean a different flag?"
        )

    env_vars_dict = load_env_vars(env_vars)
    for pattern in include:
        if Path(pattern).is_absolute() or ".." in Path(pattern).parts:
            raise click.UsageError(f"--include must be relative to the workspace: {pattern!r}")
        if not any(path.is_file() for path in Path.cwd().glob(pattern)):
            raise click.UsageError(f"--include matched no files in the workspace: {pattern!r}")
    cluster_flag = format_cluster_flag(ctx.obj.get("cluster_name") if ctx.obj else None)
    if secret_sources and not insecure_secret_enabled():
        raise click.ClickException(
            format_insecure_secret_error(
                secret_names=[name for name, _ in secret_sources],
                cluster_flag=cluster_flag,
            )
        )
    secrets = {name: resolve_secret_spec(source).value for name, source in secret_sources}
    bundle_exclude = re.compile("|".join(f"(?:{pattern})" for pattern in exclude)) if exclude else None

    try:
        exit_code = run_iris_job(
            command=command,
            env_vars=env_vars_dict,
            secrets=secrets,
            secret_behavior=SecretBehavior[secret_behavior.upper()],
            secret_refs=secret_refs,
            controller_url=controller_url,
            tpu=tpu,
            gpu=gpu,
            cpu=cpu,
            memory=memory,
            disk=disk,
            wait=not no_wait,
            job_name=job_name,
            user=user,
            replicas=replicas,
            max_retries=max_retries,
            max_preemption_retries=max_preemption_retries,
            timeout=timeout,
            termination_grace=termination_grace,
            extras=list(extra),
            setup_scripts=[] if no_sync else None,
            sync_packages=list(sync_package),
            cancel_on_exit=cancel_on_exit,
            regions=region or None,
            zone=zone,
            target_cluster=target_cluster,
            reserve=reserve or None,
            priority=priority,
            preemptible=preemptible,
            task_image=task_image,
            container_profile=container_profile,
            egress_policy=egress_policy,
            egress_allow=egress_allow,
            credentials=ctx.obj.get("credentials"),
            submit_argv=submit_argv,
            dashboard_url=dashboard_url or None,
            bundle_exclude=bundle_exclude,
            extra_bundle_includes=include,
            tags=(
                job_pb2.JobTags(category=tracking_category, gh_issue=tracking_gh_issue)
                if tracking_category or tracking_gh_issue
                else None
            ),
            description=description,
        )
    except InsecureSecretError as exc:
        raise click.ClickException(
            format_insecure_secret_error(secret_names=exc.secret_names, cluster_flag=cluster_flag)
        ) from None
    except Exception:
        bundle = ctx.obj.get("provider_bundle")
        if bundle is not None:
            try:
                bundle.controller.debug_report()
            except Exception:
                logger.debug("Controller post-mortem failed", exc_info=True)
        raise

    sys.exit(exit_code)


@job.command("cancel")
@click.argument("job_ids", nargs=-1, required=False)
@click.option(
    "--prefix/--exact",
    default=False,
    help="Match each Job ID as a prefix instead of exactly.",
)
@click.option("--stdin", is_flag=True, default=False, help="Read additional Job IDs from stdin CSV rows.")
@click.option("--dry-run", is_flag=True, default=False, help="Print the Jobs that would be cancelled.")
@click.pass_context
def cancel(ctx, job_ids: tuple[str, ...], prefix: bool, stdin: bool, dry_run: bool) -> None:
    """Cancel Jobs and their descendants."""
    targets = collect_resource_ids(job_ids, stdin)
    if not targets:
        raise click.UsageError("No Jobs given. Pass IDs or use --stdin.")
    if dry_run:
        if prefix:
            client = _remote_client(ctx)
            matches = [
                job_name.to_wire() for target in targets for job_name in client.active_job_names_for_prefix(target)
            ]
        else:
            matches = [JobName.from_wire(target).to_wire() for target in targets]
        click.echo(f"[dry-run] would cancel {len(matches)} Job(s):")
        for match in matches:
            click.echo(f"  {match}")
        return
    client = _remote_client(ctx)
    _print_cancelled(_cancel_jobs(client, tuple(targets), prefix))


@job.command("complete")
@click.argument("job_id")
@click.pass_context
def complete(ctx: click.Context, job_id: str) -> None:
    """Mark a Job and its unfinished descendants successful, then stop them."""
    job_name = JobName.from_wire(job_id)
    _remote_client(ctx).job(job_name).complete()
    click.echo(f"Completed job: {job_name}")


@job.command("list")
@click.option("--state", type=str, default=None, help="Filter by state (e.g., running, pending, failed)")
@click.option(
    "--prefix",
    type=str,
    default=None,
    help="Anchored prefix match against the wire-form job_id (e.g. '/alice/exp-').",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=DEFAULT_JOB_LIST_LIMIT,
    show_default=True,
    help="Show at most this many of the most recent jobs. Raise it (with --state/--prefix to narrow) to see more.",
)
@click.pass_context
def list_jobs(ctx, state: str | None, prefix: str | None, limit: int) -> None:
    """List the most recent jobs with optional filtering.

    Only the ``--limit`` most recently submitted matching jobs are fetched, so
    the command stays fast on a busy cluster instead of scanning the whole jobs
    table. Narrow with ``--state`` / ``--prefix`` to find older jobs.
    """
    client = _remote_client(ctx)

    state_value: JobState | None = None
    if state is not None:
        try:
            state_value = JobState(state.lower())
            if state_value is JobState.UNSPECIFIED:
                raise ValueError
        except ValueError:
            valid = ", ".join(candidate.value for candidate in JobState if candidate is not JobState.UNSPECIFIED)
            raise click.UsageError(f"Unknown state '{state}'. Valid states: {valid}") from None

    jobs = client.list_jobs(state=state_value, prefix=prefix, limit=limit)

    # Sort by submitted_at descending (most recent first)
    jobs.sort(key=lambda job: job.submitted_at.epoch_ms() if job.submitted_at is not None else 0, reverse=True)

    if not jobs:
        click.echo("No jobs found.")
        return

    rows: list[list[str]] = []
    has_reasons = False

    for j in jobs:
        job_id = j.job_id
        state_name = j.state.value
        submitted = j.submitted_at.as_formatted_date() if j.submitted_at is not None else "-"

        reason = j.error_message or j.pending_reason or ""
        if reason:
            has_reasons = True
            reason = (reason[:60] + "...") if len(reason) > 63 else reason

        rows.append([job_id, state_name, submitted, reason])

    if has_reasons:
        headers = ["JOB ID", "STATE", "SUBMITTED", "REASON"]
    else:
        headers = ["JOB ID", "STATE", "SUBMITTED"]
        rows = [row[:3] for row in rows]

    click.echo(tabulate(rows, headers=headers, tablefmt="plain"))

    if len(jobs) >= limit:
        click.echo(
            f"\nShowing the {limit} most recent jobs. Raise --limit or narrow with --state/--prefix to see more.",
            err=True,
        )


def _task_index(task_id: str) -> str:
    last = task_id.rsplit("/", 1)[-1]
    return last or task_id


def _task_duration_ms(task: TaskStatus) -> int | None:
    if task.started_at is None:
        return None
    end_ms = task.finished_at.epoch_ms() if task.finished_at is not None else Timestamp.now().epoch_ms()
    return max(0, end_ms - task.started_at.epoch_ms())


def _format_duration_ms(ms: int | None) -> str:
    if ms is None:
        return "-"
    return humanfriendly.format_timespan(ms / 1000)


def _format_memory_mb(mb: int) -> str:
    if not mb:
        return "-"
    return humanfriendly.format_size(mb * 1_000_000)


def render_job_description_text(
    job_status: JobStatus,
    tasks: list[TaskStatus],
) -> str:
    """Render a Job and its Tasks for the terminal."""

    def _sort_key(task: TaskStatus) -> tuple[int, str]:
        idx = _task_index(str(task.task_id))
        try:
            return (int(idx), "")
        except ValueError:
            return (2**31, idx)

    lines = [
        f"Job: {job_status.job_id}" + (f" ({job_status.name})" if job_status.name else ""),
        f"State: {job_status.state.value}  exit={job_status.exit_code}  "
        f"failures={job_status.failure_count}  preemptions={job_status.preemption_count}",
        f"Tasks: {job_status.completed_count}/{job_status.task_count} completed  "
        + "  ".join(
            f"{state.name.lower()}={count}"
            for state, count in sorted(job_status.task_state_counts.items(), key=lambda item: item[0].value)
            if count
        ),
    ]
    if job_status.error_message:
        lines.append(f"Error: {job_status.error_message}")
    lines.append("")

    rows = []
    for task_status in sorted(tasks, key=_sort_key):
        usage = task_status.resource_usage
        diagnostic = task_status.status_message or task_status.error_message
        if len(diagnostic) > 120:
            diagnostic = diagnostic[:117] + "..."
        rows.append(
            [
                _task_index(str(task_status.task_id)),
                task_status.state.value,
                task_status.exit_code if task_status.state in TERMINAL_TASK_STATES else "-",
                _format_duration_ms(_task_duration_ms(task_status)),
                _format_memory_mb(usage.memory_peak_mb if usage is not None else 0),
                _format_memory_mb(usage.memory_mb if usage is not None else 0),
                diagnostic,
            ]
        )
    headers = ["TASK", "STATE", "EXIT", "DURATION", "PEAK MEM", "CUR MEM", "DIAGNOSTIC"]
    lines.append(tabulate(rows, headers=headers, tablefmt="plain"))
    return "\n".join(lines)


@job.command("describe")
@click.argument("job_id")
@click.pass_context
def describe(ctx, job_id: str) -> None:
    """Describe a running or completed Job and its Tasks."""
    client = _remote_client(ctx)
    job_name = JobName.from_wire(job_id)
    job_status = client.job_status(job_name)
    tasks = client.list_tasks(job_name)
    click.echo(render_job_description_text(job_status, tasks))


@job.command("wait")
@click.argument("job_id")
@click.pass_context
def wait(ctx, job_id: str) -> None:
    """Wait for an existing job to finish and print its terminal state."""
    client = _remote_client(ctx)
    job_name = JobName.from_wire(job_id)
    try:
        status = client.job(job_name).wait(
            timeout=float("inf"),
            raise_on_failure=False,
        )
    except ConnectError as exc:
        raise click.ClickException(format_connect_error(exc)) from exc

    click.echo(status.state.value)
    if status.state is not JobState.SUCCEEDED:
        raise SystemExit(1)


@job.command("logs")
@click.argument("job_id")
@workload_log_options
@click.pass_context
def logs(
    ctx,
    job_id: str,
    since_ms: int | None,
    since_seconds: int | None,
    follow: bool,
    max_lines: int,
    tail: bool,
    level: str | None,
    substring: str,
) -> None:
    """Read logs for a Job and its descendants."""
    client = _remote_client(ctx)
    job_name = JobName.from_wire(job_id)
    echo_workload_logs(
        client.job(job_name),
        since_ms=since_ms,
        since_seconds=since_seconds,
        follow=follow,
        max_lines=max_lines,
        tail=tail,
        level=level,
        substring=substring,
    )
