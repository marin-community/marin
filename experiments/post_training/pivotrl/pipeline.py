# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample Mochi on PivotRL candidates and store graded replies in curated evaluation archives.

1. ``prepare`` deduplicates the marin-community/marin-logbooks#116 candidates by prompt and teacher action.
   It writes per-family JSONL parts for deterministically graded actions or, with ``--targets messages``, judged
   text replies. A summary records the exclusions.
2. ``publish`` turns each part into a curated evaluation corpus whose protocol sets the sampling and trial count.
3. ``sample`` serves Mochi and runs the curated evaluation driver. It writes a resumable FineStore archive per corpus.
4. ``pass-rates`` reads the archives and writes per-candidate pass rates to one Parquet file per family.
"""

import asyncio
import io
import json
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import Coroutine
from contextlib import ExitStack, suppress
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from functools import partial
from typing import Any

import click
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from evalrecords.records import CuratedSettings, JudgeIdentity, TaskEvidence
from fray.current_client import current_client
from fray.types import ResourceConfig
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.dataset_evaluator import runtime_config
from marin.evaluation.eval_env import EVAL_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.serving_config import inference_config_for_model
from marin.evaluation.task_worker import DEFAULT_MAX_ATTEMPTS, execute, execution_config, pass_wait
from marin.inference.iris import remote_inference
from marin.inference.types import OpenAIEndpoint
from marin.rollouts.evaluation import EvaluationInfrastructureError, EvaluationRunConfig
from openai import APIError, APITimeoutError, OpenAI
from rigging.config_discovery import find_project_root
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior
from taskcompendium.evaluation.corpus import MANIFEST_FILENAME, chat_item
from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    Metric,
    MetricKind,
    Sampling,
    SummaryKind,
    TrialPolicy,
)
from taskcompendium.models import Source
from taskcompendium.pipeline.evaluation import publish_evaluation_corpus
from taskcompendium.pipeline.inputs import ConversionContext, SourceFiles, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow, SourceRecipe
from verifyit.modes.grade_judge import JudgeConnection
from zephyr.context import ZephyrContext
from zephyr.readers import load_jsonl

from experiments.evaluation.cli import resolve_model_config
from experiments.evaluation.curated import pinned_model
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.launch import EVALUATION_CONTROLLER_CLUSTER
from experiments.post_training.pivotrl.candidates import (
    CANDIDATE_FILES,
    CANDIDATES_ROOT,
    COMPONENTS,
    DETERMINISTIC_FAMILIES,
    MESSAGE_FAMILIES,
    Component,
    Family,
    TargetKind,
    candidate_key,
    candidate_task,
    message_task,
    target_kind,
)
from experiments.post_training.pivotrl.pass_rates import BENCHMARK_PREFIX, CandidatePassRate, archive_pass_rates

logger = logging.getLogger(__name__)

ARTIFACT_ROOT = "s3://marin-us-east-08a/pivotrl"
"""In the region of the Mochi export and the GB200 serving fleet."""

PREPARE_VERSION = "2026.12.05.2"
PART_ROWS = 20_000
SUMMARY_FILE = "summary.json"
PART_GLOB = "part-*"
FAMILY_FIELD = "pivot_family"
COMPONENT_FIELD = "pivot_component"

MODEL = "mochi-sft-step400407"
TRIALS = 16
TRIAL_SEED = 20261205
JUDGE_MODEL = "qwen3.5-122b-a10b-fp8"
"""The curated evaluations' hosted judge; it grades the message families and is served beside each Mochi server."""
JUDGE_ACCELERATOR = "GB200x4"
SERVER_STARTS = 8
"""Fresh servers a sampling job starts before it gives up on preemptions."""
SERVER_CHECK_TIMEOUT = 60.0
SERVER_CHECK_INTERVAL = 120.0
# Mochi's one-turn RL sampling (experiments/post_training/mochi_rl.py), so pass rates describe the policy RL trains.
SAMPLING = Sampling(
    temperature=0.7,
    top_p=1.0,
    top_k=None,
    max_tokens=16_384,
    stop=(),
    chat_template_kwargs={"enable_thinking": True},
)
METRICS: dict[Family, tuple[str, ...]] = {
    Family.SWE: ("nemo", "tool_name", "exact"),
    Family.TERMINAL: ("string_90", "schema_completion", "exact_commands"),
    Family.TOOLCALL: ("accuracy",),
    Family.CONVERSATIONAL: ("accuracy",),
    Family.TOOLCALL_MESSAGE: ("accuracy",),
    Family.CONVERSATIONAL_MESSAGE: ("accuracy",),
}
SAMPLING_CONCURRENCY = 1024
"""Requests in flight: 16 data-parallel engines at their 64-sequence limit."""


@dataclass
class PreparationSummary:
    """What ``prepare`` read, kept and excluded, per component and family."""

    version: str
    source: str
    read: dict[str, int] = field(default_factory=dict)
    duplicates: dict[str, int] = field(default_factory=dict)
    message_targets: dict[str, int] = field(default_factory=dict)
    rejected: dict[str, dict[str, int]] = field(default_factory=dict)
    kept: dict[str, int] = field(default_factory=dict)
    parts: dict[str, int] = field(default_factory=dict)


def _component_rows(source: str, component: Component):
    for path in sorted(str(path) for path in (StoragePath(source) / component.path / CANDIDATE_FILES).glob()):
        yield from load_jsonl(path)


class _PartWriter:
    """Write one family's kept candidates as zstd JSONL parts of ``PART_ROWS`` rows."""

    def __init__(self, root: StoragePath):
        self.root = root
        self.parts = 0
        self.rows = 0
        self._stream = None
        self._handle = None

    def write(self, row: dict) -> None:
        if self.rows % PART_ROWS == 0:
            self.close()
            self._handle = (self.root / f"{part_name(self.parts)}.jsonl.zst").open("wb").open()
            self._stream = io.TextIOWrapper(
                zstandard.ZstdCompressor(level=10).stream_writer(self._handle), encoding="utf-8"
            )
            self.parts += 1
        assert self._stream is not None
        self._stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.rows += 1

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
            self._handle = None


def part_name(index: int) -> str:
    return f"part-{index:05d}"


class Targets(StrEnum):
    """Which teacher turns ``prepare`` keeps: native actions graded deterministically, or judged messages."""

    DETERMINISTIC = "deterministic"
    MESSAGES = "messages"


VALIDATION_JUDGE = "validation-judge"
"""A stand-in judge name for checking at preparation that a message candidate converts; publication names the judge."""


def prepare(source: str, output: str, targets: Targets) -> PreparationSummary:
    """Deduplicate the reconstruction candidates under ``source`` by prompt and action.

    Writes those of ``targets`` that convert as family parts.
    """
    root = StoragePath(output)
    if (root / SUMMARY_FILE).exists():
        raise FileExistsError(f"Candidates already prepared: {output}")
    summary = PreparationSummary(version=PREPARE_VERSION, source=source)
    families = DETERMINISTIC_FAMILIES if targets is Targets.DETERMINISTIC else tuple(MESSAGE_FAMILIES.values())
    writers = {family: _PartWriter(root / family.value) for family in families}
    seen: set[str] = set()
    for component in COMPONENTS:
        rejected: Counter = Counter()
        read = duplicates = messages = 0
        for row in _component_rows(source, component):
            read += 1
            identity = candidate_key(row)
            if identity in seen:
                duplicates += 1
                continue
            seen.add(identity)
            is_message = target_kind(row) is TargetKind.MESSAGE
            messages += is_message
            if is_message != (targets is Targets.MESSAGES):
                continue
            provenance = Source(
                dataset=component.dataset, revision=component.revision, row=identity, importer_revision=PREPARE_VERSION
            )
            family = MESSAGE_FAMILIES.get(component.family) if is_message else component.family
            try:
                if family is None:
                    raise ValueError(f"{component.family} message targets are not judged")
                if is_message:
                    message_task(row, family, identity, provenance, VALIDATION_JUDGE)
                else:
                    candidate_task(row, family, identity, provenance)
            except ValueError as error:
                rejected[str(error).splitlines()[0][:120]] += 1
                continue
            writers[family].write({**row, FAMILY_FIELD: family.value, COMPONENT_FIELD: component.path})
        summary.read[component.path] = read
        summary.duplicates[component.path] = duplicates
        summary.message_targets[component.path] = messages
        summary.rejected[component.path] = dict(rejected.most_common())
        logger.info(
            "%s: read %d, duplicates %d, messages %d, rejected %d",
            component.path,
            read,
            duplicates,
            messages,
            rejected.total(),
        )
    for family, writer in writers.items():
        writer.close()
        summary.kept[family.value] = writer.rows
        summary.parts[family.value] = writer.parts
    (root / SUMMARY_FILE).write_text(json.dumps(asdict(summary), indent=2))
    return summary


def convert_candidate(row: RawRow, _context: ConversionContext, *, judge_model: str | None):
    data = row.data
    family = Family(data[FAMILY_FIELD])
    if family in DETERMINISTIC_FAMILIES:
        return candidate_task(data, family, row.id, row.source)
    if judge_model is None:
        raise ValueError(f"{family} candidates need a judge model")
    return message_task(data, family, row.id, row.source, judge_model)


def family_protocol(family: Family, trials: int) -> EvaluationProtocol:
    names = METRICS[family]
    return EvaluationProtocol(
        benchmark=f"{BENCHMARK_PREFIX}{family.value}",
        version=PREPARE_VERSION,
        operation="chat_generation",
        sampling=SAMPLING,
        trials=TrialPolicy(count=trials, seed=TRIAL_SEED),
        metrics=tuple(Metric(name=name, kind=MetricKind.BINARY, higher_is_better=True) for name in names),
        primary_metric=names[0],
        summary=SummaryKind.MEAN,
    )


def publish(
    prepared: str,
    output: str,
    family: Family,
    part: int,
    trials: int,
    context: ZephyrContext,
    judge_model: str | None = None,
) -> str:
    """Publish one prepared part as a curated evaluation corpus and return its root.

    Judged message families name their ``judge_model`` in every task's grader.
    """
    name = part_name(part)
    recipe = SourceRecipe(
        name=f"{BENCHMARK_PREFIX}{family.value}",
        version=PREPARE_VERSION,
        source=SourceFiles(f"pivotrl/{family.value}", PREPARE_VERSION, (f"{name}.jsonl.zst",), SourceFormat.JSONL),
        convert=partial(convert_candidate, judge_model=judge_model),
        rubric=None,
        controls=None,
        intended_use=IntendedUse.EVAL,
    )
    root = str(StoragePath(output) / family.value / name)
    publish_evaluation_corpus(
        recipe,
        family_protocol(family, trials),
        partial(chat_item, response_selection="final_only"),
        context,
        str(StoragePath(prepared) / family.value),
        root,
    )
    return root


@dataclass(frozen=True)
class SamplingRun:
    """Corpora sampled in turn on one Mochi server; each writes its own archive under ``output``."""

    datasets: tuple[str, ...]
    output: str
    priority_band: int
    source_limit: int | None = None


def run_sampling(run: SamplingRun) -> None:
    """Serve Mochi and run the curated driver in this process; the driver resumes from stored attempts.

    Servers run at preemptible priority. A rescheduled server listens at a new address, so every request to the old
    one fails at once; when a pass ends with infrastructure failures and a server no longer answers, the job starts
    fresh servers and resumes.
    """
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    model = pinned_model(resolve_model_config(MODEL, None))
    accelerator = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, None)
    env = _job_env()
    # No capability origin: the orchestrator runs in the serving cluster and reaches the server directly. The public
    # capability proxy would carry every request, and it limits all servers together.
    config = inference_config_for_model(model, accelerator, env_vars=env, priority=run.priority_band)
    settings = CuratedSettings(
        max_tokens=SAMPLING.max_tokens,
        source_limit=run.source_limit,
        seed=None,
        concurrency=SAMPLING_CONCURRENCY,
        task_evidence=TaskEvidence.REFERENCE,
    )
    judged = any(dataset_family(dataset) in MESSAGE_FAMILIES.values() for dataset in run.datasets)
    pending = list(run.datasets)
    for _ in range(SERVER_STARTS):
        with ExitStack() as stack:
            session = stack.enter_context(remote_inference(config))
            judge = _start_judge(stack, env, run.priority_band) if judged else None
            try:
                evaluation = execution_config(runtime_config(model, settings, session))
            except APIError as error:
                logger.warning("Mochi stopped answering before sampling began: %s", error)
                continue
            pending = _sample_while_served(pending, run.output, evaluation, session.model.endpoint, judge)
        if not pending:
            return
        logger.warning("a server stopped answering; starting fresh servers for %d corpora", len(pending))
    raise RuntimeError(f"Servers stopped answering {SERVER_STARTS} times; {len(pending)} corpora remain")


@dataclass(frozen=True)
class _Judge:
    connection: JudgeConnection
    identity: JudgeIdentity


def _start_judge(stack: ExitStack, env: dict[str, str], priority_band: int) -> _Judge:
    judge = judge_model_config()
    judge_config = inference_config_for_model(
        judge,
        MARIN_EVAL_HARDWARE.select(judge, Platform.GPU, JUDGE_ACCELERATOR),
        env_vars=env,
        priority=priority_band,
        api_model=JUDGE_MODEL,
    )
    # The evaluation broker passes a single-task server 64 requests at a time; the judge batches more than that.
    broker = judge_config.broker
    assert broker is not None and judge.serve.max_num_seqs is not None
    in_flight = judge.serve.max_num_seqs * judge.serve.data_parallel_size
    judge_config = replace(
        judge_config,
        broker=replace(
            broker,
            worker=replace(broker.worker, max_in_flight=in_flight),
            proxy=replace(broker.proxy, max_pending_requests=max(broker.proxy.max_pending_requests, in_flight)),
        ),
    )
    endpoint = stack.enter_context(remote_inference(judge_config)).model.endpoint
    assert judge.revision is not None
    return _Judge(
        JudgeConnection(endpoint.base_url, endpoint.api_key or "local-judge"),
        JudgeIdentity(deployment=JUDGE_MODEL, models={JUDGE_MODEL: judge.revision}, default_model=JUDGE_MODEL),
    )


def _sample_while_served(
    pending: list[str], output: str, evaluation: EvaluationRunConfig, endpoint: OpenAIEndpoint, judge: _Judge | None
) -> list[str]:
    """Sample corpora in order until all finish or a server stops answering; return the corpora left."""
    api_key = endpoint.api_key or "local-endpoint"
    pending = list(pending)
    while pending:
        dataset = pending[0]
        is_judged = dataset_family(dataset) in MESSAGE_FAMILIES.values()
        # Only judged corpora record the judge: it is part of a run's scoring identity, and deterministic archives
        # resume.
        config = evaluation.model_copy(update={"judge": judge.identity}) if is_judged and judge else evaluation
        connection = judge.connection if is_judged and judge else None
        servers = [(endpoint.base_url, api_key)]
        if connection is not None:
            servers.append((connection.base_url, connection.api_key))
        archive = archive_root(output, dataset)
        for passes_left in reversed(range(DEFAULT_MAX_ATTEMPTS)):
            logger.info("sampling %s into %s", dataset, archive)
            work = execute((dataset,), archive, config, endpoint.base_url, api_key, connection)
            try:
                if not asyncio.run(_run_while_answering(work, servers)):
                    return pending
                break
            except EvaluationInfrastructureError as failure:
                if not all(_answers(url, key) for url, key in servers):
                    return pending
                if not passes_left:
                    # Failures that outlast every pass are persistent (a prompt beyond the judge's context, a verdict
                    # with no score). They stay recorded as unscored, and pass rates exclude them.
                    logger.warning("%s; leaving them unscored in %s", failure, archive)
                    break
                wait = pass_wait(failure)
                logger.warning("%s; resuming in %.0f seconds, %d passes left", failure, wait, passes_left)
                time.sleep(wait)
        pending.pop(0)
    return pending


async def _run_while_answering(work: Coroutine[Any, Any, None], servers: list[tuple[str, str]]) -> bool:
    """Run one driver pass; cancel it and return False as soon as a server stops answering.

    Requests to a lost server fail at once, so a pass left running would mark every remaining attempt failed before
    the job could replace the server. Cancelled attempts stay unfinished and run again on resume.
    """
    task = asyncio.create_task(work)
    while True:
        done, _ = await asyncio.wait({task}, timeout=SERVER_CHECK_INTERVAL)
        if done:
            task.result()
            return True
        answering = await asyncio.to_thread(lambda: all(_answers(url, key) for url, key in servers))
        if not answering:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            return False


def _answers(base_url: str, api_key: str) -> bool:
    """Whether the server is still there; a busy server may answer slowly, but a lost one refuses connections."""
    try:
        with OpenAI(base_url=base_url, api_key=api_key, timeout=SERVER_CHECK_TIMEOUT, max_retries=2) as client:
            client.models.list()
    except APITimeoutError:
        logger.info("%s is slow to answer; treating it as busy", base_url)
        return True
    except APIError as error:
        logger.warning("%s does not answer: %s", base_url, error)
        return False
    return True


def judge_model_config() -> ModelConfig:
    """The judge's catalog entry, resized from eight H100s to one GB200 node beside Mochi.

    The FP8 weights fit two GB200s, so the node serves two replicas; bulk grading wants more sequences in flight than
    the catalog's interactive setting.
    """
    judge = pinned_model(resolve_model_config(JUDGE_MODEL, None))
    return replace(judge, serve=replace(judge.serve, tensor_parallel_size=2, data_parallel_size=2, max_num_seqs=256))


def dataset_family(dataset: str) -> Family:
    return Family(StoragePath(dataset).parent.name)


def archive_root(output: str, dataset: str) -> str:
    """Return the archive path for the corpus's family and part under ``output``."""
    corpus = StoragePath(dataset)
    return str(StoragePath(output) / corpus.parent.name / corpus.name)


_CREDENTIAL_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSWORD", re.IGNORECASE)


def _job_env() -> dict[str, str]:
    """Forwarded eval settings without credentials, which the hub only accepts as secrets."""
    env = env_vars_from_keys(EVAL_ENV_KEYS)
    env.pop("MARIN_PREFIX", None)
    return {name: value for name, value in env.items() if not _CREDENTIAL_NAME.search(name)}


@click.group()
def cli() -> None:
    """Generate graded Mochi samples on PivotRL candidates."""
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()


@cli.command("prepare")
@click.option("--source", default=CANDIDATES_ROOT, show_default=True)
@click.option("--output", required=True, help=f"For example {ARTIFACT_ROOT}/candidates/{PREPARE_VERSION}.")
@click.option("--targets", type=click.Choice([target.value for target in Targets]), required=True)
def prepare_command(source: str, output: str, targets: str) -> None:
    summary = prepare(source, output, Targets(targets))
    click.echo(json.dumps(asdict(summary), indent=2))


@cli.command("publish")
@click.option("--prepared", default=f"{ARTIFACT_ROOT}/candidates/{PREPARE_VERSION}", show_default=True)
@click.option("--output", default=f"{ARTIFACT_ROOT}/corpus/{PREPARE_VERSION}", show_default=True)
@click.option("--family", "families", multiple=True, type=click.Choice([family.value for family in Family]))
@click.option("--trials", type=int, default=TRIALS, show_default=True)
@click.option("--judge-model", default=None, help="The judge model message families name; required for them.")
def publish_command(prepared: str, output: str, families: tuple[str, ...], trials: int, judge_model: str | None) -> None:
    summary = json.loads((StoragePath(prepared) / SUMMARY_FILE).read_text())
    with ZephyrContext(
        client=current_client(),
        max_workers=4,
        resources=ResourceConfig(cpu=2, ram="16g"),
        coordinator_resources=ResourceConfig(cpu=2, ram="8g"),
        chunk_storage_prefix=str(StoragePath(output) / "chunks"),
        name="pivotrl-corpora",
    ) as context:
        for family in families or tuple(summary["parts"]):
            for part in range(summary["parts"][family]):
                root = StoragePath(output) / family / part_name(part)
                if (root / MANIFEST_FILENAME).exists():
                    click.echo(f"exists {root}")
                    continue
                click.echo(publish(prepared, output, Family(family), part, trials, context, judge_model))


@cli.command("sample")
@click.option("--dataset", "datasets", multiple=True, required=True, help="Published corpus root; repeatable.")
@click.option("--output", required=True, help="Root of the per-corpus FineStore archives; an existing archive resumes.")
@click.option("--priority", type=click.Choice(["production", "interactive", "batch"]), default="interactive")
@click.option("--source-limit", type=int, default=None, help="Sample only the first N items of each corpus.")
@click.option("--job-name", default=None)
def sample_command(
    datasets: tuple[str, ...], output: str, priority: str, source_limit: int | None, job_name: str | None
) -> None:
    run = SamplingRun(datasets, output, priority_band_value(priority), source_limit)
    model = resolve_model_config(MODEL, None)
    accelerator = MARIN_EVAL_HARDWARE.select(model, Platform.GPU, None)
    env = _job_env()
    with open_iris_client(cluster_name=EVALUATION_CONTROLLER_CLUSTER, workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(run_sampling, run),
            name=job_name or f"pivotrl-sample-{uuid.uuid4().hex[:8]}",
            resources=ResourceSpec(cpu=8, memory="32g", disk="64g"),
            # Weights load from object storage and the judge is self-served, so the job needs no forwarded secrets.
            environment=EnvironmentSpec(env_vars=env, secret_behavior=SecretBehavior.ISOLATE),
            constraints=[
                Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=accelerator.target_cluster)
            ],
            max_retries_failure=0,
            priority_band=run.priority_band,
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION),
        )
        click.echo(job.job_id)


def pass_rate_table(rates: list[CandidatePassRate]) -> pa.Table:
    """One row per candidate, with a ``passed_<metric>`` column for every grader metric."""
    metrics = sorted({name for rate in rates for name in rate.metric_passes})
    return pa.table(
        {
            "family": [rate.family for rate in rates],
            "doc_id": [rate.doc_id for rate in rates],
            "source_row": [rate.source_row for rate in rates],
            "scored": pa.array([rate.scored for rate in rates], pa.int32()),
            "passed": pa.array([rate.passed for rate in rates], pa.int32()),
            "unscored": pa.array([rate.unscored for rate in rates], pa.int32()),
            "pass_rate": pa.array([rate.pass_rate for rate in rates], pa.float64()),
            **{
                f"passed_{name}": pa.array([rate.metric_passes.get(name, 0) for rate in rates], pa.int32())
                for name in metrics
            },
        }
    )


@cli.command("pass-rates")
@click.option("--samples", required=True, help="Root of the per-corpus sampling archives.")
@click.option("--output", required=True, help="Directory for one pass_rates parquet per family.")
def pass_rates_command(samples: str, output: str) -> None:
    archives = sorted(str(path) for path in (StoragePath(samples) / "*" / PART_GLOB).glob())
    by_family: dict[str, list[CandidatePassRate]] = {}
    for archive in archives:
        rates = archive_pass_rates(archive)
        click.echo(f"{archive}: {len(rates)} candidates")
        for rate in rates:
            by_family.setdefault(rate.family, []).append(rate)
    for family, rates in sorted(by_family.items()):
        path = StoragePath(output) / f"{family}.parquet"
        with path.open("wb") as handle:
            pq.write_table(pass_rate_table(rates), handle)
        mixed = sum(0 < rate.passed < rate.scored for rate in rates)
        click.echo(f"{family}: {len(rates)} candidates, {mixed} with mixed results -> {path}")


if __name__ == "__main__":
    cli()
