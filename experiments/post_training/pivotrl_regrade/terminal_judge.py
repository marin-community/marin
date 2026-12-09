# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Judge the terminal replies that NeMo Gym's string step leaves undecided.

``regrade.py`` marks a terminal reply whose keystroke similarity is below 0.95 as awaiting the LLM equivalence judge.
This job serves the judge, sends each such reply with NeMo Gym's ``rubrics_v4`` prompt (one pass, as upstream's
``terminus_judge.yaml`` configures it) and writes one Parquet row per distinct reply of a candidate. A reply repeated
across a candidate's trials is judged once. Finished shards are skipped, so a resubmitted job resumes.

The judge decodes greedily with thinking off: the rubric already asks for its reasoning before the verdict.
"""

import asyncio
import io
import json
import logging
import uuid
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace

import click
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from evalrecords.rollout_results import ARCHIVE_SAMPLES_TABLE
from finestore.reader import ReadView
from iris.cli.connect import open_iris_client
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.eval_env import EVAL_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.serving_config import inference_config_for_model
from marin.inference.iris import remote_inference
from marin.inference.types import OpenAIEndpoint
from openai import AsyncOpenAI, BadRequestError
from rigging.config_discovery import find_project_root
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.evaluation.cli import resolve_model_config
from experiments.evaluation.curated import pinned_model
from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.launch import EVALUATION_CONTROLLER_CLUSTER
from experiments.post_training.pivotrl_regrade.regrade import AWAITS_JUDGE, NEMO_GYM, TERMINAL_FAMILY

logger = logging.getLogger(__name__)

JUDGE_MODEL = "qwen3.5-122b-a10b-fp8"
JUDGE_ACCELERATOR = "GB200x4"
JUDGE_REPLICAS = 2
"""The FP8 weights fit two GB200s, so one four-GPU node serves two replicas."""
JUDGE_SEQUENCES = 256
JUDGE_MAX_TOKENS = 1024
JUDGE_REQUEST_TIMEOUT = 1800.0
RUBRIC = NEMO_GYM / "rubrics_v4.txt"
EQUAL_LABEL = "[[A=B]]"
NOT_EQUAL_LABEL = "[[A!=B]]"
VERDICT_TAIL = 200
SHARD_PAIRS = 4000
SAMPLE_COLUMNS = ("doc_id", "trial_id", "extracted", "output")
REQUEST_REJECTED = "request_rejected"
"""The judge refused the request, for example a prompt longer than its context; upstream scores no verdict 0."""


@dataclass(frozen=True)
class JudgingRun:
    regrade: str
    samples: str
    candidates: str
    output: str
    priority_band: int
    limit: int | None


@dataclass(frozen=True)
class Pair:
    """One distinct reply of a candidate and the trials that gave it."""

    part: str
    doc_id: str
    source_row: str
    expected: str
    generated: str
    trial_ids: tuple[str, ...]


@dataclass(frozen=True)
class Judgment:
    part: str
    doc_id: str
    source_row: str
    trial_ids: list[str]
    verdict_label: str | None
    nemo_reward: float
    finish_reason: str
    prompt_tokens: int | None
    completion_tokens: int | None
    judge_text: str


def parse_verdict(text: str) -> str | None:
    """The verdict label in a judge reply, by ``terminus_judge``'s rule.

    The rubric puts the verdict last, so the rightmost label in the final 200 characters wins; otherwise the first
    label anywhere in the text.
    """
    tail = text[-VERDICT_TAIL:]
    equal, not_equal = tail.rfind(EQUAL_LABEL), tail.rfind(NOT_EQUAL_LABEL)
    if equal >= 0 or not_equal >= 0:
        return EQUAL_LABEL if equal > not_equal else NOT_EQUAL_LABEL
    equal, not_equal = text.find(EQUAL_LABEL), text.find(NOT_EQUAL_LABEL)
    if equal >= 0 and (not_equal < 0 or equal < not_equal):
        return EQUAL_LABEL
    if not_equal >= 0:
        return NOT_EQUAL_LABEL
    return None


def expected_answers(candidates: str) -> list[str]:
    """Each terminal candidate's expected reply, in file order."""
    fs, path = filesystem_for(candidates)
    with fs.open(path, "rb") as raw:
        lines = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(raw), encoding="utf-8")
        return [json.loads(line)["expected_answer"] for line in lines]


def awaiting_pairs(run: JudgingRun, part: str) -> list[Pair]:
    """The part's distinct undecided replies, in a stable order."""
    fs, path = filesystem_for(f"{run.regrade}/trials/{TERMINAL_FAMILY}/{part}.parquet")
    with fs.open(path, "rb") as source:
        trials = pq.read_table(source, filters=[("nemo_reason", "==", AWAITS_JUDGE)]).to_pylist()
    source_rows = {(row["doc_id"], row["trial_id"]): row["source_row"] for row in trials}
    expected = expected_answers(f"{run.candidates}/{TERMINAL_FAMILY}/{part}.jsonl.zst")
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    reader = ReadView(f"{run.samples}/{TERMINAL_FAMILY}/{part}")
    for row in reader.iter_rows(ARCHIVE_SAMPLES_TABLE, columns=list(SAMPLE_COLUMNS)):
        if (row["doc_id"], row["trial_id"]) not in source_rows:
            continue
        # The Terminus grader reads the extracted text, and the whole output when nothing was extracted.
        generated = row["extracted"] if row["extracted"] is not None else row["output"]
        grouped[(row["doc_id"], generated)].append(row["trial_id"])
    pairs = []
    for (doc_id, generated), trial_ids in sorted(grouped.items()):
        source_row = source_rows[(doc_id, trial_ids[0])]
        pairs.append(
            Pair(
                part=part,
                doc_id=doc_id,
                source_row=source_row,
                expected=expected[int(source_row.rsplit(":", 1)[1])],
                generated=generated,
                trial_ids=tuple(sorted(trial_ids)),
            )
        )
    assert sum(len(pair.trial_ids) for pair in pairs) == len(trials), (part, len(trials))
    return pairs


async def judge_pair(client: AsyncOpenAI, rubric: str, pair: Pair, limiter: asyncio.Semaphore) -> Judgment:
    prompt = rubric.format(expected_answer=pair.expected, generated_answer=pair.generated)
    text, finish_reason, prompt_tokens, completion_tokens = "", REQUEST_REJECTED, None, None
    async with limiter:
        try:
            response = await client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=JUDGE_MAX_TOKENS,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except BadRequestError as error:
            text = str(error)
        else:
            choice = response.choices[0]
            text, finish_reason = choice.message.content or "", choice.finish_reason
            assert response.usage is not None
            prompt_tokens, completion_tokens = response.usage.prompt_tokens, response.usage.completion_tokens
    label = None if finish_reason == REQUEST_REJECTED else parse_verdict(text)
    return Judgment(
        part=pair.part,
        doc_id=pair.doc_id,
        source_row=pair.source_row,
        trial_ids=list(pair.trial_ids),
        verdict_label=label,
        nemo_reward=1.0 if label == EQUAL_LABEL else 0.0,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        judge_text=text,
    )


async def judge_parts(run: JudgingRun, endpoint: OpenAIEndpoint) -> None:
    rubric = RUBRIC.read_text().strip()
    limiter = asyncio.Semaphore(JUDGE_SEQUENCES * JUDGE_REPLICAS)
    fs, root = filesystem_for(f"{run.samples}/{TERMINAL_FAMILY}")
    parts = sorted(entry.rstrip("/").rsplit("/", 1)[1] for entry in fs.ls(root, detail=False))
    out_fs, out_root = filesystem_for(f"{run.output}/judgments/{TERMINAL_FAMILY}")
    async with AsyncOpenAI(
        base_url=endpoint.base_url,
        api_key=endpoint.api_key or "local-judge",
        timeout=JUDGE_REQUEST_TIMEOUT,
        max_retries=5,
    ) as client:
        for part in parts:
            pairs = awaiting_pairs(run, part)
            if run.limit is not None:
                pairs = pairs[: run.limit]
            logger.info("%s: %d distinct replies over %d trials", part, len(pairs), sum(len(p.trial_ids) for p in pairs))
            out_fs.makedirs(f"{out_root}/{part}", exist_ok=True)
            for start in range(0, len(pairs), SHARD_PAIRS):
                shard = f"{out_root}/{part}/shard-{start // SHARD_PAIRS:05d}.parquet"
                if out_fs.exists(shard):
                    continue
                judgments = await asyncio.gather(
                    *(judge_pair(client, rubric, pair, limiter) for pair in pairs[start : start + SHARD_PAIRS])
                )
                with out_fs.open(shard, "wb") as sink:
                    pq.write_table(pa.Table.from_pylist([asdict(j) for j in judgments]), sink, compression="zstd")
                logger.info(
                    "%s shard %d: %d judged, %d equal, %d without a verdict, %d rejected",
                    part,
                    start // SHARD_PAIRS,
                    len(judgments),
                    sum(j.verdict_label == EQUAL_LABEL for j in judgments),
                    sum(j.verdict_label is None for j in judgments),
                    sum(j.finish_reason == REQUEST_REJECTED for j in judgments),
                )


def judge_model_config() -> ModelConfig:
    """The judge's catalog entry, resized from eight H100s to two replicas on one GB200 node."""
    judge = pinned_model(resolve_model_config(JUDGE_MODEL, None))
    return replace(
        judge,
        serve=replace(
            judge.serve, tensor_parallel_size=2, data_parallel_size=JUDGE_REPLICAS, max_num_seqs=JUDGE_SEQUENCES
        ),
    )


def run_judging(run: JudgingRun) -> None:
    """Serve the judge and judge every undecided terminal reply in this process."""
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    configure_coreweave_s3()
    judge = judge_model_config()
    env = env_vars_from_keys(EVAL_ENV_KEYS)
    env.pop("MARIN_PREFIX", None)
    config = inference_config_for_model(
        judge,
        MARIN_EVAL_HARDWARE.select(judge, Platform.GPU, JUDGE_ACCELERATOR),
        env_vars=env,
        priority=run.priority_band,
        api_model=JUDGE_MODEL,
    )
    # The evaluation broker passes a single-task server 64 requests at a time; the judge batches more than that.
    broker = config.broker
    assert broker is not None
    in_flight = JUDGE_SEQUENCES * JUDGE_REPLICAS
    config = replace(
        config,
        broker=replace(
            broker,
            worker=replace(broker.worker, max_in_flight=in_flight),
            proxy=replace(broker.proxy, max_pending_requests=max(broker.proxy.max_pending_requests, in_flight)),
        ),
    )
    with ExitStack() as stack:
        endpoint = stack.enter_context(remote_inference(config)).model.endpoint
        asyncio.run(judge_parts(run, endpoint))


@click.command()
@click.option("--regrade", required=True, help="Output root of regrade.py, holding the per-trial verdicts.")
@click.option("--samples", required=True, help="Root of the per-corpus sampling archives.")
@click.option("--candidates", required=True, help="Root of the prepared candidate files.")
@click.option("--output", required=True, help="Where the judgments go.")
@click.option("--priority", type=click.Choice(["production", "interactive", "batch"]), required=True)
@click.option("--limit", type=int, default=None, help="Judge only the first N distinct replies of each part.")
@click.option("--job-name", default=None)
def main(
    regrade: str, samples: str, candidates: str, output: str, priority: str, limit: int | None, job_name: str | None
) -> None:
    """Submit the judging job to the cluster that serves the judge."""
    run = JudgingRun(regrade, samples, candidates, output, priority_band_value(priority), limit)
    accelerator = MARIN_EVAL_HARDWARE.select(judge_model_config(), Platform.GPU, JUDGE_ACCELERATOR)
    env = env_vars_from_keys(EVAL_ENV_KEYS)
    env.pop("MARIN_PREFIX", None)
    with open_iris_client(cluster_name=EVALUATION_CONTROLLER_CLUSTER, workspace=find_project_root()) as client:
        job = client.submit(
            entrypoint=Entrypoint.from_callable(run_judging, run),
            name=job_name or f"pivotrl-terminal-judge-{uuid.uuid4().hex[:8]}",
            resources=ResourceSpec(cpu=8, memory="32g", disk="64g"),
            environment=EnvironmentSpec(env_vars=env),
            constraints=[
                Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=accelerator.target_cluster)
            ],
            container_profile=job_pb2.CONTAINER_PROFILE_PRIVILEGED,
            max_retries_failure=0,
            priority_band=run.priority_band,
            tags=job_pb2.JobTags(category=JobCategory.EVALUATION),
            description="Judge the Mochi PivotRL terminal replies below NeMo Gym's 0.95 string threshold with its "
            "rubrics_v4 equivalence prompt on the Qwen judge",
        )
        click.echo(job.job_id)


if __name__ == "__main__":
    main()
