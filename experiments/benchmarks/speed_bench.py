# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure DSpark speculative decoding on SPEED-Bench's qualitative split with NVIDIA AIPerf.

Serves one evaluation-catalog model twice, first as its catalog entry describes it without any draft and then with
the given DSpark draft, and sends every turn of all 880 SPEED-Bench samples to each server once. The speedup is the
ratio of the two arms' output token throughput as AIPerf measures it, at the same client concurrency. AIPerf counts
output tokens by tokenizing the streamed replies, so each arm also records vLLM's own count and the difference as a
cross-check. Acceptance length per category comes from vLLM's per-request speculative-decoding metrics through
``aiperf speed-bench-report``.
Run it as an Iris CPU job, as ``docs/recipes/offline-dspark.md`` shows; it starts each server as a child job. The
output directory receives each arm's AIPerf artifacts as the arm finishes, the settings a reused baseline must
match, the acceptance report, and ``summary.json``.

``prepare`` rebuilds the prompt file with the SPEED-Bench preparation script AIPerf vendors from NVIDIA, which fills
the dataset's placeholder rows from their pinned sources. One source, ``cais/hle``, is gated, so it needs a Hugging
Face login with access to that dataset, and the file stays in Marin storage.
"""

import csv
import hashlib
import json
import logging
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from evalrecords.records import InferenceMetrics
from huggingface_hub import HfApi
from iris.cluster.client.job_info import get_job_info
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.eval_env import EVAL_RUNTIME_ENV_KEYS, env_vars_from_keys
from marin.evaluation.hardware import AcceleratorChoice, Platform
from marin.evaluation.inference_metrics import InferenceMetricWindow
from marin.evaluation.model_config import ModelConfig
from marin.evaluation.serving_config import checkpoint_digest, inference_build_spec, inference_config_for_model
from marin.execution.fingerprint import canonical_json
from marin.inference.config import ResolvedModelLocator, SpeculativeMethod, SpeculativeServingConfig
from marin.inference.iris import remote_inference
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.fleet import MARIN_EVAL_HARDWARE
from experiments.evaluation.models import models
from experiments.evaluation.policy.plan import prepare_model

logger = logging.getLogger(__name__)

# The locked project AIPerf and its vendored preparation script run in; its uv.lock pins every dependency.
AIPERF_PROJECT = Path(__file__).parent / "aiperf"
# The nvidia/SPEED-Bench commit AIPerf 0.15's own loader pins.
SPEED_BENCH_REVISION = "fa4e669bee2a4393c56aa8ed05a7c667897f9590"
# One fixed home for the resolved split: ``mirror://`` does not copy between CoreWeave regions, and a 1.3 MB read
# from another region costs nothing next to serving.
SPEED_BENCH_DIR = "s3://marin-us-east-02a/marin/evaluation/datasets/speed-bench"
SPEED_BENCH_SHA256 = "d0356ec9d3fa3e7d6ac33edb707c28ef66a6540ed7a6047e2ea2726943ae5f25"
SPEED_BENCH_SAMPLES = 880
SPEED_BENCH_TURNS = 1138
# The fields of AIPerf's speed_bench_qualitative rows.
SPEED_BENCH_ROW_FIELDS = ("question_id", "category", "messages")
BASELINE_ARM = "no-draft"
DRAFT_ARM = "dspark"
# Written before either arm runs; --baseline-from checks a later run against it.
SETTINGS_FILE = "settings.json"
SERVER_METRICS_FILE = "server_metrics.json"
REPORT_FILE = "speed_bench_report.csv"
REPORT_MODEL_COLUMN = "Model"
REPORT_OVERALL_COLUMN = "Overall"
# The largest relative difference between AIPerf's and vLLM's output token counts that passes without a warning.
OUTPUT_TOKEN_TOLERANCE = 0.01
PER_REQUEST_SPEC_METRICS = "--per-request-spec-decode-metrics=summary"
# AIPerf sizes its process pool from the host's CPU count, not the job's CPU request; each process loads the
# tokenizer, so an uncapped pool on a large node exceeds the job's memory. Each worker drives many requests.
AIPERF_WORKERS = 4
AIPERF_RECORD_PROCESSORS = 2


@dataclass(frozen=True)
class Sampling:
    """Client-side request settings shared by both arms."""

    concurrency: int
    max_output_tokens: int
    temperature: float


@dataclass(frozen=True)
class ArmResult:
    """One arm's AIPerf artifacts and the server counters over its run."""

    artifacts: Path
    output_tokens_per_second: float
    output_tokens: int
    server: InferenceMetrics


def qualitative_path(sha256: str) -> str:
    """Return where the resolved qualitative split with this content hash is stored."""
    return f"{SPEED_BENCH_DIR}/qualitative-{sha256[:8]}.jsonl"


def _download_prompts(scratch: Path) -> Path:
    """Download the pinned prompt file into ``scratch`` and check its hash."""
    source = qualitative_path(SPEED_BENCH_SHA256)
    data = scratch / "qualitative.jsonl"
    StoragePath(source).download_to(str(data))
    if hashlib.sha256(data.read_bytes()).hexdigest() != SPEED_BENCH_SHA256:
        raise RuntimeError(f"{source} does not match sha256 {SPEED_BENCH_SHA256}")
    return data


def attempt_output(output: str, attempt_id: int) -> str:
    """Return the directory one Iris task attempt writes to: ``output`` itself first, then a sibling per retry."""
    return output if attempt_id == 0 else f"{output.rstrip('/')}-retry{attempt_id}"


def _split_ref(ref: str, what: str) -> tuple[str, str]:
    name, sep, pin = ref.rpartition("@")
    if not sep or not name or not pin:
        raise click.BadParameter(f"{what} must be NAME@PIN, got {ref!r}")
    return name, pin


def pinned_draft(ref: str) -> tuple[ResolvedModelLocator, dict]:
    """Locate the draft ``--draft`` names and return it with the fields a result records to identify it.

    A Hub revision (branch, tag or commit) is resolved once to the commit it names now, and the draft is served and
    recorded at that commit. An object-store draft's identity is free text and its path can be rewritten, so its
    record also holds a digest of the draft's files. Either way, a draft that changes later cannot share a record
    with an earlier one.
    """
    name, pin = _split_ref(ref, "--draft")
    if "://" in name:
        return ResolvedModelLocator(uri=name, identity=pin), {
            "draft": ref,
            "draft_checkpoint_digest": checkpoint_digest(name),
        }
    commit = HfApi().model_info(name, revision=pin).sha
    assert commit is not None, f"the Hub returned no commit for {ref}"
    pinned = f"{name}@{commit}"
    # The model cache pins and caches the repo at the commit in the URI.
    return ResolvedModelLocator(uri=pinned, identity=commit), {"draft": pinned, "draft_checkpoint_digest": None}


def without_draft(model: ModelConfig) -> ModelConfig:
    return replace(model, serve=replace(model.serve, speculative=None))


def with_draft(model: ModelConfig, draft: SpeculativeServingConfig) -> ModelConfig:
    """Return the catalog model served with ``draft`` and per-request speculative metrics."""
    serve = replace(
        model.serve,
        speculative=draft,
        vllm_extra_args=(*model.serve.vllm_extra_args, PER_REQUEST_SPEC_METRICS),
    )
    return replace(model, serve=serve)


def qualitative_jsonl(rows: list[dict]) -> str:
    """Return the resolved rows as AIPerf speed_bench_qualitative JSONL after checking the split is complete."""
    turns = sum(len(row["messages"]) for row in rows)
    if len(rows) != SPEED_BENCH_SAMPLES or turns != SPEED_BENCH_TURNS:
        raise ValueError(
            f"resolved {len(rows)} samples and {turns} turns, expected {SPEED_BENCH_SAMPLES} and {SPEED_BENCH_TURNS}"
        )
    return "".join(
        json.dumps({field: row[field] for field in SPEED_BENCH_ROW_FIELDS}, ensure_ascii=False) + "\n" for row in rows
    )


def _in_aiperf_environment(*command: str) -> list[str]:
    """Run ``command`` in a fresh environment installed exactly from the AIPerf project's lock, hashes checked."""
    return ["uv", "run", "--project", str(AIPERF_PROJECT), "--frozen", "--isolated", *command]


def aiperf_lock_digest() -> str:
    return "sha256:" + hashlib.sha256((AIPERF_PROJECT / "uv.lock").read_bytes()).hexdigest()


def _aiperf(*args: str) -> None:
    subprocess.run(_in_aiperf_environment("aiperf", *args), check=True)


def _profile(
    server_url: str, served_model: str, tokenizer: tuple[str, str | None], data: Path, sampling: Sampling, out: Path
) -> None:
    name, revision = tokenizer
    _aiperf(
        "profile",
        "--model",
        served_model,
        "--tokenizer",
        name,
        *(("--tokenizer-revision", revision) if revision else ()),
        "--endpoint-type",
        "chat",
        "--streaming",
        "--url",
        server_url,
        "--custom-dataset-type",
        "speed_bench_qualitative",
        "--input-file",
        str(data),
        # One session per sample sends every turn exactly once, each follow-up carrying the live reply. A turn cut
        # off at --osl would otherwise end its conversation, so the two arms could send different turns.
        "--num-conversations",
        str(SPEED_BENCH_SAMPLES),
        "--no-end-conversation-on-truncation",
        "--concurrency",
        str(sampling.concurrency),
        "--workers-max",
        str(AIPERF_WORKERS),
        "--record-processors",
        str(AIPERF_RECORD_PROCESSORS),
        "--osl",
        str(sampling.max_output_tokens),
        "--extra-inputs",
        f"temperature:{sampling.temperature}",
        "top_p:1.0",
        "top_k:-1",
        "--export-level",
        "records",
        "--no-gpu-telemetry",
        "--ui-type",
        "none",
        "--output-artifact-dir",
        str(out),
    )


def _arm_result(out: Path, server: InferenceMetrics) -> ArmResult:
    """Read AIPerf's output token throughput and count for the arm in ``out`` after checking every turn completed."""
    summary = json.loads((out / "profile_export_aiperf.json").read_text())
    completed = summary["request_count"]["avg"]
    if completed != SPEED_BENCH_TURNS:
        raise RuntimeError(f"{out.name} completed {completed} requests, expected {SPEED_BENCH_TURNS}")
    return ArmResult(
        artifacts=out,
        output_tokens_per_second=summary["output_token_throughput"]["avg"],
        # Output and reasoning tokens; the throughput above divides this count by AIPerf's benchmark duration.
        output_tokens=int(summary["total_osl"]["avg"]),
        server=server,
    )


def output_token_check(arm: str, aiperf_tokens: int, vllm_tokens: int) -> dict:
    """Compare AIPerf's output token count for ``arm`` with vLLM's, warning when they differ by more than the tolerance.

    AIPerf counts tokens by tokenizing the streamed text, which need not give back the tokens vLLM generated; a
    difference in either arm moves the speedup by at most the ratio of the two arms' ``1 + relative_difference``.
    """
    relative_difference = aiperf_tokens / vllm_tokens - 1
    if abs(relative_difference) > OUTPUT_TOKEN_TOLERANCE:
        logger.warning(
            "AIPerf counted %d output tokens in the %s arm and vLLM generated %d (%+.2f%%); the speedup relies on "
            "AIPerf's count",
            aiperf_tokens,
            arm,
            vllm_tokens,
            100 * relative_difference,
        )
    return {"aiperf": aiperf_tokens, "vllm": vllm_tokens, "relative_difference": relative_difference}


def prompt_categories(data: Path) -> frozenset[str]:
    """Return the categories of the samples in the prompt file."""
    with data.open() as rows:
        return frozenset(json.loads(row)["category"] for row in rows)


def category_accept_lengths(report: Path, categories: frozenset[str]) -> dict[str, float]:
    """Return acceptance length per category and ``Overall`` from AIPerf's SPEED-Bench report CSV.

    ``Overall`` averages only the categories present, so a report missing any of ``categories`` fails rather than
    publish an average over fewer of them.
    """
    with report.open(newline="") as rows:
        (row,) = csv.DictReader(rows)
    lengths = {column: float(value) for column, value in row.items() if column != REPORT_MODEL_COLUMN}
    reported = lengths.keys() - {REPORT_OVERALL_COLUMN}
    if reported != categories or REPORT_OVERALL_COLUMN not in lengths:
        raise RuntimeError(
            f"{report.name} reports categories {sorted(reported)}, expected all of {sorted(categories)} "
            f"and {REPORT_OVERALL_COLUMN}"
        )
    return lengths


def _accept_lengths(out: Path, categories: frozenset[str]) -> dict[str, float]:
    """Build AIPerf's SPEED-Bench report from the per-request records of ``out`` and read it."""
    report = out / REPORT_FILE
    # Records carry each request's category; the server counters AIPerf's auto source can fall back to do not, and
    # give one value for the whole run.
    _aiperf("speed-bench-report", str(out), "--source", "records", "--format", "csv", "--output", str(report))
    return category_accept_lengths(report, categories)


def _run_arm(
    name: str,
    model: ModelConfig,
    accelerator: AcceleratorChoice,
    priority: int,
    data: Path,
    sampling: Sampling,
    scratch: Path,
    destination: StoragePath,
) -> ArmResult:
    """Serve ``model``, profile it, and store the arm under ``destination`` before checking its request count."""
    out = scratch / name
    config = inference_config_for_model(
        model,
        accelerator,
        env_vars=env_vars_from_keys(EVAL_RUNTIME_ENV_KEYS),
        priority=priority,
        api_model=name,
    )
    # A direct server exposes vLLM's own endpoint, so AIPerf sees its streamed fields and /metrics unchanged.
    config = replace(config, broker=None)
    logger.info("Serving %s on %s for the %s arm", model.name, accelerator.label, name)
    with remote_inference(config) as session:
        session.wait_until_ready()
        endpoint = session.model.endpoint
        window = InferenceMetricWindow.start(session, speculative=model.serve.speculative is not None)
        _profile(
            endpoint.base_url.removesuffix("/v1"),
            endpoint.model,
            (model.tokenizer or model.location, model.effective_tokenizer_revision),
            data,
            sampling,
            out,
        )
        server = window.finish()
    (out / SERVER_METRICS_FILE).write_text(server.model_dump_json(indent=2) + "\n")
    (destination / name).upload_from(str(out), recursive=True)
    return _arm_result(out, server)


def _json_value(value: dict) -> dict:
    return json.loads(json.dumps(value))


def resolved_target(model: ModelConfig) -> tuple[ModelConfig, str | None]:
    """Pin the target's Hub revisions and resolve its serving settings, with a digest of an object-store checkpoint.

    A catalog entry without a revision follows its Hub branch, and an object-store path can be rewritten, so the
    catalog name alone does not identify the checkpoint a server loads.
    """
    resolved = prepare_model(model)
    return resolved, checkpoint_digest(resolved.location) if "://" in resolved.location else None


def baseline_settings(
    model_name: str,
    baseline: ModelConfig,
    checkpoint: str | None,
    *,
    accelerator: str,
    sampling: Sampling,
    inference_build: dict,
) -> dict:
    """Everything a reused no-draft arm must share with this run, round-tripped through JSON so it compares equal
    to an earlier run's settings.json."""
    return _json_value(
        {
            "model": model_name,
            # The resolved no-draft model and its checkpoint digest, so a new revision, rewritten checkpoint,
            # tokenizer or serving setting under the same catalog name refuses an earlier baseline.
            "baseline_model": json.loads(canonical_json(baseline)),
            "checkpoint_digest": checkpoint,
            "prompts_sha256": SPEED_BENCH_SHA256,
            "accelerator": accelerator,
            "sampling": asdict(sampling),
            # The AIPerf environment, which counts output tokens, as the lock that installs it.
            "aiperf_lock": aiperf_lock_digest(),
            "inference_build": inference_build,
        }
    )


def reuse_baseline(source: StoragePath, settings: dict, scratch: Path) -> ArmResult:
    """Copy the no-draft arm of an earlier run in ``source`` after checking every baseline setting matches."""
    earlier = json.loads((source / SETTINGS_FILE).read_text())
    mismatched = [key for key, value in settings.items() if earlier.get(key) != value]
    if mismatched:
        raise click.BadParameter(f"{source} ran with different {', '.join(mismatched)}", param_hint="--baseline-from")
    scratch.mkdir(parents=True, exist_ok=True)
    (source / BASELINE_ARM).download_to(str(scratch), recursive=True)
    out = scratch / BASELINE_ARM
    server = InferenceMetrics.model_validate_json((out / SERVER_METRICS_FILE).read_text())
    return _arm_result(out, server)


@click.group()
def cli() -> None:
    """Measure DSpark drafts on SPEED-Bench."""


@cli.command()
def prepare() -> None:
    """Resolve the qualitative split and store it under its content hash."""

    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    with TemporaryDirectory(prefix="speed-bench-prepare-") as directory:
        subprocess.run(
            _in_aiperf_environment(
                "python",
                "-m",
                "aiperf.dataset.loader.vendor.speed_bench_prepare",
                "--config",
                "qualitative",
                "--dataset-revision",
                SPEED_BENCH_REVISION,
                "--format",
                "raw",
                "--output-dir",
                directory,
            ),
            check=True,
        )
        with (Path(directory) / "qualitative.jsonl").open() as lines:
            text = qualitative_jsonl([json.loads(line) for line in lines])
    digest = hashlib.sha256(text.encode()).hexdigest()
    destination = StoragePath(qualitative_path(digest))
    if not destination.exists():
        destination.write_text(text)
    click.echo(f"{destination} sha256:{digest}")


@cli.command()
@click.option("--model", "model_name", required=True, help="Evaluation-catalog model name.")
@click.option(
    "--draft",
    "draft_ref",
    required=True,
    help=(
        "DSpark draft as OBJECT_STORE_URI@SOURCE_IDENTITY or Hugging Face NAMESPACE/REPO@REVISION, "
        "which is resolved to its commit."
    ),
)
@click.option("--num-speculative-tokens", type=click.IntRange(min=1), required=True)
@click.option(
    "--output",
    required=True,
    help="Object-store directory for the results; must not exist. An Iris retry writes to OUTPUT-retryN instead.",
)
@click.option("--priority", default="batch", show_default=True, help="Iris priority band for the servers.")
@click.option("--concurrency", type=click.IntRange(min=1), default=32, show_default=True)
@click.option("--max-output-tokens", type=click.IntRange(min=1), default=16384, show_default=True)
@click.option("--temperature", type=float, default=1.0, show_default=True)
@click.option(
    "--baseline-from",
    help="Output directory of an earlier run with the same model and settings; its no-draft arm is reused.",
)
def run(
    model_name: str,
    draft_ref: str,
    num_speculative_tokens: int,
    output: str,
    priority: str,
    concurrency: int,
    max_output_tokens: int,
    temperature: float,
    baseline_from: str | None,
) -> None:
    """Run SPEED-Bench against a catalog model with and without a DSpark draft."""

    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    # A retried attempt finds the earlier attempt's partial results at --output, which are never overwritten.
    job = get_job_info()
    output = attempt_output(output, job.attempt_id if job else 0)
    destination = StoragePath(output)
    logger.info("Writing results to %s", output)
    if destination.exists():
        raise click.UsageError(f"{output} exists; results are never overwritten")
    catalog = models()
    if model_name not in catalog:
        raise click.BadParameter(f"{model_name!r} is not in the evaluation catalog", param_hint="--model")
    # A catalog entry may ship with its own draft; the baseline arm serves the target alone. Both arms serve the
    # target as resolved here, so they load the same checkpoint and a reused baseline is checked against it.
    baseline, checkpoint = resolved_target(without_draft(catalog[model_name]))
    draft, draft_record = pinned_draft(draft_ref)
    drafted = with_draft(
        baseline,
        SpeculativeServingConfig(
            method=SpeculativeMethod.DSPARK,
            model=draft,
            num_speculative_tokens=num_speculative_tokens,
        ),
    )
    # Speculative serving needs GPUs; both arms take the same slice so their throughputs compare.
    accelerator = MARIN_EVAL_HARDWARE.select(drafted, Platform.GPU, None)
    band = priority_band_value(priority)
    sampling = Sampling(concurrency, max_output_tokens, temperature)
    settings = baseline_settings(
        model_name,
        baseline,
        checkpoint,
        accelerator=accelerator.label,
        sampling=sampling,
        inference_build=inference_build_spec(drafted.serve, Platform.GPU),
    )

    with TemporaryDirectory(prefix="speed-bench-") as directory:
        scratch = Path(directory)
        data = _download_prompts(scratch)
        arms = scratch / "arms"
        # Each arm is stored as soon as it finishes, so a failed draft arm leaves a baseline --baseline-from reuses.
        (destination / SETTINGS_FILE).write_text(json.dumps(settings, indent=2) + "\n")
        if baseline_from is None:
            baseline_result = _run_arm(BASELINE_ARM, baseline, accelerator, band, data, sampling, arms, destination)
        else:
            baseline_result = reuse_baseline(StoragePath(baseline_from), settings, arms)
            (destination / BASELINE_ARM).upload_from(str(baseline_result.artifacts), recursive=True)
        results = {
            BASELINE_ARM: baseline_result,
            DRAFT_ARM: _run_arm(DRAFT_ARM, drafted, accelerator, band, data, sampling, arms, destination),
        }
        throughput = {arm: result.output_tokens_per_second for arm, result in results.items()}
        spec = results[DRAFT_ARM].server.speculative_decoding
        assert spec is not None
        summary = {
            **settings,
            **draft_record,
            "num_speculative_tokens": num_speculative_tokens,
            "baseline_from": baseline_from,
            "output_tokens_per_second": throughput,
            "speedup": throughput[DRAFT_ARM] / throughput[BASELINE_ARM],
            "output_tokens": {
                arm: output_token_check(arm, result.output_tokens, result.server.generation_tokens)
                for arm, result in results.items()
            },
            "server_mean_acceptance_length": spec.mean_acceptance_length,
            "accept_length": _accept_lengths(results[DRAFT_ARM].artifacts, prompt_categories(data)),
        }
        (destination / DRAFT_ARM / REPORT_FILE).write_text((results[DRAFT_ARM].artifacts / REPORT_FILE).read_text())
        (destination / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli()
