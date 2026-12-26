# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render and verify code-backed public evaluation documentation under ``docs/evaluations/``.

Markdown files combine human-authored prose with managed generated blocks
(``<!-- BEGIN GENERATED: <id> -->`` ... ``<!-- END GENERATED: <id> -->``) and optional YAML
frontmatter declaring ``code_anchors`` (Python ``module:symbol`` or repo-relative paths, with
optional SHA-256 source digests), ``internal_evidence`` (private EvalDash/Echo links stripped by
MkDocs), and, for benchmark family docs, the ``benchmarks`` they cover.
"""

import functools
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evalrecords.policy_release import release_tag
from evalrecords.policy_runs import agent_token_budgets, reply_token_budget
from evalrecords.records import EvaluationSelection
from evalrecords.rollout_results import LENGTH_STOP_REASON, TIMEOUT_STOP_REASON
from marin.evaluation.model_config import ModelConfig, ServeBackend, prompt_format
from marin.evaluation.task_worker import (
    DEFAULT_MAX_ATTEMPTS,
    EPISODE_HARNESS_REVISIONS,
    MODEL_REQUEST_RETRIES,
    OUTAGE_WAIT,
    RETRY_WAIT,
    WORKER_TIMEOUT,
)
from marin.rollouts.evaluation import (
    CHAT_OPERATIONS,
    EVALUATION_EXECUTION_REVISION,
    JUDGE_GRADING_MARGIN,
    REPEATED_ERROR_ATTEMPTS,
    RETRYABLE_ERRORS,
    served_chat_template_kwargs,
)
from taskcompendium.evaluation.corpus import ItemBuilder
from taskcompendium.evaluation.spec import AgentEpisode, EvaluationProtocol, PiAgent, TrialAggregation
from taskcompendium.pipeline.models import Converter

from experiments.evaluation.benchmarks.harbor import (
    ATTEMPT_TIMEOUT,
    MAX_OUTPUT_TOKENS,
    MODEL_TURN_TIMEOUT,
    NODE_VERSION,
    PI_MAX_OUTPUT_TOKENS,
    PI_PACKAGE,
    HarborConversion,
    PackageChange,
    PackageCopy,
    PackageEdit,
)
from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.curated import selection_dataset
from experiments.evaluation.models import model_catalog_paths, models
from experiments.evaluation.policy.doc_anchors import (
    DEFAULT_REF,
    DEFAULT_REPO_URL,
    CodeAnchor,
    callable_anchor,
    code_link,
    parse_anchors,
    parse_frontmatter,
    render_frontmatter,
    resolve_anchor,
    rewrite_repo_blob_ref,
    serialize_anchor,
    split_frontmatter,
    symbol_link,
)
from experiments.evaluation.policy.doc_lint import (
    EvidenceViolation,
    check_evidence,
)
from experiments.evaluation.policy.plan import evaluation_context_window
from experiments.evaluation.policy.schema import ComplianceThresholds, Policy
from experiments.evaluation.policy.versions import POLICIES
from experiments.post_training.task_curation.pipeline import (
    HarborArchiveSource,
    HarborHubSource,
    HarborRepoSource,
    HfSource,
    RecipeSource,
    UrlSource,
)

DEFAULT_DOCS_RELPATH = Path("docs/evaluations")
MODELS_SUBDIR = "models"
BENCHMARKS_SUBDIR = "benchmarks"
POLICIES_SUBDIR = "policies"
_BLOCK_RE = re.compile(
    r"(?P<begin><!-- BEGIN GENERATED: (?P<id>[^\s>]+) -->\n)(?P<body>.*?)(?P<end><!-- END GENERATED: (?P=id) -->)",
    re.DOTALL,
)
_HARNESS_TARGETS: Mapping[str, str] = {
    "shell": "rolloutengine.harness.shell:ShellHarness",
    "conversational-tool-use": "rolloutengine.harness.conversational:ConversationalToolUseHarness",
    "terminus-2": "rolloutengine.agents.terminus.agent:terminus_harness",
    "pi": "rolloutengine.agents.pi.agent:pi_harness",
    "opencode": "rolloutengine.agents.opencode.agent:opencode_harness",
    "mini-swe-agent": "rolloutengine.agents.mini_swe.agent:mini_swe_harness",
}


@dataclass(frozen=True)
class DocCheckResult:
    """Verification outcome for one documentation file or policy coverage check."""

    path: Path
    stale_blocks: tuple[str, ...] = ()
    anchor_errors: tuple[str, ...] = ()
    evidence_errors: tuple[EvidenceViolation, ...] = ()
    coverage_errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.stale_blocks and not self.anchor_errors and not self.evidence_errors and not self.coverage_errors


def _cell(value: object) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def _md_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(col) for col in row) + " |")
    return "\n".join(lines)


def _fmt_int(value: int | None) -> str:
    return "-" if value is None else f"{value:,}"


def _fmt_int_range(values: list[int], fallback: str) -> str:
    if not values:
        return fallback
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,}-{high:,}"


def _fmt_seconds(value: float | None) -> str:
    if value is None:
        return "none"
    seconds = int(value) if float(value).is_integer() else value
    if isinstance(seconds, int) and seconds >= 3600 and seconds % 3600 == 0:
        return f"{seconds:,} s ({seconds // 3600} h)"
    if isinstance(seconds, int) and seconds >= 60 and seconds % 60 == 0:
        return f"{seconds:,} s ({seconds // 60} min)"
    return f"{seconds:,} s" if isinstance(seconds, int) else f"{seconds} s"


def _hf_link(repo: str, revision: str | None) -> str:
    if "://" in repo:
        return f"object-store checkpoint (`{revision[:12]}`)" if revision else "object-store checkpoint"
    if revision is None:
        return f"[`{repo}`](https://huggingface.co/{repo})"
    return (
        f"[`{repo}`](https://huggingface.co/{repo}) @ [`{revision[:12]}`](https://huggingface.co/{repo}/tree/{revision})"
    )


def _hf_dataset_link(repo: str, revision: str) -> str:
    return (
        f"[`{repo}`](https://huggingface.co/datasets/{repo}) @ "
        f"[`{revision[:12]}`](https://huggingface.co/datasets/{repo}/tree/{revision})"
    )


def _format_hf_source(repo: str, revision: str, files: tuple[str, ...]) -> tuple[str, str]:
    shown = ", ".join(f"`{filename}`" for filename in files[:3])
    if len(files) > 3:
        shown += f" (+{len(files) - 3} more)"
    return "Hugging Face dataset", f"{_hf_dataset_link(repo, revision)} ({shown})"


def _format_source(source: RecipeSource) -> tuple[str, str]:
    """Return ``(kind, human_description_with_links)`` for a curation source."""
    if isinstance(source, HfSource):
        return _format_hf_source(source.repo, source.revision, source.files)
    if isinstance(source, UrlSource):
        return "Pinned URL", f"[{source.filename}]({source.url}) (sha256 `{source.sha256[:12]}`)"
    if isinstance(source, HarborRepoSource):
        suffix = f" under `{source.root}`" if source.root else ""
        return "Harbor HF packages", f"{_hf_dataset_link(source.repo, source.revision)}{suffix}"
    if isinstance(source, HarborArchiveSource):
        parts = [f"[archive]({source.url}) (sha256 `{source.sha256[:12]}`)"]
        if source.root:
            parts.append(f"root `{source.root}`")
        if source.packages is not None:
            parts.append(f"{len(source.packages)} pinned packages")
        return "Harbor archive", ", ".join(parts)
    if isinstance(source, HarborHubSource):
        return "Harbor Hub", f"[`{source.name}`]({source.url}) (`{source.revision[:19]}`)"
    return type(source).__name__, f"`{source}`"


def _thinking_summary(kwargs: Mapping[str, object]) -> str:
    if "enable_thinking" in kwargs:
        return "on" if kwargs["enable_thinking"] else "off"
    return ", ".join(f"`{key}={value}`" for key, value in kwargs.items()) or "model default"


def _harbor_conversion_details(convert: Converter) -> tuple[HarborConversion | None, tuple[PackageChange, ...]]:
    edits: tuple[PackageChange, ...] = ()
    current: object = convert
    while isinstance(current, functools.partial):
        if "edits" in current.keywords:
            edits = tuple(current.keywords["edits"])
        current = current.func
    if isinstance(current, HarborConversion):
        return current, edits
    return None, ()


def _benchmark_family_map(docs_dir: Path) -> dict[str, Path]:
    """Map each canonical benchmark name to the benchmark family doc that declares it in frontmatter."""
    benchmarks_dir = docs_dir / BENCHMARKS_SUBDIR
    if not benchmarks_dir.is_dir():
        return {}
    mapping: dict[str, Path] = {}
    for path in sorted(benchmarks_dir.glob("*.md")):
        if path.name == "index.md":
            continue
        frontmatter, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
        for name in frontmatter.get("benchmarks") or ():
            if name in mapping:
                raise ValueError(f"benchmark {name!r} declared in both {mapping[name].name} and {path.name}")
            mapping[str(name)] = path
    return mapping


def _model_window_str(model: ModelConfig) -> str:
    return _fmt_int(model.serve.max_model_len) if model.serve.max_model_len is not None else "native"


# ---------------------------------------------------------------------------
# Runtime block renderers
# ---------------------------------------------------------------------------


def render_runtime_retries(root: Path, ref: str) -> str:
    retryable_names = ", ".join(f"`{exc.__name__}`" for exc in RETRYABLE_ERRORS)
    rows = [
        (
            "Model request transport retries",
            f"`{MODEL_REQUEST_RETRIES}`",
            symbol_link("marin.evaluation.task_worker:MODEL_REQUEST_RETRIES", root, ref),
        ),
        (
            "Worker resume attempts (default)",
            f"`{DEFAULT_MAX_ATTEMPTS}`",
            symbol_link("marin.evaluation.task_worker:DEFAULT_MAX_ATTEMPTS", root, ref),
        ),
        (
            "Wait between retry passes (normal / outage)",
            f"{_fmt_seconds(RETRY_WAIT)} / {_fmt_seconds(OUTAGE_WAIT)}",
            symbol_link("marin.evaluation.task_worker:RETRY_WAIT", root, ref)
            + ", "
            + symbol_link("marin.evaluation.task_worker:OUTAGE_WAIT", root, ref),
        ),
        (
            "Iris worker lifetime",
            _fmt_seconds(WORKER_TIMEOUT),
            symbol_link("marin.evaluation.task_worker:WORKER_TIMEOUT", root, ref),
        ),
        (
            "Known retryable infrastructure errors",
            retryable_names,
            symbol_link("marin.rollouts.evaluation:RETRYABLE_ERRORS", root, ref),
        ),
        (
            "Repeated unexpected-error stop threshold",
            f"`{REPEATED_ERROR_ATTEMPTS}`",
            symbol_link("marin.rollouts.evaluation:REPEATED_ERROR_ATTEMPTS", root, ref),
        ),
        (
            "Judge grading timeout margin",
            _fmt_seconds(JUDGE_GRADING_MARGIN),
            symbol_link("marin.rollouts.evaluation:JUDGE_GRADING_MARGIN", root, ref),
        ),
        (
            "Agent episode default model-turn timeout",
            _fmt_seconds(MODEL_TURN_TIMEOUT),
            symbol_link("experiments.evaluation.benchmarks.harbor:MODEL_TURN_TIMEOUT", root, ref),
        ),
        (
            "Agent episode default attempt backstop",
            _fmt_seconds(ATTEMPT_TIMEOUT),
            symbol_link("experiments.evaluation.benchmarks.harbor:ATTEMPT_TIMEOUT", root, ref),
        ),
        (
            "Agent episode default reply cap (non-Pi / Pi)",
            f"{_fmt_int(MAX_OUTPUT_TOKENS)} / {_fmt_int(PI_MAX_OUTPUT_TOKENS)} tokens",
            symbol_link("experiments.evaluation.benchmarks.harbor:MAX_OUTPUT_TOKENS", root, ref)
            + ", "
            + symbol_link("experiments.evaluation.benchmarks.harbor:PI_MAX_OUTPUT_TOKENS", root, ref),
        ),
    ]
    return _md_table(("Setting", "Value", "Source"), rows)


def render_runtime_harnesses(root: Path, ref: str) -> str:
    missing = set(EPISODE_HARNESS_REVISIONS) - set(_HARNESS_TARGETS)
    if missing:
        raise KeyError(f"missing harness implementation anchor target(s) in _HARNESS_TARGETS: {sorted(missing)}")
    rows = [
        (f"`{kind}`", f"`{revision}`", symbol_link(_HARNESS_TARGETS[kind], root, ref))
        for kind, revision in EPISODE_HARNESS_REVISIONS.items()
    ]
    table = _md_table(("Harness", "Marin harness revision", "Implementation"), rows)
    pi_link = symbol_link("experiments.evaluation.benchmarks.harbor:PI_PACKAGE", root, ref)
    node_link = symbol_link("experiments.evaluation.benchmarks.harbor:NODE_VERSION", root, ref)
    rev_link = symbol_link("marin.evaluation.task_worker:EPISODE_HARNESS_REVISIONS", root, ref)
    footer = (
        f"\n\nThese are Marin's internal harness revision pins (declared in {rev_link}, bumped when Marin's harness "
        "prompts, parsing, or options change to isolate run identities)—not upstream agent package versions. "
        f"Pi episodes install `{PI_PACKAGE}` ({pi_link}) on Node.js `{NODE_VERSION}` ({node_link}), with the package "
        "version pinned per benchmark protocol."
    )
    return table + footer


def render_runtime_thresholds(root: Path, ref: str) -> str:
    defaults = ComplianceThresholds()
    thresholds_link = symbol_link("experiments.evaluation.policy.schema:ComplianceThresholds", root, ref)
    length_pct = f"{defaults.max_length_stop_fraction * 100:g}%"
    timeout_pct = f"{defaults.max_timeout_stop_fraction * 100:g}%"
    scored_pct = f"{defaults.min_scored_fraction * 100:g}%"
    chat_infra_pct = f"{defaults.max_chat_infra_failure_fraction * 100:g}%"
    agent_infra_pct = f"{defaults.max_agent_infra_failure_fraction * 100:g}%"
    rows = [
        (
            "Reply-cap hit rate",
            f"`> {length_pct}`",
            f"Flags compliant runs where more than {length_pct} of scored attempts ended at "
            f'`stop_reason="{LENGTH_STOP_REASON}"`.',
            thresholds_link,
        ),
        (
            "Turn-timeout hit rate",
            f"`> {timeout_pct}`",
            f"Flags compliant runs where more than {timeout_pct} of scored attempts ended at "
            f'`stop_reason="{TIMEOUT_STOP_REASON}"`.',
            thresholds_link,
        ),
        (
            "Scored-attempt coverage",
            f"`< {scored_pct}`",
            f"Flags compliant runs where fewer than {scored_pct} of selected attempts finished with a scored outcome.",
            thresholds_link,
        ),
        (
            "Chat infra-error limit",
            f"`> {chat_infra_pct}`",
            f"Fails non-agent compliance (and prevents partial sealing) when more than {chat_infra_pct} of attempted "
            "trials remain in `infra_error` after final retries; any accepted partial run carries a coverage warning.",
            thresholds_link,
        ),
        (
            "Agent infra-error limit",
            f"`> {agent_infra_pct}`",
            f"Fails agent compliance (and prevents partial sealing) when more than {agent_infra_pct} of attempted "
            "trials remain in `infra_error` after final retries; any accepted partial run carries a coverage warning.",
            thresholds_link,
        ),
        (
            "Repeated unexpected errors",
            f"`{REPEATED_ERROR_ATTEMPTS}` attempts",
            f"Stops a worker pass early when its first {REPEATED_ERROR_ATTEMPTS} attempts (or all attempts of a "
            "smaller pass of at least 2) repeat the same unexpected exception in the same operation.",
            symbol_link("marin.rollouts.evaluation:REPEATED_ERROR_ATTEMPTS", root, ref),
        ),
    ]
    return _md_table(("Threshold", "Default", "When it fires", "Source"), rows)


def render_runtime_entrypoints(root: Path, ref: str) -> str:
    rows = [
        (
            "Evaluation runner",
            f"Streams corpora through `RolloutEngine`, enforces outcome/retry semantics, and persists FineStore "
            f"attempts (execution revision `{EVALUATION_EXECUTION_REVISION}`).",
            symbol_link("marin.rollouts.evaluation:run_evaluation", root, ref)
            + ", "
            + symbol_link("marin.rollouts.evaluation:EVALUATION_EXECUTION_REVISION", root, ref),
        ),
        (
            "Worker retry loop",
            "Runs resume passes over infrastructure failures with normal/outage backoff and builds agent harnesses.",
            symbol_link("marin.evaluation.task_worker:execute_with_retries", root, ref),
        ),
        (
            "Judge deadline allocation",
            "Extends `verifier_timeout` and `attempt_timeout` to cover each judged task's transport budget plus margin.",
            symbol_link("marin.rollouts.evaluation:grading_limits", root, ref),
        ),
        (
            "Context window resolution",
            "Resolves the effective context window across model, benchmark protocol, and agent input limits.",
            symbol_link("experiments.evaluation.policy.plan:evaluation_context_window", root, ref),
        ),
        (
            "Compliance verifier",
            "Scores a run archive and checks clean checkout, identity, served window, coverage, and warning thresholds.",
            symbol_link("experiments.evaluation.policy.verify:check_record", root, ref),
        ),
        (
            "Score aggregation",
            "Reduces declared metrics over the latest finished attempt per logical trial.",
            symbol_link("evalrecords.rollout_results:score_curated_record", root, ref),
        ),
        (
            "Release publisher",
            "Pushes the annotated `eval-policy-<version>` git tag with embedded manifest SHA-256 and writes the "
            "immutable release manifest.",
            symbol_link("experiments.evaluation.policy.release:publish", root, ref),
        ),
    ]
    return _md_table(("Component", "Role", "Code"), rows)


# ---------------------------------------------------------------------------
# Baseline model block renderers
# ---------------------------------------------------------------------------


def _vllm_summary(model: ModelConfig) -> str:
    serve = model.serve
    if serve.backend is not ServeBackend.VLLM:
        return f"`{serve.backend.value}`"
    if serve.vllm_source is None:
        return "Marin vLLM fork (default)"
    parts = [f"`{serve.vllm_source.value}`"]
    if serve.vllm_version:
        parts.append(f"`{serve.vllm_version}`")
    if serve.vllm_nightly is not None:
        parts.append(f"nightly `{serve.vllm_nightly.commit[:12]}` ({serve.vllm_nightly.torch_backend})")
    if serve.vllm_plugin_requirements:
        parts.append("plugins: " + ", ".join(f"`{plugin}`" for plugin in serve.vllm_plugin_requirements))
    return " ".join(parts)


def _hardware_summary(model: ModelConfig) -> str:
    hint = model.resource_hint
    parts: list[str] = []
    if hint.gpu:
        parts.append(", ".join(f"{count}x {gpu}" for gpu, count in hint.gpu.items()))
    elif hint.hbm_gb is not None:
        parts.append(f"{hint.hbm_gb} GB HBM (TPU/GPU)")
    serve = model.serve
    parallelism_parts: list[str] = []
    if serve.tensor_parallel_size is not None:
        parallelism_parts.append(f"TP{serve.tensor_parallel_size}")
    if serve.pipeline_parallel_size > 1:
        parallelism_parts.append(f"PP{serve.pipeline_parallel_size}")
    if serve.data_parallel_size is not None and serve.data_parallel_size > 1:
        parallelism_parts.append(f"DP{serve.data_parallel_size}")
    if serve.instances > 1:
        parallelism_parts.append(f"{serve.instances} instances")
    if parallelism_parts:
        parts.append("/".join(parallelism_parts))
    if hint.memory:
        parts.append(f"mem `{hint.memory}`")
    if hint.disk:
        parts.append(f"disk `{hint.disk}`")
    return "; ".join(parts) or "auto"


def _thinking_off_summary(model: ModelConfig) -> str:
    if model.generation.thinking_off_template_kwargs:
        return ", ".join(f"`{key}={value}`" for key, value in model.generation.thinking_off_template_kwargs.items())
    return "`enable_thinking=false`"


def render_model_block(model_key: str, root: Path, ref: str) -> str:
    catalog = models()
    if model_key not in catalog:
        raise KeyError(f"model {model_key!r} is not in the evaluation model catalog")
    model = catalog[model_key]
    yaml_path = model_catalog_paths().get(model_key)
    source_link = (
        code_link(resolve_anchor(yaml_path.resolve().relative_to(root.resolve()).as_posix(), root), ref=ref)
        if yaml_path is not None
        else symbol_link("experiments.evaluation.models:models", root, ref)
    )
    tokenizer_repo = model.tokenizer or model.location
    tokenizer_rev = model.effective_tokenizer_revision

    rows: list[tuple[str, str]] = [
        ("Catalog key", f"`{model.name}` ({source_link})"),
        ("Weights", _hf_link(model.location, model.revision)),
        ("Tokenizer", _hf_link(tokenizer_repo, tokenizer_rev)),
        ("Prompt format", f"`{prompt_format(model).value}`"),
        ("Hardware & parallelism", _hardware_summary(model)),
        ("vLLM runtime", _vllm_summary(model)),
        ("Max model length", f"{_model_window_str(model)} tokens"),
        ("Weight loading", f"`{model.serve.object_store_load_mode.value}`"),
        ("Request timeout", _fmt_seconds(model.evaluation_request_timeout)),
        ("Reasoning parser", f"`{model.serve.reasoning_parser}`" if model.serve.reasoning_parser else "-"),
        ("Tool-call parser", f"`{model.serve.tool_call_parser}`" if model.serve.tool_call_parser else "-"),
    ]
    if model.serve.max_num_batched_tokens is not None:
        rows.append(("Max batched tokens", _fmt_int(model.serve.max_num_batched_tokens)))
    if model.serve.pipeline_layer_partition:
        rows.append(("Pipeline layer partition", f"`{list(model.serve.pipeline_layer_partition)}`"))
    if model.serve.max_num_seqs is not None:
        rows.append(("Max sequences", _fmt_int(model.serve.max_num_seqs)))
    if model.serve.gpu_memory_utilization is not None:
        rows.append(("GPU memory utilization", f"`{model.serve.gpu_memory_utilization}`"))
    if model.serve.limit_mm_per_prompt is not None:
        rows.append(("Multimodal limits", f"`{model.serve.limit_mm_per_prompt}`"))
    if model.serve.chat_template is not None:
        rows.append(("Custom chat template", "Yes (inline Jinja override in catalog YAML)"))
    if model.serve.vllm_extra_args:
        rows.append(("Extra vLLM args", " ".join(f"`{arg}`" for arg in model.serve.vllm_extra_args)))
    if model.generation.chat_template_kwargs:
        rows.append(
            (
                "Chat template kwargs",
                ", ".join(f"`{key}={value}`" for key, value in model.generation.chat_template_kwargs.items()),
            )
        )
    if model.generation.thinking_off_template_kwargs:
        rows.append(("Thinking-off override", _thinking_off_summary(model)))
    if model.generation.extra_gen_kwargs:
        rows.append(
            (
                "Extra generation kwargs",
                ", ".join(f"`{key}={value}`" for key, value in model.generation.extra_gen_kwargs.items()),
            )
        )
    if model.generation.max_gen_toks is not None:
        rows.append(("Model max_gen_toks", f"{_fmt_int(model.generation.max_gen_toks)} tokens"))
    if model.agent.agent_kwargs:
        rows.append(
            (
                "Agent kwargs",
                ", ".join(f"`{key}={value}`" for key, value in model.agent.agent_kwargs.items()),
            )
        )
    return _md_table(("Field", "Configured value"), rows)


def render_models_index(policy: Policy | None, docs_dir: Path) -> str:
    catalog = models()
    models_dir = docs_dir / MODELS_SUBDIR
    if policy is not None:
        keys = sorted(policy.baselines)
    elif models_dir.is_dir():
        keys = sorted(path.stem for path in models_dir.glob("*.md") if path.name != "index.md")
    else:
        keys = []
    if not keys:
        return "_No baseline model documents found._"
    rows: list[tuple[str, ...]] = []
    for key in keys:
        if key not in catalog:
            raise KeyError(f"documented model {key!r} is not in the evaluation model catalog")
        model = catalog[key]
        doc_path = models_dir / f"{key}.md"
        key_cell = f"[`{key}`]({key}.md)" if doc_path.exists() else f"`{key}`"
        rows.append(
            (
                key_cell,
                _hf_link(model.location, model.revision),
                _model_window_str(model),
                _hardware_summary(model),
                _vllm_summary(model),
                _thinking_off_summary(model),
            )
        )
    return _md_table(
        ("Model key", "Pinned checkpoint", "Window", "Hardware", "vLLM runtime", "Thinking-off request"),
        rows,
    )


# ---------------------------------------------------------------------------
# Benchmark family block renderers
# ---------------------------------------------------------------------------


def _format_sampling(protocol: EvaluationProtocol) -> str:
    sampling = protocol.sampling
    if sampling is None:
        return "n/a (likelihood)"
    parts: list[str] = []
    if sampling.temperature is not None:
        parts.append(f"temp={sampling.temperature}")
    if sampling.top_p is not None:
        parts.append(f"top_p={sampling.top_p}")
    if sampling.top_k is not None:
        parts.append(f"top_k={sampling.top_k}")
    if sampling.max_tokens is not None:
        parts.append(f"cap={sampling.max_tokens:,}")
    if sampling.stop:
        parts.append(f"stop={list(sampling.stop)}")
    if sampling.chat_template_kwargs:
        parts.append(f"think={_thinking_summary(sampling.chat_template_kwargs)}")
    return ", ".join(parts) or "model defaults"


def _format_metrics(protocol: EvaluationProtocol) -> str:
    parts: list[str] = []
    for metric in protocol.metrics:
        label = f"**`{metric.name}`**" if metric.name == protocol.primary_metric else f"`{metric.name}`"
        if metric.trial_aggregation is TrialAggregation.MAX:
            label += " (best-of-trials)"
        parts.append(label)
    return ", ".join(parts) + f" (`{protocol.summary.value}`)"


def _format_agent_details(agent_episode: AgentEpisode) -> str:
    harness = agent_episode.harness
    parts = [f"`{harness.kind}`"]
    if isinstance(harness, PiAgent):
        if harness.version:
            parts.append(f"v{harness.version}")
        if harness.thinking:
            parts.append(f"thinking=`{harness.thinking}`")
        if harness.compaction_reserve_tokens:
            parts.append(f"compact_reserve={harness.compaction_reserve_tokens:,}")
    if agent_episode.max_input_tokens is not None:
        parts.append(f"max_input={agent_episode.max_input_tokens:,}")
    limits = agent_episode.limits
    if limits.max_turns is not None:
        parts.append(f"max_turns={limits.max_turns}")
    if limits.total_turn_timeout is not None:
        parts.append(f"agent_timeout={_fmt_seconds(limits.total_turn_timeout)}")
    if limits.verifier_timeout is not None:
        parts.append(f"verifier_timeout={_fmt_seconds(limits.verifier_timeout)}")
    if limits.attempt_timeout is not None:
        parts.append(f"backstop={_fmt_seconds(limits.attempt_timeout)}")
    return ", ".join(parts)


def _format_context_and_cohort(protocol: EvaluationProtocol) -> str:
    parts: list[str] = []
    if protocol.context_window is not None:
        parts.append(f"window={protocol.context_window:,}")
    if protocol.context_policy is not None:
        context_policy = protocol.context_policy
        parts.append(f"fit=`{context_policy.output_fit.value}`")
        parts.append(f"overflow=`{context_policy.overflow}`")
        parts.append(f"reserve={context_policy.context_reserve}")
        if context_policy.output_budget is not None:
            output_budget = context_policy.output_budget
            parts.append(
                f"out_budget={output_budget.multiplier}*max({output_budget.minimum}, ref+{output_budget.reserve})"
            )
    cohort = protocol.cohort
    if cohort.groups or cohort.order.value != "source" or cohort.limit_stage.value != "candidates":
        parts.append(f"cohort=`{cohort.order.value}`/`{cohort.limit_stage.value}` ({len(cohort.groups)} groups)")
    return "; ".join(parts) or "serving window"


def _collect_benchmark_components(
    benchmark_names: tuple[str, ...], frontmatter: Mapping[str, Any], root: Path, ref: str
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]], dict[str, str]]:
    catalog = evaluation_benchmarks()
    hf_groups: dict[tuple[str, str, str, str, str], list[str]] = {}
    other_sources: list[tuple[str, ...]] = []
    seen_other: set[tuple[str, str, str, str, str]] = set()
    variant_rows: list[tuple[str, ...]] = []
    code_links: dict[str, str] = {}

    for anchor in parse_anchors(frontmatter):
        if anchor.target.startswith("experiments/evaluation/benchmarks/"):
            resolved = resolve_anchor(anchor.target, root)
            code_links.setdefault(f"Benchmark module (`{Path(resolved.path).stem}`)", code_link(resolved, ref=ref))

    for name in benchmark_names:
        if name not in catalog:
            raise KeyError(f"benchmark {name!r} is not in the evaluation catalog")
        benchmark = catalog[name]

        for variant in benchmark.variants:
            sources = benchmark.build(variant)
            for source_entry in sources:
                dataset = source_entry.config
                assert dataset is not None
                restriction = source_entry.info.data_restriction.value
                recipe_source = dataset.recipe.source
                if isinstance(recipe_source, HfSource):
                    group_key = (name, recipe_source.repo, recipe_source.revision, restriction, dataset.version)
                    files = hf_groups.setdefault(group_key, [])
                    for filename in recipe_source.files:
                        if filename not in files:
                            files.append(filename)
                else:
                    source_kind, source_description = _format_source(recipe_source)
                    other_key = (name, source_kind, source_description, restriction, dataset.version)
                    if other_key not in seen_other:
                        seen_other.add(other_key)
                        other_sources.append(
                            (
                                f"`{name}`",
                                source_kind,
                                source_description,
                                f"`{restriction}`",
                                f"`{dataset.version}`",
                            )
                        )

            primary = sources[0].config
            assert primary is not None
            _record_variant_code_links(
                name, variant.protocol, primary.recipe.convert, primary.item_builder, root, ref, code_links
            )
            variant_rows.append(_format_variant_row(name, variant.protocol, variant.num_fewshot, primary))

    source_rows: list[tuple[str, ...]] = []
    for (name, repo, revision, restriction, version), files in hf_groups.items():
        source_kind, source_description = _format_hf_source(repo, revision, tuple(files))
        source_rows.append((f"`{name}`", source_kind, source_description, f"`{restriction}`", f"`{version}`"))
    source_rows.extend(other_sources)
    return source_rows, variant_rows, code_links


def _record_variant_code_links(
    benchmark_name: str,
    protocol_name: str,
    convert: Converter,
    item_builder: ItemBuilder,
    root: Path,
    ref: str,
    code_links: dict[str, str],
) -> None:
    if (converter_anchor := callable_anchor(convert, root)) is not None:
        code_links.setdefault("Converter", code_link(converter_anchor, ref=ref))
    if (item_anchor := callable_anchor(item_builder, root)) is not None:
        code_links.setdefault("Item builder", code_link(item_anchor, ref=ref))
    harbor_converter, edits = _harbor_conversion_details(convert)
    if harbor_converter is None:
        return
    if (rule_anchor := callable_anchor(harbor_converter.rule, root)) is not None:
        code_links.setdefault("Harbor grading rule", code_link(rule_anchor, ref=ref))
    if edits:
        edited_files = sorted(
            {
                edit.path if isinstance(edit, PackageEdit) else edit.target
                for edit in edits
                if isinstance(edit, (PackageEdit, PackageCopy))
            }
        )
        code_links.setdefault(
            f"Harbor package edits (`{benchmark_name}/{protocol_name}`)",
            f"{len(edits)} edits ({', '.join(f'`{path}`' for path in edited_files)})",
        )


def _format_variant_row(
    benchmark_name: str,
    protocol_name: str,
    num_fewshot: int | None,
    dataset: Any,
) -> tuple[str, ...]:
    protocol: EvaluationProtocol = dataset.protocol
    operation_description = (
        _format_agent_details(dataset.agent) if dataset.agent is not None else f"`{protocol.operation.value}`"
    )
    trials = f"{protocol.trials.count}" + (f" (seed {protocol.trials.seed})" if protocol.trials.seed is not None else "")
    return (
        f"`{benchmark_name}`",
        f"`{protocol_name}`",
        operation_description,
        "-" if num_fewshot is None else str(num_fewshot),
        trials,
        _format_sampling(protocol),
        _format_context_and_cohort(protocol),
        "yes" if protocol.requires_judge else "no",
        _format_metrics(protocol),
    )


def render_benchmark_block(
    benchmark_names: tuple[str, ...], frontmatter: Mapping[str, Any], root: Path, ref: str
) -> str:
    source_rows, variant_rows, code_links = _collect_benchmark_components(benchmark_names, frontmatter, root, ref)
    sections = [
        "### Pinned Sources\n\n"
        + _md_table(
            ("Benchmark", "Source kind", "Upstream pin", "Data restriction", "Recipe version"),
            source_rows,
        ),
        "### Declared Protocol Variants\n\n"
        + _md_table(
            (
                "Benchmark",
                "Protocol",
                "Operation / harness",
                "Shots",
                "Trials",
                "Sampling",
                "Context & cohort",
                "Judge",
                "Metrics",
            ),
            variant_rows,
        ),
        "### Code Provenance\n\n" + _md_table(("Component", "Code reference"), list(code_links.items())),
    ]
    return "\n\n".join(sections)


def render_benchmarks_index(docs_dir: Path, policy: Policy | None) -> str:
    family_map = _benchmark_family_map(docs_dir)
    policy_benchmarks = {evaluation.benchmark for evaluation in policy.evaluations} if policy is not None else set()
    by_doc: dict[Path, list[str]] = {}
    for benchmark_name, path in family_map.items():
        by_doc.setdefault(path, []).append(benchmark_name)

    catalog = evaluation_benchmarks()
    rows: list[tuple[str, ...]] = []
    for path, benchmarks in sorted(by_doc.items(), key=lambda pair: pair[0].stem):
        operations: list[str] = []
        judged = False
        for benchmark_name in benchmarks:
            if benchmark_name not in catalog:
                continue
            for variant in catalog[benchmark_name].variants:
                dataset = catalog[benchmark_name].build(variant)[0].config
                assert dataset is not None
                operation = dataset.agent.harness.kind if dataset.agent is not None else dataset.protocol.operation.value
                if operation not in operations:
                    operations.append(operation)
                judged |= dataset.protocol.requires_judge
        in_policy = "yes" if any(name in policy_benchmarks for name in benchmarks) else "-"
        rows.append(
            (
                f"[`{path.stem}`]({path.name})",
                ", ".join(f"`{name}`" for name in sorted(benchmarks)),
                ", ".join(f"`{operation}`" for operation in operations),
                "yes" if judged else "no",
                in_policy,
            )
        )
    if not rows:
        return "_No benchmark family documents found._"
    return _md_table(("Family", "Catalog benchmarks", "Operations / harnesses", "Judge", "In policy"), rows)


# ---------------------------------------------------------------------------
# Policy release block renderers
# ---------------------------------------------------------------------------


def _policy_dir_relpath(policy: Policy) -> str:
    return f"experiments/evaluation/policy/versions/{policy.version.replace('-', '_')}"


def render_policy_summary(policy: Policy, root: Path, ref: str) -> str:
    rel_dir = _policy_dir_relpath(policy)
    policy_py = code_link(resolve_anchor(f"{rel_dir}/policy.py", root), ref=ref)
    evals_yaml = code_link(resolve_anchor(f"{rel_dir}/evaluations.yaml", root), ref=ref)
    thresholds = policy.thresholds
    rows = [
        ("Policy version", f"`{policy.version}`"),
        ("Base policy", f"`{policy.base}`" if policy.base else "none (fresh release)"),
        ("Release git tag", f"`{release_tag(policy.version)}`"),
        ("Baselines", str(len(policy.baselines))),
        ("Evaluations", str(len(policy.evaluations))),
        ("Exclusions", str(len(policy.exclusions))),
        (
            "Warning thresholds",
            f"length stops `> {thresholds.max_length_stop_fraction * 100:g}%`, "
            f"timeout stops `> {thresholds.max_timeout_stop_fraction * 100:g}%`, "
            f"scored `< {thresholds.min_scored_fraction * 100:g}%`",
        ),
        (
            "Infra-error limits",
            f"chat `<= {thresholds.max_chat_infra_failure_fraction * 100:g}%`, "
            f"agent `<= {thresholds.max_agent_infra_failure_fraction * 100:g}%`",
        ),
        ("Evaluations per server", str(policy.evaluations_per_server)),
        ("Agent evaluations per server", str(policy.agent_evaluations_per_server)),
        ("Smoke limit", str(policy.smoke_limit)),
        ("Definitions in code", f"{policy_py}, {evals_yaml}"),
    ]
    return _md_table(("Property", "Value"), rows)


def render_policy_baselines(policy: Policy, docs_dir: Path) -> str:
    catalog = models()
    models_dir = docs_dir / MODELS_SUBDIR
    rows: list[tuple[str, ...]] = []
    for key in policy.baselines:
        model = catalog[key]
        doc_path = models_dir / f"{key}.md"
        key_cell = f"[`{key}`](../{MODELS_SUBDIR}/{key}.md)" if doc_path.exists() else f"`{key}`"
        exclusions = [eval_name for (model_name, eval_name) in policy.exclusions if model_name == key]
        rows.append(
            (
                key_cell,
                _hf_link(model.location, model.revision),
                _model_window_str(model),
                _vllm_summary(model),
                _thinking_off_summary(model),
                ", ".join(f"`{name}`" for name in exclusions) if exclusions else "-",
            )
        )
    return _md_table(
        ("Baseline", "Pinned checkpoint", "Serving window", "vLLM runtime", "Thinking-off request", "Exclusions"),
        rows,
    )


def _effective_policy_budgets(
    policy: Policy, evaluation: EvaluationSelection, catalog: Mapping[str, ModelConfig]
) -> tuple[str, str]:
    """Compute effective context and reply-cap ranges across non-excluded policy baselines."""
    contexts: list[int] = []
    replies: list[int] = []
    for model_key in policy.baselines:
        if (model_key, evaluation.name) in policy.exclusions:
            continue
        model = catalog[model_key]
        dataset = selection_dataset(evaluation, prompt_format(model))
        protocol = dataset.protocol
        sampling = protocol.sampling
        context_window = evaluation_context_window(model, evaluation)
        if context_window is None:
            continue
        if dataset.agent is not None:
            max_input, max_output = agent_token_budgets(
                context_window,
                protocol_max_input_tokens=dataset.agent.max_input_tokens,
                protocol_max_output_tokens=sampling.max_tokens if sampling is not None else None,
                settings_max_tokens=evaluation.run.max_tokens,
                model_max_gen_tokens=model.generation.max_gen_toks,
            )
            contexts.append(max_input)
            replies.append(max_output)
        else:
            contexts.append(context_window)
            run_budget = reply_token_budget(
                context_window,
                settings_max_tokens=evaluation.run.max_tokens,
                model_max_gen_tokens=model.generation.max_gen_toks,
            )
            protocol_cap = sampling.max_tokens if sampling is not None else None
            replies.append(min(run_budget, protocol_cap) if protocol_cap is not None else run_budget)
    return _fmt_int_range(contexts, "model window"), _fmt_int_range(replies, _fmt_int(evaluation.run.max_tokens))


def _effective_policy_thinking(
    policy: Policy, evaluation: EvaluationSelection, catalog: Mapping[str, ModelConfig]
) -> str:
    """Resolve effective thinking settings across all non-excluded policy baselines."""
    labels: list[str] = []
    for model_key in policy.baselines:
        if (model_key, evaluation.name) in policy.exclusions:
            continue
        model = catalog[model_key]
        dataset = selection_dataset(evaluation, prompt_format(model))
        protocol = dataset.protocol
        sampling = protocol.sampling
        if sampling is None or protocol.operation not in CHAT_OPERATIONS:
            continue
        resolved = served_chat_template_kwargs(
            sampling.chat_template_kwargs,
            model.generation.chat_template_kwargs,
            model.generation.thinking_off_template_kwargs,
        )
        label = _thinking_summary(resolved)
        if label not in labels:
            labels.append(label)
    if not labels:
        return "-"
    return " / ".join(labels)


def render_policy_evaluations(policy: Policy, docs_dir: Path) -> str:
    catalog = models()
    reference_model = catalog[policy.baselines[0]]
    family_map = _benchmark_family_map(docs_dir)
    rows: list[tuple[str, ...]] = []
    for evaluation in policy.evaluations:
        dataset = selection_dataset(evaluation, prompt_format(reference_model))
        protocol = dataset.protocol
        context_cell, reply_cap_cell = _effective_policy_budgets(policy, evaluation, catalog)
        seed = evaluation.run.seed if evaluation.run.seed is not None else protocol.trials.seed

        bench_doc = family_map.get(evaluation.benchmark)
        bench_cell = (
            f"[`{evaluation.benchmark}`](../{BENCHMARKS_SUBDIR}/{bench_doc.name})"
            if bench_doc is not None
            else f"`{evaluation.benchmark}`"
        )
        runs_as = f"`{dataset.protocol_name}` / `{protocol.operation.value}`"
        if dataset.agent is not None:
            runs_as = f"`{dataset.protocol_name}` / `{dataset.agent.harness.kind}`"

        think = _effective_policy_thinking(policy, evaluation, catalog)

        judge = evaluation.run.judge
        judge_cell = f"`{judge.deployment}:{judge.default_model}`" if judge is not None else "-"
        rows.append(
            (
                f"`{evaluation.name}`",
                bench_cell,
                runs_as,
                context_cell,
                reply_cap_cell,
                f"{protocol.trials.count}" + (f" (seed {seed})" if seed is not None else ""),
                think,
                judge_cell,
                f"`{protocol.primary_metric}`",
            )
        )
    return _md_table(
        ("Evaluation", "Benchmark", "Protocol / harness", "Context", "Reply cap", "Trials", "Think", "Judge", "Metric"),
        rows,
    )


# ---------------------------------------------------------------------------
# Block dispatch, file sync, and verification
# ---------------------------------------------------------------------------


def render_policy_banner(policy: Policy | None, path: Path, docs_dir: Path, ref: str) -> str:
    """Render a prominent admonition identifying which policy snapshot and git ref a page describes."""
    rel_depth = len(path.parent.resolve().relative_to(docs_dir.resolve()).parts)
    prefix = "../" * rel_depth
    if policy is None:
        return (
            f'!!! note "Unreleased draft (`{ref}`)"\n'
            f"    These pages describe the `{ref}` branch prior to the next policy release. "
            "At release time, every table, anchor, and code link is frozen to `eval-policy-<version>`."
        )
    tag = release_tag(policy.version)
    tag_url = f"{DEFAULT_REPO_URL}/tree/{tag}"
    policy_doc = docs_dir / POLICIES_SUBDIR / f"{policy.version}.md"
    if path.resolve() == policy_doc.resolve() or not policy_doc.is_file():
        policy_ref = f"`{policy.version}`"
    else:
        policy_ref = f"[`{policy.version}`]({prefix}{POLICIES_SUBDIR}/{policy.version}.md)"
    return (
        f'!!! info "Policy snapshot: `{policy.version}`"\n'
        f"    This documentation describes evaluation policy {policy_ref} "
        f"(git tag [`{tag}`]({tag_url})). Code links point to `{ref}`; "
        "development on `main` may differ until the next policy release."
    )


def format_doc_issues(results: tuple[DocCheckResult, ...], root: Path) -> list[str]:
    """Format stale blocks, anchor drift, evidence violations, and coverage gaps as CLI lines."""
    lines: list[str] = []
    for result in results:
        if result.ok:
            continue
        rel = result.path.relative_to(root) if result.path.is_relative_to(root) else result.path
        for block in result.stale_blocks:
            lines.append(f"{rel}: stale generated block {block!r}")
        for error in result.anchor_errors:
            lines.append(f"{rel}: {error}")
        for violation in result.evidence_errors:
            lines.append(f"{rel}: {violation.message}")
        for error in result.coverage_errors:
            lines.append(f"{rel}: {error}")
    return lines


def read_docs_snapshot(docs_dir: Path) -> tuple[Policy | None, str]:
    """Read the recorded ``(policy, ref)`` snapshot from ``docs_dir/index.md`` frontmatter."""
    index_path = docs_dir / "index.md"
    if not index_path.is_file():
        return None, DEFAULT_REF
    frontmatter, _ = parse_frontmatter(index_path.read_text(encoding="utf-8"))
    snapshot = frontmatter.get("policy_snapshot")
    if not isinstance(snapshot, Mapping):
        return None, DEFAULT_REF
    version = snapshot.get("policy")
    if version is not None and version not in POLICIES:
        raise ValueError(f"{index_path}: unknown policy_snapshot.policy {version!r}")
    policy = POLICIES[version] if version is not None else None
    raw_ref = snapshot.get("ref")
    ref = str(raw_ref) if raw_ref else (release_tag(policy.version) if policy is not None else DEFAULT_REF)
    return policy, ref


def _block_ids(body: str) -> frozenset[str]:
    return frozenset(match.group("id") for match in _BLOCK_RE.finditer(body))


def _is_archived_policy_doc(path: Path, docs_dir: Path, policy: Policy | None) -> bool:
    """Whether ``path`` is a frozen policy page belonging to an earlier policy than ``policy``."""
    policies_dir = (docs_dir / POLICIES_SUBDIR).resolve()
    if path.parent.resolve() != policies_dir or path.name == "index.md":
        return False
    return policy is None or path.stem != policy.version


def render_block(
    block_id: str,
    *,
    path: Path,
    frontmatter: Mapping[str, Any],
    policy: Policy | None,
    docs_dir: Path,
    root: Path,
    ref: str,
) -> str:
    """Render one managed ``<!-- BEGIN GENERATED: <block_id> -->`` block from live code."""
    if block_id == "docs:policy-banner":
        return render_policy_banner(policy, path, docs_dir, ref)
    if block_id == "runtime:retries-and-errors":
        return render_runtime_retries(root, ref)
    if block_id == "runtime:harnesses":
        return render_runtime_harnesses(root, ref)
    if block_id == "runtime:thresholds":
        return render_runtime_thresholds(root, ref)
    if block_id == "runtime:entrypoints":
        return render_runtime_entrypoints(root, ref)
    if block_id == "benchmarks:index":
        return render_benchmarks_index(docs_dir, policy)
    if block_id == "models:index":
        return render_models_index(policy, docs_dir)
    if block_id.startswith("model:"):
        return render_model_block(block_id.removeprefix("model:"), root, ref)
    if block_id.startswith("benchmark:"):
        declared = tuple(str(name) for name in frontmatter.get("benchmarks") or ())
        if not declared:
            declared = (block_id.removeprefix("benchmark:"),)
        return render_benchmark_block(declared, frontmatter, root, ref)
    if block_id.startswith("policy:"):
        _, version, section = block_id.split(":", 2)
        target_policy = POLICIES[version]
        if section == "summary":
            return render_policy_summary(target_policy, root, ref)
        if section == "baselines":
            return render_policy_baselines(target_policy, docs_dir)
        if section == "evaluations":
            return render_policy_evaluations(target_policy, docs_dir)
    raise ValueError(f"unknown generated block id: {block_id!r}")


def _sync_anchors(
    path: Path,
    frontmatter: dict[str, Any],
    *,
    root: Path,
    update_anchors: bool,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    anchor_errors: list[str] = []
    updated_anchors: list[CodeAnchor] = []
    digest_changed = False
    for anchor in parse_anchors(frontmatter):
        try:
            resolved = resolve_anchor(anchor.target, root)
        except (FileNotFoundError, KeyError, ValueError) as error:
            anchor_errors.append(f"unresolved anchor {anchor.target!r}: {error}")
            updated_anchors.append(anchor)
            continue
        if anchor.sha256 is not None and anchor.sha256 != resolved.sha256:
            if update_anchors:
                updated_anchors.append(CodeAnchor(target=anchor.target, sha256=resolved.sha256))
                digest_changed = True
            else:
                anchor_errors.append(
                    f"anchor {anchor.target!r} changed (recorded {anchor.sha256[:12]}, current {resolved.sha256[:12]}); "
                    f"verify prose in {path.name} and run with --update-anchors"
                )
                updated_anchors.append(anchor)
        else:
            updated_anchors.append(anchor)
    if updated_anchors and update_anchors and digest_changed:
        frontmatter = {**frontmatter, "code_anchors": [serialize_anchor(anchor) for anchor in updated_anchors]}
    return frontmatter, tuple(anchor_errors)


def _render_file_blocks(
    body: str,
    *,
    path: Path,
    frontmatter: Mapping[str, Any],
    policy: Policy | None,
    docs_dir: Path,
    root: Path,
    ref: str,
) -> tuple[str, tuple[str, ...]]:
    stale_blocks: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        block_id = match.group("id")
        rendered = render_block(
            block_id,
            path=path,
            frontmatter=frontmatter,
            policy=policy,
            docs_dir=docs_dir,
            root=root,
            ref=ref,
        ).rstrip("\n")
        expected_body = f"{rendered}\n"
        if match.group("body") != expected_body:
            stale_blocks.append(block_id)
        return f"{match.group('begin')}{expected_body}{match.group('end')}"

    return _BLOCK_RE.sub(_replace, body), tuple(stale_blocks)


def sync_doc(
    path: Path,
    *,
    policy: Policy | None,
    docs_dir: Path,
    root: Path,
    ref: str = DEFAULT_REF,
    update_anchors: bool = False,
    freeze_prose_links: bool = False,
    record_snapshot: bool = False,
) -> tuple[str, DocCheckResult]:
    """Re-render generated blocks and check anchors/evidence for one Markdown file without writing to disk.

    Returns ``(rendered_text, result)``, where ``rendered_text`` is the full Markdown file content
    with regenerated blocks (and refreshed anchor digests when ``update_anchors=True``).
    """
    original = path.read_text(encoding="utf-8")
    raw_frontmatter, frontmatter, body = split_frontmatter(original)
    if _is_archived_policy_doc(path, docs_dir, policy):
        archived_ref = str(frontmatter.get("policy_ref") or release_tag(path.stem))
        return original, DocCheckResult(path=path, evidence_errors=check_evidence(frontmatter, body, ref=archived_ref))

    updated_frontmatter, anchor_errors = _sync_anchors(path, frontmatter, root=root, update_anchors=update_anchors)
    if record_snapshot and path.resolve() == (docs_dir / "index.md").resolve():
        snapshot = {"policy": policy.version if policy is not None else None, "ref": ref}
        if updated_frontmatter.get("policy_snapshot") != snapshot:
            updated_frontmatter = {**updated_frontmatter, "policy_snapshot": snapshot}
    if (
        record_snapshot
        and policy is not None
        and path.resolve() == (docs_dir / POLICIES_SUBDIR / f"{policy.version}.md").resolve()
        and ref != DEFAULT_REF
        and updated_frontmatter.get("policy_ref") != ref
    ):
        updated_frontmatter = {**updated_frontmatter, "policy_ref": ref}

    new_body, stale_blocks = _render_file_blocks(
        body, path=path, frontmatter=updated_frontmatter, policy=policy, docs_dir=docs_dir, root=root, ref=ref
    )
    if freeze_prose_links and ref != DEFAULT_REF:
        new_body = rewrite_repo_blob_ref(new_body, ref)

    frontmatter_text = raw_frontmatter if updated_frontmatter == frontmatter else render_frontmatter(updated_frontmatter)
    new_text = frontmatter_text + new_body
    evidence_errors = check_evidence(updated_frontmatter, new_body, ref=ref)
    result = DocCheckResult(
        path=path,
        stale_blocks=stale_blocks,
        anchor_errors=anchor_errors,
        evidence_errors=evidence_errors,
    )
    return new_text, result


def _policy_coverage_results(
    docs_dir: Path,
    policy: Policy,
    *,
    ref: str,
    require_all_baselines: bool,
    require_all_benchmarks: bool,
    require_policy_doc: bool,
) -> list[DocCheckResult]:
    results: list[DocCheckResult] = []
    if require_all_baselines:
        model_errors: list[str] = []
        for key in policy.baselines:
            model_path = docs_dir / MODELS_SUBDIR / f"{key}.md"
            if not model_path.is_file():
                model_errors.append(f"missing baseline model doc: {key}.md")
                continue
            _, body = parse_frontmatter(model_path.read_text(encoding="utf-8"))
            if f"model:{key}" not in _block_ids(body):
                model_errors.append(f"{key}.md is missing generated block 'model:{key}'")
        if model_errors:
            results.append(DocCheckResult(path=docs_dir / MODELS_SUBDIR, coverage_errors=tuple(model_errors)))

    if require_all_benchmarks:
        family_map = _benchmark_family_map(docs_dir)
        bench_errors: list[str] = []
        for benchmark in sorted({evaluation.benchmark for evaluation in policy.evaluations}):
            if benchmark not in family_map:
                bench_errors.append(f"missing benchmark doc covering {benchmark!r}")
                continue
            doc_path = family_map[benchmark]
            _, body = parse_frontmatter(doc_path.read_text(encoding="utf-8"))
            if not any(block_id.startswith("benchmark:") for block_id in _block_ids(body)):
                bench_errors.append(f"{doc_path.name} declares {benchmark!r} but has no 'benchmark:*' generated block")
        if bench_errors:
            results.append(DocCheckResult(path=docs_dir / BENCHMARKS_SUBDIR, coverage_errors=tuple(bench_errors)))

    if require_policy_doc:
        index_path = docs_dir / "index.md"
        if not index_path.is_file():
            results.append(DocCheckResult(path=index_path, coverage_errors=("missing docs index: index.md",)))
        else:
            recorded_policy, recorded_ref = read_docs_snapshot(docs_dir)
            expected_snapshot = (policy.version, ref)
            actual_snapshot = (recorded_policy.version if recorded_policy is not None else None, recorded_ref)
            if actual_snapshot != expected_snapshot:
                results.append(
                    DocCheckResult(
                        path=index_path,
                        coverage_errors=(
                            f"index.md policy_snapshot is {actual_snapshot}, expected {expected_snapshot}; "
                            f"run `policy docs --policy {policy.version} --write`",
                        ),
                    )
                )
        policy_path = docs_dir / POLICIES_SUBDIR / f"{policy.version}.md"
        policy_errors: list[str] = []
        if not policy_path.is_file():
            policy_errors.append(f"missing policy release doc: {policy.version}.md")
        else:
            _, body = parse_frontmatter(policy_path.read_text(encoding="utf-8"))
            blocks = _block_ids(body)
            for section in ("summary", "baselines", "evaluations"):
                block_id = f"policy:{policy.version}:{section}"
                if block_id not in blocks:
                    policy_errors.append(f"{policy.version}.md is missing generated block {block_id!r}")
        if policy_errors:
            results.append(DocCheckResult(path=docs_dir / POLICIES_SUBDIR, coverage_errors=tuple(policy_errors)))
    return results


def check_docs(
    docs_dir: Path,
    *,
    policy: Policy | None,
    root: Path,
    ref: str = DEFAULT_REF,
    require_all_baselines: bool = False,
    require_all_benchmarks: bool = False,
    require_policy_doc: bool = False,
) -> tuple[DocCheckResult, ...]:
    """Check every Markdown file under ``docs_dir`` for stale blocks, anchor drift, evidence, and policy coverage."""
    results: list[DocCheckResult] = []
    for path in sorted(docs_dir.rglob("*.md")):
        _, result = sync_doc(path, policy=policy, docs_dir=docs_dir, root=root, ref=ref, update_anchors=False)
        results.append(result)

    if policy is not None:
        results.extend(
            _policy_coverage_results(
                docs_dir,
                policy,
                ref=ref,
                require_all_baselines=require_all_baselines,
                require_all_benchmarks=require_all_benchmarks,
                require_policy_doc=require_policy_doc,
            )
        )
    return tuple(results)


def write_docs(
    docs_dir: Path,
    *,
    policy: Policy | None,
    root: Path,
    ref: str = DEFAULT_REF,
    update_anchors: bool = False,
) -> tuple[Path, ...]:
    """Update generated blocks (and optionally code-anchor digests) in place under ``docs_dir``."""
    planned: list[tuple[Path, str, str]] = []
    errors: list[str] = []
    for path in sorted(docs_dir.rglob("*.md")):
        original = path.read_text(encoding="utf-8")
        new_text, result = sync_doc(
            path,
            policy=policy,
            docs_dir=docs_dir,
            root=root,
            ref=ref,
            update_anchors=update_anchors,
            freeze_prose_links=ref != DEFAULT_REF,
            record_snapshot=True,
        )
        if result.anchor_errors:
            errors.append(f"{path}: " + "; ".join(result.anchor_errors))
        planned.append((path, original, new_text))
    if errors:
        raise ValueError("\n".join(errors))

    changed: list[Path] = []
    for path, original, new_text in planned:
        if new_text != original:
            path.write_text(new_text, encoding="utf-8")
            changed.append(path)
    return tuple(changed)
