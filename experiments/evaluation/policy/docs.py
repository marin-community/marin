# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Render and verify code-backed public evaluation documentation under ``docs/evaluations/``.

Markdown files combine human-authored prose with managed generated blocks
(``<!-- BEGIN GENERATED: <id> -->`` ... ``<!-- END GENERATED: <id> -->``) and optional YAML
frontmatter declaring ``code_anchors`` (Python ``module:symbol`` or repo-relative paths, with
optional SHA-256 source digests), ``internal_evidence`` (private EvalDash/Echo links stripped by
MkDocs), and, for benchmark family docs, the ``benchmarks`` they cover.
"""

import ast
import functools
import hashlib
import importlib.util
import inspect
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from evalrecords.policy_release import release_tag
from marin.evaluation.model_config import ModelConfig, prompt_format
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
from taskcompendium.evaluation.spec import (
    EvaluationProtocol,
    MiniSweAgent,
    PiAgent,
    ShellAgent,
    TerminusAgent,
)

from experiments.evaluation.benchmarks.harbor import (
    ATTEMPT_TIMEOUT,
    MAX_OUTPUT_TOKENS,
    MODEL_TURN_TIMEOUT,
    NODE_VERSION,
    PI_MAX_OUTPUT_TOKENS,
    PI_PACKAGE,
    HarborConversion,
    PackageCopy,
    PackageEdit,
)
from experiments.evaluation.catalog import benchmark_modules, evaluation_benchmarks
from experiments.evaluation.curated import selection_dataset
from experiments.evaluation.models import model_catalog_paths, models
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

DEFAULT_REPO_URL = "https://github.com/marin-community/marin"
DEFAULT_REF = "main"
DEFAULT_DOCS_RELPATH = Path("docs/evaluations")
_FRONTMATTER_RE = re.compile(r"\A---\n(.*?)\n---\n?", re.DOTALL)
_BLOCK_RE = re.compile(
    r"(?P<begin><!-- BEGIN GENERATED: (?P<id>[^\s>]+) -->\n)(?P<body>.*?)(?P<end><!-- END GENERATED: (?P=id) -->)",
    re.DOTALL,
)
_HARNESS_TARGETS: Mapping[str, str] = {
    "shell": "rolloutengine.harness.shell:ShellHarness",
    "terminus-2": "rolloutengine.agents.terminus.agent:terminus_harness",
    "pi": "rolloutengine.agents.pi.agent:pi_harness",
    "mini-swe-agent": "rolloutengine.agents.mini_swe.agent:mini_swe_harness",
}
_EVIDENCE_SECTIONS = frozenset({"known limitations", "known caveats"})
_INTERNAL_EVIDENCE_KINDS = frozenset({"echo", "evaldash", "run_id", "issue", "pr", "other"})
_PRIVATE_BODY_RE = re.compile(r"(?:https?://[^\s)\]>]*marina\.oa\.dev[^\s)\]>]*|\b(?:s3|gs)://[^\s`\"')\]>]+)")
_MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\([^)\s]+\)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class CodeAnchor:
    """One code reference declared in a Markdown file's frontmatter."""

    target: str
    sha256: str | None = None


@dataclass(frozen=True)
class ResolvedAnchor:
    """A resolved file or Python symbol in the repository, with its line range and content digest."""

    target: str
    path: str
    start_line: int | None
    end_line: int | None
    sha256: str


@dataclass(frozen=True)
class DocCheckResult:
    """Verification outcome for one documentation file."""

    path: Path
    stale_blocks: tuple[str, ...] = ()
    anchor_errors: tuple[str, ...] = ()
    evidence_errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.stale_blocks and not self.anchor_errors and not self.evidence_errors


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _find_ast_node(tree: ast.Module, qualname: str) -> ast.AST:
    """Locate a top-level or nested symbol (function, class, or assignment) by dotted name."""
    parts = qualname.split(".")
    scope: list[ast.stmt] = tree.body
    found: ast.AST | None = None
    for index, name in enumerate(parts):
        found = None
        for stmt in scope:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name == name:
                found = stmt
                break
            if isinstance(stmt, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                    found = stmt
                    break
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
                found = stmt
                break
        if found is None:
            raise KeyError(f"symbol {qualname!r} not found (missing {name!r})")
        if index < len(parts) - 1:
            if not isinstance(found, ast.ClassDef):
                raise KeyError(f"cannot descend into non-class {name!r} in {qualname!r}")
            scope = found.body
    assert found is not None
    return found


def resolve_anchor(target: str, root: Path) -> ResolvedAnchor:
    """Resolve a ``module:symbol`` or repo-relative path to its file, line range, and SHA-256."""
    resolved_root = root.resolve()
    if ":" in target:
        module_name, qualname = target.split(":", 1)
        spec = importlib.util.find_spec(module_name)
        if spec is None or spec.origin is None:
            raise FileNotFoundError(f"module {module_name!r} not found for anchor {target!r}")
        file_path = Path(spec.origin).resolve()
        try:
            rel_path = file_path.relative_to(resolved_root).as_posix()
        except ValueError as error:
            raise ValueError(f"anchor {target!r} resolves outside repo root: {file_path}") from error
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel_path)
        try:
            node = _find_ast_node(tree, qualname)
        except KeyError as error:
            raise KeyError(f"{rel_path}: {error}") from error
        start_line = getattr(node, "lineno", None)
        end_line = getattr(node, "end_lineno", None)
        if start_line is None or end_line is None:
            raise ValueError(f"anchor {target!r} has no source line span")
        lines = source.splitlines()
        snippet = "\n".join(lines[start_line - 1 : end_line]).encode("utf-8")
        return ResolvedAnchor(
            target=target,
            path=rel_path,
            start_line=start_line,
            end_line=end_line,
            sha256=_sha256_bytes(snippet),
        )

    file_path = (resolved_root / target).resolve()
    try:
        rel_path = file_path.relative_to(resolved_root).as_posix()
    except ValueError as error:
        raise ValueError(f"path anchor {target!r} escapes repo root") from error
    if not file_path.is_file():
        raise FileNotFoundError(f"file anchor not found: {target}")
    return ResolvedAnchor(
        target=target,
        path=rel_path,
        start_line=None,
        end_line=None,
        sha256=_sha256_bytes(file_path.read_bytes()),
    )


def callable_anchor(obj: Any, root: Path) -> ResolvedAnchor | None:
    """Resolve a callable or callable instance inside ``root`` to a :class:`ResolvedAnchor`."""
    while isinstance(obj, functools.partial):
        obj = obj.func
    target = obj if inspect.isfunction(obj) or inspect.isclass(obj) or inspect.ismethod(obj) else type(obj)
    try:
        source_file = inspect.getsourcefile(target)
        lines, start_line = inspect.getsourcelines(target)
    except (OSError, TypeError):
        return None
    if source_file is None:
        return None
    resolved_root = root.resolve()
    file_path = Path(source_file).resolve()
    try:
        rel_path = file_path.relative_to(resolved_root).as_posix()
    except ValueError:
        return None
    end_line = start_line + len(lines) - 1
    snippet = "".join(lines).rstrip("\n").encode("utf-8")
    qualname = getattr(target, "__qualname__", getattr(target, "__name__", rel_path))
    module = getattr(target, "__module__", "")
    anchor_target = f"{module}:{qualname}" if module else rel_path
    return ResolvedAnchor(
        target=anchor_target,
        path=rel_path,
        start_line=start_line,
        end_line=end_line,
        sha256=_sha256_bytes(snippet),
    )


def code_link(
    resolved: ResolvedAnchor,
    *,
    ref: str = DEFAULT_REF,
    repo_url: str = DEFAULT_REPO_URL,
    label: str | None = None,
) -> str:
    """Format a GitHub blob permalink for ``resolved`` at ``ref``."""
    base_name = Path(resolved.path).name
    if resolved.start_line is None:
        fragment = ""
        default_label = base_name
    elif resolved.end_line is None or resolved.end_line == resolved.start_line:
        fragment = f"#L{resolved.start_line}"
        default_label = f"{base_name}#L{resolved.start_line}"
    else:
        fragment = f"#L{resolved.start_line}-L{resolved.end_line}"
        default_label = f"{base_name}#L{resolved.start_line}-L{resolved.end_line}"
    text = label or default_label
    return f"[`{text}`]({repo_url}/blob/{ref}/{resolved.path}{fragment})"


def _symbol_link(target: str, root: Path, ref: str, *, label: str | None = None) -> str:
    return code_link(resolve_anchor(target, root), ref=ref, label=label)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from the Markdown body."""
    match = _FRONTMATTER_RE.match(text)
    if match is None:
        return {}, text
    loaded = yaml.safe_load(match.group(1))
    data = loaded if isinstance(loaded, dict) else {}
    return data, text[match.end() :]


def render_frontmatter(data: Mapping[str, Any]) -> str:
    """Serialize frontmatter mapping back to a leading ``---`` YAML block."""
    if not data:
        return ""
    dumped = yaml.safe_dump(dict(data), sort_keys=False, width=120)
    return f"---\n{dumped}---\n"


def _parse_anchors(frontmatter: Mapping[str, Any]) -> tuple[CodeAnchor, ...]:
    raw = frontmatter.get("code_anchors") or ()
    anchors: list[CodeAnchor] = []
    for entry in raw:
        if isinstance(entry, str):
            anchors.append(CodeAnchor(target=entry))
        elif isinstance(entry, Mapping):
            anchors.append(CodeAnchor(target=str(entry["target"]), sha256=entry.get("sha256")))
        else:
            raise ValueError(f"unsupported code_anchors entry: {entry!r}")
    return tuple(anchors)


def _cell(value: object) -> str:
    return str(value).replace("\n", " ").replace("|", "\\|")


def _md_table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(col) for col in row) + " |")
    return "\n".join(lines)


def _fmt_int(value: int | None) -> str:
    return "-" if value is None else f"{value:,}"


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
        return f"`{repo}`"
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


def _format_source(source: RecipeSource) -> tuple[str, str]:
    """Return ``(kind, human_description_with_links)`` for a curation source."""
    if isinstance(source, HfSource):
        files = ", ".join(f"`{f}`" for f in source.files[:3])
        if len(source.files) > 3:
            files += f" (+{len(source.files) - 3} more)"
        return "Hugging Face dataset", f"{_hf_dataset_link(source.repo, source.revision)} ({files})"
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
    return ", ".join(f"`{k}={v}`" for k, v in kwargs.items()) or "model default"


def _response_selection(item_builder: Any) -> str | None:
    current = item_builder
    while isinstance(current, functools.partial):
        if "response_selection" in current.keywords:
            return str(current.keywords["response_selection"])
        current = current.func
    return None


def _harbor_conversion_details(convert: Any) -> tuple[HarborConversion | None, tuple[Any, ...]]:
    edits: tuple[Any, ...] = ()
    current = convert
    while isinstance(current, functools.partial):
        if "edits" in current.keywords:
            edits = tuple(current.keywords["edits"])
        current = current.func
    if isinstance(current, HarborConversion):
        return current, edits
    return None, ()


def _benchmark_family_map(docs_dir: Path) -> dict[str, Path]:
    """Map each canonical benchmark name to the Layer 2 doc file that declares it in frontmatter."""
    benchmarks_dir = docs_dir / "benchmarks"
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
# Layer 1: Shared runtime block renderers
# ---------------------------------------------------------------------------


def render_runtime_retries(root: Path, ref: str) -> str:
    retryable_names = ", ".join(f"`{exc.__name__}`" for exc in RETRYABLE_ERRORS)
    rows = [
        (
            "Model request transport retries",
            f"`{MODEL_REQUEST_RETRIES}`",
            _symbol_link("marin.evaluation.task_worker:MODEL_REQUEST_RETRIES", root, ref),
        ),
        (
            "Worker resume attempts (default)",
            f"`{DEFAULT_MAX_ATTEMPTS}`",
            _symbol_link("marin.evaluation.task_worker:DEFAULT_MAX_ATTEMPTS", root, ref),
        ),
        (
            "Wait between retry passes (normal / outage)",
            f"{_fmt_seconds(RETRY_WAIT)} / {_fmt_seconds(OUTAGE_WAIT)}",
            _symbol_link("marin.evaluation.task_worker:RETRY_WAIT", root, ref)
            + ", "
            + _symbol_link("marin.evaluation.task_worker:OUTAGE_WAIT", root, ref),
        ),
        (
            "Iris worker lifetime",
            _fmt_seconds(WORKER_TIMEOUT),
            _symbol_link("marin.evaluation.task_worker:WORKER_TIMEOUT", root, ref),
        ),
        (
            "Known retryable infrastructure errors",
            retryable_names,
            _symbol_link("marin.rollouts.evaluation:RETRYABLE_ERRORS", root, ref),
        ),
        (
            "Repeated unexpected-error stop threshold",
            f"`{REPEATED_ERROR_ATTEMPTS}` consecutive first attempts in a pass (or all of a smaller pass)",
            _symbol_link("marin.rollouts.evaluation:REPEATED_ERROR_ATTEMPTS", root, ref),
        ),
        (
            "Permanent API status filter",
            "HTTP 4xx except `408`, `409`, `429`",
            _symbol_link("marin.rollouts.evaluation:_permanent_api_error", root, ref),
        ),
        (
            "Verifier timeout rule (agent episodes)",
            "Scored as `SUBMISSION_FAILURE` (`0.0`)",
            _symbol_link("marin.rollouts.evaluation:_verifier_timed_out", root, ref),
        ),
        (
            "Judge grading timeout margin",
            _fmt_seconds(JUDGE_GRADING_MARGIN),
            _symbol_link("marin.rollouts.evaluation:grading_limits", root, ref),
        ),
        (
            "Harbor default model-turn timeout",
            _fmt_seconds(MODEL_TURN_TIMEOUT),
            _symbol_link("experiments.evaluation.benchmarks.harbor:MODEL_TURN_TIMEOUT", root, ref),
        ),
        (
            "Harbor default attempt backstop",
            _fmt_seconds(ATTEMPT_TIMEOUT),
            _symbol_link("experiments.evaluation.benchmarks.harbor:ATTEMPT_TIMEOUT", root, ref),
        ),
        (
            "Harbor default reply cap (non-Pi / Pi)",
            f"{_fmt_int(MAX_OUTPUT_TOKENS)} / {_fmt_int(PI_MAX_OUTPUT_TOKENS)} tokens",
            _symbol_link("experiments.evaluation.benchmarks.harbor:MAX_OUTPUT_TOKENS", root, ref)
            + ", "
            + _symbol_link("experiments.evaluation.benchmarks.harbor:PI_MAX_OUTPUT_TOKENS", root, ref),
        ),
    ]
    return _md_table(("Setting", "Value in code", "Source"), rows)


def render_runtime_harnesses(root: Path, ref: str) -> str:
    rows = []
    for kind, revision in EPISODE_HARNESS_REVISIONS.items():
        source_link = (
            _symbol_link(_HARNESS_TARGETS[kind], root, ref)
            if kind in _HARNESS_TARGETS
            else _symbol_link("marin.evaluation.task_worker:EPISODE_HARNESS_REVISIONS", root, ref)
        )
        rows.append((f"`{kind}`", f"`{revision}`", source_link))
    table = _md_table(("Harness", "Pinned revision", "Implementation"), rows)
    pi_link = _symbol_link("experiments.evaluation.benchmarks.harbor:PI_PACKAGE", root, ref)
    node_link = _symbol_link("experiments.evaluation.benchmarks.harbor:NODE_VERSION", root, ref)
    pin_test = code_link(resolve_anchor("tests/evaluation/test_harness_revisions.py", root), ref=ref)
    rev_link = _symbol_link("marin.evaluation.task_worker:EPISODE_HARNESS_REVISIONS", root, ref)
    footer = (
        f"\n\nHarness revisions are declared in {rev_link} and digest-pinned against source files by {pin_test}. "
        f"Pi episodes install `{PI_PACKAGE}` ({pi_link}) on Node.js `{NODE_VERSION}` ({node_link})."
    )
    return table + footer


def render_runtime_compliance(root: Path, ref: str) -> str:
    defaults = ComplianceThresholds()
    rows = [
        (
            "Execution revision",
            f"`{EVALUATION_EXECUTION_REVISION}`",
            _symbol_link("marin.rollouts.evaluation:EVALUATION_EXECUTION_REVISION", root, ref),
        ),
        (
            "Default reply-cap warning threshold",
            f"`> {defaults.max_length_stop_fraction:.0%}` of replies stopped at token limit",
            _symbol_link("experiments.evaluation.policy.schema:ComplianceThresholds", root, ref),
        ),
        (
            "Default scored-attempt warning threshold",
            f"`< {defaults.min_scored_fraction:.0%}` of task attempts scored",
            _symbol_link("experiments.evaluation.policy.schema:ComplianceThresholds", root, ref),
        ),
        (
            "Compliance verifier",
            "`policy verify` checks clean commit, archive window, coverage, and selection completeness",
            _symbol_link("experiments.evaluation.policy.verify:_record_problems", root, ref),
        ),
        (
            "Score aggregation",
            "Latest finished attempt per `(dataset, source_row, trial)`",
            _symbol_link("evalrecords.rollout_results:score_curated_record", root, ref),
        ),
        (
            "Release manifest & tag",
            "Annotated git tag `eval-policy-<version>` embedding `PolicyRelease` JSON + manifest object",
            _symbol_link("experiments.evaluation.policy.release:publish", root, ref),
        ),
    ]
    return _md_table(("Control", "Rule", "Source"), rows)


# ---------------------------------------------------------------------------
# Layer 3: Competitor / model block renderers
# ---------------------------------------------------------------------------


def _vllm_summary(model: ModelConfig) -> str:
    serve = model.serve
    if serve.backend.value != "vllm":
        return f"`{serve.backend.value}`"
    if serve.vllm_source is None:
        return "Marin vLLM fork (default)"
    parts = [f"`{serve.vllm_source.value}`"]
    if serve.vllm_version:
        parts.append(f"`{serve.vllm_version}`")
    if serve.vllm_nightly is not None:
        parts.append(f"nightly `{serve.vllm_nightly.commit[:12]}` ({serve.vllm_nightly.torch_backend})")
    if serve.vllm_plugin_requirements:
        parts.append("plugins: " + ", ".join(f"`{p}`" for p in serve.vllm_plugin_requirements))
    return " ".join(parts)


def _hardware_summary(model: ModelConfig) -> str:
    hint = model.resource_hint
    parts: list[str] = []
    if hint.gpu:
        parts.append(", ".join(f"{count}x {gpu}" for gpu, count in hint.gpu.items()))
    elif hint.hbm_gb is not None:
        parts.append(f"{hint.hbm_gb} GB HBM (TPU/GPU)")
    serve = model.serve
    geom: list[str] = []
    if serve.tensor_parallel_size is not None:
        geom.append(f"TP{serve.tensor_parallel_size}")
    if serve.pipeline_parallel_size > 1:
        geom.append(f"PP{serve.pipeline_parallel_size}")
    if serve.data_parallel_size is not None and serve.data_parallel_size > 1:
        geom.append(f"DP{serve.data_parallel_size}")
    if serve.instances > 1:
        geom.append(f"{serve.instances} instances")
    if geom:
        parts.append("/".join(geom))
    if hint.memory:
        parts.append(f"mem `{hint.memory}`")
    if hint.disk:
        parts.append(f"disk `{hint.disk}`")
    return "; ".join(parts) or "auto"


def _thinking_off_summary(model: ModelConfig) -> str:
    if model.generation.thinking_off_template_kwargs:
        return ", ".join(f"`{k}={v}`" for k, v in model.generation.thinking_off_template_kwargs.items())
    return "`enable_thinking=false`"


def render_model_block(model_key: str, root: Path, ref: str) -> str:
    catalog = models()
    if model_key not in catalog:
        raise KeyError(f"model {model_key!r} is not in the evaluation model catalog")
    model = catalog[model_key]
    yaml_paths = model_catalog_paths()
    yaml_path = yaml_paths.get(model_key)
    source_link = (
        code_link(resolve_anchor(yaml_path.resolve().relative_to(root.resolve()).as_posix(), root), ref=ref)
        if yaml_path is not None
        else _symbol_link("experiments.evaluation.models:models", root, ref)
    )
    tokenizer_repo = model.tokenizer or model.location
    tokenizer_rev = model.effective_tokenizer_revision

    rows: list[tuple[str, str]] = [
        ("Catalog key", f"`{model.name}` ({source_link})"),
        ("Weights", _hf_link(model.location, model.revision)),
        ("Tokenizer", _hf_link(tokenizer_repo, tokenizer_rev)),
        ("Prompt format", "`chat`" if model.apply_chat_template else "`completion`"),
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
                ", ".join(f"`{k}={v}`" for k, v in model.generation.chat_template_kwargs.items()),
            )
        )
    if model.generation.thinking_off_template_kwargs:
        rows.append(("Thinking-off override", _thinking_off_summary(model)))
    if model.generation.extra_gen_kwargs:
        rows.append(
            (
                "Extra generation kwargs",
                ", ".join(f"`{k}={v}`" for k, v in model.generation.extra_gen_kwargs.items()),
            )
        )
    if model.generation.max_gen_toks is not None:
        rows.append(("Model max_gen_toks", f"{_fmt_int(model.generation.max_gen_toks)} tokens"))
    if model.agent.agent_kwargs:
        rows.append(
            (
                "Agent kwargs",
                ", ".join(f"`{k}={v}`" for k, v in model.agent.agent_kwargs.items()),
            )
        )
    return _md_table(("Field", "Configured value"), rows)


def render_models_index(policy: Policy | None, docs_dir: Path) -> str:
    catalog = models()
    models_dir = docs_dir / "models"
    if policy is not None:
        keys = list(policy.baselines)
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
# Layer 2: Benchmark family block renderers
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
        if metric.any_trial_of:
            label += f" (any-trial of `{metric.any_trial_of}`)"
        parts.append(label)
    return ", ".join(parts) + f" (`{protocol.summary.value}`)"


def _format_agent_details(agent_op: Any) -> str:
    harness = agent_op.harness
    parts = [f"`{harness.kind}`"]
    if isinstance(harness, PiAgent):
        if harness.version:
            parts.append(f"v{harness.version}")
        if harness.thinking:
            parts.append(f"thinking=`{harness.thinking}`")
        if harness.compaction_reserve_tokens:
            parts.append(f"compact_reserve={harness.compaction_reserve_tokens:,}")
    elif isinstance(harness, (TerminusAgent, MiniSweAgent, ShellAgent)):
        pass
    if agent_op.max_input_tokens is not None:
        parts.append(f"max_input={agent_op.max_input_tokens:,}")
    limits = agent_op.limits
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
        cp = protocol.context_policy
        parts.append(f"fit=`{cp.output_fit.value}`")
        parts.append(f"overflow=`{cp.overflow}`")
        parts.append(f"reserve={cp.context_reserve}")
        if cp.output_budget is not None:
            ob = cp.output_budget
            parts.append(f"out_budget=max({ob.minimum}, ref)*{ob.multiplier}+{ob.reserve}")
    cohort = protocol.cohort
    if cohort.groups or cohort.order.value != "source" or cohort.limit_stage.value != "candidates":
        parts.append(f"cohort=`{cohort.order.value}`/`{cohort.limit_stage.value}` ({len(cohort.groups)} groups)")
    return "; ".join(parts) or "serving window"


def render_benchmark_block(benchmark_names: tuple[str, ...], root: Path, ref: str) -> str:
    catalog = evaluation_benchmarks()
    owners = benchmark_modules()
    variant_rows: list[tuple[str, ...]] = []
    source_rows: list[tuple[str, ...]] = []
    seen_sources: set[tuple[str, str, str]] = set()
    code_links: dict[str, str] = {}

    for name in benchmark_names:
        if name not in catalog:
            raise KeyError(f"benchmark {name!r} is not in the evaluation catalog")
        benchmark = catalog[name]
        for module in owners.get(name, ()):
            mod_file = getattr(module, "__file__", None)
            if mod_file is not None:
                rel = Path(mod_file).resolve().relative_to(root.resolve()).as_posix()
                code_links.setdefault(f"Benchmark module (`{name}`)", code_link(resolve_anchor(rel, root), ref=ref))

        for variant in benchmark.variants:
            sources = benchmark.resolve(variant.protocol, variant.num_fewshot, variant.prompt_format)
            dataset = sources[0].config
            assert dataset is not None
            protocol = dataset.protocol
            population = sum(s.config.protocol.expected_population for s in sources if s.config is not None)
            resp_sel = _response_selection(dataset.item_builder)

            src_kind, src_desc = _format_source(dataset.recipe.source)
            src_key = (name, src_kind, src_desc)
            if src_key not in seen_sources:
                seen_sources.add(src_key)
                restriction = sources[0].info.data_restriction.value
                source_rows.append(
                    (f"`{name}`", src_kind, src_desc, f"{population:,}", f"`{restriction}`", f"`{dataset.version}`")
                )

            if (conv_anchor := callable_anchor(dataset.recipe.convert, root)) is not None:
                code_links.setdefault("Converter", code_link(conv_anchor, ref=ref))
            if (item_anchor := callable_anchor(dataset.item_builder, root)) is not None:
                code_links.setdefault("Item builder", code_link(item_anchor, ref=ref))
            harbor_conv, edits = _harbor_conversion_details(dataset.recipe.convert)
            if harbor_conv is not None:
                if (rule_anchor := callable_anchor(harbor_conv.rule, root)) is not None:
                    code_links.setdefault("Harbor grading rule", code_link(rule_anchor, ref=ref))
                if edits:
                    edited_files = sorted(
                        {
                            e.path if isinstance(e, PackageEdit) else e.target
                            for e in edits
                            if isinstance(e, (PackageEdit, PackageCopy))
                        }
                    )
                    code_links.setdefault(
                        f"Harbor package edits (`{name}/{variant.protocol}`)",
                        f"{len(edits)} edits ({', '.join(f'`{p}`' for p in edited_files)})",
                    )

            op_desc = f"`{protocol.operation.value}`"
            if dataset.agent is not None:
                op_desc = _format_agent_details(dataset.agent)
            elif resp_sel is not None:
                op_desc += f", response=`{resp_sel}`"

            trials = f"{protocol.trials.count}" + (
                f" (seed {protocol.trials.seed})" if protocol.trials.seed is not None else ""
            )
            variant_rows.append(
                (
                    f"`{name}`",
                    f"`{variant.protocol}`",
                    op_desc,
                    "-" if variant.num_fewshot is None else str(variant.num_fewshot),
                    trials,
                    _format_sampling(protocol),
                    _format_context_and_cohort(protocol),
                    "yes" if protocol.requires_judge else "no",
                    _format_metrics(protocol),
                )
            )

    sections = [
        "### Pinned Sources\n\n"
        + _md_table(
            ("Benchmark", "Source kind", "Upstream pin", "Population", "Data restriction", "Recipe version"),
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
        "### Code Provenance\n\n" + _md_table(("Component", "Code reference"), [(k, v) for k, v in code_links.items()]),
    ]
    return "\n\n".join(sections)


def render_benchmarks_index(docs_dir: Path, policy: Policy | None) -> str:
    family_map = _benchmark_family_map(docs_dir)
    policy_benchmarks = {e.benchmark for e in policy.evaluations} if policy is not None else set()
    by_doc: dict[Path, list[str]] = {}
    for bench, path in family_map.items():
        by_doc.setdefault(path, []).append(bench)

    catalog = evaluation_benchmarks()
    rows: list[tuple[str, ...]] = []
    for path, benches in sorted(by_doc.items(), key=lambda pair: pair[0].stem):
        operations: list[str] = []
        judged = False
        for bench in benches:
            if bench not in catalog:
                continue
            for variant in catalog[bench].variants:
                dataset = catalog[bench].resolve(variant.protocol, variant.num_fewshot, variant.prompt_format)[0].config
                assert dataset is not None
                op = dataset.agent.harness.kind if dataset.agent is not None else dataset.protocol.operation.value
                if op not in operations:
                    operations.append(op)
                judged |= dataset.protocol.requires_judge
        in_policy = "yes" if any(b in policy_benchmarks for b in benches) else "-"
        rows.append(
            (
                f"[`{path.stem}`]({path.name})",
                ", ".join(f"`{b}`" for b in sorted(benches)),
                ", ".join(f"`{op}`" for op in operations),
                "yes" if judged else "no",
                in_policy,
            )
        )
    if not rows:
        return "_No benchmark family documents found._"
    return _md_table(("Family", "Catalog benchmarks", "Operations / harnesses", "Judge", "In policy"), rows)


# ---------------------------------------------------------------------------
# Layer 4: Policy release block renderers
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
            f"length stops `> {thresholds.max_length_stop_fraction:.0%}`, "
            f"scored `< {thresholds.min_scored_fraction:.0%}`",
        ),
        ("Evaluations per server", str(policy.evaluations_per_server)),
        ("Smoke limit", str(policy.smoke_limit)),
        ("Definitions in code", f"{policy_py}, {evals_yaml}"),
    ]
    return _md_table(("Property", "Value"), rows)


def render_policy_baselines(policy: Policy, docs_dir: Path) -> str:
    catalog = models()
    models_dir = docs_dir / "models"
    rows: list[tuple[str, ...]] = []
    for key in policy.baselines:
        model = catalog[key]
        doc_path = models_dir / f"{key}.md"
        key_cell = f"[`{key}`](../models/{key}.md)" if doc_path.exists() else f"`{key}`"
        excl = [ev for (m, ev) in policy.exclusions if m == key]
        rows.append(
            (
                key_cell,
                _hf_link(model.location, model.revision),
                _model_window_str(model),
                _vllm_summary(model),
                _thinking_off_summary(model),
                ", ".join(f"`{e}`" for e in excl) if excl else "-",
            )
        )
    return _md_table(
        ("Baseline", "Pinned checkpoint", "Serving window", "vLLM runtime", "Thinking-off request", "Exclusions"),
        rows,
    )


def render_policy_evaluations(policy: Policy, docs_dir: Path) -> str:
    catalog = models()
    reference_model = catalog[policy.baselines[0]]
    family_map = _benchmark_family_map(docs_dir)
    rows: list[tuple[str, ...]] = []
    for evaluation in policy.evaluations:
        dataset = selection_dataset(evaluation, prompt_format(reference_model))
        protocol = dataset.protocol
        sampling = protocol.sampling
        context = evaluation_context_window(reference_model, evaluation)
        context_cell = _fmt_int(context) if context is not None else "model window"
        seed = evaluation.run.seed if evaluation.run.seed is not None else protocol.trials.seed

        bench_doc = family_map.get(evaluation.benchmark)
        bench_cell = (
            f"[`{evaluation.benchmark}`](../benchmarks/{bench_doc.name})"
            if bench_doc is not None
            else f"`{evaluation.benchmark}`"
        )
        runs_as = f"`{dataset.protocol_name}` / `{protocol.operation.value}`"
        if dataset.agent is not None:
            runs_as = f"`{dataset.protocol_name}` / `{dataset.agent.harness.kind}`"

        if sampling is not None and protocol.operation in CHAT_OPERATIONS:
            think = _thinking_summary(served_chat_template_kwargs(sampling.chat_template_kwargs, {}, {}))
        else:
            think = "-"

        proto_cap = sampling.max_tokens if sampling is not None else None
        run_cap = evaluation.run.max_tokens
        effective_cap = min(c for c in (proto_cap, run_cap) if c is not None) if (proto_cap or run_cap) else None

        judge = evaluation.run.judge
        judge_cell = f"`{judge.deployment}:{judge.default_model}`" if judge is not None else "-"
        rows.append(
            (
                f"`{evaluation.name}`",
                bench_cell,
                runs_as,
                context_cell,
                _fmt_int(effective_cap),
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
# Block dispatch, evidence checks, sync, and verification
# ---------------------------------------------------------------------------


def render_block(
    block_id: str,
    *,
    frontmatter: Mapping[str, Any],
    policy: Policy | None,
    docs_dir: Path,
    root: Path,
    ref: str,
) -> str:
    """Render one managed ``<!-- BEGIN GENERATED: <block_id> -->`` block from live code."""
    if block_id == "runtime:retries-and-errors":
        return render_runtime_retries(root, ref)
    if block_id == "runtime:harnesses":
        return render_runtime_harnesses(root, ref)
    if block_id == "runtime:compliance":
        return render_runtime_compliance(root, ref)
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
        return render_benchmark_block(declared, root, ref)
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


def _check_evidence(frontmatter: Mapping[str, Any], body: str) -> tuple[str, ...]:
    """Validate internal_evidence frontmatter, forbid private URLs in public body, and require links on caveats."""
    errors: list[str] = []

    raw_internal = frontmatter.get("internal_evidence")
    if raw_internal is not None:
        if not isinstance(raw_internal, list):
            errors.append("internal_evidence frontmatter must be a list of mappings")
        else:
            for index, entry in enumerate(raw_internal):
                if not isinstance(entry, Mapping):
                    errors.append(f"internal_evidence[{index}] must be a mapping")
                    continue
                kind = entry.get("kind")
                if kind not in _INTERNAL_EVIDENCE_KINDS:
                    errors.append(f"internal_evidence[{index}].kind {kind!r} not in {sorted(_INTERNAL_EVIDENCE_KINDS)}")
                if not (entry.get("url") or entry.get("ref")):
                    errors.append(f"internal_evidence[{index}] must specify 'url' or 'ref'")

    in_fence = False
    current_h2: str | None = None
    active_bullet: list[str] | None = None

    def flush_bullet() -> None:
        nonlocal active_bullet
        if active_bullet is None or current_h2 is None:
            active_bullet = None
            return
        bullet_text = " ".join(active_bullet)
        if _MARKDOWN_LINK_RE.search(bullet_text) is None:
            preview = bullet_text[:72] + ("..." if len(bullet_text) > 72 else "")
            errors.append(
                f"unsubstantiated bullet under {current_h2!r}: {preview!r}; "
                "add a public code, PR/issue, measurement, or paper citation"
            )
        active_bullet = None

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_bullet()
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        for match in _PRIVATE_BODY_RE.finditer(line):
            errors.append(
                f"private link {match.group(0)!r} in public doc body; move to internal_evidence frontmatter "
                "and cite a public code, GitHub, or release artifact link in the body"
            )

        heading = _HEADING_RE.match(line)
        if heading is not None:
            flush_bullet()
            level = len(heading.group(1))
            if level <= 2:
                current_h2 = heading.group(2).strip() if level == 2 else None
            continue

        if current_h2 is not None and current_h2.lower() in _EVIDENCE_SECTIONS:
            if line.startswith("- "):
                flush_bullet()
                active_bullet = [line[2:].strip()]
            elif active_bullet is not None and line.startswith(("  ", "\t")) and stripped:
                active_bullet.append(stripped)
            elif not stripped:
                flush_bullet()

    flush_bullet()
    return tuple(errors)


def sync_doc(
    path: Path,
    *,
    policy: Policy | None,
    docs_dir: Path,
    root: Path,
    ref: str = DEFAULT_REF,
    update_anchors: bool = False,
) -> tuple[str, DocCheckResult]:
    """Render all generated blocks and verify (or refresh) code anchors for one Markdown file."""
    original = path.read_text(encoding="utf-8")
    frontmatter, body = parse_frontmatter(original)
    anchor_errors: list[str] = []
    updated_anchors: list[dict[str, Any]] = []

    for anchor in _parse_anchors(frontmatter):
        try:
            resolved = resolve_anchor(anchor.target, root)
        except (FileNotFoundError, KeyError, ValueError) as error:
            anchor_errors.append(f"unresolved anchor {anchor.target!r}: {error}")
            updated_anchors.append(
                {"target": anchor.target, **({"sha256": anchor.sha256} if anchor.sha256 is not None else {})}
            )
            continue
        if anchor.sha256 is not None and anchor.sha256 != resolved.sha256:
            if update_anchors:
                updated_anchors.append({"target": anchor.target, "sha256": resolved.sha256})
            else:
                anchor_errors.append(
                    f"anchor {anchor.target!r} changed (recorded {anchor.sha256[:12]}, current {resolved.sha256[:12]}); "
                    f"verify prose in {path.name} and run with --update-anchors"
                )
                updated_anchors.append({"target": anchor.target, "sha256": anchor.sha256})
        else:
            entry: dict[str, Any] = {"target": anchor.target}
            if anchor.sha256 is not None:
                entry["sha256"] = anchor.sha256
            updated_anchors.append(entry)

    if updated_anchors and update_anchors:
        frontmatter = {**frontmatter, "code_anchors": updated_anchors}

    stale_blocks: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        block_id = match.group("id")
        rendered = render_block(
            block_id,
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

    new_body = _BLOCK_RE.sub(_replace, body)
    new_text = render_frontmatter(frontmatter) + new_body
    evidence_errors = _check_evidence(frontmatter, new_body)
    result = DocCheckResult(
        path=path,
        stale_blocks=tuple(stale_blocks),
        anchor_errors=tuple(anchor_errors),
        evidence_errors=evidence_errors,
    )
    return new_text, result


def check_docs(
    docs_dir: Path,
    *,
    policy: Policy | None,
    root: Path,
    ref: str = DEFAULT_REF,
    require_all_baselines: bool = False,
    require_all_benchmarks: bool = False,
) -> tuple[DocCheckResult, ...]:
    """Check every Markdown file under ``docs_dir`` for stale blocks, anchor drift, and policy coverage."""
    results: list[DocCheckResult] = []
    for path in sorted(docs_dir.rglob("*.md")):
        _, result = sync_doc(path, policy=policy, docs_dir=docs_dir, root=root, ref=ref, update_anchors=False)
        results.append(result)

    if policy is not None and require_all_baselines:
        missing_models = [key for key in policy.baselines if not (docs_dir / "models" / f"{key}.md").is_file()]
        if missing_models:
            results.append(
                DocCheckResult(
                    path=docs_dir / "models",
                    anchor_errors=tuple(f"missing baseline model doc: {key}.md" for key in missing_models),
                )
            )
    if policy is not None and require_all_benchmarks:
        family_map = _benchmark_family_map(docs_dir)
        missing_benches = sorted({e.benchmark for e in policy.evaluations} - set(family_map))
        if missing_benches:
            results.append(
                DocCheckResult(
                    path=docs_dir / "benchmarks",
                    anchor_errors=tuple(f"missing benchmark doc covering {bench!r}" for bench in missing_benches),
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
    changed: list[Path] = []
    for path in sorted(docs_dir.rglob("*.md")):
        original = path.read_text(encoding="utf-8")
        new_text, result = sync_doc(
            path,
            policy=policy,
            docs_dir=docs_dir,
            root=root,
            ref=ref,
            update_anchors=update_anchors,
        )
        if result.anchor_errors:
            raise ValueError(f"{path}: " + "; ".join(result.anchor_errors))
        if new_text != original:
            path.write_text(new_text, encoding="utf-8")
            changed.append(path)
    return tuple(changed)
