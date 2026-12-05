# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bridge converting real origin/main RlDataSource declarations into Atlas v2 RLSource specs."""

import subprocess
from collections.abc import Sequence
from typing import Any

from experiments.post_training.atlas_v2.models import (
    ConverterSpec,
    EnvSpec,
    GraderSpec,
    GraderType,
    RLSource,
    SourceFormat,
    UpstreamHost,
    UpstreamPin,
)
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.sources import all_sources


def current_git_sha() -> str:
    """Return the current HEAD 40-char git commit SHA."""
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def _infer_host(url: str | None) -> UpstreamHost:
    if not url:
        return UpstreamHost.HF
    lower = url.lower()
    if "github.com" in lower:
        return UpstreamHost.GITHUB
    if "huggingface.co" in lower:
        return UpstreamHost.HF
    if lower.startswith("file://") or lower.startswith("/"):
        return UpstreamHost.LOCAL
    return UpstreamHost.URL


def _infer_source_format(decl: dict[str, Any], task_format: str | None) -> SourceFormat:
    if task_format and task_format.lower() == "harbor":
        return SourceFormat.HARBOR
    pipeline = decl.get("pipeline")
    if isinstance(pipeline, dict):
        files = pipeline.get("files") or []
        if any(str(f).endswith(".jsonl") for f in files):
            return SourceFormat.JSONL
    return SourceFormat.PARQUET


def _infer_grader_type(decl: dict[str, Any]) -> GraderType:
    family = str(decl.get("family") or "").lower()
    src_type = str(decl.get("type") or "").lower()
    tags = {str(t).lower() for t in decl.get("tags") or []}
    if "preference" in family or "no-grader" in tags:
        return GraderType.NO_GRADER
    if "judge" in family or "llm-judge" in tags:
        return GraderType.LLM_JUDGE
    if "code" in family or "swe" in family or "agentic" in tags or "sandbox" in src_type:
        return GraderType.UNIT_TEST
    return GraderType.RULE_BASED


def convert_rl_data_source(source: RlDataSource[Any], *, spec_commit_sha: str) -> RLSource:
    """Convert one origin/main RlDataSource into a canonical Atlas v2 RLSource."""
    decl = source.declaration.model_dump(mode="json")
    info = source.info
    source_id = str(decl["id"])

    pipeline = decl.get("pipeline") if isinstance(decl.get("pipeline"), dict) else {}
    repo = str(decl.get("dataset_id") or pipeline.get("source") or source_id)
    revision = str(decl.get("dataset_revision") or pipeline.get("revision") or "unpinned")
    subpath = str(info.subset) if info.subset else None

    upstream = UpstreamPin(
        host=_infer_host(decl.get("url")),
        repo=repo,
        revision=revision,
        subpath=subpath,
    )

    task_format = str(info.task_format.value) if info.task_format is not None else None
    converter_name = str(pipeline.get("name") or source.name or source_id)
    converter_version = str(pipeline.get("version") or "unversioned")
    converter_config: dict[str, Any] = {
        "files": list(pipeline.get("files") or []),
        "build_path": str(info.build_path),
        "task_format": task_format,
        "config_type": type(source.config).__name__ if source.config is not None else None,
    }
    converter = ConverterSpec(
        name=converter_name,
        source_format=_infer_source_format(decl, task_format),
        version=converter_version,
        config=converter_config,
    )

    daytona_safety = decl.get("daytona_safety")
    env_spec: EnvSpec | None = None
    if daytona_safety and str(daytona_safety) != "not_applicable":
        env_spec = EnvSpec(
            name=f"{source_id}:env",
            version=str(daytona_safety),
            dockerfile=None,
            declared_startup_timeout=60.0,
        )

    grader = GraderSpec(
        name=str(decl.get("family") or "default"),
        grader_type=_infer_grader_type(decl),
        version=converter_version,
        config={"family": decl.get("family"), "turns": decl.get("turns")},
    )

    intended_use = "eval" if decl.get("is_benchmark") else "rl"
    return RLSource(
        source_id=source_id,
        upstream=upstream,
        converter=converter,
        grader=grader,
        spec_commit_sha=spec_commit_sha,
        intended_use=intended_use,
        env_spec=env_spec,
    )


def extract_spdx_licenses_from_tags(tags: Sequence[object]) -> tuple[str, ...]:
    """Extract SPDX license identifiers from ``license:<spdx>`` declaration tags."""
    return tuple(str(t).split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:"))


def extract_declaration_spdx_licenses(source: RlDataSource[Any]) -> tuple[str, ...]:
    """Extract SPDX license identifiers from a real origin/main RlDataSource declaration."""
    decl = source.declaration.model_dump(mode="json")
    tags = decl.get("tags") or []
    return extract_spdx_licenses_from_tags(tags) if isinstance(tags, list) else ()


def load_origin_main_sources(
    *,
    spec_commit_sha: str,
    source_ids: Sequence[str] | None = None,
    include_benchmarks: bool = True,
) -> list[RLSource]:
    """Load real origin/main RlDataSource declarations and convert to Atlas v2 RLSource specs."""
    raw_sources = all_sources()
    selected_ids = set(source_ids) if source_ids is not None else None

    specs: list[RLSource] = []
    for sid in sorted(raw_sources.keys()):
        if selected_ids is not None and sid not in selected_ids:
            continue
        src = raw_sources[sid]
        if not include_benchmarks and src.declaration.is_benchmark:
            continue
        specs.append(convert_rl_data_source(src, spec_commit_sha=spec_commit_sha))
    return specs
