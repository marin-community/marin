# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert task-curation declarations from the current checkout into Atlas v2 specs."""

import inspect
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from taskcompendium.pipeline.fingerprints import callable_identity, callable_module

from experiments.post_training.atlas_v2.models import (
    ATLAS_TASK_ROW_VERSION,
    ConverterSpec,
    EnvSpec,
    GraderSpec,
    GraderType,
    RLSource,
    SourceFormat,
    UpstreamHost,
    UpstreamPin,
    sha256_bytes,
    sha256_json,
)
from experiments.post_training.atlas_v2.stages.license_check import LicenseEvidence
from experiments.post_training.task_curation.images.build import identity_digest
from experiments.post_training.task_curation.pipeline import (
    CurationRecipe,
    HarborArchiveSource,
    HarborRepoSource,
    UrlSource,
)
from experiments.post_training.task_curation.source import RlDataSource
from experiments.post_training.task_curation.sources import all_sources


def current_git_sha(*, ref: str = "HEAD") -> str:
    """Resolve a local Git ref to a commit SHA."""
    res = subprocess.run(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def current_git_branch() -> str | None:
    """Return the current local Git branch name, or None when detached or unavailable."""
    res = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return None
    branch = res.stdout.strip()
    return None if not branch or branch == "HEAD" else branch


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
        if any(str(f).endswith(".whl") for f in files):
            return SourceFormat.GENERATED
        if any(str(f).endswith((".jsonl", ".json")) for f in files):
            return SourceFormat.JSONL
        if any(str(f).endswith(".csv") for f in files):
            return SourceFormat.CSV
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
    """Bind one declaration to the code and grader configuration in this checkout."""
    decl = source.declaration.model_dump(mode="json")
    info = source.info
    source_id = str(decl["id"])

    pipeline = decl.get("pipeline") if isinstance(decl.get("pipeline"), dict) else {}
    repo = str(decl.get("dataset_id") or pipeline.get("source") or source_id)
    revision = str(decl.get("dataset_revision") or pipeline.get("revision") or "unpinned")
    subpath = str(info.subset) if info.subset else None

    recipe = source.config if isinstance(source.config, CurationRecipe) else getattr(source.config, "recipe", None)
    host = _infer_host(decl.get("url"))
    if isinstance(recipe, CurationRecipe) and isinstance(recipe.source, UrlSource):
        # A URL-backed recipe pins its own file: the declaration's dataset id is that file's name, so the
        # url, the sha256 and the staged filename in the recipe are the pin, not a repository.
        upstream = UpstreamPin(
            host=UpstreamHost.URL,
            repo=recipe.source.url,
            revision=recipe.source.sha256,
            subpath=recipe.source.filename,
        )
    elif host == UpstreamHost.URL and decl.get("url"):
        upstream = UpstreamPin(
            host=host,
            repo=str(decl["url"]),
            revision=revision,
            subpath=repo if repo != str(decl["url"]) else subpath,
        )
    else:
        upstream = UpstreamPin(
            host=host,
            repo=repo,
            revision=revision,
            subpath=subpath,
        )

    task_format = str(info.task_format.value) if info.task_format is not None else None
    converter_name = str(pipeline.get("name") or source.name or source_id)
    converter_version = str(pipeline.get("version") or "unversioned")
    converter_config: dict[str, Any] = {
        "task_row_version": ATLAS_TASK_ROW_VERSION,
        "files": list(pipeline.get("files") or []),
        "build_path": str(info.build_path),
        "task_format": task_format,
        "config_type": type(source.config).__name__ if source.config is not None else None,
    }
    grader_config: dict[str, Any] = {"family": decl.get("family"), "turns": decl.get("turns")}
    if isinstance(recipe, CurationRecipe):
        converter_config["callable"] = callable_identity(recipe.convert)
        converter_module = sys.modules[callable_module(recipe.convert)]
        converter_config["module_sha256"] = sha256_bytes(Path(inspect.getfile(converter_module)).read_bytes())
        if recipe.grader is not None:
            grader_config["environment"] = recipe.grader.image or identity_digest(recipe.grader)
        if isinstance(recipe.source, HarborRepoSource | HarborArchiveSource):
            # A Harbor source keeps its task packages under a directory, so stage 2 stages them from there.
            converter_config["source_root"] = recipe.source.root
        if isinstance(recipe.source, HarborArchiveSource) and recipe.source.packages is not None:
            # A registry dataset that lists a subset of the repository names the packages it serves.
            converter_config["source_packages"] = sorted(recipe.source.packages)
        if recipe.controls is not None:
            grader_config["controls"] = {
                "memory_mb": recipe.controls.memory_mb,
                **{
                    name: callable_identity(control)
                    for name, control in (
                        ("golden", recipe.controls.golden),
                        ("negative", recipe.controls.negative),
                        ("negative_reward", recipe.controls.negative_reward),
                    )
                    if control is not None
                },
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
        )

    grader = GraderSpec(
        name=str(decl.get("family") or "default"),
        grader_type=_infer_grader_type(decl),
        version=sha256_json(grader_config),
        config=grader_config,
    )

    intended_use = "eval" if decl.get("is_benchmark") else "train"
    if isinstance(source.config, CurationRecipe) or (source.config is None and info.intended_use is not None):
        intended_use = source.intended_use.value
    license_receipt = info.license_receipt
    return RLSource(
        source_id=source_id,
        upstream=upstream,
        converter=converter,
        grader=grader,
        spec_commit_sha=spec_commit_sha,
        intended_use=intended_use,
        env_spec=env_spec,
        license_sha256=sha256_json(license_receipt.model_dump(mode="json")) if license_receipt is not None else None,
    )


def _pin_uri(upstream: UpstreamPin) -> str:
    """The immutable reference stage 1 examined, recorded on a source that carries no receipt."""
    return f"{upstream.host.value}://{upstream.repo}@{upstream.revision}"


class DeclarationLicenseFetcher:
    """Read each source's pinned curation receipt without inferring grants from tags."""

    def __init__(self, sources: Mapping[str, RlDataSource[Any]]) -> None:
        self._sources = sources

    def fetch(self, upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence:
        receipt = self._sources[source_id].info.license_receipt
        if receipt is None or (receipt.dataset_id, receipt.revision) != (upstream.repo, upstream.revision):
            return LicenseEvidence((), _pin_uri(upstream), requires_receipt=True)
        return LicenseEvidence(
            receipt.license_ids,
            receipt.evidence[0].url if receipt.evidence else None,
            pinned_receipt=receipt,
            requires_receipt=True,
        )


def license_ids_from_tags(tags: Sequence[object]) -> tuple[str, ...]:
    """Extract declared license IDs and markers that require review."""
    out: list[str] = []
    for t in tags:
        if isinstance(t, str) and t.startswith("license:"):
            val = t.split(":", 1)[1].strip()
            if val:
                out.append(val)
    return tuple(out)


def declaration_license_ids(source: RlDataSource[Any]) -> tuple[str, ...]:
    """Return the license IDs and review markers declared for this source."""
    return license_ids_from_tags(source.info.tags)


def load_checkout_sources(
    *,
    spec_commit_sha: str,
    source_ids: Sequence[str] | None = None,
    include_benchmarks: bool = True,
) -> list[RLSource]:
    """Convert the checkout's RlDataSource declarations to Atlas v2 specs."""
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
