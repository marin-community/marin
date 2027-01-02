# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert task-curation declarations from the current checkout into Atlas v2 specs."""

import hashlib
import inspect
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fsspec
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseReceipt
from finestore.rl.licenses import LicenseEvidence as FinestoreLicenseEvidence
from taskcompendium.pipeline.fingerprints import callable_identity, callable_module

from experiments.post_training.atlas_v2.models import (
    ATLAS_TASK_ROW_VERSION,
    ConverterSpec,
    EnvSpec,
    GraderSpec,
    GraderType,
    RLSource,
    SourceFormat,
    SourceType,
    UpstreamHost,
    UpstreamPin,
    sha256_bytes,
    sha256_json,
)
from experiments.evaluation.preparation import EvaluationCorpusRecipe
from experiments.post_training.atlas_v2.stages.license_check import LicenseEvidence
from experiments.post_training.task_curation.images.build import identity_digest
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource
from experiments.post_training.task_curation.source import RlDataSource, UndeclaredSourceUseError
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


_DECLARED_FORMATS = {
    "parquet": SourceFormat.PARQUET,
    "jsonl": SourceFormat.JSONL,
    "json": SourceFormat.JSONL,
    "csv": SourceFormat.CSV,
    "xml": SourceFormat.XML,
    "generated": SourceFormat.GENERATED,
    "harbor": SourceFormat.HARBOR,
}


def _infer_source_format(
    decl: dict[str, Any], task_format: str | None, declared_source: Any | None = None
) -> SourceFormat:
    """Read the format the declaration's own source object states, then fall back to the row files.

    ``HfSource``/``UrlSource``/``HarborRepoSource`` each carry the ``SourceFormat`` their recipe reads,
    and only that value describes the archived bytes: a CSV release, a wheel whose rows the recipe's
    ``read`` yields, or a set of Harbor package archives. Guessing parquet from the task format
    mislabels every non-parquet release.
    """
    declared = getattr(getattr(declared_source, "format", None), "value", None)
    if isinstance(declared, str) and declared in _DECLARED_FORMATS:
        return _DECLARED_FORMATS[declared]
    if task_format and task_format.lower() == "harbor":
        return SourceFormat.HARBOR
    pipeline = decl.get("pipeline")
    if isinstance(pipeline, dict):
        files = pipeline.get("files") or []
        if any(str(f).endswith((".jsonl", ".json")) for f in files):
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


def _declared_source_type(decl: dict[str, Any], intended_use: str) -> SourceType:
    """Resolve the declaration's canonical type the way the served catalog does."""
    declared = str(decl.get("type") or "").strip().lower()
    family = str(decl.get("family") or "").strip().lower()
    use = intended_use.strip().lower()
    if declared == "sft" or family == "sft":
        return SourceType.SFT
    if declared == "eval" or use == "eval":
        return SourceType.EVAL
    if declared in {"alignment", "rlhf"}:
        return SourceType.RLHF
    if declared in {"rlvr", "agentic", ""}:
        return SourceType.RLVR
    raise ValueError(f"{decl.get('id')}: unrecognized declared source type {declared!r}")


def declared_intended_use(source: RlDataSource[Any]) -> str:
    """Read the use the source declaration states, refusing a source that states none."""
    try:
        return source.intended_use.value
    except UndeclaredSourceUseError as error:
        raise UndeclaredSourceUseError(
            f"{source.info.id}: the catalog declaration states no intended use; "
            "Atlas never promotes a source whose use it has to guess"
        ) from error


def declared_source_tags(source: RlDataSource[Any]) -> tuple[str, ...]:
    """Read the tags the source declaration states; an untagged declaration states none."""
    return tuple(source.declaration.tags)


def _curation_recipe(source: RlDataSource[Any]) -> CurationRecipe | None:
    """Return the CurationRecipe a declaration wraps, including an evaluation corpus recipe."""
    config = source.config
    if isinstance(config, EvaluationCorpusRecipe):
        config = config.recipe
    return config if isinstance(config, CurationRecipe) else None


def convert_rl_data_source(source: RlDataSource[Any], *, spec_commit_sha: str) -> RLSource:
    """Bind one declaration to the code and grader configuration in this checkout."""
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
        "task_row_version": ATLAS_TASK_ROW_VERSION,
        "files": list(pipeline.get("files") or []),
        "build_path": str(info.build_path),
        "task_format": task_format,
        "config_type": type(source.config).__name__ if source.config is not None else None,
    }
    grader_config: dict[str, Any] = {"family": decl.get("family"), "turns": decl.get("turns")}
    recipe = _curation_recipe(source)
    if recipe is not None:
        declared_files = [str(name) for name in recipe.source.files]
        declared_files.extend(str(name) for extra in (recipe.inputs or {}).values() for name in extra.files)
        converter_config["files"] = sorted(dict.fromkeys(declared_files))
        input_upstreams = [
            {
                "name": name,
                "repo": extra.repo,
                "revision": extra.revision,
                "files": list(extra.files),
            }
            for name, extra in sorted((recipe.inputs or {}).items())
            if isinstance(extra, HfSource)
            and (extra.repo, extra.revision)
            != (getattr(recipe.source, "repo", None), getattr(recipe.source, "revision", None))
        ]
        if input_upstreams:
            converter_config["input_upstreams"] = input_upstreams
        converter_config["callable"] = callable_identity(recipe.convert)
        converter_module = sys.modules[callable_module(recipe.convert)]
        converter_config["module_sha256"] = sha256_bytes(Path(inspect.getfile(converter_module)).read_bytes())
        if recipe.grader is not None:
            grader_config["environment"] = recipe.grader.image or identity_digest(recipe.grader)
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
        source_format=_infer_source_format(
            decl, task_format, getattr(recipe, "source", None)
        ),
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

    intended_use = declared_intended_use(source)
    license_receipt = info.license_receipt
    return RLSource(
        source_id=source_id,
        upstream=upstream,
        converter=converter,
        grader=grader,
        spec_commit_sha=spec_commit_sha,
        intended_use=intended_use,
        declared_tags=declared_source_tags(source),
        env_spec=env_spec,
        license_sha256=sha256_json(license_receipt.model_dump(mode="json")) if license_receipt is not None else None,
        # An alignment declaration is tagged alignment but carries intended_use=train, and the
        # fallback would read that as RLVR while the catalog serves RLHF; resolve it here.
        source_type=_declared_source_type(decl, intended_use),
    )


class DeclarationLicenseFetcher:
    """Read each source's pinned curation receipt without inferring grants from tags.

    A declaration that states no receipt has its license established at ingest time from the card
    the source pins, the way every receipt-bearing declaration records it: the card's own
    ``license:`` line is quoted with the card's SHA-256. A card that states no license stays
    unresolved rather than being guessed.
    """

    def __init__(self, sources: Mapping[str, RlDataSource[Any]]) -> None:
        self._sources = sources

    def fetch(self, upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence:
        receipt = self._sources[source_id].info.license_receipt
        # A receipt is pinned per source_id at one upstream revision. A GitHub tarball declaration
        # names the archive as its upstream repo, so the receipt's revision appears in that name
        # instead of equalling the pin digest; both forms record the same source at the same pin.
        if receipt is None or (
            receipt.source_id != source_id
            or (receipt.revision != upstream.revision and receipt.revision not in upstream.repo)
        ):
            return (
                card_license_evidence(upstream, source_id=source_id)
                or harbor_hub_license_evidence(upstream, source_id=source_id)
                or LicenseEvidence((), None, requires_receipt=True)
            )
        return LicenseEvidence(
            receipt.license_ids,
            receipt.evidence[0].url if receipt.evidence else None,
            pinned_receipt=receipt,
            requires_receipt=True,
        )


def _card_license_line(text: str) -> str | None:
    """The dataset card's declared license line, or None when the card states none."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("license:"):
            return stripped
    return None


def card_license_evidence(upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence | None:
    """Build a receipt from the source's own pinned card; None when it declares no license."""
    if upstream.host is not UpstreamHost.HF:
        return None
    url = f"https://huggingface.co/datasets/{upstream.repo}/resolve/{upstream.revision}/README.md"
    with fsspec.open(url, "rb").open() as reader:
        body = reader.read()
    line = _card_license_line(body.decode("utf-8", errors="replace"))
    if line is None:
        return None
    license_id = line.split(":", 1)[1].strip().split()[0].lower()
    if not license_id:
        return None
    receipt = LicenseReceipt(
        source_id=source_id,
        dataset_id=upstream.repo,
        revision=upstream.revision,
        resolved_at=datetime.now(UTC).isoformat(),
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            FinestoreLicenseEvidence(
                url=url,
                kind="readme_license",
                sha256=hashlib.sha256(body).hexdigest(),
                license_ids=[license_id],
                quoted_lines=[line],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )
    return LicenseEvidence(
        receipt.license_ids,
        url,
        pinned_receipt=receipt,
        requires_receipt=True,
    )



HARBOR_HUB_PUBLISHER_LICENSES: dict[str, tuple[str, str, str]] = {
    "terminal-bench/terminal-bench-2-1": (
        "harbor-framework/terminal-bench-2-1",
        "12b7565679ce5006230b820666353673a133db93",
        "Apache License",
    ),
}
"""Publisher repository, pinned commit and licence quote for Harbor Hub releases whose card states no licence."""


def harbor_hub_license_evidence(upstream: UpstreamPin, *, source_id: str) -> LicenseEvidence | None:
    """Resolve a Harbor Hub release's publisher licence from the repository's pinned LICENSE file."""
    pin = HARBOR_HUB_PUBLISHER_LICENSES.get(upstream.repo)
    if pin is None:
        return None
    repository, commit, quote = pin
    url = f"https://raw.githubusercontent.com/{repository}/{commit}/LICENSE"
    with fsspec.open(url, "rb").open() as reader:
        body = reader.read()
    if b"Apache License" not in body:
        return None
    receipt = LicenseReceipt(
        source_id=source_id,
        dataset_id=upstream.repo,
        revision=upstream.revision,
        resolved_at=datetime.now(UTC).isoformat(),
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            FinestoreLicenseEvidence(
                url=url,
                kind="licence_file",
                sha256=hashlib.sha256(body).hexdigest(),
                license_ids=["apache-2.0"],
                quoted_lines=[quote],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )
    return LicenseEvidence(
        receipt.license_ids,
        url,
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
    """Convert the checkout's RlDataSource declarations to Atlas v2 specs.

    A declaration that states no intended use has no spec: every undeclared source
    is reported together so the catalog author can declare it (or narrow the
    request to specific ``source_ids``) instead of the release quietly promoting
    it as training data.
    """
    raw_sources = all_sources()
    selected_ids = set(source_ids) if source_ids is not None else None

    specs: list[RLSource] = []
    undeclared: list[str] = []
    for sid in sorted(raw_sources.keys()):
        if selected_ids is not None and sid not in selected_ids:
            continue
        src = raw_sources[sid]
        if not include_benchmarks and src.declaration.is_benchmark:
            continue
        try:
            specs.append(convert_rl_data_source(src, spec_commit_sha=spec_commit_sha))
        except UndeclaredSourceUseError as error:
            undeclared.append(str(error))
    if undeclared:
        raise ValueError(f"{len(undeclared)} catalog declaration(s) state no intended use: " + "; ".join(undeclared))
    return specs
