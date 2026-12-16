# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build and publish eval policy releases."""

import hashlib
import subprocess
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from evalrecords.policy_release import (
    PolicyEvalSpec,
    PolicyFormatSpec,
    PolicyRelease,
    ReleasedRun,
    record_sha256,
    release_path,
    release_tag,
    strip_agent_budgets,
)
from evalrecords.records import (
    CuratedAgentRef,
    EvalRunRecord,
    PromptFormat,
    evaluation_identity,
    read_record,
    record_path,
)
from evalrecords.rollout_results import score_curated_record
from finestore.reader import ReadView
from rigging.filesystem.conditional_object import ConditionalWriteError, conditional_object
from rigging.filesystem.factory import open_url
from rigging.provenance import git_output

from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.curated import (
    CURATED_EVAL_RUNTIME,
    agent_harness_for,
    record_ref_for,
    resolve_selection,
    selected_sources,
    selection_dataset,
    settings_for,
)
from experiments.evaluation.policy.identity import PlannedEvaluation
from experiments.evaluation.policy.plan import (
    carried_runs,
    discover_runs,
    plan_evaluations,
    prepare_model,
    select_evaluations,
)
from experiments.evaluation.policy.schema import Policy
from experiments.evaluation.policy.verify import newest_compliant, partial_coverage_warnings

EVALUATION_CODE = (
    "experiments/evaluation",
    "lib/evalrecords",
    "lib/finestore",
    "lib/marin/src/marin/evaluation",
    "lib/marin/src/marin/inference",
    "lib/marin/src/marin/rollouts",
    "lib/rolloutengine",
    "lib/taskcompendium",
    "lib/verifyit",
)

_MANIFEST_SEPARATOR = "\n--- manifest ---\n"


def policy_eval_specs(policy: Policy) -> dict[str, PolicyEvalSpec]:
    """Build frozen per-evaluation verification specs for a policy at the current commit."""
    benchmark_catalog = evaluation_benchmarks()
    specs: dict[str, PolicyEvalSpec] = {}
    for evaluation in policy.evaluations:
        if evaluation.benchmark not in benchmark_catalog:
            raise ValueError(f"{evaluation.name}: unknown evaluation benchmark {evaluation.benchmark!r}")
        formats: dict[str, PolicyFormatSpec] = {}
        for fmt in PromptFormat:
            try:
                dataset = selection_dataset(evaluation, fmt)
                protocol = resolve_selection(evaluation, fmt)
            except ValueError:
                continue
            selected_sources(protocol)
            settings = settings_for(evaluation, protocol, None, None, None, None, None, None)
            agent_info = agent_harness_for(protocol)
            agent_ref = (
                CuratedAgentRef(harness=agent_info[0], revision=agent_info[1], max_input_tokens=1, max_output_tokens=1)
                if agent_info is not None
                else None
            )
            eval_ref = record_ref_for(evaluation, protocol, settings, agent_ref)
            formats[fmt.value] = PolicyFormatSpec(
                identity=strip_agent_budgets(evaluation_identity(eval_ref)),
                protocol_context_window=dataset.protocol.context_window,
                agent_max_input_tokens=agent_info[2] if agent_info is not None else None,
                agent_max_output_tokens=agent_info[3] if agent_info is not None else None,
            )
        if not formats:
            raise ValueError(f"{evaluation.name}: resolved for neither chat nor completion prompt format")
        specs[evaluation.name] = PolicyEvalSpec(eval_runtime=CURATED_EVAL_RUNTIME, formats=formats)
    return specs


def tagged_commit(version: str, root: Path) -> str | None:
    """Return the commit ``origin``'s release tag for ``version`` points at, or None if unreleased."""
    tag = f"refs/tags/{release_tag(version)}"
    lines = dict(
        reversed(line.split("\t")) for line in git_output(["ls-remote", "origin", tag, f"{tag}^{{}}"], root).splitlines()
    )
    return lines.get(f"{tag}^{{}}", lines.get(tag))


def read_release(version: str, root: Path) -> PolicyRelease:
    """Read the manifest and check its version, tagged commit, and tag digest."""
    commit = tagged_commit(version, root)
    if commit is None:
        raise ValueError(f"{version} is not released: origin has no tag {release_tag(version)}")
    path = release_path(version)
    try:
        with open_url(path, "rb") as handle:
            raw = handle.read()
    except FileNotFoundError:
        raise ValueError(
            f"{version} is tagged at {commit[:12]} but manifest {path} is missing; "
            f"re-run `policy release --policy {version}` to write the tagged manifest"
        ) from None
    expected_digest, _ = _remote_tag_payload(release_tag(version), root)
    actual_digest = hashlib.sha256(raw).hexdigest()
    if expected_digest is not None and actual_digest != expected_digest:
        raise ValueError(f"{path} has sha256 {actual_digest}, not the tagged {expected_digest}")
    release = PolicyRelease.model_validate_json(raw)
    if (release.version, release.commit) != (version, commit):
        raise ValueError(f"{path} is {release.version} at {release.commit}, not the tagged {commit}")
    return release


@dataclass(frozen=True)
class ReleaseCandidate:
    """Candidate release manifest with missing pairs, warnings, and evaluation-code diffs since older runs."""

    release: PolicyRelease
    missing: tuple[str, ...]
    warnings: tuple[str, ...]
    changes: Mapping[str, str]


def _released_run(model: str, planned: PlannedEvaluation, record: EvalRunRecord) -> ReleasedRun:
    token = ReadView(record.results_path).token
    assert token is not None, "a compliant run has an archive"
    return ReleasedRun(
        model=model,
        evaluation=planned.name,
        run_id=record.run_id,
        records_prefix=planned.records_prefix,
        inputs_digest=planned.inputs_digest,
        commit=record.provenance.git_sha,
        record_sha256=record_sha256(planned.records_prefix, record.run_id),
        archive_version=token.version,
    )


def release_candidate(
    policy: Policy,
    root: Path,
    *,
    outside_history: Collection[str] = (),
    records_prefix: str | None = None,
) -> ReleaseCandidate:
    """Select one compliant full run per baseline and evaluation to pin at HEAD."""
    head = git_output(["rev-parse", "HEAD"], root)
    base_release = read_release(policy.base, root) if policy.base is not None else None
    ancestor_cache: dict[str, bool] = {}

    def _in_history(commit: str) -> bool:
        if commit in outside_history:
            return True
        if commit not in ancestor_cache:
            ancestor_cache[commit] = is_ancestor(commit, head, root)
        return ancestor_cache[commit]

    runs: list[ReleasedRun] = []
    missing: list[str] = []
    warnings: list[str] = []
    for name in policy.baselines:
        model = prepare_model(policy.baseline(name))
        selected = select_evaluations(policy, model, baseline=True)
        planned = plan_evaluations(policy, selected, limit=None, records_prefix=records_prefix)
        carried = carried_runs(policy, name, planned, baseline=True, base_release=base_release)
        runs.extend(carried.values())
        if base_release is not None:
            for item in planned:
                carried_run = carried.get(item.name)
                if carried_run is None:
                    continue
                is_agent = item.eval_ref.curated is not None and item.eval_ref.curated.agent is not None
                base_cap = (
                    base_release.max_agent_infra_failure_fraction
                    if is_agent
                    else base_release.max_chat_infra_failure_fraction
                )
                if base_cap > 0.0:
                    scored = score_curated_record(
                        read_record(record_path(carried_run.records_prefix, carried_run.run_id))
                    )
                    warnings.extend(f"{name} {item.name}: {warning}" for warning in partial_coverage_warnings(scored))
        remaining = tuple(item for item in planned if item.name not in carried)
        runs_by_base = discover_runs(remaining[0].records_prefix, [item.base for item in remaining]) if remaining else {}
        for item in remaining:
            eligible = tuple(
                run
                for run in runs_by_base[item.base]
                if run.record is not None and _in_history(run.record.provenance.git_sha)
            )
            if (hit := newest_compliant(eligible, item, policy)) is None:
                missing.append(f"{name} {item.name}: no compliant full run in HEAD's history or --runs-from")
                continue
            found, check = hit
            assert found.record is not None
            runs.append(_released_run(name, item, found.record))
            warnings.extend(f"{name} {item.name}: {warning}" for warning in check.warnings)

    changes = {
        commit: evaluation_code_changes(commit, head, root) for commit in sorted({run.commit for run in runs} - {head})
    }
    release = PolicyRelease(
        version=policy.version,
        commit=head,
        base=policy.base,
        baselines=policy.baselines,
        evaluations=policy_eval_specs(policy),
        runs=tuple(runs),
        max_chat_infra_failure_fraction=policy.thresholds.max_chat_infra_failure_fraction,
        max_agent_infra_failure_fraction=policy.thresholds.max_agent_infra_failure_fraction,
    )
    return ReleaseCandidate(release=release, missing=tuple(missing), warnings=tuple(warnings), changes=changes)


def evaluation_code_changes(commit: str, head: str, root: Path) -> str:
    """Return commits or diffstat for evaluation code between ``commit`` and ``head``."""
    exists = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=root, capture_output=True)
    if exists.returncode != 0:
        return f"  (commit {commit[:12]} is not in this clone)"
    if is_ancestor(commit, head, root):
        return git_output(["log", "--oneline", f"{commit}..{head}", "--", *EVALUATION_CODE], root)
    return git_output(["diff", "--stat", commit, head, "--", *EVALUATION_CODE], root)


def is_ancestor(commit: str, head: str, root: Path) -> bool:
    """Return whether ``commit`` is an ancestor of ``head``."""
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, head],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return True
    if result.returncode == 1:
        return False
    exists = subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=root, capture_output=True)
    if exists.returncode != 0:
        return False
    raise RuntimeError(f"git merge-base --is-ancestor {commit} {head} failed: {result.stderr.strip()}")


def _format_tag_message(version: str, path: str, digest: str, content: bytes) -> str:
    return f"Eval policy {version}\n\n{path}\nsha256 {digest}{_MANIFEST_SEPARATOR}{content.decode()}"


def _parse_tag_payload(text: str) -> tuple[str | None, bytes | None]:
    header, sep, embedded = text.partition(_MANIFEST_SEPARATOR)
    digest: str | None = None
    for line in header.splitlines():
        if line.startswith("sha256 "):
            digest = line.removeprefix("sha256 ").strip()
            break
    manifest_bytes = embedded.rstrip("\n").encode() if sep else None
    return digest, manifest_bytes


def _remote_tag_payload(tag: str, root: Path) -> tuple[str | None, bytes | None]:
    git_output(["fetch", "-q", "origin", f"refs/tags/{tag}"], root)
    raw = git_output(["cat-file", "-p", "FETCH_HEAD"], root)
    _, _, body = raw.partition("\n\n")
    return _parse_tag_payload(body)


def _local_tag_payload(tag: str, root: Path) -> tuple[str | None, bytes | None]:
    message = git_output(["tag", "-l", "--format=%(contents)", tag], root, check=False)
    return _parse_tag_payload(message)


def pending_release_from_tag(version: str, root: Path) -> tuple[PolicyRelease, str] | None:
    """Return ``(release, digest)`` from ``origin``'s tag when the tag exists without a stored manifest."""
    remote_commit = tagged_commit(version, root)
    if remote_commit is None:
        return None
    if conditional_object(release_path(version)).read() is not None:
        return None
    tag = release_tag(version)
    remote_digest, tag_bytes = _remote_tag_payload(tag, root)
    if remote_digest is None or tag_bytes is None:
        raise ValueError(f"origin tag {tag} at {remote_commit[:12]} has no embedded manifest to replay")
    if hashlib.sha256(tag_bytes).hexdigest() != remote_digest:
        raise ValueError(f"origin tag {tag} embedded manifest does not match its sha256 {remote_digest}")
    release = PolicyRelease.model_validate_json(tag_bytes)
    if (release.version, release.commit) != (version, remote_commit):
        raise ValueError(
            f"origin tag {tag} embeds {release.version} at {release.commit}, not {version} at {remote_commit}"
        )
    return release, remote_digest


def publish(release: PolicyRelease, root: Path) -> str:
    """Push the annotated release tag first, then write the immutable manifest once.

    The annotated tag embeds the manifest JSON and its SHA-256, so retrying an interrupted publish
    replays the exact bytes committed to the tag even if live records changed in the meantime.
    """
    content = release.content()
    digest = hashlib.sha256(content).hexdigest()
    path = release_path(release.version)
    tag = release_tag(release.version)
    manifest = conditional_object(path)

    remote_commit = tagged_commit(release.version, root)
    if remote_commit is not None:
        if remote_commit != release.commit:
            raise ValueError(f"{tag} already points to {remote_commit}, not {release.commit}")
        remote_digest, tag_bytes = _remote_tag_payload(tag, root)
        if remote_digest is None:
            raise ValueError(f"origin tag {tag} has no manifest digest")
        if tag_bytes is not None and hashlib.sha256(tag_bytes).hexdigest() != remote_digest:
            raise ValueError(f"origin tag {tag} embedded manifest does not match its sha256 {remote_digest}")
        existing = manifest.read()
        if existing is not None:
            if remote_digest != digest:
                raise ValueError(f"origin tag {tag} records manifest digest {remote_digest!r}, not {digest!r}")
            if existing.data != content:
                raise ValueError(f"{path} already holds another manifest for {release.version}")
            return remote_digest
        # Interrupted publish: tag exists on origin without a stored manifest. Replay the tag's bytes.
        if tag_bytes is not None:
            content = tag_bytes
            digest = remote_digest
        elif remote_digest != digest:
            raise ValueError(f"origin tag {tag} records manifest digest {remote_digest!r}, not {digest!r}")
    else:
        local_commit = git_output(["rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}"], root, check=False)
        if local_commit:
            if local_commit != release.commit:
                raise ValueError(f"local tag {tag} points to {local_commit}; delete it first")
            local_digest, _ = _local_tag_payload(tag, root)
            if local_digest != digest:
                raise ValueError(
                    f"local tag {tag} records manifest digest {local_digest!r}, not {digest!r}; delete it first"
                )
        else:
            message = _format_tag_message(release.version, path, digest, content)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt") as handle:
                handle.write(message)
                handle.flush()
                git_output(["tag", "-a", "--cleanup=verbatim", tag, release.commit, "-F", handle.name], root)
        git_output(["push", "origin", f"refs/tags/{tag}"], root)

    try:
        manifest.write(content, expected_version=None)
    except ConditionalWriteError:
        existing = manifest.read()
        if existing is None or existing.data != content:
            raise ValueError(f"{path} already holds another manifest for {release.version}") from None
    return digest
