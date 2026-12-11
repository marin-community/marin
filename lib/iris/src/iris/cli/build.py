# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Image build commands."""

import contextlib
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import click
from rigging.image_scan import scan_build_context, scan_local_image
from rigging.provenance import Provenance

from iris.cluster.provenance import provenance_to_env
from iris.version import REVISION_DATE_ENV, iris_tree_date

GHCR_DEFAULT_ORG = "marin-community"
DEFAULT_CARGO_PROFILE = "fast"
CARGO_PROFILES = (DEFAULT_CARGO_PROFILE, "release")

# Compression for pushed images and their registry cache. The two must match: a
# mismatch forces BuildKit to recompress every layer when exporting the cache
# (the dominant cost of "exporting cache to registry"), whereas aligned settings
# let it reuse the already-built blobs and let GHCR cross-repo blob-mount them.
PUSH_COMPRESSION = "compression=zstd,compression-level=3"

# Committed files in the build context whose secret-scan findings are fixed
# test keys. They feed only the Rust builder stage, not the published image.
CONTEXT_SCAN_ALLOWED_PATHS = (r"lib/iris/rust/src/auth\.rs",)


def _is_verbose(ctx: click.Context) -> bool:
    """Walk up the Click context chain to find the top-level --verbose flag."""
    while ctx:
        if "verbose" in (ctx.params or {}):
            return ctx.params["verbose"]
        ctx = ctx.parent  # type: ignore[assignment]
    return False


def get_git_provenance(repo_root: Path | None = None) -> Provenance:
    """Get the provenance of the current working tree.

    The tree hash includes staged and unstaged tracked changes. The dirty flag
    also includes untracked files.
    """
    try:
        return Provenance.from_git(repo_root)
    except RuntimeError as e:
        raise click.ClickException(f"Failed to get git provenance. Are you in a git repository? ({e})") from e


def resolve_git_commit(repo_root: Path, ref: str = "HEAD") -> str:
    """Resolve ``ref`` in ``repo_root`` to a pinned full commit SHA."""
    result = subprocess.run(
        ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"cannot resolve {ref}"
        raise click.ClickException(f"Failed to resolve git ref {ref} in {repo_root}: {detail}")
    return result.stdout.strip()


def get_clean_git_provenance(repo_root: Path, *, ref: str = "HEAD") -> Provenance:
    """Get clean build provenance for committed ``ref`` (ignoring working-tree changes)."""
    try:
        return Provenance.from_git_ref(repo_root, ref=ref)
    except RuntimeError as e:
        raise click.ClickException(f"Failed to get git provenance for {ref}. Are you in a git repository? ({e})") from e


def get_git_sha() -> str:
    """Get the short hash of the current tracked worktree."""
    return get_git_provenance().dedup_key


def _versioned_tag(image_base: str, provenance: Provenance, platform: str) -> str:
    version = provenance.dedup_key
    if "," not in platform:
        architecture = platform.rsplit("/", 1)[-1]
        version = f"{version}-{architecture}"
    if provenance.dirty:
        version = f"{version}-dirty"
    return f"{image_base}:{version}"


def _split_image_tag(image: str) -> tuple[str, str | None]:
    """Split an image reference into its repository and optional tag."""
    if "@" in image:
        raise click.ClickException(f"Cannot build directly to a digest reference: {image}")
    final_component_start = image.rfind("/") + 1
    tag_separator = image.rfind(":")
    if tag_separator < final_component_start:
        return image, None
    return image[:tag_separator], image[tag_separator + 1 :]


def _image_repository(image: str) -> str:
    """Remove an optional tag or digest from an image reference."""
    repository, _ = _split_image_tag(image.split("@", 1)[0])
    return repository


def _ghcr_image_reference(image: str, ghcr_org: str) -> str:
    """Return the fully qualified GHCR reference for ``image``."""
    registry, separator, _ = image.partition("/")
    if separator and registry == "ghcr.io":
        return image
    return f"ghcr.io/{ghcr_org}/{image}"


def _cache_export_ref(cache_ref: str, platform: str) -> str:
    """Keep single-platform cache exports from replacing the multiarch cache."""
    platforms = platform.split(",")
    if len(platforms) > 1:
        return cache_ref
    architecture = platforms[0].rsplit("/", 1)[-1]
    return f"{cache_ref}-{architecture}"


def find_marin_root() -> Path:
    """Find the marin monorepo root (contains pyproject.toml + lib/iris)."""
    iris_root = find_iris_root()
    # iris root is lib/iris, marin root is two levels up
    marin_root = iris_root.parent.parent
    if (marin_root / "pyproject.toml").exists() and (marin_root / "lib" / "iris").is_dir():
        return marin_root
    raise click.ClickException("Cannot find marin repo root. Expected lib/iris to be inside a marin workspace.")


def find_iris_root() -> Path:
    """Find the iris package root directory containing the unified Dockerfile.

    Searches in order:
    1. Relative to this file (cli/build.py -> iris root is 4 levels up from src/iris/cli/build.py)
    2. Current working directory
    3. Walking up from cwd until Dockerfile is found
    """
    build_path = Path(__file__).resolve()
    # build.py is at src/iris/cli/build.py, so iris root is 4 levels up
    iris_root = build_path.parent.parent.parent.parent
    if (iris_root / "Dockerfile").exists():
        return iris_root

    cwd = Path.cwd()
    if (cwd / "Dockerfile").exists():
        return cwd

    for parent in cwd.parents:
        if (parent / "Dockerfile").exists():
            return parent

    raise click.ClickException("Cannot find Dockerfile. Run from the iris directory.")


def _resolve_image_name_and_version(
    source_tag: str,
    image_name: str | None = None,
    version: str | None = None,
) -> tuple[str, str]:
    """Extract image name and version from a source tag, using overrides if provided."""
    parts = source_tag.split(":")
    if not image_name:
        image_name = parts[0].split("/")[-1]
    if not version:
        version = parts[1] if len(parts) > 1 else "latest"
    return image_name, version


def push_to_ghcr(
    source_tag: str,
    ghcr_org: str = GHCR_DEFAULT_ORG,
    image_name: str | None = None,
    version: str | None = None,
    verbose: bool = False,
) -> None:
    """Push a local Docker image to GitHub Container Registry (ghcr.io)."""
    image_name, version = _resolve_image_name_and_version(source_tag, image_name, version)
    if version == "latest":
        raise click.ClickException("Refusing to publish a mutable :latest image; set --version to a SHA")
    dest_tag = f"ghcr.io/{ghcr_org}/{image_name}:{version}"

    # Pushed images are public.
    scan_local_image(source_tag)
    click.echo(f"Pushing {source_tag} to ghcr.io/{ghcr_org}...")

    result = subprocess.run(["docker", "tag", source_tag, dest_tag], check=False)
    if result.returncode != 0:
        click.echo(f"Failed to tag image as {dest_tag}", err=True)
        raise SystemExit(1)

    click.echo(f"Pushing to {dest_tag}...")
    push_cmd = ["docker", "push", dest_tag]
    if not verbose:
        push_cmd.insert(2, "--quiet")
    if verbose:
        result = subprocess.run(push_cmd)
    else:
        result = subprocess.run(push_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        click.echo(f"Failed to push to {dest_tag}", err=True)
        if not verbose:
            if result.stdout:
                click.echo(result.stdout, err=True)
            if result.stderr:
                click.echo(result.stderr, err=True)
        raise SystemExit(1)

    click.echo(f"Successfully pushed to {dest_tag}")
    click.echo("\nDone!")


def _has_uncommitted_tracked_changes(repo_root: Path) -> bool:
    """Return True if tracked files in ``repo_root`` have staged or unstaged changes."""
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or "git status failed"
        raise click.ClickException(f"Failed to inspect git status in {repo_root}: {detail}")
    return bool(result.stdout.strip())


def _validate_clean_build(repo_root: Path, *, push: bool) -> None:
    """Check whether tracked files have uncommitted changes before exporting HEAD."""
    if not _has_uncommitted_tracked_changes(repo_root):
        return
    if push:
        raise click.ClickException(
            "Refusing to push an image with uncommitted tracked changes; "
            "commit or stash them first (images are built from a clean HEAD checkout)."
        )
    click.echo(
        "Warning: working tree has uncommitted tracked changes; building from a clean HEAD checkout without them.",
        err=True,
    )


@dataclass(frozen=True)
class CleanBuildContext:
    """Prepared clean checkout, pinned provenance, and revision metadata shared across image builds."""

    repo_root: Path
    iris_root: Path
    dockerfile_path: Path
    revision_date: str
    provenance: Provenance


@contextlib.contextmanager
def clean_build_checkout(repo_root: Path, *, ref: str = "HEAD") -> Iterator[Path]:
    """Export tracked files at ``ref`` into a temporary directory.

    Untracked and gitignored files in the working tree are excluded so stray
    local files cannot enter the Docker build context.
    """
    with tempfile.TemporaryDirectory(prefix="iris-clean-build-") as tmp:
        checkout_dir = Path(tmp) / "repo"
        checkout_dir.mkdir()
        proc = subprocess.Popen(
            ["git", "archive", "--format=tar", ref],
            cwd=repo_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None
        assert proc.stderr is not None
        extract_error: Exception | None = None
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                tar.extractall(checkout_dir, filter="tar")
        except Exception as exc:
            extract_error = exc
        finally:
            proc.stdout.close()
            stderr_bytes = proc.stderr.read()
            proc.stderr.close()
            returncode = proc.wait()

        if returncode != 0:
            detail = stderr_bytes.decode(errors="replace").strip() or "git archive failed"
            raise click.ClickException(f"Failed to export clean checkout for {ref}: {detail}")
        if extract_error is not None:
            raise extract_error
        yield checkout_dir


@contextlib.contextmanager
def prepare_clean_build(
    repo_root: Path,
    *,
    push: bool,
    ref: str = "HEAD",
    ensure_protos: bool = False,
) -> Iterator[CleanBuildContext]:
    """Pin ``ref``, validate clean-build preconditions, and export a temporary checkout."""
    _validate_clean_build(repo_root, push=push)
    commit = resolve_git_commit(repo_root, ref=ref)
    provenance = get_clean_git_provenance(repo_root, ref=commit)
    revision_date = iris_tree_date(repo_root / "lib" / "iris", ref=commit)
    with clean_build_checkout(repo_root, ref=commit) as clean_root:
        clean_iris_root = clean_root / "lib" / "iris"
        if ensure_protos:
            _ensure_protos(clean_iris_root)
        yield CleanBuildContext(
            repo_root=clean_root,
            iris_root=clean_iris_root,
            dockerfile_path=clean_iris_root / "Dockerfile",
            revision_date=revision_date,
            provenance=provenance,
        )


def _ensure_protos(iris_root: Path) -> None:
    """Regenerate protobuf Python bindings from .proto sources.

    Called before ``docker build`` so that COPY always picks up fresh bindings.
    The hatch build hook handles staleness for normal ``uv sync`` / ``uv run``,
    but Docker has no ``npx`` so it cannot regenerate inside the image.
    """
    resolved_iris_root = iris_root.resolve()
    generate_script = resolved_iris_root / "scripts" / "generate_protos.py"
    if not generate_script.exists():
        raise click.ClickException(f"Proto generation script not found: {generate_script}")
    click.echo("Regenerating protobuf bindings...")
    result = subprocess.run(
        [sys.executable, str(generate_script)],
        cwd=resolved_iris_root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        click.echo(result.stderr, err=True)
        raise click.ClickException("Protobuf generation failed")
    click.echo("Protobuf bindings regenerated.")


def _run_docker_build(
    image_type: str,
    tag: str,
    push: bool,
    context_path: Path,
    dockerfile_path: Path,
    revision_date: str,
    platform: str,
    provenance: Provenance,
    ghcr_org: str = GHCR_DEFAULT_ORG,
    verbose: bool = False,
    cargo_profile: str = DEFAULT_CARGO_PROFILE,
) -> None:
    """Execute ``docker buildx build`` against a prepared context directory."""
    if not dockerfile_path.exists():
        raise click.ClickException(f"Dockerfile not found: {dockerfile_path}")

    image_base, image_version = _split_image_tag(tag)
    sha_tag = _versioned_tag(image_base, provenance, platform)
    latest_tag = f"{image_base}:latest"

    click.echo(f"Using Dockerfile: {dockerfile_path}")

    if push:
        if image_version in {None, "latest"}:
            raise click.ClickException("Refusing to publish without an explicit immutable image tag")
        # Pushed images are public.
        scan_build_context(dockerfile_path, context_path, allowed_paths=CONTEXT_SCAN_ALLOWED_PATHS)
        all_tags = {_ghcr_image_reference(tag, ghcr_org): None}
    else:
        all_tags = dict.fromkeys([tag, sha_tag, latest_tag])

    if "," in platform:
        subprocess.run(
            ["docker", "run", "--privileged", "--rm", "tonistiigi/binfmt", "--install", "all"],
            check=True,
            capture_output=not verbose,
        )

    # --pull resolves base image tags against the registry. Without it the docker
    # driver reuses the builder's local copy, and the registry layer cache then
    # replays layers built on that stale base, missing base-image security fixes.
    cmd = ["docker", "buildx", "build", "--pull", "--platform", platform]
    cmd.extend(["--target", image_type])
    cmd.extend(["--build-arg", f"CARGO_PROFILE={cargo_profile}"])
    # The image carries no `.git`, so the date the controller reports for itself
    # has to be resolved here, against the tree being built.
    cmd.extend(["--build-arg", f"{REVISION_DATE_ENV}={revision_date}"])
    for key, value in provenance_to_env(provenance).items():
        cmd.extend(["--build-arg", f"{key}={value}"])
    for t in all_tags:
        cmd.extend(["-t", t])
    cmd.extend(["-f", str(dockerfile_path)])

    cache_ref = f"ghcr.io/{ghcr_org}/iris-cache:{image_type}"
    cmd.extend(["--cache-from", f"type=registry,ref={cache_ref}"])
    for target_platform in platform.split(","):
        architecture = target_platform.rsplit("/", 1)[-1]
        cmd.extend(["--cache-from", f"type=registry,ref={cache_ref}-{architecture}"])

    if push:
        # oci-mediatypes/image-manifest store the cache as a single OCI image,
        # required for non-gzip (zstd) cache on registries. See PUSH_COMPRESSION
        # for why the cache and image compression are kept in lockstep.
        cmd.extend(
            [
                "--cache-to",
                "type=registry,"
                f"ref={_cache_export_ref(cache_ref, platform)},"
                f"mode=max,{PUSH_COMPRESSION},oci-mediatypes=true,image-manifest=true",
            ]
        )
        cmd.extend(["--output", f"type=image,{PUSH_COMPRESSION},push=true"])
        cmd.append("--provenance=false")
    else:
        cmd.extend(["--output", f"type=docker,compression=zstd,compression-level=1,name={tag}"])

    cmd.append(str(context_path))

    primary_tag = _ghcr_image_reference(tag, ghcr_org) if push else tag
    extra = [t for t in all_tags if t != primary_tag]
    extra_msg = f" (also tagged as {', '.join(extra)})" if extra else ""
    click.echo(f"Building image: {primary_tag}{extra_msg}")
    click.echo(f"Platform: {platform}")
    click.echo(f"Context: {context_path}")
    if push:
        click.echo("Push: enabled (images will be pushed to registry)")
    click.echo()

    if verbose:
        cmd.extend(["--progress", "plain"])
        result = subprocess.run(cmd)
    elif push:
        cmd.extend(["--progress", "plain"])
        result = subprocess.run(cmd)
    else:
        result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        click.echo("Build failed", err=True)
        if not verbose:
            if result.stdout:
                click.echo(result.stdout, err=True)
            if result.stderr:
                click.echo(result.stderr, err=True)
        raise SystemExit(1)

    if not push:
        # buildx --output=docker only loads one name; tag the rest manually
        for t in extra:
            subprocess.run(["docker", "tag", tag, t], check=True)

    click.echo("Build successful!")
    if push:
        click.echo(f"Images pushed to: {', '.join(all_tags)}")
    else:
        click.echo(f"Image available locally as: {', '.join(all_tags)}")


def build_from_clean_context(
    image_type: str,
    tag: str,
    push: bool,
    platform: str,
    clean_context: CleanBuildContext,
    ghcr_org: str = GHCR_DEFAULT_ORG,
    verbose: bool = False,
    cargo_profile: str = DEFAULT_CARGO_PROFILE,
) -> None:
    """Build a Docker image from an already-prepared :class:`CleanBuildContext`."""
    _image_base, image_version = _split_image_tag(tag)
    if push and image_version in {None, "latest"}:
        raise click.ClickException("Refusing to publish without an explicit immutable image tag")
    _run_docker_build(
        image_type=image_type,
        tag=tag,
        push=push,
        context_path=clean_context.repo_root,
        dockerfile_path=clean_context.dockerfile_path,
        revision_date=clean_context.revision_date,
        platform=platform,
        provenance=clean_context.provenance,
        ghcr_org=ghcr_org,
        verbose=verbose,
        cargo_profile=cargo_profile,
    )


@contextlib.contextmanager
def _resolve_build_source(
    context: str | None,
    *,
    push: bool,
    ensure_protos: bool,
) -> Iterator[tuple[Path, Path, str]]:
    """Yield ``(context_path, dockerfile_path, revision_date)`` for a build."""
    if context is not None:
        iris_root = find_iris_root()
        context_path = Path(context).resolve()
        context_iris_root = context_path / "lib" / "iris"
        target_iris_root = context_iris_root if context_iris_root.is_dir() else iris_root
        dockerfile_path = (
            context_iris_root / "Dockerfile" if (context_iris_root / "Dockerfile").exists() else iris_root / "Dockerfile"
        )
        revision_date = iris_tree_date(target_iris_root)
        if ensure_protos:
            proto_root = (
                context_iris_root if (context_iris_root / "scripts" / "generate_protos.py").exists() else iris_root
            )
            _ensure_protos(proto_root)
        yield context_path, dockerfile_path, revision_date
        return

    with prepare_clean_build(find_marin_root(), push=push, ensure_protos=ensure_protos) as prepared:
        yield prepared.repo_root, prepared.dockerfile_path, prepared.revision_date


def build_image(
    image_type: str,
    tag: str,
    push: bool,
    context: str | None,
    platform: str,
    provenance: Provenance,
    ghcr_org: str = GHCR_DEFAULT_ORG,
    verbose: bool = False,
    cargo_profile: str = DEFAULT_CARGO_PROFILE,
    ensure_protos: bool = False,
) -> None:
    """Build a Docker image for Iris using the unified multi-stage Dockerfile.

    By default, builds run against a clean ``HEAD`` checkout exported into a
    temporary directory so untracked files in the working tree cannot leak into
    the build context. Registry pushes reject ``latest``, ``--context``, and
    uncommitted tracked changes. Local builds also receive a ``latest``
    convenience tag.

    When ``push=True``, images are pushed directly via ``docker buildx build --push``
    and the registry cache is updated in the same operation. The images are NOT
    loaded into the local Docker daemon (buildx cannot do both simultaneously).
    """
    _image_base, image_version = _split_image_tag(tag)
    if push:
        if image_version in {None, "latest"}:
            raise click.ClickException("Refusing to publish without an explicit immutable image tag")
        if context is not None:
            raise click.ClickException(
                "Cannot combine --context with --push; published images must be built from a clean git checkout."
            )

    with _resolve_build_source(context, push=push, ensure_protos=ensure_protos) as (
        context_path,
        dockerfile_path,
        revision_date,
    ):
        _run_docker_build(
            image_type=image_type,
            tag=tag,
            push=push,
            context_path=context_path,
            dockerfile_path=dockerfile_path,
            revision_date=revision_date,
            platform=platform,
            provenance=provenance,
            ghcr_org=ghcr_org,
            verbose=verbose,
            cargo_profile=cargo_profile,
        )


def _build_all(
    push: bool,
    platform: str,
    ghcr_org: str,
    verbose: bool = False,
) -> None:
    """Build all Iris images (worker, controller, task).

    Registry tags are derived from the committed HEAD tree hash.
    """
    with prepare_clean_build(find_marin_root(), push=push, ensure_protos=True) as prepared:
        for image_type in ("worker", "controller", "task"):
            tag = _versioned_tag(f"iris-{image_type}", prepared.provenance, platform)
            build_from_clean_context(
                image_type=image_type,
                tag=tag,
                push=push,
                platform=platform,
                clean_context=prepared,
                ghcr_org=ghcr_org,
                verbose=verbose,
            )
            click.echo()


@click.group(invoke_without_command=True)
@click.option("--push", is_flag=True, help="Push images to registry after building")
@click.option("--platform", default="linux/amd64", help="Target platform")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.pass_context
def build(ctx, push: bool, platform: str, ghcr_org: str):
    """Image build commands.

    When invoked without a subcommand, builds all images (worker, controller, task).
    """
    if ctx.invoked_subcommand is None:
        _build_all(push, platform, ghcr_org, verbose=_is_verbose(ctx))


@build.command("all")
@click.option("--push", is_flag=True, help="Push images to registry after building")
@click.option("--platform", default="linux/amd64", help="Target platform")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.pass_context
def build_all(
    ctx: click.Context,
    push: bool,
    platform: str,
    ghcr_org: str,
):
    """Build all Iris images (worker, controller, task)."""
    _build_all(push, platform, ghcr_org, verbose=_is_verbose(ctx))


@build.command("worker-image")
@click.option("--tag", "-t", default=None, help="Image tag (default: <git-short-sha>)")
@click.option("--push", is_flag=True, help="Push image to registry after building")
@click.option("--context", type=click.Path(exists=True), help="Build context directory")
@click.option("--platform", default="linux/amd64", help="Target platform")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.pass_context
def build_worker_image(
    ctx,
    tag: str,
    push: bool,
    context: str | None,
    platform: str,
    ghcr_org: str,
):
    """Build Docker image for Iris worker."""
    verbose = _is_verbose(ctx)
    if context is not None:
        provenance = get_git_provenance(Path(context))
        resolved_tag = tag or _versioned_tag("iris-worker", provenance, platform)
        build_image(
            "worker", resolved_tag, push, context, platform, provenance, ghcr_org, verbose=verbose, ensure_protos=True
        )
        return
    with prepare_clean_build(find_marin_root(), push=push, ensure_protos=True) as prepared:
        resolved_tag = tag or _versioned_tag("iris-worker", prepared.provenance, platform)
        build_from_clean_context("worker", resolved_tag, push, platform, prepared, ghcr_org, verbose=verbose)


@build.command("controller-image")
@click.option("--tag", "-t", default=None, help="Image tag (default: <git-short-sha>)")
@click.option("--push", is_flag=True, help="Push image to registry after building")
@click.option("--context", type=click.Path(exists=True), help="Build context directory")
@click.option("--platform", default="linux/amd64", help="Target platform")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.pass_context
def build_controller_image(
    ctx,
    tag: str,
    push: bool,
    context: str | None,
    platform: str,
    ghcr_org: str,
):
    """Build Docker image for Iris controller."""
    verbose = _is_verbose(ctx)
    if context is not None:
        provenance = get_git_provenance(Path(context))
        resolved_tag = tag or _versioned_tag("iris-controller", provenance, platform)
        build_image(
            "controller",
            resolved_tag,
            push,
            context,
            platform,
            provenance,
            ghcr_org,
            verbose=verbose,
            ensure_protos=True,
        )
        return
    with prepare_clean_build(find_marin_root(), push=push, ensure_protos=True) as prepared:
        resolved_tag = tag or _versioned_tag("iris-controller", prepared.provenance, platform)
        build_from_clean_context("controller", resolved_tag, push, platform, prepared, ghcr_org, verbose=verbose)


@build.command("task-image")
@click.option("--tag", "-t", default=None, help="Image tag (default: <git-short-sha>)")
@click.option("--push", is_flag=True, help="Push image to registry after building")
@click.option("--platform", default="linux/amd64", help="Target platform")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.pass_context
def build_task_image(
    ctx,
    tag: str,
    push: bool,
    platform: str,
    ghcr_org: str,
):
    """Build base task image with system deps and pre-synced marin core deps.

    The build context is the marin repo root so that pyproject.toml and uv.lock
    are available for COPY. Uses the ``task`` target in ``lib/iris/Dockerfile``.
    """
    verbose = _is_verbose(ctx)
    with prepare_clean_build(find_marin_root(), push=push) as prepared:
        resolved_tag = tag or _versioned_tag("iris-task", prepared.provenance, platform)
        build_from_clean_context("task", resolved_tag, push, platform, prepared, ghcr_org, verbose=verbose)


@build.command("dashboard")
def build_dashboard():
    """Build Vue dashboard assets via Rsbuild."""
    dashboard_dir = find_iris_root() / "dashboard"
    if not (dashboard_dir / "package.json").exists():
        raise click.ClickException(f"Dashboard source not found at {dashboard_dir}")
    if not (dashboard_dir / "node_modules").exists():
        click.echo("Installing dashboard dependencies...")
        subprocess.run(["npm", "ci"], cwd=dashboard_dir, check=True)
    click.echo("Building dashboard...")
    result = subprocess.run(["npm", "run", "build"], cwd=dashboard_dir, capture_output=True, text=True)
    if result.returncode != 0:
        click.echo(result.stderr, err=True)
        raise click.ClickException("Dashboard build failed")
    click.echo("Dashboard built successfully.")


@build.command("push")
@click.argument("source_tag")
@click.option("--ghcr-org", default=GHCR_DEFAULT_ORG, help="GHCR organization")
@click.option("--image-name", help="Image name in registry (default: derived from source tag)")
@click.option("--version", help="Version tag (default: derived from source tag)")
@click.pass_context
def build_push(
    ctx: click.Context,
    source_tag: str,
    ghcr_org: str,
    image_name: str | None,
    version: str | None,
):
    """Push a local Docker image to GHCR.

    Examples:

        iris build push iris-worker:local --image-name iris-worker --version <git-sha>-amd64

        iris build push iris-task:v1.0 --ghcr-org my-org
    """
    verbose = _is_verbose(ctx)
    push_to_ghcr(source_tag, ghcr_org=ghcr_org, image_name=image_name, version=version, verbose=verbose)
