# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build, push and verify the private offline BioNeMo-SynClaw actor image.

Everything runs in-region on ``cw-us-east-02a``. The job downloads the pinned SynClaw v0.1.1
source archive and eMolecules 2026-12-01 parent catalog, builds the prepared SQLite database with
SynClaw's own CLI, stages the checked-in ``RuntimeDockerfile`` context, builds with Kaniko (task
pods have no Docker daemon), pushes to a private ``cr.hf.co/open-athena/litmus-synclaw``
repository, and records the digest in a receipt. The repository stays private because eMolecules
does not permit redistribution of its catalog; Daytona pulls private ``cr.hf.co`` images with the
training account registry credential.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret
from taskcompendium.evaluation.corpus import file_sha256

from experiments.post_training.task_curation.datasets.synclaw import environment
from experiments.post_training.task_curation.datasets.synclaw import runtime as synclaw_runtime
from experiments.post_training.task_curation.datasets.synclaw.runtime import pinned_state

REGISTRY, REPOSITORY = environment.IMAGE_REGISTRY.split("/", 1)
TAG = "2026.12.24.1"
KANIKO_IMAGE = "ghcr.io/osscontainertools/kaniko@sha256:1a5527767f2c53207a730c9bd4216dc8bc029c4efd00e7f03b9d86a0f9310818"
KANIKO_PATHS = (Path("/kaniko/executor"), Path("/usr/local/bin/executor"))
RECEIPT_ROOT = "s3://marin-us-east-02a/marin/scratch/atlas-manager/bionemo-synclaw/image"
SCRATCH_NAME = ".synclaw-image"
MANIFEST_ACCEPT = "application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json"
CA_BUNDLE = "/etc/ssl/certs/ca-certificates.crt"


def tls_verify() -> bool | str:
    return CA_BUNDLE if Path(CA_BUNDLE).is_file() else True


@dataclass(frozen=True)
class PreparedDatabase:
    database: Path
    database_sha256: str
    database_bytes: int
    emolecules: dict[str, Any]
    common_reagents: dict[str, Any]
    stats: dict[str, Any]


def sha256_of(path: Path) -> str:
    return file_sha256(StoragePath(str(path)))


def scratch_root(explicit: Path | None) -> Path:
    root = explicit if explicit is not None else Path.cwd() / SCRATCH_NAME
    root.mkdir(parents=True, exist_ok=True)
    if not os.access(root, os.W_OK):
        raise SystemExit(f"the task has no writable scratch root: {root}")
    print(f"scratch={root}", flush=True)
    return root


def _database_record(
    database: Path,
    *,
    stats: dict[str, Any],
    emolecules: dict[str, Any],
    common_reagents: dict[str, Any],
) -> PreparedDatabase:
    record = PreparedDatabase(
        database=database,
        database_sha256=sha256_of(database),
        database_bytes=database.stat().st_size,
        emolecules=emolecules,
        common_reagents=common_reagents,
        stats=stats,
    )
    summary = {"database_sha256": record.database_sha256, "database_bytes": record.database_bytes}
    print(f"database={json.dumps(summary, sort_keys=True)}", flush=True)
    return record


def download(url: str, target: Path, expected_sha256: str) -> str:
    if target.exists() and sha256_of(target) == expected_sha256:
        print(f"reused={target}", flush=True)
        return expected_sha256
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with target.open("wb") as handle:
            for chunk in response.iter_content(8 * 1024 * 1024):
                digest.update(chunk)
                handle.write(chunk)
    observed = digest.hexdigest()
    if observed != expected_sha256:
        raise SystemExit(f"{url} has SHA-256 {observed}, not {expected_sha256}")
    print(f"downloaded={target} sha256={observed}", flush=True)
    return observed


def extract_synclaw(archive: Path, destination: Path) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    staging = destination.with_name(destination.name + "-extract")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with tarfile.open(archive) as tar:
        tar.extractall(staging, filter="data")
    roots = [path for path in staging.iterdir() if path.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f"SynClaw archive has unexpected members: {[p.name for p in staging.iterdir()]}")
    roots[0].rename(destination)
    shutil.rmtree(staging)
    return destination


def python_executable() -> str:
    for candidate in (
        "/usr/local/bin/python3.12",
        "/usr/local/bin/python3",
        shutil.which("python3.12"),
        shutil.which("python3"),
    ):
        if candidate and Path(candidate).exists() and str(candidate).startswith("/usr/local/"):
            return str(candidate)
    return "python3"


def run_checked(
    argv: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    print(f"run={json.dumps(argv)}", flush=True)
    return subprocess.run(
        argv, cwd=cwd, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )


def parse_json_output(text: str) -> dict:
    """The final JSON object printed by a SynClaw CLI command, after any progress lines."""
    decoder = json.JSONDecoder()
    best: dict | None = None
    best_end = -1
    for match in re.finditer(r"(?m)^\{", text):
        try:
            loaded, consumed = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(loaded, dict) and consumed > best_end:
            best, best_end = loaded, consumed
    if best is not None:
        return best
    raise ValueError(f"SynClaw CLI printed no JSON object: {text.strip()[-1000:]}")


def synclaw(checkout: Path, *args: str) -> dict:
    result = run_checked(
        ["uv", "run", "--locked", "--project", str(checkout), "synclaw", *args],
        cwd=checkout,
    )
    return parse_json_output(result.stdout)


def download_database(uri: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with StoragePath(uri).open("rb") as source, target.open("wb") as destination:
        shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)


def use_prepared_database(scratch: Path, checkout: Path, uri: str) -> PreparedDatabase:
    final_db = scratch / "synclaw.sqlite"
    download_database(uri, final_db)
    final_db.chmod(0o644)
    print(f"prepared_database={uri} bytes={final_db.stat().st_size}", flush=True)
    run_checked(
        [
            "uv",
            "sync",
            "--locked",
            "--project",
            str(checkout),
            "--python",
            python_executable(),
        ],
        cwd=checkout,
    )
    stats = synclaw(checkout, "db", "stats", "--db", str(final_db))
    return _database_record(
        final_db,
        stats=stats,
        emolecules={
            "release": environment.EMOLECULES_RELEASE,
            "source_sha256": environment.EMOLECULES_ARCHIVE_SHA256,
            "output_sha256": environment.EMOLECULES_OUTPUT_SHA256,
        },
        common_reagents={"source_sha256": environment.COMMON_REAGENTS_SHA256},
    )


def build_database(scratch: Path, checkout: Path) -> PreparedDatabase:
    emolecules_root = scratch
    archive_dir = emolecules_root / "data" / "building_blocks" / "emolecules"
    archive = archive_dir / f"parent_{environment.EMOLECULES_RELEASE}.smi.gz"
    download(environment.EMOLECULES_ARCHIVE_URL, archive, environment.EMOLECULES_ARCHIVE_SHA256)
    python = python_executable()
    print(f"synclaw-python={python}", flush=True)
    run_checked(
        ["uv", "sync", "--locked", "--project", str(checkout), "--python", python],
        cwd=checkout,
    )
    prepared = synclaw(
        checkout,
        "prepare-emolecules-bbs",
        "--release",
        environment.EMOLECULES_RELEASE,
        "--dest-root",
        str(emolecules_root),
    )
    print(f"emolecules={json.dumps(prepared, sort_keys=True)[:1200]}", flush=True)
    output_hash = prepared.get("output_sha256")
    if output_hash != environment.EMOLECULES_OUTPUT_SHA256:
        print(
            f"warning: prepared eMolecules output SHA-256 is {output_hash}, not {environment.EMOLECULES_OUTPUT_SHA256}",
            flush=True,
        )
    work_db = scratch / "synclaw.work.sqlite"
    work_db.unlink(missing_ok=True)
    final_db = scratch / "synclaw.sqlite"
    final_db.unlink(missing_ok=True)
    synclaw(checkout, "db", "init", "--db", str(work_db))
    synclaw(checkout, "ingest-reactions", "--db", str(work_db))
    catalog_path = prepared.get("output")
    if not catalog_path or not Path(catalog_path).is_file():
        raise SystemExit(f"eMolecules prepared file is missing: {prepared}")
    synclaw(checkout, "ingest-bbs", str(catalog_path), "--db", str(work_db))
    reagents = synclaw(
        checkout,
        "ingest-bbs",
        str(checkout / "data" / "building_blocks" / "common_reagent_building_blocks.txt"),
        "--db",
        str(work_db),
    )
    if reagents.get("invalid") or reagents.get("inserted", 0) + reagents.get("duplicates", 0) != reagents.get("read"):
        raise SystemExit(f"common reagents did not all load: {reagents}")
    synclaw(checkout, "db", "prepare-search", "--db", str(work_db), "--output", str(final_db))
    final_db.chmod(0o644)
    stats = synclaw(checkout, "db", "stats", "--db", str(final_db))
    work_db.unlink(missing_ok=True)
    print(f"stats={json.dumps(stats, sort_keys=True)[:1500]}", flush=True)
    return _database_record(
        final_db,
        stats=stats,
        emolecules={key: prepared.get(key) for key in ("release", "archive", "source_sha256", "output_sha256", "rows")},
        common_reagents=reagents,
    )


def compile_lock(target: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="synclaw-lock-") as directory:
        source = Path(directory) / "requirements.in"
        source.write_text("".join(f"{requirement}\n" for requirement in environment.RUNTIME_PACKAGES))
        run_checked(
            [
                "uv",
                "pip",
                "compile",
                "--generate-hashes",
                "--no-header",
                "--python-version",
                "3.12",
                "--python-platform",
                "x86_64-unknown-linux-gnu",
                "--output-file",
                str(target),
                str(source),
            ],
            cwd=Path(directory),
        )
    print(
        f"lock={json.dumps({'sha256': sha256_of(target), 'lines': len(target.read_text().splitlines())})}",
        flush=True,
    )


def kaniko_executor(scratch: Path) -> Path:
    found = next((path for path in KANIKO_PATHS if path.exists()), None) or shutil.which("kaniko")
    if found is not None:
        return Path(found)
    layout = scratch / "kaniko-oci"
    bundle = scratch / "kaniko-bundle"
    if not bundle.exists():
        subprocess.run(
            ["skopeo", "copy", "--retry-times", "3", f"docker://{KANIKO_IMAGE}", f"oci:{layout}:kaniko"], check=True
        )
        subprocess.run(["umoci", "unpack", "--image", f"{layout}:kaniko", str(bundle)], check=True)
    target = scratch / "executor"
    shutil.copy(bundle / "rootfs" / "kaniko" / "executor", target)
    target.chmod(0o755)
    return target


def build_image(scratch: Path, context: Path, archive: Path) -> dict:
    subprocess.run(
        [
            str(kaniko_executor(scratch)),
            f"--context=dir://{context}",
            f"--dockerfile={context / 'Dockerfile'}",
            f"--destination={REGISTRY}/{REPOSITORY}:{TAG}",
            "--custom-platform=linux/amd64",
            "--cache=false",
            f"--cache-dir={scratch / 'kaniko-cache'}",
            f"--ignore-path={scratch}",
            "--compressed-caching=false",
            "--reproducible",
            "--no-push",
            f"--tar-path={archive}",
        ],
        check=True,
        stdin=subprocess.DEVNULL,
        env={**os.environ, "HOME": str(scratch), "DOCKER_CONFIG": str(scratch / "unused-credentials")},
    )
    with tarfile.open(archive) as tar:
        members = {member.name: member for member in tar.getmembers() if member.isfile()}
        manifest = json.load(tar.extractfile(members["manifest.json"]))
        if len(manifest) != 1:
            raise SystemExit(f"{archive} holds {len(manifest)} images, expected one")
        config = json.load(tar.extractfile(members[manifest[0]["Config"]]))
    layers = [str(name).removeprefix("./") for name in manifest[0]["Layers"]]
    observed = {
        "architecture": config.get("architecture"),
        "os": config.get("os"),
        "layers": len(layers),
        "layer_bytes": [members[name].size for name in layers],
        "env": config.get("config", {}).get("Env"),
        "diff_ids": config["rootfs"]["diff_ids"],
        "labels": config.get("config", {}).get("Labels"),
    }
    print(f"image={json.dumps({k: v for k, v in observed.items() if k != 'diff_ids'})}", flush=True)
    if (observed["architecture"], observed["os"]) != ("amd64", "linux"):
        raise SystemExit(f"the build produced {observed['os']}/{observed['architecture']}")
    if not observed["env"] or "PYTHONPATH=/opt/synclaw/src:/opt/synclaw/runtime" not in observed["env"]:
        raise SystemExit(f"the built image is missing its PYTHONPATH: {observed['env']}")
    return observed


def token_metadata(token: str) -> dict:
    whoami = requests.get(
        "https://huggingface.co/api/whoami-v2", headers={"Authorization": f"Bearer {token}"}, timeout=60
    ).json()
    access = (whoami.get("auth") or {}).get("accessToken") or {}
    fine = access.get("fineGrained") or {}
    return {
        "name": whoami.get("name"),
        "token_role": access.get("role"),
        "scoped": [
            {"entity": (scope.get("entity") or {}).get("name"), "permissions": scope.get("permissions")}
            for scope in fine.get("scoped") or []
        ],
    }


def require_open_athena_write(metadata: dict) -> None:
    granted = {scope["entity"]: scope["permissions"] for scope in metadata["scoped"]}
    if "repo.write" not in granted.get("open-athena", []):
        raise SystemExit(f"the token cannot write open-athena repositories: {metadata}")


def ensure_private_repository(token: str) -> dict:
    url = f"https://huggingface.co/api/containers/{REPOSITORY}"
    headers = {"Authorization": f"Bearer {token}"}
    created = requests.post(url, headers=headers, json={"private": True}, timeout=60, verify=tls_verify())
    print(f"create_status={created.status_code} body={created.text[:200]}", flush=True)
    observed = requests.get(url, headers=headers, timeout=60, verify=tls_verify())
    if observed.status_code != 200:
        raise SystemExit(f"{url} answers {observed.status_code}: {observed.text[:400]}")
    info = observed.json()
    if info.get("private") is not True:
        raise SystemExit(f"{REPOSITORY} is public; eMolecules-derived data must stay private")
    record = {key: info.get(key) for key in ("id", "name", "private", "type", "updatedAt")}
    print(f"repository={json.dumps(record)}", flush=True)
    return record


def auth_file(token: str, username: str, path: Path) -> Path:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"auths": {REGISTRY: {"auth": base64.b64encode(f"{username}:{token}".encode()).decode()}}})
    )
    path.chmod(0o600)
    return path


def push(scratch: Path, archive: Path, auth: Path) -> str:
    digestfile = scratch / "digest.txt"
    subprocess.run(
        [
            "skopeo",
            "copy",
            "--retry-times",
            "3",
            "--preserve-digests",
            f"--authfile={auth}",
            f"--digestfile={digestfile}",
            f"docker-archive:{archive}",
            f"docker://{REGISTRY}/{REPOSITORY}:{TAG}",
        ],
        check=True,
        env={**os.environ, "HOME": str(scratch)},
    )
    written = digestfile.read_text().strip()
    inspected = subprocess.run(
        [
            "skopeo",
            "inspect",
            f"--authfile={auth}",
            "--format",
            "{{.Digest}}",
            f"docker://{REGISTRY}/{REPOSITORY}:{TAG}",
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(scratch)},
    ).stdout.strip()
    print(f"digestfile={written} inspected={inspected}", flush=True)
    if written != inspected:
        raise SystemExit("the pushed digest does not match the digest skopeo inspected")
    return inspected


def registry_token(repository: str, actions: str, credential: tuple[str, str] | None = None) -> str:
    """A bearer token for *actions* on *repository*, issued by the realm the registry names."""
    challenge = requests.get(f"https://{REGISTRY}/v2/", timeout=60, verify=tls_verify())
    if challenge.status_code != 401:
        raise SystemExit(f"the registry root answers {challenge.status_code}, not a 401 challenge")
    header = challenge.headers.get("WWW-Authenticate", "")
    fields = dict(re.findall(r'(\w+)="([^"]*)"', header))
    if "realm" not in fields:
        raise SystemExit(f"the registry answered 401 without a challenge: {header[:300]}")
    query = {"service": fields.get("service", REGISTRY), "scope": f"repository:{repository}:{actions}"}
    issued = requests.get(fields["realm"], params=query, timeout=60, auth=credential, verify=tls_verify())
    if issued.status_code != 200:
        raise SystemExit(f"the token endpoint answers {issued.status_code}: {issued.text[:300]}")
    body = issued.json()
    token = body.get("token") or body.get("access_token")
    if not token:
        raise SystemExit(f"the token endpoint issued no token for {repository}:{actions}")
    return str(token)


def verify_pull(username: str, token: str, expected: str) -> dict:
    pull_token = registry_token(REPOSITORY, "pull", (username, token))
    headers = {"Authorization": f"Bearer {pull_token}", "Accept": MANIFEST_ACCEPT}
    url = f"https://{REGISTRY}/v2/{REPOSITORY}/manifests/{TAG}"
    response = requests.get(url, headers=headers, timeout=60, verify=tls_verify())
    if response.status_code != 200:
        raise SystemExit(f"authenticated manifest GET answers {response.status_code}: {response.text[:300]}")
    digest = response.headers.get("Docker-Content-Digest")
    observed = f"sha256:{hashlib.sha256(response.content).hexdigest()}"
    manifest = response.json()
    anonymous = requests.get(url, headers={"Accept": MANIFEST_ACCEPT}, timeout=60, verify=tls_verify())
    summary = {
        "digest": digest,
        "layers": len(manifest.get("layers") or []),
        "anonymous_status": anonymous.status_code,
    }
    print(f"authenticated_manifest={json.dumps(summary)}", flush=True)
    if digest != expected:
        raise SystemExit(f"the registry serves {digest}, not the pushed {expected}")
    if anonymous.status_code != 401:
        raise SystemExit(f"the private image answers anonymous requests with {anonymous.status_code}, expected 401")
    return {
        "digest": digest,
        "observed": observed,
        "layers": len(manifest.get("layers") or []),
        "anonymous_status": anonymous.status_code,
        "media_type": manifest.get("mediaType"),
    }


def smoke_context(scratch: Path, checkout: Path, db: Path, state: dict) -> dict:
    """Exercise the staged tool server and grader against the built database in the task venv."""
    runtime_dir = scratch / "build" / "context" / "image_runtime"
    smoke = scratch / "smoke"
    smoke.mkdir(exist_ok=True)
    runtime_parent = smoke / "runtime"
    if runtime_parent.exists():
        shutil.rmtree(runtime_parent)
    runtime_parent.mkdir()
    shutil.copytree(runtime_dir, runtime_parent / "synclaw_runtime")
    (smoke / "state.json").write_text(json.dumps(state, indent=2) + "\n")
    probe = r"""
import json
import sys
from pathlib import Path

runtime = Path(sys.argv[1])
src = Path(sys.argv[2])
db = Path(sys.argv[3])
state_path = Path(sys.argv[4])
sys.path.insert(0, str(src))
sys.path.insert(0, str(runtime))
import synclaw_runtime.tool as tool
import synclaw_runtime.grade as grade

tool.STATE_PATH = state_path
tool.DB_PATH = db
grade.DB_PATH = db


def main():
    image_state = json.loads(state_path.read_text())
    state = dict(image_state)
    state.update({"target_smiles": "CCO", "excluded_tools": ["mces", "similarity"]})
    tools = {}
    search_args = {"query": "CCO", "limit": 3, "include_near": False}
    expected_tools = (
        "search_building_blocks",
        "search_reaction_templates",
        "simulate_reaction",
        "simulate_reverse_reaction",
        "submit_pathway",
    )
    assert tool.available_tools(state) == expected_tools
    result = tool.handle(
        {"name": "search_building_blocks", "arguments": search_args, "state": state},
        image_state,
        tools,
    )
    assert "results" in result or "valid" in result, result
    excluded = tool.handle(
        {"name": "similarity", "arguments": {"smiles_a": "CCO", "smiles_b": "CCO"}, "state": state},
        image_state,
        tools,
    )
    assert excluded.get("error") == "tool_not_available", excluded
    empty = grade.grade_messages(
        [
            {"role": "user", "content": "Target molecule: CCO"},
            {"role": "assistant", "content": ""},
        ],
        {"target_smiles": "CCO", "hide_target_building_block": True, "max_similarity_reward": 0.5},
    )
    assert empty["reward"] == 0.0, empty
    submission = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "type": "function",
                "function": {
                    "name": "submit_pathway",
                    "arguments": json.dumps(
                        {
                            "steps": [],
                            "building_block": "CCO",
                            "pathway_text": "direct purchase",
                        }
                    ),
                },
            }
        ],
    }
    direct = grade.grade_messages(
        [{"role": "user", "content": "Target molecule: CCO"}, submission],
        {"target_smiles": "CCO", "hide_target_building_block": False, "max_similarity_reward": 0.5},
    )
    assert direct["reward"] == 1.0, direct
    print(
        json.dumps(
            {
                "tool_search_count": result.get("count"),
                "excluded": excluded.get("error"),
                "empty_reward": empty["reward"],
                "direct_reward": direct["reward"],
            }
        )
    )


main()
"""
    result = subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "--project",
            str(checkout),
            "python",
            "-c",
            probe,
            str(runtime_parent),
            str(checkout / "src"),
            str(db),
            str(smoke / "state.json"),
        ],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
        timeout=600,
    )
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    payload = json.loads(lines[-1])
    print(f"smoke={json.dumps(payload, sort_keys=True)}", flush=True)
    return payload


def write_receipt(name: str, payload: dict) -> None:
    uri = StoragePath(RECEIPT_ROOT) / TAG / name
    uri.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", auto_mkdir=True)
    print(f"receipt={uri}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--expected-db-sha256")
    parser.add_argument("--database-uri", help="Optional prebuilt SynClaw SQLite database on object storage.")
    parser.add_argument("--scratch-root", type=Path, help="Writable build directory; defaults to <cwd>/.synclaw-image.")
    args = parser.parse_args()
    scratch = scratch_root(args.scratch_root)
    os.environ["UV_PROJECT_ENVIRONMENT"] = str(scratch / "synclaw-venv")
    token = require_secret("HF_RESTRICTED_WRITE_TOKEN")
    metadata = token_metadata(token)
    print(f"token={json.dumps(metadata)}", flush=True)
    require_open_athena_write(metadata)
    try:
        repository = ensure_private_repository(token)
        source_archive = scratch / "synclaw-src.tar.gz"
        download(environment.SYNCLAW_ARCHIVE_URL, source_archive, environment.SYNCLAW_ARCHIVE_SHA256)
        checkout = extract_synclaw(source_archive, scratch / "synclaw")
        if args.database_uri:
            database = use_prepared_database(scratch, checkout, args.database_uri)
        else:
            database = build_database(scratch, checkout)
        if args.expected_db_sha256 and database.database_sha256 != args.expected_db_sha256:
            raise SystemExit(
                f"prepared SynClaw database has SHA-256 {database.database_sha256}, not {args.expected_db_sha256}"
            )
        state = pinned_state(database.database_sha256).model_dump(mode="json")
        work = scratch / "build"
        work.mkdir(exist_ok=True)
        compile_lock(scratch / "requirements.lock")
        prepared = synclaw_runtime.prepare_context(
            work,
            synclaw_checkout=checkout,
            database=database.database,
            requirements_lock=scratch / "requirements.lock",
            state=pinned_state(database.database_sha256),
        )
        print(f"context={prepared.directory} state={json.dumps(state, sort_keys=True)}", flush=True)
        smoke = smoke_context(scratch, checkout, database.database, state)
        archive = scratch / "out" / "image.tar"
        archive.parent.mkdir(parents=True, exist_ok=True)
        observed = build_image(scratch, prepared.directory, archive)
        auth = auth_file(token, str(metadata["name"]), scratch / "auth.json")
        digest = push(scratch, archive, auth)
        pulled = verify_pull(str(metadata["name"]), token, digest)
        reference = f"{REGISTRY}/{REPOSITORY}@{digest}"
        receipt = {
            "kind": "litmus_synclaw_image",
            "image": reference,
            "tag": TAG,
            "repository": repository,
            "digest": digest,
            "archive_sha256": sha256_of(archive),
            "archive_bytes": archive.stat().st_size,
            "layers": observed["layers"],
            "layer_bytes": observed["layer_bytes"],
            "synclaw_revision": environment.SYNCLAW_REVISION,
            "synclaw_archive_sha256": environment.SYNCLAW_ARCHIVE_SHA256,
            "emolecules_release": environment.EMOLECULES_RELEASE,
            "emolecules_archive_sha256": environment.EMOLECULES_ARCHIVE_SHA256,
            "emolecules_output_sha256": database.emolecules.get("output_sha256"),
            "common_reagents_sha256": environment.COMMON_REAGENTS_SHA256,
            "database_sha256": database.database_sha256,
            "database_bytes": database.database_bytes,
            "stats": database.stats,
            "state": state,
            "requirements_lock_sha256": sha256_of(scratch / "requirements.lock"),
            "pull": pulled,
            "smoke": smoke,
            "token": metadata,
        }
        print(f"receipt={json.dumps(receipt, sort_keys=True)}", flush=True)
        write_receipt("push-receipt.json", receipt)
        print(f"DATABASE_SHA256={database.database_sha256}", flush=True)
        print(f"EMOLECULES_OUTPUT_SHA256={database.emolecules.get('output_sha256')}", flush=True)
        print(f"IMAGE_REFERENCE={reference}", flush=True)
    finally:
        for path in scratch.glob("auth.json"):
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
