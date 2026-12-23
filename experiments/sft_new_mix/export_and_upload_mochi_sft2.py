# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU BF16 export and private Hugging Face Hub upload for Mochi SFT2 step-404731."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import subprocess
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import click
from huggingface_hub import HfApi
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging
from rigging.secrets import get_secret, require_secret

from experiments.grug.moe_hero_ep.launch_hero_sft import sft_model_config
from experiments.grug.moe_hero_ep.ops.export_cpu import (
    CpuExportConfig,
    export,
)
from experiments.grug.moe_hero_ep.ops.export_metadata import INDEX_FILENAME, MANIFEST_FILENAME
from experiments.grug.moe_hero_ep.ops.upload_hf import (
    LICENSE_SHA256,
    RESPONSIBLE_USE,
    WARNING,
    RepositoryVisibility,
    UploadConfig,
    upload,
    write_tokenizer_metadata,
)
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION, MOCHI_TOKENIZER_URI
from experiments.post_training.mochi_sft import V2_CAPACITY_FACTOR

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = (
    "s3://marin-us-east-02a/marin/grug/mochi-sft2-ricardo-lean-repair-books/2026.12.21/"
    "expert-placement-1e80fa529585/checkpoints/step-404731"
)
DEFAULT_DESTINATION = "s3://marin-us-east-08a/marin/models/mochi-sft2/ricardo-lean-repair-books/step-404731/hf"
DEFAULT_SOURCE_REVISION = "91236bc4af46c685f90d157b70f7fec66d0d4d08"
DEFAULT_HF_REPO = "open-athena/Marin-Mochi-535B-A23B-SFT2"
DEFAULT_HF_BRANCH = "sft2-ricardo-lean-repair-books-step-404731"
READ_HOST_BUDGET_BYTES = 256 * 1024**3
OPENMDW_LICENSE_URL = "https://raw.githubusercontent.com/OpenMDW/OpenMDW/main/1.1/LICENSE.OpenMDW-1.1"


def _build_export_config(
    *,
    checkpoint: str,
    destination: str,
    source_revision: str,
    generation_config: dict,
    read_host_budget_bytes: int = READ_HOST_BUDGET_BYTES,
) -> CpuExportConfig:
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())
    return CpuExportConfig(
        checkpoint=checkpoint,
        metadata_digest=digest(metadata),
        model=sft_model_config(V2_CAPACITY_FACTOR, None),
        destination=destination,
        source_revision=source_revision,
        generation_config=generation_config,
        read_host_budget_bytes=read_host_budget_bytes,
    )


def _model_card_text(branch: str, checkpoint: str) -> str:
    return f"""---
license: openmdw-1.1
---

# Marin Mochi 535B-A23B — SFT2 (`{branch}`)

{WARNING}

{RESPONSIBLE_USE}

## Checkpoint Details

- **Architecture:** 535B-A23B Grug MoE with ShortConv (BF16 split-expert safetensors).
- **Initialization:** `open-athena/Marin-Mochi-535B-A23B@sft-fullab-v2-step-400407` (`step-400407`).
- **Training mix (90/10, 4,324 updates at 262k context, batch 32):**
  - 90% new SFT pool (6.32B unique Mochi tokens, equal-passes proportional): 9-split
    `ricdomolm/deepseek-synthetic@68135eb2` (decontaminated), audited Goedel-Prover-V3,
    verified Nemotron Lean proofs, and verified `open-athena/bigmochi-trace-repair@cd45daa1`.
  - 10% Arm A clean-books long-context replay (Common Pile pre-1929 books + Library of Congress).
- **Native checkpoint:** `{checkpoint}`
- **Tokenizer:** `{MOCHI_TOKENIZER_URI}@{MOCHI_TOKENIZER_REVISION}`
"""


@click.group()
def cli() -> None:
    """Export and upload Mochi SFT2 checkpoints."""
    configure_logging(logging.INFO)
    configure_coreweave_s3()


@cli.command("export-cpu")
@click.option("--checkpoint", default=DEFAULT_CHECKPOINT)
@click.option("--destination", default=DEFAULT_DESTINATION)
@click.option("--source-revision", default=DEFAULT_SOURCE_REVISION)
def export_cpu_cmd(checkpoint: str, destination: str, source_revision: str) -> None:
    """Run CPU BF16 export of step-404731 to S3 with pinned tokenizer & generation_config.json."""
    dest = StoragePath(destination)
    with TemporaryDirectory() as tmpdir:
        meta_dir = Path(tmpdir)
        generation_config = write_tokenizer_metadata(
            meta_dir,
            repo_id=MOCHI_TOKENIZER_URI,
            revision=MOCHI_TOKENIZER_REVISION,
            token=require_secret("HF_TOKEN"),
        )
        config = _build_export_config(
            checkpoint=checkpoint,
            destination=destination,
            source_revision=source_revision,
            generation_config=generation_config,
        )
        export(config, accept_completed=True)
        for path in meta_dir.rglob("*"):
            relative = path.relative_to(meta_dir)
            if path.is_file() and ".cache" not in relative.parts:
                (dest / relative.as_posix()).upload_from(str(path))
    index = json.loads((dest / INDEX_FILENAME).read_text())
    manifest = json.loads((dest / MANIFEST_FILENAME).read_text())
    logger.info(
        "CPU export complete: destination=%s export_id=%s total_size=%s",
        destination,
        manifest.get("export_id"),
        index.get("metadata", {}).get("total_size"),
    )


def _fast_forward_main(repo_id: str, branch: str, expected_sha: str, token: str, tmp: Path) -> None:
    """Fast-forward main to match branch without downloading LFS blobs or exposing tokens."""
    askpass = tmp / "git_askpass.py"
    askpass.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "prompt = sys.argv[1].lower() if len(sys.argv) > 1 else ''\n"
        "print('hf' if 'username' in prompt else os.environ['HF_PUSH_TOKEN'])\n"
    )
    askpass.chmod(stat.S_IRUSR | stat.S_IXUSR)
    bare_dir = tmp / "hf-bare.git"
    env = {
        **os.environ,
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": str(askpass),
        "HF_PUSH_TOKEN": token,
    }
    url = f"https://huggingface.co/{repo_id}"
    subprocess.run(
        ["git", "clone", "--bare", "--filter=blob:none", url, str(bare_dir)],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "--git-dir", str(bare_dir), "push", "origin", f"refs/heads/{branch}:refs/heads/main"],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )
    logger.info("Fast-forwarded %s@main -> %s (%s)", repo_id, branch, expected_sha)


def _verify_published_revision(
    api: HfApi,
    *,
    repo_id: str,
    revision: str,
    expected_sha: str,
    expected_card: bytes,
    expected_license: bytes,
) -> None:
    """Verify private visibility, revision SHA, README.md, and OpenMDW 1.1 LICENSE on HF Hub."""
    info = api.model_info(repo_id, revision=revision)
    if not info.private:
        raise ValueError(f"Expected private repo for {repo_id}@{revision}, found private={info.private}")
    if info.sha != expected_sha:
        raise ValueError(f"Revision SHA mismatch on {repo_id}@{revision}: {info.sha} != {expected_sha}")
    with TemporaryDirectory() as verify_dir:
        readme_path = Path(
            api.hf_hub_download(repo_id=repo_id, filename="README.md", revision=revision, local_dir=verify_dir)
        )
        license_path = Path(
            api.hf_hub_download(repo_id=repo_id, filename="LICENSE", revision=revision, local_dir=verify_dir)
        )
        if readme_path.read_bytes() != expected_card:
            raise ValueError(f"Published README.md differs on {repo_id}@{revision}")
        published_license = license_path.read_bytes()
        if published_license != expected_license or hashlib.sha256(published_license).hexdigest() != LICENSE_SHA256:
            raise ValueError(f"Published LICENSE differs on {repo_id}@{revision}")
    logger.info("Verified %s@%s: private=True sha=%s README.md=OK LICENSE=OpenMDW-1.1", repo_id, revision, info.sha)


@cli.command("upload-hf")
@click.option("--checkpoint", default=DEFAULT_CHECKPOINT)
@click.option("--destination", default=DEFAULT_DESTINATION)
@click.option("--source-revision", default=DEFAULT_SOURCE_REVISION)
@click.option("--repo-id", default=DEFAULT_HF_REPO)
@click.option("--branch", default=DEFAULT_HF_BRANCH)
@click.option("--staging-dir", default="/cache/mochi-hf-staging")
@click.option("--set-main/--no-set-main", default=True)
def upload_hf_cmd(
    checkpoint: str,
    destination: str,
    source_revision: str,
    repo_id: str,
    branch: str,
    staging_dir: str,
    set_main: bool,
) -> None:
    """Upload the completed BF16 CPU export to a private Hugging Face Hub repo."""
    dest = StoragePath(destination)
    index = json.loads((dest / INDEX_FILENAME).read_text())
    manifest = json.loads((dest / MANIFEST_FILENAME).read_text())
    expected_payload_bytes = int(index["metadata"]["total_size"])
    generation_config = manifest["request"]["config"]["generation_config"]

    token = get_secret("HF_TOKEN") or get_secret("HF_RESTRICTED_WRITE_TOKEN")
    if not token:
        raise ValueError("Missing HF write token (checked HF_TOKEN and HF_RESTRICTED_WRITE_TOKEN)")
    os.environ["HF_TOKEN"] = token
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    repo_info = api.model_info(repo_id, revision="main")
    if not repo_info.private:
        raise ValueError(f"Refusing to upload to non-private repo {repo_id}: private={repo_info.private}")
    commits = api.list_repo_commits(repo_id, revision="main")
    base_revision = commits[-1].commit_id if commits else repo_info.sha
    if not base_revision:
        raise ValueError(f"Could not resolve baseline commit SHA for {repo_id}")
    logger.info("Verified private repo %s (baseline=%s)", repo_id, base_revision)

    export_config = _build_export_config(
        checkpoint=checkpoint,
        destination=destination,
        source_revision=source_revision,
        generation_config=generation_config,
    )

    with TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        license_path = tmp / "LICENSE"
        req = urllib.request.Request(OPENMDW_LICENSE_URL, headers={"User-Agent": "marin-mochi-sft2"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            license_bytes = resp.read()
        license_path.write_bytes(license_bytes)
        card_path = tmp / "README.md"
        card_bytes = _model_card_text(branch, checkpoint).encode("utf-8")
        card_path.write_bytes(card_bytes)

        result = upload(
            UploadConfig(
                export=export_config,
                expected_payload_bytes=expected_payload_bytes,
                repo_id=repo_id,
                branch=branch,
                base_revision=base_revision,
                model_card=str(card_path),
                license_file=str(license_path),
                tokenizer=MOCHI_TOKENIZER_URI,
                tokenizer_revision=MOCHI_TOKENIZER_REVISION,
                staging_dir=staging_dir,
                expected_visibility=RepositoryVisibility.PRIVATE,
            )
        )
        completion_commit = result["completion_commit"]
        _verify_published_revision(
            api,
            repo_id=repo_id,
            revision=branch,
            expected_sha=completion_commit,
            expected_card=card_bytes,
            expected_license=license_bytes,
        )
        if set_main:
            _fast_forward_main(repo_id, branch, completion_commit, token, tmp)
            _verify_published_revision(
                api,
                repo_id=repo_id,
                revision="main",
                expected_sha=completion_commit,
                expected_card=card_bytes,
                expected_license=license_bytes,
            )
        logger.info("HF upload complete: %s", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    cli()
