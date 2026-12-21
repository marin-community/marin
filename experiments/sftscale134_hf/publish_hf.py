# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inspect and publish completed #134 SFTScale HF exports to public Hugging Face repositories."""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.secrets import require_secret

logger = logging.getLogger(__name__)

LICENSE_SHA256 = "2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df"
WARNING = (
    "Research artifact. This model has not been properly tested or evaluated and is not necessarily secure. "
    "Use at your own risk in production settings."
)
RESPONSIBLE_USE = (
    "We release our tools to the public with the intent that they are used safely, ethically, and responsibly. "
    "They are meant to contribute to the public's understanding of science, and aid in its advancement. "
    "By using this Marin model, you agree to comply with all applicable law."
)
CHAT_END_OF_TURN_TOKEN = 128009
REQUIRED_GENERATION = {"do_sample": True, "temperature": 0.6, "top_p": 0.95}
GENERATION_CONFIG_FILENAME = "generation_config.json"
MANIFEST_FILENAME = "export-manifest.json"
EXCLUDED_PREFIXES = (".export-progress-", "timing/")


def _list_tree(uri: str) -> list[dict[str, Any]]:
    fs, path = filesystem_for(uri)
    if not fs.exists(path):
        return []
    entries = fs.find(path, detail=True)
    return [
        {"path": key, "rel": key[len(path) :].lstrip("/"), "size": int(value.get("size", 0))}
        for key, value in sorted(entries.items())
        if value.get("type") == "file"
    ]


def _read_bytes(uri: str) -> bytes:
    fs, path = filesystem_for(uri)
    return fs.cat_file(path)


def _read_json(uri: str) -> dict[str, Any]:
    return json.loads(_read_bytes(uri))


def _validate_card_and_license(card_bytes: bytes, license_bytes: bytes) -> None:
    card_text = card_bytes.decode("utf-8")
    if WARNING not in card_text:
        raise ValueError("Model card missing required research-artifact warning.")
    if RESPONSIBLE_USE not in card_text:
        raise ValueError("Model card missing required responsible-use paragraph.")
    parts = card_text.split("---", 2)
    if len(parts) < 3:
        raise ValueError("Model card missing YAML frontmatter.")
    metadata = yaml.safe_load(parts[1])
    if metadata.get("license") != "openmdw-1.1":
        raise ValueError(f"Expected license: openmdw-1.1, got {metadata.get('license')!r}")
    actual_sha = hashlib.sha256(license_bytes).hexdigest()
    if actual_sha != LICENSE_SHA256:
        raise ValueError(f"OpenMDW 1.1 LICENSE SHA256 mismatch: {actual_sha} != {LICENSE_SHA256}")


def _validate_generation_config(config: dict[str, Any]) -> None:
    """Require the published sampling defaults and the chat template's end-of-turn stop id."""
    for key, expected in REQUIRED_GENERATION.items():
        if config.get(key) != expected:
            raise ValueError(f"generation config {key} is {config.get(key)!r}, expected {expected!r}")
    eos_ids = config.get("eos_token_id")
    if not isinstance(eos_ids, list) or CHAT_END_OF_TURN_TOKEN not in eos_ids:
        raise ValueError(f"generation config eos_token_id must list {CHAT_END_OF_TURN_TOKEN}: {eos_ids!r}")


def _completed_generation_config(explicit: dict[str, Any]) -> dict[str, Any]:
    """Add Marin's sampling defaults to the export's stop ids, keeping every explicit field."""
    config = dict(explicit)
    if config.get("do_sample", True):
        for key, value in MARIN_GENERATION_CONFIG_DEFAULTS.items():
            config.setdefault(key, value)
    _validate_generation_config(config)
    return config


def _is_publishable(rel: str) -> bool:
    """Skip export resume markers and runtime timings, which are not part of the model artifact."""
    return rel not in {"README.md", "LICENSE", GENERATION_CONFIG_FILENAME} and not rel.startswith(EXCLUDED_PREFIXES)


def cmd_inspect(args: argparse.Namespace) -> None:
    """Report an export's file inventory and the metadata this publisher relies on."""
    report: dict[str, Any] = {}
    for export in args.exports:
        files = _list_tree(export)
        entry: dict[str, Any] = {
            "files": len(files),
            "bytes": sum(item["size"] for item in files),
            "shards": sum(1 for item in files if item["rel"].endswith(".safetensors")),
            "names": sorted(item["rel"] for item in files),
        }
        if files:
            entry["manifest"] = _read_json(f"{export}/{MANIFEST_FILENAME}")["export_id"]
            entry["config"] = _read_json(f"{export}/config.json")
            entry["generation_config"] = _read_json(f"{export}/{GENERATION_CONFIG_FILENAME}")
        report[export] = entry
    print(json.dumps(report, indent=2))


def cmd_publish(args: argparse.Namespace) -> None:
    card_bytes = args.model_card.read_bytes()
    license_bytes = args.license.read_bytes()
    _validate_card_and_license(card_bytes, license_bytes)

    fs, _ = filesystem_for(args.export)
    files = _list_tree(args.export)
    if not files:
        raise FileNotFoundError(f"No files found at {args.export}")

    upload_items = [item for item in files if _is_publishable(item["rel"])]
    rel_names = {item["rel"] for item in files}
    if GENERATION_CONFIG_FILENAME not in rel_names:
        raise FileNotFoundError(f"{args.export} has no {GENERATION_CONFIG_FILENAME}; export it before publishing")
    generation_config = _completed_generation_config(_read_json(f"{args.export}/{GENERATION_CONFIG_FILENAME}"))
    logger.info(
        "Found %d files (%.2f GB) at %s",
        len(upload_items),
        sum(item["size"] for item in upload_items) / 1e9,
        args.export,
    )

    extra_files = {
        "README.md": card_bytes,
        "LICENSE": license_bytes,
        GENERATION_CONFIG_FILENAME: (json.dumps(generation_config, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }

    api = HfApi(token=require_secret("HF_TOKEN"))
    api.create_repo(args.repo_id, repo_type="model", private=False, exist_ok=True)
    existing = set(api.list_repo_files(args.repo_id, repo_type="model"))
    if existing - {".gitattributes"}:
        raise FileExistsError(f"Refuse to overwrite populated repository: {args.repo_id} ({sorted(existing)[:5]})")

    expected_meta: dict[str, tuple[int, str]] = {}

    def preupload(item: dict[str, Any]) -> CommitOperationAdd:
        payload = fs.cat_file(item["path"])
        if len(payload) != item["size"]:
            raise ValueError(f"Size mismatch for {item['rel']}: {len(payload)} != {item['size']}")
        sha = hashlib.sha256(payload).hexdigest()
        expected_meta[item["rel"]] = (len(payload), sha)
        operation = CommitOperationAdd(path_in_repo=item["rel"], path_or_fileobj=payload)
        api.preupload_lfs_files(args.repo_id, additions=[operation], repo_type="model", num_threads=1, free_memory=True)
        logger.info("Preuploaded %s (%.1f MB, sha256=%s...)", item["rel"], len(payload) / 1e6, sha[:12])
        return operation

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        operations = list(executor.map(preupload, upload_items))

    for name, content in extra_files.items():
        expected_meta[name] = (len(content), hashlib.sha256(content).hexdigest())
        operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=content))

    commit = api.create_commit(
        args.repo_id, repo_type="model", operations=operations, commit_message=args.commit_message
    )
    logger.info("Committed %d files to %s@%s", len(operations), args.repo_id, commit.oid)

    # Anonymous read-back: the repository must open without credentials and match the staged bytes.
    public = HfApi(token=False)
    info = public.model_info(args.repo_id, revision=commit.oid, files_metadata=True)
    if info.private:
        raise RuntimeError(f"Repository {args.repo_id} is private; expected public.")
    siblings = {sibling.rfilename: sibling for sibling in info.siblings}
    for name, (expected_size, expected_sha) in expected_meta.items():
        if name not in siblings:
            raise RuntimeError(f"Missing {name} in published repo {args.repo_id}")
        remote = siblings[name]
        if remote.size != expected_size:
            raise RuntimeError(f"Size mismatch on HF for {name}: {remote.size} != {expected_size}")
        if remote.lfs is not None:
            if remote.lfs.sha256 != expected_sha:
                raise RuntimeError(f"LFS SHA256 mismatch for {name}: {remote.lfs.sha256} != {expected_sha}")
        else:
            local = hf_hub_download(args.repo_id, name, revision=commit.oid, token=False)
            got_sha = hashlib.sha256(Path(local).read_bytes()).hexdigest()
            if got_sha != expected_sha:
                raise RuntimeError(f"Regular file SHA256 mismatch for {name}: {got_sha} != {expected_sha}")

    public_card = Path(hf_hub_download(args.repo_id, "README.md", revision=commit.oid, token=False)).read_bytes()
    public_license = Path(hf_hub_download(args.repo_id, "LICENSE", revision=commit.oid, token=False)).read_bytes()
    _validate_card_and_license(public_card, public_license)
    public_generation = json.loads(
        Path(hf_hub_download(args.repo_id, GENERATION_CONFIG_FILENAME, revision=commit.oid, token=False)).read_text()
    )
    _validate_generation_config(public_generation)

    result = {
        "repo_id": args.repo_id,
        "url": f"https://huggingface.co/{args.repo_id}",
        "commit": commit.oid,
        "public": not info.private,
        "export": args.export,
        "files_verified": len(expected_meta),
        "total_gb": round(sum(size for size, _ in expected_meta.values()) / 1e9, 3),
        "generation_config": public_generation,
        "license_sha256": LICENSE_SHA256,
    }
    print(json.dumps(result, indent=2))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    inspect = sub.add_parser("inspect", help="Inventory export prefixes and print their metadata.")
    inspect.add_argument("--exports", nargs="+", required=True)

    publish = sub.add_parser("publish", help="Publish one export to a public HF repo and verify anonymous read-back.")
    publish.add_argument("--export", required=True)
    publish.add_argument("--repo-id", required=True)
    publish.add_argument("--model-card", type=Path, required=True)
    publish.add_argument("--license", type=Path, default=Path("experiments/sftscale134_hf/LICENSE.OpenMDW-1.1"))
    publish.add_argument("--commit-message", required=True)
    publish.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()
    configure_coreweave_s3()
    if args.cmd == "inspect":
        cmd_inspect(args)
    else:
        cmd_publish(args)


if __name__ == "__main__":
    main()
