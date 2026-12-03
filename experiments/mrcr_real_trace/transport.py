"""Download two pinned packets into one work folder, verify every byte, then run job.main.

base packet  : the reviewed MRCR packet (tokenizer, b2 decontamination index, word-index, decontam.py),
               already staged in-region under its SHA256SUMS digest.
trace packet : this job's code and real-trace pool, staged under its own SHA256SUMS digest.
"""
from hashlib import file_digest, sha256
from pathlib import Path
import shutil
import tempfile

BASE_CONTENT = "453456e333d0d21e16f8c1e6232c7001d4948edb96de007a9f33abea0c2c1fa1"
BASE_ASSETS = "s3://marin-rno2a/tmp/ttl=30d/mrcr-anti-recency-20261202/assets/" + BASE_CONTENT
TRACE_ASSETS = "s3://marin-rno2a/tmp/ttl=30d/mrcr-real-trace/assets/"
FROM_BASE = ("tokenizer", "b2", "word-index", "decontam.py")


def digest(path):
    with Path(path).open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def entries(manifest, content):
    if sha256(manifest).hexdigest() != content:
        raise ValueError("Incorrect content manifest")
    return [line.split("  ", 1) for line in manifest.decode().splitlines()]


def download(fs, prefix, manifest, content, dest):
    for checksum, name in entries(manifest, content):
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with fs.open(f"{prefix}/{name}", "rb") as src, path.open("xb") as out:
            shutil.copyfileobj(src, out, 1024 * 1024)
        if digest(path) != checksum:
            raise ValueError("Invalid staged asset: " + name)


def assemble(fs, base_manifest, trace_manifest, trace_content, folder, *, base_prefix=BASE_ASSETS, trace_prefix=None):
    """Download both packets under folder; return the job root (trace packet plus links into the base packet)."""
    base, root = folder / "base", folder / "job"
    download(fs, base_prefix, base_manifest, BASE_CONTENT, base)
    download(fs, trace_prefix or TRACE_ASSETS + trace_content, trace_manifest, trace_content, root)
    for name in FROM_BASE:
        (root / name).symlink_to(base / name)
    return root


def cw_fs():
    """CoreWeave S3 filesystem from the CW_KEY_ID / CW_KEY_SECRET job secrets.

    Iris delivers job secrets as read-only files under /run/rigging/secrets, not as environment variables;
    require_secret reads the file first and falls back to the environment.

    CoreWeave task pods export FSSPEC_S3 (in-cluster endpoint, addressing style, request bounds), which fsspec
    applies as defaults. Passing another endpoint in client_kwargs then makes s3fs send endpoint_url twice
    (TypeError in create_client), so inside a pod only the credentials are given. Elsewhere the public endpoint
    is set as the top-level endpoint_url.
    """
    import os
    import fsspec
    from rigging.secrets import require_secret
    options = dict(key=require_secret("CW_KEY_ID"), secret=require_secret("CW_KEY_SECRET"), skip_instance_cache=True)
    if "FSSPEC_S3" not in os.environ:
        options.update(endpoint_url="https://cwobject.com", config_kwargs={"s3": {"addressing_style": "virtual"}})
    return fsspec.filesystem("s3", **options)


def run_remote(base_manifest, trace_manifest, trace_content):
    fs = cw_fs()
    with tempfile.TemporaryDirectory() as folder:
        root = assemble(fs, base_manifest, trace_manifest, trace_content, Path(folder))
        import sys
        sys.path.insert(0, str(root))
        from job import main
        return main(root, fs=fs)
