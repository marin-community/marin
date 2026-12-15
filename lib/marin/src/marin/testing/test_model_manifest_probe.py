# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe vendor model manifest imports with the top-level package disabled."""

import json
import sys
from unittest.mock import patch


def main(repo_root: str) -> None:
    sys.path.insert(0, repo_root)
    from vendor.skyrl.marinskyrl.model_manifest import (  # noqa: PLC0415 - isolate the vendor import first
        ModelManifest,
        ModelManifestFile,
        build_model_manifest,
    )

    names = ("config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json")
    entries = tuple(ModelManifestFile(path=name, size=2, sha256="a" * 64) for name in names)
    manifest = build_model_manifest(entries, "test/model", "b" * 40)
    restored = ModelManifest.from_mapping(json.loads(manifest.model_dump_json()), "/tmp/model")
    assert restored.identity == manifest.identity
    print(json.dumps([entry.path for entry in restored.files]))


if __name__ == "__main__":
    with patch.dict(sys.modules, {"marinskyrl": None}):
        main(sys.argv[1])
