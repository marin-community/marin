# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Published SFT data mixes that Snowball and Mochi SFT presets train on.

Each mix is a ``PreparedData`` LM data manifest, derived from its release manifest by a step that
sets how the caches are packed. The manifests leave ``mixture_start_step`` unset, so
one mix serves both models: Snowball starts the mixture at step 0 and Mochi at its restored checkpoint
step. The release history and per-source contents of every mix are indexed in
https://github.com/marin-community/marin/issues/12199.
"""

import json
from typing import Any

from marin.execution.artifact import Artifact
from marin.execution.lazy import OUT, ArtifactStep, apply
from rigging.filesystem.storage_path import StoragePath

from experiments.sft.prepared_data import PreparedData

SFT_MIX_TOKENIZER = "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18"

_MANIFEST = "data.json"
SFT_COMPONENT_PREFIX = "sft/"
# Llama-3 chat framing in the SFT tokenizer: the header-start token, then an assistant header.
SERIALIZED_CHAT_FORMAT = {
    "type": "serialized_chat",
    "message_start_id": 128006,
    "assistant_prefix": [128006, 78191, 128007, 198],
}


def packed_manifest(manifest: dict[str, Any], *, pack: int, pack_lookahead_window: int) -> dict[str, Any]:
    """Return ``manifest`` with every component packed into full sequences.

    The exp3-data-mix releases store one document per cache row in the prebuilt format, which
    Levanter serves one row per sequence. Chat sources become serialized chat, which packs up to
    ``pack`` documents per sequence and scores assistant turns only; the other sources become
    text, which scores every token.
    """
    components = {}
    for name, component in manifest["components"].items():
        if component.get("type") != "cached":
            raise ValueError(f"{name} is a {component.get('type')!r} component; only cached components are repacked")
        chat = name.startswith(SFT_COMPONENT_PREFIX)
        components[name] = {
            **component,
            "format": SERIALIZED_CHAT_FORMAT if chat else {"type": "text"},
            "pack": pack,
            "pack_lookahead_window": pack_lookahead_window,
        }
    return {**manifest, "components": components}


def _write_packed_manifest(*, output: str, release: str, pack: int, pack_lookahead_window: int) -> None:
    manifest = json.loads((StoragePath(release) / _MANIFEST).read_text())
    packed = packed_manifest(manifest, pack=pack, pack_lookahead_window=pack_lookahead_window)
    directory = StoragePath(output)
    directory.mkdirs()
    (directory / _MANIFEST).write_text(json.dumps(packed, sort_keys=True))


# V10 with balanced tool-conversation repairs, released 2026-11-26 (release-complete-v10.1.json);
# one epoch at batch 256 and 262,144 positions is 1,680 updates.
_V10_1_RELEASE = ArtifactStep.adopt(
    "documents/sft-mixes/exp3-v10-1",
    "2026.11.26",
    "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1",
    kind=Artifact,
    read_only=True,
)
# The SFT exposure of long-loop round 4 (Exp4 in #11337): 360 updates of 256 sequences, 24.16B
# positions at 262,144 per sequence. Each V10.1 preset derives its update count from it.
V10_1_SEQUENCES = 360 * 256
# Cap 256 and lookahead 128 are the packing the Exp3 runtime used for these caches.
# The recomputed assistant-only mask equals the release's stored loss weights on every chat source
# but sft/source/calibforge-relay/terminus2 (1.1% of the mixture weight), whose stored weights
# score only some assistant turns; serialized chat scores all of them. Accepted for these presets.
V10_1 = PreparedData(
    apply(
        "documents/sft-mixes/exp3-v10-1-packed",
        _write_packed_manifest,
        version="2026.12.04",
        output=OUT,
        release=_V10_1_RELEASE,
        pack=256,
        pack_lookahead_window=128,
    ),
    _MANIFEST,
    SFT_MIX_TOKENIZER,
)
