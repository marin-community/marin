# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Source classification for the 2026.10.05 Grug SFT replay.

Stage 1 of the SFT replay method: resolve every allocation key of the
`Grug-67B-A2B-Datakit-SFT-262K-2026.10.05` mix (216 sources, ~253.9B tokens)
to its immutable download origin and classify how it can be joined back to
upstream Hugging Face rows.

All resolution is against the launcher commit `ce7c77abcb` (special_token_full_ab_grouped)
via `marin.datakit.sft_sources`. Every upstream repository is public.

Classes:

- ``direct`` — the chat adapter passes an upstream identifier through
  (`source_id`), so selection rows join to HF rows on that field alone.
- ``owned_derivative`` — the download origin is an open-athena or
  marin-community dataset we published, and the adapter passes an upstream
  identifier through. Locators point at our published derivative.
- ``transform_mapper_needed`` — the adapter emits no `source_id`, so the
  normalized-chat `source_id` falls back to the processed-chat document id
  (SHA-256 of the converted Harmony message serialization). The stage-3 join
  must re-run the adapter over the pinned revision and match document ids.
- ``private_origin`` / ``no_hf_origin`` — none in this mix.

The per-source inventory (repo, revision, files glob, upstream id field,
transform name) lives in ``sft_replay_inventory.json`` next to this module.
"""

import json
from pathlib import Path

INVENTORY_PATH = Path(__file__).parent / "sft_replay_inventory.json"

# Launcher commit of the 2026.10.05 full-ab SFT run.
LAUNCHER_COMMIT = "ce7c77abcb0ada792cd6d76ba3d80db74c33a859"

# Mixture file pinned by the model card (identical to the launcher's
# special_token_full_ab_grouped_mix.json).
MIX_PATH = "gs://marin-us-central2/grug_sft/2026.10.05/training_data_mix.json"

# Tokenized store manifest: 216 sources == 216 allocation keys.
STORES_MANIFEST = "gs://marin-us-central2/grug_sft/stores/full-ab-packed-2026.09.29.json"

CLASSES = ("direct", "owned_derivative", "transform_mapper_needed", "private_origin", "no_hf_origin")


def load_inventory() -> dict[str, dict]:
    """Return the stage-1 inventory keyed by allocation key."""
    with open(INVENTORY_PATH) as f:
        return json.load(f)


def class_counts(inventory: dict[str, dict] | None = None) -> dict[str, int]:
    """Return source counts per class, zero-filled for unused classes."""
    inventory = inventory or load_inventory()
    counts = dict.fromkeys(CLASSES, 0)
    for entry in inventory.values():
        counts[entry["class"]] += 1
    return counts
