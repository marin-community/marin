# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sealed SFT data mixes that Snowball and Mochi SFT presets train on.

Each mix is a published LM data manifest pinned by the SHA-256 that its release seal records.
The manifests leave ``mixture_start_step`` unset, so one mix serves both models: Snowball starts
the mixture at step 0 and Mochi at its restored checkpoint step. The release history and per-source
contents of every mix are indexed in https://github.com/marin-community/marin/issues/12199.
"""

from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep

from experiments.sft.launcher import PreparedData

SFT_MIX_TOKENIZER = "s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18"

# V10 with balanced tool-conversation repairs. Sealed 2026-11-26 by release-complete-v10.1.json;
# one epoch at batch 256 and 262,144 positions is 1,680 updates.
V10_1 = PreparedData(
    ArtifactStep.adopt(
        "documents/sft-mixes/exp3-v10-1",
        "2026.11.26",
        "s3://marin-us-east-08a/marin/users/benfeuer/exp3-data-mix/2026.11.25-v10-1-balanced-toolconv/release-v10.1",
        kind=Artifact,
        read_only=True,
    ),
    "data.json",
    SFT_MIX_TOKENIZER,
    "3dc039e8de8b657c83c440047b7e30f9123f51772d0e0a3c2c7d5d9177695789",
)
