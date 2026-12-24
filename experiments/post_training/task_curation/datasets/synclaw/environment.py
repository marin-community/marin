# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pinned BioNeMo-SynClaw actor image and stock served to Litmus Tier 7 tasks.

Every Litmus v0.3 Tier 7 task pins this image digest, the SynClaw v0.1.1 source revision, the
eMolecules 2026-12-01 parent catalog plus SynClaw's 37 common reagents, and the resulting SQLite
database digest. The image is built by the checked-in ``RuntimeDockerfile`` recipe and
``scripts/synclaw_image.py``; the database stays in a private registry image because eMolecules
does not permit redistribution of its raw or derived catalog files.
"""

SYNCLAW_REVISION = "94305897e50e05143842b01d10d1942b277b1f82"
"""BioNeMo-SynClaw v0.1.1 release commit, the revision the dataset and NeMo Gym pin."""

SYNCLAW_VERSION = "0.1.1"
SYNCLAW_REPOSITORY = "NVIDIA-BioNeMo/SynClaw"
SYNCLAW_ARCHIVE_URL = f"https://github.com/{SYNCLAW_REPOSITORY}/archive/{SYNCLAW_REVISION}.tar.gz"
SYNCLAW_ARCHIVE_SHA256 = "75f9ab52d881dd715dd935877d966363abf63bf5555f0dc3d6642b63674ada6c"
SYNCLAW_LICENSE = "Apache-2.0"
REACTION_TEMPLATES_LICENSE = "OpenMDW-1.1 (ORD subset CC-BY-SA-4.0)"

EMOLECULES_RELEASE = "2026-12-01"
EMOLECULES_ARCHIVE_URL = f"https://downloads.emolecules.com/orderbb/{EMOLECULES_RELEASE}/parent.smi.gz"
EMOLECULES_ARCHIVE_SHA256 = "f8f2d8126148df0fabd53b75681360e18f9d6974e9821f1b7e66c86f2856dcf2"
COMMON_REAGENTS_SHA256 = "8328edcc807a7d86a80e3089f9c21c0bb43a0924bc1ae133b2887817a12a882b"
"""The 37 common reagents shipped in ``data/building_blocks/common_reagent_building_blocks.txt``."""
EMOLECULES_OUTPUT_SHA256 = "cd0417d37ddb1421b0a50336a552d0b17c5e624cb17a693eeb211ceed7c49af5"
DATABASE_SHA256 = "4781e2032679a20b62d80190e133e29461bf62bc00498c5cd743d28141832761"
DATABASE_BYTES = 3171352576
DATABASE_BUILDING_BLOCKS = 5439996
DATABASE_TEMPLATES = 501

PROMPT_FINGERPRINT = "aa06507088fa"
HIDE_TARGET_BUILDING_BLOCK = True
MAX_SIMILARITY_REWARD = 0.5

RUNTIME_PACKAGES = ("rdkit==2026.3.2", "numpy==2.4.6", "pillow==13.0.0")

IMAGE_REGISTRY = "cr.hf.co/open-athena/litmus-synclaw"
ACTOR_IMAGE = (
    "cr.hf.co/open-athena/litmus-synclaw@" "sha256:1ffbc52ff7326bb34b98fbcbd17784407d6f6ac571f11286f2b2a89877edfe8f"
)
GRADER_IMAGE = ACTOR_IMAGE
