# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Delphi 1e22 dense-SFT — the first worked example of the general ``sft_step`` launcher.

Reproduces the LLaMA-Factory magpie-90 / warmup-10 cold-start SFT recipe in Levanter, validated at
LLaMA-Factory parity (MATH-500 48.0 vs 44.2) on the Delphi Levanter-SFT parity experiment. It is a
plain ``SFTSpec`` that passes in the Delphi v0 chat template, so the launcher itself stays
model-agnostic.

  * math-strong source: magpie ``Magpie-Align/Magpie-Llama-3.3-Pro-500K-Filtered`` (ShareGPT
    ``conversations``/``from``/``value``) at weight 0.9, blended with the fixed ``delphi_warmup``
    CoT slice ``laion/llama-nemotron-science-reasoning-on-le3000tok-100k`` (OpenAI ``messages``) at
    0.1.
  * math-weak variant (``SPEC_WC50M``): swaps the first ``DatasetSpec`` for
    ``nyu-dice-lab/wildchat50m-rewild-sft-385700`` at the same weights and LR, so the instruction
    dataset is the only varying factor.

``model_ref`` pins a prepared Delphi checkpoint + tokenizer on the Hub. Reserved slots are renamed so
``<|start_think|>``=128002 … are single ids, and since pretraining rarely or never predicted those
tokens, their embedding and LM-head rows are reinitialized. ``HFModel`` copies that commit to the
regional prefix on CPU before training and loads both from the copy.
:func:`delphi_prepared_checkpoint_step` regenerates a prepared checkpoint reproducibly from the raw
``laion/delphi-*`` base. A future config can instead depend on such a step directly (``PreparedModel``) to build
its inputs from a clean prefix.

Remaining prerequisites:
  * ``revision`` pins are placeholders (``"main"``); resolve the 7-char commit per dataset so the
    transform fingerprints are content-stable.
  * ``num_train_steps`` is a packed 1-epoch count (magpie 313,007,558 tokens / 4096 / 0.9 / 16 =
    5307), recomputed per dataset because chat packing puts several conversations per sequence.
    Deriving it from ``num_train_epochs`` against a chat ``TokenizedCache`` is now supported (#7244);
    these specs keep the hand-computed count until the pins are resolved.

Launch on a TPU slice or CoreWeave H100s::

    python -m experiments.sft.configs.delphi_1e22 --accelerator v4-64
    python -m experiments.sft.configs.delphi_1e22 --accelerator 8xH100
"""

from levanter.optim.config import AdamConfig
from marin.execution.lazy import ArtifactStep

from experiments.sft.delphi_chat_template import DELPHI_RESERVED_TOKEN_RENAMES, DELPHI_V0_CHAT_TEMPLATE
from experiments.sft.launcher import DatasetSpec, HFModel, SFTSpec, run_sft_cli
from experiments.sft.prepare_checkpoint import HubCheckpoint, MeanRowInit, prepare_checkpoint_step

# Prepared (reserved slots renamed, their token rows reinitialized) checkpoint + tokenizer; build one with
# delphi_prepared_checkpoint_step.
DELPHI_1E22_PREPARED_CKPT = "laion/delphi-1e22-p33m67-32p07b-lr0.67-54770ae7"
# The Hub commit SFT loads; HFModel copies it to the regional prefix before training.
DELPHI_1E22_PREPARED_REVISION = "56cc5aaf65cd59d6632962cee636a0423abfbf66"

# Raw base for the preparation step: reserved slots still named ``<|reserved_special_token_N|>``.
DELPHI_1E22_BASE_MODEL = "laion/delphi-1e22-p33m67-32p07b-lr0.67-54770ae7"
DELPHI_1E22_BASE_REVISION = "56cc5aaf65cd59d6632962cee636a0423abfbf66"

# The prepared tokenizer already has <|start_think|>=128002 … as single ids, so HFModel's defaults
# (qwen3, eos 128001 + 128009) apply unchanged; both specs share this model source.
_DELPHI_MODEL = HFModel(model_ref=f"{DELPHI_1E22_PREPARED_CKPT}@{DELPHI_1E22_PREPARED_REVISION}")

# The magpie-90 / warmup-10 cold-start recipe LR; cosine to 0, 10% warmup (LLaMA-Factory parity).
_DELPHI_OPTIMIZER = AdamConfig(
    learning_rate=1e-5,
    beta1=0.9,
    beta2=0.98,
    epsilon=1e-8,
    max_grad_norm=1.0,
    weight_decay=0.0,
    lr_schedule="cosine",
    warmup=0.1,
    min_lr_ratio=0.0,
)


def delphi_prepared_checkpoint_step() -> ArtifactStep:
    """The ``ArtifactStep`` that reproducibly builds the prepared Delphi checkpoint from the raw base.

    Renames the reserved slots and redraws their embedding and LM-head rows (:class:`MeanRowInit`),
    since pretraining rarely or never predicted those tokens. ``SPEC`` points ``model_ref``
    at a staged copy of this step's output; run it to (re)generate that artifact.
    """
    return prepare_checkpoint_step(
        name="checkpoints/delphi-1e22-prepared",
        version="2026.07.16",
        source=HubCheckpoint(DELPHI_1E22_BASE_MODEL, DELPHI_1E22_BASE_REVISION),
        token_renames=DELPHI_RESERVED_TOKEN_RENAMES,
        row_init=MeanRowInit(token_ids=tuple(sorted(DELPHI_RESERVED_TOKEN_RENAMES)), seed=0),
    )


_MAGPIE = DatasetSpec(
    slug="magpie",  # math-strong
    hf_dataset_id="Magpie-Align/Magpie-Llama-3.3-Pro-500K-Filtered",
    revision="main",  # TODO: pin 7-char commit
    adapter_kwargs=dict(
        conversation_column="conversations",
        role_key="from",
        content_key="value",
        user_value="human",
        assistant_value="gpt",
    ),
    weight=0.9,
)

_WARMUP = DatasetSpec(
    slug="delphi_warmup",  # fixed 10% CoT slice (already OpenAI messages/{role,content})
    hf_dataset_id="laion/llama-nemotron-science-reasoning-on-le3000tok-100k",
    revision="main",  # TODO: pin 7-char commit
    adapter_kwargs=dict(),  # multi_turn_adapter defaults: messages / role / user / assistant
    weight=0.1,
)

# math-weak counterpart: same weights and LR, only the instruction dataset changes.
_WILDCHAT_386K = DatasetSpec(
    slug="wc386k",  # math-weak (wildchat50m)
    hf_dataset_id="nyu-dice-lab/wildchat50m-rewild-sft-385700",
    revision="main",  # TODO: pin 7-char commit
    adapter_kwargs=dict(conversation_column="conversation"),  # role/content, user/assistant defaults
    weight=0.9,
)

# The math-strong DoD config (the parity reproduction).
SPEC = SFTSpec(
    name="checkpoints/delphi-1e22-magpie-warmup-levanter-sft",
    version="2026.07.15",
    model=_DELPHI_MODEL,
    chat_template=DELPHI_V0_CHAT_TEMPLATE,  # the Delphi jinja passed in as a parameter
    datasets=[_MAGPIE, _WARMUP],
    optimizer=_DELPHI_OPTIMIZER,
    seq_len=4096,
    batch_size=16,
    num_train_steps=5307,  # packed 1-epoch (magpie); recompute if the dataset/seq_len changes
)

# The math-weak sibling (swap magpie -> wildchat50m; recompute num_train_steps for its token count).
SPEC_WC50M = SFTSpec(
    name="checkpoints/delphi-1e22-wc50m-warmup-levanter-sft",
    version="2026.07.15",
    model=_DELPHI_MODEL,
    chat_template=DELPHI_V0_CHAT_TEMPLATE,
    datasets=[_WILDCHAT_386K, _WARMUP],
    optimizer=_DELPHI_OPTIMIZER,
    seq_len=4096,
    batch_size=16,
    num_train_steps=5307,  # TODO: recompute from the wildchat_386k packed token count
)


if __name__ == "__main__":
    run_sft_cli(SPEC)
