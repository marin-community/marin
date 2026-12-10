# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Convert a JSONL of chat conversations into the MTP trainer's packed rows (`packs`).

    python -m experiments.grug.moe_hero_ep.mtp.chat_to_packs --conversations chats.jsonl --tokenizer CHECKPOINT \
        --output DATA --validation_conversations 64

Each line is {"messages": [{"role": ..., "content": ...}, ...]}, optionally with "tools". Conversations are rendered
with the tokenizer's own chat template, which must mark assistant turns with `{% generation %}`; the loss mask is
those assistant tokens. A conversation longer than a pack is cut to its first pack_len + 1 tokens, and one with no
assistant token is skipped.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import draccus
import numpy as np
from levanter.tokenizers import MarinTokenizer, chat_template_has_generation_block, load_tokenizer

from experiments.grug.moe_hero_ep.mtp.packs import write_packed_rows

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ChatPackConfig:
    conversations: str
    """JSONL of {"messages": [...], "tools": [...] (optional)}."""
    tokenizer: str
    """The target checkpoint (or any directory or HF name with its tokenizer and chat template)."""
    output: str
    validation_conversations: int
    """Conversations held out for the head's eval."""
    pack_len: int = 131072
    seed: int = 0


def render(tokenizer: MarinTokenizer, conversation: dict) -> tuple[np.ndarray, np.ndarray]:
    """Token ids and assistant-token mask of one conversation."""
    kwargs = {"tools": conversation["tools"]} if "tools" in conversation else {}
    out = tokenizer.apply_chat_template_with_masks([conversation["messages"]], **kwargs)
    return np.asarray(out["input_ids"][0], np.int32), np.asarray(out["assistant_masks"][0], np.uint8)


def convert(config: ChatPackConfig) -> dict[str, int]:
    """Write the packed rows; returns the rows per split."""
    tokenizer = load_tokenizer(config.tokenizer)
    if tokenizer.chat_template is None or not chat_template_has_generation_block(tokenizer.chat_template):
        raise ValueError(f"{config.tokenizer}'s chat template has no {{% generation %}} block to mask assistant turns")
    documents, cut, skipped = [], 0, 0
    with Path(config.conversations).open() as f:
        for line in f:
            tokens, mask = render(tokenizer, json.loads(line))
            if len(tokens) > config.pack_len + 1:
                tokens, mask = tokens[: config.pack_len + 1], mask[: config.pack_len + 1]
                cut += 1
            if not mask[1:].any():
                skipped += 1
                continue
            documents.append((tokens, mask))
    logger.info("%d conversations (%d cut to a pack, %d without assistant tokens skipped)", len(documents), cut, skipped)
    return write_packed_rows(
        config.output,
        documents,
        pack_len=config.pack_len,
        validation_documents=config.validation_conversations,
        seed=config.seed,
    )


@draccus.wrap()
def main(config: ChatPackConfig) -> None:
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(convert(config)))


if __name__ == "__main__":
    main()
