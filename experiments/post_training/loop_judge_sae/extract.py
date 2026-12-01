# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Residual-stream activation extraction for the loop-judge SAE pipeline.

Runs INSIDE an Iris GPU job (single H100, cw-rno2a, interactive priority) via
HF transformers: loads gemma-4-26B-A4B (or Qwen3.6-35B-A3B), reads serialized
traces, and writes per-position hidden states at one or two residual-stream
layers. Mid-depth first, one deeper layer if cheap (coordinator plan).

Design notes:
- Traces reach ~190k chars (~50k policy tokens), so extraction windows: each
  trace is tokenized once and split into overlapping windows of at most
  --max-window tokens. Within each window, residuals are sampled at every
  --sample-every tokens plus the final position (the whole hidden-states
  tensor is already computed by the forward pass, so extra samples are nearly
  free; they keep the SAE corpus large enough for ~16k latents).
- Padding is RIGHT: with right padding and causal attention, real-token
  positions are unaffected by trailing pads, and absolute sampled positions
  are real tokens. Gemma tokenizers often default to LEFT padding (generation
  convention), which would misindex sampled positions, so the side is forced.
- One .npz per layer: `residuals` [n, d] float16, `trace_idx` [n] int32,
  `token_pos` [n] int32 (absolute token offset within the trace).
- No accelerate dependency: the model loads to CPU RAM then moves to CUDA.

This module is import-safe on CPU (torch imports live inside extract()).
"""

import argparse
import json
import time
from pathlib import Path


def sample_positions(length: int, every: int) -> list[int]:
    """Positions to sample in a window of `length` real tokens: every `every`
    tokens plus the last position. Sorted, deduplicated."""
    if length <= 0:
        return []
    return sorted({*range(every - 1, length, every), length - 1})


def windowed_token_ids(tokenizer, text: str, max_window: int, stride: int) -> list[tuple[int, list[int]]]:
    """Tokenize once, then (start_offset, window) pairs of at most max_window ids."""
    ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    if not ids:
        return []
    if len(ids) <= max_window:
        return [(0, ids)]
    windows = []
    start = 0
    while start < len(ids):
        windows.append((start, ids[start : start + max_window]))
        if start + max_window >= len(ids):
            break
        start += stride
    return windows


def extract(traces_path: Path, model_name: str, layers: list[int], out_dir: Path,
            max_window: int, stride: int, sample_every: int, batch_windows: int,
            device: str = "cuda") -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in traces_path.read_text().splitlines()]
    print(f"extraction: {len(rows)} traces, model {model_name}, layers {layers}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Right padding keeps real tokens at absolute positions; LEFT padding (the
    # generation-time default for many Gemma tokenizers) would misindex them.
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    # Call the INNER text model: the full ForConditionalGeneration forward
    # materializes [batch, seq, 262k-vocab] logits (~17GB at batch 4 x 8192),
    # which OOMs an H100 and is never needed for hidden states.
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    hidden = model.config.text_config.hidden_size
    print(f"model loaded; hidden size {hidden}", flush=True)

    buffers: dict[int, list] = {layer: [] for layer in layers}
    trace_idx: list[int] = []
    token_pos: list[int] = []

    def batches(items: list, size: int):
        for i in range(0, len(items), size):
            yield items[i : i + size]

    t0 = time.time()
    n_windows = 0
    n_empty = 0
    with torch.no_grad():
        for ti, row in enumerate(rows):
            windows = windowed_token_ids(tokenizer, row["text"], max_window, stride)
            if not windows:
                n_empty += 1
            for batch in batches(windows, batch_windows):
                encoded = tokenizer.pad(
                    [{"input_ids": w} for _, w in batch], padding=True, return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(inner.device)
                attention_mask = encoded["attention_mask"].to(inner.device)
                out = inner(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True)
                lengths = attention_mask.sum(dim=1)
                for layer in layers:
                    states = out.hidden_states[layer]  # [b, seq, d]
                    for bi, (start, w) in enumerate(batch):
                        length = int(lengths[bi])
                        positions = sample_positions(length, sample_every)
                        if not positions:
                            continue
                        picked = states[bi, positions]  # [n_pos, d]
                        buffers[layer].append(picked.to(torch.float16).cpu().numpy())
                        if layer == layers[0]:
                            trace_idx.extend([ti] * len(positions))
                            token_pos.extend(start + p for p in positions)
                n_windows += len(batch)
            if (ti + 1) % 50 == 0:
                n_samples = len(trace_idx)
                print(f"  {ti + 1}/{len(rows)} traces, {n_windows} windows, "
                      f"{n_samples} samples, {time.time() - t0:.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_idx_arr = np.asarray(trace_idx, dtype=np.int32)
    token_pos_arr = np.asarray(token_pos, dtype=np.int32)
    meta = {"model": model_name, "layers": layers, "n_traces": len(rows),
            "traces_path": str(traces_path), "max_window": max_window,
            "stride": stride, "sample_every": sample_every, "hidden": hidden,
            "n_windows": n_windows, "n_empty_traces": n_empty,
            "n_samples": int(len(trace_idx_arr)),
            "trace_ids": [r["trace_id"] for r in rows]}
    (out_dir / "meta.json").write_text(json.dumps(meta))
    for layer in layers:
        arr = np.concatenate(buffers[layer], axis=0)
        np.savez_compressed(
            out_dir / f"layer_{layer}.npz",
            residuals=arr,
            trace_idx=trace_idx_arr,
            token_pos=token_pos_arr,
        )
        print(f"layer {layer}: {tuple(arr.shape)} residuals -> "
              f"{out_dir / f'layer_{layer}.npz'}", flush=True)
    print(f"done: {n_windows} windows, {len(trace_idx)} samples, "
          f"{n_empty} empty traces, {time.time() - t0:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Residual extraction for loop-judge SAE")
    parser.add_argument("--traces", type=Path, required=True,
                        help="JSONL of {trace_id, text} rows (see serialize.py)")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 25],
                        help="residual-stream layer indices (gemma-4-26B has 30)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-window", type=int, default=8192,
                        help="max tokens per forward window (memory bound)")
    parser.add_argument("--stride", type=int, default=6144,
                        help="window stride (overlap = max-window - stride)")
    parser.add_argument("--sample-every", type=int, default=64,
                        help="sample residuals every N tokens per window (+ last)")
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--device", default="cuda", help="cpu for local smoke validation")
    args = parser.parse_args()
    extract(args.traces, args.model, args.layers, args.out_dir,
            args.max_window, args.stride, args.sample_every, args.batch_windows,
            device=args.device)


if __name__ == "__main__":
    main()
