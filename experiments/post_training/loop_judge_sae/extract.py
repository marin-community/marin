# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Residual-stream activation extraction for the loop-judge SAE pipeline.

Runs INSIDE an Iris GPU job (single H100, cw-rno2a, interactive priority) via
HF transformers: loads gemma-4-26B-A4B (or Qwen3.6-35B-A3B), reads serialized
traces, and writes per-window hidden states at one or two residual-stream
layers. Mid-depth first, one deeper layer if cheap (coordinator plan).

Design notes:
- Traces reach ~260k chars (~65k policy tokens), so extraction windows: each
  trace is tokenized once and split into overlapping windows of at most
  --max-window tokens; each window's LAST-token residual is one sample. This
  bounds memory while covering every trace span (stride < max-window gives
  overlapping coverage).
- One .npz per layer: `residuals` [n, d] float16, `trace_idx` [n] int32,
  `window_start` [n] int32 (token offset of each window within its trace).
- Runs left-padded batches so the last-token residual is the last REAL token.

This module is import-safe on CPU (torch imports live inside extract()).
"""

import argparse
import json
import time
from pathlib import Path


def windowed_token_ids(tokenizer, text: str, max_window: int, stride: int) -> list[tuple[int, list[int]]]:
    """Tokenize once, then (start_offset, window) pairs of at most max_window ids."""
    ids = tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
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
            max_window: int, stride: int, max_traces: int, batch_windows: int) -> None:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in traces_path.read_text().splitlines()]
    if max_traces:
        rows = rows[:max_traces]
    print(f"extraction: {len(rows)} traces, model {model_name}, layers {layers}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    hidden = model.get_output_embeddings().weight.shape[1]
    print(f"model loaded; hidden size {hidden}", flush=True)

    buffers: dict[int, list] = {layer: [] for layer in layers}
    trace_idx: list[int] = []
    window_start: list[int] = []

    def batches(items: list, size: int):
        for i in range(0, len(items), size):
            yield items[i : i + size]

    t0 = time.time()
    n_windows = 0
    with torch.no_grad():
        for ti, row in enumerate(rows):
            windows = windowed_token_ids(tokenizer, row["text"], max_window, stride)
            for batch in batches(windows, batch_windows):
                encoded = tokenizer.pad(
                    [{"input_ids": w} for _, w in batch], padding=True, return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(model.device)
                attention_mask = encoded["attention_mask"].to(model.device)
                out = model(input_ids=input_ids, attention_mask=attention_mask,
                            output_hidden_states=True)
                lengths = attention_mask.sum(dim=1) - 1
                for layer in layers:
                    states = out.hidden_states[layer]  # [b, seq, d]
                    picked = states[torch.arange(states.shape[0], device=states.device), lengths]
                    buffers[layer].append(picked.to(torch.float16).cpu().numpy())
                trace_idx.extend([ti] * len(batch))
                window_start.extend(start for start, _ in batch)
                n_windows += len(batch)
            if (ti + 1) % 25 == 0:
                print(f"  {ti + 1}/{len(rows)} traces, {n_windows} windows, "
                      f"{time.time() - t0:.0f}s", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": model_name, "layers": layers, "n_traces": len(rows),
            "traces_path": str(traces_path), "max_window": max_window,
            "stride": stride, "hidden": hidden,
            "trace_ids": [r["trace_id"] for r in rows]}
    (out_dir / "meta.json").write_text(json.dumps(meta))
    for layer in layers:
        arr = np.concatenate(buffers[layer], axis=0)
        np.savez_compressed(
            out_dir / f"layer_{layer}.npz",
            residuals=arr,
            trace_idx=np.asarray(trace_idx, dtype=np.int32),
            window_start=np.asarray(window_start, dtype=np.int32),
        )
        print(f"layer {layer}: {tuple(arr.shape)} residuals -> "
              f"{out_dir / f'layer_{layer}.npz'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Residual extraction for loop-judge SAE")
    parser.add_argument("--traces", type=Path, required=True,
                        help="JSONL of {trace_id, text} rows (see serialize.py)")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument("--layers", type=int, nargs="+", default=[15, 25],
                        help="residual-stream layer indices (gemma-4 has 30)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-window", type=int, default=8192,
                        help="max tokens per forward window (memory bound)")
    parser.add_argument("--stride", type=int, default=6144,
                        help="window stride (overlap = max-window - stride)")
    parser.add_argument("--max-traces", type=int, default=0, help="0 = all")
    parser.add_argument("--batch-windows", type=int, default=4)
    args = parser.parse_args()
    extract(args.traces, args.model, args.layers, args.out_dir,
            args.max_window, args.stride, args.max_traces, args.batch_windows)


if __name__ == "__main__":
    main()
