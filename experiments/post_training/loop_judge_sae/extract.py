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
- One .npz per layer in the FINAL merged output: `residuals` [n, d] float16,
  `trace_idx` [n] int32, `token_pos` [n] int32 (absolute token offset within
  the trace). Extraction itself is SHARDED (one npz per 25 traces, uploaded as
  it completes, skipped on restart) so a timeout or preemption loses one shard
  of work instead of the whole run — r1's end-only writes saved nothing.
- No accelerate dependency: the model loads to CPU RAM then moves to CUDA.
  `load_model` reports the placement it achieved; the job logs it at startup so
  a CPU fallback is visible in the first minutes of a run, not six hours in
  (commit a91eddeb44 dropped the move-to-CUDA line and r1 ran the whole 26B
  forward on CPU with the H100 idle — the regression
  `test_load_model_moves_model_to_requested_device` pins down).

This module is import-safe on CPU (torch imports live inside extract()).
"""

import argparse
import json
import os
import time
from pathlib import Path


def sample_positions(length: int, every: int) -> list[int]:
    """Positions to sample in a window of `length` real tokens: every `every`
    tokens plus the last position. Sorted, deduplicated."""
    if length <= 0:
        return []
    return sorted({*range(every - 1, length, every), length - 1})


SHARD_TRACES = 25


def shard_spans(n_rows: int, shard_traces: int = SHARD_TRACES) -> list[tuple[int, int]]:
    """[start, end) trace spans, one shard file each."""
    if n_rows == 0:
        return []
    return [(start, min(start + shard_traces, n_rows)) for start in range(0, n_rows, shard_traces)]


def _batched_by_tokens(windows: list[tuple[int, list[int]]], batch_windows: int, max_batch_tokens: int):
    """Window batches bounded by BOTH count and total padded tokens.

    r2 OOMed with fixed count-batching: 4 x 8192-token windows plus the 26B
    weights (52 GiB) exceeded the H100's 79 GiB. The memory driver is padded
    positions per forward (hidden states for every layer materialize), so the
    budget bounds batch_tokens = max_window_length * batch_size.
    """
    batch: list[tuple[int, list[int]]] = []
    longest = 0
    for window in windows:
        candidate_longest = max(longest, len(window[1]))
        if batch and (len(batch) == batch_windows or (len(batch) + 1) * candidate_longest > max_batch_tokens):
            yield batch
            batch, longest = [], 0
        batch.append(window)
        longest = max(longest, len(window[1]))
    if batch:
        yield batch


def shard_name(start: int, end: int) -> str:
    return f"shard_{start:05d}_{end:05d}.npz"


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


def _hc_stream_mean(hidden_states: "torch.Tensor") -> "torch.Tensor":
    """Collapse hyper-connection streams, matching the model's own head.

    GLM5Next emits per-layer hidden states as [b, seq, hc_mult, d] (the model's
    `Glm5NextTextHyperHead` collapses them by unweighted mean); every other
    supported architecture emits [b, seq, d] already. Applied when the extra
    stream axis is present so downstream sampling sees one residual vector per
    token, and the sampled representation is exactly what the model's own head
    consumes.
    """
    if hidden_states.ndim == 4:
        return hidden_states.mean(dim=2)
    return hidden_states


def load_model(model_name: str, device: str = "cuda", device_map: str | None = None):
    """Tokenizer + inner text model on `device` (full ForConditionalGeneration
    wrappers materialize [batch, seq, 262k-vocab] logits — ~17GB at batch 4 x
    8192 — which OOMs an H100 and is never needed for hidden states).

    `device_map` (e.g. "auto") shards FP8 checkpoints too large for one GPU
    across all visible devices (GLM-5.3-Flash is 328GB); when set, placement is
    accelerate's business and `device` is ignored. Placement is logged either
    way so a CPU fallback is visible in the first minutes of a run."""
    import torch  # noqa: PLC0415  # heavy GPU deps stay out of import-time
    from transformers import (  # noqa: PLC0415  # optional
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES  # noqa: PLC0415  # optional

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Right padding keeps real tokens at absolute positions; LEFT padding (the
    # generation-time default for many Gemma tokenizers) would misindex them.
    tokenizer.padding_side = "right"
    load_kwargs = {"dtype": torch.bfloat16}
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    # Dispatch on model_type BEFORE from_pretrained. A model the CausalLM task
    # class does not cover (glm5_next / GLM-5.3-Flash) makes from_pretrained
    # render its "Model type should be one of ..." error by importing EVERY
    # config in the registry — and one broken optional-dep import anywhere turns
    # that into an opaque ModuleNotFoundError (job env: aria_text). The names
    # dicts answer without importing anything.
    config = AutoConfig.from_pretrained(model_name)
    if config.model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    else:
        model = AutoModelForImageTextToText.from_pretrained(model_name, **load_kwargs)
    assert model is not None
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if device_map is None:
        model.to(device)
    config = getattr(model.config, "text_config", None) or model.config
    hidden = config.hidden_size
    print(f"model loaded on {next(inner.parameters()).device}; hidden size {hidden}", flush=True)
    return tokenizer, inner, hidden


def extract_shards(
    traces_path: Path,
    model_name: str,
    layers: list[int],
    shard_dir: Path,
    max_window: int,
    stride: int,
    sample_every: int,
    batch_windows: int,
    shard_traces: int = SHARD_TRACES,
    device: str = "cuda",
    max_batch_tokens: int = 16384,
    device_map: str | None = None,
    on_shard=None,
) -> int:
    """Resumable extraction: one npz per `shard_traces` traces, written as soon
    as its span completes (atomic tmp-then-rename, so a kill cannot leave a
    half-written shard behind).

    Each shard carries `residuals_<layer>` [n, d] float16 per layer, the
    GLOBAL `trace_idx` and `token_pos`, its `span` [start, end), and the span's
    `trace_ids` — enough for `merge_shards` to verify the corpus has not
    drifted under a reused shard directory. Shards that already exist and
    parse are skipped, so a restarted job only recomputes the lost tail.
    `on_shard(path)` fires after each new shard lands (the job uses it to
    upload to S3 immediately; computation stays local-FS-only here).
    Returns the model's hidden size (for merge_shards' empty-array edge).
    """
    import numpy as np  # noqa: PLC0415  # module is import-safe on CPU
    import torch  # noqa: PLC0415  # module is import-safe on CPU

    tokenizer, inner, hidden = load_model(model_name, device, device_map=device_map)

    rows = [json.loads(line) for line in traces_path.read_text().splitlines()]
    print(f"extraction: {len(rows)} traces, model {model_name}, layers {layers}", flush=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    def shard_valid(shard_path: Path, start: int, end: int) -> bool:
        if not shard_path.exists():
            return False
        try:
            with np.load(shard_path) as data:
                return data["span"].tolist() == [start, end]
        except Exception:
            return False

    t0 = time.time()
    for start, end in shard_spans(len(rows), shard_traces):
        shard = shard_name(start, end)
        shard_path = shard_dir / shard
        if shard_valid(shard_path, start, end):
            print(f"shard {shard}: already written, skipping", flush=True)
            continue
        buffers: dict[int, list] = {layer: [] for layer in layers}
        trace_idx: list[int] = []
        token_pos: list[int] = []
        shard_windows = 0
        shard_empty = 0
        for ti in range(start, end):
            windows = windowed_token_ids(tokenizer, rows[ti]["text"], max_window, stride)
            if not windows:
                shard_empty += 1
            for batch in _batched_by_tokens(windows, batch_windows, max_batch_tokens):
                encoded = tokenizer.pad(
                    [{"input_ids": w} for _, w in batch],
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(inner.device)
                attention_mask = encoded["attention_mask"].to(inner.device)
                with torch.no_grad():
                    out = inner(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
                lengths = attention_mask.sum(dim=1)
                for layer in layers:
                    states = _hc_stream_mean(out.hidden_states[layer])  # [b, seq, (hc,) d] -> [b, seq, d]
                    for bi, (start_w, _w) in enumerate(batch):
                        length = int(lengths[bi])
                        positions = sample_positions(length, sample_every)
                        if not positions:
                            continue
                        picked = states[bi, positions]  # [n_pos, d]
                        buffers[layer].append(picked.to(torch.float16).cpu().numpy())
                        if layer == layers[0]:
                            trace_idx.extend([ti] * len(positions))
                            token_pos.extend(start_w + p for p in positions)
                shard_windows += len(batch)
        empty = np.zeros((0, hidden), dtype=np.float16)
        np.savez_compressed(
            shard_path.with_suffix(".tmp.npz"),
            **{
                f"residuals_{layer}": np.concatenate(buffers[layer], axis=0) if buffers[layer] else empty
                for layer in layers
            },
            trace_idx=np.asarray(trace_idx, dtype=np.int32),
            token_pos=np.asarray(token_pos, dtype=np.int32),
            span=np.asarray([start, end], dtype=np.int32),
            trace_ids=np.asarray([r["trace_id"] for r in rows[start:end]]),
            n_windows=np.int64(shard_windows),
            n_empty_traces=np.int64(shard_empty),
        )
        os.replace(shard_path.with_suffix(".tmp.npz"), shard_path)
        print(
            f"shard {shard}: {len(trace_idx)} samples, {shard_windows} windows, " f"{time.time() - t0:.0f}s elapsed",
            flush=True,
        )
        if on_shard is not None:
            on_shard(shard_path)
    return hidden


def merge_shards(
    shard_dir: Path,
    out_dir: Path,
    layers: list[int],
    model_name: str,
    traces_path: Path,
    max_window: int,
    stride: int,
    sample_every: int,
    hidden: int,
    shard_traces: int = SHARD_TRACES,
) -> None:
    """Fold shards into the final contract: one `layer_<n>.npz` (residuals,
    trace_idx, token_pos — exactly the pre-sharding schema) plus `meta.json`.

    Fails loudly if the shards do not tile the current corpus exactly or any
    span's trace_ids disagree with it (a restarted job against a changed
    traces.jsonl must not merge mixed corpora).
    """
    import numpy as np  # noqa: PLC0415  # module is import-safe on CPU

    rows = [json.loads(line) for line in traces_path.read_text().splitlines()]
    trace_ids = [r["trace_id"] for r in rows]

    per_layer: dict[int, list] = {layer: [] for layer in layers}
    trace_idx: list[np.ndarray] = []
    token_pos: list[np.ndarray] = []
    n_windows = 0
    n_empty = 0
    covered = 0
    for start, end in shard_spans(len(rows), shard_traces):
        shard_path = shard_dir / shard_name(start, end)
        with np.load(shard_path) as data:
            if data["span"].tolist() != [start, end]:
                raise ValueError(f"{shard_path}: span {data['span'].tolist()} != [{start}, {end}]")
            expected = trace_ids[start:end]
            if data["trace_ids"].tolist() != expected:
                raise ValueError(
                    f"{shard_path}: trace_ids disagree with the corpus " "— the traces file changed under this shard dir"
                )
            for layer in layers:
                per_layer[layer].append(data[f"residuals_{layer}"])
            trace_idx.append(data["trace_idx"])
            token_pos.append(data["token_pos"])
            n_windows += int(data["n_windows"])
            n_empty += int(data["n_empty_traces"])
        covered = end

    if covered != len(rows):
        raise ValueError(f"shards cover {covered} traces but the corpus has {len(rows)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    trace_idx_arr = np.concatenate(trace_idx) if trace_idx else np.zeros(0, dtype=np.int32)
    token_pos_arr = np.concatenate(token_pos) if token_pos else np.zeros(0, dtype=np.int32)
    meta = {
        "model": model_name,
        "layers": layers,
        "n_traces": len(rows),
        "traces_path": str(traces_path),
        "max_window": max_window,
        "stride": stride,
        "sample_every": sample_every,
        "hidden": hidden,
        "n_windows": n_windows,
        "n_empty_traces": n_empty,
        "n_samples": len(trace_idx_arr),
        "trace_ids": trace_ids,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta))
    for layer in layers:
        arr = np.concatenate(per_layer[layer], axis=0) if per_layer[layer] else np.zeros((0, hidden), dtype=np.float16)
        np.savez_compressed(
            out_dir / f"layer_{layer}.npz",
            residuals=arr,
            trace_idx=trace_idx_arr,
            token_pos=token_pos_arr,
        )
        print(f"layer {layer}: {tuple(arr.shape)} residuals -> " f"{out_dir / f'layer_{layer}.npz'}", flush=True)
    print(f"done: {n_windows} windows, {len(trace_idx_arr)} samples, " f"{n_empty} empty traces", flush=True)


def extract(
    traces_path: Path,
    model_name: str,
    layers: list[int],
    out_dir: Path,
    max_window: int,
    stride: int,
    sample_every: int,
    batch_windows: int,
    device: str = "cuda",
    max_batch_tokens: int = 16384,
) -> None:
    """Sharded extraction + merge into out_dir (local CLI / smoke path)."""
    _, _, hidden = load_model(model_name, device)
    shard_dir = out_dir / "shards"
    extract_shards(
        traces_path,
        model_name,
        layers,
        shard_dir,
        max_window,
        stride,
        sample_every,
        batch_windows,
        device=device,
        max_batch_tokens=max_batch_tokens,
    )
    merge_shards(shard_dir, out_dir, layers, model_name, traces_path, max_window, stride, sample_every, hidden)


def main():
    parser = argparse.ArgumentParser(description="Residual extraction for loop-judge SAE")
    parser.add_argument("--traces", type=Path, required=True, help="JSONL of {trace_id, text} rows (see serialize.py)")
    parser.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    parser.add_argument(
        "--layers", type=int, nargs="+", default=[15, 25], help="residual-stream layer indices (gemma-4-26B has 30)"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-window", type=int, default=8192, help="max tokens per forward window (memory bound)")
    parser.add_argument("--stride", type=int, default=6144, help="window stride (overlap = max-window - stride)")
    parser.add_argument(
        "--sample-every", type=int, default=64, help="sample residuals every N tokens per window (+ last)"
    )
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument(
        "--max-batch-tokens",
        type=int,
        default=16384,
        help="padded positions per forward (memory bound; " "count-batching alone OOMs an H100 on a 26B model)",
    )
    parser.add_argument("--shard-traces", type=int, default=SHARD_TRACES, help="traces per resumable shard")
    parser.add_argument("--device", default="cuda", help="cpu for local smoke validation")
    args = parser.parse_args()
    extract(
        args.traces,
        args.model,
        args.layers,
        args.out_dir,
        args.max_window,
        args.stride,
        args.sample_every,
        args.batch_windows,
        device=args.device,
        max_batch_tokens=args.max_batch_tokens,
    )


if __name__ == "__main__":
    main()
