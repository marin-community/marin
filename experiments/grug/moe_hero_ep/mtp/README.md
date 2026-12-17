# Fused MTP head for the Hero

The Hero has no multi-token-prediction (MTP) layers from pretraining. This directory trains one afterwards, online
against a frozen Hero SFT, and exports it for vLLM's GrugMoE MTP drafter (`model_type` `grug_moe_mtp`, architecture
`GrugMoeMTPModel`). The hidden states are never stored: at 12 KB per token that is infeasible at this scale, so the
target and the head run in the same job and the head trains on each batch while it is on the GPUs.

The head weights we measured below are not published: they were trained on outputs of one of our own SFTs. The
trainer and the drafter's checkpoint format are here so a head can be trained for any Hero SFT.

## The head

A DeepSeek-V3-style input, one dense block, and the target's own final norms and LM head:

```text
u   = W_in [rms(embed(x_{t+1})); rms(h_t)]            h_t: the target's final hidden (depth 1), else y^{k-1}
u  += W_o(2 sigmoid(a W_gate) * Attn(gain * rope(rms(a W_q)), K_46[<= t], V_46[<= t]))      a = rms(u)
u  += W_d(silu(m W_g) * (m W_u))                      m = rms(u)
y^k = final_gated_norm(final_norm(u));  logits = y^k @ lm_head  ->  x_{t+k+1}
```

The attention is query-only over the KV cache of target layer 46, the last sliding-window layer (K after the
ShortConv, per-head RMS and half RoPE; raw V; window 2048), through vLLM's cross-layer KV sharing. The head writes no
KV, so a sequence costs no extra KV, and every draft depth keeps its query at the last verified position t. Training
uses exactly that: the target's causal sliding-window mask over its frozen layer-46 K/V, for every depth. With
d_ff 12288 the head has ~377M parameters (0.75 GB in BF16).

## Training

Per frozen step, each GPU runs one 131,072-token packed row through the target, which returns the final normed
hidden, the raw token embeddings and layer 46's K/V (`frozen.py`, the Hero's own layer scan). Each head then takes
`windows` Adam updates on that batch, one per window of 131,072 / `windows` positions plus a 2,048-position halo.
Several heads (`learning_rates`) share each frozen forward.

The loss, per depth k, is KL(p_target(x_{t+k+1} | x_<=t+k) || q^k_t) at T = 1, with the inputs teacher-forced on the
data tokens and depth weights 1 / 0.7 / 0.5. It covers positions whose predicted token is an assistant (loss-mask)
token of the same document. Logits are chunked over 1,024 positions and rematerialized, so no [T, 128256] tensor is
held.

The recipe is one 8xB200 job on the BF16 SFT, its routed experts dropless at capacity factor 8 over 16 token chunks
per row (`moe_token_chunks`): ~300M tokens
(286 frozen steps of 8 rows), 4 windows, two heads at peak learning rates 2e-4 and 6e-4 sharing the forward, 60
warmup updates and cosine decay to 0.1x, gradient clip 1.0.

```bash
# Packed rows from chat conversations, rendered with the checkpoint's own chat template.
python -m experiments.grug.moe_hero_ep.mtp.chat_to_packs --conversations chats.jsonl --tokenizer SFT_EXPORT \
    --output DATA --validation_conversations 64

python -m experiments.grug.moe_hero_ep.mtp.train --checkpoint SFT_EXPORT --data DATA --output OUT --moe_token_chunks 16

# Fine-tune a head on another SFT of the same base, or only evaluate it there.
python -m experiments.grug.moe_hero_ep.mtp.train --checkpoint OTHER_EXPORT --data DATA --output OUT2 \
    --moe_token_chunks 16 --init '[OUT/head0]' --learning_rates '[1e-4]' --train_tokens 60e6
python -m experiments.grug.moe_hero_ep.mtp.train --checkpoint OTHER_EXPORT --data DATA --output OUT3 \
    --moe_token_chunks 16 --init '[OUT/head0]' --learning_rates '[1e-4]' --mode eval

python -m experiments.grug.moe_hero_ep.mtp.export --head OUT/head0 --output HEAD_DIR
```

On x86 B200, add `--moe_transport ragged_host` to the `train` commands (see [Status](#status)). `SFT_EXPORT` is the
SFT's HF export with its adapters merged (the layout `ops/export_vllm` and `ops/export_cpu`
write; `hf_checkpoint` loads it, the reverse of the export mapping). `chat_to_packs` reads one
`{"messages": [...], "tools": [...]}` conversation per line and needs a chat template that marks assistant turns with
`{% generation %}`; the loss mask is those assistant tokens. The data format is described in `packs.py`.

The eval (`eval.jsonl`; at the start, every `eval_every` frozen steps and at the end, on the largest `eval_packs`
validation packs) reports per depth the KL, top-1 agreement with the target's argmax, `greedy` = P_target(head argmax)
(a greedy draft's acceptance under a sampling target), and `accept` = sum_x min(p, q) (a sampled draft's acceptance,
at T = 1 and 0.7). Its `chain/*` keys are the expected tokens per verification step, 1 + sum_k prod_{j<=k} a_j. It
scores vLLM's GPU prompt lookup (`ngram_gpu`, K = depths, n-gram 2-4, `lookup.py`) under the same target on the same
positions, and the hybrid that uses lookup where it matches and the head elsewhere. `qmax`, the largest query entry,
sets the drafter's FP8 query scale on export.

## Measured

Offline, on held-out packs, with greedy drafts at K = 3 (`chain/greedy`), for the head trained with this recipe
(~300M tokens) on one LoRA SFT of Mochi step-393491:

| proposer | expected tokens per verification step |
|---|---|
| this head, on its own target | 2.408 |
| this head, on two other SFTs of the same base, without fine-tuning | 2.390, 2.375 |
| prompt lookup K3 (match 2-4), same positions | 1.808 |
| hybrid: lookup where it matches, the head elsewhere | 2.123 |

On a third SFT of the same base, fine-tuning the head there for 60M tokens raised its offline tokens per step from
2.407 to 2.433.

Served on 4xB200 (NVFP4 experts, 208 concurrent agents of agentic traffic, the same boards and workload in each arm,
four paired 300 s windows after a 600 s warmup), on that third SFT with the fine-tuned head:

| arm | gen tok/s per B200 | vs MTP K3, BF16 drafting | vs prompt lookup K3 | tokens per verification step |
|---|---|---|---|---|
| prompt lookup K3 | 1461 | | | 1.50 |
| MTP K3, BF16 drafting | 1847 | | +26.4% [+25.0, +27.9] | 2.14 |
| MTP K3, FP8 drafting | 1893 | +2.7% [+0.9, +4.5] (8 windows, 2 replicates) | +28.6% [+26.0, +31.1] | 2.13 |
| MTP K4 | 1801 | -2.5% [-6.4, +1.5] | +23.3% [+19.1, +27.5] | 2.23 |
| MTP K2 | 1782 | -3.4% [-9.4, +2.7] | +22.1% [+15.0, +29.3] | 1.95 |

Gains are paired by window against the arm the column names, with 95% t-intervals over the paired windows. K3 is
the best draft length at this load: each depth costs ~6% of a step (~1.5% for the head, the rest for verifying one
more token per request), depth 3 adds 0.19 tokens per step and depth 4 adds 0.09. Per-turn prefix-cache reuse was the
same as with lookup.

## Status

The head was trained, evaluated and served on B200 only. This port runs on current Marin main and is CPU-tested:
`test_mtp.py` checks it on a tiny random Hero (a 4-device CPU mesh, ring MoE, reference attention), including the
frozen forward against `Transformer.__call__` and the layer's own attention inputs, and the exported checkpoint
against a NumPy copy of the drafter's math. In a one-off check against the original trainer on a tiny random target,
the ported head's loss, eval metrics, gradients and Adam update matched bit for bit given the same frozen
activations; the frozen forward differed by one bf16 ulp on 0.012% of entries, from changes in the model code since.

On main's defaults the trainer's MoE transport (`ragged_all_to_all`, device-initiated) needs Marin's patched PJRT,
which is built for aarch64 only, so it runs as is on GB200. On x86 B200 it needs `--moe_transport ragged_host`, XLA's
host-launched ragged all-to-all, which is the runtime the original trainer used there.

Main's model has no MoE token chunking, so the trainer runs the frozen target's routed MoE over `moe_token_chunks`
sequence chunks itself (`frozen.block_forward`). Dropless at EP8, one call's ragged dispatch is sized for every
assignment it could receive: at 131,072 tokens per GPU that is a 24 GiB receive and a 6 GiB send buffer, and on B200
the unchunked forward ran out of memory allocating them. With 16 chunks they are 1.5 and 0.375 GiB. The target runs
with a 0.92 device-memory fraction, since its BF16 weights take 126 GiB of each GPU.

On 8xB200 with `--moe_transport ragged_host --moe_token_chunks 16`, one head and 131,072 tokens per GPU, against a
merged LoRA SFT of Mochi step-393491: the target loaded in 447 s, the first frozen step took 264 s with compilation and
the next ones 18.0-18.6 s (about 7.2k tokens/s per GPU), peak device memory was 157 GiB, and no tokens were dropped.
Over the three frozen steps that ran, the loss matched the original trainer's on the same data within 3e-4 (absolute,
on losses of 16-25), at the same step time (18.3 vs 18.1 s).
