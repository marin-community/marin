# Draft Design Document for Inference

> **Note**: This document contains the technical design and architecture for
> the inference server.

## References

* [JAX LLM Example](https://github.com/jax-ml/jax-llm-examples/blob/b282713880943cebe7183815918fb7dd60922b14/llama3/llama3_jax/model.py) <-- pretty basic kv cache, but easy to follow
* [Fancier JAX LLM Example](https://github.com/jax-ml/jax-llm-examples/pull/22/files)

### MaxText

* [Page Manager](https://github.com/AI-Hypercomputer/maxtext/blob/eac885edb371e6141a2bb784f9060f816ce17b23/MaxText/inference/page_manager.py)
* [Paged Attention](https://github.com/AI-Hypercomputer/maxtext/blob/main/MaxText/inference/paged_attention.py#L298)
* [Jetstream](https://github.com/AI-Hypercomputer/JetStream) <-- session management and such
* [MaxEngine](https://github.com/AI-Hypercomputer/maxtext/blob/main/MaxText/maxengine.py) <-- maxtext impl of jetstream protocol

### EasyDel

* [VSurge](https://github.com/erfanzar/EasyDeL/tree/main/easydel/inference/vsurge)

### JAX Repo

- [Ragged Paged Attention](https://github.com/jax-ml/jax/blob/main/jax/experimental/pallas/ops/tpu/ragged_paged_attention/kernel.py)

### Nano-VLLM

torch, not much interesting here given jetstream. focused on batch inference I think?

* https://github.com/GeeeekExplorer/nano-vllm/

### SGLang

* [SGLang](https://github.com/sgl-project/sglang)

## Architecture Overview

**Goal**: Expose Levanter models via an OpenAI-compatible HTTP API with streaming, batching, and scheduler-backed decoding. Reuse `src/levanter/main/sample_lm.py` and dependencies: `JitScheduler`, `DecodeState`, `PageTable`, `KvPageCache`, `Sampler`, tokenizer/HF loader, and `TrainerConfig` device mesh setup.

**Core Architecture**:
- Reuse `run_generation_loop`, `_one_round`, and `GenState` patterns from `src/levanter/main/sample_lm.py` but extract into a reusable service.
- Maintain decode state in a long-lived service object that owns: `JitScheduler`, `PageTable`, `KvPageCache`, `DecodeState`, `Sampler`, `tokenizer`, and the `LlamaLMHeadModel` (or other `LmHeadModel`).
- Requests enqueue prompt tokens into the service; a background loop performs prefill+decode rounds and streams tokens back to callers.
- Keep JIT-safety: no Python control flow in jitted sections; use existing named-jit and Equinox modules.

## Technical Design

### Service Architecture
The inference server is built around a `GenerationService` that encapsulates:
- Model loading and initialization via `HfLmCheckpointConverter`
- Tokenizer management
- JAX device mesh configuration via `TrainerConfig`
- KV cache management via `PageTable` and `KvPageCache`
- Generation loop orchestration via `JitScheduler` and `DecodeState`
- Sampling via `Sampler`

### Paged KV attention

Use `levanter.layers.paged_attention.ragged_paged_attention_append` to write new keys
and values and attend to the updated cache. Omit the keys and values to attend
to an already populated cache. The operation takes the scheduler's
`PageBatchInfo` and returns attention output and the resulting cache.

TPU v5p and v6e use RPA v3 by default for BF16 queries and cache pages with
128-wide heads, 128-token pages, and a static attention scale. Select
`tpu_rpa_v3` to request the same kernel explicitly.

Set a maximum fused query width to enable fused writes. The new positions
must form a contiguous suffix in private writable pages for each sequence.
The separate write path uses the scheduler's explicit destinations.

### Snowball expert replay

Set `capture_routes=True` on a call to `InferenceEngine.generate` or
`generate_continuously` to record expert IDs for learner replay. Each choice
has one entry in `GenerationResult.expert_routes` covering the prompt and
generated tokens. The validity mask marks positions that ran through the
model. The last sampled token has no forward pass yet.

Capture defaults to off on each call. With capture off, `expert_routes` is
`None`.

### API Design
- **OpenAI Compatibility**: Follows OpenAI API v1 specification for `/v1/completions` and `/v1/chat/completions`
- **Request Schema**: Supports `prompt`, `max_tokens`, `temperature`, `stop`, and `seed`. In chat requests, `max_completion_tokens` takes precedence over `max_tokens`.
- **Exact-token completions** accept one sequence of token IDs or a batch of sequences
  in `prompt`. Set `return_token_ids: true` for each choice's sampled IDs, `policy_id`,
  and `model_version`. With `echo` disabled, `logprobs: 0` returns a sampled score per
  token, including an empty array for a choice aborted before sampling. The choice's
  `logprob_mode` identifies behavior or policy scores. Set `expected_logprob_mode`
  to require a matching mode before generation. `ignore_eos`
  skips automatic tokenizer stop tokens. Explicit `stop` strings and `stop_token_ids`
  still end the choice. Post chat `messages` to `/tokenize` to render a prompt with
  the serving tokenizer and get its IDs.
- **Response Schema**: Each OpenAI choice reports `finish_reason`. A sampled EOS, a chat
  turn-boundary token, or a matched stop sequence reports `stop`, including on
  the final allowed token. Budget exhaustion reports `length`.
- **Cancellation**: Send an `X-Request-ID` header on generation, then post
  `{"request_ids": ["<id>"]}` to `/abort`. Unfinished choices return `abort` with their
  sampled tokens and scores so far. Queued choices return zero completion tokens.
  Disconnecting cancels the same request.
- **Pause and resume**: Post `{"mode": "abort", "clear_cache": true}` to
  `/pause_generation` to abort active requests and discard queued work. The
  server clears its cache state before returning. Requests received while
  paused return zero completion tokens with reason `abort`. Post to
  `/resume_generation` to reopen admission. Append returned token IDs to the
  prompt and request the rest of its token budget to continue generation.
- **Policy identity**: Supply `expected_policy_id` on an OpenAI completion.
  The server returns HTTP 409 for a stale policy.
- **Error Handling**: Proper HTTP status codes and error messages

### vLLM gRPC generation

Set `InferenceServerConfig.grpc_port` to serve the
[vLLM Rust inference protocol](https://github.com/marin-community/vllm/blob/ea031fb0a6d6d7c75c2273dc1c59813a29633278/rust/proto/inference.proto)
on the configured host. Keep this plaintext listener on a private network.
The service shares the OpenAI inference queue. It uses the `vllm.Inference`
RPCs, which differ from the Python SMG service.

Use `Generate` for one sequence. For multiple choices, set
`sampling.num_sequences` and use `GenerateStream`. It returns one completed
sequence per message in choice order after the batch finishes. Only the first
message carries `prompt_info`.

```python
from levanter.inference import inference_pb2 as pb, inference_pb2_grpc

stub = inference_pb2_grpc.InferenceStub(channel)
result = stub.Generate(
    pb.GenerateRequest(
        token_ids=pb.TokenIds(ids=prompt_ids),
        temperature=1.0,
        sampling=pb.RandomSampling(top_p=1.0, seed=17),
        stopping=pb.StoppingCriteria(max_new_tokens=128),
        response=pb.ResponseOptions(output_text=False, output_token_ids=True, output_logprobs=True),
        expected_logprob_mode=pb.LOGPROB_MODE_BEHAVIOR,
    ),
    timeout=30,
)
```

Send either `text` or `token_ids`. Omitted temperature selects greedy decoding.
The default output limit is 20 tokens. Seeds must fit an unsigned 32-bit key.
Request token IDs and sampled log probabilities explicitly. The server omits
ranks, candidate scores and finish metadata. A disconnected caller leaves
its generation running.

Levanter fields above tag 50000 carry rollout metadata. The server labels
`outputs.logprobs` with the configured behavior or raw policy mode and rejects
a mismatched `expected_logprob_mode`. Each `stopping.stop_token_ids` entry stops
independently. Use `stopping.stop_sequences` for exact multi-token suffixes.
The server returns `UNIMPLEMENTED` for unsupported features such as router
capture, policy ID checks, structured decoding and prompt scoring.

Regenerate the bindings from the repository root after editing the schema.
Load only one set of `vllm` protobuf bindings in each Python process.

```sh
uvx --from grpcio-tools==1.76.0 python -m grpc_tools.protoc \
  -I lib/levanter/src --python_out=lib/levanter/src --pyi_out=lib/levanter/src \
  --grpc_python_out=lib/levanter/src lib/levanter/src/levanter/inference/inference.proto
```

### Performance Considerations
- **JIT Compilation**: Warmup generation on startup to trigger JIT compilation
- **Memory Management**: Efficient KV cache page allocation and deallocation
- **Batching**: Support for concurrent requests with `JitScheduler`
- **Streaming**: Server-Sent Events (SSE) for real-time token streaming

After the HTTP serving loop exits, shutdown gives the admission and generation workers a shared deadline. The default is 30 seconds and can be set with `InferenceServerConfig.shutdown_timeout`.
If a worker is still active at the deadline, shutdown raises `TimeoutError`. If serving already failed, its exception propagates and the shutdown timeout is logged.

## File/Code References
- `src/levanter/main/sample_lm.py`: `SampleLmConfig`, `_load_model`, `GenState`, `run_generation_loop`, `_one_round`, `extract_outputs`.
- `src/levanter/inference/jit_scheduler.py`: `JitScheduler`, `DecodeState`, `SeqDecodingParams`.
- `levanter.inference.page_table.PageTable`, `levanter.layers.kv_cache.KvPageCache`.
- `levanter.layers.sampler.Sampler`.
- `levanter.models.llama.LlamaLMHeadModel` and `levanter.models.lm_model.LmHeadModel`.
- `levanter.compat.hf_checkpoints.HfLmCheckpointConverter`, `load_tokenizer`.
- `levanter.trainer.TrainerConfig` and `levanter.utils.jax_utils.use_cpu_device`.

## Implementation Notes

### Current Status
- Basic FastAPI server with `/v1/completions` endpoint implemented
- `GenerationService` with single-sequence generation working
- Warmup JIT compilation on startup implemented
- Health check endpoint (`/healthz`) functional
- Accurate token counting using actual tokenizer instead of rough estimates
- End-to-end testing completed successfully with tiny HF model on CPU

### Key Design Decisions
- **Optional Dependencies**: FastAPI and Uvicorn are optional `serve` dependencies
- **Configuration**: Uses `draccus` for configuration management, consistent with other Levanter components
- **Error Handling**: Comprehensive error reporting with proper HTTP status codes
- **Logging**: Structured logging with configurable verbosity levels

### Short-convolution state

Each request slot keeps the last `kernel_size - 1` convolution inputs.
Packed prefill and decode convolve each contiguous chunk in parallel. A tap
that reaches before the start of a chunk reads from the request's slot. The
end of each chunk supplies the history for the next step.
Position-zero inputs clear history on slot reuse. Cloning copies history into
the new slot, so the two continuations can update it independently. Resetting
the cache clears every slot.

The current history describes the processed prefix at one position. Reusing KV
pages for an earlier prefix requires restoring the convolution history at that
position, or recomputing it.
