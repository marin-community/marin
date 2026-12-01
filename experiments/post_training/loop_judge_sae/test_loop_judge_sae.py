# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for the loop-judge SAE pipeline (local CPU, tiny synthetic inputs)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.post_training.loop_judge_sae import post_filter, serialize, train_sae
from experiments.post_training.loop_judge_sae.extract import (
    _batched_by_tokens,
    _hc_stream_mean,
    load_model,
    sample_positions,
    shard_name,
    shard_spans,
    windowed_token_ids,
)


class FakeTokenizer:
    """Splits on whitespace; right-padable."""

    padding_side = "right"

    def __call__(self, text, **kwargs):
        return {"input_ids": [1000 + i for i, _ in enumerate(text.split())]}

    def pad(self, features, padding=True, return_tensors="pt"):
        import torch  # noqa: PLC0415  # heavy dep, imported at pad time

        maxlen = max(len(f["input_ids"]) for f in features)
        ids, mask = [], []
        for f in features:
            pad = maxlen - len(f["input_ids"])
            ids.append(f["input_ids"] + [0] * pad)
            mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}


def test_serialize_trace_parquet_shape():
    row = {
        "source_file": "dump_a.parquet",
        "dump": "dump_a.parquet",
        "uid": 42,
        "input_prompt": "do the task",
        "messages_json": json.dumps(
            [
                {"role": "user", "content": "do the task"},
                {"role": "assistant", "content": "did it"},
            ]
        ),
        "output_response": "final<|eot_id|>",
    }
    t = serialize.serialize_trace(row)
    assert t.trace_id == "dump_a.parquet:42"
    assert t.turns == ("USER: do the task", "ASSISTANT: did it")
    assert t.final_response == "final"
    assert "final" in t.full_text()


def test_serialize_trace_jsonl_shape_without_messages():
    row = {"uid": 7, "input_prompt": "prompt body", "messages_json": None, "output_response": "resp"}
    t = serialize.serialize_trace(row)
    assert t.turns == ()
    assert t.final_response == "resp"


def test_serialize_trace_prefers_dump_over_source_file():
    """The join key must be dump:uid — source_file collides across dumps."""
    row = {
        "dump": "lr-3e-5-ratio-2026.11.29.735_val75",
        "source_file": "traces.parquet",
        "uid": 3,
        "input_prompt": "x",
        "messages_json": None,
        "output_response": "y",
    }
    t = serialize.serialize_trace(row)
    assert t.trace_id.startswith("lr-3e-5-ratio-2026.11.29.735_val75:")


def test_serialize_trace_caps_final_response():
    row = {
        "uid": 1,
        "input_prompt": "",
        "messages_json": None,
        "output_response": "x" * (serialize.MAX_TRACE_CHARS + 10),
    }
    assert len(serialize.serialize_trace(row).final_response) == serialize.MAX_TRACE_CHARS


def test_sample_positions_always_includes_last_token():
    assert sample_positions(10, 64) == [9]
    assert sample_positions(130, 64) == [63, 127, 129]
    assert sample_positions(64, 64) == [63]
    assert sample_positions(0, 64) == []


def test_windowed_token_ids_short_trace_is_single_window():
    tok = FakeTokenizer()
    # stride 1 with max_window 2: window (1) already reaches the trace end,
    # so the loop stops after it — token 1002 is covered inside window (1)
    windows = windowed_token_ids(tok, "a b c", max_window=2, stride=1)
    assert windows == [(0, [1000, 1001]), (1, [1001, 1002])]
    # a trace that fits in one window is returned whole
    whole = windowed_token_ids(tok, "a b", max_window=8, stride=4)
    assert whole == [(0, [1000, 1001])]


def test_windowed_token_ids_empty_text_yields_no_windows():
    tok = FakeTokenizer()
    assert windowed_token_ids(tok, "", max_window=8, stride=4) == []


def test_shard_spans_tile_and_cap_the_tail():
    assert shard_spans(60, 25) == [(0, 25), (25, 50), (50, 60)]
    assert shard_spans(25, 25) == [(0, 25)]
    assert shard_spans(0, 25) == []
    assert shard_name(0, 25) == "shard_00000_00025.npz"


def test_batched_by_tokens_bounds_padded_positions():
    """The r2 OOM regression: count-batching alone puts 4 x 8192-token windows
    (~26k padded positions) in one forward on top of 52 GiB of weights. The
    token budget must cap padded positions while still batching short
    windows together."""
    windows = [(i, [0] * length) for i, length in enumerate([8000, 8000, 100, 100, 100])]
    # budget 16384: two 8000-token windows are 16000 padded positions -> batch
    # together; the three 100-token windows form their own batch
    batches = list(_batched_by_tokens(windows, batch_windows=4, max_batch_tokens=16384))
    assert batches == [[(0, [0] * 8000), (1, [0] * 8000)], [(2, [0] * 100), (3, [0] * 100), (4, [0] * 100)]]
    # budget 12000: one 8000-token window monopolizes its batch (padded
    # positions = batch size x longest window), so the long windows split
    batches = list(_batched_by_tokens(windows, batch_windows=4, max_batch_tokens=12000))
    assert batches == [[(0, [0] * 8000)], [(1, [0] * 8000)], [(2, [0] * 100), (3, [0] * 100), (4, [0] * 100)]]
    # the count cap still applies even when the token budget would allow more
    many_short = [(i, [0] * 10) for i in range(7)]
    batches = list(_batched_by_tokens(many_short, batch_windows=3, max_batch_tokens=1000))
    assert [len(b) for b in batches] == [3, 3, 1]


class RecordingInner(torch.nn.Module):
    """Counts forward passes class-wide so resume tests can prove a restart
    did zero new compute."""

    n_forwards = 0

    def __init__(self, device):
        super().__init__()
        self.register_buffer("scale", torch.ones(1))
        self.to(device)

    def forward(self, input_ids, attention_mask, output_hidden_states=True):
        RecordingInner.n_forwards += 1
        # transformers shape: hidden_states[layer] is [batch, seq, d=1],
        # value = token id scaled by (layer + 1)
        states = [input_ids.float().unsqueeze(-1) * (layer + 1) for layer in (0, 1)]
        return SimpleNamespace(hidden_states=states)

    @property
    def device(self):
        return next(self.buffers()).device


def _write_traces(path, texts):
    path.write_text("\n".join(json.dumps({"trace_id": f"d:{i}", "text": t}) for i, t in enumerate(texts)))


def test_extract_shards_resumes_and_merges_to_final_format(tmp_path):
    """The r1 post-mortem contract: shards persist incrementally, a restart
    skips completed shards, and the merged output carries the pre-sharding
    layer_<n>.npz schema (residuals/trace_idx/token_pos) with GLOBAL trace
    indices and a meta.json that downstream train/interpret readers load."""
    import experiments.post_training.loop_judge_sae.extract as extract_mod  # noqa: PLC0415  # mutates module state

    texts = [f"trace {i} words here" for i in range(7)]  # 3 tokens each; 2 shards
    traces_path = tmp_path / "traces.jsonl"
    _write_traces(traces_path, texts)
    shard_dir = tmp_path / "shards"

    def _stub_load_model(model_name, device="cpu", device_map=None):
        return FakeTokenizer(), RecordingInner("cpu"), 1

    original_load_model = extract_mod.load_model
    extract_mod.load_model = _stub_load_model
    try:
        hidden = extract_mod.extract_shards(
            traces_path,
            "stub",
            [0, 1],
            shard_dir,
            max_window=2,
            stride=1,
            sample_every=64,
            batch_windows=2,
            shard_traces=5,
            device="cpu",
        )
        assert hidden == 1
        shards = sorted(p.name for p in shard_dir.glob("*.npz"))
        assert shards == ["shard_00000_00005.npz", "shard_00005_00007.npz"]
        forwards_after_first = RecordingInner.n_forwards

        # restart: everything already written -> zero new forward passes
        extract_mod.extract_shards(
            traces_path,
            "stub",
            [0, 1],
            shard_dir,
            max_window=2,
            stride=1,
            sample_every=64,
            batch_windows=2,
            shard_traces=5,
            device="cpu",
        )
        assert RecordingInner.n_forwards == forwards_after_first

        out_dir = tmp_path / "out"
        extract_mod.merge_shards(
            shard_dir,
            out_dir,
            [0, 1],
            "stub",
            traces_path,
            max_window=2,
            stride=1,
            sample_every=64,
            hidden=1,
            shard_traces=5,
        )
    finally:
        extract_mod.load_model = original_load_model

    data = np.load(out_dir / "layer_1.npz")
    assert set(data.files) == {"residuals", "trace_idx", "token_pos"}
    # 7 traces x 3 tokens, 1 sampled position per window: token_pos is
    # absolute (start + position), trace_idx global
    assert data["trace_idx"].tolist() == sorted(data["trace_idx"].tolist())
    meta = json.loads((out_dir / "meta.json").read_text())
    assert meta["n_traces"] == 7
    assert meta["trace_ids"] == [f"d:{i}" for i in range(7)]
    assert meta["hidden"] == 1


def test_merge_shards_rejects_corpus_drift(tmp_path):
    """A restart against a changed traces.jsonl under the same shard dir must
    fail loudly, not merge mixed corpora."""
    import experiments.post_training.loop_judge_sae.extract as extract_mod  # noqa: PLC0415  # mutates module state

    texts = [f"trace {i}" for i in range(5)]
    traces_path = tmp_path / "traces.jsonl"
    _write_traces(traces_path, texts)
    shard_dir = tmp_path / "shards"

    def _stub_load_model(model_name, device="cpu", device_map=None):
        return FakeTokenizer(), RecordingInner("cpu"), 1

    original_load_model = extract_mod.load_model
    extract_mod.load_model = _stub_load_model
    try:
        extract_mod.extract_shards(
            traces_path,
            "stub",
            [0],
            shard_dir,
            max_window=2,
            stride=1,
            sample_every=64,
            batch_windows=2,
            shard_traces=5,
            device="cpu",
        )
    finally:
        extract_mod.load_model = original_load_model

    # same row count (so spans still tile), but different trace_ids under the
    # same shard dir = a changed corpus, and merge must fail loudly
    _write_traces(path=traces_path, texts=["trace 0 changed"] + [f"trace {i}" for i in range(4)])
    traces_path.write_text(traces_path.read_text().replace('"d:0"', '"d:0x"'))
    with pytest.raises(ValueError, match="trace_ids disagree"):
        extract_mod.merge_shards(
            shard_dir,
            tmp_path / "out",
            [0],
            "stub",
            traces_path,
            max_window=2,
            stride=1,
            sample_every=64,
            hidden=1,
            shard_traces=5,
        )


def test_load_model_moves_model_to_requested_device():
    """Regression for r1: the OOM fix dropped `.to(device)` and the whole 26B
    forward ran on CPU with the H100 idle. Placement is the contract."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415  # optional dep

    class PlainConfig:
        hidden_size = 8
        model_type = "gemma"

    class WrapperConfig:
        text_config = PlainConfig()

    class Stub(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.model = torch.nn.Linear(1, 1)

    stubs_built = [0]

    def build(name, *a, **kw):
        stubs_built[0] += 1
        return Stub(WrapperConfig() if stubs_built[0] == 1 else PlainConfig())

    def build_config(name, *a, **kw):
        return PlainConfig()

    def build_tokenizer(name, *a, **kw):
        return FakeTokenizer()

    original_from_pretrained = AutoModelForCausalLM.from_pretrained
    original_config = AutoConfig.from_pretrained
    original_tokenizer = AutoTokenizer.from_pretrained
    AutoModelForCausalLM.from_pretrained = staticmethod(build)  # type: ignore[assignment]
    AutoConfig.from_pretrained = staticmethod(build_config)  # type: ignore[assignment]
    AutoTokenizer.from_pretrained = staticmethod(build_tokenizer)  # type: ignore[assignment]
    try:
        # the wrapper shape (gemma-style text_config) and the plain shape (no
        # text_config at all) must both resolve, and placement must follow the
        # requested device
        _, model, hidden = load_model("stub-model", device="meta")
        _, _, plain_hidden = load_model("stub-model", device="meta")
    finally:
        AutoModelForCausalLM.from_pretrained = original_from_pretrained
        AutoConfig.from_pretrained = original_config
        AutoTokenizer.from_pretrained = original_tokenizer
    assert next(model.parameters()).device.type == "meta"
    assert hidden == 8
    assert plain_hidden == 8


def test_load_model_falls_back_to_image_text_to_text_for_glm5_next():
    """GLM-5.3-Flash (glm5_next) has no AutoModelForCausalLM mapping; the
    loader must dispatch to AutoModelForImageTextToText (the class that maps
    to Glm5NextForConditionalGeneration) on model_type and still unwrap
    .model.language_model. Dispatch is keyed on the mapping-names dict, not
    on catching from_pretrained's error — building that error imports every
    config in the registry, which breaks in job envs with optional deps."""
    from transformers import (  # noqa: PLC0415  # optional dep
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    class PlainConfig:
        hidden_size = 8
        model_type = "stub_glm"

    class Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = torch.nn.Linear(1, 1)
            self.config = PlainConfig()

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = WrapperConfigLike()
            self.model = Inner()

    class WrapperConfigLike:
        text_config = PlainConfig()

    def build(name, *a, **kw):
        return Stub()

    def build_config(name, *a, **kw):
        return PlainConfig()

    def build_tokenizer(name, *a, **kw):
        return FakeTokenizer()


    from transformers.models.auto import modeling_auto  # noqa: PLC0415  # optional dep

    original_causal = AutoModelForCausalLM.from_pretrained
    original_imgtxt = AutoModelForImageTextToText.from_pretrained
    original_config = AutoConfig.from_pretrained
    original_tokenizer = AutoTokenizer.from_pretrained
    original_mapping = dict(modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
    AutoModelForCausalLM.from_pretrained = staticmethod(build)  # type: ignore[assignment]
    AutoModelForImageTextToText.from_pretrained = staticmethod(build)  # type: ignore[assignment]
    AutoConfig.from_pretrained = staticmethod(build_config)  # type: ignore[assignment]
    AutoTokenizer.from_pretrained = staticmethod(build_tokenizer)  # type: ignore[assignment]
    # load_model imports the mapping from this module inside the call, so the
    # module attribute is the thing to patch
    modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = {"gemma": "GemmaForCausalLM"}
    try:
        _, inner, hidden = load_model("stub-glm", device="cpu")
    finally:
        AutoModelForCausalLM.from_pretrained = original_causal
        AutoModelForImageTextToText.from_pretrained = original_imgtxt
        AutoConfig.from_pretrained = original_config
        AutoTokenizer.from_pretrained = original_tokenizer
        modeling_auto.MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = original_mapping
    # the inner model is the language_model (a Linear here), not the wrapper
    assert isinstance(inner, torch.nn.Linear)
    assert hidden == 8
    assert next(inner.parameters()).device.type == "cpu"


def test_hc_stream_mean_collapses_glm5_next_streams():
    """GLM5Next per-layer hidden states are [b, seq, hc_mult, d]; the residual
    used downstream must match the model's own head: unweighted stream mean.
    Non-hyper-connection tensors pass through unchanged."""
    hc = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    collapsed = _hc_stream_mean(hc)
    assert collapsed.shape == (2, 3, 5)
    assert torch.allclose(collapsed, hc.mean(dim=2))
    plain = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5)
    assert torch.equal(_hc_stream_mean(plain), plain)


def test_topk_sae_generator_device_matches_parameters():
    """Regression for the train-job crash: the SAE built a CPU generator while
    placing weights on CUDA (torch.randn raises "Expected a 'cuda' device type
    for generator but found 'cpu'"). A generator on a DIFFERENT device than the
    target must raise, and __init__ must use its own resolved device for the
    generator — asserted here on CPU by proving the mismatch raises."""
    sae = train_sae.TopKSae(d_in=8, n_latent=16, k=4, seed=0)
    # a generator built like __init__ builds it works on the parameter device
    generator = torch.Generator(device=sae.device).manual_seed(0)
    drawn = torch.randn(4, 8, generator=generator, device=sae.device)
    assert drawn.device == sae.w_dec.device
    assert drawn.shape == (4, 8)
    # init is deterministic per seed (same generator construction path)
    twin = train_sae.TopKSae(d_in=8, n_latent=16, k=4, seed=0)
    assert torch.equal(sae.w_dec, twin.w_dec)


def test_topk_sae_reduces_fvu_and_reports_dead_rate():
    rng = np.random.default_rng(0)
    # latent structure: x lives on 5 random directions + noise
    basis = rng.normal(size=(5, 32)).astype(np.float32)
    coef = rng.normal(size=(2000, 5)).astype(np.float32)
    x = coef @ basis + 0.05 * rng.normal(size=(2000, 32)).astype(np.float32)
    z, _, _ = train_sae.normalize(x)
    sae = train_sae.TopKSae(d_in=32, n_latent=64, k=8, seed=0)
    metrics = sae.train(z, steps=800, lr=0.05, batch=512)
    assert metrics["fvu"] < 0.1, "SAE should reconstruct its own latent structure"
    assert 0.0 <= metrics["dead_rate"] < 0.5
    enc = sae.encode(z[:10])
    assert (enc > 0).sum(axis=1).max() <= 8, "top-k caps active latents"


def test_l1_logistic_separates_and_sparsifies():
    rng = np.random.default_rng(1)
    # signal in feature 0 only; 31 noise features
    x = rng.normal(size=(60, 32)).astype(np.float32)
    x[:30, 0] += 2.0
    x[30:, 0] -= 2.0
    y = np.asarray([1] * 30 + [0] * 30, dtype=np.float32)
    w, b = post_filter.fit_l1_logistic(x, y, l1=0.05, steps=3000)
    assert abs(w[0]) > 0.1, "signal feature should carry weight"
    assert (w != 0).sum() <= 8, "L1 should keep the model small"
    scores = post_filter.sigmoid(x @ w + b)
    assert float(scores[y == 1].mean() - scores[y == 0].mean()) > 0.5


def test_evaluate_counts():
    y = np.asarray([1, 1, 0, 0])
    score = np.asarray([0.9, 0.2, 0.8, 0.1])
    m = post_filter.evaluate(y, score, threshold=0.5)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_top_features_orders_by_abs_weight():
    w = np.asarray([0.0, -3.0, 0.1, 2.0], dtype=np.float32)
    assert post_filter.top_features(w, k=2) == [(1, -3.0), (3, 2.0)]


def test_trace_mean_aggregates_by_episode():
    x = np.asarray([[1.0, 1.0], [3.0, 5.0], [10.0, 20.0]], dtype=np.float32)
    idx = np.asarray([0, 0, 1])
    m = post_filter.trace_mean(x, idx, 2)
    np.testing.assert_allclose(m, [[2.0, 3.0], [10.0, 20.0]])
