# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import logging
import threading
from dataclasses import replace
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import draccus
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    CLIPImageProcessor,
    CLIPProcessor,
    LlavaNextImageProcessor,
    LlavaNextProcessor,
    PreTrainedTokenizerFast,
    Qwen2VLImageProcessorPil,
    Siglip2ImageProcessorPil,
    Siglip2Processor,
)

from levanter.data.image import (
    ImageCaptionDatasetSourceConfig,
    ImageCaptionProcessor,
    ImageTextConversationSourceConfig,
    ImageTextIODatasetConfig,
    ImageTextMixtureDatasetConfig,
    ImageTextSource,
    image_caption_to_conversation,
    image_source_urls,
    load_image,
)
from levanter.data.text.datasets import BlockShuffleConfig
from levanter.store.cache import CacheOptions


def test_image_references_preserve_pixels(tmp_path: Path) -> None:
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    image = Image.fromarray(pixels)
    path = tmp_path / "image.png"
    image.save(path)
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    for reference in (image, pixels, str(path), {"bytes": encoded.getvalue()}, {"bytes": None, "path": str(path)}):
        np.testing.assert_array_equal(np.asarray(load_image(reference)), pixels)


@pytest.mark.parametrize("file_format", ["json", "jsonl", "parquet"])
def test_conversation_source_preserves_other_modalities(tmp_path: Path, file_format: str) -> None:
    path = tmp_path / f"records.{file_format}"
    record = {
        "messages": [{"role": "user", "content": [{"type": "audio"}]}],
        "audio": ["sound.wav"],
        "videos": ["clip.mp4"],
    }
    if file_format == "parquet":
        pq.write_table(pa.Table.from_pylist([record]), path)
    elif file_format == "json":
        path.write_text(json.dumps([record]))
    else:
        path.write_text(json.dumps(record) + "\n")
    config = draccus.decode(ImageTextSource, {"type": "conversation", "train_urls": [str(path)]})
    source = config.get_shard_source("train")
    assert source is not None
    loaded = list(source.open_shard(source.shard_names[0]))
    assert loaded == [{**record, "images": []}]


def test_parquet_image_source_resumes_across_row_groups(tmp_path: Path) -> None:
    path = tmp_path / "records.parquet"
    table = pa.table({"picture": ["a.png", "b.png", "c.png"], "caption": ["a", "b", "c"]})
    pq.write_table(table, path, row_group_size=1)
    config = ImageCaptionDatasetSourceConfig(train_urls=[str(path)], image_key="picture", text_key="caption")
    source = config.get_shard_source("train")
    assert source is not None
    rows = list(source.open_shard_at_row(source.shard_names[0], 1))
    assert rows == [
        {"image": "b.png", "text": "b"},
        {"image": "c.png", "text": "c"},
    ]


def test_directory_and_brace_shards_are_reopenable(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    first, second = tmp_path / "a.parquet", nested / "b.parquet"
    first.touch()
    second.touch()
    assert image_source_urls([str(tmp_path)]) == sorted([str(first), str(second)])
    assert image_source_urls([str(tmp_path / "{a,missing}.parquet")]) == [
        str(first),
        str(tmp_path / "missing.parquet"),
    ]


@pytest.fixture
def caption_processor():
    vocabulary = {
        token: index
        for index, token in enumerate(
            ["[UNK]", "[PAD]", "<turn>", "</turn>", "user", "assistant", "<image>", "red", "square"]
        )
    }
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=["<turn>", "</turn>", "<image>"],
    )
    processor = CLIPProcessor(
        image_processor=CLIPImageProcessor(size={"shortest_edge": 4}, crop_size={"height": 4, "width": 4}),
        tokenizer=tokenizer,
    )
    processor.chat_template = (
        "{% for message in messages %}<turn> {{ message['role'] }} "
        "{% macro content(items) %}{% for item in items %}{% if item['type'] == 'image' %}<image> "
        "{% else %}{{ item['text'] }} {% endif %}{% endfor %}</turn>{% endmacro %}"
        "{% if message.role == 'assistant' %}{% generation %}{{ content(message.content) }}{% endgeneration %}"
        "{% else %}{{ content(message.content) }}{% endif %} {% endfor %}"
    )
    return processor


@pytest.mark.parametrize("max_length", [1, 2, 4])
def test_caption_source_preserves_images_and_text_targets(tmp_path, caption_processor, max_length):
    image = tmp_path / "red.png"
    Image.new("RGB", (4, 4), "red").save(image)
    records = tmp_path / "captions.jsonl"
    records.write_text(json.dumps({"image": str(image), "text": "red square"}) + "\n")
    source = ImageCaptionDatasetSourceConfig(train_urls=[str(records)]).get_shard_source("train")
    assert source is not None
    batch = list(source.open_shard(source.shard_names[0]))
    processed = ImageCaptionProcessor(caption_processor, max_length=max_length)(batch)[0]
    expected_pixels = caption_processor.image_processor(images=Image.open(image), return_tensors="np")["pixel_values"][
        0
    ]
    np.testing.assert_allclose(processed["pixel_values"][0], expected_pixels)
    np.testing.assert_array_equal(processed["loss_mask"], processed["attention_mask"])


@pytest.mark.parametrize("layout", ["channels-last", "channels-first"])
def test_caption_cache_preserves_native_patch_inputs(tmp_path, caption_processor, monkeypatch, layout):
    if layout == "channels-last":
        hf_processor = Siglip2Processor(
            image_processor=Siglip2ImageProcessorPil(patch_size=4, max_num_patches=16),
            tokenizer=caption_processor.tokenizer,
        )
    else:
        hf_processor = CLIPProcessor(
            image_processor=Qwen2VLImageProcessorPil(patch_size=4, merge_size=1, do_resize=False),
            tokenizer=caption_processor.tokenizer,
        )
    image = Image.new("RGB", (12, 8), "blue")
    image_path = tmp_path / "blue.png"
    image.save(image_path)
    records = tmp_path / "captions.jsonl"
    records.write_text(json.dumps({"image": str(image_path), "text": "red square"}) + "\n")
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: hf_processor)
    config = ImageTextIODatasetConfig(
        processor="local-test-processor",
        source=ImageCaptionDatasetSourceConfig(train_urls=[str(records)]),
        cache_dir=str(tmp_path / "cache"),
        max_length=12,
    )
    with set_current_client(LocalClient()):
        dataset = config.train_set()
    (result,) = asyncio.run(dataset.get_batch([0]))

    expected = hf_processor(
        images=[image],
        text=["red square"],
        padding="max_length",
        max_length=12,
        return_attention_mask=True,
        truncation=True,
        return_tensors="np",
    )
    if layout == "channels-last":
        assert (expected["pixel_attention_mask"] == 0).any()
    for field in hf_processor.image_processor.model_input_names:
        np.testing.assert_array_equal(result[field], expected[field])
    np.testing.assert_array_equal(result["input_ids"], expected["input_ids"][0])
    np.testing.assert_array_equal(result["loss_mask"], expected["attention_mask"][0])


@pytest.mark.parametrize("tile_size", [4, 8])
def test_processor_dimensions_match_processed_pixels_and_cache_schema(caption_processor, tile_size) -> None:
    caption_processor.image_processor = CLIPImageProcessor(
        size={"shortest_edge": tile_size}, crop_size={"height": tile_size, "width": tile_size}
    )
    processor = ImageCaptionProcessor(caption_processor, max_length=12)
    record = {"image": Image.new("RGB", (16, 16), "red"), "text": "red"}
    output = processor([record])[0]
    pixels = output["pixel_values"]
    exemplar = processor.output_exemplar["pixel_values"]
    assert pixels.shape == exemplar.shape == (1, 3, tile_size, tile_size)
    expected = caption_processor.image_processor(images=[record["image"]], return_tensors="np")["pixel_values"][0]
    np.testing.assert_allclose(pixels[0], expected)


@pytest.mark.parametrize("source_kind", ["caption", "conversation"])
def test_image_mixture_caches_processor_pixels_and_unpadded_targets(
    tmp_path, caption_processor, source_kind, monkeypatch
):
    image = tmp_path / "red.png"
    Image.new("RGB", (4, 4), "red").save(image)
    records = tmp_path / "records.jsonl"
    rows = [{"image": str(image), "text": text} for text in ("red", "red square")]
    if source_kind == "conversation":
        conversations = [image_caption_to_conversation(row) for row in rows]
        rows = [{"dialog": row["messages"], "pictures": row["images"]} for row in conversations]
        rows.append({"dialog": [{"role": "assistant", "content": [{"type": "text", "text": "red"}]}]})
        source = ImageTextConversationSourceConfig(
            train_urls=[str(records)], messages_key="dialog", images_key="pictures"
        )
    else:
        source = ImageCaptionDatasetSourceConfig(train_urls=[str(records)])
    records.write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: caption_processor)
    config = ImageTextMixtureDatasetConfig(
        processor="local-test-processor",
        configs={"tiny": source},
        train_weights={"tiny": 1},
        cache_dir=str(tmp_path / "cache"),
        mixture_block_size=len(rows),
        shuffle=BlockShuffleConfig(io_block_size=1, window_blocks=len(rows)),
        padding=False,
        max_length=12,
    )
    # The dataset must preserve different target lengths even when callers request them together.
    with set_current_client(LocalClient()):
        dataset = config.train_set(options=CacheOptions(batch_size=1))
        items = asyncio.run(dataset.get_batch(list(range(len(rows)))))
    image_items = [item for item in items if item["pixel_values"].size]
    if source_kind == "conversation":
        (text_only,) = [item for item in items if not item["pixel_values"].size]
        assert text_only["pixel_values"].shape == (0, 3, 4, 4)
        np.testing.assert_array_equal(text_only["loss_mask"], [0, 0, 1, 1])
    expected_pixels = caption_processor.image_processor(images=Image.open(image), return_tensors="np")["pixel_values"][
        0
    ]
    expected_lengths = [8, 9] if source_kind == "conversation" else [1, 2]
    for item, length in zip(
        sorted(image_items, key=lambda item: int(item["attention_mask"].sum())), expected_lengths, strict=True
    ):
        assert item["input_ids"].shape == (length,)
        assert item["pixel_values"].shape == (1, 3, 4, 4)
        np.testing.assert_allclose(item["pixel_values"][0], expected_pixels)
        if source_kind == "conversation":
            np.testing.assert_array_equal(item["loss_mask"], [0] * 6 + [1] * (length - 6))
        else:
            np.testing.assert_array_equal(item["loss_mask"], item["attention_mask"])
    restored = config.train_set(options=CacheOptions(batch_size=1))
    np.testing.assert_array_equal(asyncio.run(restored.get_batch([1]))[0]["input_ids"], items[1]["input_ids"])
    if source_kind == "conversation":
        caption_processor.chat_template = caption_processor.chat_template.replace("{% generation %}", "").replace(
            "{% endgeneration %}", ""
        )
        with set_current_client(LocalClient()):
            dataset = replace(config, mask_prompt=False).train_set(options=CacheOptions(batch_size=1))
            row = asyncio.run(dataset.get_batch([0]))[0]
        np.testing.assert_array_equal(row["loss_mask"], row["attention_mask"])


@pytest.fixture
def llava_next_processor(caption_processor):
    return LlavaNextProcessor(
        image_processor=LlavaNextImageProcessor(
            size={"shortest_edge": 4}, crop_size={"height": 4, "width": 4}, image_grid_pinpoints=[[8, 8]]
        ),
        tokenizer=caption_processor.tokenizer,
        patch_size=2,
        vision_feature_select_strategy="full",
        num_additional_image_tokens=0,
        chat_template=caption_processor.chat_template,
    )


def test_multi_image_expansion_preserves_processor_features_and_assistant_targets(
    tmp_path, llava_next_processor, monkeypatch
) -> None:
    hf_processor = llava_next_processor
    images = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    record = image_caption_to_conversation({"image": images[0], "text": "red"})
    record["images"] = images
    record["messages"][0]["content"].append({"type": "image"})
    paths = []
    for index, image in enumerate(images):
        path = tmp_path / f"image-{index}.png"
        image.save(path)
        paths.append(str(path))
    records = tmp_path / "conversations.jsonl"
    records.write_text(json.dumps({**record, "images": paths}) + "\n")
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: hf_processor)
    config = ImageTextIODatasetConfig(
        processor="local-test-processor",
        source=ImageTextConversationSourceConfig(train_urls=[str(records)]),
        cache_dir=str(tmp_path / "cache"),
        max_length=128,
    )
    with set_current_client(LocalClient()):
        dataset = config.train_set()
    (output,) = asyncio.run(dataset.get_batch([0]))

    prompt = hf_processor.apply_chat_template(record["messages"], tokenize=False)
    expected = hf_processor(images=[images], text=[prompt], return_tensors="np")
    np.testing.assert_array_equal(output["pixel_values"], expected["pixel_values"])
    np.testing.assert_array_equal(output["image_sizes"], expected["image_sizes"])
    ids = output["input_ids"]
    np.testing.assert_array_equal(ids[output["attention_mask"].astype(bool)], expected["input_ids"][0])
    assert (ids == hf_processor.image_token_id).sum() > 2
    selected = ids[output["loss_mask"].astype(bool)]
    assert selected.tolist() == hf_processor.tokenizer.convert_tokens_to_ids(["red", "</turn>"])


@pytest.mark.parametrize("side", ["left", "right"])
def test_conversation_cache_skips_rows_over_limit_after_image_expansion(
    tmp_path, llava_next_processor, monkeypatch, side
):
    llava_next_processor.tokenizer.truncation_side = side
    llava_next_processor.tokenizer.padding_side = side
    image = tmp_path / "red.png"
    Image.new("RGB", (8, 8), "red").save(image)
    too_long = image_caption_to_conversation({"image": str(image), "text": "red"})
    fits = {"messages": [{"role": "assistant", "content": [{"type": "text", "text": "red"}]}]}
    records = tmp_path / "records.jsonl"
    records.write_text("".join(json.dumps(row) + "\n" for row in (too_long, fits)))
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: llava_next_processor)
    config = ImageTextIODatasetConfig(
        processor="local-test-processor",
        source=ImageTextConversationSourceConfig(train_urls=[str(records)]),
        cache_dir=str(tmp_path / "cache"),
        max_length=12,
    )

    with set_current_client(LocalClient()):
        cache = config.train_set(options=CacheOptions(batch_size=1))

    assert asyncio.run(cache.async_len()) == 1
    (row,) = asyncio.run(cache.get_batch([0]))
    assert row["input_ids"].shape == (12,)
    expected = llava_next_processor.tokenizer.convert_tokens_to_ids(["red", "</turn>"])
    np.testing.assert_array_equal(row["input_ids"][row["loss_mask"].astype(bool)], expected)


def test_image_cache_follows_column_and_shard_changes(tmp_path, caption_processor, monkeypatch):
    image = tmp_path / "red.png"
    Image.new("RGB", (4, 4), "red").save(image)
    shards = tmp_path / "shards"
    shards.mkdir()
    first = shards / "a.parquet"
    pq.write_table(pa.Table.from_pylist([{"image": str(image), "text": "red", "alt": "square"}]), first)
    source = ImageCaptionDatasetSourceConfig(train_urls=[str(shards / "*.parquet")])
    config = ImageTextIODatasetConfig(
        processor="local-test-processor", source=source, cache_dir=str(tmp_path / "cache"), padding=False
    )
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: caption_processor)
    with set_current_client(LocalClient()):
        first_cache = config.train_set()
        alt_cache = replace(config, source=replace(source, text_key="alt")).train_set()
        other = shards / "b.parquet"
        pq.write_table(pa.Table.from_pylist([{"image": str(image), "text": "square", "alt": "red"}]), other)
        expanded = config.train_set()
        other_cache = replace(config, source=replace(source, train_urls=[str(other)])).train_set()

    red, square = caption_processor.tokenizer.convert_tokens_to_ids(["red", "square"])
    assert asyncio.run(first_cache.async_len()) == 1
    assert asyncio.run(expanded.async_len()) == 2
    for cache, expected in [
        (first_cache, [red]),
        (alt_cache, [square]),
        (expanded, [red, square]),
        (other_cache, [square]),
    ]:
        rows = asyncio.run(cache.get_batch(list(range(len(expected)))))
        assert [row["input_ids"].item() for row in rows] == expected


def test_image_cache_dtype_controls_storage_without_changing_dataset_rows(tmp_path, caption_processor, monkeypatch):
    pixels = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    image = Image.fromarray(pixels)
    image_path = tmp_path / "ramp.png"
    image.save(image_path)
    records = tmp_path / "captions.jsonl"
    records.write_text(json.dumps({"image": str(image_path), "text": "red square"}) + "\n")
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: caption_processor)
    config = ImageTextIODatasetConfig(
        processor="local-test-processor",
        source=ImageCaptionDatasetSourceConfig(train_urls=[str(records)], validation_urls=[str(records)]),
        cache_dir=str(tmp_path / "cache"),
        max_length=12,
    )
    float_config = replace(config, pixel_cache_dtype="float32")
    with set_current_client(LocalClient()):
        byte_cache = config.build_or_load_cache("train")
        float_cache = float_config.build_or_load_cache("train")
        validation = config.validation_sets()[""]

    assert byte_cache is not None and float_cache is not None
    assert byte_cache.cache_dir != float_cache.cache_dir
    (stored,) = asyncio.run(byte_cache.get_batch([0]))
    (native,) = asyncio.run(float_cache.get_batch([0]))
    (training_row,) = asyncio.run(config.train_set().get_batch([0]))
    (validation_row,) = asyncio.run(validation.get_batch([0]))
    assert stored["pixel_values"].dtype == np.uint8
    np.testing.assert_array_equal(stored["pixel_values"], pixels.transpose(2, 0, 1)[None])
    assert native["pixel_values"].dtype == np.float32
    for row in (training_row, validation_row):
        assert row.keys() == native.keys()
        for key in native:
            np.testing.assert_array_equal(row[key], native[key])


@pytest.mark.parametrize("source_kind", ["caption", "conversation"])
def test_cache_skips_and_counts_rows_with_failed_http_images(
    tmp_path, caption_processor, monkeypatch, caplog, source_kind
):
    Image.new("RGB", (4, 4), "red").save(tmp_path / "red.png")
    (tmp_path / "invalid.html").write_text("This response is not an image.")
    # Zephyr replaces the root handlers on first use. Capture directly and only once even on a warm worker.
    cache_logger = logging.getLogger("levanter.store.cache")
    caplog.set_level(logging.INFO, logger=cache_logger.name)
    monkeypatch.setattr(cache_logger, "handlers", [caplog.handler])
    monkeypatch.setattr(cache_logger, "propagate", False)
    monkeypatch.setattr("transformers.AutoProcessor.from_pretrained", lambda *args, **kwargs: caption_processor)
    handler = partial(SimpleHTTPRequestHandler, directory=tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        base = f"http://127.0.0.1:{server.server_port}"
        good = {"image": f"{base}/red.png", "text": "red"}
        missing = {"image": f"{base}/missing.png", "text": "square"}
        invalid = {"image": f"{base}/invalid.html", "text": "square"}
        first = tmp_path / "first.jsonl"
        second = tmp_path / "second.jsonl"
        urls = [str(first), str(second)]
        if source_kind == "conversation":
            missing, invalid, good = [image_caption_to_conversation(row) for row in (missing, invalid, good)]
            invalid["images"].insert(0, f"{base}/red.png")
            invalid["messages"][0]["content"].append({"type": "image"})
            source = ImageTextConversationSourceConfig(train_urls=urls)
        else:
            source = ImageCaptionDatasetSourceConfig(train_urls=urls)
        first.write_text(json.dumps(missing) + "\n")
        second.write_text("".join(json.dumps(row) + "\n" for row in (invalid, good)))
        config = ImageTextIODatasetConfig(
            processor="local-test-processor", source=source, cache_dir=str(tmp_path / "cache"), max_length=12
        )
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with set_current_client(LocalClient()):
                dataset = config.train_set()
        finally:
            server.shutdown()
            thread.join()

    assert asyncio.run(dataset.async_len()) == 1
    (row,) = asyncio.run(dataset.get_batch([0]))
    # The cache normalizes RGB bytes in FP32. A second processor call can round differently on ARM.
    processor = caption_processor.image_processor
    red = np.array([1, 0, 0], dtype=np.float32)
    normalized = (red - np.asarray(processor.image_mean, np.float32)) / np.asarray(processor.image_std, np.float32)
    np.testing.assert_array_equal(row["pixel_values"], np.broadcast_to(normalized[:, None, None], (1, 3, 4, 4)))
    counter_name = "levanter/rows_skipped_failed_image_download"
    counts = [
        counters[counter_name]
        for record in caplog.records
        if counter_name in (counters := getattr(record, "cache_preprocessing_counters", {}))
    ]
    assert counts == [2]
