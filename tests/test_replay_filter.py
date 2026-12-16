# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import random
import string

import numpy as np
import pytest
from marin.processing.replay_filter import (
    ReplayLabel,
    ReplayRemoval,
    ReplayTokenizer,
    classify_replay_text,
    kept_replay_tokens,
    replay_removals,
)
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

START = "<|begin_of_text|>"
END = "<|end_of_text|>"
CODE = "def area(width, height):\n    return width * height\n"
JUNK = "a1BdG5/+0c=" * 200
# An embedded asset as tools write it: base64 wrapped at 76 columns.
WRAPPED_BASE64 = "\n".join(
    "".join(random.Random(i).choices(string.ascii_letters + string.digits + "+/", k=76)) for i in range(80)
)


def words(count, seed=7):
    """Varied text, so the repetition rule stays out of a test of another rule."""
    rng = random.Random(seed)
    return ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 9))) for _ in range(count)]


@pytest.fixture
def tokenizers():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["Repository: team/repo\n\nFile: a.py\n" + CODE + "\n\nFile: dump.bin\n" + JUNK],
        trainers.BpeTrainer(
            vocab_size=256, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=[START, END]
        ),
    )
    return tokenizer, ReplayTokenizer(tokenizer, document_markers=(START, END))


def filtered(text, tokenizers):
    tokenizer, replay = tokenizers
    ids = np.array(tokenizer.encode(text).ids)
    removals = list(replay_removals(ids, replay))
    kept = kept_replay_tokens(ids, removals)
    assert sum(span.stop - span.start for span in removals) + len(kept) == len(ids)
    return replay.decode_bytes(kept).decode("utf-8")


def test_preserves_code_around_a_removed_file(tokenizers):
    header = f"{START}Repository: team/repo"
    first = "\n\nFile: src/area.py\n" + CODE
    last = "\n\nFile: src/other.py\n" + CODE.replace("area", "fläche")
    dirty = header + first + "\n\nFile: dump.bin\n" + JUNK + last + END
    assert filtered(dirty, tokenizers) == header + first + last + END


def test_drops_empty_repository_after_dropping_every_file(tokenizers):
    dirty = f"{START}Repository: team/repo\r\n\r\nFile: one.csv\r\n{JUNK}{END}"
    assert filtered(dirty, tokenizers) == ""


def test_does_not_treat_standalone_file_lines_as_headers(tokenizers):
    text = f"{START}A note about a filename.\n\nFile: data.csv\nPlease use the notes above.{END}"
    assert filtered(text, tokenizers) == text


def test_keeps_mixed_file_atomically(tokenizers):
    language = "The harbor opens early. A small team is preparing for the crossing. "
    prose = (language + "Navigation charts show two routes. Weather determines which route we take. ") * 12
    # The small corrupt tail is insufficient to remove the entire file.
    text = f"{START}Repository: team/repo\n\nFile: README.md\n{prose}\x00\x00\x01{END}"
    assert filtered(text, tokenizers) == text


def test_standalone_document_is_kept_or_removed_whole(tokenizers):
    rng = random.Random(0)
    prose = " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(900))
    # A junk minority must not be cut out: the text on both sides of it was never adjacent.
    mixed = START + prose + "\x00" * 1500 + prose + END
    assert filtered(mixed, tokenizers) == mixed
    assert filtered(START + prose[:800] + "\x00" * 6000 + END, tokenizers) == ""


def test_keeps_multibyte_text_whole_at_excerpt_edges(tokenizers):
    rng = random.Random(0)
    first = " ".join("".join(rng.choices(string.ascii_lowercase, k=6)) for _ in range(150))[:1023]
    # The multibyte character straddles the 1,024-token excerpt boundary in the test vocabulary.
    text = START + first + "界" + first + "A final note.\n" + END
    assert filtered(text, tokenizers) == text


def test_document_markers_come_from_the_caller():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(
        ["Repository: team/repo\n\nFile: a.py\n" + CODE + JUNK],
        trainers.BpeTrainer(
            vocab_size=256, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<s>", "</s>"]
        ),
    )
    with pytest.raises(ValueError, match="begin_of_text"):
        ReplayTokenizer(tokenizer, document_markers=(START, END))
    replay = ReplayTokenizer(tokenizer, document_markers=("<s>", "</s>"))
    keep = "<s>Repository: team/repo\n\nFile: a.py\n" + CODE
    # Behind an unrecognized BOS the dump would be judged as one standalone document and kept whole.
    assert filtered(keep + "\n\nFile: dump.bin\n" + JUNK + "</s>", (tokenizer, replay)) == keep + "</s>"


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("abc\x00\x01\x02", ReplayLabel.BINARY),
        ("ccopy_reg\n_reconstructor\n", ReplayLabel.BINARY),
        ("t0AaBbCczZ97+X/" * 11, ReplayLabel.BASE64_HEX),
        ("0A " * 100, ReplayLabel.BASE64_HEX),
        (WRAPPED_BASE64, ReplayLabel.BASE64_HEX),
        ("if(a){return 1;}" * 150, ReplayLabel.MINIFIED_CODE),
        ("The node is now operating in the normal range.\n" * 80, ReplayLabel.REPETITIVE),
        ("red,blue,black,orange,yellow\ngray,green,magenta,white,cyan\n" * 4, ReplayLabel.STRUCTURED_DUMP),
        # Unbroken prose is one line, which is no evidence of a table.
        (", ".join(words(400)), ReplayLabel.KEEP),
        ("SELECT a, b FROM reading;\n" + CODE, ReplayLabel.KEEP),
        ("日本語の文章であり、用語の中に英数字が入ってもかまいません。\n" + CODE, ReplayLabel.KEEP),
        ("You are OpenHands agent\nThis trajectory failed", ReplayLabel.AGENT_TRACE),
    ],
)
def test_audited_signals(text, label):
    assert classify_replay_text(text) is label


def json_records(count):
    names = words(3 * count)
    rows = (
        f'  {{"id": {i}, "name": "{names[3 * i]}", "tags": ["{names[3 * i + 1]}", "{names[3 * i + 2]}"]}}'
        for i in range(count)
    )
    return "[\n" + ",\n".join(rows) + "\n]\n"


def test_keeps_small_json_but_removes_a_bulk_json_export(tokenizers):
    keep = START + "Repository: team/repo\n\nFile: a.py\n" + CODE
    config = "\n\nFile: package.json\n" + json_records(12)
    assert filtered(keep + config + END, tokenizers) == keep + config + END
    assert filtered(keep + "\n\nFile: export.json\n" + json_records(400) + END, tokenizers) == keep + END


def test_keeps_notebooks_of_any_size(tokenizers):
    cell = '{"cell_type": "code", "metadata": {}, "outputs": [], "source": ["%s = load(%s)\\n", "plot(%s)"]}'
    names = iter(words(900))
    notebook = (
        '{"cells": ['
        + ", ".join(cell % (next(names), next(names), next(names)) for _ in range(300))
        + '], "nbformat": 4}'
    )
    # The same notebook may serialize its metadata before the cells and format version.
    metadata_first = json.dumps({"metadata": {"tags": words(500)}, **json.loads(notebook)})
    for serialized in (notebook, metadata_first):
        text = START + "Repository: team/repo\n\nFile: a.py\n" + CODE + "\n\nFile: analysis.ipynb\n" + serialized + END
        assert filtered(text, tokenizers) == text
        assert filtered(START + serialized + END, tokenizers) == START + serialized + END


def test_keeps_coherent_chinese_prose_without_spaces():
    text = (
        "清晨的渡口还没有完全醒来\uff0c江面上漂着薄雾\uff0c远处的汽笛只响了一声。负责摆渡的老人沿着台阶走下去\uff0c"
        "把缆绳从湿漉漉的木桩上解开\uff0c又用袖口擦了擦船头的铜灯。昨夜落了一场急雨\uff0c岸边新添了几道细沟\uff0c"
        "雨水带走了石缝里的泥土\uff0c露出一小片闪着绿光的碎玻璃。等候过江的人并不多\uff0c有位年轻的护士抱着纸袋\uff0c"
        "里面是刚从街角买来的热包子\uff0c她打算分给值夜班的同事。一个穿蓝色校服的孩子站在母亲身边\uff0c"
        "低头研究水面上来回旋转的叶子\uff0c好奇它们为什么总在同一处打转。老人让大家先坐稳\uff0c随后松开油门\uff0c"
        "小船缓缓离岸\uff0c几只燕子贴着水飞了过去。驶到河心的时候\uff0c太阳从对岸的楼群后面升起\uff0c"
        "薄雾散成一缕一缕的白纱\uff0c屋顶和码头渐渐显出原来的颜色。孩子忽然看见桥墩旁边有个橘黄色的浮标\uff0c"
        "便问那是不是留给候鸟休息的平台。母亲说浮标是用来提醒船只避开浅滩的\uff0c候鸟喜欢更安静的地方。"
        "说话间小船已经靠岸\uff0c老人把绳子抛给守在码头上的伙计\uff0c护士提着纸袋匆匆走上坡去。"
        "孩子没有马上跟上\uff0c他还在想着那片叶子\uff0c也许下午放学回来\uff0c他可以带一支铅笔\uff0c把河流的样子画下来。"
    )
    assert classify_replay_text(text) is ReplayLabel.KEEP


def test_keeps_detecting_long_ascii_machine_text():
    rng = random.Random(13)
    text = ".".join("".join(rng.choices(string.ascii_lowercase, k=12)) for _ in range(60))
    assert classify_replay_text(text) is ReplayLabel.MACHINE_OTHER


def test_only_serialized_file_boundaries_split_a_repository(tokenizers):
    body = CODE + "\n# The tools print this field on its own line.\nFile: sample.txt\n" + CODE
    before = f"{START}Repository: team/repo\n\nFile: doc with spaces.txt\n{body}"
    after = "\n\nFile: good.txt\n" + CODE + END
    assert filtered(before + "\n\nFile: junk.dat\n" + JUNK + after, tokenizers) == before + after


def test_large_repeated_file_is_removed_but_healthy_neighbor_survives(tokenizers):
    header = f"{START}Repository: team/repo"
    keep = "\n\nFile: area.py\n" + CODE + END
    large_dump = JUNK * 60
    dirty = header + "\n\nFile: same-bits.txt\n" + large_dump + keep
    assert filtered(dirty, tokenizers) == header + keep


def test_cross_boundary_token_is_kept_when_it_contains_kept_text():
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    vocab = {char: i for i, char in enumerate(sorted(alphabet))}
    vocab["ĊĊ"] = len(vocab)
    vocab["ĊĊĊ"] = len(vocab)
    tokenizer.model = models.BPE(vocab=vocab, merges=[("Ċ", "Ċ"), ("ĊĊ", "Ċ")])
    # The delimiter begins within a token that also contains the final newline of this file.
    before = "Repository: team/repo\n\nFile: a.py\n" + CODE
    after = "\n\nFile: b.py\n" + CODE
    text = before + "\n\nFile: dump.dat\n" + JUNK + after
    retained = filtered(text, (tokenizer, ReplayTokenizer(tokenizer, document_markers=())))
    assert "File: dump.dat" not in retained
    assert retained.startswith(before)
    assert retained.endswith(after)


def test_unchanged_document_preserves_token_ids(tokenizers):
    tokenizer, replay = tokenizers
    ids = np.array(tokenizer.encode(f"{START}{CODE}{END}").ids)
    np.testing.assert_array_equal(kept_replay_tokens(ids, replay_removals(ids, replay)), ids)


def test_plan_rejects_overlapping_ranges(tokenizers):
    tokenizer, _ = tokenizers
    ids = np.array(tokenizer.encode(CODE).ids)
    with pytest.raises(ValueError):
        kept_replay_tokens(ids, [ReplayRemoval(0, 10), ReplayRemoval(9, 11)])
