# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from fray.types import ResourceConfig
from marin.datakit import decon as decon_module
from marin.datakit.decon import (
    ATTRIBUTE_SCHEMA,
    ITEM_SCHEMA,
    DeconKeys,
    ScoreWorkers,
    _record_scores,
    build_keys,
    located_questions,
    mark_source,
    scan_source,
    score_pairs,
    shared_holders,
)
from marin.datakit.decon_keys import (
    CJK_WINDOW,
    QUESTION_DROP_COUNT,
    WINDOW,
    KeyStream,
    Windows,
    candidate_windows,
    excerpt,
    keys_table,
    record_readings,
    text_stream,
    window_hashes,
)
from marin.datakit.decon_tables import parquet_files, read_table
from marin.datakit.normalize import NormalizedData
from zephyr.context import ZephyrContext
from zephyr.runners import InlineRunner

PLANETS = "Which planet in our solar system has the largest number of known moons today?"
PLANET_CHOICES = ["Jupiter", "Saturn", "Uranus", "Neptune"]
DUCKS = "Janet's ducks lay sixteen eggs per day and she eats three of them for breakfast every morning."
RESOURCES = ResourceConfig(cpu=1, ram="1g")


@pytest.fixture(autouse=True)
def local_client():
    with set_current_client(LocalClient()):
        yield


@dataclass(frozen=True)
class QuestionInExcerpt:
    """A stand-in for the encoder models: 1.0 when the excerpt holds the item's whole question, else 0.2.
    Each call leaves a file in *calls_dir*."""

    calls_dir: str
    version: str = "question-in-excerpt"

    def load(self, items_dir: str, device: str):
        questions = {
            row["id"]: row["question"]
            for path in parquet_files(items_dir)
            for row in read_table(path, ["id", "question"]).to_pylist()
        }

        def score(pairs: pd.DataFrame) -> np.ndarray:
            (Path(self.calls_dir) / uuid.uuid4().hex).write_text(str(len(pairs)))
            return np.array(
                [
                    1.0 if text_stream(questions[item]) in text_stream(right) else 0.2
                    for item, right in zip(pairs["item"], pairs["right"], strict=True)
                ]
            )

        return score


def _write(path: Path, rows: list[dict], schema: pa.Schema | None = None) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), str(path))
    return str(path)


def _items(root: Path) -> str:
    def row(item_id: str, eval_name: str, question: str, choices: list[str]) -> dict:
        return {
            "id": item_id,
            "eval": eval_name,
            "suite": "test",
            "question": question,
            "choices": choices,
            "answer": "",
            "prompt": question,
            "passage": "",
            "choices_mode": "none",
            "reason": "",
        }

    _write(root / "items" / "planets.parquet", [row("planets-0", "planets", PLANETS, PLANET_CHOICES)], ITEM_SCHEMA)
    _write(root / "items" / "ducks.parquet", [row("ducks-0", "ducks", DUCKS, [])], ITEM_SCHEMA)
    return str(root / "items")


def _keys(tmp_path: Path) -> DeconKeys:
    reference = _write(
        tmp_path / "reference" / "part-00000-of-00001.parquet",
        [{"id": f"ref-{n}", "text": f"an unrelated reference document number {n} about gardening"} for n in range(20)],
    )
    return build_keys(
        items_dir=_items(tmp_path),
        reference_shards=[reference],
        output_path=str(tmp_path / "keys"),
        key_set_exclude_prefixes=(),
        worker_resources=RESOURCES,
        max_workers=1,
    )


def _source(tmp_path: Path) -> NormalizedData:
    filler = "Some text about the weather and the city council meeting. " * 20
    shards = {
        "part-00000-of-00002.parquet": [
            {"id": "a0", "text": filler},
            {"id": "a1", "text": f"{filler}\nQuiz: {PLANETS}\nA) Jupiter B) Saturn C) Uranus D) Neptune\n{filler}"},
            {"id": "a2", "text": filler},
        ],
        "part-00001-of-00002.parquet": [
            {
                "id": "b0",
                "text": f"{filler} Janet's ducks lay sixteen eggs per day and she eats three of them. {filler}",
            },
            {"id": "b1", "text": filler},
        ],
    }
    for name, rows in shards.items():
        _write(tmp_path / "normalized" / name, rows)
    return NormalizedData(main_output_dir=str(tmp_path / "normalized"), dup_output_dir="", counters={})


def _mark(tmp_path: Path, keys: DeconKeys, scorer: QuestionInExcerpt):
    """The scan, score and mark stages of one source, as the pipeline's three steps run them."""
    normalized = _source(tmp_path)
    scan = scan_source(
        normalized=normalized, keys=keys, output_path=str(tmp_path / "scan"), worker_resources=RESOURCES, max_workers=2
    )
    workers = ScoreWorkers(resources=RESOURCES, max_workers=1, pairs_per_worker=100, extras=())
    scores = score_pairs(scan=scan, keys=keys, scorer=scorer, score_workers=workers, output_path=str(tmp_path / "score"))
    return mark_source(
        normalized=normalized,
        scores=scores,
        cutoff=0.5,
        flagged_sample_size=4,
        output_path=str(tmp_path / "marks"),
        worker_resources=RESOURCES,
        max_workers=2,
    )


def test_keys_cover_every_item(tmp_path):
    keys = _keys(tmp_path)
    assert keys.counters["keyed_items"] == 2
    locators = pq.read_table(keys.locators_path).to_pandas()
    assert set(locators["item"]) == {"planets-0", "ducks-0"}


def test_marks_follow_the_input_shards_and_flag_only_the_record_holding_an_item(tmp_path):
    calls = tmp_path / "calls"
    calls.mkdir()
    attributes = _mark(tmp_path, _keys(tmp_path), QuestionInExcerpt(str(calls)))
    main = Path(attributes.main_output_dir)
    assert sorted(path.name for path in main.glob("*.parquet")) == [
        "part-00000-of-00002.parquet",
        "part-00001-of-00002.parquet",
    ]
    first = pq.read_table(main / "part-00000-of-00002.parquet")
    assert first.schema.equals(ATTRIBUTE_SCHEMA)
    rows = first.to_pylist()
    assert [row["id"] for row in rows] == ["a0", "a1", "a2"]
    assert [row["contaminated"] for row in rows] == [False, True, False]
    assert rows[1]["matched_items"] == ["planets-0"] and rows[1]["max_score"] == 1.0
    assert {row["partition_id"] for row in rows} == {0}
    flagged = pq.read_table(Path(attributes.flagged_output_dir) / "part-00000-of-00002.parquet").to_pylist()
    assert [row["id"] for row in flagged] == ["a1"]
    assert PLANETS in flagged[0]["text"] and flagged[0]["matched_evals"] == ["planets"]
    assert attributes.counters["decon/contaminated"] == 1
    assert attributes.counters["decon/clean"] == 4


def test_a_pair_below_the_cutoff_keeps_the_record_with_its_score(tmp_path):
    calls = tmp_path / "calls"
    calls.mkdir()
    attributes = _mark(tmp_path, _keys(tmp_path), QuestionInExcerpt(str(calls)))
    rows = pq.read_table(Path(attributes.main_output_dir) / "part-00001-of-00002.parquet").to_pylist()
    # b0 holds the key of the ducks item but not its whole question, so its pair scores 0.2.
    assert rows[0]["id"] == "b0" and not rows[0]["contaminated"]
    assert rows[0]["max_score"] == pytest.approx(0.2) and rows[0]["matched_items"] == []


def test_a_record_lists_each_matched_item_once(tmp_path):
    # A long record gives one pair per distinct excerpt, so one item can reach the cutoff twice.
    path = tmp_path / "scores.parquet"
    rows = {"record": ["r", "r"], "item": ["i", "i"], "eval": ["e", "e"], "right": ["a", "b"], "score": [0.9, 0.8]}
    pq.write_table(pa.table(rows), str(path))
    best, matched = _record_scores(str(path), cutoff=0.5)
    assert matched == {"r": [("i", "e")]}
    assert best["r"] == (0.9, "a")


def test_a_rerun_scores_no_pair_again(tmp_path):
    calls = tmp_path / "calls"
    calls.mkdir()
    keys = _keys(tmp_path)
    _mark(tmp_path, keys, QuestionInExcerpt(str(calls)))
    first = len(list(calls.iterdir()))
    _mark(tmp_path, keys, QuestionInExcerpt(str(calls)))
    assert first > 0 and len(list(calls.iterdir())) == first


def test_a_shared_tie_keys_each_item_off_the_question_stem_that_other_items_share():
    stem = "Which of the following propositions is an immediate consequence of the given premises?"
    questions = [
        f"{stem} {premise}" for premise in ("Henry rides a red bicycle daily", "Mara bakes seven loaves weekly")
    ]
    streams = [text_stream(q) for q in questions]
    hashes, owners, offsets = candidate_windows(streams)
    ids = np.array(["formal-0", "formal-1"], dtype=object)
    windows = Windows(
        hashes,
        owners,
        offsets,
        ids,
        np.array([KeyStream.QUESTION] * 2, dtype=object),
        np.full(2, WINDOW, dtype=np.int32),
    )
    # No window occurs in the reference sample, so the tie order decides the keys.
    counts = np.zeros(len(hashes), dtype=np.int64)
    stem_windows = set(window_hashes(text_stream(stem)).tolist())
    earliest = keys_table(windows, counts).column("key1_hash").to_pylist()
    shared = keys_table(windows, counts, tie=shared_holders(windows))
    assert all(key in stem_windows for key in earliest)
    assert not any(key in stem_windows for key in shared.column("key1_hash").to_pylist())


def test_two_key_streams_of_one_item_count_as_one_holder_of_a_shared_window():
    streams = [text_stream("Henry made two stops during his sixty mile bike trip")] * 2
    hashes, owners, offsets = candidate_windows(streams)
    ids = np.array(["gsm8k-0", "gsm8k-0"], dtype=object)
    windows = Windows(
        hashes,
        owners,
        offsets,
        ids,
        np.array([KeyStream.QUESTION, KeyStream.UNLETTERED], dtype=object),
        np.full(2, WINDOW, dtype=np.int32),
    )
    assert set(shared_holders(windows).tolist()) == {1}


def test_an_excerpt_lands_on_the_exact_copy_after_a_changed_version_when_the_prompt_text_is_left_out():
    stem = "Jan has three times the number of pets as Marcia. Marcia has two more pets than Cindy."
    questions = {
        "gsm8k-0": f"Question: {stem} If Cindy has four pets, how many total pets do the three have?\nAnswer:",
        "gsm8k-1": "Question: Henry made two stops during his sixty mile bike trip, how far did he go?\nAnswer:",
    }
    question = located_questions(questions, {"gsm8k-0": "gsm8k", "gsm8k-1": "gsm8k"})["gsm8k-0"]
    assert question == text_stream(f"{stem} If Cindy has four pets, how many total pets do the three have?")
    changed = f"{stem} If Cindy has ten pets, how many pets does Jan have?"
    record = (
        f'test_a = "{changed}"\n'
        + "x = 1\n" * 1000
        + f'test_b = "{stem} If Cindy has four pets, how many total pets do the three have?"\n'
    )
    full = text_stream(questions["gsm8k-0"])
    key, offset = full[8:28], 8
    with_prompt, _, _ = excerpt(record_readings(record), len(questions["gsm8k-0"]), full, key, offset)
    without, _, _ = excerpt(record_readings(record), len(questions["gsm8k-0"]), question, key, offset)
    assert "four pets, how many total" not in with_prompt
    assert "four pets, how many total" in without


def test_decon_stages_use_inline_runner_for_worker_caches(tmp_path, monkeypatch):
    factories: dict[str, object] = {}
    original_init = ZephyrContext.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        factories[kwargs.get("name", "")] = kwargs.get("stage_runner_factory")

    monkeypatch.setattr(decon_module.ZephyrContext, "__init__", recording_init)
    calls = tmp_path / "calls"
    calls.mkdir()
    _mark(tmp_path, _keys(tmp_path), QuestionInExcerpt(str(calls)))
    assert factories["decon-keys"] is InlineRunner
    assert factories["decon-scan"] is InlineRunner
    assert factories["decon-score"] is InlineRunner


def test_build_keys_and_scan_cover_spread_cjk_and_generic_question_drop(tmp_path):
    long_q = (
        "During the annual botanical survey of the northern valley, researchers measured the height "
        "of forty mature cedar trees along the river ridge and recorded their ring counts carefully."
    )
    excluded_q = (
        "When the submarine crossed the Mariana Trench in autumn, the oceanographers logged pressure "
        "readings every four hundred meters down to the abyssal floor."
    )
    cjk_q = "小明今天早上在学校图书馆借了三本历史书。"
    generic_q = "Which of the following statements is true about the passage?"
    passage = "Archipelago lighthouse keepers maintained kerosene lenses through winter gales until 1968."

    def row(item_id: str, eval_name: str, question: str, passage_text: str = "") -> dict:
        return {
            "id": item_id,
            "eval": eval_name,
            "suite": "test",
            "question": question,
            "choices": [],
            "answer": "",
            "prompt": question,
            "passage": passage_text,
            "choices_mode": "none",
            "reason": "",
        }

    items_dir = tmp_path / "items"
    _write(
        items_dir / "mixed.parquet",
        [
            row("botany-0", "botany", long_q),
            row("qnli-0", "qnli", excluded_q),
            row("zh-0", "zhoblimp_test", cjk_q),
            row("drop-0", "drop", generic_q, passage),
        ],
        ITEM_SCHEMA,
    )
    # Put generic_q in QUESTION_DROP_COUNT + 2 reference docs so its question key is dropped while its passage stays.
    ref_docs = [{"id": f"ref-{i}", "text": generic_q} for i in range(QUESTION_DROP_COUNT + 2)]
    reference = _write(tmp_path / "reference" / "part-00000-of-00001.parquet", ref_docs)
    keys = build_keys(
        items_dir=str(items_dir),
        reference_shards=[reference],
        output_path=str(tmp_path / "keys"),
        key_set_exclude_prefixes=("qnli",),
        worker_resources=RESOURCES,
        max_workers=1,
    )

    keys_df = pq.read_table(keys.keys_path).to_pandas().set_index(["id", "kind"])
    assert keys_df.loc[("drop-0", KeyStream.QUESTION), "key1_hash"] == 0
    assert keys_df.loc[("drop-0", KeyStream.PASSAGE), "key1_hash"] != 0
    assert keys_df.loc[("zh-0", KeyStream.QUESTION), "width"] == CJK_WINDOW
    assert keys_df.loc[("botany-0", KeyStream.QUESTION), "width"] == WINDOW

    spread_df = pq.read_table(keys.key_sets_path).to_pandas()
    assert "botany-0" in set(spread_df["item"])
    # qnli-0 excluded by prefix; drop-0 excluded because it has a count-0 passage key.
    assert "qnli-0" not in set(spread_df["item"])
    assert "drop-0" not in set(spread_df["item"])

    # Modify the word covering botany-0's key1 so only the spread key set can catch it.
    botany_offset = int(keys_df.loc[("botany-0", KeyStream.QUESTION), "key1_offset"])
    botany_stream = text_stream(long_q)
    key1_slice = botany_stream[botany_offset : botany_offset + WINDOW]
    # Replace the first word whose lowercase letters appear inside key1_slice.
    edited_botany = long_q
    for word in long_q.split():
        cleaned = text_stream(word)
        if len(cleaned) >= 4 and cleaned in key1_slice:
            edited_botany = long_q.replace(word, "zzzzzz", 1)
            break
    assert key1_slice not in text_stream(edited_botany)

    _write(
        tmp_path / "normalized" / "part-00000-of-00001.parquet",
        [
            {"id": "rec-edited", "text": f"Intro text. {edited_botany} Closing text."},
            {"id": "rec-cjk", "text": f"测试记录\uff1a{cjk_q} 结束。"},
            {"id": "rec-generic-only", "text": f"Quiz header: {generic_q}"},
        ],
    )
    scan = scan_source(
        normalized=NormalizedData(main_output_dir=str(tmp_path / "normalized"), dup_output_dir="", counters={}),
        keys=keys,
        output_path=str(tmp_path / "scan"),
        worker_resources=RESOURCES,
        max_workers=1,
    )
    pairs = pq.read_table(Path(scan.pairs_dir) / "part-00000-of-00001.parquet").to_pandas()
    by_record = {row["record"]: (row["item"], row["kind"]) for row in pairs.to_dict("records")}
    assert by_record["rec-edited"] == ("botany-0", KeyStream.SPREAD)
    assert by_record["rec-cjk"] == ("zh-0", KeyStream.QUESTION)
    # Generic question alone no longer emits a pair because its question key was dropped.
    assert "rec-generic-only" not in by_record
