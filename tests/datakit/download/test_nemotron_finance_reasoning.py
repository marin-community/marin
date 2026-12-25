# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow.parquet as pq
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.chat_normalize import (
    ChatChannel,
    ConvertedChatData,
    _normalize_chat_record,
    message_text,
    normalize_chat_source,
)
from marin.datakit.download.nemotron_finance_reasoning import (
    COUNTER_PREFIX,
    DATA_FILE,
    row_to_chat_doc,
    transform_chat,
)
from marin.execution.artifact import read_artifact, write_artifact
from openai_harmony import Message


def _row(user: str, answer: str, reasoning: str, uuid: str = "finance-1") -> dict:
    return {
        "metadata": {"uuid": uuid},
        "messages": [
            {"role": "user", "content": user, "type": "message"},
            {"role": "assistant", "content": answer, "reasoning_content": reasoning},
        ],
    }


def test_row_to_chat_doc_preserves_finance_reasoning_and_source_id() -> None:
    [document] = row_to_chat_doc(_row("How much was repurchased?", "25.2 million.", "Read the equity table."))

    normalized = _normalize_chat_record(document, "messages", "id")
    messages = [Message.from_dict(message) for message in normalized["messages"]]

    assert normalized["source_id"] == "finance-1"
    assert [message.author.role.value for message in messages] == ["user", "assistant", "assistant"]
    assert [message.channel for message in messages] == [None, ChatChannel.ANALYSIS, ChatChannel.FINAL]
    assert message_text(messages[1]) == "Read the equity table."
    assert message_text(messages[2]) == "25.2 million."
    assert json.loads(normalized["chat_template_kwargs"])["enable_thinking"] is True


def test_row_to_chat_doc_filters_missing_messages() -> None:
    assert row_to_chat_doc({"metadata": {"uuid": "empty"}}) == []
    assert row_to_chat_doc({"messages": []}) == []


def test_transform_chat_counts_source_filters_and_preserves_normalization_counters(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    records = [
        _row("How much was repurchased?", "25.2 million.", "Read the equity table.", uuid="kept"),
        {"metadata": {"uuid": "missing"}, "messages": []},
        _row("Bad reasoning token.", "Bad.", "unexpected </think> marker", uuid="bad-markup"),
        {
            "metadata": {"uuid": "empty-answer"},
            "messages": [{"role": "user", "content": "Question"}, {"role": "assistant", "content": ""}],
        },
    ]
    (input_dir / DATA_FILE).write_text("".join(json.dumps(record) + "\n" for record in records))

    with set_current_client(LocalClient()):
        processed_dir = str(tmp_path / "processed")
        converted = transform_chat(str(input_dir), processed_dir)
        write_artifact(converted, processed_dir)
        normalized_dir = str(tmp_path / "normalized")
        result = normalize_chat_source(
            source=read_artifact(processed_dir, ConvertedChatData),
            output_path=normalized_dir,
        )

    assert converted.counters[f"{COUNTER_PREFIX}/missing_messages_filtered"] == 1
    assert converted.counters[f"{COUNTER_PREFIX}/quarantined"] == 2
    assert result.counters["conversion"] == converted.counters
    assert result.counters["normalization"]["normalize_chat/records_validated"] == 1
    assert result.counters["normalization"]["normalize/unique_records_out"] == 1
    rows = [row for path in Path(result.main_output_dir).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert len(rows) == 1
    assert rows[0]["source_id"] == "kept"
    assert rows[0]["messages"][-1]["content"] == [{"type": "text", "text": "25.2 million."}]
