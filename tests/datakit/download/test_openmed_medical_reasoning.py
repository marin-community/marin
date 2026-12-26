# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pyarrow as pa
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
from marin.datakit.download.openmed_medical_reasoning import (
    COUNTER_PREFIX,
    row_to_chat_doc,
    transform_chat,
)
from marin.execution.artifact import read_artifact, write_artifact
from openai_harmony import Message

MESSAGE_SCHEMA = pa.list_(
    pa.struct(
        [
            pa.field("content", pa.string()),
            pa.field("reasoning_content", pa.string()),
            pa.field("role", pa.string()),
        ]
    )
)
PARQUET_SCHEMA = pa.schema([pa.field("messages", MESSAGE_SCHEMA)])


def _row(system: str | None, question: str, answer: str, reasoning: str | None) -> dict:
    messages = []
    if system is not None:
        messages.append({"role": "system", "content": system, "reasoning_content": None})
    messages.extend(
        [
            {"role": "user", "content": question, "reasoning_content": None},
            {"role": "assistant", "content": answer, "reasoning_content": reasoning},
        ]
    )
    return {"messages": messages}


def test_row_to_chat_doc_preserves_system_prompt_and_reasoning() -> None:
    [document] = row_to_chat_doc(
        _row("You are a medical expert.", "What are the symptoms?", "Fever and thirst.", "Check common symptoms.")
    )

    normalized = _normalize_chat_record(document, "messages", "id")
    messages = [Message.from_dict(message) for message in normalized["messages"]]

    assert [message.author.role.value for message in messages] == ["system", "user", "assistant", "assistant"]
    assert [message.channel for message in messages] == [None, None, ChatChannel.ANALYSIS, ChatChannel.FINAL]
    assert message_text(messages[0]) == "You are a medical expert."
    assert message_text(messages[2]) == "Check common symptoms."
    assert message_text(messages[3]) == "Fever and thirst."


def test_row_to_chat_doc_filters_empty_messages() -> None:
    assert row_to_chat_doc({"messages": []}) == []
    assert row_to_chat_doc({}) == []


def test_transform_chat_handles_parquet_rows_and_records_counters(tmp_path: Path) -> None:
    input_dir = tmp_path / "input" / "data"
    input_dir.mkdir(parents=True)
    rows = [
        _row(None, "Question", "Answer", "Think it through."),
        {"messages": []},
        {
            "messages": [
                {"role": "user", "content": "Question", "reasoning_content": "User cannot reason."},
                {"role": "assistant", "content": "Answer", "reasoning_content": "Fine."},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Question", "reasoning_content": None},
                {"role": "assistant", "content": "", "reasoning_content": None},
            ]
        },
    ]
    pq.write_table(
        pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA),
        input_dir / "train-00000-of-00013.parquet",
    )

    with set_current_client(LocalClient()):
        processed_dir = str(tmp_path / "processed")
        converted = transform_chat(str(tmp_path / "input"), processed_dir)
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
    rows_out = [
        row for path in Path(result.main_output_dir).glob("*.parquet") for row in pq.read_table(path).to_pylist()
    ]
    assert len(rows_out) == 1
    assert rows_out[0]["messages"][-1]["content"] == [{"type": "text", "text": "Answer"}]
