# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pyarrow.parquet as pq
from fray.current_client import set_current_client
from fray.local_backend import LocalClient
from marin.datakit.chat_normalize import ConvertedChatData, _normalize_chat_record, normalize_chat_source
from marin.datakit.chat_render import render_chat_record
from marin.datakit.download.when2call import COUNTER_PREFIX, DATA_FILE, row_to_chat_doc, transform_chat
from marin.execution.artifact import read_artifact, write_artifact


def _tool(name: str, description: str = "Fetch data.") -> str:
    return json.dumps(
        {
            "name": name,
            "description": description,
            "parameters": {"type": "dict", "properties": {"query": {"type": "str"}}},
            "required": ["query"],
        }
    )


def _row(tools: list[object], user: str = "Call the tool.", answer: str = "I need more information.") -> dict:
    return {
        "tools": tools,
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
    }


def test_row_to_chat_doc_parses_tool_definitions_and_renders_them() -> None:
    row = _row([_tool("get_stations"), _tool("social_media_caption", "Write a caption.")])
    [document] = row_to_chat_doc(row)

    kwargs = json.loads(document["chat_template_kwargs"])
    assert [tool["name"] for tool in kwargs["tools"]] == ["get_stations", "social_media_caption"]
    normalized = _normalize_chat_record(document, "messages", "id")
    rendered = render_chat_record(normalized)["text"]
    assert "get_stations" in rendered
    assert "social_media_caption" in rendered
    assert "Call the tool." in rendered
    assert "I need more information." in rendered


def test_row_to_chat_doc_accepts_empty_tools_and_dict_tools() -> None:
    [no_tools] = row_to_chat_doc({"messages": _row([])["messages"]})
    assert json.loads(no_tools["chat_template_kwargs"]) == {"tools": []}

    tool_dict = json.loads(_tool("get_stations"))
    [with_dict] = row_to_chat_doc(_row([tool_dict]))
    assert json.loads(with_dict["chat_template_kwargs"])["tools"] == [tool_dict]


def test_row_to_chat_doc_filters_malformed_tools_and_messages() -> None:
    assert row_to_chat_doc({"tools": [], "messages": []}) == []
    assert row_to_chat_doc(_row(["{not json"])) == []
    assert row_to_chat_doc(_row([_tool("duplicate"), _tool("duplicate")])) == []
    assert row_to_chat_doc(_row([json.dumps({"name": "missing_parameters"})])) == []
    assert row_to_chat_doc({"tools": "not a list", "messages": _row([])["messages"]}) == []


def test_transform_chat_tracks_filters_and_preserves_counters(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / DATA_FILE).parent.mkdir(parents=True)
    records = [
        _row([_tool("get_stations")], user="Find a charger.", answer="Could you share the city?"),
        {"tools": [], "messages": []},
        _row(["{not json"]),
        _row([_tool("duplicate"), _tool("duplicate")]),
        _row([_tool("get_stations", "Reject <|eot_id|> markers.")]),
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
    assert converted.counters[f"{COUNTER_PREFIX}/invalid_tools_filtered"] == 2
    assert converted.counters[f"{COUNTER_PREFIX}/quarantined"] == 1
    assert result.counters["conversion"] == converted.counters
    assert result.counters["normalization"]["normalize_chat/records_validated"] == 1
    assert result.counters["normalization"]["normalize/unique_records_out"] == 1
    rows = [row for path in Path(result.main_output_dir).glob("*.parquet") for row in pq.read_table(path).to_pylist()]
    assert len(rows) == 1
    assert json.loads(rows[0]["chat_template_kwargs"])["tools"][0]["name"] == "get_stations"
    assert rows[0]["messages"][-1]["content"] == [{"type": "text", "text": "Could you share the city?"}]
