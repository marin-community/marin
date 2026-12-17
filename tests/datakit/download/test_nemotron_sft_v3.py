# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json

import msgspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from haliax import Axis
from levanter.data.text.datasets import DatasetComponent, dataset_for_component
from marin.datakit.chat_normalize import normalize_chat_to_parquet
from marin.datakit.chat_render import MASKED_CHAT_FORMAT, build_masked_chat_cache
from marin.datakit.download import nemotron_chat_prompts
from marin.datakit.download.nemotron_chat_prompts import restore_chat_row
from marin.datakit.download.nemotron_lean_upgrade import load_lean_upgrade
from marin.datakit.download.nemotron_sft_v3 import (
    INSTRUCTION_FOLLOWING_CHAT_SCHEMA,
    load_excluded_uuids,
    load_jsonl_with_skips,
    nemotron_sft_v3_chat_normalize_steps,
    row_to_chat_doc,
    select_row_type,
    train_messages_from_source,
    transform_chat,
)


def test_v3_chat_reconstruction_preserves_the_original_seed_prompt():
    prompt = "Explain this TypeScript error."
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    row = {
        "uuid": "wildchat-example",
        "metadata": {"seed_dataset": "allenai/WildChat-1M", "seed_prompt_sha256": digest},
        "messages": [
            {"role": "system", "content": None},
            {"role": "user", "content": None},
            {"role": "assistant", "content": "The API changed."},
        ],
    }

    restored = restore_chat_row(row, {("allenai/WildChat-1M", digest): ("You are helpful.", prompt)})

    assert row["messages"][1]["content"] is None
    assert restored["messages"][:2] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": prompt},
    ]
    assert restore_chat_row(restored, {}) == restored


def test_v3_chat_reconstruction_removes_absent_system_turn():
    row = {
        "metadata": {
            "seed_dataset": "allenai/WildChat-1M",
            "seed_prompt_sha256": "digest",
            "train_turns": [False, False, True],
        },
        "messages": [
            {"role": "system", "content": None},
            {"role": "user", "content": None},
            {"role": "assistant", "content": "Answer"},
        ],
    }

    restored = restore_chat_row(row, {("allenai/WildChat-1M", "digest"): (None, "Original prompt")})

    assert [message["role"] for message in restored["messages"]] == ["user", "assistant"]
    assert restored["metadata"]["train_turns"] == [False, True]


def test_v3_chat_enrichment_joins_seed_conversations(tmp_path, monkeypatch):
    prompt = "Why does useHistory fail?"
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    source = tmp_path / "input" / "data" / "chat.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        json.dumps(
            {
                "uuid": "seeded-chat",
                "metadata": {"seed_dataset": "allenai/WildChat-1M", "seed_prompt_sha256": digest},
                "messages": [{"role": "system", "content": None}, {"role": "user", "content": None}],
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        nemotron_chat_prompts,
        "load_dataset",
        lambda _dataset, **_kwargs: [
            {"conversation": [{"role": "system", "content": "Help with coding."}, {"role": "user", "content": prompt}]}
        ],
    )

    nemotron_chat_prompts.restore_chat_prompts(str(tmp_path / "input"), str(tmp_path / "output"))

    restored = json.loads((tmp_path / "output" / "data" / "chat.jsonl").read_text())
    assert [message["content"] for message in restored["messages"]] == ["Help with coding.", prompt]


def test_v3_chat_supervises_only_the_final_assistant_turn(tmp_path, gpt2_tokenizer):
    row = {
        "uuid": "chat-example",
        "messages": [
            {"role": "user", "content": "Initial prompt"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Follow up"},
            {"role": "assistant", "reasoning_content": "I should clarify.", "content": "Final answer"},
        ],
        "metadata": {"train_turns": [False, False, False, True]},
    }

    documents = row_to_chat_doc(row, family="instruction_following_chat_v3", partition_name="chat")

    assert len(documents) == 1
    document = documents[0]
    assert [message["role"] for message in document["messages"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
        "assistant",
    ]
    assert document["source_train_turns"] == [False, False, False, True]
    assert document["train_messages"] == [False, False, False, True, True]
    assert document["source_id"] == "chat-example"

    processed = tmp_path / "processed"
    processed.mkdir()
    pq.write_table(pa.Table.from_pylist(documents, schema=INSTRUCTION_FOLLOWING_CHAT_SCHEMA), processed / "chat.parquet")
    normalized = normalize_chat_to_parquet(
        input_path=str(processed),
        output_path=str(tmp_path / "normalized"),
        output_schema=INSTRUCTION_FOLLOWING_CHAT_SCHEMA,
    )
    cache_dir = str(tmp_path / "cache")
    cache = build_masked_chat_cache(normalized.main_output_dir, cache_dir, gpt2_tokenizer)
    dataset = dataset_for_component(
        DatasetComponent(format=MASKED_CHAT_FORMAT, cache_dir=cache_dir, pack=False),
        Axis("position", 512),
        cache,
        eos_id=gpt2_tokenizer.eos_token_id,
        block_cross_document_attention=True,
        remainder="pad",
    )
    example = dataset.as_sync_dataset()[0]
    tokens = np.asarray(example.tokens)
    weights = np.asarray(example.loss_weight)
    context = gpt2_tokenizer.decode(tokens.tolist())
    supervised = gpt2_tokenizer.decode(tokens[1:][weights[:-1] > 0].tolist())

    assert "Earlier answer" in context
    assert supervised == "<|start_think|>I should clarify.<|end_think|>Final answer<|eot_id|>"


def test_train_messages_follow_split_assistant_turns():
    flags = train_messages_from_source(
        ["user", "assistant", "user", "assistant"],
        [False, True, False, False],
        ["user", "assistant", "assistant", "user", "assistant"],
    )

    assert flags == [False, True, True, False, False]


def test_train_messages_reject_mismatched_assistant_turns():
    with pytest.raises(ValueError):
        train_messages_from_source(["user", "assistant"], [False, True], ["user", "assistant", "user", "assistant"])


def test_v2_anonymized_name_is_retained():
    row = {"messages": [{"role": "user", "content": "Describe NAME_1"}, {"role": "assistant", "content": "Answer"}]}

    documents = row_to_chat_doc(row, family="instruction_following_chat_v2", partition_name="reasoning_off")

    assert len(documents) == 1
    assert documents[0]["messages"][0]["content"][0]["text"] == "Describe NAME_1"


def test_repeated_source_lines_are_filtered():
    row = {
        "messages": [
            {"role": "user", "content": "A question"},
            {"role": "assistant", "content": "same line\n" * 257},
        ]
    }

    assert row_to_chat_doc(row, family="instruction_following_chat_v2", partition_name="reasoning_off") == []


def _math_row(reply: str) -> dict:
    return {"messages": [{"role": "user", "content": "Resolva x+1=2."}, {"role": "assistant", "content": reply}]}


def test_multilingual_math_drops_translation_damage():
    flattened = _math_row("Logo \\n\\n\\[\\nx=1\\n\\]\\n\\n\\boxed{1}")
    broken = _math_row("Logo\n\\[\n\\begin{aligned\nx&=1\n\\end{aligned}\n\\]")

    assert row_to_chat_doc(flattened, family="multilingual_v2", partition_name="math_pt") == []
    assert row_to_chat_doc(broken, family="multilingual_v2", partition_name="math_pt") == []
    assert (
        len(row_to_chat_doc(_math_row("Logo\n\\[\\boxed{1}\\]"), family="multilingual_v2", partition_name="math_pt"))
        == 1
    )
    assert len(row_to_chat_doc(broken, family="multilingual_v2", partition_name="stem_pt")) == 1


def test_json_backspace_in_math_markup_is_restored():
    row = {
        "messages": [
            json.loads(r'{"role":"user","content":"Put it in \boxed{}."}'),
            json.loads(r'{"role":"assistant","reasoning_content":"Use \boxed{}.","content":"Done."}'),
        ]
    }

    documents = row_to_chat_doc(row, family="math_v4", partition_name="train")

    assert len(documents) == 1
    texts = [part["text"] for message in documents[0]["messages"] for part in message["content"]]
    assert r"\boxed{}" in texts[0]
    assert r"\boxed{}" in texts[1]
    assert all("\b" not in text for text in texts)


def test_swe_agentless_source_format_suffix_does_not_drop_issue():
    suffix = (
        "\n\nOutput format requirement: Please put your reasoning tokens in a separate code block, starting "
        "with <think> and ending with </think>, and the solution tokens in a separate code block, starting with "
        "<solution> and ending with </solution>."
    )
    row = {
        "messages": [
            {"role": "user", "content": "Fix the import error." + suffix},
            {"role": "assistant", "reasoning_content": "The import is missing.", "content": "Add the import."},
        ]
    }

    documents = row_to_chat_doc(row, family="swe_v2", partition_name="agentless")

    assert len(documents) == 1
    assert documents[0]["messages"][0]["content"][0]["text"] == "Fix the import error."
    assert row["messages"][0]["content"].endswith(suffix)


def test_opencode_tool_schema_is_available_to_chat_template():
    row = {
        "messages": [
            json.dumps({"role": "user", "content": "List files"}),
            json.dumps(
                {
                    "role": "assistant",
                    "tool_calls": [{"id": "call-1", "function": {"name": "bash", "arguments": '{"command":"ls"}'}}],
                }
            ),
            json.dumps({"role": "tool", "name": "bash", "tool_call_id": "call-1", "content": "README.md"}),
            json.dumps({"role": "assistant", "content": "Found README.md"}),
        ],
        "tools": [
            {
                "id": "bash",
                "description": "Run a command",
                "inputSchema": {"jsonSchema": {"type": "object", "properties": {"command": {"type": "string"}}}},
            }
        ],
    }

    documents = row_to_chat_doc(row, family="opencode_v1", partition_name="bash_only_tool")

    assert len(documents) == 1
    kwargs = json.loads(documents[0]["chat_template_kwargs"])
    assert kwargs["tools"][0]["function"]["name"] == "bash"
    assert kwargs["tools"][0]["function"]["parameters"]["properties"]["command"]["type"] == "string"


def test_opencode_prompt_loses_the_quotes_added_by_its_generator():
    note = "\n\n<note>\nRefer to the AGENTS.md instructions above and follow those instructions strictly.\n</note>"
    row = {
        "question": 'Why does `print("total")` fail?',
        "messages": [
            {"role": "system", "content": "You are opencode."},
            {"role": "user", "content": '"Why does `print(\\"total\\")` fail?' + note + '"'},
            {"role": "assistant", "content": "The variable is undefined."},
        ],
    }

    [document] = row_to_chat_doc(row, family="opencode_v1", partition_name="general")

    assert document["messages"][1]["content"][0]["text"] == 'Why does `print("total")` fail?' + note


def test_opencode_subagent_prompt_keeps_its_own_quotes():
    row = {
        "question": "When should I use useReducer instead of useState?",
        "messages": [
            {"role": "system", "content": "You are opencode."},
            {"role": "user", "content": '"useState" versus "useReducer"'},
            {"role": "assistant", "content": "Use useReducer for coupled state."},
        ],
    }

    [document] = row_to_chat_doc(row, family="opencode_v1", partition_name="general")

    assert document["messages"][1]["content"][0]["text"] == '"useState" versus "useReducer"'


def test_empty_source_system_prompt_adds_no_system_turn():
    row = {
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": "What was revenue in 2023?"},
            {"role": "assistant", "content": "It was $5M."},
        ],
        "metadata": {"train_turns": [False, False, True]},
    }

    [document] = row_to_chat_doc(row, family="finance_v1", partition_name="train")

    assert [message["role"] for message in document["messages"]] == ["user", "assistant"]
    assert document["source_train_turns"] == [False, True]


def test_load_jsonl_with_skips_only_ignores_pinned_bad_lines(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1}\n{bad json}\n{"id": 2}\n')

    assert list(load_jsonl_with_skips(str(path), frozenset({2}))) == [{"id": 1}, {"id": 2}]
    with pytest.raises(msgspec.DecodeError):
        list(load_jsonl_with_skips(str(path), frozenset()))


def test_lean_rows_on_the_failed_attempt_list_are_dropped(tmp_path):
    answers = {
        "failed-attempt": "```lean4\ntheorem two : 1 + 1 = 2 := by\n  linarith [missing_lemma]\n```",
        "verified-proof": "```lean4\ntheorem two : 1 + 1 = 2 := by\n  norm_num\n```",
    }
    source = tmp_path / "input" / "data" / "lean.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        "".join(
            json.dumps(
                {
                    "uuid": uuid,
                    "messages": [
                        {"role": "user", "content": "Prove that 1 + 1 = 2 in Lean 4."},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )
            + "\n"
            for uuid, answer in answers.items()
        )
    )
    exclusions = tmp_path / "exclusions" / "lean" / "failed_attempts.parquet"
    exclusions.parent.mkdir(parents=True)
    pq.write_table(pa.table({"uuid": ["failed-attempt"]}), exclusions)

    transform_chat(
        str(tmp_path / "input"),
        str(tmp_path / "output"),
        family="math_proofs_v1",
        partition_name="lean",
        excluded_uuids=load_excluded_uuids(str(tmp_path / "exclusions"), "lean/failed_attempts.parquet"),
    )

    documents = [doc for path in (tmp_path / "output").glob("*.parquet") for doc in pq.read_table(path).to_pylist()]
    assert [doc["source_id"] for doc in documents] == ["verified-proof"]


LEAN_STATEMENT = (
    "theorem sum_le (n : Nat) (a : Real) (ha : 0 < a) (h : ∑ i in Finset.range n, (i : Real) ≤ 2 * a) :\n"
    "    (∑ i in Finset.range n, (i : Real)) / a ≤ 2 := by"
)
LEAN_PROOF = "\n  -- clear the denominator\n  rw [div_le_iff ha]\n  linarith\n"


def _lean_row(uuid: str) -> dict:
    return {
        "uuid": uuid,
        "messages": [
            {"role": "user", "content": f"Complete the following Lean 4 code.\n\n```lean4\n{LEAN_STATEMENT} sorry```"},
            {
                "role": "assistant",
                "reasoning_content": "Clear the denominator with `div_le_iff`, then bound ∑ i in Finset.range n by h.",
                "content": f"```lean4\nimport Mathlib\n{LEAN_STATEMENT}{LEAN_PROOF}```",
            },
        ],
    }


def test_lean_rows_keep_only_source_proofs_that_pass_on_lean_v4_34_1(tmp_path):
    source = tmp_path / "input" / "data" / "lean.jsonl"
    source.parent.mkdir(parents=True)
    rows = [_lean_row(uuid) for uuid in ("unchanged", "renamed", "repaired-by-a-model", "failed-attempt")]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    upgraded_lean = (
        "import Mathlib\nimport Aesop\n\nset_option maxHeartbeats 0\n\n"
        + LEAN_STATEMENT.replace(" in ", " ∈ ")
        + "\n  rw [div_le_iff₀ ha]\n  linarith"
    )
    upgrade = tmp_path / "upgrade" / "proofs.jsonl.gz"
    upgrade.parent.mkdir()
    with gzip.open(upgrade, "wt") as f:
        for uuid, verified_by, lean in [
            ("unchanged", "as_is", "unused"),
            ("renamed", "mechanical", upgraded_lean),
            ("repaired-by-a-model", "terra", "unused"),
        ]:
            f.write(json.dumps({"uuid": uuid, "name": "sum_le", "verified_by": verified_by, "lean": lean}) + "\n")

    transform_chat(
        str(tmp_path / "input"),
        str(tmp_path / "output"),
        family="math_proofs_v1",
        partition_name="lean",
        lean_upgrade=load_lean_upgrade(str(tmp_path / "upgrade"), "proofs.jsonl.gz"),
    )

    documents = {
        doc["source_id"]: doc
        for path in (tmp_path / "output").glob("*.parquet")
        for doc in pq.read_table(path).to_pylist()
    }
    assert sorted(documents) == ["renamed", "unchanged"]
    assert _texts(documents["unchanged"]) == _texts(
        row_to_chat_doc(rows[0], family="math_proofs_v1", partition_name="lean")[0]
    )
    statement = LEAN_STATEMENT.replace(" in ", " ∈ ")
    assert _texts(documents["renamed"]) == [
        f"Complete the following Lean 4 code.\n\n```lean4\n{statement} sorry```",
        "Clear the denominator with `div_le_iff₀`, then bound ∑ i ∈ Finset.range n by h.",
        f"```lean4\nimport Mathlib\n{statement}{LEAN_PROOF.replace('div_le_iff', 'div_le_iff₀')}```",
    ]


def _texts(document: dict) -> list[str]:
    return [part["text"] for message in document["messages"] for part in message["content"]]


def _math_proofs_v3_row(uuid: str, data_type: str) -> dict:
    return {
        "uuid": uuid,
        "messages": [
            {"role": "user", "content": f"Prove the statement in problem {uuid}."},
            {
                "role": "assistant",
                "reasoning_content": f"{data_type} reasoning",
                "content": f"Solution and Self Evaluation for {uuid}.",
            },
        ],
        "metadata": {"data_type": data_type, "problem": f"Problem {uuid}", "problem_idx": f"idx-{uuid}"},
    }


def test_math_proofs_v3_row_type_selection_keeps_only_its_partition():
    row = _math_proofs_v3_row("proof-row", "proof")

    assert select_row_type(row, family="math_proofs_v3", partition_name="proof") == [row]
    assert select_row_type(row, family="math_proofs_v3", partition_name="verification") == []


def test_math_proofs_v3_row_without_a_data_type_fails():
    row = _math_proofs_v3_row("untyped-row", "proof")
    row["metadata"] = {"problem": "Problem"}

    with pytest.raises(ValueError):
        select_row_type(row, family="math_proofs_v3", partition_name="proof")


def test_math_proofs_v3_transforms_one_partition_per_data_type(tmp_path):
    data_types = ("proof", "refinement", "verification", "meta_verification")
    source = tmp_path / "input" / "data" / "train-00000-of-00010.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(
        "".join(json.dumps(_math_proofs_v3_row(f"{data_type}-row", data_type)) + "\n" for data_type in data_types)
    )

    for data_type in data_types:
        output = tmp_path / "output" / data_type
        transform_chat(str(tmp_path / "input"), str(output), family="math_proofs_v3", partition_name=data_type)
        documents = [doc for path in output.glob("*.parquet") for doc in pq.read_table(path).to_pylist()]
        assert [document["source_id"] for document in documents] == [f"{data_type}-row"]
        [document] = documents
        assert [message["channel"] for message in document["messages"][1:]] == ["analysis", "final"]
        assert document["messages"][1]["content"][0]["text"] == f"{data_type} reasoning"


def test_math_proofs_v3_partitions_share_one_download_and_keep_v2_registered():
    steps = nemotron_sft_v3_chat_normalize_steps()

    v3_names = sorted(name for name in steps if name.startswith("nemotron_sft_v3/math_proofs_v3/"))
    assert v3_names == [
        f"nemotron_sft_v3/math_proofs_v3/{data_type}"
        for data_type in ("meta_verification", "proof", "refinement", "verification")
    ]
    downloads = {steps[name][0].output_path for name in v3_names}
    assert len(downloads) == 1
    assert steps[v3_names[0]][0].hash_attrs["hf_urls_glob"] == ["data/train-*.jsonl"]
    assert steps[v3_names[0]][0].hash_attrs["revision"] == "bdfde42d2d75c5f8fcc3e295bc150b15b42eaf17"
    assert (
        steps["nemotron_sft_v3/math_proofs_v2/train"][0].hash_attrs["hf_dataset_id"] == "nvidia/Nemotron-Math-Proofs-v2"
    )
