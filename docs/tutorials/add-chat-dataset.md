# How to add a chat dataset

Add a chat dataset so Marin can validate and deduplicate its conversations,
preserve reasoning and tool interactions, and render them consistently for
training. You write a source converter and register its processing steps.
Marin stores conversations in Harmony, a structured message format with roles,
channels for reasoning and answers, and tool recipients.

Complete the [installation](installation.md) first. Run the commands below from
the repository root. The example assumes a Hugging Face dataset containing JSONL
files with string-valued `prompt` and `answer` fields.

## 1. Create the source module

Create `lib/marin/src/marin/datakit/download/example.py`. Use
[superior_reasoning.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/datakit/download/superior_reasoning.py)
as the starter: copy its imports, `HF_DATASET_ID`, `HF_REVISION`, `STAGES`,
`row_to_chat_doc`, `transform_chat`, and `superior_reasoning_chat_normalize_steps`.
Omit the functions for plain-text processing.

Adapt these parts:

- Set `HF_DATASET_ID` to your dataset and `HF_REVISION` to a fixed commit revision.
- Set `STAGES` to the JSONL filenames to download. `transform_chat` reads these
  same filenames; change its reader if your source uses another file format.
- Rename the factory to `example_chat_normalize_steps`. Replace the
  `superior-reasoning` names in the factory and `ZephyrContext` with your source name.
- Set the processed step's `hash_attrs` version to `"v1"`. Bump it whenever your
  conversion changes to rebuild cached outputs.

A `StepSpec` describes a processing step and its dependencies. The copied factory
connects the pinned download to `transform_chat`, then to chat normalization.
`transform_chat` uses Zephyr to read rows, apply your converter with `flat_map`,
and write the returned documents as Parquet using `CHAT_SCHEMA`. It returns a
`ConvertedChatData` artifact containing the output path and conversion counters.
The normalization step reads that artifact and preserves its counters alongside
the normalization counters in a `ChatSourceData` artifact.

## 2. Adapt the row converter

Inspect real records, including failed and incomplete conversations. Locate the
original user request, assistant response, and any reasoning or tool interactions.
Replace the copied `row_to_chat_doc` with:

```python
from zephyr import counters

from marin.datakit.download.rollout_transforms import checked_openai_chat_document


def row_to_chat_doc(row: dict) -> list[dict]:
    prompt = row.get("prompt")
    answer = row.get("answer")
    if not prompt or not answer:
        counters.pipeline.update_counter("example/chat/missing_text_filtered", 1)
        return []
    return checked_openai_chat_document(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
        HF_DATASET_ID,
        counter_prefix="example/chat",
    )
```

The helper converts OpenAI-style messages to a Harmony document, assigning the
channels used by the normalizer. It returns a one-document list on success and
counts and drops conversion failures (`ValueError` or `UnicodeError`). Count
intentional source filters too, as above.

Preserve recorded text and message order. Combine adjacent user messages in your
converter. Every conversation needs its original user request and must end with
an assistant answer or tool call. Images and audio are unsupported. Normalization
checks conversation structure and removes exact duplicates; it does not establish
whether answers are correct.

For sources with reasoning or tools:

- Put separately recorded reasoning in the assistant's `reasoning_content` field.
- Preserve tool call IDs and their matching replies. Pass recorded function
  definitions through `chat_template_kwargs={"tools": tools}`. Exclude records
  whose original prompts or required tool definitions cannot be recovered.
- Use [coderforge.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/datakit/download/coderforge.py)
  for a tool example, or
  [terminus.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/datakit/download/terminus.py)
  for terminal-agent conversations that encode commands as assistant text.

For Terminus conversations, choose `TerminusParseMode.STRICT` for complete
source replies or `TerminusParseMode.REPAIR` for supported harness repairs.
Repair mode joins closed reasoning spans and supplies missing JSON closing
delimiters. Both modes reject commands inside unfinished reasoning.

The full output contract is enforced in
[chat_normalize.py](https://github.com/marin-community/marin/blob/main/lib/marin/src/marin/datakit/chat_normalize.py).
To retain extra fields such as reward or teacher, pass them to the document helper,
extend `CHAT_SCHEMA` with their Arrow fields, and use that schema for both the
Parquet writer and `normalize_chat_source(output_schema=...)`.

Store source-message training flags as `source_train_turns`. This field is
provenance; rendering does not apply it as a loss mask. Reasoning and final text
can become separate output messages, so a training mask must be aligned with
the rendered output before it is used. Store the aligned flags as
`train_messages`, one boolean per output message. The Nemotron IF-Chat v3 adapter
copies each source assistant turn's flag to its split reasoning and answer
messages. A `ChatLmDatasetFormat(train_messages_field="train_messages")` keeps assistant
messages flagged `False` in context and excludes them from the loss. It requires
the default `mask_user_turns=True`. For normalized Harmony Parquet, use
`build_masked_chat_cache` from `marin.datakit.chat_render` with the normalized main
output directory and the training tokenizer. Load that cache with
`MASKED_CHAT_FORMAT`. Consecutive assistant messages merged into one rendered
turn must agree on their training flag.

## 3. Register the source

In `lib/marin/src/marin/datakit/sft_sources.py`, add the import:

```python
from marin.datakit.download.example import example_chat_normalize_steps
```

Inside `all_sft_sources()`, add this entry to the existing `rows` list:

```python
("example", example_chat_normalize_steps),
```

For a chat-only source, add its estimated token count in billions to `token_counts`
before the function's final `return`. For example, 250 million tokens becomes:

```python
token_counts["example"] = 0.25
```

Replace `0.25` with your source's estimate. This count supplies a rough mixture
weight; it is not a sampling probability. Use a published token count, or tokenize
a representative sample and multiply the mean count by the number of records.
Record your estimate's method beside the entry. Sources already in `all_sources()`
inherit their counts. Keep chat-only sources out of that pretraining registry.

The registry creates a `DatakitChatSource` and adds rendering and text
normalization steps automatically.

## 4. Record the review decision

`SFT_REGISTRATIONS` in the same module records each source the registration
workflow admitted: its registry source, the license the pinned card states, and
the S3 receipt URI. The pinned revision, the prepared chat and training rows,
the training token count and the decontamination status come from that receipt;
the loader reads it and refuses one whose pin or source name differs from the
source's own download step. Add an entry once registration writes the receipt;
Atlas then projects it as an Available `type=SFT` source whose independent QC is
the receipt, unless its license review blocks the admission, in which case the
row publishes the review's claims and no population
([SFT license review](../references/rl-data-atlas.md#sft-license-review)).
The same receipt states the content-QC review, its deterministic PII findings and
the seeded curriculum panel, so neither has to be re-measured to read the source
([SFT content QC](../references/rl-data-atlas.md#sft-content-qc-and-pii-findings)).

Re-measure a completed registration rather than re-registering it: run
`python -m experiments.datakit.refresh_sft_inventory --mode refresh --source <registry source>`
beside the bucket. It re-runs the audit over the receipt's pinned stages, records
the mixing summary, the PII scan, the curriculum panel and the pinned content-QC
review on the receipt, and archives the refreshed receipt under the release's
scratch prefix. `--mode inventory` then projects the whole decision registry into
the Atlas rows the load freezes.

`SFT_EXCLUSIONS` records a candidate the review rejected instead: its name,
upstream repository, the pinned revision when the review established one, one
typed `ExclusionReason`, and the finding at the pin. Its evidence link is the
pinned upstream page, or the dataset page when the review recorded only a short
commit abbreviation. The records validate on read, so an unregistered source, a
partial revision, or a repository that is both admitted and excluded fails
before Atlas publishes them.

## 5. Verify the output

First, put a few representative source records in local JSONL files under
`scratch/chat-fixture/`, using the filenames in `STAGES`. Include any format
quirks and intentional drops. Save this as `scratch/check_chat_source.py`:

```python
from pathlib import Path
from pprint import pprint

import pyarrow.parquet as pq

from marin.datakit.chat_normalize import normalize_chat_source
from marin.datakit.download.example import transform_chat

converted = transform_chat("scratch/chat-fixture", "scratch/chat-processed")
artifact = normalize_chat_source(
    source=converted,
    output_path="scratch/chat-normalized",
)
print(artifact.main_output_dir)
pprint(artifact.counters["conversion"])
pprint(artifact.counters["normalization"])
for parquet_file in Path(artifact.main_output_dir).rglob("*.parquet"):
    for batch in pq.ParquetFile(parquet_file).iter_batches(batch_size=1):
        pprint(batch.to_pylist()[0]["messages"])
```

Run `uv run python scratch/check_chat_source.py`. Use fresh output directories
when changing the fixture's input files so old shards cannot enter the check.
If you extended `CHAT_SCHEMA`, pass it as `output_schema` to the normalizer here too.

Inspect the output Parquet and compare messages with the input records. Check that
requests, reasoning, tool definitions, and replies survived. Review filter,
quarantine, and duplicate counts. `counters["conversion"]` contains source filters
and conversion quarantines; `counters["normalization"]` contains validation,
normalization filters, and deduplication counts. These groups describe separate
executions: do not sum their input or output counts. Quarantine counters count dropped rows; no
separate quarantine file is saved. Reproduce unexpected drops with individual
fixture records. Normalization fails if more than 5% of its input records have
empty messages or fail validation; investigate those failures before proceeding.

Add regression tests for your source's format quirks and intentional drops under
`tests/datakit/download/`, following [TESTING.md](https://github.com/marin-community/marin/blob/main/TESTING.md).
Run the checks from the repository root:

```bash
uv run --no-project infra/ci/run_tests.py
./infra/pre-commit.py --changed-files --fix
```

To process the full registered source, use this in a separate script:

```python
from marin.datakit.chat_normalize import ChatSourceData
from marin.datakit.normalize import NormalizedData
from marin.datakit.sft_sources import all_sft_sources
from marin.execution.artifact import read_artifact
from marin.execution.step_runner import StepRunner

source = all_sft_sources()["example"]
StepRunner().run([source.normalized], max_concurrent=1)
chat = read_artifact(source.chat_normalized.output_path, ChatSourceData)
text = read_artifact(source.normalized.output_path, NormalizedData)
print(chat.main_output_dir, chat.counters)
print(text.main_output_dir, text.counters)
```

This builds all dependencies, including the full download. Configure
[MARIN_PREFIX](../explanations/marin-prefix.md) for output storage before running.
For cloud data, run in the data's region using the
[Iris setup and job instructions](https://github.com/marin-community/marin/blob/main/lib/iris/OPS.md).

Your source is now registered and materialized. `source.chat_normalized` describes
the validated structured-chat output; `source.normalized` describes deduplicated
text rendered with Marin's chat template. The printed paths locate those datasets.
Selecting the source for a training mixture is a separate step.
