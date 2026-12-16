import errno
import hashlib
import json
import os
from dataclasses import asdict, replace
from types import SimpleNamespace
from importlib.util import spec_from_file_location
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cloud.iris.launch_config import load_launch_config
from cloud.iris.rl_config_translation import TaskLocalSkyRLValues, apply_task_local_values
from cloud.iris.tests.launch_config_fixtures import raw_launch_config
from marinskyrl.task_sources import DirectoryDataSource, PreparedTaskCacheSource
from omegaconf import OmegaConf
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from shellbox.machine import NetworkPolicy
from shellbox.requirements import machine_spec
from skyrl_train import task_inputs
from skyrl_train.config.rollout_validation import FAMILY_COLUMN, GROUPS_PER_FAMILY_KEY
from skyrl_train.config.utils import get_default_config
from skyrl_train.dataset import tasks as dataset_tasks
from skyrl_train.dataset.dataset import read_prompt_files
from skyrl_train.dataset.prepared_tasks import PROMPT_LENGTH_COLUMN
from skyrl_train.dataset.tasks import TASK_SPEC_COLUMN, SourceTaskDataset, TaskDataset, source_row_task, write_tasks
from skyrl_train.entrypoints.main_base import BasePPOExp
from skyrl_train.rollouts.context import TrainingContext
from skyrl_train.task_inputs import task_messages
from taskcompendium.models import ExitCodeReward, GraderMachine, ScriptGrader, TaskSpec
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace, WhitespaceSplit
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from tests.cpu.task_specs import NATIVE_ENVIRONMENT, text_task, write_selection_panel


class _StubTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt):
        return messages if isinstance(messages, str) else "".join(message["content"] for message in messages)


@pytest.mark.parametrize(
    ("family", "setup", "network", "online_setup"),
    [
        ("listed", ("install-dependencies",), None, True),
        ("other", ("install-dependencies",), None, False),
        ("listed", (), None, False),
        ("listed", ("prepare-workspace",), NetworkPolicy.DENY, False),
    ],
)
def test_actor_network_during_setup(family, setup, network, online_setup):
    config = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    config["task_spec"]["online_setup_families"] = ["listed"]
    environment = NATIVE_ENVIRONMENT.model_copy(update={"setup_commands": setup, "network": network})
    task = text_task().model_copy(update={"environment_requirements": environment})
    row = {TASK_SPEC_COLUMN: task.model_dump_json(), FAMILY_COLUMN: family}

    prompt = dataset_tasks._canonical_task_prompt(row, 0, environment_configs=config)
    lowered = TaskRolloutSpec.from_artifact(prompt[TASK_ROLLOUT_COLUMN])
    request = machine_spec(lowered.task.environment_requirements, lowered.task_machine)
    assert request.network == (NetworkPolicy.ALLOW if online_setup else NetworkPolicy.DENY)
    assert request.offline_after_setup is online_setup


@pytest.mark.parametrize("widths", [(False, True), (True, False), (False, False)])
def test_prompt_files_preserve_tasks_and_metadata_across_arrow_text_widths(tmp_path, widths):
    rows = []
    paths = []
    for index, wide in enumerate(widths):
        task_json = text_task(f"unicode-λ-{index}").model_dump_json()
        row = {
            "task_spec": task_json,
            "task_sha256": hashlib.sha256(task_json.encode()).hexdigest(),
            "runtime": '{"backend":"local"}',
            "teacher_route": f"route-{index}",
            "optional": None,
            "weight": 0.5,
        }
        arrow_text = pa.large_string() if wide else pa.string()
        columns = {
            name: pa.array([value], type=arrow_text) if isinstance(value, str) else pa.array([value])
            for name, value in row.items()
        }
        path = tmp_path / f"source-{index}.parquet"
        pq.write_table(pa.table(columns), path)
        paths.append(str(path))
        rows.append(row)
    combined = read_prompt_files(paths)
    assert combined.to_list() == rows
    assert combined.features["task_sha256"].dtype == "large_string"


def test_prompt_files_reject_incompatible_non_text_metadata(tmp_path):
    paths = []
    for index, value in enumerate((0.5, "not-a-weight")):
        path = tmp_path / f"source-{index}.parquet"
        pq.write_table(pa.table({"prompt": ["Question"], "weight": [value]}), path)
        paths.append(str(path))
    with pytest.raises(ValueError):
        read_prompt_files(paths)


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("row_count", [3, 8])
def test_task_preprocessing_preserves_filtered_rows_and_forks_only_large_inputs(
    tmp_path, monkeypatch, fork_records, native, row_count
):
    monkeypatch.setattr("skyrl_train.dataset.dataset.PARALLEL_DATASET_MIN_ROWS", 4)
    rows = [
        {
            "prompt": [{"role": "user", "content": "x" * 200 if i % 3 == 1 else f"Question {i}"}],
            "env_class": "gsm8k",
            "reward_spec": {"ground_truth": str(i)},
            "data_source": "fixture",
            "teacher_route": "math",
        }
        for i in range(row_count)
    ]
    configs = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    path = tmp_path / ("tasks.parquet" if native else "source.jsonl")
    if native:
        tasks = [
            source_row_task(row, i, source_name="fixture", environment_configs=configs) for i, row in enumerate(rows)
        ]
        write_tasks(path, tasks)
        dataset = TaskDataset([str(path)], _StubTokenizer(), 100, num_workers=2)
    else:
        path.write_text("\n".join(json.dumps(row) for row in rows))
        cache = PreparedTaskCacheSource(str(path), "legacy@1", str(tmp_path / "prepared"))
        dataset = SourceTaskDataset(
            [str(path)], _StubTokenizer(), 100, environment_configs=configs, num_workers=2, prepared_cache=cache
        )
    indices = [i for i in range(row_count) if i % 3 != 1]
    prepared = dataset.collate_fn([dataset[i] for i in range(len(dataset))])
    assert [task_messages(row["input"].spec) for row in prepared] == [rows[i]["prompt"] for i in indices]
    assert [(row["input"].input_row.uri, row["input"].input_row.index) for row in prepared] == [
        (str(path), index) for index in indices
    ]
    assert [row["input"].spec.task.source.row for row in prepared] == [str(i) for i in indices]
    assert [row["input"].metadata.data_source for row in prepared] == ["fixture"] * len(indices)
    assert all(row["input"].metadata.teacher_route == "math" for row in prepared)
    assert bool(tuple(fork_records.iterdir())) == (row_count == 8)


@pytest.mark.parametrize(
    "families,error",
    [
        (None, "requires a family column"),
        ([None] * 4 + ["math"] * 3 + ["agentic"], "requires a family on every training row"),
        (["math"] * 3 + ["agentic"] * 5, "requires 3 distinct prompts for family 'agentic'"),
    ],
    ids=["missing-column", "null-before-named", "no-spare-after-filtering"],
)
def test_training_context_checks_family_pools_on_prepared_rows(tmp_path, monkeypatch, families, error):
    monkeypatch.setattr("skyrl_train.dataset.dataset.PARALLEL_DATASET_MIN_ROWS", 4)
    config = get_default_config()
    config.trainer.train_batch_size = 2
    config.trainer.rollout_buffer.batch_policy = "full_batch"
    config.trainer.rollout_buffer.max_staleness_steps = 1
    OmegaConf.update(config, GROUPS_PER_FAMILY_KEY, {"math": 1, "agentic": 1}, force_add=True)
    config.data.sampling.kind = None
    configs = OmegaConf.to_container(config.environment.task_sessions, resolve=True)
    tasks = [
        source_row_task(
            {
                "prompt": [{"role": "user", "content": "x" * 200 if 4 <= index <= 6 else f"Question {index}"}],
                "env_class": "gsm8k",
                "reward_spec": {"ground_truth": str(index)},
            },
            index,
            source_name="fixture",
            environment_configs=configs,
        )
        for index in range(8)
    ]
    path = tmp_path / "tasks.parquet"
    if families is None:
        write_tasks(path, tasks)
    else:
        pq.write_table(
            pa.table({TASK_SPEC_COLUMN: [task.task.model_dump_json() for task in tasks], FAMILY_COLUMN: families}), path
        )
    dataset = SourceTaskDataset([str(path)], _StubTokenizer(), 100, environment_configs=configs, num_workers=2)
    assert dataset.prompts_dropped_too_long == 3
    if families is not None:
        assert list(dataset.dataframe.with_format(None)[FAMILY_COLUMN]) == families[:4] + families[-1:]
    with pytest.raises(ValueError, match=error):
        TrainingContext.from_config(config, dataset, workers=None)


def _selection_tokenizer(*, split_punctuation=False, prefix=""):
    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace() if split_punctuation else WhitespaceSplit()
    return TokenizersBackend(
        tokenizer_object=backend,
        unk_token="[UNK]",
        chat_template=(
            prefix
            + "{% if tools %} available tools {% endif %}"
            + "{% for message in messages %}{{ message.content }} {% endfor %}"
            + "{{ extra | default('') }}"
        ),
    )


@pytest.fixture
def prepared_selection(tmp_path):
    configs = OmegaConf.to_container(get_default_config().environment.task_sessions, resolve=True)
    selection = tmp_path / "selection"
    selection.mkdir()
    path = selection / "validation.parquet"
    grader = ScriptGrader(
        argv=("true",), placement=GraderMachine(environment=NATIVE_ENVIRONMENT), reward=ExitCodeReward()
    )
    tasks = [
        text_task(f"fixture:{index}", prompt=prompt).model_copy(update={"grader": grader})
        for index, prompt in ((4, "start!?"), (1, "middle " * 200), (3, "end!?"))
    ]
    write_selection_panel(selection, tasks, "fixture", "2026.11.19.1", lambda _: {"family": "math"})
    rows = pq.read_table(path).append_column(FAMILY_COLUMN, pa.array(["math"] * len(tasks)))
    pq.write_table(rows, path)
    cache = PreparedTaskCacheSource(str(path), "fixture@2026.11.19.1", str(tmp_path / "prepared"))
    return cache, configs


@pytest.mark.parametrize("cache_location", ["local", "object"])
def test_prepared_selection_reuses_lengths_across_budgets_and_preserves_rollout_inputs(
    prepared_selection, monkeypatch, cache_location
):
    monkeypatch.setattr("skyrl_train.dataset.dataset.PARALLEL_DATASET_MIN_ROWS", 2)
    monkeypatch.setattr("skyrl_train.dataset.prepared_tasks.PREPARED_TASK_BATCH_SIZE", 1)
    cache, configs = prepared_selection
    configs["task_spec"].pop("by_dataset")
    artifact_uri = "gs://test-fixtures/selection/tasks.parquet"
    input_artifacts = {cache.path: (artifact_uri, cache.identity)}
    if cache_location == "object":
        cache = replace(cache, cache_dir=f"memory://{Path(cache.path).parent.parent.name}/prepared")
    full = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 1000, environment_configs=configs, prepared_cache=cache, num_workers=2,
        input_artifacts=input_artifacts,
    )
    reference = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 100, environment_configs=configs, num_workers=2,
        input_artifacts=input_artifacts,
    )

    def unavailable(*_args, **_kwargs):
        pytest.fail("A prepared cache hit should not render or tokenize prompts")

    monkeypatch.setattr(TokenizersBackend, "apply_chat_template", unavailable)
    config = get_default_config()
    config.trainer.max_prompt_length = 100
    config.environment.task_sessions.task_spec.by_dataset = {"fixture": {"max_tokens": 2048, "attempt_timeout": 30}}
    OmegaConf.update(config, "runtime.prepared_task_cache", OmegaConf.structured(cache), force_add=True)
    OmegaConf.update(config, "runtime.input_artifacts", input_artifacts, force_add=True)
    warm = BasePPOExp.task_dataset(SimpleNamespace(cfg=config, tokenizer=_selection_tokenizer()), [cache.path])

    assert [full.label(i) for i in range(len(full))] == ["fixture:4", "fixture:1", "fixture:3"]
    assert [warm.label(i) for i in range(len(warm))] == ["fixture:4", "fixture:3"]
    assert warm.prompts_dropped_too_long == 1
    assert [warm[i] for i in range(len(warm))] == [reference[i] for i in range(len(reference))]
    inputs = warm.collate_fn([warm[0], warm[1]])
    assert inputs == reference.collate_fn([reference[0], reference[1]])
    assert [(row["input"].input_row.uri, row["input"].input_row.index) for row in inputs] == [
        (artifact_uri, 0), (artifact_uri, 2)
    ]


@pytest.mark.parametrize("damage", ["truncated", "invalid last batch"])
def test_prepared_selection_rebuilds_a_damaged_cache(prepared_selection, monkeypatch, damage):
    monkeypatch.setattr("skyrl_train.dataset.prepared_tasks.PREPARED_TASK_BATCH_SIZE", 1)
    cache, configs = prepared_selection
    original = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache
    )
    (cache_file,) = tuple(Path(cache.cache_dir).glob("*.parquet"))
    if damage == "truncated":
        cache_file.write_bytes(b"PAR1")
    else:
        table = pq.read_table(cache_file)
        lengths = table[PROMPT_LENGTH_COLUMN].to_pylist()
        lengths[-1] = None
        table = table.set_column(
            table.schema.get_field_index(PROMPT_LENGTH_COLUMN), PROMPT_LENGTH_COLUMN, pa.array(lengths, type=pa.int64())
        )
        pq.write_table(table, cache_file, row_group_size=1)
    recovered = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache
    )
    assert [recovered[i] for i in range(len(recovered))] == [original[i] for i in range(len(original))]
    assert pq.read_table(cache_file)[PROMPT_LENGTH_COLUMN].null_count == 0


def test_prepared_selection_surfaces_driver_scratch_write_failure(prepared_selection, monkeypatch):
    cache, configs = prepared_selection
    SourceTaskDataset([cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache)

    def no_space(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(pa.ipc, "new_stream", no_space)
    with pytest.raises(OSError, match="No space left on device"):
        SourceTaskDataset([cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache)


def test_prepared_selection_recomputes_lengths_when_installed_lowering_changes(
    prepared_selection, tmp_path, monkeypatch
):
    cache, configs = prepared_selection
    installed_source = tmp_path / "task_inputs.py"
    installed_source.write_bytes(Path(task_inputs.__file__).read_bytes())
    monkeypatch.setattr(task_inputs, "__spec__", spec_from_file_location(task_inputs.__name__, installed_source))
    original = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache
    )

    with installed_source.open("a") as stream:
        stream.write("\n# Another installed revision of task lowering.\n")
    rebuilt = SourceTaskDataset(
        [cache.path], _selection_tokenizer(), 100, environment_configs=configs, prepared_cache=cache
    )

    assert [rebuilt[i] for i in range(len(rebuilt))] == [original[i] for i in range(len(original))]
    assert len(tuple(Path(cache.cache_dir).glob("*.parquet"))) == 2


@pytest.mark.parametrize("changed", ["backend", "template", "template kwargs", "task settings", "provenance"])
def test_prepared_selection_invalidates_when_preparation_inputs_change(prepared_selection, changed):
    cache, configs = prepared_selection
    original_tokenizer = _selection_tokenizer()
    original = SourceTaskDataset(
        [cache.path], original_tokenizer, 1000, environment_configs=configs, prepared_cache=cache
    )
    limit = original.prompt_token_count(original_tokenizer, original.dataframe[0], "prompt")
    if changed == "provenance":
        path = Path(cache.path).with_name("task_manifest.parquet")
        rows = pq.read_table(path).to_pylist()
        rows[0]["family"] = "other"
        pq.write_table(pa.Table.from_pylist(rows), path)
        with pytest.raises(ValueError, match="training row strata differ from selection manifest"):
            SourceTaskDataset(
                [cache.path], _selection_tokenizer(), 1000, environment_configs=configs, prepared_cache=cache
            )
        return

    tokenizer = _selection_tokenizer(
        split_punctuation=changed == "backend", prefix="different " if changed == "template" else ""
    )
    if changed == "task settings":
        configs["task_spec"]["session"]["max_turns"] = 2
        limit = 1000
    kwargs = {"extra": "additional words"} if changed == "template kwargs" else {}
    prepared = SourceTaskDataset(
        [cache.path], tokenizer, limit, environment_configs=configs, chat_template_kwargs=kwargs, prepared_cache=cache
    )
    reference = SourceTaskDataset(
        [cache.path], tokenizer, limit, environment_configs=configs, chat_template_kwargs=kwargs
    )
    assert len(prepared) == (3 if changed == "task settings" else 0)
    assert [prepared[i] for i in range(len(prepared))] == [reference[i] for i in range(len(reference))]
    assert len(tuple(Path(cache.cache_dir).glob("*.parquet"))) == 2


@pytest.fixture
def fork_records(tmp_path):
    records = tmp_path / "forks"
    records.mkdir()
    enabled = True

    def record_fork():
        if enabled:
            (records / str(os.getpid())).touch()

    os.register_at_fork(after_in_child=record_fork)
    try:
        yield records
    finally:
        enabled = False


def test_dataset_records_longest_prompt_for_the_plan_time_response_cap(tmp_path, monkeypatch):
    monkeypatch.setattr("skyrl_train.dataset.dataset.PARALLEL_DATASET_MIN_ROWS", 4)
    rows = [
        {
            "prompt": [{"role": "user", "content": prompt}],
            "env_class": "gsm8k",
            "reward_spec": {"ground_truth": "0"},
            "data_source": "fixture",
            "teacher_route": "math",
        }
        for prompt in ("short question", "word " * 30, "word " * 90)
    ]
    path = tmp_path / "tasks.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    from skyrl_train.dataset.dataset import PromptDataset

    # The stub tokenizer's length is the rendered string's character count.
    dataset = PromptDataset([str(path)], _StubTokenizer(), 1000, num_workers=2)
    assert dataset.prompts_dropped_too_long == 0
    assert dataset.longest_prompt_tokens == len("word " * 90)
    strict = PromptDataset([str(path)], _StubTokenizer(), 200, num_workers=2)
    assert strict.prompts_dropped_too_long == 1
    # The longest SURVIVING prompt is recorded, never a length the filter already dropped.
    assert strict.longest_prompt_tokens == len("word " * 30)


def test_prompt_and_response_fit_rejects_plans_that_cannot_hold_the_longest_prompt():
    from skyrl_train.config.driver_validation import validate_prompt_and_response_fit

    def config(max_generate_length, max_input_length, max_model_len=None):
        generator = OmegaConf.create(
            {
                "max_input_length": max_input_length,
                "response_reserve_tokens": max_generate_length,
                "engine_init_kwargs": {} if max_model_len is None else {"max_model_len": max_model_len},
                "sampling_params": {"max_generate_length": max_generate_length},
            }
        )
        return SimpleNamespace(generator=generator)

    dataset = SimpleNamespace(longest_prompt_tokens=8)

    # A plan whose cap plus the longest prompt fits is accepted.
    validate_prompt_and_response_fit(config(24, 10), dataset, None)
    # A serving window smaller than input plus cap rejects the plan with the measured numbers.
    with pytest.raises(ValueError, match="8 tokens"):
        validate_prompt_and_response_fit(config(24, 10, max_model_len=30), dataset, None)
    # The fitted plan from the first case still fits an exactly sufficient model limit.
    validate_prompt_and_response_fit(config(24, 10, max_model_len=32), dataset, None)


@pytest.mark.parametrize("excluded_families", [(), ("math_tir",)], ids=["all-families", "exclude-math-tir"])
@pytest.mark.parametrize("use_cache", [False, True], ids=["uncached", "prepared-cache"])
def test_launch_training_dataset_preserves_family_exclusions_and_source_rows(
    prepared_selection, excluded_families, use_cache
):
    cache, configs = prepared_selection
    path = Path(cache.path)
    rows = pq.read_table(path)
    tasks = [TaskSpec.model_validate_json(document) for document in rows.column(TASK_SPEC_COLUMN).to_pylist()]
    write_selection_panel(
        path.parent,
        tasks,
        "fixture",
        "2026.11.19.1",
        lambda task: {"family": "math_tir" if task.id == "fixture:1" else "keep"},
    )
    rows = rows.set_column(rows.schema.get_field_index(FAMILY_COLUMN), FAMILY_COLUMN, pa.array(["keep", "math_tir", "keep"]))
    pq.write_table(rows, path)
    source = DirectoryDataSource(
        uri="s3://fixture/selection",
        identity=cache.identity,
        local_path=str(path.parent),
        relative_path=path.name,
        excluded_families=excluded_families,
    )
    artifacts = {cache.path: (f"{source.uri}/{source.relative_path}", source.identity)}
    # Prime the full-selection cache; exclusions must preserve its original row identities.
    full = SourceTaskDataset(
        [cache.path],
        _selection_tokenizer(),
        1000,
        environment_configs=configs,
        prepared_cache=cache if use_cache else None,
        input_artifacts=artifacts,
        num_workers=1,
    )
    raw = raw_launch_config()
    raw["run"]["export_hf"] = False
    raw["inputs"].update(data_kind="parquet", train_data=[{**asdict(source), "kind": source.kind.value}])
    raw["skyrl"]["data"] = {"kind": "parquet"}
    raw["skyrl"]["trainer"].update(train_batch_size=2, policy_mini_batch_size=2)
    raw["skyrl"]["environment"] = {"task_sessions": {"task_spec": configs["task_spec"]}}
    launch_path = path.parent / "launch.yaml"
    OmegaConf.save(OmegaConf.create(raw), launch_path)
    launch = load_launch_config(launch_path)
    config = apply_task_local_values(
        launch.skyrl, TaskLocalSkyRLValues(train_data=(source.resolved_path(),), validation_data=())
    )
    OmegaConf.update(config, "runtime.input_artifacts", artifacts, force_add=True)
    OmegaConf.update(config, "runtime.input_excluded_families", {cache.path: source.excluded_families}, force_add=True)
    if use_cache:
        OmegaConf.update(config, "runtime.prepared_task_cache", OmegaConf.structured(cache), force_add=True)
    # Exercise the real entrypoint's dataset construction, without starting its GPU/Ray setup.
    experiment = object.__new__(BasePPOExp)
    experiment.cfg = config
    experiment.tokenizer = _selection_tokenizer()
    selected = experiment.get_train_dataset()
    indices = (0, 2) if excluded_families else (0, 1, 2)
    assert [selected.label(i) for i in range(len(selected))] == [tasks[i].id for i in indices]
    selected_inputs = selected.collate_fn(list(selected))
    full_inputs = full.collate_fn(list(full))
    assert [(item["input"].spec, item["input"].metadata.evaluation_identity) for item in selected_inputs] == [
        (full_inputs[index]["input"].spec, full_inputs[index]["input"].metadata.evaluation_identity) for index in indices
    ]
    assert [(item["input"].input_row.uri, item["input"].input_row.index) for item in selected_inputs] == [
        (artifacts[cache.path][0], index) for index in indices
    ]
