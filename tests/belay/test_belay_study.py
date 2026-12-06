# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Studies on the custom track: the approved budget bounds the runs, checkpoints stay under the study's prefix,
the analysis script is the only code a study adds, and its thread reads as a study with no verdict."""

import io
import json
from pathlib import Path

import pytest

from experiments.belay.__main__ import STUDY_JOB_RESOURCES, analysis_resources, write_json_rows
from experiments.belay.code_change import refuse_outside_allowed, study_change_parts
from experiments.belay.config import TRACKS, Track
from experiments.belay.study import (
    Budget,
    StudyStatus,
    check_study,
    checkpoint_root,
    checkpoint_run,
    parse_study,
    refuse_input,
    script_path,
    study_command,
    study_post,
)
from experiments.belay.study_checkpoint import selftest

STUDY_SPEC = """\
experiment: X0300
kind: study
track: custom
question: Do routed experts specialize by token type at d512?
runs:
  base:
    track: speedrun
    seed: 0
    variant: speedrun recipe, checkpoints kept
    hours: 0.5
  wide:
    track: moe-d512
    seed: 0
    variant: Basic MoE d512, checkpoints kept
    flags: [--model-set, num_experts_per_token=8]
    hours: 1
analysis:
  - script: experiments/belay/studies/X0300.py
    input: base
"""
STUDIES = Path(__file__).parent / "studies"


def spec_with(**run: object) -> str:
    """The study spec with one run, ``extra``, added."""
    fields = "\n".join(f"    {key}: {value}" for key, value in run.items())
    return STUDY_SPEC.replace("analysis:", f"  extra:\n{fields}\nanalysis:")


def test_a_study_within_its_budget_passes() -> None:
    check_study(parse_study(STUDY_SPEC), Budget(nodes=2, hours=1))


@pytest.mark.parametrize(
    ("budget", "reason"),
    [
        (None, "no study budget"),
        (Budget(nodes=1, hours=4), "2 nodes at once"),  # two 1-node runs launched together
        (Budget(nodes=4, hours=0.75), "run wide is 1.0 h"),
        (Budget(nodes=2, hours=0.6), "run wide is 1.0 h"),
    ],
)
def test_a_study_past_its_budget_is_refused(budget: Budget | None, reason: str) -> None:
    with pytest.raises(SystemExit, match=reason) as refused:
        check_study(parse_study(STUDY_SPEC), budget)
    assert "escalate" in str(refused.value)


@pytest.mark.parametrize(
    ("run", "reason"),
    [
        ({"track": "hero-mfu", "seed": 0, "variant": "v", "hours": 1}, "production priority or the hero rack"),
        ({"track": "custom", "seed": 0, "variant": "v", "hours": 1}, "names track custom"),
        ({"track": "speedrun", "seed": 0, "variant": "v", "hours": 1, "flags": "[--output-path, s3://x]"}, "Belay sets"),
        (
            {"track": "speedrun", "seed": 0, "variant": "v", "hours": 1, "flags": "[--model-set, brand_new=1]"},
            "new model",
        ),
    ],
)
def test_runs_a_session_may_not_launch_are_refused(run: dict, reason: str) -> None:
    with pytest.raises(SystemExit, match=reason):
        check_study(parse_study(spec_with(**run)), Budget(nodes=64, hours=100))


def test_study_checkpoints_stay_under_the_study_prefix() -> None:
    study = parse_study(STUDY_SPEC)
    command = study_command(study, study.runs["base"])
    output = command[command.index("--output-path") + 1]
    assert output == "tmp/ttl=30d/belay/studies/X0300/belay-X0300-base"
    assert "--save-checkpoints" in command
    assert command[command.index("--priority") + 1] == TRACKS[Track.SPEEDRUN].band
    root = checkpoint_root(study, study.runs["base"])
    # Where the launcher keeps the run's checkpoints: the region's temporary storage, keyed by its output path.
    temp = "s3://marin-us-east-02a/tmp/ttl=14d/checkpoints-temp/marin-us-east-02a"
    assert root == f"{temp}/marin/tmp/ttl=30d/belay/studies/X0300/belay-X0300-base/checkpoints"
    refuse_input("X0300", root)
    refuse_input("X0300", f"{root}/step-3030")
    # The temporary path contains /checkpoints-temp/ too; the run is the directory above the last /checkpoints.
    assert checkpoint_run(root) == checkpoint_run(f"{root}/step-3030") == "belay-X0300-base"
    for outside in (
        "s3://marin-us-east-02a/tmp/ttl=30d/belay/studies/X0300/belay-X0300-base/checkpoints",  # never written
        f"{temp}/marin/tmp/ttl=30d/belay/runs/belay-X0300-base/checkpoints",
        f"{temp}/marin/tmp/ttl=30d/belay/studies/X0301/belay-X0301-base/checkpoints",
        f"{temp}/marin/tmp/ttl=30d/belay/studies/X0300/../checkpoints",
        f"{root}/step-3030/params",
        "gs://marin-us-central2/tmp/ttl=30d/belay/studies/X0300/run",
    ):
        with pytest.raises(SystemExit, match="is not a checkpoints directory"):
            refuse_input("X0300", outside)


def test_a_resume_from_outside_the_prefix_is_refused() -> None:
    elsewhere = "[--resume-from, s3://marin-us-east-02a/checkpoints/hero/step-1]"
    run = {"track": "speedrun", "seed": 0, "variant": "v", "hours": 1, "flags": elsewhere}
    with pytest.raises(SystemExit, match="is not a checkpoints directory"):
        check_study(parse_study(spec_with(**run)), Budget(nodes=64, hours=100))


def test_a_study_change_is_its_script_plus_gated_model_code() -> None:
    script = script_path("X0300")
    assert script == "experiments/belay/studies/X0300.py"
    assert study_change_parts([script], script) == ([], True)
    flag = ["experiments/grug/fast_track/model.py", "tests/grug/test_fast_track_activation_stats.py"]
    assert study_change_parts([script, *flag], script) == (flag, True)
    with pytest.raises(SystemExit, match="only experiments/grug/fast_track/"):
        refuse_outside_allowed(study_change_parts([script, "experiments/belay/page.py"], script)[0])


def test_a_study_post_reads_as_a_study_with_no_verdict() -> None:
    study = parse_study(STUDY_SPEC)
    url = "https://github.com/marin-community/marin/blob/marin_belay_v1_registry/experiments/belay/analysis/X0300/report.md"
    heading, body = study_post(study, "Expert token types", StudyStatus.REPORT, Budget(2, 1), "abc1234", url)
    assert heading == "X0300 · Expert token types · custom · report"
    lines = body.splitlines()
    assert lines[0] == "\U0001f916 **X0300 · Expert token types · custom · report**"
    assert "**Question.** Do routed experts specialize by token type at d512?" in lines
    assert "| Run | Track | Hardware | Nodes | Est. hours | Checkpoints |" in lines
    assert any("belay-X0300-wide" in line and "| moe-d512 |" in line for line in lines)
    assert any(line.startswith("Budget: 2 nodes, 1 h; planned 1.5 of 2 node-hours.") for line in lines)
    assert any(line.startswith("Analysis: `experiments/belay/studies/X0300.py` on belay-X0300-base") for line in lines)
    assert lines[-1] == f"Report: [X0300 report]({url}). A study has no verdict."
    plan_heading, plan_body = study_post(study, "Expert token types", StudyStatus.PLAN, Budget(2, 1), "abc1234")
    assert plan_heading.endswith("· study plan") and "Report:" not in plan_body


def test_an_analysis_script_runs_on_a_tiny_synthetic_checkpoint(tmp_path: Path) -> None:
    assert selftest(STUDIES / "norms_study.py") == [Path("report.md"), Path("rms.png")]
    silent = tmp_path / "silent.py"
    silent.write_text(
        "def analyze(checkpoints, history, out_dir):\n    assert sorted(checkpoints) == [100, 200] and history\n"
    )
    with pytest.raises(SystemExit, match=r"wrote no report\.md"):
        selftest(silent)


def gpu_analysis_spec(gpus: int, hours: float) -> str:
    return STUDY_SPEC.replace("    input: base\n", f"    input: base\n    gpus: {gpus}\n    hours: {hours}\n")


def test_an_analysis_step_runs_on_cpu_by_default_or_on_one_h100_node() -> None:
    assert analysis_resources(parse_study(STUDY_SPEC).analysis[0]) == STUDY_JOB_RESOURCES
    step = parse_study(gpu_analysis_spec(8, 1)).analysis[0]
    assert "H100x8" in analysis_resources(step)
    check_study(parse_study(gpu_analysis_spec(8, 1)), Budget(nodes=2, hours=1))


@pytest.mark.parametrize(
    ("gpus", "hours", "refusal"),
    [(4, 1, "gpus 0 \\(CPU\\) or 8"), (8, 3, "analysis on base is 3.0 h; the budget is 0 to 1 h")],
)
def test_an_analysis_step_with_other_gpus_or_past_the_budget_hours_is_refused(
    gpus: int, hours: float, refusal: str
) -> None:
    with pytest.raises(SystemExit, match=refusal):
        check_study(parse_study(gpu_analysis_spec(gpus, hours)), Budget(nodes=2, hours=1))


def test_a_long_history_is_written_as_one_json_list_a_row_at_a_time() -> None:
    def rows():  # a generator: write_json_rows must not need the whole history at once
        yield from ({"_step": step, "train/loss": 6.0 - step / 1000} for step in range(3))

    out = io.StringIO()
    assert write_json_rows(rows(), out) == 3
    assert json.loads(out.getvalue())[2] == {"_step": 2, "train/loss": 5.998}
    empty = io.StringIO()
    assert write_json_rows(iter(()), empty) == 0 and json.loads(empty.getvalue()) == []
