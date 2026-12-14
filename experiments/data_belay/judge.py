# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Data Belay verdict: per-group change in answer loss of a treatment, over seeds.

For each metric group, ``Δ`` is the treatment's mean over a baseline's mean, minus 1 (negative is better), with a
Welch t interval over the values of both arms. Each group has two:

* the gain, against the shared control, which trains on the base mix alone;
* the harm, against the dilution references at the treatment's share, which give that share to text no eval measures.
  Giving up the share of the base mix costs Uncheatable about 2% on its own at a 20% share, past its harm limit, so
  the harm is what the treatment costs beyond that. Without references, as for the control, which gives up no share,
  the harm is against the control.

Against another candidate (``report --against``), both are against that candidate: the two give up the same share.

Each group gets a call:

* ``better``: the gain's upper end is below 0, and its ``Δ`` is at least MIN_GAIN in size.
* ``layout only``: better, but the same tasks asked in a second prompt layout (``PromptFormat.ALT``) keep less than
  LAYOUT_KEEP of the gain, or less than MIN_GAIN. The gain is in the eval's prompt layout, not in the skill, and the
  verdict counts the group as neutral. Only the Eval Policy groups have the second layout; the guard is off when a run
  has no scores in it. The guard compares the two layouts with each task over its control mean, so that each task of a
  group counts the same: CRUXEval-O's BPB is about half of the code group's BPB sum in the main layout, and more in
  the alt one.
* ``worse``: the harm's lower end is above the group's harm limit.
* ``neutral``: not better, and the harm's upper end is below the harm limit.
* ``unresolved``: not better or worse, and the harm's upper end is at or above the harm limit; more seeds narrow it.

The verdict:

* ``hurts``: some group is worse.
* ``helps``: some group is better, and every other group is better, neutral or layout only.
* ``trade-off``: some group is better, and some other group is unresolved.
* ``no gain``: no group is better and none is worse.

A candidate climbs the ladder of rungs until two consecutive rungs say no (``hurts`` or ``no gain``), unless a rung is
left and some group's gain ``Δ`` at the second of them is below 0. A yes is ``helps`` or ``trade-off``: a gain on one of
the evals. At the top rung the answer is yes when it and the rung below both say yes, and mixed when they disagree.
"""

import dataclasses
import math
import statistics
from collections.abc import Mapping, Sequence
from enum import StrEnum

from scipy import stats

from experiments.datasets.eval_policy_answer_bpb import TASKS, AnswerTask, TaskGroup, task_component_name

# BoolQ is logged but left out of the verdict: its one-token yes/no answer measures the model's prior for "yes", whose
# BPB varied 10.7% between control seeds at d512 (PIQA and WinoGrande: 0.6%).
EXCLUDED_TASKS = frozenset({"boolq"})
# Multiple-choice tasks judged by choice loss instead of answer BPB: -log2 of the gold option's softmax probability
# over the options' summed log-likelihoods, which experiments.data_belay.accuracy scores after training. Answer BPB
# misses a gain in the gold answer's margin over the distractors, and choice loss sees it. PIQA and WinoGrande stay on
# answer BPB: in the pilot that scored them with the Eval Policy prompts, their choice loss varied about 4 times as much
# between control seeds.
CHOICE_TASKS = frozenset({"mmlu_pro", "truthful_qa"})
CHOICE_METRIC_PREFIX = "choice/"


def _task_metric(task: AnswerTask) -> str:
    if task.name in CHOICE_TASKS:
        return f"{CHOICE_METRIC_PREFIX}{task.name}"
    return f"eval/{task_component_name(task)}/bpb"


# Each group's metrics: W&B summary keys, and ``choice/<task>`` for the tasks in CHOICE_TASKS.
GROUP_METRICS = {
    "paloma": ("eval/paloma/macro_bpb",),
    "uncheatable": ("eval/uncheatable_eval/macro_bpb",),
    **{
        str(group): tuple(
            _task_metric(task) for task in TASKS if task.group is group and task.name not in EXCLUDED_TASKS
        )
        for group in TaskGroup
    },
}
# Each Eval Policy group's tasks, keyed by task name in a run's alt-layout values (results.LAYOUT_DIR): choice loss for
# the tasks in CHOICE_TASKS, answer BPB for the rest. In GROUP_METRICS order.
LAYOUT_METRICS = {
    str(group): tuple(task.name for task in TASKS if task.group is group and task.name not in EXCLUDED_TASKS)
    for group in TaskGroup
}
# Groups whose metrics mix units: knowledge's choice loss is in bits per question, TriviaQA's answer BPB in bits per
# byte. Their value averages each metric over its mean on the rung's control seeds; the other groups average BPB.
SCALED_GROUPS = frozenset({"knowledge"})
CONFIDENCE = 0.95
# Smallest gain that counts, the harm limits' floor: a change under 1% is neither a gain nor a harm. With the interval
# alone, a simulated null d512 rung read yes 13.8% of the time, whatever the seeds' spread; with the floor,
# 5.7% at the vanilla Track's seed SDs and 1.2% at the fast-track dense model's. The fast-track model's null arm
# (control seeds 6-8) came out math -0.56% [-1.09%, -0.03%] at d512.
MIN_GAIN = 0.01
# A group's harm limit, the relative increase past which it counts as harmed, is this many seed SDs of the control
# over its mean, or MIN_GAIN where the seeds vary less, so that 3 seeds per arm can call a group neutral.
HARM_LIMIT_SDS = 2.5
# The layout guard: a better Eval Policy group must keep this share of its gain, and MIN_GAIN, in the second prompt
# layout. 0.6M tokens of the eval tasks' own prompts and answers (0.17% of a d512 run) gave clean items math -9.5% and
# code -7.5% in the main layout but -4.7% and -1.3% in the alt one (0.49 and 0.18 of the gain; d768: 0.38 and 0.20).
# FineMath, Nemotron SFT general and Data Provenance kept 0.73 to 1.03 of their math gains at d512 and d768. A
# significance test on the alt gain is not used: CRUXEval-O's alt answer varies too much between seeds.
LAYOUT_KEEP = 0.5


class GroupCall(StrEnum):
    BETTER = "better"
    LAYOUT_ONLY = "layout only"
    """Better in the main prompt layout, but not in the second one: the gain is in the eval's layout."""
    WORSE = "worse"
    NEUTRAL = "neutral"
    UNRESOLVED = "unresolved"


class Verdict(StrEnum):
    HELPS = "helps"
    HURTS = "hurts"
    TRADE_OFF = "trade-off"
    NO_GAIN = "no gain"

    @property
    def is_yes(self) -> bool:
        return self in (Verdict.HELPS, Verdict.TRADE_OFF)


class LadderStep(StrEnum):
    NEXT_RUNG = "run the next rung"
    STOP = "stop: no at two consecutive rungs"
    YES = "yes at the top two rungs"
    MIXED = "mixed: the top two rungs disagree"


@dataclasses.dataclass(frozen=True)
class Change:
    """Relative change of the treatment's mean over a baseline's mean, and its interval."""

    delta: float
    low: float
    high: float


@dataclasses.dataclass(frozen=True)
class LayoutGain:
    """A group's gain in the main and the alt prompt layout, each task over its control mean."""

    main: Change
    alt: Change

    @property
    def kept(self) -> bool:
        """Whether the alt layout keeps LAYOUT_KEEP of the main gain, and MIN_GAIN."""
        return self.alt.delta <= -MIN_GAIN and self.alt.delta <= LAYOUT_KEEP * self.main.delta


@dataclasses.dataclass(frozen=True)
class GroupDelta:
    group: str
    gain: Change
    """Against the control, or the other candidate."""
    harm: Change
    """Against the dilution references, or the gain's baseline when there are none."""
    harm_limit: float
    layout: LayoutGain | None
    """The layout guard's gains, for an Eval Policy group whose runs have alt-layout values; else None."""

    @property
    def call(self) -> GroupCall:
        if self.gain.high < 0 and self.gain.delta <= -MIN_GAIN:
            if self.layout is not None and not self.layout.kept:
                return GroupCall.LAYOUT_ONLY
            return GroupCall.BETTER
        if self.harm.low > self.harm_limit:
            return GroupCall.WORSE
        if self.harm.high < self.harm_limit:
            return GroupCall.NEUTRAL
        return GroupCall.UNRESOLVED


@dataclasses.dataclass(frozen=True)
class RungResult:
    verdict: Verdict
    groups: tuple[GroupDelta, ...]


def change(group: str, baseline: Sequence[float], treatment: Sequence[float]) -> Change:
    """Relative change of the treatment's mean over the baseline's mean, with a Welch t interval.

    The interval is on the difference of means, divided by the baseline mean.
    """
    if len(baseline) < 2 or len(treatment) < 2:
        raise ValueError(f"{group}: each arm needs at least 2 values, got {len(baseline)} and {len(treatment)}")
    baseline_mean = sum(baseline) / len(baseline)
    treatment_mean = sum(treatment) / len(treatment)
    var_b = stats.tvar(baseline) / len(baseline)
    var_t = stats.tvar(treatment) / len(treatment)
    se = math.sqrt(var_b + var_t)
    # Welch-Satterthwaite degrees of freedom.
    dof = (var_b + var_t) ** 2 / (var_b**2 / (len(baseline) - 1) + var_t**2 / (len(treatment) - 1)) if se > 0 else 1
    half = stats.t.ppf(0.5 + CONFIDENCE / 2, dof) * se
    diff = treatment_mean - baseline_mean
    return Change(diff / baseline_mean, (diff - half) / baseline_mean, (diff + half) / baseline_mean)


def group_values(metrics: Mapping[str, float], control_means: Mapping[str, float]) -> dict[str, float]:
    """One run's value of each group, from its metrics and each metric's mean over the rung's control seeds."""
    return {
        group: statistics.fmean(metrics[k] / (control_means[k] if group in SCALED_GROUPS else 1.0) for k in keys)
        for group, keys in GROUP_METRICS.items()
    }


def main_task_values(metrics: Mapping[str, float]) -> dict[str, float]:
    """A run's main-layout value of each Eval Policy task, keyed by task name, from its GROUP_METRICS metrics."""
    return {
        task: metrics[key]
        for group, tasks in LAYOUT_METRICS.items()
        for task, key in zip(tasks, GROUP_METRICS[group], strict=True)
    }


def layout_group_values(values: Mapping[str, float], control_means: Mapping[str, float]) -> dict[str, float]:
    """One run's value of each Eval Policy group for the layout guard, from its task values keyed by task name: the
    mean over the group's tasks of each task's value over its mean on the rung's control seeds."""
    return {
        group: statistics.fmean(values[task] / control_means[task] for task in tasks)
        for group, tasks in LAYOUT_METRICS.items()
    }


def harm_limits(control: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Each group's harm limit from the control seeds' group values, keyed by group."""
    return {
        group: max(MIN_GAIN, HARM_LIMIT_SDS * statistics.stdev(values) / statistics.fmean(values))
        for group, values in control.items()
    }


def verdict(deltas: Sequence[GroupDelta]) -> Verdict:
    calls = [d.call for d in deltas]
    if GroupCall.WORSE in calls:
        return Verdict.HURTS
    if GroupCall.BETTER not in calls:
        return Verdict.NO_GAIN
    if GroupCall.UNRESOLVED in calls:
        return Verdict.TRADE_OFF
    return Verdict.HELPS


@dataclasses.dataclass(frozen=True)
class LayoutArm:
    """One arm's `layout_group_values` in the main and the alt prompt layout, one per seed, keyed by group."""

    main: Mapping[str, Sequence[float]]
    alt: Mapping[str, Sequence[float]]


@dataclasses.dataclass(frozen=True)
class LayoutArms:
    control: LayoutArm
    treatment: LayoutArm


def layout_gain(group: str, layout: LayoutArms) -> LayoutGain:
    return LayoutGain(
        change(group, layout.control.main[group], layout.treatment.main[group]),
        change(group, layout.control.alt[group], layout.treatment.alt[group]),
    )


def judge(
    control: Mapping[str, Sequence[float]],
    treatment: Mapping[str, Sequence[float]],
    harm_limits: Mapping[str, float],
    dilution: Mapping[str, Sequence[float]] | None,
    layout: LayoutArms | None,
) -> RungResult:
    """Verdict and group deltas from each arm's group values, keyed by group.

    ``control`` and ``treatment`` hold one value per seed; ``control`` may be another candidate's runs. ``dilution``
    holds one value per dilution reference at the treatment's share (results.dilution_arm), or is None, and the harm
    is then against ``control`` too. ``layout`` holds the two arms' values for the layout guard, or is None when some
    run has no alt-layout values, and the guard is then off.
    """
    harm_baseline = control if dilution is None else dilution
    groups = tuple(
        GroupDelta(
            g,
            change(g, control[g], treatment[g]),
            change(g, harm_baseline[g], treatment[g]),
            harm_limits[g],
            layout_gain(g, layout) if layout is not None and g in LAYOUT_METRICS else None,
        )
        for g in GROUP_METRICS
    )
    return RungResult(verdict(groups), groups)


def ladder_step(results: Sequence[RungResult], rungs: int) -> LadderStep:
    """The next step after ``results``, one per rung from the bottom, on a ladder of ``rungs`` rungs."""
    if len(results) >= 2 and not results[-1].verdict.is_yes and not results[-2].verdict.is_yes:
        # A gain at one rung can clear its interval at the next: of 49 Datakit sources stopped at d768 that ran on to
        # d1024, 6 were trade-offs there, and each had its gaining group below 0 at d768. Any group counts, including a
        # better one in a rung that hurts. The run-on costs runs only: a yes still needs both top rungs.
        if len(results) < rungs and any(g.gain.delta < 0 for g in results[-1].groups):
            return LadderStep.NEXT_RUNG
        return LadderStep.STOP
    if len(results) < rungs:
        return LadderStep.NEXT_RUNG
    return LadderStep.YES if results[-1].verdict.is_yes and results[-2].verdict.is_yes else LadderStep.MIXED
